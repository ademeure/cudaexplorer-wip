#!/usr/bin/env python3
"""Per-chunk sidecar cache of schedule-invariant per-instruction data.

Every eval and mining pass re-derives the same invariants for ~34M corpus
instructions (classify_cached metas, full_sig and root, decode_ctrl, the actual
stalls). This computes them once per chunk into ``<chunk>.schedcache[.zst]``
(pickle 5; not ``.pkl``, which harness globs would take for a chunk) and serves
them back exactly as the live functions would, RegSet types included, deduped
chunk-wide into tables with per-kernel index arrays (~10x smaller).

Staleness: the header binds the code that built it (artifact_io.code_identity,
whose map is kept in ``_schedcache_code/`` beside the chunks), the learned table,
the rw_synth tier the process actually loaded and the chunk; any mismatch
invalidates, and a stale sidecar is negative-memoized. A sidecar is served only
while every module of that map is the same for the reading process, so an edit
to any module the classifier ran misses without anyone listing the modules.
SCHED_CACHE_REQUIRED=1 (release mining) fails on a stale or missing cache
rather than take the arch-blind live path.

API: load_kernel_invariants(chunk_path, kernel_index=None, chunk=None), cached
or live; compute_kernel_invariants(texts, his), the live ground truth.

CLI:
  sched_cache.py build  --chunk-dir DIR [--workers 8] [--force]
  sched_cache.py verify --chunk-dir DIR [--kernels 50]   # identity gate
  sched_cache.py bench  --chunk-dir DIR                  # cached vs live

Fork-safe: no handle or lock is held across calls; the only state is a
one-slot read-only payload memo.
"""

import argparse
import hashlib
import os
import sys
import time
from array import array
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import artifact_io
import input_identity
import sass_rw
import analyze_deps
from analyze_deps import classify_cached, decode_ctrl
from mine_floors_strict import full_sig
from rsi_core import paths as rsi_paths

CACHE_SUFFIX = ".schedcache"
CODE_DIR = "_schedcache_code"   # beside the chunks: the code maps their sidecars record
DEFAULT_LEARNED = os.path.join(rsi_paths.sched_data_dir(), "learned_rw_v3.json")


def cache_path(chunk_path):
    logical = os.fspath(chunk_path)
    if logical.endswith(".zst"):
        logical = logical[:-4]
    return os.path.splitext(logical)[0] + CACHE_SUFFIX


def code_maps(chunk_path):
    """The code maps of the sidecars beside ``chunk_path`` (artifact_io.code_maps): a sidecar
    records the sha of the code that built it, and is served only while ``holds`` says that
    code is the code this process would build it with."""
    return artifact_io.code_maps(os.path.join(os.path.dirname(os.path.abspath(chunk_path)),
                                              CODE_DIR))


def _chunk_sig(path):
    """(size, blake2b) of a chunk's bytes: what a sidecar was built from, by content."""
    ident, digest = artifact_io.content_digest_keyed(artifact_io.resolve(path))
    return (ident[2], digest)


# The paths of the tiers this process loaded; whether they are still the files' bytes is asked of
# sass_rw's record of the bytes it loaded (learned_source, synth_source), never of the path.
_LEARNED_PATH = None
_SYNTH_PATH = None
_CONTENT_SIG_MEMO = {}


def _content_sig(path):
    """(size, sha256) of a classifier sidecar's bytes, held under the sha256 of the bytes they
    were read from (input_identity), so a rewrite keeping size and mtime is hashed again."""
    return input_identity.cached(
        _CONTENT_SIG_MEMO, os.fspath(artifact_io.resolve(path)),
        lambda b: (len(b), hashlib.sha256(b).hexdigest()))


def _loaded_from(path, source):
    """Whether a live tier (sass_rw's ``(abspath, size, sha256)`` record of the bytes it loaded)
    came from the bytes ``path`` names now."""
    return (source is not None and source[0] == os.path.abspath(path)
            and tuple(source[1:]) == _content_sig(path))


def _active_synth_path():
    value = os.environ.get(sass_rw.SYNTH_ENV)
    return None if value in (None, "", "0") else value


def _active_synth_sig():
    """(size, sha256) of the synth tier this process has loaded, or None; from
    the loaded table, never the environment."""
    src = sass_rw.synth_source()
    return None if src is None else (src[1], src[2])


def _cache_required():
    return os.environ.get("SCHED_CACHE_REQUIRED") == "1"


def _require_bound_synth():
    """Global miners, unable to load every arch's synth table at once, trust
    only a nonempty v3-bound per-arch sidecar verified beforehand."""
    return os.environ.get("SCHED_CACHE_REQUIRE_BOUND_SYNTH") == "1"


def ensure_synth():
    """Keep direct API calls as correct as the CLI worker initializer."""
    global _SYNTH_PATH
    path = _active_synth_path()
    if path == _SYNTH_PATH and (path is None or _loaded_from(path, sass_rw.synth_source())):
        return
    if path:
        sass_rw.load_synth(path)
    else:
        sass_rw.clear_synth()
    _SYNTH_PATH = path
    analyze_deps.cls_cache.clear()
    analyze_deps._unknown_cache.clear()


def load_learned_purged(path):
    """Load the learned-RW file as every predict harness does."""
    global _LEARNED_PATH
    n = sass_rw.load_learned(path)
    _LEARNED_PATH = path
    return n


def ensure_learned(learned):
    """Classify under the learned table the cache was built with, clearing the
    text-keyed classify memo on a switch."""
    if learned is None or (_LEARNED_PATH == learned
                           and _loaded_from(learned, sass_rw.learned_source())):
        return
    load_learned_purged(learned)
    analyze_deps.cls_cache.clear()
    analyze_deps._unknown_cache.clear()


def compute_kernel_invariants(texts, his):
    ctrls = [decode_ctrl(h) for h in his]
    fsigs = [full_sig(t) for t in texts]
    return {
        # guessed rows are cached too: the Scheduler refuses such kernels through its own guard
        "metas": [classify_cached(t, allow_guess=True) for t in texts],
        "fsigs": fsigs,
        "roots": [s.split(".", 1)[0] for s in fsigs],
        "ctrls": ctrls,
        "acts": [c[0] for c in ctrls],
    }



def _idx_array(idxs, table_len):
    return array("H" if table_len <= 0xFFFF else "I", idxs)


def build_chunk_cache(chunk_path, learned=DEFAULT_LEARNED, force=False):
    """Build (or refresh) one chunk's sidecar -> (status, n_kernels, n_inst,
    bytes). New sidecars use zstd; a raw one keeps its representation."""
    cpath = cache_path(chunk_path)
    if not force and _read_payload(chunk_path, learned) is not None:
        return ("fresh", 0, 0, artifact_io.resolve(cpath).stat().st_size)
    ensure_learned(learned)
    ensure_synth()
    # the chunk's identity is the digest of the file the kernels were read from
    ident, chunk_digest = artifact_io.content_digest_keyed(artifact_io.resolve(chunk_path))
    seen = []
    chunk = artifact_io.load_pickle(chunk_path, seen=seen)
    if seen != [ident]:
        raise artifact_io.ArtifactError(f"{chunk_path} changed while its cache was built")
    learned_src = sass_rw.learned_source()

    meta_tab, meta_of = [], {}
    text_meta = {}
    fsig_tab, fsig_of = [], {}
    text_fsig = {}
    ctrl_tab, ctrl_of = [], {}
    kernels = []
    n_inst = 0
    for k in chunk:
        texts, his = k["texts"], k["his"]
        n_inst += len(texts)
        mi, fi, ci, acts = [], [], [], bytearray()
        for t in texts:
            x = text_meta.get(t)
            if x is None:
                m = classify_cached(t, allow_guess=True)
                x = meta_of.get(m)
                if x is None:
                    x = meta_of[m] = len(meta_tab)
                    meta_tab.append(m)
                text_meta[t] = x
            mi.append(x)
            x = text_fsig.get(t)
            if x is None:
                s = full_sig(t)
                x = fsig_of.get(s)
                if x is None:
                    x = fsig_of[s] = len(fsig_tab)
                    fsig_tab.append(s)
                text_fsig[t] = x
            fi.append(x)
        for h in his:
            c = decode_ctrl(h)
            x = ctrl_of.get(c)
            if x is None:
                x = ctrl_of[c] = len(ctrl_tab)
                ctrl_tab.append(c)
            ci.append(x)
            acts.append(c[0])
        kernels.append({"n": len(texts),
                        "meta": mi, "fsig": fi, "ctrl": ci,
                        "acts": bytes(acts)})
    # roots ride on the fsig table: one root idx per unique fsig
    root_tab, root_of = [], {}
    fsig_root = []
    for s in fsig_tab:
        r = s.split(".", 1)[0]
        x = root_of.get(r)
        if x is None:
            x = root_of[r] = len(root_tab)
            root_tab.append(r)
        fsig_root.append(x)
    for kern in kernels:
        kern["meta"] = _idx_array(kern["meta"], len(meta_tab))
        kern["fsig"] = _idx_array(kern["fsig"], len(fsig_tab))
        kern["ctrl"] = _idx_array(kern["ctrl"], len(ctrl_tab))
    # the code that ran, taken now that the classification has loaded what it needed; code that
    # cannot be named (a module changed after this process started) makes no sidecar
    made_by = artifact_io.code_identity()
    if made_by is None:
        return ("unknown code", len(kernels), n_inst, 0)
    payload = {
        "code": code_maps(chunk_path).save(made_by),
        # the bytes classify read, as sass_rw recorded them when it loaded the table
        "learned_sig": None if learned_src is None else tuple(learned_src[1:]),
        "synth_sig": _active_synth_sig(),
        "chunk_sig": (ident[2], chunk_digest),
        # RegSets flattened to their sorted-unique tuples
        "meta_flat": [(tuple(r), tuple(w), s, rt, b)
                      for r, w, s, rt, b in meta_tab],
        "fsig_tab": fsig_tab,
        "root_tab": root_tab,
        "fsig_root": _idx_array(fsig_root, len(root_tab)),
        "ctrl_tab": ctrl_tab,
        "kernels": kernels,
    }
    raw, compressed = Path(cpath), Path(f"{cpath}.zst")
    if os.path.lexists(raw) and os.path.lexists(compressed):
        artifact_io.resolve(cpath)  # diagnose divergence before refusing
        raise artifact_io.ArtifactError(
            f"refusing to replace dual cache aliases: {raw} and {compressed}"
        )
    destination = raw if os.path.lexists(raw) else compressed
    artifact_io.dump_pickle_atomic(payload, destination)
    if len(analyze_deps.cls_cache) > 2_000_000:
        analyze_deps.cls_cache.clear()
        analyze_deps._unknown_cache.clear()
    return ("built", len(kernels), n_inst, destination.stat().st_size)



_PAYLOAD_MEMO = [None, None, None]  # [cache_path, identity, payload]


def _read_payload(chunk_path, learned):
    """Validated sidecar payload, or None. A miss is negative-memoized, so a
    per-kernel caller reads the payload once per chunk."""
    cpath = cache_path(chunk_path)
    try:
        key = artifact_io._stat_key(artifact_io.resolve(cpath).stat())
        chunk_sig = _chunk_sig(chunk_path)
    except FileNotFoundError:
        return None
    learned_sig = _content_sig(learned) if learned is not None else None
    synth_sig = _active_synth_sig()
    bound_synth = _require_bound_synth()
    # a memoized payload answers only for these very inputs, the chunk's bytes among them
    identity = (key, chunk_sig, learned_sig, synth_sig, bound_synth)
    if _PAYLOAD_MEMO[0] == cpath and _PAYLOAD_MEMO[1] == identity:
        return _PAYLOAD_MEMO[2]
    payload = artifact_io.load_pickle(cpath)
    if not isinstance(payload, dict):
        raise artifact_io.ArtifactError(f"invalid scheduler cache payload: {cpath}")
    if bound_synth and synth_sig is None:
        # global-miner mode: no tier loaded here, so require a sidecar built
        # with one (verified per arch beforehand)
        synth_ok = payload.get("synth_sig") is not None
    else:
        synth_ok = payload.get("synth_sig") == synth_sig
    if ((learned is not None
                and payload.get("learned_sig") != learned_sig)
            or not synth_ok
            or payload.get("chunk_sig") != chunk_sig
            or not code_maps(chunk_path).holds(payload.get("code"))):
        _PAYLOAD_MEMO[:] = [cpath, identity, None]
        return None
    # the tuples came from real RegSets, so tuple.__new__ rebuilds identical
    # instances without re-sorting
    rs, tn = analyze_deps.RegSet, tuple.__new__
    payload["meta_tab"] = [(tn(rs, r), tn(rs, w), s, rt, b)
                           for r, w, s, rt, b in payload.pop("meta_flat")]
    _PAYLOAD_MEMO[:] = [cpath, identity, payload]
    return payload


def _kernel_view(payload, ki):
    kern = payload["kernels"][ki]
    mt, ft = payload["meta_tab"], payload["fsig_tab"]
    rt, fr = payload["root_tab"], payload["fsig_root"]
    ct = payload["ctrl_tab"]
    fi = kern["fsig"]
    return {
        "metas": [mt[i] for i in kern["meta"]],
        "fsigs": [ft[i] for i in fi],
        "roots": [rt[fr[i]] for i in fi],
        "ctrls": [ct[i] for i in kern["ctrl"]],
        "acts": list(kern["acts"]),
    }


def chunk_payload(chunk_path, learned=DEFAULT_LEARNED):
    """Validated sidecar payload for kernel_view(), or None; never computes
    live. Materialize one kernel at a time: a whole chunk's views kept alive
    make every gc pass slower than live compute."""
    payload = _read_payload(chunk_path, learned)
    if payload is None and _cache_required():
        raise artifact_io.ArtifactError(
            f"required schema-bound scheduler cache is absent or stale: "
            f"{cache_path(chunk_path)}")
    return payload


def kernel_view(payload, ki):
    """Public alias of _kernel_view for chunk_payload() callers."""
    return _kernel_view(payload, ki)


def load_kernel_invariants(chunk_path, kernel_index=None, chunk=None,
                           learned=DEFAULT_LEARNED):
    """Invariants for one kernel (kernel_index) or the whole chunk, cached when
    a fresh sidecar exists, else live. ``learned=None`` trusts the table this
    process already loaded."""
    payload = _read_payload(chunk_path, learned)
    if payload is not None:
        if kernel_index is not None:
            d = _kernel_view(payload, kernel_index)
            d["source"] = "cache"
            return d
        return {"kernels": [_kernel_view(payload, i)
                            for i in range(len(payload["kernels"]))],
                "source": "cache"}
    if _cache_required():
        raise artifact_io.ArtifactError(
            f"required schema-bound scheduler cache is absent or stale: "
            f"{cache_path(chunk_path)}")
    ensure_learned(learned)
    ensure_synth()
    if chunk is None:
        chunk = artifact_io.load_pickle(chunk_path)
    if kernel_index is not None:
        k = chunk[kernel_index]
        d = compute_kernel_invariants(k["texts"], k["his"])
        d["source"] = "live"
        return d
    return {"kernels": [compute_kernel_invariants(k["texts"], k["his"])
                        for k in chunk],
            "source": "live"}



def chunk_files(chunk_dir):
    """Return the logical scheduler chunks in deterministic order."""
    return artifact_io.paths(chunk_dir, ".pkl")


def _build_job(job):
    chunk_path, learned, force = job
    return (chunk_path,) + build_chunk_cache(chunk_path, learned, force)


def _winit(learned, synth):
    global _SYNTH_PATH
    load_learned_purged(learned)
    if synth:
        sass_rw.load_synth(synth)
    else:
        sass_rw.clear_synth()
    _SYNTH_PATH = synth


def cmd_build(args):
    chunks = chunk_files(args.chunk_dir)
    jobs = [(c, args.learned, args.force) for c in chunks]
    t0 = time.monotonic()
    built = fresh = unknown = n_inst = total_b = 0
    with get_context("fork").Pool(args.workers, initializer=_winit,
              initargs=(args.learned, _active_synth_path())) as pool:
        for cp, status, nk, ni, nb in pool.imap_unordered(_build_job, jobs):
            total_b += nb
            n_inst += ni
            if status == "built":
                built += 1
            elif status == "unknown code":
                unknown += 1
            else:
                fresh += 1
    dt = time.monotonic() - t0
    print(f"{args.chunk_dir}: {built} built, {fresh} already fresh, "
          + (f"{unknown} NOT built (this process's code changed after it started; run again), "
             if unknown else "") +
          f"{n_inst} instructions classified, "
          f"{total_b/1e6:.1f} MB sidecars, {dt:.1f}s "
          f"({args.workers} workers)")


def _deep_equal(a, b, path=""):
    """Equality that also pins TYPES (RegSet vs tuple, bool vs int)."""
    if type(a) is not type(b):
        return f"{path}: type {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        if sorted(a) != sorted(b):
            return f"{path}: dict keys differ"
        for k in a:
            r = _deep_equal(a[k], b[k], f"{path}.{k}")
            if r:
                return r
        return None
    if isinstance(a, (list, tuple)):  # RegSet subclasses tuple
        if len(a) != len(b):
            return f"{path}: len {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            r = _deep_equal(x, y, f"{path}[{i}]")
            if r:
                return r
        return None
    return None if a == b else f"{path}: {a!r} != {b!r}"


def cmd_verify(args):
    """Identity gate: cached == live invariants, deep equality including types."""
    chunks = chunk_files(args.chunk_dir)
    load_learned_purged(args.learned)
    per = max(1, -(-args.kernels // len(chunks)))
    checked = 0
    for cp in chunks:
        if checked >= args.kernels:
            break
        chunk = artifact_io.load_pickle(cp)
        step = max(1, len(chunk) // per)
        for ki in range(0, len(chunk), step):
            if checked >= args.kernels:
                break
            cached = load_kernel_invariants(cp, ki, chunk=chunk,
                                            learned=args.learned)
            if cached.pop("source") != "cache":
                print(f"FAIL: no fresh sidecar for {cp} (build first)")
                sys.exit(1)
            k = chunk[ki]
            live = compute_kernel_invariants(k["texts"], k["his"])
            r = _deep_equal(cached, live, f"{os.path.basename(cp)}[{ki}]")
            if r:
                print(f"FAIL: {r}")
                sys.exit(1)
            checked += 1
    print(f"IDENTITY OK: {checked} kernels cached == live "
          f"(deep equality incl. types: RegSet metas, fsigs, roots, "
          f"ctrls, acts)")


def cmd_bench(args):
    """Whole-dir invariants, cached vs live, a chunk at a time like an eval worker."""
    chunks = chunk_files(args.chunk_dir)
    load_learned_purged(args.learned)

    n_inst = 0
    t_chunk = t_cached = 0.0
    for cp in chunks:
        t0 = time.monotonic()
        chunk = artifact_io.load_pickle(cp)
        t_chunk += time.monotonic() - t0
        n_inst += sum(len(k["texts"]) for k in chunk)
        t0 = time.monotonic()
        r = load_kernel_invariants(cp, chunk=chunk, learned=args.learned)
        t_cached += time.monotonic() - t0
        assert r["source"] == "cache", f"no sidecar for {cp}"
        del r, chunk

    analyze_deps.cls_cache.clear()
    t_live = 0.0
    for cp in chunks:
        chunk = artifact_io.load_pickle(cp)
        t0 = time.monotonic()
        for k in chunk:
            compute_kernel_invariants(k["texts"], k["his"])
        t_live += time.monotonic() - t0
        del chunk

    print(f"{args.chunk_dir}: {len(chunks)} chunks, {n_inst} instructions")
    print(f"  chunk pickle.load (paid either way): {t_chunk:8.2f}s")
    print(f"  invariants LIVE  (classify+fsig+ctrl): {t_live:8.2f}s")
    print(f"  invariants CACHED (sidecar+materialize): {t_cached:8.2f}s")
    print(f"  speedup (invariants only): {t_live / t_cached:.2f}x")
    print(f"  end-to-end (load+invariants): "
          f"{(t_chunk + t_live) / (t_chunk + t_cached):.2f}x")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("build", cmd_build), ("verify", cmd_verify),
                     ("bench", cmd_bench)):
        p = sub.add_parser(name)
        p.add_argument("--chunk-dir", required=True)
        p.add_argument("--learned", default=DEFAULT_LEARNED)
        p.set_defaults(fn=fn)
        if name == "build":
            p.add_argument("--workers", type=int, default=8)
            p.add_argument("--force", action="store_true")
        if name == "verify":
            p.add_argument("--kernels", type=int, default=50)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    # run as the module an import finds, so the code map a sidecar built here records names this
    # file: rsi_core.identity leaves the entry script out, since it differs between processes
    import sched_cache
    sched_cache.main()
