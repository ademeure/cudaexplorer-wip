"""Offline producers maintainers run outside the server: the witness index
(`serve.py --build-witnesses`, served by server/witness.py; pass 1 routes the cubin library, pass 2
the row corpus, --witness-workers N forks) and the measured and ptx-presence views (`--build-view`,
rebind runner steps). Runs over one App, so it reads the server's settings.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time

import rowcache_io as RC
import sass_client
import schema_decode as SD
import witness_contract as WC
import witness_search as WS
from rsi_core import nvdisasm as nvd
from rsi_core.io import atomic_write_bytes, atomic_write_json
from viewer.server import disasm as D, evidence as EV, witness as W


def _witness_skip_pass1(app) -> bool:
    """WITNESS_SKIP_PASS1 follows the fleet's 0-means-off env convention."""
    return app.cfg.witness_skip_pass1


def _witness_rowcache_bin(path: str) -> str:
    """A streamable row_cache.bin: the historical pickle is one list and pickle.load materialises it
    all."""
    path = os.path.expanduser(path)
    root, ext = os.path.splitext(path)
    if ext.lower() == ".pkl":
        path = root + ".bin"
    elif ext.lower() not in (".bin", ".zst") or (
            ext.lower() == ".zst" and not root.lower().endswith(".bin")):
        raise ValueError(
            "rowcache must be row_cache.bin[.zst] (or its paired .pkl)"
        )
    source = RC.resolved_bin_path(path)
    if not source.is_file():
        raise ValueError(f"streamable row cache not found: {path}")
    return os.fspath(source)


def _iter_witness_rowcache(path: str):
    """Yield ICs from canonical row_cache.bin without retaining SASS/rows."""
    for ic, _ in RC.iter_binary_rows(path, with_sass=False):
        yield ic


# Serial streams stay byte-identical; N > 1 is seed-deterministic across worker counts but samples a
# different valid stream. Chunks are fixed so results do not depend on the worker count.
_WW_K = 16

_WW_SEED = 0

_WW_APP = None

_WITNESS_RC_CHUNK = 131_072


def _witness_pool_init(k_per_vk: int, seed: int) -> None:
    """Forked worker init: private RNG and decode engine (never the parent's inherited engine
    pipes)."""
    global _WW_K, _WW_SEED
    _WW_K, _WW_SEED = k_per_vk, seed
    SD.ENGINE_CLIENTS.clear()
    SD.ENGINE_LAST.clear()
    sass_client.forget_all()
    SD.register_schema_path(_WW_APP.schema, _WW_APP.schema_path)


def _witness_scan_cubin(task: tuple) -> tuple:
    """Pass 1: disasm one cubin and route it into local reservoirs -> (disasm_ok, n_routed, {vk:
    (count, rows)})."""
    import random
    cubin, kernels = task
    rnd = random.Random(W.witness_subseed(_WW_SEED, "cubin", cubin))
    try:
        fmaps = D.disasm_cubin(_WW_APP, cubin)
    except Exception:
        return False, 0, {}
    n_insns = 0
    counts: dict[str, int] = {}
    samples: dict[str, list] = {}
    for kid, fn in kernels:
        fmap = fmaps.get(fn) if fmaps else None
        if not (fmap and fmap.get("ic")):
            continue
        items = []
        for addr, ic_hex in fmap["ic"].items():
            try:
                items.append((addr, int(ic_hex, 16)))
            except (TypeError, ValueError):
                continue
        routed = SD.find_variant_keys(_WW_APP.schema, [it[1] for it in items])
        n_insns += len(items)
        for (addr, ic), k in zip(items, routed):
            if k is None:
                continue
            c = counts.get(k, 0) + 1
            counts[k] = c
            bucket = samples.setdefault(k, [])
            if len(bucket) < _WW_K:
                bucket.append([kid, addr, f"0x{ic:032x}"])
            else:
                j = rnd.randint(0, c - 1)
                if j < _WW_K:
                    bucket[j] = [kid, addr, f"0x{ic:032x}"]
    return True, n_insns, {k: (counts[k], samples[k]) for k in samples}


def _witness_route_chunk(task: tuple) -> dict:
    """Pass 2: route one rowcache chunk -> {vk: (count, [ic_hex, ...])}."""
    import random
    chunk_idx, ics = task
    rnd = random.Random(W.witness_subseed(_WW_SEED, "rowcache", chunk_idx))
    counts: dict[str, int] = {}
    samples: dict[str, list] = {}
    for lo in range(0, len(ics), 8192):
        batch = ics[lo:lo + 8192]
        for ic, k in zip(batch, SD.find_variant_keys(_WW_APP.schema, batch)):
            if k is None:
                continue
            c = counts.get(k, 0) + 1
            counts[k] = c
            bucket = samples.setdefault(k, [])
            if len(bucket) < _WW_K:
                bucket.append(f"0x{ic:032x}")
            else:
                j = rnd.randint(0, c - 1)
                if j < _WW_K:
                    bucket[j] = f"0x{ic:032x}"
    return {k: (counts[k], samples[k]) for k in samples}


def _witness_merge_reservoir(dst: list, n_dst: int, src: list, n_src: int,
                             k: int, mrnd) -> int:
    """Merge two uniform <= k reservoirs into `dst` -> n_dst + n_src; the two-urn draw keeps items
    equally likely, and RNG use is worker-count independent."""
    if not n_src:
        return n_dst
    if not n_dst:
        dst[:] = list(src)
        return n_src
    total = n_dst + n_src
    a, b = list(dst), list(src)
    ra, rb = n_dst, n_src
    out = []
    for _ in range(min(k, total)):
        if mrnd.random() * (ra + rb) < ra:
            out.append(a.pop(mrnd.randrange(len(a))))
            ra -= 1
        else:
            out.append(b.pop(mrnd.randrange(len(b))))
            rb -= 1
    dst[:] = out
    return total


def _certify_built_witnesses(app, res: dict[str, dict], schema: dict,
                             arch: str, asm) -> tuple[dict, dict]:
    """Routed reservoirs are only candidates: recheck against the final schema and nvdisasm, add
    schema-derived ones for zero-corpus variants, and omit a default on a miss.
    """
    variants = schema.get("variants") or {}
    out: dict[str, dict] = {}
    checked = rejected = defaults = clean_defaults = 0
    misses: list[str] = []
    started = time.time()
    for index, (vk, variant) in enumerate(variants.items(), 1):
        ent = res.get(vk) if isinstance(res.get(vk), dict) else {}
        rows: list[dict] = []
        corpus_ic: dict[int, list] = {}
        rowcache_ic: dict[int, str] = {}
        for row in ent.get("corpus") or []:
            try:
                ic = int(str(row[2]), 16) & ((1 << 128) - 1)
            except (IndexError, TypeError, ValueError):
                continue
            corpus_ic.setdefault(ic, row)
            rows.append({"ic": ic, "source": "corpus", "priority": 10})
        for value in ent.get("rowcache") or []:
            try:
                ic = int(str(value), 16) & ((1 << 128) - 1)
            except (TypeError, ValueError):
                continue
            rowcache_ic.setdefault(ic, value)
            rows.append({"ic": ic, "source": "rowcache", "priority": 11})
        base = W.base_witness_ic(variant)
        rows.append({"ic": base, "source": "schema-default", "priority": 40})
        sample = str(variant.get("sample_disasm") or "").strip()
        if sample:
            try:
                with app.asm_lock, contextlib.redirect_stdout(io.StringIO()):
                    sample_ic = int(asm.assemble(sample)["ic"])
                rows.append({"ic": sample_ic, "source": "assembled-sample",
                             "priority": 30})
            except Exception:
                pass
        search = WS.search_witness_candidates(
            schema, vk, seeds=[row["ic"] for row in rows])
        known = {row["ic"] for row in rows}
        for ic in search.witnesses:
            if ic not in known:
                rows.append({"ic": ic, "source": "schema-search",
                             "priority": 50})
        selected, receipts = W.certify_witness_candidates(app,
            schema, arch, vk, rows)
        checked += len(receipts)
        rejected += sum(row.get("certified") is not True for row in receipts)
        valid = {int(row["ic"]) for row in receipts
                 if row.get("certified") is True}
        record: dict = {}
        corpus = [row for ic, row in corpus_ic.items() if ic in valid]
        rowcache = [row for ic, row in rowcache_ic.items() if ic in valid]
        if corpus:
            record["corpus"] = corpus
        if rowcache:
            record["rowcache"] = rowcache
        if selected is not None:
            public = WC.public_receipt(selected)
            record["default"] = public
            defaults += 1
            clean_defaults += int((public.get("quality") or {}).get("clean") is True)
        else:
            misses.append(vk)
        if record:
            out[vk] = record
        if index % 100 == 0 or index == len(variants):
            print(f"  witness certification {index}/{len(variants)} variants · "
                  f"defaults={defaults} clean={clean_defaults} "
                  f"misses={len(misses)}", file=sys.stderr)
    return out, {
        "contract": WC.FORMAT,
        "candidates_checked": checked,
        "candidates_rejected": rejected,
        "defaults": defaults,
        "clean_defaults": clean_defaults,
        "default_misses": len(misses),
        "default_miss_vks": misses,
        "certification_seconds": round(time.time() - started, 3),
    }


def build_witnesses(app, k_per_vk: int = 16, max_insns: int = 0,
                    rowcache: str = "", out: str = "", seed: int = 0,
                    witness_workers: int = 1) -> int:
    """`serve.py --build-witnesses`: the witness index _witness_sample serves (module docstring)."""
    import random
    rnd = random.Random(seed)
    if not app.corpus.index.ok:
        print(f"corpus index not found at {app.corpus.index_path} — nothing to build",
              file=sys.stderr)
        return 2
    source = W.witness_source(app, app.arch)
    if source is None:
        print(f"corpus index has no owning member for {app.arch}", file=sys.stderr)
        return 2
    default_out, _global_offset, member = source
    rowcache_source = ""
    if rowcache:
        try:
            rowcache_source = _witness_rowcache_bin(rowcache)
        except ValueError as e:
            print(f"rowcache: {e}", file=sys.stderr)
            return 2

    res: dict[str, dict] = {}
    counts: dict[str, int] = {}

    def _reservoir(bucket: list, count: int, item) -> None:
        if len(bucket) < k_per_vk:
            bucket.append(item)
        else:
            j = rnd.randint(0, count - 1)
            if j < k_per_vk:
                bucket[j] = item

    by_cubin: dict[str, list] = {}
    for rec in member.kernels:
        if (rec and (app.cfg.witnesses or rec.get("arch") == app.arch)
                and rec.get("cubin") and rec.get("function")):
            by_cubin.setdefault(rec["cubin"], []).append(
                (rec["id"], rec["function"]))
    order = sorted(by_cubin)
    rnd.shuffle(order)
    if _witness_skip_pass1(app):
        print("pass 1 DISABLED (WITNESS_SKIP_PASS1): rowcache evidence only",
              file=sys.stderr)
        order = []
    elif order:
        rootres = app.cubin_root()
        if not rootres["usable"]:
            print("witness pass 1 REFUSED: corpus cubin root unavailable "
                  f"({rootres['detail']}). Scanning an unreadable library "
                  "would publish an artifact that CLAIMS the cubins were "
                  "scanned with zero routed instructions, which would hide the "
                  "failure. Set VIEWER_CORPUS_ROOT, or WITNESS_SKIP_PASS1=1 "
                  "for a deliberate rowcache-only build.", file=sys.stderr)
            return 2
    t0 = time.time()
    n_insns = 0
    n_cubins = 0
    n_rc = 0
    workers = max(1, int(witness_workers))
    if workers > 1:
        import multiprocessing
        from collections import deque
        from concurrent.futures import ProcessPoolExecutor

        mrnd = random.Random(W.witness_subseed(seed, "merge"))
        global _WW_APP
        _WW_APP = app  # Fork copies it; a pickled task could not carry it.

        def _pool():
            # Explicit fork keeps copy-on-write state on Python 3.14.
            return ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("fork"),
                initializer=_witness_pool_init, initargs=(k_per_vk, seed))

        with contextlib.ExitStack() as stack:
            ex = stack.enter_context(_pool())
            for disasm_ok, c_insns, local in ex.map(
                    _witness_scan_cubin, [(c, by_cubin[c]) for c in order]):
                if max_insns and n_insns >= max_insns:
                    print(f"  insn budget reached ({n_insns:,})",
                          file=sys.stderr)
                    ex.shutdown(wait=False, cancel_futures=True)
                    ex = None
                    break
                if not disasm_ok:
                    continue
                n_cubins += 1
                n_insns += c_insns
                for vk, (c, sample) in local.items():
                    ent = res.setdefault(vk, {"corpus": []})
                    counts[vk] = _witness_merge_reservoir(
                        ent["corpus"], counts.get(vk, 0), sample, c,
                        k_per_vk, mrnd)
                if n_cubins % 200 == 0:
                    rate = n_insns / max(time.time() - t0, 1e-9)
                    print(f"  {n_cubins}/{len(order)} cubins · "
                          f"{n_insns/1e6:.1f}M insns · {len(res)} vks · "
                          f"{rate/1e3:.0f}k insns/s", file=sys.stderr)
            if rowcache_source:
                if ex is None:
                    ex = stack.enter_context(_pool())
                rc_counts: dict[str, int] = {}
                pending: deque = deque()
                next_chunk = 0
                t1 = time.time()
                last_print = 0

                def _merge_chunk(fut, n) -> None:
                    nonlocal n_rc, last_print
                    # Bare row-cache encodings survive index rebuilds; kernel-linked rows do not.
                    for vk, (c, sample) in fut.result().items():
                        ent = res.setdefault(vk, {"corpus": []})
                        rc_counts[vk] = _witness_merge_reservoir(
                            ent.setdefault("rowcache", []),
                            rc_counts.get(vk, 0), sample, c, k_per_vk, mrnd)
                    n_rc += n
                    if n_rc - last_print >= 2_097_152:
                        last_print = n_rc
                        rate = n_rc / max(time.time() - t1, 1e-9)
                        print(f"  rowcache {n_rc/1e6:.1f}M rows · "
                              f"{rate/1e3:.0f}k rows/s", file=sys.stderr)

                buf: list[int] = []
                for ic in _iter_witness_rowcache(rowcache_source):
                    buf.append(ic)
                    if len(buf) >= _WITNESS_RC_CHUNK:
                        pending.append((ex.submit(
                            _witness_route_chunk, (next_chunk, buf)),
                            len(buf)))
                        next_chunk += 1
                        buf = []
                        # Ordered consumption bounds memory and fixes the merge order.
                        while len(pending) > 2 * workers:
                            _merge_chunk(*pending.popleft())
                if buf:
                    pending.append((ex.submit(
                        _witness_route_chunk, (next_chunk, buf)), len(buf)))
                while pending:
                    _merge_chunk(*pending.popleft())
    else:
        for cubin in order:
            if max_insns and n_insns >= max_insns:
                print(f"  insn budget reached ({n_insns:,})", file=sys.stderr)
                break
            try:
                fmaps = D.disasm_cubin(app, cubin)
            except Exception:
                continue
            n_cubins += 1
            for kid, fn in by_cubin[cubin]:
                if max_insns and n_insns >= max_insns:
                    break
                fmap = fmaps.get(fn) if fmaps else None
                if not (fmap and fmap.get("ic")):
                    continue
                items = []
                remaining = max_insns - n_insns if max_insns else None
                for addr, ic_hex in fmap["ic"].items():
                    try:
                        items.append((addr, int(ic_hex, 16)))
                    except (TypeError, ValueError):
                        continue
                    if remaining is not None and len(items) >= remaining:
                        break
                routed = SD.find_variant_keys(app.schema, [it[1] for it in items])
                n_insns += len(items)
                for (addr, ic), k in zip(items, routed):
                    if k is None:
                        continue
                    counts[k] = counts.get(k, 0) + 1
                    _reservoir(res.setdefault(k, {"corpus": []})["corpus"],
                               counts[k], [kid, addr, f"0x{ic:032x}"])
            if n_cubins % 200 == 0:
                rate = n_insns / max(time.time() - t0, 1e-9)
                print(f"  {n_cubins}/{len(order)} cubins · {n_insns/1e6:.1f}M "
                      f"insns · {len(res)} vks · {rate/1e3:.0f}k insns/s",
                      file=sys.stderr)

        if rowcache_source:
            rc_counts: dict[str, int] = {}
            pend: list[int] = []
            t1 = time.time()

            def _flush() -> None:
                nonlocal n_rc
                routed = SD.find_variant_keys(app.schema, pend)
                for ic, k in zip(pend, routed):
                    if k is None:
                        continue
                    # Bare row-cache encodings survive index rebuilds; kernel-linked rows do not.
                    ent = res.setdefault(k, {"corpus": []})
                    rc_counts[k] = rc_counts.get(k, 0) + 1
                    _reservoir(ent.setdefault("rowcache", []), rc_counts[k],
                               f"0x{ic:032x}")
                n_rc += len(pend)
                pend.clear()

            for ic in _iter_witness_rowcache(rowcache_source):
                pend.append(ic)
                if len(pend) >= 8192:
                    _flush()
                    if n_rc % 2_097_152 == 0:
                        rate = n_rc / max(time.time() - t1, 1e-9)
                        print(f"  rowcache {n_rc/1e6:.1f}M rows · "
                              f"{rate/1e3:.0f}k rows/s", file=sys.stderr)
            if pend:
                _flush()

    try:
        vks_out, certification = _certify_built_witnesses(app,
            res, app.schema, app.arch, app.asm)
    except Exception as exc:
        # An infrastructure failure cannot certify illegality: keep the prior artifact.
        print(f"witness certification failed: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 2
    out_path = out or default_out
    data = {
        "_meta": {
            "generator": "viewer/serve.py --build-witnesses",
            "arch": app.arch,
            "schema": app.schema_path,
            "corpus_index": member.root,
            "rowcache": rowcache_source or None,
            "k_per_vk": k_per_vk,
            "cubins_scanned": n_cubins,
            "insns_routed": n_insns,
            "rowcache_rows": n_rc,
            "vks": len(vks_out),
            "schema_sha256": EV.sha256_file(app.schema_path),
            "nvdisasm_version": nvd.identity().version,
            "nvdisasm_sha256": nvd.identity().sha256,
            "witness_certification": certification,
            "corpus_fingerprint": (
                W.kernel_mapping_fingerprint(member)
                if app.cfg.witnesses else W.corpus_fingerprint(member)
            ),
            "built_unix": int(time.time()),
        },
        "vks": vks_out,
    }
    if workers > 1:
        data["_meta"]["witness_workers"] = workers
    if _witness_skip_pass1(app):
        data["_meta"]["pass1_skipped"] = True
    if n_cubins:
        rootres = app.cubin_root()
        data["_meta"]["cubin_root"] = rootres["root"]
        data["_meta"]["cubin_root_source"] = rootres["source"]
    # mode 0600 under the umask, as mkstemp made it before
    atomic_write_json(out_path, data, separators=(",", ":"), create_mode=0o600)
    print(f"witnesses: {len(vks_out)} vks -> {out_path} "
          f"({os.path.getsize(out_path)/1e6:.1f} MB) · {n_cubins} cubins, "
          f"{n_insns/1e6:.1f}M insns, {n_rc/1e6:.1f}M rowcache rows in "
          f"{time.time()-t0:.0f}s", file=sys.stderr)
    return 0



def _sha256(path: str) -> "str | None":
    import hashlib
    try:
        with open(path, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    except OSError:
        return None


def measured_view(app, arch: str) -> dict:
    """schemas/<arch>/measured.json: the census view bound to schema and census files (`view` null
    without a census)."""
    from viewer.server import measured as M
    dirpath = M.measured_dir(app, arch)
    census = ({f: _sha256(os.path.join(dirpath, f)) for f in M.MEASURED_FILES}
              if dirpath else {})
    return {"_meta": {"producer": "viewer/build.py measured", "arch": arch,
                      "schema_sha256": _sha256(app.arch_paths.get(arch) or ""),
                      "census": census},
            "view": M.census_view(app, arch)}


def ptx_presence_view(app) -> dict:
    """schemas/ptx_presence.json, bound to every arch's ptx_correlation artifact."""
    payload = EV.ptx_presence(app)
    return {"_meta": {"producer": "viewer/build.py ptx-presence",
                      "artifacts": {a: _sha256(p) for a, p in EV.ptx_presence_sources(app)}},
            "view": payload}


def write_view(obj: dict, path: str) -> str:
    """Write a view as canonical JSON (sorted keys, atomic); returns its sha256."""
    body = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    atomic_write_bytes(path, body, fsync=False)     # a view of its inputs, rebuilt by a rerun
    return _sha256(path)


def views_main(app, argv) -> int:
    """`serve.py --build-view {measured,ptx-presence} --out-dir DIR [--arch A ...]` (DIR: a schema
    tree, default the served one)."""
    import argparse
    ap = argparse.ArgumentParser(description="Write the viewer's offline views.")
    ap.add_argument("--build-view", choices=("measured", "ptx-presence"), required=True)
    ap.add_argument("--out-dir", default=app.schemas_dir)
    ap.add_argument("--arch", action="append", default=[])
    a, _rest = ap.parse_known_args(argv)
    if a.build_view == "ptx-presence":
        path = os.path.join(a.out_dir, "ptx_presence.json")
        print(f"{path} {write_view(ptx_presence_view(app), path)}")
        return 0
    for arch in a.arch or sorted(app.arch_paths):
        os.makedirs(os.path.join(a.out_dir, arch), exist_ok=True)
        path = os.path.join(a.out_dir, arch, "measured.json")
        print(f"{path} {write_view(measured_view(app, arch), path)}")
    return 0


def main(app, argv=None) -> int:
    """`serve.py --build-witnesses [flags]` over `app`."""
    import argparse
    ap = argparse.ArgumentParser(
        description="Build the /api/variant_sample witness index "
                    "(vk -> real corpus instances).")
    ap.add_argument("--build-witnesses", action="store_true",
                    required=True)
    ap.add_argument("--k", type=int, default=16,
                    help="witnesses kept per variant key (default 16)")
    ap.add_argument("--max-insns", type=int, default=0,
                    help="bound pass 1 to this many routed instructions "
                         "(0 = the full cubin corpus)")
    ap.add_argument("--rowcache", default="",
                    help="row_cache.bin to gap-fill vks the cubin library "
                         "never exercises (paired .pkl also accepted)")
    ap.add_argument("--out", default="",
                    help="output path (default: witnesses.json beside a "
                         "single-arch member, witnesses.<arch>.json "
                         "beside a grouped member; VIEWER_WITNESSES "
                         "overrides)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--witness-workers", type=int, default=1,
                    help="worker processes for both passes (default 1 = "
                         "the byte-exact serial scan; >1 is deterministic "
                         "for a fixed --seed but a different sample "
                         "stream)")
    a = ap.parse_args(argv)
    return build_witnesses(app, a.k, a.max_insns, a.rowcache, a.out, a.seed,
                          a.witness_workers)
