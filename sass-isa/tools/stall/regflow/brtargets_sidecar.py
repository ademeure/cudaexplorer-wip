#!/usr/bin/env python3
"""regflow.brtargets_sidecar — pool-side compiler-proven BRX targets.

Chunk pools carry no cubin, so a function with an indirect branch refuses whole
(``cfg_unresolved``) although ptxas recorded its jump-table targets
(EIATTR_INDIRECT_BRANCH_TARGETS, read by ``regflow.brtargets``). This builds
``chunkNNN.brtargets`` beside ``chunkNNN.pkl`` with each kernel's raw
byte-offset target map; ``program.load_pool`` attaches it.

Kernels match provenance cubins by mangled name, which recurs across builds, so
the builder fails closed: a kernel keeps ``cfg_unresolved`` (the drop counted)
unless it has indirect sites, a provenance cubin's ``.text.<name>`` is
byte-identical to its words, every such cubin yields the same well-formed map,
and the map passes ``Program._resolve_branch_targets`` on the kernel's own
addrs and roots.

The sidecar holds raw maps only, never a CFG, with a words pin
(``program.words_pin``) and a map pin (``program.map_pin``) per kernel, so a
slid, swapped or edited map cannot attach. load_pool attaches a map only when
version, kernel count, names and pins all match, and analysis re-validates it.
Any failure leaves ``branch_targets=None``, the plain refusal.

Build (one heavy pool at a time; sidecars are derived artifacts and live
beside the pool's chunks, never in git), naming the cubins the pool was built
from with --cubin-list FILE or --cubin-root DIR:

    cd sass-isa/tools/stall && PYTHONHASHSEED=0 python3 regflow/brtargets_sidecar.py \
        build --chunk-dir POOL --cubin-root DIR_OF_CUBINS
"""

import argparse
import fnmatch
import glob as _glob
import os
import pickle
import sys

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import artifact_io  # noqa: E402
import sass_rw  # noqa: E402
from rsi_core import plain_pickle  # noqa: E402
from regflow import brtargets  # noqa: E402
from regflow.program import (Program, is_indirect_root,  # noqa: E402
                             brtargets_sidecar_path, map_pin,
                             pool_text_bytes, words_pin,
                             BRT_SIDECAR_VERSION)

VERSION = BRT_SIDECAR_VERSION
_INST_BYTES = 16  # one encoded instruction on every pooled arch
_HINT = ("BRX", "JMX", "JCAL")  # superset of is_indirect_root roots


def _text_sizes(path):
    """{text_section_suffix: sh_size} for one cubin, {} on a parse problem. A
    duplicated ``.text.<name>`` maps to None: its record's section is ambiguous."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return {}
    out = {}
    for nm, _typ, _off, size, _info in brtargets._elf_sections(data):
        if nm.startswith(".text."):
            key = nm[len(".text."):]
            out[key] = None if key in out else size
    return out


def _text_bytes(path, name):
    """The ``.text.<name>`` bytes of one cubin; None when absent, duplicated or unparsable."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    want = ".text." + name
    found = None
    for nm, _typ, off, size, _info in brtargets._elf_sections(data):
        if nm == want:
            if found is not None:
                return None
            if off + size > len(data):
                return None
            found = data[off:off + size]
    return found


def build_index(cubin_paths):
    """Provenance cubins -> {name: [(path, map|None, size)]}; map {} means no
    indirect record, None a malformed one. Every ``.text.<name>`` section is
    indexed, so a record-less sibling that survives the byte pin conflicts
    with a record instead of hiding."""
    index = {}
    for p in cubin_paths:
        funcs = brtargets.load_indirect_targets(p).funcs
        sizes = _text_sizes(p)
        for name in set(funcs) | set(sizes):
            index.setdefault(name, []).append(
                (p, funcs.get(name, {}), sizes.get(name)))
    return index


def _roots_of(texts):
    """Instruction roots via Program._analyze's parse ('?' when unparsable)."""
    out = []
    for t in texts:
        try:
            out.append(sass_rw.parse_inst(t)[2])
        except Exception:
            out.append("?")
    return out


class _KernelView:
    """The insts[i].root + addrs view _resolve_branch_targets needs, without classification."""
    __slots__ = ("insts", "addrs")

    class _Inst:
        __slots__ = ("root",)

        def __init__(self, root):
            self.root = root

    def __init__(self, roots, addrs):
        self.insts = [self._Inst(r) for r in roots]
        self.addrs = list(addrs)


def validate_map(roots, addrs, raw):
    """Program._resolve_branch_targets on a light view -> refusal reason or None."""
    view = _KernelView(roots, addrs)
    _resolved, refusal = Program._resolve_branch_targets(view, raw)
    return refusal


def kernel_map(kernel, index, stats):
    """One kernel -> validated raw map or None; counts into stats."""
    texts = kernel.get("texts") or []
    name = kernel.get("name")
    if not texts or name is None:
        return None
    if not any(h in t for t in texts for h in _HINT):
        return None
    roots = _roots_of(texts)
    if not any(is_indirect_root(r) for r in roots):
        return None
    stats["brx_kernels"] += 1
    cands = index.get(name)
    if not cands:
        stats["drop_unmatched"] += 1
        return None
    stats["matched"] += 1
    # one mangled name recurs across arch builds; only a 16*n-byte section can
    # be this kernel's, which spares the byte pin most sibling reads
    want = _INST_BYTES * len(texts)
    sized = [(p, fmap) for p, fmap, size in cands if size == want]
    if not sized:
        stats["drop_size_mismatch"] += 1
        return None
    # the pool holds the exact encoded words, so a same-named, same-sized
    # function from another build cannot pass the byte pin
    expect = pool_text_bytes(kernel)
    if expect is None:
        stats["drop_no_words"] += 1
        return None
    pinned = [(p, fmap) for p, fmap in sized
              if _text_bytes(p, name) == expect]
    if not pinned:
        stats["drop_byte_mismatch"] += 1
        return None
    if any(fmap is None for _p, fmap in pinned):
        stats["drop_malformed_record"] += 1
        return None
    fmaps = [fmap for _p, fmap in pinned]
    if any(f != fmaps[0] for f in fmaps[1:]):
        stats["drop_conflict"] += 1
        return None
    raw = fmaps[0]
    if not raw:
        stats["drop_no_record"] += 1
        return None
    refusal = validate_map(roots, kernel.get("addrs"), raw)
    if refusal is not None:
        key = "drop_validate_" + refusal
        stats[key] = stats.get(key, 0) + 1
        return None
    stats["kept"] += 1
    return raw


def _sidecar_matches_pool(out_path, pool):
    """True iff the sidecar is current for ``pool``: version, kernel count and
    names match and every stored words pin equals the kernel's fresh pin. A
    pool rebuilt under its sidecar must rebuild it, or BRX resolution
    silently drops at load."""
    try:
        with open(out_path, "rb") as f:
            sc = plain_pickle.loads(f.read())
        names = [k.get("name") if isinstance(k, dict) else None for k in pool]
        if (sc.get("version") != VERSION or sc.get("n") != len(pool)
                or sc.get("names") != names):
            return False
        # a missing or short pins list would make the zip vacuous
        pins = sc.get("pins")
        if not isinstance(pins, list) or len(pins) != len(pool):
            return False
        # v3 map pins must be full-shape and self-consistent, or a --force
        # rebuild would count a sidecar that attaches nothing as current
        mpins = sc.get("mpins")
        maps = sc.get("maps")
        if not isinstance(mpins, list) or len(mpins) != len(pool) \
                or not isinstance(maps, list) or len(maps) != len(pool):
            return False
        for k, pin, m, mp in zip(pool, pins, maps, mpins):
            if pin is None:
                continue
            if (not isinstance(k, dict) or words_pin(k) != pin
                    or not m
                    or mp != map_pin(pin, m, k.get("name"))):
                return False
        return True
    except Exception:
        return False


def build_chunk(pkl_path, index, force=False):
    """One chunk pickle -> its .brtargets sidecar -> stats, or None when a
    current sidecar exists and not ``force``. A stale one rebuilds anyway."""
    out_path = brtargets_sidecar_path(pkl_path)
    if pkl_path.endswith(".gz"):
        import gzip
        with gzip.open(pkl_path, "rb") as stream:
            pool = plain_pickle.loads(stream.read())
    else:
        pool = artifact_io.load_pickle(pkl_path)
    if os.path.exists(out_path) and not force \
            and _sidecar_matches_pool(out_path, pool):
        return None
    stats = {k: 0 for k in (
        "kernels", "brx_kernels", "matched", "kept", "drop_unmatched",
        "drop_malformed_record", "drop_size_mismatch",
        "drop_byte_mismatch", "drop_no_words", "drop_conflict",
        "drop_no_record")}
    names, maps, pins, mpins = [], [], [], []
    for k in pool:
        stats["kernels"] += 1
        names.append(k.get("name") if isinstance(k, dict) else None)
        m = kernel_map(k, index, stats) if isinstance(k, dict) else None
        maps.append(m)
        # the words pin keeps a rebuilt pool from inheriting maps; the map pin
        # binds the map bytes to their kernel, so a slid map self-refuses
        wp = words_pin(k) if m else None
        pins.append(wp)
        mpins.append(map_pin(wp, m, names[-1])
                     if (m and wp is not None) else None)
    blob = {"version": VERSION,
            "tool": "tools/stall/regflow/brtargets_sidecar.py",
            "n": len(pool), "names": names, "maps": maps, "pins": pins,
            "mpins": mpins, "stats": stats}
    artifact_io.dump_pickle_atomic(blob, out_path)
    return stats


def _collect_cubins(lists, roots):
    paths = []
    for lf in lists:
        with open(lf) as f:
            paths.extend(ln.strip() for ln in f if ln.strip())
    for root in roots:
        paths.extend(_glob.glob(os.path.join(root, "**", "*.cubin"),
                                recursive=True))
    return sorted(set(paths))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build sidecars for one chunk pool")
    b.add_argument("--chunk-dir", required=True)
    b.add_argument("--cubin-list", action="append", default=[],
                   help="newline-separated cubin paths (repeatable)")
    b.add_argument("--cubin-root", action="append", default=[],
                   help="directory tree to walk for *.cubin (repeatable)")
    b.add_argument("--glob", default="chunk*.pkl*",
                   help="chunk pickle pattern inside --chunk-dir "
                        "(.pkl and .pkl.gz both match the default)")
    b.add_argument("--force", action="store_true",
                   help="rebuild sidecars that already exist")
    args = ap.parse_args(argv)

    cubins = _collect_cubins(args.cubin_list, args.cubin_root)
    if not cubins:
        raise SystemExit("no provenance cubins (--cubin-list/--cubin-root)")
    index = build_index(cubins)
    sys.stderr.write("[index] %d cubins -> %d names (%d multi-cubin)\n"
                     % (len(cubins), len(index),
                        sum(1 for v in index.values() if len(v) > 1)))
    chunks = sorted(
        p for p in _glob.glob(os.path.join(args.chunk_dir, "*"))
        if fnmatch.fnmatch(os.path.basename(p), args.glob)
        and p.endswith((".pkl", ".pkl.gz", ".pkl.zst")))
    if not chunks:
        raise SystemExit("no chunks matching %r in %s"
                         % (args.glob, args.chunk_dir))
    total = {}
    for p in chunks:
        st = build_chunk(p, index, force=args.force)
        if st is None:
            sys.stderr.write("[skip] %s (sidecar exists)\n"
                             % os.path.basename(p))
            continue
        for k, v in st.items():
            total[k] = total.get(k, 0) + v
        sys.stderr.write("[done] %s  brx=%d matched=%d kept=%d\n"
                         % (os.path.basename(p), st["brx_kernels"],
                            st["matched"], st["kept"]))
    sys.stderr.write("[total] %s\n" % (sorted(total.items()),))
    return 0


if __name__ == "__main__":
    sys.exit(main())
