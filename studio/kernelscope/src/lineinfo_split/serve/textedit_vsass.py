"""Virtual SASS for the text editor: the allocation ladder is kerneltools.vsass_edit's, which kbox's
text-edit runs too; this module adds the advisory occupancy from the artifact's recorded launch
(docs/SASS_EDIT.md)."""
from __future__ import annotations

from typing import Optional, Tuple

from kerneltools.vsass_edit import cuobjdump_regcount as _cuobjdump_regcount
from kerneltools.vsass_edit import preprocess as _preprocess
from kerneltools.vsass_edit import sass_rw_parsers as _sass_rw_parsers


def _artifact_block_threads(workdir: Optional[str], name: Optional[str],
                            function: str) -> Tuple[Optional[int], str]:
    """The remembered block size of ``function`` with its source, or (None, why);
    the store's only kernel stands in for a differently spelled symbol."""
    if not workdir or not name:
        return None, "the caller passed no workdir/name to look one up with"
    try:
        from .launch_spec import functions_view, load_store
        store = functions_view(load_store(workdir, name))
    except Exception as e:
        return None, f"launch-spec store unusable ({type(e).__name__}: {e})"
    if not isinstance(store, dict) or not store:
        return None, ("no launch geometry recorded for this artifact — run "
                      "it once through /api/sassrun with an explicit "
                      "'block', or pass vsass.block_threads")
    entry = store.get(function)
    src = f"launch_spec.json[{function!r}].block"
    if not (isinstance(entry, dict) and "block" in entry):
        cands = [(k, v) for k, v in sorted(store.items())
                 if isinstance(v, dict) and "block" in v]
        if len(cands) == 1:
            entry = cands[0][1]
            src = (f"launch_spec.json[{cands[0][0]!r}].block (the store's "
                   "only kernel; this cubin spells the symbol differently)")
        elif isinstance(store.get("block"), (int, str, list, tuple)):
            # the crossval/harness spec shape ({kernel, grid, block, …})
            entry, src = store, "launch_spec.json .block (harness spec)"
        elif cands:
            return None, (f"no 'block' recorded for {function!r} and the "
                          f"store holds {len(cands)} other kernels "
                          "(ambiguous — pass vsass.block_threads)")
        else:
            return None, f"no 'block' recorded for {function!r}"
    try:
        from .validate import _dim
        bx, by, bz = _dim(entry.get("block"), (0, 0, 0))
    except ValueError as e:
        return None, f"the recorded block dim is unusable: {e}"
    threads = bx * by * bz
    if threads < 1:
        return None, "the recorded block dim is empty"
    return threads, src


def _occupancy_advice(base: str, function: str, before: int, after: int,
                      opts: dict, *, workdir: Optional[str] = None,
                      name: Optional[str] = None) -> dict:
    """Advisory occupancy cost of a regcount raise; never gates. Shared memory
    is not modeled, so blocks_per_sm is an upper bound."""
    from .. import occupancy
    bt = opts.get("block_threads")
    if bt is not None:
        if (isinstance(bt, bool) or not isinstance(bt, int)
                or not 1 <= bt <= 1024):
            return {"unknown": "vsass.block_threads must be an int in "
                               "1..1024 (threads per block)"}
        src = "vsass.block_threads (explicit)"
    else:
        bt, src = _artifact_block_threads(workdir, name, function)
        if bt is None:
            return {"unknown": f"no block dims recorded: {src}"}
    try:
        import kerneltools.sassedit as se
    except ImportError as e:
        return {"unknown": f"kerneltools.sassedit does not import here ({e})",
                "block_threads": bt, "block_threads_source": src}
    from pathlib import Path as _P
    arch = se.sched_arch_for_sm(se.sm_from_cubin(_P(base)))
    if not arch:
        return {"unknown": "the cubin's SM arch is unreadable",
                "block_threads": bt, "block_threads_source": src}
    out = dict(occupancy.advise(arch, before, after, bt))
    out["block_threads"] = bt
    out["block_threads_source"] = src
    return out


def _vsass_preprocess(base: str, function: str, text: str, opts: dict, *,
                      workdir: Optional[str] = None,
                      name: Optional[str] = None):
    """Expand and allocate virtual SASS -> (text, report, wanted regcount) through
    kerneltools.vsass_edit.preprocess. The parsers and the cuobjdump reader are read from this module
    at call time, so a test that patches them here reaches the ladder; workdir/name only enable
    occupancy advice."""
    def occupancy(b, f, before, after, o):
        return _occupancy_advice(b, f, before, after, o, workdir=workdir, name=name)

    return _preprocess(base, function, text, opts, parsers=_sass_rw_parsers,
                       regcount_reader=_cuobjdump_regcount, occupancy=occupancy,
                       tiers=_solver_tiers)


def _solver_tiers(arch: str):
    """``arch``'s R/W tiers loaded through inline SASS's seam (regflow_edge), so a vsass edit and an
    inline-SASS bind in this process read one sass_rw module; its refusal is the ladder's TierError."""
    from kerneltools.vsass_rw import TierError
    from ..inline_sass import regflow_edge as _rf
    from ..inline_sass.errors import InlineSassError
    try:
        _rf.load_rw_tiers(arch)
        return _rf.stall_mods()["sass_rw"]
    except InlineSassError as e:
        raise TierError(e.code, str(e)) from None
