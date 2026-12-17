"""The scheduler-of-record bridge: sass-isa ``tools/stall/sass_sched``.

What ktime needs from it, loaded read-only from the sass-isa checkout: control-word decode
(``hi_fields``, ``_unpack_lists``), the one import seam to tools/stall with its ctrl-layout
tripwire (``stall_modules``; ``_load_stall_mods`` for the scheduler's three), ``sched_available``
and ``resolve_producer_rows``. The artifact bundle (``$SASS_SCHED_DATA``) is large, so nothing
loads it at import; its check and the Scheduler itself are sass_sched's (``bundle_problem``,
``load``), shared with KernelBox.
"""
from __future__ import annotations

import importlib
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rsi_core import ctrl as _ctrl
from rsi_core import paths as _paths

from . import _extern


# The control-word layout is rsi_core.ctrl's (high-word bits 41..61, ruling C4);
# stall_modules refuses if sass_sched.api's shifts ever disagree.
_API_SHIFTS = (("STALL_SHIFT", "stall"), ("YIELD_SHIFT", "yield"),
               ("WRTDB_SHIFT", "wbar"), ("READB_SHIFT", "rbar"),
               ("WATDB_SHIFT", "wait"))



class SchedUnavailable(RuntimeError):
    """tools/stall (or its artifact bundle) is missing/unloadable."""


# control-field helpers (decoded semantics, matching sassflow/hazards)
def hi_fields(hi: int) -> dict:
    """Decoded control fields of one high word: ``yield`` decoded (1 = yields; raw bit 45 is
    active-low) as in sassflow.decode_ctrl; ``wbar``/``rbar`` None for 7; ``wait`` sorted."""
    f = _ctrl.unpack(hi, hi=True)
    none = _ctrl.BARRIER_NONE
    return {
        "stall": f["stall"],
        "yield": 1 - f["yield"],
        "wbar": None if f["wbar"] == none else f["wbar"],
        "rbar": None if f["rbar"] == none else f["rbar"],
        "wait": [k for k in range(6) if (f["wait"] >> k) & 1],
        "reuse": f["reuse"],
    }


# engine loading (read-only, in-process, cached, lazy)
def stall_tools_dir(root: Optional[str] = None) -> str:
    """``<root>/tools/stall``, else the resolved stall dir (``SASS_ISA_STALL``, then the sass-isa
    root's); ``_extern.Unresolved`` when nothing proves itself."""
    if root:
        return os.path.join(root, "tools", "stall")
    return _extern.stall_dir()


def sched_data_dir() -> str:
    return _paths.sched_data_dir()


def sched_available(root: Optional[str] = None) -> Tuple[bool, str]:
    """(available, why_not): the checkout's sass_sched, and its bundle check
    (sass_sched.bundle_problem, read from the engine's own file list) on ``$SASS_SCHED_DATA``."""
    try:
        d = stall_tools_dir(root)
    except _extern.Unresolved as e:
        return False, str(e)
    if not os.path.isfile(os.path.join(d, "sass_sched", "api.py")):
        return False, ("sass-isa tools/stall/sass_sched not found at %s "
                       "(set SASS_ISA_ROOT)" % d)
    try:
        why = stall_modules("sass_sched", root=root)["sass_sched"].bundle_problem(sched_data_dir())
    except SchedUnavailable as e:
        why = str(e)
    return why is None, why or ""


def _ctrl_layout_mismatches(api) -> List[str]:
    """Mismatches between sass_sched.api's high-word shifts and rsi_core.ctrl (empty: agree)."""
    out = []
    for name, field in _API_SHIFTS:
        want = _ctrl.CTRL_FIELDS[field][0] - _ctrl.HI_SHIFT
        got = getattr(api, name, None)
        if got != want:
            out.append("sass_sched.api.%s = %r != rsi_core.ctrl %r"
                       % (name, got, want))
    return out


#: sass_sched's own modules by their short names
_SCHED_PARTS = {"cfg": "sass_sched.cfg", "retaddr": "sass_sched.retaddr",
                "api": "sass_sched.api", "barriers": "sass_sched.barriers"}
#: every name stall_modules imports: a ceiling that only falls (catalogue 12.13), since each is a
#: scheduler internal a refactor can break unseen. A new need goes through a sass_sched name.
DECLARED = frozenset({
    "analyze_deps", "api", "barrier_rules", "barriers", "cfg", "extract_dataset", "hardware_timing",
    "mine_floors_strict", "predict_stall", "regflow.brtargets", "regflow.budget", "regflow.liveness",
    "regflow.program", "regflow.rename", "regflow.syscall", "retaddr", "sass_rw", "sass_sched",
    "sass_sched.cfg", "sass_sched.junction", "sass_sched.retaddr", "silicon_rules", "stall_laws", "verify_barriers",
    "verify_schedule"})
#: (checkout, dotted name) -> module: the one memo of KernelScope's imports from tools/stall
_STALL_MODS: Dict[Tuple[str, str], Any] = {}
#: the env rsi_core.paths resolves tools/stall from (its walk starts at its own, fixed location),
#: so a resolution is memoized on their values and the cwd a relative one resolves against:
#: per-row callers pay a dict lookup, not the walk
_RESOLVE_ENV = ("SASS_ISA_STALL", "SASS_ISA_TOOLS") + _paths.UNITS["sass-isa"].env
_DIRS: Dict[tuple, str] = {}


def stall_modules(*names: str, root: Optional[str] = None,
                  unavailable=SchedUnavailable) -> Dict[str, Any]:
    """{name: module}, imported read-only from the resolved tools/stall checkout (``root``'s when
    given) and proven to come from there. A dotted name imports its package through the seam first;
    ``cfg``, ``retaddr``, ``api`` and ``barriers`` name sass_sched's. The one seam to the solver for
    ktime, inline SASS and this bridge: a missing checkout or module, a stray copy earlier on
    sys.path or a control-word layout drift raises ``unavailable``, and a name outside DECLARED
    raises ValueError."""
    undeclared = sorted(set(names) - DECLARED)
    if undeclared:
        raise ValueError(f"stall_modules: {undeclared} not in schedule.DECLARED; reach the "
                         "scheduler through a sass_sched name instead")
    sig = (root, os.getcwd()) + tuple(os.environ.get(n) for n in _RESOLVE_ENV)
    d = _DIRS.get(sig)
    if d is None:
        try:
            d = stall_tools_dir(root)
        except _extern.Unresolved as e:
            raise unavailable(str(e)) from e
        if not os.path.isdir(d):
            raise unavailable(f"tools/stall dir {d!r} does not exist")
        _DIRS[sig] = d
    out: Dict[str, Any] = {}
    for name in names:
        dotted = _SCHED_PARTS.get(name, name)
        mod = _STALL_MODS.get((d, dotted))
        if mod is None:
            mod = _import(d, dotted, unavailable)
            _STALL_MODS[(d, dotted)] = mod
        out[name] = mod
    return out


def _import(d: str, dotted: str, unavailable):
    top, _, sub = dotted.partition(".")
    with _extern.no_bytecode():
        mod = _extern.import_from_tools(d, top, unavailable)
        # Layout tripwire: a shift disagreement would silently corrupt every rewritten control
        # word; an engine without the one loader is too old to share. A sass_sched without
        # ``api`` is not checked.
        api = getattr(mod, "api", None) if top == "sass_sched" else None
        bad = _ctrl_layout_mismatches(api) if api is not None else []
        if bad:
            raise unavailable("control-word bit-layout drift between rsi_core.ctrl and "
                              "sass_sched (%s): %s" % (d, "; ".join(bad)))
        if api is not None and not hasattr(mod, "load"):
            raise unavailable(f"the sass_sched at {d} predates sass_sched.load (the one "
                              "scheduler loader): update that sass-isa checkout")
        if not sub:
            return mod
        try:
            mod = importlib.import_module(dotted)
        except Exception as e:                    # noqa: BLE001
            raise unavailable(f"could not import {dotted!r} from {d}: {e}") from e
    f = os.path.abspath(getattr(mod, "__file__", "") or "")
    if not _extern.file_under(f, d):
        raise unavailable(f"module {dotted!r} resolved to {f!r}, not the requested checkout {d}")
    return mod


def _load_stall_mods(root: Optional[str] = None) -> dict:
    """extract_dataset / verify_barriers / sass_sched from the read-only checkout, once its bundle
    checks out, as a fresh record ({"dir", name: module}). Raises SchedUnavailable."""
    ok, why = sched_available(root)
    if not ok:
        raise SchedUnavailable(why)
    rec = stall_modules("extract_dataset", "verify_barriers", "sass_sched", root=root)
    rec["dir"] = stall_tools_dir(root)
    return rec


# producer-row resolution (ktime reads these)
def _unpack_lists(his: Sequence[int]):
    """(stalls, raw yields, wbars, rbars, waits) of these HIGH words."""
    return tuple([_ctrl.get(h, f, hi=True) for h in his]
                 for f in ("stall", "yield", "wbar", "rbar", "wait"))


def resolve_producer_rows(texts, addrs, stalls, wrs, rds, metas, fsigs,
                          branches=frozenset(), tgt_re=None
                          ) -> Dict[tuple, tuple]:
    """(kind, consumer_addr, reg) -> (producer_addr, producer_sig, spacing).

    Replays ``verify_schedule.verify_kernel``'s old linear dependency bookkeeping (row order, one
    last-writer/reader slot, CALL/RET barrier clear, wrtdb/readb==7 gating, single-block
    backward-edge loop scan) minus floor lookups. The engine now walks paths and may pair
    producers this does not list (D100/D101); ktime's check 3 relies only on what the gating
    guarantees: each recorded pair has a barrier-free producer. A triple names at most one
    producer by construction, so nothing is guessed.

    ``metas[i]``: the engine's ``classify_cached`` tuple; ``fsigs[i]``: its ``full_sig``;
    ``wrs``/``rds``: raw 3-bit fields (7 = none); ``branches`` / ``tgt_re``: branch roots and
    target regex (no loop scan without them)."""
    n = len(texts)
    res: Dict[tuple, tuple] = {}
    # straight line (mirrors the linear walk)
    t = 0
    last_w: Dict[str, tuple] = {}     # reg -> (time, row, wrtdb)
    last_r: Dict[str, tuple] = {}     # reg -> (time, row, readb)
    for i in range(n):
        reads, writes, _sk, _root, barrier = metas[i]
        for r in reads:
            lw = last_w.get(r)
            if lw is not None and lw[2] == 7:
                res[("raw", addrs[i], r)] = (addrs[lw[1]], fsigs[lw[1]],
                                             t - lw[0])
        for r in writes:
            lw = last_w.get(r)
            if lw is not None and lw[2] == 7:
                res[("waw", addrs[i], r)] = (addrs[lw[1]], fsigs[lw[1]],
                                             t - lw[0])
            lr = last_r.get(r)
            if lr is not None and lr[2] == 7:
                res[("war", addrs[i], r)] = (addrs[lr[1]], fsigs[lr[1]],
                                             t - lr[0])
        if barrier:
            last_w.clear()
            last_r.clear()
        for r in writes:
            last_w[r] = (t, i, wrs[i])
            # an R2P / UR2UP whole-bank read (D58) orders no later writer: textual reads only
        for r in getattr(reads, "war", reads):
            last_r[r] = (t, i, rds[i])
        t += stalls[i]
    # loop-carried RAW across single-block backward edges
    if branches and tgt_re is not None:
        addr_to_idx = {a: i for i, a in enumerate(addrs)}
        for b in range(n):
            if metas[b][3] not in branches:
                continue
            m = tgt_re.search(texts[b])
            if not m:
                continue
            h0 = addr_to_idx.get(int(m.group(1), 16))
            if h0 is None or h0 >= b or (b - h0) > 400:
                continue
            ok = True
            for x in range(h0, b + 1):
                rt = metas[x][3]
                if rt in ("CALL", "RET", "EXIT", "BAR", "BSYNC", "WARPSYNC"):
                    ok = False
                    break
                if rt in branches and x != b:
                    ok = False
                    break
            if not ok:
                continue
            tp = {}
            cum = 0
            for x in range(h0, b + 1):
                tp[x] = cum
                cum += stalls[x]
            t_loop = cum
            lw2: Dict[str, int] = {}
            for x in range(h0, b + 1):
                rd_, wr_ = metas[x][0], metas[x][1]
                for r in rd_:
                    if r in lw2:
                        continue          # same-iteration dep (linear above)
                    cw = None
                    for x2 in range(b, x, -1):
                        if r in metas[x2][1]:
                            cw = x2
                            break
                    if cw is not None and wrs[cw] == 7:
                        res[("raw-loop", addrs[x], r)] = (
                            addrs[cw], fsigs[cw], tp[x] + t_loop - tp[cw])
                for r in wr_:
                    lw2[r] = x
    return res


# cubin parse
def _parse_kernel(mods, path: str, function: str):
    """extract_dataset.parse_cubin -> the one kernel dict, or (None, why)."""
    try:
        _, kernels, err = mods["extract_dataset"].parse_cubin(path)
    except Exception as e:
        return None, "extract_dataset.parse_cubin raised %s: %s" % (
            type(e).__name__, e)
    if err:
        return None, "extract_dataset disassembly failed: %s" % err
    for k in kernels:
        if k.get("name") == function:
            return k, None
    return None, "function %r not found by extract_dataset (has: %s)" % (
        function, sorted(k.get("name") for k in kernels))
