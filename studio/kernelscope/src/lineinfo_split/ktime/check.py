"""``ktime {check: true}``: every blocker at once.

A field session on a 10K-row megakernel found ktime's blockers one per 3-8 minute build,
yet nearly all are static facts of the cubin and the deployment. This reads them in one CPU
pass, with no shard build and no GPU, and never stops at the first. Every check reuses what
the real run runs: the planner's liveness for opaque rows and registers,
``plan.function_facts``' structural blockers, ``pristine.census`` for ptxas's own schedule,
``model.ring_layout``, the KernelBox capability list, ``runner``'s dispatch refusals and
readback floor, ``direct.size_record`` for direct capture, and the planner itself under a
time budget.

Rows are named as ``sass_deps`` takes them (``idx``, 0-based, and ``pc``) with source lines
from the line table; never a shard row. ``ok``: no certain blocker (``severity:
"refuses"``). ``may_refuse``: a known cause that depends on the build; ``warns``: refuses
nothing but loses data (a firing log short of what a warps range buys).
"""
from __future__ import annotations

import math
import os
import statistics
import tempfile
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..sasstext import own_ret_base
from .model import LATENCY_DEFAULT, KtimeError
from .preflight import clock_spare, clocks_fit, is_probe_ruled_out, loop_points, probe_words

__all__ = ["run_check", "readback_floor", "gate_share", "budget_bytes",
           "budget_count", "budget_refusal", "at_plan_refusal", "preplan_refusal",
           "plan_shares", "build_shares", "run_budget", "SCHEMA", "BUILD_S_PER_ROW_SHARD",
           "BUILD_BASE_S",
           "PLAN_BUDGET_S", "CHECK_TARGET_S", "PLAN_MIN_S", "estimate", "outputs_room"]

SCHEMA = "ktime_check@1"

# Seconds one shard's build batch takes per kernel row (the estimate's one constant). On a
# ~10,240-row sm_100a megakernel a shard built in ~454-470 s, 0.046 s a row; small kernels pay
# a fixed ~12 s a batch instead, so read the estimate as an order of magnitude.
BUILD_S_PER_ROW_SHARD = 0.046
# The fixed cost of one shard batch, the floor a small kernel pays.
BUILD_BASE_S = 12.0
# The whole check's target in seconds from the op's start (launch resolution included): the
# planner gets what is left if at least PLAN_MIN_S, and what it cannot finish is a ``cut``
# entry with a lower-bound estimate. The serve's hard limit sits well past it.
CHECK_TARGET_S = 60.0
PLAN_MIN_S = 10.0
# The census's share of the target for the waiver's verdicts (at least CENSUS_MIN_S).
CENSUS_SHARE = 0.35
CENSUS_MIN_S = 3.0
# The planner's cost per (row x point), for the estimate's words only (it stops on its own
# budget): 1006 points on ~10,240 rows planned in ~30 s.
PLAN_S_PER_ROW_POINT = 3e-6
PLAN_BUDGET_S = CHECK_TARGET_S
# Rows a blocker names in full (the rest are counted) and example sites per register class.
ROWS_NAMED = 24
SITES_NAMED = 6

_WAIT_KINDS = ("sb_wait", "mbar_wait", "bar")
_MARK_KINDS = ("mark", "bracket", "sass_block")
_REGION_KINDS = ("region",)
_CF_ROOTS = ("BRX", "BRXU", "JMX", "JMXU", "CALL", "RET")



class _Rows:
    """``{pc, idx, text, source, chain}`` for rows of the original function, with one
    line-table read for every pc named. ``line_of(file, line)`` maps a line-table line to the
    user's own (None where it cannot say)."""

    def __init__(self, cubin: bytes, function: str, texts: Sequence[str],
                 addrs: Sequence[int], workdir: Optional[str] = None,
                 line_of=None):
        self.cubin, self.function = cubin, function
        self.texts, self.addrs = list(texts), [int(a) for a in addrs]
        self.idx_of = {a: i for i, a in enumerate(self.addrs)}
        self.workdir = workdir
        self.line_of = line_of
        self._want: set = set()
        self._where: Dict[int, Any] = {}

    def row(self, idx: int) -> dict:
        idx = int(idx)
        self._want.add(self.addrs[idx])
        return {"idx": idx, "pc": f"0x{self.addrs[idx]:x}",
                "text": " ".join(str(self.texts[idx]).split()).rstrip(";")}

    def resolve(self, blockers: List[dict], extra: Sequence[dict] = ()) -> None:
        """Fill ``source`` / ``chain`` on every row record (one nvdisasm), and ``file`` /
        ``line``: the row's place in the user's own files (``where.user_site``: a row inlined
        from a CUDA header sits at its call site, with the header in ``inlined_from``)."""
        from . import where as _where
        if self._want:
            self._where = _where.source_map(self.cubin, self.function,
                                            sorted(self._want), self.workdir,
                                            file_key=getattr(self.line_of, "file_key", None))
        named = [r for b in blockers for k in ("rows", "landing_bound_bsync", "landings")
                 for r in b.get(k, ())]
        for rec in named + list(extra):
            w = self._where.get(int(rec["pc"], 16)) if isinstance(rec.get("pc"), str) else None
            if w is not None:
                shown, unmapped = _where.at_user_lines(w, self.line_of)
                rec["source"] = _where.words(shown)
                rec["chain"] = [list(x) for x in shown.chain]
                site = _where.user_site(w, self.line_of)
                if site is not None:
                    rec["file"] = site.file
                    # a line the user's files do not place is the split copy's, never "line"
                    if site.line is not None:
                        rec["line"] = site.line
                    elif site.table_line is not None:
                        rec["split_line"] = site.table_line
                    if site.inlined_from:
                        rec["inlined_from"] = dict(site.inlined_from)
                if shown != w or unmapped:
                    # the compiled copy's own number: its words say so beside the author's
                    rec["line_table"] = _where.words(w) + _where.LINE_TABLE_LABEL


def _blocker(cls: str, code: str, severity: str, rows: List[dict], why: str,
             fix: str, **extra) -> dict:
    if is_probe_ruled_out():
        # an engine refusal's words may end on a probe pointer, which is untrue where
        # probe mode is known not to serve the request (the serve's
        # ktime_refusals._refusal_rows drops it from a refusal the same way). With the flag off,
        # check keeps the engine's words, even where probe cannot run.
        why = probe_words(why)
    n = len(rows)
    out = {"class": cls, "code": code, "severity": severity,
           "n_rows": n, "rows": rows[:ROWS_NAMED], "why": why, "fix": fix}
    if n > ROWS_NAMED:
        out["rows_omitted"] = n - ROWS_NAMED
    out.update(extra)
    return out



def _dispatch_blockers(args_spec, meta, gpu_state) -> List[dict]:
    from . import runner
    names = [m.get("name") for m in meta or () if isinstance(m, dict)] or None
    out = []
    for err in (runner.buffer_cap_refusal(args_spec, gpu_state=gpu_state),
                runner.kernel_params_cap_refusal(args_spec),
                runner.expand_refusal(args_spec, names=names)):
        if err is None:
            continue
        fix = ("a constant fill (timing does not depend on the data): the plan's "
               "[inputs] fill a constant, or a fill the worker builds"
               if err.code == "ktime_dispatch_expand" else
               "see why: it names the fix")
        out.append(_blocker("dispatch", err.code, "refuses", [], str(err), fix,
                            detail=err.detail))
    return out


def _gate_layout(args_spec, shards: int, arch: str, gpu_state):
    """``(gated, layout, pre_launch)``: ``runner.run_build``'s dispatch of ``shards`` cubins
    with no clock buffer: the numeric gate's share of the read-back budget."""
    from . import gpu_state as gpu_state_mod
    from . import runner
    gstate = gpu_state_mod.validate(gpu_state)
    pre = gpu_state_mod.pre_launch(gstate, arch) if gstate.on else None
    gated = runner.gated_args(args_spec)
    warm = runner.discarded_args(gated)

    def layout(checked):
        runs = [(b"", "", {}, list(checked)), (b"", "", {}, list(gated))]
        for _k in range(max(1, int(shards))):
            runs.append((b"", "", {}, list(warm)))
            runs.append((b"", "", {}, list(checked)))
        return runs
    return gated, layout, pre


def _outputs_by_launch(args_spec, *, arch: str, gpu_state=None,
                       readback_bytes: Optional[int] = None, whole: bool = False) -> List[int]:
    """``[base, step]``: the bytes the numeric gate's outputs take in a dispatch of n
    instrumented launches, base + n * step, in the runs ``runner.CaptureBatch.runs`` lays out
    (``_gate_layout``'s, lean, as ``runner.checked_args`` falls back to) and counted as the
    dispatch counts them (``mcp_exec.spec_inline_bytes``). The base launch, its warm-up and
    the timed launch (a warm-up's args, ``runner._timed_launch``) are in base; each
    instrumented launch, the duration control's too, adds its warm-up and its measured run.
    Those two also carry the record and perhaps the drain's buffers, which can take a run past
    ``mcp_exec.AUTO_WHOLE_BYTES``, where a bounded-return worker reads a head inline instead of
    as a head return, so each is counted in the form that reads more. The ring drain sizes its
    buffers beside them (fix A). ``whole``: every output read whole (``runner.gated_args``,
    the form the gate checks most in), beside which the clock buffers share the ceiling
    (``preflight.clock_spare``). ``args_spec`` None is a kernel of no buffer, as
    ``budget_count`` reads it."""
    from .. import abi as _abi
    from .. import mcp_exec
    from . import runner
    gated, layout, pre = _gate_layout(list(args_spec or ()), 1, arch, gpu_state)
    base_warm, base_run, warm, measured = layout(gated if whole else runner.lean_args(gated))

    def most(run):
        return max(mcp_exec.spec_inline_bytes(run[3], readback_storage=storage,
                                              pre_launch=pre)
                   for storage in ("auto", "selected"))
    with _abi.readback_budget(readback_bytes):
        base = runner.dispatch_readback_bytes([base_warm, base_run, warm], pre)
        step = most(warm) + most(measured)
    return [int(base), int(step)]


def budget_bytes(readback_bytes: Optional[int] = None) -> int:
    """The request's ``readback_bytes``, else the env's budget."""
    from .. import abi as _abi
    from . import runner
    with _abi.readback_budget(readback_bytes):
        return int(runner.readback_budget_bytes())


def gate_share(args_spec, shards: int, *, arch: str, gpu_state=None,
               readback_bytes: Optional[int] = None) -> dict:
    """The outputs' share of the read-back budget: what the numeric gate's launches read back
    without the clock buffer (``runner.dispatch_readback_bytes``), whole when that fits,
    else at ``runner.lean_args``."""
    from .. import abi as _abi
    from . import runner
    gated, layout, pre = _gate_layout(args_spec, shards, arch, gpu_state)
    with _abi.readback_budget(readback_bytes):
        budget = int(runner.readback_budget_bytes())
        whole = int(runner.dispatch_readback_bytes(layout(gated), pre))
        if whole <= budget:
            return {"bytes": whole, "read": "whole", "launches": len(layout(gated))}
        lean = int(runner.dispatch_readback_bytes(layout(runner.lean_args(gated)), pre))
        return {"bytes": lean, "read": "lean", "whole_bytes": whole,
                "launches": len(layout(gated))}


def readback_floor(args_spec, shards: int, *, arch: str, gpu_state=None,
                   readback_bytes: Optional[int] = None) -> Optional[KtimeError]:
    """The ``ktime_no_budget`` refusal a run of ``shards`` cubins would meet at dispatch,
    known before any build: every launch reads the outputs back, a toleranced output whole
    (``runner.checked_args`` on an empty clock buffer, so a floor). None when it fits."""
    from .. import abi as _abi
    from . import runner
    gated, layout, pre = _gate_layout(args_spec, shards, arch, gpu_state)
    with _abi.readback_budget(readback_bytes):
        try:
            runner.checked_args(gated, layout, pre)
        except KtimeError as e:
            if e.code == "ktime_no_budget":
                return KtimeError(e.code, f"{e} (known before any build: "
                                  f"{max(1, int(shards))} instrumented cubin(s) "
                                  "planned)", dict(e.detail or {}, shards=int(shards)))
            raise
    return None



def _decode(cubin: bytes, function: str, arch: str, blockers: List[dict]):
    """``(rows, facts, masked)``: facts with every structural blocker recorded, never raised.
    sass_rw's ruleless opcodes are read as NOP (``masked``) so later checks still answer."""
    from . import plan as plan_mod
    with tempfile.TemporaryDirectory(prefix="ktime-check-") as d:
        path = os.path.join(d, "check.cubin")
        with open(path, "wb") as fh:
            fh.write(cubin)
        try:
            # The planner's own cached read, which the plan this check runs next reuses.
            return None, plan_mod.cached_pristine_facts(
                path, function, arch=arch, cubin_bytes=cubin), {}
        except KtimeError:
            pass  # a structural refusal: every blocker, leniently, below
        rows = plan_mod.function_rows(path, function)
        kw = dict(arch=arch, where_cubin=cubin, restore_calls=True,  # as pristine_facts asks
                  syscall_offsets=plan_mod.cubin_syscall_offsets(path, rows.name),
                  branch_targets=plan_mod.cubin_indirect_targets(path, rows.name))
    structural: List[dict] = []
    masked: Dict[int, str] = {}
    try:
        facts = plan_mod.function_facts(rows, blockers_out=structural, **kw)
    except KtimeError as e:
        opcodes = list((e.detail or {}).get("opcodes") or ())
        if e.code != "ktime_liveness_poisoned" or not opcodes:
            raise
        flow = rows.regflow_texts()
        masked = {i: flow[i] for i, t in enumerate(rows.texts)
                  if _root(t) in opcodes or _opcode(t) in opcodes}
        blockers.append(("opaque_rw", e, sorted(masked)))
        texts = list(rows.texts)
        for i in masked:
            texts[i] = "NOP ;"
        rows = replace(rows, texts=texts)
        structural = []
        facts = plan_mod.function_facts(rows, blockers_out=structural, **kw)
    for r in structural:
        blockers.append(("structural", r, None))
    return rows, facts, masked


def _control_flow_blockers(texts: Sequence[str], R: _Rows, blockers: List[dict],
                           facts_out: dict, hinge_of=None, landings=None) -> None:
    """The jump tables (BRX) and helper calls (CALL, RET) a structural blocker has not named
    already, each a may_refuse blocker with its rows; ``facts.control_flow`` counts them.
    ``hinge_of()``: the landing-bound BSYNC rows; ``landings``: {BRX row: target rows}, the
    tables' compiler-proven landings, named with their lines too."""
    from . import plan as plan_mod
    named = {r["idx"] for b in blockers if b["class"] == "control_flow"
             for r in b["rows"]}
    by_root: Dict[str, List[int]] = {}
    for i, t_ in enumerate(texts):
        root = _root(t_)
        if root in _CF_ROOTS and i not in named:
            by_root.setdefault(root, []).append(i)
    brx = [i for k in ("BRX", "BRXU", "JMX", "JMXU") for i in by_root.get(k, ())]
    if brx:
        # BSYNCs pairing with their BSSY only through jump-table landings: a fill that does
        # not carry the landings gives up on exactly these.
        hinge = hinge_of() if hinge_of is not None else []
        lands = sorted({int(t) for i in brx for t in (landings or {}).get(i, ())})
        blockers.append(_blocker(
            "control_flow", "jump_table", "may_refuse", [R.row(i) for i in sorted(brx)],
            f"{len(brx)} jump table(s) (BRX) with compiler-proven targets: ktime "
            "follows them, but the scheduler of record's CFG engine has fallen back "
            "on such functions (its fill then cannot honour ktime's pinned words and "
            "the build refuses ktime_sched_verify, 'the CFG engine fell back: cfg "
            "walk gave up in lint: transfer-unresolved at ... BSYNC'), and they slow "
            "every shard build"
            + (f"; {len(hinge)} BSYNC row(s) here reconverge only through the "
               "tables' landings (landing_bound_bsync)" if hinge else ""),
            plan_mod.JUMP_TABLE_ADVICE,
            **({"landing_bound_bsync": [R.row(i) for i in hinge[:ROWS_NAMED]],
                "n_landing_bound_bsync": len(hinge)} if hinge else {}),
            **({"landings": [R.row(i) for i in lands[:ROWS_NAMED]],
                "n_landings": len(lands)} if lands else {})))
    calls = sorted(by_root.get("CALL", []) + by_root.get("RET", []))
    if calls:
        blockers.append(_blocker(
            "control_flow", "call_ret", "may_refuse", [R.row(i) for i in calls],
            f"{len(by_root.get('CALL', []))} CALL and {len(by_root.get('RET', []))} "
            "RET row(s): a helper the plan follows (an integer or FP64 divide's slow "
            "path), whose return address every shard re-bakes"
            + ("; with a jump table beside it the scheduler's CFG engine has fallen back"
               if brx else ""),
            "a build without the helper (an integer divide by a power of two or a "
            "constant, a float reciprocal) has no call"))
    facts_out["control_flow"] = {k: len(v) for k, v in sorted(by_root.items())}


# What the fast check leaves to check: "full", each with what it would have said.
_FAST_CUTS = (
    ("structure", "the function's structural refusals (a jump table whose targets are not "
                  "proven, CALL.ABS, a return address to restore, no EXIT, opcodes the "
                  "liveness does not know, rows with no 128-bit encoding)"),
    ("registers", "the free registers at each site and the register wall need the "
                  "function's liveness"),
    ("budgets", "whether a loops ring or a direct record fits needs the points the "
                "planner finds"),
    ("census", "ptxas's own schedule as the scheduler of record judges it"),
    ("plan", "the planner's homes, shard count and build estimate"))


def _fast_scan(cubin: bytes, function: str, planning: dict, blockers: List[dict],
               facts_out: dict, timings: Dict[str, float], cut: List[dict], notes: List[str],
               workdir: Optional[str], line_of) -> None:
    """``ktime {check: true}``'s fast pass: one decode of the function's rows (no liveness,
    census or planner, each seconds a 10K-row kernel), its jump tables and calls with their
    C++ lines, and the register headroom the declaration and the block give. A row-scale
    timing: ~2 s where the full check took ~60 s on 17K rows."""
    from . import plan as plan_mod
    arch = planning["arch"]
    try:
        plan_mod._check_arch(arch, [])
    except KtimeError as e:
        blockers.append(_blocker("decode", e.code, "refuses", [], str(e),
                                 "build the cubin for one of the fleet's arches",
                                 detail=e.detail))
        return
    if planning.get("capture_mode") == "counters":
        # the one counters refusal the request alone decides (D22), which another capture_mode
        # cures (_suggest); the per-point ones need the planner, which check "full" runs
        from . import counters
        try:
            counters.validate_arch(arch)
        except KtimeError as e:
            blockers.append(_blocker("plan", e.code, "refuses", [], str(e),
                                     counters.FIXES[counters.NOT_ON_ARCH], detail=e.detail))
    t = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="ktime-check-") as d:
            path = os.path.join(d, "check.cubin")
            with open(path, "wb") as fh:
                fh.write(cubin)
            rows = plan_mod.function_rows(path, function)
    except KtimeError as e:
        blockers.append(_blocker("decode", e.code, "refuses", [], str(e), "see why",
                                 detail=e.detail))
        return
    except Exception as e:  # noqa: BLE001
        blockers.append(_blocker("decode", "ktime_decode", "refuses", [],
                                 f"the function could not be decoded "
                                 f"({type(e).__name__}: {e})",
                                 "rebuild the cubin; check the function name"))
        return
    timings["decode"] = round(time.monotonic() - t, 2)
    R = _Rows(cubin, rows.name, rows.texts, rows.addrs, workdir, line_of=line_of)
    facts_out.update(rows=len(rows.texts), regcount=rows.regcount, symbol=rows.name)
    _control_flow_blockers(rows.texts, R, blockers, facts_out)
    threads = math.prod(int(d) for d in (list(planning.get("block") or (0,)) + [1, 1])[:3])
    facts_out["registers"] = {
        "declared": rows.regcount,
        "headroom": _headroom(rows.regcount, None, {}, threads, arch),
        "unknown": 'the free registers at each site: check: "full" reads the liveness'}
    t = time.monotonic()
    R.resolve(blockers)
    timings["lines"] = round(time.monotonic() - t, 2)
    for name, what in _FAST_CUTS:
        cut.append({"check": name, "why": f'{what}; check: "full" runs it (the whole full '
                                          f'check takes about '
                                          f'{_full_check_s(len(rows.texts)):.0f} s at '
                                          f'{len(rows.texts)} rows, cold)'})
    notes.append('the fast check: the blockers one decode of the rows shows (the arch, jump '
                 'tables, calls, shared memory, the read-back budget of the outputs, the '
                 'dispatch); "cut" names what it leaves to check: "full", so ok here is not '
                 'yet a promise that the run builds')


# The full check's seconds per kernel row, cold (17,280 rows took 59 s on the host)
FULL_CHECK_S_PER_ROW = 0.0035


def _full_check_s(rows: int) -> float:
    return max(5.0, FULL_CHECK_S_PER_ROW * int(rows))


def _landing_bound_bsyncs(facts) -> List[int]:
    """BSYNC rows the CFG pairs with their BSSY only when jump-table landings are known; []
    when unreadable."""
    from . import plan as plan_mod
    try:
        cfgm = plan_mod.cfg_module()
        args = (own_ret_base(facts.texts, facts.addrs, facts.function), list(facts.addrs),
                list(facts.metas))
        without = cfgm.unknown_transfers(*args, landings=None)
        with_ = cfgm.unknown_transfers(*args, landings=dict(facts.brx_targets) or None)
        return sorted(set(without.bsync) - set(with_.bsync))
    except Exception:  # noqa: BLE001
        return []


def _opcode(text: str) -> str:
    t = str(text or "").strip()
    if t.startswith("@"):
        t = t.split(None, 1)[1] if " " in t else ""
    return t.split(None, 1)[0].rstrip(";") if t else ""


def _root(text: str) -> str:
    """The root as every classifier reads it (a never-taken control row reads NOP)."""
    from ..sasstext import base_opcode
    return base_opcode(str(text or ""))


def _liveness(facts, arch: str):
    """``(liveness, opaque rows, trust errors)``: FunctionLiveness with every trust refusal
    and poisoned row recorded instead of raised; None when it cannot be built."""
    from . import liveness as liveness_mod
    from ..inline_sass import regflow_edge as _rfe

    class _Lenient(liveness_mod.FunctionLiveness):
        def _check_trustworthy(self):  # noqa: D401
            self.trust_errors = []
            try:
                super()._check_trustworthy()
            except KtimeError as e:
                self.trust_errors.append(e)
            try:
                self.opaque_rows = list(_rfe.opaque_reachable(
                    self.program, self.cfg, [self.cfg.block_of[0]]))
            except Exception:  # noqa: BLE001
                self.opaque_rows = []
            if not hasattr(self, "exit_rows"):
                self.exit_rows = [i for i, x in enumerate(self.program.insts)
                                  if x.root in ("EXIT", "KILL")]
    try:
        lv = _Lenient(facts.texts, facts.addrs, arch=arch, regcount=facts.regcount,
                      function=facts.function, his=facts.his,
                      branch_targets=facts.branch_target_rows(),
                      abi_calls=tuple(getattr(facts, "syscalls", None) or ()),
                      ics=getattr(facts, "ics", None),
                      labels=getattr(facts, "labels", None),
                      indirect_targets=getattr(facts, "brx_targets", None) or None)
    except KtimeError as e:
        return None, [], [e]
    return lv, list(lv.opaque_rows), list(lv.trust_errors)


def _stats(values: List[int]) -> dict:
    if not values:
        return {"min": None, "median": None, "max": None, "zero": 0}
    return {"min": min(values), "median": int(statistics.median(values)),
            "max": max(values), "zero": sum(1 for v in values if v == 0)}


def _free_counts(lv, row: int) -> Dict[str, int]:
    return {k: len(lv.free_to_exit(k, row)) for k in ("R", "UR", "P", "UP")}


def _register_facts(lv, facts, points, R: _Rows, direct_ur: bool = False,
                    threads: int = 0, arch: str = "") -> dict:
    """Free registers per site class at the declared count: what a stamp could live in to the
    exit, the courier R free at the site (a UR home without CS2UR), per loop what is free
    on every body row (an accumulator's home), and the ``headroom`` summary."""
    from . import plan as plan_mod
    out: Dict[str, Any] = {"declared": facts.regcount, "direct_ur": bool(direct_ur),
                           "note": "counts at the declared register count; "
                                   "register_mode may grow it. A UR home needs a "
                                   "courier R at the site unless direct_ur (CS2UR)"}
    entry = _free_counts(lv, 0)
    at0 = {k: len(lv.free_units(k, lv.busy_at(0))) for k in ("R", "UR", "P", "UP")}
    out["entry"] = {"free_to_exit": entry, "free_at_entry": at0}
    classes = {"waits": [p for p in points if p.kind in _WAIT_KINDS],
               "marks": [p for p in points if p.kind in _MARK_KINDS],
               "regions": [p for p in points if p.kind in _REGION_KINDS]}
    every: List[dict] = []
    for name, pts in classes.items():
        per = []
        for p in pts:
            c = _free_counts(lv, p.row)
            c["courier_R"] = len(lv.free_units("R", lv.busy_at(p.row)))
            per.append((p, c))
            every.append(c)
        rec: Dict[str, Any] = {"sites": len(per)}
        for k in ("R", "UR", "P", "UP", "courier_R"):
            rec[k] = _stats([c[k] for _p, c in per])
        walled = [p for p, c in per if c["R"] == 0 and (
            c["UR"] == 0 or (not direct_ur and c["courier_R"] == 0))]
        rec["no_r_or_ur"] = len(walled)
        rec["examples"] = [dict(R.row(p.row), kind=p.kind) for p in walled[:SITES_NAMED]]
        out[name] = rec
    loops = []
    for hb in sorted(getattr(facts, "loop_bodies", None) or {}):
        head = facts.cfg.blocks[hb][0]
        rows = sorted(plan_mod.loop_rows(facts, head))
        busy = lv.busy_rows(rows)
        loops.append(dict(R.row(head), rows=len(rows),
                          free_in_body={k: len(lv.free_units(k, busy))
                                        for k in ("R", "UR", "P", "UP")},
                          free_to_exit=_free_counts(lv, head)))
    out["loops"] = loops
    out["headroom"] = _headroom(facts.regcount, every, out, threads, arch)
    return out


def _headroom(declared, sites: Optional[List[dict]], regs: dict, threads: int,
              arch: str) -> dict:
    """The free-register headroom in one record: how far the declaration may grow and still
    launch this block (``ceiling``, ``grow``), and over every selected site the R free from
    the site to the exit (a stamp's home) and free at the site (a courier or a direct stamp),
    each as its fewest and its median (``sites`` None: no liveness was read)."""
    from . import regcount as regcount_mod
    out: Dict[str, Any] = {"declared": declared}
    if threads and isinstance(declared, int):
        ceiling = regcount_mod.max_block_registers(threads, arch)
        out.update(block_threads=threads, ceiling=ceiling, grow=max(0, ceiling - declared))
    if sites is None:
        return out          # the fast check reads no liveness
    to_exit = [c["R"] for c in sites]
    at_site = [c["courier_R"] for c in sites]
    out["sites"] = len(sites)
    out["free_R_to_exit"] = ({"min": min(to_exit), "median": int(statistics.median(to_exit))}
                             if to_exit else None)
    out["free_R_at_site"] = ({"min": min(at_site), "median": int(statistics.median(at_site))}
                             if at_site else None)
    out["sites_without_home"] = sum(int((regs.get(k) or {}).get("no_r_or_ur") or 0)
                                    for k in ("waits", "marks", "regions"))
    return out


def _smem_facts(cubin: bytes, function: str, arch: str, block, shmem: int) -> dict:
    """Free shared memory and the ring's need (``model.ring_layout``)."""
    from . import driver
    from .model import RING_MIN_BYTES, SMEM_PER_CTA_MAX, ring_layout, ring_plans_on
    static = driver.static_smem_bytes(cubin, function)
    threads = 1
    for d in (list(block) + [1, 1, 1])[:3]:
        threads *= int(d)
    warps = -(-threads // 32)
    per_cta = SMEM_PER_CTA_MAX.get(arch, SMEM_PER_CTA_MAX["sm_100a"])
    lay = ring_layout(static, int(shmem or 0), warps, RING_MIN_BYTES)
    fits = lay["alloc"] <= per_cta
    return {"static_bytes": static, "dynamic_bytes": int(shmem or 0),
            "allocation": lay["alloc_base"], "per_cta_max": per_cta,
            "free_per_cta": max(0, per_cta - lay["alloc_base"]),
            "warps_per_cta": warps,
            "ring": {"plans_on_arch": ring_plans_on(arch),
                     "min_bytes_per_warp": RING_MIN_BYTES,
                     "min_bytes_per_cta": RING_MIN_BYTES * warps,
                     "allocation_with_min_ring": lay["alloc"],
                     "fits": bool(fits and ring_plans_on(arch))}}



# The captures whose dispatch runner.run_build makes (readback floor, outputs' share).
_SASS_MODES = ("detailed", "lifetime", "direct", "counters")


def _size_record(budget: int, words: int, *, grid, block, warps=None,
                 loops: str = "last", want_log_k: Optional[int] = None,
                 basis: str = "plan", exits: int = 0,
                 log_k: Optional[int] = None) -> dict:
    """``direct.size_record``, the one sizing of a direct record and its log's K
    under a warps filter, as the build makes it. ``words``: fixed words per warp without the
    log; ``exits``: EXIT rows (the dual copy stores a word each); ``log_k``: a pinned K.
    -> SIZE_KEYS and ``fit_ranges``."""
    from . import direct as direct_mod
    return direct_mod.size_record(budget, words, grid=grid, block=block, warps=warps,
                                  loops=loops, want_log_k=want_log_k, basis=basis,
                                  exits=exits, log_k=log_k)


def _mib(nbytes) -> str:
    """A size as the build words it (KiB below a MiB)."""
    from .driver import build_size_text
    return build_size_text(int(nbytes))


def _plan_direct(plan) -> Optional[dict]:
    """A finished direct plan's record: buffer bytes, warp slots, record path, firing log (K,
    count_word, base_word, or ``log_why``) and fixed words, which size the alternatives."""
    from . import direct as direct_mod
    work = plan.summary().get("work") or {}
    out = {"record_bytes": int(work.get("buffer_bytes") or 0),
           "warp_slots": int(work.get("warp_slots") or 0), "log_k": None,
           "log": None, "record": None}
    for sh in plan.shards:
        rep = getattr(getattr(sh, "allocation", None), "report", None) or {}
        d = rep.get("direct") or {}
        if d:
            out["record"] = d.get("record")
            out["log"] = d.get("log")
            out["log_k"] = int((d.get("log") or {}).get("K") or 0) if d.get("log") else None
            if d.get("log") is None and d.get("log_why"):
                out["log_why"] = d["log_why"]
            break
    out["fixed_words"] = direct_mod.fixed_words(int(work.get("words_per_warp") or 0),
                                                out["log"])
    return out


def _clock_words(plan, record_bytes: Optional[int] = None) -> List[int]:
    """The u32 words each launch's clock buffer holds, as runner.run_build sizes them, per
    shard of ``plan``. ``record_bytes``: a measured shard's record when the build makes a
    different one (D18's dual copy)."""
    from . import runner
    out = []
    for sh in plan.shards:
        rep = getattr(getattr(sh, "allocation", None), "report", None) or {}
        filt = (rep.get("direct") or {}).get("filter")
        sr = getattr(sh, "smem_ring", None)
        w = runner.launch_words(int(getattr(plan, "table_words", 0) or 0),
                                int(plan.warp_slots), int(sh.words_per_warp), None, filt,
                                smem_ring=(sr if not getattr(sh, "duration", False) else None))
        if record_bytes is not None and not getattr(sh, "duration", False):
            w = max(w, -(-int(record_bytes) // 4))
        out.append(w)
    return out


def _direct_facts(planning: dict, sel, points, facts, planned: Optional[dict],
                  blockers: List[dict], facts_out: dict) -> Optional[dict]:
    """``facts.record_bytes`` and ``facts.log_k`` of a direct request with and without its
    warps filter, and the findings in the build's own words. -> {record_bytes, basis,
    plan_record} for the dispatch check, or None.

    The request's side is a finished plan's own record whenever the plan built what the run
    builds (no filter, or one the single copy takes). A dual-copy filter (D18) is sized by
    ``size_record`` but keeps the plan's log decision where it had a non-budget reason (the
    copy lacks what the original lacks). Before a plan: ``words_per_warp_estimate``.

    Findings: a record over the budget is ``ktime_no_budget`` (refuses on plan words,
    may_refuse on estimates); loops 'immediate' with no log for budget reasons is
    ``direct_log_short`` (warns) with the widest range that holds one. A register reason
    gets no range, and a short log is a fact, not a finding (no trip count is known before a
    run). A per-point-rebuild plan refuses any range, so its advice puts the range last."""
    from . import direct as direct_mod
    from . import driver
    grid, block = planning.get("grid", (1, 1, 1)), planning.get("block", (32, 1, 1))
    budget = budget_bytes(planning.get("readback_bytes"))
    loops = planning.get("loops", "last")
    logged = loops == "immediate"
    overflow = planning.get("log_overflow", "ring")
    exits = len(getattr(facts, "exit_rows", None) or ())
    wf = getattr(sel, "warps", None)
    req = wf.request() if wf else None
    from . import dual as dual_mod
    dual = wf is not None and wf.dual_segments(1) is not None and dual_mod.mode() != "off"
    record_path = (planned or {}).get("record")
    if planned is not None:
        words, basis = int(planned["fixed_words"]), "plan"
    else:
        words, basis = direct_mod.words_per_warp_estimate(
            sel, points=points, loops=loops, log_overflow=overflow, facts=facts,
            timebase=planning.get("timebase", "on"))

    asked = planning.get("log_k") if logged else None

    def size(warps=None, want=None, lp=None):
        # a request's log_k is the K, as the build plans it (no want)
        fixed = asked if (lp or loops) == "immediate" else None
        return _size_record(budget, int(words), grid=grid, block=block, warps=warps,
                            loops=lp or loops, want_log_k=None if fixed else want,
                            basis=basis, exits=exits, log_k=fixed)
    full = size()
    mine = size(req) if req else dict(full)
    budget_k = mine.get("log_k")
    plan_side = planned is not None and not dual
    why_none = None
    if planned is not None and logged and planned.get("log_k") is None \
            and (budget_k or 0) > 0:
        why_none = planned.get("log_why") or "the plan placed no firing log"
    if plan_side:
        side = dict(mine, record_bytes=planned["record_bytes"],
                    warp_slots=planned["warp_slots"], fits=True,
                    log_k=(planned["log_k"] or 0) if logged else None)
        if req:
            mine = side
        else:
            full = dict(side, fit_ranges=full.get("fit_ranges"))
            mine = dict(full)
    elif why_none is not None:
        # The copy keeps the plan's decision: no log, so no log region in its record either.
        mine = dict(size(req, lp="last"), log_k=0)
    rec: Dict[str, Any] = {"budget": budget, "all_warps": int(full["record_bytes"]),
                           "warp_slots": {"all_warps": int(full["warp_slots"])},
                           "fits": bool(mine["fits"]), "fixed_words_per_warp": int(words),
                           "basis": basis,
                           "requested_basis": "plan" if plan_side else basis}
    if req:
        rec.update(requested_warps=int(mine["record_bytes"]), warps=req,
                   build="dual copy" if dual else "single copy")
        rec["warp_slots"]["requested_warps"] = int(mine["warp_slots"])
        rec["discard_slots"] = int(mine.get("discard_slots") or 0)
    if record_path:
        rec["record_path"] = record_path
    facts_out["record_bytes"] = rec
    n_loop = len(loop_points(points))
    if not logged:
        facts_out["log_k"] = {"none": f"loops {loops!r}: no firing log (each loop point's "
                                      "word keeps its last firing); loops 'immediate' "
                                      "logs every firing"}
    else:
        lk: Dict[str, Any] = {"all_warps": int(full.get("log_k") or 0),
                              "max": direct_mod.LOG_K_MAX, "overflow": overflow,
                              "loop_points": n_loop,
                              "basis": rec["requested_basis"],
                              "note": "K entries per warp, shared by every loop point the "
                                      "log records (a pre and a post stamp take two a "
                                      "firing); whether that is short depends on trip "
                                      "counts no check knows: a run that overflows says "
                                      "so and names the range from the firings it saw"}
        if req:
            lk["requested_warps"] = int(mine.get("log_k") or 0)
        if why_none is not None:
            lk["why_none"] = why_none
        facts_out["log_k"] = lk
    out = {"record_bytes": int(mine["record_bytes"]), "basis": rec["requested_basis"],
           "plan_record": plan_side}
    if not mine["fits"]:
        fit = ((size(req, direct_mod.LOG_K_MIN).get("fit_ranges")
                if logged and why_none is None else None)
               or mine.get("fit_ranges") or full.get("fit_ranges"))
        if fit:
            rec["fit"] = dict(fit)
        planner_said = any(_planner_record_over(b) for b in blockers)
        if not planner_said:
            blockers.append(_blocker(
                "readback", "ktime_no_budget",
                "refuses" if rec["requested_basis"] == "plan" else "may_refuse", [],
                f"capture_mode 'direct': the record holds {int(mine['warp_slots'])} warp "
                f"slot(s) of the " + ("request's warps" if req else "whole grid")
                + f": {_mib(mine['record_bytes'])}, over the {_mib(budget)} read-back "
                "budget" + ("" if rec["requested_basis"] == "plan" else
                            " (words per warp estimated before the plan: an upper bound)"),
                driver.direct_fit_advice(fit, need_bytes=int(mine["record_bytes"]),
                                         record=record_path),
                leg="record", record=rec))
        return out
    if not logged or not n_loop or why_none is not None or (mine.get("log_k") or 0):
        return out
    fit = size(req, direct_mod.LOG_K_MIN).get("fit_ranges")
    if not fit or not fit.get("log_k"):
        return out
    rec["fit_log"] = dict(fit)
    rng = driver.direct_fit_text(fit)
    blockers.append(_blocker(
        "direct_log", "direct_log_short", "warns", [],
        "no firing log fits the read-back budget over "
        + ("these warps" if req else "every warp of the grid")
        + ": every loop point keeps only its last firing",
        (f"readback_bytes on the request (a warp range would hold a log, {rng}, but "
         "this plan rebuilds the record address at every point: the per-point rebuild "
         "refuses ranges)" if record_path == "rebuild" else
         f"capture fewer warps: {rng}; or readback_bytes on the request"),
        log_k=facts_out.get("log_k")))
    return out


def _dispatch_limit(budget: int, ceiling: int, outputs: int, clock_words: Sequence[int],
                    whole: Optional[int] = None) -> int:
    """The read-back one dispatch is held to: the ceiling where the outputs' floor fits the
    budget and the clock buffers fit beside the outputs read whole (``whole``,
    ``preflight.clocks_fit``) on their own, so that only their sum is past the budget, else the
    budget. A record that is over alone is refused by name (``budget_count``'s ``over``) and
    never runs under the ceiling."""
    sizes = [4 * int(w) for w in clock_words]
    apart = outputs <= budget and clocks_fit(budget, ceiling, sizes, whole)
    return ceiling if ceiling > budget and apart else budget


def dispatch_share(args_spec, clock_words: Sequence[int], *, arch: str, gpu_state=None,
                   readback_bytes: Optional[int] = None, under_ceiling: bool = True) -> dict:
    """The read-back of the dispatch runner.run_build makes, clock buffers included (the
    shares said apart once read ok while the runner asked 11.6 MB of 8 MiB): the runner's
    own layout, choice of what outputs read and count. A dispatch past the budget whose shares
    each fit it (:func:`_dispatch_limit`) is counted again under the ceiling
    (``abi.readback_ceiling_bytes``), which the run then makes it under (:func:`run_budget`);
    ``limit_bytes`` is the one it was counted under. Raises its ``ktime_no_budget`` where the
    run would; ``fits`` False where the dispatch limit would refuse."""
    from .. import abi as _abi
    from . import runner
    gated, outputs_alone, pre = _gate_layout(args_spec, len(clock_words), arch, gpu_state)
    warm = runner.discarded_args(gated)

    def counted(limit):
        """``(bytes, lean, launches)`` of the dispatch under a read-back budget of ``limit``."""
        with _abi.readback_budget(limit):
            bufs = [runner._buf_arg(int(w)) for w in clock_words]

            def layout(checked):
                runs = [(b"", "", {}, list(checked)), (b"", "", {}, list(gated))]
                for buf in bufs:
                    runs.append((b"", "", {}, list(warm) + [dict(buf, read_back=0)]))
                    runs.append((b"", "", {}, list(checked) + [buf]))
                return runs
            checked, lean = runner.checked_args(gated, layout, pre)
            runs = layout(checked)
            return int(runner.dispatch_readback_bytes(runs, pre)), lean, len(runs)

    with _abi.readback_budget(readback_bytes):
        budget = int(runner.readback_budget_bytes())
        floor = int(runner.dispatch_readback_bytes(outputs_alone(runner.lean_args(gated)), pre))
        whole = int(runner.dispatch_readback_bytes(outputs_alone(gated), pre))
        ceiling = int(_abi.readback_ceiling_bytes()) if under_ceiling else budget
        top = _dispatch_limit(budget, ceiling, floor, clock_words, whole)
    limit, need = budget, None
    try:
        need, lean, launches = counted(readback_bytes)
    except KtimeError as e:
        if e.code != "ktime_no_budget" or top == budget:
            raise
    if top > budget and (need is None or need > budget):
        limit = top
        need, lean, launches = counted(top)
    return {"bytes": need, "budget_bytes": budget, "limit_bytes": limit, "fits": need <= limit,
            "outputs_read": "lean" if lean else "whole",
            "launches": launches, "clock_bytes": [4 * int(w) for w in clock_words]}


# ---- THE ONE COUNT: the read-back budget's two shares ----------------
#
# One budget (the request's readback_bytes, else KSCOPE_READBACK_TOTAL_BYTES)
# holds the run's ONE dispatch: the numeric gate's outputs (the base, its
# warm-up and every measured launch read them back) and each instrumented
# launch's clock record. The Llama c53 field run (FEEDBACK_c53 3.9) was refused
# ktime_no_budget when the outputs were the cause, and every refusal named one
# number. Each refusal below names both shares, which one is over, and the fix
# for THAT share: the outputs' knobs when they are over, never a warps range.

#: ``count["over"]``: which share a refusal blames
OVER = ("largest_output", "outputs", "record", "dispatch")


def _largest_output(args_spec) -> Optional[dict]:
    """The output the base launch reads back the most bytes of, as the
    worker weighs it (``sasspatch``: ``read_back`` x the element's bytes per
    buffer, the gate's read_back, ``runner.gated_args``): ``{param, bytes}``,
    or None without a buffer."""
    from .. import abi as _abi
    from . import runner
    big = None
    for pi, a in enumerate(runner.gated_args(list(args_spec or ()))):
        if isinstance(a, dict) and a.get("kind") == "buffer":
            n = int(a.get("read_back") or 0) * _abi.ELEM_BYTES.get(a.get("elem"), 8)
            if big is None or n > big["bytes"]:
                big = {"param": pi, "bytes": n}
    return big


#: The recounts :func:`_settled_need` makes past one for each step an output can take.
RECOUNTS = 12


def _settled_need(args_spec, clock_words, need: int, *, arch: str, gpu_state) -> tuple:
    """``(count or None, need)``: the whole count (:func:`budget_count`) under a named budget of
    ``need`` where it fits, and the need it holds at. A count taken under another budget does not
    settle the need, since an output packed with others comes back inline once its group fits a
    larger budget and a read heads it lean. So the request is counted again under its own need
    while that need is larger, every floor included, and the need is one under which the count itself says everything
    fits. Zero inline bytes, where the volume takes every buffer, is a count too. Each
    larger budget brings at least one output or buffer back inline or reads one whole, so the
    loop ends after about three steps an output; one that does not gives no count and its last
    need. Since a larger budget can bring outputs back inline, a need past the largest budget a
    request may name is tried at that largest one too."""
    from . import refusal_short
    clock_words = list(clock_words)

    def fits(b):
        c = budget_count(args_spec, arch=arch, gpu_state=gpu_state, readback_bytes=b,
                         clock_words=clock_words, settle=False)
        ok = (c["over"] is None and c["dispatch_bytes"] is not None
              and c["dispatch_bytes"] <= c["dispatch_budget_bytes"])
        return (c if ok else None), c
    b, held = int(need), None
    for _ in range(RECOUNTS + 3 * len(args_spec)):
        held, c = fits(b)
        if held is not None or int(c["need_bytes"]) <= b:
            break               # held, or over with no larger need: nothing settles it
        b = int(c["need_bytes"])
    cap = refusal_short.named_budget_cap()
    if b > cap:
        # settled past the cap or not at all, while the cap itself may hold it: a whole read can
        # fit there where a lean one, heads and all, is over
        at_cap, _ = fits(cap)
        if at_cap is not None:
            return at_cap, cap
    return held, b


def budget_count(args_spec, *, arch: str, gpu_state=None,
                 readback_bytes: Optional[int] = None,
                 clock_words: Optional[Sequence[int]] = None, shards: int = 1,
                 record_basis: str = "plan", dispatch: bool = True,
                 under_ceiling: bool = True, settle: bool = True) -> dict:
    """THE ONE COUNT of a run's read-back, in the runner's own
    layout and count (``_gate_layout``, ``dispatch_share``):

    - ``budget_bytes`` and ``from`` (the request's readback_bytes or the env's);
    - THE OUTPUTS' SHARE: ``outputs_bytes``, the floor the numeric gate's
      launches need (``runner.lean_args``: the base reads the outputs whole,
      every other launch a head and a digest, a tolerance-compared output
      whole everywhere), ``outputs_whole_bytes`` (all of them whole),
      ``outputs_launches``, ``tolerance_params`` (what lean keeps whole);
    - ``largest_output``: ``{param, bytes}``, the one buffer the worker
      refuses past the budget on the base launch (run 14b: after the build);
    - THE RECORD'S SHARE (``clock_words``: each instrumented launch's clock
      buffer, a plan's ``_clock_words`` or a lower bound): ``record_bytes``
      (all of them), ``record_max_bytes`` (the largest: the run path refuses
      clock buffers that do not fit, ``preflight.clocks_fit``, whatever rides inline),
      ``clock_bytes`` (per launch), ``record_basis``; None without
      ``clock_words`` (before a plan, unknown);
    - THE DISPATCH, both together as the dispatch reads them, INLINE (a
      return the worker stages on its volume is not counted, as the
      dispatch's own limit does not count it): ``dispatch_bytes`` and
      ``outputs_read`` (whole or lean), None without a record or with
      ``dispatch`` False (a lower-bound record: a larger real one may ride
      the volume and count less, so its sum proves nothing);
    - THE CEILING: ``ceiling_bytes`` (``abi.readback_ceiling_bytes``) and
      ``dispatch_budget_bytes``, the limit the dispatch is held to: the
      budget, or the ceiling when the two shares each fit the budget but
      need more together (the run then dispatches under it, :func:`run_budget`);
    - ``over``: None when everything fits, else which share is over
      (``OVER``: the largest output alone, the outputs alone, one clock
      buffer alone, or the two only together), and ``need_bytes``, the
      readback_bytes that holds them at these sizes: where it is past the budget and a recount
      settles, one under which this count itself says everything fits (:func:`_settled_need`).

    ``shards``: the instrumented cubins without ``clock_words``. ``settle``: count the need
    again under itself (False within that count)."""
    from .. import abi as _abi
    from . import runner
    args_spec = list(args_spec or ())
    rb = readback_bytes
    n = len(clock_words) if clock_words else max(1, int(shards))
    gated, layout, pre = _gate_layout(args_spec, n, arch, gpu_state)
    with _abi.readback_budget(rb):
        budget = int(runner.readback_budget_bytes())
        ceiling = int(_abi.readback_ceiling_bytes()) if under_ceiling else budget
        whole = int(runner.dispatch_readback_bytes(layout(gated), pre))
        lean = int(runner.dispatch_readback_bytes(
            layout(runner.lean_args(gated)), pre))
    tol = [pi for pi, a in enumerate(gated)
           if isinstance(a, dict) and a.get("kind") == "buffer"
           and a.get("digest") is True and not runner._exact(a)
           and int(a.get("read_back") or 0) > runner.GATE_HEAD]
    # the launches that read the outputs back (a discarded warm-up reads none)
    reading = sum(1 for *_, sp in layout(gated)
                  if any(isinstance(a, dict) and int(a.get("read_back") or 0)
                         for a in sp))
    out: Dict[str, Any] = {
        "budget_bytes": budget,
        "from": ("request (readback_bytes)" if rb else
                 "default (KSCOPE_READBACK_TOTAL_BYTES)"),
        "outputs_bytes": lean, "outputs_whole_bytes": whole,
        "outputs_launches": reading,
        "tolerance_params": tol,
        "largest_output": _largest_output(args_spec),
        "record_bytes": None, "record_max_bytes": None, "clock_bytes": None,
        "record_basis": None,
        "dispatch_bytes": None, "outputs_read": "whole" if whole <= budget else "lean",
        "ceiling_bytes": ceiling, "dispatch_budget_bytes": budget}
    if clock_words:
        clocks = [4 * int(w) for w in clock_words]
        out.update(record_bytes=sum(clocks), record_max_bytes=max(clocks),
                   clock_bytes=clocks, record_basis=record_basis)
    past_a_buffer = False
    if clock_words and dispatch:
        try:
            d = dispatch_share(args_spec, list(clock_words), arch=arch, gpu_state=gpu_state,
                               readback_bytes=rb, under_ceiling=under_ceiling)
            out.update(dispatch_bytes=int(d["bytes"]),
                       outputs_read=d["outputs_read"],
                       dispatch_budget_bytes=int(d.get("limit_bytes", budget)))
        except KtimeError as e:
            if e.code != "ktime_no_budget":
                raise
            # the runner's own refusal: the lean dispatch, a tolerance output
            # whole on every launch, is over (its count is the need), under
            # the ceiling too where the shares each fit the budget
            got = (e.detail or {}).get("need_bytes")
            # one clock buffer is past the budget, so the runner refused before it counted the
            # dispatch: the need's own count below counts it, never the plain sum
            past_a_buffer = got is None and (e.detail or {}).get("buffer_words") is not None
            out.update(dispatch_bytes=(None if past_a_buffer else
                                       int(lean + sum(clocks) if got is None else got)),
                       outputs_read="lean",
                       dispatch_budget_bytes=_dispatch_limit(budget, ceiling, lean, clock_words,
                                                             whole))
    big = out["largest_output"]
    rec_max = out["record_max_bytes"]
    over = None
    if big is not None and big["bytes"] > budget:
        over = "largest_output"
    elif lean > budget:
        over = "outputs"
    elif rec_max is not None and not clocks_fit(budget, ceiling, out["clock_bytes"], whole):
        over = "record"
    elif (out["dispatch_bytes"] is not None
          and out["dispatch_bytes"] > out["dispatch_budget_bytes"]):
        over = "dispatch"
    # the budget that holds all of it: the dispatch's inline count (the
    # outputs alone without one), and never less than one clock buffer or
    # the largest output, each weighed alone
    need = out["dispatch_bytes"] if out["dispatch_bytes"] is not None else lean
    # and never below the lean outputs, which any smaller budget refuses
    need = max(need, lean)
    if rec_max is not None:
        need = max(need, rec_max)
    if big is not None:
        need = max(need, big["bytes"])
    settled = None
    if (settle and under_ceiling and clock_words and dispatch
            and (past_a_buffer or need > budget)):
        # the dispatch was counted under another budget than the need, or not at all: count the
        # request again under the need, after every floor, so the need is a budget it holds at.
        # Not a hang build's count (under_ceiling False), whose one launch the gate's layout
        # does not draw, so its need stays as counted
        settled, need = _settled_need(args_spec, clock_words, need, arch=arch,
                                      gpu_state=gpu_state)
    if past_a_buffer and settled is not None:
        out.update(dispatch_bytes=int(settled["dispatch_bytes"]),
                   outputs_read=settled["outputs_read"])
    elif past_a_buffer:
        # a count that never settled keeps the plain sum
        out.update(dispatch_bytes=int(lean + sum(clocks)))
        need = max(need, out["dispatch_bytes"])
    out.update(over=over, fits=over is None, need_bytes=int(need))
    return out


def _inline_cliff() -> Optional[int]:
    """Where the selected worker stages a big return on its volume, the
    bytes past which a return rides it (``mcp_exec._RETURN_INLINE_MAX``: a
    clock buffer past it is not counted inline beside the outputs); None
    when it does not, or it is unknown (every return is then counted
    inline, the most). The dispatch count's own reading (``SeedEncoder``)."""
    from .. import mcp_exec
    try:
        if mcp_exec.SeedEncoder("ktime_room").return_volume:
            return int(mcp_exec._RETURN_INLINE_MAX)
    except Exception:                                   # noqa: BLE001
        pass
    return None


def return_forms() -> Optional[dict]:
    """The return forms the selected worker lets ``SeedEncoder`` pick, which the dispatch count
    reads beside the arguments: a head return is not counted inline, a bounded one brings back
    the selected rows only, a volume one rides past the cliff, and none of the volume's forms
    exist when KernelBox runs inline only. None when unknown, a failed capability probe included
    (mcp_exec._probe_failed), so the build memo names no key (memo.key_material). Two workers that
    differ in any of them can count the same outputs differently (the memo keys it,
    memo.plan_checks)."""
    from .. import mcp_exec, operation_budget
    try:
        with operation_budget.noting_transient() as failed:
            enc = mcp_exec.SeedEncoder("ktime_room")
        return None if failed else enc.return_forms()
    except Exception:                                   # noqa: BLE001 - unknown
        return None


def outputs_for_sizing(build, count: Optional[dict]) -> None:
    """A pinned log_k's overflow remedy sizes its K beside the
    outputs: this run's counted outputs and the inline cliff go into the
    build's ``plan_summary.direct.log.sizing`` (set per run, a memo hit's
    too: the outputs are this request's), or are taken out."""
    sz = ((((getattr(build, "plan_summary", None) or {}).get("direct") or {})
           .get("log") or {}).get("sizing"))
    if not isinstance(sz, dict):
        return
    out = (count or {}).get("outputs_bytes_expected")
    sz.pop("outputs_bytes", None)
    sz.pop("inline_cliff", None)
    if out:
        sz["outputs_bytes"] = int(out)
        if (count or {}).get("record_cliff") is not None:
            sz["inline_cliff"] = int(count["record_cliff"])


def _shares_words(c: dict) -> str:
    """The two shares in words (every budget refusal names both)."""
    rec = c.get("record_bytes")
    n = len(c.get("clock_bytes") or ())
    if rec is None:
        record = "the clock record (each measured launch's clock buffer: unknown before the plan)"
    elif c.get("record_basis") == "lower_bound":
        record = (f"the clock record (each measured launch's clock buffer), at least "
                  f"{rec} B over {n} instrumented launch(es) before the plan (no "
                  f"point, the fewest words a record holds)")
    else:
        record = (f"the clock record (each measured launch's clock buffer), {rec} B "
                  f"over {n} instrumented launch(es)")
    tol = c.get("tolerance_params") or []
    read = ("read lean: the base reads them whole, the other launches a head and a "
            "whole-buffer digest" + (", a tolerance-compared output whole on each"
                                     if tol else "")
            if c.get("outputs_read") == "lean" else "read whole")
    src = ("the request's readback_bytes" if c.get("from", "").startswith("request")
           else "KSCOPE_READBACK_TOTAL_BYTES, the default")
    return (f"The read-back budget ({c['budget_bytes']} B, {src}) holds two shares: "
            f"the numeric gate's outputs, {c['outputs_bytes']} B over "
            f"{c['outputs_launches']} launches ({read}), and {record}")


def _outputs_knobs(c: dict) -> str:
    tol = c.get("tolerance_params") or []
    on = (f" on param {', '.join(str(p) for p in tol)}" if tol else "")
    return (f"ktime_compare indices{on} (the values the gate compares), an exact "
            "compare (no tol: a whole-buffer digest judges the tail), or a smaller "
            "read_back")


def budget_refusal(c: dict, *, when: str, log_k_now: Optional[int] = None,
                   log_k_asked: Optional[int] = None,
                   log_k_room: Optional[int] = None,
                   record_fix: Optional[str] = None) -> Optional[KtimeError]:
    """The ``ktime_no_budget`` of a :func:`budget_count` that is over, or
    None. It names both shares, which one is over and the fix for THAT one:
    the outputs' knobs (readback_bytes, ktime_compare, an exact compare, a
    smaller read_back) when they are, never a warps range; the record's
    (``record_fix``, a warps range, ``log_k``) when the record is; both when
    each fits alone. ``when``: "known before any build, before planning" /
    "known before any build". ``log_k_now``: a direct plan's K the request did not name (a
    larger budget plans a larger one, so the fix pins it); ``log_k_asked``:
    the request's ``log_k``; ``log_k_room``: the largest ``log_k`` whose
    record fits beside the outputs."""
    over = c.get("over")
    if over is None:
        return None
    B, O, R = c["budget_bytes"], c["outputs_bytes"], c.get("record_bytes")
    need = c["need_bytes"]
    shares = _shares_words(c)
    pin = (f", with log_k {log_k_now} (this plan's firing-log K: without it a "
           f"larger budget plans a larger K, and the record grows into the room)"
           if log_k_now and not log_k_asked else "")
    rb = f"readback_bytes of at least {need} on the request{pin}"
    if c.get("dispatch_bytes") is None and over in ("outputs", "largest_output"):
        # before the plan the record's share is not counted into the need
        # (a lower bound may ride inline where the real record rides the
        # volume): say it comes on top
        rec_words = (f"at least {R} B, " if R is not None else "")
        rb = (f"readback_bytes of at least {need} on the request for the outputs, "
              f"plus the clock record's share ({rec_words}which the plan sizes)")
    # a budget no request may name is no fix: the run must shrink
    from . import refusal_short
    cap = refusal_short.named_budget_cap()
    no_budget_holds = (f" No readback_bytes holds it: a request may name at most {cap} B."
                       if need > cap else "")

    def fix_of(shrink: str) -> str:
        return shrink if need > cap else f"{rb}; or {shrink}"
    if over == "largest_output":
        big = c["largest_output"]
        why = (f"param {big['param']} reads back {big['bytes']} B on the base launch, "
               f"over the whole {B} B read-back budget: the worker refuses that one "
               f"buffer, so the clock record is not the cause ({when}). {shares}.")
        fix = fix_of(f"a smaller read_back on param {big['param']} "
                     f"(ktime_compare indices pick the values the gate compares)")
    elif over == "outputs":
        tol = c.get("tolerance_params") or []
        whole = (f" (param {', '.join(str(p) for p in tol)} is compared within a "
                 f"tolerance, so each of the {c['outputs_launches']} launches the "
                 f"numeric gate checks reads it back whole: a whole-buffer digest "
                 f"cannot judge a tolerance)" if tol else "")
        why = (f"the numeric gate's outputs alone need {O} B, over the {B} B read-back "
               f"budget{whole}: the clock record is not the cause ({when}). {shares}.")
        fix = fix_of(f"a smaller outputs' share: {_outputs_knobs(c)}")
    elif over == "record":
        ceiling, whole = c.get("ceiling_bytes") or B, c.get("outputs_whole_bytes") or 0
        spare = clock_spare(B, ceiling, whole)
        # under the ceiling the outputs read whole shrink what the buffers may share;
        # where they leave nothing to share they are a cause too
        shrink = ("a smaller record (capture_mode direct: warps.cta_ranges / warp_ranges, or a "
                  "smaller log_k), or fewer points")
        if spare:
            held = (f"over the {B} B read-back budget, and the launches' clock records need "
                    f"{c['record_bytes']} B together, over the {spare} B they may share: one "
                    f"dispatch may bring back {ceiling} B, and the first {ceiling - spare} B of it "
                    f"stay apart, the larger of the budget and the outputs read whole ({whole} B). "
                    f"The run path refuses them")
        elif ceiling > B:
            held = (f"over the {B} B read-back budget, and the outputs read whole ({whole} B) "
                    f"leave the clock buffers nothing to share of the {ceiling} B one dispatch may "
                    f"bring back, so the run path refuses one clock buffer past the budget")
            # only fewer bytes read back whole make room: an exact compare leaves them
            shrink += "; or a smaller read_back, so the outputs read whole leave the clock buffers room"
        else:
            held = (f"over the {B} B read-back budget: the run path refuses one clock buffer past "
                    f"it, so the numeric gate's outputs ({O} B) are not the cause")
        why = (f"one launch's clock record needs {c['record_max_bytes']} B, {held} ({when}). "
               f"{shares}.")
        fix = record_fix or fix_of(shrink)
    else:
        D = c["dispatch_bytes"]
        limit = int(c.get("dispatch_budget_bytes") or B)
        # past the budget the two may still run together, up to the ceiling
        past = f", over the {limit} B one dispatch may bring back" if limit > B else ""
        why = (f"the numeric gate's outputs ({O} B) and the clock record ({R} B) each "
               f"fit the {B} B read-back budget, but not together: the dispatch reads "
               f"back {D} B{past} ({when}). {shares}.")
        room = (f"; log_k {log_k_room} is the largest K whose record fits beside the "
                f"outputs" if log_k_room else "")
        fix = fix_of(f"shrink either share: the record (capture_mode direct: "
                     f"warps.cta_ranges / warp_ranges{room}; or fewer points), or the "
                     f"outputs ({_outputs_knobs(c)})")
    detail = {"shares": dict(c), "over": over, "need_bytes": need, "budget_bytes": B,
              "params": list(c.get("tolerance_params") or []),
              "launches": c["outputs_launches"]}
    if log_k_room:
        detail["log_k_fit"] = int(log_k_room)
    return KtimeError("ktime_no_budget", f"{why}{no_budget_holds} Fix: {fix}", detail)


def _direct_k_room(plan, c: dict) -> Optional[int]:
    """The largest ``log_k`` whose record fits beside the outputs (the room
    the outputs and the other launches' clock buffers leave), for a direct
    plan that logs; None otherwise."""
    from . import direct as direct_mod
    pd = _plan_direct(plan)
    if not pd or pd.get("log") is None or c.get("clock_bytes") is None:
        return None
    clocks = list(c["clock_bytes"])
    # beside the outputs under the dispatch's limit, and never past the budget one record gets
    limit = int(c.get("dispatch_budget_bytes") or c["budget_bytes"])
    room = min(c["budget_bytes"], limit - c["outputs_bytes"] - (sum(clocks) - max(clocks)))
    if room <= 0:
        return None
    k = direct_mod.largest_log_k(
        room, int(pd["fixed_words"]), grid=plan.grid, block=plan.block,
        warps=getattr(plan.selection_policy, "warps", None),
        exits=len(getattr(plan.facts, "exit_rows", None) or ()))
    return k or None


def plan_shares(args_spec, plan, *, arch: str, gpu_state=None,
                readback_bytes: Optional[int] = None) -> dict:
    """``plan_summary.readback``: :func:`budget_count` over a
    finished plan's own clock buffers (``_clock_words``)."""
    return budget_count(args_spec, arch=arch, gpu_state=gpu_state,
                        readback_bytes=readback_bytes,
                        clock_words=_clock_words(plan))


def build_clock_words(build) -> List[int]:
    """Each instrumented launch's clock-buffer words as ``runner.run_build``
    sizes them (the measured shards, then the duration control)."""
    from . import runner
    dual = runner.dual_of(build)
    filt = ((getattr(build, "plan_summary", None) or {}).get("direct") or {}).get("filter")
    batch = list(build.shards) + ([build.duration_shard]
                                  if getattr(build, "duration_shard", None) is not None
                                  else [])
    return [runner.launch_words(int(getattr(build, "table_words", 0) or 0),
                                int(build.warp_slots), int(sh.sched["words_per_warp"]),
                                dual if k < len(build.shards) else None, filt,
                                smem_ring=(getattr(sh, "smem_ring", None)
                                           if k < len(build.shards) else None))
            for k, sh in enumerate(batch)]


def build_shares(args_spec, build, *, arch: str, gpu_state=None,
                 readback_bytes: Optional[int] = None) -> dict:
    """``plan_summary.readback`` of a build (a fresh one or the memo's). A hang capture's count
    stays under its own budget: the request's, or the ceiling one that names none is given
    (:func:`direct_budget`), because its one launch runs under that and nothing more
    (:func:`run_budget`)."""
    return budget_count(args_spec, arch=arch, gpu_state=gpu_state,
                        readback_bytes=readback_bytes,
                        clock_words=build_clock_words(build),
                        under_ceiling=getattr(build, "hang_layout", None) is None)


def run_budget(build, count: Optional[dict], readback_bytes: Optional[int]) -> Optional[int]:
    """The read-back budget ``build``'s one dispatch runs under, which is ``runner.run_build``'s
    ``readback_bytes``: the request's own, else the ceiling where ``count`` (:func:`build_shares`)
    found that the outputs and the clock record each fit the default budget but need more
    together, else None for the default. The plan keeps the budget it was sized under. A hang
    capture keeps the budget it was sized under too (the request's, or :func:`direct_budget`'s
    ceiling): it runs one launch of its own (``hang.run``), not the dispatch ``count`` describes."""
    if readback_bytes or getattr(build, "hang_layout", None) is not None:
        return readback_bytes
    count = count or {}
    limit, budget = count.get("dispatch_budget_bytes"), count.get("budget_bytes")
    return int(limit) if limit and budget and limit > budget else None


# Where a plan's read-back budget is from when :func:`direct_budget` chose it (``readback.from``).
DIRECT_BUDGET_FROM = "the capture's default (the most one dispatch may bring back)"


def direct_budget(capture_mode, readback_bytes: Optional[int]) -> Optional[int]:
    """The read-back budget a capture is planned, sized and run under: the request's own, and
    for a direct or hang capture that names none, the most one dispatch may bring back
    (``abi.readback_ceiling_bytes``) where that is above the default budget, else None for the
    default.

    A direct capture's record is one buffer that holds every warp's stamps and its firing log,
    so it cannot be spread over a dispatch's buffers as a detailed capture's clocks are
    (:func:`_dispatch_limit`). On the 8 MiB default behind Modal's web front a megakernel's
    stamps alone do not fit (a 148-CTA launch of 512 threads: 2,368 warps of 984 words are
    9.3 MB), so the plan there holds 2,032 of the warps and a 16-entry log. Under the ceiling
    it holds every warp and a 512-entry log, in 19.1 MB. A hang capture's record is one buffer
    too, a slot for every point of every warp: the same megakernel needs 18.5 MB, so under the
    default it recorded 1,056 of its 2,368 warps, and under the ceiling it records all of them."""
    from .. import abi as _abi
    if readback_bytes is not None or capture_mode not in ("direct", "hang"):
        return readback_bytes
    ceiling = int(_abi.readback_ceiling_bytes())
    return ceiling if ceiling > int(_abi.readback_total_bytes()) else None


def at_plan_refusal(args_spec, plan, *, arch: str, gpu_state=None,
                    readback_bytes: Optional[int] = None) -> Optional[KtimeError]:
    """The build's after-plan check (``preflight.after_plan``), before any
    shard is built: :func:`budget_count` over the plan's own clock buffers,
    refused by :func:`budget_refusal` naming both shares."""
    c = plan_shares(args_spec, plan, arch=arch, gpu_state=gpu_state,
                    readback_bytes=readback_bytes)
    if c["over"] is None:
        return None
    pd = _plan_direct(plan) or {}
    asked = (getattr(plan, "request", None) or {}).get("log_k")
    return budget_refusal(
        c, when=f"known before any build: {len(c['clock_bytes'] or ())} "
                "instrumented cubin(s) planned",
        log_k_now=pd.get("log_k") or None, log_k_asked=asked,
        log_k_room=_direct_k_room(plan, c) if c["over"] == "dispatch" else None)


def preplan_refusal(args_spec, planning: dict, *, gpu_state=None
                    ) -> Tuple[Optional[KtimeError], Optional[dict]]:
    """THE ONE COUNT BEFORE PLANNING: ``(refusal or None, count)``
    for a run of ``planning`` (a ktime request's planning arguments), from
    the request alone, before any decode, plan or build. Certain refusals
    only: the largest output and the outputs' floor at one instrumented
    cubin (``budget_count``), and for capture_mode direct ONE clock
    buffer's LOWER bound (``direct.record_bytes_lower``: the fewest words a
    record holds, ``direct.least_words``, over the request's warps, the
    single copy, no point and no firing log, the discard area unrounded):
    every plan's record is at least this, and the run path refuses one
    clock buffer past the budget. Never the sum of a lower bound and the
    outputs: a larger real record may ride the volume and count less
    inline. Lifetime, counters, detailed and direct only (their runs go
    through ``runner.run_build``). ``count`` is None for another mode."""
    from . import direct as direct_mod
    from . import driver
    from . import select as select_mod
    mode = planning.get("capture_mode", "detailed")
    if mode not in _SASS_MODES:
        return None, None
    arch = planning["arch"]
    rb = planning.get("readback_bytes")
    clock, lb, wf = None, None, None
    grid, block = planning.get("grid", (1, 1, 1)), planning.get("block", (32, 1, 1))
    if mode == "direct":
        try:
            sel = select_mod.parse(planning.get("points"), bool(planning.get("quick")),
                                   planning.get("warps"))
            wf = sel.warps
            slots = driver.warp_slot_count(grid, block, wf)
        except KtimeError:
            sel = None              # the planner refuses the request by name
        if sel is not None:
            # (no firing log: a plan logs only where a loop point is placed,
            # which no request alone says)
            words = direct_mod.least_words(planning.get("timebase", "on"))
            filtered = wf.ctas is not None or bool(wf.ranges)
            lb = direct_mod.record_bytes_lower(words, slots, filtered=filtered)
            clock = [-(-lb // 4)]
    c = budget_count(args_spec, arch=arch, gpu_state=gpu_state, readback_bytes=rb,
                     clock_words=clock, shards=1, record_basis="lower_bound",
                     dispatch=False)
    # the outputs' share the build will meet (the hint preflight.outputs_counted
    # hands the planner, never a refusal): a direct capture's one measured
    # shard plus its duration control when one is asked; and where the
    # worker stages a big return on its volume, the inline cliff: a record
    # past it is weighed against the whole budget alone, one below it rides
    # inline beside the outputs
    c["outputs_bytes_expected"] = c["outputs_bytes"]
    if mode == "direct" and planning.get("duration", True):
        c["outputs_bytes_expected"] = budget_count(
            args_spec, arch=arch, gpu_state=gpu_state, readback_bytes=rb,
            shards=2)["outputs_bytes"]
    # and the outputs every launch of the dispatch reads back, whatever its shards, beside
    # which the ring drain sizes its buffers (preflight.outputs_share(launches=n))
    c["outputs_by_launch"] = _outputs_by_launch(args_spec, arch=arch, gpu_state=gpu_state,
                                                readback_bytes=rb)
    # and the same read whole, beside which each clock buffer takes its share of the ceiling, so
    # a larger record never turns the gate's whole reads lean
    c["outputs_whole_by_launch"] = _outputs_by_launch(args_spec, arch=arch, gpu_state=gpu_state,
                                                      readback_bytes=rb, whole=True)
    c["record_cliff"] = _inline_cliff()
    if c["over"] is None:
        return None, c
    record_fix = None
    fit = None
    if c["over"] == "record" and lb is not None:
        words = direct_mod.least_words(planning.get("timebase", "on"))
        from . import dual
        try:
            with dual.copy_mode(planning.get("dual_copy"), mode, planning), \
                    dual.sized_as_built(sel):
                fit = direct_mod.size_record(c["budget_bytes"], words, grid=grid,
                                             block=block, warps=wf)["fit_ranges"]
        except KtimeError:
            pass
        rng = (f"capture fewer warps: at most {driver.direct_fit_text(fit)} (sized "
               "with the fewest words a record holds: the plan may need fewer)"
               if fit else "capture fewer warps (warps.cta_ranges / warp_ranges)")
        from . import refusal_short
        named = (f"readback_bytes of at least {c['need_bytes']} on the request, or "
                 if c["need_bytes"] <= refusal_short.named_budget_cap() else "")
        record_fix = f"{rng}; or {named}a smaller grid"
    err = budget_refusal(
        c, when="known before any build, before planning, from the request alone",
        record_fix=record_fix)
    if err is not None and c["over"] == "record":
        # the fewer warps that fit ride the refusal, so a run records them instead
        # (serve/ktime_ops.py _fewer_warps)
        detail = dict(err.detail or {}, **({"fit_ranges": fit, "warp_slots_asked": slots}
                                           if fit else {}))
        err = KtimeError(err.code, f"capture_mode 'direct': {err}", detail)
    return err, c


def outputs_room(count: Optional[dict]):
    """``preflight.outputs_counted`` over a :func:`preplan_refusal` count: the numeric
    gate's outputs and the worker's inline cliff, which the size law sizes a narrowed record's
    room with (``driver.sizelaw._in_room``). The run, the plan preview and the check all plan
    inside it, so they name the same CTAs. ``count`` None: no room, the whole budget."""
    from . import preflight
    count = count or {}
    return preflight.outputs_counted(count.get("outputs_bytes_expected"),
                                     count.get("record_cliff"),
                                     by_launch=count.get("outputs_by_launch"),
                                     whole_by_launch=count.get("outputs_whole_by_launch"))


def _readback_facts(args_spec, shards: int, planning: dict, gpu_state,
                    facts_out: dict, blockers: List[dict],
                    clock: Optional[List[int]] = None, basis: Optional[str] = None) -> None:
    """``facts.readback``: the budget, the outputs' share (:func:`gate_share`, a floor), the
    record's (direct), the whole dispatch (:func:`dispatch_share`; refuses on plan numbers,
    may_refuse on estimates), and the largest single output, which the base reads back
    whole and the worker refuses past the budget."""
    from .. import abi as _abi
    from . import runner
    rb = planning.get("readback_bytes")
    budget = budget_bytes(rb)
    out: Dict[str, Any] = {"budget_bytes": budget,
                           "from": "request (readback_bytes)" if rb else
                                   "default (KSCOPE_READBACK_TOTAL_BYTES)"}
    try:
        share = gate_share(args_spec, shards, arch=planning["arch"], gpu_state=gpu_state,
                           readback_bytes=rb)
        out["outputs_alone"] = {"bytes": share["bytes"], "shards": int(shards)}
    except Exception as e:  # noqa: BLE001
        out["outputs_alone"] = {"unknown": f"{type(e).__name__}: {e}"}
    rec = facts_out.get("record_bytes") or {}
    if rec.get("all_warps") is not None:
        out["record"] = int(rec.get("requested_warps", rec["all_warps"]))
    floor_said = any(b["class"] == "readback" and b["code"] == "ktime_no_budget"
                     and b.get("leg") in ("outputs", "record") for b in blockers)
    if clock:
        sev = "refuses" if basis == "plan" else "may_refuse"
        said = {"plan": "", "candidate": " (at the planner's best candidate when its "
                "search was cut, or with its refit left open: a longer search, or the run's "
                "own count, may need fewer shards, another ring or points left out)"}.get(
                    basis, " (at a record estimated before the plan: an upper bound)")
        try:
            d = dispatch_share(args_spec, clock, arch=planning["arch"], gpu_state=gpu_state,
                               readback_bytes=rb)
            out["dispatch"] = dict(d, basis=basis)
            if not d["fits"] and not floor_said:
                limit = int(d.get("limit_bytes", budget))
                over = (f"the {limit} B one dispatch may bring back" if limit > budget
                        else f"the {budget} B read-back budget")
                blockers.append(_blocker(
                    "readback", "ktime_no_budget", sev, [],
                    f"the dispatch reads back {d['bytes']} bytes over {d['launches']} "
                    f"launches (the outputs, read {d['outputs_read']}, and each measured "
                    f"launch's clock buffer), over {over}: the "
                    "dispatch refuses it" + said,
                    f"readback_bytes of at least {d['bytes']} on the request; a smaller "
                    "record (capture_mode direct: fewer warps, facts.record_bytes); or "
                    "fewer points", leg="dispatch", detail={"need_bytes": d["bytes"],
                                                            "budget_bytes": budget}))
        except KtimeError as e:
            out["dispatch"] = {"refused": e.code, "basis": basis,
                               **{k: v for k, v in (e.detail or {}).items()
                                  if k in ("need_bytes", "budget_bytes", "buffer_words")}}
            if e.code == "ktime_no_budget" and not floor_said:
                blockers.append(_blocker(
                    "readback", "ktime_no_budget", sev, [],
                    f"{e} (the dispatch the run makes: the outputs and each measured "
                    "launch's clock buffer together)" + said,
                    "readback_bytes on the request, ktime_compare indices on the "
                    "tolerance-compared buffer, an exact compare, a smaller record "
                    "(capture_mode direct: fewer warps), or fewer shards",
                    leg="dispatch", detail=_slim(e.detail)))
        except Exception as e:  # noqa: BLE001
            out["dispatch"] = {"unknown": f"{type(e).__name__}: {e}"}
    else:
        out["dispatch"] = {"unknown": "no record size before the plan (the planner did "
                                      "not finish): the floor above is what is known"}
    big = None
    for pi, a in enumerate(runner.gated_args(args_spec)):
        if isinstance(a, dict) and a.get("kind") == "buffer":
            n = int(a.get("read_back") or 0) * _abi.ELEM_BYTES.get(a.get("elem"), 8)
            if big is None or n > big[1]:
                big = (pi, n)
    if big is not None:
        out["largest_output"] = {"param": big[0], "bytes": big[1]}
        if big[1] > budget:
            blockers.append(_blocker(
                "readback", "ktime_no_budget", "refuses", [],
                f"param {big[0]} reads back {big[1]} bytes on the base launch, over "
                f"the {budget} B read-back budget: the worker refuses it at the "
                "base's warm-up, after every shard is built",
                f"readback_bytes of at least {big[1]} on the request, or a smaller "
                "read_back on that buffer (ktime_compare indices)", leg="largest_output",
                detail={"param": big[0], "bytes": big[1], "budget_bytes": budget}))
    out["note"] = ("outputs_alone: what the numeric gate's launches read of the plan's "
                   "outputs, the clock buffer apart (the floor); record: one measured "
                   "launch's clock buffer; dispatch: both together, as the run's one "
                   "dispatch reads them (the outputs whole, or lean past the budget: the "
                   "base alone whole), which must fit the budget, or dispatch.limit_bytes "
                   "where that is above it (each of the two fits the budget alone)")
    facts_out["readback"] = out



def estimate(rows: int, measurement_shards: int, duration_shards: int, *,
             exact: bool, why: str, plan_s: Optional[float] = None,
             cut: bool = False) -> dict:
    """Shards and build seconds: each batch costs max(BUILD_BASE_S, BUILD_S_PER_ROW_SHARD x
    rows), in rounds of the driver's build parallelism."""
    from . import driver
    shards = int(measurement_shards) + int(duration_shards)
    per = max(BUILD_BASE_S, BUILD_S_PER_ROW_SHARD * int(rows))
    jobs = driver.build_jobs(shards, rows) if shards else 1
    rounds = -(-shards // max(1, jobs)) if shards else 0
    return {"measurement_shards": int(measurement_shards),
            "duration_shards": int(duration_shards),
            "shards_exact": bool(exact), "lower_bound": not exact,
            "shards_from": why,
            "rows": int(rows),
            "shard_batch_s": round(per, 1),
            "build_jobs": jobs, "build_rounds": rounds,
            "build_wall_s": round(rounds * per, 1),
            "build_cpu_s": round(shards * per, 1),
            "per_row_shard_s": BUILD_S_PER_ROW_SHARD,
            **({"plan_s": round(plan_s, 1)} if plan_s is not None else {}),
            **({"_cut": True} if cut else {}),
            **({"duration_note": "the duration control is counted: a detailed "
                                 "capture of the entry and the exit plans one "
                                 "where it fits, and a register-tight plan may not"}
               if not exact and duration_shards else {}),
            "note": (f"each shard batch = max({BUILD_BASE_S:.0f} s, "
                     f"{BUILD_S_PER_ROW_SHARD} s x rows), calibrated on c53's Llama-1B "
                     "megakernel (~10,240 rows: 454-470 s a shard); batches run in "
                     "build_rounds; a jump table or a call can make a batch longer; "
                     "a real run plans first (plan_s), then builds")}



def run_check(cubin: bytes, function: str, *, planning: dict, args_spec=(), meta=(),
              gpu_state=None, plan_budget_s: Optional[float] = None,
              vouched: bool = False, probe_state=None,
              workdir: Optional[str] = None, extra_blockers=(),
              probe_plan=None, line_of=None,
              started: Optional[float] = None, fast: bool = False) -> dict:
    """:func:`_run_check` with the census read once for the check and its planner.
    ``extra_blockers``: the caller's own records; ``probe_plan``: runs the probe capture's
    plan and returns its refusal or None; ``line_of``: line-table line -> the user's line;
    ``started``: the op's start, from which the target counts; ``fast``: the fast pass
    (:func:`_fast_scan`) instead of the liveness, census and planner."""
    from . import dual
    from . import pristine as pristine_mod
    with pristine_mod.census_memo(), dual.copy_mode(planning.get("dual_copy"),
                                                    planning.get("capture_mode", "detailed"),
                                                    planning):
        return _run_check(cubin, function, planning=planning, args_spec=args_spec,
                          meta=meta, gpu_state=gpu_state, plan_budget_s=plan_budget_s,
                          vouched=vouched, probe_state=probe_state, workdir=workdir,
                          extra_blockers=extra_blockers, probe_plan=probe_plan,
                          line_of=line_of, started=started, fast=fast)


def _run_check(cubin: bytes, function: str, *, planning: dict, args_spec=(), meta=(),
               gpu_state=None, plan_budget_s: Optional[float] = None,
               vouched: bool = False, probe_state=None,
               workdir: Optional[str] = None, extra_blockers=(),
               probe_plan=None, line_of=None,
               started: Optional[float] = None, fast: bool = False) -> dict:
    """Every blocker of a ktime request in one CPU pass. ``planning``: the real run's planning
    keywords; ``args_spec``/``meta``: resolved launch arguments; ``vouched``: the base is
    unedited compiler output; ``fast``: no liveness, census or planner. Never raises a
    KtimeError: a failing check is a record."""
    from . import plan as plan_mod
    from . import pristine as pristine_mod
    from . import select as select_mod
    from . import preflight
    now = time.monotonic()
    t0 = now if started is None else min(float(started), now)
    timings: Dict[str, float] = {}
    if now - t0 > 0.005:
        timings["before_check"] = round(now - t0, 2)

    def lap(name, t):
        timings[name] = round(time.monotonic() - t, 2)

    arch = planning["arch"]
    capture_mode = planning.get("capture_mode", "detailed")
    loops = planning.get("loops", "last")
    blockers: List[dict] = []
    notes: List[str] = []
    cut: List[dict] = []
    facts_out: Dict[str, Any] = {"arch": arch, "function": function,
                                 "capture_mode": capture_mode, "loops": loops}

    t = time.monotonic()
    blockers += [dict(b) for b in extra_blockers or ()]
    blockers += _dispatch_blockers(args_spec, meta, gpu_state)
    lap("dispatch", t)

    state = probe_state or preflight.probe_capability()
    facts_out["probe"] = {"state": state[0], "why": state[1]}
    if capture_mode == "probe":
        if state[0] != preflight.PROBE_YES:
            blockers.append(_blocker(
                "probe", "ktime_run_failed",
                "refuses" if state[0] == preflight.PROBE_NO else "may_refuse", [],
                preflight.probe_note(state),
                "capture_mode 'detailed' (the SASS-level capture) with points.marks, "
                "or a deployment that advertises the capability"))
        if probe_plan is not None:
            try:
                err = probe_plan()
            except KtimeError as e:
                err = e
            if err is not None:
                blockers.append(_blocker("probe", err.code, "refuses", [], str(err),
                                         "the message names the fix",
                                         detail=_slim(err.detail)))
        notes.append("probe mode recompiles the source with real stores: the "
                     "SASS-level checks (registers, schedule, jump tables) do not "
                     "apply to it")
        return _finish(blockers, facts_out, None, notes, timings, t0, cut)

    # Shared memory and the readback floor at one cubin, before the decode so a function the
    # decoder refuses still gets them.
    smem = _smem_facts(cubin, function, arch, planning.get("block", (32, 1, 1)),
                       planning.get("shmem", 0))
    facts_out["smem"] = smem
    if capture_mode in _SASS_MODES:
        _readback(args_spec, 1, arch, gpu_state, planning, blockers)
    if fast:
        _fast_scan(cubin, function, planning, blockers, facts_out, timings, cut, notes,
                   workdir, line_of)
        out = _finish(blockers, facts_out, None, notes, timings, t0, cut)
        out["suggest"] = _suggest(planning, blockers, None, facts_out)
        return out

    t = time.monotonic()
    raw: List[tuple] = []
    try:
        rows, facts, masked = _decode(cubin, function, arch, raw)
    except KtimeError as e:
        blockers.append(_blocker("decode", e.code, "refuses", [], str(e),
                                 "see why", detail=e.detail))
        return _finish(blockers, facts_out, None, notes, timings, t0, cut)
    except Exception as e:  # noqa: BLE001
        # A cubin nvdisasm cannot read: the real plan fails the same way.
        blockers.append(_blocker("decode", "ktime_decode", "refuses", [],
                                 f"the function could not be decoded "
                                 f"({type(e).__name__}: {e})",
                                 "rebuild the cubin; check the function name"))
        return _finish(blockers, facts_out, None, notes, timings, t0, cut)
    lap("decode", t)
    shown = list(facts.texts)
    for i, t_ in (masked or {}).items():
        shown[i] = t_
    R = _Rows(cubin, facts.function, shown, facts.addrs, workdir, line_of=line_of)
    facts_out.update(rows=len(facts.texts), regcount=facts.regcount,
                     symbol=facts.function)
    for kind, item, extra in raw:
        if kind == "opaque_rw":
            e = item
            blockers.append(_blocker(
                "opaque", e.code, "refuses", [R.row(i) for i in extra], str(e),
                "time a build without these opcodes, or report them to sass-isa "
                "(sass_rw in tools/stall adds the rule)",
                opcodes=list((e.detail or {}).get("opcodes") or ())))
            notes.append(f"the {len(extra)} row(s) of opcodes sass_rw has no rule "
                         "for were read as NOP for every check after the decode")
        else:
            r = item
            row = r.get("row")
            blockers.append(_blocker(
                "control_flow", r.get("code") or "ktime_cfg_unresolved", "refuses",
                [R.row(row)] if isinstance(row, int) else [],
                r.get("message") or r.get("why") or "",
                "the message names the fix", kind=r.get("kind"),
                **({"callee": r["callee"]} if r.get("callee") else {})))

    _control_flow_blockers(facts.texts, R, blockers, facts_out,
                           hinge_of=lambda: _landing_bound_bsyncs(facts),
                           landings=getattr(facts, "brx_targets", None))

    t = time.monotonic()
    lv, opaque, trust = _liveness(facts, arch)
    lap("liveness", t)
    if opaque:
        blockers.append(_blocker(
            "opaque", "ktime_liveness_poisoned", "may_refuse", [R.row(i) for i in opaque],
            f"{len(opaque)} row(s) reachable from the entry carry an opcode the "
            "register model cannot read (regflow poisons it), so ktime treats every "
            "register as in use there: a point whose stamp would live across one "
            "gets no home and is left out by name (D7.2), and only a kernel where "
            "no point fits refuses (ktime_no_budget)",
            "time a build without that instruction (an L2 prefetch can be left out "
            "of a timing build), or report the opcode (sass-isa adds its rule to "
            "sass_rw in tools/stall)"))
    seen_codes = {(b["code"], tuple(r["idx"] for r in b["rows"])) for b in blockers}
    for e in trust:
        rows_ = [i for i in ((e.detail or {}).get("rows") or ()) if isinstance(i, int)]
        if e.code == "ktime_liveness_poisoned" and (e.detail or {}).get("reason") == "opaque":
            continue  # listed whole above
        key = (e.code, tuple(rows_))
        if key in seen_codes:
            continue
        blockers.append(_blocker("liveness", e.code, "refuses",
                                 [R.row(i) for i in rows_], str(e),
                                 "the message names the fix"))

    # ptxas's own schedule as the verifier sees it; the verifier and the waiver's first verdict
    # take seconds on 8.4K rows (~10 s), so they get a share of the target.
    t = time.monotonic()
    judge_s = max(CENSUS_MIN_S, CENSUS_SHARE * CHECK_TARGET_S - (time.monotonic() - t0))
    census = pristine_mod.census(facts, judge_budget_s=judge_s)
    lap("census", t)
    unjudged = sum(1 for r in census.get("records") or () if r.get("waiver_unjudged"))
    if unjudged:
        waivable = sum(1 for r in census.get("records") or () if r.get("waivable_class"))
        cut.append({"check": "census", "why": (
            f"the pristine waiver's verdict on {unjudged} of {waivable} waivable "
            f"pair(s) was not computed within {judge_s:.0f} s (each is listed with "
            "waiver_unjudged; a build judges them)")})
    for w in census.get("warnings", ()):
        if "census of the compiler's own schedule was skipped" in w:
            # No scheduler of record: every SASS edit refuses.
            blockers.append(_blocker(
                "pristine_schedule", "sched_unavailable", "refuses", [], w,
                "install the scheduler bundle (SASS_SCHED_DATA / the stall checkout)"))
        elif "census of the compiler's own schedule failed" in w:
            blockers.append(_blocker(
                "pristine_schedule", "census_failed", "unknown", [], w,
                "whether ptxas's own pairs refuse is unknown until a build"))
        elif "not checked" in w:
            notes.append(w)
    _census_blockers(census.get("records") or (), R, blockers, vouched,
                     _builds_schedule(planning))
    facts_out["pristine_pairs"] = len(census.get("records") or ())

    t = time.monotonic()
    points, sel = [], None
    try:
        sel = select_mod.parse(planning.get("points"), bool(planning.get("quick")),
                               planning.get("warps"))
        latency = planning.get("latency") or LATENCY_DEFAULT
        in_direct = capture_mode == "direct"
        if in_direct:
            # The latency a direct build measures, and producers kept to the wait's block, as
            # the build plans them (driver/request.py _direct_rules, D17).
            from . import direct as direct_mod
            latency, _kept = direct_mod.direct_latency(latency, planning.get("latency"),
                                                       log=loops == "immediate")
        # the build's stamp rule, so the count is the build's (a point no stamp may take is not
        # timed); a hang or a direct build runs no ring, whatever loops the request names
        from .driver.planner import stamp_rule_for
        rule = stamp_rule_for("last" if capture_mode in ("hang", "direct") else loops, arch)
        points = list(plan_mod.discover_points(
            facts, selection=sel, latency=latency, producer_block=in_direct,
            stamp_rule=rule).points)
    except KtimeError as e:
        blockers.append(_blocker("selection", e.code, "refuses", [], str(e),
                                 "fix the points request", detail=e.detail))
    facts_out["points"] = {"selected": len(points),
                           "by_kind": _count(p.kind for p in points)}
    from . import driver as _driver
    direct = _driver.direct_ur_for(arch, planning.get("ur_capture", "auto"), [])
    threads = math.prod(int(d) for d in (list(planning.get("block") or (0,)) + [1, 1])[:3])
    if lv is not None and not trust:
        regs = _register_facts(lv, facts, points, R, direct, threads, arch)
        facts_out["registers"] = regs
        _register_blockers(regs, points, capture_mode, blockers)
    elif lv is not None and opaque and all(
            e.code == "ktime_liveness_poisoned" for e in trust):
        # With the poisoned rows as NOP: the next wall a build without the opcode meets.
        import copy
        masked_facts = copy.copy(facts)
        masked_facts.texts = [("NOP ;" if i in set(opaque) else t_)
                              for i, t_ in enumerate(facts.texts)]
        lv2, op2, trust2 = _liveness(masked_facts, arch)
        if lv2 is not None and not op2 and not trust2:
            regs = _register_facts(lv2, facts, points, R, direct, threads, arch)
            regs["assumes"] = (f"the {len(opaque)} opaque row(s) absent (read as "
                               "NOP): what a build without them would have free")
            facts_out["registers"] = regs
            _register_blockers(regs, points, capture_mode, blockers)
        else:
            facts_out["registers"] = {"unknown": "the liveness cannot be trusted "
                                                 "even without the opaque rows"}
    elif lv is not None:
        facts_out["registers"] = {"unknown": "the liveness cannot be trusted "
                                             "(see the liveness/opaque blockers)"}
    lap("registers", t)

    # The ring, where a selected point sits in a loop (else loops 'ring'/'early' runs as 'last'
    # unless ring_scope is 'all'). Global-memory rings use no shared memory.
    from .model import RING_LOOP_MODES, RING_STORAGE_DEFAULT
    in_loop = bool(loop_points(points))
    ring_storage = planning.get("ring_storage", RING_STORAGE_DEFAULT)
    if loops in RING_LOOP_MODES and ring_storage != "global" and in_loop and not smem["ring"]["fits"]:
        blockers.append(_blocker(
            "smem", "ktime_ring_budget", "refuses", [],
            (f"loops '{loops}' needs at least {smem['ring']['min_bytes_per_warp']} B per "
             f"warp ({smem['ring']['min_bytes_per_cta']} B per CTA of "
             f"{smem['warps_per_cta']} warps); the kernel leaves "
             f"{smem['free_per_cta']} B of {smem['per_cta_max']} free per CTA")
            if smem["ring"]["plans_on_arch"] else
            f"loops '{loops}' does not plan on {arch} (model.SMEM_BASE_MEASURED)",
            "loops 'last', ring_storage='global', or a launch with less dynamic shared memory"))

    t = time.monotonic()
    # Only SASS-level captures dispatch through runner.run_build. One measurement shard; the
    # duration control counts only for the estimate's words.
    kinds = {p.kind for p in points}
    # The duration control as the serve resolved it, else not quick.
    duration = planning.get("duration")
    if duration is None:
        duration = not bool(planning.get("quick"))
    min_shards = 1 + (1 if capture_mode == "detailed" and {"entry", "exit"} <= kinds
                      and duration else 0)
    # The floor stays at one cubin until the planner gives the count.
    lap("readback", t)

    est = None
    held: Dict[str, Any] = {}
    hard = any(b["severity"] == "refuses" and b["class"] in
               ("decode", "opaque", "liveness", "control_flow", "selection")
               for b in blockers)
    if hard:
        notes.append("the planner was not run: a blocker above refuses it first")
        est = estimate(len(facts.texts), 1, min_shards - 1, exact=False,
                       why="a lower bound: the planner would refuse first")
    else:
        left = CHECK_TARGET_S - (time.monotonic() - t0)
        budget = plan_budget_s if plan_budget_s is not None else left
        if plan_budget_s is None and left < PLAN_MIN_S:
            # The target is spent: answer now with the planner's part left as a cut.
            est = _unplanned(len(facts.texts), min_shards, points, cut=True,
                             why=f"a lower bound: the check had {max(0.0, left):.0f} s of "
                                 f"its {CHECK_TARGET_S:.0f} s target left (counted from the "
                                 f"op's start) and the planner needs at least "
                                 f"{PLAN_MIN_S:.0f} s; a real run plans first")
        else:
            est = _bounded_plan(cubin, facts, planning, budget, min_shards,
                                blockers, R, args_spec, gpu_state, timings, points,
                                holder=held)
    if est is not None and est.pop("_cut", False):
        cut.append({"check": "plan", "why": est["shards_from"]})
    # most points without a register home -> name the captures needing none (not
    # behind a hard blocker, which every capture meets first).
    direct_seen: Dict[str, Any] = {}

    def direct_homes():
        direct_seen["got"] = _direct_homes(
            cubin, function, planning,
            min(CHECK_TARGET_S - (time.monotonic() - t0),
                PLAN_BUDGET_S if plan_budget_s is None else float(plan_budget_s)),
            getattr(sel, "warps", None))
        return direct_seen["got"]
    if not hard:
        _homeless_finding(capture_mode, est, facts_out.get("registers"), arch, state[0],
                          blockers, direct_homes)
    # The read-back shares and direct capture's record and log, with and without the filter.
    plan = held.get("plan")
    mine = None
    if capture_mode == "direct":
        try:
            planned = _plan_direct(plan) if plan is not None else None
            from . import dual
            with dual.sized_as_built(sel):
                mine = _direct_facts(planning, sel, points, facts, planned, blockers,
                                     facts_out)
        except Exception as e:  # noqa: BLE001
            facts_out["record_bytes"] = {"unknown": f"the direct record could not be "
                                                    f"sized ({type(e).__name__}: {e})"}
    if capture_mode in _SASS_MODES:
        shards = (est["measurement_shards"] + est["duration_shards"]
                  if est is not None and est.get("shards_exact") else min_shards)
        clock, basis = None, None
        try:
            if plan is not None:
                # A dual-copy build's measured record is the request's own, not this plan's.
                clock = _clock_words(plan, mine["record_bytes"]
                                     if mine and not mine["plan_record"] else None)
                # A search cut short keeps its best candidate so far, which a longer one may
                # beat, and so does a plan whose ring refit the time left kept open (skipped
                # for the check's own short budget): its dispatch
                # may refuse, not will. Not a search budget_shaped for another reason, whose
                # record no longer run makes smaller.
                search = (plan.summary().get("work") or {}).get("candidate_search") or {}
                open_ = not search.get("complete", True) or bool(search.get("refit_open"))
                basis = "candidate" if open_ else "plan"
            elif mine is not None:
                clock = [-(-int(mine["record_bytes"]) // 4)] * max(1, int(shards))
                basis = mine["basis"]
        except Exception:  # noqa: BLE001
            clock = None
        _readback_facts(args_spec, shards, planning, gpu_state, facts_out, blockers,
                        clock, basis)
    R.resolve(blockers, _example_rows(facts_out))
    out = _finish(blockers, facts_out, est, notes, timings, t0, cut)
    out["suggest"] = _suggest(planning, blockers, est, facts_out, direct_seen.get("got"))
    return out


# The blocker classes no other capture_mode, loops or warps filter gets past.
_NO_REQUEST_CLASSES = ("decode", "opaque", "liveness", "control_flow", "selection",
                       "pristine_schedule", "dispatch", "plan", "probe")


def _planner_record_over(b: dict) -> bool:
    """The planner's refusal of a direct record over the read-back budget. Its detail names the
    buffer, unlike the register refusals it makes under the same code, which fewer warps do not
    cure."""
    return (b["class"] == "plan" and b["code"] == "ktime_no_budget"
            and (b.get("detail") or {}).get("buffer_bytes") is not None)


def _counters_off_arch(b: dict) -> bool:
    """capture_mode 'counters' refused on an arch it does not build for, which another
    capture_mode cures (counters.validate_arch)."""
    from .counters import NOT_ON_ARCH
    return (b.get("detail") or {}).get("reason") == NOT_ON_ARCH


def _suggest(planning: dict, blockers: List[dict], est: Optional[dict], facts_out: dict,
             direct_got=None) -> dict:
    """A copy-ready ``ktime`` request that gets past this check's blockers: the request's own
    capture_mode, loops, quick and points, changed only where a blocker names the change (loops
    'last' for a ring that does not fit, a warps range for a direct record over the budget,
    capture_mode 'direct' where its planner homes more points than the detailed plan, capture_mode
    'lifetime' for 'counters' on an arch it does not build for).
    ``checked`` is true only when this check planned exactly that request with no certain
    blocker; ``request`` is None when a blocker refuses every request."""
    req: Dict[str, Any] = {"capture_mode": planning.get("capture_mode", "detailed"),
                           "loops": planning.get("loops", "last")}
    if planning.get("quick"):
        req["quick"] = True
    points = planning.get("points")
    if hasattr(points, "request"):
        # the serve's parsed Selection: its echo is the request (JSON), with the warps filter
        # and quick beside the points as a ktime request spells them
        points = dict(points.request())
        points.pop("quick", None)
        warps = points.pop("warps", None)
        if warps:
            req["warps"] = warps
    if points:
        req["points"] = points
    if planning.get("warps"):
        req["warps"] = planning["warps"]
    codes = {b["code"] for b in blockers}
    fit = (facts_out.get("record_bytes") or {}).get("fit")
    # a direct record over the read-back budget, as this check measured it or as the planner
    # refused it (then the check drops its own record blocker, run_check's planner_said)
    record_over = bool(fit and fit.get("warps")) and any(
        b["code"] == "ktime_no_budget" and (b.get("leg") == "record" or _planner_record_over(b))
        for b in blockers)
    off_arch = any(_counters_off_arch(b) for b in blockers)
    # the planner's refusals the changes below cure, so they do not make the request hopeless
    curable = {"ktime_ring_budget"} | ({"ktime_no_budget"} if record_over else set())
    stuck = sorted({b["code"] for b in blockers
                    if b["severity"] == "refuses" and b["class"] in _NO_REQUEST_CLASSES
                    and not _counters_off_arch(b)} - curable)
    if stuck:
        return {"request": None, "checked": False,
                "why": "no capture_mode, loops or warps filter gets past "
                       + ", ".join(stuck) + ": each blocker's fix names what to change"}
    changed = []
    if off_arch:
        req["capture_mode"] = "lifetime"
        changed.append("capture_mode 'lifetime': 'counters' does not build for this arch")
    if "ktime_ring_budget" in codes:
        req["loops"] = "last"
        changed.append("loops 'last': the ring does not fit in shared memory")
    if record_over:
        # as the serve's retry narrows it (ktime_ops._fewer_warps): the fit replaces the request's
        # warp and CTA ranges, and its other fields, such as its SMs, still narrow it
        kept = {k: v for k, v in (req.get("warps") or {}).items()
                if k not in ("ctas", "warp_ranges", "cta_ranges")}
        req["warps"] = dict(kept, **fit["warps"])
        changed.append("warps: the most warps whose direct record fits the read-back budget")
    planned = (est or {}).get("planned_points")
    if (req["capture_mode"] == "detailed" and isinstance(direct_got, tuple)
            and planned is not None and direct_got[0] > int(planned)):
        req["capture_mode"] = "direct"
        changed.append(f"capture_mode 'direct': its planner homes {direct_got[0]} of "
                       f"{direct_got[1]} points, the detailed plan {planned}")
    certain = [b["code"] for b in blockers if b["severity"] == "refuses"]
    checked = not changed and not certain and bool((est or {}).get("shards_exact"))
    if checked:
        why = "this request, as planned by this check with no certain blocker"
    elif changed:
        # the fast check cuts the ring, record and direct-home facts each change rests on
        why = "; ".join(changed) + ": run ktime {check: \"full\"} with it to confirm"
    else:
        why = ("the request as asked; this check did not plan it to the end"
               + (f" and it still refuses on {', '.join(sorted(set(certain)))}" if certain else ""))
    return {"request": req, "checked": checked, "why": why}


def _example_rows(facts_out: dict) -> List[dict]:
    regs = facts_out.get("registers") or {}
    out = []
    for k in ("waits", "marks", "regions"):
        out += list((regs.get(k) or {}).get("examples") or ())
    out += list(regs.get("loops") or ())
    return out


def _count(items) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for x in items:
        out[x] = out.get(x, 0) + 1
    return out


#: the census rules of the pairs schedule "force" may ship, the barrier walk's S1 to S7
#: (kerneltools' sched_waiver._why_not_forced); a pair the pristine waiver refuses is otherwise
#: a fixed-latency floor ("floor"), which force never ships
_FORCE_SHIPS_RULES = frozenset(f"S{n}" for n in range(1, 8))


def _force_may_ship(r: dict) -> bool:
    """Whether schedule "force" may ship the census pair ``r``, by the conditions of kerneltools'
    sched_waiver._why_not_forced that the census can see: one of the barrier walk's rules S1 to
    S7, on two rows, and no overflow summary (note token "unsb-overflow"), which names only the
    newest of the writes it folds."""
    p, c = r.get("producer"), r.get("consumer")
    return (r.get("rule") in _FORCE_SHIPS_RULES
            and "unsb-overflow" not in (r.get("note") or "").split(",")
            and p is not None and c is not None and p.get("row") != c.get("row"))


def _whole_grid(planning: dict) -> bool:
    """Whether driver/builder.py:_blocks_build builds the request's ``blocks`` as the ordinary
    build: a range that names every block of the grid and passes the checks the builder makes
    before that branch, in its order (blocks.validate_blocks and refuse_unsupported, the grid,
    the size law; blocks.refuse_split_cluster passes every whole grid). False for a range the
    builder refuses first, whose every build refuses."""
    from . import blocks as blocks_mod
    from . import driver
    from . import dual
    from .model import WarpFilter
    grid, block = planning.get("grid", (1, 1, 1)), planning.get("block", (32, 1, 1))
    try:
        first, last = blocks_mod.validate_blocks(planning.get("blocks"))
        blocks_mod.refuse_unsupported(planning.get("capture_mode", "detailed"),
                                      planning.get("loops", "last"),
                                      dual.request_selection(planning))
        n = blocks_mod.check_grid(first, last, grid)
        driver.warp_slot_count(grid, block, WarpFilter(ctas=(first, last)))
    except (KtimeError, TypeError, ValueError):
        return False
    return first == 0 and last == n - 1


def _builds_schedule(planning: dict) -> str:
    """The schedule value under which a build of this capture may get past a pair a proven build
    refuses, as driver/builder.py:_scheduled_build decides it, and "proven" when no
    build may. It is an allow-list: the request's own value only for a capture with such a
    build, and "proven" for every other, whose pristine pairs the waiver refuses keep the words
    they had before the reported case. A hang capture builds as proven, and so does stage 2 of a block range
    that leaves blocks out and of a dual copy; with dual_copy "on" no single copy is built
    instead, while with "auto" the single copy a refused dual copy falls back to builds under
    the request's value. A value outside schedule.VALUES is the planner's refusal to name, so it
    counts as proven here."""
    from . import schedule as sched_mod
    try:
        asked = sched_mod.validate_schedule(planning.get("schedule"))
    except KtimeError:
        return sched_mod.PROVEN
    if (planning.get("capture_mode") == "hang" or planning.get("dual_copy") == "on"
            or (planning.get("blocks") is not None and not _whole_grid(planning))):
        return sched_mod.PROVEN
    return asked


def _census_blockers(records, R: _Rows, blockers: List[dict], vouched: bool,
                     asked: str) -> None:
    """The verifier's pairs in ptxas's own schedule by verdict. A pair refused even on unedited
    words refuses every build under schedule "proven", and under "force" when force cannot ship
    it (_force_may_ship); under the other values, and under "force" for a pair it may ship, it
    may refuse, as the build may free, re-solve or force it. A never-waived
    class may refuse; a waivable pair is waived only if the instrumentation keeps its cover,
    and only for a vouched base. ``asked``: the value under which a build may get past such a
    pair (_builds_schedule)."""
    from . import schedule as sched_mod
    groups: Dict[tuple, List[dict]] = {}
    for r in records:
        if r.get("rule") == "X3":
            key = ("control_flow", "cfg_fallback", "refuses", "cfg")
        elif r.get("waiver_refuses"):
            past = (not sched_mod.refuses_before_build(asked)
                    and (asked != sched_mod.FORCE or _force_may_ship(r)))
            key = ("pristine_schedule", "ktime_sched_verify",
                   "may_refuse" if past else "refuses", "waiver_refuses")
        elif r.get("never_waived") or not vouched:
            key = ("pristine_schedule", "ktime_sched_verify", "may_refuse", "never_waived")
        else:
            key = ("pristine_schedule", "pristine_waivable", "may_refuse", "waivable")
        groups.setdefault(key, []).append(r)
    for (cls, code, sev, verdict), recs in groups.items():
        rows, pairs = [], []
        for r in recs:
            p, c = r.get("producer"), r.get("consumer")
            pr = R.row(p["row"]) if p else None
            cr = R.row(c["row"]) if c else None
            for x in (pr, cr):
                if x is not None and all(x["idx"] != y["idx"] for y in rows):
                    rows.append(x)
            pairs.append({"rule": r.get("rule"), "kind": r.get("kind"),
                          "reg": r.get("reg"), "note": r.get("note"),
                          "producer": pr and {"idx": pr["idx"], "pc": pr["pc"]},
                          "consumer": cr and {"idx": cr["idx"], "pc": cr["pc"]},
                          **({"waiver_refuses": r["waiver_refuses"]}
                             if r.get("waiver_refuses") else {}),
                          **({"waiver_unjudged": True}
                             if r.get("waiver_unjudged") else {})})
        kinds = _count(f"{r.get('rule')} {r.get('kind')}" for r in recs)
        what = ", ".join(f"{n} {k}" for k, n in sorted(kinds.items()))
        if code == "cfg_fallback":
            why = (f"the verifier's CFG walk gives up on the compiler's own words "
                   f"({what}): the scheduler of record falls back on this function, "
                   "and an instrumented build refuses ktime_sched_verify")
            fix = _cfg_fallback_fix(recs)
        elif verdict == "waiver_refuses" and sev == "refuses":
            why = (f"{len(recs)} dependenc(ies) in ptxas's own schedule ({what}) that "
                   "the verifier flags and the pristine waiver refuses even on the "
                   "unedited words: every build refuses ktime_sched_verify over them")
            fix = ("a source change that moves these rows (pairs[].waiver_refuses "
                   "says why each is refused); the rows are the compiler's, not ktime's")
        elif verdict == "waiver_refuses":
            why = (f"{len(recs)} dependenc(ies) in ptxas's own schedule ({what}) that "
                   "the verifier flags and the pristine waiver refuses even on the "
                   "unedited words: a proven build refuses ktime_sched_verify over them, "
                   f"and {_schedule_past_pairs(asked, sched_mod)}")
            fix = ("nothing to do before a build; if the build refuses over them, a source "
                   "change that moves these rows avoids them (pairs[].waiver_refuses says why "
                   "each is refused); the rows are the compiler's, not ktime's")
        elif code == "pristine_waivable":
            why = (f"{len(recs)} dependenc(ies) in ptxas's own schedule ({what}) the "
                   "verifier flags; the build waives each only when the instrumented "
                   "words keep its spacing and cover, else it refuses ktime_sched_verify")
            fix = ("nothing to do before a build; if one refuses, fewer points near "
                   "these rows (points.skip) keep their spacing")
        else:
            why = (f"{len(recs)} dependenc(ies) in ptxas's own schedule ({what}) the "
                   "verifier flags, of a class the pristine waiver "
                   + ("never waives" if vouched else
                      "waives only for the compiler's own output (this cubin is a patch "
                      "or an imported binary, so nothing is waived)")
                   + ": a build may refuse ktime_sched_verify over them")
            fix = ("time the base build (patch 0) of a source, which the waiver "
                   "vouches for" if not vouched else
                   "a source change that moves these rows; they are the compiler's")
        blockers.append(_blocker(cls, code, sev, rows, why, fix, pairs=pairs[:ROWS_NAMED],
                                 n_pairs=len(recs)))


def _schedule_past_pairs(asked: str, sched_mod) -> str:
    """What a build under ``asked`` (any value but "proven") does with a pair the pristine
    waiver refuses on ptxas's own words, and how such a run is labelled (the reported case; schedule.py's
    docstring is the contract)."""
    name = f'schedule "{asked}"' + (" (the default)" if asked == sched_mod.DEFAULT else "")
    if asked == sched_mod.REPAIR:
        return (f"{name} may then free those pairs' own rows of your kernel and build again, "
                "so a build may still refuse, and a run whose rows it changed is labelled "
                f'"{sched_mod.CHANGED_TITLE}"')
    if asked == sched_mod.RESCHEDULE:
        return (f"{name} lets the scheduler re-solve your kernel's control words, so a build "
                "may still refuse, and a run whose rows it changed is labelled "
                f'"{sched_mod.CHANGED_TITLE}"')
    if asked == sched_mod.FORCE:
        return (f"{name} then builds again, shipping as they are the pairs of two of your "
                "kernel's own rows that the barrier walk judged (rules S1 to S7), so a build "
                "may still refuse, and a run that ships one is labelled "
                f'"{sched_mod.UNVERIFIED_TITLE}"')
    raise ValueError(f"no words for schedule {asked!r}: a proven build refuses these pairs")


def _cfg_fallback_fix(recs) -> str:
    """The fix for the verifier's X3 records, by the row each stopped at (``note``: its
    root, or ``visits=N`` for the visit cap). llama1b-mk item 23: unpaired BSYNCs were
    answered with jump-table advice in a kernel with no jump table."""
    notes = {str(r.get("note") or "") for r in recs}
    fix = []
    jump = any(n.startswith(("BRX", "JMX")) for n in notes)
    if jump:
        from . import plan as plan_mod
        fix.append(plan_mod.JUMP_TABLE_ADVICE)
    if "BSYNC" in notes and jump:
        fix.append("a BSYNC the walk cannot pair may be one of the jump table's landings")
    elif "BSYNC" in notes:
        fix.append("a BSYNC the walk cannot pair with one BSSY is a gap in sass-isa's "
                   "control model (sass_sched/cfg.py:bsync_resume), not in the kernel: "
                   "report the function and the rows named here to sass-isa")
    if notes & {"RET", "CALL"}:
        fix.append("a CALL or RET the walk cannot follow comes from a helper call (an "
                   "integer or FP64 divide's slow path, a non-inlined function): a build "
                   "without it has none")
    if any(n.startswith("visits=") for n in notes):
        fix.append("the walk hit its visit cap: an unresolved transfer above usually "
                   "multiplies its paths, so fix that first, else time a smaller function")
    return " ".join(fix) or ("the walk stopped at a transfer it cannot follow (the rows "
                             "named here): report the function to sass-isa")


# The direct planner has no budget check of its own and took ~30 s on a 10K-row kernel, so a
# shorter slice is not started.
DIRECT_HOMES_MIN_S = 30.0


def _direct_homes(cubin: bytes, function: str, planning: dict,
                  slice_s: float, warps=None):
    """``(planned, selected)`` of the same request as capture_mode 'direct', from the direct
    planner under ``slice_s``. Its KtimeError when the direct plan refuses (the finding then
    carries its words); None when the slice is short, the arch lacks direct, or it was cut."""
    from .. import operation_budget as budget_clock
    from . import direct as direct_mod
    from . import driver
    if planning.get("arch") not in direct_mod.DIRECT_ARCHES:
        return None
    # The filter direct refuses is known without a plan.
    why = direct_mod.filter_why(warps)
    if why is not None:
        return KtimeError("ktime_selection", f"capture_mode 'direct': {why}")
    if slice_s < DIRECT_HOMES_MIN_S:
        return None
    kw = dict(planning, capture_mode="direct")
    try:
        with budget_clock.scope(time.monotonic() + slice_s, isolated=True):
            plan = driver.plan_instrumentation(cubin, function, **kw)
    except KtimeError as e:
        return e
    except (budget_clock.BudgetExpired, budget_clock.ToolFailure):
        return None
    cap = plan.summary().get("capture") or {}
    if cap.get("planned_points") is None or not cap.get("selected_points"):
        return None
    return int(cap["planned_points"]), int(cap["selected_points"])


def _homeless_finding(capture_mode: str, est: Optional[dict], regs: Optional[dict],
                      arch: str, probe_state: Optional[str], blockers: List[dict],
                      direct_homes) -> None:
    """A detailed capture where most selected points get no register home is a
    warning naming the captures needing none: direct, with the count its planner homes (only
    where it homes more), and probe, in the probe clause that names the source it needs, where
    the deployment runs it, unless preflight.probe_known says probe mode will not serve this
    request. Not a blocker: the build runs and measures what it homes."""
    from . import direct as direct_mod
    from . import preflight
    if capture_mode != "detailed":
        return
    sel_n = (est or {}).get("selected_points")
    planned = (est or {}).get("planned_points")
    if sel_n and planned is not None:
        if 2 * int(planned) >= int(sel_n):
            return
        homed = int(planned)
        why = (f"the planner homes {planned} of {sel_n} selected point(s): the other "
               f"{int(sel_n) - homed} get no measurement (no register free to the exit "
               "for their stamps, or no room in quick mode's one shard)")
    else:
        recs = [(regs or {}).get(k) or {} for k in ("waits", "marks", "regions")]
        total = sum(int(r.get("sites") or 0) for r in recs)
        walled = sum(int(r.get("no_r_or_ur") or 0) for r in recs)
        if not total or 2 * walled <= total:
            return
        homed = total - walled
        why = (f"{walled} of {total} selected site(s) have no R or UR free to the exit "
               f"at the declared {(regs or {}).get('declared')} registers (the planner "
               "did not run: its count may differ)")
    paths = []
    if arch in direct_mod.DIRECT_ARCHES:
        got = direct_homes()
        if isinstance(got, KtimeError):
            said = " ".join(str(got).split())
            paths.append(f'capture_mode "direct" once its own refusal is met (its planner '
                         f'refuses this request: {got.code}: '
                         + (said if len(said) <= 400 else said[:399] + "…") + ")")
        elif got is None:
            paths.append('capture_mode "direct" (each stamp stored as it is taken, from '
                         'a register dead around its point: no home to the exit, one '
                         'shard; this check with capture_mode "direct" counts what it '
                         'homes)')
        elif got[0] > homed:
            paths.append(f'capture_mode "direct" (each stamp stored as it is taken, from '
                         f'a register dead around its point: its planner homes '
                         f'{got[0]} of {got[1]} here, one shard)')
        else:
            why += (f"; capture_mode \"direct\" homes no more ({got[0]} of {got[1]}: "
                    "no register is dead around most points either)")
    if probe_state == preflight.PROBE_YES and not is_probe_ruled_out():
        # the clause names what probe mode needs of the source, since run_check may know nothing
        # of it, or, where the serve's check passed on a source that keeps blocks, the need only
        # inline SASS's patch of the probe build finds (preflight.probe_known)
        paths.append(preflight.probe_clause((preflight.PROBE_YES, ""),
                                            gain="needs no register home"))
    # the paths are joined by "; or ", because the probe clause may hold an "or" of its own
    fix = (("; or ".join(paths) + "; ") if paths else "") + (
        "register_mode 'lower-occupancy' or max_registers above the declaration; fewer "
        "points (points.marks, points.kinds); the detailed capture still measures the "
        "points it homes")
    blockers.append(_blocker("registers", "ktime_register_wall", "warns", [], why, fix))


def _register_blockers(regs: dict, points, capture_mode: str,
                       blockers: List[dict]) -> None:
    if capture_mode != "detailed":
        return
    for name in ("waits", "marks", "regions"):
        rec = regs.get(name) or {}
        n, walled = rec.get("sites") or 0, rec.get("no_r_or_ur") or 0
        if n and walled == n:
            blockers.append(_blocker(
                "registers", "ktime_no_budget", "may_refuse",
                [dict(x) for x in rec.get("examples") or ()],
                f"none of the {n} selected {name[:-1]} site(s) has a home: no R is "
                f"free from the site to the exit at the declared {regs['declared']} "
                "registers, and no UR"
                + ("" if regs.get("direct_ur") else
                   " with a courier R free at the site to move the clock into it")
                + ": a stamp there is left out unless the declaration grows "
                "(register_mode) or the plan moves it",
                "register_mode 'lower-occupancy' or max_registers above the "
                "declaration; loops 'ring' where the ring fits; fewer live values "
                "at the source (a lower __launch_bounds__ minimum)"))


def _readback(args_spec, shards, arch, gpu_state, planning, blockers) -> None:
    try:
        err = readback_floor(args_spec, shards, arch=arch, gpu_state=gpu_state,
                             readback_bytes=planning.get("readback_bytes"))
    except KtimeError as e:
        # The GPU-state record's own refusal: the real run refuses it before any build.
        blockers.append(_blocker("dispatch", e.code, "refuses", [], str(e),
                                 "the message names the fix", detail=_slim(e.detail)))
        return
    except Exception as e:  # noqa: BLE001
        blockers.append(_blocker("readback", "unknown", "may_refuse", [],
                                 f"the readback floor could not be computed "
                                 f"({type(e).__name__}: {e})", "none known"))
        return
    if err is not None:
        blockers.append(_blocker("readback", err.code, "refuses", [], str(err),
                                 "readback_bytes on the request, ktime_compare indices "
                                 "on the tolerance-compared buffer, an exact compare, or "
                                 "a smaller read_back", detail=err.detail, leg="outputs"))


def _bounded_plan(cubin, facts, planning, plan_budget_s, min_shards, blockers,
                  R: _Rows, args_spec, gpu_state, timings, points=(),
                  holder: Optional[dict] = None) -> dict:
    """The real planner under ``plan_budget_s``: a refusal is a blocker, a plan gives the exact
    shard count and its readback floor, and out of time the estimate is a lower bound. A
    finished plan is left in ``holder["plan"]``."""
    from .. import operation_budget as budget_clock
    from . import driver
    budget = PLAN_BUDGET_S if plan_budget_s is None else float(plan_budget_s)
    rows = len(facts.texts)
    t = time.monotonic()
    if budget <= 0:
        return estimate(rows, 1, min_shards - 1, exact=False,
                        why="a lower bound: plan_budget_s 0 skips the planner")
    try:
        # Isolated: a tool the slice stops is reaped here, not by retiring the op's worker.
        with budget_clock.scope(time.monotonic() + budget, isolated=True):
            plan = driver.plan_instrumentation(cubin, facts.function, **planning)
    except budget_clock.BudgetExpired:
        timings["plan"] = round(time.monotonic() - t, 2)
        return _unplanned(rows, min_shards, points, cut=True, plan_s=timings["plan"],
                          why=f"a lower bound: the planner did not finish in its "
                              f"{budget:.0f} s slice (a real run plans first, before "
                              "any build)")
    except KtimeError as e:
        timings["plan"] = round(time.monotonic() - t, 2)
        blockers.extend(_plan_blockers(e, rows, R))
        return estimate(rows, 1, min_shards - 1, exact=False, plan_s=timings["plan"],
                        why="a lower bound: the planner refused")
    except budget_clock.ToolFailure as e:
        timings["plan"] = round(time.monotonic() - t, 2)
        return estimate(rows, 1, min_shards - 1, exact=False, plan_s=timings["plan"],
                        why=f"a lower bound: the planner stopped ({e})")
    timings["plan"] = round(time.monotonic() - t, 2)
    if holder is not None:
        holder["plan"] = plan
    # loops 'immediate' for a function with no loop, or whose loop points cannot store their
    # firings, plans as 'last' (planner._plan_or_last): a warning says so, or "no blocker found"
    # would read as an immediate plan.
    fell = (getattr(plan, "selection", None) or {}).get("loops")
    if isinstance(fell, dict) and (fell.get("requested"), fell.get("effective")) == ("immediate", "last"):
        blockers.append(_blocker("plan", "ktime_loop_immediate_budget", "warns", [], str(fell.get("note")),
                                 "the capture keeps each loop point's final iteration; loops 'last' "
                                 "builds the same capture" if fell.get("reason") else
                                 "nothing to do: loops 'last' builds the same capture"))
    summary = plan.summary()
    work, cap = summary.get("work") or {}, summary.get("capture") or {}
    if "measurement_shards" not in work:
        return estimate(rows, 1, min_shards - 1, exact=False, plan_s=timings["plan"],
                        why="a lower bound: this capture mode's plan has no work summary")
    m, d = int(work["measurement_shards"]), int(work.get("duration_shards") or 0)
    search = work.get("candidate_search") or {}
    cut = not search.get("complete", True)
    if cut or search.get("refit_open"):
        # Out of budget mid-search, or a refit (a smaller ring, points left out) the time left
        # kept open (skipped for the check's own short budget): not exact, and the planner is
        # among what the budget cut either way.
        out = estimate(rows, m, d, exact=False, plan_s=timings["plan"], cut=True,
                       why=("the planner's best candidate when its budget ran out mid-search "
                            "(a real run searches on and may need fewer)" if cut else
                            "the planner's plan with its refit left open (a real run with more "
                            "time, or its own count of the dispatch, may plan another ring or "
                            "leave points out, and need fewer)"))
        out.update(planned_points=cap.get("planned_points"),
                   selected_points=cap.get("selected_points"))
        return out
    if m + d > 1 and planning.get("capture_mode", "detailed") in _SASS_MODES:
        # The floor at the planned count replaces the one at the fewest shards.
        blockers[:] = [b for b in blockers if b["class"] != "readback"]
        _readback(args_spec, m + d, planning["arch"], gpu_state, planning, blockers)
    out = estimate(rows, m, d, exact=True, plan_s=timings["plan"],
                   why="the planner's work summary (plan_only's work)")
    out.update(planned_points=cap.get("planned_points"),
               selected_points=cap.get("selected_points"),
               omitted_reasons=_count(str(o.get("why")) for o in
                                      cap.get("omissions") or ()))
    return out


def _plan_blockers(e: KtimeError, rows: int, R: _Rows) -> List[dict]:
    """The planner's refusal as blockers: one, or for a counters capture (D22) one per point it
    cannot count, each with its own code, reason, row and fix (counters.refusal)."""
    detail = e.detail if isinstance(e.detail, dict) else {}
    items = detail.get("counters") or ()
    if items:
        return [_blocker("plan", it["code"], "refuses",
                         [R.row(it["row"])] if isinstance(it.get("row"), int)
                         and 0 <= it["row"] < rows else [],
                         it["why"], it["fix"], detail={"reason": it["reason"]})
                for it in items]
    rows_ = [r for r in (detail.get("rows") or ()) if isinstance(r, int) and 0 <= r < rows]
    return [_blocker("plan", e.code, "refuses", [R.row(r) for r in rows_], str(e),
                     "the message names the fix", detail=_slim(e.detail))]


def _unplanned(rows: int, min_shards: int, points, *, why: str, cut: bool = False,
               plan_s: Optional[float] = None) -> dict:
    """The lower-bound estimate when the planner did not answer, with its predicted time."""
    homed = sum(1 for p in points if getattr(p, "kind", None) != "exit")
    predicted = PLAN_S_PER_ROW_POINT * int(rows) * homed
    out = estimate(rows, 1, min_shards - 1, exact=False, cut=cut, plan_s=plan_s,
                   why=f"{why}; planning predicted ~{predicted:.0f} s ({rows} rows x "
                       f"{homed} points at {PLAN_S_PER_ROW_POINT * 1e6:.0f} us, c53's "
                       "Llama calibration)")
    out["plan_predicted_s"] = round(predicted, 1)
    return out


def _slim(detail) -> Optional[dict]:
    if not isinstance(detail, dict):
        return None
    return {k: v for k, v in detail.items()
            if k in ("reasons", "selected", "blocked", "stats", "reason", "why",
                     "buffer_bytes", "budget_bytes")}


def _finish(blockers, facts_out, est, notes, timings, t0, cut=()) -> dict:
    order = {"refuses": 0, "may_refuse": 1, "unknown": 2, "warns": 3}
    blockers.sort(key=lambda b: order.get(b["severity"], 2))
    certain = [b for b in blockers if b["severity"] == "refuses"]
    return {"schema": SCHEMA, "ok": not certain,
            "summary": _summary(blockers),
            "blockers": blockers, "facts": facts_out,
            "estimate": est, "notes": notes, "cut": list(cut),
            "timings_s": timings,
            "elapsed_s": round(time.monotonic() - t0, 2)}


def _summary(blockers) -> str:
    warns = [b for b in blockers if b["severity"] == "warns"]
    if len(warns) == len(blockers):
        # A warning is no blocker: the build runs, losing what it says.
        return ("no blocker found: a build should plan and run"
                + (f"; {len(warns)} warning(s): "
                   + ", ".join(sorted({b["code"] for b in warns})) if warns else ""))
    by: Dict[str, int] = {}
    for b in blockers:
        k = f"{b['class']} ({b['severity']})"
        by[k] = by.get(k, 0) + 1
    certain = sum(1 for b in blockers if b["severity"] == "refuses")
    head = (f"{certain} blocker(s) refuse every build" if certain
            else "no certain blocker; a build may still refuse")
    return head + ": " + ", ".join(f"{n} {k}" for k, n in by.items())
