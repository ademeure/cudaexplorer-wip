"""build_instrumented: emit, build and gate every planned shard, with the dual copy and degrade loops."""
from __future__ import annotations

from types import SimpleNamespace
import contextvars
import dataclasses
import functools
import json
import math
import os
import time
import re
import subprocess
from typing import Dict, List, Optional

from ... import operation_budget as budget_clock, stages
from ... import abi as _abi_mod
from .. import counters as counters_mod
from .. import emit as emit_mod
from .. import epilogue as epi_mod
from .. import degrade as degrade_mod
from .. import dual as dual_mod
from .. import membound as membound_mod
from .. import plan as plan_mod
from .. import preflight as preflight_mod
from .. import pristine as pristine_mod
from .. import reghome as reghome_mod
from .. import schedule as schedule_mod
from ..regcount import REGISTER_MODE_DEFAULT
from ...regsite import spill as spill_mod
from .. import verify as verify_mod
from ..model import (
    rows_list, FILE_HEADER, LIFETIME_RECORD_MODES, META_WORDS, RING_SCOPE_DEFAULT,
    RING_STORAGE_DEFAULT, STORAGE_UR, STORAGE_RING, KtimeError, KtimePlan,
    WaivedWarning, WarpFilter, initial_batch_launches, RECORD_LAYOUT_COUNTERS,
    RECORD_LAYOUT_DETAILED_V1, RECORD_LAYOUT_DETAILED_V2, RECORD_LAYOUT_LIFETIME, slot0_offset,
    point_homes, producer_owner_pid)
from . import cubin_io, workflow, planner, gates
from .cubin_io import write_file
from .validate import (validate_log_k, validate_log_overflow, validate_loops,
                       validate_ring_scope, validate_ring_storage)
from .workflow import build_jobs, read_back_pending, sched_apply_args, stale_pruned_count
from .reglimits import _planned_ids
from .cfgfacts import (
    _exit_block_anchor, _fix_words, _host_exit, kernel_desc_bank, named_ports, reuse_successors,
    exit_sites, site_wait_rows)
from .sizelaw import warp_slot_count, _copy_exits, direct_log_sizing
from .exitkit import (FinalStores, _r_units, _inflight_reads, _entry_timer_scratch,
                      _loop_clock_scratch,
                      _shard_kit_inputs, _shard_kit, _block_movs, _inplace_tiers)
from .shardplan import (emit_order, _direct_edges, _r_writes, direct_not_timed, direct_note,
                        _direct_emit_order, _settle_shard_facts, _freeze_shapes)
from .records import ShardArtifact, KtimeBuild
from .loopmodes import kernel_scoreboards, loop_clock_warning
from .planner import shard_count_words


# REPAIR: rounds of freeing the refused pairs' kernel rows before the refusal stands. Each
# round frees what the last one's refusal named, so a round that names nothing new ends it.
REPAIR_ROUNDS = 3


@dataclasses.dataclass(frozen=True)
class _DegradeCarry:
    """What a refused build's degrade settled on (D7.1 points left untimed, D7.3 and D7.4
    NOPs, the D17 held producer stamps it dropped from waits it kept), with its first plan's
    points and what its rebuilds cost. A refusal the degrade loop raises carries one as
    ``ktime_degrade``, and ``force``'s second build starts from it, so a pair the degrade
    answered stays proven there and only the pairs it could not answer ship unproven.
    It is always a set-up whose build the scheduler itself refused: when a
    rebuild fails for another reason (a later gate, the planner), the carry is the round before
    it, never the set-up that failed."""
    not_timed: Dict[int, dict]
    nops: Dict[int, dict]
    planned_first: Optional[set]
    rounds: int
    seconds: float
    stamp_dropped: Dict[int, dict] = dataclasses.field(default_factory=dict)


# the carry force's second build starts from; _degrade_build reads it only while forcing_now()
_FORCE_CARRY: contextvars.ContextVar = contextvars.ContextVar("ktime_force_carry", default=None)


def _schedules(build):
    """Run ``build`` (build_instrumented) under the request's ``schedule`` (ktime/schedule.py).
    A nested build (the dual copy's single-copy fallback) runs inside the outer one's."""
    @functools.wraps(build)
    def run(cubin, function, **kw):
        if schedule_mod.inside_build():
            return build(cubin, function, **kw)
        asked = schedule_mod.validate_schedule(kw.get("schedule"))
        # THE BUILD BUDGET's clock: every batch and every rebuild below shares one budget
        with schedule_mod.building(asked), workflow.build_clock():
            try:
                return _scheduled_build(build, cubin, function, kw, asked)
            except KtimeError as exc:
                _name_edit_fault(exc)
                raise
    return run


def _name_edit_fault(exc: KtimeError) -> None:
    """THE EDIT FAULT: a step's refusal of a row of ktime's that could not be assembled
    (refusal_text.EDIT_FAULT) leaves the build as ``ktime_edit_fault``, saying whose fault it is,
    and not as the scheduler's refusal. It is renamed in place, and only here, where the whole
    build ends, so that every retry inside it (repair, force, THE LATE WAIT's rebuild) still
    reads the step's refusal as it did, and the refusal keeps what it carries."""
    from ..refusal_text import EDIT_FAULT, edit_fault_words
    if exc.code != "ktime_sched_verify" or exc.detail.get("reason") != EDIT_FAULT:
        return
    exc.code = "ktime_edit_fault"
    exc.args = (f"{exc}\n{edit_fault_words(exc.detail)}",)


def _scheduled_build(build, cubin: bytes, function: str, kw: dict, asked: str) -> KtimeBuild:
    """The build under ``asked`` (ktime/schedule.py). Every value but ``reschedule`` builds first
    with proven's apply-project flags, ktime's own degrade rounds included. When that build refuses
    ``ktime_sched_verify``, ``repair`` frees the refused pairs' kernel rows in rounds (``_repair``)
    and ``force`` builds once more with the unproven pairs of the compiler's own rows, and its
    unproven single rows of the forms sassedit names, shipped (``_force``). ``reschedule``
    frees every kernel row from the start. A hang capture always builds as ``proven``: its job is
    the kernel's own hang. Every value records its outcome in
    ``plan_summary["schedule"]``, which the run document carries (runner)."""
    refusal, freed = None, frozenset()
    if kw.get("capture_mode") == "hang":
        with schedule_mod.building(schedule_mod.PROVEN):
            b = build(cubin, function, **kw)
    elif asked == schedule_mod.RESCHEDULE:
        # every kernel row's control word goes to the scheduler, whose whole ladder runs
        # (workflow.sched_apply_args)
        with schedule_mod.freeing(schedule_mod.EVERY_ROW):
            try:
                b = build(cubin, function, **kw)
            except KtimeError as exc:
                if exc.code != "ktime_sched_verify" or exc.detail.get("reason") != "gap_shrunk":
                    raise
                raise _keep_step(KtimeError(exc.code, (
                    f"{exc}. schedule \"reschedule\" handed every kernel row's control word to "
                    f"the scheduler of record, and {_GAP_WORDS}; schedule \"repair\" (the "
                    f"default) frees only the rows a refusal names."),
                    dict(exc.detail, schedule="reschedule")), exc) from None
    else:
        try:
            b = build(cubin, function, **kw)
        except KtimeError as exc:
            # a dual copy's or a block range's stage 2 builds as proven whatever the request says
            # (_dual_build, _blocks_build), so neither repair nor force has anything to try on
            # its refusal
            if (asked == schedule_mod.PROVEN or exc.code != "ktime_sched_verify"
                    or exc.detail.get("dual_stage") == 2):
                raise
            if asked == schedule_mod.FORCE:
                b = _force(build, cubin, function, kw, exc)
            elif schedule_mod.repair_pcs(exc.detail):
                b, freed = _repair(build, cubin, function, kw, exc)
            else:
                raise
            refusal = str(exc)
    # every cubin the run launches, the duration shard's too (a pair
    # forced there alone left the build "proven", and memo.store kept it)
    if not isinstance(getattr(b, "plan_summary", None), dict):
        return b    # a stand-in with no plan to record into (main's tests of what wraps the build)
    built = list(b.shards) + ([b.duration_shard] if getattr(b, "duration_shard", None) else [])
    # a shard record's identity and sched blocks (records.ShardArtifact); a stand-in without them
    # (main's tests of the degrade loop) freed and forced nothing
    idents = [(sh, getattr(sh, "identity", None) or {}, getattr(sh, "sched", None) or {})
              for sh in built]
    # a kernel row whose stall the scheduler raised to cover a floor at ktime's edit is a
    # changed row too (gates.raised_controls), marked as raised
    raised = [{"shard": sh.shard, "raised": True, **row} for sh, ident, _ in idents
              for row in ident.get("raised_rows") or ()]
    rows = [{"shard": sh.shard, **row} for sh, ident, _ in idents
            for row in ident.get("freed_rows") or ()] + raised
    forced = [{"shard": sh.shard, **pair} for sh, _, sched in idents
              for pair in sched.get("forced_pairs") or ()]
    tiers = list(dict.fromkeys(t for _, _, sched in idents
                               for t in (sched.get("tier") or "").split(", ") if t))
    # what the timed kernel was built under: repair that freed nothing, force that shipped no
    # unproven pair, every hang capture and every dual copy built it as proven does (a dual copy's
    # stage 2 builds as proven and its stage 1 frees no row, so reschedule changed nothing),
    # unless a row's stall was raised, which is repair's kind of change whatever was asked (a hang
    # capture and a dual copy's stage 2 refuse a raise, gates.raised_controls, so neither has one)
    dual = "dual" in (b.plan_summary.get("direct") or {})
    used = (schedule_mod.PROVEN if kw.get("capture_mode") == "hang" or dual
            or (asked == schedule_mod.REPAIR and not freed and not raised)
            or (asked == schedule_mod.FORCE and not forced and not raised)
            else schedule_mod.REPAIR if asked == schedule_mod.FORCE and not forced
            else asked)
    if dual and asked == schedule_mod.RESCHEDULE:
        # last, so the CLI's last three build warnings show it, and in the plan file too
        b.warnings.append(_RESCHEDULE_DUAL_WORDS)
        b.plan_summary.setdefault("warnings", []).append(_RESCHEDULE_DUAL_WORDS)
    b.plan_summary["schedule"] = {"asked": asked, "used": used, "changed_rows": rows,
                                  "freed_pcs": ("every kernel row" if used == schedule_mod.RESCHEDULE
                                                else ["0x%x" % p for p in sorted(freed)]),
                                  "forced_pairs": forced, "refusal": refusal,
                                  "tier": ", ".join(tiers) or None}
    return b


def _first_sentence(exc) -> str:
    return str(exc).split(". ")[0][:300]


# What a repair round or a reschedule says when ktime's gap check refused the build the scheduler
# proved
_GAP_WORDS = ("the scheduler proved the build but gave a freed row a lower stall than the "
              "compiler's, with too few of ktime's cycles behind it to make up the difference: the "
              "scheduler runs in exact mode, which checks no latency floor (sass-isa KNOWN_DEFECTS "
              "D145, D148), so ktime takes only the compiler's stall as safe (D17 THE GAP CHECK)")

# What a dual copy built under reschedule says: the record says proven, and this says why
_RESCHEDULE_DUAL_WORDS = (
    "schedule \"reschedule\" changed nothing here: this direct capture of warp ranges built its "
    "dual copy, which ktime always builds as proven, so no row of your kernel was rescheduled. To "
    "have reschedule apply, run it again with dual_copy: \"off\", which times the single copy.")


def _stamps_clause(stamp_dropped) -> str:
    """force's progress line: ", the producer stamp of N point(s) dropped" when the degrade it
    starts from dropped at least one held producer stamp (D17), else nothing."""
    return (f", the producer stamp of {len(stamp_dropped)} point(s) dropped"
            if stamp_dropped else "")


def _force(build, cubin: bytes, function: str, kw: dict, first: KtimeError) -> KtimeBuild:
    """``force``'s second build, after ``proven``'s refused: the unproven pairs of the compiler's
    own rows, and its unproven single rows of the forms sassedit names, ship as they are
    (``--sched-force-unproven``). It starts from what the first build's
    degrade settled on (``_DegradeCarry``). The refusal is said first."""
    carry = getattr(first, "ktime_degrade", None)
    kept = ("" if carry is None else
            f", keeping what its degrade settled on ({len(carry.not_timed)} point(s) not timed"
            f"{_stamps_clause(carry.stamp_dropped)}"
            f"{f', {len(carry.nops)} NOP(s)' if carry.nops else ''}),")
    stages.progress("instrumenting", (
        f"the scheduler of record could not prove the timing build: {_first_sentence(first)}. "
        f"schedule \"force\" builds it again{kept} with the unproven pairs of your kernel's own "
        f"rows, and its unproven SYNCS.EXCH.64, UTCCP, UTCQMMA, UTCOMMA, UTCHMMA and UTCBAR rows, "
        f"shipped as they are, and labels the run unverified"))
    token = _FORCE_CARRY.set(carry)
    try:
        with schedule_mod.forcing(), stages.prefixed("force"):
            return build(cubin, function, **dict(kw, workdir=os.path.join(kw["workdir"], "force")))
    except KtimeError as exc:
        if exc.code != "ktime_sched_verify":
            raise
        raise _force_refused(exc) from None
    finally:
        _FORCE_CARRY.reset(token)


def _repair(build, cubin: bytes, function: str, kw: dict, first: KtimeError):
    """``(build, freed pcs)`` of the first round whose build the scheduler proves. The refusal
    is said before each round's build starts, so the person reads it while repair runs. A round
    that ends in anything but the scheduler's refusal of a pair (ktime's gap check, a later gate, a
    failed step, the request's time) stops repair (``_repair_stopped``), and so do the rounds
    running out or a refusal that names no row repair has not freed (``_repair_refused``). Either
    way the refusal raised is the first build's. Any other exception, one that is neither
    a KtimeError nor a tool failure (budget_clock.ToolFailure), passes through as itself."""
    freed, exc, rounds_built = set(), first, 0
    for rnd in range(1, REPAIR_ROUNDS + 1):
        new = set(schedule_mod.repair_pcs(exc.detail)) - freed
        if not new:
            break
        freed |= new
        rounds_built = rnd
        stages.progress("instrumenting", (
            f"the scheduler of record could not prove the timing build: {_first_sentence(exc)}. "
            f"schedule \"repair\" (the default) hands the control words of the kernel rows at "
            f"{_pc_list(freed)} to the scheduler and builds again (round {rnd} of at most "
            f"{REPAIR_ROUNDS})"))
        try:
            with schedule_mod.freeing(freed), stages.prefixed(f"repair {rnd}"):
                b = build(cubin, function,
                          **dict(kw, workdir=os.path.join(kw["workdir"], f"repair{rnd}")))
            return b, frozenset(freed)
        except budget_clock.ToolFailure as e:
            # the request's deadline, or a tool that failed or timed out (each noted transient)
            why = ("the request's time ran out" if isinstance(e, budget_clock.BudgetExpired)
                   else f"{e.code}: {_first_sentence(e)}")
            raise _repair_stopped(first, freed, rnd, why) from None
        except KtimeError as e:
            if e.code == "ktime_sched_verify" and e.detail.get("reason") == "gap_shrunk":
                raise _repair_stopped(first, freed, rnd,
                                      f"{_GAP_WORDS}: {_first_sentence(e)}") from None
            if e.code != "ktime_sched_verify" or not e.detail.get("blocking"):
                raise _repair_stopped(first, freed, rnd,
                                      f"{e.code}: {_first_sentence(e)}") from None
            exc = e
    raise _repair_refused(first, exc, freed, rounds_built)


def _keep_step(err: KtimeError, exc: KtimeError) -> KtimeError:
    if hasattr(exc, "step_result"):
        err.step_result = exc.step_result
    return err


# Why force did not build past a refusal of ktime's restore gate (waits.restore)
_RESTORE_GATE_WORDS = (
    "here the refusal comes from ktime's restore gate, which runs after the scheduler: it gives "
    "the kernel's rows back their own wait masks and checks the program again, and of what that "
    "check finds it lets through only the records this build's scheduler shipped under force")


def _force_refused(exc: KtimeError) -> KtimeError:
    """A refusal of ``force``'s second build: what force ships, and why this refusal is outside it,
    in sassedit's own words when its apply-project said why it shipped nothing
    (``detail.force_declined``, workflow.force_declined)."""
    declined = exc.detail.get("force_declined")
    if declined:
        why = f"here {declined}"
    elif exc.detail.get("reason") == "wait_restore_hazard":
        why = _RESTORE_GATE_WORDS
    elif exc.detail.get("blocking"):
        why = ("this refusal names something else: a row ktime inserted (its clock rows must be "
               "proven, so they never corrupt what they measure) or a record of one row of any "
               "other kind")
    else:
        why = ("this refusal is not the scheduler's verdict on pairs but a later gate or a failed "
               "step, which no schedule value builds past")
    return _keep_step(KtimeError(exc.code, (
        f"{exc} schedule \"force\" ships a pair unproven only when both its rows are the kernel's "
        f"own and the barrier walk's record of it is one of its rules S1 to S7, and a single row "
        f"only when it is the kernel's own SYNCS.EXCH.64, UTCCP, UTCQMMA, UTCOMMA, UTCHMMA or UTCBAR "
        f"row (an mbarrier init, a tcgen05.cp, a tcgen05.mma or a tcgen05.commit) that the compiler "
        f"left without a read barrier (the walk's S5), and {why}."),
        dict(exc.detail, schedule="force")), exc)


def _pc_list(pcs) -> str:
    return ", ".join("0x%x" % p for p in sorted(pcs))


def _repair_refused(first: KtimeError, last: KtimeError, freed, rounds: int) -> KtimeError:
    """The refusal when repair could not prove the build either: the first build's, made before
    repair freed any row, as ``_repair_stopped``'s is. Its text, records, step result and
    ``not_timed`` (the degrade loop's record of the points it left untimed and why it stopped,
    which can name a change to the request, such as narrowing a span, KTIME_PLAN D7.3) all
    describe that one build. The last of the ``rounds`` repair built read a program with freed
    rows: its whole text and detail go under ``repair.last`` (``refusal`` and ``detail``), and the
    message names where each build's reading is. No reading is quoted into the message: one
    written for its own refusal ("the points below", "so it stands") does not read true inside
    another's."""
    head = _first_sentence(last).split("\n")[0].rstrip(" .:")
    return _keep_step(KtimeError(first.code, (
        f"{first} schedule \"repair\" (the default) handed the control words of the kernel rows at "
        f"{_pc_list(freed)} to the scheduler, and the scheduler of record still could not prove "
        f"the timing build; its last round said: {head}. This refusal, with its records and any "
        f"detail.not_timed, is the first build's, from before repair freed any row; the last "
        f"round's whole text and detail are in detail.repair.last. schedule \"force\" can build it "
        f"anyway, labelled unverified, only when every unproven pair is two of your kernel's own "
        f"rows and the barrier walk's record of it is one of its rules S1 to S7, and every "
        f"unproven single row is your kernel's own SYNCS.EXCH.64, UTCCP, UTCQMMA, UTCOMMA, UTCHMMA or "
        f"UTCBAR row (an mbarrier init, a tcgen05.cp, a tcgen05.mma or a tcgen05.commit) that the "
        f"compiler left without a read barrier (the walk's S5), and "
        f"\"proven\" refuses without trying repair."),
        dict(first.detail, repair={"freed_pcs": ["0x%x" % p for p in sorted(freed)],
                                   "rounds": rounds,
                                   "last": {"refusal": str(last),
                                            "detail": dict(last.detail)}})), first)


def _repair_stopped(first: KtimeError, freed, rnd: int, why: str) -> KtimeError:
    """The first build's refusal, when a repair round ended in something other than the
    scheduler's refusal of a pair: ktime's gap check, another gate, a
    failed step or the request's time. That round's outcome is named, and the first refusal's
    text, records and step result are what the person reads."""
    return _keep_step(KtimeError(first.code, (
        f"{first} schedule \"repair\" (the default) handed the control words of the kernel rows at "
        f"{_pc_list(freed)} to the scheduler, and its round {rnd} ended in something other than "
        f"the scheduler's refusal of a pair ({why}), so this is the first build's refusal."),
        dict(first.detail, repair={"freed_pcs": ["0x%x" % p for p in sorted(freed)],
                                   "stopped": {"round": rnd, "why": why}})), first)


@budget_clock.bounded
@stages.span("ktime_build")
@membound_mod.said_once
@dual_mod.takes_dual_copy
@_schedules
def build_instrumented(cubin: bytes, function: str, *, arch: str, grid, block, workdir: str,
                       settle_ns: int = 0, wait_shape: str = "auto", loops: str = "last",
                       max_shards: int = 8, max_registers: Optional[int] = None,
                       register_mode: str = REGISTER_MODE_DEFAULT, points=None,
                       quick: bool = False,
                       warps=None, exit_yield: str = epi_mod.EXIT_YIELD_DEFAULT,
                       homes: str = reghome_mod.HOMES_AUTO, keep_work: bool = False, deadline=None,
                       shmem: int = 0, ring_bytes: Optional[int] = None, ur_capture: str = "auto",
                       cooperative: bool = False, num_sms: Optional[int] = None,
                       readback_bytes: Optional[int] = None, latency: Optional[str] = None,
                       timebase: str = "on", store_cache: str = "normal",
                       store_width: str = "auto", capture_mode: str = "detailed",
                       degrade: bool = True, duration: bool = True, log_overflow: str = "ring",
                       dual: Optional[dict] = None, log_k: Optional[int] = None,
                       spill: Optional[bool] = None,
                       dual_copy: Optional[str] = None, blocks=None,
                       timed_copy: Optional[dict] = None,
                       schedule: Optional[str] = None,
                       ring_drain: Optional[bool] = None,
                       ring_drain_pool_slots: Optional[int] = None,
                       ring_storage: str = RING_STORAGE_DEFAULT,
                       ring_scope: str = RING_SCOPE_DEFAULT) -> KtimeBuild:
    """The whole host-side build. GPU-free; refusals are KtimeError.

    The request keys are documented in docs/KTIME_PLAN.md: ``shmem``/``ring_bytes`` (D14),
    ``loops`` (D8: last, immediate, ring), ``points``/``quick`` (D5/D6),
    ``warps`` (D11/D12, never with loops='immediate'), ``exit_yield`` and ``timebase`` (D5),
    ``homes`` (D3), ``latency`` (D4.6). ``degrade`` (D7 NOT TIMED): when the scheduler refuses
    and the pristine waiver pins every refused pair on stamps of unnamed points, those points
    are planned out and the build reruns (at most ``degrade.MAX_ROUNDS``), proven from scratch
    each time; nothing is waived. ``log_k``: the direct firing log's K, never refit.
    ``spill`` (D19, capture_mode 'direct'; None: ``KTIME_SPILL=1`` or off): a site with too few
    dead registers spills live ones to stack slots (STL before, LDL behind), the frame grown by
    the slots' bytes (regsite/spill.py). ``dual_copy`` (D18, direct with a warp filter):
    "auto", "on" or "off" (dual.DUAL_COPY_MODES); None keeps the enclosing build's.
    ``blocks`` (D20, ktime/blocks.py): ``[first, last]``, the only blocks timed; every other
    block runs the kernel's original SASS. ``timed_copy``: D20's stage 2 (_blocks_build's).
    ``schedule`` (ktime/schedule.py; None: its DEFAULT, repair): how much of the kernel's
    own control may change so that the scheduler of record proves the build (``_schedules``).
    ``ring_drain`` (D21, loops='ring'; None: ``KTIME_RING_DRAIN=1`` or off): the ring is
    copied to global memory while the kernel runs, so a ring that wraps keeps every batch.
    ``ring_drain_pool_slots``: the drain's pool for a second run, at least this many slots (a
    first run's counter, ``ringdrain.resize_for_counter``); None sizes it from the budget. The
    plan's record names it, so a second run's plan has a token of its own. The build memo keys
    on the planning dict a caller builds with, so a caller puts it there, and only when it sets
    one, so a first run keeps its key (D21 5a)."""
    kw = {k: v for k, v in locals().items()
          if k not in ("cubin", "function", "degrade", "dual_copy", "blocks", "schedule")}
    if blocks is not None:
        # D20 never takes the dual copy's fallback: a refusal is the request's. Its builds
        # nest inside this one, so they run under this build's schedule (_schedules).
        return _blocks_build(cubin, function, dict(kw, degrade=degrade), blocks)
    if capture_mode == "direct" and dual is None:
        # parsed and held to the grid before the dual try, so a bad filter refuses as itself,
        # not as the dual copy's
        sel = dual_mod.request_selection(kw)
        warp_slot_count(grid, block, sel.warps)
        try:
            got = _dual_build(cubin, function, dict(kw, degrade=degrade), sel)
        except KtimeError as exc:
            if dual_mod.mode() == "on":
                raise
            # D18 THE FALLBACK: a refused dual copy builds the single copy and says so, in its
            # progress lines too (a rebuild with no reason).
            stages.progress("planning", f"the dual copy refused ({exc.code}); building the "
                                        f"single copy instead")
            with dual_mod.single_copy(), stages.prefixed("single copy"):
                b = build_instrumented(cubin, function,
                                       **dict(kw, degrade=degrade,
                                              workdir=os.path.join(workdir, "single")))
            why = str(exc).split(". ")[0][:300]
            b.warnings.insert(0, (
                f"the dual copy refused ({exc.code}: {why}); built the single "
                f"copy with its discard slot instead (dual_copy: \"on\" "
                f"makes the dual copy's refusal the build's)"))
            b.plan_summary.setdefault("direct", {})["dual_fallback"] = {
                "code": exc.code, "reason": why}
            return b
        if got is not None:
            return got
    if capture_mode == "direct":
        # D17: a hazard on one of our inserted rows must never refuse the kernel. Rebuild once
        # with THE LATE WAIT off, then let the degrade drop named points. The flag is
        # process-global, set and cleared here.
        from .. import direct as direct_mod
        direct_mod.set_late_wait(True)
        if "latewait" in direct_mod.ablate():
            # THE ABLATION HOOK: keep the late wait and let the degrade drop what is refused.
            return _degrade_build(cubin, function, workdir, degrade, kw)
        try:
            try:
                # One build without degrade first: a refusal the late wait caused is the late
                # wait's to answer before any point is dropped.
                return _degrade_build(cubin, function, workdir, False, kw)
            except KtimeError as exc:
                if exc.code != "ktime_sched_verify" or direct_mod._LATE_WAIT_OFF:
                    raise
                named: Dict[int, dict] = {}
                nops: Dict[int, dict] = {}
                stamps: Dict[int, dict] = {}
                if degrade and _late_innocent(exc, named, nops, stamps):
                    # The refusal names only points whose wait the late wait did not move (the
                    # Llama-1B S5 beside ptxas's SYNCS run), or a fast wait between two kernel
                    # rows (D7.3): it stands with the late wait off too, so the degrade answers
                    # it and the late wait stays on.
                    try:
                        return _degrade_build(cubin, function, workdir, degrade, kw, seed=named,
                                              seed_nops=nops, seed_stamps=stamps, seed_exc=exc,
                                              late_guard=True)
                    except KtimeError as exc2:
                        if exc2.code != "ktime_sched_verify":
                            raise
                direct_mod.set_late_wait(False)
                stages.progress("instrumenting", "the scheduler of record refused a shard with "
                                                 "THE LATE WAIT on; rebuilding with it off. It said: "
                                                 + _first_sentence(exc))
                with stages.prefixed("late wait off"):
                    try:
                        b = _degrade_build(cubin, function, os.path.join(workdir, "no_late_wait"),
                                           degrade,
                                           dict(kw, workdir=os.path.join(workdir, "no_late_wait")))
                    except workflow.BuildBudgetSpent as spent:
                        from ..refusal_text import EDIT_FAULT
                        if exc.detail.get("reason") == EDIT_FAULT:
                            raise exc from None    # ktime's own fault, which _schedules names as such
                        # still the stop, so no repair or force round starts after it, quoting the first
                        # build's refusal and keeping its detail and step result
                        raise workflow.BuildBudgetSpent.after(spent, exc) from None
                b.warnings.append("capture_mode 'direct': the scheduler of record refused a shard "
                                  "with THE LATE WAIT on (a store's read-barrier wait slid past a "
                                  "kernel row); rebuilt with it off. "
                                  + str(exc).split(". ")[0][:160])
                return b
        finally:
            direct_mod.set_late_wait(True)
    return _degrade_build(cubin, function, workdir, degrade, kw)


def fold_shard_sentences(said) -> List[str]:
    """``[(shard, sentence)]`` as one sentence per distinct text, prefixed by the shards that
    said it ("shards 0, 1, 3: ..."), in first-seen order. An L4 capture of mma_tile repeated
    one loop_clock_off sentence once per shard, four times."""
    by_text: Dict[str, List[int]] = {}
    for k, text in said:
        ks = by_text.setdefault(text, [])
        if k not in ks:
            ks.append(k)
    return [f"shard{'s' if len(ks) > 1 else ''} {', '.join(map(str, ks))}: {text}"
            for text, ks in by_text.items()]


def _dual_tail_held(final, r_held_user) -> frozenset:
    """D18: the R's the dual tail must not write: the last stores' sources, minus those of a store
    a bank armed that no unarmed last store also reads."""
    srcs = [final.srcs.get(row, frozenset()) for row in final.rows]
    armed = frozenset().union(*(s for s in srcs if s & r_held_user))
    unarmed = frozenset().union(*(s for s in srcs if not s & r_held_user))
    return frozenset(final.held_r) - (armed - unarmed)


def _dual_exit_rows(direct_rows: list, kit, kplan, free, dual: dict, grid, block, arch: str, *,
                    held_r: frozenset = frozenset(), risky_r: frozenset = frozenset(),
                    timer_scratch: Optional[str] = None) -> list:
    """D18 THE DUAL EXIT BLOCK: every EXIT enters it, the original's and the copy's.

        <the direct block>           its stores already need the ranges
        <warp index -> URt> ; MOV Rs, URt ; THE RANGE CHAIN in R
        <lifetime's exit block>      its store also needs Rs >= n

    Straight-line, each tail's stores predicated off for the other kind of warp (an inserted
    branch to an inserted row has no anchor the edit lane can check). The direct block comes
    first so a timed warp's numbers stay D17's. The tail never writes an R that an unarmed last
    store still reads (``held_r``: an S4 war-nosb no wait covers, k_swdiv's ``STG.E.U16 ..., R7``
    before ``S2R R7``) and avoids ``risky_r`` first; with no register left it refuses
    (``detail.reason = "dual_tail_store_read"``). Its exit timer never reads into ``timer_scratch``,
    the R the fixed entry timer reads through, whose gate wants that ``CS2R.32`` text once."""
    from .. import direct as direct_mod
    from .. import lifetime
    if kit.gt_entry is None or kit.ur_clk_entry is None:
        raise KtimeError("ktime_no_budget",
                         "the dual copy's lifetime tail needs the entry global timer and the "
                         "entry clock kept to the exit (EpilogueKit.gt_entry, ur_clk_entry). Fix: "
                         "dual_copy: \"off\" (the single copy)")
    free_r, free_ur, free_p = free
    entry = SimpleNamespace(home=SimpleNamespace(regs=(f"UR{kit.ur_clk_entry}",),
                                                 storage=STORAGE_UR))
    held_r, risky_r = frozenset(held_r), frozenset(risky_r)

    def no_room(why: str) -> KtimeError:
        read = sorted(r for r in free_r if r in held_r)
        return KtimeError("ktime_no_budget",
                          f"the dual exit block's tail needs {why}, free at the exits and read by "
                          f"no store of the kernel that is still in flight there: {len(read)} of "
                          f"the {len(free_r)} free R are such a store's source "
                          f"({', '.join(f'R{r}' for r in read[:8])}), and its read takes no "
                          f"scoreboard, so no wait can cover the tail's write (S4 war-nosb). Fix: "
                          f"dual_copy: \"off\" (the single copy)",
                          detail={"reason": "dual_tail_store_read", "held_r": read,
                                  "free_r": sorted(free_r)})
    if kit.r_tmp in held_r:
        raise no_room(f"its scratch (R{kit.r_tmp})")
    unheld = [r for r in free_r if r not in held_r and r != kit.r_tmp]
    off = int(timer_scratch[1:]) if timer_scratch else None
    pools = [p for p in ([r for r in unheld if r not in risky_r], unheld) if p]
    got = None
    for pool in pools:
        try:
            got = (lifetime.choose_kit(kit, (pool, free_ur, free_p), entry, timer_off=off,
                                       arch=arch, counted=kplan.warps.counted), pool)
            break
        except KtimeError:
            continue
    if got is None:
        raise no_room("lifetime's aligned four-register store bank and an address pair")
    (lk, q), pool = got
    tail_free = (pool, free_ur, free_p)
    taken = (set(range(q, q + 4))
             | ({lk.r_addr, lk.r_addr + 1} if lk.r_addr is not None else set())
             | {kit.r_tmp})
    spare = ([r for r in pool if r not in taken and r not in risky_r]
             or [r for r in pool if r not in taken])
    segs = [tuple(x) for x in dual["segments"]]
    chain = len(segs) > 1
    if not spare:
        raise no_room("one more R for the range test, beside lifetime's quad and pair")
    rs = spare[0]
    gx, gy, gz, _bx, _by, _bz, wpb = epi_mod.launch_dims(grid, block)
    n = sum(c for _f, c in segs)
    row = epi_mod._row
    test = list(epi_mod._warp_index_rows(kit, arch, grid, block))
    test.append(row(f"MOV R{rs}, UR{kit.ur_t}"))
    if not chain:
        if segs[0][0]:
            test.append(row(f"IADD3 R{rs}, PT, PT, R{rs}, -{hex(segs[0][0])}, RZ"))
    else:
        # The chain accumulates in the warp-index scratch with lifetime's predicate.
        test += [row(t) for t in direct_mod._slot_chain(
            f"R{rs}", f"R{kit.r_tmp}", segs, gx * gy * gz * wpb,
            uniform=False, pred=f"P{lk.p}")]
    lplan = dataclasses.replace(kplan, words_per_warp=4, table_words=0, warps=WarpFilter())
    _lk2, life = lifetime.exit_block(kit, tail_free, entry, lplan, grid, block, timer_off=off)
    life = [dict(r) for r in life]
    life.insert(len(life) - 1, row(f"ISETP.GE.U32.AND P{lk.p}, PT, R{rs}, {hex(n)}, P{lk.p}"))
    # The direct block first: its exit stamp is its first row, so a timed warp ends as in D17.
    return list(direct_rows) + test + life


def _dual_build(cubin: bytes, function: str, kw: dict, sel) -> Optional["KtimeBuild"]:
    """D18 DUAL COPY: a direct capture of warp ranges builds the dual cubin and times its copy.
    None without ranges or with ``dual_copy: "off"``. A selection that names rows refuses, so
    the caller's fallback builds the single copy."""
    bx, by, bz = (list(kw["block"]) + [1, 1, 1])[:3]
    segs = sel.warps.dual_segments((bx * by * bz + 31) // 32)
    if not segs or not dual_mod.dual_on():
        return None
    if sel.names_rows():
        raise dual_mod.rows_refusal()
    workdir = kw["workdir"]
    stages.progress("planning", "dual copy: the prologue, the original, the copy")
    d = dual_mod.build_dual(cubin, function, arch=kw["arch"], grid=kw["grid"], block=kw["block"],
                            segs=segs, workdir=os.path.join(workdir, "dual"))
    # Stage 2 may waive a pair only when the original was vouched; the stage-1 cubin never is.
    orig_vouched = pristine_mod.armed_for(cubin)
    info = {"copy_rows": list(d.copy_rows), "n_prologue": d.n_prologue, "n_orig": d.n_orig,
            "n_copy": d.n_copy, "segments": [list(x) for x in segs],
            "orig_vouched": bool(orig_vouched)}
    stage = dual_mod.DualJudge(facts=d.facts, mid_origins=list(d.row_origins),
                               vouched=bool(orig_vouched), copy_pcs=dict(d.copy_pcs))
    # stage 1's rows have real origins in the cubin stage 2 builds on, so apply-project
    # cannot tell them from the kernel's. Stage 2 builds as proven, frees no row and forces no
    # pair, and its refusal says it came from here (_scheduled_build then tries nothing on it).
    with dual_mod.judging(stage), schedule_mod.building(schedule_mod.PROVEN), \
            schedule_mod.freeing(frozenset()):
        try:
            b = build_instrumented(d.cubin, function,
                                   **dict(kw, dual=info, workdir=os.path.join(workdir, "timed")))
        except KtimeError as exc:
            exc.detail["dual_stage"] = 2
            raise
    # Stage 1's warnings first, said as its own; a waived pair stage 2 warns too is said once,
    # by stage 2 (the words that ship: pristine.dedupe_waived).
    shipped = {getattr(w, "pair", None) for w in b.warnings} - {None}
    b.warnings[:0] = [(WaivedWarning(f"dual copy: {w}", w.pair, w.score)
                       if getattr(w, "pair", None) is not None else f"dual copy: {w}")
                      for w in d.warnings if getattr(w, "pair", None) not in shipped]
    direct_sum = b.plan_summary.setdefault("direct", {})
    gx, gy, gz = (list(kw["grid"]) + [1, 1, 1])[:3]
    # THE DUAL LAYOUT (D18): region L, one lifetime record per warp, then region D.
    direct_sum["dual"] = dict(
        info, dual_cubin_bytes=len(d.cubin),
        lifetime_off=FILE_HEADER, lifetime_slots=gx * gy * gz * ((bx * by * bz + 31) // 32),
        lifetime_bytes=16, direct_off=slot0_offset(b.table_words),
        direct_slots=sum(c for _f, c in segs), words_per_warp=b.words_per_warp,
        waived_pristine=list(d.waived_pristine),
        ranges=[[f, f + c - 1] for f, c in segs])
    return b


def _blocks_build(cubin: bytes, function: str, kw: dict, blocks) -> "KtimeBuild":
    """D20 BLOCK RANGE: stage 1 builds the entry test, the original and the copy
    (dual.build_dual with ``blocks``); stage 2 times the copy alone, its records one warp slot
    for each warp of the range (warps.ctas's slot law, so the read-back is the range's). A range
    naming every block is the ordinary build."""
    from .. import blocks as blocks_mod
    first, last = blocks_mod.validate_blocks(blocks)
    blocks_mod.refuse_unsupported(kw["capture_mode"], kw["loops"],
                                  dual_mod.request_selection(kw))
    n = blocks_mod.check_grid(first, last, kw["grid"])
    # the size law's refusals before stage 1's edit lane runs; its 32-bit warp index bounds
    # the entry test's linear block index too
    warp_slot_count(kw["grid"], kw["block"], WarpFilter(ctas=(first, last)))
    cluster = cubin_io.cluster_dims(cubin, function)
    blocks_mod.refuse_split_cluster(first, last, kw["grid"], cluster, function)
    if first == 0 and last == n - 1:
        b = build_instrumented(cubin, function, **kw)
        b.warnings.insert(0, f"blocks [0, {n - 1}] names every block of the grid, so this is "
                             f"the ordinary build, every block timed")
        return b
    if schedule_mod.current() == schedule_mod.RESCHEDULE:
        # stage 2 builds as proven (below), so "reschedule" would be recorded and never done
        raise KtimeError("ktime_selection",
                         f"blocks [{first}, {last}] and schedule \"reschedule\" cannot go together: "
                         f"a block range builds its timed copy as proven, so it never hands the "
                         f"kernel's rows to the scheduler. Fix: schedule \"repair\" (the default) "
                         f"or \"proven\" to time blocks {first}..{last}, or blocks [0, {n - 1}], "
                         f"the ordinary build, which reschedules and times every block",
                         {"option": "schedule", "value": schedule_mod.RESCHEDULE,
                          "blocks": [first, last]})
    workdir = kw["workdir"]
    stages.progress("planning", f"block range: the entry test, the original, the copy for "
                                f"blocks {first}..{last} of {n}")
    d = dual_mod.build_dual(cubin, function, arch=kw["arch"], grid=kw["grid"],
                            block=kw["block"], workdir=os.path.join(workdir, "blocks"),
                            blocks=(first, last))
    staged_cluster = cubin_io.cluster_dims(d.cubin, function)
    if staged_cluster != cluster:
        # stage 2 plans its ring and its launch from the stage-1 cubin (smemring, reglimits)
        raise KtimeError("ktime_identity_gate",
                         f"block range: stage 1's cubin of {function!r} declares clusters of "
                         f"{staged_cluster}, where the kernel's declares {cluster}",
                         {"reason": "cluster_changed", "cluster": cluster,
                          "stage1": staged_cluster})
    # Stage 2 may waive a pair only when the original was vouched; the stage-1 cubin never is.
    orig_vouched = pristine_mod.armed_for(cubin)
    entry_test = blocks_mod.text_words(d.cubin, function)[:d.n_prologue]
    info = {"blocks": [first, last], "copy_rows": list(d.copy_rows),
            "timed_rows": list(d.timed_rows), "n_prologue": d.n_prologue, "n_orig": d.n_orig,
            "n_copy": d.n_copy, "entry_test": ["%x" % w for w in entry_test],
            "calls": sorted([int(c), int(b)] for c, b in d.calls.items()),
            "orig_vouched": bool(orig_vouched),
            # [stage-1 row, slot mask] of each .reuse flag stage 1's apply-project cleared
            **({"reuse_stated": sorted([int(r), int(m)] for r, m in d.reuse_stated.items())}
               if d.reuse_stated else {})}
    stage = dual_mod.DualJudge(facts=d.facts, mid_origins=list(d.row_origins),
                               vouched=bool(orig_vouched), copy_pcs=dict(d.copy_pcs))
    # the reported case, as for the dual copy (_dual_build): stage 1's rows have real origins in the cubin
    # stage 2 builds on, so apply-project cannot tell them from the kernel's. Stage 2 builds as
    # proven, frees no row and forces no pair, and its refusal says it came from here
    # (_scheduled_build then tries nothing on it).
    with dual_mod.judging(stage), schedule_mod.building(schedule_mod.PROVEN), \
            schedule_mod.freeing(frozenset()):
        try:
            b = build_instrumented(d.cubin, function,
                                   **dict(kw, warps={"ctas": [first, last]}, timed_copy=info,
                                          workdir=os.path.join(workdir, "timed")))
        except KtimeError as exc:
            exc.detail["dual_stage"] = 2
            raise
    b.warnings[:0] = [f"block range: {w}" for w in d.warnings]
    b.plan_summary["blocks"] = {
        "first": first, "last": last, "grid_blocks": n, "timed_blocks": last - first + 1,
        "n_prologue": d.n_prologue, "n_orig": d.n_orig, "n_copy": d.n_copy,
        "timed_rows": list(d.timed_rows), "stage1_cubin_bytes": len(d.cubin),
        "original": d.original_gate}
    return b


def _late_innocent(exc: KtimeError, seed: Optional[Dict[int, dict]] = None,
                   nops: Optional[Dict[int, dict]] = None,
                   stamps: Optional[Dict[int, dict]] = None) -> bool:
    """Did THE LATE WAIT not cause this refusal? True when the D7.1 attribution names points,
    D7.3 NOPs (a fast wait between two kernel rows waits no store of ours) or D17 held producer
    stamps, and no point it names, whole or by its stamp, had its closing wait moved late, or
    when ktime's restore gate asks for D7.4 NOPs (``_restore_carriers``: waits between two kernel
    rows, which wait no store of ours either; the degrade's first round puts the NOPs in);
    any doubt answers False."""
    from .. import direct as direct_mod
    if _restore_carriers(exc):
        return True
    named: Dict[int, dict] = {} if seed is None else seed
    nops = {} if nops is None else nops
    stamps = {} if stamps is None else stamps
    try:
        _degrade_round(exc, named, 0, 0.0, exc, nops=nops, stamp_dropped=stamps)
    except Exception as e:              # noqa: BLE001 - doubt: not innocent
        budget_clock.transient_if_box(e)    # this build turns the late wait off
        return False
    if not named and not nops and not stamps:
        return False
    plan = getattr(exc, "ktime_plan", None)
    if plan is None:
        return False
    for sh in plan.shards:
        for q in sh.planned:
            if q.point.row not in named and q.point.row not in stamps:
                continue
            home = q.home_pre if q.home_pre is not None else q.home
            store = getattr(home, "store", None) if home is not None else None
            if not store:
                continue
            if any(direct_mod.wait_of(q, k) is not None for k in range(len(store["sites"]))):
                return False
    return True


def _degrade_build(cubin: bytes, function: str, workdir, degrade: bool, kw: dict,
                   seed: Optional[Dict[int, dict]] = None, seed_exc: Optional[KtimeError] = None,
                   late_guard: bool = False,
                   seed_nops: Optional[Dict[int, dict]] = None,
                   seed_stamps: Optional[Dict[int, dict]] = None) -> "KtimeBuild":
    """The D7.1 degrade loop: on a scheduler refusal the waiver attributes to droppable stamps,
    plan those points out and rebuild (at most ``degrade.MAX_ROUNDS`` times). D7.3: a fast wait
    between two kernel rows gets a NOP in front of its waiter in the rebuild instead. D7.4: a
    wait ktime's restore gate finds no row of ktime's to carry gets a NOP in front of the row
    the wait came off (``_restore_carriers``). D17: a refusal that rests only on a direct wait's
    held producer stamp rebuilds without that stamp and keeps the wait (``stamp_dropped``,
    beside ``not_timed``).

    ``seed``/``seed_nops``/``seed_stamps``/``seed_exc``: round 0 already refused, start at
    round 1; a ``seed_exc`` that asks for D7.4 NOPs seeds them itself.
    ``late_guard``: a round whose refusal names a point the late wait moved re-raises, so the
    caller rebuilds with the late wait off instead of dropping it.

    A refusal this loop raises carries what it settled on (``ktime_degrade``, a
    ``_DegradeCarry``). ``force``'s second build (``_FORCE_CARRY`` while
    ``schedule.forcing_now()``) starts each of its builds from that carry, the one-build try of a
    direct capture included."""
    carry = _FORCE_CARRY.get() if schedule_mod.forcing_now() else None
    if kw.get("capture_mode") == "hang" or not degrade:
        if carry is None:
            return _build_once(cubin, function, **kw)
        build = _build_once(cubin, function, not_timed=dict(carry.not_timed),
                            s7_nops=dict(carry.nops), stamp_dropped=dict(carry.stamp_dropped),
                            **kw)
        if carry.not_timed:
            _note_coverage(build, carry.planned_first, carry.rounds, carry.seconds,
                           carry.stamp_dropped)
        return build
    not_timed: Dict[int, dict] = dict(carry.not_timed) if carry else {}
    nops: Dict[int, dict] = dict(carry.nops) if carry else {}
    stamp_dropped: Dict[int, dict] = dict(carry.stamp_dropped) if carry else {}
    planned_first: Optional[set] = carry.planned_first if carry else None
    rounds_before = carry.rounds if carry else 0
    first: Optional[KtimeError] = None
    rebuild_s = carry.seconds if carry else 0.0
    start = 0
    seed_carriers = _restore_carriers(seed_exc) if seed_exc is not None else {}
    if seed or seed_nops or seed_stamps or seed_carriers:
        not_timed.update({r: dict(rec, round=1) for r, rec in (seed or {}).items()})
        nops.update({r: dict(rec, round=1) for r, rec in (seed_nops or {}).items()})
        stamp_dropped.update({r: dict(rec, round=1) for r, rec in (seed_stamps or {}).items()})
        first = seed_exc
        plan = getattr(seed_exc, "ktime_plan", None)
        if plan is not None and planned_first is None:
            planned_first = _stamped_points(plan.shards)
        start = 1
        if seed_carriers:
            # a direct capture's one-build try refused at the restore (_late_innocent, which
            # then names no point, NOP or stamp of its own)
            _carrier_round(seed_exc, seed_carriers, not_timed, nops, 0, 0.0, seed_exc,
                           stamp_dropped=stamp_dropped)
            stages.progress("instrumenting", carrier_round_words(1, seed_carriers))
        else:
            stages.progress("instrumenting", degrade_round_words(
                1, seed or {}, len(seed or {}), seed_nops or {}, seed_stamps or {}))
    rnd = start
    # the last set-up the scheduler itself refused (round 0's, before the seed's points, is the
    # carry's or none), which is what a refusal from here carries
    settled = ((dict(carry.not_timed), dict(carry.nops), dict(carry.stamp_dropped), rounds_before)
               if carry else ({}, {}, {}, 0))
    try:
        for rnd in range(start, degrade_mod.MAX_ROUNDS + 1):
            # Each rebuild gets its own workdir: KernelBox's dump refuses a used directory.
            kw_r = dict(kw, workdir=(workdir if rnd == 0
                                     else os.path.join(workdir, f"round{rnd}")))
            t0 = time.monotonic()
            try:
                # a round's rebuild says so in every progress line it shows.
                with stages.prefixed(f"degrade round {rnd}" if rnd else None):
                    build = _build_once(cubin, function, not_timed=dict(not_timed),
                                        s7_nops=dict(nops), stamp_dropped=dict(stamp_dropped),
                                        **kw_r)
            except KtimeError as exc:
                if rnd:
                    rebuild_s += time.monotonic() - t0
                else:
                    first = exc
                    plan = getattr(exc, "ktime_plan", None)
                    if plan is not None and planned_first is None:
                        planned_first = _stamped_points(plan.shards)
                carriers = _restore_carriers(exc)
                if rnd and not (_degradable(exc) or carriers):
                    # A rebuild refused for another reason: the first refusal stands.
                    raise _with_rebuild_error(first, exc, not_timed, rnd, rebuild_s, nops,
                                              stamp_dropped)
                # settled only when every shard of the round refused at the scheduler: a sibling
                # shard's later gate is this set-up's failure too,
                # and so is the identity gate's refusal D7.5 reads (_DegradeCarry)
                if all(_degradable(e) and e.code == "ktime_sched_verify"
                       for e in _round_errors(exc)):
                    settled = (dict(not_timed), dict(nops), dict(stamp_dropped),
                               rounds_before + rnd)
                if late_guard and not _late_innocent(exc):
                    if rnd and _first_stands(first, exc):
                        raise _with_rebuild_error(first, exc, not_timed, rnd, rebuild_s, nops,
                                                  stamp_dropped)
                    raise exc
                if carriers:
                    _carrier_round(exc, carriers, not_timed, nops, rnd, rebuild_s, first,
                                   stamp_dropped=stamp_dropped)
                    stages.progress("instrumenting", carrier_round_words(rnd + 1, carriers))
                    continue
                had, had_stamps = set(nops), set(stamp_dropped)
                dropped = _degrade_round(exc, not_timed, rnd, rebuild_s, first, nops=nops,
                                         stamp_dropped=stamp_dropped)
                if dropped is None:  # a caller's stand-in round
                    dropped = {r: v for r, v in not_timed.items() if v.get("round") == rnd + 1}
                added = {r: v for r, v in nops.items() if r not in had}
                stamped = {r: v for r, v in stamp_dropped.items() if r not in had_stamps}
                stages.progress("instrumenting", degrade_round_words(
                    rnd + 1, dropped, len(not_timed), added, stamped))
                continue
            except Exception as exc:        # noqa: BLE001 - re-raised below
                if not rnd:
                    raise
                rebuild_s += time.monotonic() - t0
                raise _with_rebuild_error(first, exc, not_timed, rnd, rebuild_s, nops,
                                          stamp_dropped) from exc
            if rnd:
                rebuild_s += time.monotonic() - t0
            if (rnd or carry is not None) and not_timed:
                _note_coverage(build, planned_first, rounds_before + rnd, rebuild_s,
                               stamp_dropped)
            return build
    except KtimeError as exc:
        settled_nt, settled_nops, settled_stamps, settled_rounds = settled
        if settled_nt or settled_nops or settled_stamps:
            exc.ktime_degrade = _DegradeCarry(settled_nt, settled_nops, planned_first,
                                              settled_rounds, rebuild_s,
                                              stamp_dropped=settled_stamps)
        raise
    raise AssertionError("unreachable: the last round raises")


def _note_coverage(build, planned_first, rounds: int, seconds: float,
                   stamp_dropped: Optional[Dict[int, dict]] = None) -> None:
    """D7.1's coverage figure on a build some points were planned out of
    (``plan_summary.coverage`` and its warning line). ``stamp_dropped``: the waits a round left
    without their held producer stamp (D17); the line counts those the build still times."""
    timed = _stamped_points(build.shards)
    not_timed = build.plan_summary.get("not_timed") or ()
    cov = degrade_mod.coverage(planned_first or set(), timed, not_timed,
                               [build.facts.origin(i) for i in range(len(build.facts.texts))],
                               rounds, seconds)
    build.plan_summary["coverage"] = cov
    build.warnings.append(degrade_mod.coverage_line(
        cov, stamps_dropped=_stamps_kept_waits(stamp_dropped, timed, not_timed)))
    build.plan_summary.setdefault("warnings", []).append(build.warnings[-1])


def _stamps_kept_waits(stamp_dropped: Optional[Dict[int, dict]], timed: set,
                       not_timed) -> int:
    """How many waits a round left without their held producer stamp the build still times:
    each row in ``stamp_dropped`` whose point is among the build's measured points (``timed``,
    ``_stamped_points``) and is not in its ``not_timed`` records."""
    untimed = {r.get("row") for r in not_timed}
    return sum(1 for row, rec in (stamp_dropped or {}).items()
               if (row, rec.get("kind")) in timed and row not in untimed)


def degrade_round_words(rnd: int, dropped: Dict[int, dict], total: int,
                        nops: Optional[Dict[int, dict]] = None,
                        stamps: Optional[Dict[int, dict]] = None) -> str:
    """A D7.1 degrade round's progress line (a rebuild re-showed "emitting the recipes"
    with no reason): "degrade round 2: the scheduler refused 3 pair(s); dropping 2 point(s) at
    rows #41, #57 and the producer stamp of 1 point(s) at row #60; rebuilding (round 2 of at
    most 3)". ``dropped``: {row: record} this round leaves untimed; ``total``: every point
    untimed so far; ``nops``: {kernel row: record} this round puts a NOP in front of (D7.3);
    ``stamps``: {row: record} of the waits this round keeps without their held producer stamp
    (D17)."""
    nops = nops or {}
    stamps = stamps or {}
    pairs = {json.dumps(r.get("pair"), sort_keys=True, default=str)
             for r in list(dropped.values()) + list(stamps.values()) + list(nops.values())}
    rows, held = sorted(dropped), sorted(stamps)
    more = f" ({total} untimed in all)" if total > len(rows) else ""
    drops = ([f"{len(rows)} point(s) at rows {rows_list(rows)}{more}"]
             if rows or not (nops or held) else [])
    drops += ([f"the producer stamp of {len(held)} point(s) at "
               f"{'row' if len(held) == 1 else 'rows'} {rows_list(held)}"] if held else [])
    what = [f"dropping {' and '.join(drops)}"] if drops else []
    what += [f"a NOP in front of {rows_list(sorted(nops))} (D7.3)"] if nops else []
    return (f"degrade round {rnd}: the scheduler refused {len(pairs)} pair(s); "
            f"{'; '.join(what)}; rebuilding (round {rnd} of at most {degrade_mod.MAX_ROUNDS})")


def _restore_carriers(exc: BaseException) -> Dict[int, dict]:
    """D7.4: {kernel row: record} of the NOPs a refusal of ktime's restore gate asks for,
    or {} for any other refusal. Every record the restore refused must be a wait between two
    kernel rows that no row ktime added carries (``detail.uncarried``, waits._restore_refusal).
    A NOP goes only in front of a row the restore took that wait back from (``taken_back``), and
    only when no branch lands on any such row: a branch landing there would skip the NOP
    (``facts.branch_target_rows``), so it could not carry the wait, and the refusal stands
    whole. The rebuild's restore moves
    the wait onto the NOP and checks the whole program again, a hazard at another row included,
    or refuses."""
    detail = getattr(exc, "detail", None)
    plan = getattr(exc, "ktime_plan", None)
    if not (isinstance(exc, KtimeError) and exc.code == "ktime_sched_verify"
            and isinstance(detail, dict) and detail.get("reason") == "wait_restore_hazard"
            and plan is not None):
        return {}
    want = detail.get("uncarried") or ()
    if not want or len(want) != detail.get("n_blocking"):
        return {}
    want = [w for w in want if w.get("taken_back")]
    targets = plan.facts.branch_target_rows()
    if not want or any(w["row"] in targets for w in want):
        return {}
    out: Dict[int, dict] = {}
    for w in want:
        out.setdefault(w["row"], {"carrier": {"bar": w["bar"], "pair": w["record"]}})
    return out


def _carrier_round(exc: KtimeError, carriers: Dict[int, dict], not_timed: Dict[int, dict],
                   nops: Dict[int, dict], rnd: int, seconds: float,
                   first: Optional[KtimeError],
                   stamp_dropped: Optional[Dict[int, dict]] = None) -> None:
    """D7.4, one round: a NOP in front of each kernel row in ``carriers``
    (``_restore_carriers``) for the rebuild, added to ``nops`` beside D7.3's, or ``exc`` re-raised
    with why not: a NOP already sits in front of such a row, the NOP would sit inside a loop of a
    span the caller named (``degrade.nop_in_span_loop``), or the rounds are spent. The refusal's
    ``detail.not_timed`` names what the rounds before it dropped, ``stamp_dropped``'s D17 producer
    stamps included."""
    detail = exc.detail
    if first is not None and first is not exc:
        detail["first_refusal"] = str(first)[:1000]
    plan = exc.ktime_plan
    spaced = sorted(set(carriers) & set(nops))
    looped = degrade_mod.nop_in_span_loop(
        [q.point for sh in getattr(plan, "shards", ()) for q in sh.planned],
        getattr(plan.facts, "loop_header_row", None), carriers)
    why = None
    if spaced:
        why = (f"a NOP already sits in front of {rows_list(spaced)} and the restore still finds "
               f"no row of ktime's that carries the wait there")
    elif looped:
        why = looped
    elif rnd >= degrade_mod.MAX_ROUNDS:
        why = (f"the degrade rounds are spent ({degrade_mod.MAX_ROUNDS} rebuild(s)), and the "
               f"restore still finds no row of ktime's to carry the wait the scheduler put on "
               f"{rows_list(sorted(carriers))}")
    if why is not None:
        detail["not_timed"] = _not_timed_detail(why, not_timed, rnd, seconds, nops=nops,
                                                stamp_dropped=stamp_dropped)
        raise exc
    for row, rec in carriers.items():
        nops[row] = dict(rec, round=rnd + 1)


def carrier_round_words(rnd: int, carriers: Dict[int, dict]) -> str:
    """A D7.4 round's progress line: "degrade round 1: ktime's restore gate found no row
    of ktime's to carry the wait the scheduler put on the reported case; a NOP in front of it; rebuilding
    (round 1 of at most 3)"."""
    rows = sorted(carriers)
    return (f"degrade round {rnd}: ktime's restore gate found no row of ktime's to carry the "
            f"wait the scheduler put on {rows_list(rows)}; a NOP in front of "
            f"{'it' if len(rows) == 1 else 'each'}; rebuilding (round {rnd} of at most "
            f"{degrade_mod.MAX_ROUNDS})")


def _drain_for_build(sr, warp_slots: int, params: tuple, warps,
                     pool_slots: Optional[int] = None, *, launches, table_words: int = 0,
                     readback_bytes: Optional[int] = None):
    """D21: the shard's drained ring, its buffers sized for the warps the record holds and its
    plan holding the c[0x0] offsets of their appended pointers. The size law may narrow the
    selection after the ring is planned, so the global-warp layout is held to the final
    selection here. ``pool_slots``: a second run's pool, at least that many slots in whole
    groups (``build_instrumented(ring_drain_pool_slots=)``).

    ``launches``: every shard of the build, the duration shard too, whose run reads the
    buffers back in its one dispatch beside every launch's record and guard and the numeric
    gate's outputs, within the run's read-back budget (``readback_bytes``). The plan sized them
    with the same function (``ringdrain.size_for_run``), and planned the ring's copy at EXIT
    where they did not fit, so a build of that plan sizes them as it did."""
    from . import ringdrain
    with _abi_mod.readback_budget(readback_bytes):
        sizes, why = ringdrain.size_for_run(sr.drain.chunk_bytes, warp_slots, warps, launches,
                                            table_words=table_words)
    if why is None and pool_slots is not None:
        sizes, why = ringdrain.resize_for_counter(sizes, ringdrain.validate_pool_slots(pool_slots))
    if why is not None:
        raise ringdrain.ring_budget_error(why)
    drain = dataclasses.replace(sr.drain, sizes=sizes, fixed_param=int(params[0]),
                                pool_param=int(params[1]))
    return dataclasses.replace(sr, drain=drain)


def _spill_frame(shards) -> Optional[tuple]:
    """D19: ``(F, S)`` of a direct plan with the spill on, S its slots' bytes (0: none spilled);
    None without one. A direct plan measures in one shard (D17): the most any shard needs."""
    out = None
    for sh in shards:
        dp = getattr(getattr(sh, "allocation", None), "direct", None)
        sp = getattr(dp, "spill", None) if dp is not None else None
        if sp is None or not sp.on:
            continue
        nb = spill_mod.frame_bytes(sp.book.slots)
        if out is None or nb > out[1]:
            out = (sp.frame, nb)
    return out


def _stamped_points(shards) -> set:
    """Measured points other than entry and exits (always timed, so they would flatter
    coverage), as ``(row, kind)``: pids renumber per plan, rows and kinds do not."""
    return {(q.point.row, q.point.kind) for sh in shards if not getattr(sh, "duration", False)
            for q in sh.planned if q.point.kind not in ("entry", "exit")}


def _degradable(exc: BaseException) -> bool:
    """Is ``exc`` a refusal D7 NOT TIMED can read (shard and plan attached)? A scheduler
    refusal with its step, or the one identity-gate refusal D7.5 reads (``_raise_on_ktimes_row``)."""
    if not (isinstance(exc, KtimeError) and getattr(exc, "ktime_job", None) is not None
            and getattr(exc, "ktime_plan", None) is not None):
        return False
    if exc.code == "ktime_sched_verify":
        return bool(degrade_mod.refused_tiers(getattr(exc, "step_result", None) or {}))
    return _raise_on_ktimes_row(exc)


def _first_stands(first: Optional[BaseException], exc: BaseException) -> bool:
    """D7.5: does the first refusal stand when a rebuild's refusal ``exc`` ends the rounds? Yes for
    an identity refusal D7.5 reads after a first refusal of another code, as before D7.5: repair,
    force and THE LATE WAIT's rebuild read the first refusal's code.
    The caller raises ``_with_rebuild_error``."""
    return (first is not None and first is not exc and _raise_on_ktimes_row(exc)
            and getattr(first, "code", None) != exc.code)


def _raise_on_ktimes_row(exc: BaseException) -> bool:
    """D7.5: is ``exc`` the identity gate's refusal of a stall the scheduler raised on a
    kernel row whose control word ktime set itself (gates.raised_controls, check
    ``ktime_declared``)? It is the only identity refusal D7 reads; every other one stands."""
    detail = getattr(exc, "detail", None)
    return (isinstance(exc, KtimeError) and exc.code == "ktime_identity_gate"
            and isinstance(detail, dict) and detail.get("reason") == "sched_raised_row"
            and detail.get("check") == "ktime_declared")


def _not_timed_detail(why: str, not_timed: Dict[int, dict], rnd: int,
                      seconds: float, unattributed=(), nops=None, stamp_dropped=None) -> dict:
    """A refusal's ``detail.not_timed``: ``nops`` and ``stamp_dropped`` (the waits a round left
    without their held producer stamp, D17) only when a round added one."""
    out = {"why": why, "rounds": rnd, "rebuild_seconds": round(seconds, 1),
           "dropped": [dict(r, row=k) for k, r in sorted(not_timed.items())],
           "unattributed": list(unattributed)}
    if nops:
        out["nops"] = [dict(r, row=k) for k, r in sorted(nops.items())]
    if stamp_dropped:
        out["stamp_dropped"] = [dict(r, row=k) for k, r in sorted(stamp_dropped.items())]
    return out


def _with_rebuild_error(first: KtimeError, exc: BaseException, not_timed: Dict[int, dict],
                        rnd: int, seconds: float, nops=None, stamp_dropped=None) -> KtimeError:
    """The first refusal, with what the rounds dropped and how the last rebuild failed. The
    sentence names only the lists that hold something: "a rebuild without the points below and
    without the producer stamps below and with the NOPs below failed (...)"."""
    if not isinstance(first.detail, dict):
        first.detail = {}
    what = ((["without the points below"] if not_timed else [])
            + (["without the producer stamps below"] if stamp_dropped else [])
            + (["with the NOPs below"] if nops else []))
    nt = _not_timed_detail(f"a rebuild {' and '.join(what) + ' ' if what else ''}failed "
                           f"({type(exc).__name__}), so the first refusal stands", not_timed, rnd,
                           seconds, nops=nops, stamp_dropped=stamp_dropped)
    nt["rebuild_error"] = {"type": type(exc).__name__, "code": getattr(exc, "code", None),
                           "message": str(exc)[:1000]}
    first.detail["not_timed"] = nt
    return first


def _attribute_raise(err: KtimeError) -> "degrade_mod.Attribution":
    """D7.5: what to drop for the identity gate's refusal of a stall the scheduler raised
    on a kernel row whose control word ktime set itself. It is the point that owns the emitter's
    control replace at the row (``Emitter.op_owner``), or only that point's held producer stamp
    when the stamp's op owns it (D17). The owner is the point that created the replace: a later
    point that changed the word in place is not recorded, so if the rebuild refuses at that row
    again, the next owner is named, within D7.1's round bound. When ktime's frame owns the
    replace, or the owner is a point no round may drop, nothing is dropped and the refusal
    stands."""
    em, plan, d = err.ktime_job["em"], err.ktime_plan, err.detail
    pc = d.get("pc")
    texts = plan.facts.texts
    at = next((i for i in range(len(texts)) if plan.facts.origin(i) == pc), None)
    end = {"pc": pc, "text": texts[at] if at is not None else None}
    pair = {"rule": "identity", "kind": "sched_raised_row", "producer": end, "consumer": end}
    owners = {w for op, w in zip(em.ops, em.op_owner)
              if op.get("op") == "replace" and op.get("origin") == pc and "control" in op}
    w = next(iter(owners)) if len(owners) == 1 else None
    held = producer_owner_pid(w)
    points = {q.point.pid: q.point for q in err.ktime_job["planned"]}
    p = points.get(w if held is None else held)
    raised = (f"the scheduler of record raised the stall of the kernel row at {pc} "
              f"({d.get('old')} -> {d.get('new')}) to cover a floor at ktime's edit, and")
    if held is not None and p is not None and getattr(p, "producer_row", None) is not None:
        # D17: the stamp goes alone and the wait stays. The window [at, at + 1) holds the raised
        # row as a producer row, so in the rebuild no wait's held stamp goes in the gap behind it
        # (points._in_refused_window reads it half-open)
        return degrade_mod.Attribution(stamp_drops={p.row: {
            "why": f"{raised} this wait's held producer stamp had set that row's control word, "
                   f"so ktime's identity gate could not vouch for the raise",
            "pair": pair, "kind": p.kind, "stamps": [],
            "window": [at, at + 1] if at is not None else None}})
    why = (f"{raised} this point had set that row's control word, so ktime's identity gate "
           f"could not vouch for the raise")
    if p is None or not degrade_mod.droppable(p):
        rests_on = ("ktime's frame (entry rows, exit block or sites, drains)" if None in owners
                    else "a control word no point of this shard set" if p is None
                    else "a stamp the caller named, the entry or an exit")
        return degrade_mod.Attribution(unattributed=[{
            "why": f"the scheduler of record raised the stall of the kernel row at {pc}, whose "
                   f"control word ktime set itself, and no point ktime may drop set it",
            "pair": pair, "rests_on": rests_on}])
    return degrade_mod.Attribution(drops={p.row: {"why": why, "pair": pair, "kind": p.kind,
                                                  "stamps": []}})


def _attribute_one(err: KtimeError) -> "degrade_mod.Attribution":
    from ..refusal_text import refusal_workspace, workspace_rows
    if _raise_on_ktimes_row(err):
        return _attribute_raise(err)
    job, step, plan = err.ktime_job, err.step_result, err.ktime_plan
    fact = step.get("sched_refusal")
    path = refusal_workspace(step.get("stderr") or "", fact if isinstance(fact, dict) else None)
    rows = workspace_rows(path) if path else None
    if not rows:
        return degrade_mod.Attribution(unattributed=[{
            "why": "the scheduled program's rows could not be read",
            "pair": None, "rests_on": "unknown"}])
    em = job["em"]
    pcs = [plan.facts.origin(i) for i in range(len(plan.facts.texts))]
    return degrade_mod.attribute(step, rows, em.ops, em.op_owner, pcs,
                                 {q.point.pid: q.point for q in job["planned"]})


def _round_errors(exc: KtimeError) -> list:
    """Every shard's refusal of one build: ``exc`` first, then its ``group_errors``. One build,
    one plan: a sibling refusal without a plan reads the raised one's."""
    errs = [exc] + [e for e in getattr(exc, "group_errors", ()) if e is not exc]
    for e in errs:
        if getattr(e, "ktime_plan", None) is None:
            e.ktime_plan = getattr(exc, "ktime_plan", None)
    return errs


def _degrade_round(exc: KtimeError, not_timed: Dict[int, dict], rnd: int,
                   seconds: float, first: Optional[KtimeError] = None,
                   nops: Optional[Dict[int, dict]] = None,
                   stamp_dropped: Optional[Dict[int, dict]] = None) -> Dict[int, dict]:
    """D7 NOT TIMED, one round: add the points whose stamps the refused shards' pairs rest on
    and return them, the kernel rows whose fast wait a NOP answers (D7.3, ``nops``) and the
    direct waits whose held producer stamp alone a pair rests on (D17, ``stamp_dropped``), or
    re-raise ``exc`` (saying why) when nothing explains a refusal, a dropped point or a NOP
    comes back, the rounds are spent, or the attribution itself fails. A stamp named again is
    the wait's to drop, so the dropped-point backstop answers a repeat."""
    nops = {} if nops is None else nops
    stamp_dropped = {} if stamp_dropped is None else stamp_dropped
    if not _degradable(exc):
        raise exc
    detail = exc.detail if isinstance(exc.detail, dict) else {}
    exc.detail = detail
    if first is not None and first is not exc:
        detail["first_refusal"] = str(first)[:1000]
    errs = _round_errors(exc)
    other = [e for e in errs if not _degradable(e)]
    drops: Dict[int, dict] = {}
    stamps: Dict[int, dict] = {}
    added: Dict[int, dict] = {}
    stuck: list = []
    blocked = False
    try:
        for e in errs:
            if e in other:
                continue
            got = _attribute_one(e)
            if not got.drops and not got.nops and not got.stamp_drops:
                blocked = True
            stuck += got.unattributed
            for row, rec in got.drops.items():
                drops.setdefault(row, rec)
            for row, rec in got.stamp_drops.items():
                stamps.setdefault(row, rec)
            for row, rec in got.nops.items():
                added.setdefault(row, rec)
        plan = exc.ktime_plan
        looped = degrade_mod.nop_in_span_loop(
            [q.point for sh in getattr(plan, "shards", ()) for q in sh.planned],
            getattr(plan.facts, "loop_header_row", None), added) if added else None
    except Exception as bug:  # noqa: BLE001 - the refusal stands
        budget_clock.transient_if_box(bug)
        if rnd and first is not None and first is not exc:
            # An unreadable rebuild refusal: the first refusal stands, with this attached.
            raise _with_rebuild_error(first, bug, not_timed, rnd, seconds, nops,
                                      stamp_dropped) from bug
        detail["not_timed"] = _not_timed_detail(
            f"the refusal could not be read pair by pair ({type(bug).__name__}: "
            f"{str(bug)[:300]}), so it stands", not_timed, rnd, seconds, nops=nops,
            stamp_dropped=stamp_dropped)
        raise exc from bug
    for row in sorted(stamps):
        if row in drops or row in stamp_dropped or row in not_timed:
            # A wait dropped whole takes its stamp with it. A stamp already dropped is no longer
            # emitted, so a refusal naming it again drops the wait, and a repeat after that
            # meets the already-untimed backstop below.
            drops.setdefault(row, stamps.pop(row))
    again = sorted(set(drops) & set(not_timed))
    spaced = sorted(set(added) & set(nops))
    why = None
    if other:
        why = (f"{len(other)} other shard(s) refused for another reason ({str(other[0])[:200]})")
    elif blocked or not (drops or added or stamps):
        why = ("no refused pair rests on a stamp ktime may drop or is a fast wait between two "
               "kernel rows (D7.3), so not timing part of the kernel cannot help, nor can a NOP")
    elif again:
        why = (f"the point(s) at row(s) {rows_list(again)} were already left untimed "
               "and the refusal still names them")
    elif spaced:
        # A backstop: a NOP that went in leaves the two rows apart, so nop_pc never names them.
        why = (f"a NOP already sits in front of {rows_list(spaced)} and the refusal still "
               "names the fast wait there")
    elif looped:
        why = looped
    elif rnd >= degrade_mod.MAX_ROUNDS:
        why = (f"{degrade_mod.MAX_ROUNDS} rebuild(s) without the stamps the refusals named"
               f"{', with a NOP at their fast waits,' if nops else ''} did not satisfy the "
               "scheduler of record")
    if why is not None:
        if rnd and _first_stands(first, exc):
            raise _with_rebuild_error(first, exc, not_timed, rnd, seconds, nops, stamp_dropped)
        detail["not_timed"] = _not_timed_detail(why, not_timed, rnd, seconds, stuck, nops,
                                                stamp_dropped)
        raise exc
    for row, rec in drops.items():
        not_timed[row] = dict(rec, round=rnd + 1)
    for row, rec in stamps.items():
        stamp_dropped[row] = dict(rec, round=rnd + 1)
    for row, rec in added.items():
        nops[row] = dict(rec, round=rnd + 1)
    return drops


def _build_once(cubin: bytes, function: str, *, arch: str, grid, block, workdir: str,
                settle_ns: int = 0, wait_shape: str = "auto", loops: str = "last",
                max_shards: int = 8, max_registers: Optional[int] = None,
                register_mode: str = REGISTER_MODE_DEFAULT, points=None, quick: bool = False,
                warps=None, exit_yield: str = epi_mod.EXIT_YIELD_DEFAULT,
                homes: str = reghome_mod.HOMES_AUTO, keep_work: bool = False, deadline=None,
                shmem: int = 0, ring_bytes: Optional[int] = None, ur_capture: str = "auto",
                cooperative: bool = False, num_sms: Optional[int] = None,
                readback_bytes: Optional[int] = None, latency: Optional[str] = None,
                timebase: str = "on", store_cache: str = "normal", store_width: str = "auto",
                capture_mode: str = "detailed", not_timed=None, duration: bool = True,
                log_overflow: str = "ring", dual: Optional[dict] = None,
                log_k: Optional[int] = None, spill: Optional[bool] = None,
                s7_nops=None, timed_copy: Optional[dict] = None,
                stamp_dropped=None, ring_drain: Optional[bool] = None,
                ring_drain_pool_slots: Optional[int] = None,
                ring_storage: str = RING_STORAGE_DEFAULT,
                ring_scope: str = RING_SCOPE_DEFAULT) -> KtimeBuild:
    """One plan and one build; ``not_timed``: points to plan without (D7 NOT TIMED);
    ``s7_nops``: {kernel row: record} each shard puts a NOP in front of (D7.3, D7.4);
    ``timed_copy``: D20's stage 2 (_blocks_build); ``stamp_dropped``: {point row: record} of
    direct waits to plan without their held producer stamp (D17)."""
    validate_loops(loops)  # D8: a removed mode refuses by name, hang mode too
    validate_ring_storage(ring_storage)
    validate_ring_scope(ring_scope)
    validate_log_overflow(log_overflow, capture_mode, loops)
    validate_log_k(log_k, capture_mode, loops)
    spill_mod.validate(spill, capture_mode)
    if dual is None and timed_copy is None:
        # a retry that would start past THE BUILD BUDGET stops before it plans. A dual or timed copy's stage 2
        # is no retry: its own first batch names its larger program's rows, and the budget is judged there
        workflow.check_build_budget()
    if capture_mode == "hang":
        from .. import hang
        with _abi_mod.readback_budget(readback_bytes):
            return hang.build(cubin, function, arch=arch, grid=grid, block=block, workdir=workdir,
                              points=points, warps=warps, register_mode=register_mode,
                              max_registers=max_registers, shmem=shmem,
                              readback_bytes=readback_bytes, deadline=deadline)
    # D7 pristine pairs: armed only for the exact cubin bytes the caller vouched for. D18: a dual
    # stage 2 times an unvouched cubin in its stage-1 context; when the original was vouched it
    # may waive a pair, judged against the original through the composed origins.
    waive_pristine = pristine_mod.armed_for(cubin)
    dual_stage = dual_judge = None
    staged = dual if dual is not None else timed_copy   # D18's or D20's stage 2
    if staged is not None:
        dual_stage = dual_mod.current_judge()
        if dual_stage is None:
            raise KtimeError("ktime_identity_gate",
                             f"a {'dual copy' if dual is not None else 'block range'}'s stage 2 "
                             f"was asked for without its stage-1 context (dual.judging): ktime "
                             f"cannot tell the copy's rows from the original's, so it refuses "
                             f"(a fault in ktime)")
        if staged.get("orig_vouched") and dual_stage.vouched:
            dual_judge = dual_stage
    apply_waive = bool(waive_pristine or dual_judge is not None)
    # the workers the shard builds run on load while the planner runs (quick, direct and lifetime
    # plan one measured shard; the duration shard builds beside them; the rows from the function's
    # text section, for the memory bound)
    one = quick or capture_mode in ("direct", *LIFETIME_RECORD_MODES)
    try:
        text = cubin_io.elf_section(cubin, f".text.{function}")
    except Exception:  # noqa: BLE001 - a broken ELF: the planner's decode names it; no workers
        pass
    else:
        workflow.prewarm_workers(arch, os.getcwd(), (1 if one else max_shards) + bool(duration),
                                 rows=text[1] // 16 if text else 0)
    # D18 THE COPY'S TWINS IN PLANNING: a vouched original's stage 2 plans no stamp in the
    # window of a copy twin of its compiler-own pairs.
    keep_out = None
    if dual_judge is not None:
        keep_out = dual_mod.twin_keep_out(dual_judge.facts, dual_judge.copy_pcs)
    from .. import memo as memo_mod
    with plan_mod.keeping_out(keep_out):
        prepared = memo_mod.attempt_plan(not_timed, lambda: planner.plan_instrumentation(
            cubin, function, arch=arch, grid=grid, block=block, workdir=workdir,
            settle_ns=settle_ns, wait_shape=wait_shape, loops=loops,
            max_shards=max_shards, max_registers=max_registers, register_mode=register_mode,
            points=points, quick=quick, warps=warps, exit_yield=exit_yield,
            ur_capture=ur_capture, homes=homes,
            shmem=shmem, ring_bytes=ring_bytes, cooperative=cooperative,
            num_sms=num_sms, readback_bytes=readback_bytes, latency=latency,
            timebase=timebase, store_cache=store_cache, store_width=store_width,
            capture_mode=capture_mode, log_overflow=log_overflow,
            not_timed=not_timed, duration=duration, dual=dual, log_k=log_k, spill=spill,
            timed_copy=timed_copy, stamp_dropped=stamp_dropped,
            # the value this build runs under, which the planner validates (a check that would
            # refuse before any shard is built asks schedule.refuses_before_build of it)
            schedule=schedule_mod.current(),
            ring_drain=ring_drain, ring_drain_pool_slots=ring_drain_pool_slots,
            ring_storage=ring_storage, ring_scope=ring_scope),
            cubin=cubin, stamp_dropped=stamp_dropped)
    capture_mode = prepared.request["capture_mode"]
    # the lifetime record's build (D2.4), which a counters capture rides (D22)
    life = capture_mode in LIFETIME_RECORD_MODES
    if life:
        settle_ns, timebase, store_width, store_cache = 0, "on", "128", "normal"
        exit_yield = prepared.request["exit_yield"]
    budget_clock.left()  # an incomplete preview never authorizes a late build
    preflight_mod.run_after_plan(prepared)
    facts, budget = prepared.facts, prepared.budget
    warnings = list(prepared.warnings)
    warp_slots = prepared.warp_slots
    table_words = prepared.table_words
    sel = prepared.selection_policy
    lv, kit, free_at_exits = budget["lv"], budget["kit"], budget["free"]
    final = budget.get("final_stores") or FinalStores()
    ring_kit = budget["ring_kit"]
    regcount_declared = lv.budget_units.r_declared
    final_shards = prepared.shards
    exit_rows = list(facts.exit_rows)
    branch_targets = facts.branch_target_rows()
    host = _host_exit(facts, exit_rows, function)
    uniform = budget["uniform"]
    counted = not all(uniform.values())
    # A guarded or counting host must not fall through into the stores (D5).
    anchor = _exit_block_anchor(facts, host, force=counted)
    terminal = anchor != host
    block_at = anchor + 1 if terminal else host
    # Each shard visits the same EXIT sites and copies before edges that skip a site (C8).
    copies = budget.get("exit_copies") or {}
    sites = {x: exit_sites(facts, copies, x) for x in exit_rows}
    waits = {x: site_wait_rows(sites[x], x, branch_targets) for x in exit_rows}
    desc_bank = kernel_desc_bank(facts, arch)
    # Workflow commands use installed packages; a release need not live in a checkout.
    root = os.getcwd()

    # D21: a drained ring's fixed and pool buffers are two more pointers, appended in front of
    # the record's, so the record stays the launch's last parameter, where the run path reads it.
    drain_params, record_base = None, cubin
    if any(sh.smem_ring is not None and sh.smem_ring.drain is not None for sh in final_shards):
        record_base, fixed_off = cubin_io.param_append(cubin, function,
                                                       os.path.join(workdir, "drain_fixed"))
        record_base, pool_off = cubin_io.param_append(record_base, function,
                                                      os.path.join(workdir, "drain_pool"))
        drain_params = (fixed_off, pool_off)
    appended, param_off = cubin_io.param_append(record_base, function, workdir)
    if regcount_declared != facts.regcount:
        appended = cubin_io.set_regcount(appended, function, regcount_declared, workdir)
    # D19 THE FRAME: the spill slots' bytes, on the cubin every shard is built from (before the
    # dump, as the declared count).
    spill_frame = _spill_frame(final_shards)
    if spill_frame is not None and spill_frame[1]:
        appended = cubin_io.grow_frame(appended, function, spill_frame[1], workdir)

    shards: List[ShardArtifact] = []
    appended_path = write_file(workdir, "appended.cubin", appended)
    n_rows = len(facts.texts)
    pcs = [facts.origin(i) for i in range(n_rows)]
    max_words = 0
    pending: List[dict] = []
    duration_shard: Optional[ShardArtifact] = None
    clock_off: List[tuple] = []   # (shard, loop_clock_off sentence), folded across the shards
    stages.progress("instrumenting", "emitting the recipes of " + shard_count_words(final_shards))
    _freeze_shapes(final_shards)
    for shard in final_shards:
        budget_clock.left()
        k, is_dur = shard.shard, shard.duration
        rp = shard.allocation
        shard_units, planned = shard.reserved, shard.planned
        exit_slot0, exit_pts = shard.exit_slot0, shard.exits
        rings = shard.rings
        loop_plans = shard.loops
        sr = shard.smem_ring
        if sr is not None and sr.drain is not None:
            sr = _drain_for_build(sr, warp_slots, drain_params, sel.warps,
                                  pool_slots=ring_drain_pool_slots, launches=final_shards,
                                  table_words=table_words, readback_bytes=readback_bytes)
        words_per_warp = shard.words_per_warp
        max_words = max(max_words, words_per_warp)
        sdir = os.path.join(workdir, f"shard{k}")
        os.makedirs(sdir, exist_ok=True)
        kplan = KtimePlan(arch=arch, kernel=function, function=function, points=planned,
                          shards=sum(not s.duration for s in final_shards), warp_slots=warp_slots,
                          words_per_warp=words_per_warp, param_slot=param_off, warps=sel.warps,
                          table_words=table_words)
        em = emit_mod.Emitter(facts.texts, pcs, facts.his, function, branch_targets=branch_targets,
                              arch=arch, shape_by_cost=(wait_shape == "auto"),
                              reuse_ports=named_ports(facts), reuse_succ=reuse_successors(facts),
                              brx_targets=getattr(facts, "brx_targets", None),
                              call_restores=facts.call_restores,
                              # D20: ours only in the copy, the entry setup in front of its
                              # entry NOP
                              timed_rows=(None if timed_copy is None
                                          else tuple(timed_copy["timed_rows"])))
        em.emit_s7_nops(s7_nops or ())
        dplan = getattr(rp, "direct", None)
        if dplan is not None:
            from .. import direct as direct_mod
            em.direct = (direct_mod.DirectContext(
                arch=arch, grid=tuple(grid), block=tuple(block),
                param_slot=param_off, words_per_warp=words_per_warp,
                table_words=table_words,
                mem_desc=(desc_bank if arch in direct_mod.DESC_ARCHES
                          else None),
                dual_clock=getattr(kit, "ur_clk_entry", None)), dplan)
            em.emit_direct_entry()
            if not is_dur:
                warnings.append(f"shard {k}: " + direct_note(dplan))
        if sr is not None:
            entry = epi_mod.smem_ring_entry_rows(
                sr, arch, grid=tuple(grid), block=tuple(block),
                param_slot=param_off, warps=sel.warps, warp_slots=warp_slots)
            if sr.drain is not None:
                # D21: after the ring's own entry, so URw is the warp index in the CTA.
                from .. import ringdrain_rows
                entry += ringdrain_rows.entry_rows(
                    sr, sr.drain, warps_per_cta=-(-math.prod(sr.block_dims) // 32), grid=grid)
            em.emit_smem_ring_entry(entry)
        if rings:
            em.emit_ring_entry(epi_mod.ring_entry_rows(ring_kit, kplan, grid, block, rings))
        em.emit_ring_entry(epi_mod.entry_mask_rows(kit))
        cp = shard.counters
        if cp is not None:
            # D22: the warp's counters area, set up and zeroed before the entry stamp
            em.emit_ring_entry(counters_mod.entry_rows(cp, arch))
        # D8 THE LOOP CLOCK: zeroed in the entry block; each loop's start rows go in before every
        # capture (in front of a capture at the header row), its counter after them (behind a
        # capture at a latch row).
        loop_plans = _loop_clock_scratch(lv, shard, loop_plans, exit_units=(
            budget.get("exit_units") or ()))
        for lp in list(loop_plans):
            why = (direct_mod.place_loop_stores(lv, dplan, lp, kernel_scoreboards(facts), facts.ctrl,
                                                grid=grid, block=block) if lp.ends else None)
            why = why or em.emit_loop_start(lp)
            if why is not None:
                clock_off.append((k, loop_clock_warning(lp.header, why)))
                loop_plans.remove(lp)
        em.emit_loop_zero(loop_plans)
        # Order (emit_order): D8 points by row, then pairs, then singles. Zero inits and ring
        # heads go in before the captures: before-inserts at one row stack in emission order, so
        # a later zero lands behind a capture and wipes the stamp (dsv4_mhc's entry stamp read 0
        # and the merge dropped every word). emit_sentinels refuses the wrong order.
        em.emit_sentinels(rp.inits, planned)
        if sr is not None:
            # the kernel's R writes let a batch-local drain wait where it is needed
            em.emit_smem_ring_heads(sr, planned, r_writes=_r_writes(lv))
        et_unit = (kit.gt_entry if (not life and shard.entry_timer_slot is not None)
                   else None)
        # A UR unit reads through an R dead at the entry stamp (the fixed-latency CS2R).
        et_scratch, et_why = None, None
        if (et_unit is not None and et_unit.startswith("UR") and not em.can_hold_r2ur()):
            et_why = (f"on {arch} the R2UR into {et_unit} needs a scoreboard index for its hold "
                      f"and the kernel uses all six")
            warnings.append(f"shard {k}: no entry timer: {et_why}")
            et_unit = None
        if et_unit is not None and et_unit.startswith("UR"):
            et_scratch = _entry_timer_scratch(lv, shard, n_rows, exit_units=(
                budget.get("exit_units") or ()), entry_row=em.entry_row, texts=facts.texts)
            if et_scratch is None:
                et_why = ("no R is free at the entry stamp for the entry timer's read (dead there, "
                          "under any setmaxnreg ceiling, clear of the kernel's own timer reads)")
                # This shard's decision: the duration control may still carry the timer.
                warnings.append(f"shard {k}: no entry timer: {et_why}; if the duration control "
                                f"carries it, overhead.measured counts its few entry cycles "
                                f"(~3-8) on the control only")
                et_unit = None
        # The lifetime entry timer is the fixed-latency read (D5's: a UR unit through a dead R),
        # or the capture refuses once the entry stamp is placed, before the scheduler runs
        # (placed first, so capture_after knows).
        lt_timer = None
        if life:
            from .. import lifetime
            entry_pt = lifetime.entry_point(planned, kit)
            ur_unit = kit.gt_entry.startswith("UR")
            lt_scratch = (_entry_timer_scratch(
                              lv, shard, n_rows, texts=facts.texts,
                              exit_units=(*(budget.get("exit_units") or ()),
                                          *lifetime.quad_timer_regs(free_at_exits[0])))
                          if ur_unit and em.can_hold_r2ur() else None)
            # (stamp register, scratch or None), for its gate (_lifetime_rows)
            lt_timer = (entry_pt.home.regs[0], lt_scratch if ur_unit else None)
        for q in (_direct_emit_order(planned) if dplan is not None else emit_order(planned)):
            em.emit_point(q)
            if lt_timer is not None and q.point.kind == "entry":
                lifetime.refuse_without_fixed_entry_timer(em, planned, kit, lt_timer[1], arch)
            if et_unit is not None and q.point.kind == "entry":
                if em.capture_after(q):
                    # Row 0 is a branch target: the stamp went in behind the row, and a second
                    # after-insert would land in front of it, breaking clock-first order.
                    et_why = ("row 0 is a branch target, so the entry stamp goes in behind it and "
                              "the timer cannot follow it in the clock-first order")
                    warnings.append(f"shard {k}: no entry timer: {et_why}")
                    et_unit = et_scratch = None
                else:
                    em.emit_entry_timer(q, et_unit, scratch=et_scratch)
        if lt_timer is not None:
            lifetime.emit_entry_timer(em, planned, kit, scratch=lt_timer[1])
        if cp is not None:
            counters_mod.emit_sites(em, cp, arch)  # D22: each counted point's pre and posts
        if sr is not None:
            em.emit_smem_ring_batches(sr, planned)
        for lp in loop_plans:
            em.emit_loop_latches(lp)
        # After emission: a demoted pair keeps its pre home's word, which the merge must read.
        slot_of_pid = rp.slot_map()
        for q in exit_pts.values():
            slot_of_pid[q.point.pid] = q.home.slots[0]
        em.emit_r2ur_moves(planned)
        em.emit_jump_table_drains()
        if dplan is not None:
            # D17 THE PATH GATE: every direct store's address and data must be ours on every path.
            bad = em.direct_path_gate(_r_writes(lv), edges=_direct_edges(facts))
            if bad:
                raise KtimeError("ktime_sched_verify",
                                 f"shard {k}: capture_mode 'direct': {len(bad)} store(s) would "
                                 f"read an address or a stamp a kernel row may have written on "
                                 f"some path (THE PATH GATE), first at {pcs[bad[0][0]]} "
                                 f"({bad[0][1]}): {bad[0][2]!r} ({bad[0][3]}). This is a planner "
                                 f"bug; the build is refused rather than run with a wild store",
                                 {"stores": [{"pc": pcs[r], "pos": pos, "text": t, "why": w} for r,
                                             pos, t, w in bad[:16]]})
        homes = set()
        for q in planned:
            for h in point_homes(q, shared=True):
                if h.storage != STORAGE_RING:
                    homes.update(h.regs)
        if homes & set(shard_units):
            raise KtimeError("ktime_no_budget",
                             f"planner used the reserved epilogue registers "
                             f"{sorted(homes & set(shard_units))} — bound_units was not honoured "
                             f"(planner bug)")
        body_pts = [q for q in planned if q.point.kind != "exit"]
        # Banks come from what is dead at the exits; R homes are stored in place first, so their
        # registers are free for the gathers.
        reserved, r_homes = _shard_kit_inputs(shard)
        skit = _shard_kit(kit, free_at_exits, reserved, warnings, k, arch=arch,
                          desc_bank=desc_bank, fresh=lv.budget_units.r_fresh,
                          counted=sel.warps.counted,
                          ring_copy=(sr is not None and sr.exit_spares),
                          home_regs=r_homes, n_exits=len(exit_rows), held_user=final.held_r,
                          timer=(timebase == "on"))
        # THE KERNEL'S LAST STORES: a read barrier only on stores whose sources a bank took.
        for row, idx in sorted(final.rows.items()):
            if final.srcs.get(row, frozenset()) & skit.r_held_user:
                em.set_read_barrier(row, idx)
        if sr is not None:
            # the drains' waits move once the kernel's control words are final
            em.emit_smem_ring_local_drains(sr)
        if skit.r_exit_clock is None and skit.r_tmp in skit.r_held_user:
            # the pinned exit stamp writes a scratch those stores still read
            skit = dataclasses.replace(skit, exit_clock_wait=sum({
                1 << idx for row, idx in final.rows.items() if skit.r_tmp in final.srcs[row]}))
        # Slot 0 rides every store immediate unless the atomic needs the unbiased base.
        skit = dataclasses.replace(skit, store_cache=store_cache,
                                   address_bias=(epi_mod.FILE_HEADER
                                       if not sel.warps.counted else 0))
        if store_width == "128":
            skit = dataclasses.replace(skit, desc_bank=None)
        elif store_width == "256":
            skit = dataclasses.replace(skit, join_banks=2)
        block_kw = dict(
            exit_word0=META_WORDS + exit_slot0, n_exits=len(exit_rows),
            settle_ns=settle_ns, exit_yield=exit_yield,
            extra_words=([(r.count, f"UR{r.ur_iter}") for r in rings]
                         + [w for lp in loop_plans for w in lp.word_regs()]
                         + (sr.head_words(param_off) if sr is not None else [])
                         + ([(shard.entry_timer_slot, et_unit)]
                            if et_unit is not None else [])
                         # PHASE 2: LOG_COUNT, the firing counter's final value
                         + ([(dplan.log["count_word"],
                              f"UR{dplan.log['counter']}")]
                            if dplan is not None and dplan.log else [])),
            # Ring entries are written during the run and the exit time by the block's first
            # store: not the gather's to store.
            skip_words=[META_WORDS + w for r in rings
                        for w in range(r.start, r.start + r.words)]
                       + [META_WORDS + w for w in shard.block_slots]
                       # D17 THE LOOP STORE: a direct capture's loops stored theirs already
                       + [META_WORDS + w for lp in shard.loops if lp.ends
                          for w in lp.words()]
                       + [META_WORDS + w for w in (shard.timer_slots or ())]
                       + ([META_WORDS + shard.rank_slot,
                           META_WORDS + shard.rank_slot + 1]
                          if shard.rank_slot is not None else [])
                       + ([META_WORDS + w for w in sr.raw_word_offsets()
                           if w not in {hw for hw, _unit in sr.head_words()}]
                          if sr is not None else [])
                       + ([META_WORDS + w for w in range(
                           dplan.log["count_word"] + 1,
                           dplan.log["base_word"] + 2 * dplan.log["K"])]
                          if dplan is not None and dplan.log else []),
            smem_ring=sr,
            copy_warnings=warnings,
            rank_word=(META_WORDS + shard.rank_slot
                       if shard.rank_slot is not None else None),
            early_words=([META_WORDS + shard.entry_timer_slot]
                         if et_unit is not None else []),
            block_start_word=META_WORDS + shard.block_slots[0],
            block_end_word=META_WORDS + shard.block_slots[1],
            timer_start_word=(META_WORDS + shard.timer_slots[0]
                              if shard.timer_slots else None),
            timer_end_word=(META_WORDS + shard.timer_slots[1]
                            if shard.timer_slots else None),
            entry_timer_reg=(et_scratch if (et_unit and et_unit.startswith("UR")) else et_unit))
        joins = dict(skit.p_join)
        if life:
            from .. import lifetime
            # Where a warp leaves for the block: each site's row, and a fall-through host itself
            # (no site of its own goes in, so a BSYNC in front of it has waited already).
            leaves = {r for x in exit_rows
                      for r in ((x,) if x == host and not terminal else (x, *sites[x]))}
            held = lifetime.held_at_exits(lv, facts, leaves)
            skit, block_rows = lifetime.exit_block(
                kit, free_at_exits, body_pts[0], kplan, grid, block,
                held=held, armed=lifetime.armed_scoreboards(facts.ctrl),
                timer_off=int(lt_timer[1][1:]) if lt_timer[1] else None)
            taken = lifetime.held_taken(block_rows, held)
            if taken:
                warnings.append(f"shard {k}: lifetime: the exit block writes {', '.join(taken)}, "
                                f"which a kernel memory operation may still read or write at an "
                                f"EXIT, so the exit clock read first waits on every scoreboard: "
                                f"the recorded end includes those operations' completion")
            if cp is not None:
                # D22: the warp's counters behind its lifetime record
                block_rows = block_rows + counters_mod.exit_copy_rows(cp, skit)
        else:
            block_rows = epi_mod.build_exit_block(skit, kplan, body_pts, grid, block, **block_kw)
        if not life and skit.desc_bank is not None and skit.mem_desc is None and store_width == "auto":
            has_fast4 = any(r.get("label") == epi_mod.SLOT_SLOW_LABEL for r in block_rows)
            n_256 = sum(".256 " in r["sass"] for r in block_rows)
            min_256 = 1 if has_fast4 else 2
            if 0 < n_256 < min_256:
                # A single 1-lane wider store saves one instruction but needs a descriptor load
                # (and added operand-read latency on B300), so require two joins on the 1-lane
                # path; one multi-lane .256 already replaces up to 16 1-lane .128 stores.
                skit = dataclasses.replace(skit, desc_bank=None)
                block_rows = epi_mod.build_exit_block(skit, kplan, body_pts, grid, block, **block_kw)
        if dual is not None and capture_mode == "direct":
            # D18 THE DUAL COPY: warps outside the ranges take the block's lifetime tail.
            if et_unit is None:
                # The tail stores the entry timer as word 1; dual.py's prologue does not read it.
                raise KtimeError(
                    "ktime_no_budget",
                    f"the dual copy's lifetime tail stores each warp's entry global timer, "
                    f"which this shard does not read "
                    f"({et_why or kit.gt_entry_why or 'its plan has no entry timer slot'}), "
                    f"so the tail would store a register no row wrote. "
                    f"Fix: dual_copy: \"off\" (the single copy)",
                    detail={"reason": "dual_tail_no_entry_timer"})
            block_rows = _dual_exit_rows(
                block_rows, skit, kplan, free_at_exits, dual, grid, block,
                facts.arch, held_r=_dual_tail_held(final, skit.r_held_user),
                risky_r=_r_units(lv, _inflight_reads(lv, facts)), timer_scratch=et_scratch)
        for x in exit_rows:
            if x in branch_targets and x not in copies and k == 0:
                warnings.append(f"EXIT at {pcs[x]} is a branch target: warps that branch straight "
                                f"to it skip the epilogue and read as unfired (exit_id 0) — "
                                f"partial coverage")
        site_rows = 0
        if not terminal and not life:
            # The fall-through site goes in first, so the block lands behind its UMOV.
            rows = epi_mod.exit_site_rows(skit, exit_rows.index(host) + 1, None, fallthrough=True)
            site_rows += len(rows)
            em.emit_exit_fallthrough(host, rows, exit_pp=exit_pts.get(host),
                                     partial=host in branch_targets)
        em.emit_exit_block(block_at, block_rows, terminal_exit=terminal,
                           drained=sr is not None and sr.drain is not None)
        # D5 THE ZERO LADDER: behind the block's EXIT, before any site that may branch to it.
        ladder_rows, ladder_entry = [], {}
        if not terminal and not life and rp.ladder:
            ladder_rows, ladder_entry = epi_mod.zero_ladder_rows(
                rp.ladder, exit_rows, exit_yield=exit_yield)
            if ladder_rows:
                em.emit_zero_ladder(host, ladder_rows)
        # Nothing may land between a placed branch and the block: sites above it go highest row
        # first, sites below it lowest row first.
        order = sorted([(e, x, r) for e, x in enumerate(exit_rows) if terminal or x != host
                        for r in sites[x]],
                       key=lambda t: (t[2] > block_at, abs(t[2] - block_at)))
        for e, x, r in order:
            # A copy in front of an edge's source row counts the lanes that take the edge and
            # leave (cfgfacts.edge_condition joined with the EXIT's guard, C8); the other lanes
            # reach another site's count.
            rows = epi_mod.exit_site_rows(skit, e + 1, sites[x][r], uniform=not counted,
                                          target=ladder_entry.get(x, epi_mod.EXIT_BLOCK_LABEL),
                                          arch=facts.arch, join=joins.get(r))
            if life:
                # No exit-id word in this ABI; keep the vote and branch floors.
                rows = lifetime.exit_site(rows, skit)
            own = r == next(iter(sites[x]))
            site_rows += em.emit_exit_site(x, block_at, rows, exit_pp=exit_pts.get(x) if own else None,
                                           partial=x in branch_targets and x not in copies, before=r,
                                           guards=sites[x][r], waits_from=waits[x][r])
            if own and em.layout_index(x) - em.layout_index(r) != x - r:
                # a site moved in front of a BSYNC is right only while no row of ours
                # sits between that BSYNC and its EXIT (a NOP pad, a stamp before the EXIT).
                raise KtimeError(
                    "ktime_exit_block",
                    f"a row ktime adds would sit between the BSYNC at {pcs[r]} and the EXIT at "
                    f"{pcs[x]} right behind it, whose counting site ktime moved in front of that "
                    f"BSYNC: lanes the BSYNC releases may go on at either row, so they "
                    f"could skip the added row. {_fix_words('report the kernel')}")
        dump_dir = os.path.join(sdir, "dump")
        out_path = os.path.join(sdir, "applied.cubin")
        redump_dir = os.path.join(sdir, "redump")
        recipe = em.recipe()
        for op in recipe["operations"]:
            op.pop("kernel", None)
            # cuda-edit dumps a raw cubin's single slot as cubin0.
            op["target"] = f"cubin0:{function}"
        recipe_path = os.path.join(sdir, "recipe.json")
        with open(recipe_path, "w") as f:
            json.dump(recipe, f, indent=1)
        # The kernelbox pipeline is deferred: shards are planned in order, then built in parallel,
        # and the identity gate runs over them in order.
        pending.append({
            "shard": k, "duration": is_dur,
            "sdir": sdir, "dump_dir": dump_dir,
            "out_path": out_path, "redump_dir": redump_dir,
            "em": em, "planned": planned, "slot_of_pid": slot_of_pid,
            "words_per_warp": words_per_warp, "rings": rings, "skit": skit,
            "gt_slot": shard.gt_slot,
            "block_slots": None if life else tuple(shard.block_slots),
            "timer_slots": (tuple(shard.timer_slots)
                            if shard.timer_slots else None),
            "entry_timer_slot": (shard.entry_timer_slot
                                 if et_unit is not None else None),
            "entry_timer": et_unit,
            "entry_timer_scratch": et_scratch,
            "lifetime_timer": lt_timer,
            "entry_timer_why": et_why,
            "entry_stamp": (next(q.home.regs[0]
                                 for q in planned if q.point.kind == "entry")
                            if et_unit is not None else None),
            "rank_slot": shard.rank_slot,
            "loops": loop_plans,
            "smem_ring": sr,
            "counters": cp,
            "block_rows": block_rows,
            "exit_has_fast4": any(r.get("label") == epi_mod.SLOT_SLOW_LABEL for r in block_rows),
            # D5: "uniform" or "counted" (every EXIT when one is not warp-uniform)
            "exit_modes": {pcs[x]: ("counted" if counted else "uniform")
                           for x in exit_rows},
            "exit_rows_added": {"block": len(block_rows) + int(terminal),
                                "entry": len(epi_mod.entry_mask_rows(skit)),
                                "sites": site_rows,
                                "ladder": len(ladder_rows)},
            "apply_out": "",
            "waive_pristine": waive_pristine,
            # D18: stage 2's judge of waived pairs, and the stage-1 context
            "dual_judge": dual_judge,
            "dual_stage": dual_stage,
            # D20: the shard's original body is checked on its shipped words (gates)
            "timed_copy": timed_copy,
            # The apply's own flag, read by every later judge of its waivers.
            "stores_private": bool(apply_waive
                                   and pristine_mod.STORES_PRIVATE),
            "steps": [
                (f"shard {k} dump", ["dump", appended_path, dump_dir]),
                (f"shard {k} edit",
                 ["edit", dump_dir, recipe_path, "--json", "--no-report"]),
                (f"shard {k} apply-project",
                 ["apply-project", dump_dir, out_path, redump_dir,
                  *sched_apply_args(
                      waive_pristine=apply_waive,
                      stores_private=bool(apply_waive
                                          and pristine_mod.STORES_PRIVATE))]),
            ],
        })

    # Every shard is emitted: a shard's chains, shapes and notes speak for a point only where
    # that shard measures it.
    _settle_shard_facts(prepared.points, final_shards, emitted=True)
    stages.progress("instrumenting", "building " + shard_count_words(
        final_shards) + ": dump, edit, schedule, apply")
    try:
        n_rows = len(facts.texts)
        mem_note = membound_mod.announce(n_rows, build_jobs(len(pending)),
                                         build_jobs(len(pending), n_rows))
        at = len(warnings)
        if mem_note:
            warnings.append(mem_note)
        sized = workflow.build_pending(pending, root, rows=n_rows)
        if sized is not None:            # a measured first shard sized the builds, not the model
            warnings[at:at + bool(mem_note)] = [sized] if sized else []
        stages.progress("instrumenting", f"reading back {len(pending)} shard(s)")
        read_back_pending(pending, function, arch)
        stages.progress("instrumenting", "identity gate")
        proofs: dict = {}  # the transfer proofs of this build's identity gates

        for job in pending:
            budget_clock.left()
            k = job["shard"]
            is_dur = job["duration"]
            if job.get("failed"):
                warnings.append(f"the duration shard did not build, so overhead is modelled, not "
                                f"measured: {job['failed']}")
                continue
            dump_dir = job["dump_dir"]
            out_path = job["out_path"]
            redump_dir = job["redump_dir"]
            apply_out = job["apply_out"]
            em = job["em"]
            planned = job["planned"]
            slot_of_pid = job["slot_of_pid"]
            words_per_warp = job["words_per_warp"]
            rings = job["rings"]
            loop_plans = job["loops"]
            skit = job["skit"]
            pf = job["facts"]
            if isinstance(pf, BaseException):
                raise pf
            # D7: every shard declares the budget's count; anything else is a build defect.
            if pf.regcount != regcount_declared:
                raise KtimeError("ktime_identity_gate",
                                 f"shard {k}: the applied cubin declares {pf.regcount} registers, "
                                 f"the build declared {regcount_declared} (kernel's own "
                                 f"{facts.regcount}); the metadata did not survive the "
                                 f"dump/edit/apply pipeline")
            if spill_frame is not None and spill_frame[1]:
                # D19: the shipped bytes declare the frame and stack the slots were planned in.
                cubin_io.check_spill_stack(out_path, cubin, function, spill_frame[1],
                                           f"shard {k}: ")
            def _lifetime_rows():
                if life:
                    ctrls = [emit_mod.decode_his(h) for h in pf.his]
                    lifetime.verify_end_pair(pf.texts, ctrls, job["block_rows"], arch)
                    stamp, scratch = job["lifetime_timer"]
                    lifetime.verify_entry_timer(pf.texts, ctrls, kit.gt_entry, stamp, scratch)
            _lifetime_rows()

            ledger: dict = {}

            def _gate_identity():
                return gates.identity_gate(job, facts, pf, em, pcs, n_rows, function,
                                     dump_dir, out_path, warnings, k, ledger_out=ledger)

            # D5 THE ENTRY TIMER: a failed check costs only the body rate (the word is dropped
            # and the rate falls back to the nominal, by name).
            def _entry_timer(why, again=False):
                if job.get("entry_timer") is None or (again and job.get("entry_timer_slot") is None):
                    return why
                try:
                    verify_mod.verify_entry_timer_fixed(
                        pf.texts, [emit_mod.decode_his(h) for h in pf.his],
                        job["entry_timer"], job["entry_stamp"],
                        scratch=job.get("entry_timer_scratch"),
                        # Fast+slow 4-lane exit paths each gather the timer; D18 dual tail too.
                        readers=(1 + int(bool(job.get("exit_has_fast4")))
                                 + int(dual is not None and capture_mode == "direct")))
                except KtimeError as e:
                    why = f"the entry timer failed its gate: {e}"
                    if dual is not None and capture_mode == "direct":
                        # D18: the dual tail ships the read as its word 1.
                        raise KtimeError(
                            "ktime_no_budget",
                            f"the dual copy's lifetime tail stores each warp's entry global "
                            f"timer, and {why}, so the tail would store a value no gate "
                            f"vouched for. Fix: dual_copy: \"off\" (the single copy)",
                            detail={"reason": "dual_tail_no_entry_timer"}) from e
                    warnings.append(f"shard {k}: {why}; its word is not read")
                    job["entry_timer_slot"] = None
                return why
            def _lose_duration_shard(e):
                # A measured shard's refusal is the build's; the duration variant's costs only
                # the overhead number (its entry timer's gate too).
                if isinstance(e, subprocess.TimeoutExpired):
                    budget_clock.transient(e)   # a gate cut off says nothing about the kernel
                warnings.append(f"the duration shard failed its identity gate, so overhead is "
                                f"modelled, not measured: {e}")

            try:
                et_why = _entry_timer(job.get("entry_timer_why"))
                with pristine_mod.proofs_scope(proofs):
                    identity = _gate_identity()
            except budget_clock.BudgetExpired:
                raise
            except (KtimeError, subprocess.TimeoutExpired, budget_clock.ToolFailure) as e:
                if not is_dur:
                    if _raise_on_ktimes_row(e):
                        e.ktime_job = job   # D7.5: the shard's emitter and points, for the rounds
                    raise
                _lose_duration_shard(e)
                continue
            if identity.get("moved_waits"):
                # D7 (f): the restore moved a kernel row's wait onto ktime's rows, so the checks of
                # ktime's own rows above see the words that ship, not the fill's.
                _lifetime_rows()
                try:
                    et_why = _entry_timer(et_why, again=True)
                except KtimeError as e:
                    if not is_dur:
                        raise
                    _lose_duration_shard(e)
                    continue
            identity["regcount"] = {"base": facts.regcount, "declared": regcount_declared}
            with open(out_path, "rb") as f:
                cubin_out = f.read()
            entry = [q for q in planned if q.point.kind == "entry"]
            # the pairs this shard ships unproven (a forced build's only), and the tier that
            # shipped when the schedule handed apply-project kernel rows or forced a pair (a build
            # that changes nothing of the kernel keeps today's record)
            forced_here = workflow.forced_pairs(apply_out)
            tier_here = (workflow.shipped_tier(apply_out)
                         if forced_here or schedule_mod.freed_pcs() else None)
            art = ShardArtifact(
                shard=k, cubin=cubin_out, cubin_path=out_path,
                slot_of_pid=slot_of_pid,
                entry_slot=(slot_of_pid.get(entry[0].point.pid)
                            if entry else None),
                planned=planned, identity=identity,
                sched={"apply_tail": apply_out[-2000:],
                       "stale_pruned": stale_pruned_count(apply_out),
                       **({"forced_pairs": forced_here} if forced_here else {}),
                       **({"tier": tier_here} if tier_here else {}),
                       "words_per_warp": words_per_warp,
                       "store_path": f"stg.{skit.store_bits}",
                       "store_widths": sorted({int(m.group(1) or 32)
                           for row in job["block_rows"]
                           if (m := re.search(r"STG\.E(?:\.EF)?(?:\.(?:ENL2|ELL2|EFL2))?(?:\.(256|128|64))? ", row["sass"]))}),
                       "r_banks": [list(b) for b in skit.r_banks],
                       # D5: in-place windows (bits, count) and gather MOVs
                       "inplace": ([[128, sum("STG" in r["sass"] for r in job["block_rows"])]]
                                   if life else _inplace_tiers(planned, skit)),
                       "block_movs": _block_movs(job["block_rows"]),
                       "exit_rows_added": job["exit_rows_added"],
                       "exit_modes": job["exit_modes"],
                       "exit_yield": exit_yield, "store_cache": store_cache, "store_width": store_width,
                       "timebase": timebase,
                       "entry_timer": (job.get("entry_timer")
                                       if job.get("entry_timer_slot") is not None
                                       else None),
                       "entry_timer_why": (
                           None if job.get("entry_timer_slot") is not None
                           else et_why or kit.gt_entry_why
                           or ("the entry stamp is not planned in this "
                               "shard" if kit.gt_entry is not None
                               and not life else None)),
                       "capture_mode": capture_mode,
                       "regcount": regcount_declared,
                       "couriers": sum(1 for q in planned
                                       for h in point_homes(q)
                                       if h.courier),
                       "direct_ur": sum(1 for q in planned
                                        for h in point_homes(q)
                                        if h.direct),
                       "producer_stamps": sum(
                           1 for q in planned if q.home_prod is not None
                           and not q.prod_shared),
                       "producer_stamps_shared": sum(
                           1 for q in planned if q.prod_shared)},
                notes=list(em.notes),
                rings=[{"pid": q.point.pid, "start": q.ring.start,
                        "words": q.ring.words, "count": q.ring.count,
                        "layout": q.ring.layout, "entries": q.ring.entries}
                       for q in planned if q.ring is not None],
                gt_slot=job["gt_slot"],
                block_slots=job["block_slots"],
                timer_slots=job["timer_slots"],
                entry_timer_slot=job.get("entry_timer_slot"),
                record_layout=(RECORD_LAYOUT_COUNTERS if job.get("counters") is not None
                               else RECORD_LAYOUT_LIFETIME if life
                               else RECORD_LAYOUT_DETAILED_V2
                               if job.get("entry_timer_slot") is not None
                               else RECORD_LAYOUT_DETAILED_V1),
                rank_slot=job.get("rank_slot"),
                smem_ring=(job["smem_ring"].record()
                           if job.get("smem_ring") is not None else None),
                # D22: read after the emitter settled each point's own cycles (em.recipe)
                counters=(job["counters"].record()
                          if job.get("counters") is not None else None),
                loops=[{"header": lp.header, "header_pc": pcs[lp.header],
                        "latches": [pcs[r] for r in lp.latches],
                        "count": lp.count, "start": lp.start, "reset": True,
                        "registers": list(lp.names()), "points": list(lp.pids),
                        "every": list(lp.every), "cost": lp.cost,
                        "entry_cost": lp.entry_cost,
                        **({"last": lp.last} if lp.last is not None else {})}
                       for lp in loop_plans],
                duration=is_dur, row_ledger=ledger)
            if is_dur:
                duration_shard = art
            else:
                shards.append(art)
    except KtimeError as exc:
        # D7 NOT TIMED reads the plan the refused build ran.
        exc.ktime_plan = prepared
        raise
    sel_out = budget["selection"]
    summary = prepared.summary(status="built_verified")
    # Each waived compiler-own pair once: the restore and the recheck warn it in every shard.
    warnings[:] = pristine_mod.dedupe_waived(warnings)
    warnings.extend(fold_shard_sentences(clock_off))
    if s7_nops:
        summary["s7_nops"] = degrade_mod.nop_records(s7_nops, pcs, facts.texts)
        warnings.extend(degrade_mod.nop_line(rec) for rec in summary["s7_nops"])
    summary["warnings"] = list(warnings)
    dps = [getattr(sh.allocation, "direct", None) for sh in final_shards if not sh.duration]
    if any(d is not None for d in dps):
        summary["direct"] = next(d for d in dps if d is not None).summary()
        summary["direct"].update(direct_not_timed(
            (summary.get("capture") or {}).get("omissions") or (),
            [r for d in dps if d is not None for r in d.not_timed]))
        dlog = summary["direct"].get("log")
        if isinstance(dlog, dict) or summary["direct"].get("log_why"):
            # what the overflow warning sizes its remedy from. Also under log_why (loops
            # "immediate" that placed no log), the sizing alone, so the headline can still name
            # a range (the runner reads a log only where it has a K: runner.direct_log_of).
            msh = next(sh for sh in final_shards if not sh.duration
                       and getattr(sh.allocation, "direct", None) is not None)
            sizing = direct_log_sizing(
                readback_bytes, max_words, msh.allocation.direct.log, grid,
                block, sel.warps,
                exits=(0 if dual is not None else len(facts.exit_rows)),
                shard=msh, exit_rows=len(facts.exit_rows),
                record=msh.allocation.direct.record,
                dual_plan=dual is not None,
                copy_exits=_copy_exits(facts, dual), log_k=log_k)
            if isinstance(dlog, dict):
                dlog["sizing"] = sizing
            else:
                summary["direct"]["log"] = {"sizing": sizing}
    summary["work"].update(measurement_shards=len(shards),
        planned_duration_shards=summary["work"]["duration_shards"],
        duration_shards=int(duration_shard is not None),
        initial_batch_launches=initial_batch_launches(len(shards), int(duration_shard is not None)))
    summary["confidence"]["duration_control"] = ("built_verified"
        if duration_shard is not None else "unavailable"
        if summary["confidence"]["duration_control"] != "not_requested" else "not_requested")
    summary["capture"]["built_pids"] = sorted(_planned_ids(shards))
    budget_clock.left()
    return KtimeBuild(arch=arch, function=function, param_offset=param_off,
                      words_per_warp=max_words, warp_slots=warp_slots, grid=tuple(grid),
                      block=tuple(block), shards=shards, points=list(prepared.points), facts=facts,
                      warnings=warnings, duration_shard=duration_shard, selection=sel_out,
                      warps=sel.warps, table_words=table_words, plan_summary=summary, shmem=shmem,
                      readback_bytes=readback_bytes)
