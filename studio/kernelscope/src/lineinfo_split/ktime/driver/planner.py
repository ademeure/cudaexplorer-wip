"""plan_instrumentation: a cubin's function to a final plan of shards and homes, no binaries.

The plan is a pipeline of four phases (docs/KTIME_PLAN.md D7):

1. request.resolve_request: the knobs, checked and rewritten by the capture mode's rules.
2. `_decode` and `_analyse`: the function's points, liveness and exits (trial.TrialContext).
3. `_Search`: one register trial (trial.plan_trial) per declaration and home order, the
   winner finished into shards; the entry timer (D5) is planned, or dropped with a reason
   when it costs a point, a launch or captured warps.
4. `_assemble`: the request record, the left-out verdict and the InstrumentationPlan.

The plan is not scheduler or oracle verified: a build consumes it and runs every gate.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import pickle
import tempfile
import time
from typing import Dict, List, Optional

from ... import abi as _abi_mod
from ... import operation_budget as budget_clock, stages
from ...inline_sass import regflow_edge as _rfe
from .. import counters as counters_mod
from .. import emit as emit_mod
from .. import dual as dual_mod
from .. import epilogue as epi_mod
from .. import hang
from .. import lifetime
from .. import liveness as liveness_mod
from .. import maxnreg as _maxnreg
from .. import plan as plan_mod
from .. import preflight as preflight_mod
from .. import schedule as schedule_mod
from .. import pristine as pristine_mod
from .. import pristine_cache
from .. import regcount as regcount_mod
from .. import reghome as reghome_mod
from .. import regplan as regplan_mod
from ...regsite import spill as spill_mod
from ...regsite.sites import retaddr_proofs
from ..model import (LATENCY_DEFAULT, LOOP_IMMEDIATE, LOOP_LAST, LOOP_RING, META_WORDS,
                     RING_LOOP_MODES, RING_MIN_BYTES, RING_SCOPE_DEFAULT, RING_STORAGE_DEFAULT,
                     RING_STORAGE_GLOBAL, KtimeError, dedupe_warnings,
                     direct_ur_capture, global_ring_plans_on, ring_plans_on, schema_ports,
                     slot0_offset)
from . import forks, loopmodes, regsearch, ringdrain, shardplan, smemring, workflow
from .cfgfacts import (_host_exit, landing_from, named_ports, _refuse_counted_exit_targets,
                       reuse_successors, _uniform_exits, kernel_desc_bank)
from .cubin_io import write_file, cluster_dims, static_smem_bytes
from .exitkit import (FinalStores, _counted_kit_check, _ends_counted, _entry_timer_cost_check,
                      _entry_timer_retry, _final_store_barriers, _set_ladder_exits,
                      entry_timer_choice)
from .records import InstrumentationPlan
from .reglimits import (_block_ceiling, register_cap_note, _growth_launchable, _maxnreg_ceiling,
                        _planned_ids, refuse_unlaunchable, _register_candidates, launch_waves,
                        waves_note)
from .request import PlanRequest, resolve_request
from .sizelaw import (_copy_exits, _direct_size_of, _resolve_warp_mode, buffer_shapes,
                      direct_log_k_fit, direct_refit_advice, holds_every_warp, running_shards,
                      warp_slot_count)
from .shardplan import spill_facts_of
from .trial import TrialContext, plan_trial
from .validate import (direct_ur_for, validate_log_k, validate_log_overflow, validate_loops,
                       validate_readback_bytes, validate_ring_scope, validate_ring_storage)

# The search without the entry timer reuses the guard's finished trial; False replans it (the
# tests' control: both must give the same plan).
ET_TRIAL_REUSE = True


@budget_clock.bounded
@stages.span("plan")
@dual_mod.takes_dual_copy
def plan_instrumentation(cubin: bytes, function: str, *, arch: str, grid, block,
                         workdir: Optional[str] = None, settle_ns: int = 0,
                         wait_shape: str = "auto", loops: str = "last", max_shards: int = 8,
                         max_registers: Optional[int] = None,
                         register_mode: str = regcount_mod.REGISTER_MODE_DEFAULT, points=None,
                         quick: bool = False,
                         warps=None, exit_yield: str = epi_mod.EXIT_YIELD_DEFAULT,
                         homes: str = reghome_mod.HOMES_AUTO, deadline=None, shmem: int = 0,
                         ring_bytes: Optional[int] = None, ur_capture: str = "auto",
                         cooperative: bool = False, num_sms: Optional[int] = None,
                         readback_bytes: Optional[int] = None, latency: Optional[str] = None,
                         timebase: str = "on", store_cache: str = "normal",
                         store_width: str = "auto", capture_mode: str = "detailed", not_timed=None,
                         duration: bool = True, log_overflow: str = "ring",
                         dual: Optional[dict] = None, log_k: Optional[int] = None,
                         spill: Optional[bool] = None,
                         dual_copy: Optional[str] = None,
                         timed_copy: Optional[dict] = None,
                         schedule: Optional[str] = None,
                         stamp_dropped=None, ring_drain: Optional[bool] = None,
                         ring_drain_pool_slots: Optional[int] = None,
                         ring_storage: str = RING_STORAGE_DEFAULT,
                         ring_scope: str = RING_SCOPE_DEFAULT) -> InstrumentationPlan:
    """``not_timed`` (D7 NOT TIMED): ``{point row: record}`` an earlier build's refusal named,
    planned without. ``stamp_dropped``: ``{point row: record}`` of direct waits an earlier
    build's refusal named by their held producer stamp (D17), planned without that stamp and
    kept. ``duration`` False plans no duration shard (overhead modelled). ``log_k``
    (direct with loops immediate): the firing log's K, never refit; a record that
    cannot hold it refuses. ``spill``: D19 THE SPILL (regsite/spill.py). ``dual_copy``: D18's
    request field (dual.takes_dual_copy reads it). ``timed_copy``: D20 stage 2, the block
    range's copy (PlanRequest.timed_copy). ``schedule``: the request's own
    value (None: the default), refused here when it is not one of schedule.VALUES; the plan reads
    nothing else of it. A check that would refuse before any shard is built asks
    ``schedule.refuses_before_build(schedule)`` first, which only ``proven`` allows.
    ``ring_drain``: D21 THE RING DRAIN (driver/ringdrain.py). ``ring_drain_pool_slots``: a
    second run's pool (``PlanRequest.record``)."""
    schedule_mod.validate_schedule(schedule)
    ringdrain.validate(ring_drain)
    ringdrain.validate_pool_slots(ring_drain_pool_slots)
    validate_readback_bytes(readback_bytes)
    validate_loops(loops)  # D8: a removed mode refuses by name, hang mode too
    validate_ring_storage(ring_storage)
    validate_ring_scope(ring_scope)
    validate_log_overflow(log_overflow, capture_mode, loops)
    validate_log_k(log_k, capture_mode, loops)
    spill_mod.validate(spill, capture_mode)
    if capture_mode == "hang":
        return hang.preview(cubin, function, arch=arch, grid=grid, block=block, workdir=workdir,
                            points=points, warps=warps, register_mode=register_mode,
                            max_registers=max_registers, readback_bytes=readback_bytes)
    request = PlanRequest(
        settle_ns=settle_ns, wait_shape=wait_shape, loops=loops, max_shards=max_shards,
        max_registers=max_registers, register_mode=register_mode, points=points, quick=quick,
        warps=warps, exit_yield=exit_yield, homes=homes, shmem=shmem, ring_bytes=ring_bytes,
        ur_capture=ur_capture, cooperative=cooperative, num_sms=num_sms, latency=latency,
        timebase=timebase, store_cache=store_cache, store_width=store_width,
        capture_mode=capture_mode, not_timed=not_timed, log_overflow=log_overflow, dual=dual,
        log_k_asked=log_k, spill=spill, timed_copy=timed_copy, stamp_dropped=stamp_dropped,
        ring_drain=ring_drain, ring_drain_pool_slots=ring_drain_pool_slots,
        ring_storage=RING_STORAGE_DEFAULT if ring_storage is None else ring_storage,
        ring_scope=RING_SCOPE_DEFAULT if ring_scope is None else ring_scope)
    with _abi_mod.readback_budget(readback_bytes), pristine_cache.plan_scope():
        plan = _plan_or_last(cubin, function, arch, grid, block, workdir, request, duration)
        why = _drain_misfit(plan, ring_drain_pool_slots)
        if why is not None:
            # D21 (fix A): the drained ring's buffers do not fit the run of the plan's
            # launches, so the request plans again with the ring copied at EXIT, which the
            # warning names (ring_drain_refused); the build never meets a drain it cannot size,
            # since a second run's pool that does not fit refuses here (_drain_misfit).
            # A refusal of that plan says the drain was refused first, and why:
            # a person asked for the drain, not for the copy at EXIT. Only a plain
            # refusal says so; a subclass passes unchanged, as a deadline does
            # (operation_budget.BudgetExpired, no KtimeError).
            try:
                plan = _plan_refit(cubin, function, arch, grid, block, workdir,
                                   dataclasses.replace(request, ring_drain_refused=why),
                                   duration)
            except KtimeError as exc:
                if type(exc) is not KtimeError:
                    raise
                raise KtimeError(exc.code, f"ring_drain was refused first ({why}), so the ring "
                                 f"was planned to copy at EXIT instead, and that plan refuses: "
                                 f"{exc}", dict(exc.detail, ring_drain_refused=why)) from exc
    plan.readback_bytes = readback_bytes
    return plan


#: How every note of a loops 'immediate' request planned as 'last' begins (rows C and D), which
#: the CLI, the run row, the check and the MCP brief look for.
LAST_INSTEAD = "loops: immediate was asked, last was run"
#: Row C (a fallback says what changed): the
#: warning and the ``selection.loops`` note of a loops 'immediate' request for a function with
#: no loop point, planned as 'last'.
NO_LOOP_POINT_NOTE = (f"{LAST_INSTEAD}, because the kernel has no loop point; nothing to "
                      f"record per iteration")
#: The head of a refusal of that 'last' plan, where nothing ran.
NO_LOOP_POINT_REFUSED = ("loops: immediate was asked and the kernel has no loop point, so last "
                         "was planned instead, and that plan refuses")
#: Row D: the clause that says what a person sees, in words that need none
#: of ktime's, right after "last was run".
FINAL_ITERATION_ONLY = "(you see each loop point's final iteration, not every iteration)"
#: Row D's line on the page's keep row ("outside loops: runs as last iteration: ..."), which the
#: page reads from ``selection.loops.reason`` (webui/launchrules.js ktimeKeepFallback).
UNSTORED_REASON = (f"immediate was asked, last was run {FINAL_ITERATION_ONLY}, because no loop "
                   f"point can store its firings")


def unstored_note(detail: dict) -> str:
    """Row D's warning and ``selection.loops`` note: what was asked, what ran, what a person sees,
    and why no loop point can store its firings, in the refusal's own grouped reasons, with the
    ring's offer when the refusal made one (loopmodes.immediate_budget_refusal)."""
    n = detail["loop_points"]
    why = ("the kernel's 1 loop point cannot store its firings" if n == 1 else
           f"none of the kernel's {n} loop points can store its firings")
    note = f"{LAST_INSTEAD} {FINAL_ITERATION_ONLY}, because {why}: {detail['unstored']}"
    if detail.get("ring_offer"):
        note += f"; for more iterations instead: {detail['ring_offer']}"
    return note


def _no_loop_point_retry(exc: KtimeError, request: PlanRequest) -> bool:
    """Is ``exc`` the refusal of a loops 'immediate' request whose function has no loop point
    (trial._no_loop_point: the default selection, not direct), which plans as 'last' instead?"""
    return (_plain_budget_refusal(exc) and exc.detail.get("no_loop_point") is True
            and request.loops == LOOP_IMMEDIATE and request.capture_mode == "detailed")


def _unstored_retry(exc: KtimeError, request: PlanRequest) -> bool:
    """Row D: is ``exc`` the refusal of a loops 'immediate' request in detailed capture whose
    function has loop points and none of which can store its firings, after the entry scratch's
    and the mask's retries (``_plan_once``), which plans as 'last' instead? A crashed trial's
    refusal, a refusal whose retry crashed (``_after_retry``) and row C's case are not, and
    neither is a refusal where a loop reaching outside ``points.sections`` held any point out
    (``loopmodes.LEAVES_SECTIONS``): that refusal names the sections, which a 'last' plan would
    not."""
    detail = exc.detail if isinstance(exc.detail, dict) else {}
    n = detail.get("loop_points")
    unstored = detail.get("unstored")
    return (_plain_budget_refusal(exc) and detail.get("no_loop_point") is not True
            and detail.get("retry_crashed") is not True
            and type(n) is int and n > 0 and isinstance(unstored, str)
            and loopmodes.LEAVES_SECTIONS not in unstored
            and request.loops == LOOP_IMMEDIATE and request.capture_mode == "detailed")


def _plan_or_last(cubin: bytes, function: str, arch: str, grid, block, workdir,
                  request: PlanRequest, duration: bool) -> InstrumentationPlan:
    """One plan of ``request``. Two refusals of a loops 'immediate' request give way to the plan
    a loops 'last' request gets, the same plan and so the same build, labelled in its warnings
    and as ``selection.loops`` (requested immediate, effective last, the note), which the page's
    keep fallback, the CLI, the check, the run row and the reply show:
    - row C (``_no_loop_point_retry``): the function has no loop point, so nothing fires per
      iteration (NO_LOOP_POINT_NOTE). A refusal of the 'last' plan says that 'immediate' gave
      way first;
    - row D (``_unstored_retry``): no loop point can store its firings, so a person sees each
      loop point's final iteration (``unstored_note``, and UNSTORED_REASON as
      ``selection.loops.reason`` for the page). A refusal of the 'last' plan gives way to the
      'immediate' refusal, word for word, and so does a deadline that ends the 'last' plan.
    Every other request plans, or refuses, exactly as before. A subclass of KtimeError from the
    'last' plan passes unchanged, and so does row C's deadline (operation_budget.BudgetExpired,
    which is no KtimeError)."""
    try:
        return _plan_refit(cubin, function, arch, grid, block, workdir, request, duration)
    except KtimeError as exc:
        if _no_loop_point_retry(exc, request):
            note, unstored = NO_LOOP_POINT_NOTE, None
        elif _unstored_retry(exc, request):
            note, unstored = unstored_note(exc.detail), exc
        else:
            raise
    try:
        with stages.prefixed("loops last"):
            plan = _plan_refit(cubin, function, arch, grid, block, workdir,
                               dataclasses.replace(request, loops=LOOP_LAST), duration)
    except budget_clock.BudgetExpired:
        # row D: the 'immediate' refusal is known and stands, as it did before row D (because
        # ktime {check: true} would otherwise read a refusal as a lower bound)
        if unstored is not None:
            raise unstored from None
        raise
    except KtimeError as again:
        if type(again) is not KtimeError:
            raise
        if unstored is not None:
            raise unstored from None
        raise KtimeError(again.code, f"{NO_LOOP_POINT_REFUSED}: {again}",
                         dict(again.detail, loops_requested=LOOP_IMMEDIATE)) from again
    plan.warnings.append(note)
    plan.selection["loops"] = {"requested": LOOP_IMMEDIATE, "effective": LOOP_LAST, "note": note}
    if unstored is not None:
        plan.selection["loops"]["reason"] = UNSTORED_REASON
    return plan


def _plain_budget_refusal(exc: KtimeError) -> bool:
    """Is ``exc`` a plain ktime_loop_immediate_budget, not a crashed trial's? A crash keeps that
    code but carries its traceback (forks._planner_refusal), and the search reports it as is."""
    detail = exc.detail if isinstance(exc.detail, dict) else {}
    return (type(exc) is KtimeError and exc.code == "ktime_loop_immediate_budget"
            and "traceback" not in detail)


def _entry_scratch_retry(exc: KtimeError, request: PlanRequest, arch: str) -> bool:
    """Is ``exc`` a refusal that THE ENTRY SCRATCH (D8) may answer? A plain budget refusal
    of a detailed capture whose reasons are the registers' (``entry_scratch_may_seat``), where
    the scratch's proof holds."""
    return (_plain_budget_refusal(exc) and loopmodes.entry_scratch_may_seat(exc.detail)
            and request.loops == LOOP_IMMEDIATE and request.capture_mode == "detailed"
            and not request.entry_scratch
            and loopmodes.entry_scratch_holds(arch, request.timed_copy))


def _mask_in_addr_retry(exc: KtimeError, request: PlanRequest, arch: str) -> bool:
    """Is ``exc``, the refusal a request gets today, one that THE MASK IN THE ADDRESS (D8) may
    answer? A plain budget refusal of a detailed capture whose reasons are the registers' or the
    anchor term's (``mask_in_addr_may_seat``), where the entry scratch's proof holds, since the
    retry plans on the entry scratch too."""
    return (_plain_budget_refusal(exc) and loopmodes.mask_in_addr_may_seat(exc.detail)
            and request.loops == LOOP_IMMEDIATE and request.capture_mode == "detailed"
            and not request.ring_mask_in_addr
            and loopmodes.entry_scratch_holds(arch, request.timed_copy))


def _borrow_retry(exc: KtimeError, request: PlanRequest, arch: str) -> bool:
    """Is ``exc``, the refusal a request gets after the retries above, one that THE BORROWED RING
    (D8) may answer? The refusals THE MASK IN THE ADDRESS may answer, since both spare the whole
    function's uniform registers: a plain budget refusal of a detailed capture whose reasons are
    the registers' or the anchor term's, where the entry scratch's proof holds."""
    return (_plain_budget_refusal(exc) and loopmodes.mask_in_addr_may_seat(exc.detail)
            and request.loops == LOOP_IMMEDIATE and request.capture_mode == "detailed"
            and not request.ring_borrow
            and loopmodes.entry_scratch_holds(arch, request.timed_copy))


def _plan_once(cubin: bytes, function: str, arch: str, grid, block, workdir,
               request: PlanRequest) -> InstrumentationPlan:
    """One plan of ``request``. D8 THE BORROWED RING: when the plan below refuses its rings for
    want of registers, through both of its retries (``_borrow_retry``), the request is planned
    once more with the rings allowed to borrow their registers though the seating of today
    seats none (loopmodes._ring_registers). That runs only after the answer of the code before
    it is a refusal, so a capture that plans there, through either retry too, plans exactly as
    it did. When this retry refuses as well, the refusal before it stands word for word; a
    deadline or tool failure that ends it is raised as it is. Its progress steps say "borrowed
    ring: "."""
    try:
        return _plan_masked(cubin, function, arch, grid, block, workdir, request)
    except KtimeError as exc:
        if not _borrow_retry(exc, request, arch):
            raise
        try:
            with stages.prefixed("borrowed ring"):
                return _plan_instrumentation(
                    cubin, function, arch, grid, block, workdir,
                    dataclasses.replace(request, entry_scratch=True, ring_mask_in_addr=True,
                                        ring_borrow=True))
        except KtimeError as again:
            raise _after_retry(exc, again) from None


def _plan_masked(cubin: bytes, function: str, arch: str, grid, block, workdir,
                 request: PlanRequest) -> InstrumentationPlan:
    """One plan of ``request``. D8 THE MASK IN THE ADDRESS: when the plan below refuses in a way
    the freed mask UR may change (``_mask_in_addr_retry``), the request is planned once more on
    the entry scratch with each ring's mask in its own address pair. That runs only after the
    answer of today's code is a refusal, so a capture that plans today, through the entry
    scratch's retry too, plans exactly as today. When the last retry refuses as well, today's
    refusal stands word for word; a deadline or tool failure that ends it is raised as it is.
    Its progress steps say "mask in address: "."""
    try:
        return _plan_today(cubin, function, arch, grid, block, workdir, request)
    except KtimeError as exc:
        if not _mask_in_addr_retry(exc, request, arch):
            raise
        try:
            with stages.prefixed("mask in address"):
                return _plan_instrumentation(
                    cubin, function, arch, grid, block, workdir,
                    dataclasses.replace(request, entry_scratch=True, ring_mask_in_addr=True))
        except KtimeError as again:
            raise _after_retry(exc, again) from None


def _plan_today(cubin: bytes, function: str, arch: str, grid, block, workdir,
                request: PlanRequest) -> InstrumentationPlan:
    """One plan of ``request`` by today's code, before THE MASK IN THE ADDRESS. D8 THE ENTRY
    SCRATCH: a request whose search refused its rings for the registers' sake
    (``_entry_scratch_retry``) is planned once more with the ring setup allowed on units dead at
    the entry row, so a capture that plans today plans exactly as today. The retry's refusal is
    the request's when it too is a plain budget refusal, since it names what the scratch could
    not find; when the retry's refusal is of another kind or a
    crashed trial's, the first stands. An error outside its trials, or a deadline or tool failure
    that ends it, is raised as it is, as from any plan, since whether the request plans is then
    unknown (``ktime {check: true}`` reads a cut plan as a lower bound,
    not a refusal). The retry's progress steps say "entry scratch: " (a replan says why)."""
    try:
        return _plan_instrumentation(cubin, function, arch, grid, block, workdir, request)
    except KtimeError as exc:
        if not _entry_scratch_retry(exc, request, arch):
            raise
        try:
            with stages.prefixed("entry scratch"):
                return _plan_instrumentation(cubin, function, arch, grid, block, workdir,
                                             dataclasses.replace(request, entry_scratch=True))
        except KtimeError as again:
            if _plain_budget_refusal(again):
                raise
            raise _after_retry(exc, again) from None


def _after_retry(exc: KtimeError, again: KtimeError) -> KtimeError:
    """The first refusal ``exc``, which stands when its retry refused as ``again``. When the
    retry's trial crashed, whether the retry would have planned is unknown, so ``exc``'s detail
    says so (``retry_crashed``), and row D does not plan 'last' on it (``_unstored_retry``).
    Its code and text stay as they are."""
    crashed = isinstance(again.detail, dict) and "traceback" in again.detail
    if crashed and isinstance(exc.detail, dict):
        exc.detail["retry_crashed"] = True
    return exc


def _plan_refit(cubin: bytes, function: str, arch: str, grid, block, workdir,
                request: PlanRequest, duration: bool) -> InstrumentationPlan:
    """One plan of ``request``, without its duration shard when ``duration`` is False. The size
    law sizes the record then for the buffers that run, so the dropped shard holds no share of
    the clock room (``PlanRequest.duration``)."""
    request = dataclasses.replace(request, duration=duration)
    started = time.monotonic()

    def once(req):
        p = _plan_once(cubin, function, arch, grid, block, workdir, req)
        if not duration:
            # dropped before the refit weighs it, so the after-plan check counts the buffers
            # that run
            without_duration_shard(p)
        return p
    try:
        plan = once(request)
    except KtimeError as exc:
        # D17 PHASE 2: the log's K is sized before the record's other words are known; a
        # record the budget then refuses plans once more with the K that fits. A K the
        # request named is never refit: its refusal names the K and range that fit.
        cap = direct_log_k_fit(exc) if request.log_k_asked is None else None
        if cap is None:
            raise
        plan = once(dataclasses.replace(request, log_k_cap=cap,
                                        log_k_advice=direct_refit_advice(exc)))
    spent = time.monotonic() - started
    ring_cap = _ring_cap(plan, request)
    if ring_cap is not None:
        # THE RING BY THE RECORD: a smaller automatic ring keeps every warp where its words
        # made the size law cut CTAs; the ring loses old stamps, never the newest (D14)
        capped_req = dataclasses.replace(request, ring_cap=ring_cap)
        taken = _second_plan(plan, request, spent,
                             f"trying a {ring_cap} B ring so the record keeps every warp",
                             lambda: once(capped_req))
        if taken is not plan:
            plan, request = taken, capped_req
    left = _points_to_leave_out(plan, request)
    if left:
        # where the size law still cuts CTAs, leave points out in Hang's order instead, but only
        # where that loses less of the points than the cut loses of the warps, so a cut of a few
        # warps keeps every point
        first = plan
        plan = _second_plan(first, request, spent,
                            f"leaving {len(left)} point(s) out so the record keeps every warp",
                            lambda: once(dataclasses.replace(request, leave_out=left)), left)
        if plan is not first:
            _note_left_out(plan, first, left)
            if ((first.budget or {}).get("search") or {}).get("refit_open"):
                # the ring refit was left open: a longer search may keep every warp with a
                # smaller ring and every point, so the memo keeps this plan no more than the
                # first
                _mark_cut_short(plan)
    return plan


def _second_plan(plan: "InstrumentationPlan", request: PlanRequest, spent: float, why: str,
                 make, left_out: frozenset = frozenset()) -> "InstrumentationPlan":
    """``make()``'s plan where it is better than ``plan`` (_capped_keeps, the points in
    ``left_out`` aside), else ``plan``. The first plan stands unless the second is better; a
    refusal or a deadline of the second search leaves it too (a
    finished plan is never lost to the retry). Skipped where too little time is left
    (_second_search_deadline). A skip, a deadline or a tool failure there (noted as transient,
    operation_budget.ToolFailure), or a second search the time left cut short, marks ``plan``
    so, since a retry with more time may take the second plan, and the memo keeps neither. A
    refusal is the same on every retry. A second plan taken without the runner's count (a preview, a check) is marked
    too, so the run counts it again."""
    deadline = _second_search_deadline(spent)
    if deadline is False:
        _mark_cut_short(plan)
        return plan
    try:
        with budget_clock.scope(deadline=deadline), stages.prefixed(why):
            second = make()
    except budget_clock.ToolFailure:
        _mark_cut_short(plan)
        return plan
    except KtimeError:
        return plan
    if _capped_keeps(plan, second, request, left_out):
        if not preflight_mod.after_plan_installed():
            _mark_cut_short(second)
        return second
    if _cut_short(second) and not _cut_short(plan):
        _mark_cut_short(plan)
    return plan


def _points_to_leave_out(plan: "InstrumentationPlan", request: PlanRequest
                         ) -> Optional[frozenset]:
    """The pids of the points to leave out so the record keeps every
    warp, where the size law cut CTAs off ``plan``'s; None where it cut none, or where leaving
    them out loses as large a share of the measured points (the entry and EXITs aside, which
    every record keeps) as the cut loses of the warps, or more (a cut of a few warps keeps every
    point: on a 163,840-warp megakernel the cut lost 4 % of the warps, and one point of its few
    was more). So the points between the entry and the EXITs are never all left out.

    The order is Hang's (hang.capture.KEEP_FIRST) read backwards: the plain points first, then
    the other waits, then the mbarrier waits and barriers, each from the last row; never a point
    the request named, an anchor, the entry, an EXIT, a wait a bracket or SASS block starts on,
    or a ring's point, whose words are not the record's clock words. How many: each measured
    shard past the largest aligned words per warp with which the record holds every warp
    (_every_warp) loses points until the words they free (_stamp_words) cover the whole step, as
    if its record filled its slot, the most it can need. The plan made without them is the truth
    (_capped_keeps). Not on a plan with a global ring, whose bytes _every_warp does not count,
    nor under an SM filter, where which warps the cut loses is known only when the run places
    the CTAs."""
    if (request.direct or request.timed_copy is not None or not _cut_ctas(plan)
            or plan.selection_policy.warps.smids is not None
            or any((sr := getattr(s, "smem_ring", None)) is not None and sr.is_global
                   for s in plan.shards)
            or any(q.ring is not None for s in plan.shards for q in s.planned)):
        return None
    sel = plan.selection_policy
    asked = warp_slot_count(plan.grid, plan.block, dataclasses.replace(sel.warps, ctas=None))
    kept = warp_slot_count(plan.grid, plan.block, sel.warps)
    shards = [s for s in plan.shards if not s.duration]
    measured = _between_ids(shards)
    if not shards or not measured or kept >= asked:
        return None
    align = epi_mod.SLOT_ALIGN_WORDS
    target = max(s.words_per_warp for s in shards) - align

    def capped_at(t):
        return lambda s: s.words_per_warp if s.duration else min(s.words_per_warp, t)
    while target > 0 and not _every_warp(plan, request, capped_at(target)):
        target -= align
    if target <= 0:
        return None
    # a wait on a bracket's or SASS block's first row hosts it: its record names the wait
    hosts = {q.point.span[0] for s in shards for q in s.planned
             if getattr(q.point, "span", None) is not None
             and (getattr(q.point, "bracket", None) or getattr(q.point, "sass_block", None))}
    left = set()
    for s in shards:
        need = s.words_per_warp - target
        borrowed = _borrowed_homes(s.planned)
        for q in sorted((q for q in s.planned if _may_leave_out(q, hosts)), key=_leave_order):
            if need <= 0:
                break
            left.add(q.point.pid)
            need -= _stamp_words(q, borrowed)
        if need > 0:
            return None             # not enough points to leave out: the cut stays
    if len(left) * asked >= (asked - kept) * len(measured):
        return None                 # the points lost are as large a share as the warps cut
    return frozenset(left)


def _between_ids(shards) -> set:
    """The pids ``shards`` plan between the entry and the EXITs: the points the share rule of
    _points_to_leave_out weighs, since every record keeps the entry and the EXITs."""
    return {q.point.pid for s in shards for q in s.planned
            if q.point.kind not in ("entry", "exit")}


def _may_leave_out(q, hosts=frozenset()) -> bool:
    """May the planner leave the planned point ``q`` out (_points_to_leave_out)? Not a wait on
    a row in ``hosts``, the first rows of the brackets and SASS blocks, whose records name the
    wait whether or not they share its arrival stamp. Not a point with a sample in the
    shared-memory ring, whose words are the ring's (a plan with a global ring leaves nothing
    out)."""
    p = q.point
    return (hang.capture.keep_rank(p) >= 0 and p.kind not in ("entry", "exit")
            and not getattr(p, "anchor", False) and p.row not in hosts
            and not getattr(q, "smem_ring", None))


def _leave_order(q) -> tuple:
    """The order points are left out in: Hang's keep order backwards, the last row first."""
    return (-hang.capture.keep_rank(q.point), -q.point.row, -q.point.pid)


def _borrowed_homes(planned) -> list:
    """The homes the points of one shard (``planned``) borrow from another point: a shared
    capture's stamp, pre or producer stamp (``stamp_shared``, ``pre_shared``, ``prod_shared``,
    as model.point_homes reads them), and a chained wait's pre stamp, which is its predecessor's
    stamp (D4)."""
    out = []
    for q in planned:
        if getattr(q, "stamp_shared", False):
            out.append(q.home)
        if getattr(q, "pre_shared", False) or getattr(q, "chain_pre", None) is not None:
            out.append(q.home_pre)
        if getattr(q, "prod_shared", False):
            out.append(getattr(q, "home_prod", None))
    return [h for h in out if h is not None]


def _stamp_words(q, borrowed=()) -> int:
    """The fewest clock words planned point ``q`` frees in its shard's record when it is left
    out: each of its stamp, pre stamp and producer stamp that it owns and no other point
    borrows (``borrowed``, _borrowed_homes), since a borrower left in keeps the word."""
    own = [q.home if not getattr(q, "stamp_shared", False) else None,
           q.home_pre if not getattr(q, "pre_shared", False)
           and getattr(q, "chain_pre", None) is None else None,
           getattr(q, "home_prod", None) if not getattr(q, "prod_shared", False) else None]
    return sum(1 for h in own if h is not None and not any(h is b or h == b for b in borrowed))


def _note_left_out(plan: "InstrumentationPlan", first: "InstrumentationPlan",
                   left: frozenset) -> None:
    """Name the points ``plan`` left out so its record keeps every warp (_points_to_leave_out):
    a left-out record for each (``budget["left_out"]``, which the capture shows as omitted) and
    a warning with the counts and what stamps every point."""
    sel = first.selection_policy
    asked = warp_slot_count(first.grid, first.block, dataclasses.replace(sel.warps, ctas=None))
    kept = warp_slot_count(first.grid, first.block, sel.warps)
    n_all = len(_between_ids([s for s in first.shards if not s.duration]))
    why = (f"left out so the record keeps every one of the capture's {asked} warps, where with "
           f"it the read-back budget held {kept}; a larger readback_bytes (up to the read-back "
           f"ceiling) or a warps.ctas range stamps it")
    points = {q.point.pid: q.point for s in first.shards for q in s.planned}
    if isinstance(plan.budget, dict):
        omitted = plan.budget.setdefault("left_out", [])
        omitted.extend({"pid": pid, "row": points[pid].row, "pc": points[pid].pc,
                        "kind": points[pid].kind, "why": why}
                       for pid in sorted(left) if pid in points)
        # the selection shares the budget's list where the shard planner installed it, and a
        # plan of every warp and the default points has none: install it, so the run's counts
        # (report_counts, ktime_coverage) name them too
        selection = getattr(plan, "selection", None)
        if isinstance(selection, dict) and "left_out" not in selection:
            selection["left_out"] = omitted
    # the second plan decoded without them, so its selected points are the first plan's again,
    # in their order: the capture counts them selected and lists each as omitted
    mine = {q.pid: q for q in plan.all_points}
    before = {q.pid for q in first.all_points}
    plan.all_points = ([mine.get(q.pid, q) for q in first.all_points
                        if q.pid in mine or q.pid in left]
                       + [q for q in plan.all_points if q.pid not in before])
    # warning_codes' warp_points_budget pattern reads its first sentence
    plan.warnings.append(
        f"the capture's {asked} warps would be cut to {kept} by the read-back budget, so the "
        f"record keeps every warp with {n_all - len(left)} of the {n_all} points between the "
        f"entry and the EXITs (the named points, then the mbarrier waits and barriers first): "
        f"{len(left)} {'point is' if len(left) == 1 else 'points are'} not stamped, a smaller "
        f"share of the points than the {asked - kept} warps were of the warps. Fix: a larger "
        f"readback_bytes, where every warp's whole record fits the read-back ceiling, or a "
        f"warps.ctas range stamps every point")


def _second_search_deadline(spent: float):
    """The deadline of a refit's second search (a smaller ring, points left out: _second_plan),
    which plans the whole function again in about the ``spent`` seconds the first took: None
    without a deadline, False where too little
    is left, else halfway to the run's own. So the build and the run keep half the time left, and
    a second search that runs long stops there, leaving the first plan. It runs only where its
    half holds twice the first search and the 30 s the entry timer's comparison needs (exitkit),
    so the time left shapes its choices as it shaped the first's (a deadline of one first search
    skipped that comparison every time). Nothing at plan time knows what the build will take, so
    this is a rule of thumb."""
    from .exitkit import _ENTRY_TIMER_CHECK_MIN_S
    end = budget_clock.current()
    if end is None:
        return None
    now = time.monotonic()
    if end - now < 2 * (2 * spent + _ENTRY_TIMER_CHECK_MIN_S):
        return False
    return now + (end - now) / 2


def _cut_short(plan: "InstrumentationPlan") -> bool:
    """Was ``plan``'s search cut by the deadline or shaped by the time left
    (``memo.search_cut_short``)?"""
    from ..memo import search_cut_short
    return search_cut_short((plan.budget or {}).get("search"))


def _mark_cut_short(plan: "InstrumentationPlan") -> None:
    """Mark ``plan``'s search shaped by the time left (``budget_shaped``), so the memo keeps
    neither it nor its build, and its ring refit open (``refit_open``), so the check calls its
    dispatch refusal one that may happen: a retry with more time, or a run that counts the
    dispatch, may plan another ring."""
    if isinstance(plan.budget, dict):
        search = plan.budget.setdefault("search", {})
        search["budget_shaped"] = True
        search["refit_open"] = True


def _after_plan_holds(plan: "InstrumentationPlan") -> bool:
    """Does the build's after-plan check (``preflight.after_plan``: the runner's own count of the
    dispatch, beside the outputs as each budget reads them) take ``plan``? True where the caller
    installed none."""
    try:
        preflight_mod.run_after_plan(plan)
    except (KtimeError, budget_clock.ToolFailure):
        return False
    return True


def _cut_ctas(plan: "InstrumentationPlan") -> bool:
    """Did the size law keep only the first CTAs of a plain request: no CTA range and no group
    of its own (a group's launch-order fallback keeps a tail beside its head)? The plan records
    the warps the request asked for, not the law's cut."""
    if plan.selection_policy.warps.ctas is None:
        return False
    asked = plan.request.get("warps") or {}
    return not any(k in asked for k in ("ctas", "early", "late", "max_warps"))


def _every_warp(plan: "InstrumentationPlan", request: PlanRequest, words) -> bool:
    """Does ``plan``'s record, at ``words(shard)`` words per warp, hold every warp the request
    asked for (``sizelaw.holds_every_warp``)?"""
    sel = plan.selection_policy
    asked = dataclasses.replace(sel, warps=dataclasses.replace(sel.warps, ctas=None))
    shapes = [(4 * words(s), 0) for s in running_shards(plan.shards, request.duration)]
    return holds_every_warp(asked, plan.grid, plan.block, max(words(s) for s in plan.shards),
                            shapes, dual=request.dual is not None)


def _capped_keeps(first: "InstrumentationPlan", capped: "InstrumentationPlan",
                  request: PlanRequest, left_out: frozenset = frozenset()) -> bool:
    """Is ``capped`` the better plan: its own size law cut no CTAs and every warp is held,
    every point ``first`` planned is planned too (those in ``left_out`` aside) and every one its
    ring kept is still in the ring, it needs no more measurement shards, its search was cut
    short only where the first's was (a second search with less time left may stop early or
    skip a comparison the first made), and the build's after-plan check takes it (the runner's own count: a packed output that comes back inline under the ceiling
    is in it, which the size law's outputs count is not)?"""
    def measured(p):
        return [s for s in p.shards if not s.duration]

    def ringed(p):
        return {q.point.pid for s in p.shards for q in s.planned if getattr(q, "smem_ring", None)}
    return (not _cut_ctas(capped)
            and _every_warp(capped, request, lambda s: s.words_per_warp)
            and _planned_ids(measured(capped)) >= _planned_ids(measured(first)) - left_out
            and ringed(capped) >= ringed(first) - left_out
            and len(measured(capped)) <= len(measured(first))
            and (not _cut_short(capped) or _cut_short(first))
            and _after_plan_holds(capped))


def _ring_cap(plan: "InstrumentationPlan", request: PlanRequest) -> Optional[int]:
    """The largest automatic shared-memory ring with which the record holds every warp,
    where the size law cut CTAs off ``plan``'s; None where it cut none, the ring is the request's
    or no ring grew the record (a global ring sizes by the budget itself, a drained one keeps only
    its head words), or no ring from half the plan's down to the smallest holds every warp.

    The probe is the size law's own test (``sizelaw.holds_every_warp``) on the plan's buffers,
    each ring copy's words taken off (twice in the "control" copy mode, which keeps a shadow): a
    ring's words are its bytes / 4, so a power-of-two ring of at least RING_MIN_BYTES moves whole
    slot groups and the words stay exact. The capped plan is the truth (``_capped_keeps``)."""
    if request.direct or request.ring_bytes is not None or request.timed_copy is not None:
        return None             # a block range (D20) times its own CTAs: no cut of the law's
    # an automatic ring copied at EXIT first: the cheapest test, and the one a plan without any
    # ring fails before its record is read
    rings = {id(s): sr for s in plan.shards
             if (sr := getattr(s, "smem_ring", None)) is not None and getattr(sr, "auto", False)
             and not sr.is_global and sr.drain is None}
    if not rings or not _cut_ctas(plan):
        return None
    if any(q.ring is not None for s in plan.shards for q in s.planned):
        return None             # loops 'immediate' stores at the grid slot and never narrows
    size = max(sr.bytes for sr in rings.values()) // 2
    while size >= RING_MIN_BYTES:
        def words(s, size=size):
            sr = rings.get(id(s))
            if sr is None or sr.bytes <= size:
                return s.words_per_warp
            return s.words_per_warp - (2 if sr.copy_mode == "control" else 1) * (sr.bytes - size) // 4
        if _every_warp(plan, request, words):
            return size
        size //= 2
    return None


def _drain_misfit(plan: "InstrumentationPlan", pool_slots: Optional[int] = None
                  ) -> Optional[str]:
    """D21 (fix A): why the drained ring's buffers do not fit the run of the plan's
    launches, sized as the build sizes them (``ringdrain.size_for_run``), or None. Where they
    fit, the drain takes those sizes, so the plan's warnings (ring_drain_deferred) name the
    build's fixed rows. A second run's pool of at least ``pool_slots`` slots
    (ring_drain_pool_slots, ``ringdrain.resize_for_counter``) is sized here too, so the plan
    carries the pool its build takes; one that does not fit refuses the
    plan as the build would (``ringdrain.ring_budget_error``): copying the ring at EXIT instead
    would lose the chunks the second run is for."""
    for sh in plan.shards:
        sr = sh.smem_ring
        if sr is None or sr.drain is None:
            continue
        sizes, why = ringdrain.size_for_run(sr.drain.chunk_bytes, plan.warp_slots,
                                            plan.selection_policy.warps, plan.shards,
                                            table_words=plan.table_words)
        if why is not None:
            return why
        if pool_slots is not None:
            sizes, why = ringdrain.resize_for_counter(sizes, pool_slots)
            if why is not None:
                raise ringdrain.ring_budget_error(why)
        notes = ringdrain.deferred_notes(sr.drain)
        sr.drain = dataclasses.replace(sr.drain, sizes=sizes)
        fitted = dict(zip(notes, ringdrain.deferred_notes(sr.drain)))
        plan.warnings = [fitted.get(w, w) if isinstance(w, str) else w for w in plan.warnings]
    return None


def without_duration_shard(plan: "InstrumentationPlan") -> None:
    """Drop the duration shard, recorded in the request and so in the token. It is planned
    last, so no measured shard moves."""
    plan.shards = [sh for sh in plan.shards if not sh.duration]
    if isinstance(plan.budget, dict) and "final_shards" in plan.budget:
        plan.budget["final_shards"] = list(plan.shards)
    plan.request["duration"] = False
    plan.__post_init__()


def shard_count_words(shards) -> str:
    """``"8 measurement shard(s) + 1 duration shard"``, so progress counts match plan_only's."""
    n_dur = sum(1 for sh in shards if getattr(sh, "duration", False))
    return (f"{len(shards) - n_dur} measurement shard(s)"
            + (" + 1 duration shard" if n_dur == 1
               else f" + {n_dur} duration shards" if n_dur else ""))


def _plan_instrumentation(cubin: bytes, function: str, arch: str, grid, block, workdir,
                          request: PlanRequest) -> InstrumentationPlan:
    req = resolve_request(request, arch=arch, grid=grid, block=block)
    pp = _decode(cubin, function, arch, workdir, req)
    ctx, warnings, census = _analyse(cubin, function, arch, grid, block, req, pp)
    search = _Search(ctx, warnings, selection=dict(pp.selection or {}))
    budget, resolved = search.run()
    try:
        # on path 2 the SASS editor's check judges the count this build declares,
        # which the budget has only now chosen
        refused = _maxnreg.editor_refusal(ctx.facts.texts, budget["lv"].budget_units.r_declared,
                                          function)
        if refused is not None:
            raise refused
        return _assemble(ctx, search, budget, resolved, warnings,
                         cubin_sha256=hashlib.sha256(cubin).hexdigest(),
                         static_checks={"pristine_hazards": census["records"]},
                         not_timed=list(pp.not_timed))
    except (KtimeError, budget_clock.ToolFailure):
        # A plan without loop clocks that refuses here, or fails as a tool (a deadline among
        # them), leaves the search's own refusal standing.
        if search.crowded is None:
            raise
    raise search.crowded


def stamp_rule_for(loops: str, arch: str):
    """``discover_points``' ``stamp_rule`` for a plan with these loops on this arch: the retry-loop
    rule in every plan (``maxnreg.retry_loop_stamp_rule``), and in a ring plan the TRY_ALLOC drain
    rule (KTIME_PLAN.md D14, in 14.1) before it. The first reason given wins."""
    rules = [_maxnreg.retry_loop_stamp_rule]
    if loops in RING_LOOP_MODES and (ring_plans_on(arch) or global_ring_plans_on(arch)):
        rules.insert(0, smemring.drain_stamp_rule)

    def rule(facts):
        whys = [w for w in (r(facts) for r in rules) if w is not None]
        if not whys:
            return None
        return lambda slots: next((said for said in (w(slots) for w in whys) if said is not None), None)
    return rule


def _decode(cubin: bytes, function: str, arch: str, workdir, req: PlanRequest):
    """The function's facts and points (plan.plan_function), with the per-function refusals."""
    if workdir is not None:
        os.makedirs(workdir, exist_ok=True)
    stages.progress("planning", "decoding the function")
    with tempfile.TemporaryDirectory(prefix="ktime-plan-", dir=workdir) as d:
        pp = plan_mod.plan_function(write_file(d, "plan.cubin", cubin), function, arch=arch,
                                    selection=req.sel, latency=req.latency,
                                    producer_block=req.direct,
                                    not_timed=req.not_timed, cubin_bytes=cubin,
                                    stamp_dropped=req.stamp_dropped,
                                    stamp_rule=stamp_rule_for(req.loops, arch),
                                    timed_rows=(tuple(req.timed_copy["timed_rows"])
                                                if req.timed_copy is not None else None))
    if req.dual is not None:
        # D18 DUAL COPY stage 2: time the copy only. The original's EXITs still enter the exit
        # block by their rows, but none of the timed warps leaves there.
        lo, hi = req.dual["copy_rows"]
        pp.points = [q for q in pp.points if q.kind == "entry"
                     or (lo <= q.row < hi and all(lo <= r < hi for r in (q.span or ())))]
    if req.leave_out:
        # the points left out so the record keeps every warp (_points_to_leave_out), which
        # the plan names as left out (_note_left_out)
        pp.points = [q for q in pp.points if q.pid not in req.leave_out]
    facts = pp.facts
    if req.max_registers is not None:
        if type(facts.regcount) is not int or facts.regcount < 3:
            raise KtimeError("ktime_selection", "max_registers requires readable "
                             "original register-declaration metadata")
        if req.max_registers < facts.regcount:
            raise KtimeError("ktime_selection",
                             f"max_registers={req.max_registers} is below the original "
                             f"declaration {facts.regcount}; minimum valid value is "
                             f"{facts.regcount}. The original kernel cannot be shrunk.",
                             {"option": "max_registers", "base": facts.regcount,
                              "minimum": facts.regcount})
    refuse_unlaunchable(function, facts.regcount, req.threads, arch)
    _default_shapes(pp.points, facts, req.wait_shape)
    return pp


def _analyse(cubin: bytes, function: str, arch: str, grid, block, req: PlanRequest,
             pp) -> tuple:
    """-> (TrialContext, the plan's warnings so far, the pristine census)."""
    facts = pp.facts
    exit_rows = list(facts.exit_rows)
    warnings: List[str] = list(pp.warnings) + list(req.notes)
    # The verifier's flags on ptxas's own schedule: which refusals are not ktime's doing.
    census = _pristine_census(cubin, function, arch, facts)
    warnings += census["warnings"]
    host = _host_exit(facts, exit_rows, function)
    desc_bank = kernel_desc_bank(facts, arch)
    branch_targets = facts.branch_target_rows()
    static_bytes = static_smem_bytes(cubin, function)
    cluster = cluster_dims(cubin, function)
    stages.progress("planning", "register liveness")
    timed = {}
    if req.timed_copy is not None:
        # D20: the copy's EXITs alone end a timed warp (zero inits, dominance), and each body's
        # RETs return into it alone; the keys are only in a block range's inputs, so every
        # other plan keeps its cache digest.
        from .. import blocks as blocks_mod
        timed = dict(exit_rows=exit_rows,
                     call_regions=blocks_mod.call_regions(req.timed_copy["timed_rows"]))
    analysis = function_liveness(cubin, function, arch, facts, warnings, **timed)
    # D5: one non-uniform EXIT makes every site count leaving lanes (a lane leaving through a
    # cheap site would never come off the count).
    why_not = _uniform_exits(facts, analysis.for_budget(grow=False), exit_rows, block)
    uniform = {x: why is None for x, why in why_not.items()}
    exit_copies = {}
    if not all(uniform.values()):
        warnings.append("every EXIT site counts the lanes leaving (D5, four rows each and one "
                        "entry row): "
                        + "; ".join(f"EXIT at {facts.addrs[x]:#x} is not warp-uniform, {why}"
                                    for x, why in why_not.items() if why))
        exit_copies = _refuse_counted_exit_targets(facts, why_not, exit_rows)
    direct_ur = direct_ur_for(arch, req.ur_capture, warnings)
    # D19 THE SPILL: the frame and keep-outs, once. With the knob off, the frame alone: a point
    # refused for registers names what spill: true would spill there.
    spill_on = spill_mod.resolve(spill_mod.validate(req.spill, req.capture_mode),
                                 req.capture_mode)
    spill_facts = (spill_facts_of(cubin, function, facts, arch, on=spill_on)
                   if req.direct else None)
    _set_ladder_exits(analysis, facts, exit_rows, host, counted=not all(uniform.values()))
    # D5 THE KERNEL'S LAST STORES; not in lifetime mode, whose fixed block needs one quad.
    final = (FinalStores() if req.lifetime
             else _final_store_barriers(
                 analysis, facts, exit_rows,
                 rows=None if req.timed_copy is None else tuple(req.timed_copy["timed_rows"])))
    points, counted, not_counted = pp.points, (), ()
    if req.counters:
        # D22: the trials plan the lifetime record; the counted points are planned on its winner
        # (_assemble), and a capture with none refuses before the search, naming why each point
        # the request reaches is not counted
        points, counted, skipped = counters_mod.split_points(pp.points)
        not_counted = counters_mod.not_counted(skipped, pp.selection, pp.unentered,
                                               req.sel.kinds)
        if not counted:
            raise counters_mod.no_points(not_counted)
        warnings += counters_mod.not_counted_notes(skipped)
    ctx = TrialContext(req=req, function=function, arch=arch, grid=grid, block=block,
                       facts=facts, section_rows=pp.section_rows, analysis=analysis,
                       pristine_points=copy.deepcopy(points), exit_rows=exit_rows,
                       branch_targets=branch_targets, host=host, desc_bank=desc_bank,
                       uniform=uniform, exit_copies=exit_copies, final=final, direct_ur=direct_ur,
                       static_bytes=static_bytes, cluster=cluster, spill=spill_facts,
                       spill_on=spill_on, dropped_asked=tuple(pp.dropped_asked),
                       counter_points=tuple(counted), counter_not_counted=tuple(not_counted))
    return ctx, warnings, census


def _r_first_asked(rec: Optional[dict]) -> bool:
    """Will the walk (regsearch._pick_limited_budget) ask for a declaration's R-first trial,
    given its forked UR-first answer? Yes when UR-first refused, its finish refused, or it ran
    short of uniform registers (regsearch._ur_short); no forked answer leaves it to the walk."""
    if rec is None:
        return False
    if "error" in rec:
        return True
    cand = rec["candidate"]
    return cand.get("_finish_error") is not None or regsearch._ur_short(cand)


class _Search:
    """The register search (D7) and the entry timer's guard (D5 THE ENTRY TIMER).

    ``timer["why"]`` is None while the entry timer is planned, else why it is off. The search,
    its speculative children and exitkit._entry_timer_cost_check set it; every trial reads it
    when it starts. ``warnings`` is the plan's list: a replan without the timer cuts it back to
    ``n_warn``, the length before the first search."""

    def __init__(self, ctx: TrialContext, warnings: List[str], *, selection: dict):
        self.ctx, self.req, self.warnings, self.selection = ctx, ctx.req, warnings, selection
        facts, req = ctx.facts, ctx.req
        self.timer: Dict[str, Optional[str]] = {"why": None}
        # THE SPECULATIVE TRIALS: {(declared, prefer_r, timer off): pickled answer}. Each
        # reader unpickles its own copy, so no two share a candidate they then change.
        self.spec_pool = forks._SpecPool()
        # The guard's finished comparison trial, reused once by a search without the timer
        # that may follow (only ``gt_entry_why`` differs).
        self.et_trial: Dict[tuple, dict] = {}
        # D7 THE SAME WAVES: the launch's waves, which 'same-waves' keeps.
        self.waves, why = launch_waves(ctx.arch, ctx.grid, req.threads, req.num_sms,
                                       ctx.static_bytes, req.shmem, ctx.cluster)
        mode_top = regcount_mod.register_ceiling(facts.regcount, ctx.arch, req.register_mode,
                                                 waves=self.waves)
        if req.register_mode == "same-waves":
            warnings.append(waves_note(facts.regcount, mode_top, ctx.arch, self.waves, why))
        self.ceiling = _block_ceiling(_maxnreg_ceiling(
            min(mode_top, req.max_registers) if req.max_registers is not None else mode_top,
            ctx.analysis, facts.regcount), facts.regcount, req.threads, ctx.arch)
        # A cap is a bound, not a demand: noted, and the search stops where the block can launch.
        note = register_cap_note(req.max_registers, facts.regcount, req.threads, ctx.arch)
        if note:
            warnings.append(note)
        # THE HOME ORDERS (D7): ``uniform`` never takes an R, ``register`` never a UR. ``auto``
        # plans UR-first, and THE PER-STAMP HOME CHOICE moves every courier stamp an R can
        # hold. R-first never beat it and cost half the trials, so it runs only where UR-first
        # ran short of uniform registers (_ur_short).
        modes = {reghome_mod.HOMES_UNIFORM: (False,), reghome_mod.HOMES_REGISTER: (True,)}
        self.orders = (False,) if req.direct else modes.get(req.homes, (False, True))
        self.r_first_when_short = (regplan_mod.R_BY_RANGE and req.homes in (
            reghome_mod.HOMES_AUTO, reghome_mod.HOMES_AUTO_UNSAFE))
        self.n_warn = len(warnings)
        # The budgets the entry timer's guard resolved, last tried last (_resolve_with_clocks).
        self.tried: List[dict] = []
        # The register search's refusal when the loop clocks crowded it (run); None otherwise.
        self.crowded: Optional[KtimeError] = None

    def run(self) -> tuple:
        """-> (budget, resolved): the winning candidate and the size law's verdict on it. A
        register search the loop clocks may have crowded (``_clocks_crowd_the_search``) runs
        once more without any clock, and keeps its refusal in ``crowded``: when the plan without
        clocks refuses too, here or later in ``_plan_instrumentation``, that refusal stands."""
        self.crowded = None
        try:
            try:
                with stages.span("regplan"):
                    self._speculate()
                    budget = self._first_pass()
            except KtimeError as exc:
                if not self._clocks_crowd_the_search(exc):
                    raise
                self.crowded = exc
            if self.crowded is None:
                return self._resolve_with_clocks(budget)
            try:
                return self._without_clocks(f"its two registers per loop left the register "
                                            f"search no plan ({_head(self.crowded)})")
            except (KtimeError, budget_clock.ToolFailure):
                pass
            # raised outside the handler, so the first refusal keeps its own cause and context
            raise self.crowded
        finally:
            self.spec_pool.close()

    def _clocks_crowd_the_search(self, exc: KtimeError) -> bool:
        """Is ``exc`` the register search's own ``ktime_no_budget`` for a loops 'last' detailed
        request with a point inside a loop, whose loop may hold a clock (D8 THE LOOP CLOCK)?
        Each clock holds two registers from the entry to every EXIT in every trial, which can
        leave the stamps no homes at any declaration (kb13), so the plan without them is tried
        once. A loop whose shape takes no clock costs that second search for nothing, on a
        refusal only. A crashed trial keeps the code but carries its traceback
        (forks._planner_refusal), and it is reported as is. Loops 'immediate' reaches this
        through row D's 'last' plan."""
        req = self.req
        detail = exc.detail if isinstance(exc.detail, dict) else {}
        return (type(exc) is KtimeError and exc.code == "ktime_no_budget"
                and "traceback" not in detail and req.loops == LOOP_LAST
                and req.capture_mode == "detailed"
                and any(q.loop_header is not None for q in self.ctx.pristine_points))

    def _first_pass(self) -> dict:
        """The search behind the entry timer's guard (D5 THE ENTRY TIMER)."""
        req = self.req
        try:
            budget = self.search()
        except KtimeError as exc:
            # Its unit may be the one a stamp needed: plan without it and say why.
            if (req.lifetime or not _entry_timer_retry(exc)
                    or not entry_timer_choice(req.capture_mode, req.timebase)[0]):
                raise
            try:
                return self.without_timer(
                    f"no register plan fits with a unit held for it from the entry to the "
                    f"exit ({_head(exc)}), so the capture is planned without it")
            except KtimeError as again:
                # D8 THE ENTRY SCRATCH: the retry starts from this timed search, so its
                # register refusal reaches the gate when the untimed search refuses alike
                if (again.code == exc.code == "ktime_loop_immediate_budget"
                        and loopmodes.entry_scratch_may_seat(exc.detail)):
                    again.detail = dict(again.detail or {}, ring_registers_short=True)
                raise
        return _entry_timer_cost_check(budget, self.search, self.trial, self.timer,
                                       self.warnings, self.n_warn, req.capture_mode)

    def _resolve_with_clocks(self, budget: dict) -> tuple:
        """THE LOOP CLOCK COSTS NO CAPTURE (D8): the size law on ``budget`` through the entry
        timer's guard. When the plan that guard settles on refuses or narrows the captured
        warps, a plan it tried held a loop clock, and that plan's record would hold every warp
        without the clocks' words and the timer's slot group, the first pass runs once more
        without any clock. A refusal always yields to it; a narrowed plan yields when it
        captures more warps with every point. A capture that narrows anyway keeps its clocks."""
        self.tried = []
        try:
            budget, resolved = self._resolve_with_timer(budget)
        except KtimeError as exc:
            # The plan that refused may be the timer's replan, which the caller never sees.
            if not _entry_timer_retry(exc) or not self._clocks_narrow(self.tried[-1]):
                raise
            try:
                return self._without_clocks(f"its two words per loop do not fit the read-back "
                                            f"budget ({_head(exc)})")
            except (KtimeError, budget_clock.ToolFailure):
                raise exc from None
        if resolved[0].warps == self.req.sel.warps or not self._clocks_narrow(budget):
            return budget, resolved
        kept, timer_why = list(self.warnings), self.timer["why"]
        try:
            other = self._without_clocks("its two words per loop made the read-back budget "
                                         "narrow the captured warps")
        except (KtimeError, budget_clock.ToolFailure):
            other = None
        if other is not None and other[1][1] > resolved[1] and {
                q.point.pid for sh in other[0]["final_shards"] for q in sh.planned} >= {
                q.point.pid for sh in budget["final_shards"] for q in sh.planned}:
            return other
        self.warnings[:] = kept
        self.timer["why"] = timer_why
        self.ctx.clocks_off = None
        return budget, resolved

    def _clocks_narrow(self, budget: dict) -> bool:
        """Did a plan the timer's guard tried hold a loop clock, and would ``budget``'s record
        hold the request's warps without its clocks' words and, since the replan decides it
        afresh, without the entry timer's slot group?"""
        if not any(_clock_words(b)[0] for b in self.tried):
            return False
        words = _clock_words(budget)[1]
        if self._timer_planned(budget):
            words += epi_mod.SLOT_ALIGN_WORDS
        try:
            probe = self.resolve(budget, less=words, warns=[])
        except KtimeError:
            return False
        return probe[0].warps == self.req.sel.warps

    def _without_clocks(self, why: str) -> tuple:
        """(budget, resolved) of the first pass again with no loop clock and the entry timer
        decided afresh. Its own trials say why each loop has none (``_loop_clocks``' ``off``):
        a sentence of the clocked plan may be false once the timer is gone."""
        self.ctx.clocks_off = why
        self.timer["why"] = None
        # The speculative answers were planned with the clocks.
        self.spec_pool.close()
        self.spec_pool = forks._SpecPool()
        self.et_trial.clear()
        del self.warnings[self.n_warn:]
        with stages.span("regplan"):
            b = self._first_pass()
        return self._resolve_with_timer(b)

    def _resolve_with_timer(self, budget: dict) -> tuple:
        """The size law (D11) on ``budget``; replans without the entry timer when its word does
        not fit, or narrowed the captured warps and the plan without it captures more."""
        warnings = self.warnings
        n_plan = len(warnings)
        warnings += budget["warnings"]
        self.tried.append(budget)
        try:
            resolved = self.resolve(budget)
        except KtimeError as exc:
            if not self._timer_planned(budget) or not _entry_timer_retry(exc):
                raise
            budget, resolved = self._replan(n_plan, f"its record word does not fit ({_head(exc)}), "
                                                    f"so the capture is planned without it")
        if not self._timer_planned(budget) or not self._timer_narrowed(budget, resolved):
            return budget, resolved
        saved = list(warnings)
        try:
            other, other_resolved = self._replan(
                n_plan, "its record word made the read-back budget narrow the captured warps, "
                        "so the capture is planned without it")
        except (KtimeError, budget_clock.ToolFailure):
            other = None
        if other is not None and (other_resolved[0].warps == self.req.sel.warps
                                  or other_resolved[1] > resolved[1]):
            return other, other_resolved
        warnings[:] = saved
        self.timer["why"] = None
        return budget, resolved

    def _timer_planned(self, budget: dict) -> bool:
        kit = budget.get("kit")
        return not self.req.lifetime and kit is not None and kit.gt_entry is not None

    def _replan(self, n_plan: int, why: str) -> tuple:
        """(budget, resolved) without the entry timer, the warnings cut back to ``n_plan``."""
        del self.warnings[n_plan:]
        with stages.span("regplan"):
            budget = self.without_timer(why)
        self.tried.append(budget)
        self.warnings += budget["warnings"]
        return budget, self.resolve(budget)

    def _timer_narrowed(self, budget: dict, resolved) -> bool:
        """Did the size law narrow the captured warps on a record the timer's word grew?"""
        if resolved[0].warps == self.req.sel.warps:
            return False
        try:
            probe = self.resolve(budget, less=epi_mod.SLOT_ALIGN_WORDS, warns=[])
        except KtimeError:
            return False
        return probe[0].warps == self.req.sel.warps or probe[1] > resolved[1]

    def resolve(self, b: dict, less: int = 0, warns=None) -> tuple:
        """D11 size law: captured when the buffer fits, else counted. ``less`` probes the
        record without the entry timer's slot group."""
        ctx, req = self.ctx, self.req
        shards = b["final_shards"]
        max_words = max((s.words_per_warp for s in shards), default=META_WORDS) - less
        dual = req.dual is not None
        direct_size = (dict(_direct_size_of(shards, req.direct_log,
                                            exits=(0 if dual else len(ctx.facts.exit_rows)),
                                            exit_rows=len(ctx.facts.exit_rows),
                                            words_per_warp=max_words, dual_plan=dual,
                                            copy_exits=_copy_exits(ctx.facts, req.dual)),
                            log_k_asked=req.log_k_asked)
                       if req.direct else None)
        sr = next((s.smem_ring for s in shards if s.smem_ring is not None), None)
        return _resolve_warp_mode(req.sel, ctx.grid, ctx.block, ctx.arch, max_words,
                                  self.warnings if warns is None else warns,
                                  ring=sr is not None,
                                  global_ring_bytes=(sr.bytes if sr is not None and sr.is_global else 0),
                                  immediate=any(q.ring is not None for s in shards
                                                for q in s.planned),
                                  direct=req.direct, direct_log_k=req.log_k, dual=dual,
                                  direct_size=direct_size,
                                  # the buffers that run (a dropped duration shard holds no
                                  # share); the probe takes the timer's words off every one, or
                                  # it sizes by the timer's shares and can miss a replan that
                                  # keeps every warp
                                  shapes=[(max(4, w - 4 * less), r) for w, r in
                                          buffer_shapes(running_shards(shards, req.duration))])

    def without_timer(self, why: str) -> dict:
        """The whole search again with the entry timer off for ``why``."""
        self.timer["why"] = why
        del self.warnings[self.n_warn:]
        b = self.search()
        self.warnings.append("no entry timer (D5 THE ENTRY TIMER): " + why)
        return b

    def plan_under(self, grow: bool, prefer_r: bool = False, *, declared_regcount=None) -> dict:
        """One trial under the current entry timer state."""
        return plan_trial(self.ctx, grow, prefer_r, declared_regcount=declared_regcount,
                          timer_off=self.timer["why"])

    def finish(self, c: dict) -> dict:
        ctx, req = self.ctx, self.req
        out = shardplan._finish_budget(c, ctx.facts, req.sel, req.max_shards,
                                       selection=self.selection, loops=req.loops)
        if req.direct:
            _direct_latency(out, req, ctx.pristine_points, ctx.dropped_asked)
        if req.lifetime:
            lifetime.prepare_budget(out, ctx.facts, ctx.host)
        if req.counters:
            # D22: the wider record, before the size law (resolve) reads its words
            counters_mod.size_record(out, len(ctx.counter_points))
        # A request ending in counted mode: the kit's two extra registers are this candidate's
        # budget, so plan and build agree.
        if _ends_counted(req.sel, ctx.grid, ctx.block, ctx.arch, out, duration=req.duration):
            out["kit_strict"] = _counted_kit_check(out, arch=ctx.arch, desc_bank=ctx.desc_bank)
        return out

    def search(self) -> dict:
        """One walk of regsearch._pick_limited_budget over the declarations and home orders.
        Large searches fork; the walk keeps its order, early stop and reference rules."""
        ctx, req, facts = self.ctx, self.req, self.ctx.facts
        # An auto search tries R-first only where UR-first ran short. Once the UR-first answers
        # say which declarations those are, their R-first trials fork too, and the walk reads
        # each as it reaches it (so a deadline stops the walk as an in-line trial would).
        declarations = _register_candidates(facts.regcount, self.ceiling)
        tasks = [(d, pr) for d in declarations
                 for pr in self.orders if not (pr and self.r_first_when_short)]
        stages.progress("planning", f"register planning ({len(tasks)} trials)")
        off = self.timer["why"] is not None
        row_points = len(facts.texts) * len(ctx.pristine_points)

        def unspeculated(keys):
            return [t for t in keys if not self.spec_pool.has((*t, off))]
        trials = forks._plan_trials_parallel(
            self.plan_under, self.finish, ctx.analysis, unspeculated(tasks), facts.regcount,
            row_points=row_points)
        # The R-first trials to fork: not one the guard keeps for reuse (_et_trial_kept), whose
        # finished answer the walk takes at once.
        kept = self.timer["why"] is not None and ET_TRIAL_REUSE
        r_first_keys = unspeculated([
            (d, True) for d in declarations if _r_first_asked(trials.get((d, False)))
            and not (kept and (d, True, False) in self.et_trial)])

        def plan_under(grow, prefer_r, *, declared_regcount=None):
            key = (declared_regcount, prefer_r)
            if prefer_r and key not in trials:
                raw = r_first.get(key)
                if raw is not None:
                    trials[key] = pickle.loads(raw)
            return self._answer(trials, grow, prefer_r, declared_regcount)
        # a ceiling the setmaxnreg cap set cannot grow.
        cap = ctx.analysis.maxnreg.declaration_cap(facts.regcount)
        r_first = forks._SpecPool()
        try:
            if self.r_first_when_short and True in self.orders and trials:
                r_first = forks._trial_pool(self.plan_under, self.finish, ctx.analysis,
                                            r_first_keys, facts.regcount, row_points=row_points)
            return regsearch._pick_limited_budget(
                plan_under, facts.regcount, self.ceiling, arch=ctx.arch,
                desc_bank=ctx.desc_bank, warnings=self.warnings, finish=self._finish_once,
                no_growth_advice=cap is not None and self.ceiling >= cap,
                eligible_pids={q.pid for q in ctx.pristine_points}, orders=self.orders,
                r_first_when_short=self.r_first_when_short, register_mode=req.register_mode,
                max_registers=req.max_registers, block_threads=req.threads,
                declaration_cap=cap, waves=self.waves, remedy_follows=self._ring_follows)
        finally:
            r_first.close()

    def _ring_follows(self, mode: str, need: int) -> bool:
        """Whether the ring's cooperative proof lets the request take ``mode`` at ``need``
        registers, so the growth remedy may name it (item 3): a cooperative launch keeps
        the ring under 'lower-occupancy' only when num_sms proves its grid co-resides there
        (D14.1). A function with no point eligible for the ring runs as 'last', where the ring
        refuses nothing; like any loops='last' request, its growth is not checked to co-reside."""
        ctx, req = self.ctx, self.req
        if getattr(req, "loops", LOOP_LAST) not in RING_LOOP_MODES or not req.cooperative or mode != "lower-occupancy":
            return True
        if getattr(req, "ring_storage", RING_STORAGE_DEFAULT) == RING_STORAGE_GLOBAL:
            return True
        # the trial's own eligibility rule, on copies, since it notes the points it refuses;
        # advice only: if the rule fails here, the proof decides (the trial reports the failure)
        try:
            eligible = smemring._ring_points(copy.deepcopy(ctx.pristine_points), ctx.facts,
                                             ctx.branch_targets, [], {},
                                             sections=ctx.section_rows)
        except Exception:  # noqa: BLE001 - advice only, never a failure
            eligible = True
        if not eligible:
            return True
        return smemring.cooperative_ring_resides(
            ctx.arch, need, ctx.block, ctx.static_bytes, req.shmem, req.sel.warps, ctx.grid,
            req.num_sms, ctx.cluster)

    def _answer(self, trials: dict, grow: bool, prefer_r: bool, declared) -> dict:
        """A trial from the forked answers, the speculative ones, the guard's kept trial, or
        planned now. A candidate already computed skips the search's clock check."""
        rec = trials.get((declared, prefer_r)) or self._spec_record(declared, prefer_r, grow)
        if rec is not None:
            cand = self._take(rec, declared, grow)
            cand["_from_memo"] = True
            return cand
        kept = self._et_trial_kept(declared, prefer_r, grow)
        if kept is not None:
            return kept
        return self.plan_under(grow, prefer_r, declared_regcount=declared)

    def _take(self, rec: dict, declared, grow: bool) -> dict:
        """A trial planned in another process, with this process's liveness and its notes."""
        for note in rec.get("transient") or ():
            budget_clock.transient(RuntimeError(f"a forked trial noted {note}"))
        if "error" in rec:
            raise KtimeError(*rec["error"])
        cand = rec["candidate"]
        cand["lv"] = self.ctx.analysis.for_budget(grow=grow, declared_regcount=declared)
        return cand

    def _finish_once(self, c: dict) -> dict:
        if not c.pop("_prefinished", False):
            return self.finish(c)
        err = c.pop("_finish_error", None)
        if err is not None:
            raise KtimeError(*err)
        return c

    def trial(self, b: dict) -> dict:
        """The guard's comparison: ``b``'s declaration and home order, planned again under the
        current timer state and finished."""
        self.et_trial.clear()
        declared = b["lv"].budget_units.r_declared
        rec = self._spec_record(declared, b["prefer_r"], False)
        if rec is None:
            c = self.plan_under(False, b["prefer_r"], declared_regcount=declared)
            c.update(prefer_r=b["prefer_r"], grow=declared > self.ctx.facts.regcount)
            out = self.finish(c)
        else:
            out = self._finish_once(self._take(rec, declared, False))
        self.et_trial[(declared, b["prefer_r"], False)] = out
        return out

    def _et_trial_kept(self, declared, prefer_r, grow) -> Optional[dict]:
        c = self.et_trial.pop((declared, prefer_r, grow), None)
        if c is None or self.timer["why"] is None or not ET_TRIAL_REUSE:
            return None
        c["kit"] = dataclasses.replace(c["kit"], gt_entry_why=self.timer["why"])
        c["_prefinished"] = True
        return c

    def _speculate(self) -> None:
        """Plan the first trials of a big search in forked children, with and without the
        entry timer; the walk reads their answers as it reaches them."""
        ctx, req, facts = self.ctx, self.req, self.ctx.facts
        if os.environ.get("KTIME_PLAN_SPECULATE", "1").strip() == "0":
            return
        from rsi_core import speculate
        if not speculate.allowed():
            return  # the serve has no cores to spare for trials it may throw away (fair forks)
        if len(facts.texts) * len(ctx.pristine_points) < forks.SPECULATE_MIN_WORK:
            return  # small: forks cost more
        decls = _register_candidates(facts.regcount, self.ceiling)
        timer = not req.lifetime and entry_timer_choice(req.capture_mode, req.timebase)[0]
        keys = [(d, pr, off) for off in ((False, True) if timer else (False,))
                for d in decls for pr in self.orders]
        if len(keys) > forks.SPECULATE_MAX:
            return
        want = workflow._explicit_jobs(os.environ.get("KTIME_PLAN_JOBS"))
        if want > 0:  # the user's word, not capped
            jobs = min(want, len(keys))
        else:
            jobs = min(len(keys), max(1, min(8, workflow._cpu_count() // 3)))
            cap = forks._plan_children_cap(len(facts.texts))
            if cap is not None:
                jobs = min(jobs, cap)
        if jobs < 2:
            return
        # One trial per child, the first ``jobs`` in walk order, so the walk never waits on a
        # sibling's key; the rest are planned in line.
        keys = keys[:jobs]
        forks._prewarm_before_fork(ctx.arch)
        # each child asks the fork words again right at its fork: the gate may have closed meanwhile,
        # so the line names the children that started (a trial with none is planned in line)
        self.spec_pool.start(self._spec_trial, keys, len(keys), speculative=True)
        started = len(self.spec_pool.pids)
        if started:
            stages.progress("planning", f"register planning: {started} "
                            f"trials at once in {started} processes")

    def _spec_trial(self, key) -> dict:
        """A forked child's trial; the reader sets the real reason when the timer is off."""
        declared, prefer_r, timer_off = key
        self.timer["why"] = forks._SPEC_ET_WHY if timer_off else None
        return forks._finished_trial(self.plan_under, self.finish, declared, prefer_r,
                                     self.ctx.facts.regcount)

    def _spec_record(self, declared, prefer_r, grow) -> Optional[dict]:
        """A speculative answer for this key under the current timer state, or None."""
        if grow or declared is None:
            return None
        raw = self.spec_pool.get((declared, prefer_r, self.timer["why"] is not None))
        if raw is None:
            return None
        rec = pickle.loads(raw)
        if self.timer["why"] is not None and "candidate" in rec:
            # The child planned before the reason was known.
            cand = rec["candidate"]
            cand["kit"] = dataclasses.replace(cand["kit"], gt_entry_why=self.timer["why"])
        return rec


def _clock_words(budget: dict) -> tuple:
    """``(loop headers, words)``: the loops a plan clocks (D8 THE LOOP CLOCK) and the most words
    their clocks can add to one record, rounded up to a slot group (the record grows in
    groups; the replan's own record decides)."""
    shards = [sh for sh in budget["final_shards"] if not sh.duration]
    heads = sorted({lp.header for sh in shards for lp in (getattr(sh, "loops", ()) or ())})
    align = epi_mod.SLOT_ALIGN_WORDS
    most = max((sum(len(lp.words()) for lp in getattr(sh, "loops", ()) or ()) for sh in shards),
               default=0)
    return heads, -(-most // align) * align


def _direct_latency(budget: dict, req: PlanRequest, points: list, dropped=()) -> None:
    """D4.6 in direct capture (D17): the plan's ``selection.latency`` and one warning per wait
    whose producer stamp the plan could not hold (direct.latency_field, producer_warnings).
    ``points``: every point discovery found (TrialContext.pristine_points), since the budget's
    own list leaves out the points it could not home. ``dropped``: the waits an earlier round's
    degrade dropped whole whose producer the mode asks (TrialContext.dropped_asked)."""
    from .. import direct as direct_mod
    shards = [sh for sh in budget["final_shards"] if not sh.duration]
    planned = [q for sh in shards for q in sh.planned]
    budget["warnings"].extend(direct_mod.producer_warnings(planned))
    # Why each point the plan left out is not timed (T10'): the budget's left_out, then the
    # shard plan's own.
    untimed = {r["pid"]: r.get("why") for r in budget.get("left_out") or ()}
    for sh in shards:
        for r in getattr(getattr(sh.allocation, "direct", None), "not_timed", None) or ():
            untimed.setdefault(r.get("pid"), r.get("why"))
    field = direct_mod.latency_field(
        points, planned,
        requested=req.latency_asked if req.latency_asked is not None else LATENCY_DEFAULT,
        kept=req.latency_kept, untimed=untimed, dropped=dropped)
    if field is not None:
        budget["selection"]["latency"] = field


def _head(exc: KtimeError) -> str:
    """A refusal's code and first sentence, for an entry-timer reason."""
    return f"{exc.code}: {str(exc).split('. ')[0][:160]}"


def _assemble(ctx: TrialContext, search: _Search, budget: dict, resolved, warnings: List[str],
              **record) -> InstrumentationPlan:
    """The plan of the winning budget; refuses a capture that would measure only entry and
    exit here, not after a build and a launch."""
    req, facts = ctx.req, ctx.facts
    pristine_points = ctx.pristine_points
    if req.lifetime:
        pristine_points = [q.point for q in budget["final_shards"][0].planned]
    if budget["search"]["complete"]:
        budget_clock.left()
    # D21: a plan whose drain was refused records what it built, no drain
    request = req.record(drained=any(sh.smem_ring is not None and sh.smem_ring.drain is not None
                                     for sh in budget["final_shards"]))
    sel, warp_slots, table_words = resolved
    for sh in budget["final_shards"]:
        sr = getattr(sh, "smem_ring", None)
        if sr is not None and sr.is_global:
            if sel.warps.counted:
                raise KtimeError(
                    "ktime_selection",
                    "global-memory rings write directly during kernel execution and cannot use "
                    "counted warp filters (which allocate slots in exit-arrival order). Fix: use "
                    "warps.ctas / warps.warp_in_cta or ring_storage='smem'",
                    {"option": "ring_storage", "value": "global"})
            sr.records_end_bytes = slot0_offset(table_words) + 4 * int(sh.words_per_warp) * int(warp_slots)
            sr.discard_ring = bool(
                sel.warps.ctas is not None or sel.warps.warp_in_cta is not None
                or sel.warps.tail_ctas is not None or sel.warps.ranges)
            if sr.discard_ring and sr.entry_up is None:
                raise KtimeError(
                    "ktime_ring_budget",
                    "the global ring needs a free uniform predicate (UP) at kernel entry "
                    "to route filtered warps to the discard slot",
                    {"option": "ring_storage", "value": "global"})
    if req.lifetime:
        lifetime.validate_warps(ctx.grid, ctx.block, sel.warps, req.num_sms)
    if req.counters:
        # D22: each counted point's registers, UR, scoreboard and the area in shared memory, on
        # the winning budget; refuses by name before any build
        cp = counters_mod.plan_counters(ctx, budget, reuse_successors(facts),
                                        landing_from(facts))
        warnings.extend(counters_mod.lane_varying_notes(cp))
    # Check the selected points: the budget drops unhomable ones from its own list.
    blocked = None
    if req.capture_mode == "detailed" and budget["left_out"]:
        blocked = regsearch._budget_blockers(
            budget, pristine_points, budget["left_out"], arch=ctx.arch, loops=req.loops,
            register_mode=req.register_mode, max_registers=req.max_registers,
            regcount=facts.regcount, ceiling=search.ceiling, waves=search.waves,
            # a setmaxnreg cap, or a block that cannot declare more: no growth to advise
            growth_capped=(ctx.analysis.maxnreg.declaration_cap(facts.regcount) is not None
                           or not _growth_launchable(search.ceiling, req.threads, ctx.arch)))
    nothing = preflight_mod.no_measurable(
        pristine_points, _planned_ids(budget["final_shards"]), budget["left_out"],
        "detailed" if req.direct else req.capture_mode, req.loops,
        ring_here=ring_plans_on(ctx.arch), blocked=blocked)
    if nothing is not None:
        raise nothing
    lost = [r for r in budget["left_out"] if r.get("kind") == "entry"]
    if lost and req.capture_mode == "detailed":
        # merge reads every word relative to the entry stamp, so a capture without it
        # reports nothing (k_loop on sm_80 at 10 registers: no point on any of 8 warps).
        raise KtimeError("ktime_no_budget",
                         f"the entry point has no register home, and every stamp is measured "
                         f"from it: {lost[0]['why']}. Fix: a higher max_registers or "
                         f"register_mode", {"left_out": lost})
    if blocked is not None and blocked.get("search"):
        # Some points measured, the rest left out: say once what kept the knobs from homing them.
        warnings.append("left-out points: " + blocked["why"]
                        + (f" Fix: {blocked['fix']}." if blocked.get("fix") else ""))
    if not req.direct:
        # item 2: the totals an immediate ring drops (direct says its own, D17)
        warnings.extend(shardplan.immediate_latency_warning(budget["points"],
                                                            budget["final_shards"], facts,
                                                            req.latency))
    return InstrumentationPlan(arch=ctx.arch, function=ctx.function, grid=tuple(ctx.grid),
                               block=tuple(ctx.block), facts=facts, points=budget["points"],
                               all_points=pristine_points, shards=budget["final_shards"],
                               budget=budget, warnings=dedupe_warnings(warnings),
                               selection=budget["selection"], selection_policy=sel,
                               warp_slots=warp_slots, request=request, table_words=table_words,
                               waves=search.waves, **record)


def function_liveness(cubin: bytes, function: str, arch: str, facts, warnings=None, *,
                      exit_rows=None, call_regions=None):
    """The function's register liveness, every setmaxnreg ceiling marked busy in it,
    from the pristine-function cache when possible: the planner's, and the one hang capture's
    per-site kit reads. ``warnings`` takes the reuse-port notes. ``exit_rows`` and
    ``call_regions`` come only from a block range's timed copy (D20); without them the inputs,
    and so the cache digest, are every other plan's."""
    inputs = dict(
        texts=facts.texts, addrs=facts.addrs, arch=arch, regcount=facts.regcount,
        function=function, his=facts.his, branch_targets=facts.branch_target_rows(),
        reuse_ports=named_ports(facts, warnings), reuse_succ=reuse_successors(facts),
        abi_calls=tuple(getattr(facts, "syscalls", None) or ()),
        ics=getattr(facts, "ics", None), labels=getattr(facts, "labels", None),
        indirect_targets=getattr(facts, "brx_targets", None) or None)
    if exit_rows is not None:
        inputs["exit_rows"] = tuple(exit_rows)
    if call_regions is not None:
        inputs["call_regions"] = call_regions
    # D13: the registers a CALL's return address may sit in, busy where it is live.
    # Only a function with a local CALL has any, so every other plan keeps its cache digest.
    holds = retaddr_proofs(facts)
    if holds:
        inputs["return_holds"] = tuple(holds)
    return _pristine_analysis(cubin, function, arch, inputs)


def _pristine_analysis(cubin: bytes, function: str, arch: str, inputs: dict):
    """``liveness.FunctionLiveness(**inputs)``, from the pristine-function cache when possible."""
    def build():
        return liveness_mod.FunctionLiveness(**inputs)
    if pristine_cache.cache_dir() is None:
        return build()
    try:
        digest = pristine_cache.inputs_digest(inputs)
    except Exception:  # noqa: BLE001 - no key, no cache
        return build()
    mat = pristine_cache.material(cubin, function, arch, "analysis", {"inputs": digest})
    got = pristine_cache.load(mat)
    if got is not None:
        return got
    analysis = build()
    if mat is not None:
        pristine_cache.store(mat, analysis.snapshot_state())
    return analysis


def _pristine_census(cubin: bytes, function: str, arch: str, facts) -> dict:
    """``pristine.census(facts)``, cached only when complete and JSON round-trip safe."""
    state = {}

    def compute():
        got, state["complete"] = pristine_mod.census_complete(facts)
        return got

    def keepable(got) -> bool:
        try:
            return (state.get("complete", False) and json.loads(json.dumps(got)) == got)
        except (TypeError, ValueError):
            return False
    if pristine_cache.cache_dir() is None:
        return compute()
    try:
        digest = pristine_cache.census_digest(facts)
    except Exception:  # noqa: BLE001 - no key, no cache
        return compute()
    return pristine_cache.cached(cubin, function, arch, "census", compute, complete=keepable,
                                 extra={"facts": digest})


def _default_shapes(points, facts, wait_shape: str) -> None:
    """THE DEFAULT SHAPE (D4.4): ``auto`` brackets every scoreboard wait,
    cheapest by construction and measured (k_ldg 35 vs 65 paid cycles), and moves the wait only
    where there is no post slot; mbarrier and BAR waits are always brackets (D9)."""
    bt = facts.branch_target_rows()
    for p in points:
        if p.kind in ("mbar_wait", "bar"):
            p.shape = "bracket"
        elif p.kind == "sb_wait" and wait_shape != "auto":
            p.shape = wait_shape
        elif p.kind == "sb_wait":
            x = p.row
            no_post = (emit_mod._root(facts.texts[x]) in emit_mod.CF_ROOTS
                       or x + 1 >= len(facts.texts) or (x + 1) in bt)
            p.shape = "waitmove" if no_post else "bracket"


def prewarm(arch: Optional[str] = None) -> Dict[str, object]:
    """Pay the planning phase's lazy loads now, so the first ktime on a warm serve worker does
    not (0.47 s of a 0.69 s cold build). -> ``{step: seconds or error text}``; never raises."""
    out: Dict[str, object] = {}

    def _step(name, fn):
        t0 = time.perf_counter()
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 - reported
            out[name] = f"{type(exc).__name__}: {exc}"[:200]
        else:
            out[name] = round(time.perf_counter() - t0, 3)

    def _modules():
        from .. import (attribute, classes, epilogue, lifetime, merge,  # noqa: F401
                       report, runner, select, shard, timebase, wire)

    _step("modules", _modules)
    _step("regflow", lambda: _rfe.stall_mods())
    if arch:
        _step("rw_tiers", lambda: _rfe.load_rw_tiers(arch))
        _step("reuse_ports", lambda: schema_ports(arch, [0]))
        _step("direct_ur", lambda: direct_ur_capture(arch))
    return out
