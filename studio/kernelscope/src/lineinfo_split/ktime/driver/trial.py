"""One register trial (D7): the exit kit, the loop registers and every point's home under one
register declaration and one home order.

The search in planner.py runs a trial per (declaration, home order), in line or in a forked
child, and finishes its pick with shardplan._finish_budget. `plan_trial` returns the candidate
dict that shardplan, regsearch, exitkit, lifetime and builder read: its keys are a contract.
A trial starts from its own copy of the points, so a discarded trial cannot change a winner.
"""
from __future__ import annotations

import copy
import dataclasses
import functools
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ... import operation_budget as budget_clock
from .. import direct as direct_mod
from .. import epilogue as epi_mod
from .. import regplan as regplan_mod
from .. import spell as spell_mod
from ..preflight import loop_points
from ..model import (FILE_HEADER, LOOP_IMMEDIATE, LOOP_LAST, LOOP_RING, LOOP_RING_EARLY,
                     RING_LOOP_MODES, RING_POLICY_EARLY, RING_POLICY_EARLY_RECENT,
                     RING_SCOPE_ALL, RING_STORAGE_GLOBAL, META_WORDS, KtimeError,
                     SmemRingPlan, row_ref, scoreboarded, stg_store, ring_plans_on,
                     global_ring_plans_on)
from . import loopmodes, ringdrain, smemring
from .cfgfacts import lane_split_rows
from .exitkit import (KEEP_LEFTOVER_MAX, FinalStores, _desc_store_kit, _epilogue_kit,
                      entry_timer_choice)
from .forks import _planner_refusal
from .records import RING_OFF_NOTE
from .regsearch import _shards_of
from .request import PlanRequest
from .shardplan import (_direct_register_plan, _force_pids, _lend_pids, _named, _shard_units,
                        _unhomable)


@dataclass
class TrialContext:
    """What every trial of one plan reads: the request and the analysed function."""
    req: PlanRequest
    function: str
    arch: str
    grid: Any
    block: Any
    facts: Any  # plan.FunctionFacts
    section_rows: Any
    analysis: Any  # liveness.FunctionLiveness
    pristine_points: list
    exit_rows: list
    branch_targets: Any
    host: int
    desc_bank: Any
    uniform: Dict[int, bool]  # EXIT row -> warp-uniform (D5)
    # counted EXIT row that is a branch target -> {row a site goes in front of: the guards its
    # ballot reads}: its own site first (in front of itself or the BSYNC it sits behind),
    # then a copy in front of each edge that would skip it (C8; cfgfacts._site_copies)
    exit_copies: Dict[int, Dict[int, tuple]]
    final: FinalStores
    direct_ur: bool
    static_bytes: int
    cluster: Any
    # D19 THE SPILL: the function's frame and keep-outs (shardplan.spill_facts_of), direct only.
    spill: Any = None
    spill_on: bool = False
    # D8 THE LOOP CLOCK: why the search plans no loop clock (its words cost the capture), or None.
    clocks_off: Optional[str] = None
    # D17: the waits an earlier round's degrade dropped whole whose producer the latency mode
    # asks (PointPlan.dropped_asked), which selection.latency lists.
    dropped_asked: tuple = ()
    # D22 capture_mode "counters": the decoded points it counts, which the register trials never
    # see (they plan the lifetime record's entry and exit), and the records of the points the
    # request reaches that it does not count (counters.not_counted).
    counter_points: tuple = ()
    counter_not_counted: tuple = ()

    @property
    def counted(self) -> bool:
        """D5: one non-uniform EXIT makes every site count the lanes leaving."""
        return not all(self.uniform.values())

    def register_plan(self, pts, *, grow, prefer_r, bound_units=(), declared_regcount=None,
                      beside=False, leftover_only=False, **options):
        """Homes for ``pts`` (exit points excluded: the shared exit block stores their stamps).
        ``beside`` (not direct): ``q -> the homes for pts + [q]`` (regplan.plans_beside).
        ``leftover_only`` (not with ``beside``): only the plan's leftover (regplan.leftover_of)."""
        budget_clock.left()
        units = tuple(bound_units)
        homed = [q for q in pts if q.kind != "exit"]
        lv = self.analysis.for_budget(grow=grow, bound_units=units,
                                      declared_regcount=declared_regcount)
        req, facts = self.req, self.facts
        if req.direct:
            rp = _direct_register_plan(homed, lv, facts, arch=self.arch, grid=self.grid,
                                       block=self.block, warps=req.sel.warps,
                                       bound_units=units, function=self.function,
                                       desc_bank=self.desc_bank, log_k=req.log_k,
                                       log_why=req.log_why, log_overflow=req.log_overflow,
                                       dual=req.dual is not None, spill=self.spill,
                                       spill_on=self.spill_on)
            return rp.leftover if leftover_only else rp
        # The call-aware graph: the planner reads dominance off its union with regflow's.
        cfg = facts.cfg_calls if facts.cfg_calls is not None else facts.cfg
        rows = self.__dict__.get("_rows")
        if rows is None:  # immutable, so the analysis compares them with its rows once a plan
            rows = self.__dict__["_rows"] = (tuple(facts.texts), tuple(facts.addrs),
                                             tuple(facts.his))
        planner = (regplan_mod.plans_beside if beside
                   else regplan_mod.leftover_of if leftover_only else regplan_mod.plan_registers)
        return planner(
            *rows, arch=self.arch, regcount=facts.regcount,
            cfg=cfg, points=homed, function=self.function, bound_units=units, grow=grow,
            prefer_r=prefer_r, declared_regcount=declared_regcount, direct_ur=self.direct_ur,
            homes=req.homes, liveness=lv, **options)


@dataclass
class _LoopRegisters:
    """The registers of the loop modes (D8 immediate rings and THE LOOP CLOCK, D14 smem ring)."""
    loop_clocks: Dict[int, Any] = field(default_factory=dict)
    ring_regs: Dict[int, Any] = field(default_factory=dict)
    ring_kit: Optional[epi_mod.EpilogueKit] = None
    ring_cand: Dict[int, Any] = field(default_factory=dict)
    ring_denied: Dict[int, str] = field(default_factory=dict)
    ring_state: dict = field(default_factory=lambda: {"denied": {}, "why": None, "eligible": 0})
    word_cap: Optional[int] = None
    smem_ring: Optional[SmemRingPlan] = None
    ring_homes: Dict[int, tuple] = field(default_factory=dict)
    ring_prod: Dict[int, tuple] = field(default_factory=dict)
    units: Tuple[str, ...] = ()  # names every shard keeps off its homes
    # D8: loops that took no clock, or gave it back, for want of registers. The entry timer's
    # guard replans without the timer for any of them (clock_lost); the search does not stop
    # early on those a larger declaration may supply, which holds no more URs (clock_short).
    clock_lost: List[int] = field(default_factory=list)
    clock_short: List[int] = field(default_factory=list)


def plan_trial(ctx: TrialContext, grow: bool, prefer_r: bool = False, *,
               declared_regcount=None, timer_off: Optional[str] = None) -> dict:
    """One trial behind one guard (D13): a crashed trial answers with a coded refusal, never a
    bare exception (an HTTP 500 on the serve). ``timer_off``: why the entry timer is off."""
    try:
        return _plan_trial(ctx, grow, prefer_r, declared_regcount, timer_off)
    except (KtimeError, budget_clock.ToolFailure):
        raise
    except Exception as exc:  # noqa: BLE001 - coded, named
        budget_clock.transient_if_box(exc)   # the search would skip a candidate a retry may keep
        raise _planner_refusal(exc, ctx.function, ctx.req.loops,
                               int(declared_regcount or ctx.facts.regcount), prefer_r) from exc


def _plan_trial(ctx: TrialContext, grow: bool, prefer_r: bool, declared: Optional[int],
                timer_off: Optional[str]) -> dict:
    """One trial. THE BORROWED RING (D8) must never cost a trial a ring: where the loop
    registers were seated again as borrowed rings (``lend["today"]``: the rings the seating of
    today gave), and the full plan then holds fewer rings than that seating gave, or refuses,
    the trial is planned again with that seating, and the plan with more rings stands (the
    seating of today on a tie)."""
    lend: dict = {}
    try:
        out = _plan_trial_once(ctx, grow, prefer_r, declared, timer_off, lend)
    except KtimeError as exc:
        if type(exc) is not KtimeError or not lend.get("today"):
            raise
        return _plan_trial_once(ctx, grow, prefer_r, declared, timer_off, None)
    if lend.get("today") and lend["today"] > len(out["rp_all"].immediate):
        try:
            again = _plan_trial_once(ctx, grow, prefer_r, declared, timer_off, None)
        except KtimeError as exc:
            if type(exc) is not KtimeError:
                raise
            return out
        if len(again["rp_all"].immediate) >= len(out["rp_all"].immediate):
            return again
    return out


def _plan_trial_once(ctx: TrialContext, grow: bool, prefer_r: bool, declared: Optional[int],
                     timer_off: Optional[str], lend: Optional[dict], capacity_only: bool = False):
    """The base kit, the loop registers and the capacity plan under one register budget (D7)
    and one home order (D5), plus the verdict on points left out. ``lend``: None plans the
    loop registers as before THE BORROWED RING; a dict lets them be borrowed rings and takes
    ``today`` when they are (loopmodes._ring_registers). ``capacity_only``: :func:`capacity_plan`."""
    w: List[str] = []
    points = copy.deepcopy(ctx.pristine_points)
    # Reserve the exit kit first, or a small kernel's planner hands every register to a home.
    lv = ctx.analysis.for_budget(grow=grow, declared_regcount=declared)
    kit, free_at_exits = _exit_kit(ctx, lv, w, timer_off)
    exit_units, kit_units = _kit_units(kit, ctx.facts.arch)
    loops = _loop_registers(ctx, lv, points, kit, kit_units, w, declared, exit_units, lend)
    kit_units += loops.units
    register_plan = functools.partial(
        ctx.register_plan, declared_regcount=declared, ring_homes=loops.ring_homes,
        ring_prod=loops.ring_prod)

    def bound(pids):
        return _shard_units(kit_units, pids, loops.ring_regs, loops.loop_clocks)

    def plan(pts, units, pids, beside=False, leftover_only=False):
        return register_plan(pts, exit_units=units, grow=grow, prefer_r=prefer_r,
                             bound_units=bound(pids), immediate_pids=_force_pids(loops.ring_regs),
                             lend_pids=_lend_pids(loops.ring_regs),
                             beside=beside, leftover_only=leftover_only)

    def every_forced(pts, units):
        # The full plan holds every loop's clock too: the first shard reuses it when it fits.
        return plan(pts, units, set(loops.ring_regs)
                    | {pid for lc in loops.loop_clocks.values() for pid in lc.pids})

    def own_points(pts, units, leftover_only=False):
        # The same forced modes as the shard plans, or a fitting point reads as unhomable.
        return plan(pts, units, {q.pid for q in pts}, leftover_only=leftover_only)

    beside_anchors: Dict[tuple, Any] = {}

    def leftover_alone(pts, units):
        # The leftover of own_points for the last point beside the anchors before it, which is
        # all its callers read. _unhomable asks thousands, so the anchors are placed once per
        # (anchors, units, bound units), not once per point (regplan.plans_beside). A direct
        # plan has no such planner.
        q, pids = pts[-1], {p.pid for p in pts}
        if ctx.req.direct or q.kind == "exit":
            return own_points(pts, units, leftover_only=True)
        key = (tuple(p.pid for p in pts[:-1]), units, bound(pids))
        if key not in beside_anchors:
            beside_anchors[key] = plan(pts[:-1], units, pids, beside=True)
        return beside_anchors[key](q, leftover_only=True)

    rp_all = _anchor_term(ctx, points, loops, functools.partial(every_forced, units=exit_units),
                          w)
    rp_all = _keep_loop_clocks(points, loops, rp_all,
                               functools.partial(every_forced, units=exit_units),
                               functools.partial(leftover_alone, units=exit_units), w)
    exit_units, rp_all = _keep_timer_units(kit, points, exit_units, rp_all, every_forced,
                                           leftover_alone)
    if capacity_only:
        return points, rp_all
    if not any(f"R{u}" in exit_units for u in kit.r_keep):
        kit = dataclasses.replace(kit, r_keep=())
    # Ring notes go on in _finish_budget, once the final shards say which points have a ring.
    # A homeless point that still fails alone leaves the point set with one warning, instead
    # of failing in every shard.
    homeless = [lo.pid for lo in rp_all.leftover if lo.reason == "no_home"]
    by_pid = {p.pid: p for p in points}
    unhomable = (_unhomable(points, [pid for pid in homeless if pid in by_pid],
                            functools.partial(leftover_alone, units=exit_units), w)
                 if homeless else {})
    req = ctx.req
    return dict(lv=lv, kit=kit, free=free_at_exits, homes=req.homes, direct=req.direct,
                final_stores=ctx.final, uniform=ctx.uniform, exit_copies=ctx.exit_copies,
                timebase=req.timebase,
                # every shard's record carries the entry timer's word
                entry_timer=kit.gt_entry is not None and not req.lifetime,
                points=points, register_plan=register_plan,
                exit_units=exit_units, kit_units=kit_units,
                ring_regs=loops.ring_regs, ring_kit=loops.ring_kit, ring_cand=loops.ring_cand,
                ring_denied=loops.ring_denied, word_cap=loops.word_cap,
                ring_state=loops.ring_state, smem_ring=loops.smem_ring,
                loop_clocks=loops.loop_clocks, clock_short=len(loops.clock_short),
                clock_lost=len(loops.clock_lost),
                ring_mode=req.loops in RING_LOOP_MODES, rp_all=rp_all, warnings=w,
                notes=[q.note for q in points], anchors=[q.anchor for q in points],
                unhomable=unhomable,
                shards=_shards_of(points, rp_all, unhomable,
                                  functools.partial(own_points, units=exit_units,
                                                    leftover_only=True),
                                  functools.partial(leftover_alone, units=exit_units)))


def capacity_plan(ctx: TrialContext, declared: int) -> tuple:
    """``(points, register plan)`` of a trial at the declaration ``declared``, without its verdict
    on each point left out and its count of shards, which take most of its time: the homes one
    build has beside the exit block's and the loop clocks' registers (``modepick``)."""
    return _plan_trial_once(ctx, declared > ctx.facts.regcount, False, declared, None, {},
                            capacity_only=True)


def _exit_kit(ctx: TrialContext, lv, w: List[str], timer_off: Optional[str]) -> tuple:
    """(kit, free at the exits): the exit block's registers, held from every home (D5)."""
    req = ctx.req
    want_et, et_why = entry_timer_choice(req.capture_mode, req.timebase)
    if want_et and timer_off is not None:
        want_et, et_why = False, timer_off
    dual = req.dual is not None
    kit, free_at_exits = _epilogue_kit(
        lv, ctx.facts, ctx.exit_rows, ctx.host, w, counted=ctx.counted, copies=ctx.exit_copies,
        final=ctx.final, timer=(req.timebase == "on"), ranked=bool(req.sel.warps.counted),
        entry_timer=want_et or dual,
        # D18: the lifetime tail needs both
        entry_timer_required=req.lifetime or dual, entry_clock=dual,
        entry_timer_prefer_r=not req.lifetime and scoreboarded("R2UR", ctx.arch),
        block_threads=req.threads)
    if et_why is not None:
        kit = dataclasses.replace(kit, gt_entry_why=et_why)
    return _desc_store_kit(kit, ctx.arch, ctx.desc_bank), free_at_exits


def _kit_units(kit, arch: str) -> tuple:
    """(exit units, kit units). The address pair, scratch and any fixed clock R are exit units.
    Couriers may pass through. Homes may not. Kept temporaries join them when they cost
    no point (_keep_timer_units)."""
    exit_units = (f"R{kit.r_addr}", f"R{kit.r_addr + 1}", f"R{kit.r_tmp}")
    if kit.r_exit_clock is not None:
        exit_units += (f"R{kit.r_exit_clock}",)
    kit_units = (f"UR{kit.ur_base}", f"UR{kit.ur_base + 1}", f"UR{kit.ur_exit}",
                 f"UR{kit.ur_t}", f"UR{kit.ur_one}")
    if kit.ur_clk is not None:
        kit_units += (f"UR{kit.ur_clk}",)
    if kit.up is not None:
        kit_units += ((f"UP{kit.up}" if spell_mod.has_uniform_branch(arch) and not kit.vote_p
                       else f"P{kit.up}"),)
    for p in sorted({p for _row, p in kit.p_join}):   # C8: the sites' join Ps
        if f"P{p}" not in kit_units:   # (it may be the vote's)
            kit_units += (f"P{p}",)
    if kit.ur_rem is not None and kit.ur_rem not in (kit.ur_clk, kit.ur_one):
        kit_units += (f"UR{kit.ur_rem}",)
    if kit.ur_save is not None:   # the reported case: every guarded site writes it
        kit_units += (f"UR{kit.ur_save}",)
    if kit.r_save is not None:    # the reported case: every counting site writes it
        kit_units += (f"R{kit.r_save}",)
    if kit.gt_entry is not None:
        kit_units += (kit.gt_entry,)
    if kit.ur_clk_entry is not None:
        kit_units += (f"UR{kit.ur_clk_entry}",)
    return exit_units, kit_units


def _loop_registers(ctx: TrialContext, lv, points, kit, kit_units: tuple, w: List[str],
                    declared: Optional[int], exit_units: tuple,
                    lend: Optional[dict] = None) -> _LoopRegisters:
    """The loop mode's registers: each loop's start clock and counter (D8 THE LOOP CLOCK,
    ``last``), the shared-memory ring (D14), or one register ring per point (D8 immediate)."""
    req, facts, branch_targets = ctx.req, ctx.facts, ctx.branch_targets
    out = _LoopRegisters()
    has_loop = any(q.loop_header is not None for q in points)
    # A direct capture with a firing log keeps none: its log holds the loops' own firings (D17).
    if has_loop and req.loops == LOOP_LAST and not req.direct_log \
            and req.capture_mode in ("detailed", "direct"):
        # Never a refusal: a loop that cannot keep both registers records neither, and the
        # clocks outrank the points (_keep_loop_clocks). With the clocks off
        # (the planner's clockless replan) each loop still says why it has none.
        # Never the exit block's own registers: its address pair, scratch and kept temporaries.
        used = set(kit_units) | set(exit_units) | {f"R{u}" for u in kit.r_keep}
        split_rows = frozenset()
        if req.direct:
            used |= direct_mod.record_names(lv, kit_units, arch=ctx.arch, grid=ctx.grid,
                                            block=ctx.block)
            split_rows = lane_split_rows(facts, lv, ctx.block)
        out.loop_clocks = loopmodes._loop_clocks(
            points, facts, lv, used, w, direct_ur=ctx.direct_ur,
            sections=ctx.section_rows, off=ctx.clocks_off, short=out.clock_short,
            lost=out.clock_lost, borrow=req.direct, split_rows=split_rows)
    if req.loops in RING_LOOP_MODES and not has_loop and req.ring_scope != RING_SCOPE_ALL:
        # Decided before the ring plan, so none of its refusals fires for a function with
        # nothing to record (k_ldg). With ring_scope='all', points outside loops still enter.
        w.append(RING_OFF_NOTE)
    elif req.loops in RING_LOOP_MODES:
        _plan_smem_ring(ctx, lv, points, kit, kit_units, w, declared, out)
    if has_loop and req.loops == LOOP_IMMEDIATE:
        out.ring_state["offer"] = smemring._ring_offer(
            lv, facts, points, branch_targets, sections=ctx.section_rows,
            plan_kw=_smem_ring_kw(ctx, kit, kit_units + out.units, declared))
    if req.loops == LOOP_IMMEDIATE:
        _plan_immediate_rings(ctx, lv, points, kit, kit_units + out.units, w, out, lend)
    return out


def _smem_ring_kw(ctx: TrialContext, kit, units: tuple, declared: Optional[int]) -> dict:
    req = ctx.req
    loops = getattr(req, "loops", LOOP_RING)
    storage = getattr(req, "ring_storage", "smem")
    scope = getattr(req, "ring_scope", "loops")
    policy = (RING_POLICY_EARLY if loops == LOOP_RING_EARLY else RING_POLICY_EARLY_RECENT)
    drain = ringdrain.resolve(req.ring_drain)
    if drain and (storage == RING_STORAGE_GLOBAL or loops == LOOP_RING_EARLY):
        drain = False
    return dict(arch=ctx.arch, block=ctx.block, shmem=req.shmem, ring_bytes=req.ring_bytes,
                ring_cap=getattr(req, "ring_cap", None), static_bytes=ctx.static_bytes,
                regcount=(declared or ctx.facts.regcount), register_mode=req.register_mode,
                used=set(units), kit_sb=kit.sb, cluster=ctx.cluster,
                cooperative=req.cooperative, grid=ctx.grid, num_sms=req.num_sms,
                warp_filter=req.sel.warps, drain=drain,
                drain_refused=req.ring_drain_refused,
                policy=policy,
                ring_storage=storage,
                ring_scope=scope,
                # D20: under a block range the ring's entry setup goes before the copy's entry
                # NOP, where the emitter's entry_row is
                entry_row=(0 if req.timed_copy is None else int(req.timed_copy["timed_rows"][0])))


def _plan_smem_ring(ctx: TrialContext, lv, points, kit, kit_units: tuple, w: List[str],
                    declared: Optional[int], out: _LoopRegisters) -> None:
    """D14: every firing into a shared-memory or global-memory ring per warp."""
    req = ctx.req
    non_anchor = [p for p in points if p.kind not in ("entry", "exit")]
    n_ring_pts = (len(non_anchor) if req.ring_scope == RING_SCOPE_ALL
                  else len(loop_points(points)))
    if req.ring_drain and (req.ring_storage == RING_STORAGE_GLOBAL or req.loops == LOOP_RING_EARLY):
        why_no_drain = ("global-memory rings write straight to global memory without copying"
                        if req.ring_storage == RING_STORAGE_GLOBAL
                        else "loops='early' keeps initial batches without draining")
        w.append(f"ring_drain disabled: {why_no_drain}")
    out.ring_state = {"denied": {}, "why": None, "eligible": 0,
                      "register_mode": req.register_mode, "max_registers": req.max_registers,
                      "block_threads": int(math.prod((tuple(ctx.block) + (1, 1, 1))[:3])),
                      "arch": ctx.arch, "declared": int(declared or ctx.facts.regcount),
                      # a cooperative launch is offered a mode that lowers its residency only
                      # when the plan proves its grid still co-resides (cooperative_resides)
                      "cooperative": bool(req.cooperative),
                      "ring_storage": req.ring_storage,
                      "ring_scope": req.ring_scope,
                      # before the budget drops any: the final shards know only survivors
                      # an EXIT inside a loop is no loop point: no loop mode records it
                      "loop_points": n_ring_pts}
    elig = smemring._ring_points(points, ctx.facts, ctx.branch_targets, w,
                                 out.ring_state["denied"], sections=ctx.section_rows,
                                 ring_scope=req.ring_scope)
    out.ring_state["eligible"] = len(elig)
    if req.ring_scope == RING_SCOPE_ALL and not n_ring_pts:
        w.append("ring: no timed point outside entry and exit; nothing to record")
        return
    out.smem_ring = smemring._smem_ring_plan(lv, ctx.facts, elig, warnings=w,
                                             state=out.ring_state,
                                             **_smem_ring_kw(ctx, kit, kit_units, declared))
    if out.smem_ring is not None:
        out.ring_homes.update(smemring._ring_homes_of(out.smem_ring))
        out.ring_prod.update(smemring._ring_prod_of(out.smem_ring))
        out.units += out.smem_ring.unit_names()


def _plan_immediate_rings(ctx: TrialContext, lv, points, kit, kit_units: tuple, w: List[str],
                          out: _LoopRegisters, lend: Optional[dict] = None) -> None:
    """D8 immediate: one ring of UR words per loop point, under the record's word budget."""
    # runner owns the read-back budget seam (tests patch it there); it imports the run path.
    from .. import runner
    facts = ctx.facts
    out.ring_cand = cand = loopmodes._immediate_candidates(
        points, facts, ctx.branch_targets, kit.sb, w, out.ring_denied,
        sections=ctx.section_rows)
    if stg_store(facts.arch):
        loopmodes.stg_store_candidates(lv, points, cand, w, out.ring_denied)
    # THE BUFFER TERM of the ring budget (D8): the most words one warp's record may take under
    # the read-back budget. Before shards exist, rings are taken against the cap minus meta,
    # exit and block words and the anchors' stamps; charging every point refused rings that fit.
    out.word_cap = ((runner.readback_budget_bytes() - FILE_HEADER)
                    // (4 * max(1, ctx.req.warp_slots)))
    anchor_words = sum((2 if p.shape != "single" else 1) for p in points
                       if p.anchor or p.kind in ("entry", "exit"))
    pairs = frozenset(p.pid for p in points if p.pid in cand and p.shape != "single"
                      and not cand[p.pid].post_only)
    entry_timer_word = 1 if kit.gt_entry is not None else 0  # D5 THE ENTRY TIMER
    # D8 THE ENTRY SCRATCH: only in planner._plan_once's retry of a request whose first
    # plan refused its rings for the registers' sake may the setup take units merely dead at the
    # entry row
    scratch_holds = loopmodes.entry_scratch_holds(facts.arch, ctx.req.timed_copy)
    entry = (loopmodes.entry_scratch(lv, set(kit_units)) if ctx.req.entry_scratch
             and scratch_holds else None)
    if lend is not None:
        # THE BORROWED RING (D8): the candidates whose firing may borrow its registers, the
        # entry scratch for their setup wherever its proof holds (the setup is this row's, so
        # no plan of today's loses bytes to it), and whether this is the planner's last retry
        windows, own = loopmodes.lend_windows(points, cand)
        lend.update(windows=windows, own=own, last=ctx.req.ring_borrow,
                    entry=(loopmodes.entry_scratch(lv, set(kit_units)) if scratch_holds
                           else None))
    out.ring_regs, out.ring_kit = loopmodes._ring_registers(
        lv, cand, set(kit_units), w, out.ring_denied, pairs=pairs,
        word_budget=out.word_cap - META_WORDS - 3 - anchor_words - entry_timer_word,
        reserve=(1 if any(p.kind == "entry" for p in points) else 0), entry=entry,
        state=out.ring_state, mask_in_addr=ctx.req.ring_mask_in_addr, lend=lend)
    if not out.ring_regs:
        raise _immediate_budget_refusal(points, cand, out, w,
                                        no_loop_point=_no_loop_point(ctx, points))
    # The mask and setup kit are shared by every ring; a ring's own URs are reserved only in
    # the shards carrying its point. Under THE MASK IN THE ADDRESS (D8) each ring's mask is its
    # own address pair's low half, reserved with the ring's own URs. A borrowed ring's is in the
    # address pair it borrows, so it has none here; the setup kit's pair is its base, which
    # every shard keeps as it keeps the kit.
    rk = out.ring_kit
    masks = sorted({r.mask for r in out.ring_regs.values()
                    if r.mask is not None and r.mask != r.addr})
    out.units += tuple(f"UR{m}" for m in masks) + (
        f"R{rk.r_tmp}", f"UR{rk.ur_base}", f"UR{rk.ur_base + 1}", f"UR{rk.ur_t}",
        f"UR{rk.ur_one}")


def _immediate_budget_refusal(points, cand, loops: _LoopRegisters, w: List[str],
                              no_loop_point: bool = False) -> KtimeError:
    detail = {"candidates": sorted(cand), "reasons": loops.ring_denied, "warnings": w[-6:]}
    if no_loop_point:
        # the planner plans the request again as loops 'last' and says so (planner._plan_or_last)
        detail["no_loop_point"] = True
    return loopmodes.immediate_budget_refusal(points, loops.ring_denied,
                                              loops.ring_state.get("offer"), detail)


def _no_loop_point(ctx: TrialContext, points) -> bool:
    """Has the function no loop at all, so loops 'immediate' has nothing that fires per
    iteration? The function's own CFG decides (no reachable row has a natural loop header), not
    the points, because discovery, a selection or a replan's ``not_timed`` can leave a loop's
    points out of a function that has one. Only reachable rows count: the self-branch padding
    after the last EXIT is a loop that never runs. Asked only of the default selection in
    detailed capture, the one case planner._no_loop_point_retry plans again."""
    heads = ctx.facts.loop_header_row
    return (not loop_points(points)
            and all(heads[r] is None for r in ctx.facts.reachable_rows)
            and ctx.req.sel.is_default() and ctx.req.capture_mode == "detailed")


def _keep_loop_clocks(points, loops: _LoopRegisters, rp_all, plan_all, leftover_alone,
                      w: List[str]):
    """THE LOOP CLOCK OUTRANKS THE POINTS (D8; the owner, 2026-11-19: loop boxes come before
    points, because the timeline is of little use without them): the clocks keep their
    registers, and a point they crowd out of the full plan rides a later shard. They give
    their registers back (``loops.clock_lost`` and ``clock_short``) only where they could draw
    no box anyway. One at a time, the outermost first, while they leave the entry stamp or an
    anchor without a home that the plan without them finds: every word, the box's start clock
    too, is read relative to the entry stamp,
    and every shard carries the anchors (as _anchor_term gives back rings). And loop by loop,
    when the full plan leaves out every point that runs in each of its iterations and none of
    them homes alone beside the clock. ``leftover_alone(the other anchors + [point])`` is the
    leftover of the point's plan beside them. -> the full plan."""
    if not loops.loop_clocks or not rp_all.leftover:
        return rp_all
    by_pid = {p.pid: p for p in points}
    anchors = [c for c in points if c.anchor]

    def first_left(rp) -> set:
        return {lo.pid for lo in rp.leftover if lo.reason == "no_home" and lo.pid in by_pid
                and (by_pid[lo.pid].kind == "entry" or by_pid[lo.pid].anchor)}

    first = first_left(rp_all)
    if first:
        kept, loops.loop_clocks = loops.loop_clocks, {}
        # the entry stamp and anchors the plan without any clock homes
        homeable = ({p.pid for p in points if p.kind == "entry" or p.anchor}
                    - first_left(plan_all(points)))
        loops.loop_clocks = kept
        while loops.loop_clocks and homeable & first_left(rp_all):
            h = list(loops.loop_clocks)[-1]   # handed out innermost first
            del loops.loop_clocks[h]
            loops.clock_lost.append(h)
            loops.clock_short.append(h)
            w.append(loopmodes.loop_clock_warning(
                h, "its two registers would leave the entry stamp or an anchor point without "
                   "a home, and every word is read relative to them"))
            rp_all = plan_all(points)
        if not loops.loop_clocks or not rp_all.leftover:
            return rp_all
    left = {lo.pid for lo in rp_all.leftover}

    def homes_alone(pid) -> bool:
        q = by_pid[pid]
        alone_left = leftover_alone([c for c in anchors if c is not q] + [q])
        return not any(lo.pid == pid for lo in alone_left)

    boxless = [h for h, lc in sorted(loops.loop_clocks.items())
               if set(lc.needs()) <= left
               and not any(homes_alone(pid) for pid in lc.needs() if pid in by_pid)]
    if not boxless:
        return rp_all
    for h in boxless:
        del loops.loop_clocks[h]
        loops.clock_lost.append(h)
        loops.clock_short.append(h)
        w.append(loopmodes.loop_clock_warning(
            h, "no point that runs in every iteration of the loop has a home beside its two "
               "registers, so they could not end its box"))
    return plan_all(points)


def _keep_ring_shapes(points, loops: _LoopRegisters) -> None:
    """D8 points keep the bracket layout: two forced-immediate stamps on one row could not share
    a wait-move's courier window. A pair at a branch-target row keeps one arrival stamp behind
    it (a single)."""
    for p in points:
        if p.pid in loops.ring_regs:
            if loops.ring_regs[p.pid].post_only:
                p.shape = "single"
            elif p.shape != "single":
                p.shape = "bracket"


def _anchor_term(ctx: TrialContext, points, loops: _LoopRegisters, plan_all, w: List[str]):
    """THE ANCHOR TERM (D8): a ring must never take an anchor's or the entry stamp's home; the
    lowest-ranked ring gives its registers back and the plan reruns. -> the full plan."""
    shapes = {p.pid: p.shape for p in points}
    by_pid = {p.pid: p for p in points}
    while True:
        for p in points:
            p.shape = shapes[p.pid]
        _keep_ring_shapes(points, loops)
        rp_all = plan_all(points)
        lost = [lo for lo in rp_all.leftover if lo.reason == "no_home" and lo.pid in by_pid
                and (by_pid[lo.pid].anchor or by_pid[lo.pid].kind == "entry")]
        if not lost or not loops.ring_regs:
            return rp_all
        drop = list(loops.ring_regs)[-1]
        loops.ring_regs.pop(drop)
        a = by_pid[lost[0].pid]
        why = (f"{loopmodes.ANCHOR_LOST} {a.pid} ({a.kind} {row_ref(a.row)}) "
               f"with no home")
        loops.ring_denied[drop] = why
        w.append(f"point {drop} stays in loop mode 'last': {why}")
        if not loops.ring_regs:
            raise _immediate_budget_refusal(points, loops.ring_cand, loops, w)


def _keep_timer_units(kit, points, exit_units: tuple, rp_all, every_forced,
                      leftover_alone) -> tuple:
    """THE TIMER KEPT FROM THE HOMES (D5): the kept registers become exit units only when the
    full plan still homes every point it homed without them (sc_printf_loop lost 4 points to
    them), and every homeless point that homes alone still does with them.
    ``leftover_alone(anchors + [point], exit_units)`` is the leftover of one point's plan.
    -> (exit units, full plan)."""
    if not kit.r_keep or len(rp_all.leftover) > KEEP_LEFTOVER_MAX:
        return exit_units, rp_all
    keep_units = exit_units + tuple(f"R{u}" for u in kit.r_keep)
    try:
        rp_keep = every_forced(points, keep_units)
    except KtimeError:
        return exit_units, rp_all
    if not {lo.pid for lo in rp_keep.leftover} <= {lo.pid for lo in rp_all.leftover}:
        return exit_units, rp_all
    if rp_all.leftover and not _keep_spares_the_homeless(points, rp_all.leftover, leftover_alone,
                                                         exit_units, keep_units):
        return exit_units, rp_all
    return keep_units, rp_keep


def _keep_spares_the_homeless(points, leftover, leftover_of, units, keep_units) -> bool:
    """Does every homeless point that homes alone without the kept registers still home with
    them? A named point keeps them all for itself. ``leftover_of(points, exit_units)`` -> the
    plan's leftover."""
    by_pid = {q.pid: q for q in points}
    anchors = [c for c in points if c.anchor]
    for lo in leftover:
        q = by_pid.get(lo.pid)
        if q is None:
            continue
        if _named(q):
            return False
        core = [c for c in anchors if c is not q]
        if (_homes(leftover_of, core, q, units)
                and not _homes(leftover_of, core, q, keep_units)):
            return False
    return True


def _homes(leftover_of, core, q, units) -> bool:
    """Does ``q`` get a home when planned with ``core`` under ``units``?"""
    try:
        left = leftover_of(core + [q], units)
    except KtimeError:
        return False
    return not any(x.pid == q.pid for x in left)
