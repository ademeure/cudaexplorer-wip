"""The plan request: the caller's knobs, checked, then rewritten by the capture mode's rules.

`resolve_request` runs every check in the order callers have always seen (the first failing
check names the refusal), applies the direct (D17) and lifetime (D2.4) rules, parses the point
and warp selection, and sizes the direct firing log (D17 PHASE 2). The plan keeps
`PlanRequest.record()` as ``plan.request``: its keys and their order are the wire.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from .. import counters as counters_mod
from .. import direct as direct_mod
from .. import epilogue as epi_mod
from .. import lifetime
from .. import reghome as reghome_mod
from .. import select as select_mod
from ..model import (ATOMIC_FEED_MEASURED, LATENCY_DEFAULT, LIFETIME_RECORD_MODES,
                     LOOP_IMMEDIATE, LOOP_LAST, LOOP_RING, LOOP_RING_EARLY,
                     RING_LOOP_MODES, RING_NO_SCOREBOARD, RING_SCOPES, RING_SCOPE_DEFAULT,
                     RING_STORAGES, RING_STORAGE_DEFAULT, UR_BASE_STG_ARCHES, KtimeError,
                     global_ring_plans_on, ring_courier, ring_plans_on, scoreboarded, uniform_store)
from . import ringdrain
from .cfgfacts import _fix_words
from .reglimits import threads_of_block
from .sizelaw import warp_slot_count, direct_plan_log_k
from .validate import (validate_exit_yield, validate_homes, validate_latency, validate_log_k,
                       validate_log_overflow, validate_loops, validate_max_registers,
                       validate_register_mode, validate_ring_bytes, validate_ring_scope,
                       validate_ring_storage, validate_store_cache, validate_store_width,
                       validate_timebase, validate_ur_capture, validate_wait_shape)


@dataclass(frozen=True)
class PlanRequest:
    """The knobs one plan runs under. `resolve_request` fills the fields after ``dual``."""
    settle_ns: int
    wait_shape: str
    loops: str
    max_shards: int
    max_registers: Optional[int]
    register_mode: str
    points: Any
    quick: bool
    warps: Any
    exit_yield: str
    homes: str
    shmem: int
    ring_bytes: Optional[int]
    ur_capture: str
    cooperative: bool
    num_sms: Optional[int]
    latency: str
    timebase: str
    store_cache: str
    store_width: str
    capture_mode: str
    not_timed: Any
    log_overflow: str
    dual: Optional[dict]
    # the firing log's K the request names, never refit (None: the budget's K).
    log_k_asked: Optional[int] = None
    spill: Optional[bool] = None  # D19 THE SPILL knob (None: KTIME_SPILL or off)
    # D4.6: the request's own latency, None when it left latency to LATENCY_DEFAULT (direct
    # capture honours the default only where direct.direct_latency says). Not recorded.
    latency_asked: Optional[str] = None
    # D17: why a direct capture keeps the exposed wait it was not asked for (the plan's
    # selection.latency note), or None.
    latency_kept: Optional[str] = None
    ring_drain: Optional[bool] = None  # D21 THE RING DRAIN (None: KTIME_RING_DRAIN or off)
    ring_drain_asked: Optional[bool] = None  # the request's own ring_drain, before the default
    ring_drain_pool_slots: Optional[int] = None  # D21 5a: a second run's pool (None: the budget's)
    ring_storage: str = RING_STORAGE_DEFAULT  # D14: "smem" (default) | "global"
    ring_scope: str = RING_SCOPE_DEFAULT      # D14: "loops" (default) | "all"
    # D21: why the drain did not fit the run of a first plan of this request, which plans again
    # with the ring's copy at EXIT (plan_instrumentation); "" in every first plan. Not recorded.
    ring_drain_refused: str = ""
    # D8 THE ENTRY SCRATCH: True only in planner._plan_once's retry of a request whose
    # first plan refused for want of the ring's registers; the ring setup may then take units
    # merely dead at the entry row. Not recorded: the same request always plans the same way.
    entry_scratch: bool = False
    # D8 THE MASK IN THE ADDRESS: True only in planner._plan_once's last retry, of a request that
    # today refuses for want of the ring's registers or for the rings the anchor term took back;
    # each ring then keeps iter & (entries - 1) in its own address pair, not in a mask UR of the
    # whole function. Not recorded, as entry_scratch.
    ring_mask_in_addr: bool = False
    # D8 THE BORROWED RING: True only in planner._plan_once's last retry, of a request that
    # refuses for want of the ring's registers after the two retries above; the rings may then
    # be borrowed ones though the seating of today seats none. Not recorded, as entry_scratch.
    ring_borrow: bool = False
    # D20 stage 2: the block range's copy, the only rows timed (builder._blocks_build's info:
    # blocks, timed_rows, copy_rows, n_prologue, n_orig, n_copy, entry_test, calls,
    # orig_vouched); None for every other build.
    timed_copy: Optional[dict] = None
    # D7.1 and D17: {point row: record} of direct waits an earlier build's refusal named by their
    # held producer stamp, planned without it; recorded as stamp_dropped_rows when not empty.
    stamp_dropped: Any = None
    # False where the plan drops its duration shard (planner._plan_refit), so the size law counts
    # only the clock buffers that run. Not recorded: without_duration_shard records it.
    duration: bool = True
    # the largest automatic shared-memory ring that lets the record keep every warp, where
    # the size law cut CTAs off a record that ring's words grew (planner._ring_cap). Not recorded:
    # the planner derives it from the request, the read-back budget and the cubin alone, as the
    # size law derives the CTAs it keeps.
    ring_cap: Optional[int] = None
    # the points left out so the record keeps every warp, where leaving them out loses less
    # than the CTAs the size law cut (planner._points_to_leave_out), by pid. Not recorded, as
    # ring_cap: the planner derives them from the same inputs, and the plan names each as left
    # out.
    leave_out: frozenset = frozenset()
    # D17 PHASE 2: the firing log's K cap and advice of plan_instrumentation's refit retry.
    log_k_cap: Optional[int] = None
    log_k_advice: str = ""
    sel: Any = None  # select.Selection of points and warps
    threads: int = 0
    warp_slots: int = 0
    direct_log: bool = False  # direct capture logs every firing of a loop point (D17 PHASE 2)
    log_k: Optional[int] = None
    log_why: Optional[str] = None  # why the firing log was dropped
    notes: Tuple[str, ...] = ()  # what the mode rules changed, as plan warnings

    @property
    def direct(self) -> bool:
        return self.capture_mode == "direct"

    @property
    def lifetime(self) -> bool:
        """The lifetime record's path (D2.4), which a counters capture rides too (D22)."""
        return self.capture_mode in LIFETIME_RECORD_MODES

    @property
    def counters(self) -> bool:
        return self.capture_mode == "counters"

    def record(self, drained: bool = True) -> dict:
        """``plan.request``: the effective knobs, in wire order. ``drained``: whether the plan
        drains its ring (D21); a plan that refused the drain records ``ring_drain`` false and no
        pool, as it built, so its token is not a drained plan's."""
        out = dict(register_mode=self.register_mode, max_registers=self.max_registers,
                   max_shards=self.max_shards, wait_shape=self.wait_shape, loops=self.loops,
                   settle_ns=self.settle_ns, exit_yield=self.exit_yield,
                   ur_capture=self.ur_capture, homes=self.homes, shmem=self.shmem,
                   ring_bytes=self.ring_bytes, cooperative=self.cooperative,
                   latency=self.latency, timebase=self.timebase, store_cache=self.store_cache,
                   store_width=self.store_width, capture_mode=self.capture_mode,
                   log_overflow=self.log_overflow, quick=self.sel.quick,
                   points=self.sel.request(), warps=self.sel.warps.request())
        if self.register_mode == "same-waves":
            out["num_sms"] = self.num_sms  # its ceiling counts the waves on this many SMs (D7)
        if self.log_k_asked is not None:
            out["log_k"] = int(self.log_k_asked)  # absent: the budget's K
        if self.direct_log:
            out["loops"] = LOOP_IMMEDIATE  # the plan runs 'last' for every point the log skips
        if self.not_timed:
            out["not_timed_rows"] = sorted(int(r) for r in self.not_timed)
        if self.stamp_dropped:
            # absent when no round dropped one, so every other plan keeps its token (the maintainer)
            out["stamp_dropped_rows"] = sorted(int(r) for r in self.stamp_dropped)
        if self.loops in RING_LOOP_MODES and (self.ring_drain or self.ring_drain_asked is not None):
            # D21: the token hashes this record, so a drained plan never shares an undrained
            # one's, and a request's own false is kept, so its replay does not drain where the
            # process default does. Absent only when the request left the drain to a
            # default that was off, so every plan of today records what it did before.
            out["ring_drain"] = bool(self.ring_drain and drained)
            if out["ring_drain"] and self.ring_drain_pool_slots is not None:
                # a second run's pool changes the built bytes, so its plan's token is its own
                out["ring_drain_pool_slots"] = int(self.ring_drain_pool_slots)
        if self.ring_storage != RING_STORAGE_DEFAULT:
            out["ring_storage"] = self.ring_storage
        if self.ring_scope != RING_SCOPE_DEFAULT:
            out["ring_scope"] = self.ring_scope
        if self.timed_copy is not None:
            # D20: the range, not the warps.ctas stage 2 times it under, which no request may
            # give beside blocks (blocks.refuse_unsupported), so the record replays
            out["blocks"] = [int(b) for b in self.timed_copy["blocks"]]
            out["warps"] = {}
        return out


def resolve_request(req: PlanRequest, *, arch: str, grid, block) -> PlanRequest:
    """The request every phase of the plan reads; refuses a bad or unsupported one."""
    # D4.6: a request that names no latency gets the default, and the request's own value
    # stays beside it, so direct capture can tell a named total from the default one.
    req = dataclasses.replace(req, latency_asked=req.latency,
                              latency=LATENCY_DEFAULT if req.latency is None else req.latency)
    threads = _check_knobs(req, arch, block)
    # D21: the drain as asked, or the process default, read once so the plan records it. The
    # request's own value stays beside it, so the record names an explicit false.
    req = dataclasses.replace(req, threads=threads, cooperative=bool(req.cooperative),
                              ring_drain_asked=req.ring_drain,
                              ring_drain=ringdrain.resolve(req.ring_drain))
    if req.direct:
        req = _direct_rules(req, arch)
    if req.counters:
        counters_mod.validate_arch(arch)
    if req.lifetime:
        req = _lifetime_rules(req, grid, block)
    if not isinstance(req.shmem, int) or req.shmem < 0:
        raise KtimeError("ktime_selection", f"shmem must be a non-negative int, not {req.shmem!r}")
    sel = select_mod.parse(req.points, req.quick, req.warps)
    _check_warp_filter(req, sel, arch)
    # D17: warps outside a direct capture's range store to one discard slot after it.
    discard = req.direct and (sel.warps.ctas is not None or bool(sel.warps.ranges))
    req = dataclasses.replace(req, sel=sel, max_shards=1 if sel.quick else req.max_shards,
                              warp_slots=warp_slot_count(grid, block, sel.warps) + discard)
    if req.direct_log:
        req = _size_firing_log(req, grid, block)
    return req


def _check_knobs(req: PlanRequest, arch: str, block) -> int:
    """Every knob in its vocabulary and supported on ``arch``; -> the block's threads."""
    lifetime.validate_mode(req.capture_mode)
    validate_max_registers(req.max_registers)
    validate_register_mode(req.register_mode)
    validate_ur_capture(req.ur_capture)
    threads = threads_of_block(block)
    validate_homes(req.homes)
    if req.homes == reghome_mod.HOMES_UNIFORM and reghome_mod.no_r2ur_courier(arch):
        raise KtimeError("ktime_selection",
                         f"homes='uniform' needs an R2UR courier per stamp, and on {arch} R2UR "
                         f"reads its source late: use homes='auto' or 'register'",
                         {"arch": arch, "homes": req.homes})
    validate_latency(req.latency)
    validate_timebase(req.timebase)
    validate_store_cache(req.store_cache)
    validate_store_width(req.store_width)
    validate_wait_shape(req.wait_shape)
    validate_exit_yield(req.exit_yield)
    validate_loops(req.loops)
    rs = validate_ring_storage(req.ring_storage, None if req.direct or req.lifetime else req.loops)
    validate_ring_scope(req.ring_scope, None if req.direct or req.lifetime else req.loops)
    validate_ring_bytes(req.ring_bytes, ring_storage=rs)
    if (rs == "global" and req.loops in RING_LOOP_MODES and req.capture_mode == "detailed"
            and not global_ring_plans_on(arch)):
        raise KtimeError("ktime_arch",
                         f"ring_storage='global' needs UR-based global stores ([RZ.U32+UR]), "
                         f"which plan on Hopper and Blackwell ({', '.join(UR_BASE_STG_ARCHES)}), "
                         f"not {arch}; use ring_storage='smem' or loops='last'",
                         {"arch": arch, "ring_storage": rs})
    # An arch with no USTGR stores each firing with STG (THE STG STORE, D8), so only the arches
    # whose courier cannot carry a firing's stamp are refused here: sm_75, sm_80 and sm_89.
    if (req.loops == LOOP_IMMEDIATE and req.capture_mode == "detailed"
            and uniform_store(arch) is False and not ring_courier(arch)):
        raise KtimeError("ktime_arch", _no_ring_text(arch), {"arch": arch, "loops": req.loops})
    validate_log_overflow(req.log_overflow, req.capture_mode, req.loops)
    validate_log_k(req.log_k_asked, req.capture_mode, req.loops)
    return threads


def _no_ring_text(arch: str) -> str:
    """The refusal of loops='immediate' on an arch whose ring has no store. Where the
    shared-memory ring does not plan either, the Fix offers loops 'last', and the probe build,
    which records every firing, the way every counted-exit refusal offers it
    (cfgfacts._fix_words)."""
    late = ("reads its source late" if scoreboarded("R2UR", arch) else
            "is not known to read its source at issue (the verifier's rules are not installed)")
    head = (f"loops='immediate' stores every firing from a courier UR, and on {arch} the R2UR "
            f"that fills it {late}, so a firing could store a later stamp (its schema carries "
            f"no USTGR form either). ")
    if ring_plans_on(arch):
        return head + ("Fix: use loops='ring' (every firing into a shared-memory ring, D14), "
                       "or 'last'")
    return head + _fix_words(f"use loops 'last' (the shared-memory ring does not plan on {arch} "
                             f"either: its base law is not measured there)",
                             gain="records every firing")


def _direct_rules(req: PlanRequest, arch: str) -> PlanRequest:
    """D17: every stamp is stored as taken, so the register search does not apply: one shard,
    the kernel's own count, brackets and 'last'. 'immediate' becomes the warp's firing log,
    riding the direct stores (PHASE 2). A total latency is measured where a producer stamp can
    be held to the wait's post store (direct.direct_latency says when the default is)."""
    notes = []
    if req.loops not in (LOOP_LAST, LOOP_IMMEDIATE):
        notes.append(f"capture_mode 'direct' keeps loops 'last' (asked {req.loops!r}): each loop "
                     f"point's word holds its last firing")
    latency, kept = direct_mod.direct_latency(req.latency, req.latency_asked,
                                              log=req.loops == LOOP_IMMEDIATE)
    if kept is not None:
        notes.append(kept)
    if req.wait_shape not in ("auto", "bracket"):
        notes.append(f"capture_mode 'direct' brackets every wait (asked wait_shape "
                     f"{req.wait_shape!r})")
    timebase = req.timebase
    if req.dual is not None and timebase != "on":
        notes.append(f"the dual copy reads the global timer at entry and exit for the lifetime "
                     f"records (timebase 'on', asked {timebase!r})")
        timebase = "on"
    if arch not in direct_mod.DIRECT_ARCHES:
        raise KtimeError("ktime_arch",
                         f"capture_mode 'direct' builds for {', '.join(direct_mod.DIRECT_ARCHES)} "
                         f"only (got {arch}): its stall floors were asked of the scheduler of "
                         f"record there, and a global store on an older arch reads a descriptor "
                         f"its text does not print. Fix: capture_mode 'detailed'", {"arch": arch})
    return dataclasses.replace(req, direct_log=req.loops == LOOP_IMMEDIATE, loops=LOOP_LAST,
                               **_no_ring(req),
                               latency=latency, latency_kept=kept, max_shards=1,
                               wait_shape="bracket",
                               timebase=timebase, notes=req.notes + tuple(notes))


def _no_ring(req: PlanRequest) -> dict:
    """Direct and lifetime captures keep no ring, so its storage and scope go back to their
    defaults. A size asked beside ring_storage 'global' goes too: it may pass only the global
    cap, and the plan's record must replay under the shared one. A shared ring's size stays, so
    those plans keep their tokens."""
    asked_global = req.ring_storage != RING_STORAGE_DEFAULT
    return dict(ring_storage=RING_STORAGE_DEFAULT, ring_scope=RING_SCOPE_DEFAULT,
                ring_bytes=None if asked_global else req.ring_bytes)


#: What a person reads when a ring that found no scoreboard ran as direct capture instead
#: (:func:`ring_fallback`): one short sentence, and the rest for a hover.
RING_FALLBACK_WORDS = "Ring unavailable: direct capture used."
RING_FALLBACK_DETAIL = (
    "loops 'ring' keeps every loop firing in shared memory, and its stores need a scoreboard "
    "index that the kernel leaves free around them. This kernel leaves none free, so the "
    "capture runs as direct capture instead (capture_mode 'direct' with loops 'immediate'): "
    "each stamp is stored to global memory as it is taken, and a log keeps each warp's most "
    "recent loop firings, or the earliest for loops 'early'. Against the ring, direct capture "
    "records no loop start clock and no iteration count.")
#: The rest of it for a request that names no latency: direct capture's default is not the ring's
#: (``direct.direct_latency``).
RING_FALLBACK_EXPOSED = " It measures the exposed wait latency instead of the total."


def ring_fallback(code, detail, capture_mode, loops, latency=None) -> Optional[dict]:
    """The capture a refused ring falls back to, or None. It applies to a detailed capture with
    a ring loop mode that was refused ``ktime_ring_budget`` because no scoreboard can serve the
    ring (``model.RING_NO_SCOREBOARD``, a refusal whose only other fix is loops 'last'). Direct
    capture needs no free scoreboard, because it shares one of the kernel's where none is free
    (D17). ``request`` holds the fields the same request runs with as direct capture, and
    ``asked``, ``words`` and ``detail`` are what the reply, the stored capture and the page
    carry as ``capture_fallback``. ``latency``: what the request names, which direct capture
    measures too, or None."""
    why = str((detail or {}).get("why") or "")
    if (code != "ktime_ring_budget" or not why.startswith(RING_NO_SCOREBOARD)
            or loops not in RING_LOOP_MODES or capture_mode not in (None, "detailed")):
        return None
    request = {"capture_mode": "direct", "loops": LOOP_IMMEDIATE}
    if loops == LOOP_RING_EARLY:
        request["log_overflow"] = "cap"         # the earliest firings, as 'early' keeps them
    return {"asked": {"capture_mode": "detailed", "loops": loops}, "request": request,
            "words": RING_FALLBACK_WORDS,
            "detail": RING_FALLBACK_DETAIL + ("" if latency else RING_FALLBACK_EXPOSED)}


def fallback_counted(note: dict, counts: Optional[dict]) -> dict:
    """``note`` (a run's ``capture_fallback``) with the capture's own numbers in front of its
    hover text. The log keeps each warp's most recent firings, so a point whose firings all left
    the log shows none, and nobody should take the points shown for the whole kernel (the maintainer's
    megakernel kept 244 of 600). ``counts`` is the capture's ``summary.counts``
    (``report_counts.counts_of``). The choice the text names is the page's own: capture mode
    Direct with "last iteration" keeps one firing of every point that fires. So a capture whose
    log lost no point (``points_unread`` 0: what shows none never fired, which no capture would
    show), or one without counts, keeps the note as it is."""
    planned, fired, unread = ((counts or {}).get(k) for k in (
        "points_planned", "points_fired", "points_unread"))
    if not isinstance(planned, int) or not isinstance(fired, int) or not unread:
        return note
    return dict(note, detail=f"{fired} of {planned} points kept a firing; for every point "
                             f"choose Direct, last iteration. {note['detail']}")


def _lifetime_rules(req: PlanRequest, grid, block) -> PlanRequest:
    """D2.4: a lifetime record stores each warp's start and end only, under fixed knobs (the
    plan's request records the effective ones). D22: a counters capture keeps the points it
    counts (counters.points_request) and the same knobs."""
    asked = select_mod.parse(req.points, req.quick, req.warps)
    ignored = []
    points = {"kinds": ["entry", "exit"]}
    if req.counters:
        points = counters_mod.points_request(req.points)
    else:
        if asked.marks:
            ignored.append(f"lifetime mode ignores points.marks ({len(asked.marks)} mark(s) and "
                           f"bracket(s)): it stores each warp's start and end only; capture "
                           f"'detailed' to time them")
        if asked.sections:
            ignored.append(f"lifetime mode ignores points.sections ({len(asked.sections)} "
                           f"section(s)): it stores each warp's start and end only")
    warps = asked.warps.request()
    req = dataclasses.replace(
        req, points=points, loops="last", homes="auto", quick=True,
        **_no_ring(req),
        max_shards=1, settle_ns=0, timebase="on", store_width="128", store_cache="normal",
        exit_yield=epi_mod.EXIT_YIELD_FREE_WARP, warps=warps,
        notes=req.notes + (("; ".join(ignored),) if ignored else ()))
    lifetime.validate_warps(grid, block, select_mod.parse(None, True, warps).warps, req.num_sms)
    return req


def _check_warp_filter(req: PlanRequest, sel, arch: str) -> None:
    """Warp filters each mode can honour (D11, D17)."""
    if req.direct:
        why = direct_mod.filter_why(sel.warps)
        if why is not None:
            raise KtimeError("ktime_selection",
                             f"capture_mode 'direct': {why}. Fix: drop 'warps', or capture_mode "
                             f"'detailed'", {"warps": sel.warps.request()})
    if sel.warps and req.loops == LOOP_IMMEDIATE:
        raise KtimeError("ktime_selection",
                         "'warps' cannot combine with loops='immediate': a ring store inside the "
                         "loop needs the warp's slot before the exit block hands slots out. Fix: "
                         "use loops='last'", {"warps": sel.warps.request()})
    if sel.warps.counted and arch not in ATOMIC_FEED_MEASURED:
        raise KtimeError("ktime_selection",
                         f"warps.max_warps hands slots out with an atomic whose data feed is "
                         f"silicon-measured on {', '.join(ATOMIC_FEED_MEASURED)} only, not {arch} "
                         f"(model.ATOMIC_FEED_MEASURED). Fix: use warps.ctas, or measure the arch",
                         {"arch": arch, "warps": sel.warps.request()})
    if sel.warps.ranges and not req.direct:
        raise KtimeError("ktime_selection",
                         "warps.warp_ranges / warps.cta_ranges are capture_mode 'direct' only "
                         "(its entry setup routes each warp to its slot); the exit block of every "
                         "other mode takes warps.ctas. Fix: capture_mode 'direct', or one "
                         "warps.ctas range",
                         {"warps": sel.warps.request(), "capture_mode": req.capture_mode})


def _size_firing_log(req: PlanRequest, grid, block) -> PlanRequest:
    """D17 PHASE 2: K firing-log entries per warp under the read-back budget, or why none."""
    if req.log_k_asked is not None:
        # the request's K; the size law refuses a record that cannot hold it (no
        # refit, no silent other K).
        return dataclasses.replace(req, log_k=int(req.log_k_asked), log_why=None)
    # runner owns the read-back budget seam (tests patch it there); it imports the run path.
    from .. import runner
    budget = runner.readback_budget_bytes()
    slots = req.warp_slots
    k = direct_plan_log_k(grid, block, req.sel.warps, dual=req.dual is not None)
    notes, why = [], None
    fewer = "warps.warp_ranges / cta_ranges" + (req.log_k_advice or "")
    if req.log_k_cap is not None:
        k = min(k, int(req.log_k_cap))
        if k:
            notes.append(f"the firing log was refit to {k} entries per warp so the record fits "
                         f"the read-back budget over {slots} warp slot(s): readback_bytes, fewer "
                         f"points, or capture fewer warps ({fewer})")
    if not k and req.log_k_cap is not None:
        notes.append("the firing log was refit away: the record fits the read-back budget only "
                     "without it, so loop points keep their last firing (readback_bytes, fewer "
                     f"points, or capture fewer warps: {fewer})")
        why = (f"the whole record is over the read-back budget ({budget} B over {slots} warp "
               f"slots) even with a {direct_mod.LOG_K_MIN}-entry log: loop points keep their "
               f"last firing (readback_bytes, fewer points, a smaller grid, or capture fewer "
               f"warps: warps.warp_ranges / cta_ranges)")
    elif not k:
        why = (f"the firing log needs at least {direct_mod.LOG_K_MIN} entries per warp and half "
               f"the read-back budget ({budget // 2} B) over {slots} warps holds fewer: loop "
               f"points keep their last firing (readback_bytes, a smaller grid, or capture fewer "
               f"warps: warps.warp_ranges / cta_ranges)")
    return dataclasses.replace(req, log_k=k or None, log_why=why, notes=req.notes + tuple(notes))
