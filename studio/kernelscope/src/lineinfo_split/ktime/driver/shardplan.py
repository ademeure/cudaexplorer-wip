"""Final shard planning: fitting points into shards, chains, layouts and capture dispositions."""
from __future__ import annotations

import collections
import copy
import dataclasses
from typing import Dict, List, Optional

from ... import operation_budget as budget_clock
from .. import emit as emit_mod
from .. import epilogue as epi_mod
from .. import plan as plan_mod
from .. import pristine as pristine_mod
from .. import regplan as regplan_mod
from .. import regcount as regcount_mod
from .. import reghome as reghome_mod
from .. import shard as shard_mod
from ..preflight import loop_points, timed_points
from ...regsite import spill as spill_mod
from ...regsite.sites import retaddr_proofs
from ..model import (
    SPAN_KINDS, record_chain_note, set_shape, shape_of, add_note, drop_note, row_ref,
    LOOP_IMMEDIATE, LOOP_RING, RING_LOOP_MODES, RING_SCOPE_ALL, RING_STORAGE_GLOBAL,
    META_WORDS, RING_ENTRIES, LATENCY_TOTAL, LATENCY_TOTAL_GLOBAL,
    SHAPE_BRACKET, SHAPE_SINGLE, SHAPE_WAITMOVE, WAIT_KINDS, Home,
    KtimeError, LoopPlan, PlannedPoint, RingPlan, point_homes, STG_SHORT, LEND_SHORT)
from .reglimits import _planned_ids
from .cfgfacts import _callee_rows, _cfg_with_call_skips, landing_from, reuse_successors
from .exitkit import _entry_timer_hole
from .loopmodes import (_apply_ring_notes, _group_reasons, immediate_budget_refusal,
                        kernel_scoreboards)
from .smemring import _ring_fallback_why, _ring_refusal
from .records import PlannedShard, RING_OFF_NOTE


def _shard_units(kit_units: tuple, pids, ring_regs: dict = None,
                 loop_clocks: dict = None) -> tuple:
    """Register names a shard keeps off its stamp homes: the kit plus the ring points this shard
    carries and the clocks (D8) of the loops whose every-iteration points it may carry, the only
    shards that record a loop. Reserving every ring everywhere starved other shards (dsv4
    shared: 8 shards of 7 points)."""
    want = set(pids)
    out = tuple(kit_units)
    for pid, regs in sorted((ring_regs or {}).items()):
        if pid in want:
            out += regs.names()
    for _h, lc in sorted((loop_clocks or {}).items()):
        if want & set(lc.needs()):
            out += lc.names()
    return tuple(dict.fromkeys(out))


def emit_order(planned: List[PlannedPoint]) -> List[PlannedPoint]:
    """The order the emitter must place points in.

    D8 ring points first, since they own ``replace`` ops and several rows; then pair
    shapes, then singles, each by row. Row order inside the D8 group is a correctness rule:
    before-inserts at one origin stack in emission order, so rank order put one point's pre
    stamp inside its neighbour's measured window, which the identity gate cannot catch.
    Singles go by row too (THE SHARED CAPTURE), and a wait precedes the span starting on its
    row (D2.4 THE SHARED ARRIVAL)."""
    def d8(q) -> bool:
        return q.ring is not None

    return sorted(planned,
                  key=lambda q: (not d8(q), shape_of(q) == "single", q.point.row,
                                 q.point.kind in SPAN_KINDS, q.point.pid))


# Rows that wait on their own, so their issue gap is not their stall (a NANOSLEEP before a
# chained wait once counted). WARPGROUP: DEPBAR.LE holds the warp on wgmma groups.
_SLEEPS = frozenset({"NANOSLEEP", "BAR", "MEMBAR", "DEPBAR", "ERRBAR", "WARPSYNC", "BSYNC",
                     "SYNCS", "USYNCS", "CCTL", "CGAERRBAR", "UCGABAR_WAIT", "MUFU", "WARPGROUP"})


def _chain_waits(pts, texts, his, block_of, branch_targets, skip_pids=()) -> Dict[int, int]:
    """D4.5: ``{pid: pid}`` of waits that take the previous wait's stamp as their pre stamp.

    A wait-move B chains to the pair A on the row right before it. THE CHAIN RULE (owner): the
    span is exact only when every row between the reads runs yield 1 at stall <= 2, so a
    wait-move X_A must meet it (the emitter re-proves it on the layout). X_A must not arm a bit
    B waits on (S7 asks 2 stall cycles), B is no branch target, and A's waiter keeps no real
    wait bit. Chains over user rows were dropped: k_mbar's S1 rows read 15 cycles high."""
    words: Dict[int, tuple] = {}

    def ctrl(row: int):
        """One row's decoded control word: this runs per shard and per trial, and reads a few
        rows of a function that may hold 60k."""
        got = words.get(row)
        if got is None:
            got = words[row] = emit_mod.decode_his(his[row])
        return got

    def pair(q):
        root = emit_mod._root(texts[q.row])
        return (q.kind == "sb_wait" and q.pid not in skip_pids
                and q.shape in (SHAPE_BRACKET, SHAPE_WAITMOVE) and not q.span and not q.post_rows
                and q.row not in branch_targets and root not in emit_mod.CF_ROOTS
                and root not in _SLEEPS and not ctrl(q.row)[5])

    def moved(q):
        m = 0
        for b in q.wait_bits:
            m |= 1 << b
        return m
    cands = sorted((q for q in pts if pair(q)), key=lambda q: q.row)
    d8_rows = {q.row for q in pts if q.pid in skip_pids}
    out: Dict[int, int] = {}
    for i in range(1, len(cands)):
        a, b = cands[i - 1], cands[i]
        if b.row != a.row + 1 or b.row in d8_rows:
            continue
        if getattr(b, "marks", ()) or getattr(b, "shares_arrival", False):
            # D2.4: a mark or a span names this wait's own arrival stamp, a row later than the
            # chained one.
            continue
        if b.shape != SHAPE_WAITMOVE or emit_mod.waitmove_why(b):
            continue
        if block_of[a.row] != block_of[b.row]:
            continue
        if a.shape == SHAPE_WAITMOVE:
            if ctrl(a.row)[4] & ~moved(a):
                continue
            if ctrl(a.row)[1] != 1 or ctrl(a.row)[0] > 2:
                continue
        if any(pr.row == a.row for pr in b.producers if pr.barrier in b.wait_bits):
            continue
        out[b.pid] = a.pid
    return out


def _wire_chains(planned, chains: Dict[int, int]) -> None:
    """D4.5: give every chained wait its predecessor's stamp, in row order; a wait whose
    predecessor was not homed (or was itself unchained) becomes a single."""
    by_pid = {q.point.pid: q for q in planned}
    broken: set = set()
    for b_pid, a_pid in sorted(chains.items(), key=lambda kv: by_pid[kv[0]].point.row
                               if kv[0] in by_pid else -1):
        b, a = by_pid.get(b_pid), by_pid.get(a_pid)
        if b is None:
            continue
        if a is None or a_pid in broken:
            # Its stamp has no home: a single, and a wait chained to this one follows.
            set_shape(b, SHAPE_SINGLE)
            b.wait_lost = "chain_broken"
            record_chain_note(b, f"chain broken: pid {a_pid}'s stamp has no home, so a single")
            broken.add(b_pid)
            continue
        b.chain_pre, b.home_pre, b.pre_shared = a, a.home, True
        # This shard's: the anchor rides every shard, the wait before it may not.
        record_chain_note(b, f"pre stamp: pid {a_pid}'s (D4.5 chain)")


def _force_pids(ring_regs: dict) -> List[int]:
    """Points whose stamps must land in a UR at the capture: immediate ring points."""
    return sorted(ring_regs)


def _lend_pids(ring_regs: dict) -> List[int]:
    """THE BORROWED RING (D8): the ring points whose firing borrows its uniform registers."""
    return sorted(pid for pid, regs in ring_regs.items() if regs.borrowed)


def _record_words(words: int, timebase: str = "on", entry_timer: bool = False) -> int:
    """Words of one warp's record for ``words`` clock words: meta, clock, the block's two stamps
    and, with timebase on, the two timer words, the entry timer and the stamp-pair pad, rounded
    to the slot alignment."""
    et = int(bool(entry_timer)) if timebase == "on" else 0
    extra = 2 + ((2 + et + (words + et) % 2) if timebase == "on" else 0)
    return (-(-(META_WORDS + words + extra) // epi_mod.SLOT_ALIGN_WORDS)
            * epi_mod.SLOT_ALIGN_WORDS)


def _direct_register_plan(pts, lv, facts, *, arch: str, grid, block, warps, bound_units,
                          function: str, desc_bank, log_k=None, log_why=None, log_overflow="ring",
                          dual: bool = False, spill=None, spill_on: bool = False):
    """D17 direct capture: ``pts`` as direct stores shaped like a register plan, so the shard
    planner, exit block and merge read it the same way. A point with no dead window is a
    leftover, never a refusal. ``spill`` / ``spill_on``: D19 (``spill_facts_of``)."""
    from .. import direct as direct_mod
    if arch in direct_mod.DESC_ARCHES and desc_bank is None:
        raise KtimeError("ktime_no_budget",
                         f"capture_mode 'direct' on {arch} stores through the kernel's memory "
                         f"descriptor, and no descriptor offset is known here (driver bug: "
                         f"cfgfacts.kernel_desc_bank answers the arch's slot for a kernel "
                         f"whose own loads name none)")
    cached = kernel_scoreboards(facts)
    planned, left, words, dp = direct_mod.plan_points(
        pts, lv, arch=arch, grid=grid, block=block, texts=facts.texts,
        ctrl=facts.ctrl, succ=reuse_successors(facts),
        branch_targets=facts.branch_target_rows(), warps=warps,
        bound_units=bound_units, live=cached[0], depbar=cached[1],
        retaddr=retaddr_proofs(facts), log_k=log_k, log_why=log_why,
        log_overflow=log_overflow,
        multi_rows=(_direct_multi_rows(facts) if log_k else frozenset()),
        dual=dual, landing_from=(landing_from(facts) if log_k else None),
        spill=spill, spill_on=spill_on)
    leftover = [regplan_mod.Leftover(pid, "no_home", f"direct: {why}") for pid, why in left]
    rp = regplan_mod.RegPlan(arch=arch, function=function, planned=planned, leftover=leftover,
                             warnings=[], clock_words=words, direct=dp)
    bud = lv.budget_units
    rp.report = {"arch": arch, "function": function, "rows": len(facts.texts),
                 "regcount": lv.regcount, "regcount_declared": bud.r_declared,
                 "r_fresh": sorted(bud.r_fresh), "r_ceiling": bud.r_max,
                 "ur_ceiling": bud.ur_max, "ur_short": False,
                 "points_in": len(pts), "points_planned": len(planned),
                 "points_leftover": len(leftover), "clock_slots": words,
                 # stamps are stored at their capture: no homes, couriers or zeros
                 "homes_ur": 0, "homes_r": 0, "homes_ur_direct": 0,
                 "homes_prod": 0, "homes_prod_shared": 0, "homes_shared": 0,
                 "sentinels": 0, "homes_moved_to_r": 0, "ladder_zeros": 0,
                 "inserted_rows": 0, "windows": [],
                 "exit_rows": list(lv.exit_rows), "rw_tiers": dict(lv.rw_tiers),
                 "direct": dp.summary()}
    return rp


def _direct_multi_rows(facts) -> frozenset:
    """PHASE 2: callee rows several CALLs reach, transitively (loops are THE LOOP VIEW's)."""
    got = getattr(facts, "direct_multi_rows", None)
    if got is not None:
        return got
    cc = getattr(facts, "cfg_calls", None)
    rows: set = set()
    if cc is not None:
        callers: Dict[int, int] = {}
        for _u, es in cc.succ.items():
            for v, k in es:
                if k == "call":
                    callers[v] = callers.get(v, 0) + 1
        todo = [e for e, n in callers.items() if n >= 2]
        seen_entries: set = set()
        while todo:
            entry = todo.pop()
            if entry in seen_entries:
                continue
            seen_entries.add(entry)
            blocks = plan_mod._reachable_blocks(facts.cfg, entry)
            for b in blocks:
                lo, hi = facts.cfg.blocks[b]
                rows.update(range(lo, hi))
                for v, k in cc.succ.get(b, ()):
                    if k == "call" and v not in seen_entries:
                        todo.append(v)
    got = frozenset(rows)
    try:
        facts.direct_multi_rows = got
    except AttributeError:
        pass
    return got


def _direct_edges(facts):
    """THE PATH GATE's row edges, with kinds: a taken edge runs no insert of ours."""
    from .. import direct as direct_mod
    cfg = _cfg_with_call_skips(facts)
    if cfg is None:
        raise KtimeError("ktime_cfg_unresolved", "capture_mode 'direct': no CFG for the path gate")
    return direct_mod.row_edges(cfg, len(facts.texts))


def _r_writes(lv):
    """Memoized ``row -> {"R7", ...}``: R units a row writes, system call clobbers included."""
    base = lv._prog_mod.CLASS_BASE["R"]
    size = lv._prog_mod.CLASS_SIZE["R"]
    memo: Dict[int, frozenset] = {}

    def names(r: int) -> frozenset:
        got = memo.get(r)
        if got is None:
            w = lv.writes_at(r) >> base
            got = memo[r] = frozenset(f"R{u}" for u in range(size) if w >> u & 1)
        return got
    return names


def spill_facts_of(cubin: bytes, function: str, facts, arch: str, *, on: bool):
    """D19 THE SPILL's facts (``spill.SpillFacts``): F, the kernel's frame, and with the spill
    on and a waiver that may arm (``_waiver_may_arm``) the rows of every compiler-own pair's
    window and the units of its guard slice (``rsi_core.pristine_waiver.pair_window`` /
    ``guard_slice``); with none armed, none. An unreadable frame refuses
    with the spill on; off, the knob-off hint names why instead. A census that cannot be read
    spills nowhere, by name."""
    try:
        frame = spill_mod.frame_size(cubin, function)
        spill_mod.min_stack_size(cubin, function)
    except KtimeError as e:
        if on:
            raise
        return spill_mod.SpillFacts(frame=0, windows_read=False,
                                    why_off=str(e).split(". Fix")[0])
    # The rows only a CALL reaches: the row successors the placer gets carry the CALL edges.
    callee = (_callee_rows(facts) if getattr(facts, "cfg_calls", None) is not None
              and getattr(facts, "cfg", None) is not None else None)
    if not on:
        return spill_mod.SpillFacts(frame=frame, windows_read=False, callee_rows=callee)
    if not _waiver_may_arm(cubin):
        # Unarmed, apply-project waives no pair (one left refuses the build): no window to keep
        # out of, so the verifier and the bundle's row table it needs are not read.
        return spill_mod.SpillFacts(frame=frame, callee_rows=callee)
    try:
        rows, guards = _waived_keep_out(facts, arch)
    except Exception as e:  # noqa: BLE001 - fail closed
        budget_clock.transient_if_box(e)        # D19 is off for this build only
        return spill_mod.SpillFacts(
            frame=frame, why_off=(f"the waived pairs' windows cannot be read "
                                  f"({type(e).__name__}: {e})"[:300]))
    return spill_mod.SpillFacts(frame=frame, window_rows=rows, guard_names=guards,
                                callee_rows=callee)


def _waiver_may_arm(cubin: bytes) -> bool:
    """May the build of ``cubin`` waive a compiler-own pair? A superset of the builder's arming
    (``build_instrumented``): the caller vouched these bytes (D7), or a D18 stage-2 judge of a
    vouched original is in force."""
    from .. import dual as dual_mod
    judge = dual_mod.current_judge()
    return pristine_mod.armed_for(cubin) or (judge is not None and bool(judge.vouched))


def _waived_keep_out(facts, arch: str):
    """``(window rows, guard-slice units)`` over every compiler-own pair (D19 FIRST CUT): no
    STL or LDL inside a window, no victim in a guard slice."""
    keys = pristine_mod.compiler_own_keys(facts)
    if not keys:
        return frozenset(), frozenset()
    pw = pristine_mod._pw
    prog = pristine_mod._program(facts.texts, facts.his, list(facts.addrs), facts.addrs,
                                 pristine_mod.rw_for(arch),
                                 resolved=pristine_mod.resolved_for(facts))
    pipe_of = pristine_mod.pipe_of_for(arch)
    rows: set = set()
    guards: set = set()
    for key in sorted(keys, key=repr):
        win = pw.pair_window(prog, key, pipe_of=pipe_of)
        if win:
            rows |= set(int(r) for r in win)
        sl = pw.guard_slice(prog, key, pipe_of=pipe_of)
        if sl:
            guards |= set(str(u) for u in sl)
    return frozenset(rows), frozenset(guards)


def direct_not_timed(omissions, shard_left) -> dict:
    """D17: every point direct capture left out, from the full plan ("plan") and the shard plans
    ("shard"), counted by reason."""
    def reason(why: str) -> str:
        w = str(why)
        # A register refusal first: its spill clause may name a reuse window or a shared
        # scoreboard index.
        if "register(s) dead" in w or "UR pair is dead" in w:
            return "no dead registers"
        if "scoreboard index" in w:
            return "no scoreboard index"
        if "reuse window" in w:
            return "reuse window"
        return "other"
    recs = []
    for r in omissions:
        why = str(r.get("why") or "")
        if "direct:" in why:
            recs.append({"pid": r.get("pid"), "kind": r.get("kind"),
                         "row": r.get("row"), "why": why, "stage": "plan"})
    seen = {r["pid"] for r in recs}
    for r in shard_left:
        if r.get("pid") not in seen:
            recs.append(dict(r, stage="shard"))
    by = collections.Counter(reason(r["why"]) for r in recs)
    return {"not_timed": len(recs), "not_timed_by_reason": dict(by), "not_timed_points": recs[:64]}


def direct_note(dp) -> str:
    """The build's one line on its direct stores (D17)."""
    s = dp.summary()
    where = {"r": f"an R pair free at every row ({s.get('r_pair')})",
             "ur": f"the UR pair {s['urs'][0]}:{s['urs'][1]} set at entry" if s["urs"]
             else "a UR pair set at entry", "rebuild": "rebuilt at every store"}[s["record"]]
    return (f"capture_mode 'direct': {s['sites']} store site(s); the record address is in {where}"
            + (f" ({s['why_rebuild']})" if s.get("why_rebuild") else "")
            + f"; {s['copies']} copy pair(s), {s['rebuilds']} rebuild(s); {s['shared_sb']} "
              f"point(s) share a scoreboard index with the kernel ({s['shared_sb_early']} wait "
              f"before the kernel's own); "
            + (spill_note(s["spill"]) + "; " if s.get("spill") else "")
            + f"planned in {s['plan_ms']} ms (points not timed: plan_summary.direct.not_timed)")


def spill_note(sp: dict) -> str:
    """D19: the clause the build's direct line (and the lens headline) adds under ``spill``."""
    if not sp.get("sites"):
        return "spill on: no site spilled" + (f" ({sp['why_off']})" if sp.get("why_off") else "")
    return (f"{sp['sites']} site(s) spill {sp['registers']} register(s) to the stack with "
            f"STL/LDL (D19; {sp['slots']} slot(s), the frame {sp['frame_before']} -> "
            f"{sp['frame_after']} bytes)")


def _direct_emit_order(planned):
    """D17: singles before pairs, by row. Before-inserts stack in emission order and after-inserts
    in reverse, so no single's store lands between a pair's stamps."""
    return sorted(planned, key=lambda q: (q.home_pre is not None, q.point.row, q.point.pid))


def _rings_that_fit(planned, immediate, ring_regs: dict, words: int, k: int, word_cap,
                    timebase: str, entry_timer: bool) -> tuple:
    """D8: ``([(planned point, its ring's words and counter word)], {pid: why its ring has no
    room})`` for shard ``k``'s ring points, in rank order so a lower-ranked anchor's ring cannot
    take a forced point's buffer room. ``words``: the clock words before the rings. The exact
    record size must stay under the readback budget's words per warp (``word_cap``).

    THE BORROWED RING: a borrowed stamp has no clock word, and its point gets one a stamp when
    its ring is denied here and the shard is planned again. Those words are held back from the
    start and given up as each borrowed ring is seen to fit, so the rings kept here still fit
    beside the clock words of the rings denied. The words held back are the stamps' own. A
    shard planned again may lay its clock words out with more gaps (an R window's alignment),
    and the caller's next pass then denies each ring that no longer fits there, and its point
    keeps its last firing the same way."""
    ring_pts = [q for q in sorted(planned, key=lambda q: (-q.point.rank, q.point.pid))
                if q.point.pid in ring_regs and q.point.pid in immediate]
    back = {q.point.pid: 2 if q.home_pre is not None else 1 for q in ring_pts if q.home.borrowed}
    words += sum(back.values())
    fit, lost = [], {}
    for q in ring_pts:
        need = RING_ENTRIES * (2 if q.home_pre is not None else 1) + 1
        grow = need - back.get(q.point.pid, 0)
        if word_cap is not None and _record_words(words + grow, timebase,
                                                  entry_timer) > word_cap:
            lost[q.point.pid] = (
                f"the ktime buffer has no room for its ring in shard {k}: {need} words per "
                f"warp, {max(0, word_cap - _record_words(words, timebase, entry_timer))} "
                f"left under the readback budget")
            continue
        fit.append((q, need))
        words += grow
    return fit, lost


def _plan_final_shards(points, facts, shards_pts, *, rp_all, kit_units, exit_units, ring_regs,
                       grow, prefer_r, max_shards, register_plan, warnings,
                       word_cap=None, ring_lost=None, smem_ring=None, loop_clocks=None,
                       timebase: str = "on", rank_word: bool = False,
                       entry_timer: bool = False) -> List[PlannedShard]:
    """Resolve retries, chains and buffer layouts once, before emission.

    ``entry_timer`` gives each shard with a planned entry stamp a word for it. ``rank_word``
    gives every shard the two rank words when the request may end in counted mode (D11).
    ``word_cap`` (D8 immediate) bounds one warp's record; a ring past it stays out of that shard
    (``ring_lost``)."""
    exit_rows = list(facts.exit_rows)
    branch_targets = facts.branch_target_rows()
    anchors = [q for q in points if q.anchor]
    retried_batch, retried_solo = set(), set()
    result: List[PlannedShard] = []
    k = -1
    duration_pts = [q for q in points if q.kind in ("entry", "exit")]
    pending_duration = (any(q.kind == "entry" for q in duration_pts)
                        and any(q.kind == "exit" for q in duration_pts))
    while shards_pts or pending_duration:
        is_dur = not shards_pts
        if is_dur:
            pending_duration = False
            pts = list(duration_pts)
        else:
            pts = shards_pts.pop(0)
        k += 1
        shard_units = _shard_units(kit_units, {q.pid for q in pts}, ring_regs, loop_clocks)
        chains = _chain_waits(pts, facts.texts, facts.his, facts.cfg.block_of, branch_targets,
                              set(ring_regs))

        # THE BORROWED RING: the points of this shard whose borrowed ring the buffer has no room
        # for. Their stamps have no clock word, so the shard is planned again with their rings
        # denied, and they keep their last firing as a point in loop mode 'last' does.
        no_ring: set = set()

        def plan_shard(chained):
            return register_plan(
                pts, bound_units=shard_units, exit_units=exit_units,
                immediate_pids=[p for p in _force_pids(ring_regs) if p not in no_ring],
                lend_pids=[p for p in _lend_pids(ring_regs) if p not in no_ring], grow=grow,
                prefer_r=prefer_r, chained=chained)
        rp = rp_all if (k == 0 and not shards_pts and not rp_all.leftover
                        and not chains) else plan_shard(chains)
        while True:
            # D4.5: drop a link whose head has no home here and replan, so the wait keeps its
            # own pre stamp. Breaking it into a single would reshape the Point every shard
            # shares: a shard holding the anchor's own pre stamp would then store it unread.
            homed = {q.point.pid for q in rp.planned}
            lost = {b for b, a in chains.items() if b in homed and a not in homed}
            if lost:
                chains = {b: a for b, a in chains.items() if b not in lost}
                rp = plan_shard(chains)
                continue
            _fit, no_room = _rings_that_fit(
                rp.planned, rp.immediate, ring_regs,
                (rp.clock_words or rp.slots) + len(exit_rows), k, word_cap, timebase, entry_timer)
            gone = {q.point.pid for q in rp.planned
                    if q.point.pid in no_room and q.home.borrowed}
            if not gone:
                break
            no_ring |= gone
            # a ring denied here leaves its counter to this shard's homes
            shard_units = _shard_units(
                kit_units, {q.pid for q in pts},
                {p: regs for p, regs in ring_regs.items() if p not in no_ring}, loop_clocks)
            if ring_lost is not None:
                for pid in sorted(gone):
                    ring_lost.setdefault(pid, no_room[pid])
            rp = plan_shard(chains)
        if rp.leftover and is_dur:
            warnings.append("the duration shard could not home the entry stamp or an exit stamp, "
                            "so overhead is modelled, not measured: "
                            + ", ".join(f"pid {lo.pid} ({lo.reason})" for lo in rp.leftover[:4]))
            continue
        if rp.leftover:
            again = [lo for lo in rp.leftover if lo.reason == "no_home"
                     and lo.pid not in retried_solo and not any(q.pid == lo.pid for q in anchors)]
            done = [lo for lo in rp.leftover if lo not in again]
            # A shard that homed only anchors is dropped once a retry follows, so its launch is
            # free for the retries.
            used = k + (0 if not any(not q.point.anchor for q in rp.planned) else 1)
            if again and used + len(shards_pts) < max_shards:
                by_pid = {q.pid: q for q in points}
                room = max_shards - (used + len(shards_pts))
                # Retry in two steps: the leftovers together in one shard (usually enough), and
                # only points failing there get a shard each (a shard apiece cost k_dvid three
                # launches).
                fresh = [lo for lo in again if lo.pid not in retried_batch]
                twice = [lo for lo in again if lo.pid in retried_batch]
                # The batch only runs while every point in it could still get a solo retry.
                batch = fresh if room > len(fresh) else []
                named_fresh = [lo for lo in fresh if lo.pid in by_pid and _named(by_pid[lo.pid])]
                plain = [lo for lo in fresh if lo not in named_fresh]
                if (not batch and len(fresh) > room > len(named_fresh) and len(plain) > 1):
                    # THE OVERFLOW BATCH: more points lost their home than launches remain,
                    # so solo retries surely lose some; one batch of the unnamed ones keeps
                    # more (a large MoE expert kernel: 312 points in 5 launches against 273 in 8). A named
                    # point keeps its solo slot (KT-008).
                    batch = plain
                    twice += named_fresh
                if batch:
                    retried_batch.update(lo.pid for lo in batch)
                    shards_pts.append(anchors
                                      + [by_pid[lo.pid] for lo in batch if lo.pid in by_pid])
                    room -= 1
                    warnings.append(f"shard {k}: {len(batch)} point(s) had no free register "
                                    f"window next to the others; retried together in one fresh "
                                    f"shard: " + ", ".join(f"pid {lo.pid}" for lo in batch[:8]))
                else:
                    # Spare slots can still retry fresh points directly; named first (KT-008).
                    twice += fresh
                twice.sort(key=lambda lo: (
                    not _named(by_pid[lo.pid]), -by_pid[lo.pid].rank, lo.pid))
                take, rest = twice[:room], twice[room:]
                retried_solo.update(lo.pid for lo in take)
                for lo in take:
                    if lo.pid in by_pid:
                        shards_pts.append(anchors + [by_pid[lo.pid]])
                if take:
                    warnings.append(f"shard {k}: {len(take)} point(s) retried alone in spare "
                                    f"shard slots: "
                                    + ", ".join(f"pid {lo.pid}" for lo in take[:8]))
                done += rest
            else:
                done += again
            if done:
                warnings.append(f"shard {k}: {len(done)} point(s) had no home and are not "
                                f"measured: "
                                + ", ".join(f"pid {lo.pid} ({lo.reason})" for lo in done[:6]))
        if ((k > 0 or shards_pts) and not is_dur
                and not any(not q.point.anchor for q in rp.planned)):
            # A retry shard carrying only anchors measures nothing new. The duration variant
            # is anchors-only by design and never dropped here.
            warnings.append(f"shard {k} dropped: it would have carried only the anchors (pid(s) "
                            f"{[q.pid for q in pts if not q.anchor]} found no home in it), and "
                            f"such a launch measures nothing new")
            k -= 1
            continue
        planned = list(rp.planned)
        _wire_chains(planned, chains)
        words = rp.clock_words or rp.slots
        # When 2 exits would land on an odd word and the entry timer needs a trailing word
        # (no hole found and no immediate rings), place the entry timer first so both exit words
        # sit on an even pair (single MOV.64 on sm_120a and same 4/8-word coalesced lane).
        entry_timer_slot = None
        want_entry_timer = (entry_timer and timebase == "on"
                            and any(q.point.kind == "entry" for q in planned))
        if want_entry_timer and len(exit_rows) == 2 and not rp.immediate and words % 2 == 1:
            dlog = getattr(getattr(rp, "direct", None), "log", None)
            et_hole = _entry_timer_hole(
                planned, (dlog["count_word"] if dlog else
                          (rp.clock_words or rp.slots)))
            if et_hole is None:
                entry_timer_slot = words
                words += 1
        # Every EXIT owns the word right after the homed stamps, in row order.
        exit_slot0 = words
        exit_pts = {}
        for e, x in enumerate(exit_rows):
            q = next((q for q in pts if q.kind == "exit" and q.row == x), None)
            if q is not None:
                exit_pts[x] = PlannedPoint(
                    point=q, home=Home(storage="block", regs=(),
                                       slots=(exit_slot0 + e,)),
                    perturbation="+4 cy")
                planned.append(exit_pts[x])
        words += len(exit_rows)
        # D8: rings follow the stamp words, each with its counter word.
        rings: List[RingPlan] = []
        fit, no_room = _rings_that_fit(planned, rp.immediate, ring_regs, words, k, word_cap,
                                       timebase, entry_timer)
        if ring_lost is not None:
            for pid, why in no_room.items():
                ring_lost.setdefault(pid, why)
        for q, need in fit:
            regs = ring_regs[q.point.pid]
            r_addr, r_data = q.store_regs or (None, ())     # THE STG STORE (regplan._housing)
            # THE BORROWED RING: the firing's address pair, and its mask in it, are the pair the
            # home planner lent the point; the base is the kit's, the warp's slot base.
            addr = q.store_urs if regs.borrowed else regs.addr
            if addr is None:
                raise KtimeError("ktime_edit_fault",
                                 f"point {q.point.pid}'s borrowed ring has no address pair "
                                 f"(planner bug: the home planner lends it one, or denies the "
                                 f"ring)")
            ring = RingPlan(layout=("pre-post" if q.home_pre is not None else "single"),
                            start=words, count=0, sb=regs.sb, ur_base=regs.base, ur_iter=regs.iter,
                            ur_addr=addr, ur_mask=addr if regs.borrowed else regs.mask,
                            entries=RING_ENTRIES,
                            shared=regs.shared, wait_row=regs.wait_row, after=regs.after,
                            r_addr=r_addr, r_data=r_data, borrowed=regs.borrowed)
            ring.count = ring.start + ring.words
            if (regs.borrowed and not ring.stg
                    and epi_mod.borrowed_ring_start(words, ring.words_per_entry) != words):
                # its USTGR firing reaches the ring by whole entries from the slot base
                # (epilogue.ring_address_rows), so the counter's word goes first
                ring.count, ring.start = words, words + 1
            words += need
            q.ring = ring
            rings.append(ring)
        # D8 THE LOOP CLOCK: each loop whose every-iteration point this shard homes stores its
        # iteration count and its start clock, two words after the rings, and names only the
        # points this shard homes, so the box's start and end come from one launch. A loop that
        # counts its passes (D17 THE PASS STORE) ends its own box, with a third word.
        loop_plans: List[LoopPlan] = []
        homed = {q.point.pid for q in planned}
        for h, lc in sorted((loop_clocks or {}).items()):
            if not homed & set(lc.needs()):
                continue
            lp = LoopPlan(header=h, latches=lc.latches, count=words, start=words + 1,
                          reg_count=lc.count, reg_start=lc.start, direct=lc.direct,
                          ends=lc.ends, pass_row=lc.pass_row, starts=lc.starts,
                          last=None if lc.pass_row is None else words + 2,
                          pids=tuple(p for p in lc.pids if p in homed),
                          every=tuple(p for p in lc.every if p in homed))
            loop_plans.append(lp)
            words += len(lp.words())
        # D5 THE ENTRY TIMER, only with the block's timer words and a planned entry stamp: a
        # hole inside a group of gathered words (it joins their store), else the next word.
        # Never a lone word after the end pair: on k_perm/sm_120a such a word re-entered a bank
        # whose store shared a read barrier with a newer one (D5 THE SHARED INDEX).
        if want_entry_timer and entry_timer_slot is None:
            dlog = getattr(getattr(rp, "direct", None), "log", None)
            entry_timer_slot = _entry_timer_hole(
                planned, (dlog["count_word"] if dlog else
                          (rp.clock_words or rp.slots)))
            if entry_timer_slot is None:
                entry_timer_slot = words
                words += 1
        # The block's own start and end stamps (D5); with the time base each sits beside its
        # global timer at an even word, one 64-bit store per pair (THE STAMP PAIRS).
        timer_slots = None
        if timebase == "on":
            words += words % 2
            block_slots = (words, words + 2)
            timer_slots = (words + 1, words + 3)
            words += 4
        else:
            block_slots = (words, words + 1)
            words += 2
        gt_slot = timer_slots[0] if timer_slots else None
        rank_slot = None
        if rank_word:
            rank_slot = words
            words += 2
        # D14: the shared-memory ring's words ride last, 4-aligned for the copy's 128-bit
        # stores, then the count word. Shard 0 only. A drained ring (D21) keeps only its 4
        # head words here, the first of them the byte count: its batches go to the drain's
        # own buffers.
        sr = None
        if smem_ring is not None and k == 0 and not is_dur:
            sr = dataclasses.replace(smem_ring)
            if sr.is_global:
                sr.start = -1
                sr.count = words
                sr.buf_lo_slot = words + 1
                words += 2
            else:
                sr.start = -(-words // 4) * 4
                if sr.drain is not None:
                    sr.count = sr.start
                    words = sr.start + len(sr.head_words())
                else:
                    sr.count = sr.start + sr.words
                    words = sr.count + 1
                # D14.5: the "control" copy mode adds the shadow words of the elected-lane copy.
                if sr.drain is None and sr.copy_mode == "control":
                    # 4-aligned too (k_lanes_exit/B200 hit CUDA_ERROR_MISALIGNED_ADDRESS).
                    sr.shadow_start = -(-words // 4) * 4
                    words = sr.shadow_start + sr.words
            for q in planned:
                for b in sr.batches:
                    mine = [smp for smp in b.samples if smp["pid"] == q.point.pid
                            and smp["role"] != "prod"]
                    if mine:
                        # A bracket's word is its pre's; it takes two. A packed bracket's
                        # first word is word 0, its wait beside the tag (D14.6).
                        q.smem_ring = {"tag": b.tag, "word": min(s["word"] for s in mine),
                                       "words": len(mine),
                                       **({"packed": True} if b.packed else {})}
                for b in sr.batches:
                    for smp in b.samples:
                        if smp["pid"] == q.point.pid and smp["role"] == "prod":
                            # D4.6: the producer sample's own batch and word.
                            q.smem_ring = dict(q.smem_ring or {},
                                               prod={"tag": b.tag, "word": smp["word"]})
        # 256-bit stores need a 32-byte aligned slot.
        words_per_warp = (-(-(META_WORDS + words) // epi_mod.SLOT_ALIGN_WORDS)
                          * epi_mod.SLOT_ALIGN_WORDS)
        result.append(PlannedShard(shard=k, duration=is_dur, points=list(pts), allocation=rp,
                                   reserved=shard_units, planned=planned, exit_slot0=exit_slot0,
                                   exits=exit_pts, rings=rings, loops=loop_plans,
                                   words_per_warp=words_per_warp, gt_slot=gt_slot,
                                   block_slots=block_slots, timer_slots=timer_slots,
                                   entry_timer_slot=entry_timer_slot, rank_slot=rank_slot,
                                   smem_ring=sr))
    return result


def marks_split_warning(shards) -> Optional[str]:
    """D2.4: a warning for marks split across launches, or None. Intervals between launches
    carry anchor drift, so the reader must know which marks are where."""
    where: Dict[int, list] = {}
    for sh in shards:
        if getattr(sh, "duration", False):
            continue
        for q in sh.planned:
            if getattr(q.point, "marks", ()) and not q.point.anchor:
                where.setdefault(sh.shard, []).extend(q.point.marks)
    if len(where) < 2:
        return None
    parts = "; ".join(f"shard {k}: " + ", ".join(f'"{n}"' for n in v)
                      for k, v in sorted(where.items()))
    return (f"marks in different launches: {parts}. An interval between two of them is aligned on "
            f"the anchors and carries their drift (summary.mark_intervals[].same_launch false); "
            f"fewer marks, or more registers (max_registers), keep them in one launch")


def _forced_not_measured(q, why: str) -> str:
    """D2.1: names the point by pid, since the UI joins warnings to the pids they name and a
    measured bracket may share the dropped wait's pc."""
    return (f"FORCED point {q.pid} ({q.kind} {row_ref(q.row)}, {q.pc}) is not measured: {why}")


def _capture_selection(points, shards, sel, sel_out, left_out, warnings, loops,
                       ring_denied=None, ring_state=None):
    """Required-point checks and dispositions for the final planned shards. ``ring_denied`` is
    ``{pid: why}`` for loop points that got no immediate ring."""
    if loops == LOOP_IMMEDIATE:
        stored = sorted({q.point.pid for sh in shards for q in sh.planned if q.ring is not None})
        loop_pts = loop_points(points)
        # Only loop points still planned; one the budget left out entirely is in left_out.
        keep = {q.pid for q in loop_pts}
        denied = {pid: why for pid, why in (ring_denied or {}).items()
                  if pid in keep and pid not in stored}
        for q in loop_pts:
            if q.pid not in stored and q.pid not in denied:
                denied[q.pid] = "no shard planned it"
        if not stored:
            raise immediate_budget_refusal(points, denied, (ring_state or {}).get("offer"),
                                           {"reasons": denied, "warnings": warnings[-6:]})
        scratch = bool((ring_state or {}).get("entry_scratch"))
        in_addr = bool((ring_state or {}).get("mask_in_addr"))
        lent = len({q.point.pid for sh in shards for q in sh.planned
                    if q.ring is not None and q.ring.borrowed})
        stg = any(q.ring is not None and q.ring.stg for sh in shards for q in sh.planned)
        note = immediate_note(stored, len(loop_pts),
                              _group_reasons(points, denied) if denied else None,
                              entry_scratch=scratch, mask_in_addr=in_addr, stg=stg, lent=lent)
        warnings.append(note)
        sel_out["loops"] = {"requested": loops, "effective": loops, "note": note, "rings": stored}
        if stg:
            sel_out["loops"]["store"] = "stg"
        if scratch:
            sel_out["loops"]["entry_scratch"] = True
        if in_addr:
            sel_out["loops"]["mask_in_addr"] = True
        if lent:
            sel_out["loops"]["borrowed"] = lent
    if loops in RING_LOOP_MODES:
        kept = any(sh.smem_ring is not None for sh in shards)
        st = ring_state or {}
        # The loop points asked for, not those the budget left: a candidate whose loop points
        # lost their homes is not loop-free, so it must not escape the refusal as 'last'.
        n_loop = st.get("loop_points", len(loop_points(points)))
        if not kept and not n_loop:
            # Never a refusal for a loop-free function: the run is 'last'.
            note_off = (RING_OFF_NOTE if st.get("ring_scope") != RING_SCOPE_ALL
                        else "ring: no timed point outside entry and exit; nothing to record")
            if note_off not in warnings:
                warnings.append(note_off)
            sel_out["loops"] = {"requested": loops, "effective": "last", "note": note_off}
        elif not kept and not timed_points(points):
            # The budget left out every other point too. This leans on the plan refusing later:
            # preflight.no_measurable (driver/planner.py) sees the same empty timed_points and
            # names the register limit and the ring together, so this candidate does not refuse
            # alone.
            sel_out["loops"] = {"requested": loops, "effective": "last"}
        elif not kept:
            denied = dict(st.get("denied") or {})
            why = st.get("why")
            mode = st.get("register_mode") or regcount_mod.REGISTER_MODE_DEFAULT
            enable = _ring_fallback_why(why, mode, int(st.get("declared") or 0),
                                        int(st.get("block_threads") or 0), st.get("arch")
                                        or "sm_100a", real_cluster=bool(st.get("real_cluster")))
            if int(st.get("eligible") or 0) == 0 or enable:
                # Every loop point refused by its rows, or no batch register at same-occupancy
                # where growth would supply them: never a refusal (owner: only a real budget
                # failure with eligible points refuses).
                if enable:
                    declared = int(st.get("declared") or 0)
                    step = regcount_mod.REG_ALLOC_STEP
                    nxt = min(regcount_mod.REG_MAX, -(-(declared + 1) // step) * step)
                    note = (f"ring: no batch registers at register_mode '{mode}' ({why}); "
                            f"register_mode '{enable}' with max_registers={nxt} frees "
                            f"R{max(0, declared - 2)}..R{nxt - 3} at every row for the ring's "
                            f"batches; the run is 'last'")
                else:
                    note = (f"ring: no loop point is eligible for the ring "
                            f"({_group_reasons(points, denied)}); the run is 'last'")
                warnings.append(note)
                sel_out["loops"] = {"requested": loops, "effective": "last", "note": note}
            else:
                # Eligible points exist and the ring cannot be planned: the real refusal.
                raise KtimeError(
                    "ktime_ring_budget",
                    _ring_refusal(points, denied, st, why),
                    {"reasons": denied, "why": why,
                     "warnings": warnings[-6:],
                     # the points the ring alone kept out (_blocked_growth)
                     "planned_pids": sorted(_planned_ids(shards))})
        else:
            sr = next(sh.smem_ring for sh in shards if sh.smem_ring is not None)
            denied = dict(st.get("denied") or {})
            ringed = {q.point.pid for sh in shards for q in sh.planned if q.smem_ring is not None}
            sel_out["loops"] = {"requested": loops, "effective": loops}
            if denied:
                # A partial fit: refused points still planned keep 'last' in the same build, and
                # n_loop counts those the budget left out entirely too (left_out names them).
                planned = _planned_ids(shards)
                on_last = sum(1 for q in loop_points(points)
                              if q.pid in planned and q.pid not in ringed)
                gone = n_loop - len(ringed) - on_last
                rest = ("the rest stay 'last'" if gone <= 0 else
                        f"{on_last} stay 'last' and {gone} are left out (left_out says why)")
                note = (f"ring: {len(ringed)} of {n_loop} loop point(s) store to the ring; "
                        f"{rest}: {_group_reasons(points, denied)}")
                warnings.append(note)
                sel_out["loops"]["note"] = note
            sel_out["loops"]["ring_points"] = sorted(ringed)
            sel_out["ring_bytes"] = sr.bytes
            sel_out["ring_bytes_auto"] = bool(sr.auto)
    covered = _planned_ids(shards)
    why_left = ("no room in quick mode" if sel.quick else "the register budget did not reach it")
    for q in points:
        if q.pid in covered:
            continue
        left_out.append({"pid": q.pid, "row": q.row, "pc": q.pc, "kind": q.kind, "why": why_left})
        if q.forced:
            q.note = f"forced: {why_left}"
            if sel.quick:
                raise KtimeError("ktime_selection",
                                 f"points.force names {q.pc} ({row_ref(q.row)}) and quick mode "
                                 f"has no room for it: {why_left}. Fix: drop quick, lower "
                                 f"anchors.top_waits, or skip other points",
                                 {"pc": q.pc, "row": q.row})
            warnings.append(_forced_not_measured(q, why_left))
    if sel_out or sel.quick or sel.warps:
        sel_out.setdefault("request", sel.request())
        sel_out["quick"] = sel.quick
        sel_out["left_out"] = left_out
        why_of = {r["pid"]: r["why"] for r in left_out}
        for rec in sel_out.get("forced", []):
            rec["timed"] = rec["pid"] in covered
            if not rec["timed"]:
                rec["why"] = why_of.get(rec["pid"], why_left)
    split = marks_split_warning(shards)
    if split:
        warnings.append(split)
    # D2.3 / D2.4: a timed block, mark or bracket whose point no shard holds says why.
    for key in ("sass_blocks", "marks"):
        for rec in sel_out.get(key) or ():
            pid = rec.get("pid")
            if rec.get("timed") and pid is not None and pid not in covered:
                rec["timed"] = False
                rec["why"] = next((r["why"] for r in left_out if r["pid"] == pid), why_left)
    return sel_out


def _measuring(final_shards) -> Dict[int, tuple]:
    """``{pid: (shard, PlannedPoint)}`` from the first measured shard that plans each point."""
    out: Dict[int, tuple] = {}
    for sh in final_shards:
        if sh.duration:
            continue
        for q in sh.planned:
            out.setdefault(q.point.pid, (sh, q))
    return out


def _keep_only(note: Optional[str], written, keep: Optional[str]):
    """``note`` without any of ``written`` (longest first), and ``keep`` once at the end."""
    text = note
    for n in sorted(set(written) | ({keep} if keep else set()), key=len, reverse=True):
        text = drop_note(text, n)
    if keep:
        text = add_note(text, keep)
    return text or None


def _settle_prod_drops(points, final_shards, warnings) -> None:
    """D4.6: a producer stamp reads as dropped only where the measuring shard dropped it.

    The capacity plan drops stamps the whole set cannot house; the point's own shard often
    houses them, and the note then sat beside a measured total (sgemm_tiled on B300). Every
    recorded drop note leaves; the measuring shard's own stays, with one warning for the
    points still without a stamp."""
    home_of = _measuring(final_shards)
    still = []
    for q in points:
        written = set(getattr(q, "prod_drop_notes", ()) or ())
        sh = home_of.get(q.pid, (None, None))[0]
        why = ((getattr(sh.allocation, "prod_dropped", None) or {}).get(q.pid)
               if sh is not None else None)
        keep = regplan_mod.prod_drop_note(why) if why is not None else None
        if not written and keep is None:
            continue
        q.note = _keep_only(q.note, written, keep)
        if keep is not None:
            still.append((q, why))
    if still:
        still.sort(key=lambda t: (-t[0].rank, t[0].pid))
        warnings.append(regplan_mod.prod_drop_warning([(q.pid, why) for q, why in still]))


def _settle_shard_facts(points, final_shards, *, emitted: bool = False):
    """A shard's decisions about a point speak for it only when that shard measures it.

    D4.5 chains and emitter choices are per shard but were written on the Point every shard
    shares (sgemm_tiled's anchor note once described shard 2 while its time came from shard 0).
    Every chain and emitter note leaves the point's note and the measuring shard's go back, in
    order. ``emitted``: the point's shape, why a wait kept one stamp and whether such a
    wait holds its producer stamp, settled after emission (which may drop that stamp), also
    become the measuring shard's."""
    home_of = _measuring(final_shards)
    for q in points:
        pp = home_of.get(q.pid, (None, None))[1]
        written = (set(getattr(q, "chain_notes", ()) or ())
                   | set(getattr(q, "shard_notes", ()) or ()))
        if written:
            keep = list(getattr(pp, "shard_notes", ()) or ())
            chain = getattr(pp, "chain_note", None)
            if chain:
                keep.append(chain)
            text = q.note
            for n in sorted(written | set(keep), key=len, reverse=True):
                text = drop_note(text, n)
            for n in keep:
                text = add_note(text, n)
            q.note = text or None
        if emitted and pp is not None:
            q.shape = shape_of(pp)
            q.wait_lost, q.wait_stamp = _wait_lost(q, pp)
            q.wait_producer = q.wait_lost is not None and pp.home_prod is not None


def immediate_latency_warning(points, shards, facts, latency: str) -> List[str]:
    """The plan warnings for the wait points whose total latency ``latency`` asked
    for and whose D8 immediate ring keeps no producer stamp (regplan._place_producer plans none
    for them). A point has a producer row only where the latency mode wants its total
    (points.py), so those are exactly the totals the ring drops. One warning names the points
    whose ring keeps both stamps (layout "pre-post"), whose exposed wait is measured; another
    names those whose ring keeps one stamp per firing (layout "single": a branch target's
    post-only ring), whose exposed wait is not measured either, so their sentence does not say
    it is (their disposition and the unmeasured sentence say it
    is not). The ring is the one of the point's measuring shard (``_measuring``), which its
    disposition and its producer drop settle from: a point that kept its ring in another shard
    only is not named."""
    if latency not in (LATENCY_TOTAL, LATENCY_TOTAL_GLOBAL):
        return []
    layout = {pid: q.ring.layout for pid, (_sh, q) in _measuring(shards).items()
              if q.ring is not None}
    out = []
    for both in (True, False):
        pts = sorted((q for q in points if q.pid in layout and q.kind in WAIT_KINDS
                      and q.producer_row is not None
                      and (layout[q.pid] == "pre-post") == both), key=lambda q: q.pid)
        if pts:
            out.append(immediate_latency_note(latency, pts, facts, exposed=both))
    return out


def immediate_latency_note(requested: str, pts, facts, exposed: bool = True) -> str:
    """The sentence for the wait points ``pts`` whose immediate ring keeps no producer stamp.
    ``exposed``: their ring keeps both stamps, so the sentence adds that the exposed wait is
    measured. Its last clause is said only of such points, and only when loops 'last' would
    time each one's last firing: its producer stamp is proven (not evidence) and sits in the
    point's own innermost loop, so it fires again each iteration. A producer before the loop,
    or in an outer one, would make that total span the earlier iterations too (points.py's
    producer pick). A post-only point gets no such clause: 'last' builds it as a branch
    target's single too, and nothing here shows what that build times."""
    one = len(pts) == 1
    text = (f"latency '{requested}': point{'' if one else 's'} "
            f"{', '.join(str(q.pid) for q in pts)} {'stores its' if one else 'store their'} "
            f"firings in an immediate ring, which holds no producer stamp, so "
            f"{'its' if one else 'their'} total latency is not measured")
    if not exposed:
        return text
    text += " (the exposed wait is)"
    heads = getattr(facts, "loop_header_row", None)
    if heads is not None and all(
            q.producer_row is not None and not q.producer_evidence
            and heads[q.producer_row] is not None and heads[q.producer_row] == heads[q.row]
            for q in pts):
        text += "; loops 'last' can measure the total of each warp's last firing"
    return text


#: THE STG STORE's words in the plan's note (D8): what it costs against the USTGR store.
#: The cycles are the reported case's GPU check of 2026-12-03, one test kernel of 24 trips with every loop point
#: in a ring, the duration control's kernel time taken off: +3,174 cycles a warp over 72 firings
#: on an RTX 5070 (sm_120a) and +2,184 over 48 on an H100 (sm_90a). The other points and the
#: exit block are in those sums, so a firing costs at most that.
STG_STORE_NOTE = ("; this arch has no USTGR, so each firing is stored with STG, which adds 4 rows "
                  "a firing to the USTGR store's (5 for a pair of stamps) and a wait for the "
                  "store (a firing costs about 45 cycles in all, measured on an RTX 5070 and an "
                  "H100), so its immediate-mode timings are not comparable with sm_100a's (THE "
                  "STG STORE, D8)")


#: THE BORROWED RING's words in the plan's note (D8): what a borrowed ring holds, then what it
#: costs against the USTGR store (``BORROWED_COST``, left out on an arch that stores with STG,
#: whose firing already ends with the wait and whose note names that), then the tail. They are
#: three strings so that no line puts a brace behind the word "rows", which the row-number scan
#: reads as a row number (tests/test_ktime_warnings.py).
BORROWED_NOTE = ("; {n} of the rings share one base pair and hold to every EXIT only a counter "
                 "(and, where the point is an anchor, its stamp registers): each firing takes its "
                 "other registers where they are dead at its own rows")
BORROWED_TAIL = " (THE BORROWED RING, D8)"
#: The cycles are measured: one test kernel of 15 borrowed rings and one of 2 rings that own their
#: registers, each through its duration control, on a B200 on 2026-12-03.
BORROWED_COST = (", which adds 2 rows a firing and a wait for the store (measured on a B200: at "
                 "most about 220 cycles a firing in one test kernel, against about 170 in another "
                 "whose rings own their registers)")


def immediate_note(stored, n_loop: int, rest: Optional[str], entry_scratch: bool = False,
                   mask_in_addr: bool = False, stg: bool = False, lent: int = 0) -> str:
    """The plan's ``loops: "immediate"`` warning and note: which loop points keep a ring, and
    that a ring keeps each warp's last RING_ENTRIES firings (item 3). ``rest``: why the
    other loop points stay 'last', or None. ``entry_scratch``: the rings' setup took its units
    on D8 THE ENTRY SCRATCH, and ``mask_in_addr``: each ring keeps its mask in its own
    address pair (D8 THE MASK IN THE ADDRESS), so a later refusal can be tied to either.
    ``stg``: the rings store with STG (THE STG STORE), and the note names its cost. ``lent``: how
    many of the rings are borrowed ones (THE BORROWED RING), whose cost it names too."""
    return (f"immediate: {len(stored)} of {n_loop} loop point(s) store each firing in a ring "
            f"that keeps each warp's last {RING_ENTRIES} (points "
            f"{', '.join(str(p) for p in stored)})"
            + (STG_STORE_NOTE if stg else "")
            + ("; the ring setup takes its 1 R, even UR pair and 2 URs from units dead at the "
               "entry row (THE ENTRY SCRATCH, D8)" if entry_scratch else "")
            + ("; each ring computes its slot in its own address pair, so the rings take no mask "
               "UR (THE MASK IN THE ADDRESS, D8)" if mask_in_addr else "")
            + (BORROWED_NOTE.format(n=lent) + ("" if stg else BORROWED_COST) + BORROWED_TAIL
               if lent else "")
            + (f"; the rest stay 'last': {rest}" if rest else ""))


def _wait_lost(q, pp) -> tuple:
    """``(cause, stamp side)`` when the measuring shard kept one stamp of wait point
    ``q``, so its exposed wait is not measured; ``(None, None)`` otherwise. A cause no site
    recorded is "one_stamp", and a shared-memory ring's arrival stamp is "ring_arrival"."""
    if q.kind not in WAIT_KINDS or shape_of(pp) != SHAPE_SINGLE:
        return None, None
    cause = pp.wait_lost or ("ring_arrival" if pp.smem_ring is not None else "one_stamp")
    return cause, pp.wait_stamp


def _freeze_shapes(final_shards) -> None:
    """Freeze each shard's shapes before emission: an emitter changes a shape for its own shard,
    and the next shard must read its own, not the Point's."""
    for sh in final_shards:
        for q in sh.planned:
            if q.shape is None:
                q.shape = q.point.shape


def _unhomable_why(homes, detail) -> str:
    """Why a point the plan could not home alone is not measured; more shards cannot help."""
    detail = str(detail or "")
    if len(detail) > 240:
        # Cut at a word and mark it: a bare slice once left brackets open.
        detail = detail[:240].rsplit(" ", 1)[0] + " …"
    if homes == reghome_mod.HOMES_UNIFORM:
        return (f"homes='uniform' and no uniform register can hold its stamp ({detail})")
    if homes == reghome_mod.HOMES_REGISTER:
        return (f"homes='register' and no ordinary register lives "
                f"from its capture to every EXIT ({detail})")
    return (f"no free register window at its capture rows even with the whole budget ({detail}); "
            f"it was planned alone, so a non-quick or sharded capture cannot measure it either")


def _finish_budget(budget, facts, sel, max_shards, selection=None, loops="last"):
    """Complete one isolated candidate using the same decisions build consumes."""
    points = budget["points"]
    warnings, left_out = [], []
    prefer_r = budget["prefer_r"]
    lv = budget["lv"]
    exit_units, kit_units = budget["exit_units"], budget["kit_units"]
    ring_regs = budget["ring_regs"]
    rp_all = budget["rp_all"]
    budget_clock.left()
    warnings += budget["warnings"]
    for q, note, anchor in zip(points, budget["notes"], budget["anchors"]):
        q.note = note
        q.anchor = anchor
    grow = lv.grow
    capacity = rp_all.slots
    warnings += [w for w in rp_all.warnings
                 if not w.startswith("anchor points ")
                 # D4.6: settled against the final shards
                 and not w.startswith(regplan_mod.PROD_DROP_WARNING)]
    unhomable = budget["unhomable"]
    if unhomable:
        by_pid = {p.pid: p for p in points}
        for pid, lo in sorted(unhomable.items()):
            q = by_pid[pid]
            q.anchor = False
            why = _unhomable_why(budget.get("homes"), lo.detail)
            warnings.append(f"pid {pid} ({q.kind} {row_ref(q.row)}, {q.pc}) is not measured: "
                            f"{why}")
            left_out.append({"pid": pid, "row": q.row, "pc": q.pc, "kind": q.kind, "why": why})
            if q.forced:
                q.note = f"forced: {why}"
                if sel.quick:
                    raise KtimeError("ktime_selection",
                                     f"points.force names {q.pc} ({row_ref(q.row)}) and quick "
                                     f"mode cannot time it: {why}. Fix: drop quick, or force a "
                                     f"different row", {"pc": q.pc, "row": q.row})
                warnings.append(_forced_not_measured(q, why))
        points[:] = [q for q in points if q.pid not in unhomable]
    smem_ring = budget.get("smem_ring")
    ring_pids = ({smp["pid"] for b in smem_ring.batches for smp in b.samples}
                 if smem_ring is not None else set())
    first_out = {lo.pid for lo in rp_all.leftover}

    def fit_and_plan(pts_all, cap, warns):
        """``(final shards, ring_lost, runs the fitter cut)`` at ``cap`` homes."""
        fit_pts = [q for q in pts_all if q.pid not in ring_pids]
        # D17: a direct capture is one shard whatever its leftovers.
        shards_pts = ([list(fit_pts)] if not rp_all.leftover or budget.get("direct")
                      else _fit_shards(fit_pts, cap, max_shards, warns, first_out=first_out,
                                       quick=sel.quick))
        runs = len(shards_pts)
        if ring_pids:
            # D14: ring points own no home, so they cost the fitter nothing and ride shard 0.
            shards_pts[0] = sorted(shards_pts[0] + [q for q in pts_all if q.pid in ring_pids],
                                   key=lambda q: q.row)
        lost: Dict[int, str] = {}
        shards = _plan_final_shards(pts_all, facts, shards_pts, rp_all=rp_all, kit_units=kit_units,
                                    exit_units=exit_units, ring_regs=ring_regs,
                                    grow=grow, prefer_r=prefer_r,
                                    max_shards=max_shards, register_plan=budget["register_plan"],
                                    warnings=warns,
                                    word_cap=budget.get("word_cap"), ring_lost=lost,
                                    loop_clocks=budget.get("loop_clocks"),
                                    smem_ring=smem_ring, timebase=budget.get("timebase", "on"),
                                    rank_word=bool(sel.warps.groups or sel.warps.counted),
                                    entry_timer=budget.get("entry_timer", False))
        return shards, lost, runs

    # THE MEASURED REFIT (D6): not in quick mode or with a shared-memory ring.
    chosen, warnings, (final_shards, ring_lost, _runs), budget["fit"] = \
        _measured_refit(points, capacity, max_shards, fit_and_plan,
                        warnings, refit=(bool(rp_all.leftover)
                                         and smem_ring is None
                                         and not sel.quick))
    if chosen is not points:
        points[:] = chosen
    # Producer drops and per-shard facts settle on the plan the refit kept.
    _settle_prod_drops(points, final_shards, warnings)
    _settle_shard_facts(points, final_shards)
    ring_denied = dict(budget.get("ring_denied") or {})
    ringed = {q.point.pid for sh in final_shards if not sh.duration
              for q in sh.planned if q.ring is not None}
    _apply_ring_notes(points, ringed, budget.get("ring_cand") or {}, warnings)
    for pid, why in rp_all.immediate_denied.items():
        # THE STG STORE's shortage is of R at the store's rows, with the uniform home written
        ring_denied.setdefault(pid, why if why.startswith((STG_SHORT, LEND_SHORT)) else
                               f"no uniform home is written at its capture site ({why})")
    # A ring candidate whose shard found no immediate home keeps its ordinary shape; say so,
    # so its candidate note does not read as a ring.
    ring_regs = budget.get("ring_regs") or {}
    for sh in final_shards:
        if sh.duration:
            continue
        for q in sh.planned:
            pid = q.point.pid
            if pid in ring_regs and q.ring is None:
                why = ring_lost.get(pid) or sh.allocation.immediate_denied.get(
                    pid, "no uniform home is written at its capture site")
                ring_denied.setdefault(pid, f"no ring in shard {sh.shard}: {why}")
                q.point.note = add_note(q.point.note, f"NO RING in shard {sh.shard}: {why}")
    selection = _capture_selection(points, final_shards, sel,
        copy.deepcopy(selection or {}), left_out, warnings, loops,
        ring_denied=ring_denied, ring_state=budget.get("ring_state"))
    for key in ("register_plan", "notes", "anchors"):
        budget.pop(key)
    budget.update(points=points, warnings=warnings, left_out=left_out, final_shards=final_shards,
                  selection=selection, ring_lost=dict(ring_lost))
    return budget


def _named(q) -> bool:
    """Asked for by row: forced, or an anchors.pcs anchor. D2.1: no capacity rule drops it."""
    return bool(q.forced or q.pinned)


def _optional_anchors(points) -> list:
    """Wait anchors the caller did not name, lowest rank first (D2.1: named points win)."""
    return sorted([q for q in points if q.anchor and not _named(q)
                   and q.kind in shard_mod.PAIR_KINDS], key=lambda q: (q.rank, -q.pid))


def _step_down(d, warnings: List[str], why: str) -> None:
    d.anchor = False
    warnings.append(f"pid {d.pid} ({d.kind} {row_ref(d.row)}) is no longer an anchor: {why}")


def _unhomable(points, pids, leftover_of, warnings: List[str]) -> dict:
    """Which homeless ``pids`` fit no shard, planned alone with the anchors every shard carries
    (``leftover_of(pts)``: the leftover of pts' plan, all this reads of it).

    D2.1: a named point wins over optional wait anchors, which step down one by one until it
    fits. Named points go first, so later verdicts see the anchors that are left.
    -> ``{pid: Leftover}``."""
    by_pid = {q.pid: q for q in points}
    out = {}
    anchors = [c for c in points if c.anchor]
    # The entry wins like a named point: every word is read relative to it.
    wins = lambda q: _named(q) or q.kind == "entry"  # noqa: E731
    for pid in sorted(pids, key=lambda pid: not wins(by_pid[pid])):
        q = by_pid[pid]
        while True:
            core = [c for c in anchors if c is not q]
            lo = next((x for x in leftover_of(core + [q])
                       if x.pid == pid and x.reason == "no_home"), None)
            if lo is None:
                break
            give = _optional_anchors(core) if wins(q) else []
            if not give:
                out[pid] = lo
                break
            _step_down(give[0], warnings,
                       f"the {'entry' if q.kind == 'entry' else 'forced'} pid {q.pid} "
                       f"({q.kind} {row_ref(q.row)}, "
                       f"{q.pc}) needs its register window")
            anchors = [c for c in points if c.anchor]
    return out


def _remove_point(pts: list, v) -> None:
    """``pts.remove(v)`` comparing pids before whole dataclasses: a fit dropping hundreds of
    points one at a time compared every field of every point on each drop."""
    for i, q in enumerate(pts):
        if q is v or (q.pid == v.pid and q == v):
            del pts[i]
            return
    raise ValueError("list.remove(x): x not in list")


def _fit_shards(points, capacity: int, max_shards: int, warnings: List[str], first_out=frozenset(),
                *, quick: bool = False):
    """Shard with the budget we have, dropping by name until ``max_shards`` holds.

    Producer stamps go first, then wait anchors (lowest rank first) if the anchors alone do not
    fit, then non-anchor points (``first_out`` before those the full plan homed). A named point
    is never dropped (D2.1): optional points and then optional anchors give way to it. Only
    entry + exits not fitting refuses."""
    pts = list(points)
    named = [p for p in pts if _named(p)]
    wait_anchors = sorted([p for p in pts if p.anchor and p.kind in shard_mod.PAIR_KINDS],
                          key=lambda q: (_named(q), q.rank))

    def quick_refusal(why: str) -> KtimeError:
        """D2.1: in quick mode a named point that cannot fit refuses by name."""
        if not (quick and named):
            return None
        return KtimeError("ktime_selection",
                          f"quick mode builds ONE shard of {capacity} homes and the point(s) the "
                          f"caller named "
                          + ", ".join(f"{p.pc} ({row_ref(p.row)})" for p in named[:4])
                          + f" do not fit beside the anchors ({why}). Fix: drop quick, lower "
                            f"anchors.top_waits, or skip other points", {"capacity": capacity})

    def drop_stamp(which, why: str, n: int = 1) -> int:
        """D4.6: drop the ``n`` lowest-ranked producer stamps of ``which``; -> how many went."""
        gone = _stamp_order(which)[:n]
        for v in gone:
            v.producer_row = None
            v.producer_why = why
            v.note = add_note(v.note, f"producer stamp dropped: {why}")
            warnings.append(f"no producer stamp for pid {v.pid} ({v.kind} {row_ref(v.row)}): {why}")
        return len(gone)

    while True:
        try:
            shards = shard_mod.assign_shards(pts, capacity, limit=max_shards)
            break
        except KtimeError as e:
            if e.code != "ktime_no_budget":
                raise
            if drop_stamp([p for p in pts if p.anchor],
                          f"the register budget ({capacity} homes) cannot "
                          f"hold every anchor with its producer stamp"):
                continue
            if wait_anchors:
                _step_down(wait_anchors.pop(0), warnings,
                           f"the register budget ({capacity} homes) "
                           f"cannot hold every anchor in every shard")
                continue
            # Every optional anchor stepped down: a named point takes an optional point's seat.
            # Without one the build refuses here: an anchors-only shard measures nothing new.
            optional = sorted([q for q in pts if not q.anchor and not _named(q)],
                              key=lambda q: (q.pid not in first_out, q.rank))
            if named and optional:
                v = optional[0]
                _remove_point(pts, v)
                warnings.append(f"dropped pid {v.pid} ({v.kind} {row_ref(v.row)}, rank "
                                f"{v.rank:.1f}): the register budget ({capacity} homes) cannot "
                                f"hold the anchors beside it")
                continue
            raise (quick_refusal(str(e)) or e)
    # Kept across the drops below: stamps never come back once gone, and the drop order is the
    # last one less the dropped point until an anchor steps down.
    stamps_left = True
    non = None
    # The drops below go in bulk when every point is its own pid, as in every plan; a list
    # naming one point twice drops one at a time, as it always did.
    distinct = len({q.pid for q in pts}) == len(pts)
    while len(shards) > max_shards:
        if stamps_left:
            # The stamps no cut could keep go before one cut, as the points do below.
            if drop_stamp(pts, f"the points must fit max_shards={max_shards}",
                          max(1, _sure_stamp_drops(pts, capacity, max_shards) if distinct
                              else 1)):
                shards = shard_mod.assign_shards(pts, capacity, limit=max_shards)
                continue
            stamps_left = False
        if non is None:
            non = sorted([p for p in pts if not p.anchor and not _named(p)],
                         key=lambda q: (q.pid not in first_out, q.rank))
        if not non:
            # Only named points and anchors left: a named point takes an optional anchor's seat.
            give = _optional_anchors(pts) if named else []
            if give:
                _step_down(give[0], warnings,
                           f"the point(s) the caller named must fit max_shards={max_shards}")
                non = None
                shards = shard_mod.assign_shards(pts, capacity, limit=max_shards)
                continue
            refusal = quick_refusal(f"{len(shards)} shards would be needed")
            if refusal is not None:
                raise refusal
            raise KtimeError("ktime_no_budget",
                             f"{len(shards)} shards needed for the anchors alone with capacity "
                             f"{capacity} homes; max_shards={max_shards}")
        # THE DROPS NO COUNT CAN STOP: while the fitter's floor (which never grows as points
        # leave) is over max_shards, those drops happen whatever the cut; cut once after them.
        drops = non[:max(1, _sure_drops(pts, non, capacity, max_shards))]
        del non[:len(drops)]
        if distinct:  # one pass, not a list.remove per drop: ``non`` holds ``pts``'s objects
            gone = {id(v) for v in drops}
            pts[:] = [q for q in pts if id(q) not in gone]
        else:
            for v in drops:
                _remove_point(pts, v)
        warnings.extend(f"dropped pid {v.pid} ({v.kind} {row_ref(v.row)}, rank "
                        f"{v.rank:.1f}) to fit max_shards={max_shards}" for v in drops)
        shards = shard_mod.assign_shards(pts, capacity, limit=max_shards)
    return shards


def _stamp_order(pts) -> list:
    """D4.6: the producer stamps of ``pts`` in the order the fitter drops them."""
    return sorted([p for p in pts if p.producer_row is not None], key=lambda q: (q.rank, -q.pid))


def _first_fit(n: int, floor_after, max_shards: int) -> int:
    """The fewest of ``n`` drops after which ``floor_after(j)`` (a floor that never grows with
    ``j``) is at most ``max_shards``: every drop before it happens whatever the cut. 0 when the
    floor says nothing."""
    f0 = floor_after(0)
    if f0 is None or f0 <= max_shards:
        return 0
    lo, hi = 0, n
    f = floor_after(hi)
    if f is not None and f > max_shards:
        return n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        f = floor_after(mid)
        if f is not None and f > max_shards:
            lo = mid
        else:  # fits, or no floor: no drop past it is sure
            hi = mid
    return hi


def _sure_drops(pts, order, capacity: int, max_shards: int) -> int:
    """How many of ``order``'s first points ``_fit_shards`` drops before any cut could fit:
    bisect for the largest j with ``shard.runs_floor`` still over ``max_shards``."""
    def floor_without(j):
        gone = {id(q) for q in order[:j]}
        return shard_mod.runs_floor([q for q in pts if id(q) not in gone], capacity)
    return _first_fit(len(order), floor_without, max_shards)


def _sure_stamp_drops(pts, capacity: int, max_shards: int) -> int:
    """How many producer stamps (lowest rank first) ``_fit_shards`` drops before any cut could
    fit: a 16k-row kernel dropped ~2,000 one cut each. Two marked points or more leave
    runs_floor no answer; the weight floor holds there, and a stamp never changes the marks."""
    order = _stamp_order(pts)
    marked = sum(1 for p in pts if not p.anchor and shard_mod._marked(p)) > 1
    floor = shard_mod.weight_floor if marked else shard_mod.runs_floor
    return _first_fit(len(order), lambda j: floor(
        pts, capacity, unstamped={id(q) for q in order[:j]}), max_shards)


def _overflowed(shards) -> bool:
    """Did a measured shard's own plan leave a point homeless (THE MEASURED REFIT's trigger)?"""
    return any(lo.reason == "no_home" for sh in shards if not sh.duration
               for lo in sh.allocation.leftover)


def _refit_key(shards) -> tuple:
    """THE MEASURED REFIT's order: fewer launches, more points, fewer couriers."""
    measured = [sh for sh in shards if not sh.duration]
    couriers = sum(len({id(h) for q in sh.planned for h in point_homes(q)
                        if h.courier}) for sh in measured)
    return (-len(measured), len(_planned_ids(shards)), -couriers)


def _measured_refit(points, capacity: int, max_shards: int, fit_and_plan,
                    warnings: list, *, refit: bool):
    """THE MEASURED REFIT (D6): the fitter's capacity is the full plan's homes, which early runs
    may not reach. When a shard's plan leaves points homeless and a launch is left, cut once
    more at the largest capacity giving one more run, from the points as they were before the
    first fit, and keep the better plan (a large MoE expert kernel: every point in 4 launches with 173
    couriers instead of 5 launches with 222).
    -> ``(points, warnings, (shards, ring_lost, runs), fit_info)`` of the plan kept."""
    pristine = copy.deepcopy(points) if refit else None
    base = list(warnings)
    first = fit_and_plan(points, capacity, warnings)
    info = dict(capacity=capacity, runs=first[2])
    if not (refit and first[2] < max_shards and _overflowed(first[0])):
        return points, warnings, first, info
    cap2 = _tighter_capacity(pristine, capacity, first[2], max_shards)
    if cap2 is None:
        return points, warnings, first, info
    warns2 = list(base)
    alt = fit_and_plan(pristine, cap2, warns2)
    taken = _refit_key(alt[0]) > _refit_key(first[0])
    info["refit"] = dict(capacity=cap2, runs=alt[2], taken=taken)
    if taken:
        return pristine, warns2, alt, info
    return points, warnings, first, info


def _tighter_capacity(points, capacity: int, runs: int, max_shards: int) -> Optional[int]:
    """The largest capacity under ``capacity`` cutting more than ``runs`` runs that still fits."""
    def cut(c):
        try:
            return len(shard_mod.assign_shards(points, c))
        except KtimeError:
            return None  # the anchors alone do not fit
    lo, hi, best = 1, capacity - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        n = cut(mid)
        if n is None or n > runs:
            if n is not None:
                best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    if best is None or cut(best) > max_shards:
        return None
    return best
