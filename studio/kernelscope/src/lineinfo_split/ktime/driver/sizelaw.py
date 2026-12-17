"""THE SIZE LAW: warp slots, the read-back budget and the direct record's sizing advice."""
from __future__ import annotations

import dataclasses
import json
from typing import Optional, Sequence

from ... import abi as _abi_mod
from .. import epilogue as epi_mod
from .. import preflight as preflight_mod
from ..model import (
    FILE_HEADER, ring_plans_on, ATOMIC_FEED_MEASURED, KtimeError, WarpFilter, slot0_offset)


def warp_slot_count(grid, block, warps: WarpFilter = WarpFilter()) -> int:
    """Warp slots the buffer holds under the filter's ctas, ranges and caps."""
    gx, gy, gz = (list(grid) + [1, 1, 1])[:3]
    bx, by, bz = (list(block) + [1, 1, 1])[:3]
    wpb = (bx * by * bz + 31) // 32
    n_ctas = gx * gy * gz
    if n_ctas * wpb >= 1 << 32:
        # The slot math keeps the global warp index in one 32-bit UR.
        raise KtimeError("ktime_no_budget",
                         f"the grid has {n_ctas * wpb} warps; the warp index must fit 32 bits")
    if warps.ctas is not None:
        lo, hi = warps.ctas
        if hi >= n_ctas:
            raise KtimeError("ktime_selection",
                             f"warps.ctas [{lo}, {hi}] is outside the grid: it has {n_ctas} "
                             f"block(s), 0..{n_ctas - 1}; the nearest valid range is "
                             f"[{min(lo, n_ctas - 1)}, {n_ctas - 1}]",
                             {"ctas": [lo, hi], "blocks": n_ctas})
        n_ctas = hi - lo + 1
    if warps.warp_in_cta is not None:
        if not 0 <= warps.warp_in_cta < wpb:
            raise KtimeError("ktime_selection",
                             f"warps.warp_in_cta={warps.warp_in_cta} is outside "
                             f"the block: it has {wpb} warp(s), 0..{wpb - 1}")
        wpb = 1
    slots = n_ctas * wpb
    if warps.ranges:
        total = gx * gy * gz * wpb
        if total >= 1 << 31:
            # The range chain parks an out-of-range warp at t - total, which must wrap at or
            # past the discard slot.
            raise KtimeError("ktime_selection",
                             f"warps.warp_ranges / cta_ranges need a grid under 2^31 warps (this "
                             f"one has {total})", {"warps": total})
        segs = warps.segments(wpb)
        last = segs[-1][0] + segs[-1][1] - 1
        if last >= total:
            key = "warp_ranges" if warps.warp_ranges is not None else "cta_ranges"
            raise KtimeError("ktime_selection",
                             f"warps.{key} reaches past the grid: it has {total} warps "
                             f"({gx * gy * gz} block(s) of {wpb})",
                             {key: warps.request()[key], "warps": total})
        slots = sum(n for _f, n in segs)
    if warps.tail_ctas is not None:
        tlo, thi = warps.tail_ctas
        if thi != gx * gy * gz - 1 or tlo <= (warps.ctas or (0, -1))[1]:
            # The block's range test has no upper bound: the tail must end at the last block.
            raise KtimeError("ktime_selection",
                             f"warps.tail_ctas [{tlo}, {thi}] must start after warps.ctas and end "
                             f"at the grid's last block ({gx * gy * gz - 1})",
                             {"tail_ctas": [tlo, thi], "blocks": gx * gy * gz})
        slots += (thi - tlo + 1) * wpb
    if warps.max_warps is not None:
        # The ring math's sign trick needs every count and the cap under 2^31.
        if n_ctas * wpb >= 1 << 31 or warps.max_warps >= 1 << 31:
            raise KtimeError("ktime_no_budget",
                             f"counted mode keeps the count in a signed 32-bit word: the grid "
                             f"({n_ctas * wpb} warps) and warps.max_warps ({warps.max_warps}) "
                             f"must stay under 2^31")
        per = warps.slots_per_domain
        if warps.smids is not None:
            # Fixed layout: SM s owns slots [s * per, (s + 1) * per) even when the grid has
            # fewer warps; a min() here once let SM 3 write past an 8-slot buffer.
            lo, hi = warps.smids
            return (hi - lo + 1) * per
        slots = min(slots, per)
    return slots


def _table_words(warps: WarpFilter) -> int:
    """Per-SM counter words before slot 0, padded so slot 0 stays 32-byte aligned."""
    if not (warps.counted and warps.smids is not None):
        return 0
    lo, hi = warps.smids
    return (-(-(hi - lo + 1) // epi_mod.SLOT_ALIGN_WORDS) * epi_mod.SLOT_ALIGN_WORDS)


def mib_text(nbytes: int) -> str:
    """Whole MiB, else KiB: a 64 KiB budget is not '0 MiB'."""
    if nbytes >= (1 << 20) and nbytes % (1 << 20) == 0:
        return f"{nbytes >> 20} MiB"
    if nbytes >= (1 << 20):
        return f"{nbytes / (1 << 20):.1f} MiB"
    return f"{nbytes / 1024:.0f} KiB"


def dual_table_words(grid, block) -> int:
    """THE DUAL LAYOUT: one 16-byte lifetime record per warp of the grid before slot 0."""
    gx, gy, gz = (list(grid) + [1, 1, 1])[:3]
    bx, by, bz = (list(block) + [1, 1, 1])[:3]
    warps = gx * gy * gz * ((bx * by * bz + 31) // 32)
    return (-(-(4 * warps) // epi_mod.SLOT_ALIGN_WORDS) * epi_mod.SLOT_ALIGN_WORDS)


def direct_size_words(shard, exit_rows: int, *, dual_plan: bool, words_per_warp: int,
                      log: Optional[dict], copy_exits: Optional[int] = None) -> dict:
    """``direct.size_record``'s word arguments for a finished direct plan.

    Exact ("plan") from the shard's slots; a dual copy is exact only with ``copy_exits``,
    else the single copy's words are an upper bound ("estimate"): an estimate once promised
    K=1024 for a range the build makes a dual copy with no log."""
    from .. import direct as direct_mod
    lw = None
    if shard is not None and (not dual_plan or copy_exits is not None):
        lw = direct_mod.layout_words(
            shard, exit_rows, copy_exits=copy_exits if dual_plan else None)
    if lw is not None:
        return {"words_per_warp": int(lw[0]), "dual_words_per_warp": int(lw[1]), "basis": "plan",
                "exits": 0}
    if shard is not None and dual_plan:
        own = direct_mod.layout_words(shard, exit_rows)
        if own is not None:
            return {"words_per_warp": int(own[0]), "dual_words_per_warp": int(own[0]),
                    "basis": "estimate", "exits": 0}
    return {"words_per_warp": int(direct_mod.fixed_words(words_per_warp, log)),
            "dual_words_per_warp": None, "basis": "estimate",
            "exits": 0 if dual_plan else int(exit_rows)}


def _direct_size_of(shards, logged: bool, exits: int = 0, exit_rows: Optional[int] = None,
                    words_per_warp: int = 0, dual_plan: bool = False,
                    copy_exits: Optional[int] = None) -> dict:
    """What THE SIZE LAW's direct refusal sizes its advice from (direct.size_record)."""
    sh = next((s for s in shards if not getattr(s, "duration", False)
               and getattr(getattr(s, "allocation", None), "direct", None) is not None), None)
    dp = sh.allocation.direct if sh is not None else None
    # A plan with no loop point and no log fallback has nothing to log, so its advice sizes
    # no log (k_ldg's range was 2.25x too narrow otherwise).
    logs = dp is not None and bool(dp.log or dp.log_fallback
                                   or any(q.point.loop_header is not None for q in sh.planned))
    out = {"log": (dict(dp.log) if dp is not None and dp.log else None), "logged": bool(logged)
           and logs, "record": (dp.record if dp is not None else None), "exits": int(exits)}
    out["size_kw"] = direct_size_words(sh, int(exits if exit_rows is None else exit_rows),
                                       dual_plan=dual_plan, words_per_warp=words_per_warp
                                       or (sh.words_per_warp if sh else 0), log=out["log"],
                                       copy_exits=copy_exits)
    return out


def _direct_fit(budget_b: int, fixed: int, grid, block, wf, logged: bool, exits: int = 0,
                size_kw: Optional[dict] = None, log_k: Optional[int] = None) -> Optional[dict]:
    """The widest range that fits (keeping a firing log when logged; with ``log_k``,
    one whose record holds that K), or None."""
    from .. import direct as direct_mod
    loops = "immediate" if logged else "last"
    kw = dict(size_kw or {"words_per_warp": fixed, "exits": exits, "basis": "estimate"})
    words = kw.pop("words_per_warp")
    if log_k is not None:
        try:
            return direct_mod.size_record(budget_b, words, grid=grid, block=block, warps=wf,
                                          loops="immediate", log_k=log_k, **kw)["fit_ranges"]
        except KtimeError:
            return None
    try:
        fit = (direct_mod.size_record(budget_b, words, grid=grid, block=block, warps=wf,
                                      loops=loops, want_log_k=direct_mod.LOG_K_MIN,
                                      **kw)["fit_ranges"] if logged else None)
        return fit or direct_mod.size_record(budget_b, words, grid=grid, block=block, warps=wf,
                                             loops=loops, **kw)["fit_ranges"]
    except KtimeError:
        return None


def _in_room(sized, budget_b: int, roomy: bool = True) -> tuple:
    """THE ROOM: what ``sized`` gives in the room an INLINE record has beside the
    numeric gate's outputs. ``sized(budget)`` -> ``(got, record_bytes)``.

    The outputs ride the record's dispatch when the caller counted them
    (``preflight.outputs_counted``), so ``got`` is sized against ``budget_b - outputs``. A
    record that is past the worker's inline cliff (``preflight.outputs_cliff``) at the whole
    budget rides the volume and is weighed alone, against the whole budget. So is every record
    when no outputs were counted, or when ``roomy`` is False (a direct log whose K the whole
    budget sizes). -> ``(got, outputs)``: ``outputs`` is the bytes that shrank the room, else
    None."""
    outputs = preflight_mod.outputs_share()
    cliff = preflight_mod.outputs_cliff()
    got, rec = sized(budget_b)
    if (not outputs or not roomy
            or (cliff is not None and rec is not None and rec > cliff)):
        return got, None
    return sized(max(0, budget_b - int(outputs)))[0], int(outputs)


def running_shards(shards, duration: bool = True) -> list:
    """The shards whose clock buffers the dispatch reads: all of them, or without the duration
    shard a plan drops (``duration`` False), which holds no share of the clock room then."""
    return [s for s in shards if duration or not getattr(s, "duration", False)]


def buffer_shapes(shards) -> list:
    """Each clock buffer a plan's ``shards`` dispatch: ``(word bytes, ring bytes)`` per
    warp, its words and the global ring's bytes it carries, which the size law shares the
    read-back ceiling by."""
    return [(4 * int(s.words_per_warp),
             int(s.smem_ring.bytes) if s.smem_ring is not None and s.smem_ring.is_global else 0)
            for s in shards]


def _buffer_room(shapes: Optional[Sequence[tuple]], direct: bool, head: int,
                 ring: bool = True) -> int:
    """The bytes the largest clock buffer may hold: where the dispatch may bring back
    more than the budget, its part of what the ceiling holds past the outputs read whole, in
    proportion to its bytes per warp (``buffer_shapes``: words, and the ring's bytes where
    ``ring``, as the caller's need counts them), since every buffer captures the same warps
    (``preflight.clock_share``), so the record keeps every warp where it kept the first CTAs;
    else, and with no ``shapes``, the budget. Every buffer is counted with the caller's fixed
    ``head``, the largest any of them has, so the share is never more than the dispatch holds. A
    direct capture is planned under the ceiling already (``check.direct_budget``), so its buffer
    holds the budget."""
    from .. import runner as runner_mod
    budget_b = runner_mod.readback_budget_bytes()
    if not shapes or direct:
        return budget_b
    per_warp = [w + (r if ring else 0) for w, r in shapes]
    return preflight_mod.clock_share(budget_b, _abi_mod.readback_ceiling_bytes(), per_warp,
                                     preflight_mod.outputs_whole(len(per_warp)), head)


def holds_every_warp(sel, grid, block, max_words: int, shapes: Sequence[tuple],
                     dual: bool = False) -> bool:
    """Does a record of ``max_words`` per warp hold every warp ``sel`` asks for, as the run
    reads its clock buffers (``shapes``, one per running shard) back? The largest must be within
    the room :func:`_resolve_warp_mode` gives it, which is the size law's own test of a plain
    record (no groups, not counted, not direct). Then come the run path's own tests: every buffer
    within the budget or all of them within the spare (``preflight.clocks_fit``), and the
    dispatch's inline bytes within its limit (``check._dispatch_limit``). That limit is the
    ceiling where only the buffers' sum is past the budget, else the budget. A buffer past the
    worker's inline cliff rides the volume, each buffer judged on its own, and the outputs are
    counted lean for every launch that reads them (``outputs_share``), which the runner reads
    whole only where that fits. The ring refit asks this without the law's escape that leaves a
    record whole for the after-plan check to refuse."""
    from .. import runner as runner_mod
    l_words = dual_table_words(grid, block) if dual else 0
    head = FILE_HEADER + 4 * l_words
    slots = warp_slot_count(grid, block, sel.warps)
    if head + 4 * int(max_words) * slots > _buffer_room(shapes, False, head):
        return False
    budget_b = runner_mod.readback_budget_bytes()
    ceiling_b = _abi_mod.readback_ceiling_bytes()
    bufs = [head + (w + r) * slots for w, r in shapes]
    if not preflight_mod.clocks_fit(budget_b, ceiling_b, bufs,
                                    preflight_mod.outputs_whole(len(bufs))):
        return False
    lean = int(preflight_mod.outputs_share(len(bufs)) or 0)
    limit = ceiling_b if ceiling_b > budget_b and lean <= budget_b else budget_b
    cliff = preflight_mod.outputs_cliff()
    return sum(b for b in bufs if cliff is None or b <= cliff) + lean <= limit


def _resolve_warp_mode(sel, grid, block, arch, max_words, warnings,
                       ring: bool = False, immediate: bool = False,
                       direct: bool = False, direct_log_k: Optional[int] = None,
                       dual: bool = False, direct_size: Optional[dict] = None,
                       global_ring_bytes: int = 0, shapes: Optional[Sequence[tuple]] = None):
    """THE SIZE LAW -> ``(sel, warp_slots, table_words)``. ``shapes``: each clock buffer of
    the dispatch (``buffer_shapes`` of the planner's shards), whose largest record may hold its
    part of the read-back ceiling in proportion to its bytes per warp (``_buffer_room``);
    without them a record holds the budget.

    The default captures every warp and needs the whole buffer read back within the result-leg
    budget. When it does not fit, a request without groups or ctas narrows to the first K CTAs
    that fit and warns (large grids need not capture every warp); a user's ctas range
    refuses. Such a request also narrows when its record fits the budget alone but not beside
    the numeric gate's outputs, which an inline record shares its dispatch with; and K is sized
    in the room those outputs leave (``_in_room``), so the plan's own range never
    overflows the dispatch; where not even one CTA fits beside them, or loops='immediate'
    cannot narrow, such a record stays whole. A direct capture decides on the record alone, and
    only its refusal advice weighs the outputs; one with groups decides on the record alone.
    Groups fall back by order: ``by: exit``
    (or per-SM) goes to counted mode with a late ring (THE RING LAW); ``by: entry`` keeps head
    and tail CTA ranges by launch order. ``immediate`` stores from inside loops at the grid
    slot, which no filter can narrow, so it refuses instead."""
    wf = sel.warps
    warp_slots = warp_slot_count(grid, block, wf)
    l_words = dual_table_words(grid, block) if dual else 0
    if direct and (wf.ctas is not None or wf.ranges):
        # The discard slot after the ranges, plus THE DISCARD SPREAD's lines.
        from .. import direct as direct_mod
        warp_slots += 1 + direct_mod.discard_extra_slots(max_words)
    if not wf.counted:
        from .. import runner as runner_mod
        need = FILE_HEADER + 4 * l_words + 4 * max_words * warp_slots
        if global_ring_bytes:
            need += (2 + warp_slots) * int(global_ring_bytes)
        budget_b = runner_mod.readback_budget_bytes()
        # every buffer's fixed bytes: the header, the dual table and the ring's two fixed rings
        fixed_b = FILE_HEADER + 4 * l_words + 2 * max([int(global_ring_bytes)]
                                                      + [r for _, r in shapes or ()])
        room_b = _buffer_room(shapes, direct, fixed_b)
        spare = room_b > budget_b               # the outputs have a room of their own
        over = need > room_b
        # a record that fits alone but not in the room an inline record has beside the
        # numeric gate's outputs narrows too, or the after-plan check refuses the dispatch. Only
        # where the build narrows by itself: no groups, no ctas of the user's, not direct.
        beside_only = (not over and not spare and not direct and not wf.groups and wf.ctas is None
                       and not _in_room(lambda b: (need <= b, need), budget_b)[0])
        if over or beside_only:
            mib = need / (1 << 20)
            budget = mib_text(room_b)
            ring_advice = (" (a smaller ring_bytes shrinks the words per warp)" if ring else "")
            if direct or not wf.groups:
                gx, gy, gz = (list(grid) + [1, 1, 1])[:3]
                bx, by, bz = (list(block) + [1, 1, 1])[:3]
                wpb = 1 if wf.warp_in_cta is not None else (bx * by * bz + 31) // 32
                per_cta = (4 * max_words + int(global_ring_bytes)) * wpb
                if direct:
                    # The build never narrows a direct capture (the request's ranges are
                    # the record); the refusal leads with the widest range that fits.
                    from .. import direct as direct_mod
                    dsize = direct_size or {}
                    fixed = direct_mod.fixed_words(max_words, dsize.get("log"))
                    asked = dsize.get("log_k_asked")
                    if asked is not None and not (dsize.get("log") or {}).get("K"):
                        asked = None  # no log placed for a reason other than the budget
                    # the numeric gate's outputs ride the same dispatch when the caller
                    # counted them (preflight.outputs_share), so a range is sized in the room an
                    # INLINE record has (one past the worker's volume cliff rides alone). Never
                    # for a log whose K the budget sizes: the build's K comes from the whole
                    # budget, and a range sized in the room would promise another K.
                    outputs = preflight_mod.outputs_share()
                    logged = bool(dsize.get("logged"))
                    exits_n = int(dsize.get("exits") or 0)
                    roomy = asked is not None or not logged
                    size_kw = dsize.get("size_kw")

                    def fit_at(b):
                        f = _direct_fit(b, fixed, grid, block, wf, logged, exits_n,
                                        size_kw=size_kw, log_k=asked)
                        return f, (f["record_bytes"] if f else None)
                    fit = _in_room(fit_at, budget_b, roomy)[0]
                    filtered = wf.ctas is not None or bool(wf.ranges)
                    # Never offer a range the per-point rebuild refuses.
                    offer = None if dsize.get("record") == "rebuild" else fit
                    k_kw = dict(size_kw or {"words_per_warp": fixed, "exits": exits_n,
                                            "basis": "estimate"})
                    k_words = k_kw.pop("words_per_warp")

                    def k_at(b):
                        k = direct_mod.largest_log_k(b, k_words, grid=grid, block=block, warps=wf,
                                                     **k_kw)
                        return k, (direct_mod.size_record(
                            b, k_words, grid=grid, block=block, warps=wf, loops="immediate",
                            log_k=k, **k_kw)["record_bytes"] if k else None)
                    log_k_fit = _in_room(k_at, budget_b, roomy)[0] if asked is not None else None
                    head = (f"capture_mode 'direct': log_k {asked}: " if asked is not None
                            else "capture_mode 'direct': ")
                    raise KtimeError("ktime_no_budget",
                                     f"{head}the record holds {warp_slots} warp slots x "
                                     f"{max_words} words x 4 B = {mib:.1f} MiB, over the {budget} "
                                     f"read-back budget"
                                     + (f" (the numeric gate's outputs need {outputs} B of it "
                                        f"beside an inline record)" if outputs else "")
                                     + ". Fix: "
                                     + (direct_log_k_advice(asked, log_k_fit)
                                        if asked is not None else "")
                                     + direct_fit_advice(fit, need_bytes=need,
                                                         record=dsize.get("record"),
                                                         smids=wf.smids is not None,
                                                         outputs=outputs),
                                     {"buffer_bytes": need, "budget_bytes": budget_b,
                                      **({"outputs_bytes": int(outputs)} if outputs else {}),
                                      **({"log_k": int(asked), "log_k_fit": int(log_k_fit or 0)}
                                         if asked is not None else {}),
                                      "fit_ranges": offer, "warps_fit": offer["warp_slots"]
                                      if offer else 0,
                                      # the warps asked, which a fewer-warps run names
                                      # (serve/ktime_ops.py _fewer_warps)
                                      "warp_slots_asked": int(warp_slot_count(grid, block, wf)),
                                      "ctas_fit": (offer["warp_slots"] // max(1, wpb) if offer
                                                   and "cta_ranges" in offer["warps"] else 0),
                                      # PHASE 2's refit input; never a K the request named
                                      **({"direct_log_k": int(direct_log_k),
                                          "words_per_warp": int(max_words),
                                          "fixed_words": int(fixed), "warp_slots": int(warp_slots),
                                          "base_slots": int(warp_slot_count(grid, block, wf)),
                                          "filtered": bool(filtered),
                                          "table_bytes": 4 * int(l_words), "grid": list(grid),
                                          "block": list(block), "warps": wf.request() or None,
                                          "exits": int(dsize.get("exits") or 0),
                                          "head_bytes": FILE_HEADER} if direct_log_k
                                         and dsize.get("log") and asked is None else {})})

                def ctas_at(b):
                    fixed_head = FILE_HEADER + (2 * int(global_ring_bytes) if global_ring_bytes else 0)
                    k = max(0, (b - fixed_head) // per_cta)
                    return k, fixed_head + per_cta * min(k, gx * gy * gz)
                # the first K CTAs whose record fits beside the numeric gate's outputs,
                # or in the buffer's share of the ceiling, where the outputs have their own room
                k_fit, room_outputs = ((ctas_at(room_b)[0], None) if spare
                                       else _in_room(ctas_at, budget_b))
                beside = (f" (the numeric gate's outputs need {room_outputs} B of it beside an "
                          f"inline record)" if room_outputs else "")
                with_outputs = {"outputs_bytes": room_outputs} if room_outputs else {}
                if beside_only and (k_fit < 1 or immediate):
                    # The record fits the budget alone, and no narrowed range can sit beside the
                    # outputs (they leave no room for one CTA, as after the serve cut them to
                    # the budget, or loops='immediate', which cannot narrow). It stays whole, as
                    # without the outputs, and the after-plan check names them.
                    return sel, warp_slots, (l_words if dual else _table_words(wf))
                if wf.ctas is None and k_fit >= 1 and immediate:
                    raise KtimeError("ktime_no_budget",
                                     f"the grid holds {warp_slots} warps x {max_words} words x 4 "
                                     f"B = {mib:.1f} MiB, over the {budget} read-back budget"
                                     f"{beside}, and loops='immediate' stores from inside the "
                                     f"loop at the warp's grid slot, so the build cannot narrow "
                                     f"the captured blocks ({k_fit} would fit). Fix: "
                                     f"readback_bytes on the request, a smaller grid, or loops="
                                     + ("'last' / 'ring' (their stores go" if ring_plans_on(arch)
                                        else "'last' (its stores go")
                                     + " through the exit block, which honours the narrowed "
                                       "range)",
                                     {"buffer_bytes": need, "budget_bytes": budget_b,
                                      **with_outputs, "ctas_fit": k_fit})
                if wf.ctas is None and k_fit >= 1:
                    k = min(k_fit, gx * gy * gz)
                    wf = dataclasses.replace(wf, ctas=(0, k - 1))
                    sel = dataclasses.replace(sel, warps=wf)
                    # no words between "read-back budget" and "the build captures CTAs", which
                    # warning_codes' warp_buffer_budget pattern reads
                    together = (f", with the {room_outputs} B the numeric gate's outputs need "
                                f"beside it," if beside_only else "")
                    fits = (f", which fit beside the {room_outputs} B the numeric gate's outputs "
                            f"need" if room_outputs and not beside_only else "")
                    # with a share of the ceiling, only the ceiling itself named holds more: a
                    # smaller budget named holds every buffer, and the dispatch, to itself. It
                    # holds every warp only where every buffer's whole record fits it beside the
                    # outputs read whole; else no budget does
                    ceiling_b = _abi_mod.readback_ceiling_bytes()
                    others = sorted(w + r for w, r in shapes or ())[:-1]
                    whole_record = need + sum(fixed_b + b * warp_slots for b in others)
                    more = ("readback_bytes" if not spare
                            else f"readback_bytes of {ceiling_b} B"
                            if whole_record + (preflight_mod.outputs_whole(len(shapes or ())) or 0)
                            <= ceiling_b else None)
                    ways = (f"warps.ctas for another range, warps.early for the first warps to "
                            f"finish, or {more}" if more else "warps.ctas for another range or "
                            "warps.early for the first warps to finish")
                    over_what = (f"{budget} a clock buffer may hold (its part of the "
                                 f"{mib_text(ceiling_b)} a dispatch brings back) under the "
                                 f"{mib_text(budget_b)} read-back budget" if spare
                                 else f"{budget} read-back budget")
                    warnings.append(f"the grid's {warp_slots} warps x {max_words} words x 4 B = "
                                    f"{mib:.1f} MiB{together} is over the {over_what}: the build "
                                    f"captures CTAs 0..{k - 1} "
                                    f"({k * wpb} warps){fits}. Use {ways}{ring_advice}")
                    return sel, warp_slot_count(grid, block, wf), 0
                # A user's ctas range, or one CTA already over: the run path's refusal.
                what = (f"warps.ctas [{wf.ctas[0]}, {wf.ctas[1]}] holds "
                        if wf.ctas is not None else "the grid holds ")
                raise KtimeError("ktime_no_budget",
                                 f"{what}{warp_slots} warps x {max_words} words x 4 B = {mib:.1f} "
                                 f"MiB, over the run path's read-back ceiling of "
                                 f"{runner_mod._read_back_max()} words under the result-leg "
                                 f"budget of {budget}{beside}. Fix: "
                                 + (f"warps.ctas with at most {k_fit} block(s), " if k_fit >= 1
                                    else f"readback_bytes of at least "
                                         f"{FILE_HEADER + per_cta + (room_outputs or 0)} B "
                                         f"for one block, ")
                                 + f"warps.early (counted mode), readback_bytes on the request "
                                   f"(the CLI's --readback-bytes, the SDK's / serve body's "
                                   f"readback_bytes){ring_advice}",
                                 {"buffer_bytes": need, "budget_bytes": budget_b,
                                  **with_outputs, "ctas_fit": k_fit})
            if wf.ctas is not None:
                raise KtimeError("ktime_no_budget",
                                 f"warps.ctas [{wf.ctas[0]}, {wf.ctas[1]}] holds {warp_slots} "
                                 f"warps x {max_words} words x 4 B = {mib:.1f} MiB, over the "
                                 f"readback budget of {budget}. Fix: a narrower warps.ctas, "
                                 f"readback_bytes on the request, or drop the range (the groups "
                                 f"then keep the first and last warps by themselves)",
                                 {"buffer_bytes": need, "budget_bytes": budget_b})
            head = (f"the buffer for every warp ({warp_slots} warps x {max_words} words x 4 B = "
                    f"{mib:.1f} MiB) is over the {budget} read-back budget, so the build keeps ")
            e_n, l_n = int(wf.early or 0), int(wf.late or 0)
            gx, gy, gz = (list(grid) + [1, 1, 1])[:3]
            bx, by, bz = (list(block) + [1, 1, 1])[:3]
            wpb = 1 if wf.warp_in_cta is not None else (bx * by * bz + 31) // 32
            n_ctas = gx * gy * gz
            per_unit = 1 if wf.unit == "cta" else wpb
            h = -(-e_n // per_unit)
            l = -(-l_n // per_unit)
            if wf.by in ("entry", "launch") and not wf.per_sm:
                # LAUNCH ORDER: static head and tail CTA ranges.
                need = FILE_HEADER + 4 * max_words * (h + l) * wpb
                if global_ring_bytes:
                    need += (2 + (h + l) * wpb) * int(global_ring_bytes)
                if need > room_b:
                    raise KtimeError("ktime_no_budget",
                                     f"the first {h} and last {l} blocks by launch order hold "
                                     f"{(h + l) * wpb} warps x {max_words} words x 4 B = "
                                     f"{mib_text(need)}, still over the read-back budget of "
                                     f"{budget}. Fix: smaller groups, or readback_bytes on the "
                                     f"request", {"buffer_bytes": need, "budget_bytes": budget_b})
                if h + l >= n_ctas:
                    # Ranges that cover or touch the grid break the two-range slot math.
                    raise KtimeError("ktime_no_budget",
                                     f"warps.early={e_n} and warps.late={l_n} name {h + l} blocks "
                                     f"of a {n_ctas}-block grid whose buffer is over the {budget} "
                                     f"read-back budget. Fix: smaller groups, or readback_bytes "
                                     f"on the request",
                                     {"buffer_bytes": need, "budget_bytes": budget_b})
                ranges = ([(0, h - 1)] if h else []) + ([(n_ctas - l, n_ctas - 1)] if l else [])
                wf = dataclasses.replace(wf, by="launch", ctas=ranges[0],
                                         tail_ctas=(ranges[1] if len(ranges) > 1 else None))
                kept = " and ".join(
                    f"{'first' if lo == 0 else 'last'} {hi - lo + 1} "
                    f"CTA{'s' if hi != lo else ''} ({lo}..{hi})"
                    for lo, hi in ranges)
                warnings.append(head
                                + f"the {kept} by launch order (linear CTA id), not measured "
                                  f"start time: {_launch_order_groups_text(e_n, l_n, wf.unit)}, "
                                  f"{warp_slot_count(grid, block, wf)} warps stored, no atomic. Use "
                                  f"by: exit for the first and last warps to FINISH (counted "
                                  f"mode){ring_advice}")
                sel = dataclasses.replace(sel, warps=wf)
                warp_slots = warp_slot_count(grid, block, wf)
                return sel, warp_slots, 0
            # FINISH ORDER: counted mode, cap = early, ring = late. Per-SM has no launch order.
            if wf.unit == "cta":
                raise KtimeError("ktime_no_budget",
                                 f"the buffer for every warp is over the {budget} read-back "
                                 f"budget and the groups are whole CTAs by finish order, which "
                                 f"counted mode cannot keep (its atomic counts warps, so a CTA's "
                                 f"warps would fall out of the ring one by one). Fix: unit: warp, "
                                 f"or by: entry (whole CTAs by launch order), or readback_bytes "
                                 f"on the request",
                                 {"buffer_bytes": need, "budget_bytes": budget_b})
            wf = dataclasses.replace(wf, max_warps=e_n)
            where = (f" on each SM of {list(wf.smids)}" if wf.per_sm else "")
            kept = " and ".join(
                ([f"first {e_n}"] if e_n else [])
                + ([f"last {l_n}"] if l_n else []))
            warnings.append(head
                            + f"the {kept} warps to finish (counted mode){where}: an atomic hands "
                              f"out the slots at the exit block; the early group is by finish "
                              f"order, not by entry"
                            + (f", and the last {l_n} ride a ring of {wf.ring_slots} slots by "
                               f"finish order (a ring record two warps shared is discarded)" if l_n
                               else "")
                            + (" (a per-SM request has no launch order)" if wf.per_sm
                               and wf.by != "exit" else "") + ring_advice)
            sel = dataclasses.replace(sel, warps=wf)
            warp_slots = warp_slot_count(grid, block, wf)
            need = (slot0_offset(_table_words(wf)) + 4 * max_words * warp_slots)
            # a counted buffer holds its table and words alone, so it is shared by words
            room_b = _buffer_room(shapes, direct, slot0_offset(_table_words(wf)), ring=False)
            if need > room_b:
                raise KtimeError("ktime_no_budget",
                                 f"the counted buffer ({warp_slots} slots x {max_words} words x 4 "
                                 f"B = {mib_text(need)}) is still over the {mib_text(room_b)} it may "
                                 f"hold (the read-back budget, or its part of what the clock buffers "
                                 f"may share). Fix: smaller groups, or readback_bytes on the "
                                 f"request", {"buffer_bytes": need, "budget_bytes": budget_b})
    if wf.counted and arch not in ATOMIC_FEED_MEASURED:
        raise KtimeError("ktime_selection",
                         f"warps.max_warps hands slots out with an atomic whose data feed is "
                         f"silicon-measured on {', '.join(ATOMIC_FEED_MEASURED)} only, not {arch} "
                         f"(model.ATOMIC_FEED_MEASURED). Fix: use warps.ctas, or measure the arch",
                         {"arch": arch, "warps": wf.request()})
    if wf.counted:
        # An explicit cap is checked like the fallback's: never a buffer the run path refuses.
        from .. import runner as runner_mod
        need = slot0_offset(_table_words(wf)) + 4 * max_words * warp_slots
        room_b = _buffer_room(shapes, direct, slot0_offset(_table_words(wf)), ring=False)
        if need > room_b:
            raise KtimeError("ktime_no_budget",
                             f"the counted buffer ({warp_slots} slots x {max_words} words x 4 B = "
                             f"{mib_text(need)}) is over the {mib_text(room_b)} it may hold (the "
                             f"read-back budget, or its part of what the clock buffers may "
                             f"share). Fix: a smaller "
                             f"warps.max_warps / warps.late, or readback_bytes on the request",
                             {"buffer_bytes": need,
                              "budget_bytes": runner_mod.readback_budget_bytes()})
    return sel, warp_slots, (l_words if dual else _table_words(wf))


def _launch_order_groups_text(e_n: int, l_n: int, unit: str) -> str:
    """Which units the launch-order groups keep; a group of zero is "not asked"."""
    early = (f"the early group is the first {e_n} {unit}(s) of the head "
             f"range" if e_n else "no early group asked")
    late = (f"the late group is the last {l_n} {unit}(s) of the tail "
            f"range" if l_n else "no late group asked")
    return f"{early}; {late}"


def _filter_warps(grid, block, wf: WarpFilter) -> int:
    """Warp slots under an explicit filter; an early group that will fall back to counted
    mode holds its cap and late ring per domain."""
    slots = warp_slot_count(grid, block, wf)
    if wf.groups and not wf.counted and wf.tail_ctas is None:
        n_sm = (wf.smids[1] - wf.smids[0] + 1) if wf.smids is not None else 1
        fb = dataclasses.replace(wf, max_warps=int(wf.early or 0))
        slots = min(slots, fb.slots_per_domain * n_sm)
    return slots


def build_size_text(nbytes: int) -> str:
    n = int(nbytes)
    if n >= 1 << 20:
        return f"{n / (1 << 20):.2f} MiB"
    return f"{n / 1024:.1f} KiB"


def direct_fit_text(fit: dict, need_bytes: Optional[int] = None) -> str:
    """One ``fit_ranges`` in words, pasteable: ``warps: {"cta_ranges": [[0, 123]]} (...)``."""
    k = fit.get("log_k")
    log = ("" if k is None else ", no firing log fits" if k == 0 else f", the firing log at K={k}")
    size = build_size_text(fit["record_bytes"]) + (f" instead of {build_size_text(need_bytes)}" if need_bytes else "")
    return (f"warps: {json.dumps(fit['warps'])} ({fit['warp_slots']} warp(s) "
            f"and {fit['discard_slots']} discard slot(s): {size}{log})")


def direct_fit_advice(fit: Optional[dict], *, need_bytes: int, record: Optional[str] = None,
                      smids: bool = False, outputs: Optional[int] = None) -> str:
    """The direct over-budget refusal's fixes, in order: fewer warps with the widest
    fitting range worked out, then readback_bytes, then fewer points. A per-point rebuild plan
    takes no range, so the range goes last there. ``outputs``: the numeric gate's
    outputs the same dispatch reads back, so the readback_bytes named holds both."""
    rb = (f"readback_bytes of at least {int(need_bytes) + int(outputs)} on the request (the "
          f"record's {need_bytes} B and the numeric gate's outputs' {outputs} B)" if outputs
          else f"readback_bytes of at least {need_bytes} on the request")
    pts = "fewer points (points.kinds / points.classes / points.sections)"
    if not fit:
        return (f"{rb}, or {pts} (no warp range fits: a range's record holds the discard area, "
                f"THE DISCARD SPREAD's {build_size_text(_spread_bytes())}, and the dual copy's region L, 16 "
                f"B per grid warp, beside its warps' records)")
    rng = direct_fit_text(fit, need_bytes)
    if smids:
        rng += (" (warp ranges stand alone: the range replaces warps.smids)")
    if record == "rebuild":
        return (f"{rb}, or {pts}. A warp range would fit, {rng}, but it needs the record address "
                f"set once at entry (an R or UR pair free for the whole kernel), and this plan "
                f"rebuilds it at every point: the per-point rebuild refuses ranges")
    return (f"capture fewer warps: {rng}; up to 4 warp_ranges / cta_ranges of at most "
            f"{fit['warp_slots']} warps in all fit the same. Or {rb}, or {pts}")


def _copy_exits(facts, dual: Optional[dict]) -> Optional[int]:
    """Stage 2: the EXIT rows inside the copy's ``copy_rows``, or None."""
    rows = (dual or {}).get("copy_rows") if isinstance(dual, dict) else None
    if not rows or len(rows) != 2:
        return None
    lo, hi = int(rows[0]), int(rows[1])
    return sum(1 for x in facts.exit_rows if lo <= int(x) < hi)


def direct_plan_log_k(grid, block, warps, *, dual: bool) -> int:
    """PHASE 2's first K under the read-back budget in force (``direct.plan_log_k``), 0 when
    even LOG_K_MIN does not fit. The plan and its sizing record (``direct_log_sizing``) both
    call this: a filtered capture's discard spread and the dual copy's region L come first."""
    from .. import direct as direct_mod
    from .. import runner as runner_mod
    warps = warps if warps is not None else WarpFilter()
    return int(direct_mod.plan_log_k(
        runner_mod.readback_budget_bytes(), warp_slot_count(grid, block, warps),
        filtered=warps.ctas is not None or bool(warps.ranges),
        table_bytes=(4 * dual_table_words(grid, block) if dual else 0)))


def direct_log_k_advice(asked: int, k_fit: Optional[int]) -> str:
    """The first fix of a record that cannot hold the request's ``log_k``."""
    if k_fit:
        return (f"log_k {k_fit} (the largest K whose record fits over these warps; {asked} does "
                f"not), or ")
    return "drop log_k (no K from 16 fits over these warps), or "


def direct_log_sizing(readback_bytes: Optional[int], words_per_warp: int, log: Optional[dict],
                      grid, block, warps, exits: int = 0, *, shard=None,
                      exit_rows: Optional[int] = None, record: Optional[str] = None,
                      dual_plan: bool = False, copy_exits: Optional[int] = None,
                      log_k: Optional[int] = None) -> dict:
    """``plan_summary.direct.log.sizing``: what the overflow warning needs to name the
    range whose K holds the observed firings. Exact with the measured ``shard`` and
    ``exit_rows``; ``record`` is where the record address lives. ``plan_log_k``: the K the plan
    sized the log with before any refit (0: none fits), written whenever loops is "immediate".
    ``log_k``: the request's pinned K, so the overflow remedy names it."""
    from .. import runner as runner_mod
    with _abi_mod.readback_budget(readback_bytes):
        budget = runner_mod.readback_budget_bytes()
        plan_k = direct_plan_log_k(grid, block, warps, dual=dual_plan)
    kw = direct_size_words(shard if exit_rows is not None else None,
                           int(exits if exit_rows is None else exit_rows), dual_plan=dual_plan,
                           words_per_warp=words_per_warp, log=log, copy_exits=copy_exits)
    if exit_rows is None:
        kw["exits"] = int(exits)
    out = {"budget_bytes": int(budget), **kw, "grid": [int(v) for v in grid],
           "block": [int(v) for v in block], "warps": (warps.request() or None)
           if warps is not None else None, "record": record, "plan_log_k": plan_k}
    if log_k is not None:
        out["log_k"] = int(log_k)
    from .. import dual
    built = dual.mode() if dual.dual_on() else "off"
    if built != "auto":
        # The remedy and the headline size a range as this build's copy (the single
        # copy after a fallback too)
        out["dual_copy"] = built
    return out


def _spread_bytes() -> int:
    """THE DISCARD SPREAD's bytes past the discard slot, for advice."""
    from .. import direct as direct_mod
    return (direct_mod.discard_spread() - 1) * direct_mod.DISCARD_LINE


def direct_log_k_fit(exc: KtimeError) -> Optional[int]:
    """The firing log's K that fits the budget a direct refusal names: the largest power of two
    below the planned K that fits; 0 when even LOG_K_MIN does not; None for other refusals."""
    d = exc.detail if isinstance(getattr(exc, "detail", None), dict) else {}
    k = d.get("direct_log_k")
    if exc.code != "ktime_no_budget" or not k or "fixed_words" not in d:
        return None
    from .. import direct as direct_mod
    return direct_mod.refit_log_k(int(d["budget_bytes"]), int(d["fixed_words"]),
                                  int(d["base_slots"]), below=int(k), filtered=bool(d["filtered"]),
                                  table_bytes=int(d.get("table_bytes") or 0))


def direct_refit_advice(exc: KtimeError) -> str:
    """The K-refit note's fewer-warps advice: the widest range keeping the full log, or ""."""
    d = exc.detail if isinstance(getattr(exc, "detail", None), dict) else {}
    if "fixed_words" not in d or "grid" not in d:
        return ""
    from .. import direct as direct_mod
    try:
        fit = direct_mod.size_record(int(d["budget_bytes"]), int(d["fixed_words"]), grid=d["grid"],
                                     block=d["block"], warps=d.get("warps"), loops="immediate",
                                     want_log_k=direct_mod.LOG_K_MAX,
                                     exits=int(d.get("exits") or 0))["fit_ranges"]
    except KtimeError:
        return ""
    return (f"; {direct_fit_text(fit)} gets the full "
            f"{direct_mod.LOG_K_MAX}-entry log" if fit else "")
