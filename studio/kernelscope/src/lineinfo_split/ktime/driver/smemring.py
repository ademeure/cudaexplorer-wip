"""D14 the shared-memory ring: eligibility, batches, size, registers and scoreboard index."""
from __future__ import annotations

import collections
import copy
import heapq
import math
import re
from typing import Dict, List, Optional

from rsi_core.sass_text import depbar_form, depbar_named

from ... import schedule
from .. import emit as emit_mod
from .. import epilogue as epi_mod
from .. import facts as facts_mod
from .. import regcount as regcount_mod
from ..model import (
    SPAN_KINDS, add_note, row_ref, RING_MAX_BYTES, SHAPE_BRACKET, SHAPE_SINGLE, SHAPE_WAITMOVE,
    SMEM_PER_SM, RING_MIN_BYTES, RING_BATCH_MAX_WORDS, SMEM_PER_CTA_MAX,
    SMEM_BASE_SECTION_ONLY, ring_plans_on, SMEM_SIZE_SOURCES, RingBatch,
    SmemRingPlan, ring_layout, ring_rings, ctas_per_sm, WarpFilter, RING_PACKED_TAGS,
    RING_TAG_BITS, defers_barrier, RING_NO_SCOREBOARD,
    RING_POLICY_EARLY, RING_POLICY_EARLY_RECENT, RING_STORAGE_DEFAULT, RING_STORAGE_GLOBAL,
    RING_SCOPE_DEFAULT, RING_SCOPE_ALL, GLOBAL_RING_MAX_BYTES, global_ring_plans_on)
from ..preflight import loop_points
from .reglimits import _max_block_registers, _growth_launchable
from .cfgfacts import reuse_successors, _reuse_inside_rows
from .sizelaw import mib_text, _filter_warps
from .loopmodes import (_span_last_why, _arrival_why, _group_reasons, _ring_offer_text, _ur_pool,
                        _loop_leaves_sections)


_TRIP_BRA = re.compile(r"@(!?)(U?P[0-6]) BRA\b")
_TRIP_CMP = re.compile(r"U?ISETP\.(\S+) (U?P[0-6]), U?PT, U?R\d+, (-?0x[0-9a-fA-F]+|-?\d+), U?PT")
# Any row whose first destination is the predicate ends the scan: an earlier compare on a
# reused predicate once read as the trip.
_PRED_DEST = re.compile(r"(?:@!?U?P[0-6T] )?[A-Z][A-Z0-9.]* (U?P[0-6])\b")


def loop_trip_estimate(facts, header_row: int) -> Optional[int]:
    """D14.2: the immediate a latch's own compare tests against, or None for a runtime trip,
    a countdown or no predicate. Unrolled loops over-estimate, which only widens the ring."""
    cfg = facts.cfg
    try:
        hb = cfg.block_of[header_row]  # a list by row, or a dict in tests
    except (KeyError, IndexError, TypeError):
        return None
    for u, v in getattr(cfg, "back_edges", ()):
        if v != hb:
            continue
        lo, end = cfg.blocks[u]
        r = end - 1
        m = _TRIP_BRA.match(facts.texts[r].strip())
        if not m:
            continue
        pred = m.group(2)
        for row in range(r - 1, lo - 1, -1):
            text = facts.texts[row].strip()
            c = _TRIP_CMP.match(text)
            if c and c.group(2) == pred:
                imm = int(c.group(3), 0)
                return imm if 0 < imm <= (1 << 24) else None
            w = _PRED_DEST.match(text)
            if w and w.group(1) == pred:
                return None  # the latch's writer is not an immediate compare
    return None


SETMAXNREG_WORDS = "setmaxnreg ceiling"


def _ceiling_note(lv, rows) -> Optional[str]:
    """The lowest setmaxnreg ceiling over ``rows`` in words, or None where none binds:
    no USETMAXREG can have run there, or every ceiling is above the declaration ``lv`` is sized
    at, so the declaration is what a short register count meets and growth may help."""
    mx = getattr(lv, "maxnreg", None)
    if mx is None or not mx.active:
        return None
    declared = int(getattr(lv, "declared_regcount", 0) or lv.regcount)
    # a ceiling at the declaration binds too: growth adds registers above it, busy under it
    caps = [mx.row_cap[r] for r in rows if 0 <= r < len(mx.row_cap)
            and mx.row_cap[r] is not None and mx.row_cap[r] <= declared]
    if not caps:
        return None
    cap = min(caps)
    site = mx.cause(cap)
    return (f"the {SETMAXNREG_WORDS} ({cap} registers per thread, R0..R{mx.r_top(cap)}; "
            f"{site.spelling()}: '{site.text}')")


def _ring_fallback_why(why, register_mode: str, declared: int = 0, threads: int = 0,
                       arch: str = "sm_100a", real_cluster: bool = False) -> Optional[str]:
    """'lower-occupancy' when the only reason the ring lacks batch registers is the
    same-occupancy budget (the plan puts that reason first), else None. A real cluster gets
    None: the plan offers it no register growth, because every mode must keep its resident
    CTAs per SM and 'lower-occupancy' refuses a cooperative one (D14.1, a known limit), so its
    shortage is a real budget failure."""
    t = str(why or "")
    if SETMAXNREG_WORDS in t:
        return None  # growth frees nothing under a setmaxnreg ceiling
    if real_cluster:
        return None
    if (t.startswith("no 2 registers are free to every EXIT")
        and register_mode != "lower-occupancy" and int(declared or 0) < regcount_mod.REG_MAX
        and _growth_launchable(declared, threads, arch)):
        return "lower-occupancy"
    return None


def cooperative_ring_resides(arch: str, regcount: int, block, static_bytes: int, shmem: int,
                             warp_filter: Optional[WarpFilter], grid, num_sms: Optional[int],
                             cluster: Optional[tuple] = None) -> bool:
    """Whether 'lower-occupancy''s co-residency proof holds for a cooperative ring launch at
    ``regcount`` registers, as ``_smem_ring_plan`` makes it (D14.1): the grid and num_sms are
    known, the launch is no real cluster, and the grid's CTAs co-reside beside the smallest
    ring. The ring may still refuse for another reason. The growth remedy and the residency
    Fix name that mode for such a launch only when this holds."""
    if grid is None or num_sms is None or (cluster is not None and math.prod(cluster) != 1):
        return False
    bx, by, bz = (tuple(block) + (1, 1, 1))[:3]
    rings, _ = ring_rings((bx, by, bz), warp_filter)
    alloc = ring_layout(static_bytes, shmem, rings, RING_MIN_BYTES)["alloc"]
    return math.prod(int(v) for v in grid) <= ctas_per_sm(arch, regcount, bx * by * bz,
                                                          alloc) * num_sms


def _ring_misfit(lay: dict, arch: str) -> Optional[str]:
    """Why a ring layout cannot launch in any register mode, or None (D14.1): it is past the
    per-CTA maximum. The worker opts a launch past 48 KB of static plus dynamic shared memory
    into the larger size (``model.SMEM_PER_CTA_MAX``'s note), so no smaller bound applies."""
    if lay["alloc"] > SMEM_PER_CTA_MAX.get(arch, SMEM_PER_CTA_MAX["sm_100a"]):
        return "does not fit the per-CTA maximum"
    return None


def _smallest_ring_leads(why: str, lay_min: dict, arch: str) -> str:
    """``why`` for a register shortage, led by the smallest ring's misfit when it has one
    (``_ring_misfit``): growth frees registers, not shared memory, so the mode that frees
    registers is named only when growth would cure the shortage (item 4)."""
    if _ring_misfit(lay_min, arch) is None:
        return why
    per_cta = SMEM_PER_CTA_MAX.get(arch, SMEM_PER_CTA_MAX["sm_100a"])
    return (f"the smallest ring ({RING_MIN_BYTES} B per warp) does not fit beside the "
            f"kernel's shared memory ({lay_min['alloc']} B > {per_cta} B per CTA); "
            f"also {why}")


def _ring_refusal(points, denied: Dict[int, str], state: dict, why) -> str:
    """The ``ktime_ring_budget`` message, carrying the grouped reasons itself: the UI shows the
    message and hides the detail."""
    n_loop = state.get("loop_points", len(loop_points(points)))
    n_el = int(state.get("eligible") or 0)
    parts = [f"loops='ring' was asked for: {n_el} of {n_loop} loop point(s) are eligible "
             f"for the ring, but the ring cannot be planned: {why or 'no reason recorded'}."]
    if denied:
        parts.append(f"Other loop points: {_group_reasons(points, denied)}.")
    fix = "Fix: "
    t = str(why or "")
    declared = int(state.get("declared") or 0)
    mode = state.get("register_mode") or regcount_mod.REGISTER_MODE_DEFAULT
    cap = state.get("max_registers")
    if t.startswith(RING_NO_SCOREBOARD):
        # item 6: none of these reasons names a fix of its own, and whether
        # 'last' plans is its own test (its register homes, for one), so the Fix only offers it
        # and gives no reason
        fix += "try loops='last'"
    elif "cooperative cluster" in t:
        fix += ("register_mode 'same-occupancy', which refuses too when even the smallest ring, "
                f"{RING_MIN_BYTES} B per warp, would lower the cluster launch's resident CTAs per "
                "SM; then loops='last'")
    elif "cooperative" in t or "co-reside" in t:
        fix += ("pass num_sms with the grid (the CLI's --num-sms), or "
                "register_mode 'same-occupancy'")
    elif "uniform registers" in t:
        fix += "loops='last' (register growth frees no UR)"
    elif "a cluster launch requires the ring" in t:
        fix += ("loops='last' (even the smallest ring would lower the cluster launch's resident "
                "CTAs per SM)")
    elif "lowers the resident CTAs per SM" in t:
        fix += _residency_fix(t, state)
    elif (f"{RING_MIN_BYTES} B per warp" in t or "smallest ring" in t
          or (t.startswith(f"no ring of {RING_MIN_BYTES}..") and not state.get("real_cluster"))):
        # an explicit size halves to the smallest ring, and the automatic size's last try is
        # the smallest ring: here it fails the per-CTA maximum
        fix += ("loops='last' (the smallest ring does not "
                "fit beside the kernel's shared memory)")
    elif SETMAXNREG_WORDS in t:
        fix += ("select fewer capture points, or loops='last': a larger declaration does not "
                "lift a setmaxnreg ceiling")
    elif "registers are free" in t or "free at the entry" in t:
        threads = int(state.get("block_threads") or 0)
        arch_ = state.get("arch") or "sm_100a"
        if state.get("real_cluster"):
            # the plan offers a real cluster no register growth (D14.1, a known limit)
            fix += "select fewer capture points or reduce kernel register use, or loops='last'"
        elif declared < regcount_mod.REG_MAX and not _growth_launchable(declared, threads, arch_):
            fix += (f"select fewer capture points or reduce kernel register use; register growth "
                    f"cannot help: a {threads}-thread block can declare at most "
                    f"{_max_block_registers(threads, arch_)} registers per thread ({declared} "
                    f"declared), so no register is left to free")
        elif declared >= regcount_mod.REG_MAX:
            fix += (f"reduce kernel register use (for example, less unrolling), "
                    f"select fewer capture points, or loops='last' "
                    f"({declared} registers: no growth is left)")
        elif mode == "lower-occupancy":
            if cap is not None and cap < regcount_mod.REG_MAX:
                fix += (f"raise or clear max_registers={cap}; lower-occupancy is already enabled. "
                        f"If the kernel is at the hardware limit, reduce unrolling or use "
                        f"loops='last'")
            else:
                fix += ("reduce kernel register use or select fewer capture "
                        "points; lower-occupancy is already enabled. "
                        "Alternatively use loops='last'")
        else:
            fix += ("register_mode 'lower-occupancy' (D7 growth frees "
                    "registers), or loops='last'")
    elif ("fit" in t or "resident" in t or "opt-in" in t) and state.get("real_cluster"):
        fix += CLUSTER_NO_SIZE_FIX
    else:
        fix += "the reason names it; else loops='last'"
    parts.append(fix)
    return " ".join(parts)


# every register mode keeps a real cluster's resident CTAs, so no mode is its fix
CLUSTER_NO_SIZE_FIX = ("loops='last' (no ring size works for this cluster launch in any "
                       "register mode)")


def _residency_fix(t: str, state: dict) -> str:
    """The Fix when even the smallest ring lowers the resident CTAs per SM (items 1 and
    2). The automatic size keeps them in every register mode, and an explicit size keeps them
    outside 'lower-occupancy', so only an explicit ring_bytes under 'lower-occupancy' may lower
    them (D14.1). A cooperative launch takes that request only when num_sms proves its grid
    still co-resides beside the smallest ring (``state["cooperative_resides"]``); without
    num_sms it is told what the proof needs (``state["cooperative_need"]``), else it is offered
    no mode. A real cluster is offered none, since every mode keeps its resident CTAs."""
    if state.get("real_cluster"):
        return CLUSTER_NO_SIZE_FIX
    if state.get("cooperative") and not state.get("cooperative_resides"):
        ctas, per_sm = state.get("cooperative_need") or (0, 0)
        if per_sm > 0:
            return (f"pass num_sms (the CLI's --num-sms) with an explicit ring_bytes under "
                    f"register_mode 'lower-occupancy' if the GPU's SMs hold the grid's {ctas} "
                    f"CTA(s) at {per_sm} per SM beside the smallest ring; else loops='last'")
        return ("loops='last' (the smallest ring lowers this cooperative launch's resident "
                "CTAs per SM, and 'lower-occupancy' cannot show that its grid still co-resides)")
    mode = state.get("register_mode") or regcount_mod.REGISTER_MODE_DEFAULT
    if not t.startswith("no ring of"):
        return ("register_mode 'lower-occupancy' (only under it may an explicit ring_bytes "
                "lower the resident CTAs per SM), or loops='last'")
    if mode == "lower-occupancy":
        return ("an explicit ring_bytes (register_mode 'lower-occupancy' is already enabled, "
                "and under it only an explicit size may lower the resident CTAs per SM), or "
                "loops='last'")
    return ("an explicit ring_bytes with register_mode 'lower-occupancy' (only an explicit "
            "size under that mode may lower the resident CTAs per SM), or loops='last'")


def _ring_offer(lv, facts, points, branch_targets, *, sections, plan_kw) -> Optional[dict]:
    """Would ``loops='ring'`` fit? A dry run on copies of the points, so a refusal can offer the
    ring: it keeps stamps in shared memory and needs no register free to every EXIT. None when
    nothing is eligible or it cannot be planned."""
    try:
        pts = copy.deepcopy(points)
        elig = _ring_points(pts, facts, branch_targets, [], {}, sections=sections)
        if not elig:
            return None
        sr = _smem_ring_plan(lv, facts, elig, warnings=[], state={}, **plan_kw)
    except Exception:  # noqa: BLE001 - advice only, never a failure
        return None
    if sr is None:
        return None
    ringed = sorted({smp["pid"] for b in sr.batches for smp in b.samples})
    offer = {"points": len(ringed),
             "loop_points": len(loop_points(points)), "bytes": sr.bytes,
             "slots": sr.slots, "prefix_slots": sr.prefix_slots, "batches": len(sr.batches),
             "request": {"loops": "ring"}}
    offer["text"] = _ring_offer_text(offer)
    return offer


# D14 "ring": the shared-memory ring.


def _ring_points(points, facts, branch_targets, warnings: List[str],
                 denied: Optional[Dict[int, str]] = None, sections=None,
                 ring_scope: str = RING_SCOPE_DEFAULT) -> list:
    """D14.6: the points that may store every firing into the ring, in row order.
    Every refused point gets a note. Under ``ring_scope == 'all'`` points outside loops are
    included too."""
    n = len(facts.texts)
    ok = []
    reuse_inside = _reuse_inside_rows(facts, branch_targets)
    drain = any("USETMAXREG.TRY_ALLOC" in t for t in facts.texts)
    for p in sorted(points, key=lambda q: (q.row, q.pid)):
        why = None
        if p.kind in ("entry", "exit"):
            continue
        if p.loop_header is None and ring_scope != RING_SCOPE_ALL:
            # A one-shot point's 'last' home keeps its firing, while the ring's wrap would lose
            # it (k_loop: the ring measured 2 of 8 wait points against 4 of 8).
            p.note = add_note(p.note, "not in the ring: outside every loop "
                              "(its 'last' home keeps the one firing, a "
                              "wrap would lose it)")
            continue
        if p.span is not None and p.kind in SPAN_KINDS:
            why = _span_last_why(p)
        elif _arrival_why(p, points) is not None:
            why = _arrival_why(p, points)
        elif _loop_leaves_sections(p, facts, sections) is not None:
            why = _loop_leaves_sections(p, facts, sections)
        elif p.span is not None:
            why = ("the bracket sits OUTSIDE its spin loop (D9), so its "
                   "two captures are in different blocks")
        elif getattr(p, "post_rows", None):
            why = "a multi-site post stamp has no single batch"
        x = p.row
        single_why = None
        if why is None and p.shape != SHAPE_SINGLE:
            # A bracket the batch cannot hold whole keeps its pre stamp as a single.
            if emit_mod._root(facts.texts[x]) in emit_mod.CF_ROOTS:
                single_why = "the waiting row is control flow (no post slot)"
            elif x + 1 >= n or (x + 1) in branch_targets:
                single_why = ("the row after the waiting row is a branch "
                              "target (the post's store would be skipped)")
            elif x + 1 < n and reuse_inside[x + 1]:
                single_why = ("the batch's rows behind the waiting row would sit inside a reuse "
                              "window (its R2UR and stores read GPRs)")
        if why is None and x in branch_targets:
            # The capture goes after the row, so the batch tail needs a plain row after it.
            if emit_mod._root(facts.texts[x]) in emit_mod.CF_ROOTS:
                why = ("its row is control flow AND a branch target: the "
                       "capture would cover the fall-through entry only")
            elif x + 1 >= n or (x + 1) in branch_targets:
                why = ("its row is a branch target and so is the row "
                       "after it: no row can hold the batch's store")
            elif single_why is None and p.shape != SHAPE_SINGLE:
                single_why = ("its row is a branch target (the capture goes after the row)")
        if why is None:
            # THE REUSE WINDOW: before X for a single, behind it when X is a branch target.
            k = x + 1 if x in branch_targets else x
            if k < n and reuse_inside[k]:
                why = ("its capture rows would sit inside a reuse window (the batch's R2UR and "
                       "stores read GPRs) — D4.1, THE REUSE WINDOW")
        if why is None and drain:
            # A capture goes before X, and a bracket's post (or a branch target's stamp) after it.
            # A bracket demoted to its arrival stamp (single_why) has the single's slot only.
            single = p.shape == SHAPE_SINGLE or single_why is not None
            slots = ([x + 1] if single and x in branch_targets else [x] if single
                     else [x, x + 1])
            why = _try_alloc_drain_why(facts, slots)
        if why is not None:
            p.note = add_note(p.note, f"not in the ring: {why}")
            warnings.append(f"point {p.pid} ({p.kind} {row_ref(p.row)}) keeps "
                            f"loop mode 'last', not the ring: {why}")
            if denied is not None:
                denied[p.pid] = why
            continue
        if single_why is not None:
            p.shape = SHAPE_SINGLE
            p.ring_arrival_why = single_why
            p.note = add_note(p.note, f"ring: arrival stamp only, {single_why}")
        elif p.shape == SHAPE_WAITMOVE:
            p.shape = SHAPE_BRACKET  # the ring keeps the bracket layout
        _ring_prod_rows(p, facts, branch_targets, reuse_inside, drain)
        ok.append(p)
    return ok


def drain_stamp_rule(facts):
    """D14.1 in planning (points.discover_points' ``stamp_rule``): in a ring plan of a function
    with a USETMAXREG.TRY_ALLOC, ``why(slots)`` refuses a stamp the TRY_ALLOC drain check refuses:
    a point with such a stamp of its own is NOT TIMED at all (the entry, the exits, and a point the
    caller named, pinned or marked stay, and the build's own checks judge them: D14.1), and such a
    producer stamp (D4.6) is withdrawn while its wait stays timed. A point the ring cannot hold
    keeps 'last', whose stamp breaks the same drain: the scheduler then lengthens a kernel row's
    own stall, which the identity gate
    refuses (bh08_epilogue, shard 5: a stamp after ptxas's TRY_ALLOC, inside its retry loop, took
    the loop's NOP from stall 8 to 15). None without a TRY_ALLOC."""
    if not any("USETMAXREG.TRY_ALLOC" in t for t in facts.texts):
        return None
    return lambda slots: _try_alloc_drain_why(facts, slots, "in a ring plan, a stamp here")


def _try_alloc_drain_why(facts, slots, who: str = "its capture") -> Optional[str]:
    """Why ``who``, placed just before any row of ``slots``, would break the TRY_ALLOC drain,
    else None.

    law-val D2 (``sass-isa/tools/stall/tryalloc_drain.py``): ``USETMAXREG.TRY_ALLOC`` resizes the
    warp's register file, and a write still in flight then lands in the resized file, so every
    write the scoreboard does not track must issue ``TRYALLOC_L_MAX`` cycles before a TRY_ALLOC it
    reaches, on every path. The ring's stamps and tag are such writes, and the scheduler can pad
    only the rows ktime inserts: in a warp-specialised GEMM a stamp right before ptxas's retry
    loop (a CS2R.32 seven cycles before its TRY_ALLOC) refused the whole shard. So the walk counts
    only the user rows' own issue cycles, as the law counts them, along every CFG edge; the
    inserted rows only add cycles. A CALL or RET reached short of the floor refuses, since
    facts.cfg does not follow where it returns."""
    mods = facts_mod.stall_modules("stall_laws", "analyze_deps")
    floor = mods["stall_laws"].TRYALLOC_L_MAX
    if facts.issue_gaps is None:
        # from the words the verifier unpacks (stall and raw yield), once per function
        stalls, ylds = schedule._unpack_lists(facts.his)[:2]
        facts.issue_gaps = [mods["analyze_deps"].effective_issue_gap(s, y)
                            for s, y in zip(stalls, ylds)]
    gaps = facts.issue_gaps
    cfg, texts = facts.cfg, facts.texts
    n = len(texts)
    best: Dict[int, int] = {}
    todo = [(0, s) for s in slots if 0 <= s < n]
    heapq.heapify(todo)
    while todo:
        spent, r = heapq.heappop(todo)
        if spent >= floor or best.get(r, floor) <= spent:
            continue
        best[r] = spent
        if "USETMAXREG.TRY_ALLOC" in texts[r]:
            return (f"{who} would write a register with only {spent} cycle(s) of the "
                    f"kernel's own rows before the USETMAXREG.TRY_ALLOC at {row_ref(r)} resizes "
                    f"the register file, and a write must issue {floor} cycles before it "
                    f"(law-val D2)")
        spent += gaps[r]
        root = emit_mod._root(texts[r])
        if root in ("RET", "CALL") and spent < floor:
            # facts.cfg has no return edges (a CALL only falls through), and the law's call graph
            # returns a callee's RET to every call site, or lets an unresolved transfer land on
            # the TRY_ALLOC itself
            return (f"{who} would sit {spent} cycle(s) before the {root} at {row_ref(r)}, whose "
                    f"return the TRY_ALLOC drain check cannot follow (law-val D2)")
        b = cfg.block_of[r]
        nxt = ([r + 1] if r + 1 < cfg.blocks[b][1]
               else [cfg.blocks[t][0] for t, _k in cfg.succ.get(b, ())])
        for s in nxt:
            heapq.heappush(todo, (spent, s))
    return None


def _ring_prod_rows(p, facts, branch_targets, reuse_inside, drain: bool = False) -> None:
    """D4.6: may the producer sample be captured after ``producer_ring_row``? It needs a
    non-control-flow row followed by a plain row outside a reuse window, and (``drain``: the
    function has a TRY_ALLOC) far enough from a TRY_ALLOC. Sets ``ring_prod_row`` and
    ``ring_prod_why``."""
    n = len(facts.texts)
    prow = getattr(p, "producer_ring_row", None)
    p.ring_prod_row, p.ring_prod_why = None, None
    if prow is None:
        return
    why = None
    if emit_mod._root(facts.texts[prow]) in emit_mod.CF_ROOTS:
        why = "the producer row is control flow (no fall-through slot)"
    elif prow + 1 >= n:
        why = "the producer is the last row"
    elif (prow + 1) in branch_targets:
        why = ("the row after the producer is a branch target (the "
               "batch's store would be skipped)")
    elif reuse_inside[prow + 1]:
        why = ("the capture behind the producer would sit inside a reuse window (D4.1)")
    elif drain:
        why = _try_alloc_drain_why(facts, [prow + 1])
    if why is None:
        p.ring_prod_row = prow
    else:
        p.ring_prod_why = why
        p.note = add_note(p.note, f"producer sample not in the ring: {why}")


def _ring_batches(points, facts, max_words: int = RING_BATCH_MAX_WORDS,
                  branch_targets=None, pack: bool = False,
                  as_single: bool = False) -> List[RingBatch]:
    """Cut eligible points into batches: one block's captures in capture order, at most
    ``max_words`` words each (tag included, a bracket never split). Tags count from 1.

    A block's captures: a single's stamp (after its row when that row is a branch target), a
    bracket's pre and post, and a bracket's producer sample (D4.6, after ``ring_prod_row``, in
    that row's block). THE SHARED WORD: two captures at one slot (the after-slot of r and the
    before-slot of r + 1 entered by fall-through alone) take one word and one CS2R; its samples
    list the capture the emitter places first at the head, which is never a producer sample
    when a point's own stamp shares the word. A capture after a deferred barrier (behind its
    release NOP) shares no word.

    ``pack`` (D14.6 THE PACKED BRACKET, 2-word batches only): each bracket is a batch of its
    own, ``[tag | wait << 8, post]``, sharing no capture and keeping no producer sample.
    ``as_single``: each bracket keeps its pre stamp as an arrival single instead."""
    pack = pack and max_words == 2
    block_of = facts.cfg.block_of
    if branch_targets is None:
        f = getattr(facts, "branch_target_rows", None)
        branch_targets = f() if callable(f) else frozenset()
    texts = getattr(facts, "texts", None)

    def is_cf(row: int) -> bool:
        return (texts is not None and 0 <= row < len(texts)
                and emit_mod._root(texts[row]) in emit_mod.CF_ROOTS)

    def slot(row: int, after: bool) -> tuple:
        if after:
            return ("a", row)
        if row > 0 and row not in branch_targets and not is_cf(row - 1):
            return ("a", row - 1)
        return ("b", row)

    def held(cap) -> bool:
        # A capture after a deferred barrier sits behind the NOP that reads the barrier's
        # release (emit.bar_release), which a neighbour's capture placed there first has not,
        # so it shares no word (bh14_nvfp4's loop-header BAR and the next row's pre).
        row = cap["row"]
        return bool(cap["after"]) and texts is not None and 0 <= row < len(texts) \
            and defers_barrier(texts[row])

    # One unit per point (its stamps together) and one per producer sample, in capture order.
    by_block: Dict[int, list] = {}
    for p in points:
        single = as_single or p.shape == SHAPE_SINGLE
        if single:
            after = p.row in branch_targets
            caps = [dict(pid=p.pid, role="stamp", row=p.row, after=after,
                         key=(1, p.row, p.pid, 0))]
        else:
            # A packed bracket's pre is held in word 0's register; the tail stores the wait there.
            caps = [dict(pid=p.pid, role="wait" if pack else "pre", row=p.row, after=False,
                         key=(0, p.row, p.pid, 0), packed=pack),
                    dict(pid=p.pid, role="post", row=p.row, after=True, key=(0, p.row, p.pid, 1))]
        by_block.setdefault(block_of[p.row], []).append(
            ((p.row, int(caps[0]["after"]), caps[0]["key"]), caps))
        prow = None if (single or pack) else getattr(p, "ring_prod_row", None)
        if prow is not None:
            cap = dict(pid=p.pid, role="prod", row=prow, after=True,
                       key=(int(single), p.row, p.pid, 2))
            by_block.setdefault(block_of[prow], []).append(((prow, 1, cap["key"]), [cap]))
    out: List[RingBatch] = []

    def flush(blk, cur):
        # [(cap, word)] in capture order; a shared word's caps are consecutive, emitted one first.
        if not cur:
            return
        words = 1 + max(w for _c, w in cur)

        def placed_first(c) -> tuple:
            # A producer sample never places the capture of a word it shares with a point's own
            # stamp: the stamp's Home owns the word (regplan._place_producer houses producers
            # last), so the emitter skips the sample's capture (emit._emit_producer).
            return (c["role"] == "prod", c["key"])

        emitted = {}
        for c, w in cur:
            if w not in emitted or placed_first(c) < placed_first(emitted[w]):
                emitted[w] = c
        order = []
        for w in sorted(emitted):
            order.append(emitted[w])
        samples = []
        for w in sorted(emitted):
            head = emitted[w]
            samples.append({"pid": head["pid"], "word": w, "role": head["role"]})
            samples += [{"pid": c["pid"], "word": w, "role": c["role"]}
                        for c, cw in cur if cw == w and c is not head]
        pids = []
        for c, _w in cur:
            if c["pid"] not in pids:
                pids.append(c["pid"])
        out.append(RingBatch(tag=len(out) + 1, block=blk, first_row=order[0]["row"],
                             last_row=order[-1]["row"], pids=tuple(pids), words=words,
                             samples=samples, tail_after=bool(order[-1]["after"])))

    for blk in sorted(by_block):
        units = [caps for _k, caps in sorted(by_block[blk], key=lambda u: u[0])]
        cur, next_word, prev = [], 1, None
        for caps in units:
            if caps[0].get("packed"):
                flush(blk, cur)
                cur, next_word, prev = [], 1, None
                wait, post = caps
                out.append(RingBatch(
                    tag=len(out) + 1, block=blk, first_row=wait["row"], last_row=post["row"],
                    pids=(wait["pid"],), words=2, tail_after=True, packed=True,
                    samples=[{"pid": wait["pid"], "word": 0, "role": "wait"},
                             {"pid": post["pid"], "word": 1, "role": "post"}]))
                continue
            shares = (prev is not None and cur and not held(prev) and not held(caps[0])
                      and slot(caps[0]["row"], caps[0]["after"])
                      == slot(prev["row"], prev["after"]))
            need = len(caps) - (1 if shares else 0)
            if next_word + need > max_words:
                flush(blk, cur)
                cur, next_word, prev, shares = [], 1, None, False
                need = len(caps)
            for i, c in enumerate(caps):
                if i == 0 and shares:
                    cur.append((c, cur[-1][1]))
                else:
                    cur.append((c, next_word))
                    next_word += 1
            prev = caps[-1]
        flush(blk, cur)
    return out


def _ring_two_word_batches(elig, facts) -> List[RingBatch]:
    """D14.6 THE PACKED BRACKET: the 2-word batches. Each bracket packs, ``[tag | wait << 8,
    post]``, when every batch's tag fits word 0's low bits; else each keeps its pre stamp as an
    arrival single. The points are left alone: ``_ring_settle_two_words`` settles them once the
    ring is planned."""
    if any(p.shape != SHAPE_SINGLE for p in elig):
        packed = _ring_batches(elig, facts, max_words=2, pack=True)
        if len(packed) <= RING_PACKED_TAGS:
            return packed
    return _ring_batches(elig, facts, max_words=2, as_single=True)


def _ring_settle_two_words(elig, batches, facts, warnings: List[str], *, local: bool) -> None:
    """Settle the points of a planned 2-word ring (D14.6): a packed bracket keeps its wait and
    drops its producer sample (no word is left for it); any other bracket keeps its pre stamp
    as an arrival single. One warning per outcome, each naming only the points it is about."""
    why = ("two local batch registers fit" if local
           else "two batch registers are all the kernel frees")
    packed = {b.pids[0] for b in batches if b.packed}
    kept = [p.pid for p in elig if p.pid in packed]
    demoted = [p for p in elig if p.pid not in packed and p.shape != SHAPE_SINGLE]
    for p in elig:
        if p.pid not in packed:
            continue
        p.note = add_note(p.note, f"ring: packed bracket, {why}: the wait rides the batch's "
                                  f"tag word (24 bits)")
        if getattr(p, "ring_prod_row", None) is not None:
            p.ring_prod_row = None
            p.ring_prod_why = ("a packed bracket's two words hold its wait and post, with no "
                               "word for the producer sample (D14.6)")
    if kept:
        one = len(kept) == 1
        warnings.append(f"the ring packs each bracket into two words, [tag | wait << 8, post]: "
                        f"{why}, so {_pids_text(kept)} "
                        f"{'keeps its wait' if one else 'keep their waits'} (24 bits; a longer "
                        f"wait reads as saturated) but no producer sample (D14.6)")
        # The brackets a row rule left as arrival singles, in a warning of their own.
        arrival: Dict[str, List[int]] = {}
        for p in elig:
            reason = getattr(p, "ring_arrival_why", None)
            if reason and p.pid not in packed:
                arrival.setdefault(reason, []).append(p.pid)
        for reason, pids in arrival.items():
            one = len(pids) == 1
            warnings.append(f"ring: {_pids_text(pids)} "
                            f"{'keeps an arrival stamp' if one else 'keep arrival stamps'} only, "
                            f"so {'its wait is' if one else 'their waits are'} not measured: "
                            f"{reason} (D14.6)")
    if demoted:
        n = len(_ring_batches(elig, facts, max_words=2, pack=True))
        for p in demoted:
            p.shape = SHAPE_SINGLE
            p.note = add_note(p.note, f"ring: arrival stamp only, {why} and the ring's {n} "
                                      f"batches pass the {RING_PACKED_TAGS} tags a packed "
                                      f"bracket's word names")
        warnings.append(f"the ring keeps arrival stamps only: {why}, a bracket needs three "
                        f"words, and packing its wait beside the tag names at most "
                        f"{RING_PACKED_TAGS} batches, not {n} (D14.6)")


def _pids_text(pids) -> str:
    pids = sorted(pids)
    return (f"point {pids[0]}" if len(pids) == 1
            else "points " + ", ".join(str(p) for p in pids))


def _ring_pass_words(elig, batches, bmax: int, facts) -> int:
    """One pass of every batch in words, weighted by each loop's trip estimate (1 when unknown).
    Information for the auto note, not the size (D14.2)."""
    by_pid = {p.pid: p for p in elig}
    trips: Dict[int, Optional[int]] = {}
    total = 0
    for b in batches:
        h = getattr(by_pid.get(b.pids[0]), "loop_header", None)
        if h is None:
            total += bmax
            continue
        if h not in trips:
            trips[h] = loop_trip_estimate(facts, h)
        total += bmax * (trips[h] or 1)
    return total


def _tail_row(b, n: int) -> int:
    """The last row batch ``b``'s inserts run into: ``last_row + 1`` when its tail lands before
    that row (its last capture sits after ``last_row``; unknown counts as yes), else
    ``last_row``."""
    if b.tail_after is not False and b.last_row + 1 < n:
        return b.last_row + 1
    return b.last_row


def _r_top_at(lv, row: int) -> Optional[int]:
    """The highest R an insert running into ``row`` may name under its setmaxnreg ceiling
   , or None where no ceiling binds there."""
    mx = getattr(lv, "maxnreg", None)
    if mx is None or not mx.active or not 0 <= row < len(mx.row_cap):
        return None
    return mx.r_top(mx.row_cap[row])


def _pack_batch_regs(cands: list[int], width: int) -> tuple[int, ...]:
    """Pack ``width`` registers from ``cands``, preferring a contiguous aligned run, else greedily
    pairing 4-aligned quads and 2-aligned pairs before singles so STS/STG stay .128/.64."""
    cset = set(cands)
    align = 4 if width >= 4 else 2
    contig = next((tuple(r + k for k in range(width)) for r in cands
                   if r % align == 0 and all(r + k in cset for k in range(width))), ())
    if contig or len(cands) < width:
        return contig
    avail = list(cands)
    out: list[int] = []
    while len(out) < width:
        rem = width - len(out)
        aset = set(avail)
        picked: tuple[int, ...] = ()
        if rem >= 4:
            q = next((r for r in avail if r % 4 == 0 and all(r + k in aset for k in range(4))), None)
            if q is not None:
                picked = tuple(q + k for k in range(4))
        if not picked and rem >= 2:
            p = next((r for r in avail if r % 2 == 0 and (r + 1) in aset), None)
            if p is not None:
                picked = (p, p + 1)
        if not picked:
            picked = (avail[0],)
        out.extend(picked)
        for u in picked:
            avail.remove(u)
    return tuple(out)


def _ring_local_registers(lv, facts, elig, used, dropped=None):
    """Borrow dead GPRs within each batch's single basic block.

    The tail must drain its store before returning the registers; busy_span covers live values,
    writes and outstanding scoreboard holds. With ``dropped`` the fit may be partial (D14.6):
    batches that found registers keep the ring, and ``dropped[pid]`` says why the rest stay out."""
    if not callable(getattr(lv, "busy_span", None)):
        return None
    largest = max(b.words for b in _ring_batches(elig, facts))
    top = 2
    while top < largest:
        top *= 2
    last = None
    for width in (w for w in (8, 4, 2) if w <= top):
        # Two words pack each bracket (D14.6), else keep its arrival stamp alone.
        batches = (_ring_batches(elig, facts, max_words=width) if width > 2
                   else _ring_two_word_batches(elig, facts))
        reserved = set()
        bad = {}
        for i, b in enumerate(batches):
            if facts.cfg.block_of[b.first_row] != facts.cfg.block_of[b.last_row]:
                bad[i] = ("its captures sit in two basic blocks, so no one "
                          "register window covers them")
                if dropped is None:
                    break
                continue
            busy = lv.busy_span(b.first_row, b.last_row)
            # A batch whose last capture sits after last_row stores in a tail before
            # last_row + 1 (emit_loops), so its registers must sit under that row's ceiling too:
            # a USETMAXREG row's own ceiling is the count after it. Only
            # the ceiling: the tail drains its store before that row runs, so its writes are no
            # hazard.
            hi = _tail_row(b, len(facts.texts))
            tail_top = _r_top_at(lv, hi)
            cands = [r for r in lv.free_units("R", busy) if f"R{r}" not in used
                     and (tail_top is None or r <= tail_top)]
            # Reuse the same dead registers when possible, leaving room for other stamps.
            cands.sort(key=lambda r: (r not in reserved, r))
            b.regs = _pack_batch_regs(cands, b.words)
            if not b.regs:
                cap = _ceiling_note(lv, range(b.first_row, hi + 1))
                bad[i] = (f"fewer than {b.words} registers are dead across "
                          f"its capture rows ({len(cands)} free"
                          + (f" under {cap})" if cap else ")"))
                if dropped is None:
                    break
                continue
            if b.packed and b.fold_tmp is None:
                # Optional 3rd dead GPR avoids WAW hazards on sm_90a/sm_100a during fold.
                b.fold_tmp = next((r for r in cands if r not in b.regs), None)
            reserved.update(b.regs)
        if not bad:
            return width, batches, tuple(sorted(reserved))
        last = (batches, bad, reserved)
    if dropped is not None and last is not None:
        batches, bad, reserved = last
        if len(bad) < len(batches):
            kept, lost = _ring_split_batches(batches, set(bad), bad)
            dropped.update(lost)
            used_regs = set()
            for kb in kept:
                used_regs.update(kb.regs)
            return 2, kept, tuple(sorted(used_regs))
    return None


def _ring_split_batches(batches, bad_idx: set, why_of: dict):
    """``(kept batches, {pid: why})`` without the ``bad_idx`` batches. A point sampled in two
    batches leaves with both, so none is half recorded; kept batches are retagged in order."""
    why = {}
    bad = set()
    holders: Dict[int, List[int]] = {}  # pid -> the batches holding it
    for i, b in enumerate(batches):
        for pid in b.pids:
            holders.setdefault(pid, []).append(i)
    todo = collections.deque()
    for i in sorted(bad_idx):
        bad.add(i)
        todo.append((i, why_of[i]))
    while todo:  # each batch leaves once
        i, reason = todo.popleft()
        for pid in batches[i].pids:
            if pid in why:
                continue
            why[pid] = reason
            for j in holders[pid]:
                if j not in bad:
                    bad.add(j)
                    todo.append((j, "its producer sample or bracket shares a "
                                    "point with a batch that stays out of "
                                    "the ring"))
    kept = [b for i, b in enumerate(batches) if i not in bad]
    for tag, b in enumerate(kept, 1):
        b.tag = tag
    return kept, why


def _ring_deny(elig: list, why: Dict[int, str], state, warnings) -> None:
    """Take ``why``'s points out of ``elig``: each keeps 'last' with a note, a warning and
    ``state['denied']``, as ``_ring_points`` does."""
    keep = []
    for p in elig:
        reason = why.get(p.pid)
        if reason is None:
            keep.append(p)
            continue
        p.note = add_note(p.note, f"not in the ring: {reason}")
        warnings.append(f"point {p.pid} ({p.kind} {row_ref(p.row)}) keeps "
                        f"loop mode 'last', not the ring: {reason}")
        if state is not None:
            state.setdefault("denied", {})[p.pid] = reason
    elig[:] = keep


def _ring_heads_behind_a_release(batches, facts) -> Dict[int, str]:
    """``{batch index: why}`` for each batch whose head would sit between a deferred barrier and
    the NOP that reads its release (D14.4 THE HEAD BEHIND A DEFERRED BARRIER).

    A batch whose last row is a branch target holds that row alone, because a branch target
    leads its block. Phase 2 puts its head right behind the row, ahead of the row's captures,
    since after-inserts go in front. When the row is a deferred BAR, the barrier then holds the
    head's first row rather than the release NOP, so a stamp there reads late by the head."""
    targets = facts.branch_target_rows()
    why = ("its stamp sits behind a deferred barrier (BAR.SYNC.DEFER_BLOCKING) that is a branch "
           "target, where the ring's head would go between the barrier and the NOP that reads "
           "its release, so the stamp would read late")
    return {i: why for i, b in enumerate(batches)
            if b.last_row in targets and defers_barrier(facts.texts[b.last_row])}


#: the plan's reason when the the reported case rule leaves no batch, and no point failed the budget
_ALL_BEHIND_A_RELEASE = ("every ring batch sits behind a deferred barrier that is a branch "
                             "target, where its head would delay the stamp that reads the release")


def _ring_take_heads_behind_a_release(batches, facts, elig: list, state, warnings) -> list:
    """``batches`` without those the the reported case rule (``_ring_heads_behind_a_release``) takes out.

    Their points keep 'last' with the rule's reason. Because the rule decides by the batches, its
    points were never eligible, so they come off ``state['eligible']``, and a ring the rule
    empties runs as 'last' rather than refusing: shardplan's disposition refuses only a budget
    failure with eligible points. The plan applies it to every set of batches it judges: the ones
    that keep registers, the ones the batch-local fit drops, and the ones of a register search
    that fails outright. So a point behind such a barrier never counts as a budget failure, since
    the rule would take it the moment it had registers."""
    behind = _ring_heads_behind_a_release(batches, facts)
    if not behind:
        return batches
    kept, gone = _ring_split_batches(batches, set(behind), behind)
    _ring_deny(elig, gone, state, warnings)
    if state is not None and "eligible" in state:
        state["eligible"] -= len(gone)
    return kept


def _ring_no_registers_why(lv, facts, cands, batches, *, arch: str, static_bytes: int,
                           shmem: int, rings: int) -> str:
    """Why ``batches`` found no registers, neither shared ones (``cands``) nor batch-local ones.

    shardplan's disposition reads it: ``_ring_fallback_why`` offers growth on its first words,
    and a ceiling or the smallest ring's shared memory, named here, withholds that offer."""
    why = (f"no 2 registers are free to every EXIT and written by "
           f"no user row ({len(cands)} candidate(s): {cands[:8]}); "
           "no safe batch-local register allocation fits either")
    # Growth cannot help only when a ceiling binds every batch; then name the lowest.
    # each batch's rows and the row its tail lands before, as the local fit reads them
    spans = [range(b.first_row, _tail_row(b, len(facts.texts)) + 1) for b in batches]
    if spans and all(_ceiling_note(lv, s) for s in spans):
        why += f", under {_ceiling_note(lv, [r for s in spans for r in s])}"
    return _smallest_ring_leads(why, ring_layout(static_bytes, shmem, rings, RING_MIN_BYTES),
                                arch)


def _ring_unused_scoreboards(facts, exclude: set) -> list[int]:
    """Scoreboard indices unused by every kernel row and DEPBAR."""
    used, depbar = set(), set()
    for t, c in zip(facts.texts, facts.ctrl):
        used.update(i for i in (c[2], c[3]) if 0 <= i < 6)
        used.update(i for i in range(6) if c[4] & (1 << i))
        if emit_mod._root(t) == "DEPBAR":
            form = depbar_form(t)
            if form is None or not form.known:
                return []
            depbar.update(depbar_named(form))
    return sorted(set(range(6)) - used - depbar - exclude)


def _find_aligned_bank(cands: list[int], cset: set[int], bmax: int, exclude: set[int]) -> tuple:
    """Return a contiguous aligned run of ``bmax`` registers in ``cands`` not in ``exclude``."""
    align = 4 if bmax >= 4 else 2
    avail = cset - exclude
    for base in sorted(avail):
        if base % align == 0 and all(base + k in avail for k in range(bmax)):
            return tuple(base + k for k in range(bmax))
    return ()


def _global_ur_pick(pool: list[int], entry_free: list[int], *, need_t: bool) -> Optional[tuple]:
    """Pick ``(ur_p, ur_base, ur_a, ur_w, ur_t)`` for a global ring (``ur_base == ur_a``, even pair)."""
    pset = set(pool)
    ur_a = next((u for u in sorted(pset) if u % 2 == 0 and (u + 1) in pset), None)
    if ur_a is None:
        return None
    rest = [u for u in pool if u not in (ur_a, ur_a + 1)]
    if not rest:
        return None
    ur_p = rest.pop(0)
    if need_t:
        if not rest:
            return None
        ur_t = rest.pop(0)
    else:
        ur_t = rest.pop(0) if rest else -1
    if rest:
        ur_w = rest.pop(0)
    else:
        taken = {ur_a, ur_a + 1, ur_p, ur_t}
        ef = [u for u in entry_free if u not in taken]
        if not ef:
            return None
        ur_w = ef[0]
    if ur_t < 0:
        # Early up-clamp uses ur_t only at entry before ur_p/ur_w are finished or from entry_free.
        taken = {ur_a, ur_a + 1, ur_p, ur_w}
        ef = [u for u in entry_free if u not in taken]
        if not ef:
            return None
        ur_t = ef[0]
    return (ur_p, ur_a, ur_a, ur_w, ur_t)


def _smem_ring_plan(lv, facts, elig: list, *, arch: str, block, shmem: int,
                    ring_bytes: Optional[int], static_bytes: int, regcount: int,
                    register_mode: str, used: set, kit_sb: int, warnings: List[str],
                    ring_cap: Optional[int] = None,
                    cluster: Optional[tuple] = None, cooperative: bool = False, grid=None,
                    num_sms: Optional[int] = None, state: Optional[dict] = None,
                    warp_filter: Optional[WarpFilter] = None,
                    drain: bool = False, drain_refused: str = "",
                    entry_row: int = 0,
                    policy: str = RING_POLICY_EARLY_RECENT,
                    ring_storage: str = RING_STORAGE_DEFAULT,
                    ring_scope: str = RING_SCOPE_DEFAULT) -> Optional[SmemRingPlan]:
    """The shard's ring (scoreboard, registers, bytes, batches), or None with the reason in
    ``warnings`` (D14.1 / 14.6). Supports shared-memory and global-memory rings as well as
    ``early+recent`` and ``early`` (clamp) policies."""
    is_global = (ring_storage == RING_STORAGE_GLOBAL)
    is_early = (policy == RING_POLICY_EARLY)
    why = None
    batches = _ring_batches(elig, facts)
    bx, by, bz = (tuple(block) + (1, 1, 1))[:3]
    rings, select_warp = ring_rings((bx, by, bz), warp_filter)
    lay_min = ({"alloc": 0, "alloc_base": 0, "ring0": 0, "shmem_ring": shmem}
               if is_global else ring_layout(static_bytes, shmem, rings, RING_MIN_BYTES))
    coop_proof = (not is_global) and bool(cooperative) and register_mode == "lower-occupancy"
    grid_ctas, coop_min = 0, None
    if coop_proof and grid is not None and num_sms is not None:
        grid_ctas = math.prod(int(v) for v in grid)
        coop_min = ctas_per_sm(arch, regcount, bx * by * bz, lay_min["alloc"])
    real_cluster = (not is_global) and (cluster is not None and math.prod(cluster) != 1)
    if state is not None:
        state.pop("real_cluster", None)
        if real_cluster:
            state["real_cluster"] = True
        state["cooperative_resides"] = ((not is_global) and bool(cooperative)
                                        and cooperative_ring_resides(
                                            arch, regcount, block, static_bytes, shmem,
                                            warp_filter, grid, num_sms, cluster))
        state.pop("cooperative_need", None)
        if (not is_global) and cooperative and num_sms is None and grid is not None and not real_cluster:
            state["cooperative_need"] = (math.prod(int(v) for v in grid),
                                         ctas_per_sm(arch, regcount, bx * by * bz,
                                                     lay_min["alloc"]))
    if is_global and not global_ring_plans_on(arch):
        why = (f"global-memory rings require uniform-base global stores (UR_BASE_STG_ARCHES), "
               f"not supported on {arch}")
    elif (not is_global) and not ring_plans_on(arch):
        why = (f"the shared-memory base law is not measured on {arch} (model.SMEM_BASE_MEASURED)")
    elif (not is_global) and static_bytes <= 0 and arch in SMEM_BASE_SECTION_ONLY:
        why = (f"the kernel has no .nv.shared.<function> section, and on {arch} the shared-memory "
               f"base law is measured only for kernels with one (model.SMEM_BASE_SECTION_ONLY)")
    elif (not is_global) and register_mode == "no-change":
        why = ("register_mode 'no-change' forbids the ring's shared-memory growth (D14.1)")
    elif coop_proof and real_cluster:
        why = ("a cooperative cluster launch cannot keep the ring under register_mode "
               "'lower-occupancy': that mode proves that the grown grid co-resides by counting "
               "resident CTAs per SM times SMs, and that count cannot show that each cluster's "
               "CTAs still fit in one GPC (D14.1)")
    elif coop_proof and (grid is None or num_sms is None):
        why = ("a cooperative grid keeps the ring under register_mode 'lower-occupancy' only when "
               "the plan can prove the grid co-resides after the growth: pass num_sms (the CLI's "
               "--num-sms, the SDK's num_sms; the serve reads the GPU catalog) with the grid, or "
               "use 'same-occupancy' (D14.1)")
    elif coop_min is not None and grid_ctas > coop_min * num_sms:
        why = (f"the cooperative grid's {grid_ctas} CTAs cannot co-reside after the growth: "
               f"{coop_min} resident CTA(s) per SM x {num_sms} SMs = {coop_min * num_sms} at "
               f"{regcount} registers and the smallest ring ({RING_MIN_BYTES} B per warp) (D14.1)")
    elif not batches:
        why = "no point is eligible for the ring"
    elif (not is_global) and any(any(src in t for src in SMEM_SIZE_SOURCES) for t in facts.texts):
        why = (f"the kernel reads its shared memory size ({', '.join(SMEM_SIZE_SOURCES)}) and may "
               f"size scratch from the grown allocation")
    elif (any("USETMAXREG.TRY_ALLOC" in t for t in facts.texts)
          and (entry_why := _try_alloc_drain_why(facts, [entry_row], "the ring's entry setup"))):
        why = entry_why
    sb = bmax = pool = regs = setup = lay = None
    ur_p = ur_base = ur_a = ur_w = ur_t = -1
    ur_addr_hi = None
    setup_only_urs: tuple = ()
    sb_shared = None
    bump_first = False
    local_regs = False
    short_why = None  # why the partial local fit left batches out, if it did
    up_clamp = None
    entry_up = None
    early_mode = "up"
    written_all = 0
    for r in range(len(facts.texts)):
        written_all |= lv.writes_at(r)
    if is_early:
        up_free = [u for u in lv.free_units("UP", lv.busy_to_exit(0) | written_all)
                   if f"UP{u}" not in used]
        if up_free:
            up_clamp = up_free[0]
            early_mode = "up"
        elif arch == "sm_120a" and not is_global:
            early_mode = "uvimnmx"
        else:
            early_mode = "ushf"
    if is_global:
        entry_up = (up_clamp if up_clamp is not None
                    else next((u for u in lv.free_units("UP", lv.busy_at(entry_row))
                               if f"UP{u}" not in used), None))
    if why is None:
        bmax = 2
        while bmax < max(b.words for b in batches):
            bmax *= 2
        pool = _ur_pool(lv, used)
        if is_global:
            entry_ur_free = [u for u in lv.free_units("UR", lv.busy_at(entry_row))
                             if f"UR{u}" not in used]
            picked = _global_ur_pick(pool, entry_ur_free,
                                     need_t=(not is_early or early_mode != "up"))
            if picked is None:
                why = (f"the global ring needs an even uniform register pair and free URs to "
                       f"every EXIT ({len(pool)} free)")
            else:
                ur_p, ur_base, ur_a, ur_w, ur_t = picked
                ur_addr_hi = ur_a + 1
                pset = set(pool)
                setup_only_urs = tuple(u for u in (ur_w, ur_t) if u not in pset)
        else:
            if len(pool) < 5:
                why = (f"the ring needs 5 uniform registers free to every EXIT ({len(pool)} free)")
            else:
                ur_p, ur_base, ur_a, ur_w, ur_t = pool[:5]
    if why is None:
        # D14.1 THE CLUSTER RANK (E0556): a cluster kernel's shared addresses carry the
        # CTA's rank in the top byte (``offset | SR_CgaCtaId << 24``), so a cluster launch reads it
        # at run time and requires keeping resident CTAs per SM in every mode; cooperative launches
        # under 'lower-occupancy' require a co-residency proof (``cooperative_resides``).
        # USETMAXREG: ``lv`` marks registers above a row's ceiling busy there so batch,
        # local, entry setup, and exit copy units all stay under every active register ceiling.
        busy = lv.busy_to_exit(0)
        written = 0
        for r in range(len(facts.texts)):
            written |= lv.writes_at(r)
        cands = [u for u in lv.free_units("R", busy | written) if f"R{u}" not in used]
        cands = lv.fresh_first(cands)
        # Batch registers: the lowest aligned run (one STS.128 per four words), else quad+pair
        # packing that takes fresh registers first, else a narrower batch; one register stays
        # for the entry setup.
        while bmax >= 2:
            packed_regs = (_find_aligned_bank(cands, set(cands), bmax, set())
                           or _pack_batch_regs(cands, bmax))
            if packed_regs:
                regs = packed_regs
                runs = epi_mod.sts_runs(regs)
                if any(bits < min(128, 32 * bmax) for bits, _w, _r in runs):
                    warnings.append(f"the ring's {bmax} batch registers are not one aligned run "
                                    f"({regs}): the batch stores go out narrower than STS.128 (D14.6)")
                break
            bmax //= 2
            if bmax >= 2:
                # Two words pack a bracket's wait beside its tag (D14.6); the points are
                # settled once the ring is planned.
                batches = (_ring_two_word_batches(elig, facts) if bmax == 2
                           else _ring_batches(elig, facts, max_words=bmax))
        if regs is None:
            # Stamps need survive only to their batch's store, so at the cap use dead local
            # windows and retire the store before the kernel gets its GPRs back.
            local_drop: Dict[int, str] = {}
            local = _ring_local_registers(lv, facts, elig, used, dropped=local_drop)
            if local is not None:
                if local_drop:
                    # A partial fit (D14.6): batches without registers stay 'last'. Those the
                    # rule would take anyway leave with its reason; the rest failed the
                    # budget, so should the rule take every batch the fit kept, the plan's reason
                    # is the no-registers reason for these, not the rule's.
                    short = [b for b in batches if not local_drop.keys().isdisjoint(b.pids)]
                    short = _ring_take_heads_behind_a_release(short, facts, elig, state, warnings)
                    if short:
                        short_why = _ring_no_registers_why(
                            lv, facts, cands, short, arch=arch, static_bytes=static_bytes,
                            shmem=shmem, rings=rings)
                    _ring_deny(elig, local_drop, state, warnings)
                bmax, batches, regs = local
                local_regs = True
                warnings.append("ring: borrowing registers within each capture batch; each "
                                "shared-memory store is waited on before the kernel reuses them. "
                                "This preserves the register cap but adds store-wait overhead "
                                "between batches.")
        if regs is None:
            # no register at all: a point the the reported case rule would take is no budget failure
            batches = _ring_take_heads_behind_a_release(batches, facts, elig, state, warnings)
            why = (_ring_no_registers_why(lv, facts, cands, batches, arch=arch,
                                          static_bytes=static_bytes, shmem=shmem, rings=rings)
                   if batches else _ALL_BEHIND_A_RELEASE)
        else:
            # The setup register lives over the entry rows only; any register free at the
            # entry row.
            setup = [u for u in lv.free_units("R", lv.busy_at(entry_row))
                     if u not in regs and f"R{u}" not in used]
            if not setup:
                why = "no register is free at the entry for the ring's setup"
                # under a ceiling at the entry row growth frees nothing there: name it
                cap_note = _ceiling_note(lv, [entry_row])
                if cap_note:
                    why += f", under {cap_note}"
                # the smallest ring's misfit leads for the entry setup as it does for the batch
                # registers (_ring_no_registers_why; the reported case item 4)
                why = _smallest_ring_leads(why, lay_min, arch)
    if why is None:
        # A batch on a branch-target deferred BAR leaves the ring, and its points keep 'last',
        # where their stamps read the release (D14.4).
        kept = _ring_take_heads_behind_a_release(batches, facts, elig, state, warnings)
        if len(kept) < len(batches):
            batches = kept
            if not batches:
                # the points the partial fit left out, if any, still count, and their reason
                # decides
                why = short_why or _ALL_BEHIND_A_RELEASE
            elif local_regs:
                regs = tuple(sorted({r for b in batches for r in b.regs}))
    if why is None:
        # Entry/exit use is disjoint from recording, so its index need not stay reserved. The
        # ring may never drain a live kernel event.
        sb, sb_shared = _ring_barrier_pick(facts, batches=batches, prefer=kit_sb, local=local_regs)
        if sb is None:
            why = f"{RING_NO_SCOREBOARD}: {sb_shared}"
            sb_shared = None
        elif local_regs:
            # One index per batch, free of kernel events where its tail goes; else 'last'.
            batch_sb = sb_shared.pop("batch_sb")
            for b in batches:
                b.sb = batch_sb.get(b.tag)
            lost = sb_shared.pop("dropped", {})
            if lost:
                idx = {i for i, b in enumerate(batches) if b.tag in lost}
                kept, gone = _ring_split_batches(
                    batches, idx, {i: lost[b.tag] for i, b in enumerate(batches)
                                   if i in idx})
                _ring_deny(elig, gone, state, warnings)
                batches = kept
                if not batches:
                    why = (f"{RING_NO_SCOREBOARD}: every batch's store would meet a "
                           "kernel event on all six indices")
                    sb_shared = None
                else:
                    regs = tuple(sorted({r for b in batches for r in b.regs}))
            if why is None:
                sb_shared["indices"] = sorted({b.sb for b in batches})
                warnings.append(f"ring: each batch's store arms the scoreboard index no kernel "
                                f"event may hold where that store goes (indices "
                                f"{sb_shared['indices']} across {len(batches)} batches), and its "
                                f"drain comes before any kernel row that touches that index or "
                                f"the batch's registers, so the kernel never waits on a ring "
                                f"store")
    if why is None and real_cluster:
        bare = ctas_per_sm(arch, regcount, bx * by * bz, lay_min["alloc_base"])
        if ctas_per_sm(arch, regcount, bx * by * bz, lay_min["alloc"]) < bare:
            why = (f"a cluster launch requires the ring to keep the resident CTAs per SM, because "
                   f"the plan does not model how a GPC packs clusters, and even the smallest "
                   f"ring, {RING_MIN_BYTES} B per warp, would lower them below {bare}")
    auto_note = ""
    if why is None and is_global:
        warps = -(-(bx * by * bz) // 32)
        auto = ring_bytes is None
        from .. import runner as runner_mod
        budget = runner_mod.readback_budget_bytes()
        pass_words = _ring_pass_words(elig, batches, bmax, facts)
        if grid is not None:
            total_warps = (_filter_warps(grid, block, warp_filter) if warp_filter
                           else math.prod(int(v) for v in grid) * warps)
        else:
            total_warps = 0
        if auto:
            in_loop = any(p.loop_header is not None for p in elig)
            floor_bytes = 65536 if in_loop else RING_MIN_BYTES
            want = max(floor_bytes, 1 << max(0, 4 * max(1, pass_words) - 1).bit_length())
            want = min(GLOBAL_RING_MAX_BYTES, max(RING_MIN_BYTES, want))
            while want > RING_MIN_BYTES and total_warps and want * total_warps > budget // 2:
                want //= 2
            size = max(RING_MIN_BYTES, want)
            ring_bytes = size
            auto_note = (f"{size} B per warp: global-memory ring ({warps} warp(s) per CTA, zero "
                         f"shared memory; {len(batches)} batch(es) x {bmax} words)")
            warnings.append(f"ring size auto: {auto_note}")
        else:
            size = int(ring_bytes)
        lay = lay_min
    elif why is None:
        warps = -(-(bx * by * bz) // 32)
        threads = bx * by * bz
        auto = ring_bytes is None
        base_ctas = ctas_per_sm(arch, regcount, threads, lay_min["alloc_base"])
        per_cta_max = SMEM_PER_CTA_MAX.get(arch, SMEM_PER_CTA_MAX["sm_100a"])
        from .. import runner as runner_mod
        budget = runner_mod.readback_budget_bytes()
        bounded = auto and bool(warp_filter) and grid is not None
        total_warps = _filter_warps(grid, block, warp_filter) if bounded else 0

        def verdict(size: int) -> tuple:
            """``(layout, resident CTAs, why not)`` for one ring size (D14.1)."""
            lay = ring_layout(static_bytes, shmem, rings, size)
            after = ctas_per_sm(arch, regcount, threads, lay["alloc"])
            misfit = _ring_misfit(lay, arch)
            if misfit is not None:
                return lay, after, misfit
            if coop_proof and grid_ctas > after * num_sms:
                return lay, after, (f"leaves {after} resident CTA(s) per SM x {num_sms} SMs = "
                                    f"{after * num_sms} < the cooperative grid's {grid_ctas} CTAs "
                                    f"(D14.1)")
            if after < base_ctas and (auto or register_mode != "lower-occupancy" or real_cluster):
                # under an explicit lower-occupancy only a real cluster gets here, and only above
                # the smallest ring, which keeps them (the check above), so the loop halves on
                low = ("" if auto or register_mode == "lower-occupancy"
                       else f" under register_mode={register_mode!r}")
                return lay, after, f"lowers the resident CTAs per SM below {base_ctas}{low}"
            if auto and ring_cap is not None and size > ring_cap:
                # the planner found the record keeps every warp with this ring alone
                return lay, after, f"is over the {ring_cap} B that lets the record keep every warp"
            if bounded and size > RING_MIN_BYTES and size * total_warps > budget // 2:
                return lay, after, (f"needs more than half the {mib_text(budget)} read-back "
                                    f"budget over the filter's {total_warps} warps")
            return lay, after, None

        if auto:
            # D14.2 THE DEFAULT SIZE (owner: as much shared memory as we can use without hurting
            # occupancy): the largest power of two that keeps the resident CTAs per SM, fits the
            # per-CTA maximum, and still co-resides a cooperative grid. With an
            # explicit warp filter it is also bounded by half the read-back budget. Where the
            # size law would cut CTAs off the record its words grow, the planner plans once more
            # with the largest ring that keeps every warp (``ring_cap``).
            size = RING_MAX_BYTES
            reasons = []
            while size >= RING_MIN_BYTES:
                lay, after, bad = verdict(size)
                if bad is None:
                    break
                reasons.append(f"{size} B {bad}")
                size //= 2
            if size < RING_MIN_BYTES:
                why = (f"no ring of {RING_MIN_BYTES}..{RING_MAX_BYTES} B per "
                       f"warp keeps the launch: {reasons[-1]}")
            else:
                over = bounded and size * total_warps > budget // 2
                pass_words = _ring_pass_words(elig, batches, bmax, facts)
                auto_note = (f"{size} B per warp: the largest ring that keeps {after} resident "
                             f"CTA(s) per SM ({warps} warp(s) per CTA"
                             + (f", {rings} ring(s) per CTA: warp {select_warp}'s, and one dummy "
                                f"ring the other {warps - 1} write and nobody reads"
                                if select_warp is not None else "")
                             + f", {lay['alloc']} B allocated of {per_cta_max} B per CTA, "
                               f"{SMEM_PER_SM.get(arch, SMEM_PER_SM['sm_100a'])} B per SM)"
                             + (f"; {size * 2} B {reasons[-1].split(' B ', 1)[1]}" if reasons
                                else f"; the cap is {RING_MAX_BYTES} B")
                             + (f"; one pass of every batch is {4 * pass_words} B ({len(batches)} "
                                f"batches x {bmax} words x 4 B x the trip estimate), so the ring "
                                f"holds {size // (4 * pass_words) if pass_words else 0} pass(es)"
                                if pass_words else "")
                             + (f"; at most half the {mib_text(budget)} read-back budget over "
                                f"the filter's {total_warps} warps" if bounded
                                # the planner's cap already says the record keeps every warp
                                else "" if ring_cap is not None
                                else "; not bounded by the read-back budget: the size law narrows "
                                     "the captured blocks instead (D11)"))
                if over:
                    # The smallest ring still breaks the bound: the size law and the run path
                    # refuse or fall back, so the note must not claim the bound.
                    auto_note += (f" — the smallest ring still needs {size * total_warps} B, over "
                                  f"that half: the run needs readback_bytes, warps.early (counted "
                                  f"mode) or a smaller grid")
                warnings.append(f"ring size auto: {auto_note}")
                ring_bytes = size
        else:
            # An explicit size: halved by the residency rule, any fit under lower-occupancy.
            size = ring_bytes
            while True:
                lay, after, bad = verdict(size)
                if bad is None:
                    break
                if register_mode == "no-change" or size // 2 < RING_MIN_BYTES:
                    why = f"a ring of {size} B per warp {bad}"
                    break
                size //= 2
            if why is None and size != ring_bytes:
                warnings.append(f"the ring shrank to {size} B per warp so the launch keeps its "
                                f"resident CTAs per SM ({after})")
        if why is None and coop_proof:
            own = getattr(facts, "regcount", None) or regcount
            before = ctas_per_sm(arch, own, threads, lay_min["alloc_base"])
            warnings.append(f"cooperative grid under register_mode 'lower-occupancy': its "
                            f"{grid_ctas} CTAs co-reside after the growth, {after} per SM x "
                            f"{num_sms} SMs = {after * num_sms} ({before} per SM at the kernel's "
                            f"own {own} registers and no ring; D14.1)")
    if why is not None:
        kind = "global-memory" if is_global else "shared-memory"
        warnings.append(f"no point stores to the {kind} ring: {why}")
        if state is not None:
            state["why"] = why
        return None
    fold_used: set = set()
    if bmax == 2 and not local_regs:
        for b in batches:
            if b.packed:
                cand_tmp = next((r for r in cands if r not in regs and r != setup[0]), None)
                if cand_tmp is not None:
                    b.fold_tmp = cand_tmp
                    fold_used.add(cand_tmp)
    bank2: tuple = ()
    sb2: Optional[int] = None
    if not local_regs and not drain and len(batches) >= 2:
        bank2 = _find_aligned_bank(cands, set(cands), bmax, set(regs) | {setup[0]} | fold_used)
        if bank2:
            extra_sbs = _ring_unused_scoreboards(facts, {sb})
            if extra_sbs:
                sb2 = kit_sb if kit_sb in extra_sbs else extra_sbs[0]
            else:
                bank2 = ()
    if not local_regs:
        for i, b in enumerate(batches):
            if bank2 and i % 2 == 1:
                b.regs = bank2[:b.words]
                b.sb = sb2
            else:
                b.regs = regs[:b.words]
    pad_zeros: list[int] = []
    if not local_regs:
        # The same per-quad check batch_store_regs makes, so every pad chosen here is stored.
        for i, b in enumerate(batches):
            bk = bank2 if (bank2 and i % 2 == 1) else regs
            pad = epi_mod.batch_pad_register(bk, b.words)
            if pad is not None and pad not in pad_zeros:
                pad_zeros.append(pad)
    if bmax == 2:
        # The ring is planned: only now may its points and warnings say what it keeps (D14.6).
        _ring_settle_two_words(elig, batches, facts, warnings, local=local_regs)
    prefix_slots = 0 if is_early else (size // (4 * bmax) // 2)
    sr = SmemRingPlan(bytes=size, batch_words=bmax, sb=sb, ur_p=ur_p, ur_base=ur_base,
                      ur_a=ur_a, ur_w=ur_w, ur_t=ur_t, r_setup=setup[0], regs=regs,
                      ring0=0 if is_global else lay["ring0"], shmem=shmem,
                      shmem_ring=shmem if is_global else lay["shmem_ring"],
                      static_bytes=0 if is_global else static_bytes,
                      alloc=0 if is_global else lay["alloc"], batches=list(batches),
                      sb_shared=sb_shared, bump_first=bump_first, auto=bool(auto_note),
                      auto_note=auto_note, block_dims=(bx, by, bz), local_regs=local_regs,
                      prefix_slots=prefix_slots, select_warp=select_warp,
                      rings=0 if is_global else rings,
                      tag_bits=RING_TAG_BITS if any(b.packed for b in batches) else 0,
                      rank_base=(False if is_global else (cluster is not None)),
                      policy=policy, storage=ring_storage, scope=ring_scope,
                      up_clamp=up_clamp, early_mode=early_mode,
                      bank2=bank2, sb2=sb2, ur_addr_hi=ur_addr_hi,
                      pad_zeros=tuple(pad_zeros), setup_only_urs=setup_only_urs,
                      entry_up=entry_up)
    if drain and real_cluster and not drain_refused:
        # D21 with D14.1: a real cluster's base carries the CTA's rank in its top byte,
        # and the drain's UBLKCP reads the ring through that base (ringdrain_rows._copy_rows).
        # No run has shown a bulk copy reading a shared address in that form, so the ring
        # copies at EXIT. A cluster of one CTA runs at rank 0, so its addresses are the plain
        # ones and it drains.
        shape = (f"clusters of {'x'.join(str(int(c)) for c in cluster)} CTAs"
                 if math.prod(cluster) else "clusters whose shape is set at launch")
        drain_refused = (f"the kernel runs in {shape}, so each CTA's ring base carries its "
                         f"cluster rank (D14.1), and no run has shown the drain's bulk copy "
                         f"reading a shared address that carries one")
    if drain and drain_refused:
        from . import ringdrain
        warnings.append(ringdrain.refused_note(drain_refused))
    elif drain:
        _plan_drain(sr, lv, facts, elig, pool[5:], used, warnings, arch=arch, grid=grid,
                    warp_filter=warp_filter)
    return sr


def _drain_tail_row(b: RingBatch, branch_targets) -> int:
    """The row batch ``b``'s tail goes in before, by the emitter's own rule."""
    return b.last_row + 1 if b.capture_after_last_row(branch_targets) else b.last_row


def _plan_drain(sr: SmemRingPlan, lv, facts, elig: list, ur_free: list, used: set,
                warnings: List[str], *, arch: str, grid, warp_filter) -> None:
    """D21 THE RING DRAIN (driver/ringdrain.py) on a planned ring: on success ``sr.drain`` holds
    the plan and the ring becomes the plain circle; on a refusal the ring copies at EXIT as
    before (D14.5), and a warning names the reason.

    Every unit the drain borrows is one nothing else can take: its uniform registers and its
    predicate are free from the entry to every EXIT, outside the ring's five and the caller's
    names; a tail's pool take uses the ring's own batch registers, which its STS have read by
    then, and a predicate free at the tail row. A register merely dead at the tail is never
    taken, because the points' homes are planned after the ring."""
    from . import ringdrain
    from .cfgfacts import kernel_desc_bank
    branch = facts.branch_target_rows()
    rows = {b.tag: _drain_tail_row(b, branch) for b in sr.batches}
    loop_of = {p.pid: p.loop_header for p in elig}
    loops: Dict[int, List[int]] = {}
    for b in sr.batches:
        heads = {loop_of.get(pid) for pid in b.pids} - {None}
        if heads:
            loops.setdefault(max(heads), []).append(b.tag)
    take = {}
    for b in sr.batches:
        regs = list(b.regs if sr.local_regs else sr.regs)
        p_free = [u for u in lv.free_units("P", lv.busy_at(rows[b.tag]))
                  if f"P{u}" not in used]
        take[b.tag] = (regs, p_free)
    up_free = [u for u in lv.free_units("UP", lv.busy_to_exit(0)) if f"UP{u}" not in used]
    # A kernel row other than the flush that arms SB0 (facts.ctrl: write and read barrier).
    sb0_rows = [i for i, (t, c) in enumerate(zip(facts.texts, facts.ctrl))
                if ringdrain.BULK_SB in (c[2], c[3]) and ringdrain.opcode(t) != ringdrain.FLUSH_OP]
    gx, gy, gz = (tuple(int(v) for v in (grid or (1, 1, 1))) + (1, 1, 1))[:3]
    wpc = -(-math.prod(sr.block_dims) // 32)
    ctas = getattr(warp_filter, "ctas", None) if warp_filter else None
    n_warps = (int(ctas[1]) + 1 if ctas is not None else gx * gy * gz) * wpc
    # The buffers are read back in the run's one dispatch beside every launch's record, and
    # the shards are not planned yet, so the planner sizes them once it knows the shards
    # (ringdrain.size_for_run); the ring's plan holds provisional sizes until then.
    dp, why = ringdrain.plan_ring_drain(
        facts.texts, sorted(rows.items()), arch=arch, ring_bytes=sr.bytes, n_warps=n_warps,
        ur_pool=[u for u in ur_free if f"UR{u}" not in used], up_pool=up_free,
        waits={b.tag: ringdrain.batch_waits(b.samples) for b in sr.batches}, take_pools=take,
        loops=list(loops.values()), select_warp=sr.select_warp,
        counted=bool(warp_filter) and bool(warp_filter.counted), sb0_rows=sb0_rows,
        bump_first=sr.bump_first, warp_filter=warp_filter,
        desc_param=kernel_desc_bank(facts, arch) or 0)
    if dp is None:
        warnings.append(ringdrain.refused_note(why))
        return
    sr.drain, sr.prefix_slots = dp, 0
    warnings.extend(ringdrain.deferred_notes(dp))


def _proven_flow(facts, batches):
    """``((roots, row successors, jump tables), None)`` when the control flow is complete
    enough to prove event lifetimes, else ``(None, why not)``. A jump table whose every target
    the cubin proves is ordinary control flow."""
    if not batches:
        return None, "no ring batch was given"
    stats = getattr(getattr(facts, "cfg", None), "stats", {})
    brx = dict(getattr(facts, "brx_targets", None) or {})
    if stats.get("bra_unresolved"):
        return None, (f"the control flow is incomplete ({stats['bra_unresolved']} branch(es) "
                      "to no row of the function)")
    if stats.get("bssy_unresolved"):
        return None, (f"the control flow is incomplete ({stats['bssy_unresolved']} BSSY/BSYNC "
                      "pairing(s) did not resolve)")
    if stats.get("term_indirect") and stats["term_indirect"] != len(brx):
        first = next((r for r, t in enumerate(facts.texts)
                      if emit_mod._root(t) in ("BRX", "JMX") and r not in brx), None)
        at = f", the first unproven at {row_ref(first)}" if first is not None else ""
        return None, (f"the control flow is incomplete ({stats['term_indirect']} indirect "
                      f"branch(es) (BRX/JMX) and the cubin proves the targets of {len(brx)}{at})")
    roots = [emit_mod._root(t) for t in facts.texts]
    if not getattr(facts, "cfg_calls", None):
        call = next((r for r, root in enumerate(roots) if root in ("CALL", "RET")), None)
        if call is not None:
            return None, (f"the control flow is incomplete (a {roots[call]} at "
                          f"{row_ref(call)} and no call facts)")
    succ = reuse_successors(facts)
    if succ is None:
        return None, "the control flow is incomplete (the kernel has no control-flow graph)"
    return (roots, succ, brx), None


def _ring_barrier_conflicts(facts, batches, *, handoffs=None, causes=None) -> int:
    """Indices whose kernel and ring event lifetimes may overlap on any path.

    Ring waits are unconditional; kernel waits end liveness only when unpredicated. Joins and
    back edges union, and incomplete control flow proves nothing. The sites are the emitter's
    actual before/after captures.

    ``causes``, when a dict, learns why for the refusal: ``{"flow": why not}`` when the control
    flow proves nothing, else ``{index: (row, kernel)}``, the row where that index's lifetimes
    first met, ``kernel`` True when the kernel's own instruction there sets or waits on it
    under a ring event, False when the ring's wait, store or drain there meets a kernel event."""
    flow, gap = _proven_flow(facts, batches)
    if flow is None:
        if causes is not None:
            causes["flow"] = gap
        return 0x3f
    roots, succ, brx = flow
    n = len(roots)
    before, after = [0] * n, [0] * n  # bit 0: wait; bit 1: set
    targets = facts.branch_target_rows()
    for b in batches:
        # The wait goes on the batch's first write (emit_loops' first_write). Phase 1 puts the
        # head before last_row (behind it, phase 2, when last_row is a branch target), so in a
        # batch on one row the head's tag MOV comes first: before the row, or behind a branch
        # target. Otherwise it is the first capture: behind first_row for a stamp on a branch
        # target and for a producer sample, which sits behind its load, so the load's own index
        # is live at the wait.
        if b.first_row in targets:
            first_after = True
        elif b.first_row == b.last_row:
            first_after = False
        else:
            first_after = b.samples[0]["role"] == "prod"
        (after if first_after else before)[b.first_row] |= 1
        # The tail's store sets the index where the emitter puts the tail: behind last_row when
        # the last capture sits there (the builder's tail_after), else before it.
        post = getattr(b, "tail_after", None)
        if post is None:
            post = b.samples[-1]["role"] == "post" or b.last_row in targets
        (after if post else before)[b.last_row] |= 2
    drains = {r for r, root in enumerate(roots) if root in ("CALL", "RET")}
    drain_pcs = {facts.addrs[r] for r in drains}
    for r, t in enumerate(facts.texts):
        if roots[r] in emit_mod._DIRECT_BRANCH_ROOTS:
            m = emit_mod._HEX_TGT_RE.search(t.strip())
            if m and int(m.group(1), 16) in drain_pcs:
                drains.add(r)
    # ... and before a BRX whose jump table lands on one.
    drains.update(b for b, ts in brx.items() if any(roots[x] in ("CALL", "RET") for x in ts))
    incoming = [None] * n
    incoming[0] = (0, 0)
    todo = collections.deque([0])
    conflicts = 0
    recording = {r for b in batches for r in range(b.first_row, b.last_row + 1)}
    while todo:
        r = todo.popleft()
        live, ring = incoming[r]
        conflicts_before_row, kernel_hit = conflicts, 0
        for phase, events in enumerate((before[r], after[r])):
            if events & 1:
                conflicts |= live
                ring = 0
            if events & 2:
                conflicts |= live
                ring = 0x3f
            if phase == 0:
                predicated = facts.texts[r].lstrip().startswith("@")
                if r in drains or roots[r] in facts_mod._EXIT_ROOTS:
                    conflicts |= live
                    # A guarded EXIT's continuing path skips the copy block and its drain.
                    if r in drains or not predicated:
                        ring = 0
                c = facts.ctrl[r]
                sets = sum(1 << i for i in set((c[2], c[3])) if 0 <= i < 6)
                refs = sets | c[4]
                if handoffs is not None and r not in targets and r not in recording:
                    # Before the kernel reuses an index, finish only our stores; never inside
                    # capture brackets or on branch targets.
                    handoffs[r] = handoffs.get(r, 0) | (ring & refs & ~live)
                    conflicts |= live & handoffs[r]
                    ring &= ~handoffs[r]
                kernel_hit = ring & refs
                conflicts |= kernel_hit
                live = (live if predicated else live & ~c[4]) | sets
        fresh = conflicts & ~conflicts_before_row
        if fresh and causes is not None:
            for i in range(6):
                if fresh & (1 << i):
                    causes[i] = (r, bool(kernel_hit & (1 << i)))
        for nxt in succ[r]:
            old = incoming[nxt]
            new = (live | old[0], ring | old[1]) if old is not None else (live, ring)
            if new != old:
                incoming[nxt] = new
                todo.append(nxt)
    return conflicts


def _ring_tail_live(facts, batches):
    """``(per batch, the kernel scoreboard events that may be outstanding where its STS tail
    goes, None)``, or ``(None, why not)`` when the control flow is incomplete. Same sites as
    ``_ring_barrier_conflicts``."""
    flow, gap = _proven_flow(facts, batches)
    if flow is None:
        return None, gap
    roots, succ, _brx = flow
    n = len(roots)
    incoming: List[Optional[int]] = [None] * n
    incoming[0] = 0
    before, after = [0] * n, [0] * n
    todo = collections.deque([0])
    while todo:
        r = todo.popleft()
        live = incoming[r]
        before[r] |= live
        predicated = facts.texts[r].lstrip().startswith("@")
        c = facts.ctrl[r]
        sets = sum(1 << i for i in set((c[2], c[3])) if 0 <= i < 6)
        live = (live if predicated else live & ~c[4]) | sets
        after[r] |= live
        for nxt in succ[r]:
            old = incoming[nxt]
            new = live | (old or 0)
            if new != old:
                incoming[nxt] = new
                todo.append(nxt)
    targets = facts.branch_target_rows()
    out = []
    for b in batches:
        tail_after = getattr(b, "tail_after", None)
        if tail_after is None:
            tail_after = (b.samples[-1]["role"] == "post" or b.last_row in targets)
        out.append(after[b.last_row] if tail_after else before[b.last_row])
    return out, None


def _ring_pick_local(facts, batches, depbar: set, prefer) -> tuple:
    """Batch-local registers (D14.6): each batch's store and drain are one unpredicated group,
    so a batch only needs an index no kernel event may hold where its tail goes; a batch with
    none stays out (``dropped``). -> ``(sb, meta)`` or ``(None, why)``."""
    live, gap = _ring_tail_live(facts, batches)
    if live is None:
        return None, (f"{gap}, so no index is proven free of kernel events where a batch's "
                      "store goes")
    allowed = [i for i in range(6) if i not in depbar]
    sb_of, dropped = {}, {}
    for b, mask in zip(batches, live):
        free = [i for i in allowed if not mask & (1 << i)]
        if not free:
            dropped[b.tag] = ("every scoreboard index may hold a kernel "
                              "event where its store goes")
            continue
        sb_of[b.tag] = prefer if prefer in free else free[0]
    if not sb_of:
        return None, ("no batch has a scoreboard index free of kernel events where its store goes")
    head = prefer if prefer in allowed else (allowed[0] if allowed else None)
    if head is None:
        return None, "every scoreboard index is named by a DEPBAR"
    return head, {"policy": "per_batch", "batch_sb": sb_of,
                  **({"dropped": dropped} if dropped else {})}


def _no_disjoint_index_why(facts, causes, depbar) -> str:
    """The tail of the refusal when no index has disjoint lifetimes: what left the control
    flow incomplete, else per index a row where its kernel and ring events meet, the first
    the walk found, which need not be the earliest row in the function (``causes`` from
    ``_ring_barrier_conflicts``), or the DEPBAR that names it."""
    if "flow" in causes:
        return f": {causes['flow']}, so no lifetime is proven"
    parts = []
    for i in range(6):
        if i in causes:
            row, kernel = causes[i]
            if kernel:
                parts.append(f"SB{i}: the kernel's {emit_mod._root(facts.texts[row])} at "
                             f"{row_ref(row)} sets or waits on it while a ring store may be "
                             "in flight")
            else:
                parts.append(f"SB{i}: the ring's wait, store or drain at {row_ref(row)} meets "
                             "a kernel event that may still be outstanding on it")
        elif i in depbar:
            parts.append(f"SB{i}: a DEPBAR names it")
    return f" ({'; '.join(parts)})" if parts else ""


def _ring_barrier_pick(facts, *, batches=(), prefer=None, local=False) -> tuple:
    """Prefer a globally unused index, else prove disjoint event lifetimes. DEPBAR indices are
    never shared (their count is not modeled)."""
    used, depbar = set(), set()
    for t, c in zip(facts.texts, facts.ctrl):
        used.update(i for i in (c[2], c[3]) if 0 <= i < 6)
        used.update(i for i in range(6) if c[4] & (1 << i))
        if emit_mod._root(t) == "DEPBAR":
            # every index the DEPBAR names, its {..} list included (the .LE index alone would
            # leave a listed index to the ring, which that DEPBAR then waits on)
            form = depbar_form(t)
            if form is None or not form.known:
                return None, "a DEPBAR the parser does not read (a bare DEPBAR drains every scoreboard)"
            depbar.update(depbar_named(form))
    if local:
        return _ring_pick_local(facts, batches, depbar, prefer)
    free = set(range(6)) - used - depbar
    if free:
        return (prefer if prefer in free else min(free)), None
    conflicts = _ring_barrier_conflicts(facts, batches)
    free = {i for i in range(6) if not conflicts & (1 << i)} - depbar
    handoffs, causes = {}, {}
    if not free:
        conflicts = _ring_barrier_conflicts(facts, batches, handoffs=handoffs, causes=causes)
        free = {i for i in range(6) if not conflicts & (1 << i)} - depbar
    if not free:
        return None, ("no scoreboard has proven disjoint kernel/ring lifetimes"
                      + _no_disjoint_index_why(facts, causes, depbar))
    sb = min(free, key=lambda i: (sum(bool(mask & (1 << i)) for mask in handoffs.values()),
                                  i != prefer, i))
    meta = {"policy": "disjoint_lifetimes"}
    rows = sorted(r for r, mask in handoffs.items() if mask & (1 << sb))
    if rows:
        meta["drain_rows"] = rows
    return sb, meta


def _ring_homes_of(sr: Optional[SmemRingPlan]) -> Dict[int, tuple]:
    """``{pid: ((R, tag, word), ...)}`` per stamp; stamps naming one word share one Home."""
    out: Dict[int, tuple] = {}
    if sr is None:
        return out
    for b in sr.batches:
        for smp in b.samples:
            if smp["role"] == "prod":
                continue
            out[smp["pid"]] = out.get(smp["pid"], ()) + (
                (b.regs[smp["word"]], b.tag, smp["word"]),)
    return out


def _ring_prod_of(sr: Optional[SmemRingPlan]) -> Dict[int, tuple]:
    """``{pid: (R, tag, word)}`` of each ring point's producer sample (D4.6)."""
    out: Dict[int, tuple] = {}
    if sr is None:
        return out
    for b in sr.batches:
        for smp in b.samples:
            if smp["role"] == "prod":
                out[smp["pid"]] = (b.regs[smp["word"]], b.tag, smp["word"])
    return out
