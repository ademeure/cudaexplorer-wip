"""The exit block's register kit: base kit, store banks, temporaries and the entry timer."""
from __future__ import annotations

import copy
import dataclasses
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ... import operation_budget as budget_clock
from ...regsite.sites import Site
from .. import direct as direct_mod
from .. import epilogue as epi_mod
from .. import regplan as regplan_mod
from .. import spell as spell_mod
from ..attribute import lat_class
from .. import regcount as regcount_mod
from .. import verify as verify_mod
from ..model import (
    row_ref, LIFETIME_RECORD_MODES, META_WORDS, STORAGE_R, STORAGE_STORE, KtimeError, KtimePlan,
    point_homes)
from .reglimits import _planned_ids, _growth_stop
from .cfgfacts import _callee_rows, _exit_regions, _fix_words, _guard_of, exit_sites
from .sizelaw import _resolve_warp_mode, buffer_shapes, running_shards


def _block_ur_order(free_ur, unread, untouched, n_keep, counted=False):
    """``(upair, rest)``: the exit block's UR pair and its other free URs in take order.

    The waiver's guard rule treats a UR a kept row reads anywhere as live wherever it is
    written, so block scratch there broke ptxas's guarded pairs (k_loop on sm_100a). The
    ``n_keep`` highest untouched URs stay last for the counted kit's own (the count, the ballot
    and the exit word) and the entry timer; the pair takes the lowest even base with both
    halves unread, else least needed, and for a ``counted`` kit, whose sites need three
    untouched URs, of those the one that takes the fewest untouched."""
    touch_free = [u for u in free_ur if u in untouched]
    keep_last = set(touch_free[max(0, len(touch_free) - n_keep):]) if n_keep > 0 else set()

    def tier(u):
        return 2 if u in keep_last else (0 if u in unread else 1)
    order = sorted(free_ur, key=tier)
    free = set(free_ur)
    upair = min((u for u in free_ur if u % 2 == 0 and (u + 1) in free),
                key=lambda u: (max(tier(u), tier(u + 1)),
                               len({u, u + 1} & untouched) if counted else 0, u),
                default=None)
    rest = [u for u in order if upair is None or u not in (upair, upair + 1)]
    return upair, rest


# D5 THE KERNEL'S LAST STORES; a test sets it False to leave their control words alone (the
# build memo keys on it).
FINAL_STORE_BARRIER = True


@dataclass
class FinalStores:
    """The user stores that get a read barrier (D5 THE KERNEL'S LAST STORES)."""
    rows: Dict[int, int] = field(default_factory=dict)  # row -> barrier index
    nosb_at: Dict[int, int] = field(default_factory=dict)  # EXIT -> bits
    held_r: frozenset = frozenset()
    # row -> the R indices it reads; a row gets its barrier only when a bank took one
    srcs: Dict[int, frozenset] = field(default_factory=dict)


def _final_store_barriers(lv, facts, exit_rows, rows=None) -> FinalStores:
    """D5 THE KERNEL'S LAST STORES: give the last user stores a read barrier. ``rows``:
    ``(lo, hi)``, the only rows whose stores may take one (D20: a block range's timed rows;
    the original's words never change).

    ptxas sets none on stores right before an EXIT, so their sources are a hold no wait
    releases and never become banks (permute's block had one quad and waited on every store).
    A store qualifies when nothing after it writes its sources or waits on the index it takes,
    so the control-only change alters no user row's timing. The index is the least-used one
    nothing reachable waits on; holds are then re-derived with the new words."""
    if not FINAL_STORE_BARRIER:
        return FinalStores()
    from ..plan import stall_modules
    from rsi_core import ctrl as ctrl_mod
    vb = stall_modules("verify_barriers")["verify_barriers"]
    s4_unsb = vb.arch_rule_sets(facts.arch)[3]
    base_r = lv._prog_mod.CLASS_BASE["R"]
    r_mask = ((1 << lv._prog_mod.CLASS_SIZE["R"]) - 1) << base_r
    held = 0
    for x in exit_rows:
        held |= lv.held_nosb_before[x] | lv.held_nosb_after[x]
    held &= r_mask
    if not held:
        return FinalStores()
    cfg = lv.cfg
    # Reachability over the call-aware graph: regflow models a CALL.REL callee as its own
    # root, so a store before a CALL would not reach the callee's rows.
    calls = facts.cfg_calls if facts.cfg_calls is not None else facts.cfg
    if list(getattr(calls, "blocks", [])) != list(cfg.blocks):
        return FinalStores()  # graphs that disagree prove nothing
    view = copy.copy(lv)
    view.adopt_call_edges(calls)
    uses = [0] * 6
    for c in facts.ctrl:
        for idx in (c[2], c[3]):
            if 0 <= idx < 6:
                uses[idx] += 1
        for k in range(6):
            if (c[4] >> k) & 1:
                uses[k] += 1

    def after(i: int) -> List[int]:
        b = cfg.block_of[i]
        reach = view._dom_reachable(b)
        rows = [] if b in reach else list(range(i + 1, cfg.blocks[b][1]))
        for rb in reach:
            rows += range(*cfg.blocks[rb])
        return rows

    chosen: Dict[int, int] = {}
    for i, root in enumerate(facts.roots):
        if rows is not None and not rows[0] <= i < rows[1]:
            continue
        c = facts.ctrl[i]
        srcs = lv.reads_at(i) & r_mask
        # Stores only: the one user row class this change may touch (D7).
        if (root not in verify_mod.FINAL_STORE_ROOTS or root not in s4_unsb
                or c[2] != 7 or c[3] != 7 or not srcs & held):
            continue
        later = after(i)
        if any(lv.writes_at(j) & srcs for j in later):
            continue
        # The scheduler drains every live barrier at a CALL/RET it cannot see through, so a
        # barrier here would put a new wait on that user row.
        if any(facts.roots[j] in _CALL_RET_ROOTS for j in later):
            continue
        waited = 0
        for j in later:
            waited |= facts.ctrl[j][4]
        free = [k for k in range(6) if not (waited >> k) & 1]
        if free:
            chosen[i] = min(free, key=lambda k: (uses[k], -k))
    if not chosen:
        return FinalStores()
    his = list(facts.his)
    for i, k in chosen.items():
        his[i] = ctrl_mod.put(his[i], "rbar", k, hi=True)
    view = copy.copy(lv)
    n = len(his)
    view.held_before, view.held_after = [0] * n, [0] * n
    view.held_nosb_before, view.held_nosb_after = [0] * n, [0] * n
    view._source_hold(his)
    nosb_at = {x: view.held_nosb_before[x] | view.held_nosb_after[x] for x in exit_rows}
    left = 0
    for bits in nosb_at.values():
        left |= bits
    freed = held & ~left
    size = lv._prog_mod.CLASS_SIZE["R"]

    def r_units(bits: int) -> frozenset:
        return frozenset(u for u in range(size) if (bits >> (base_r + u)) & 1)
    return FinalStores(rows=chosen, nosb_at=nosb_at, held_r=r_units(freed),
                       srcs={i: r_units(lv.reads_at(i) & r_mask) for i in chosen})


# Calls and returns the scheduler drains barriers at: a final store before one gets no barrier.
_CALL_RET_ROOTS = frozenset({"CALL", "CALLA", "CALLU", "RET", "RETU", "LONGJMP"})


def _set_ladder_exits(analysis, facts, exit_rows, host: int, *, counted: bool) -> None:
    """D5 THE ZERO LADDER: move zeros the block needs only for warps that left early off the
    hot path, into a ladder behind the block's EXIT.

    Ladder EXITs are every warp-uniform EXIT but the host; none when the block is terminal or
    counted. A ladder row writes at the EXIT, so its unit must not be one an unscoreboarded
    write may still land in or an unbarriered store still reads. None either when a callee
    row follows the host (a float divide's slow path after the last EXIT): the ladder sits
    behind the host's EXIT, KernelBox's return-address proof reads a branch to it as landing
    on that callee row, where a return address is live, and refuses the early EXITs' sites
    (_exit_block_anchor keeps the block itself off callee rows the same way)."""
    if counted or _guard_of(facts.texts[host]) is not None:
        return
    if host + 1 in _callee_rows(facts):
        return
    exits = frozenset(x for x in exit_rows if x != host)
    if not exits:
        return
    inflight = _inflight_reads(analysis, facts, reads=False)
    analysis.ladder_exits = exits
    analysis.ladder_busy = {
        x: inflight | analysis.held_nosb_before[x] | analysis.held_nosb_after[x]
        for x in exits}


def _r_units(lv, bits: int) -> frozenset:
    base = lv._prog_mod.CLASS_BASE["R"]
    return frozenset(u for u in range(lv._prog_mod.CLASS_SIZE["R"]) if (bits >> (base + u)) & 1)


def _inflight_reads(lv, facts, reads: bool = True) -> int:
    """Units a variable-latency row reads or writes with no scoreboard (barrier 7).

    ptxas omits the barrier only when nothing later conflicts; our epilogue is that later
    thing, and the scheduler cannot cover it without re-pinning a user row. ``reads=False``
    keeps only the write side (the block's R come from the per-EXIT source holds)."""
    bits = 0
    for i, root in enumerate(facts.roots):
        if lat_class(root) in ("alu", "other"):
            continue
        c = facts.ctrl[i]
        if reads and c[3] == 7:
            bits |= lv.reads_at(i)
        if c[2] == 7:
            bits |= lv.writes_at(i)
    return bits


def _barriered_reads(lv, facts) -> int:
    """Units a variable-latency row reads under a read barrier (anything but barrier 7). A later
    writer of such a unit waits on that barrier, so THE P SAVE never takes such a P: its
    completion test writes the P between the ballot and the branch, where no row may wait."""
    bits = 0
    for i, root in enumerate(facts.roots):
        if lat_class(root) not in ("alu", "other") and facts.ctrl[i][3] != 7:
            bits |= lv.reads_at(i)
    return bits


def _home_rows(lv, regs) -> Dict[int, int]:
    """``{R: rows}``: how many rows a value captured in R could keep it to every EXIT, its
    worth as a stamp home. The exit kit takes the least worth first."""
    base = lv._prog_mod.CLASS_BASE["R"]
    out = {u: 0 for u in regs}
    for r in range(lv.n):
        busy = lv.busy_to_exit(r)
        for u in out:
            if not (busy >> (base + u)) & 1:
                out[u] += 1
    return out


# THE TIMER KEPT FROM THE HOMES (D5): registers the exit kit keeps from the homes for the
# block's temporaries, the exit clock plus an even pair. On permute/B300 the pair gave 16
# stores and 3962-3976 cy per warp against 17 stores and 4042 cy for two singles.
# A full plan with more homeless points than this is register-bound: it keeps none.
KEEP_LEFTOVER_MAX = 4


# With no candidate outside a whole quad, give up one quad while this many are whole.
KEEP_QUAD_MIN_WHOLE = 4


def _kept_temporaries(pool: list, home_rows: dict, n_exits: int, ranked: bool) -> list:
    """The kit's kept registers, least worth as a home first, in role order: exit clock, then
    the exit pair (several EXITs) or stamp pair (one), then the timer. Counted mode (D11)
    keeps two more for the block's rank and ring scratch."""
    extra = 2 if ranked else 0
    pair = min((u for u in pool if u % 2 == 0 and u + 1 in pool),
               key=lambda u: (home_rows.get(u, 0) + home_rows.get(u + 1, 0), -u), default=None)
    got = [] if pair is None else [pair, pair + 1]
    singles = [u for u in pool if u not in got]
    if pair is None:
        return singles[:2 + extra]
    if n_exits > 1:
        return singles[:1] + got + singles[1:2 + extra]
    return singles[:1] + got + singles[1:1 + extra]


# Planning refusals that holding a unit for the entry timer may cause; such a detailed
# capture is planned again without it (D5 THE ENTRY TIMER).
_ENTRY_TIMER_RETRY_CODES = frozenset({"ktime_no_budget", "ktime_loop_immediate_budget",
                                      "ktime_ring_budget", "ktime_selection"})
# The base kit's own refusal: the timer's unit is chosen after it, so dropping it cannot help.
_BASE_KIT_REFUSAL = "the exit block needs"
# Planning seconds a cost check must leave: it is an extra trial, never why a capture times out.
_ENTRY_TIMER_CHECK_MIN_S = 30.0


def _entry_timer_scratch(lv, shard, n_rows: int, exit_units=(), texts=(),
                         entry_row: int = 0) -> Optional[str]:
    """The highest R a UR entry timer can be read through, dead at the entry stamp's rows and
    used by no stamp, courier, kit or ring in this shard; None with none. ``entry_row``: where
    the timed warp starts (emit.Emitter.entry_row: row 0, or a block range's entry NOP, D20).

    It sits under the lowest USETMAXREG count of the kernel: the scheduler's verifier
    holds a row whose allocation it cannot follow to the smallest any warp holds (a measured
    kernel's R125 at row 2 against 24 registers). It is never an R a kernel
    row reads the timer into (``texts``): the entry timer's gate wants its ``CS2R.32`` text
    once."""
    reserved, r_homes = _shard_kit_inputs(shard)
    taken = set(reserved) | {f"R{u}" for u in r_homes} | set(exit_units)
    for q in shard.planned:
        for h in point_homes(q, shared=True):
            taken.update(h.regs)
    dp = getattr(shard.allocation, "direct", None)
    if dp is not None and dp.record == "r" and dp.unit is not None:
        taken |= {f"R{dp.unit}", f"R{dp.unit + 1}"}
    if dp is not None:
        # Every register a direct site of the entry block borrows: a copy of the record
        # address made there is reused by later sites, and the timer lands behind the stamp.
        blk0 = lv.cfg.block_of[entry_row]
        for q in shard.planned:
            h = q.home if q.home is not None else q.home_pre
            if h is None or h.storage != STORAGE_STORE or not h.store:
                continue
            for site, (_role, row, _pos) in zip(h.store["regs"]["sites"], h.store["sites"]):
                if lv.cfg.block_of[row] != blk0:
                    continue
                for key in ("stamp", "tid", "cta"):
                    if site.get(key) is not None:
                        taken.add(f"R{site[key]}")
                if site.get("pair") is not None:
                    taken |= {f"R{site['pair']}", f"R{site['pair'] + 1}"}
                taken |= {f"R{r}" for r in site.get("extra") or ()}
                if site.get("prod") is not None:
                    taken.add(f"R{site['prod']['reg']}")  # a held producer stamp (D4.6)
    for t in texts:
        c = t.split(";")[0].strip()
        if c.startswith("CS2R.32 R") and c.endswith(", SR_GLOBALTIMERLO"):
            taken.add(c.split()[1].rstrip(","))
    busy = lv.busy_rows(range(entry_row, min(entry_row + 2, n_rows)))
    cands = [u for u in lv.free_units("R", busy) if f"R{u}" not in taken]
    mx = getattr(lv, "maxnreg", None)
    if mx is not None and mx.active:
        top = mx.r_top(min(s.count for s in mx.sites))
        cands = [u for u in cands if u <= top]
    return f"R{max(cands)}" if cands else None


def _entry_timer_hole(planned, clock_words: int) -> Optional[int]:
    """A record word for the entry timer that costs nothing: a hole whose 4-word group holds
    gathered UR homes and no in-place R home, so the block stores it with them."""
    kind = {}
    for q in planned:
        for h in point_homes(q, shared=True):
            if h.storage == STORAGE_STORE:
                for slot in h.slots:
                    kind[int(slot)] = "S"
                continue
            for reg, slot in zip(h.regs_final(), h.slots):
                kind[int(slot)] = ("R" if reg[:1] == "R" and reg[1:].isdigit() else "U")
    best = None
    for w in range(int(clock_words)):
        if w in kind:
            continue
        g0 = (META_WORDS + w) // 4 * 4 - META_WORDS
        ks = [kind.get(v) for v in range(g0, g0 + 4) if v != w]
        if "R" in ks or "U" not in ks:
            continue
        n = ks.count("U")
        if best is None or n > best[0]:
            best = (n, w)
    return best[1] if best else None


def _entry_timer_retry(exc) -> bool:
    return (exc.code in _ENTRY_TIMER_RETRY_CODES and not str(exc).startswith(_BASE_KIT_REFUSAL))


def _entry_timer_cost(budget) -> tuple:
    """``(entry planned, loop boxes, points planned, rings kept, -measured shards)``; best sorts
    last. Loop boxes come before points (D8 THE LOOP CLOCK OUTRANKS THE POINTS)."""
    measured = [sh for sh in budget["final_shards"] if not sh.duration]
    entry = any(q.point.kind == "entry" for sh in measured for q in sh.planned)
    boxes = len({lp.header for sh in measured for lp in (getattr(sh, "loops", ()) or ())})
    rings = len({q.point.pid for sh in measured for q in sh.planned if q.ring is not None})
    return entry, boxes, len(_planned_ids(measured)), rings, -len(measured)


def _entry_timer_pressed(budget) -> bool:
    """Whether the held unit may have cost something; a single shard planning every point,
    with a clock for every loop that wanted one, owes the timer nothing."""
    entry, _boxes, _n, _rings, neg_shards = _entry_timer_cost(budget)
    return bool(budget.get("left_out") or budget.get("unhomable") or budget.get("clock_lost")
                or budget.get("ring_lost") or not entry or neg_shards < -1)


def _entry_timer_cost_check(budget, search, trial, et_off, warnings, n_warn, capture_mode):
    """D5 THE ENTRY TIMER's guard: the timer must never cost a point, the entry stamp or a
    launch.

    When the winner holds a timer unit and is pressed, one trial replans it without the timer;
    if that is better, the whole search reruns without it and the capture says why. Skipped
    when less than ``_ENTRY_TIMER_CHECK_MIN_S`` of the planning budget is left."""
    kit = budget.get("kit")
    if (capture_mode in LIFETIME_RECORD_MODES or kit is None or kit.gt_entry is None
            or not (budget.get("search") or {}).get("complete", True)
            or not _entry_timer_pressed(budget)):
        return budget
    try:
        left = budget_clock.left()
    except budget_clock.BudgetExpired:
        return budget
    if left is not None and left < _ENTRY_TIMER_CHECK_MIN_S:
        budget.setdefault("search", {})["budget_shaped"] = True
        return budget
    cost = _entry_timer_cost(budget)
    kept_warnings = warnings[n_warn:]
    et_off["why"] = (f"the unit it needs ({kit.gt_entry}, no row touches it) would cost the plan "
                     f"a point or a launch, so the capture is planned without it")
    try:
        other = trial(budget)
    except (KtimeError, budget_clock.ToolFailure):
        other = None
    better = None
    if other is not None:
        entry2, boxes2, n2, rings2, neg2 = _entry_timer_cost(other)
        entry, boxes, n, rings, neg = cost
        if (entry2, boxes2, n2, rings2, neg2) > cost:
            better = (f"the unit it needs ({kit.gt_entry}, no row touches it) would leave "
                      + ("the entry stamp unplanned" if entry2 and not entry
                         else f"{boxes2 - boxes} loop box(es) undrawn" if boxes2 > boxes
                         else f"{n2 - n} point(s) unmeasured" if n2 > n
                         else f"{rings2 - rings} loop ring(s) unkept" if rings2 > rings
                         else f"{neg2 - neg} more launch(es)")
                      + ", so the capture is planned without it")
    if better is not None:
        et_off["why"] = better
        del warnings[n_warn:]
        try:
            again = search()
        except (KtimeError, budget_clock.ToolFailure):
            again = None
        if again is not None and _entry_timer_cost(again) > cost:
            warnings.append("no entry timer (D5 THE ENTRY TIMER): " + better)
            return again
    del warnings[n_warn:]
    warnings.extend(kept_warnings)
    et_off["why"] = None
    return budget


def entry_timer_choice(capture_mode: str, timebase: str) -> tuple:
    """``(want, why_not)``: whether the build asks for an entry global timer (D5).

    Lifetime (and counters, which rides its record) always does. Detailed does with ``timebase:
    on`` unless ``KTIME_ENTRY_TIMER=off``; any other knob value refuses."""
    if capture_mode in LIFETIME_RECORD_MODES:
        return True, None
    knob = os.environ.get("KTIME_ENTRY_TIMER") or "on"
    if knob not in ("on", "off"):
        raise KtimeError("ktime_selection", f"{epi_mod.ENTRY_TIMER_ENV}={knob!r}: use on or off",
                         {"option": epi_mod.ENTRY_TIMER_ENV, "value": knob})
    if timebase != "on":
        return False, ("timebase: off reads no global timer, so the body "
                       "has no (clock, timer) span")
    if knob == "off":
        return False, (f"{epi_mod.ENTRY_TIMER_ENV}=off (the A/B control builds without it)")
    return True, None


def _start_takes_held(start_r, held) -> bool:
    """May the block's address pair and scratch take registers the kernel's last
    stores still read? Only when the R left has no even pair and a third register. The stores
    then carry a read barrier the block's first writes wait on: a few cycles at the block's
    start, where a grown declaration costs occupancy and a setmaxnreg ceiling at an EXIT may
    forbid one (64 accumulators stored right before ws_kernel's consumers' EXIT hold every R
    under the producer's 40; the last stores of the fast-math softmax on sm_100a hold both even
    pairs dead at its EXITs at its own 40)."""
    short = len(start_r) < 3 or not any(u % 2 == 0 and u + 1 in start_r for u in start_r)
    return bool(short and held)


def least_set_scoreboard(facts) -> int:
    """The scoreboard the user program arms least, ties to the higher index: a user row waiting
    on it also waits for our stores' reads, so the least-used one perturbs least."""
    sets = [0] * 6
    for c in facts.ctrl:
        for idx in (c[2], c[3]):
            if 0 <= idx < 6:
                sets[idx] += 1
    return min(range(6), key=lambda i: (sets[i], -i))


def _epilogue_kit(lv, facts, exit_rows, host: int, warnings: list, counted: bool = False,
                  copies=None,
                  final: Optional[FinalStores] = None, timer: bool = True, ranked: bool = False,
                  entry_timer: bool = False, entry_timer_required: bool = True,
                  entry_timer_prefer_r: bool = False, block_threads: int = 0,
                  entry_clock: bool = False):
    """``(kit, (free_r, free_ur, free_p))``: the exit block's base kit, bound for the whole
    function, plus the units free for the block.

    Site rows run on every path through an EXIT, so their UR/UP must be dead across the EXIT's
    block, loop spans and everything reachable. The block runs only when the whole warp
    leaves, so every R that is not a stamp home is dead there and R liveness is not consulted.
    Only in-flight hardware state keeps an R out: an unbarriered source hold (S4 war-nosb) or
    an unscoreboarded write. A read-barrier hold is the scheduler's to cover, so a guarded
    early EXIT costs the block nothing (k_wide: three 256-bit banks at 48 declared).
    ``counted`` adds a UP and ``ur_rem``; a counting site runs while other lanes of the warp
    may be at any row, so its UP, ballot and exit word are units no row touches, the
    UP else a vector P dead at the sites, else a live vector P each site saves in one R dead at
    the sites (THE P SAVE). ``entry_timer`` adds ``gt_entry``, refusing only
    when ``entry_timer_required``; ``entry_timer_prefer_r`` takes an untouched R first where
    R2UR is scoreboarded (sm_75/80/89)."""
    regions = _exit_regions(facts, exit_rows)
    inflight = _inflight_reads(lv, facts)
    busy = inflight
    for x in exit_rows:
        busy |= lv.busy_rows(regions[x])
        busy |= lv.busy_to_exit(x)
    # No loop-span term: the block is reached by branches only, and the scheduler sees that CFG.
    busy_block = _inflight_reads(lv, facts, reads=False)
    # a warp that gave registers back runs the block too, so no block register sits
    # above the lowest setmaxnreg ceiling of an EXIT.
    busy_block |= getattr(lv, "exit_cap_bits", 0)
    for x in exit_rows:
        # Only holds no wait can release; the last stores' read barriers are the scheduler's.
        if final is not None and final.rows:
            busy_block |= final.nosb_at[x]
        else:
            busy_block |= lv.held_nosb_before[x] | lv.held_nosb_after[x]
    guarded = [x for x in exit_rows if _guard_of(facts.texts[x])]
    for x in guarded:
        if facts.loop_depth[x] > 0:
            warnings.append(f"guarded EXIT at {row_ref(x)} ({facts.texts[x]!r}) is inside a loop: "
                            f"its three exit-site rows (vote, exit word, branch) cost issue slots "
                            f"on every pass that does not exit")
    # The address pair and scratch are chosen before the homes, or a stamp takes the last even
    # pair. Both prefer an R no unscoreboarded memory op reads, and the kernel's own registers
    # over fresh ones: a fresh register only helps a stamp home (D7 growth).
    free_r = lv.free_units("R", busy_block, skip_r1=False)
    free_ur = lv.free_units("UR", busy)
    free_p = lv.free_units("P", busy_block)
    base_r = lv._prog_mod.CLASS_BASE["R"]
    risky = _inflight_reads(lv, facts)
    fresh = lv.budget_units.r_fresh
    # Written at the block's start: never a register a kernel store still reads there.
    held_user = final.held_r if final is not None else frozenset()
    start_r = [u for u in free_r if u not in held_user]
    if _start_takes_held(start_r, held_user & set(free_r)):
        start_r = list(free_r)
    safe = [u for u in start_r if not (risky >> (base_r + u)) & 1 and u not in held_user]
    own_safe = [u for u in safe if u not in fresh]
    fresh_safe = [u for u in safe if u in fresh]

    # Prefer a register outside a whole quad (the bank rotation needs quads), then the one a
    # stamp can least use as a home: on permute the pair and scratch once took the only
    # registers free at the late stamps' rows.
    whole = {q for q in range(0, max(free_r, default=0) + 1, 4)
             if all(q + k in free_r for k in range(4))}
    home_rows = _home_rows(lv, start_r)

    def pair(cands):
        # Both registers leave the homes, so rank by their sum, not the smaller one.
        return max((u for u in cands if u % 2 == 0 and u + 1 in cands),
                   key=lambda u: (u - u % 4 not in whole, -(home_rows[u] + home_rows[u + 1]), u),
                   default=None)
    r_addr = next((p for p in (pair(own_safe), pair(fresh_safe),
                               pair(start_r)) if p is not None), None)
    rest = [u for u in start_r if r_addr is None or u not in (r_addr, r_addr + 1)]
    if r_addr is not None:
        whole.discard(r_addr - r_addr % 4)
    r_tmp = next((u for cands in (own_safe, fresh_safe, rest)
                  for u in sorted(cands,
                                  key=lambda u: (u - u % 4 not in whole, -home_rows.get(u, 0), u),
                                  reverse=True) if u in rest and u != 1), None)
    if r_tmp is None and 1 in rest:
        r_tmp = 1
    # THE TIMER KEPT FROM THE HOMES: without kept registers the timer rides the block's
    # scratch and ``MOV Rs, URt`` behind ``STG ..., Rs`` waits twice per block (permute/B300:
    # 412 -> ~800 cy under the exit storm). Keeping the exit pair too cut the block to ~510 cy
    # but cost the body ~220 cy a warp in couriers. Only ``safe`` registers; counted mode keeps
    # two more for the rank and ring scratch.
    keep: List[int] = []
    if timer and r_addr is not None and r_tmp is not None:
        pool = sorted((u for u in safe if u not in (r_addr, r_addr + 1, r_tmp, 1)
                       and u - u % 4 not in whole), key=lambda u: (home_rows.get(u, 0), -u))
        if not pool and len(whole) >= KEEP_QUAD_MIN_WHOLE:
            # None outside a whole quad (k_ldg at 24 and 32): give up the quad a stamp can
            # least use.
            kit_regs = (r_addr, r_addr + 1, r_tmp, 1)
            q = min((q for q in whole
                     if all(q + k in safe and q + k not in kit_regs for k in range(4))),
                    key=lambda q: (sum(home_rows.get(q + k, 0) for k in range(4)), -q),
                    default=None)
            if q is not None:
                pool = sorted(range(q, q + 4), key=lambda u: (home_rows.get(u, 0), -u))
        keep = _kept_temporaries(pool, home_rows, len(exit_rows), ranked)
    # URs no kernel row reads first (see _block_ur_order).
    whole_busy = lv.busy_rows(range(len(facts.texts)))
    untouched_ur = set(lv.free_units("UR", whole_busy | busy))
    upair, rest = _block_ur_order(free_ur, set(lv.free_units("UR", lv.read_bits())),
                                  untouched_ur, counted=bool(counted),
                                  n_keep=3 * int(bool(counted))
                                  + int(bool(entry_timer))
                                  + int(bool(entry_timer and entry_timer_required)))
    up, at_sites = None, None
    pcls = "UP" if spell_mod.has_uniform_branch(facts.arch) else "P"
    if guarded or counted:
        # The UP lives inside one site. A counting site runs while other lanes of the warp may
        # be at any row: in the BSSY region of a site moved in front of a BSYNC, or in
        # an arm a branch with no BSSY sent them to. A UP is per warp, so it is one no
        # row touches. The whole warp is at a uniform EXIT's site, so there it need only be dead
        # at the sites: one dead everywhere an EXIT reaches first, since a printf after an early
        # EXIT takes every predicate for the rest of the function (D13). Without uniform
        # branches (sm_75/80) it is a P.
        free_up = lv.free_units(pcls, (whole_busy if counted else 0) | busy)
        if not free_up and not counted:
            busy_up = inflight
            for x in exit_rows:
                busy_up |= lv.busy_rows(regions[x])
            free_up = lv.free_units(pcls, busy_up)
        if free_up:
            up = free_up[0]
        else:
            # Last, a vector P dead where the site rows go, in sm_75/80's site form: CuTe DSL and
            # TransformerEngine kernels keep every UP live somewhere in the span around their
            # EXITs. A P is per lane, so the lanes of a split warp parked elsewhere keep theirs.
            busy_up = inflight
            for x in exit_rows:
                busy_up |= lv.busy_rows((x, *(copies or {}).get(x, ())))
            at_sites = lv.free_units("P", busy_up)
            up = at_sites[0] if at_sites else None
    # only a counting site ballots, so only a counted kit joins guards (a uniform site never does)
    p_join = _join_ps(lv, facts, exit_rows, copies, inflight) if counted else ()
    ur_rem = None
    if counted:
        ur_rem = next((u for u in reversed(rest) if u in untouched_ur), None)
        rest = [u for u in rest if u != ur_rem]
    ur_clk_entry = None
    if entry_clock:
        # D18 THE DUAL COPY: the entry clock is kept to the exit block in an untouched UR.
        ur_clk_entry = next((u for u in reversed(rest) if u in untouched_ur), None)
        if ur_clk_entry is None:
            raise KtimeError("ktime_no_budget",
                             "the dual copy keeps every warp's entry clock to the exit block in a "
                             "UR no row touches, and this kernel leaves none beside the exit "
                             "block's. Fix: dual_copy: \"off\" (the single copy), or "
                             "capture_mode 'detailed'")
        rest = [u for u in rest if u != ur_clk_entry]
    site = None
    if counted and ur_rem is not None:
        # every counting site writes its ballot (``ur_t``) and the exit word
        # (``ur_exit``) under lanes that may be at any row: two URs no row touches, taken like
        # the count's from the untouched ones the pair left.
        site = [u for u in reversed(rest) if u in untouched_ur][:2]
        if len(site) < 2:
            ways = ["make every EXIT one whole warps take, so that ktime counts no lanes"]
            beside = "the count's"
            if ur_clk_entry is not None:
                ways.insert(0, 'dual_copy: "off" (the single copy), whose entry clock takes '
                               'one of them')
                beside += " and the entry clock's"
            raise KtimeError(
                "ktime_no_budget",
                f"an EXIT is not warp-uniform, so ktime counts the lanes leaving at every EXIT, "
                f"and each counting site writes its ballot and the exit word into two URs while "
                f"other lanes of the warp may be at any row. URs are per warp, so both must be "
                f"URs no row of the kernel touches, and beside {beside} this kernel leaves "
                f"{len(site)} ({', '.join(f'UR{u}' for u in site) or 'none'}). "
                + _fix_words(*ways))
        rest = [u for u in rest if u not in site]
    # A counting site supplies the courier and exit word. No lane is left to count in the
    # block, so URrem can hold the exit clock (six free URs) or the constant (five).
    n_setup = 3 if site is None else 1
    if site is not None and len(rest) <= n_setup:
        rest.append(ur_rem)
    base_ready = (upair is not None and r_addr is not None and r_tmp is not None
                  and (not counted or site is not None))
    save_ups = (base_ready and bool(guarded) and not counted and up is None
                and len(rest) >= n_setup and _up_save_fits(lv, facts, guarded, copies, inflight, pcls))
    # The block already stamps directly into an R when one is spare. With no UR for the
    # clock we must reserve that R before planning homes, timers, saves and gather banks.
    r_exit_clock = None
    short_clock = base_ready and len(rest) == n_setup
    if short_clock or (save_ups and len(rest) == n_setup + 1):
        r_exit_clock = min((u for u in safe if u not in (1, r_tmp, r_addr, r_addr + 1)),
                           key=lambda u: (home_rows[u], u - u % 4 in whole, -u), default=None)
        if r_exit_clock is not None:
            keep = []  # leave every other R available for the entry timer and predicate save
    n_block = n_setup + int(r_exit_clock is None)
    gt_entry = gt_entry_why = None
    if entry_timer and base_ready and len(rest) >= n_block:
        # Read at entry and kept to the exit block: a UR no row touches, else such an R. With
        # none, lifetime refuses; detailed goes without and says so.
        # The UP save must use a UR. The timer can use an R instead.
        timer_urs = rest[n_block:] if len(rest) > n_block + int(save_ups) else ()
        u = next((u for u in reversed(timer_urs) if u in untouched_ur), None)
        taken = {r_addr, r_addr + 1, r_tmp, r_exit_clock, 1, *keep}
        untouched = [v for v in lv.free_units("R", whole_busy | busy_block)
                     if v not in taken and v in free_r]
        quads = {q for q in range(0, max(free_r, default=0) + 1, 4)
                 if all(q + k in free_r for k in range(4))}
        v = max(untouched, key=lambda v: (v - v % 4 not in quads, v), default=None)
        if entry_timer_prefer_r and v is not None:
            u = None
        if u is not None:
            gt_entry = f"UR{u}"
            rest = [w for w in rest if w != u]
        else:
            # A grown declaration adds untouched R, unless the block cannot launch it or the
            # TRY_ALLOC cap forbids it.
            stop = (_growth_stop(lv.budget_units.r_declared, facts.regcount, lv, block_threads,
                                 getattr(lv, "arch", None) or facts.arch) if v is None else None)
            if v is None and entry_timer_required:
                fix = ("Fix: register_mode='lower-occupancy' (a grown declaration adds R "
                       "registers no row touches), or capture 'detailed'" if stop is None
                       else f"A larger declaration cannot help: {stop[0]}. Fix: "
                       + (f"{stop[1]}, or " if stop[1] else "") + "capture 'detailed'")
                raise KtimeError("ktime_no_budget",
                                 f"lifetime capture reads the warp's entry global timer into a "
                                 f"register no row of the kernel touches and keeps it to the "
                                 f"exit; this kernel leaves no such UR beside the exit block's "
                                 f"({len(rest)} UR free across the exits: {rest[:8]}) and no such "
                                 f"R. {fix}")
            if v is None:
                gt_entry_why = (f"no register is free from the entry to the exit for the entry "
                                f"global timer: no UR beside the exit block's that no row touches "
                                f"({len(rest)} UR free across the exits) and no such R. "
                                + ("register_mode='lower-occupancy' adds R registers no row "
                                   "touches" if stop is None
                                   else f"A larger declaration cannot help: {stop[0]}"))
                warnings.append("no entry timer (D5 THE ENTRY TIMER): " + gt_entry_why
                                + "; summary.clock_ghz.body is not measured over the body (the "
                                  "nominal where the arch has one)")
            else:
                gt_entry = f"R{v}"
                free_r = [w for w in free_r if w != v]
    # THE UP SAVE: guarded EXITs of a warp-uniform function that find no UP free around
    # them and no P dead at them save the whole UP bank in one more UR around each site's vote
    # (epilogue.exit_site_rows). Taken only where the kit is short of that predicate alone.
    up_saved = save_short = False
    ur_save = None
    if save_ups and len(rest) >= n_block:
        if len(rest) > n_block:
            # The next UR in the block's take order, after the block's own and the entry
            # timer's: dead across every EXIT's block and what it reaches, as every kit UR is,
            # and in the kit's units, so no home, courier or ring takes it.
            ur_save = rest[n_block]
            rest = [u for u in rest if u != ur_save]
            # Any UP no unbarriered row may still read would do, since the whole bank is saved:
            # the highest, which ptxas, allocating from UP0 up, writes least often.
            up, up_saved = max(lv.free_units("UP", inflight)), True
            for x in guarded:
                warnings.append(
                    f"guarded EXIT at {row_ref(x)} ({facts.texts[x]!r}): no UP is free around it "
                    f"and no P is dead at it, so its site saves the uniform predicates in "
                    f"UR{ur_save} before the vote into UP{up} and restores them where the warp "
                    f"stays: three more rows on every pass that does not exit (a NOP pinned at "
                    f"{epi_mod.EXIT_UP_SETTLE_STALL} cycles, the save, and the restore pinned at "
                    f"{epi_mod.EXIT_UP_RESTORE_STALL}) and two on the pass that does; the "
                    f"scheduler does not model the save's form yet, so it times the "
                    f"save as writing every predicate, which holds the vote behind it, and the "
                    f"save waits for any predicate write still in flight on a scoreboard "
                    f"(D5 THE UP SAVE)")
        else:
            save_short = True
    # THE P SAVE: counting sites that find no UP no row touches and no P dead at every
    # site save one live vector P in an R around each site's completion test
    # (epilogue._counting_site_rows). Taken only where the counted kit is short of that
    # predicate alone.
    p_saved = p_save_short = False
    r_save = None
    if counted and up is None and base_ready and len(rest) >= n_block:
        p_save = _p_save_p(lv, facts, exit_rows, copies, inflight, pcls, p_join)
        if p_save is not None:
            taken = {r_tmp, r_addr, r_addr + 1, r_exit_clock, *keep}
            if gt_entry is not None and gt_entry.startswith("R"):
                taken.add(int(gt_entry[1:]))
            r_save = _p_save_r(lv, exit_rows, copies, inflight, taken, fresh)
            if r_save is None:
                p_save_short = True
            else:
                up, p_saved = p_save, True
                free_r = [w for w in free_r if w != r_save]
                for x in exit_rows:
                    warnings.append(
                        f"EXIT at {row_ref(x)} ({facts.texts[x]!r}): no UP is free that no row "
                        f"of the function touches and no P is dead at every counting site, so "
                        f"each counting site of this EXIT saves P{up} in R{r_save} before its "
                        f"ballot and restores it where the lanes stay: two more rows wherever the "
                        f"warp does not branch to the exit block (the save and the restore, "
                        f"fixed-latency rows the scheduler times, the save behind any write of "
                        f"P{up} still in flight) and one where it does, and R{r_save} holds no "
                        f"stamp (D5 THE P SAVE)")
    if not base_ready or len(rest) < n_block or ((guarded or counted) and up is None):
        way_out = ""
        r_short = r_tmp is None or r_addr is None or (short_clock and r_exit_clock is None)
        cap_note = (lv.maxnreg.note() if getattr(lv, "exit_cap_bits", 0) else None)
        if r_short and cap_note:
            # no declaration lifts the setmaxnreg ceiling, so lower-occupancy won't help.
            way_out += (f"; no block register is planned above {cap_note}, "
                        f"and a larger declaration does not lift it")
        elif r_short and not fresh:
            # The declaration stayed at its ceiling: name the request that lifts it.
            declared = lv.budget_units.r_declared
            nxt = regcount_mod.next_declaration(declared)
            stop = _growth_stop(declared, facts.regcount, lv, block_threads,
                                getattr(lv, "arch", None) or facts.arch)
            way_out = (f"; the declaration is {declared} (kernel's own "
                       f"{facts.regcount}) and holds no fresh register")
            if stop is not None:
                way_out += (f", and a larger declaration cannot help: "
                            f"{stop[0]}" + (f": {stop[1]}" if stop[1] else ""))
            else:
                way_out += (f": register_mode='lower-occupancy' with max_registers={nxt} frees "
                            f"R{declared - 2}..R{nxt - 3} at every row")
        if short_clock and r_exit_clock is None:
            raise KtimeError(
                "ktime_no_budget",
                "the exit block needs a separate R for its exit stamp with only five free URs. "
                f"No safe R remains beside the address pair and scratch (free R: {free_r[:8]})"
                f"{way_out}")
        up_need = f" + 1 {pcls} (guarded EXIT)" if guarded and not counted else ""
        lead = ""
        if save_short:
            up_need = (f" + 1 {pcls} (guarded EXIT: none is free around it and no P is dead at "
                       f"it, so its site saves every UP in one more UR, dead like the block's, "
                       f"and restores them where the warp stays, and that UR is not left)")
        p_alt = "(or a P dead at the sites)"
        if p_save_short:
            p_alt = ("(or a P dead at the sites; with neither, each counting site saves a live P "
                     "in one more R, dead at every site, and restores it where the lanes stay, "
                     "and no such R is left)")
            if gt_entry is not None and gt_entry.startswith("R"):
                # A refusal worded unlike the base kit's (_BASE_KIT_REFUSAL)
                # is planned again without the timer (D5 THE ENTRY TIMER).
                lead = (f"the entry timer holds {gt_entry}, the last R that could save a live P "
                        f"around a counting site's completion test: ")
        if counted:
            up_need = (f" + 1 {pcls} {p_alt}. The count, ballot and exit word each need a UR "
                       "no row touches because other lanes may still be running")
        raise KtimeError(
            "ktime_no_budget",
            f"{lead}the exit block needs 1 R + an even R pair (the slot address) "
            f"+ an even UR pair + 3 URs + 1 R or UR for the exit clock{up_need}. The R side is "
            f"dead at the block unless a memory op still reads it with no "
            f"barrier at an EXIT or an unscoreboarded write may still land "
            f"(free R for the block: {free_r[:8]}); the UR side must be dead "
            f"across every EXIT's block and what it reaches (free UR: "
            f"{free_ur[:8]}"
            f"{'; free ' + pcls + ': ' + str(free_up) if guarded or counted else ''}"
            f"{'' if at_sites is None else f', P dead at the EXITs: {at_sites}'})"
            f"{way_out}")
    sb = least_set_scoreboard(facts)
    if site is not None:
        (ur_t, ur_exit), ur_one = site, rest[0]
    else:
        ur_t, ur_one, ur_exit = rest[:3]
    ur_clk = None if r_exit_clock is not None else rest[n_setup]
    kit = epi_mod.EpilogueKit(r_tmp=r_tmp, ur_base=upair, ur_t=ur_t, ur_one=ur_one, up=up,
                              vote_p=(bool(at_sites) or p_saved) and pcls == "UP",
                              up_saved=up_saved, ur_save=ur_save,
                              p_saved=p_saved, r_save=r_save,
                              sb=sb, ur_exit=ur_exit, ur_clk=ur_clk, r_exit_clock=r_exit_clock,
                              r_addr=r_addr, ur_rem=ur_rem, p_join=p_join,
                              r_keep=tuple(keep), gt_entry=gt_entry, gt_entry_why=gt_entry_why,
                              ur_clk_entry=ur_clk_entry)
    return kit, (free_r, free_ur, free_p)


def _up_save_fits(lv, facts, guarded, copies, inflight: int, pcls: str) -> bool:
    """May THE UP SAVE stand at every guarded EXIT? Only where a branch reads a UP and
    ptxas emits the save and restore pair (epilogue.UP_SAVE_ARCHES), at EXITs guarded by a vector
    P whose site sits right in front of them (not a copied EXIT: those exist only in counted
    mode, which never saves the UPs and takes THE P SAVE instead), and only when the vote has a UP
    no unbarriered row may still read and no unscoreboarded write may still land in any UP, since
    the restore writes the whole bank back. Anything else keeps today's refusal."""
    if pcls != "UP" or facts.arch not in epi_mod.UP_SAVE_ARCHES:
        return False
    for x in guarded:
        if (not re.fullmatch(r"@!?P[0-6]", _guard_of(facts.texts[x]) or "")
                or tuple((copies or {}).get(x, (x,))) != (x,)):
            return False
    landing = _inflight_reads(lv, facts, reads=False)
    return (set(lv.free_units("UP", landing)) == set(range(7))
            and bool(lv.free_units("UP", inflight)))


def _site_rows_of(exit_rows, copies) -> list:
    """Every row a counting site stands in front of: each EXIT and each row its copies of the
    site go in front of."""
    return [r for x in exit_rows for r in (x, *(copies or {}).get(x, ()))]


def _p_save_p(lv, facts, exit_rows, copies, inflight: int, pcls: str,
              p_join: tuple) -> Optional[int]:
    """THE P SAVE's predicate: the highest vector P that no unscoreboarded write may
    still land in, no unbarriered row may still read and no variable-latency row reads under a
    read barrier anywhere in the function (the completion test's wait for that read would fall
    inside the window), that no site's ballot reads as a guard, and that is no site's join P
    (``p_join``: the PLOP3 head writes it before the save would read it). ptxas allocates from P0
    up, so the highest is the one it writes least. None where the route is closed: an arch whose
    listings hold no P2R and ISETP.NE pair (epilogue.P_SAVE_ARCHES) or one without a uniform
    branch."""
    if pcls != "UP" or facts.arch not in epi_mod.P_SAVE_ARCHES:
        return None
    taken = {p for _r, p in p_join}
    for x in exit_rows:
        for guards in exit_sites(facts, copies or {}, x).values():
            taken |= {int(m.group(1)) for g in guards
                      for m in [re.fullmatch(r"@!?P([0-6])", g)] if m}
    busy = inflight | _barriered_reads(lv, facts)
    return max((p for p in lv.free_units("P", busy) if p not in taken), default=None)


def _p_save_r(lv, exit_rows, copies, inflight: int, taken, fresh) -> Optional[int]:
    """THE P SAVE's R: an R dead at every row a counting site stands in front of (no
    row reads it there before writing it, no source hold, under every setmaxnreg ceiling there),
    that no variable-latency row reads or writes with no scoreboard, and none of ``taken`` (the
    block's address pair and scratch, its kept temporaries and the entry timer's R). Each site
    writes it, so it joins the kit's units (trial._kit_units) and no home, courier or ring takes
    it. The kernel's own registers come before ``fresh`` ones, which only a stamp home needs,
    and the highest first."""
    busy = inflight | lv.busy_rows(_site_rows_of(exit_rows, copies))
    return max((u for u in lv.free_units("R", busy) if u not in taken),
               key=lambda u: (u not in fresh, u), default=None)


def _join_ps(lv, facts, exit_rows, copies, inflight: int) -> tuple:
    """C8: ``((row, P), ...)``, for each counting site whose ballot needs its guards joined
    (epilogue.needs_join: more than one, or a UP), a vector P dead at the row the site goes in
    front of by the allocator's own liveness: no path from there reads it before writing it, and
    no write of it is still in flight. Each site takes its own, so a P live elsewhere, even at
    another copy, does not stand in its way. A P is per lane, so another group of the warp
    cannot change it between the join and the ballot. It may be the site's own vector P, which
    the ballot reads before the completion test writes it. With none dead there the site would
    count under fewer guards than its lanes leave by: refuse, naming the row.

    One P dead at every such row comes first, as before C8, and then a P another site already
    took: the fewer Ps the joins take, the more THE P SAVE (_p_save_p) may still choose from."""
    need = []   # (EXIT, site row, guards, is the EXIT's own site)
    for x in exit_rows:
        sites = exit_sites(facts, copies or {}, x)
        need += [(x, r, guards, r == next(iter(sites))) for r, guards in sites.items()
                 if epi_mod.needs_join(guards)]
    if not need:
        return ()
    common = lv.free_units("P", inflight | lv.busy_rows(r for _x, r, _g, _own in need))
    if common:
        return tuple(sorted({r: common[0] for _x, r, _g, _own in need}.items()))
    out: Dict[int, int] = {}
    for x, r, guards, own in need:
        if r in out:
            continue
        free = lv.free_units("P", inflight | lv.busy_rows((r,)))
        if free:
            out[r] = next((p for p in free if p in out.values()), free[0])
            continue
        at = f"{row_ref(r)} ({facts.texts[r].strip()})"
        if own:
            what = f"the counting site of the EXIT at {row_ref(x)}, in front of {at},"
        else:
            what = (f"the lanes that go from {at} to the EXIT at {row_ref(x)} skip its "
                    f"counting site, and the copy of it in front of {row_ref(r)}")
        raise KtimeError(
            "ktime_exit_block",
            f"{what} must ballot under {' and '.join(guards)} at once: a ballot reads one "
            f"vector P, so joining them needs a vector P dead there, and none is, so the warp "
            f"would never read as finished. "
            + _fix_words("keep that branch off the EXIT",
                         "make every EXIT one whole warps take, so that ktime counts no lanes"))
    return tuple(sorted(out.items()))


# Arches whose assembler takes ``STG.E.ENL2.256`` (oracle-checked; sm_90a has no 256-bit form).
WIDE_256_ARCHES = ("sm_100a", "sm_103a", "sm_120a")
# Arches whose exit-block stores all take the kernel's memory descriptor. sm_103a's tool-default
# schema lost the plain ``STG.E [R.64+imm]`` form in its gen4 merge; the descriptor form encodes
# in every tree and measured no slower on B300 (test_ktime_desc_stores).
DESC_STORE_ARCHES = ("sm_103a",)


def _desc_store_kit(kit, arch: str, desc_bank):
    """Set ``mem_desc`` where the arch needs the descriptor form; refuse when no offset is known
    (a driver fault on sm_103a, where ``cfgfacts.kernel_desc_bank`` answers the arch's slot for
    a kernel whose own loads name none).

    The hidden-descriptor arches (sm_80/86/87/89, ``regplan.hidden_desc_arch``): every
    global memory op reads a UR pair its text does not print, and the assembler's default there
    (UR0:UR1 for STG and ATOM on sm_80, for ATOM on sm_89) is not the kernel's. So every store
    of the block names ``desc[URb]`` loaded from the kernel's own offset (ptxas's
    ``c[0x0][0x118]``), and the counted slot claim is the ATOMG of that form (``desc_atom``):
    the generic ATOM has no descriptor form there."""
    hidden = regplan_mod.hidden_desc_arch(arch)
    if arch not in DESC_STORE_ARCHES and not hidden:
        return kit
    if desc_bank is None:
        if hidden:
            raise KtimeError("ktime_no_budget",
                             f"on {arch} every global store reads a memory descriptor pair its "
                             f"text does not print, so ktime's own stores name the kernel's "
                             f"(desc[UR][R.64+imm]), and the kernel's descriptor offset "
                             f"is unknown here (driver bug: _desc_bank was not given the "
                             f"instruction words)")
        raise KtimeError("ktime_no_budget",
                         f"on {arch} the exit block stores through the kernel's memory descriptor "
                         f"(desc[UR][R.64+imm]: the tool-default {arch} schema has no plain STG "
                         f"form with an offset, so the block takes the form every schema tree "
                         f"encodes), and no descriptor offset is known here (driver bug: "
                         f"cfgfacts.kernel_desc_bank answers the arch's slot for a kernel "
                         f"whose own loads name none)")
    return dataclasses.replace(kit, mem_desc=desc_bank, desc_atom=hidden)


# Store tiers, best first: (bits, banks). Banks rotate, so a bank is rewritten n groups later.
# On a B200, under warp pressure the block's cost tracks stores that wait, and 256-bit costs
# more per word than two 128-bit (dsv4_shared: 256x2 1876 cy, 128x3 1382; k_dvid 256x1 343,
# 128x2 278). So 128-bit over up to eight rotating quads, then down; the emitter may still
# join aligned quads into 256-bit stores per store_width.
_STORE_TIERS = tuple((128, n) for n in range(8, 0, -1)) + (
    (64, 3), (64, 2), (64, 1), (32, 4), (32, 3), (32, 2), (32, 1))


def _d8_ring_units(r) -> set:
    """The uniform registers a D8 ring holds at the EXITs. A borrowed ring's address pair is
    its own only at the firing's rows (THE BORROWED RING), so the exit block may take it."""
    held = {f"UR{r.ur_base}", f"UR{r.ur_base + 1}", f"UR{r.ur_iter}"}
    if not r.borrowed:
        held |= {f"UR{r.ur_addr}", f"UR{r.ur_addr + 1}", f"UR{r.ur_mask}"}
    return held


def _shard_kit_inputs(sh) -> tuple:
    """``(reserved, r_homes)``: names the exit block must leave alone, and the R homes it
    stores in place (D5). One derivation for the plan's kit check and the build's kit."""
    live_final, r_homes = set(), set()
    for q in sh.planned:
        for h in point_homes(q, shared=True):
            if h.storage != STORAGE_R:
                live_final.update(h.regs_final())
            else:
                # D14.5: the lanes copy writes its units before the slot stores read R homes.
                r_homes.update(int(r[1:]) for r in h.regs_final()
                               if r.startswith("R") and r[1:].isdigit())
    reserved = live_final | set(sh.reserved)
    for r in sh.rings:
        reserved |= _d8_ring_units(r)
    if sh.smem_ring is not None:
        reserved |= set(sh.smem_ring.unit_names())
    return reserved, frozenset(r_homes)


def _loop_clock_scratch(lv, shard, loops, exit_units=()) -> list:
    """D8 THE LOOP CLOCK: the R each UR start clock passes through (CS2R then R2UR), dead at its
    loop's header row and used by no stamp, courier, kit or loop register of this shard; None
    when there is none (the loop then records nothing in this shard). A direct capture's stamps
    sit in registers of many rows' own, so only those held across the header count there.
    -> ``loops``."""
    if not loops:
        return list(loops)
    reserved, r_homes = _shard_kit_inputs(shard)
    taken = set(reserved) | {f"R{u}" for u in r_homes} | set(exit_units)
    dp = getattr(shard.allocation, "direct", None)
    if dp is None:
        for q in shard.planned:
            for h in point_homes(q, shared=True):
                taken.update(h.regs)
    for lp in loops:
        taken.update(lp.names())
    for lp in loops:
        if lp.reg_start.startswith("UR") and not lp.direct:
            busy = lv.busy_rows([lp.header]) if dp is None else 0
            if dp is not None:
                for r in lp.starts or (lp.header,):
                    busy |= direct_mod.loop_busy(lv, dp, Site("one", r, "before"), first=True)
            cands = [u for u in lv.free_units("R", busy) if f"R{u}" not in taken]
            lp.scratch = f"R{max(cands)}" if cands else None
    return list(loops)


def _ends_counted(sel, grid, block, arch, c: dict, duration: bool = True) -> bool:
    """Will this candidate build in counted mode (D11)? The same arithmetic the driver
    reruns after the pick, over the clock buffers that run (``duration``: the plan keeps its
    duration shard)."""
    wf = sel.warps
    if wf.counted:
        return True
    if not wf.groups:
        return False
    shards = c["final_shards"]
    max_words = max((s.words_per_warp for s in shards), default=META_WORDS)
    try:
        out, _, _ = _resolve_warp_mode(sel, grid, block, arch, max_words, [],
                                       ring=any(s.smem_ring is not None for s in shards),
                                       immediate=any(q.ring is not None for s in shards
                                                     for q in s.planned),
                                       shapes=buffer_shapes(running_shards(shards, duration)))
    except KtimeError:
        return False  # the pick's own run raises the same
    return out.warps.counted


def _held_user(c: dict) -> frozenset:
    final = c.get("final_stores")
    return final.held_r if final is not None else frozenset()


def _counted_kit_check(c: dict, *, arch: str, desc_bank) -> bool:
    """D7 x D11 THE RING LAW: can every shard host counted mode's rank and scratch registers
    under this candidate's declaration? (k_perm at 10 registers planned ok and then refused.)

    STRICT reserves every planned home -> True; LENIENT reserves only bound units and rings, as
    if emission demoted every bracket -> False (scored below strict; the build decides); both
    failing raises the build's own ktime_no_budget."""
    strict = True
    for sh in c["final_shards"]:
        reserved, r_homes = _shard_kit_inputs(sh)
        sr = sh.smem_ring
        ring_copy = sr is not None and sr.exit_spares
        try:
            _shard_kit(c["kit"], c["free"], reserved, [], sh.shard, arch=arch, desc_bank=desc_bank,
                       fresh=c["lv"].budget_units.r_fresh, counted=True, ring_copy=ring_copy,
                       home_regs=r_homes, held_user=_held_user(c))
            continue
        except KtimeError:
            strict = False
        loose = set(sh.reserved)
        for r in sh.rings:
            loose |= _d8_ring_units(r)
        if sr is not None:
            loose |= set(sr.unit_names())
        _shard_kit(c["kit"], c["free"], loose, [], sh.shard, arch=arch, desc_bank=desc_bank,
                   fresh=c["lv"].budget_units.r_fresh, counted=True, ring_copy=ring_copy,
                   home_regs=frozenset(), held_user=_held_user(c))
    return strict


def _shard_kit(kit, free, reserved, warnings: list, shard: int, *, arch: str, desc_bank,
               fresh=frozenset(), ring_copy=False, home_regs=frozenset(), counted: bool = False,
               n_exits: Optional[int] = None, held_user=frozenset(), timer: bool = True):
    """The shard's kit with its gather banks, from what is free at the exits and not reserved.

    R homes are not reserved: the block stores them in place before any gather. ``fresh``
    registers come first. Tiers follow ``_STORE_TIERS``; the last resort is the scratch R as
    the one 32-bit bank, so the smallest kit is the base kit. No uniform path (a single-lane
    STG.E beats USTGR 16x at eight warps). ``held_user`` registers (still read by the kernel's
    last stores) may only be banks, taken after the free ones; everything the block writes
    before its gathers stays off them, but for an address pair or scratch _start_takes_held gave
    them. ``r_held_user`` names every such register: those stores get their barrier."""
    free_r, free_ur, free_p = free
    held_user = frozenset(held_user)
    start_held = held_user & {kit.r_addr, kit.r_addr + 1, kit.r_tmp}
    # The kit's kept registers first, in role order.
    kept = list(getattr(kit, "r_keep", ()) or ())
    avail = sorted((u for u in free_r if f"R{u}" not in reserved
                    and u not in (kit.r_addr, kit.r_addr + 1, kit.r_tmp, kit.r_exit_clock)),
                   key=lambda u: ((kept.index(u), 0, 0) if u in kept
                                  else (len(kept), u not in fresh, u)))
    free_p = [u for u in free_p if f"P{u}" not in reserved]
    if not free_p:
        raise KtimeError("ktime_no_budget",
                         f"shard {shard}: the exit block needs a P free at every EXIT for its "
                         f"lane election (free P: {free_p})")
    # D14.5: a ring shard takes the copy's spares first, off the pool's tail: the lanes copy
    # saves ~1,500 cy per 512 B, more than any bank width (k_lanes_exit).
    spare_first: tuple = ()
    if ring_copy and len(free_p) > 1:
        # Never an R home: the copy's prologue runs before the in-place stores.
        spare_first = _copy_spare([u for u in reversed(avail) if u not in home_regs
                                   and u not in held_user])
        if spare_first:
            held = _spare_regs(spare_first)
            avail = [u for u in avail if u not in held]
    r_rank = r_aux = None
    if counted:
        # D11 THE RING LAW: the rank lives in r_rank for the whole block plus one scratch for
        # the ring math, off the pool's tail and never an R home.
        pool = [u for u in reversed(avail) if u not in home_regs and u not in held_user]
        if len(pool) < 2:
            raise KtimeError("ktime_no_budget",
                             f"shard {shard}: counted mode needs two R free at the exits beyond "
                             f"the block's address pair, scratch and stamp homes (the rank "
                             f"register and the ring math's scratch); free R for the block: "
                             f"{avail[:8]}")
        r_rank, r_aux = pool[0], pool[1]
        avail = [u for u in avail if u not in (r_rank, r_aux)]
        kit = dataclasses.replace(kit, r_rank=r_rank, r_aux=r_aux)
    # THE BLOCK'S TEMPORARIES: exit clock, exit address pair and timer before a surplus bank.
    # Without the pair the slot-address move waits for every earlier store (k_ldg on B300:
    # 151 -> 380 cy). A whole quad is given up for them only while another stays.
    temps = None
    if n_exits is not None:
        temps = _block_temporaries(avail, home_regs, held_user, n_exits, timer=timer,
                                   fixed_clock=kit.r_exit_clock)
        left = [u for u in avail if u not in temps[3]]
        lf = set(left)
        if any(q % 4 == 0 and all(q + k in lf for k in range(4)) for q in left):
            avail = left
        else:
            # No quad would be left for a bank: a register-tight block keeps narrow banks.
            temps = None
    fr = set(avail)
    # THE FRAGMENT GATHER (D5): an R home outside a whole quad of homes is gathered, so a bank
    # may hold one only while another holds none.
    frag = epi_mod.fragment_regs(home_regs)
    for bits, n in _STORE_TIERS:
        if bits == 256 and (arch not in WIDE_256_ARCHES or desc_bank is None):
            continue
        span = epi_mod.SEG_REGS[bits]
        segs = n * (epi_mod.BANK_WORDS[bits] // span)
        units = [u for u in avail if u % span == 0 and all(u + k in fr for k in range(span))]
        if len(units) < segs:
            continue
        # Order segments: read by no store at the block's start, then gathered homes (the hole
        # fill stores them first), then in-place or kernel-store reads; pool order within.
        busy_seg = set(home_regs) | held_user

        def seg_class(u: int) -> int:
            regs = {u + k for k in range(span)}
            if not regs & busy_seg:
                return 0
            return 1 if regs & busy_seg <= frag else 2
        units.sort(key=seg_class)
        take = units[:segs]
        per_bank = segs // n
        banks = tuple(tuple(take[b * per_bank:(b + 1) * per_bank]) for b in range(n))
        if frag and all(any(u + k in frag for u in bank for k in range(span)) for bank in banks):
            continue  # no bank the first gather may take
        if bits < 128 and shard == 0:
            warnings.append(f"shard {shard}: the exit block stores {bits} bits at a time: "
                            f"{len(avail)} R free at the exits after the stamp homes beside its "
                            f"address pair and scratch, still 16x faster than the uniform path at "
                            f"eight warps")
        # The fallbacks exclude R homes too: the prologue would overwrite them before their stores.
        in_banks = {u for t in take for u in range(t, t + span)}
        held = in_banks | set(home_regs) | held_user
        spare = spare_first
        if ring_copy and not spare:
            spare = _copy_spare([u for u in avail if u not in held])
        scratch = sorted(set(avail) - held - _spare_regs(spare))
        # Temporaries are written before the gathers: never a register a kernel store reads.
        stamp_r = None
        if temps is not None:
            clock_r, exit_pair, timer_r = temps[:3]
            stamp_r = temps[4]
        else:
            clock_r = kit.r_exit_clock
            if clock_r is None and scratch:
                clock_r = scratch.pop(0)
            exit_pair = next((u for u in scratch if u % 2 == 0 and u + 1 in scratch), None)
            timer_r = (exit_pair + 1 if exit_pair is not None
                       else (scratch[0] if scratch else None))
        temps_used = {u for u in (clock_r, timer_r, stamp_r) if u is not None}
        if exit_pair is not None:
            temps_used |= {exit_pair, exit_pair + 1}
        fast_scratch = tuple([u for u in scratch if u not in temps_used][:4])
        return dataclasses.replace(kit, r_banks=banks, store_bits=bits, p=free_p[0],
                                   desc_bank=desc_bank if arch in WIDE_256_ARCHES else None,
                                   r_timer=timer_r, r_exit_clock=clock_r, r_exit_addr=exit_pair,
                                   r_stamp=stamp_r, r_spare=spare,
                                   r_fast_scratch=fast_scratch,
                                   p2=(free_p[1] if len(free_p) > 1 else None),
                                   p3=(free_p[2] if len(free_p) > 2 else None),
                                   p_lanes=(tuple(free_p[:6]) if len(free_p) >= 6
                                            else (tuple(free_p[:5]) if len(free_p) >= 5 else ())),
                                   r_held_user=frozenset(held_user & in_banks) | start_held)
    if shard == 0:
        warnings.append(f"shard {shard}: the exit block stores 32 bits at a time through its "
                        f"scratch register: no R free at the exits after the stamp homes beside "
                        f"its address pair and scratch")
    return dataclasses.replace(kit, r_banks=((kit.r_tmp,),), store_bits=32, p=free_p[0],
                               desc_bank=None, r_held_user=start_held, r_spare=spare_first
                               or _copy_spare([u for u in avail if u not in home_regs
                                               and u not in held_user]),
                               p2=(free_p[1] if len(free_p) > 1 else None),
                               p3=(free_p[2] if len(free_p) > 2 else None),
                               p_lanes=(tuple(free_p[:6]) if len(free_p) >= 6
                                        else (tuple(free_p[:5]) if len(free_p) >= 5 else ())))


def _block_temporaries(avail: list, home_regs, held_user,
                       n_exits: int, timer: bool = True, fixed_clock: Optional[int] = None) -> tuple:
    """THE BLOCK'S TEMPORARIES: ``(clock, exit pair, timer, taken, stamp)``, each None when
    none is left.

    ``stamp`` is the even half of an aligned pair whose high half is the timer (THE STAMP
    PAIRS: one 64-bit store per end). Never a home or a register a kernel store still reads.
    Registers outside whole free quads go first; a clean quad is given up only while two stay
    for the banks. ``timer`` False asks for neither timer nor stamp pair, so no quad goes for
    them; a register left outside the quads still comes back as a spare."""
    busy = set(home_regs) | set(held_user)
    ok = [u for u in avail if u not in busy]
    fr = set(avail)
    quads = [q for q in avail if q % 4 == 0 and all(q + k in fr for k in range(4))]
    clean = [q for q in quads if not any(q + k in busy for k in range(4))]
    in_clean = {q + k for q in clean for k in range(4)}
    in_quad = {q + k for q in quads for k in range(4)}
    # Outside every whole quad first, then a home-held quad's free registers, then a kernel
    # store's (that read is the oldest in the queue).
    homes_q = {q for q in quads if any(q + k in home_regs for k in range(4))}
    pool = sorted((u for u in ok if u not in in_clean),
                  key=lambda u: (u in in_quad, u - u % 4 not in homes_q))

    def even_pair(cands):
        return next((u for u in cands if u % 2 == 0 and u + 1 in cands), None)

    def pick(cands):
        clock = fixed_clock if fixed_clock is not None else (cands[0] if cands else None)
        rest = cands if fixed_clock is not None else cands[1:]
        pair = None if n_exits == 1 else even_pair(rest)
        rest = [u for u in rest if pair is None or u not in (pair, pair + 1)]
        # One aligned pair for the block's clock stamp and timer; never breaks a quad a bank
        # could take (a given-up clean quad counts as outside).
        stamp = (even_pair([u for u in rest if u not in in_quad or u in given]) if timer else None)
        if stamp is not None:
            return clock, pair, stamp + 1, stamp
        if not timer:
            return clock, pair, next((u for u in rest if u not in in_quad
                                      or u in given), None), None
        t = rest[0] if rest else (pair + 1 if pair is not None else None)
        return clock, pair, t, None

    def short(t) -> bool:
        clock, pair, timer_r, _stamp = t
        return (clock is None or (timer and timer_r is None) or (n_exits != 1 and pair is None))
    given: set = set()
    got = pick(pool)

    def room() -> bool:
        # Giving up one more clean quad must leave three whole quads for the banks. The exit
        # pair beats a fourth bank (k_ldg/B300 151 -> 380 cy without it; permute/sm_120a
        # 443 -> 618 cy with all 8 quads banked).
        return bool(clean) and len(quads) - len(given) // 4 - 1 >= 3
    # A clean quad goes for clock, pair or timer while two stay (or three whole quads of any
    # kind); for the stamp pair only while three stay.
    while (short(got) and (len(clean) > 2 or room())) or (
            timer and got[3] is None and len(clean) > 3):
        q = clean.pop()
        pool += [q + k for k in range(4)]
        given.update(q + k for k in range(4))
        got = pick(pool)
    clock, pair, timer_r, stamp = got
    taken = {u for u in (clock, timer_r, stamp) if u is not None}
    if pair is not None:
        taken |= {pair, pair + 1}
    return clock, pair, timer_r, frozenset(taken), stamp


def _spare_regs(spare: tuple) -> set:
    """Every R a ``_copy_spare`` tuple holds: three singles, the pair, the quad, a fourth single."""
    if not spare:
        return set()
    held = set(spare[:3]) | {spare[3], spare[3] + 1}
    if len(spare) > 4:
        held |= set(range(spare[4], spare[4] + 4))
    if len(spare) > 5:
        held.add(spare[5])
    return held


def _copy_spare(rest: list) -> tuple:
    """D14.5: the ring copy's spare R: three singles, an even pair, and a 4-aligned quad when
    free (the copy's 128-bit data, so its width never follows the gather tier: a 32-bit bank
    made k_loop's lanes copy four passes). ``()`` when short of the first four."""
    rest = list(rest)
    fr = set(rest)
    quad = next((u for u in rest if u % 4 == 0 and all(u + k in fr for k in range(4))), None)
    left = [u for u in rest if quad is None or u not in range(quad, quad + 4)]
    pair = next((u for u in left if u % 2 == 0 and u + 1 in left), None)
    if pair is None and quad is not None:
        quad, left = None, list(rest)
        pair = next((u for u in left if u % 2 == 0 and u + 1 in left), None)
    if pair is None:
        return ()
    singles = [u for u in left if u not in (pair, pair + 1)][:4]
    if len(singles) < 3:
        if quad is not None:
            return _copy_spare_no_quad(rest)
        return ()
    # (s1, s2, s3, pair[, quad[, s4]]): a fourth single lets a pass take two chunks.
    out = tuple(singles[:3]) + (pair,)
    if quad is not None:
        out += (quad,)
        if len(singles) > 3:
            out += (singles[3],)
    return out


def _copy_spare_no_quad(rest: list) -> tuple:
    rest = list(rest)
    pair = next((u for u in rest if u % 2 == 0 and u + 1 in rest), None)
    if pair is None:
        return ()
    singles = [u for u in rest if u not in (pair, pair + 1)][:3]
    return tuple(singles) + (pair,) if len(singles) >= 3 else ()


def _block_movs(rows) -> int:
    """The exit block's gather rows (one MOV or smid S2R per word not stored in place, D5)."""
    return sum(1 for r in rows if r.get("gather"))


def _inplace_tiers(planned, skit) -> list:
    """``[[bits, count], ...]`` of the in-place stores from R-home windows, widest first."""
    inplace = {}
    for q in planned:
        for h in point_homes(q):
            if h.storage == STORAGE_R:
                for reg, slot in zip(h.regs_final(), h.slots):
                    if reg[1:].isdigit():
                        inplace[META_WORDS + slot] = int(reg[1:])
    runs, _frag = epi_mod._split_inplace({}, inplace, epi_mod.allow_256(skit))
    counts: Dict[int, int] = {}
    for _w, _r, size in runs:
        counts[32 * size] = counts.get(32 * size, 0) + 1
    return [[bits, counts[bits]] for bits in sorted(counts, reverse=True)]


def _gathered_words(rp_all) -> int:
    """The words the block gathers for a capacity plan: meta words plus every home not stored
    in place (fragments outside whole quads are gathered too)."""
    regs = {int(r[1:]) for q in rp_all.planned for h in point_homes(q) if h.storage == STORAGE_R
            for r in h.regs_final() if r[:1] == "R" and r[1:].isdigit()}
    inplace = len(regs - epi_mod.fragment_regs(regs))
    return META_WORDS + rp_all.slots - inplace


def _capacity_movs(c: dict, *, arch: str, desc_bank) -> int:
    """The gathers the exit block would cost for a capacity plan, counted on the block built
    for it. ``_gathered_words`` is the fallback: it gathers wide groups whole, zeros included,
    so it can rank two plans the wrong way round."""
    rp = c["rp_all"]
    reserved = set(c["kit_units"])
    for regs in (c.get("ring_regs") or {}).values():
        reserved.update(regs.names())
    r_homes = set()
    for q in rp.planned:
        for h in point_homes(q, shared=True):
            if h.storage != STORAGE_R:
                reserved.update(h.regs_final())
            else:
                # The build's kit knows its R homes: temporaries and bank order read them.
                r_homes.update(int(r[1:]) for r in h.regs_final()
                               if r.startswith("R") and r[1:].isdigit())
    words = rp.clock_words or rp.slots
    try:
        ring_copy = bool(c.get("ring_mode") and c.get("smem_ring") is not None)
        skit = _shard_kit(c["kit"], c["free"], reserved, [], 0, arch=arch,
                          desc_bank=desc_bank,
                          fresh=c["lv"].budget_units.r_fresh,
                          ring_copy=ring_copy, home_regs=frozenset(r_homes),
                          held_user=_held_user(c),
                          # the build's own shape: EXIT count and time base pick the kit
                          n_exits=len(c.get("uniform") or {}) or None,
                          timer=(c.get("timebase", "on") == "on"))
        # D14.5: whether the block can copy the ring with every lane, for ring plans only (a
        # plan without a ring once ranked its unused copy registers above its declaration).
        c["lanes_copy"] = (((2 if len(skit.r_spare) > 4 else 1) if skit.r_spare
                            and skit.p2 is not None else 0) if ring_copy else 0)
        # D7: the bank tier, read after gathers and couriers, so a larger declaration on the
        # same plateau wins when it buys banks.
        c["bank_tier"] = _bank_tier(skit)
        kplan = KtimePlan(
            arch=arch, kernel="", function="", points=list(rp.planned),
            shards=1, warp_slots=1, param_slot=0,
            words_per_warp=(-(-(META_WORDS + words + 1)
                              // epi_mod.SLOT_ALIGN_WORDS)
                            * epi_mod.SLOT_ALIGN_WORDS))
        # Rank register declarations on the 1-lane in-place/UR gather cost so a larger declaration
        # on the same occupancy plateau keeps its room for in-place R homes and banks first.
        rows = epi_mod.slot_store_rows(skit, kplan, list(rp.planned), exit_word0=META_WORDS
                                       + words, n_exits=1, allow_fast_multi=False)
    except KtimeError:
        return _gathered_words(rp)
    return _block_movs(rows)


def _bank_tier(skit) -> int:
    """Minus the kit's rank in ``_STORE_TIERS``: 0 for eight 128-bit quads."""
    key = (int(skit.store_bits), len(skit.r_banks))
    return -(_STORE_TIERS.index(key) if key in _STORE_TIERS else len(_STORE_TIERS))
