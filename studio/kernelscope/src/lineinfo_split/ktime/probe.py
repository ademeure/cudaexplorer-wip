"""Probe capture: decode the buffer a probe build fills into a ``ktime@1`` document.

Buffer (u64 words): a 4-word header, then one slice per recorded warp: SM id + 1, the number of
events the warp took, then events {low u32: %globaltimer_lo ns, high: (id + 1) << 24 | %clock &
0xffffff} in the order the warp took their slots. Event 0 is the entry, 1 the exit, 2.. the marks.
Only run_probe talks to a GPU.
"""
from __future__ import annotations

import dataclasses
import hashlib
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

MAGIC = 0x3350544B  # "KTP3": each slot taken from the slice's count by atomicAdd
# "KTP4": the count in shared memory, copied to the slice's word 1 at each exit
MAGIC_SHARED = 0x3450544B
HEADER_WORDS = 4
# Words before a slice's events: [SM id + 1, bit 31 partial mask][events the warp took].
SLICE_HEADER = 2
ENTRY_ID, EXIT_ID, FIRST_MARK_ID = 0, 1, 2
DEFAULT_EVENTS = 1024
DEFAULT_WARPS_PER_CTA = 1
DEFAULT_MAX_BYTES = 8 << 20
EVENTS_MAX = 1 << 16


@dataclasses.dataclass
class ProbePlan:
    """What the build recorded: the layout the decoder reads."""
    events: int = DEFAULT_EVENTS
    warps_per_cta: int = DEFAULT_WARPS_PER_CTA
    max_blocks: int = 0                    # CTAs recorded (0: none given yet)
    grid_blocks: int = 1
    block_threads: int = 32
    sites: List[dict] = dataclasses.field(default_factory=list)

    @property
    def slices(self) -> int:
        return self.max_blocks * self.warps_per_cta

    @property
    def stride(self) -> int:
        """u64 words per recorded warp: its header and its events."""
        return SLICE_HEADER + self.events

    @property
    def words64(self) -> int:
        return HEADER_WORDS + self.slices * self.stride

    @property
    def words32(self) -> int:
        return 2 * self.words64

    @property
    def nbytes(self) -> int:
        return 8 * self.words64


def plan_for(grid: Sequence[int], block: Sequence[int], *,
             events: Optional[int] = None, warps_per_cta: Optional[int] = None,
             ctas: Optional[int] = None, sites: Optional[List[dict]] = None,
             max_bytes: int = DEFAULT_MAX_BYTES) -> ProbePlan:
    """The recorded selection: ``warps_per_cta`` warps of each of the first ``ctas`` CTAs,
    ``events`` each; without ``ctas``, as many CTAs as fit ``max_bytes``."""
    g = list(grid) + [1, 1, 1]
    b = list(block) + [1, 1, 1]
    blocks = max(1, int(g[0]) * int(g[1]) * int(g[2]))
    threads = max(1, int(b[0]) * int(b[1]) * int(b[2]))
    wpb = (threads + 31) // 32
    ev = DEFAULT_EVENTS if events is None else int(events)
    wpc = min(wpb, DEFAULT_WARPS_PER_CTA if warps_per_cta is None else int(warps_per_cta))
    if ctas is None:
        per_cta = 8 * wpc * (SLICE_HEADER + ev)
        ctas = max(1, min(blocks, (max_bytes - 8 * HEADER_WORDS) // per_cta))
    return ProbePlan(events=ev, warps_per_cta=wpc, max_blocks=min(blocks, int(ctas)),
                     grid_blocks=blocks, block_threads=threads, sites=list(sites or []))


def plan_refusal(plan: ProbePlan) -> Optional[str]:
    """Why the selection cannot be recorded, or None."""
    if not 1 <= plan.events <= EVENTS_MAX:
        return f"probe.events must be 1..{EVENTS_MAX} (got {plan.events})"
    if plan.warps_per_cta < 1:
        return f"probe.warps_per_cta must be at least 1 (got {plan.warps_per_cta})"
    if plan.max_blocks < 1:
        return f"probe.ctas must be at least 1 (got {plan.max_blocks})"
    return None



@dataclasses.dataclass
class WarpEvents:
    slot: int
    cta: int
    warp_in_cta: int
    smid: Optional[int]
    # [(id, gt_ns_rel, clk_cycles_rel)] from the warp's entry, both counters unwrapped.
    events: List[Tuple[int, int, int]]
    capped: bool  # the warp took more events than its slice holds: the rest were dropped
    gt0: int  # the entry's raw %globaltimer_lo
    # Gaps whose whole 24-bit clock periods came from the timer at the fitted clock.
    clk_estimated: int = 0
    # Gaps that may have wrapped the 24-bit clock unresolved: cycles approximate, ns exact.
    clk_unresolved: int = 0
    # An event with a partial lane mask: lanes of the warp recorded apart.
    partial: bool = False
    # KTP4: no exit copied the warp's count, or one copied less than the slice holds (a lane
    # group left without its exit), so its events are the slice's nonzero prefix.
    uncopied: bool = False


@dataclasses.dataclass
class Decoded:
    warps: List[WarpEvents]
    header_ok: bool
    why: Optional[str] = None
    ghz: Optional[float] = None
    ghz_source: str = ""
    ghz_error: Optional[float] = None  # the pooled clock's relative error bound
    # ``lenient`` (a buffer read after a fault): damaged slices left out, each with why.
    skipped: List[str] = dataclasses.field(default_factory=list)


# Pairs this close cannot have wrapped the 24-bit clock at any real SM clock (2^24 cycles at
# 3 GHz is 5.6 ms): the clock is first fitted on them.
_FIT_MAX_NS = 4_000_000
_FIT_MIN_TICKS = 16
_CLK_PERIOD = 1 << 24
_NOMINAL_ERROR = 0.5
# No clock fit is better than this whatever its quantization (the SM clock moves during a
# kernel; a power-cap step is ~5%). It bounds the longest resolvable gap (~45 ms at 1.8 GHz).
_CLOCK_DRIFT = 0.05


class _Pool:
    """Cycles and ns of the pairs the clock is fitted on. Each timer gap is quantized to the
    tick, so the relative error is at most pairs * tick / ns, never below _CLOCK_DRIFT."""

    def __init__(self, tick_ns: int):
        self.tick = max(1, tick_ns)
        self.cyc = self.ns = self.n = 0

    def add(self, cyc: int, ns: int) -> None:
        self.cyc += cyc
        self.ns += ns
        self.n += 1

    @property
    def ghz(self) -> Optional[float]:
        return self.cyc / self.ns if self.ns > 0 else None

    @property
    def error(self) -> float:
        return max(_CLOCK_DRIFT, self.n * self.tick / self.ns) if self.ns > 0 else 1.0


def _words64(raw) -> List[int]:
    """The buffer as u64 words, from u32 words (little-endian pairs)."""
    vals = list(raw)
    if len(vals) % 2:
        vals.append(0)
    return [(int(vals[i]) & 0xFFFFFFFF) | ((int(vals[i + 1]) & 0xFFFFFFFF) << 32)
            for i in range(0, len(vals), 2)]


def resolve_clock(pairs: List[list], tick_ns: int, nominal: Optional[float]
                  ) -> Tuple[Optional[float], str, Optional[float]]:
    """Fit the SM clock and unwrap long gaps in place. ``pairs``: ``[dg_ns, dc_mod_2^24,
    cycles, status]`` per consecutive event pair; fills cycles and status (exact, estimated,
    unresolved). -> ``(ghz, source, relative error)``.

    Pairs 16 ticks to 4 ms apart cannot have wrapped: they give the first fit. Longer gaps
    follow by length, each taking the whole periods its length asks for and joining the fit,
    but only while the error bound times the predicted cycles is under a quarter period;
    otherwise it stays unresolved at its exact ns. Without a fit a nominal clock stands in
    with a wide error bound. Gaps under 16 ticks never wrapped."""
    pool = _Pool(tick_ns)
    lo = _FIT_MIN_TICKS * pool.tick
    longer = []
    for pr in pairs:
        dg, dc = pr[0], pr[1]
        if dg < lo:
            pr[2], pr[3] = dc, "exact"  # too short to wrap or to fit
        elif dg <= _FIT_MAX_NS:
            pr[2], pr[3] = dc, "exact"
            pool.add(dc, dg)
        else:
            longer.append(pr)
    source = ""
    ghz, err = pool.ghz, pool.error
    if pool.n:
        source = (f"measured from the probe's own %clock / %globaltimer events "
                  f"({pool.n} event pairs)")
    elif nominal:
        ghz, err = nominal, _NOMINAL_ERROR
        source = ("the arch's nominal clock: no two events of one warp were far "
                  "enough apart (but under 4 ms) to measure it")
    measured = bool(pool.n)
    for pr in sorted(longer, key=lambda x: x[0]):
        dg, dc = pr[0], pr[1]
        if ghz is None:
            pr[2], pr[3] = dc, "unresolved"  # no clock: only the modulo is known
            continue
        pred = dg * ghz
        k = max(0, round((pred - dc) / _CLK_PERIOD))
        cyc = dc + k * _CLK_PERIOD
        if pred * err <= _CLK_PERIOD / 4:
            pr[2], pr[3] = cyc, ("estimated" if k else "exact")
            pool.add(cyc, dg)
            ghz, err = pool.ghz, pool.error
            if not measured:
                measured = True
                source = (f"measured from the probe's own %clock / %globaltimer events "
                          f"(on the resolved gaps, {pool.n} event pair(s))")
        else:
            # Too long to pick the period: the exact ns at the clock stand in for the cycles
            # (readers convert back with the same clock, so the time stays exact).
            pr[2], pr[3] = int(round(pred)), "unresolved"
    return ghz, source, (err if ghz else None)


def decode(raw_u32, plan: ProbePlan, *, tick_ns: int = 32,
           nominal_ghz: Optional[float] = None, lenient: bool = False) -> Decoded:
    """Every recorded warp's events, in timer order; slices that never ran (all zero) are left
    out. A header that is not this build's, a populated slice not starting with the entry event,
    or an event stamped before its warp's entry refuses: the kernel that ran was not this build
    or the buffer is damaged. A slice holds the first min(count, events) events of its word 1.
    A KTP4 buffer (the count in shared memory, copied at each exit) is read zeroed: a slice no
    exit copied, or holding events past its copy, is its nonzero prefix, marked ``uncopied``.
    So a KTP4 buffer must be one launch's, zeroed before it: a launch on a buffer an earlier one
    wrote keeps the larger copy and the older tail, which no reader can tell from its own
    events. run_probe gives each probe launch a buffer of its own, launched once.
    The timer's gaps unwrap as signed 32-bit steps (run_probe refuses launches of 2^31 ns or
    more), so two lane groups of a warp that took their slots in the opposite order to their
    timer reads are put back in time order, by the clock within one timer value; ``lenient``
    (a buffer read after a fault or a hang, whose launch may be long) reads a step that would
    land before the entry as a forward gap instead. The clock's gaps unwrap via
    :func:`resolve_clock`."""
    w = _words64(raw_u32)
    if len(w) < plan.words64:
        return Decoded([], False, f"the probe buffer holds {len(w)} u64 words, "
                                  f"the plan needs {plan.words64}")
    if (w[0] & 0xFFFFFFFF) not in (MAGIC, MAGIC_SHARED):
        return Decoded([], False, "the probe buffer has no KTP3 or KTP4 magic: the kernel "
                                  "that ran did not execute the probe prologue")
    shared = (w[0] & 0xFFFFFFFF) == MAGIC_SHARED
    if w[1] != (plan.events | (plan.warps_per_cta << 32)):
        return Decoded([], False, f"the probe buffer header says events="
                                  f"{w[1] & 0xFFFFFFFF} warps_per_cta={w[1] >> 32}; "
                                  f"the plan has {plan.events} and "
                                  f"{plan.warps_per_cta}")
    slices: List[Tuple[int, int, List[Tuple[int, int, int]], Tuple[bool, bool], List[int]]] = []
    skipped: List[str] = []
    lo = _FIT_MIN_TICKS * tick_ns
    for slot in range(plan.slices):
        base = HEADER_WORDS + slot * plan.stride
        taken = int(w[base + 1]) & 0xFFFFFFFF
        copied = int(w[base + 1]) >> 32 == 1    # KTP4: an exit copied the count
        # KTP3: this launch's words (a launch before it may have filled more of the slice).
        # KTP4 is read zeroed, so the whole slice, whose nonzero prefix holds the events.
        words = w[base + SLICE_HEADER:
                  base + SLICE_HEADER + (plan.events if shared else min(taken, plan.events))]
        raw: List[Tuple[int, int, int]] = []
        for word in words:
            hi = word >> 32
            if hi == 0:
                break
            raw.append(((hi >> 24) - 1, word & 0xFFFFFFFF, hi & 0xFFFFFF))
        if any(x >> 32 for x in words[len(raw) + 1:]):
            why = (f"probe slice {slot} (CTA {slot // plan.warps_per_cta}) "
                   f"has an empty event word before later events: the buffer is damaged")
            if not lenient:
                return Decoded([], False, why)
            skipped.append(why + " (a store lost at the fault)")
            continue
        # the events the count vouches for: none for a KTP4 slice no exit copied
        vouched = min(taken, plan.events) if copied or not shared else len(raw)
        if len(raw) < vouched and not lenient:
            # a clean run's stores have all landed; after a fault the last may be in flight
            return Decoded([], False, f"probe slice {slot} (CTA {slot // plan.warps_per_cta}) "
                                      f"holds {len(raw)} of the {vouched} events its warp "
                                      f"took: the buffer is damaged")
        if not raw:
            continue  # the slice never ran
        uncopied = shared and (not copied or len(raw) > vouched)
        capped = len(raw) == plan.events if uncopied else taken > plan.events
        if raw[0][0] != ENTRY_ID:
            why = (f"probe slice {slot} (CTA {slot // plan.warps_per_cta}) "
                   f"holds events but begins with event id {raw[0][0]}, "
                   f"not the kernel's entry: the buffer is damaged or another kernel wrote it")
            if not lenient:
                return Decoded([], False, why)
            skipped.append(why)
            continue
        # The timer from the entry, each step signed: a lane group whose slot came after
        # another's may have read the timer first.
        rel, t, early = [0], 0, None
        for k, ((_i0, g0, _c0), (_i1, g1, _c1)) in enumerate(zip(raw, raw[1:]), 1):
            d = (g1 - g0) & 0xFFFFFFFF
            step = d - (1 << 32) if d >= 1 << 31 else d
            if t + step < 0:
                if early is None:
                    early = (k, -(t + step))
                step = d        # lenient: a gap of 2.1 s or more, as a hung launch may have
            t += step
            rel.append(t)
        if early is not None and not lenient:
            why = (f"events out of order in warp {slot % plan.warps_per_cta} of CTA "
                   f"{slot // plan.warps_per_cta}'s slice (slice {slot}): event {early[0]} "
                   f"(id {raw[early[0]][0]}) is stamped {early[1]} ns before the warp's "
                   f"entry. No run of this build writes that, so either the buffer is "
                   f"damaged (or another kernel wrote it), or two of the warp's events "
                   f"were {MAX_LAUNCH_NS / 1e9:.1f} s or more apart, which the probe's "
                   f"32-bit nanosecond timer cannot order (a shorter launch fixes that)")
            return Decoded([], False, why)
        order = sorted(range(len(raw)), key=lambda k: (rel[k], k))
        # Within one timer value (a tick holds up to 1024 ns), the clock orders: its reads
        # there are less than half a period apart. The entry stays first.
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and rel[order[j + 1]] == rel[order[i]]:
                j += 1
            if j > i:
                c0 = raw[order[i]][2]
                order[i:j + 1] = sorted(order[i:j + 1], key=lambda k: (
                    k != 0, (raw[k][2] - c0 + (1 << 23)) & 0xFFFFFF, k))
            i = j + 1
        slices.append((slot, int(w[base]), [raw[k] for k in order], (capped, uncopied),
                       [rel[k] for k in order]))
    pairs: List[list] = []
    spans = []  # per slice: (first, count) into pairs
    for _slot, _sm, raw, _flags, rel in slices:
        first = len(pairs)
        ref = raw[0][2]
        for k in range(1, len(raw)):
            dg, dc = rel[k] - rel[k - 1], (raw[k][2] - ref) & 0xFFFFFF
            if dg < lo and dc >= _CLK_PERIOD // 2:
                # Under 16 ticks no gap wraps: two lane groups read the clock in the other
                # order to the timer. No cycles pass, and the next gap counts from the
                # later clock read.
                dc = 0
            else:
                ref = raw[k][2]
            pairs.append([dg, dc, 0, ""])
        spans.append((first, len(pairs) - first))
    ghz, src, err = resolve_clock(pairs, tick_ns, nominal_ghz)
    out: List[WarpEvents] = []
    for (slot, sm_word, raw, (capped, uncopied), _rel), (first, count) in zip(slices, spans):
        evs = [(raw[0][0], 0, 0)]
        gt_rel = clk_rel = est = unres = 0
        for k, (_i, _g, _c) in enumerate(raw[1:]):
            dg, _dc, cyc, status = pairs[first + k]
            est += status == "estimated"
            unres += status == "unresolved"
            gt_rel += dg
            clk_rel += cyc
            evs.append((_i, gt_rel, clk_rel))
        out.append(WarpEvents(
            slot=slot, cta=slot // plan.warps_per_cta,
            warp_in_cta=slot % plan.warps_per_cta,
            smid=((sm_word & 0x7FFFFFFF) - 1) if sm_word & 0x7FFFFFFF else None,
            events=evs, capped=capped, gt0=raw[0][1],
            clk_estimated=est, clk_unresolved=unres,
            partial=bool(sm_word & 0x80000000), uncopied=uncopied))
    return Decoded(out, True, ghz=ghz, ghz_source=src, ghz_error=err, skipped=skipped)


def place_on_axis(warps: List[WarpEvents]) -> Dict[int, float]:
    """``{slot: entry ns on one axis}``: raw 32-bit entry timers relative to the earliest,
    read on the circle so a launch straddling the wrap keeps its order. Exact within 2^31 ns
    (run_probe refuses longer launches)."""
    if not warps:
        return {}
    ref = warps[0].gt0
    signed = {w.slot: ((w.gt0 - ref + (1 << 31)) & 0xFFFFFFFF) - (1 << 31) for w in warps}
    lo = min(signed.values())
    return {s: float(v - lo) for s, v in signed.items()}


# Launches this long are refused: the 32-bit global timer cannot order entries that far apart.
MAX_LAUNCH_NS = 1 << 31


def launch_span_ns(dec: "Decoded") -> float:
    """First entry to last event over the recorded warps, in ns."""
    if not dec.warps:
        return 0.0
    axis = place_on_axis(dec.warps)
    return max(axis[w.slot] + (w.events[-1][1] if w.events else 0) for w in dec.warps)


def occurrences(w: WarpEvents) -> Dict[int, List[int]]:
    """``{mark id: [cycles from the warp's entry, ...]}`` in firing order."""
    out: Dict[int, List[int]] = {}
    for ident, _gt, clk in w.events:
        if ident >= FIRST_MARK_ID:
            out.setdefault(ident, []).append(clk)
    return out


def exit_cycles(w: WarpEvents) -> Optional[int]:
    """The warp's lifetime in cycles to its last exit event (lanes returning apart record one
    each), or None."""
    ex = [clk for ident, _gt, clk in w.events if ident == EXIT_ID]
    return max(ex) if ex else None


SCHEMA = "kernelscope/ktime@1"
PERTURBED_NOTE = ("a probe capture times a RECOMPILED kernel: each mark is a real "
                  "event store the compiler scheduled, so its register allocation, "
                  "schedule and timing differ from the original SASS's; the "
                  "overhead control compares the original cubin's event time with "
                  "this build's")


def mark_names(plan: ProbePlan) -> List[str]:
    """The distinct mark names in first-site order: one point each."""
    seen: List[str] = []
    for s in plan.sites:
        if s["name"] not in seen:
            seen.append(s["name"])
    return seen


def _point_ids(plan: ProbePlan) -> Dict[int, int]:
    """``{event id: point id}``: entry 0, exit 1, then one per distinct mark name."""
    names = {n: 2 + k for k, n in enumerate(mark_names(plan))}
    return {ENTRY_ID: 0, EXIT_ID: 1, **{s["id"]: names[s["name"]] for s in plan.sites}}


def build_document(dec: Decoded, plan: ProbePlan, *, arch: str, function: str,
                   overhead: Optional[dict] = None, sm_ghz: Optional[float] = None
                   ) -> dict:
    """The ``ktime@1`` document of a decoded probe capture: marks are points whose firings are
    ring samples (one ``stamps`` row each); entry and exit are the kernel's events. Raises
    ValueError when nothing was recorded."""
    from .report import mark_stats, mark_summary
    from .model import KtimeError
    if not dec.warps:
        raise ValueError("no recorded warp ran the probe's entry event")
    # A slice that filled before its warp exited kept a prefix, which the readers' rules (a
    # ring keeps the last firings) do not describe: such warps are left out and named.
    capped = [w for w in dec.warps if w.capped]
    recorded = dec.warps
    dec = dataclasses.replace(dec, warps=[w for w in dec.warps if not w.capped])
    if not dec.warps:
        raise KtimeError(
            "ktime_selection",
            f"every one of the {len(recorded)} recorded warp(s) filled its {plan.events}-event "
            f"slice before it exited, so none has a complete timeline. Fix: probe.events "
            f"larger (this capture needs more than {plan.events} per warp; try "
            f"{min(EVENTS_MAX, plan.events * 4)}), fewer marks, or a mark outside the "
            f"inner loop", {"events": plan.events, "recorded_warps": len(recorded)})
    seen_in_capped = {ident for w in capped for ident, _g, _c in w.events
                      if ident >= FIRST_MARK_ID}
    pid_of = _point_ids(plan)
    names = mark_names(plan)
    axis = place_on_axis(dec.warps)
    ghz = sm_ghz if sm_ghz else dec.ghz
    wpb = (plan.block_threads + 31) // 32
    gx = plan.grid_blocks
    points = [
        {"id": 0, "kind": "entry", "row": 0, "pc": "0x0", "shape": "single",
         "classes": [], "label": "entry", "slots": [0], "shard": 0, "anchor": True,
         "note": "the probe build's first event of the kernel"},
        {"id": 1, "kind": "exit", "row": 1, "pc": "0x0", "shape": "single",
         "classes": [], "label": "exit", "slots": [1], "shard": 0, "anchor": True,
         "note": "the probe build's last event of the kernel (a scope object's "
                 "destructor: every return)"},
    ]
    for k, name in enumerate(names):
        pid = 2 + k
        sites = [s for s in plan.sites if s["name"] == name]
        points.append({
            "id": pid, "kind": "mark", "row": None, "pc": None, "shape": "single",
            "classes": [], "label": name, "marks": [name], "loop": "ring",
            "loop_mode": "ring", "smem_ring": {"tag": pid, "word": 1, "words": 1},
            "slots": [], "shard": 0, "anchor": False,
            "note": f"probe mark '{name}' at source line"
                    f"{'s' if len(sites) > 1 else ''} "
                    f"{', '.join(str(s['line']) for s in sites)}"})
    warps_out, per_pid_last = [], {2 + k: [] for k in range(len(names))}
    firings: Dict[int, int] = {2 + k: 0 for k in range(len(names))}
    lifetimes = []
    for w in dec.warps:
        occ: Dict[int, List[int]] = {}
        samples = []
        for ident, _gt, clk in w.events:
            if ident < FIRST_MARK_ID:
                continue
            pid = pid_of.get(ident)
            if pid is None:
                continue
            occ.setdefault(pid, []).append(clk)
            # seq numbers the warp's mark events: with one mark name it is the firing number.
            samples.append({"seq": len(samples), "tag": pid, "pid": pid, "stamp": clk})
        ex = exit_cycles(w)
        for pid, cl in occ.items():
            per_pid_last[pid].append(cl[-1])
            firings[pid] += len(cl)
        if ex is not None:
            lifetimes.append(ex)
        gwarp = w.cta * wpb + w.warp_in_cta
        t0 = axis[w.slot]
        warps_out.append({
            "slot": w.slot, "smid": w.smid, "exit_id": 1 if ex is not None else 0,
            "flags": 1, "warp": gwarp, "cta": w.cta, "warp_in_cta": w.warp_in_cta,
            "t0_ns": t0, "rel_to_entry": True,
            "clocks": [0, ex or 0], "fired": [True, ex is not None],
            "ring": {"samples": samples, "batches": len(samples),
                     "wrapped": False, "kept": len(samples),
                     "count_bytes": 8 * len(w.events), "count_near_limit": False,
                     **({"partial_mask": True} if w.partial else {})}})
    recs, cols, info = [], {}, {}
    for k, name in enumerate(names):
        pid = 2 + k
        sites = [s for s in plan.sites if s["name"] == name]
        recs.append({"mark": k, "name": name, "kind": "mark", "source": "cuda",
                     "timed": True, "pid": pid, "status": "placed",
                     "origin": {"file": None, "line": sites[0]["line"]}})
        arrivals = {w["warp"]: None for w in warps_out}
        for w in warps_out:
            cl = [x["stamp"] for x in w["ring"]["samples"] if x["pid"] == pid]
            arrivals[w["warp"]] = cl[-1] if cl else None
        col = [arrivals[w["warp"]] for w in warps_out]
        cols[pid] = {"first": col, "post": None, "first_aligned": col}
        info[pid] = {"shard": 0, "const": None, "scope": "last_firing"}
    marks_out, intervals = mark_summary(recs, cols, info)
    for m in marks_out:
        pid = 2 + names.index(m["name"])
        m["firings"] = firings[pid]
        m["scope"] = "last_firing"
    per_point = [{"id": 0, "kind": "entry", "slots": [0], "fired": len(warps_out),
                  "warps": len(warps_out)},
                 {"id": 1, "kind": "exit", "slots": [1], "fired": len(lifetimes),
                  "warps": len(warps_out)}]
    for k, name in enumerate(names):
        pid = 2 + k
        per_point.append({"id": pid, "kind": "mark", "slots": [],
                          "fired": len(per_pid_last[pid]), "warps": len(warps_out),
                          "firings": firings[pid]})
    total = mark_stats(lifetimes) if lifetimes else None
    ratio = (overhead or {}).get("measured_ratio")
    head = (f"probe capture (a perturbed source-level build): {len(names)} mark(s), "
            f"{sum(len(w['ring']['samples']) for w in warps_out)} events over "
            f"{len(warps_out)} warp(s)")
    timed = [m for m in marks_out if m.get("timed") and m.get("arrival")]
    if timed:
        a = min(timed, key=lambda m: m["arrival"]["med"])
        z = max(timed, key=lambda m: m["arrival"]["med"])
        if a is not z:
            head += (f"; \"{a['name']}\" -> \"{z['name']}\": "
                     f"{round(z['arrival']['med'] - a['arrival']['med'])} cy between the "
                     f"median last-firing arrivals")
    if ratio is not None:
        head += f"; overhead x{ratio:.2f} vs the original kernel (whole-kernel time)"
    head += ("; the SASS-level capture (omit capture_mode) costs less where it fits "
             "(stamps in registers, one store at the end)")
    warnings = [PERTURBED_NOTE]
    if capped:
        warnings.append(
            f"{len(capped)} of {len(recorded)} recorded warp(s) filled their "
            f"{plan.events}-event slice before they exited and are NOT in this capture "
            f"(a prefix has no totals or last firings): ask for a larger probe.events "
            f"to include them")
    est = sum(w.clk_estimated for w in dec.warps)
    unres = sum(w.clk_unresolved for w in dec.warps)
    if est:
        warnings.append(f"{est} gap(s) between two events were longer than half the 24-bit "
                        f"clock's period (2^23 cycles): the whole periods came from the "
                        f"global timer at the fitted clock ({ghz:.3f} GHz, relative error "
                        f"bound {dec.ghz_error:.2g}), so those cycle counts carry that "
                        f"estimate")
    if unres:
        warnings.append(f"{unres} gap(s) between two events may have wrapped the 24-bit clock "
                        f"(2^24 cycles) and could not be resolved (no clock fit, or the gap "
                        f"is too long for the clock's accuracy, about 45 ms): their cycle "
                        f"counts are their exact nanoseconds at the {'fitted' if dec.ghz_source.startswith('measured') else 'nominal'} "
                        f"clock{'' if ghz else ' (no clock: only the 24-bit remainder is known)'}, "
                        f"which the clock's variation can make off by a few percent")
    partial = [w for w in dec.warps if w.partial]
    if partial:
        warnings.append(f"{len(partial)} warp(s) took events with a partial lane mask "
                        f"(a mark only some lanes reach, or lanes that returned early): "
                        f"each lane group that reaches a mark records its own firing, so a "
                        f"mark that a warp's lanes reach apart counts once per lane group")
    uncopied = [w for w in recorded if w.uncopied]
    if uncopied:
        warnings.append(f"{len(uncopied)} recorded warp(s) left without copying their event "
                        f"count from shared memory (a lane group that ended by a PTX exit, or "
                        f"a launch that faulted or was stopped, not by a return of the kernel "
                        f"body): their events are read as "
                        f"their slice's nonzero prefix, which a zeroed buffer makes exact")
    for m in marks_out:
        ids = {x["id"] for x in plan.sites if x["name"] == m["name"]}
        if not m.get("timed") and ids & seen_in_capped:
            m["why"] = ("it fired only in warps that filled their event slice (not in "
                        "this capture)")
    never = [m["name"] for m in marks_out
             if not m.get("timed") and not str(m.get("why", "")).startswith("it fired only")]
    if never:
        warnings.append(f"mark(s) {', '.join(repr(n) for n in never)} never fired in any "
                        f"recorded warp that completed (a branch not taken, or a function the "
                        f"probed kernel does not run on the device)")
    held_warps = len(warps_out)
    exited_warps = sum(1 for w in warps_out if w["exit_id"])
    summary = {
        "headline": head, "per_point": per_point, "top_waits": [],
        "marks": marks_out, "mark_intervals": intervals,
        "points_planned": len(points), "waits_planned": 0, "points_measured": 0,
        "total_cycles": total, "total_cycles_med": total["med"] if total else None,
        "clock_ghz": {"body": ghz, "mean": ghz,
                      "body_source": dec.ghz_source or "measured"} if ghz else None,
        "overhead_text": (f"overhead x{ratio:.2f} (the original cubin's event time "
                          f"vs this probe build's)" if ratio is not None else None),
        "selection": {"warps": {
            "total": gx * wpb, "captured": exited_warps,
            "excluded_by_filter": gx * wpb - held_warps,
            "filter": {"probe": {"ctas": plan.max_blocks,
                                 "warps_per_cta": plan.warps_per_cta}}}},
    }
    gx = plan.grid_blocks
    doc = {
        "schema": SCHEMA, "arch": arch, "kernel": function,
        "clock": {"sr": "SR_CLOCKLO", "domain": "per-SM",
                  "wrap": "24 bits unwrapped per warp between consecutive events",
                  "sentinel": "an event word is valid when its high u32 is not 0"},
        "points": points, "load_instructions": [], "loops": [], "warps": warps_out,
        "warps_total": gx * wpb, "warps_captured": exited_warps,
        "warps_excluded_by_filter": gx * wpb - held_warps,
        "summary": summary, "overhead": dict(overhead or {}),
        "shards": [{"id": 0, "points": [p["id"] for p in points]}],
        "anchor_drift": {"raw": {}, "residual": 0, "ok": True, "testable": False},
        "warnings": warnings, "capture_mode": "probe",
        "probe": {"perturbed": True, "note": PERTURBED_NOTE, "events": plan.events,
                  "warps_per_cta": plan.warps_per_cta, "ctas": plan.max_blocks,
                  "sites": plan.sites, "buffer_bytes": plan.nbytes,
                  "events_recorded": sum(len(w.events) for w in dec.warps),
                  "capped_warps": len(capped), "clock_estimated_gaps": est,
                  "clock_unresolved_gaps": unres, "partial_mask_warps": len(partial),
                  "uncopied_count_warps": len(uncopied),
                  "clock_source": dec.ghz_source, "clock_error": dec.ghz_error},
    }
    return doc



OVERHEAD_BENCH = {"benchtime": 0.1, "warmup": 10}



FAULT_NAMED_WARPS = 64
FAULT_HEADLINE = "where each warp was when the kernel faulted"


def fault_code(text: str) -> dict:
    """The CUDA error a failed launch names: ``{name, code}`` (either None)."""
    import re
    low = str(text or "")
    name = re.search(r"CUDA_ERROR_[A-Z_]+", low)
    code = re.search(r"\b(7\d\d)\b", low)
    known = {"CUDA_ERROR_LAUNCH_FAILED": 719, "CUDA_ERROR_ILLEGAL_ADDRESS": 700,
             "CUDA_ERROR_MISALIGNED_ADDRESS": 716, "CUDA_ERROR_ILLEGAL_INSTRUCTION": 715,
             "CUDA_ERROR_HARDWARE_STACK_ERROR": 714, "CUDA_ERROR_INVALID_PC": 718,
             "CUDA_ERROR_INVALID_ADDRESS_SPACE": 717, "CUDA_ERROR_ASSERT": 710}
    n = name.group(0) if name else None
    c = known.get(n) if n else (int(code.group(1)) if code else None)
    return {"name": n, "code": c}


def fault_section(dec: Decoded, plan: ProbePlan, *, run: str, error: str,
                  trigger: str = "error") -> dict:
    """Where each warp was when the kernel faulted (or hung: ``trigger`` "watchdog"), from the
    buffer read after the failure: each warp's last event and events so far, the warps that
    never reached each mark, and those that never started. A store in flight at the fault may
    be missing, so a warp's last event is where it was at least."""
    names = {s["id"]: s for s in plan.sites}
    label = {ENTRY_ID: "entry", EXIT_ID: "exit"}

    def where(ident: int) -> dict:
        if ident in names:
            return {"event": names[ident]["name"], "line": names[ident].get("line")}
        return {"event": label.get(ident, f"event {ident}"), "line": None}

    warps, last_at = [], {}
    for w in dec.warps:
        ident, gt, _clk = w.events[-1]
        # Exited only if EXIT is its last event: lanes returning early record one too.
        exited = ident == EXIT_ID
        state = "exited" if exited else ("capped" if w.capped else "in_flight")
        at = where(ident)
        key = (at["event"], at["line"], state)
        last_at[key] = last_at.get(key, 0) + 1
        info = {"slot": w.slot, "cta": w.cta, "warp": w.warp_in_cta, "smid": w.smid,
                "state": state, "last": {**at, "ns_from_entry": gt},
                "events": [{**where(i), "ns_from_entry": g} for i, g, _c in w.events]}
        if not exited and any(e[0] == EXIT_ID for e in w.events):
            info["some_lanes_exited"] = True
        warps.append(info)
    reached_by: Dict[str, set] = {}
    for w in dec.warps:
        for i, _g, _c in w.events:
            if i in names:
                reached_by.setdefault(names[i]["name"], set()).add(w.slot)
    by_slot = {w.slot: w for w in dec.warps}
    marks = []
    for s in plan.sites:
        if any(m["name"] == s["name"] for m in marks):
            continue
        got = reached_by.get(s["name"], set())
        missing = [x for x in sorted(by_slot) if x not in got and not by_slot[x].capped]
        marks.append({"name": s["name"], "line": s.get("line"), "reached": len(got),
                      "no_record": len(missing),
                      "no_record_warps": [{"cta": by_slot[x].cta, "warp": by_slot[x].warp_in_cta}
                                          for x in missing[:FAULT_NAMED_WARPS]]})
    groups = [{"event": e, "line": ln, "state": st, "warps": n}
              for (e, ln, st), n in sorted(last_at.items(), key=lambda kv: -kv[1])]
    out = {"headline": FAULT_HEADLINE if trigger == "error"
           else "where each warp was when the watchdog stopped the kernel",
           "trigger": trigger, "run": run, "error": str(error)[:600],
           **(fault_code(error) if trigger == "error" else {"name": None, "code": None}),
           "recorded_warps": len(dec.warps),
           # a slice with no event: the warp did not start, or its stores were lost
           "no_record": max(0, plan.slices - len(dec.warps) - len(dec.skipped)),
           "in_flight": sum(1 for w in warps if w["state"] == "in_flight"),
           "exited": sum(1 for w in warps if w["state"] == "exited"),
           "last_positions": groups, "marks": marks, "warps": warps,
           "note": ("each warp's events are the stores it issued before the "
                    "fault; one still in flight then may be missing, so a "
                    "warp's last event is where it was AT LEAST, and a mark "
                    "with no record for a warp may still have been reached")}
    if dec.skipped:
        out["damaged_slices"] = {"count": len(dec.skipped), "first": dec.skipped[:4]}
    if launch_span_ns(dec) >= 0.9 * MAX_LAUNCH_NS:
        out["timer_warning"] = (f"the recorded events span more than "
                                f"{MAX_LAUNCH_NS / 1e9:.1f} s: the probe's 32-bit "
                                f"nanosecond timer cannot order them, so ns_from_entry "
                                f"values past that are not reliable")
    return out


def fault_headline(sec: dict) -> str:
    """One line: the fault, then where most in-flight warps last were."""
    what = "FAULTED" if sec.get("trigger") == "error" else "HUNG"
    code = " ".join(str(x) for x in (sec.get("code"), sec.get("name")) if x)
    top = [g for g in sec.get("last_positions") or [] if g.get("state") != "exited"][:3]
    at = "; ".join(f"{g['warps']} at {g['event']}"
                   + (f" (line {g['line']})" if g.get("line") else "") for g in top)
    return (f"{what}{f' (CUDA {code})' if code else ''} in {sec.get('run')}: "
            f"{sec.get('headline')}: {sec.get('in_flight', 0)} warp(s) in flight"
            + (f", {at}" if at else "") + f"; {sec.get('exited', 0)} exited, "
            f"{sec.get('no_record', 0)} with no record")


def salvaged_probe(r, param: int) -> Optional[Tuple[list, str]]:
    """``(u32 words, trigger)`` of the buffer read after a failed launch or a hang, or None."""
    import struct
    sal = getattr(r, "salvage", None)
    if not isinstance(sal, dict):
        return None
    snaps = [x for x in sal.get("snapshots") or [] if param in (x.get("buffers") or {})]
    fin = next((x for x in snaps if x.get("phase") in ("after_error", "after_kill")), None)
    if fin is None:
        return None
    raw = fin["buffers"][param]
    n = len(raw) // 4
    return list(struct.unpack(f"<{n}I", raw[:4 * n])), str(sal.get("trigger") or "error")


def probe_arg(plan: ProbePlan, guard_words: int = 0) -> dict:
    """The probe buffer as a kernel argument: the ordinary appended buffer spec, role
    ``probe`` so the bench check does not judge it (timestamps change every launch).
    ``guard_words`` go in front of the events (runner._guarded), as many as the read-back ceiling
    leaves (runner._guard_under_ceiling), as ktime's own buffer gets them (runner._buf_arg)."""
    from .runner import _guard_under_ceiling, _guarded
    return _guarded({"kind": "buffer", "elem": "u32", "count": plan.words32, "init": "zero",
                     "read_back": plan.words32, "probe": True},
                    _guard_under_ceiling(plan.words32, guard_words))


def _split_probe_guard(words: list, guard_words: int):
    """``(zero_guard report, the u32 words after the guard)`` of a probe buffer read back."""
    import struct
    from . import runner as R
    g = guard_words
    return R.split_guard(struct.pack(f"<{g}I", *words[:g]), 4 * g)[0], words[g:]


def budget_refusal(plan: ProbePlan, readback_bytes: Optional[int] = None):
    """The result-leg budget the buffer must fit (the request's ``readback_bytes`` if given)."""
    from .. import abi as _abi
    from . import runner as R
    from .model import KtimeError
    with _abi.readback_budget(readback_bytes or R.readback_budget_bytes()):
        if R.buffer_fits(plan.nbytes):
            return None
        budget = R.readback_budget_bytes()
    return KtimeError(
        "ktime_no_budget",
        f"the probe buffer of {plan.nbytes} bytes ({plan.slices} recorded "
        f"warp(s) x {plan.events} events) exceeds the result-leg budget of "
        f"{budget} bytes. Fix: probe.events or probe.ctas smaller, "
        f"probe.warps_per_cta 1, or readback_bytes on the request",
        {"buffer_bytes": plan.nbytes, "budget_bytes": budget})


def refusals_before_dispatch(args_spec, plan: ProbePlan,
                             readback_bytes: Optional[int] = None):
    """What the dispatch would refuse, before anything compiles: the worker's buffer and
    kernelParams caps, the expansion cap, the selection's limits and the result-leg budget.
    -> a KtimeError or None."""
    from . import runner as R
    from .model import KtimeError
    for pre in (R.buffer_cap_refusal(args_spec, own="the probe buffer"),
                R.kernel_params_cap_refusal(args_spec, own="the probe buffer"),
                R.expand_refusal(args_spec)):
        if pre is not None:
            return pre
    why = plan_refusal(plan)
    if why is not None:
        return KtimeError("ktime_selection", why)
    return budget_refusal(plan, readback_bytes)


def _bench_us(result) -> Optional[float]:
    b = (getattr(result, "mcp_result", None) or {}).get("benchmark")
    if not isinstance(b, dict):
        return None
    v = b.get("median_us")
    if isinstance(v, (int, float)) and v > 0:
        return float(v)
    ms = b.get("median_ms")
    return float(ms) * 1000.0 if isinstance(ms, (int, float)) and ms > 0 else None


def _uuid8(u) -> Optional[str]:
    """A GPU uuid as the brief prints it: its first 8 hex digits."""
    if not isinstance(u, str) or not u:
        return None
    hexes = re.sub(r"[^0-9a-fA-F]", "", u[4:] if u.upper().startswith("GPU-") else u)
    return hexes[:8].lower() or None


def _run_s_us(result) -> Optional[float]:
    """The worker's host-clock time around one launch, ``timings.run_s``, in us, or None.
    KernelBox times it around the launch and its final sync (kernelbox/_run_launch.py), so it
    cannot wrap and it bounds the kernel's duration from above."""
    t = (getattr(result, "mcp_result", None) or {}).get("timings")
    v = t.get("run_s") if isinstance(t, dict) else None
    return float(v) * 1e6 if isinstance(v, (int, float)) and not isinstance(v, bool) \
        and v > 0 else None


def _gpus(prov: list) -> list:
    """Each launch's GPU record, ``{}`` where it sent none."""
    return [p.get("gpu") if isinstance(p.get("gpu"), dict) else {} for p in prov]


def _capture_model(capture_prov: list) -> Optional[str]:
    """The model every capture launch names, or None when one names none. Two models in the
    capture's one dispatch refuse, as two uuids do (batch_gpu_uuids): its clocks and outputs
    are compared across those launches."""
    from .model import KtimeError
    names = [g.get("device_name") for g in _gpus(capture_prov)]
    named = sorted({n for n in names if n})
    if len(named) > 1:
        raise KtimeError("ktime_run_failed",
                         "the capture's launches name different GPU models "
                         f"({', '.join(named)}) in one dispatch, so their clocks cannot be "
                         "compared. Fix: run it again", detail={"gpu_models": names})
    return named[0] if named and all(names) else None


def _control_rejection(bench_prov: list, capture_prov: list, cap_model: Optional[str],
                       board_bound: bool) -> Optional[str]:
    """Why the overhead control describes another GPU than the capture's, or None. Each launch
    is read on its own. Such a control is left out: its ratio is not reported, and its medians
    do not bound the launch. A launch that names no model is unconfirmed, not rejected
    (_control_on_its_board says so)."""
    mine = _gpus(bench_prov)
    if cap_model is not None:
        names = [g.get("device_name") for g in mine]
        foreign = sorted({n for n in names if n and n != cap_model})
        if foreign:
            return (f"the overhead control ran on {', '.join(foreign)}, not the capture's "
                    f"{cap_model}, so its ratio would describe another model")
    if board_bound:
        cap_ids = {g.get("uuid") for g in _gpus(capture_prov)}
        if len(cap_ids) != 1 or None in cap_ids or any(g.get("uuid") not in cap_ids
                                                      for g in mine):
            return ("the capture's sm_side map belongs to its own board, and the overhead "
                    "control was not confirmed to run there, so its launches may have read "
                    "another board's map")
    return None


def _control_on_its_board(ov: dict, bench_prov: list, capture_prov: list,
                          cap_model: Optional[str]) -> dict:
    """The overhead control ``ov`` (one the model and board rules kept) with the GPU it ran on.
    Its ratio compares two medians of its own dispatch and corrects no stamp of the capture,
    so another board may run it, which the reply says; two boards inside it leave it out."""
    mine = _gpus(bench_prov)
    ids = sorted({g.get("uuid") for g in mine if g.get("uuid")})
    if len(ids) > 1:
        return {"measured": {"why": "the overhead control's two launches ran on different "
                                    f"GPUs ({', '.join(ids)}), so their ratio compares boards"}}
    g = next((g for g in mine if g.get("uuid")), mine[0] if mine else {})
    cap = next((g for g in _gpus(capture_prov) if g.get("uuid")), {})
    out = dict(ov)
    if g:
        out["gpu"] = {"name": g.get("device_name"), "uuid": _uuid8(g.get("uuid"))}
    unnamed = sum(1 for m in mine if not m.get("uuid"))
    unmodelled = sum(1 for m in mine if not m.get("device_name"))
    other = bool(g.get("uuid") and cap.get("uuid") and g["uuid"] != cap["uuid"])
    if unmodelled and cap_model is not None:
        out["model_note"] = (f"the overhead control's model was not confirmed: {unmodelled} of "
                             f"its {len(mine)} launches named no GPU model")
    if unnamed:
        # "one GPU" is a claim the launches must prove; a launch that named none proves nothing
        if isinstance(out.get("measured"), dict) and "method" in out["measured"]:
            out["measured"] = dict(out["measured"], method=out["measured"]["method"].replace(
                ", one batch, one GPU", ", one batch"))
        out["board_note"] = (f"the overhead control's board was not confirmed: {unnamed} of "
                             f"its {len(mine)} launches named no GPU, so its ratio may "
                             "describe another board")
    elif other and cap_model is not None and not unmodelled:
        out["board_note"] = ("the overhead control ran on another board of the same model, "
                             "so its ratio describes that board")
    elif other:
        out["board_note"] = ("the overhead control ran on another board, and no model was "
                             "named to show it is the capture's, so its ratio describes that "
                             "board")
    return out


_TIMER_WORDS = ("the capture orders warps and times gaps with a 32-bit nanosecond timer, which "
                "loses whole 4.3 s periods, so a kernel running longer than that would read short")


def _length_words(bound: Optional[tuple], bench, ov: dict) -> List[str]:
    """The warnings about the launch length bound and the overhead ratio, given ``bound``
    (``(us, source)`` or None) and the control's reply block ``ov``."""
    meas = ov.get("measured") or {}
    if meas.get("base_median_us") and meas.get("probe_median_us"):
        return []
    why = meas.get("why") or "no medians"
    control = ("the overhead control did not run" if not bench else
               f"the overhead control's ratio is not reported ({why})")
    if bound is None:
        return [f"the launch length was not bounded, because the capture dispatch reported no "
                f"host time for the probe launch and {control}: " + _TIMER_WORDS]
    return [control + (f"; {bound[1]} still bounds the launch inside the 32-bit nanosecond "
                       "timer's range")]


def overhead_of(base_result, probe_result) -> dict:
    """The overhead control: the original cubin's event-timed median against the probe
    build's, one batch on one GPU; ``measured_ratio`` None with ``why`` when withheld."""
    b, p = _bench_us(base_result), _bench_us(probe_result)
    if b is None or p is None:
        why = ("the server withheld the benchmark"
               if getattr(base_result, "detail", {}).get("timings_withheld")
               or getattr(probe_result, "detail", {}).get("timings_withheld")
               else "the worker returned no median for one of the two cubins")
        return {"measured": {"method": "event-timed medians of the original and "
                                       "the probe cubin, one batch", "why": why}}
    return {"measured_ratio": round(p / b, 4),
            "measured": {"method": "event-timed medians of the ORIGINAL cubin and "
                                   "the probe cubin, one batch, one GPU",
                         "base_median_us": b, "probe_median_us": p,
                         "added_us": round(p - b, 3)}}


def _faulted_probe(results, pk: int, plan: ProbePlan, arch: Optional[str], guard_words: int):
    """The failed probe launch that still returned its buffer, decoded: ``(decoded, run label,
    error text, trigger, guard report)``, measured launch first; None when clean or nothing came
    back."""
    from .model import SM_GHZ_NOMINAL, globaltimer_tick_ns
    for idx, label in ((3, "the probe build"), (2, "the probe build's warm-up")):
        r = results[idx]
        if r.ok:
            continue
        got = salvaged_probe(r, pk)
        if got is None:
            continue
        words, trigger = got
        guard, words = _split_probe_guard(words, guard_words)
        dec = decode(words, plan, tick_ns=globaltimer_tick_ns(arch),
                     nominal_ghz=SM_GHZ_NOMINAL.get(arch or ""), lenient=True)
        if dec.header_ok and dec.warps:
            return dec, label, str(r.reason or ""), trigger, guard
    return None


def _fault_result(faulted, results, base_cubin: bytes, where, eval_timeout_s,
                  wire, note) -> dict:
    """run_probe's answer for a faulted or hung probe launch: the partial capture and its
    ``fault`` section, no numeric gate and no overhead control."""
    from .. import mcp_exec
    from . import runner as R
    dec, label, error, trigger, _guard = faulted
    others = [f"{w}: {r.reason}" for w, r in zip(
        ("the base (original) warm-up", "the base (original)",
         "the probe build's warm-up", "the probe build"), results)
        if not r.ok and w != label]
    provenance = [mcp_exec.run_provenance(getattr(r, "mcp_result", None) or {})
                  for r in results]
    run_prov = {"scope": "one run_cubin_batch dispatch",
                "same_gpu": R.batch_same_gpu(R.batch_gpu_uuids(provenance))}
    for p in provenance:
        for k in ("transport", "boundary", "gpu", "submission_id", "agent", "posture"):
            if k in p:
                run_prov.setdefault(k, p[k])
    if not (run_prov.get("gpu") or {}).get("uuid"):
        # A failed launch has no provenance block: its error envelope's gpu names the board.
        for r in results:
            g = (getattr(r, "detail", None) or {}).get("gpu")
            if isinstance(g, dict) and g.get("uuid"):
                run_prov["gpu"] = {k: g.get(k) for k in ("device_name", "sm_arch", "uuid",
                                                         "gpu_type_requested") if g.get(k)}
                break
    for k, v in where.record().items():
        run_prov.setdefault(k, v)
    hung = trigger != "error"
    warn = [(f"HUNG: {label} ran past its watchdog ({error[:300]}); this is the partial "
             f"capture KernelBox read after the kill: where each warp was when the "
             f"watchdog stopped the kernel" if hung else
             f"FAULTED: {label} failed ({error[:300]}); this is the partial capture "
             f"KernelBox read after the failure: {FAULT_HEADLINE}")
            + ". No numeric gate and no overhead control ran"]
    if others:
        warn.append("other launches of the batch failed too: " + "; ".join(others)[:600])
    out = {"decoded": dec, "overhead": {}, "gate": None, "run_provenance": run_prov,
           "warnings": warn,
           "fault": {"run": label, "error": error, "trigger": trigger,
                     "base_ok": bool(results[1].ok)},
           "base_run": {"ok": bool(results[1].ok), "warmup": True,
                        "cubin_sha256": hashlib.sha256(base_cubin).hexdigest(),
                        **({} if results[1].ok else {"error": str(results[1].reason)[:600]})},
           "operation_timeouts": {"scope": "run_stage", "dispatch_timeout_s": eval_timeout_s},
           "l2_start": mcp_exec.l2_start_record(wire, echoed=True)}
    if note:
        out["l2_note"] = note
    return out


def run_probe(*, base_cubin: bytes, probe_cubin: bytes, symbol: str, launch: dict,
              args_spec: List[dict], plan: ProbePlan, gpu_type: str,
              arch: Optional[str] = None, probe_symbol: Optional[str] = None,
              eval_timeout_s: float = 60.0, readback_bytes: Optional[int] = None,
              l2_start: Optional[str] = None, overhead: bool = True,
              board_bound: bool = False, launches: Optional[list] = None) -> dict:
    """The GPU half: the original and the probe build, warm-up and measured launch each, in one
    batch, with the numeric gate holding the probe's outputs to the original's; then with
    ``overhead`` one more batch of event benchmarks. ``probe_symbol``: the probe cubin's own
    symbol (an appended parameter changes a C++ mangled name). ``board_bound``: the inputs
    hold one board's data (an sm_side map), so a control on another board is left out.
    ``launches``: extended with the capture dispatch's launches as ``(raw result, seed
    expects)`` (smside_cache.launches); the control is not among them, since its board is
    checked here and a control on another board is left out, not refused.
    -> ``{decoded, overhead,
    base_run, gate, warnings, run_provenance, ...}``."""
    from .. import abi as _abi
    from .. import kbox_client, mcp_exec, operation_budget as budget_clock, smside_cache, stages
    from . import runner as R
    from .model import (KtimeError, SM_GHZ_NOMINAL, globaltimer_tick_ns)
    pre = refusals_before_dispatch(args_spec, plan, readback_bytes)
    if pre is not None:
        raise pre
    from .driver import validate_readback_bytes
    validate_readback_bytes(readback_bytes)
    R.validate_l2_start(l2_start, hang=False)
    state, wire, note = mcp_exec.l2_start_request(l2_start, what="the probe capture")
    warm_kernel = (mcp_exec.WarmKernel(bytes(base_cubin), symbol, dict(launch),
                                       mcp_exec.kernel_param_count(args_spec))
                   if state == "warm" else None)
    gated = R.gated_args(args_spec)
    psym = probe_symbol or symbol
    # What each launch reads back (runner._run_build): outputs for the base, nothing for the
    # discarded probe warm-up, outputs (or head and digest past the budget) for the rest. The
    # probe launches' buffers carry ``guard`` words of runner.GUARD_FILL in front of the events
    # (runner.GUARD_BYTES), as much as the budget leaves once the outputs are counted, and no
    # more than the read-back ceiling leaves the probe buffer itself (probe_arg).
    def layout(checked, guard=0):
        parg = probe_arg(plan, guard)
        return [(base_cubin, symbol, launch, list(checked)),
                (base_cubin, symbol, launch, list(gated)),
                (probe_cubin, psym, launch,
                 R.discarded_args(gated) + [dict(parg, read_back=0)]),
                (probe_cubin, psym, launch, list(checked) + [parg])]
    with _abi.readback_budget(readback_bytes or R.readback_budget_bytes()):
        checked, lean = R.checked_args(gated, layout)
        guard = R.fit_guard_words(lambda g: R.dispatch_readback_bytes(layout(checked, g)))
        # probe_arg may cut that to the ceiling, so the read is split, and the guard checked,
        # with the words the buffer carries (as runner.CaptureBatch.runs and the hang capture do)
        guard = probe_arg(plan, guard).get("ptr_offset", 0) // 4
        runs = layout(checked, guard)
    bench_runs = [(base_cubin, symbol, launch, list(gated)),
                  (probe_cubin, psym, launch, list(gated) + [probe_arg(plan)])]
    eval_timeout_s = budget_clock.left(eval_timeout_s)
    # A faulting or hanging probe launch still hands back its buffer (plain stores, read after
    # the failure; free on a clean run). Only the two probe launches name it.
    fault_read, fault_why = mcp_exec.salvage_on_error_supported()
    pk = len(gated)
    salvage = ([None, None] + [{"params": [pk], "snapshots": 0, "on_error": True}] * 2
               if fault_read else None)
    where = R.Where.current()
    stages.progress("dispatching", f"4 launches on {gpu_type}: submitting to {where.display}")
    watch = R.BoundaryProgress(len(runs), gpu_type, where)
    lane = R._session_lane(where)
    token = kbox_client.set_session_opt(lane)
    try:
        with _abi.readback_budget(readback_bytes or R.readback_budget_bytes()), \
                mcp_exec.l2_start_scope(wire, warm_kernel=warm_kernel), \
                kbox_client.whole_step_scope():
            results = mcp_exec.run_cubin_batch_mcp(
                runs, gpu_type=gpu_type, eval_timeout_s=eval_timeout_s,
                progress=watch, readback_storage="auto",
                share_identical_cubins=lane is True, discard_returns=[2],
                salvage=salvage)
            if launches is not None:
                launches.extend(smside_cache.launches(results))
            faulted = _faulted_probe(results, pk, plan, arch, guard)
            if faulted is not None:
                overhead = False  # no control for a kernel that faults
            bench = None
            if overhead:
                stages.progress("dispatching", "overhead control: event-timed medians")
                bench = mcp_exec.run_cubin_batch_mcp(
                    bench_runs, gpu_type=gpu_type,
                    eval_timeout_s=budget_clock.left(eval_timeout_s),
                    benchmark=dict(OVERHEAD_BENCH), progress=watch,
                    readback_storage="auto", share_identical_cubins=lane is True)
    finally:
        kbox_client.reset_session_opt(token)
    budget_clock.left()
    warm, base, probe_warm, probe = results
    # both probe launches carry the one guard, so a cut or missing one is said once
    guard_lines = R.guard_notes([("the probe launch", 4 * guard)], "the probe buffer")
    if faulted is not None:
        out = _fault_result(faulted, results, base_cubin, where, eval_timeout_s, wire, note)
        overrun = R.guard_overrun([(faulted[1], 4 * guard, faulted[4])], args_spec, launch,
                                  "the probe buffer")
        if overrun is not None:
            out["warnings"].append(str(overrun))
        out["warnings"].extend(guard_lines)
        return out
    if not fault_read and not all(r.ok for r in results[2:]):
        fault_why = (f" (this KernelBox server cannot read a buffer after a fault, "
                     f"so the probe's events are lost: {fault_why})")
    else:
        fault_why = ""
    for what, r in (("the base (original) warm-up", warm), ("the base (original)", base),
                    ("the probe build's warm-up", probe_warm), ("the probe build", probe)):
        if not r.ok:
            detail = r.detail
            if what.startswith("the probe build"):      # the recompiled kernel's own failure:
                detail = {**(detail if isinstance(detail, dict) else {}),   # the SASS-level
                          "path_specific": "probe"}                         # capture may run
            raise KtimeError("ktime_run_failed", f"{what} run failed: {r.reason}"
                             + (fault_why if what.startswith("the probe build") else ""),
                             detail=detail)
    try:
        gate = R.numeric_gate(base, [probe], gated, ["the probe build"], base_warm=warm)
    except KtimeError as e:  # the recompile changed the result
        raise KtimeError(e.code, str(e), {**(e.detail if isinstance(e.detail, dict) else {}),
                                          "path_specific": "probe"}) from e
    capture_prov = [mcp_exec.run_provenance(getattr(r, "mcp_result", None) or {})
                    for r in results]
    bench_prov = [mcp_exec.run_provenance(getattr(r, "mcp_result", None) or {})
                  for r in bench or ()]
    raw_ov = {}
    if bench:
        if all(b.ok for b in bench):
            raw_ov = overhead_of(bench[0], bench[1])
        else:
            raw_ov = {"measured": {"why": "the overhead control's benchmark launch failed: "
                                          + "; ".join(b.reason for b in bench if not b.ok)}}
    cap_model = _capture_model(capture_prov)
    rejected = (_control_rejection(bench_prov, capture_prov, cap_model, board_bound)
                if bench else None)
    ov = ({"measured": {"why": rejected}} if rejected else
          _control_on_its_board(raw_ov, bench_prov, capture_prov, cap_model) if bench else {})
    # The 32-bit-timer guard's bound is the capture dispatch's own host clock around the probe
    # launch, which cannot wrap. Without it, the largest median of a control the model and
    # board rules kept stands in, one median if only one exists; a rejected control describes
    # another GPU or other work, so it bounds nothing.
    host_us = _run_s_us(probe)
    # a model the capture names must be named by every control launch for its medians to count
    confirmed = not rejected and (cap_model is None or all(
        g.get("device_name") == cap_model for g in _gpus(bench_prov)))
    medians = [(m, what) for b, what in zip(bench or (), ("original", "probe build"))
               if confirmed and b.ok for m in [_bench_us(b)] if m is not None]
    top = max(medians) if medians else None
    bound = ((host_us, "the capture's own host time around the probe launch")
             if host_us is not None else
             (top[0], f"the overhead control's {top[1]} {top[0] / 1e6:.2f} s") if top else None)
    if bound is not None and bound[0] * 1000.0 >= 0.9 * MAX_LAUNCH_NS:
        raise KtimeError(
            "ktime_selection",
            f"the kernel runs {bound[0] / 1e6:.2f} s ({bound[1]}): the probe capture orders "
            f"warps by a 32-bit nanosecond timer and cannot place entries more than "
            f"{MAX_LAUNCH_NS / 1e9:.1f} s apart. Fix: a shorter launch (fewer steps), "
            f"or the SASS-level capture",
            {"bound_us": bound[0], "bound_from": bound[1],
             "control_medians_us": [m for m, _what in medians]})
    raw = probe.outputs[-1]["values"] if probe.outputs and probe.outputs[-1] else None
    if raw is None:
        raise KtimeError("ktime_run_failed", "the probe build returned no probe buffer")
    guard_rep, raw = _split_probe_guard(raw, guard)
    overrun = R.guard_overrun([("the probe build", 4 * guard, guard_rep)], args_spec, launch,
                              "the probe buffer")
    if overrun is not None:
        raise overrun
    dec = decode(raw, plan, tick_ns=globaltimer_tick_ns(arch),
                 nominal_ghz=SM_GHZ_NOMINAL.get(arch or ""))
    if not dec.header_ok:
        raise KtimeError("ktime_run_failed", f"probe capture: {dec.why}",
                         {"plan": dataclasses.asdict(plan)})
    span = launch_span_ns(dec)
    if span >= 0.9 * MAX_LAUNCH_NS:
        # No benchmark bounded the launch: the events themselves say it outran the timer.
        raise KtimeError(
            "ktime_selection",
            f"the recorded events span {span / 1e9:.2f} s: the probe capture orders warps "
            f"by a 32-bit nanosecond timer and cannot place entries more than "
            f"{MAX_LAUNCH_NS / 1e9:.1f} s apart. Fix: a shorter launch (fewer steps), or "
            f"the SASS-level capture", {"span_ns": span})
    # One GPU within each dispatch: clocks are compared only inside the capture dispatch, and
    # the overhead control is its own measurement (_control_on_its_board).
    R.batch_gpu_uuids(capture_prov)
    provenance = capture_prov + bench_prov
    uuids = [(p.get("gpu") or {}).get("uuid") for p in provenance]
    run_prov: dict = {}
    for i, p in enumerate(provenance):
        for k in R.RUN_PROVENANCE_KEYS:
            # the capture's GPU; the control's is in the overhead block
            if k == "gpu" and i >= len(capture_prov):
                continue
            if k in p:
                if k == "gpu" and p[k].get("uuid") and not run_prov.get(k, {}).get("uuid"):
                    run_prov[k] = p[k]
                else:
                    run_prov.setdefault(k, p[k])
    for k, v in where.record().items():
        run_prov.setdefault(k, v)
    roles = (("base", True), ("base", False), ("probe", True), ("probe", False),
             ("overhead_base", False), ("overhead_probe", False))[:len(provenance)]
    run_prov.update(
        scope="one run_cubin_batch dispatch (+ one benchmark dispatch)"
              if bench else "one run_cubin_batch dispatch",
        # the capture dispatch's launches, whose clocks and outputs the capture compares
        same_gpu=R.batch_same_gpu(uuids[:len(capture_prov)]),
        launches=[{"role": role, "warmup": warm_, "gpu_identity_observed":
                   isinstance(uuids[i], str) and bool(uuids[i]),
                   **({"kernels": p["kernels"]} if "kernels" in p else {}),
                   **{k: p[k] for k in ("input_transform", "mlop", "exec_side",
                                        "page_side") if k in p}}
                  for i, ((role, warm_), p) in enumerate(zip(roles, provenance))])
    warn = R.gate_warning_texts(gate, args_spec)
    warn.extend(ov[k] for k in ("model_note", "board_note") if ov.get(k))
    warn.extend(_length_words(bound, bench, ov))
    warn.extend(guard_lines)
    out = {"decoded": dec, "overhead": ov, "gate": gate, "run_provenance": run_prov,
           "warnings": warn,
           "base_run": {"ok": True, "outputs_match": True, "warmup": True,
                        "outputs_compared": gate.get("compared"),
                        "outputs_partial": [list(x) for x in gate.get("partial") or []],
                        "cubin_sha256": hashlib.sha256(base_cubin).hexdigest(),
                        "self_diff": dict(gate.get("base_self") or {}),
                        **R.unchecked_fields(gate),
                        **({"instrumented_readback": "head_and_digest"}
                           if lean else {})},
           "operation_timeouts": {"scope": "run_stage",
                                  "dispatch_timeout_s": eval_timeout_s},
           "l2_start": mcp_exec.l2_start_record(wire, echoed=True)}
    if gate.get("selected"):
        out["base_run"]["outputs_selected"] = gate["selected"]
    if note:
        out["l2_note"] = note
    return out



RUNTIME_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "runtime")


def probe_symbol_of(cubin: bytes, function: str) -> str:
    """The probe cubin's own symbol for ``function``: an appended parameter changes a C++
    mangled name (``_Z1kPf`` -> ``_Z1kPfPy``). Refuses when there are none or several."""
    from ..entries import resolve_among
    from ..inline_sass.matcher import function_regcounts
    from .model import KtimeError
    present = sorted(function_regcounts(cubin))
    sym, why = resolve_among(present, function)
    if why is not None or sym is None:
        raise KtimeError("ktime_probe_source",
                         f"the probe build has no single kernel for '{function}': "
                         f"{why or 'none found'} (kernels: {', '.join(present) or 'none'})",
                         {"function": function, "present": present})
    return sym


_COPY_HINT = ("a lambda in the kernel copies the probe context: a __mark__ inside a "
              "lambda needs a by-reference capture ([&] or [&name]), not [=] or a "
              "by-value capture")
_CONSTEXPR_HINT = ("a __mark__ in a constexpr function that a constant expression calls: the "
                   "mark records at run time only, so move it to the function's caller")


def _runtime_hint(err: str) -> str:
    """The fix for a compile error the probe runtime itself causes, as a sentence after a space,
    or '' for any other error."""
    return (f" {_COPY_HINT}." if "KtpCtx" in err and "deleted" in err else
            f" {_CONSTEXPR_HINT}." if 'non-constexpr function "ktp_mark"' in err else "")


# The shared count: ktp_counts in runtime/ktp_probe.cuh, 1 KiB of static shared memory.
SHARED_COUNT_BYTES = 1024
# The limit on a kernel's static shared arrays, 48 KiB, whatever the launch opts into: ptxas
# refuses more, as CUDA gives a block more than 48 KiB only as dynamic shared memory. The model
# names no such limit: its SMEM_OPT_IN_BYTES, gone with the worker's old opt-in rule, was the
# driver's limit for a launch without an opt-in, a different limit with the same number.
_STATIC_SMEM_MAX = 48 * 1024


def count_home(*, arch: str, nvcc_flags: Sequence[str], static_bytes: int,
               launch: dict, sass_blocks: bool = False) -> Optional[str]:
    """Why the probe build keeps each warp's event count in global memory, today's build, or None
    to count in shared memory. The 1 KiB array must leave the launch as it is: the
    worker sets the launch's dynamic size from the plan alone, so nothing grows to fit it.
    ``static_bytes`` is the original cubin's .nv.shared section (cubin_io.static_smem_bytes).
    ``sass_blocks``: the source keeps ``__sass__`` blocks (``ProbeSource.blocks``, D16), and the
    array moves the shared data after it, the dynamic section too, while a block's row may name a
    shared address as a number."""
    from .model import SMEM_BASE_MEASURED, SMEM_SYSTEM_BYTES, smem_per_block_max
    if sass_blocks:
        return ("the source holds __sass__ blocks, and the 1 KiB array of counts would change the "
                "shared memory layout, which a block may address at fixed offsets")
    dyn = int(launch.get("shmem") or 0)
    user = max(int(static_bytes) - SMEM_SYSTEM_BYTES, 0) + SHARED_COUNT_BYTES + dyn
    cap = smem_per_block_max(arch)
    if arch not in SMEM_BASE_MEASURED:
        return f"the shared-memory layout is not measured on {arch} (model.SMEM_BASE_MEASURED)"
    if any(f in ("-dc", "--device-c") or (f.startswith(("-rdc", "--relocatable-device-code"))
                                         and not f.endswith("false")) for f in nvcc_flags):
        return ("the build compiles relocatable device code, where a mark in another "
                "translation unit is not shown to count in the same per-CTA array")
    if "smem_carveout" in (launch.get("launch_attrs") or {}):
        return ("the plan pins a shared-memory carveout, so whether 1 KiB more per CTA keeps "
                "the kernel's occupancy is unknown")
    # The worker opts a launch in whenever its static plus dynamic shared memory passes 48 KiB
    # (kbox_smem_opt_in), so only the block's opt-in maximum bounds the CTA's shared memory.
    if cap is None or user > cap:
        return (f"1 KiB more would take the CTA's shared memory to {user} B, past the "
                f"{cap} B one block may use on {arch}")
    static_user = max(int(static_bytes) - SMEM_SYSTEM_BYTES, 0) + SHARED_COUNT_BYTES
    if static_user > _STATIC_SMEM_MAX:
        return (f"1 KiB more would take the kernel's static shared memory to {static_user} B, "
                f"past the {_STATIC_SMEM_MAX} B static arrays may use")
    return None


def shared_count_check(probe_cubin: bytes, cubin_path: str, symbol: str, *, base_cubin: bytes,
                       base_symbol: str, arch: str, launch: dict) -> Optional[str]:
    """Why a probe build with the shared count must not run, so it is compiled again with the
    global count, or None. Against the original kernel (``base_cubin``'s ``base_symbol``): its
    static shared memory must be the original's plus exactly 1 KiB (every static object and the
    dynamic base keep their address modulo 1024); an SM must hold as many of its CTAs as
    without the 1 KiB, and no fewer than of the original's, so a register count the shared
    count raised past an allocation step is caught too (both keep a cooperative grid and a
    cluster resident; a probe build that holds fewer than the original falls back even when
    the global build would hold as few); and no function of the build may read its shared
    size (smemring's rule), a __noinline__ helper's included."""
    from .. import nvtools
    from ..inline_sass.errors import InlineSassError
    from ..inline_sass.matcher import function_regcounts
    from .driver.cubin_io import static_smem_bytes
    from .model import SMEM_SIZE_SOURCES, SMEM_SYSTEM_BYTES, ctas_per_sm, smem_alloc
    got, base_static = static_smem_bytes(probe_cubin, symbol), static_smem_bytes(base_cubin,
                                                                                  base_symbol)
    if max(got, SMEM_SYSTEM_BYTES) != max(base_static, SMEM_SYSTEM_BYTES) + SHARED_COUNT_BYTES:
        return (f"the probe build's static shared memory is {got} B against the original's "
                f"{base_static} B, not 1 KiB more")
    try:
        regs = function_regcounts(probe_cubin).get(symbol)
        base_regs = function_regcounts(base_cubin).get(base_symbol)
    except InlineSassError:           # a section table that does not read
        regs = base_regs = None
    if regs is None or base_regs is None:
        return ("the register count of the probe build or of the original kernel does not "
                "read, so whether the probe build keeps the CTAs one SM holds is unknown")
    b = (list(launch["block"]) + [1, 1, 1])[:3]
    threads, dyn = int(b[0]) * int(b[1]) * int(b[2]), int(launch.get("shmem") or 0)
    ctas = ctas_per_sm(arch, regs, threads, smem_alloc(got, dyn))
    if ctas != ctas_per_sm(arch, regs, threads, smem_alloc(got - SHARED_COUNT_BYTES, dyn)):
        return "1 KiB more per CTA lowers the number of CTAs one SM holds"
    orig = ctas_per_sm(arch, base_regs, threads, smem_alloc(base_static, dyn))
    if ctas < orig:
        return (f"one SM holds {ctas} CTA(s) of the probe build ({regs} registers a thread) "
                f"against {orig} of the original kernel ({base_regs} registers a thread)")
    try:
        texts = [i.sass for i in nvtools.disasm(cubin_path)]
    except (nvtools.DisasmError, nvtools.DisasmParseError) as e:
        return f"the probe build's SASS did not disassemble ({str(e)[:200]})"
    if any(src in t for t in texts for src in SMEM_SIZE_SOURCES):
        return (f"the build reads its own shared memory size ({', '.join(SMEM_SIZE_SOURCES)}) "
                f"and may size scratch from it")
    return None


def compile_probe(text, *, function: str, src_dir: str, workdir: str,
                  arch: str, nvcc_flags: Sequence[str], plan: ProbePlan,
                  file_label: str = "kernel.cu", base_name: str = "kernel",
                  includes: Sequence[str] = (), source: Optional[str] = None,
                  shared_count: bool = False):
    """The probe build: ``probe_source.transform`` of ``text`` for ``function``, compiled with
    the artifact's nvcc flags, the runtime header pre-included (``-include``: the file's lines
    stay the user's, so does every message's excerpt), ``includes`` on the include path, and the
    layout as macros. The transformed text is written under ``workdir``, the source's own
    directory first on the path, or at ``source``, the main's place in a copy of its project tree
    (verify.tree_copy), where its includes resolve as the build's did. -> ``(cubin, ProbeSource,
    compile record)``; ``ktime_probe_source`` names what did not build. ``shared_count`` builds
    the count in shared memory (KTP4); the record says which home it built. A text that
    keeps ``__sass__`` blocks builds through inline SASS instead of a plain nvcc run
    (``_patch_blocks``), and its record's ``patched`` holds the patcher's warnings and preset; the
    serve builds such a text with the global count (``count_home``'s ``sass_blocks``)."""
    import re as _re
    from .. import nvrtc_path, nvtools
    from . import probe_source
    from .model import KtimeError
    m = _re.fullmatch(r"sm_(\d+)[af]?", arch or "")
    if m and int(m.group(1)) < 80:
        raise KtimeError(probe_source.CODE,
                         f"capture_mode probe needs sm_80 or newer ({arch} given): the "
                         f"probe runtime is built and tested there",
                         {"arch": arch})
    ps = probe_source.transform(text, function=function, file_label=file_label)
    plan.sites = list(ps.sites)
    os.makedirs(workdir, exist_ok=True)
    src = source or os.path.join(workdir, f"{base_name}.ktp.cu")
    out = os.path.join(workdir, f"{base_name}.ktp.cubin")
    with open(src, "w", encoding="latin-1") as f:
        f.write(ps.text)
    # the build's own flags, each comma list of theirs already one option per path (ktime_probe_op.source_of), then
    # the probe's own paths
    extra = list(nvcc_flags) + [
        "-include", os.path.join(RUNTIME_DIR, probe_source.HEADER),
        "-I", RUNTIME_DIR, *(() if source else ("-I", src_dir)),
        *[a for d in includes for a in ("-I", d)],
        f"-DKTP_EVENTS={plan.events}u", f"-DKTP_WARPS_PER_BLOCK={plan.warps_per_cta}u",
        f"-DKTP_MAX_BLOCKS={plan.max_blocks}u", f"-DKTP_SHARED_COUNT={int(bool(shared_count))}"]
    patched = None
    if ps.blocks:
        cubin, patched = _patch_blocks(ps, function=function, arch=arch, src=src,
                                       workdir=workdir, extra=extra)
        with open(out, "wb") as f:
            f.write(cubin)
    else:
        with nvrtc_path.derived():                 # -include is nvcc's: "nvrtc" reads as auto
            cp = nvtools.compile_cubin(src, out, arch=arch, lineinfo=True, opt="-O3",
                                       extra=extra)
        if cp.returncode != 0:
            err = (cp.stderr or "").strip()
            tail = "\n".join(err.splitlines()[:12])
            raise KtimeError(
                probe_source.CODE,
                f"the probe build of '{function}' did not compile for {arch}: the "
                f"transformed source is {src} (compile it with the same flags to see "
                f"the rest).{_runtime_hint(err)} nvcc said:\n{tail}",
                {"function": function, "arch": arch, "source": src})
        with open(out, "rb") as f:
            cubin = f.read()
    record = {"arch": arch, "flags": list(nvcc_flags), "extra": extra,
              "source": src, "cubin_sha256": hashlib.sha256(cubin).hexdigest(),
              "sites": len(ps.sites),
              "symbol": probe_symbol_of(cubin, function), "cubin": out,
              "count_home": "shared" if shared_count else "global"}
    if patched is not None:
        record["patched"] = patched
    return cubin, ps, record


def _patch_blocks(ps, *, function: str, arch: str, src: str, workdir: str,
                  extra: List[str]) -> Tuple[bytes, dict]:
    """The probe build of a text that keeps ``__sass__`` blocks (D16): inline SASS compiles it with
    the probe's flags and patches the blocks of ``function``'s kernel -> ``(patched cubin,
    {warnings, unverified_schedule})``. The marked text nvcc compiles replaces ``src``, so its
    includes resolve as a plain probe build's do. A C++ kernel's symbol is known only once it is
    compiled, so a build that does not find the source name runs once more with the one symbol
    the cubin holds for it. A patcher refusal raises ``ktime_probe_source`` in its words."""
    from ..entries import resolve_among
    from ..inline_sass import driver              # imported here: a plain probe build never pays it
    from . import probe_source
    from .model import KtimeError
    text = ps.text.encode("latin-1")              # the transform decoded the source 1:1
    # the marked file is written under this label in this directory: src's own place
    kw = dict(arch=arch, workdir=workdir, file_label=os.path.basename(src), extra=list(extra),
              source_dir=os.path.dirname(src), report_mode_diff=False)
    r = driver.compile_and_patch(text, functions=[function], **kw)
    detail = r.detail or {}
    if not r.ok and detail.get("code") == "function_not_found":
        sym, _why = resolve_among((detail.get("detail") or {}).get("present") or [], function)
        if sym is not None:
            r = driver.compile_and_patch(text, functions=[sym], **kw)
    if not r.ok:
        reason = (r.reason or "").strip()
        raise KtimeError(
            probe_source.CODE,
            f"inline SASS refused the probe build of '{function}' for {arch} ({r.code}); a source "
            f"with __sass__ blocks builds through it.{_runtime_hint(reason)} Use the SASS-level "
            f"capture, or time a build without the blocks. inline SASS said:\n{reason}",
            {"function": function, "arch": arch, "source": src, "inline_sass_code": r.code})
    return r.cubin_b, {"warnings": list(r.warnings), "unverified_schedule": r.unverified_schedule,
                       "sched": dict(r.sched)}
