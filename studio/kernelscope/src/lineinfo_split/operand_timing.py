"""Shared RF timing walk for the bank analysis and integrated pipeline.

Legacy special reads keep their measured placement rule. Clean operand reads
retain their position and use the collector engine. Both paths share RF
reservations, and an unsupported predecessor cannot produce a hard proof.
"""
from __future__ import annotations

import bisect
import hashlib
import struct
import sys
import threading
from array import array
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

from . import bank_timing
from .operand_collector import Collector, Operand, Placement, Read


class LegacyPrefetch:
    """The shared law's prefetch1 rule placed inside the walk, for one warp alone
    (``bank_stall_hides`` on an arch whose bank model times the reads). A row issues at the first
    cycle, from the one the walk gives it, at which its reads fit by the bank model's own items
    (bankmodel.analyze ``prefetch``: reads per bank, the early cycle, late reads), and from the
    previous reading row's issue + gap + carry. Where only the banks bind, the walk's time is the
    bank model's; summing per-row marginal stalls instead charged every overlap twice. By default
    (several warps) a second one runs on the warp's own issue-slot clock (``_Walk._slot_hold``)."""

    def __init__(self, pf: dict, nb: int):
        self.nb, self.r, self.e, self.late, self.gap = nb, pf["r"], pf["e"], pf["late"], pf["gap"]
        self.early, self.loff = pf["early"], pf["late_offset"]
        self.of: Dict[int, List[int]] = {}
        for x, i in enumerate(pf["row"]):
            self.of.setdefault(i, []).append(x)
        self.start = frozenset(pf["start"])
        self.busy: List[List[int]] = [[] for _ in range(nb)]
        self.who: List[Dict[int, int]] = [{} for _ in range(nb)]
        self.nxt: Optional[int] = None
        # carry: the last item's overflow; slip: how much later than its first item's issue plus
        # the gaps an IMAD.WIDE's second item issued (both hold the next row back)
        self.carry, self.slip, self.last_row = 0, 0, -1

    def begin(self, i: int) -> None:
        if i in self.start:
            # a region the bank model times apart (a join, a branch target, an unknown row) starts
            # with no reads in flight, after the previous region's carry: its totals add the two
            self.busy = [[] for _ in range(self.nb)]
            self.who = [{} for _ in range(self.nb)]

    def _issue(self, x: int, tmin: int, busy):
        return bank_timing._p1_issue(tmin, x * self.nb, self.r, self.e, self.late, busy, self.nb,
                                     bank_timing.UNIT, self.early, self.loff, False)

    def fit(self, i: int, ti: int) -> Tuple[int, int]:
        """-> (the first cycle from ``ti`` at which row i's reads fit, the row whose reads held
        it or -1); nothing is placed."""
        u = bank_timing.UNIT
        tmin = ti * u if self.nxt is None else max(ti * u, self.nxt)
        x = self.of[i][0]
        t = self._issue(x, tmin, [list(b) for b in self.busy])[0]
        held = self._holder(x, t - u) if t > tmin else -1
        if held < 0 and t > ti * u:
            # held by the previous reading row's carry or slip alone
            held = self.last_row
        return -(-t // u), held

    def _holder(self, x: int, c: int) -> int:
        """The row of the latest read in a bank that alone keeps item x from issuing at tick
        ``c``, or -1."""
        nb, o, u = self.nb, x * self.nb, bank_timing.UNIT
        best = None
        for b in range(nb):
            if not (self.r[o + b] or self.late[o + b]) or not self.busy[b]:
                continue
            r, e, lt = [0] * nb, [0] * nb, [0] * nb
            r[b], e[b], lt[b] = self.r[o + b], self.e[o + b], self.late[o + b]
            if bank_timing._p1_try(c, 0, r, e, lt, self.busy, nb, u, self.early, self.loff,
                                   False) is not None:
                continue
            # the reads that can collide with the bank's cycles at c: up to its window's end
            # (one past it when a late read stretches it) or its late read
            top = max(1, (-self.early if e[b] else 0) + r[b]) + 1
            if lt[b]:
                top = max(top, self.loff) + 1
            s = max((s for s in self.busy[b] if s < c + top * u), default=None)
            if s is not None and (best is None or s > best[0]):
                best = (s, b)
        return self.who[best[1]].get(best[0], -1) if best else -1

    def place(self, i: int, ti: int) -> None:
        """Row i's reads at its issue cycle ``ti`` (an IMAD.WIDE's second half-row after its
        first's gap)."""
        u = bank_timing.UNIT
        t = nominal = ti * u
        xs = self.of[i]
        for k, x in enumerate(xs):
            before = [set(b) for b in self.busy]
            t, self.carry, _last, _pre = self._issue(x, t, self.busy)
            for b in range(self.nb):
                for s in set(self.busy[b]) - before[b]:
                    self.who[b][s] = i
            if k + 1 < len(xs):
                # the next item from this one's issue + gap + carry, as the bank model runs them
                nominal += self.gap[x]
                t += self.gap[x] + self.carry * u
        self.slip = t - nominal
        if any(self.r[x * self.nb:(x + 1) * self.nb] + self.late[x * self.nb:(x + 1) * self.nb]
               for x in self.of[i]):
            self.last_row = i

    def after(self, ti: int, gap: int) -> None:
        self.nxt = (ti + gap + self.carry) * bank_timing.UNIT + self.slip


class Prefetch(LegacyPrefetch):
    """Position-aware clean reads with explicit compatibility for special reads."""

    def __init__(self, pf: dict, nb: int, *, slot_clock: bool = False, proofs: bool = True):
        super().__init__(pf, nb)
        self.lookahead = pf.get("operand_lookahead", 0)
        self.operands = pf.get("operands", [])
        self.positioned = pf.get("positioned", [])
        self.rows = pf["row"]
        self.slot_clock = slot_clock
        self.collector = Collector(nb, self.lookahead) if self.lookahead else None
        self.attempts = {}
        self.known = set()
        self.trace = {}
        self.proofs = proofs
        self.cap_rows = set()
        self.no_early = set()
        self.last_placement = None
        self.pending = None
        self.operand_cache = {}
        self.fitted = None
        self.high_reads = [{} for _ in range(nb)]
        self.blocked_by_second = {}

    def begin(self, i: int) -> None:
        super().begin(i)
        if self.collector is not None and i in self.start:
            self.collector = Collector(self.nb, self.lookahead)
            self.attempts.clear()
            self.pending = None
        if i in self.start:
            self.high_reads = [{} for _ in range(self.nb)]

    def _positioned(self, i: int, t: int) -> bool:
        xs = self.of[i]
        return (self.collector is not None and len(xs) == 1
                and xs[0] < len(self.positioned) and self.positioned[xs[0]]
                and t % bank_timing.UNIT == 0
                and self.gap[xs[0]] % bank_timing.UNIT == 0)

    def _operands(self, x: int) -> tuple:
        capped = self.rows[x] in self.cap_rows
        key = x, capped
        if key in self.operand_cache:
            return self.operand_cache[key]
        kept = {}
        out = []
        for reg, port, read in self.operands[x]:
            b = reg % self.nb
            if read and capped:
                read = kept.setdefault(b, reg) == reg
            out.append(Operand(reg, port, b, bool(read)))
        result = tuple(out)
        self.operand_cache[key] = result
        return result

    def _issue(self, x: int, tmin: int, busy):
        # The legacy helper prunes in place. A staged instruction can place its
        # second pass ahead of the next row's first attempt, and clean rows can
        # look farther back. Keep the shared reservations; prune only this query.
        u = bank_timing.UNIT
        flags = x, self.rows[x] in self.cap_rows, self.rows[x] in self.no_early
        if busy is self.busy:
            f = self.fitted
            if f is not None and f[0] == (flags, tmin) and f[1] == tuple(map(tuple, busy)):
                # place at the whole cycle fit found, on the reads fit saw: the same reads, since
                # no read at or before tmin - (early + 1) cycles can touch the item's window,
                # the only reads the two searches see differently (a late read is no earlier than
                # the window: the law keeps late_offset in 0..4, bankmodel._overlap_rule)
                for b, new in enumerate(f[3]):
                    for cycle in new:
                        bisect.insort(busy[b], cycle)
                return f[2]
        seen = None if busy is self.busy else tuple(map(tuple, busy))
        low = tmin - (self.early + 1) * u
        window = [b[bisect.bisect_right(b, low):] for b in busy]
        before = [set(b) for b in window]
        result = bank_timing._p1_issue(tmin, x * self.nb, self.r, self.e, self.late, window, self.nb,
                                       u, self.early, self.loff, flags[1], flags[2])
        new = [sorted(set(window[b]) - before[b]) for b in range(self.nb)]
        for b in range(self.nb):
            for cycle in new[b]:
                bisect.insort(busy[b], cycle)
        if seen is not None and result[0] % u == 0:
            self.fitted = (flags, result[0]), seen, result, new
        return result

    def _plan(self, i: int, t: int):
        if self.pending is not None and self.pending[:2] == (i, t):
            return self.pending[2]
        x = self.of[i][0]
        start = self.attempts.setdefault(i, t)
        gap = 1 if self.slot_clock else self.gap[x] // bank_timing.UNIT
        p = self.collector.fit(x, start, t, gap, self._operands(x),
                               earliest_read=start if i in self.no_early else None)
        self.pending = i, t, p
        return p

    def fit(self, i: int, ti: int) -> Tuple[int, int]:
        u = bank_timing.UNIT
        # Prune the compatibility window at the first pass, never at a wide
        # instruction's later pass. The collector keeps the full proof ledger.
        low = (ti - self.early - 1) * u
        for b in range(self.nb):
            k = bisect.bisect_left(self.busy[b], low)
            if k:
                self.busy[b] = self.busy[b][k:]
                self.who[b] = {s: self.who[b].get(s, -1) for s in self.busy[b]}
        tmin = ti * u if self.nxt is None else max(ti * u, self.nxt)
        self.attempts.setdefault(i, -(-tmin // u))
        if not self._positioned(i, tmin):
            result = super().fit(i, ti)
        else:
            p = self._plan(i, tmin // u)
            held = -1
            if p.consume > ti:
                held = self.last_row if p.consume == tmin // u else i
            result = p.consume, held
        if self.proofs and result[0] > ti:
            x = self.of[i][0]
            blocked = []
            for b in range(self.nb):
                r, e, late = [0] * self.nb, [0] * self.nb, [0] * self.nb
                r[b], e[b], late[b] = self.r[x*self.nb+b], self.e[x*self.nb+b], self.late[x*self.nb+b]
                if bank_timing._p1_try(tmin, 0, r, e, late, self.busy, self.nb, u,
                                       self.early, self.loff, False) is not None:
                    continue
                for cycle, (owner, reg) in self.high_reads[b].items():
                    if tmin - self.early*u <= cycle <= tmin + max(1, r[b]-1)*u:
                        blocked.append({"row": owner, "reg": "R%d" % reg, "bank": b})
            if blocked:
                self.blocked_by_second[i] = blocked
        return result

    def _proof(self, p: Placement, bank: int, horizon) -> dict:
        answer = self.collector.feasibility(p, bank, horizon=horizon)
        first = self.collector.frames[0].start if self.collector.frames else p.start
        if answer["status"] == "feasible" and any(r["cycle"] < first for r in answer["reads"]):
            # An unconstrained matching can choose a cycle before this listing.
            # Find a witness within the known history before claiming very red.
            bounded = self.collector.feasibility(p, bank, horizon=horizon, earliest_cycle=first)
            if bounded["status"] != "feasible":
                return {"status": "unknown", "reason": "no feasible witness within the known region"}
            answer = bounded
        if answer["status"] == "impossible":
            if any(d["register"] < 0 or any(x not in self.known for x in d["previous"])
                   for d in answer["demands"]):
                return {"status": "unknown", "reason": "a special read constrains the entry history"}
            for demand in answer["demands"]:
                demand["row"] = self.rows[demand["row"]]
                demand["previous"] = [self.rows[x] for x in demand["previous"]]
        elif answer["status"] == "feasible":
            if any(r["register"] < 0 or (r["row"] != p.row and r["row"] not in self.known)
                   for r in answer["reads"]):
                return {"status": "unknown", "reason": "an earlier special read would have to move"}
            for read in answer["reads"]:
                read["row"] = self.rows[read["row"]]
        return answer

    def place(self, i: int, ti: int) -> None:
        u = bank_timing.UNIT
        if not self._positioned(i, ti * u):
            before = [set(b) for b in self.busy]
            super().place(i, ti)
            self._compatibility(i, ti, before)
            if self.proofs:
                blocked = self.blocked_by_second.pop(i, None)
                if blocked:
                    self.trace.setdefault(i, {"mode": "legacy"})["blocked_by_second"] = blocked
                if len(self.of[i]) > 1 and self.of[i][-1] < len(self.operands):
                    x = self.of[i][-1]
                    for b in range(self.nb):
                        regs = [reg for reg, _port, read in self.operands[x] if read and reg % self.nb == b]
                        cycles = sorted(s for s in self.busy[b] if s not in before[b] and s >= (ti+2)*u)
                        for cycle, reg in zip(cycles, regs):
                            self.high_reads[b][cycle] = i, reg
                low = (ti-self.early-1)*u
                for b in range(self.nb):
                    self.high_reads[b] = {s: value for s, value in self.high_reads[b].items() if s >= low}
            return
        p = self._plan(i, ti)
        if p.consume != ti:
            raise ValueError("collector placement moved after the pipeline committed its issue")
        proofs = {}
        for b in range(self.nb):
            if self.proofs and sum(r.bank == b for r in p.reads) > 1:
                # The bank's colour asks the visibility-limited proofs only when an unbounded
                # placement exists (pipebank.columns), so they are made only then
                unbounded = self._proof(p, b, None)
                proofs[b] = {"current": self._proof(p, b, self.lookahead),
                             "four": self._proof(p, b, 4),
                             "unbounded": unbounded} if unbounded["status"] == "feasible" else \
                    {"unbounded": unbounded}
        if self.proofs:
            self.trace[i] = {"mode": "operand_entries", "start": p.start, "consume": p.consume,
                         "visible": p.visible, "visible4": p.visible4, "proofs": proofs,
                         "reads": [{"register": r.register, "ports": list(r.ports), "bank": r.bank,
                                    "cycle": r.cycle + 1, "need": r.deadline + 1,
                                    "release": None if r.release is None else r.release + 1,
                                    "previous": [self.rows[x] for x in r.previous]} for r in p.reads]}
            blocked = self.blocked_by_second.pop(i, None)
            if blocked:
                self.trace[i]["blocked_by_second"] = blocked
        self.collector.commit(p)
        self.last_placement = p
        if self.proofs:
            self.known.add(self.of[i][0])
        self.carry, self.slip = 0, 0
        for r in p.reads:
            physical = (r.cycle + 1) * u
            bisect.insort(self.busy[r.bank], physical)
            self.who[r.bank][physical] = i
        if p.reads:
            self.last_row = i

    def _compatibility(self, i: int, ti: int, before) -> None:
        """Keep special-read reservations and entry use visible to later clean rows.

        The old rule does not identify which register owns each RF transaction.
        Preserve that uncertainty instead of manufacturing a maximum-red proof.
        """
        self.last_placement = None
        c = self.collector
        if c is None:
            return
        u = bank_timing.UNIT
        xs = self.of[i]
        if any(s % u for b in self.busy for s in b) or any(self.gap[x] % u for x in xs):
            self.collector = Collector(self.nb, self.lookahead)
            self.trace[i] = {"mode": "legacy", "reason": "fractional timing has no operand placement proof"}
            return
        x = xs[-1]
        # This path specifies reads relative to the final issue, not an earlier
        # positioned-demand arrival. Do not carry an arbitrarily old visibility
        # through it. In consumer coordinates its earliest window is ti-early-1.
        # In particular, the measured MUFU/POPC/I2F transitions need this bound.
        floor = ti - self.early - 1
        visible4 = max(floor, c._visible(self.attempts.get(i, ti), 4))
        visible = max(floor, c._visible(self.attempts.get(i, ti), self.lookahead))
        reads = tuple(Read(x, -1, b, (), s // u - 1, None, max(ti, s // u - 1), visible4, (), visible)
                      for b in range(self.nb) for s in sorted(set(self.busy[b]) - before[b]))
        uses = {}
        for item in xs:
            if item < len(self.operands):
                for o in self._operands(item):
                    uses[o.port, o.bank] = Operand(o.register, o.port, o.bank, False)
        consume = max([ti] + [r.deadline for r in reads])
        gap = 1 if self.slot_clock else self.gap[x] // u
        p = Placement(x, self.attempts.get(i, ti), consume, visible,
                      visible4, gap, tuple(uses.values()), reads)
        c.commit(p)
        if self.proofs:
            self.trace[i] = {"mode": "legacy", "reason": "the operand entries do not provide a placement proof for these reads"}


def _renamed(operands, banks: int, names: dict) -> tuple:
    """A row's operands with each register renamed by first appearance in the row, keeping its
    bank. A transition reads a register only through its bank and whether it equals another
    operand's, so rows that differ only in register numbers share their transitions."""
    out = []
    for reg, port, read in operands:
        c = names.get(reg)
        if c is None:
            b = reg % banks
            c = names[reg] = b + banks * sum(1 for v in names.values() if v % banks == b)
        out.append((c, port, read))
    return tuple(out)


class _Transitions:
    """Memoize timing transitions, retaining separate collector and legacy RF state.

    A marginal replay needs timings, not register identities from earlier rows or
    proof witnesses. Normalize the bounded state to the next row's nominal cycle.
    Identical row shapes then share the exact same Prefetch transition, including
    special reads. The integrated pipeline still keeps its complete proof ledger.

    A state is the whole normalized Prefetch state, so two runs rejoin only when all of it
    matches. A transition reads only its live part (:func:`_step`), so it is kept by that
    part in a process-wide table (:class:`_Steps`), and the parts no later row reads (the
    carry, the slip, each frame's consumption and an older frame's visibility) are carried
    alongside by :func:`_compose`.
    """

    def __init__(self, pf, banks):
        self.law = law = (banks, bank_timing.UNIT, pf["early"], pf["late_offset"],
                          pf["operand_lookahead"])
        if not 1 <= law[4] <= 4 or law[3] < -law[2]:
            # what the law file allows (bankmodel._overlap_rule): the state keeps four frames,
            # and a late read no earlier than the early window is what lets a special read
            # take its fitted reads (_step)
            raise ValueError("operand collection timing needs operand_lookahead 1..4 and a "
                             "late read no earlier than the early window")
        self.steps = _steps(law)
        self.states = [None]
        self.ids = {None: 0}
        self.cache = {}
        self.shapes = {}
        self.inputs = []
        self.row_shape = {}
        by_row = {}
        for x, row in enumerate(pf["row"]):
            by_row.setdefault(row, []).append(x)
        for row, xs in by_row.items():
            names = {}
            shape = tuple((tuple(pf["r"][x*banks:(x+1)*banks]),
                           tuple(pf["e"][x*banks:(x+1)*banks]),
                           tuple(pf["late"][x*banks:(x+1)*banks]), pf["gap"][x],
                           _renamed(pf["operands"][x], banks, names), pf["positioned"][x])
                          for x in xs)
            key = shape, row in pf["start"]
            if key not in self.shapes:
                self.shapes[key] = len(self.inputs)
                self.inputs.append(key)
            self.row_shape[row] = self.shapes[key]

    def step(self, state, row, cap=False, no_early=False):
        shape = self.row_shape[row]
        key = state, shape, cap, no_early
        result = self.cache.get(key)
        if result is not None:
            return result
        old = self.states[state]
        move = self.steps.get(None if old is None else old[0], self.inputs[shape], cap, no_early)
        nxt = _compose(old, move)
        number = self.ids.get(nxt)
        if number is None:
            number = len(self.states)
            self.ids[nxt] = number
            self.states.append(nxt)
        result = number, move[1], move[2], move[3], move
        self.cache[key] = result
        return result

    def meet(self, state: int, main, moves, k: int, stop: int):
        """-> the first row index after k at which a replay whose live state equals the real
        run's at row index k (``state``) equals it whole, or None when none before ``stop``.
        ``main`` and ``moves`` are the real run's states and moves by row index. Each later move
        is the real run's own (the same live state, shape and flags), so the live part, the
        carry and the slip match, and only the frames can still differ: they follow the same
        moves from the replay's own."""
        frames = self.states[state][3]
        for j in range(k + 1, stop):
            frames = _frames(frames, moves[j])
            if frames == self.states[main[j]][3]:
                return j
        return None

    def tail(self, state):
        if not state:
            return 0
        live = self.states[state][0]
        return live[0] if type(live) is tuple else struct.unpack_from("q", live)[0]


class _Steps:
    """Transitions by (live state, row shape, cap, no early read), for one law. Each answer is
    :func:`_step`'s, a pure function of its key, so a hit never depends on what ran before.
    Bounded by two generations of at most ``cap`` entries each: a hit in the older moves to
    the newer, and a full newer one becomes the older."""

    def __init__(self, law: tuple, cap: int):
        self.law, self.cap = law, cap
        self.new: dict = {}
        self.old: dict = {}
        self.groups: dict = {}
        self.lock = threading.Lock()

    def get(self, live, shape, cap, no_early):
        key = live, shape, cap, no_early
        move = self.new.get(key)
        if move is None:
            move = self.old.get(key)
            if move is None:
                items, start = shape
                move = _step(self.law, live, items, start, cap, no_early, self.groups)
            with self.lock:
                if len(self.new) >= self.cap:
                    self.old, self.new = self.new, {}
                    if len(self.groups) > self.cap:
                        self.groups = {}
                self.new[key] = move
        return move


#: transitions kept per generation; an entry holds about 0.7 KB (a 16k-row listing keeps 35k,
#: 24 MB), so the two generations stay under 45 MB. Only the newest law's table is kept.
STEPS_CAP = 32_000
_STEPS: Dict[tuple, _Steps] = {}
_STEPS_LOCK = threading.Lock()


def _steps(law: tuple) -> _Steps:
    with _STEPS_LOCK:
        s = _STEPS.get(law)
        if s is None:
            s = _Steps(law, STEPS_CAP)
            _STEPS.clear()
            _STEPS[law] = s
        return s


def _visible(starts, last, start: int, depth: int) -> int:
    """Collector._visible from the last ``depth`` frames' starts (all of them when fewer) and
    the last frame's ``(visibility, gap)``; ``depth`` 4 reads its four-instruction visibility,
    the middle of ``(visible, visible4, gap)``."""
    n = len(starts)
    t = starts[0] if n >= depth else (starts[0] if n else start) - depth + n
    if last is not None:
        t = max(t, last[-2] + last[-1])
    return t


def _jobs(operands, banks: int, groups: dict):
    """Collector._groups of an item's (register, port, bank, read) operands."""
    result = groups.get(operands)
    if result is not None:
        return result
    if any(port < 0 or not 0 <= bank < banks for _reg, port, bank, _read in operands):
        raise ValueError("unknown collector operand port or bank")
    values = {}
    for reg, port, bank, _read in operands:
        if values.setdefault((port, bank), reg) != reg:
            raise ValueError("multiple values in one operand/bank entry require staged reads")
    out = {}
    for reg, port, bank, read in operands:
        if read:
            out.setdefault((bank, reg), []).append(port)
    result = groups[operands] = tuple((bank, reg, tuple(ports))
                                      for (bank, reg), ports in out.items())
    return result


def _operands_of(operands, banks: int, cap: bool) -> tuple:
    """Prefetch._operands: one read per bank when capped."""
    kept = {}
    out = []
    for reg, port, read in operands:
        b = reg % banks
        if read and cap:
            read = kept.setdefault(b, reg) == reg
        out.append((reg, port, b, bool(read)))
    return tuple(out)


#: what a row does to the collector's frames (:func:`_compose`)
_APPEND, _RESTART, _CLEAR = 0, 1, 2


def _step(law, live, items, start, cap, no_early, groups):
    """One row of :class:`Prefetch` (proofs off) from a live state: restore, ``begin``, ``fit``,
    ``place``, ``after`` and normalize to the next row's nominal cycle.

    ``items`` are the row's ``(r, e, late, gap, operands, positioned)``. A live state is
    ``(nxt, starts, last, entries, reads, busy)``: the next issue in ticks, the last
    ``lookahead`` frames' starts, the last frame's ``(visible, gap)`` (``(visible, visible4,
    gap)`` when the lookahead is 4), entries by ``(port, bank)`` at their consumer's cycle, the
    collector's RF read cycles and the special reads' port ticks, each as :class:`Prefetch`
    keeps them. -> (next live state, issue cycle, next nominal cycle, slip, carry, frame
    change, the new frame's start, consumption and visibility, its gap, the floor of a special
    read's visibility or None)."""
    nb, u, early, loff, look = law
    if live is None:
        nxt, starts, last, entries = None, (), None, {}
        cycles = [[] for _ in range(nb)]
        busy = [[] for _ in range(nb)]
    else:
        nxt, starts, last, entries, cycles, busy = _unpack(live, nb)
    if start:
        # begin: a region start drops the reads in flight and the collector's history
        busy = [[] for _ in range(nb)]
        starts, last, entries = (), None, {}
        cycles = [[] for _ in range(nb)]
    # fit
    low = -(early + 1) * u
    for b in range(nb):
        k = bisect.bisect_left(busy[b], low)
        if k:
            busy[b] = busy[b][k:]
    tmin = 0 if nxt is None else max(0, nxt)
    attempt = -(-tmin // u)
    first = items[0]
    placed = len(items) == 1 and first[5] and first[3] % u == 0
    gap1 = first[3] // u
    p = tf = None
    if placed and tmin % u == 0:
        p = _collect(starts, last, entries, cycles, nb, look, attempt, tmin // u, gap1,
                     _operands_of(first[4], nb, cap), attempt if no_early else None, groups)
        t = p[0]
    else:
        tf, carry, got = _issue(first, tmin, busy, nb, u, early, loff, cap, no_early)
        t = -(-tf // u)
    # place
    floor = None
    if placed:
        if p is None:
            p = _collect(starts, last, entries, cycles, nb, look, attempt, t, gap1,
                         _operands_of(first[4], nb, cap), attempt if no_early else None, groups)
            if p[0] != t:
                raise ValueError("collector placement moved after the pipeline committed its issue")
        consume, visible, visible4, reads, ops = p
        _commit(cycles, reads)
        for _reg, port, bank, _read in ops:
            entries[port, bank] = consume
        frame_gap, change = gap1, _RESTART if start else _APPEND
        carry, slip = 0, 0
        for bank, cycle in reads:
            bisect.insort(busy[bank], (cycle + 1) * u)
    else:
        new = [[] for _ in range(nb)]
        tt = nominal = t * u
        for k, item in enumerate(items):
            # A first item fitted at a whole cycle takes the same reads from it again: no read at
            # or before tt - (early + 1) cycles can touch its window, the only reads the two
            # searches see differently
            if k or tt != tf:
                tt, carry, got = _issue(item, tt, busy, nb, u, early, loff, cap, no_early)
            for b in range(nb):
                for cycle in got[b]:
                    bisect.insort(busy[b], cycle)
                    new[b].append(cycle)
            if k + 1 < len(items):
                nominal += item[3]
                tt += item[3] + carry * u
        slip = tt - nominal
        # Prefetch._compatibility: the special read's port use as an anonymous collector placement
        if any(s % u for b in busy for s in b) or any(item[3] % u for item in items):
            starts, last, entries = (), None, {}
            cycles = [[] for _ in range(nb)]
            change = _CLEAR
            consume = visible = visible4 = frame_gap = 0
        else:
            floor = t - early - 1
            visible4 = max(floor, _visible(starts, last, attempt, 4)) if look == 4 else 0
            visible = max(floor, _visible(starts, last, attempt, look))
            reads = [(b, s // u - 1) for b in range(nb) for s in sorted(new[b])]
            consume = max([t] + [max(t, c) for _b, c in reads])
            _commit(cycles, reads)
            for item in items:
                for reg, port, _read in item[4]:
                    entries[port, reg % nb] = consume
            frame_gap, change = items[-1][3] // u, _RESTART if start else _APPEND
    if change != _CLEAR:
        starts = (starts + (attempt,))[-look:]
        last = (visible, visible4, frame_gap) if look == 4 else (visible, frame_gap)
    # after, then the live state as seen from the next row's nominal cycle
    gap = sum(item[3] for item in items) // u
    nxt = (t + gap + carry) * u + slip
    base = t + gap
    vm1 = _visible(starts, last, max(base, -(-nxt // u)), look) - 1
    low = (base - early - 1) * u
    out = [nxt - base * u, len(starts)]
    out += [s - base for s in starts]
    if last is None:
        out.append(0)
    else:
        out.append(len(last))
        out += [v - base for v in last[:-1]]
        out.append(last[-1])
    out.append(len(entries))
    for (port, bank), at in sorted(entries.items()):
        out += (port, bank, (at if at > vm1 else vm1) - base)
    for cyc in cycles:
        k = bisect.bisect_right(cyc, vm1)
        out.append(len(cyc) - k)
        out += [c - base for c in cyc[k:]]
    bu = base * u
    for b in busy:
        k = bisect.bisect_left(b, low)
        out.append(len(b) - k)
        out += [s - bu for s in b[k:]]
    try:
        live = struct.pack(f"{len(out)}q", *out)
    except struct.error:
        # a value past 64 bits: the same numbers as a tuple, for this state and every equal one
        live = tuple(out)
    return live, t, base, slip, carry, change, attempt, consume, visible, frame_gap, floor


def _unpack(live: bytes, nb: int):
    """A live state packed by :func:`_step`: -> (nxt, starts, last, entries, cycles, busy), the
    last three as fresh dicts and lists."""
    v = live if type(live) is tuple else struct.unpack(f"{len(live) >> 3}q", live)
    k = v[1] + 2
    starts = v[2:k]
    n = v[k]
    last = v[k + 1:k + 1 + n] if n else None
    k += 1 + n
    n = v[k]
    entries = {(v[j], v[j + 1]): v[j + 2] for j in range(k + 1, k + 1 + 3 * n, 3)}
    k += 1 + 3 * n
    cycles = []
    for _ in range(nb):
        n = v[k]
        cycles.append(list(v[k + 1:k + 1 + n]))
        k += 1 + n
    busy = []
    for _ in range(nb):
        n = v[k]
        busy.append(list(v[k + 1:k + 1 + n]))
        k += 1 + n
    return v[0], starts, last, entries, cycles, busy


def _issue(item, tmin: int, busy, nb, u, early, loff, cap, no_early):
    """Prefetch._issue of one item without placing it: -> (issue tick, carry, the port ticks
    it takes per bank), as bank_timing._p1_issue finds them from ``tmin``."""
    lo = tmin - (early + 1) * u
    window = [b[bisect.bisect_right(b, lo):] for b in busy]
    r, e, late = item[0], item[1], item[2]
    for t in range(tmin, tmin + 64 * u, u):
        res = bank_timing._p1_try(t, 0, r, e, late, window, nb, u, early, loff, cap, no_early)
        if res is not None:
            return t, res[1], res[0]
    raise RuntimeError("bank model: an item found no issue cycle in 64")


def _commit(cycles, reads) -> None:
    """Collector.commit's RF reads: none may take a cycle an earlier read holds."""
    for bank, cycle in reads:
        if cycle in cycles[bank]:
            raise ValueError("collector placement collides with a committed read")
    for bank, cycle in reads:
        bisect.insort(cycles[bank], cycle)


def _collect(starts, last, entries, cycles, banks, look, start, minimum, gap, ops, earliest,
             groups):
    """Collector.fit: -> (consume, visible, visible4, [(bank, cycle)], operands); visible4 only
    when the lookahead is 4 (no transition reads it otherwise)."""
    if gap < 1 or minimum < start:
        raise ValueError("invalid collector issue gap or minimum")
    visible = _visible(starts, last, start, look)
    visible4 = visible if look == 4 else 0
    reserved = [[] for _ in range(banks)]
    reads = []
    t = minimum
    for bank, _reg, ports in _jobs(ops, banks, groups):
        prior = [entries[p, bank] for p in ports if (p, bank) in entries]
        c = max(visible, max(prior) + 1) if prior else visible
        if earliest is not None and earliest > c:
            c = earliest
        busy, mine = cycles[bank], reserved[bank]
        while c in busy or c in mine:
            c += 1
        mine.append(c)
        reads.append((bank, c))
        if c > t:
            t = c
    return t, visible, visible4, reads, ops


def _compose(state, move):
    """The whole normalized state after ``move`` (:func:`_step`'s answer) from ``state``:
    ``(live, carry, slip, frames)``, the live part packed by the move, the frames by
    :func:`_frames`."""
    return move[0], move[4], move[3], _frames(() if state is None else state[3], move)


def _frames(old, move):
    """The collector's frames (each ``(start, consume, visible, visible4, gap)``) after
    ``move`` from ``old``. A frame's four-instruction visibility comes from the frames before
    it, as Collector._visible gives it, so it can carry a difference past four rows."""
    _live, t, base, slip, carry, change, attempt, consume, visible, gap, floor = move
    if change == _CLEAR:
        return ()
    if change == _RESTART:
        old = ()
    n = len(old)
    v4 = old[n - 4][0] if n >= 4 else (old[0][0] if n else attempt) - 4 + n
    if n:
        v4 = max(v4, old[-1][3] + old[-1][4])
    if floor is not None and floor > v4:
        v4 = floor
    return tuple([(f[0] - base, f[1] - base, f[2] - base, f[3] - base, f[4])
                  for f in old[-3:]]) + \
        ((attempt - base, consume - base, visible - base, v4 - base, gap),)


def region(pf: dict, banks: int, blame: set[int], *, cap_all: bool = False,
           prefetch_cost: bool = False, edge=None):
    """Time a region and replay capped rows until their state rejoins the real run.

    Returns row waits, marginal row costs, total ticks, unresolved replay count,
    and the cost of forbidding each row's reads before its first attempt. Rows whose replay
    ran off the region's end with ``edge`` set join ``edge[1]``.

    An answer is kept by everything it reads, with rows counted from the region's first, so the
    same region after an edit elsewhere in the listing, or under another ``bank_stall_hides``,
    ``warps`` or ``mem_cycles``, is answered without running it again (:class:`_Regions`).
    """
    rows = list(dict.fromkeys(pf["row"]))
    base = rows[0] if rows else 0
    seen = set(rows)
    norm = dict(pf, row=[x - base for x in pf["row"]], start=[x - base for x in pf["start"]])
    # WALK and UNIT are constants a test may patch
    key = hashlib.sha256(repr((sorted(norm.items()), banks, sorted(m - base for m in blame if m in seen),
                               cap_all, prefetch_cost, edge is not None, bank_timing.WALK,
                               bank_timing.UNIT)).encode()).digest()
    hit = _REGIONS.get(key)
    if hit is None:
        out_edge = None if edge is None else (edge[0], [])
        answer = _region(pf, banks, blame, cap_all=cap_all, prefetch_cost=prefetch_cost,
                         edge=out_edge)
        _REGIONS.keep(key, answer, () if out_edge is None else out_edge[1], base)
        if out_edge is not None:
            edge[1].extend(out_edge[1])
        return answer
    return _REGIONS.answer(hit, base, edge)


class _Regions:
    """region() answers by a digest of everything they read, each held as int64 arrays with its
    rows counted from the region's first. Bounded to ``cap`` bytes of arrays, the oldest dropped
    first; an answer that does not fit int64 is not kept."""

    def __init__(self, cap: int):
        self.cap, self.size = cap, 0
        self.held: "OrderedDict[bytes, tuple]" = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key: bytes):
        with self.lock:
            hit = self.held.get(key)
            if hit is not None:
                self.held.move_to_end(key)
            return hit

    def keep(self, key: bytes, answer, edge_rows, base: int):
        waits, costs, total, unsettled, prefetch = answer
        try:
            parts = tuple(array("q", seq) for d in (waits, costs, prefetch)
                          for seq in ([k - base for k in d], list(d.values())))
            parts += (array("q", [r - base for r in edge_rows]),)
        except OverflowError:
            return
        # each array is its object and its buffer as the allocator takes them; 1 KB for the
        # entry's key, tuple and place in the table
        size = sum(map(_held, parts)) + 1024
        with self.lock:
            if size > self.cap or key in self.held:
                return
            self.held[key] = parts, total, unsettled, size
            self.size += size
            while self.size > self.cap:
                self.size -= self.held.popitem(last=False)[1][3]

    @staticmethod
    def answer(hit, base: int, edge):
        parts, total, unsettled, _size = hit
        waits, costs, prefetch = (dict(zip(map(base.__add__, parts[k]), parts[k + 1]))
                                  for k in (0, 2, 4))
        if edge is not None:
            edge[1].extend(map(base.__add__, parts[6]))
        return waits, costs, total, unsettled, prefetch


_ARRAY0 = sys.getsizeof(array("q"))


def _held(a: array) -> int:
    """At least the bytes an array holds: its object, and its buffer (all its capacity) rounded
    to 16 bytes with malloc's header, in whole 4 KiB pages from 64 KiB."""
    n = sys.getsizeof(a) - _ARRAY0
    buf = 0 if n <= 0 else (n + 16 + 4095) & ~4095 if n >= 1 << 16 else ((n + 15) & ~15) + 16
    return ((_ARRAY0 + 15) & ~15) + buf


#: bytes of region() answers kept: a 16k-row listing's three runs hold about 1.5 MB
REGIONS_BYTES = 32 << 20
_REGIONS = _Regions(REGIONS_BYTES)


def _region(pf: dict, banks: int, blame: set[int], *, cap_all: bool = False,
            prefetch_cost: bool = False, edge=None):
    """:func:`region`, run."""
    u = bank_timing.UNIT
    if any(g % u for g in pf["gap"]):
        raise ValueError("operand collection needs whole-cycle gaps")
    rows = list(dict.fromkeys(pf["row"]))
    if not rows:
        return {}, {}, 0, 0, {}
    transitions = _Transitions(pf, banks)
    snapshots, times, states, waits, order, moves = {}, {}, {}, {}, [], []
    state, base = 0, 0
    for row in rows:
        if row in blame:
            snapshots[row] = state, base
        state, dt, advance, slip, move = transitions.step(state, row, cap=cap_all)
        waits[row] = dt*u + slip
        base += advance
        times[row], states[row] = base, state
        order.append(state)
        moves.append(move)
    total = base*u + transitions.tail(state)
    costs, prefetch, unsettled = {}, {}, 0
    row_index = {row: k for k, row in enumerate(rows)}
    for row in sorted(blame):
        if row not in snapshots:
            continue
        for remove_early in ((False, True) if prefetch_cost else (False,)):
            state, base = snapshots[row]
            first = row_index[row]
            stop = min(len(rows), first + bank_timing.WALK)
            joined = settled = False
            for k in range(first, stop):
                at = rows[k]
                state, _, advance, _, _ = transitions.step(
                    state, at, cap=cap_all or (at == row and not remove_early),
                    no_early=at == row and remove_early)
                base += advance
                main = states[at]
                if state == main:
                    alt_total = total + (base-times[at])*u
                    joined = True
                    break
                if state and main and transitions.states[state][0] == transitions.states[main][0]:
                    # From here both runs advance alike, so the shift stays (base - times[at]),
                    # whether the whole states meet inside the walk or not
                    alt_total = total + (base-times[at])*u
                    joined = transitions.meet(state, order, moves, k, stop) is not None
                    settled = True
                    break
            if settled:
                if not joined:
                    if stop == len(rows):
                        if edge is not None:
                            edge[1].append(row)
                    else:
                        unsettled += 1
            elif not joined:
                if stop == len(rows):
                    alt_total = base*u + transitions.tail(state)
                    if edge is not None:
                        edge[1].append(row)
                else:
                    alt_total = total + (base-times[at])*u
                    unsettled += 1
            if remove_early:
                prefetch[row] = max(0, alt_total-total)
            else:
                costs[row] = max(0, total-alt_total)
    return waits, costs, total, unsettled, prefetch
