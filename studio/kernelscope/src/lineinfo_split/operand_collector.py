"""Operand-position-aware RF placement and bounded feasibility proofs.

Times are integer cycles in the consumer coordinate. The RF drawing adds its
stage offset separately. Visibility advances with encoded gaps and collector
backpressure; an instruction's first attempt is retained when its fit is retried.
No pipeline policy, architecture selection or opcode parsing lives here.
"""
from __future__ import annotations

import bisect
from typing import NamedTuple


class Operand(NamedTuple):
    register: int
    port: int
    bank: int
    read: bool = True


class Read(NamedTuple):
    row: int
    register: int
    bank: int
    ports: tuple[int, ...]
    cycle: int
    # None means this entry has no earlier consumer in the known region.
    release: int | None
    deadline: int
    visible4: int
    previous: tuple[int, ...]
    visible: int


class Placement(NamedTuple):
    row: int
    start: int
    consume: int
    visible: int
    visible4: int
    gap: int
    operands: tuple[Operand, ...]
    reads: tuple[Read, ...]


class Collector:
    """One straight-line warp's entries and RF ports.

    ``fit`` is pure. Pass the same ``start`` when another pipeline constraint
    moves ``minimum`` later, then commit the final placement once.
    """

    def __init__(self, banks: int = 2, lookahead: int = 2):
        if banks < 1 or lookahead < 1:
            raise ValueError("collector banks and lookahead must be positive")
        self.banks, self.lookahead = banks, lookahead
        self.frames: list[Placement] = []
        self.entries: dict[tuple[int, int], tuple[int, int]] = {}
        self.busy: list[dict[int, int]] = [{} for _ in range(banks)]
        self.cycles: list[list[int]] = [[] for _ in range(banks)]
        # each bank's reads as (cycle, index in reads), sorted
        self.order: list[list[tuple[int, int]]] = [[] for _ in range(banks)]
        self.reads: list[Read] = []
        self.groups: dict[tuple[Operand, ...], tuple] = {}

    def _visible(self, start: int, depth: int) -> int:
        n = len(self.frames)
        origin = self.frames[0].start if self.frames else start
        t = self.frames[n - depth].start if n >= depth else origin - depth + n
        if self.frames:
            previous = self.frames[-1]
            old = previous.visible4 if depth == 4 else previous.visible
            t = max(t, old + previous.gap)
        return t

    def _groups(self, operands):
        if operands in self.groups:
            return self.groups[operands]
        if any(o.port < 0 or not 0 <= o.bank < self.banks for o in operands):
            raise ValueError("unknown collector operand port or bank")
        values = {}
        for o in operands:
            key = o.port, o.bank
            if key in values and values[key] != o.register:
                raise ValueError("multiple values in one operand/bank entry require staged reads")
            values[key] = o.register
        groups = {}
        for o in operands:
            if o.read:
                groups.setdefault((o.bank, o.register), []).append(o.port)
        result = tuple((bank, reg, tuple(ports)) for (bank, reg), ports in groups.items())
        self.groups[operands] = result
        return result

    def fit(self, row: int, start: int, minimum: int, gap: int,
            operands: tuple[Operand, ...], *, earliest_read: int | None = None) -> Placement:
        if gap < 1 or minimum < start:
            raise ValueError("invalid collector issue gap or minimum")
        if self.frames and row <= self.frames[-1].row:
            raise ValueError("collector rows must advance; a placement commits once")
        visible, visible4 = self._visible(start, self.lookahead), self._visible(start, 4)
        jobs = []
        for bank, reg, ports in self._groups(operands):
            prior = [self.entries[p, bank] for p in ports if (p, bank) in self.entries]
            release = max((c + 1 for c, _ in prior), default=None)
            jobs.append((bank, reg, ports, release, tuple(r for _, r in prior)))
        # Every demand has the same consumer deadline. Greedily place each at
        # its first free cycle, then take the latest read as the consumer floor.
        # This is identical to retrying the whole placement at successive t.
        reserved = [set() for _ in range(self.banks)]
        placed = []
        t = minimum
        for bank, reg, ports, release, previous in jobs:
            c = max(visible, release) if release is not None else visible
            if earliest_read is not None:
                c = max(c, earliest_read)
            while c in self.busy[bank] or c in reserved[bank]:
                c += 1
            reserved[bank].add(c)
            placed.append((bank, reg, ports, c, release, previous))
            t = max(t, c)
        reads = tuple(Read(row, reg, bank, ports, c, release, t, visible4, previous, visible)
                      for bank, reg, ports, c, release, previous in placed)
        return Placement(row, start, t, visible, visible4, gap, operands, reads)

    def commit(self, placement: Placement) -> None:
        if self.frames and placement.row <= self.frames[-1].row:
            raise ValueError("collector placement already committed or out of order")
        for r in placement.reads:
            if r.cycle in self.busy[r.bank]:
                raise ValueError("collector placement collides with a committed read")
        for r in placement.reads:
            self.busy[r.bank][r.cycle] = len(self.reads)
            bisect.insort(self.cycles[r.bank], r.cycle)
            bisect.insort(self.order[r.bank], (r.cycle, len(self.reads)))
            self.reads.append(r)
        for o in placement.operands:
            self.entries[o.port, o.bank] = placement.consume, placement.row
        self.frames.append(placement)

    def feasibility(self, placement: Placement, bank: int, *, horizon: int | None,
                    budget: int = 512, earliest_cycle: int | None = None) -> dict:
        """Can this bank meet ``start`` if old RF reads may be rearranged?

        Prior consumers stay at their modeled times. ``horizon=None`` removes
        visibility bounds, retaining entry releases; 4 tests the requested UI
        counterfactual. A failed exhaustive matching gives a Hall certificate.
        Exhausting the work budget returns unknown, never an unavoidable stall.
        ``earliest_cycle`` restricts a witness to a known history. A failure with
        that extra restriction cannot prove a stall under unlimited visibility.
        This method does not mutate the committed schedule.
        """
        if horizon not in (None, self.lookahead, 4) or not 0 <= bank < self.banks:
            raise ValueError("unsupported collector feasibility query")
        pending = [r for r in placement.reads if r.bank == bank]
        if not pending:
            return {"status": "feasible", "reads": []}
        old_count = len(self.reads)
        count = old_count + len(pending)
        overlay = {}
        steps = 0
        first_cycle = self.cycles[bank][0] if self.cycles[bank] else placement.start
        floor = first_cycle - count - 1

        def read_of(j):
            return self.reads[j] if j < old_count else pending[j - old_count]

        def bounds(j):
            r = read_of(j)
            lo = floor if r.release is None else r.release
            if horizon == 4:
                lo = max(lo, r.visible4)
            elif horizon is not None:
                lo = max(lo, r.visible)
            if earliest_cycle is not None:
                lo = max(lo, earliest_cycle)
            return lo, placement.start if j >= old_count else r.deadline

        def occupant(c):
            return overlay.get(c, self.busy[bank].get(c))

        def assign(j, seen_cycles, seen_jobs):
            nonlocal steps
            seen_jobs.add(j)
            lo, hi = bounds(j)
            for c in range(lo, hi + 1):
                if c in seen_cycles:
                    continue
                steps += 1
                if steps > budget:
                    raise OverflowError
                seen_cycles.add(c)
                old = occupant(c)
                if old is None or assign(old, seen_cycles, seen_jobs):
                    overlay[c] = j
                    return True
            return False

        try:
            pending_jobs = []
            if earliest_cycle is not None:
                # Restricting the horizon can invalidate an earlier placement.
                # Reassign those reads too; do not retain an out-of-bounds match.
                # They are this bank's reads before earliest_cycle, in commit order.
                order = self.order[bank]
                for j in sorted(j for _c, j in order[:bisect.bisect_left(order, (earliest_cycle,))]):
                    overlay[self.reads[j].cycle] = None
                    pending_jobs.append(j)
            pending_jobs.extend(range(old_count, count))
            for j in pending_jobs:
                cycles, jobs = set(), set()
                if not assign(j, cycles, jobs):
                    witness = [{"row": read_of(k).row, "register": read_of(k).register,
                                "ports": list(read_of(k).ports), "release": bounds(k)[0],
                                "deadline": bounds(k)[1], "previous": list(read_of(k).previous)}
                               for k in sorted(jobs)]
                    return {"status": "impossible", "required_reads": len(jobs),
                            "available_cycles": len(cycles), "cycles": sorted(cycles),
                            "demands": witness}
        except OverflowError:
            return {"status": "unknown", "reason": "collector feasibility budget exhausted"}
        chosen = [{"row": read_of(j).row, "register": read_of(j).register,
                   "cycle": c} for c, j in overlay.items() if j is not None]
        return {"status": "feasible", "reads": chosen}
