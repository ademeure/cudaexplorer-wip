"""Bank counts, placement proofs and collector fills for the SM Pipeline view.

Clean ported reads use the timing walk's committed operand placements. Green
requires a legal early read and known source readiness. Very red requires a
finite-window failure and a feasible relaxed placement. Maximum red requires an
entry/bank feasibility certificate even with visibility relaxed. Missing facts
and special forms without a placement proof remain yellow. Reuse colours retain
the reuse law's separate guarantees.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .bankmodel import (F_HALF, F_HIT, F_LATE, F_READ_ANYWAY, F_SECOND, NO_PORT,
                        PORT_NAMES)

#: colour classes per count cell, in rising order of concern (a row's class is the max)
CLASSES = ("none", "green_subtle", "green_subtle_guaranteed", "green_dark",
           "green_dark_guaranteed", "green_bank_free", "yellow", "very_red", "red")
C_NONE, C_GS, C_GSG, C_GD, C_GDG, C_GBF, C_YELLOW, C_VERY_RED, C_RED = range(len(CLASSES))
CLASS_INFO = [
    {"id": "none", "colour": None, "case": "no conflict, reuse removed nothing",
     "words": "one read or none in this bank per read cycle, and the reuse cache removed none"},
    {"id": "green_subtle", "colour": "green (subtle)", "case": "reuse removed a read, no conflict",
     "words": "the reuse cache served a read in this bank, but there was no "
              "conflict to remove; a deschedule between the entry's setter and this row "
              "can lose the entry (the read then comes from the file)"},
    {"id": "green_subtle_guaranteed", "colour": "green (subtle, brighter)",
     "case": "reuse removed a read, no conflict, guaranteed",
     "words": "as green_subtle, and the hit is guaranteed: every row from the entry's "
              "setter to this one has stall 1, no yield, no wait and no control row, and "
              "issues back to back, so the warp cannot be descheduled in between"},
    {"id": "green_dark", "colour": "dark green", "case": "reuse > 1 -> 1",
     "words": "the reuse cache brings this bank back to one read per cycle: the conflict "
              "is gone while the entry survives; a deschedule can lose it"},
    {"id": "green_dark_guaranteed", "colour": "dark green (brighter)",
     "case": "reuse > 1 -> 1, guaranteed",
     "words": "as green_dark, and the hit is guaranteed (fixed-latency stall-1 rows back to "
              "back from its setter, no yield, no wait, no control row)"},
    {"id": "green_bank_free", "colour": "green (prefetch hides the demand)",
     "case": "legal early operand reads",
     "words": "the modeled RF placement fits without this bank delaying collection. "
              "The operand entries and source values are available at the read cycles shown. "
              "Reads can occur several instructions earlier; the immediately preceding row "
              "does not have to leave the bank free"},
    {"id": "yellow", "colour": "yellow", "case": "conflict",
     "words": "the bank needs multiple reads, but the available timing, entry or source-value "
              "information does not prove whether they can be hidden. An unsupported "
              "placement or uncertain history is not proof of an unavoidable stall"},
    {"id": "very_red", "colour": "very red", "case": "finite visibility prevents prefetch",
     "words": "this bank delays collection within the modeled visibility window. "
              "A legal earlier placement exists when visibility is relaxed. The tooltip "
              "also reports whether four-instruction visibility would suffice"},
    {"id": "red", "colour": "maximum red", "case": "entry occupancy makes the delay unavoidable",
     "words": "even after instruction visibility is relaxed and earlier reads may be "
              "rearranged, the entry-release and bank-capacity constraints cannot meet "
              "the original collection time. The tooltip gives the conflicting demands "
              "and available cycles in this modeled history"},
]

WHY = {
    "second_half": "an earlier IMAD.WIDE's second half-row still occupies this bank",
    "collector_prefetch": "operand-position-aware placement hides this bank's demand",
    "collector_horizon": "the visibility limit blocks a read that could legally occur earlier",
    "collector_entries": "entry releases require more RF reads than the available bank cycles",
    "collector_unknown": "the operand collection history or its source-value readiness is uncertain",
    "prior_none": "no previous row in this straight-line region (the first row, or a join / "
                  "branch target: the cycle before may belong to another path)",
    "prior_not_fixed": "the previous row is variable-latency",
    "prior_stall": "the previous row's stall is not 1",
    "bank_free": "the bank is free in the previous row's cycle and the extra register's value "
                 "is ready by then: the collector reads it in that cycle",
    "issue_prev_control": "the previous row is a control or synchronisation row, or the warp "
                          "switches lane group after it: the warp can leave there, so this row's "
                          "issue the cycle after is not certain",
    "issue_wait": "this row waits on a scoreboard (its wait mask, an unknown or too-early wait): "
                  "it can issue later than the cycle after the previous row",
    "issue_unit_unknown": "this row's unit was last taken for a time nobody measured: it can be "
                          "busy past the previous row's cycle",
    "issue_lower_here": "a lower bound or an estimate starts at this row (an unknown or estimated "
                        "release, an unmeasured switch, BREAK or convert at the previous row): "
                        "its issue relative to the previous row is not certain",
    "issue_unit_shift": "t is a lower bound inherited from earlier rows, and this row's unit was "
                        "last taken, for longer than the rows between must take, by a row before "
                        "one the walk held by a wait, a unit or a bank hold: in truth that row can "
                        "run closer, so the unit can still be busy",
    "issue_shift": "t is a lower bound inherited from earlier rows, and a row the walk held (a "
                   "wait, a unit or a bank hold) has, before it, a row that reads the register "
                   "file, cannot be settled or has no encoding, within 16 cycles once the rows "
                   "run as close as they can: the bank's previous cycle is not proven free",
    "ready_shift": "t is a lower bound inherited from earlier rows, and the register's writer "
                   "comes before a row the walk held (a wait, a unit, a bank hold): in truth it "
                   "can run closer, so its result is not proven ready by the previous cycle",
    "not_back_to_back": "this row does not issue the cycle after the previous row (yield gap, "
                        "a wait, a unit or the collectors held it)",
    "too_many": "more than one extra read in this bank: the previous row's cycle takes one",
    "outside_law": "the reuse law does not model this form's reads (its ports, or a re-read the "
                   "arch's bank law counts): which register is the extra one is not known",
    "unknown_row": "a fixed row within the last 16 cycles has reads the bank model cannot "
                   "settle, or a row there has no encoding: which bank slots (and collectors) "
                   "their reads take is not known",
    "hit_or_repeat": "the bank has a reuse hit or a register named twice (the reuse law gives "
                     "such a bank no early cycle)",
    "prev_reads_bank": "the previous row reads this bank in its own cycle: the slot is taken",
    "bank_busy_earlier": "an earlier row's read of this bank still takes the previous cycle (a "
                         "conflict backlog, one read per bank per cycle)",
    "no_collector": "the bank is free, but both operand collectors are held in the previous "
                    "cycle: no collector can take the read",
    "pending_write": "the register's value is not ready by the previous cycle (its writer's "
                     "result lands later)",
    "readiness_unknown": "the register's writer has no measured release: its readiness is unknown",
    "written_later": "no writer before this row, but the listing writes the register later "
                     "(a loop-carried value may still be in flight)",
    "guaranteed": "fixed-latency stall-1 rows back to back from the setter, no yield, no wait, "
                  "no control row",
    "g_setter_unknown": "the entry's setter is not known",
    "g_no_encoding": "a row between has no encoding",
    "g_stall": "a row between has a stall other than 1",
    "g_yield": "a row between has the yield bit",
    "g_wait": "a row between (or this row) waits on a scoreboard",
    "g_control": "a row between is a control or synchronisation row",
    "g_variable": "a row between is variable-latency (or has no timing law): it can stall on its "
                  "unit or queue and the warp be descheduled",
    "g_gap": "the walk issues a row between more than one cycle after the one before it",
    "g_t_uncertain": "this row's issue cycle is a lower bound or rests on an estimate",
    "unknown": "the bank model cannot settle this row's reads",
}
WHY_IDS = tuple(WHY)
_W = {k: j for j, k in enumerate(WHY_IDS)}

#: roots that may deschedule the warp (a guaranteed hit has none between)
DESCHED = frozenset({"BAR", "BSSY", "BSYNC", "WARPSYNC", "DEPBAR", "NANOSLEEP", "YIELD",
                     "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "RET", "EXIT",
                     "KILL", "BPT", "BREAK", "ERRBAR", "MEMBAR", "WARPGROUP", "ACQBULK",
                     "SYNCS", "USYNCS", "UCGABAR_ARV", "UCGABAR_WAIT",
                     "CGAERRBAR"})

#: cycles an unsettled row's reads may still take slots or a collector (HMMA's ten reads plus
#: queue depth)
UNKNOWN_REACH = 16

S_NONE, S_FILE, S_HIT, S_ANYWAY = 0, 1, 2, 3


class RowReads:
    """One row's register-file reads: ``c0``/``c1`` after reuse per read cycle ``{reg: slots}``,
    ``b0``/``b1`` before; ``hits`` ``[(reg, port, set_row, second)]``; ``law`` the bank model's
    per-bank counts where it times the reads (the low half-row for IMAD.WIDE);
    ``outside``: no per-read detail, every marked GPR stands in."""
    __slots__ = ("c0", "c1", "b0", "b1", "hits", "nb", "merge3", "law", "unknown",
                 "anyway", "outside", "wide", "addend_half", "addend_before", "half_hits")

    def __init__(self, nb: int, merge3: bool):
        self.c0: Dict[int, int] = {}
        self.c1: Dict[int, int] = {}
        self.b0: Dict[int, int] = {}
        self.b1: Dict[int, int] = {}
        self.hits: List[Tuple[int, int, int, bool]] = []
        self.nb, self.merge3 = nb, merge3
        self.law: Optional[Tuple[List[int], List[int]]] = None
        self.unknown: Optional[str] = None
        self.anyway: set = set()
        self.outside = False
        self.wide = False
        self.addend_half = set()
        self.addend_before = set()
        self.half_hits = set()

    def _n(self, slots: int) -> int:
        return 2 if (self.merge3 and slots >= 3) else 1

    def per_bank(self, d: Dict[int, int]) -> List[int]:
        out = [0] * self.nb
        for reg, k in d.items():
            if self.wide and (d is self.c1 or d is self.b1):
                reads = k
            elif self.wide and reg in (self.addend_before if d is self.b0 else self.addend_half):
                reads = 1 + (self._n(k - 1) if k > 1 else 0)
            else:
                reads = self._n(k)
            out[reg % self.nb] += reads
        return out

    def counts(self) -> Tuple[List[int], List[int], List[int], List[int]]:
        """(after, before, peak after, peak before) per bank."""
        a0, a1 = self.per_bank(self.c0), self.per_bank(self.c1)
        p0, p1 = self.per_bank(self.b0), self.per_bank(self.b1)
        after = [a0[b] + a1[b] for b in range(self.nb)]
        before = [p0[b] + p1[b] for b in range(self.nb)]
        pa = [max(a0[b], a1[b]) for b in range(self.nb)]
        pb = [max(p0[b], p1[b]) for b in range(self.nb)]
        if self.law is not None:
            after, before = list(self.law[0]), list(self.law[1])
            pa, pb = (a0, p0) if self.wide else (list(after), list(before))
        return after, before, pa, pb

    def reads_file(self) -> bool:
        return bool(self.c0 or self.c1) if self.law is None else sum(self.law[0]) > 0

    def placement(self) -> List[Tuple[int, int, int]]:
        out = []
        halves = ((0, self.c0),) if self.wide else ((0, self.c0), (1, self.c1))
        for cyc, d in halves:
            for reg in d:
                out.append((reg % self.nb, cyc, reg))
        return out


def row_reads(bank: dict, i: int, rd_set, parity: bool, wide: bool = False) -> Optional[RowReads]:
    """Row ``i``'s reads from the bank reply, or None. ``rd_set``: GPRs the row's -plr marks
    read (a port read counts only when marked). ``parity``: the view owns read timing (C.hi in
    cycle 1, each register once); else the bank law's counts stand. ``wide``: the row is an
    IMAD.WIDE, which a law with ``split_wide`` reads as two half-rows."""
    kinds = bank.get("kind") or ()
    if i >= len(kinds):
        return None
    kd = kinds[i]
    nb = bank.get("banks", 2)
    merge3 = (bank.get("law") or {}).get("merge") == "triple_twice"
    rr = RowReads(nb, merge3)
    rr.wide = wide and not parity and bool((bank.get("law") or {}).get("split_wide"))
    if kd == 3:
        why, reasons = bank.get("why") or (), bank.get("reasons") or ()
        k = why[i] if i < len(why) else -1
        rr.unknown = reasons[k] if isinstance(k, int) and 0 <= k < len(reasons) else "unknown"
        return rr
    if kd == 0:
        return None
    reads = bank.get("reads") or ()
    o = 2 * nb * i
    at, ops, hset = bank.get("at"), bank.get("ops") or (), bank.get("hset")
    if kd == 2 or not isinstance(at, list):
        # outside the law: the model's per-bank counts, every marked GPR a file read
        rr.outside = True
        for reg in sorted(rd_set):
            rr.c0[reg] = rr.c0.get(reg, 0) + 1
            rr.b0[reg] = rr.b0.get(reg, 0) + 1
        if kd == 2:
            rr.law = (list(reads[o:o + nb]), list(reads[o:o + nb]))
        else:
            rr.law = (list(reads[o:o + nb]), list(reads[o + nb:o + 2 * nb]))
        if len(rr.law[0]) != nb or not sum(rr.law[1]):
            return None
        return rr
    if i + 1 >= len(at):
        return None
    for x in range(at[i], at[i + 1]):
        reg, port, fl = ops[3 * x], ops[3 * x + 1], ops[3 * x + 2]
        if fl & F_LATE:
            continue                      # an XU form's late read: not a fixed row's
        second = bool(fl & F_SECOND) and (parity or rr.wide)
        if port != NO_PORT and not (fl & F_SECOND) and reg not in rd_set \
                and not (rr.wide and fl & F_HALF):
            continue                      # the bank model counts a port read only when marked
        bd, cd = (rr.b1, rr.c1) if second else (rr.b0, rr.c0)
        bd[reg] = bd.get(reg, 0) + 1
        if rr.wide and fl & F_HALF and not second:
            rr.addend_before.add(reg)
        if (fl & F_HIT) and not (fl & F_READ_ANYWAY):
            s = hset[x] if isinstance(hset, list) and x < len(hset) else -1
            rr.hits.append((reg, port, s, second))
            if rr.wide and fl & F_HALF:
                rr.half_hits.add((reg, port))
            continue
        if fl & F_HIT:
            rr.anyway.add(reg)
        cd[reg] = cd.get(reg, 0) + 1
        if rr.wide and fl & F_HALF and not second:
            rr.addend_half.add(reg)
    if parity:
        # a register already read in cycle 0 is no new read for C.hi
        for d0, d1 in ((rr.c0, rr.c1), (rr.b0, rr.b1)):
            for reg in [r for r in d1 if r in d0]:
                del d1[reg]
    else:
        rr.law = (list(reads[o:o + nb]), list(reads[o + nb:o + 2 * nb]))
    if not (rr.b0 or rr.b1 or rr.hits) and (rr.law is None or not sum(rr.law[1])):
        return None
    return rr


def place(rr: RowReads, tq: int, bank_free: List[int]) -> Tuple[int, Dict[int, int]]:
    """Place reads issued at queue cycle ``tq``, one per bank per cycle (C.hi from tq + 1);
    updates ``bank_free`` -> (reads end, {reg: read cycle})."""
    nb = rr.nb
    at: Dict[int, int] = {}
    done = tq
    nxt: List[Optional[int]] = [None] * nb
    if rr.law is not None:
        # per-bank counts only: they set the time, marked registers take the cycles in order
        for b in range(nb):
            k = rr.law[0][b]
            if k:
                nxt[b] = max(tq, bank_free[b])
        for b, _cyc, reg in rr.placement():
            if nxt[b] is not None:
                at.setdefault(reg, nxt[b] + sum(1 for r in at if r % nb == b))
        for b in range(nb):
            if nxt[b] is not None:
                nxt[b] += rr.law[0][b]
    else:
        for b, cyc, reg in rr.placement():
            s = nxt[b]
            if s is None:
                s = max(tq, bank_free[b])
            if cyc == 1 and s < tq + 1:
                s = tq + 1
            k = rr._n(rr.c1[reg] if cyc else rr.c0[reg])
            at[reg] = s
            nxt[b] = s + k
    for b in range(nb):
        if nxt[b] is not None:
            bank_free[b] = nxt[b]
            done = max(done, nxt[b])
    return done, at


class Shadow:
    """The display's own read placement (one read per bank per cycle from issue, crediting
    green_bank_free early reads), so each row sees what earlier rows left. Its clock is the
    walk's t, or the retired collector queue's where that kept code runs; the walk itself credits
    no early read."""
    __slots__ = ("busy", "done", "qk")

    def __init__(self, nb: int, qk: int):
        self.busy: List[Dict[int, int]] = [dict() for _ in range(nb)]   # cycle -> row reading
        self.done: List[Tuple[int, int]] = []                           # (row, reads end)
        self.qk = qk

    def free(self, b: int, c: int) -> bool:
        return c not in self.busy[b]

    def who(self, b: int, c: int) -> int:
        return self.busy[b].get(c, -1)

    def earliest(self, b: int, c: int) -> int:
        while c in self.busy[b]:
            c += 1
        return c

    def held(self, c: int) -> Tuple[int, int]:
        held, holder = 0, -1
        for row, d in reversed(self.done[-(self.qk + 2):]):
            if d > c:
                held += 1
                if holder < 0:
                    holder = row
        return held, holder

    def place(self, i: int, rr: "RowReads", tq: int, pre: Dict[int, int]
              ) -> Tuple[Dict[int, int], Dict[int, int]]:
        """Place row ``i``'s reads from ``tq`` (``pre``: bank -> register read the cycle before)
        -> ({reg: first read cycle}, {reg: last})."""
        at: Dict[int, int] = {}
        end: Dict[int, int] = {}
        last = tq
        for b, reg in pre.items():
            self.busy[b][tq - 1] = i
            at[reg] = end[reg] = tq - 1
        taken = dict(pre)
        if rr.law is not None:
            for b in range(len(self.busy)):
                c = tq
                for _ in range(rr.law[0][b] - (1 if b in pre else 0)):
                    c = self.earliest(b, c)
                    self.busy[b][c] = i
                    last = max(last, c + 1)
                    c += 1
            for b, _cyc, reg in rr.placement():
                at.setdefault(reg, tq)
                end.setdefault(reg, last - 1)
            self.done.append((i, last))
            return at, end
        for b, cyc, reg in rr.placement():
            k = rr._n(rr.c1[reg] if cyc else rr.c0[reg])
            if taken.get(b) == reg and cyc == 0:
                k -= 1
                del taken[b]
                if not k:
                    continue
            c = tq + cyc
            for _ in range(k):
                c = self.earliest(b, c)
                self.busy[b][c] = i
                at.setdefault(reg, c)
                end[reg] = c
                last = max(last, c + 1)
                c += 1
        self.done.append((i, last))
        lo = tq - 16
        for d in self.busy:
            if len(d) > 64:
                for c in [c for c in d if c < lo]:
                    del d[c]
        return at, end


class Issue:
    """Is row ``i``'s issue certain relative to the stall-1 row ``p`` before it ("S1 never
    deschedules" is about relative issue, not the absolute cycle)? ``walk`` carries the walk's
    ``bind``, unit holds (``uh``/``ufx``), unmeasured holders (``uus``/``wus``) and ``hides``.

    An inherited lower bound (F_LOWER / F_T_EST) does not block: later rows shift by some
    d >= 0 that only grows along back-to-back rows. A row the walk held by something else
    (``absorbing``) can soak up the shift, so earlier rows may run closer to p by up to their
    in-order distance; their holds, results and reads are checked against that minimum."""
    __slots__ = ("n", "t", "flags", "stall", "wait", "root_of", "bind", "uh", "ufx", "uus",
                 "wus", "bank_holds", "F_WAIT", "F_SWITCH", "B_GAP", "B_BANK", "F_INSN", "unc",
                 "C", "A", "P", "reads")

    def __init__(self, n, t, flags, stall, wait, root_of, walk, F_INSN, F_LOWER, F_T_EST,
                 queue: bool):
        self.n, self.t, self.flags, self.stall, self.wait, self.root_of = n, t, flags, stall, wait, root_of
        self.bind, self.uh, self.ufx = walk["bind"], walk["uh"], walk["ufx"]
        self.uus, self.wus = walk["uus"], walk["wus"]
        # bank holds are another row's time only where earlier rows' reads hold a row on the
        # walk's t: the queue, or one warp's prefetch1 reads
        self.bank_holds = bool(walk["hides"]) and (queue or bool(walk.get("prefetch")))
        self.F_WAIT, self.F_SWITCH = walk["F_WAIT"], walk["F_SWITCH"]
        self.B_GAP, self.B_BANK, self.F_INSN = walk["B_GAP"], walk["B_BANK"], F_INSN
        self.unc = F_LOWER | F_T_EST
        self.C = self.A = self.P = None
        self.reads = [False] * n

    def _gaplike(self, r: int) -> bool:
        b = self.bind[r]
        return b == self.B_GAP or (b == self.B_BANK and not self.bank_holds)

    def _gmin(self, prev: int, r: int) -> int:
        """Fewest cycles r can issue after prev: prev's stall (>= 1) or its hold on a unit r takes."""
        g = max(self.stall[prev], 1)
        if self.ufx[r] and self.uh[r]:
            for h, free in self.uh[r]:
                if h == prev:
                    g = max(g, free - self.t[prev])
        return g

    def _prep(self) -> None:
        """C: each encoded row's minimum in-order cycle; A: the last absorbing row at or before
        it (-1); P: the previous encoded row (-1)."""
        n, t, flags = self.n, self.t, self.flags
        C, A, P = [0] * n, [-1] * n, [-1] * n
        prev, last_a = -1, -1
        for r in range(n):
            if not flags[r] & self.F_INSN or t[r] < 0:
                C[r], A[r], P[r] = (C[prev] if prev >= 0 else 0), last_a, prev
                continue
            if prev >= 0:
                if self._gaplike(r):
                    C[r] = C[prev] + t[r] - t[prev]
                else:
                    g = self._gmin(prev, r)
                    C[r] = C[prev] + g
                    if t[r] - t[prev] > g:
                        last_a = r
            A[r], P[r] = last_a, prev
            prev = r
        self.C, self.A, self.P = C, A, P

    def check(self, i: int, p: int) -> Tuple[bool, str, int]:
        """Row i's own issue relative to p -> (certain, why, related row)."""
        t, flags = self.t, self.flags
        if t[p] < 0 or t[i] != t[p] + 1:
            return False, "not_back_to_back", p
        if self.root_of[p] in DESCHED or flags[p] & self.F_SWITCH:
            return False, "issue_prev_control", p
        if self.wait[i] or flags[i] & self.F_WAIT:
            return False, "issue_wait", self.wus[i]
        if self.uus[i] >= 0:
            return False, "issue_unit_unknown", self.uus[i]
        if flags[i] & ~flags[p] & self.unc:
            return False, "issue_lower_here", -1
        if flags[i] & self.unc:
            ok, h = self._units_ok(i)
            if not ok:
                return False, "issue_unit_shift", h
        return True, "", -1

    def _units_ok(self, i: int) -> Tuple[bool, int]:
        """Each unit hold i waited for is at or after the last absorbing row, or no longer than
        the in-order distance."""
        if not self.uh[i]:
            return True, -1
        if self.C is None:
            self._prep()
        C, a = self.C, self.A[i]
        for h, free in self.uh[i]:
            if 0 <= h < a and free - self.t[h] > C[i] - C[h]:
                return False, h
        return True, -1

    def placement_ok(self, i: int) -> Tuple[bool, int]:
        """With an inherited lower bound, a reading, unsettled or unencoded row before the last
        absorbing row must stay more than UNKNOWN_REACH cycles before row i at its in-order
        distance; an unencoded row sits, at worst, where the next encoded row does."""
        if not self.flags[i] & self.unc:
            return True, -1
        if self.C is None:
            self._prep()
        a = self.A[i]
        if a < 0:
            return True, -1
        C, flags, t = self.C, self.flags, self.t
        near = C[a]                    # the in-order cycle of the nearest encoded row after r
        for r in range(a - 1, -1, -1):
            enc = bool(flags[r] & self.F_INSN) and t[r] >= 0
            c = C[r] if enc else near
            if C[i] - c > UNKNOWN_REACH:
                if enc:
                    break
                continue
            if self.reads[r]:
                return False, r
            if enc:
                near = C[r]
        return True, -1

    def ready_ok(self, i, p, w, rdy, rd, rat, names, reg) -> bool:
        """A writer before the last absorbing row: its latency fits its in-order distance to p."""
        if not self.flags[i] & self.unc:
            return True
        if self.C is None:
            self._prep()
        if w < 0 or w >= self.A[i] or self.t[w] < 0:
            return True
        name = "R%d" % reg
        lat = max((rdy[k] - self.t[w] for k in range(rat[i], rat[i + 1])
                   if names[rd[k]] == name and rdy[k] >= 0), default=None)
        return lat is not None and lat <= self.C[p] - self.C[w]


def _gpr(name: str) -> Optional[int]:
    if isinstance(name, str) and len(name) > 1 and name[0] == "R" and name[1:].isdigit():
        return int(name[1:])
    return None


def columns(n: int, *, t, flags, stall, yld, wait, fixed, root_of, rrs, qt, qk: int,
            reset, names, rd, rat, wr, rdy, rdw, F_LOWER: int, F_T_EST: int,
            F_INSN: int, F_UNREACHABLE: int, walk: dict, written=None) -> dict:
    """The bank column's reply fields (docs/PIPELINE_VIEW.md): per row ``be``/``bo`` and
    ``be0``/``bo0`` (reads after/before reuse), ``bce``/``bco`` (class index), ``bwe``/``bwo``
    (why index), ``bcl`` (row class), ``bpv`` (previous row the S1 rule used), ``bru`` (reuse
    guaranteed 1/0, -1 none), ``btip`` (sparse tooltip facts) and ``btx``; aligned with ``rd``:
    ``cfc`` (read cycle), ``cfn`` (needed cycle), ``cfs`` (fill source). ``qt``: queue cycles,
    None without a collector model. ``written``: register columns the whole listing writes when
    ``n`` is a prefix (None: ``wr``'s)."""
    be, bo, be0, bo0 = [-1] * n, [-1] * n, [-1] * n, [-1] * n
    bfe, bfo = [-1] * n, [-1] * n
    bce, bco, bwe, bwo = [-1] * n, [-1] * n, [-1] * n, [-1] * n
    bcl, bpv, bru = [-1] * n, [-1] * n, [-1] * n
    btip: List[Optional[dict]] = [None] * n
    btx: List[Optional[str]] = [None] * n
    nrd = len(rd)
    cfc, cfn, cfs = [-1] * nrd, [-1] * nrd, [S_NONE] * nrd
    written = set(wr) if written is None else written
    prev_insn = -1
    rname = "R%d".__mod__
    bname = ("even", "odd")
    # the rows' own placement on the walk's t (the retired collector queue's where that kept code
    # runs): it only says whether a bank is free in the previous row's cycle
    sh = Shadow(2, qk) if qt is not None and qk > 0 else None
    occ = sh if sh is not None else Shadow(2, 0)
    clock = qt if sh is not None else t
    # the last fixed row the bank model could not settle: slots near it are not provable
    unk = [-1, -1]                           # (row, its clock cycle)
    iss = Issue(n, t, flags, stall, wait, root_of, walk, F_INSN, F_LOWER, F_T_EST, sh is not None)
    collection_trace = walk.get("operand_trace") or {}

    def collection_colour(i, bank, collection):
        if collection.get("mode") != "operand_entries" or rrs[i].outside:
            return C_YELLOW, "collector_unknown", {"status": "unknown", "reason": collection.get("reason", "outside the operand placement rule")}
        delta = t[i] - collection["consume"]
        reads = [r for r in collection["reads"] if r["bank"] == bank]
        previous = [p for r in reads for p in r["previous"]]
        proof = collection.get("proofs", {}).get(bank, {})
        previous += [p for d in proof.get("unbounded", {}).get("demands", []) for p in d["previous"]]
        first = min(previous, default=i)
        earliest = min((r["cycle"] - 1 + delta for r in reads), default=t[i])
        while first > 0 and t[first] > earliest:
            first -= 1
        if t[first] > earliest:
            return C_YELLOW, "collector_unknown", {"status": "unknown", "reason": "prefetch reaches before the known region"}
        # New uncertainty inside this history can change its spacing. A lower
        # bound inherited before it may shift the whole history without changing it.
        inherited = flags[first] & (F_LOWER | F_T_EST)
        if flags[i] & (F_LOWER | F_T_EST):
            ok, at = iss.placement_ok(i)
            if not ok:
                return C_YELLOW, "collector_unknown", {"status": "unknown", "reason": "an inherited timing shift can move earlier RF reads", "row": at}
        for at in range(first, i + 1):
            if (not flags[at] & F_INSN or wait[at] or flags[at] & (iss.F_WAIT | iss.F_SWITCH)
                    or root_of[at] in DESCHED or iss.uus[at] >= 0
                    or (at > first and reset[at])
                    or flags[at] & (F_LOWER | F_T_EST) & ~inherited):
                return C_YELLOW, "collector_unknown", {"status": "unknown", "reason": "uncertain issue history", "row": at}
            if flags[at] & (F_LOWER | F_T_EST) and not iss._units_ok(at)[0]:
                return C_YELLOW, "collector_unknown", {"status": "unknown", "reason": "an inherited timing shift can change a unit hold", "row": at}
            if not walk["hides"]:
                tr = collection_trace.get(at)
                if (stall[at] != 1 or yld[at] != 1 or not tr
                        or t[at] - tr.get("consume", t[at]) != delta):
                    return C_YELLOW, "collector_unknown", {"status": "unknown", "reason": "other warps may use the intervening RF cycles", "row": at}
        def ready(consumer, reg, cycle):
            ok, why, writer = _ready_by(consumer, reg, cycle, rat, rd, names, rdy, rdw, written)
            if ok and writer >= 0 and flags[consumer] & (F_LOWER | F_T_EST):
                if iss.C is None:
                    iss._prep()
                if writer < iss.A[consumer]:
                    # A hold can absorb an inherited shift and bring the writer
                    # closer. Check the minimum in-order distance to this read.
                    available = iss.C[consumer] - iss.C[writer] - (t[consumer] - cycle)
                    latency = max((rdy[k] - t[writer] for k in range(rat[consumer], rat[consumer + 1])
                                   if names[rd[k]] == f"R{reg}" and rdy[k] >= 0), default=None)
                    if latency is None or latency > available:
                        return False, "an inherited timing shift can move the source write", writer
            return ok, why, writer

        for r in reads:
            # Readiness uses the consumer coordinate; the RF drawing is one
            # cycle later. Do not turn a fixed-latency RAW hazard into a stall.
            ok, why, at = ready(i, r["register"], r["cycle"] - 1 + delta)
            if not ok:
                return C_YELLOW, "collector_unknown", {"status": "unknown", "reason": why, "row": at}
        if all(r["cycle"] <= collection["start"] + 1 for r in reads):
            return C_GBF, "collector_prefetch", {"status": "hidden"}
        unbounded = proof.get("unbounded", {})
        if unbounded.get("status") == "impossible":
            return C_RED, "collector_entries", {"status": "unavoidable", **proof}
        if unbounded.get("status") == "feasible":
            if proof.get("current", {}).get("status") != "impossible":
                return C_YELLOW, "collector_unknown", {"status": "unknown", "reason":
                    "the visibility limit alone does not prove this placement delay", **proof}
            for r in unbounded.get("reads", []):
                ok, why, at = ready(r["row"], r["register"], r["cycle"] + delta)
                if not ok:
                    return C_YELLOW, "collector_unknown", {"status": "unknown", "reason": why, "row": at}
            return C_VERY_RED, "collector_horizon", {"status": "visibility", **proof}
        return C_YELLOW, "collector_unknown", {"status": "unknown", "reason": unbounded.get("reason", "no feasibility proof")}

    def guaranteed(i: int, s: int) -> Tuple[bool, str, int]:
        if s < 0 or s >= i:
            return False, "g_setter_unknown", -1
        if flags[i] & (F_LOWER | F_T_EST):
            return False, "g_t_uncertain", i
        if wait[i]:
            return False, "g_wait", i
        for r in range(s, i):
            if not flags[r] & F_INSN or t[r] < 0:
                return False, "g_no_encoding", r
            if stall[r] != 1:
                return False, "g_stall", r
            if yld[r] != 1:
                return False, "g_yield", r
            if root_of[r] in DESCHED:
                return False, "g_control", r
            if not fixed[r]:
                return False, "g_variable", r
            if r > s and wait[r]:
                return False, "g_wait", r
            if not flags[r + 1] & F_INSN or t[r + 1] < 0:
                return False, "g_no_encoding", r + 1
            if t[r + 1] - t[r] != 1:
                return False, "g_gap", r + 1
        return True, "guaranteed", -1

    for i in range(n):
        if not flags[i] & F_INSN:
            # an unencoded row is not issued by the walk: free banks near it are not provable
            unk[0], unk[1] = i, clock[prev_insn] if prev_insn >= 0 else 0
            iss.reads[i] = True
            continue
        p = prev_insn
        prev_insn = i
        rr = rrs[i]
        if rr is None or not fixed[i] or flags[i] & F_UNREACHABLE:
            continue
        iss.reads[i] = rr.unknown is not None or rr.reads_file()
        if rr.unknown is not None:
            unk[0], unk[1] = i, clock[i]
            btx[i] = "bank reads unknown: " + rr.unknown
            btip[i] = {"unknown": rr.unknown}
            continue
        if rr.nb != 2:
            continue                          # the column is by parity: two banks
        after, before, pa, pb = rr.counts()
        be[i], bo[i], be0[i], bo0[i] = after[0], after[1], before[0], before[1]
        bfe[i], bfo[i] = pa if rr.wide else after
        file_regs = set(rr.c0) if rr.wide else set(rr.c0) | set(rr.c1)
        hit_regs = {h[0] for h in rr.hits}
        reuse = []
        g_bank = [True, True]
        for reg, port, s, _second in rr.hits:
            if reg in file_regs and (reg, port) not in rr.half_hits:
                continue
            ok, why_, at_row = guaranteed(i, s)
            reuse.append({"reg": rname(reg), "port": PORT_NAMES[port] if 0 <= port < 4 else "?",
                          "set": s, "guaranteed": ok, "why": why_, "row": at_row})
            if not ok:
                g_bank[reg % 2] = False
        if reuse:
            bru[i] = 1 if all(h["guaranteed"] for h in reuse) else 0
        prior = None
        if p < 0 or reset[i]:
            prior = "prior_none"
        else:
            bpv[i] = p
            if not fixed[p]:
                prior = "prior_not_fixed"
            elif stall[p] != 1:
                prior = "prior_stall"
        tq = clock[i]
        pf, pre = [], {}
        collection = collection_trace.get(i)
        collection_banks = {}
        cls, why = [C_NONE, C_NONE], [-1, -1]
        for b in range(2):
            if rr.wide and 1 < pa[b] <= 2:
                # The low pass has its own two-cycle read window. The high
                # pass's demand is never a conflict on this cell.
                continue
            if pa[b] > 1:
                if collection is not None:
                    cls[b], code, collection_banks[b] = collection_colour(i, b, collection)
                    why[b] = _W[code]
                    continue
                if prior is not None:
                    cls[b], why[b] = C_YELLOW, _W[prior]
                    continue
                ok, code, reg, row = _bank_free(i, p, b, rr, pa, occ, sh, tq, t, iss, rat, rd,
                                                names, rdy, rdw, written, unk)
                cls[b], why[b] = (C_GBF if ok else C_YELLOW), _W[code]
                if ok:
                    pre[b] = reg
                pf.append({"bank": bname[b], "reg": rname(reg) if reg is not None else None,
                           "at": t[p], "ok": ok, "why": code, "row": row})
            elif pb[b] > (2 if rr.wide else 1):
                g = g_bank[b] and _saved(reuse, b)
                cls[b] = C_GDG if g else C_GD
                why[b] = _W["guaranteed"] if g else _bank_why(reuse, b)
            elif after[b] < before[b]:
                g = g_bank[b] and _saved(reuse, b)
                cls[b] = C_GSG if g else C_GS
                why[b] = _W["guaranteed"] if g else _bank_why(reuse, b)
        bce[i], bco[i], bwe[i], bwo[i] = cls[0], cls[1], why[0], why[1]
        bcl[i] = max(cls)
        # collector fill: the queue's read cycles, else one read per bank per cycle from issue
        placed = collection is not None and collection.get("mode") == "operand_entries"
        if placed:
            delta = t[i] - collection["consume"]
            pos = {r["register"]: r["cycle"] + delta for r in collection["reads"]}
            last = dict(pos)
        elif sh is not None:
            at, end = sh.place(i, rr, tq, pre) if rr.reads_file() else ({}, {})
            pos = {reg: t[i] + (c - tq) for reg, c in at.items()}
            last = {reg: t[i] + (c - tq) for reg, c in end.items()}
        else:
            if rr.reads_file() and t[i] >= 0:
                occ.place(i, rr, t[i], pre)
            pos, last, nxt = {}, {}, [0, 0]
            for b, cyc, reg in rr.placement():
                if cyc == 0 and pre.get(b) == reg:
                    pos[reg] = last[reg] = t[i] - 1
                    continue
                c = max(nxt[b], cyc)
                pos[reg] = t[i] + c
                nxt[b] = c + rr._n((rr.c1 if cyc else rr.c0)[reg])
                last[reg] = t[i] + nxt[b] - 1
        need0 = t[i] + 1 if placed else t[i]
        for reg in rr.c0:
            need0 = max(need0, last.get(reg, t[i]))
        need1 = need0 + 2
        for reg in rr.c1:
            need1 = max(need1, pos.get(reg, t[i]))
        for k in range(rat[i], rat[i + 1]):
            reg = _gpr(names[rd[k]])
            if reg is None:
                continue
            second = not rr.wide and (reg in rr.c1 or (reg in rr.b1 and reg not in rr.c0))
            if reg in file_regs:
                cfs[k] = S_ANYWAY if reg in rr.anyway else S_FILE
                cfc[k] = pos.get(reg, t[i])
                cfn[k] = need1 if second else need0
            elif reg in hit_regs:
                cfs[k] = S_HIT
                cfn[k] = need1 if second else need0
        # sparse structured facts the columns do not carry
        tip = {}
        if rr.wide:
            tip["first_reads"] = [rname(r) for r, k in rr.c0.items()
                                  for _ in range(1 + int(r in rr.addend_half and k > 1))]
            tip["rereads"] = [rname(r) for r, k in rr.c1.items() for _ in range(k)]
            tip["first_before"] = pb
        elif rr.c1:
            tip["cycle1"] = [rname(r) for r in rr.c1]
        if reuse:
            tip["reuse"] = reuse
        if pf:
            tip["pf"] = pf
        blocked = (collection or {}).get("blocked_by_second", [])
        if blocked:
            tip["blocked_by_second"] = blocked
            for block in blocked:
                b = block["bank"]
                cls[b] = C_YELLOW
                why[b] = _W["second_half"]
            bce[i], bco[i], bwe[i], bwo[i] = cls[0], cls[1], why[0], why[1]
            bcl[i] = max(cls)
        if collection is not None:
            tip["collection"] = dict(_shown(collection), banks=collection_banks,
                                     display_offset=t[i] - collection.get("consume", t[i]))
        btip[i] = tip or None
        shown_after, shown_before = (pa, pb) if rr.wide else (after, before)
        btx[i] = _text(p, rr, shown_after, shown_before, pa, cls, why, reuse, pf)
        if collection_banks:
            details = []
            for b, info in collection_banks.items():
                label = ("even", "odd")[b]
                if info["status"] == "hidden":
                    details.append(f"{label}: early reads fit the operand entries")
                elif info["status"] == "visibility":
                    four = info.get("four", {}).get("status", "unknown")
                    details.append(f"{label}: very red; earlier reads fit with relaxed visibility; four-instruction check: {four}")
                elif info["status"] == "unavoidable":
                    proof = info["unbounded"]
                    details.append(f"{label}: maximum red; {proof['required_reads']} required reads for {proof['available_cycles']} available bank cycles")
                else:
                    details.append(f"{label}: uncertain; {info.get('reason', 'no placement proof')}")
            btx[i] += " · " + " · ".join(details)
    return {"be": be, "bo": bo, "be0": be0, "bo0": bo0, "bfe": bfe, "bfo": bfo,
            "bce": bce, "bco": bco,
            "bwe": bwe, "bwo": bwo, "bcl": bcl, "bpv": bpv, "bru": bru,
            "btip": btip, "btx": btx, "cfc": cfc, "cfn": cfn, "cfs": cfs}


def _saved(reuse: List[dict], b: int) -> bool:
    return any(int(h["reg"][1:]) % 2 == b for h in reuse)


def _bank_why(reuse: List[dict], b: int) -> int:
    for h in reuse:
        if int(h["reg"][1:]) % 2 == b and not h["guaranteed"]:
            return _W[h["why"]]
    return -1


def _bank_free(i, p, b, rr, pa, occ, sh, tq, t, iss, rat, rd, names, rdy, rdw, written, unk):
    """Is bank ``b`` provably free for row ``i``'s extra read in row ``p``'s cycle (``tq - 1``)?
    -> (proven, why, register, related row); the first failing check is the reason, and the
    collector check is last so ``no_collector`` marks cells only it blocks."""
    ok, code, row = iss.check(i, p)
    if not ok:
        return False, code, None, row
    if rr.outside:
        return False, "outside_law", None, -1
    if unk[0] >= 0 and tq - unk[1] <= UNKNOWN_REACH:
        return False, "unknown_row", None, unk[0]
    if pa[b] != 2:
        return False, "too_many", None, -1
    if any(reg % 2 == b for reg, _p, _s, _sec in rr.hits) or \
            any(k > 1 for reg, k in rr.c0.items() if reg % 2 == b):
        return False, "hit_or_repeat", None, -1
    if rr.per_bank(rr.c0)[b] != 2:
        return False, "outside_law", None, -1
    if sh is None or iss.bank_holds:
        ok, row = iss.placement_ok(i)
        if not ok:
            return False, "issue_shift", None, row
    w = occ.who(b, tq - 1)
    if w >= 0:
        return False, ("prev_reads_bank" if w == p else "bank_busy_earlier"), None, w
    ready = None
    first_bad = None
    for reg in rr.c0:
        if reg % 2 != b:
            continue
        ok, code, row = _ready_by(i, reg, t[p], rat, rd, names, rdy, rdw, written)
        if ok and row >= 0 and not iss.ready_ok(i, p, row, rdy, rd, rat, names, reg):
            ok, code = False, "ready_shift"
        if ok:
            ready = (reg, row)
            break
        if first_bad is None:
            first_bad = (code, reg, row)
    if ready is None:
        code, reg, row = first_bad if first_bad else ("pending_write", None, -1)
        return False, code, reg, row
    if sh is not None:
        held, holder = sh.held(tq - 1)
        if held >= sh.qk:
            return False, "no_collector", ready[0], holder
    return True, "bank_free", ready[0], ready[1]


def _ready_by(i, reg, cyc, rat, rd, names, rdy, rdw, written):
    """``reg`` as row ``i`` reads it is provably ready at ``cyc`` -> (ok, why, writer row)."""
    name = "R%d" % reg
    for k in range(rat[i], rat[i + 1]):
        if names[rd[k]] != name:
            continue
        w = rdw[k]
        if w < 0:
            if rd[k] in written:
                return False, "written_later", -1
            return True, "bank_free", -1
        if rdy[k] < 0:
            return False, "readiness_unknown", w
        if rdy[k] > cyc:
            return False, "pending_write", w
        return True, "bank_free", w
    return False, "readiness_unknown", -1


def _shown(collection: dict) -> dict:
    """A row's operand collection as its tip carries it: what the bank tip shows. The placement
    proofs ride in ``banks`` for the banks whose colour they decide, so the copy of every proof,
    the four-instruction visibility and each read's entry release stay behind."""
    out = {k: v for k, v in collection.items() if k not in ("proofs", "visible4")}
    if "reads" in out:
        out["reads"] = [{k: v for k, v in r.items() if k != "release"} for r in out["reads"]]
    return out


def _text(p, rr, after, before, pa, cls, why, reuse, pf) -> str:
    """The tooltip line: counts, registers per bank, reuse hits, each coloured cell's case."""
    parts = ["%d+%d" % (after[0], after[1])]
    if before != after:
        parts[0] += " (%d+%d before reuse)" % (before[0], before[1])
    for b, nm in ((0, "even"), (1, "odd")):
        regs = [r for r in list(rr.c0) + ([] if rr.wide else list(rr.c1)) if r % 2 == b
                for _ in range(1 + int(rr.wide and r in rr.addend_half and rr.c0[r] > 1))]
        if regs:
            parts.append("%s %s" % (nm, " ".join(
                ("R%d (2nd cycle)" % r) if not rr.wide and r in rr.c1 else "R%d" % r for r in regs)))
    for h in reuse:
        parts.append("%s from reuse %s (set row %d%s)" % (
            h["reg"], h["port"], h["set"],
            ", guaranteed" if h["guaranteed"] else ", can be lost: " + WHY[h["why"]].split(":")[0]
            + ("" if h["row"] < 0 else " (row %d)" % h["row"])))
    for b, nm in ((0, "even"), (1, "odd")):
        c = cls[b]
        if c == C_NONE:
            continue
        cell = "%s %d" % (nm, after[b])
        if c in (C_GBF, C_RED):
            f = next((x for x in pf if x["bank"] == ("even", "odd")[b]), None)
            if c == C_GBF and f:
                parts.append("%s green, bank free on the prior S1: %s read in cycle %d (row %d's)" % (
                    cell, f["reg"], f["at"], p))
            elif f:
                parts.append("%s red: %s%s" % (cell, WHY[f["why"]].split(":")[0],
                                               "" if f["row"] < 0 else " (row %d)" % f["row"]))
        elif c == C_YELLOW:
            parts.append("%s yellow: %d reads in one cycle; %s" % (
                cell, pa[b], WHY[WHY_IDS[why[b]]] if why[b] >= 0 else ""))
        else:
            parts.append("%s %s" % (cell, CLASS_INFO[c]["case"]))
    return " · ".join(parts)


def notes(queued: bool, hides: bool) -> dict:
    return {
        "column": "<n>+<m>: the register-file reads this fixed-latency row needs per bank "
                  "parity, even + odd (2+1: two even-bank reads, one odd), after the reuse cache. A bank reads one register per "
                  "cycle; duplicate 32-bit sources share a read. Each register of a wide operand "
                  "has its own transaction. Variable-latency rows (MUFU, "
                  "SHFL, LDG, LDS, ...) read their operands through another path: nothing here.",
        "imad_wide": "IMAD.WIDE has two half-rows. Its bank cell counts A, B and both C registers in the first. "
                     "Its second half-row re-reads A and B at +2 without reuse or early reads. "
                     "Those reads colour the following row when it waits for them.",
        "timing": ("the collector queue runs on the warp's own issue slots: a stall, a yield, a "
                   "barrier or a unit wait is another warp's time, so it does not let earlier "
                   "reads drain; a bank wait adds to the row's issue (bank_stall_hides: false)")
                  if not hides and queued else
                  ("a stall, a yield, a barrier or a unit wait is another warp's time, so it does "
                   "not hide a bank conflict: the row's conflict cycles add to its issue "
                   "(bank_stall_hides: false)")
                  if not hides else
                  ("one warp alone: the stall cycles let earlier reads drain before the next row "
                   "(bank_stall_hides: true, the e2e cells' fit)"),
        "fill": "cfc: the committed modeled RF read cycle (one stage after the consumer timing coordinate; earlier than cfn: it waits "
                "there, drawn yellow); cfn: the cycle the row needs it (red). A reuse hit has no "
                "read (cfs 2). IMAD.WIDE's later A and B re-reads are listed separately.",
    }
