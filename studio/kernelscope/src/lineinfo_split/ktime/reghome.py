"""ktime home search: one stamp's register home, and the per-stamp move pass (D3)."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import lru_cache, reduce
from operator import or_
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .. import operation_budget as budget_clock
from . import epilogue as epi_mod
from .epilogue import r_windows
from .liveness import _CF_ROOTS, UR_DESCRIPTOR_PAIR, FunctionLiveness, _Range, _range_of
from .model import (CS2R_TO_R2UR_FLOOR, Home, KtimeError, PlannedPoint, Point,
                    STORAGE_R, STORAGE_UR, drop_note_re, paced_roots, row_ref,
                    rows_list, scoreboarded)

if TYPE_CHECKING:
    from .regplan import SentinelInit

# Home policy (D3). "auto": the cost order, a uniform home preferred inside divergent
# regions; "auto-unsafe" keeps the cost order under divergence; "uniform": every stamp ends
# in a UR (the fix for stamps some lanes miss); "register": every stamp stays in an R.
HOMES_AUTO, HOMES_UNIFORM, HOMES_REGISTER = "auto", "uniform", "register"

HOMES_AUTO_UNSAFE = "auto-unsafe"

HOMES_MODES = (HOMES_AUTO, HOMES_AUTO_UNSAFE, HOMES_UNIFORM, HOMES_REGISTER)


def no_r2ur_courier(arch) -> bool:
    """True where R2UR reads its source late (sm_75/80/89, D1b): a courier's stamp could be
    a later value, so stamps take register homes."""
    return scoreboarded("R2UR", arch)


@dataclass
class _Site:
    """``n`` rows go in before row ``row``."""
    row: int
    n: int


@dataclass
class _Stamp:
    """One clock value to house."""
    label: str  # "pre" | "post" | "s"
    row: int  # capture inserted before this row
    min_r2ur_row: int
    # Multi-site post (Point.post_rows): every anchor row; one home, one site fires per pass.
    rows: Tuple[int, ...] = ()
    # The row whose dominance decides the sentinel (the pre row for a multi-site post).
    dominator_row: Optional[int] = None


class _Allocator:
    """Which unit belongs to whom, so two points never share a home.

    UR homes and full-range R homes are owned to the exit. Courier Rs live inside one
    block, so couriers share an index when their spans do not overlap, and may use a
    home's index in rows its range does not hold. ``no_home`` indices (the exit block's
    address pair) are never homes but may carry couriers.
    """

    def __init__(self, no_home: Iterable[int] = (),
                 fl: Optional["FunctionLiveness"] = None):
        self.ur: Dict[int, int] = {}  # ur index -> pid
        self.r_full: Dict[int, int] = {}  # r index -> pid
        self.r_range: Dict[int, Optional[_Range]] = {}
        self.r_windows: Dict[int, List[Tuple[int, int]]] = {}
        # THE BORROWED RING (D8): ur index -> [(first row, last row, pid)], the rows a ring's
        # firing borrows it across. A lent UR is never a home.
        self.ur_lent: Dict[int, List[Tuple[int, int, int]]] = {}
        self.no_home = frozenset(no_home)
        self.fl = fl

    def copy(self) -> "_Allocator":
        t = _Allocator(self.no_home, self.fl)
        t.ur, t.r_full = dict(self.ur), dict(self.r_full)
        t.r_range = dict(self.r_range)
        t.r_windows = {k: list(v) for k, v in self.r_windows.items()}
        t.ur_lent = {k: list(v) for k, v in self.ur_lent.items()}
        return t

    def adopt(self, t: "_Allocator") -> None:
        self.ur, self.r_full, self.r_range = t.ur, t.r_full, t.r_range
        self.r_windows = t.r_windows
        self.ur_lent = t.ur_lent

    def ur_homes(self, units: Iterable[int]) -> List[int]:
        """The URs of ``units`` a stamp may take as its home to the exit: none owned, none lent."""
        return [u for u in units if u not in self.ur and u not in self.ur_lent]

    def lendable(self, fl: "FunctionLiveness", lo: int, hi: int) -> List[int]:
        """THE BORROWED RING (D8): the URs a ring's firing may borrow across rows ``lo..hi``, the
        first the best. Each is dead at every one of those rows by the function's liveness (live
        into none, live out of none, written by none and awaited by no kernel write in flight:
        ``lend_busy``), is no stamp's home, and is lent to no
        firing whose rows meet these. The kernel's own registers come first, since a UR it
        never uses can still be a later stamp's home; the descriptor pair comes last, as for a
        home (``_ur_order``)."""
        spare = set(fl.free_units("UR", fl._all_busy))
        dead = fl.free_units("UR", fl.lend_busy(lo, hi))
        return sorted((u for u in dead if u not in self.ur
                       and not any(a <= hi and lo <= b for a, b, _p in self.ur_lent.get(u, ()))),
                      key=lambda u: (u in spare, u in UR_DESCRIPTOR_PAIR, u))

    def lend_ur(self, u: int, lo: int, hi: int, pid: int) -> None:
        self.ur_lent.setdefault(u, []).append((lo, hi, pid))

    def lend_pair(self, fl: "FunctionLiveness", row: int, pid: int) -> Optional[int]:
        """THE BORROWED RING: lend the best even UR pair at ``row`` (``lendable``'s order, by
        its worse half), for the firing's address. -> its even unit, or None."""
        order = self.lendable(fl, row, row)
        rank = {u: k for k, u in enumerate(order)}
        pairs = sorted((max(rank[u], rank[u + 1]), u) for u in order
                       if u % 2 == 0 and u + 1 in rank)
        if not pairs:
            return None
        pair = pairs[0][1]
        self.lend_ur(pair, row, row, pid)
        self.lend_ur(pair + 1, row, row, pid)
        return pair

    def take_r_full(self, u: int, pid: int,
                    starts: Optional[Iterable[int]] = None) -> None:
        self.r_full[u] = pid
        self.r_range[u] = (_range_of(self.fl, starts)
                           if starts is not None and self.fl is not None
                           else None)

    def take_r_window(self, u: int, lo: int, hi: int, pid: int = -1
                      ) -> None:
        self.r_windows.setdefault(u, []).append((lo, hi, pid))

    def r_full_free(self, u: int, starts: Optional[Iterable[int]] = None, *,
                    own: Iterable[Tuple[int, int, int]] = (), precise: bool = False) -> bool:
        """Is ``u`` free as a home living to the exit from ``starts``? ``own``: courier
        windows that go away with the move. Only ``precise`` (the per-stamp pass) lets a
        courier's index home a stamp whose range holds none of the courier's rows: the
        fit-deciding plan keeps the old rule, or an early home could take a later stamp's
        only courier (k_mbar)."""
        if u in self.r_full or u in self.no_home:
            return False
        wins = list(self.r_windows.get(u, ()))
        for w in own:
            if w in wins:
                wins.remove(w)
        if not wins:
            return True
        if not precise or starts is None or self.fl is None:
            return False
        rng = _range_of(self.fl, starts)
        return not any(rng.covers(self.fl, lo, hi) for lo, hi, _p in wins)

    def r_window_free(self, u: int, lo: int, hi: int, share: int = -1
                      ) -> bool:
        """``share``: a point's second immediate courier at the same row may reuse the
        first's R (each pair is CS2R then R2UR); only a one-row window qualifies."""
        if u in self.r_full:
            rng = self.r_range.get(u)
            if rng is None or self.fl is None or rng.covers(self.fl, lo, hi):
                return False
        for a, b, p in self.r_windows.get(u, ()):
            if lo <= b and a <= hi:
                if share >= 0 and (a, b, p) == (lo, hi, share) and lo == hi:
                    continue
                return False
        return True


@dataclass
class _Housed:
    """One home a plan created: its stamp, owning point, zero init, and whether the point
    asked for a uniform home (D8 immediate)."""
    home: Home
    stamp: _Stamp
    point: Point
    init: Optional[SentinelInit] = None
    forced: bool = False

    def starts(self) -> Tuple[int, ...]:
        rows = tuple(self.home.sites) or (self.stamp.row,)
        if self.home.init == "sentinel" and self.home.init_row is not None:
            rows += (self.home.init_row,)
        return rows

    def windows(self) -> List[Tuple[int, int, int, int]]:
        """[(courier R, lo, hi, pid)] the home holds in the allocator."""
        h = self.home
        if not h.courier:
            return []
        r = int(h.regs[0][1:])
        pid = self.point.pid
        if h.sites:
            return [(r, s, s, pid) for s in h.sites]
        lo = self.stamp.row
        hi = lo if h.courier_immediate else int(h.r2ur_row)
        return [(r, lo, hi, pid)]


# The last-resort note clause, whole: its quoted reasons carry one nested parenthesis level.
_IMMEDIATE_NOTE_RE = re.compile(
    r"immediate couriers: no register window for a later move "
    r"\((?:[^()]|\([^()]*\))*\)")


def _immediate_note(pt: Point) -> bool:
    """Does ``pt`` carry the last-resort clause, the one note clause _r_by_range takes back?"""
    return bool(pt.note and _IMMEDIATE_NOTE_RE.search(pt.note))


def _r_by_range(fl: FunctionLiveness, stalls: Sequence[int],
                alloc: _Allocator, housed: Sequence[_Housed],
                planned: Sequence[PlannedPoint], *, homes: str,
                keep_uniform: Iterable[int] = ()) -> Tuple[int, int]:
    """D3 per-stamp home choice: move courier stamps into an R free over their whole range.

    The UR-first plan decided which points fit; this pass only takes Rs no claim of that
    plan needs, so the shard count and points stay, and each move removes an R2UR from the
    body and a MOV from the exit block. An R-first order instead handed every fresh R to
    the first stamps, leaving later ones no courier (permute: 3 shards against 1).

    One stamp per round: fewest candidates first, loop stamps before others, then immediate
    couriers, then unhidden moves; direct CS2UR homes last. The register: the one fewest
    remaining stamps can use, then one completing an aligned quad, then the lowest; repack
    then cuts in-place stores. A released courier window reopens its register to the
    stamps it blocked. Never moved: "uniform"/"register" modes, forced (D8) or
    keep_uniform points, lane-varying points under "auto", and captures a taken branch
    skips. A shared home moves only when every rider may. -> (stamps moved, rows saved).
    """
    if homes not in (HOMES_AUTO, HOMES_AUTO_UNSAFE):
        return 0, 0
    todo = _movable(fl, housed, planned, homes, {int(p) for p in keep_uniform})
    if not todo:
        return 0, 0
    moves = _RangeMoves(fl, stalls, alloc, todo)
    moved, saved, done = moves.run()
    if moved:
        moves.repack(done)
        # Drop the last-resort note where no stamp of the point rides an immediate courier.
        for pp in planned:
            pt = pp.point
            if (_immediate_note(pt)
                    and not any(h is not None and h.courier_immediate
                                for h in (pp.home_pre, pp.home))):
                pt.note = drop_note_re(pt.note, _IMMEDIATE_NOTE_RE)
    return moved, saved


def _movable(fl: FunctionLiveness, housed: Sequence[_Housed], planned: Sequence[PlannedPoint],
             homes: str, keep: Set[int]) -> List[_Housed]:
    """The homes the per-stamp pass may move to an R."""
    riders: Dict[int, List[Point]] = {}
    for pp in planned:
        for h in (pp.home_pre, pp.home, pp.home_prod):
            if h is not None:
                riders.setdefault(id(h), []).append(pp.point)

    def movable(x: _Housed) -> bool:
        # A direct CS2UR home moves too: the exit block stores the R in place.
        if not (x.home.courier or x.home.direct) or x.forced:
            return False
        # A capture a taken branch skips runs on some lanes only; an R home would be stored
        # from an elected lane that may have skipped it.
        if any(fl.capture_skipped_by_branch(r) for r in (tuple(x.home.sites) or (x.stamp.row,))):
            return False
        return not any(pt.pid in keep or (homes == HOMES_AUTO and pt.lane_varying)
                       for pt in riders.get(id(x.home), [x.point]) + [x.point])
    return [x for x in housed if movable(x)]


class _RangeMoves:
    """The per-stamp pass's state: each movable stamp's candidate Rs and how many stamps want
    each R, kept current as stamps move and release their courier windows."""

    def __init__(self, fl: FunctionLiveness, stalls: Sequence[int], alloc: _Allocator,
                 todo: List[_Housed]):
        self.fl, self.alloc, self.todo = fl, alloc, todo
        self.weights = {id(x): self._weight(stalls, x) for x in todo}
        self.starts = {id(x): x.starts() for x in todo}
        self.own: Dict[int, List[Tuple[int, int, int]]] = {}  # fits: x's own windows, per home
        self.busy_of: Dict[int, int] = {}
        for x in todo:
            budget_clock.left()  # once per stamp
            self.busy_of[id(x)] = _busy_from(fl, self.starts[id(x)], x.home.ladder or ())
        self.free_of: Dict[int, Set[int]] = {}
        self.cands: Dict[int, Set[int]] = {}
        for x in todo:
            budget_clock.left()  # once per stamp
            self.free_of[id(x)] = fl.free_units("R", self.busy_of[id(x)])
            self.cands[id(x)] = {u for u in self.free_of[id(x)] if self.fits(x, u)}
        self.demand: Dict[int, int] = {}
        for x in todo:
            for u in self.cands[id(x)]:
                self.demand[u] = self.demand.get(u, 0) + 1

    def _weight(self, stalls: Sequence[int], x: _Housed) -> Tuple[int, int]:
        """(in a loop, rows the move saves the body): the order stamps move in."""
        fl = self.fl
        b = fl.cfg.block_of[x.stamp.row]
        in_loop = int(fl.reaches(b, b))
        h = x.home
        if h.direct:
            return 0, 0  # saves a gather only: last
        if h.courier_immediate:
            return in_loop, 3
        gift, need = _hide_gift(fl, stalls, int(h.r2ur_row))
        return in_loop, 2 if gift < need else 1

    def fits(self, x: _Housed, u: int) -> bool:
        """Is ``u`` free as x's home to the exit, x's own courier windows set aside? x's windows
        are read once per home (``_rehome`` forgets them), not once per register asked."""
        own = self.own.get(id(x))
        if own is None:
            own = self.own[id(x)] = [w[1:] for w in x.windows()]
        return self.alloc.r_full_free(u, self.starts[id(x)], precise=True, own=own)

    def run(self) -> Tuple[int, int, List[_Housed]]:
        """-> (stamps moved, rows saved, the moved homes)."""
        moved = saved = 0
        done: List[_Housed] = []
        while True:
            live = [x for x in self.todo if self.cands[id(x)]]
            if not live:
                break
            budget_clock.left()
            # A direct home saves no row: it moves only after every courier.
            x = min(live, key=lambda x: (x.home.direct, -self.weights[id(x)][0],
                                         len(self.cands[id(x)]), -self.weights[id(x)][1],
                                         -x.stamp.row, x.point.pid))
            self.todo.remove(x)
            for v in self.cands[id(x)]:
                self.demand[v] -= 1  # x competes no more
            u = _pick_register(self.cands[id(x)], self.demand, self.alloc.r_full)
            # The R2UR goes, one row per site (a direct home's CS2UR becomes a CS2R).
            if not x.home.direct:
                saved += len(x.home.sites) or 1
            released = self._move(x, u)
            moved += 1
            done.append(x)
            self._reopen(u, released)
        return moved, saved, done

    def _move(self, x: _Housed, u: int) -> List[int]:
        """Rehome x in R``u``; -> the courier registers whose windows it released."""
        alloc, h = self.alloc, x.home
        released = []
        for r_c, lo, hi, pid in x.windows():
            wl = alloc.r_windows.get(r_c, [])
            if (lo, hi, pid) in wl:
                wl.remove((lo, hi, pid))
                released.append(r_c)
            if not wl:
                alloc.r_windows.pop(r_c, None)
        alloc.ur.pop(int(h.regs[-1][2:]), None)
        h.storage, h.r2ur_row, h.courier_immediate = STORAGE_R, None, False
        self._rehome(x, u)
        return released

    def _rehome(self, x: _Housed, u: int) -> None:
        self.own.pop(id(x), None)
        self.alloc.take_r_full(u, x.point.pid, self.starts[id(x)])
        x.home.regs = (f"R{u}",)
        if x.init is not None:
            x.init.unit, x.init.text = f"R{u}", f"MOV R{u}, RZ"

    def _reopen(self, u: int, released: List[int]) -> None:
        """``u`` is a home to the exit now, and the released courier windows no longer block
        their registers."""
        for y in self.todo:
            c = self.cands[id(y)]
            if u in c:
                c.discard(u)
                self.demand[u] -= 1
            for r_c in released:
                if r_c not in c and r_c in self.free_of[id(y)] and self.fits(y, r_c):
                    c.add(r_c)
                    self.demand[r_c] = self.demand.get(r_c, 0) + 1

    def repack(self, moved: Sequence[_Housed]) -> None:
        """Move moved homes again where that leaves the exit block fewer in-place stores, under
        the move's rules (starvation kernel at 24: R10..R14 -> R12..R16, three stores to two).

        Each candidate's count comes from the other homes' count, changed only where the
        candidate joins runs, and ``fits`` is asked only of a candidate that would win, so a
        wide register budget's many free Rs cost little."""
        alloc = self.alloc
        for _round in range(3):
            changed = False
            for x in moved:
                budget_clock.left()
                a = int(x.home.regs[0][1:])
                homes = set(alloc.r_full)
                rest = homes - {a}
                rest_n = _inplace_stores(rest)
                best, best_n = None, _inplace_stores(homes)
                for u in self.fl.free_units("R", self.busy_of[id(x)]):
                    n_ = _inplace_stores_with(rest, rest_n, u)
                    if n_ < best_n and self.fits(x, u):
                        best, best_n = u, n_
                if best is None:
                    continue
                alloc.r_full.pop(a, None)
                alloc.r_range.pop(a, None)
                self._rehome(x, best)
                changed = True
            if not changed:
                break


def _pick_register(cx: Set[int], demand: Dict[int, int],
                   homes_r) -> int:
    """The R a moving stamp takes: fewest remaining claimants first (a quad term ahead of
    this lost a move), then one completing an aligned quad of homes, then one in a fuller
    quad, then one next to a home, then the lowest. Only the candidates fewest stamps claim
    are compared further, and each aligned quad is counted once."""
    least = min(demand.get(u, 0) for u in cx)
    tied = [u for u in cx if demand.get(u, 0) == least]
    quads: Dict[int, Tuple[int, int]] = {}

    def quad(u: int) -> Tuple[int, int]:
        """(-completes the quad, -homes in it) of u's aligned quad."""
        base = u - u % 4
        if base not in quads:
            q = range(base, base + 4)
            quads[base] = (-int(all(v in homes_r or v in cx for v in q)),
                           -sum(1 for v in q if v in homes_r))
        return quads[base]

    return min(tied, key=lambda u: (
        quad(u), -((u - 1 in homes_r) + (u + 1 in homes_r)), u))


def _inplace_stores(regs: Iterable[int]) -> int:
    """In-place stores the exit block needs for R homes in ``regs`` (as assign_slots cuts)."""
    return len(r_windows(sorted(set(regs))))


def _inplace_stores_with(regs: Set[int], regs_n: int, u: int) -> int:
    """``_inplace_stores(regs | {u})`` from ``regs_n == _inplace_stores(regs)``: r_windows cuts
    each run of consecutive registers on its own, so only the runs ``u`` joins change."""
    if u in regs:
        return regs_n
    lo = hi = u
    while lo - 1 in regs:
        lo -= 1
    while hi + 1 in regs:
        hi += 1
    tiers = epi_mod.WINDOW_TIERS
    return (regs_n - _run_stores(lo, u, tiers) - _run_stores(u + 1, hi + 1, tiers)
            + _run_stores(lo, hi + 1, tiers))


@lru_cache(maxsize=1 << 16)     # twice the 33,153 run ends of R0..R255: a bound, never an eviction
def _run_stores(first: int, end: int, tiers: tuple) -> int:
    """In-place stores for the one run R``first``..R``end - 1`` (none when empty). A run's cut
    depends only on where it starts and ends and on the window tiers r_windows reads, which the
    key names too, so it keeps one count per pair of run ends (bh09_speed asked 4.2
    million times)."""
    return len(r_windows(list(range(first, end)))) if end > first else 0


def _couriers(fl: FunctionLiveness, alloc: _Allocator,
              cands: Iterable[int]) -> List[int]:
    """A courier's R order: fresh from the top, or lowest first under round 6's allocator."""
    return (fl.courier_order(cands) if alloc.fl is not None
            else fl.fresh_last(cands))


def _ur_order(cands: Iterable[int]) -> List[int]:
    """Lowest first, the descriptor pair last even when dead: a rebuilt kernel stays comparable."""
    return sorted(cands, key=lambda u: (u in UR_DESCRIPTOR_PAIR, u))


# A row with a 4-cycle stall hides a courier move (2 cycles) and keeps its own cadence.
SHADOW_STALL = 4


def _shadowed(fl: FunctionLiveness, stalls: Sequence[int], row: int) -> bool:
    """Can ``row`` hide a courier inserted after it (the conservative 4-cycle rule)?"""
    if row < 0 or stalls[row] < SHADOW_STALL:
        return False
    if fl.program.insts[row].root in _CF_ROOTS:
        return False
    return not (row + 1 < fl.n and fl.reuse_inside[row + 1])


def _hide_gift(fl: FunctionLiveness, stalls: Sequence[int], m: int
               ) -> Tuple[int, int]:
    """(gift, need): issue cycles an R2UR before anchor ``m`` needs and how many the row
    before can give under the issue law (D4.4); gift == need is a free move."""
    p = m - 1
    if p < 0 or fl.program.insts[p].root in _CF_ROOTS or fl.reuse_inside[m]:
        return 0, 2
    paced = paced_roots(fl.arch)
    if paced is None or fl._yields is None:
        return (2 if _shadowed(fl, stalls, p) else 0), 2
    need = 2 if fl.program.insts[m].root in paced else 1
    y1 = fl._yields[p] == 1
    keep = 2 if (not y1 or fl.program.insts[p].root in paced) else 1
    return max(0, min(need, stalls[p] - keep)), need


@dataclass
class _HomeInit:
    """Where a stamp's home must read zero before its capture fires (D3 sentinel, D5 zero
    ladder), and the busy set it must avoid: every row from the captures (and the init row)
    to every EXIT, and the ladder rows that write it."""
    init: Optional[str]  # "sentinel" | "ladder" | None
    init_row: Optional[int]
    ladder: tuple
    starts: Tuple[int, ...]
    busy: int

    def free(self, fl: FunctionLiveness, kind: str) -> List[int]:
        return fl.free_units(kind, self.busy)


def _home_init(fl: FunctionLiveness, stamp: _Stamp) -> _HomeInit:
    rows = stamp.rows or (stamp.row,)
    # A sentinel home is written at the init row, so it must be free from there too.
    dom_row = stamp.dominator_row if stamp.dominator_row is not None else stamp.row
    needs_sentinel = not fl.dominates_all_exits(dom_row)
    skipped = any(fl.capture_skipped_by_branch(r) for r in rows)
    # D5 zero ladder: when every missed EXIT is a ladder EXIT the capture cannot reach, the
    # zero is written there, off the hot path, and no init row is needed.
    ladder = fl.ladder_for(dom_row, rows) if needs_sentinel and not skipped else ()
    if ladder:
        needs_sentinel = False
    if not needs_sentinel and not ladder and skipped:
        # A before-insert at a branch-entered control-flow row is skipped by the taken
        # entries, so the home must read 0 there whatever dominance says.
        needs_sentinel = True
    init = "sentinel" if needs_sentinel else ("ladder" if ladder else None)
    # The init sits as late as dominance allows (D3).
    init_row = fl.init_row(dom_row) if needs_sentinel else None
    starts = tuple(rows) + ((init_row,) if init_row is not None else ())
    return _HomeInit(init, init_row, ladder, starts, _busy_from(fl, starts, ladder))


def _busy_from(fl: FunctionLiveness, starts: Iterable[int], ladder: Iterable[int]) -> int:
    """Units busy from any of ``starts`` to every EXIT, and those a zero ladder may not write
    at its EXITs (an in-flight write or unreleased source holds them there)."""
    return reduce(or_, [fl.busy_to_exit(r) for r in starts]
                  + [fl.ladder_busy.get(x, 0) for x in ladder], 0)


def _house(fl: FunctionLiveness, stalls: Sequence[int], alloc: _Allocator,
           stamp: _Stamp, pid: int, force_immediate: bool = False,
           prefer_r: bool = False, direct_ur: bool = False,
           homes: str = HOMES_AUTO, divergent: bool = False,
           lend: Optional[Tuple[int, int]] = None
           ) -> Tuple[Optional[Home], List[_Site], str]:
    """Find one stamp's home -> (home, sites, why).

    D3's order is UR first: the R file is the scarce one in kernels worth timing. A direct
    CS2UR home comes first where the schema has it. ``prefer_r`` flips the order (an R home
    is stored in place, no R2UR in the body); the driver plans both ways and keeps the
    better. ``force_immediate`` (D8) accepts only an immediate courier: a later R2UR would
    store stale bits into the ring. ``divergent`` puts a UR first: an R home is stored from
    the elected lane, which may not have captured, while an in-block R2UR reads a lane that
    did. ``homes`` "uniform" / "register" restrict to one kind. ``lend`` (THE BORROWED RING, D8):
    the rows a ring's firing holds the stamp's UR across; the home is then a courier whose UR
    is lent for those rows only (``_Allocator.lendable``) and reads nothing at EXIT, so it has
    no zero.
    """
    hi = _home_init(fl, stamp)
    if lend is not None:
        hi = replace(hi, init=None, init_row=None, ladder=())
    take = _HomeTaker(fl, alloc, stamp, pid, hi, lend)
    if lend is not None and (take.multi or not force_immediate):
        return None, [], "a ring borrows the UR of a stamp with one capture site"
    if force_immediate and not take.multi:
        return _house_immediate(fl, take)
    # A divergent point takes a UR before any R; "uniform" never takes an R, "register"
    # never a UR.
    want_ur = homes == HOMES_UNIFORM or (homes == HOMES_AUTO and divergent)
    if homes == HOMES_REGISTER or no_r2ur_courier(fl.arch):
        take.ur_cands = []
    if take.multi:
        return _house_multi(fl, take, want_ur, direct_ur=direct_ur, homes=homes)
    # Cost order: (0) a direct CS2UR; (1) a UR whose R2UR hides in the capture's block; (2) an
    # R living to the exit, own registers before fresh ones; (3) last resort, an immediate
    # courier (CS2R at stall 6, ~+4 cy). ``prefer_r`` takes (2) first; ``want_ur`` takes (3)
    # before (2).
    if prefer_r and not want_ur and homes != HOMES_UNIFORM:
        got = take.register(fresh_first=True)
        if got is not None:
            return got
    if take.ur_cands and direct_ur:
        # The direct capture: a divergent point's CS2UR runs under the region's mask.
        return take.direct()
    if take.ur_cands:
        move = _place_r2ur(fl, stalls, alloc, stamp, allow_immediate=want_ur, pid=pid)
        if move is not None:
            return take.moved(move)
    if homes != HOMES_UNIFORM:
        got = take.register(fresh_first=prefer_r)
        if got is not None:
            return got
    if take.ur_cands and not want_ur:
        move = _immediate_courier(fl, alloc, stamp.row, pid)
        if move is not None:
            return take.moved(move)
    return None, [], _no_home_why(fl, stamp, take.hi, take.ur_cands, homes)


class _HomeTaker:
    """The homes one stamp can take, each claiming its units in the allocator. A multi-site
    stamp (``multi``: its anchor rows) is written at every site, one firing per pass."""

    def __init__(self, fl: FunctionLiveness, alloc: _Allocator, stamp: _Stamp, pid: int,
                 hi: _HomeInit, lend: Optional[Tuple[int, int]] = None):
        self.fl, self.alloc, self.stamp, self.pid, self.hi = fl, alloc, stamp, pid, hi
        self.multi = stamp.rows if len(stamp.rows) > 1 else ()
        self.rows = self.multi or (stamp.row,)
        # THE BORROWED RING: ``lend`` is (first row, last row), the rows a ring's firing holds
        # this stamp's UR across. It is then only dead at those rows, and lent, not owned.
        self.lend = lend
        self.ur_cands = (alloc.lendable(fl, *lend) if lend
                         else alloc.ur_homes(hi.free(fl, "UR")))

    def _home(self, storage: str, regs: tuple, **kw) -> Home:
        return Home(storage=storage, regs=regs, init=self.hi.init, init_row=self.hi.init_row,
                    ladder=self.hi.ladder, sites=self.multi, **kw)

    def direct(self) -> tuple:
        ur = _ur_order(self.ur_cands)[0]
        self.alloc.ur[ur] = self.pid
        return self._home(STORAGE_UR, (f"UR{ur}",)), [_Site(r, 1) for r in self.rows], ""

    def moved(self, move) -> tuple:
        """A courier _place_r2ur found, the reuse law rechecked on the chosen row."""
        m, r, immediate = move
        row, fl = self.stamp.row, self.fl
        if (immediate and _reuse_before_site(fl, row)) or (not immediate and fl.reuse_inside[m]):
            raise KtimeError("ktime_sched_verify",
                             f"planner bug: a courier move behind the "
                             f"reuse-flagged {row_ref(m - 1)}")
        return self.courier(r, None if immediate else m)

    def courier(self, r: int, m: Optional[int] = None) -> tuple:
        """A UR home through courier R``r``: moved at row ``m``, or immediate at every site.
        A lent UR (``lend``) is the first of ``lendable``'s order."""
        if self.lend:
            ur = self.ur_cands[0]
            self.alloc.lend_ur(ur, *self.lend, self.pid)
        else:
            ur = _ur_order(self.ur_cands)[0]
            self.alloc.ur[ur] = self.pid
        # The window covers the R2UR row itself: a capture another point plans at row m is
        # emitted before the promotions and would overwrite the courier (seen on silicon).
        for site in self.rows:
            self.alloc.take_r_window(r, site, site if m is None else m, self.pid)
        home = self._home(STORAGE_UR, (f"R{r}", f"UR{ur}"), courier_immediate=m is None,
                          r2ur_row=self.rows[0] if m is None else m,
                          borrowed=bool(self.lend))
        sites = ([_Site(site, 2) for site in self.rows] if m is None
                 else [_Site(self.stamp.row, 1), _Site(m, 1)])
        return home, sites, ""

    def register(self, fresh_first: bool) -> Optional[tuple]:
        order = self.fl.fresh_first if fresh_first else self.fl.fresh_last
        # The first free R in the order is the first of the ordered free ones, without asking
        # every R whether it is free (bh09_simpler's plan asked 2.9 million times).
        r = next((u for u in order(self.hi.free(self.fl, "R"))
                  if self.alloc.r_full_free(u, self.hi.starts)), None)
        if r is None:
            return None
        self.alloc.take_r_full(r, self.pid, self.hi.starts)
        return self._home(STORAGE_R, (f"R{r}",)), [_Site(site, 1) for site in self.rows], ""


def _house_immediate(fl: FunctionLiveness, take: _HomeTaker) -> tuple:
    """D8: only an immediate courier, which reads the stamp at the capture site."""
    if no_r2ur_courier(fl.arch):
        return None, [], (
            f"immediate mode needs an R2UR courier, and on {fl.arch} R2UR "
            f"reads its source late")
    if not take.ur_cands:
        return None, [], (
            "immediate mode needs a free UR at the capture row: "
            f"{len(take.hi.free(fl, 'UR'))} dead, 0 unclaimed")
    move = _immediate_courier(fl, take.alloc, take.stamp.row, take.pid)
    if move is None:
        return None, [], (
            "immediate mode needs a courier R dead across the "
            "capture row, and none is free there")
    return take.moved(move)


def _no_home_why(fl: FunctionLiveness, stamp: _Stamp, hi: _HomeInit, ur_cands: List[int],
                 homes: str) -> str:
    """Why a single-site stamp found no home, for the leftover and the refusal."""
    row = stamp.row
    ur_live = hi.free(fl, "UR")
    r_live = hi.free(fl, "R")
    where = f"its init row {row_ref(hi.init_row)}" if hi.init_row is not None else row_ref(row)
    if homes == HOMES_REGISTER:
        ur_why = "not tried (homes='register')"
    elif no_r2ur_courier(fl.arch):
        ur_why = (f"not tried: on {fl.arch} an R2UR courier reads its "
                  f"source late")
    elif ur_cands:
        ur_why = ("no courier R is dead across the capture row (an "
                  "immediate move) or through a later row of its block "
                  ">=%d elapsed cycles after it" % CS2R_TO_R2UR_FLOOR)
    elif ur_live:
        ur_why = "every free UR is already another point's home"
    else:
        ur_why = f"no UR <=UR{fl.budget_units.ur_max} is dead over the range"
    if homes == HOMES_UNIFORM:
        return (f"no uniform home from {where} to every EXIT: {ur_why} "
                f"({len(ur_live)} dead, {len(ur_cands)} unclaimed); "
                f"homes='uniform' takes no ordinary register")
    # name the setmaxnreg ceiling when one bounds the R side
    cap = fl.maxnreg.note([row] if hi.init_row is None else [row, hi.init_row])
    return (f"no home free from {where} to every EXIT. UR: {ur_why} "
            f"({len(ur_live)} dead, {len(ur_cands)} unclaimed). R: "
            f"{len(r_live)} dead <=R{fl.budget_units.r_max} (reserve "
            f"{sorted(fl.budget_units.r_reserve)}), 0 unclaimed"
            + (f"; no R is planned above {cap}" if cap else ""))


def _house_multi(fl: FunctionLiveness, take: _HomeTaker, want_ur: bool, *, direct_ur: bool,
                 homes: str) -> Tuple[Optional[Home], List[_Site], str]:
    """A home written at several anchor rows: an R free to every exit from every site, then a
    direct CS2UR, then a UR with an immediate courier dead at every site (the sites are branch
    shadows with no row of their own for a later move). ``want_ur`` puts the R last."""
    rows, alloc = take.multi, take.alloc
    got = None if want_ur else take.register(fresh_first=False)
    if got is not None:
        return got
    if take.ur_cands and direct_ur:
        # A direct capture is a UR home with no courier: the first uniform choice.
        return take.direct()
    # Reuse law: an immediate R2UR would land behind a reuse-flagged row.
    ur_ok = bool(take.ur_cands) and not any(_reuse_before_site(fl, r_) for r_ in rows)
    if ur_ok:
        couriers = set.intersection(*({r for r in fl.free_units("R", fl.busy_at(r_))
                                       if alloc.r_window_free(r, r_, r_)} for r_ in rows))
        if couriers:
            return take.courier(_couriers(fl, alloc, couriers)[0])
    got = take.register(fresh_first=False) if want_ur and homes != HOMES_UNIFORM else None
    if got is not None:
        return got
    either = "" if ur_ok else " (no UR is free either)"
    if homes == HOMES_UNIFORM:
        return None, [], f"no uniform home: no courier R is dead at every site ({rows_list(rows)})" + either
    return None, [], (f"no R is free to every exit from every site ({rows_list(rows)}), and no "
                      f"courier R is dead at all of them" + either)


def _place_r2ur(fl: FunctionLiveness, stalls: Sequence[int],
                alloc: _Allocator, stamp: _Stamp,
                allow_immediate: bool = True, pid: int = -1
                ) -> Optional[Tuple[int, int, bool]]:
    """(r2ur_row, courier_r, immediate) for a UR home, or None.

    The R2UR must follow its CS2R by CS2R_TO_R2UR_FLOOR cycles and run whenever the capture
    runs; keeping it in the same basic block guarantees both.
    """
    row = stamp.row
    b = fl.cfg.block_of[row]
    _s, e = fl.cfg.blocks[b]
    # A before-insert at a row other edges enter runs on the fall-through only; a move later
    # in the block would run on every entry and read a courier those never wrote (silicon:
    # a k_loop post stamp carried the previous iteration's courier). Only an immediate move
    # is legal there.
    entered_by_branch = row in fl.branch_targets
    # Take the first anchor whose previous row hides the move for free (_hide_gift), else
    # the first that hides part of it, else the first legal one. Later costs nothing when
    # hidden, but every extra row of courier window starves later points: "latest row"
    # cost k_dvid ten of its fifty points and k_wide every R home.
    first = partial = None
    m0 = max(row + 1, stamp.min_r2ur_row)
    # Running sums of the issue cycles and busy units since the capture, so a long block is
    # not quadratic. The capture's own stall is not counted, so the gap is never optimistic.
    gap = busy = 0
    if not entered_by_branch and m0 < e:
        gap = sum(stalls[row:m0])
        busy = fl.busy_span(row, m0 - 1)
    for m in (range(m0, e) if not entered_by_branch else ()):
        budget_clock.left()  # once per row
        if m > m0:
            gap += stalls[m - 1]
            busy |= fl.busy_at(m - 1)
        if fl.cfg.block_of[m] != b:
            break
        if gap < CS2R_TO_R2UR_FLOOR:
            continue
        if fl.reuse_inside[m]:
            # Reuse window: the move would sit between a reuse-flagged row and its reuser.
            continue
        found = None
        for r in _couriers(fl, alloc, fl.free_units("R", busy)):
            # User liveness through m-1 (the move reads r before row m); our windows through m.
            if alloc.r_window_free(r, row, m):
                found = r
                break
        if found is None:
            # A longer window only adds busy rows.
            break
        if first is None:
            first = (m, found, False)
        gift, need = _hide_gift(fl, stalls, m)
        # The gift brings the move closer to its CS2R: the feed floor must still hold.
        if gift and gap - gift >= CS2R_TO_R2UR_FLOOR:
            if gift >= need:
                return m, found, False
            if partial is None:
                partial = (m, found, False)
    if partial is not None or first is not None:
        return partial or first
    return _immediate_courier(fl, alloc, row, pid) if allow_immediate else None


def _immediate_courier(fl: FunctionLiveness, alloc: _Allocator, row: int,
                       pid: int = -1) -> Optional[Tuple[int, int, bool]]:
    """(row, courier R, True): CS2R (stall >= 6) then R2UR, no user row between, so the
    courier only needs to be dead across the insertion point. ~6 issue cycles."""
    if _reuse_before_site(fl, row):
        return None
    for r in _couriers(fl, alloc, fl.free_units("R", fl.busy_at(row))):
        if alloc.r_window_free(r, row, row, share=pid):
            return row, r, True
    return None


def _reuse_before_site(fl: FunctionLiveness, row: int) -> bool:
    """Would an immediate courier at ``row`` land in a reuse window? Both the before-slot and
    the after-slot are checked: planner and emitter may disagree on branch targets."""
    if fl.reuse_inside[row]:
        return True
    return row + 1 < fl.n and fl.reuse_inside[row + 1]
