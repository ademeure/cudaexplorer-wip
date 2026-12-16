"""Where the dead profile's records may write (docs/SASS_TRACE.md §5).

The dead profile takes no fresh register. Each place a record's rows go (after its row, or at an async
row's wait) gets an even pair and one more register that are dead there, from regsite's query
(``regsite.dead_at``, the one ktime direct asks) over the original function's liveness plus the planned
records' reads (``regsite.reads_live``). The copy's row i is the original row i, and the rows the copy adds
write only kit URs and these dead registers and read only those and the values they store. So the copy's
liveness is the original's plus those reads, which the dead gate checks on the applied program. A record
stores its register on every lane, so the copy reads the destination of a predicated row (``@P0 MOV R2``)
where the original may not: R2 stays live back to its last unconditional write, and no earlier place takes it.
A fourth dead register, when there is one, keeps ``lane * 4`` across the place's records.

A place with too few dead registers spills live ones (ktime D19, ``regsite.spill``): ``spill.choose`` names
victims, an STL saves each in the thread's stack in front of the place's records and an LDL restores it
behind them, so the records have their pair and one more. The copy is filled by the scheduler of record, so
the keep-outs are a scheduled caller's (``spill.keep_out(scheduled=True)``): no slide, no reuse window (the
copy carries no ``.reuse``), R1 set behind its load. A victim is never a register the place's records
store, nor one in flight there. Only a place the spill cannot help either gets no records: its rows are
listed as untraced.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ..regsite import Site, dead_at, dead_words, pair_of, reads_live, site_units, unit_bit
from ..regsite import spill as _spill
from .model import KIND_AR, KIND_NAMES, KIND_R, Slot

__all__ = ["DeadSite", "place_of", "pick", "untraced_rows", "too_few_why"]

# A place: (row, "after") for a row's own records, an async row's (wait row, "after" | "before").
Place = Tuple[int, str]

def too_few_why(n: int, row: int, pos: str) -> str:
    """Why a place gets no record, in ktime direct's words for a site short of dead registers."""
    return dead_words(n, row, pos) + "; a record needs an even pair and 1 more"


@dataclass(frozen=True)
class DeadSite:
    """A place's scratch: ``pair`` (even) and ``pair + 1`` hold the slot address, ``x`` the lane offset
    and then each value and meta word; ``lane``, a fourth, keeps the lane offset across the records.
    ``spill``: the live registers among them, ``(register, frame slot)`` each, which an STL saves in front
    of the place's records and an LDL restores behind them (``regsite.spill.stl_text``, ``ldl_text``)."""
    pair: int
    x: int
    lane: Optional[int] = None
    spill: Tuple[Tuple[int, int], ...] = ()

    @property
    def regs(self) -> Tuple[int, ...]:
        return (self.pair, self.pair + 1, self.x) + (() if self.lane is None else (self.lane,))


def place_of(slot: Slot) -> Place:
    """Where ``slot``'s rows go: after its row, or where an async row's value is read (``Slot.at``)."""
    return (slot.row, "after") if slot.at is None else (int(slot.at[0]), str(slot.at[1]))


def _site_of(free: Sequence[int], lanes) -> Optional[DeadSite]:
    """A DeadSite out of ``free`` (ascending): its lowest even pair, the next register, and a fourth for the
    lane offset taken only from ``lanes``. None when there is no pair and one more."""
    p = pair_of(free)
    rest = [r for r in free if p is None or r not in (p, p + 1)]
    if p is None or not rest:
        return None
    return DeadSite(p, rest[0], next((r for r in rest[1:] if r in lanes), None))


def pick(fl, slots: Sequence[Slot], *, forbid, spill=None, retry=frozenset()
         ) -> Tuple[Dict[Place, DeadSite], List[dict]]:
    """``(sites, untraced)``: a DeadSite per place that has one, and ``{row, kind, reg, why}`` for each
    record of a place that has not. ``fl`` is the function's ``FunctionLiveness``; ``forbid`` the per-row
    return-address array (``regsite.retaddr_busy``). A place's scratch is dead in the original function and
    at every read the records make of the registers they store (``regsite.reads_live``). The registers a
    place's records store are never its scratch: a row's own writes are busy after it, and an async
    destination read at its wait is kept out by name. ``spill`` (a ``regsite.spill.SpillPlan`` whose
    keep-outs are a scheduled caller's): a place short of dead registers spills live ones; None: it is
    untraced. ``retry`` keeps the copy out of the register allocator's retry loop."""
    by_place: Dict[Place, List[Slot]] = {}
    for s in slots:
        by_place.setdefault(place_of(s), []).append(s)
    # The reads of every planned record count, a place later found short included. A dropped place's
    # reads then keep registers off the others that the copy never reads, which costs a little but is
    # safe, and one pass needs no second pick.
    reads: Dict[Place, int] = {}
    for s in slots:
        if s.kind in (KIND_R, KIND_AR):
            reads[place_of(s)] = reads.get(place_of(s), 0) | unit_bit(fl, "R", s.reg)
    live = reads_live(fl, reads)
    sites: Dict[Place, DeadSite] = {}
    untraced: List[dict] = []
    for place in sorted(by_place):
        ss = by_place[place]
        row, pos = place
        if row in retry:
            untraced.extend({"row": s.row, "kind": KIND_NAMES[s.kind], "reg": s.reg,
                             "why": "the USETMAXREG.TRY_ALLOC retry loop must stay intact"}
                            for s in ss)
            continue
        dead = dead_at(fl, row, pos, forbid=forbid, live=live)
        own = {s.reg for s in ss if s.kind == KIND_R and s.at is None}
        # a record never clobbers the value it stores: the row's own writes are busy after it
        assert not own & set(dead), (row, sorted(own & set(dead)))
        stored = {s.reg for s in ss if s.kind in (KIND_R, KIND_AR)}
        free = [r for r in dead if r not in stored]
        site, why_not = _site_of(free, set(free)), None
        if site is None and spill is not None:
            site, why_not = _spill_place(fl, spill, place, free, stored, forbid=forbid, live=live)
        if site is None:
            why = too_few_why(len(free), row, pos)
            if spill is not None:
                why += f", and the spill cannot free one ({why_not})"
            untraced += [{"row": s.row, "kind": KIND_NAMES.get(s.kind, "?"), "reg": s.reg, "why": why}
                         for s in ss]
            continue
        sites[place] = site
    untraced.sort(key=lambda u: (u["row"], u["kind"], u["reg"]))
    return sites, untraced


def _spill_place(fl, spill, place: Place, dead: Sequence[int], stored: Set[int], *, forbid, live
                 ) -> Tuple[Optional[DeadSite], Optional[str]]:
    """ktime D19 at a place short of dead registers: ``spill.choose`` retries the pick with live victims
    made free, and each victim the site takes is spilled. -> ``(site, None)`` or ``(None, why)``. The
    registers the place's records store are never victims, so every record stores the kernel's value."""
    row, pos = place
    hard = 0
    for r in stored:
        hard |= unit_bit(fl, "R", r)
    lanes = set(dead)

    def alloc(bits: int) -> Optional[DeadSite]:
        # the victims join the dead registers; the lane offset's fourth is never spilled for
        # A live value can be spilled, a register given back to the CTA cannot.
        top = fl.maxnreg.r_top(fl.maxnreg.row_cap[row])
        victims = {r for r in fl.free_units("R", 0) if (top is None or r <= top)
                   and bits & unit_bit(fl, "R", r)}
        return _site_of(sorted(lanes | victims), lanes)

    def used(site: DeadSite) -> int:
        bits = 0
        for r in site.regs:
            bits |= unit_bit(fl, "R", r)
        return bits
    at = Site("one", row, pos).slot
    got, vic = _spill.choose(fl, spill.ko, spill.book, lo=at, hi=at,
                             busy=site_units(fl, row, pos, forbid=forbid, live=live), extra_hard=hard,
                             alloc=alloc, used=used, sb=None, claims_busy=None,
                             explain="stored by the place's records")
    if got is None:
        return None, vic
    return replace(got, spill=tuple((v.reg, v.slot) for v in vic)), None


def untraced_rows(untraced: Sequence[dict]) -> List[int]:
    """The distinct rows ``untraced`` names, ascending."""
    return sorted({int(u["row"]) for u in untraced})
