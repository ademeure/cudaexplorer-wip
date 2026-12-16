"""ktime register planner: where every clock stamp lives until the exit (docs/KTIME_PLAN.md D3, D4.3, D7).

A store before the kernel ends would perturb the timing, so each stamp keeps a register
from its capture row to every EXIT and the epilogue stores them after the last user row.
"Is this unit free from here to every exit?" is the whole job. Liveness is one regflow
Program + Liveness per function, read directly: regflow_edge.region_facts rebuilds both
per call, which is the whole cost. A unit dead at the capture row can be live three rows
later, so freedom is the complement of busy over every row reachable from the capture.
Every planned home is live at every EXIT, so the epilogue takes its scratch from what is
free there minus the homes. Points that do not fit become ``leftover`` for shard.py.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from itertools import zip_longest
from typing import AbstractSet, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from .. import operation_budget as budget_clock
from ..inline_sass import regflow_edge as _rfe
from . import epilogue as _epi
from .epilogue import INPLACE_MIN_WORDS, WINDOW_TIERS, r_windows
from .liveness import _CF_ROOTS, FunctionLiveness
from .model import (Home, KtimeError, META_WORDS, PlannedPoint, Point, add_note, defers_barrier,
                    row_ref, SHAPE_BRACKET, SHAPE_SINGLE, SHAPE_WAITMOVE, SPAN_KINDS,
                    STORAGE_R, STORAGE_UR, STORAGE_RING, STORAGE_STORE, point_homes,
                    pre_pid, prod_pid, stg_store, STG_SHORT, LEND_SHORT)
from .reghome import (HOMES_AUTO, HOMES_AUTO_UNSAFE, HOMES_MODES, HOMES_REGISTER, HOMES_UNIFORM,
                      _Allocator, _Housed, _Site, _Stamp, _house, _immediate_note, _r_by_range,
                      no_r2ur_courier)

# D6's default cap on added issue slots, as a percent of rows. A caller policy: see insert_cap.
INSERT_BUDGET_PCT = 6.0

# A row reference in a reason (the reported case–#55); reasons repeated per point differ only there.
_REASON_ROW = re.compile(r"#\d+(?:–#\d+)?")
_GROUPS_KEPT = 16
_GROUP_ITEMS_KEPT = 64


def group_reasons(reasons: Sequence[str],
                  pids: Sequence[int]) -> List[dict]:
    """Identical refusal reasons as one entry each ({reason, count, points, rows}), most
    frequent first. Reasons differing only in row references group under ``#N``; points
    and rows keep the first 64, groups the first 16."""
    # key -> [count, distinct texts, distinct pids, distinct rows] (dicts keep first-seen order)
    acc: Dict[str, list] = {}
    for why, pid in zip(reasons, pids):
        a = acc.setdefault(_REASON_ROW.sub("#N", why), [0, set(), {}, {}])
        a[0] += 1
        a[1].add(why)
        a[2].setdefault(pid, None)
        a[3].update(dict.fromkeys(_REASON_ROW.findall(why)))
    groups = [{"reason": next(iter(texts)) if len(texts) == 1 else key, "count": n,
               "points": list(pts)[:_GROUP_ITEMS_KEPT], "rows": list(rows)[:_GROUP_ITEMS_KEPT],
               "n_points": len(pts), "n_rows": len(rows)}
              for key, (n, texts, pts, rows) in acc.items()]
    return sorted(groups, key=lambda g: -g["count"])[:_GROUPS_KEPT]


def grouped_reasons_text(groups: Sequence[dict], shown: int = 2,
                         names: int = 6) -> str:
    """``groups`` as message words: at most ``shown`` reasons, each with count and points."""
    def few(items, total, n):
        more = total - min(n, len(items))
        return (", ".join(str(x) for x in items[:n])
                + (f" +{more} more" if more > 0 else ""))
    parts = []
    for g in groups[:shown]:
        pts = g["points"]
        n_pts = g.get("n_points", len(pts))
        times = f"x{g['count']}, " if g["count"] > 1 else ""
        rows = (f"; #N is each one's row: "
                f"{few(g['rows'], g.get('n_rows', len(g['rows'])), 3)}"
                if "#N" in g["reason"] else "")
        parts.append(f"{g['reason']} ({times}point{'s' if n_pts > 1 else ''}"
                     f" {few(pts, n_pts, names)}{rows})")
    rest = len(groups) - shown
    tail = (f"; +{rest} other reason(s) in detail.reasons_grouped"
            if rest > 0 else "")
    return "; ".join(parts) + tail


def hidden_desc_arch(arch) -> bool:
    """Does a global memory op on ``arch`` read a UR descriptor pair its text does not print
    (sm_80/86/87/89: regflow ``program.is_hidden_desc_arch``)? There ktime's own global ops
    name their descriptor. Refuses ``ktime_arch`` when the regflow loaded predates
    the predicate."""
    hidden = getattr(_rfe.stall_mods()["program"], "is_hidden_desc_arch", None)
    if hidden is None:
        raise KtimeError(
            "ktime_arch",
            "the regflow loaded predates program.is_hidden_desc_arch, so "
            "ktime cannot tell whether a global memory op on "
            f"{arch} reads a descriptor its text does not print: update "
            "sass-isa")
    return bool(hidden(arch))


def hidden_desc_bases(texts: Sequence[str], ics: Optional[Sequence[int]],
                      arch: str) -> List[Optional[int]]:
    """Per row, the base UR of the descriptor pair the row's word reads without printing it
    (regflow ``program.hidden_desc_urs``), None for a row that reads none; all None off the
    hidden-descriptor arches. Refuses ``ktime_arch`` there without the words."""
    n = len(texts)
    if not hidden_desc_arch(arch):
        return [None] * n
    if ics is None or len(ics) != n:
        raise KtimeError(
            "ktime_arch",
            f"on {arch} global memory ops read a UR descriptor their text "
            f"does not print: reading the kernel's descriptor needs the "
            f"instruction words")
    prog = _rfe.stall_mods()["program"]
    out: List[Optional[int]] = []
    mask = (1 << 64) - 1
    for t, ic in zip(texts, ics):
        body = t.strip()
        if body.startswith("@"):
            body = body.split(None, 1)[1] if " " in body else ""
        root = body.split(None, 1)[0] if body else ""
        urs = prog.hidden_desc_urs(arch, root, (int(ic) & mask, int(ic) >> 64))
        out.append(urs[0] if urs else None)
    return out


# A memory op's descriptor, ``desc[URk]`` (not ``gdesc``/``idesc``).
_DESC_UR = re.compile(r"(?<![\w.])desc\[UR(\d+)\]")
_DESC_ANY = re.compile(r"(?<![\w.])desc\[[^\]]*\]")


def desc_plain(text: str) -> str:
    """``text`` without its ``desc[...]``: what nvdisasm prints for ptxas's word of a
    global-memory row on sm_80/sm_89 (ptxas_desc_rows)."""
    return _DESC_ANY.sub("", text)


def ptxas_desc_rows(texts: Sequence[str], arch: str
                    ) -> Optional[Tuple[List[bool], List[str]]]:
    """THE PTXAS WORD for the rows ktime and SASS Trace insert.

    On a hidden-descriptor arch a row of ours that names ``desc[URk]`` ships ptxas's word for
    it, not the assembler's: the same word with bit 101 cleared (regflow
    ``program.hidden_desc_word``), made where the row becomes a word (kernelbox recipe
    ``insert`` ``ptxas_desc``). nvdisasm prints that word without ``desc[URk]``. ->
    ``(flags, plain)``: per row, does it name one, and the text nvdisasm prints for it (its
    identity ledger). None off those arches, or when no row names one.

    Refuses ``ktime_arch`` for a root whose ptxas word is unproven (inline SASS's
    ``hidden_desc.ENCODABLE_ROOTS`` only) and for a row naming more than one descriptor: the
    word would be a guess."""
    if not any(_DESC_ANY.search(t) for t in texts) or not hidden_desc_arch(arch):
        return None
    from ..inline_sass.hidden_desc import ENCODABLE_ROOTS
    flags: List[bool] = []
    plain: List[str] = []
    for t in texts:
        named = _DESC_UR.findall(t)
        if not named:
            flags.append(False)
            plain.append(t)
            continue
        body = t.strip()
        if body.startswith("@"):
            body = body.split(None, 1)[1] if " " in body else ""
        root = body.split(None, 1)[0].split(".", 1)[0] if body else ""
        if (root not in ENCODABLE_ROOTS or len(named) != 1
                or len(_DESC_ANY.findall(t)) != 1):
            raise KtimeError(
                "ktime_arch",
                f"on {arch} ktime's {t.strip()!r} names its memory descriptor, and "
                f"its word must be ptxas's (bit 101 clear), which is proven for "
                f"{', '.join(sorted(ENCODABLE_ROOTS))} only, one desc[URk] each: "
                f"refusing rather than guess its descriptor field",
                {"arch": arch, "reason": "hidden_descriptor", "root": root})
        flags.append(True)
        plain.append(desc_plain(t))
    if not any(flags):
        return None
    return flags, plain


def insert_cap(n_rows: int, pct: float = INSERT_BUDGET_PCT) -> int:
    """D6's row cap for ``max_inserted_rows``. The planner never applies it itself: only the
    caller knows whether to drop points or split them over shards."""
    return int(n_rows * pct / 100.0)


@dataclass
class SentinelInit:
    """A zero init for one home; the planner proves the unit free from its row onward."""
    pid: int
    unit: str  # "R37" | "UR12"
    text: str  # "MOV R37, RZ" | "UMOV UR12, URZ"
    row: int = 0  # inserted before this row
    exits: Tuple[int, ...] = ()  # D5 zero ladder: the EXITs whose ladder writes it instead


@dataclass
class Leftover:
    """A point that did not fit, and why (shard.py's input)."""
    pid: int
    reason: str  # "no_home" | "insert_budget" | "no_row"
    detail: str


# D4.6: a dropped producer stamp's note clause and plan warning, spelled once here; the
# driver settles both against the shard that measures the point.
PROD_DROP_WARNING = "no producer stamp for point(s) "


def prod_drop_note(why: str) -> str:
    return "producer stamp dropped: " + why


def prod_drop_warning(dropped: List[Tuple[int, str]]) -> str:
    """The one warning for points whose producer stamp has no home (``dropped`` in rank order)."""
    return ("%s%s: the exposed wait is measured, the total latency is not "
            "(%s)" % (PROD_DROP_WARNING,
                      sorted(pid for pid, _w in dropped)[:8],
                      dropped[0][1][:160]))


@dataclass
class RegPlan:
    arch: str
    function: str
    planned: List[PlannedPoint] = field(default_factory=list)
    inits: List[SentinelInit] = field(default_factory=list)
    ladder: List[SentinelInit] = field(default_factory=list)  # D5 zero ladder
    leftover: List[Leftover] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    report: dict = field(default_factory=dict)
    # D8 "immediate" pids that really got a courier (stamp in a UR at the capture), and
    # why the others were denied (they keep an ordinary home).
    immediate: Set[int] = field(default_factory=set)
    immediate_denied: Dict[int, str] = field(default_factory=dict)
    # Clock words the slot needs (assign_slots: homes plus window alignment gaps) and the
    # windows as (base register, registers, first word).
    clock_words: int = 0
    windows: List[Tuple[int, int, int]] = field(default_factory=list)
    # D4.6: pid -> why this plan found no producer-stamp home; the driver keeps only the
    # measuring shard's drops.
    prod_dropped: Dict[int, str] = field(default_factory=dict)
    direct: Optional[object] = None  # D17: direct.DirectPlan.record

    @property
    def slots(self) -> int:
        """Homes the plan holds: the shard capacity (D6)."""
        return sum(len(h.slots) for p in self.planned
                   for h in point_homes(p))

    def slot_map(self) -> Dict[int, int]:
        """{key: clock word} per planned stamp, keyed as model.pre_pid / prod_pid name them."""
        out: Dict[int, int] = {}
        for p in self.planned:
            pid = p.point.pid
            # A D14 ring home owns no clock word.
            for h, key in ((p.home_pre, pre_pid(pid)), (p.home, pid), (p.home_prod, prod_pid(pid))):
                if h is not None and h.slots:
                    out[key] = h.slots[0]
        return out


def assign_slots(planned: Sequence[PlannedPoint],
                 blocked: Iterable[int] = ()) -> Tuple[int, list]:
    """Give every home its clock word so the exit block stores R homes without a MOV.

    Runs of consecutive R homes are cut into aligned windows (WINDOW_TIERS), widest first,
    each at the lowest aligned free word; UR homes take the lowest free words after them.
    Under the fragment gather only windows of 4 or 8 stay in place; narrower ones are
    gathered, so they need no alignment and come right after the wide windows. The hole
    fill gives an aligned quad holding such homes a 4-word window with each home at its
    own position, other gathered words filling its holes, while enough gathered words
    exist to fill them.

    -> (clock words, [(base register, registers, first word)]), counted from META_WORDS.
    """
    # Ring homes own no word, nor does a borrowed ring's courier (its last firing is the ring's
    # newest entry); a direct stamp's word comes from direct.plan_points.
    homes = [h for p in planned for h in point_homes(p)
             if h.storage not in (STORAGE_RING, STORAGE_STORE) and not h.borrowed]
    r_homes: Dict[int, Home] = {}
    others: List[Home] = []
    for h in homes:
        reg = h.regs_final()[0] if h.regs_final() else ""
        if h.storage == STORAGE_R and reg[:1] == "R" and reg[1:].isdigit():
            r_homes[int(reg[1:])] = h
        else:
            others.append(h)
    gathered = _epi.GATHER_FRAGMENTS
    layout = _SlotLayout(r_homes, filler=gathered)
    windows = r_windows(sorted(r_homes))
    for w in windows:
        if not gathered or len(w) >= INPLACE_MIN_WORDS:
            layout.place_window(w)
    if gathered:
        layout.place_fragments([w for w in windows if len(w) < INPLACE_MIN_WORDS],
                               spare=len(others), blocked=set(blocked))
    # Pair even-aligned UR homes (UR2k, UR2k+1) onto even-aligned slot pairs (2j, 2j+1) so
    # sm_120a emits MOV.64 and 4-lane STG.256 packs dense 32-word chunks.
    ur_homes: Dict[int, Home] = {}
    misc_others: List[Home] = []
    for h in others:
        reg = h.regs_final()[0] if h.regs_final() else ""
        if h.storage == STORAGE_UR and reg[:2] == "UR" and reg[2:].isdigit():
            u = int(reg[2:])
            if u not in ur_homes:
                ur_homes[u] = h
            else:
                misc_others.append(h)
        else:
            misc_others.append(h)
    ur_pairs: List[Tuple[Home, Home]] = []
    singletons: List[Home] = []
    used_ur: Set[int] = set()
    for u in sorted(ur_homes):
        if u in used_ur:
            continue
        if u % 2 == 0 and (u + 1) in ur_homes:
            ur_pairs.append((ur_homes[u], ur_homes[u + 1]))
            used_ur.update((u, u + 1))
        else:
            singletons.append(ur_homes[u])
            used_ur.add(u)
    singletons.extend(misc_others)
    # Fill isolated single-word holes (whose pair partner is already used) first so pairs
    # land on even boundaries without leaving zero holes inside hole-fill quads.
    for w in sorted(layout.holes):
        if w in layout.used or (w ^ 1) not in layout.used:
            continue
        if singletons:
            layout.place_at(singletons.pop(0), w)
        elif ur_pairs:
            h0, h1 = ur_pairs.pop()
            layout.place_at(h0, w)
            singletons.append(h1)
    for h0, h1 in ur_pairs:
        layout.place_pair(h0, h1)
    for h in singletons:
        layout.place_one(h)
    layout.close_gaps()
    used = layout.used
    end = max(used) + 1 if used else META_WORDS
    return end - META_WORDS, layout.placed


class _SlotLayout:
    """The clock words taken so far. ``holes`` are words kept for the hole fillers: only a
    gathered word (``filler``) may take one."""

    def __init__(self, r_homes: Dict[int, Home], *, filler: bool):
        self.r_homes, self.filler = r_homes, filler
        self.used: Set[int] = set()
        self.holes: Set[int] = set()
        self.placed: List[Tuple[int, int, int]] = []
        self.pair_ends: Dict[int, Home] = {}    # a pair's second word -> its home (close_gaps)

    def lowest_free(self, n: int, align: int, filler: bool = False) -> int:
        start = -(-META_WORDS // align) * align
        while any(start + k in self.used or (not filler and start + k in self.holes)
                  for k in range(n)):
            start += align
        return start

    def place_window(self, w: List[int]) -> None:
        """An in-place window at the lowest word its tier aligns."""
        word_align = next(a for n, _r, a in WINDOW_TIERS if n == len(w))
        start = self.lowest_free(len(w), word_align)
        for k, r in enumerate(w):
            self.r_homes[r].slots = (start + k - META_WORDS,)
            self.used.add(start + k)
        self.placed.append((w[0], len(w), start))

    def place_fragments(self, narrow: List[List[int]], *, spare: int,
                        blocked: Set[int]) -> None:
        """The gathered R homes: the hole-fill quads first, each home at its own position,
        then one word each."""
        frags = sorted(r for w in narrow for r in w)
        quads: Dict[int, List[int]] = {}
        for r in frags:
            quads.setdefault(r - r % 4, []).append(r)
        chosen = _hole_quads(quads, spare, blocked)
        for q in sorted(chosen):
            start = self.lowest_free(4, 4)
            for r in quads[q]:
                self.r_homes[r].slots = (start + r - q - META_WORDS,)
                self.used.add(start + r - q)
            self.holes.update(start + k for k in range(4) if start + k not in self.used)
            self.placed.append((q, 4, start))
        run_start = {w[0]: len(w) for w in narrow if w[0] - w[0] % 4 not in chosen}
        rem = [r for r in frags if r - r % 4 not in chosen]
        i = 0
        while i < len(rem):
            r = rem[i]
            has_iso_hole = any(w not in self.used and (w ^ 1) in self.used for w in self.holes)
            if (not has_iso_hole and r % 2 == 0 and i + 1 < len(rem) and rem[i + 1] == r + 1):
                word = self.place_pair(self.r_homes[r], self.r_homes[r + 1], filler=True)
                if r in run_start:
                    self.placed.append((r, run_start[r], word))
                if (r + 1) in run_start:
                    self.placed.append((r + 1, run_start[r + 1], word + 1))
                i += 2
                continue
            word = self.place_one(self.r_homes[r], filler=True)
            if r in run_start:
                self.placed.append((r, run_start[r], word))
            i += 1

    def place_at(self, h: Home, word: int) -> int:
        """One home at a specific free word; -> that word."""
        h.slots = (word - META_WORDS,)
        self.used.add(word)
        self.holes.discard(word)
        return word

    def place_pair(self, h0: Home, h1: Home, filler: Optional[bool] = None) -> int:
        """An even-aligned pair of homes at the lowest free even-aligned pair; -> first word."""
        word = self.lowest_free(2, 2, filler=self.filler if filler is None else filler)
        h0.slots = (word - META_WORDS,)
        h1.slots = (word + 1 - META_WORDS,)
        self.used.update((word, word + 1))
        self.holes.discard(word)
        self.holes.discard(word + 1)
        self.pair_ends[word + 1] = h1
        return word

    def close_gaps(self) -> None:
        """No pair may lengthen the record. A pair starts at an even word, so one that follows a
        lone word leaves the odd word between them empty, and where no later lone word fills it
        the record is a word longer than its homes. A record is a whole number of 8-word groups,
        so that word can cost every warp 32 bytes and a tight read-back budget its warps.
        The last pair gives up its second word to the gap."""
        while self.used:
            end = max(self.used)
            gap = next((w for w in range(META_WORDS, end) if w not in self.used), None)
            if gap is None or end not in self.pair_ends:
                return
            self.place_at(self.pair_ends.pop(end), gap)
            self.used.discard(end)
            # a run that no longer lies in consecutive words is no window of the report
            self.placed = [(r, n, word) for r, n, word in self.placed if not word <= end < word + n]

    def place_one(self, h: Home, filler: Optional[bool] = None) -> int:
        """One home at the lowest free word; -> that word."""
        word = self.lowest_free(1, 1, filler=self.filler if filler is None else filler)
        h.slots = (word - META_WORDS,)
        self.used.add(word)
        self.holes.discard(word)
        return word


def _hole_quads(quads: Dict[int, List[int]], spare: int, blocked: Set[int]) -> List[int]:
    """The aligned quads the hole fill stores whole: fullest first, while the other gathered
    words (``spare`` UR homes and the other fragments) can fill their holes. A quad whose
    hole is a blocked register (the exit block's, or past the ceiling) is never one."""
    cands = sorted((q for q, rs in quads.items()
                    if not any(q + k in blocked for k in range(4) if q + k not in rs)),
                   key=lambda q: (-len(quads[q]), q))
    chosen: List[int] = []
    need = 0
    for q in cands:
        avail = spare + sum(len(rs) for p, rs in quads.items() if p not in chosen and p != q)
        if need + 4 - len(quads[q]) > avail:
            break
        chosen.append(q)
        need += 4 - len(quads[q])
    return chosen


def _zero_chain(inits: List[SentinelInit]) -> List[SentinelInit]:
    """The zero inits in the order the emitter places them, so they issue one per cycle.

    A MOV R, RZ takes 2 cycles before another MOV and 1 before anything else (the issue
    law), so at each row R and UR zeros alternate, and in a run of R zeros every second
    one takes the FMA pipe (IMAD.MOV.U32, E0524). Order does not affect correctness."""
    by_row: Dict[int, List[SentinelInit]] = {}
    for si in inits:
        by_row.setdefault(si.row, []).append(si)
    out: List[SentinelInit] = []
    for row in sorted(by_row):
        group = by_row[row]
        rs = [si for si in group if not si.unit.startswith("UR")]
        us = [si for si in group if si.unit.startswith("UR")]
        chain = [si for pair in zip_longest(rs, us) for si in pair if si is not None]
        run = 0  # position in the current run of R zeros
        for si in chain:
            run = 0 if si.unit.startswith("UR") else run + 1
            if run:
                si.text = (f"IMAD.MOV.U32 {si.unit}, RZ, RZ, RZ" if run % 2 == 0
                           else f"MOV {si.unit}, RZ")
        out.extend(chain)
    return out


# D3 per-stamp home choice: after every point has a home, move courier stamps into an R
# free over their whole range. False plans as round 6 did (A/B, courier-mechanics tests).
R_BY_RANGE = True


def _zero_of(h: Home, pid: int, inits: List[SentinelInit],
             ladder: List[SentinelInit]) -> Optional[SentinelInit]:
    """Append the zero a home needs (D3 sentinel or D5 ladder) and return it, else None."""
    if h.init not in ("sentinel", "ladder"):
        return None
    unit = h.regs[-1]
    zero = SentinelInit(pid, unit, ("UMOV %s, URZ" if unit.startswith("UR")
                                    else "MOV %s, RZ") % unit,
                        row=h.init_row or 0, exits=tuple(h.ladder))
    (ladder if h.init == "ladder" else inits).append(zero)
    return zero


def _stg_store_pick(fl: FunctionLiveness, row: int, words: int, free=None) -> tuple:
    """``((even R pair, (R a stamp word)), "")`` for a ring point's STG store (THE STG STORE,
    D8), or ``(None, why)``: registers dead at ``row``, where the point's last capture is
    inserted, by the function's liveness, and of those the ones ``free(unit)`` passes (the home
    planner's allocator; None: liveness alone)."""
    dead = [u for u in fl.free_units("R", fl.busy_rows((row,))) if free is None or free(u)]
    pair = next((u for u in dead if u % 2 == 0 and u + 1 in dead), None)
    data = [u for u in dead if pair is None or u not in (pair, pair + 1)][:words]
    if pair is not None and len(data) == words:
        return (pair, tuple(data)), ""
    pairs = sum(1 for u in dead if u % 2 == 0 and u + 1 in dead)
    return None, (f"{STG_SHORT} an even R pair and {words} more R dead at {row_ref(row)} (this "
                  f"arch has no USTGR, so each firing is stored with STG), and {len(dead)} R "
                  f"({pairs} even pair(s)) are dead" + (" and free there" if free else " there"))


def stg_store_short(fl: FunctionLiveness, row: int) -> str:
    """Why the function's liveness alone denies a ring point whose last capture is inserted at
    ``row`` the least STG store, the pair and one stamp word, or ""
    (loopmodes.stg_store_candidates, before the rings are seated)."""
    return _stg_store_pick(fl, row, 1)[1]


def ur_lend_short(fl: FunctionLiveness, windows: Sequence[Tuple[int, int]],
                  held: Iterable[int] = (), stamps: bool = True) -> str:
    """Why the function's liveness alone denies a ring point's firing the uniform registers it
    borrows (THE BORROWED RING, D8), or "" (loopmodes._seat_rings, before the home planner).
    ``windows``: per stamp, the first and last row its UR is held across, the last stamp last
    (``_HomePlanner._try_stamps``); ``held``: the URs the ring setup and the counters own;
    ``stamps`` False: an anchor's ring, which borrows its address pair alone. It
    lends as the home planner does, on an allocator that holds nothing else, so it never drops
    a point the planner would seat."""
    t = _Allocator()
    t.ur = {int(u): -1 for u in held}
    last = windows[-1][1]
    if t.lend_pair(fl, last, -1) is None:
        return (f"{LEND_SHORT} an even UR pair dead at {row_ref(last)} for the firing's "
                f"address, and the {len(t.lendable(fl, last, last))} UR(s) dead there hold none")
    for lo, hi in (windows if stamps else ()):
        dead = t.lendable(fl, lo, hi)
        if not dead:
            where = row_ref(lo) if lo == hi else f"{row_ref(lo)} to {row_ref(hi)}"
            return (f"{LEND_SHORT} a UR a stamp dead at {where} beside its address pair, and "
                    f"none is dead there")
        t.lend_ur(dead[0], lo, hi, -1)
    return ""


def _stamps_of(point: Point, chained: bool = False) -> List[_Stamp]:
    """Where this point's captures go; each is inserted before the row named. ``chained``
    (D4.5): the pre stamp is the previous wait's."""
    if point.shape == SHAPE_SINGLE:
        return [_Stamp("s", point.row, point.row + 1)]
    lo, hi = point.span if point.span else (point.row, point.row)
    if point.shape == SHAPE_WAITMOVE and chained:
        return [_Stamp("post", lo, lo + 1)]
    if point.shape == SHAPE_WAITMOVE:
        return [_Stamp("pre", lo, lo + 1), _Stamp("post", lo, lo + 1)]
    if point.shape == SHAPE_BRACKET and point.post_rows:
        # D9 peeled try + retry loop: post after each way out; the pre's R2UR is pushed past
        # the try block's branch, out of the measured window.
        first_out = point.post_rows[0] + 1
        return [_Stamp("pre", lo, first_out, dominator_row=lo),
                _Stamp("post", first_out, first_out + 1,
                       rows=tuple(r + 1 for r in point.post_rows),
                       dominator_row=lo)]
    if point.shape == SHAPE_BRACKET:
        post = hi + 1
        # The pre's R2UR must not land inside the measured window.
        return [_Stamp("pre", lo, post + 1), _Stamp("post", post, post + 1)]
    raise ValueError(f"unknown capture shape {point.shape!r} on point "
                     f"{point.pid}")


def plan_registers(texts: Sequence[str], addrs: Sequence[int], his: Sequence[int], *,
                   points: Sequence[Point], **options) -> RegPlan:
    """Give every point a home, or say exactly why it has none.

    ``texts``/``addrs``/``his`` are one function's rows, real byte offsets and high
    control words; ``cfg`` is the caller's CFG, cross-checked only. ``bound_units`` are
    never free; a supplied ``liveness`` must match every input (omitted bound_units keep
    its reservations). ``exit_units`` are never full-range homes. ``grow`` /
    ``declared_regcount`` set the declaration (D7). ``prefer_r`` tries R homes before UR
    couriers; ``homes`` forces the mode; ``direct_ur`` allows CS2UR homes (these are the
    ``options``, _home_planner's keywords).

    ``ring_homes`` (D14): {pid: batch registers}; ring points get no home search and no
    clock word, and two stamps naming one (tag, word) share a Home. ``ring_prod``: where a
    ring point's producer sample lives (D4.6).

    The shared capture: a stamp whose capture lands at the slot of one already planned
    rides that Home (one CS2R, one word), if neither carries a wait of its own.

    Points that do not fit go to ``leftover``; only "nothing fits" refuses (ktime_no_budget).
    """
    return _home_planner(texts, addrs, his, **options).plan(points)


def leftover_of(texts: Sequence[str], addrs: Sequence[int], his: Sequence[int], *,
                points: Sequence[Point], **options) -> List[Leftover]:
    """``plan_registers(...).leftover``, without the phases that change no leftover, unless
    the per-stamp pass may take a note clause back from a shared Point
    (_HomePlanner.leftover_after). Outside a direct trial, which plans in full
    (_direct_register_plan), a trial's shard count (regsearch._shards_of) and its checks that
    an exit point homes alone read nothing else of their plans. Its other points' checks plan
    beside the anchors (plans_beside)."""
    hp = _home_planner(texts, addrs, his, **options)
    order = _plan_order(points)
    hp.place_all(order)
    return hp.leftover_after(order, points)


def plans_beside(texts: Sequence[str], addrs: Sequence[int], his: Sequence[int], *,
                 points: Sequence[Point], **options
                 ) -> Callable[..., Union[RegPlan, List[Leftover]]]:
    """``q -> plan_registers(texts, addrs, his, points=[*points, q], **options)``, with
    ``points`` placed once rather than once per q: shardplan._unhomable plans thousands of
    points one at a time beside the anchors.

    Each q the plan order puts after all of ``points`` goes on a fork of the planner that
    placed them (homes and zero inits copied, the Points shared). Placing them wrote note
    clauses on the shared Points, which a later phase may take back (reghome._r_by_range),
    so each later q writes them again first, as its plan from scratch does. Any other q is
    planned from scratch. The points keep their shapes while this is in use (one trial).

    ``leftover_only``: q's plan's leftover alone (_HomePlanner.leftover_after), not the plan."""
    empty = _home_planner(texts, addrs, his, **options)
    core, core_order = list(points), _plan_order(points)
    placed: Optional[_HomePlanner] = None

    def plan_with(q: Point, leftover_only: bool = False) -> Union[RegPlan, List[Leftover]]:
        nonlocal placed
        both = core + [q]
        order = _plan_order(both)
        if order[-1] is not q or any(a is not b for a, b in zip(order, core_order)):
            hp = empty.fork()
            hp.place_all(order)
            return hp.leftover_after(order, both) if leftover_only else hp.finish(order, both)
        if placed is None:
            base = empty.fork()
            base.note_log = []
            base.place_all(core_order)
            placed = base
        else:
            for point, clause in placed.note_log:
                point.note = add_note(point.note, clause)
        hp = placed.fork()
        hp.place_all([q])
        return hp.leftover_after(order, both) if leftover_only else hp.finish(order, both)
    return plan_with


def _home_planner(texts: Sequence[str], addrs: Sequence[int],
                  his: Sequence[int], *, arch: str, regcount: int,
                  cfg, function: str = "kernel",
                  bound_units: Iterable[str] = (),
                  max_inserted_rows: Optional[int] = None,
                  liveness: Optional[FunctionLiveness] = None,
                  immediate_pids: Iterable[int] = (),
                  lend_pids: Iterable[int] = (),
                  chained: Iterable[int] = (),
                  exit_units: Iterable[str] = (),
                  grow: bool = False,
                  declared_regcount: Optional[int] = None,
                  prefer_r: bool = False,
                  direct_ur: bool = False,
                  homes: str = HOMES_AUTO,
                  ring_homes: Optional[Dict[int, tuple]] = None,
                  ring_prod: Optional[Dict[int, tuple]] = None,
                  branch_targets: Optional[Iterable[int]] = None,
                  keep_uniform: Iterable[int] = (),
                  r_by_range: Optional[bool] = None,
                  indirect_targets: Optional[Dict[int, Sequence[int]]] = None
                  ) -> "_HomePlanner":
    """plan_registers's planner before it places a point: the inputs checked, the liveness
    built unless one is supplied, and the caller's CFG read."""
    if len(his) != len(texts):
        raise ValueError(
            f"his ({len(his)}) must have one control word per row ({len(texts)})")
    if homes not in HOMES_MODES:
        raise ValueError(
            f"homes must be one of {', '.join(HOMES_MODES)}, not {homes!r}")
    bound_units = tuple(bound_units)
    if liveness is not None:
        bound_units = bound_units or liveness.bound_units
        liveness._check_inputs(texts, addrs, his, arch=arch,
                               regcount=regcount, function=function,
                               bound_units=bound_units, grow=grow,
                               declared_regcount=declared_regcount)
    fl = liveness or FunctionLiveness(
        texts, addrs, arch=arch, regcount=regcount, function=function,
        bound_units=bound_units, his=his, grow=grow,
        declared_regcount=declared_regcount, branch_targets=branch_targets,
        indirect_targets=indirect_targets)
    warnings: List[str] = []
    _check_caller_cfg(cfg, fl, warnings)
    return _HomePlanner(fl, arch=arch, function=function, regcount=regcount, homes=homes,
                        prefer_r=prefer_r, direct_ur=direct_ur,
                        by_range=R_BY_RANGE if r_by_range is None else bool(r_by_range),
                        max_rows=max_inserted_rows, immediate_pids=immediate_pids,
                        lend_pids=lend_pids,
                        chained=chained, exit_units=exit_units, ring_homes=ring_homes,
                        ring_prod=ring_prod, keep_uniform=keep_uniform, warnings=warnings)


def _ur_short(fl: FunctionLiveness, hp: "_HomePlanner", risky: list, homes: str) -> bool:
    """D7: the search also plans R-first only where URs ran short: no spare UR, a denied D8
    home, or a lane-varying point in an R."""
    ur_spare = hp.alloc.ur_homes(fl.free_units("UR", fl._all_busy))
    return bool(not ur_spare or hp.immediate_denied or (risky and homes == HOMES_AUTO))


@dataclass
class _Housing:
    """One trial of a point's stamps on a copy of the allocator. On a failure ``why`` is
    "label: reason" of the stamp that found no home, ``reason`` the bare reason."""
    alloc: _Allocator
    homes: List[Home]
    sites: List[_Site]
    why: str = ""
    reason: str = ""
    # THE STG STORE: (even R pair, (R a stamp word)) of a ring point (_seat_stg_store)
    store: Optional[tuple] = None
    # THE BORROWED RING: the even UR pair lent for the firing's address (_try_stamps)
    store_urs: Optional[int] = None

    def rows(self) -> int:
        """Rows it adds: the capture sites, the sentinel zeros, and the rows an STG store adds
        to a ring's firing (the address pair's two copies, a copy a word, and the NOP). A
        borrowed ring's USTGR firing adds the row that reaches its place in the record, and the
        NOP."""
        return (sum(s.n for s in self.sites)
                + sum(1 for h in self.homes if h.init == "sentinel")
                + (3 + len(self.store[1]) if self.store else
                   2 if self.store_urs is not None else 0))


class _HomePlanner:
    """One plan_registers call's state: the allocator, the points placed, their zero inits,
    and the rows added against ``max_rows``.

    Anchors are placed first (they ride in every shard), then by rank; producer stamps (D4.6)
    go in after every wait has its homes; the per-stamp pass (D3) then moves courier stamps
    into Rs free over their whole range."""

    def __init__(self, fl: FunctionLiveness, *, arch: str, function: str, regcount: int,
                 homes: str, prefer_r: bool, direct_ur: bool,
                 by_range: bool, max_rows: Optional[int], immediate_pids, lend_pids=(), chained,
                 exit_units,
                 ring_homes, ring_prod, keep_uniform, warnings: List[str]):
        self.fl, self.stalls, self.n = fl, fl._stalls, fl.n
        self.arch, self.function, self.regcount = arch, function, regcount
        self.homes, self.prefer_r, self.direct_ur = homes, prefer_r, direct_ur
        self.by_range, self.max_rows = by_range, max_rows
        self.want_immediate = {int(x) for x in immediate_pids}
        # THE BORROWED RING (D8): the ring points whose firing borrows its address pair and its
        # stamps' URs where they are dead at its own rows (_try_stamps)
        self.lend = {int(x) for x in lend_pids} & self.want_immediate
        self.chained = {int(x) for x in chained}
        self.ring_homes = dict(ring_homes or {})
        self.ring_prod = dict(ring_prod or {})
        self.keep_uniform = set(keep_uniform) | self.want_immediate
        self.warnings = warnings
        self.alloc = _Allocator(no_home={int(u[1:]) for u in exit_units
                                         if u[:1] == "R" and u[1:].isdigit()},
                                fl=fl if by_range else None)
        self.planned: List[PlannedPoint] = []
        self.leftover: List[Leftover] = []
        self.inits: List[SentinelInit] = []
        self.ladder: List[SentinelInit] = []  # D5 zero ladder
        self.housed: List[_Housed] = []
        self.inserted_rows = 0
        self.next_slot = 0
        self.fail_reasons: List[str] = []
        self.fail_pids: List[int] = []
        self.immediate: Set[int] = set()
        self.immediate_denied: Dict[int, str] = {}
        self.prod_dropped: List[Tuple[int, str]] = []
        self.moved = 0
        self._ring_words: Dict[tuple, Home] = {}
        self._slots: dict = {}  # _capture_at's memo; ``points`` outlive this plan
        # plans_beside's anchors: the note clauses placing them wrote, in order.
        self.note_log: Optional[List[Tuple[Point, str]]] = None
        # The warnings every plan starts with.
        if self.want_immediate and self.homes == HOMES_REGISTER:
            # A D8 point storing every firing reads its stamp from a UR at the capture site,
            # so it keeps the courier in every mode.
            self.warnings.append(
                "homes='register' keeps the uniform courier of the loop points that store "
                "every firing (pids %s): a ring or a totals sum reads the stamp from a uniform "
                "register at the capture site" % (sorted(self.want_immediate)[:8],))

    def plan(self, points: Sequence[Point]) -> RegPlan:
        """Every phase in order: points, then the phases ``finish`` runs."""
        order = _plan_order(points)
        self.place_all(order)
        return self.finish(order, points)

    def place_all(self, order: Sequence[Point]) -> None:
        # Budget check once per point: big kernels spend most of a trial here (Llama decode).
        for point in order:
            budget_clock.left()
            self.place(point)

    def finish(self, order: Sequence[Point], points: Sequence[Point]) -> RegPlan:
        """The plan once ``order`` (``points`` in plan order) is placed: an early per-stamp
        pass for the homeless, producer stamps, the per-stamp pass proper, then the warnings,
        the clock words and the report."""
        return self._finish_settled(order, points, self._settle_leftover(order))

    def leftover_after(self, order: Sequence[Point], points: Sequence[Point]) -> List[Leftover]:
        """``finish(order, points).leftover``, which is all shardplan._unhomable reads of its
        thousands of plans and regsearch._shards_of of its shard plans. The early per-stamp
        pass and the producer stamps settle it; the phases after them (the per-stamp pass
        proper, the warnings, the clock words and the report) change no leftover and nothing
        outside this planner, unless the pass may take a note clause back from a shared Point,
        and then they run as ``finish`` runs them."""
        saved = self._settle_leftover(order)
        if self.by_range and any(_immediate_note(pp.point) for pp in self.planned):
            return self._finish_settled(order, points, saved).leftover
        if points and not self.planned:
            raise _no_budget_refusal(self.fl, points, self.fail_reasons, self.fail_pids,
                                     self.homes)
        return self.leftover

    def _settle_leftover(self, order: Sequence[Point]) -> int:
        """The phases that decide ``leftover``: the early per-stamp pass for the homeless, then
        the producer stamps. -> rows saved but not yet counted."""
        saved = self._replace_homeless(order)
        self.place_producers()
        return saved

    def _finish_settled(self, order: Sequence[Point], points: Sequence[Point],
                        saved: int) -> RegPlan:
        """``finish`` once ``_settle_leftover`` has run and saved ``saved`` rows."""
        moved, saved2 = self._stamp_pass() if self.by_range else (0, 0)
        self.moved += moved
        self.inserted_rows -= saved + saved2
        if self.moved:
            self.inits[:] = _zero_chain(self.inits)
        risky = self.warn_lane_varying()
        if not points:
            self.warnings.append("no points were passed, so nothing was planned")
        if points and not self.planned:
            raise _no_budget_refusal(self.fl, points, self.fail_reasons, self.fail_pids,
                                     self.homes)
        self.warn_left_out(points)
        # Lay out the clock words so the block stores R-home windows in place (D5); the exit
        # block's units and everything past the ceiling are no hole-fill candidates.
        clock_words, windows = assign_slots(self.planned, blocked=set(self.alloc.no_home)
                                            | set(range(self.fl.budget_units.r_max + 1, 256)))
        plan = RegPlan(arch=self.arch, function=self.function, planned=self.planned,
                       inits=self.inits, ladder=self.ladder, leftover=self.leftover,
                       warnings=self.warnings,
                       immediate=self.immediate, immediate_denied=self.immediate_denied,
                       clock_words=clock_words, windows=windows,
                       prod_dropped=dict(self.prod_dropped))
        plan.report = _plan_report(self.fl, self, points, self.regcount, clock_words, windows,
                                   ur_short=_ur_short(self.fl, self, risky, self.homes))
        return plan

    def fork(self) -> "_HomePlanner":
        """A planner that goes on from this one's state and leaves it as it is. The later
        phases rehome stamps, number their words and rename zero inits in place, so every home
        (once: a shared capture stays shared), planned point, zero init and housed stamp is
        copied; the Points are shared, as in any plan."""
        new = copy.copy(self)
        twins: Dict[int, object] = {}

        def twin(x):
            if x is not None and id(x) not in twins:
                twins[id(x)] = copy.copy(x)
            return None if x is None else twins[id(x)]

        new.planned = [copy.copy(pp) for pp in self.planned]
        for pp in new.planned:
            pp.home_pre, pp.home = twin(pp.home_pre), twin(pp.home)
            pp.home_prod = twin(pp.home_prod)
        new.housed = [_Housed(twin(x.home), x.stamp, x.point, twin(x.init), x.forced)
                      for x in self.housed]
        new.inits, new.ladder = [twin(z) for z in self.inits], [twin(z) for z in self.ladder]
        new._ring_words = {k: twin(h) for k, h in self._ring_words.items()}
        new.alloc, new._slots = self.alloc.copy(), dict(self._slots)
        new.warnings, new.leftover = list(self.warnings), list(self.leftover)
        new.fail_reasons, new.fail_pids = list(self.fail_reasons), list(self.fail_pids)
        new.immediate, new.immediate_denied = set(self.immediate), dict(self.immediate_denied)
        new.prod_dropped, new.note_log = list(self.prod_dropped), None
        return new

    def _note(self, point: Point, clause: str) -> None:
        """Add ``clause`` to the point's note, and to ``note_log`` when there is one."""
        point.note = add_note(point.note, clause)
        if self.note_log is not None:
            self.note_log.append((point, clause))

    def _replace_homeless(self, order) -> int:
        """Early per-stamp pass: a homeless point (or one the row cap left out) may have lost
        the last free UR or row to a stamp an R can hold. Move those, then place them again.
        -> rows saved but not yet counted."""
        homeless = {lo.pid for lo in self.leftover if lo.reason in ("no_home", "insert_budget")}
        if not homeless or not self.by_range:
            return 0
        self.moved, saved = self._stamp_pass()
        if not self.moved:
            return saved
        self.inserted_rows -= saved
        self.leftover[:] = [lo for lo in self.leftover if lo.pid not in homeless]
        for point in order:
            if point.pid in homeless:
                budget_clock.left()
                self.place(point)
        return 0

    def _stamp_pass(self) -> Tuple[int, int]:
        return _r_by_range(self.fl, self.stalls, self.alloc, self.housed, self.planned,
                           homes=self.homes, keep_uniform=self.keep_uniform)

    def place(self, point: Point) -> None:
        """Home every stamp of ``point``, or record why not in ``leftover``."""
        try:
            stamps = _stamps_of(point, point.pid in self.chained)
        except ValueError as e:
            self.leftover.append(Leftover(point.pid, "no_row", str(e)))
            return
        if point.pid in self.ring_homes:
            self._place_ring(point, stamps)
            return
        shared = self._shared_homes(point, stamps)
        bad_row = [s for s in stamps if not (0 <= s.row < self.n)]
        if bad_row:
            self.leftover.append(Leftover(
                point.pid, "no_row",
                f"capture row {row_ref(bad_row[0].row)} is outside the function's "
                f"{self.n} rows"))
            return
        self._warn_split_bracket(point, stamps)
        housed = self._housing(point, stamps, shared)
        if housed is None:
            return
        housing, own_stamps, shared = housed
        self._commit(point, stamps, own_stamps, shared, housing)

    def _place_ring(self, point: Point, stamps: List[_Stamp]) -> None:
        """D14: one batch register per stamp; no slot, courier or init."""
        regs = tuple(self.ring_homes[point.pid])
        if len(regs) != len(stamps):
            self.leftover.append(Leftover(
                point.pid, "no_home",
                f"ring batch names {len(regs)} register(s) for {len(stamps)} stamp(s) "
                f"(driver bug)"))
            return
        self.planned.append(_planned_point(point, [self._ring_home(r) for r in regs]))

    def _ring_home(self, desc) -> Tuple[Home, bool]:
        """(home, shared) of one ring word; shared when another stamp owns its (tag, word)."""
        if not isinstance(desc, tuple):
            return Home(storage=STORAGE_RING, regs=(f"R{desc}",)), False
        r, tag, word = desc
        key = (int(tag), int(word))
        if key in self._ring_words:
            return self._ring_words[key], True
        h = Home(storage=STORAGE_RING, regs=(f"R{r}",))
        self._ring_words[key] = h
        return h, False

    def _shared_homes(self, point: Point, stamps: List[_Stamp]) -> Dict[str, Home]:
        """{stamp label: a planned home captured at the same slot} (the shared capture)."""
        out: Dict[str, Home] = {}
        if point.pid in self.chained:
            return out
        for stamp, slot in zip(stamps, _stamp_slots(self.fl, point, stamps, self.want_immediate)):
            if slot is None:
                continue
            h = _capture_at(self.fl, self.planned, slot, self._slots, self.want_immediate,
                            rings=self.immediate)
            if h is not None:
                out[stamp.label] = h
        return out

    def _warn_split_bracket(self, point: Point, stamps: List[_Stamp]) -> None:
        if point.shape != SHAPE_BRACKET or point.kind in ("mbar_wait", "bar", "sass_block",
                                                          "bracket"):
            return
        pre_row, post_row = stamps[0].row, stamps[1].row
        if self.fl.cfg.block_of[pre_row] != self.fl.cfg.block_of[post_row]:
            self.warnings.append(
                f"point {point.pid}: {row_ref(post_row)} starts a new block, so the post stamp "
                f"fires only on the fall-through path out of {row_ref(post_row - 1)}")

    def _try_stamps(self, point: Point, stamps: List[_Stamp], force: bool,
               r_first: Optional[bool] = None, lend: bool = False) -> _Housing:
        """House ``stamps`` on a fresh copy of the allocator, stopping at the first failure.

        ``lend`` (THE BORROWED RING, D8): the point's firing borrows its uniform registers. Its
        rows follow the last stamp's capture with no row of the kernel's between, and its
        closing NOP waits until the stores have read every one of them
        (epilogue.ring_store_rows), so the address pair needs only to be dead at that
        capture's row, and so does that stamp's UR. An earlier stamp's UR (a pair's pre) is
        held from its own capture's row to that one, across the kernel's row between. The
        pair is lent first, so no stamp breaks the only even pair. An anchor's stamps keep
        their homes to every EXIT, since the merge aligns the shards on its clock words, so its
        firing borrows the pair alone."""
        t = self.alloc.copy()
        out = _Housing(t, [], [])
        last = stamps[-1].row if lend else None
        if lend:
            out.store_urs = t.lend_pair(self.fl, last, point.pid)
            if out.store_urs is None:
                n = len(t.lendable(self.fl, last, last))
                out.why = out.reason = (
                    f"{LEND_SHORT} an even UR pair dead at {row_ref(last)} for the firing's "
                    f"address, and the {n} UR(s) dead and free there hold none")
                return out
        for stamp in stamps:
            home, site_rows, reason = _house(
                self.fl, self.stalls, t, stamp, point.pid, force_immediate=force,
                prefer_r=self.prefer_r if r_first is None else r_first,
                direct_ur=self.direct_ur, homes=self.homes, divergent=point.lane_varying,
                lend=(stamp.row, last) if lend and not point.anchor else None)
            if home is None:
                across = next((w for w in map(self.fl.opaque_words, stamp.rows or (stamp.row,))
                               if w), None)
                out.why = f"{stamp.label}: {reason}" + (f" ({across})" if across else "")
                out.reason = reason
                break
            out.homes.append(home)
            out.sites.extend(site_rows)
        return out

    def _housing(self, point: Point, stamps: List[_Stamp], shared: Dict[str, Home]
                 ) -> Optional[Tuple[_Housing, List[_Stamp], Dict[str, Home]]]:
        """(the housing a point keeps, the stamps it houses, the homes its other stamps ride), or
        None (recorded in ``leftover``). ``shared``: the homes its stamps may ride.

        THE RING'S OWN CAPTURES: a D8 ring point writes every stamp's capture itself, a
        CS2R that waits on the ring's scoreboard and an R2UR (emit_loops._ring_capture_rows),
        whatever the plan says of a shared capture. So as a ring point it rides no neighbour's
        home and houses every stamp in a courier of its own, and no later point rides its homes
        (_capture_at). Riding a neighbour's R home wrote ``R2UR R33, R33``; riding a courier
        home wrote the capture twice into one home, and one of the two points read the other's
        clock. The ring is denied when a stamp comes back with no courier (a multi-site
        stamp's R home, reghome._house_multi). A point the ring is denied is planned as any
        other point is, rides included, and a point is a ring point (``immediate``) only once
        it is placed: one the row cap leaves out is placed again (_replace_homeless), and may
        be denied the ring then."""
        ring = False
        own = [st for st in stamps if st.label not in shared]
        if point.pid in self.want_immediate:
            got = self._try_stamps(point, stamps, True, lend=point.pid in self.lend)
            why = got.why or next(
                (f"{st.label}: its home {', '.join(h.regs)} has no courier, and a ring stores "
                 f"each stamp through one" for st, h in zip(stamps, got.homes) if not h.courier),
                "")
            if not why and stg_store(self.arch):
                why = self._seat_stg_store(point, stamps, got)
            if not why:
                ring, own, shared = True, stamps, {}
            else:
                self.immediate_denied[point.pid] = why
        if not ring:
            got = self._try_stamps(point, own, False)
        if got.why and not ring and self.homes != HOMES_REGISTER:
            # Last resort: every capture pins the R2UR feed floor and moves at once, so a
            # courier R is needed for one row only. Never in "register" mode.
            again = self._try_stamps(point, own, True)
            if not again.why:
                self._note(point, "immediate couriers: no register window for a later move ("
                           + got.why + ")")
                got = again
        if got.why:
            self.leftover.append(Leftover(point.pid, "no_home", got.why))
            self.fail_reasons.append(got.why)
            self.fail_pids.append(point.pid)
            return None
        cap = self.max_rows
        if (cap is not None and not ring and self.by_range
                and self.inserted_rows + got.rows() > cap
                and self.homes in (HOMES_AUTO, HOMES_AUTO_UNSAFE) and not self.prefer_r):
            # Under the row cap an R home costs one row where a courier costs two.
            r_first = self._try_stamps(point, own, False, r_first=True)
            if not r_first.why and self.inserted_rows + r_first.rows() <= cap:
                got = r_first
        if cap is not None and self.inserted_rows + got.rows() > cap:
            self.leftover.append(Leftover(
                point.pid, "insert_budget",
                f"{got.rows()} more rows would pass the cap of {cap} inserted rows"))
            return None
        if ring:
            self.immediate.add(point.pid)
            self.immediate_denied.pop(point.pid, None)
        return got, own, shared

    def _seat_stg_store(self, point: Point, stamps: List[_Stamp], got: _Housing) -> str:
        """THE STG STORE (D8): take the registers a ring point's store rows write on an
        arch with no USTGR (epilogue.ring_store_rows), an even R pair for the firing's address
        and an R a stamp word, on ``got``'s allocator. -> "" once ``got.store`` holds them, or
        why the point is denied the ring.

        They are couriers, as the capture's R is (reghome._immediate_courier): the store rows
        follow the last stamp's capture with no row of the kernel's between, and the firing's
        closing NOP waits until the stores have read them, so each needs only to be dead across
        that capture's insertion point by the function's liveness, and free there in the
        allocator. The point's own capture R at that row may serve again, since its R2UR has
        read it before the first store row. A ring point's stamp has one capture site."""
        row, t, pid = stamps[-1].row, got.alloc, point.pid
        got.store, why = _stg_store_pick(self.fl, row, len(stamps),
                                         lambda u: t.r_window_free(u, row, row, share=pid))
        if got.store is not None:
            pair, data = got.store
            for u in (pair, pair + 1, *data):
                t.take_r_window(u, row, row, pid)
        return why

    def _commit(self, point: Point, stamps: List[_Stamp], own: List[_Stamp],
                shared: Dict[str, Home], got: _Housing) -> None:
        self.alloc.adopt(got.alloc)
        self.inserted_rows += got.rows()
        for h, st in zip(got.homes, own):
            if not h.borrowed:   # THE BORROWED RING: no clock word and no zero
                self._own_slot(h, st, point, forced=point.pid in self.immediate)
        own_iter = iter(got.homes)
        pp = _planned_point(point, [(shared[st.label], True) if st.label in shared
                                    else (next(own_iter), False) for st in stamps])
        if shared:
            self._note(point, "shared capture: the %s stamp rides a neighbour's (one CS2R, one "
                       "word)" % " and ".join({"s": "single"}.get(k, k) for k in sorted(shared)))
        pp.store_regs, pp.store_urs = got.store, got.store_urs
        self.planned.append(pp)
        if (point.lane_varying and self.homes == HOMES_AUTO
                and all(h.storage == STORAGE_UR and not h.borrowed for h in got.homes)):
            self._note(point, "uniform home: the point is inside a divergent region, so its "
                       "stamp reaches the exit block through an R2UR that reads an active lane")

    def _own_slot(self, home: Home, stamp: _Stamp, point: Point, forced: bool = False) -> None:
        """Give a new home the next clock slot and the zero it needs."""
        home.slots = (self.next_slot,)
        self.next_slot += 1
        si = _zero_of(home, point.pid, self.inits, self.ladder)
        self.housed.append(_Housed(home, stamp, point, si, forced=forced))

    def place_producers(self) -> None:
        """D4.6 producer stamps, lowest rank dropped first under a short budget, never a wait
        itself. A stamp where another already sits rides it."""
        for pp in sorted(self.planned, key=lambda q: (-q.point.rank, q.point.pid)):
            budget_clock.left()
            why = self._place_producer(pp)
            if why is not None:
                self.prod_dropped.append((pp.point.pid, why))
        if not self.prod_dropped:
            return
        by_pid = {pp.point.pid: pp for pp in self.planned}
        for pid, why in self.prod_dropped:
            note = prod_drop_note(why)
            pt = by_pid[pid].point
            # Every plan's drops are recorded so the driver can take back the ones the
            # measuring shard did not make.
            written = tuple(getattr(pt, "prod_drop_notes", ()) or ())
            if note not in written:
                pt.prod_drop_notes = written + (note,)
            pt.note = add_note(pt.note, note)
        self.warnings.append(prod_drop_warning(self.prod_dropped))

    def _place_producer(self, pp: PlannedPoint) -> Optional[str]:
        """Home ``pp``'s producer stamp; -> why it was dropped, or None."""
        point = pp.point
        in_ring = point.pid in self.ring_homes
        prow = getattr(point, "producer_ring_row", None) if in_ring else point.producer_row
        if prow is None or point.pid in self.want_immediate:
            return None
        if in_ring:
            # D14: the producer sample is a word of the ring in the producer row's batch.
            desc = self.ring_prod.get(point.pid)
            if desc is None:
                return getattr(point, "ring_prod_why", None) or (
                    "the ring keeps an arrival stamp only for this point (no post stamp ends "
                    "the total)" if point.shape == SHAPE_SINGLE
                    else "the ring plans no producer sample for this point")
            pp.home_prod, pp.prod_shared = self._ring_home(desc)
            return None
        if prow + 1 >= self.n:
            return "the producer is the last row"
        if self.fl.program.insts[prow].root in _CF_ROOTS:
            return "the producer row is control flow (no fall-through slot)"
        # After a deferred barrier the producer stamp is never the barrier row's own, and its
        # point may be emitted before that row's point, so it rides no own stamp (_BESIDE_OWN).
        slot = _release_slot(self.fl, ("a", prow), "producer", own=False)
        shared = _capture_at(self.fl, self.planned, slot, self._slots, self.want_immediate,
                             rings=self.immediate)
        if shared is not None:
            pp.home_prod, pp.prod_shared = shared, True
            return None
        stamp = _Stamp("prod", prow + 1, prow + 2, dominator_row=prow)
        got = self._try_stamps(point, [stamp], False)
        if got.why and self.homes != HOMES_REGISTER:
            got = self._try_stamps(point, [stamp], True)
        if got.why:
            return got.reason
        if self.max_rows is not None and self.inserted_rows + got.rows() > self.max_rows:
            return f"{got.rows()} more rows would pass the cap of {self.max_rows} inserted rows"
        self.alloc.adopt(got.alloc)
        self.inserted_rows += got.rows()
        self._own_slot(got.homes[0], stamp, point)
        pp.home_prod = got.homes[0]
        return None

    def warn_lane_varying(self) -> List[int]:
        """A lane-varying stamp kept in an R is stored from one elected lane that may not have
        captured it. -> those points."""
        risky = [pp.point.pid for pp in self.planned if pp.point.lane_varying
                 and any(h is not None and h.storage == STORAGE_R for h in (pp.home_pre, pp.home))]
        if risky:
            self.warnings.append(
                "points %s are lane-varying and keep their stamp in an ordinary register: the "
                "stored value comes from one elected lane; if that lane skipped the capture the "
                "value is stale (a zero when the point has a sentinel init, an old value "
                "otherwise). Fix: homes='uniform' forces every stamp into a uniform register "
                "through an R2UR inside the region, which reads an active lane" % (risky[:8],))
        return risky

    def warn_left_out(self, points: Sequence[Point]) -> None:
        anchor_pids = {p.pid for p in points if p.anchor}
        anchors_lost = [lf.pid for lf in self.leftover if lf.pid in anchor_pids]
        if anchors_lost:
            self.warnings.append(
                "anchor points %s got no home in this plan; a caller that shards on them must "
                "demote them first (driver does)" % (anchors_lost,))
        for pid, wh in sorted(self.immediate_denied.items()):
            # THE STG STORE's shortage is of R at the store's rows, with the uniform home written
            self.warnings.append(
                f"point {pid} stays in loop mode 'last': "
                + (wh if wh.startswith((STG_SHORT, LEND_SHORT)) else
                f"no uniform home is written at its capture site, so a per-firing store would "
                f"send stale bits ({wh})"))


def _planned_point(point: Point, homes: List[Tuple[Home, bool]]) -> PlannedPoint:
    """The planned point of (home, shared) per stamp: (pre, post) or (post,)."""
    pp = PlannedPoint(point=point)
    if len(homes) == 2:
        pp.home_pre, pp.pre_shared = homes[0]
    pp.home, pp.stamp_shared = homes[-1]
    return pp


def _no_budget_refusal(fl: FunctionLiveness, points: Sequence[Point], fail_reasons: List[str],
                       fail_pids: List[int], homes: str) -> KtimeError:
    """ktime_no_budget: no point has a home; names the register file that ran out."""
    grouped = group_reasons(fail_reasons, fail_pids)
    free_r0 = fl.free_to_exit("R", 0)
    free_ur0 = fl.free_to_exit("UR", 0)
    bud = fl.budget_units
    return KtimeError("ktime_no_budget", _pressure_message(fl, points, grouped), {
        "free_r_at_entry": free_r0,
        "free_ur_at_entry": free_ur0,
        # Would a larger declaration help? Not under a setmaxnreg ceiling, and under
        # homes='uniform' only via a courier, which needs a free UR and an early-reading R2UR.
        "r_growth_helps": not fl.maxnreg.note([0]) and not free_r0 and (
            homes != HOMES_UNIFORM or (bool(free_ur0) and not no_r2ur_courier(fl.arch))),
        "r_ceiling": bud.r_max, "ur_ceiling": bud.ur_max,
        "reasons": fail_reasons[:16],
        "reasons_grouped": grouped})


def _plan_report(fl: FunctionLiveness, hp: _HomePlanner, points: Sequence[Point], regcount: int,
                 clock_words: int, windows: list, *, ur_short: bool) -> dict:
    """RegPlan.report: the budget, the homes by kind and the rows the plan adds."""
    bud, planned = fl.budget_units, hp.planned
    own = [h for p in planned for h in point_homes(p) if h is not p.home_prod]
    report = {
        "arch": fl.arch, "function": fl.function, "rows": fl.n, "regcount": regcount,
        "ur_short": ur_short,
        "regcount_declared": bud.r_declared,
        "r_fresh": sorted(bud.r_fresh),
        "r_ceiling": bud.r_max, "r_ceiling_rule": bud.r_bound,
        "r_reserve": sorted(bud.r_reserve),
        "ur_ceiling": bud.ur_max, "ur_ceiling_regflow": bud.ur_max_regflow,
        "ur_clamped": bud.ur_max < bud.ur_max_regflow,
        "ur_descriptor": ("free (dead at every row)"
                          if bud.ur_descriptor_free else "excluded (UR4:UR5)"),
        "points_in": len(points), "points_planned": len(planned),
        "points_leftover": len(hp.leftover),
        "homes_ur": sum(h.storage == STORAGE_UR for h in own),
        "homes_r": sum(h.storage == STORAGE_R for h in own),
        "homes_ur_direct": sum(h.direct for h in own),
        "homes_prod": sum(1 for p in planned
                          if p.home_prod is not None and not p.prod_shared),
        "homes_prod_shared": sum(1 for p in planned if p.prod_shared),
        "homes_shared": sum(int(p.pre_shared) + int(p.stamp_shared) for p in planned),
        "sentinels": len(hp.inits),
        "homes_moved_to_r": hp.moved,
        "ladder_zeros": len(hp.ladder),
        "inserted_rows": hp.inserted_rows,
        "clock_slots": clock_words,
        "windows": [list(w) for w in windows],
        "exit_rows": list(fl.exit_rows),
        "rw_tiers": dict(fl.rw_tiers),
    }
    mx = fl.maxnreg
    if mx.active:
        # only USETMAXREG functions carry the key; other plans stay byte-identical.
        report["setmaxnreg"] = {
            "sites": [{"row": s.row, "op": s.op, "count": s.count} for s in mx.sites],
            "raised_rows": list(mx.raised),
            "exit_ceiling": mx.exit_cap,
            "exit_r_max": mx.r_top(mx.exit_cap),
            "lowest_ceiling": min(s.count for s in mx.sites),
        }
    return report


def _plan_order(points: Sequence[Point]) -> List[Point]:
    """The order a plan places ``points`` in: anchors first (they ride in every shard), then
    by rank."""
    return _arrival_first(sorted(points, key=lambda p: (0 if p.anchor else 1, -p.rank, p.pid)))


def _arrival_first(order: List[Point]) -> List[Point]:
    """D2.4 shared arrival: move each span sharing its first row's arrival stamp just before
    the wait on that row, so the span owns the capture and the wait rides it."""
    out = list(order)
    for s_ in [p for p in order if p.span is not None and p.kind in SPAN_KINDS
               and getattr(p, "shares_arrival", False)]:
        host = next((q for q in out if q is not s_ and q.row == s_.span[0]
                     and getattr(q, "shares_arrival", False)
                     and q.kind not in SPAN_KINDS), None)
        if host is None:
            continue
        i_s = next(i for i, q in enumerate(out) if q is s_)
        i_h = next(i for i, q in enumerate(out) if q is host)
        if i_s > i_h:
            out.insert(i_h, out.pop(i_s))
    return out


def _slot(fl: FunctionLiveness, row: int, after: bool) -> tuple:
    """A capture's slot: ("a", r) after row r. The before-slot of r + 1 is the same slot
    when only fall-through enters r + 1 and r is not control flow; else ("b", r + 1)."""
    if after:
        return ("a", row)
    # A before-insert at a row a branch lands on runs on the fall-through only.
    if (row > 0 and row not in fl.branch_targets
            and fl.program.insts[row - 1].root not in _CF_ROOTS):
        return ("a", row - 1)
    return ("b", row)


def _release_slot(fl: FunctionLiveness, slot: tuple, cls: str, own: bool) -> tuple:
    """THE RELEASE SLOT: the slot right after a deferred barrier. The barrier row's own
    stamp there (a single's after-stamp, a bracket's post) sits behind the NOP that reads the
    barrier's release (emit.bar_release), so it must be placed before any stamp that rides its
    capture: placed second, it finds the capture already there with no NOP in front, and the
    emitter refuses ("rides a capture placed already"). Such a slot also carries the stamp's
    class (_emit_class, or "producer" for a D4.6 producer stamp) and whether it is the barrier
    row's own; _rides reads them. Any other slot is returned as it is."""
    if slot[0] != "a" or not defers_barrier(fl.program.texts[slot[1]]):
        return slot
    return slot + (cls, own)


def _emit_class(point: Point, immediate: AbstractSet[int]) -> str:
    """The stamp's class at a release slot: "single" or "pair" for a plain single or bracket,
    which driver.shardplan.emit_order places by row inside its group; any other kind keeps a
    name of its own, which _BESIDE_OWN does not list. A D8 ring point (planned immediate) is
    "ring": the emitter places it before every pair and single, whatever its shape."""
    if point.pid in immediate:
        return "ring"
    return {SHAPE_SINGLE: "single", SHAPE_BRACKET: "pair"}.get(point.shape, str(point.shape))


#: THE ALLOW-LIST: the only classes that share a release slot with the barrier row's own stamp.
#: Every other kind (a D8 ring point, a wait-move's pre, a shared arrival's pre, a producer
#: stamp, or one this list has never heard of) shares there with no own stamp, as on c5e13aadc2.
_BESIDE_OWN = frozenset({"single", "pair"})


def _rides(a: tuple, b: tuple) -> bool:
    """May the stamps at release slots ``a`` and ``b`` share one capture?

    The emitter places pairs, then singles, each by row (driver.shardplan.emit_order), and D17
    places singles first (_direct_emit_order). So the barrier row's own stamp goes first under
    both orders only beside a plain pair or single of its own class, which sits on a later row:
    it shares only with those (_BESIDE_OWN). Two own stamps never share, since each needs the
    NOP in front of its capture. Two stamps that are not the barrier row's own may share
    whatever their classes, as any other slot's do."""
    if len(a) != len(b) or a[:2] != b[:2]:
        return False
    (cls_a, own_a), (cls_b, own_b) = a[2:], b[2:]
    if not (own_a or own_b):
        return True
    return not (own_a and own_b) and cls_a == cls_b and cls_a in _BESIDE_OWN


def _stamp_slots(fl: FunctionLiveness, point: Point, stamps: Sequence[_Stamp],
                 immediate: AbstractSet[int] = frozenset()) -> list:
    """The slot the emitter will give each stamp, or None when not shareable.

    Only captures with a certain placement and no wait of their own qualify. A wait-move's
    pre may ride a neighbour but is never an owner. A bracket at a control-flow or
    branch-target row is demoted by the emitter to its pre stamp. D2.4: a span or
    mbarrier wait with ``shares_arrival`` puts its pre before the span's first row. A slot
    right after a deferred barrier is a release slot (_release_slot), shared only as _rides
    allows; a bracket demoted there to its post-only stamp is never shared. ``immediate``: the
    plan's D8 ring points (_emit_class).
    """
    x = point.row
    single = point.shape == SHAPE_SINGLE
    cls = _emit_class(point, immediate)
    if getattr(point, "shares_arrival", False) and point.span:
        return ([_release_slot(fl, _slot(fl, point.span[0], False), "arrival", own=False)]
                + [None] * (len(stamps) - 1))
    if point.kind == "exit" or point.span or point.post_rows:
        return [None] * len(stamps)
    cf = fl.program.insts[x].root in _CF_ROOTS
    target = x in fl.branch_targets
    held = defers_barrier(fl.program.texts[x])
    out = []
    for st in stamps:
        if single or (point.shape == SHAPE_BRACKET and st.label == "pre"):
            after = target and not cf
            if after and held and not single:
                out.append(None)   # the emitter demotes this bracket to one stamp there, unshared
            else:
                out.append(_release_slot(fl, _slot(fl, x, after), cls, own=after))
        elif point.shape == SHAPE_BRACKET:
            out.append(None if (cf or target)
                       else _release_slot(fl, _slot(fl, x, True), cls, own=True))
        elif point.shape == SHAPE_WAITMOVE and st.label == "pre":
            out.append(_release_slot(fl, _slot(fl, x, False), cls, own=False))
        else:
            out.append(None)
    return out


def _capture_at(fl: FunctionLiveness, planned: Sequence[PlannedPoint],
                slot: tuple, memo: Optional[dict] = None,
                immediate: AbstractSet[int] = frozenset(),
                rings: AbstractSet[int] = frozenset()) -> Optional[Home]:
    """A planned home whose capture sits at ``slot`` (the shared capture), never a ring
    word or a wait-move's; None when there is none. ``memo``: one plan's ``{id(point): (stamp
    count, slots) or None}`` (its points keep their shape while it runs), so a planned point's
    slots are found once, not once per stamp placed after it (O(planned^2) a plan).
    ``immediate``: the plan's D8 ring points, for _stamp_slots. ``rings``: the points placed as
    D8 ring points, whose homes nothing rides (THE RING'S OWN CAPTURES, _housing).

    At a release slot (_release_slot) a home takes the new stamp only when it may share with
    every stamp the home holds there (_rides): judged against one of them, a single could join
    a pair-only home through a pair from the next row, beside the barrier's own pair. A
    wait-move's pre that rode a home there counts among them, though a wait-move never owns a
    home, and so does a producer stamp. A producer home holds no barrier row's own stamp (its
    class is "producer", which _BESIDE_OWN does not list), so any stamp there but the barrier
    row's own may ride it."""
    held: Dict[int, Tuple[Home, List[tuple], List[bool]]] = {}
    for q in planned:
        pt = q.point
        if pt.kind == "exit" or pt.pid in rings:
            continue
        if any(h is not None and h.storage == STORAGE_RING
               for h in (q.home_pre, q.home, q.home_prod)):
            continue  # D14: a ring home owns no clock word
        if (q.home_prod is not None and pt.producer_row is not None
                and slot[:2] == ("a", pt.producer_row)):
            if len(slot) == 2 or not slot[3]:
                return q.home_prod
            # The barrier row's own stamp: the producer stamp counts among the home's stamps.
            entry = held.setdefault(id(q.home_prod), (q.home_prod, [], []))
            entry[1].append(slot[:2] + ("producer", False))
            entry[2].append(False)
        if q.chain_pre is not None:
            continue
        rider_only = pt.shape == SHAPE_WAITMOVE
        got = memo.get(id(pt), False) if memo is not None else False
        if got is False:
            try:
                stamps = _stamps_of(pt)
                got = (len(stamps), _stamp_slots(fl, pt, stamps, immediate))
            except ValueError:
                got = None
            if memo is not None:
                memo[id(pt)] = got
        if got is None:
            continue
        homes = ([q.home_pre, q.home] if got[0] == 2 else [q.home])
        for h, sl in zip(homes, got[1]):
            if h is None or sl is None or sl[:2] != slot[:2]:
                continue
            if len(sl) == 2:
                if sl == slot and not rider_only:
                    return h
                continue
            entry = held.setdefault(id(h), (h, [], []))
            entry[1].append(sl)
            entry[2].append(not rider_only)
    return next((h for h, sls, owners in held.values()
                 if any(owners) and all(_rides(slot, sl) for sl in sls)), None)


def _check_caller_cfg(cfg, fl: FunctionLiveness, warnings: List[str]) -> None:
    """Check the caller's CFG describes the same rows.

    Liveness is computed over regflow's overlaid graph, which has edges build_cfg lacks, and
    reachability and dominance must be read off the same graph (more edges is the safer
    side), so after the check the overlaid graph is used.
    """
    if cfg is None:
        warnings.append("no CFG was passed; using regflow's overlaid graph")
        return
    # Compared and counted once per caller graph for every budget view (a graph passed in is
    # not edited: the adopted union below is kept on the same terms).
    store = fl.__dict__.setdefault("_cfg_extra", {})
    got = store.get(id(cfg))
    shape = (getattr(cfg, "n", None), len(getattr(cfg, "blocks", ())))
    seen = got is not None and got[0] is cfg and got[2] == shape    # resized since: again
    if not seen and (getattr(cfg, "n", None) != fl.n or
                     list(getattr(cfg, "blocks", [])) != list(fl.cfg.blocks)):
        raise KtimeError(
            "ktime_cfg_unresolved",
            f"{fl.function}: the CFG passed in describes "
            f"{getattr(cfg, 'n', '?')} rows in "
            f"{len(getattr(cfg, 'blocks', []))} blocks, but these rows make "
            f"{fl.n} rows in {len(fl.cfg.blocks)} blocks. Planning on a "
            "graph that does not match the rows would place moves at rows "
            "that are not where the CFG says. Fix: build the CFG from the "
            "same texts and addrs you pass here",
            {"caller_blocks": len(getattr(cfg, "blocks", [])),
             "our_blocks": len(fl.cfg.blocks)})
    # The caller's CALL edges feed dominance and init rows (adopt_call_edges).
    fl.adopt_call_edges(cfg)
    if not seen:
        theirs = getattr(cfg, "succ", {})
        got = store[id(cfg)] = (cfg, sum(
            len({s for s, _k in fl.cfg.succ.get(b, ())} - {s for s, _k in theirs.get(b, ())})
            for b in range(len(fl.cfg.blocks))), shape)
    extra = got[1]
    if extra:
        warnings.append(
            f"regflow's overlaid CFG has {extra} edge(s) the CFG passed in "
            "does not; the plan uses the overlaid graph, which is the one "
            "the liveness was computed over")


# The generic way out of register pressure; a caller leading with a concrete Fix rewords it.
PRESSURE_OTHER_WAYS = (
    "free a register (fewer live values across the kernel), or time a "
    "smaller region, or lower the regcount pressure at the source. "
    "Sharding cannot help: a shard with one point needs one home.")
# Dropped by a caller that leads with the register-mode Fix.
PRESSURE_GROWTH_HINT = (
    ": register_mode='lower-occupancy' (--register-mode) grows the "
    "declaration for them, at the occupancy it reports.")


def _pressure_message(fl: FunctionLiveness, points: Sequence[Point],
                      grouped: Sequence[dict]) -> str:
    """Name which register file ran out: the fix depends on it."""
    bud = fl.budget_units
    free_r = fl.free_to_exit("R", 0)
    free_ur = fl.free_to_exit("UR", 0)
    parts = [f"{fl.function}: none of the {len(points)} point(s) has a "
             "register that stays free from its capture row to every EXIT."]
    parts.append(
        f"Free to the exit from the entry row: {len(free_r)} R "
        f"(ceiling R{bud.r_max} by the {bud.r_bound} rule, reserve "
        f"{sorted(bud.r_reserve)}, R1 is the stack pointer) and "
        f"{len(free_ur)} UR (ceiling UR{bud.ur_max}"
        + (f", clamped from regflow's UR{bud.ur_max_regflow} by the "
           "measured silicon limit" if bud.ur_max < bud.ur_max_regflow else "")
        + (", UR4:UR5 excluded as the ptxas descriptor"
           if not bud.ur_descriptor_free else "") + ").")
    if not free_r and not free_ur:
        parts.append(
            "Both files are fully live across the kernel. ktime grows the "
            "regcount only to the next allocation step (D7: past it the "
            "occupancy changes, and so does the timing being measured)"
            + (f"; this plan already declares {bud.r_declared}."
               if bud.r_declared != fl.regcount else
               f"; {fl.regcount} is already on a step."))
    elif not free_r:
        parts.append("R pressure: no R is free to the exit."
                     + (f" On {fl.arch} a UR home needs an R2UR courier, "
                        f"which reads its source late, so every stamp "
                        f"needs an R" + PRESSURE_GROWTH_HINT
                        if no_r2ur_courier(fl.arch) else ""))
    elif not free_ur:
        parts.append("UR pressure: no UR is free to the exit.")
    cap = fl.maxnreg.note([0])
    if cap:
        # a register above the ceiling faults, which is why more registers cannot help.
        parts.append(
            f"ktime: no free register under {cap}; this kernel cannot be "
            "instrumented there in an ordinary register.")
    if fl.opaque_rows:
        o = fl.opaque_rows[0]
        parts.append(
            f"{len(fl.opaque_rows)} row(s) reachable from the entry carry an "
            f"opcode ktime's register model cannot read (first {row_ref(o)}: "
            f"{fl.program.texts[o].strip()!r}): every register counts as in "
            "use there, so no stamp captured before such a row has a home "
            "but one in a register above the declared count (a grown "
            "declaration), and the rows after it are timed only by points "
            "captured there. Report the opcode (sass-isa adds its rule to "
            "sass_rw in tools/stall).")
    parts.append("Fix: " + PRESSURE_OTHER_WAYS)
    if grouped:
        parts.append("Refusals: " + grouped_reasons_text(grouped) + ".")
    return " ".join(parts)
