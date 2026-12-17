"""D8 loop modes: immediate rings, with the reasons a loop point stays 'last'."""
from __future__ import annotations

import collections
import dataclasses
import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from rsi_core.sass_text import depbar_form, depbar_named

from ... import operation_budget as budget_clock
from .. import emit as emit_mod
from .. import epilogue as epi_mod
from .. import plan as plan_mod
from .. import regplan as regplan_mod
from ..preflight import loop_points
from ..model import (
    SASS_BLOCK, BRACKET, SPAN_KINDS, add_note, row_ref, rows_ref, RING_ENTRIES, scoreboarded,
    branch_target_cause, branch_target_note, uniform_store, stg_store, STG_SHORT, KtimeError)
from ...regsite.sites import depbar_indices, sb_live
from .cfgfacts import _reuse_inside_rows, reuse_successors


# D8 "immediate": which loop points store every firing, and on what.


@dataclass
class _RingRegs:
    """The uniform registers one immediate point owns for its ring."""
    base: int  # even pair: the ring's base address
    addr: Optional[int]  # even pair: this firing's store address
    iter: int
    # scratch for iter & (entries - 1): shared by every ring of the shard, or under THE MASK IN
    # THE ADDRESS (D8) the low half of this ring's own address pair, ``addr``
    mask: Optional[int]
    sb: int
    shared: bool = False  # the kernel's own index (see _RingChoice)
    wait_row: Optional[int] = None
    after: bool = False
    post_only: bool = False
    # THE BORROWED RING (D8): ``base`` is the setup kit's pair, the warp's slot base, which every
    # borrowed ring of the trial shares, and the ring owns its counter alone. Its address pair,
    # with the mask in its low half, and its stamps' URs are the home planner's to lend at the
    # firing's rows (regplan._try_stamps), so ``addr`` and ``mask`` are None.
    borrowed: bool = False

    def names(self) -> tuple:
        if self.borrowed:   # the kit's pair is the trial's already
            return (f"UR{self.iter}",)
        return (f"UR{self.base}", f"UR{self.base + 1}", f"UR{self.addr}",
                f"UR{self.addr + 1}", f"UR{self.iter}")


@dataclass
class _RingChoice:
    """How one loop point may store every firing (D8 immediate).

    ``shared`` False: an index no row sets and no loop row waits on, so the capture waits on it
    before rewriting the courier. True: the kernel's own index, which a loop row waits on along
    every path before the courier's next write, so that wait drains our store too. Under THE
    STG STORE ``shared`` is always False and ``sb`` is an index idle at the store's rows, which
    the firing's own NOP drains, so no capture waits on it (``_stg_ring_choice``).
    ``after``: the capture sits behind the anchor row (a branch target, or before one).
    ``post_only``: a pair at a branch target keeps only its arrival stamp."""
    sb: int
    shared: bool = False
    wait_row: Optional[int] = None
    after: bool = False
    post_only: bool = False
    # Applied by _apply_ring_notes only once the point has a ring.
    note: str = ""
    warning: str = ""
    # THE BORROWED RING (D8): the scoreboard its firing's closing NOP would wait on, an index
    # idle at the firing's rows as THE STG STORE's is (None: no index is), and the note without
    # the words on a scoreboard shared with the kernel (``lent`` puts both in force).
    lend_sb: Optional[int] = None
    lend_note: str = ""

    def lent(self) -> None:
        """The point's ring is a borrowed one: its scoreboard and its note are that ring's."""
        self.sb, self.shared, self.wait_row = self.lend_sb, False, None
        self.note, self.warning = self.lend_note, ""


def _loop_rows(facts, header_row: int) -> set:
    return plan_mod.loop_rows(facts, header_row)


def _ring_barrier(facts, loop_rows: set, taken: set) -> Optional[int]:
    """A scoreboard the ring stores may own inside this loop, or None.

    No row of the function may set the index and no loop row may wait on it. Real kernels use
    all six, so ``_shared_barrier`` is the rule there."""
    used = set(taken)
    for c in facts.ctrl:
        for idx in (c[2], c[3]):
            if 0 <= idx < 6:
                used.add(idx)
    for i in loop_rows:
        m = facts.ctrl[i][4]
        for b in range(6):
            if (m >> b) & 1:
                used.add(b)
        # A DEPBAR waits on every index its operands name, its {..} list included; one the
        # parser does not read (a bare DEPBAR drains all) may wait on any.
        t = facts.texts[i]
        if emit_mod._root(t) == "DEPBAR":
            form = depbar_form(t)
            if form is None or not form.known:
                return None
            used.update(depbar_named(form))
    for b in range(6):
        if b not in used:
            return b
    return None


def _wait_cuts(cfg, ctrl, origin: int, target: int, bit: int, target_after: bool = False) -> bool:
    """Does every path from ``origin`` to the slot before ``target`` (behind it with
    ``target_after``) pass a row waiting on ``bit``?

    D8's shared-scoreboard law: a user wait on our store's index between the store and the
    courier's next write drains the store (one wait retires every setter), so the capture needs
    no wait of its own. A path that never returns to the slot needs none."""
    m = 1 << bit
    blocks, block_of, succ = cfg.blocks, cfg.block_of, cfg.succ
    hi_t = target + 1 if target_after else target

    def first_wait(lo: int, hi: int) -> Optional[int]:
        for r in range(lo, hi):
            if ctrl[r][4] & m:
                return r
        return None

    bo, bt = block_of[origin], block_of[target]
    lo, end = blocks[bo]
    if bt == bo and hi_t > origin:
        return first_wait(origin, hi_t) is not None
    if first_wait(origin, end) is not None:
        return True
    seen: set = set()
    work = collections.deque(s for s, _k in succ.get(bo, ()))
    while work:
        b = work.popleft()
        if b in seen:
            continue
        seen.add(b)
        s, e = blocks[b]
        if b == bt:
            if first_wait(s, hi_t) is None:
                return False  # the slot, with no wait before it
            continue  # cut before the slot
        if first_wait(s, e) is not None:
            continue  # cut inside this block
        work.extend(s_ for s_, _k in succ.get(b, ()))
    return True


def _wait_distance(cfg, ctrl, origin: int, bit: int) -> Optional[tuple]:
    """``(cycles, row)`` of the nearest row waiting on ``bit`` from ``origin`` (Dijkstra over
    stall fields), or None."""
    m = 1 << bit
    blocks, block_of, succ = cfg.blocks, cfg.block_of, cfg.succ
    dist = {origin: 0}
    heap = [(0, origin)]
    while heap:
        d, r = heapq.heappop(heap)
        if d > dist.get(r, d):
            continue
        if ctrl[r][4] & m:
            return d, r
        b = block_of[r]
        _s, e = blocks[b]
        nxt = ([r + 1] if r + 1 < e else [blocks[t][0] for t, _k in succ.get(b, ())])
        nd = d + max(1, int(ctrl[r][0]))
        for q in nxt:
            if nd < dist.get(q, nd + 1):
                dist[q] = nd
                heapq.heappush(heap, (nd, q))
    return None


def _shared_barrier(facts, origin: int, target: int, exclude: set,
                    target_after: bool = False) -> Optional[tuple]:
    """``(index, wait row, cycles)``: the kernel's own scoreboard whose wait covers a point's
    ring store, or None. The furthest nearest wait wins, hiding most of the store's latency;
    ``exclude`` holds indices other rings own outright."""
    cfg = facts.cfg_calls if facts.cfg_calls is not None else facts.cfg
    best = None
    for b in range(6):
        if b in exclude:
            continue
        if not _wait_cuts(cfg, facts.ctrl, origin, target, b, target_after):
            continue
        got = _wait_distance(cfg, facts.ctrl, origin, b)
        # No wait reachable means no path reaches the slot either: any index does.
        d, w = got if got is not None else (1 << 30, None)
        if best is None or d > best[2]:
            best = (b, w, d)
    return best


def _ring_window(p, after: bool) -> tuple:
    """``(origin, target, target_after)``: the first row after the ring store, and the slot of
    the courier's next write.

    single, before X:  store before X, next write before X -> X .. X-1
    single, after X:   store behind X, next write behind X -> X+1 .. X
    pair,   before:    store before X+1, next pre write before X -> X+1 .. X-1
    pair,   after:     store behind X, next pre write before X -> X+1 .. X-1
    """
    x = p.row
    if p.shape == "single" and not after:
        return x, x, False
    if p.shape == "single":
        return x + 1, x, True
    return x + 1, x, False


def _ring_choice(facts, p, kit_sb: int, taken: set, after: bool, post_only: bool):
    """``(choice, why)``: a ring on a scoreboard it owns, else one shared with the kernel, else
    why it stays in ``last``. ``taken`` gains the owned index."""
    sb = _ring_barrier(facts, _loop_rows(facts, p.loop_header), taken)
    if sb is not None:
        taken.add(sb)
        return _RingChoice(sb=sb, after=after, post_only=post_only), None
    origin, target, t_after = _ring_window(p if not post_only
                                           else dataclasses.replace(p, shape="single"), after)
    # The shared rule may use the epilogue's index: the exit block's own wait drains a late store.
    got = _shared_barrier(facts, origin, target, taken - {kit_sb}, t_after)
    if got is None:
        return None, ("no scoreboard can protect its ring: every index is set or waited on by the "
                      "kernel, and no index is waited on by the loop on every path between the "
                      "ring store and the next write of the courier")
    return _RingChoice(sb=got[0], shared=True, wait_row=got[1],
                       after=after, post_only=post_only), None


def kernel_scoreboards(facts) -> tuple:
    """``(live, banned)``, cached on ``facts``: per row, the scoreboard indices a kernel event
    may hold before and after it over every path (regsite.sb_live; None when the control flow
    is incomplete), and the indices a DEPBAR names."""
    cached = getattr(facts, "direct_sb", None)
    if cached is None:
        cached = (sb_live(facts.texts, facts.ctrl, reuse_successors(facts)),
                  depbar_indices(facts.texts))
        try:
            facts.direct_sb = cached
        except AttributeError:
            pass
    return cached


def stg_store_held(live: tuple, s: int, after: bool) -> int:
    """The scoreboard indices a kernel event may hold where an STG ring's store rows sit: in
    front of row ``s``, or with ``after`` behind row ``s - 1``. ``live`` is ``sb_live``'s
    (before, after) masks."""
    before, after_masks = live
    behind = after_masks[s - 1] if s else 0
    return behind if after else behind | (before[s] if s < len(before) else 0)


def stg_store_candidates(lv, points, cand: Dict[int, _RingChoice], warnings: List[str],
                         denied: Dict[int, str]) -> None:
    """THE STG STORE, before the seating: drop the candidates whose store rows hold too few
    dead R by the function's liveness alone, so that such a point takes no UR and no word from
    a ring that can build (``_seat_rings`` gives them out in rank order). The home planner
    decides among the rest on its own allocator (regplan._seat_stg_store). This check asks at
    the planner's row, of a liveness that holds every unit the planner's does, for the least a
    store takes (one stamp word), so it never drops a point the planner would seat. The row:
    a single's capture goes in at its own row; a pair is housed as a bracket once it has a ring
    (trial._keep_ring_shapes), a wait-move too, so its last capture goes in at the next row. A
    pair that keeps only its arrival stamp is left to the planner."""
    for p in points:
        ch = cand.get(p.pid)
        if ch is None or ch.post_only:
            continue
        why = regplan_mod.stg_store_short(lv, p.row if p.shape == "single" else p.row + 1)
        if why:
            del cand[p.pid]
            p.note = add_note(p.note, f"loop mode 'last': {why}")
            warnings.append(f"point {p.pid} ({p.kind} {row_ref(p.row)}) stays in loop mode "
                            f"'last': {why}")
            denied[p.pid] = why


def _firing_scoreboard(facts, p, after: bool) -> Tuple[Optional[int], Optional[int]]:
    """``(index, row)``: the scoreboard a firing's store rows may arm and its closing NOP wait
    on, one that no kernel event can hold at those rows and no DEPBAR names, as the direct
    capture's is (D17), and the row it was asked at. The index is None where every one may be
    held or is named, and both are None where the control flow is incomplete, so none is
    proven free. Store rows before row ``s`` run on every path into it, so what may be held
    before ``s`` counts (and behind the row before it, which is the same wherever that row
    falls through). Store rows behind their anchor (``after``) run only on the paths through
    the anchor, so a branch that lands on ``s`` does not count. THE STG STORE and THE BORROWED
    RING (D8) both choose with it."""
    live, banned = kernel_scoreboards(facts)
    if live is None:
        return None, None
    s = p.row if p.shape == "single" and not after else p.row + 1
    held = stg_store_held(live, s, after)
    idle = [i for i in range(6) if not held >> i & 1 and i not in banned]
    return (idle[-1] if idle else None), s


def _stg_ring_choice(facts, p, after: bool, post_only: bool):
    """``(choice, why)`` on an arch with no USTGR (THE STG STORE, D8): the ring's scoreboard is
    the firing's own (``_firing_scoreboard``). The store rows arm it and the firing's closing
    NOP waits on it at once, so the ring never holds it past its own rows, takes no wait of the
    kernel's, and may share it with every other ring."""
    sb, s = _firing_scoreboard(facts, p, after)
    if s is None:
        return None, (f"{STG_SHORT} a scoreboard that no kernel event holds at its store rows, "
                      f"and the control flow is incomplete, so none is proven free there")
    if sb is None:
        return None, (f"{STG_SHORT} a scoreboard that no kernel event holds at its store rows "
                      f"(this arch has no USTGR, so each firing is stored with STG and waits for "
                      f"its store), and at {row_ref(s)} every index may be held or is named by a "
                      f"DEPBAR")
    return _RingChoice(sb=sb, after=after, post_only=post_only), None


def _lend_scoreboard(facts, p, after: bool) -> Optional[int]:
    """THE BORROWED RING (D8) on an arch with USTGR: the scoreboard a borrowed ring's stores arm
    and its firing's closing NOP waits on, or None when the point's ring cannot be a borrowed
    one. The firing ends with that wait, so the index is chosen as THE STG STORE's is
    (``_firing_scoreboard``): one that no kernel event can hold at the firing's rows and no
    DEPBAR names. A control flow that cannot be walked proves no index idle."""
    try:
        return _firing_scoreboard(facts, p, after)[0]
    except Exception as exc:  # noqa: BLE001 - the point keeps the ring it has today
        budget_clock.transient_if_box(exc)
        return None


def lend_windows(points, cand: Dict[int, _RingChoice]) -> Tuple[Dict[int, tuple], Dict[int, int]]:
    """THE BORROWED RING (D8): ``({pid: the rows each stamp's UR is held across}, {pid: the stamp
    homes the ring keeps})`` for the candidates whose ring may be a borrowed one, the first in
    the form regplan.ur_lend_short takes. A single's capture goes in at its own row, and so
    does the one stamp a pair at a branch target keeps; a pair is housed as a bracket once it
    has a ring (trial._keep_ring_shapes), so its pre stamp is held from its row to the next,
    where the post and the stores go in.

    An anchor keeps its stamps' homes to every EXIT, and only they are in the second dict. It
    rides in every shard, and the merge aligns the shards on its clock words, which a borrowed
    stamp does not have. So an anchor's ring borrows its address pair and nothing else."""
    windows, own = {}, {}
    for p in points:
        ch = cand.get(p.pid)
        if ch is None or ch.lend_sb is None:
            continue
        x = p.row
        windows[p.pid] = (((x, x),) if p.shape == "single" or ch.post_only
                          else ((x, x + 1), (x + 1, x + 1)))
        if p.anchor:
            own[p.pid] = len(windows[p.pid])
    return windows, own


# D2.3/D2.4: why a SASS block or bracket stays in loop mode 'last'. The warning code
# loop_mode_last reads "keeps its LAST firing: its two stamps bracket" in both.
_BLOCK_LAST_WHY = ("a SASS block span keeps its LAST firing: its two stamps "
                   "bracket the whole block, not one iteration")
_BRACKET_LAST_WHY = ("a bracket keeps its LAST firing: its two stamps bracket the whole span, not "
                     "one iteration; bracket the whole loop to time every iteration")


def _span_last_why(p) -> str:
    if p.kind == SASS_BLOCK:
        return _BLOCK_LAST_WHY
    if p.kind == BRACKET:
        return _BRACKET_LAST_WHY
    return ("the bracket sits OUTSIDE the spin loop (D9), so a firing is a "
            "loop entry, not an iteration")


def _arrival_why(p, points) -> Optional[str]:
    """D2.4 THE SHARED ARRIVAL: a span's entry stamp is its wait's arrival stamp, which a ring
    would take into rows of its own, so such a wait keeps 'last'."""
    if not getattr(p, "shares_arrival", False) or p.kind in SPAN_KINDS:
        return None
    span = next((q for q in points if q.kind in SPAN_KINDS and q.span and q.span[0] == p.row
                 and getattr(q, "shares_arrival", False)), None)
    name = plan_mod._span_name(span) if span is not None else "a span"
    return (f"{name} starts on its row and times from its arrival stamp (one clock read, D2.4); a "
            f"ring would take that stamp into rows of its own")


def _immediate_candidates(points, facts, branch_targets, kit_sb: int, warnings: List[str],
                          denied: Dict[int, str], sections=None) -> Dict[int, _RingChoice]:
    """``{pid: _RingChoice}`` for the points that may store every firing (D8). Refused points get
    a note, and ``denied`` keeps the reason for the refusal message."""
    n = len(facts.texts)
    ok: Dict[int, _RingChoice] = {}
    taken = {kit_sb}  # indices a ring owns
    # THE STG STORE: its scoreboard is chosen at the store's rows
    stg = stg_store(getattr(facts, "arch", None))
    reuse_inside = _reuse_inside_rows(facts, branch_targets)
    for p in sorted(points, key=lambda q: (-q.rank, q.pid)):
        if p.loop_header is None:
            continue
        why = None
        after = post_only = False
        x = p.row
        is_cf = emit_mod._root(facts.texts[x]) in emit_mod.CF_ROOTS
        if p.kind in ("entry", "exit"):
            why = "an entry or exit stamp fires once, not per iteration"
        elif p.span is not None:
            why = _span_last_why(p)
        elif _arrival_why(p, points) is not None:
            why = _arrival_why(p, points)
        elif _loop_leaves_sections(p, facts, sections) is not None:
            why = _loop_leaves_sections(p, facts, sections)
        elif x in branch_targets:
            # The inbound branch skips the slot before a target, so capture behind the row.
            if is_cf:
                why = ("its row is control flow AND a branch target: no slot behind it, and the "
                       "slot before it is skipped by the inbound branch")
            elif x + 1 >= n:
                why = "its row is a branch target and the last row"
            else:
                after = True
                post_only = p.shape != "single"
        elif p.shape != "single":
            if is_cf:
                why = "the waiting row is control flow, so it has no post slot"
            elif x + 1 >= n:
                why = "the waiting row is the last row: no post slot"
            elif (x + 1) in branch_targets:
                # The branch landing at X + 1 skips a before-insert there: post goes behind X.
                after = True
        if why is None:
            # THE REUSE WINDOW: the ring's R2UR and store rows read GPRs, so none may sit
            # between a reuse-flagged row and its reuser.
            sites = {x + 1} if after else ({x} | ({x + 1} if p.shape != "single" else set()))
            if any(k < n and reuse_inside[k] for k in sites):
                why = ("its rows would sit inside a reuse window: the ring's R2UR and store rows "
                       "read GPRs and may not go between a reuse-flagged row and its reuser "
                       "(D4.1, THE REUSE WINDOW)")
        choice = None
        if why is None:
            try:
                choice, why = (_stg_ring_choice(facts, p, after, post_only) if stg else
                               _ring_choice(facts, p, kit_sb, taken, after, post_only))
            except Exception as exc:  # noqa: BLE001 - by name, D8
                budget_clock.transient_if_box(exc)    # this build keeps 'last' here
                # A loop the planner cannot walk (dsv4_mhc: two CFG views disagree on a
                # header) keeps 'last' and says so, never a bare exception.
                why = (f"its loop (header {row_ref(p.loop_header)}) could not "
                       f"be planned: {type(exc).__name__}: {exc}")
        if why is not None:
            p.note = add_note(p.note, f"loop mode 'last': {why}")
            warnings.append(f"point {p.pid} ({p.kind} {row_ref(p.row)}) stays "
                            f"in loop mode 'last': {why}")
            denied[p.pid] = why
            continue
        if choice.after:
            choice.note = add_note(choice.note,
                                   "ring: one arrival stamp behind the row (its slot before is "
                                   "skipped by the inbound branch, post-only)" if choice.post_only
                                   else "ring: rows behind the row (the slot before the next row "
                                        "is skipped by the branch that lands there)"
                                   if p.shape != "single"
                                   else "ring: capture behind the row (its slot before is skipped "
                                        "by the inbound branch)")
            if choice.post_only:
                choice.note = add_note(choice.note, branch_target_note(
                    branch_target_cause(p.kind, facts.texts[p.row]), p.nop_fix))
        choice.lend_note = choice.note
        choice.lend_sb = choice.sb if stg else _lend_scoreboard(facts, p, after)
        if choice.shared:
            w = choice.wait_row
            where = (f"{row_ref(w)} ({facts.origin(w)})" if w is not None
                     else "no row: the loop never comes back")
            choice.note = add_note(
                choice.note, f"ring shares scoreboard {choice.sb} with the "
                f"kernel: its wait at {where} drains the ring store too")
            choice.warning = (f"point {p.pid} ({p.kind} {row_ref(p.row)}) stores every firing on "
                              f"the kernel's own scoreboard {choice.sb}: the loop waits on it at "
                              f"{where} before the courier is rewritten, so that wait drains the "
                              f"ring store too and may take longer (D8; counted as perturbation)")
        ok[p.pid] = choice
    return ok


def _apply_ring_notes(points, ring_regs: dict, cand: Dict[int, _RingChoice],
                      warnings: List[str]) -> None:
    """Note and warn for the points that kept a ring after every budget."""
    for p in points:
        ch = cand.get(p.pid)
        if ch is None or p.pid not in ring_regs:
            continue
        if ch.note:
            p.note = add_note(p.note, ch.note)
        if ch.warning:
            warnings.append(ch.warning)


def _group_reasons(points, denied: Dict[int, str], names: int = 3) -> str:
    """Refused points grouped by reason with the first few names, for a message the UI shows whole."""
    by: Dict[str, list] = {}
    for pid, why in denied.items():
        by.setdefault(why, []).append(pid)
    row_of = {p.pid: p.row for p in points}
    parts = []
    for why, pids in sorted(by.items(), key=lambda t: (-len(t[1]), t[0])):
        pids.sort()
        shown = ", ".join(f"{pid} ({row_ref(row_of[pid]) if pid in row_of else 'row ?'})"
                          for pid in pids[:names])
        more = (f" and {len(pids) - names} more" if len(pids) > names else "")
        parts.append(f"{len(pids)} point(s): {why} [points {shown}{more}]")
    return "; ".join(parts) or "no reason recorded"


def _ring_offer_text(offer: Optional[dict]) -> str:
    if not offer:
        return ""
    if offer.get("text"):
        return offer["text"]
    last = offer["slots"] - offer["prefix_slots"]
    return (f'loops: "ring" fits here and needs no free register: it '
            f'keeps ' f"its stamps in shared memory ({offer['points']} of {offer['loop_points']} "
                      f"loop point(s), {offer['bytes']} B per warp = {offer['slots']} batch "
                      f"slots: the first {offer['prefix_slots']} and the last {last} stores of "
                      f"each warp). Send the same request with loops: \"ring\"; a narrower points "
                      f"selection (points.kinds, points.sections) reaches more iterations")


def _immediate_refusal(points, denied: Dict[int, str], offer: Optional[dict] = None) -> str:
    """The ``ktime_loop_immediate_budget`` message, carrying the grouped reasons itself."""
    loop_pts = loop_points(points)
    if not loop_pts:
        return ("loops='immediate' was asked for and this function has no loop point: nothing "
                "fires per iteration. Fix: use loops='last'")
    return (f"loops='immediate' was asked for and none of the {len(loop_pts)} loop point(s) can "
            f"store its firings. Reasons: {_group_reasons(points, denied)}. Fix: "
            + (f"{_ring_offer_text(offer)}; or use " if offer else "use ")
            + "loops='last' (nothing stored inside the loop)")


def immediate_budget_refusal(points, denied: Dict[int, str], offer: Optional[dict],
                             detail: dict) -> KtimeError:
    """The ``ktime_loop_immediate_budget`` refusal: the message of ``_immediate_refusal`` and
    ``detail``. Where the function has loop points, the detail also carries their count
    (``loop_points``), their grouped reasons (``unstored``) and the ring's offer
    (``ring_offer``), which the planner's labelled 'last' plan quotes (planner._unstored_retry,
    row D); the message and code are the same either way."""
    loop_pts = loop_points(points)
    if loop_pts:
        detail = dict(detail, loop_points=len(loop_pts), unstored=_group_reasons(points, denied))
        if offer:
            detail["ring_offer"] = _ring_offer_text(offer)
    return KtimeError("ktime_loop_immediate_budget", _immediate_refusal(points, denied, offer),
                      detail)


def _ur_pool(lv, used: set) -> List[int]:
    """URs free from the entry row to every EXIT, minus the names the caller owns."""
    return [u for u in lv.free_units("UR", lv.busy_to_exit(0)) if f"UR{u}" not in used]


#: How the register budget's refusals begin: the ring setup's, and one ring's (by count or by
#: pairs). THE ENTRY SCRATCH can change only a trial that refused with one of these.
SETUP_SHORT = "the ring setup needs"
RING_SHORT = "its ring needs"
#: How the anchor term's reason begins (trial._anchor_term): its trial seated rings and lost them
#: later, so the retry plans that trial alike.
ANCHOR_LOST = "its ring's registers left the anchor point"


def _registers_refused(whys) -> bool:
    """Do these reasons say a trial seated no ring for the registers' sake alone? One is the ring
    setup's or a ring's shortage of registers (its R or URs), and none says that a seated ring
    was lost to an anchor."""
    whys = [str(w) for w in whys]
    return (any(w.startswith((SETUP_SHORT, RING_SHORT)) for w in whys)
            and not any(w.startswith(ANCHOR_LOST) for w in whys))


def ring_registers_short(detail) -> bool:
    """Did the planning trial that refused with ``detail`` seat no ring for the registers' sake
    alone? A loop point passed its rows' checks (``candidates``), it is no crashed trial's
    (``traceback``), and its reasons say so (``_registers_refused``). Each reason is a whole
    sentence that the planner itself begins, so its start is never a label of the request's
    (a message, unlike a reason, can carry a span's label)."""
    detail = detail if isinstance(detail, dict) else {}
    reasons = detail.get("reasons")
    return (bool(detail.get("candidates")) and "traceback" not in detail
            and isinstance(reasons, dict) and _registers_refused(reasons.values()))


def entry_scratch_may_seat(detail) -> bool:
    """Can THE ENTRY SCRATCH change the plan that a ``ktime_loop_immediate_budget``
    refusal's ``detail`` reports? Only where some planning trial seated no ring for the
    registers' sake alone (``ring_registers_short``). Three places say so:
    - the reported trial itself, when it refused in the plan phase;
    - ``register_search.ring_registers_short``, the declarations at which the register search's
      trials did (regsearch._ring_registers_short);
    - ``ring_registers_short`` at the top, set when the entry timer's search did and the planner
      then planned again without the timer (planner._Search._first_pass),
      since the retry starts from the timed search.
    These plan alike with the scratch, so they are not retried: a function with no loop point,
    points refused by their rows, the buffer's room, a trial whose seated rings an anchor took
    back, and a refusal at the finish, which comes after rings were seated."""
    detail = detail if isinstance(detail, dict) else {}
    search = detail.get("register_search")
    search = search if isinstance(search, dict) else {}
    return (detail.get("ring_registers_short") is True or bool(search.get("ring_registers_short"))
            or (search.get("reported_phase", "plan") == "plan" and ring_registers_short(detail)))


def anchor_took_the_rings(detail) -> bool:
    """Did the planning trial that refused with ``detail`` seat rings that THE ANCHOR TERM
    (trial._anchor_term) then took back, every one, to give an anchor or the entry stamp its home?
    A loop point passed its rows' checks (``candidates``), it is no crashed trial's
    (``traceback``), and one of its reasons is the anchor term's (``ANCHOR_LOST``)."""
    detail = detail if isinstance(detail, dict) else {}
    reasons = detail.get("reasons")
    return (bool(detail.get("candidates")) and "traceback" not in detail
            and isinstance(reasons, dict)
            and any(str(w).startswith(ANCHOR_LOST) for w in reasons.values()))


def mask_in_addr_may_seat(detail) -> bool:
    """Can THE MASK IN THE ADDRESS (D8) change the plan that a ``ktime_loop_immediate_budget``
    refusal's ``detail`` reports? It frees the one UR the rings' mask took from the whole
    function, so where the entry scratch may seat a ring (``entry_scratch_may_seat``), and where
    the reported trial, in the plan phase, lost every seated ring to an anchor's home
    (``anchor_took_the_rings``): that UR may give the anchor its home beside a ring."""
    detail = detail if isinstance(detail, dict) else {}
    search = detail.get("register_search")
    search = search if isinstance(search, dict) else {}
    return (entry_scratch_may_seat(detail)
            or (search.get("reported_phase", "plan") == "plan" and anchor_took_the_rings(detail)))


def entry_scratch_holds(arch: Optional[str], timed_copy) -> bool:
    """Does the proof of D8 THE ENTRY SCRATCH hold, so that the ring setup's scratch may be
    units merely dead at the entry row?

    The setup runs once, before the user's first row. Its variable-latency rows (S2R, S2UR and
    LDCU) are pinned on the ring's own scoreboard, and a later setup row waits for each of them
    (``epilogue.slot_math_rows``), so none of its events outlives the setup, and a user row that
    later writes the same register has nothing to wait for. Three conditions remain: the arch's
    schema is installed (a missing schema keeps the whole-function rule), its R2UR reads its
    source at issue (``scoreboarded``: not on sm_75, sm_80 or sm_89), and the setup runs at row
    0, not at a block range's copy (D20), whose entry this proof does not cover.

    The proof names no store, so it holds for THE STG STORE's arches too (until then it
    asked for the schema's USTGR, which only kept out arches that ``immediate`` refused). A
    kernel with no R free from the entry row to every EXIT is common, and there the entry
    scratch is what gives the setup its one R."""
    return (timed_copy is None and uniform_store(arch) is not None
            and not scoreboarded("R2UR", arch))


def entry_scratch(lv, used: set, entry_row: int = 0) -> tuple:
    """D8 THE ENTRY SCRATCH: ``(R units, UR units, R top)``, the units dead at ``entry_row`` and
    not in ``used``. Where the kernel runs USETMAXREG, every R the setup takes stays at or under
    ``R top``, its lowest count's highest R, as the entry timer's does (the verifier
    cannot follow a row's allocation to the smallest any warp holds); else ``R top`` is None."""
    busy = lv.busy_at(entry_row)
    rs = [u for u in lv.free_units("R", busy) if f"R{u}" not in used]
    mx = getattr(lv, "maxnreg", None)
    top = mx.r_top(min(s.count for s in mx.sites)) if mx is not None and mx.active else None
    if top is not None:
        rs = [u for u in rs if u <= top]
    return rs, [u for u in lv.free_units("UR", busy) if f"UR{u}" not in used], top


def _take_one(pool: List[int]) -> Optional[int]:
    return pool.pop(0) if pool else None


def _take_pair(pool: List[int]) -> Optional[int]:
    """The first even UR pair of ``pool``, taken out of it."""
    for u in pool:
        if u % 2 == 0 and (u + 1) in pool:
            pool.remove(u)
            pool.remove(u + 1)
            return u
    return None


def _take_lone(pool: List[int]) -> Optional[int]:
    """A unit outside every even pair of ``pool`` (its partner ``u ^ 1`` absent), else the first."""
    u = next((u for u in pool if (u ^ 1) not in pool), None)
    if u is None:
        return _take_one(pool)
    pool.remove(u)
    return u


def _even_pairs(units) -> int:
    have = set(units)
    return sum(1 for u in have if u % 2 == 0 and u + 1 in have)


def _counted(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _short_of(shorts: List[str]) -> str:
    """``", so it is short of A, B and C"``."""
    return ", so it is short of " + (", ".join(shorts[:-1]) + " and " if len(shorts) > 1 else "") \
        + shorts[-1]


def _ring_setup(pool: List[int], free_r: List[int], mask: bool = True) -> tuple:
    """``((mask, kit) or None, why)`` in the setup's first order, today's, every unit free from the
    entry row to every EXIT. Without ``mask`` (THE MASK IN THE ADDRESS) the setup takes no mask
    and the first item is None. ``pool`` loses what the setup takes. ``why`` names what is short,
    with the counts needed and free."""
    r, m, p_all = len(free_r), len(pool), _even_pairs(pool)
    mask_unit = _take_one(pool) if mask else None
    kit_pair, kit_t, kit_one = _take_pair(pool), _take_one(pool), _take_one(pool)
    if (mask_unit is not None or not mask) and kit_pair is not None and kit_t is not None \
            and kit_one is not None and free_r:
        return (mask_unit, epi_mod.EpilogueKit(r_tmp=free_r[0], ur_base=kit_pair, ur_t=kit_t,
                                               ur_one=kit_one)), None
    # the mask is the lowest unit, so it may break the only even pair
    need = 5 if mask else 4
    shorts = (["the R"] if r < 1 else []) \
        + ([_counted(need - m, "UR", "URs")] if m < need else []) \
        + ([] if kit_pair is not None else
           ["an even pair"] if p_all < 1 or not mask else ["an even pair the mask does not break"])
    return None, (f"{SETUP_SHORT} 1 R and an even UR pair plus {need - 2} URs free from the entry "
                  f"row to every EXIT, and {r} R and {_counted(m, 'UR', 'URs')} "
                  f"({_counted(p_all, 'even pair', 'even pairs')}) are free there" + _short_of(shorts))


def _take_kit(only: List[int], rest: List[int]) -> tuple:
    """``(pair, ur_t, ur_one)`` for the setup kit, each None when it is not there, so the kit
    spends as little as it can of ``rest`` (the whole function's units, which the rings need)
    beside ``only`` (units merely dead at the entry row). Its pair is two units of ``only`` if
    they pair up, else one of each (which breaks no pair of ``rest``), else a pair of ``rest``;
    its singles come from ``only``, then from units outside every pair of ``rest``, and only
    when ``rest`` has none of those, from its first unit."""
    pair = _take_pair(only)
    if pair is None:
        both = set(only) | set(rest)
        mixed = [u for u in sorted(both) if u % 2 == 0 and u + 1 in both
                 and not {u, u + 1} <= set(rest)]
        if mixed:
            pair = mixed[0]
            for u in (pair, pair + 1):
                (only if u in only else rest).remove(u)
        else:
            pair = _take_pair(rest)
    singles = [_take_one(only) if only else _take_lone(rest) for _ in range(2)]
    return pair, singles[0], singles[1]


def _mask_order(pool: List[int]) -> List[int]:
    """The mask's candidates: units outside every even pair first, then the rest."""
    return [u for u in pool if (u ^ 1) not in pool] + [u for u in pool if (u ^ 1) in pool]


def _ring_setup_again(pool: List[int], free_r: List[int], entry, mask: bool = True) -> tuple:
    """``((mask, kit) or None, why)``: THE ENTRY SCRATCH's arrangement of the setup, tried only
    where its proof holds and the first order seats no ring. It has every unit the first had.

    The mask, which every firing writes, stays free to every EXIT. The kit lives over the setup's
    own rows only, so it takes units merely dead at the entry row (``entry``, from
    ``entry_scratch``) first and the whole function's after them (``_take_kit``). Of every mask,
    the one that leaves the whole function the most even pairs, then the most units, wins (the
    first in ``_mask_order`` on a tie). Without ``mask`` (THE MASK IN THE ADDRESS) the setup
    takes no mask, and the first item is None. Its R, too, stays at or under the lowest
    USETMAXREG count (``entry_scratch``'s ``R top``). ``pool`` keeps what the rings may take.
    ``why`` names what is short, with the counts needed and free."""
    m, whole = len(pool), set(pool)
    entry_rs, entry_urs, top = entry
    only = [u for u in entry_urs if u not in whole]
    rs = [u for u in entry_rs if u not in free_r] + [u for u in free_r if top is None or u <= top]
    best = None
    for mask_unit in (_mask_order(pool) if mask else [None]):
        rest = [u for u in pool if u != mask_unit]
        pair, t, one = _take_kit(list(only), rest)     # takes the kit's units out of rest
        if pair is None or t is None or one is None:
            continue
        score = (_even_pairs(rest), len(rest))
        if best is None or score > best[0]:
            best = (score, mask_unit, pair, t, one, rest)
    if best is not None and rs:
        _score, mask_unit, pair, t, one, left = best
        pool[:] = left
        return (mask_unit, epi_mod.EpilogueKit(r_tmp=rs[0], ur_base=pair, ur_t=t, ur_one=one)), \
            None
    # The counts beside the mask that leaves the kit the most even pairs (the first on a tie), so
    # "an even pair" is short only where every mask leaves none (the
    # first mask can be the partner of a unit dead at the entry only).
    mask_unit = max(_mask_order(pool), default=None,
                    key=lambda u: _even_pairs(only + [v for v in pool if v != u])) if mask else None
    rest = [u for u in pool if u != mask_unit]
    r, n, p = len(rs), len(only) + len(rest), _even_pairs(only + rest)
    shorts = (["a UR for its mask"] if mask and mask_unit is None else []) \
        + (["the R"] if r < 1 else []) \
        + ([_counted(4 - n, "UR", "URs")] if n < 4 else []) + (["an even pair"] if p < 1 else [])
    under = "" if top is None else f" (at or under R{top}, as the lowest USETMAXREG count allows)"
    if not mask:
        return None, (f"{SETUP_SHORT} 1 R and an even UR pair plus 2 URs dead at the entry row; "
                      f"{_counted(m, 'UR is', 'URs are')} free to every EXIT, and {r} R{under} and "
                      f"{_counted(n, 'UR', 'URs')} ({_counted(p, 'even pair', 'even pairs')}) are "
                      f"dead at the entry row" + _short_of(shorts))
    return None, (f"{SETUP_SHORT} 1 UR free from the entry row to every EXIT for its mask, "
                  "and 1 R and an even UR pair plus 2 URs dead at the entry row; "
                  f"{_counted(m, 'UR is', 'URs are')} free to every EXIT, and {r} R{under} and "
                  f"{_counted(n, 'UR', 'URs')} ({_counted(p, 'even pair', 'even pairs')}) besides "
                  f"the mask are dead at the entry row" + _short_of(shorts))


def _ring_setup_lent(pool: List[int], free_r: List[int], entry) -> tuple:
    """``((None, kit) or None, why)``: THE BORROWED RING's setup (D8). The kit's pair holds the
    warp's slot base, which every borrowed firing reads, so it is free from the entry row to
    every EXIT. Its two scratch URs and its R live over the setup's own rows only, so where the
    entry scratch's proof holds (``entry``, from ``entry_scratch``) they are units merely dead
    at the entry row first, and the whole function's after them. It takes no mask: each firing
    keeps its own in the address pair it borrows. ``pool`` keeps what the counters may take."""
    m, p_all, whole = len(pool), _even_pairs(pool), set(pool)
    entry_rs, entry_urs, top = entry if entry is not None else ([], [], None)
    only = [u for u in entry_urs if u not in whole]
    rs = [u for u in entry_rs if u not in free_r] + [u for u in free_r if top is None or u <= top]
    pair = _take_pair(pool)
    singles = [_take_one(only) if only else _take_lone(pool) for _ in range(2)]
    if pair is not None and None not in singles and rs:
        return (None, epi_mod.EpilogueKit(r_tmp=rs[0], ur_base=pair, ur_t=singles[0],
                                          ur_one=singles[1])), None
    shorts = (["the R"] if not rs else []) + (["an even pair"] if pair is None else []) \
        + ([_counted(singles.count(None), "UR", "URs")] if None in singles else [])
    scratch = ("dead at the entry row" if entry is not None
               else "free from the entry row to every EXIT")
    return None, (f"{SETUP_SHORT} an even UR pair free from the entry row to every EXIT for the "
                  f"base its rings share, and 1 R and 2 URs {scratch}; "
                  f"{_counted(m, 'UR is', 'URs are')} free to every EXIT "
                  f"({_counted(p_all, 'even pair', 'even pairs')})" + _short_of(shorts))


def _seat_lent(lv, cand: Dict[int, _RingChoice], used: set, free_r: List[int], pairs: frozenset,
               word_budget: Optional[int], reserve: int, lend: dict) -> Optional[tuple]:
    """THE BORROWED RING's seating of every candidate (D8) -> ``(rings, kit, warnings,
    denied)``, or None when its setup finds no registers. ``lend["windows"]`` names the
    candidates whose ring may be a borrowed one and the rows each of their stamps is held
    across, ``lend["own"]`` the stamp homes an anchor's ring keeps (``lend_windows``), and
    ``lend["entry"]`` is the entry scratch where its proof holds.
    A candidate whose firing finds its registers by the function's liveness
    (regplan.ur_lend_short) owns a counter and nothing else; any other is seated as today,
    with its mask in its own address pair, while the registers last (``_seat_rings``)."""
    w: List[str] = []
    d: Dict[int, str] = {}
    pool = _ur_pool(lv, used)
    setup, _why = _ring_setup_lent(pool, free_r, lend.get("entry"))
    if setup is None:
        return None
    taken = {int(u[2:]) for u in used if u[:2] == "UR" and u[2:].isdigit()}

    def short(pid: int, held: set) -> str:
        return regplan_mod.ur_lend_short(lv, lend["windows"][pid], held | taken,
                                         stamps=pid not in lend["own"])

    out, kit = _seat_rings(setup, pool, cand, w, d, pairs, word_budget, reserve,
                           lend=(lend["windows"], short, lend["own"]))
    return out, kit, w, d


def _ring_registers(lv, cand: Dict[int, _RingChoice], used: set, warnings: List[str],
                    denied: Dict[int, str], pairs: frozenset = frozenset(),
                    word_budget: Optional[int] = None, reserve: int = 0, entry=None,
                    state: Optional[dict] = None, mask_in_addr: bool = False,
                    lend: Optional[dict] = None
                    ) -> Tuple[Dict[int, _RingRegs], Optional[epi_mod.EpilogueKit]]:
    """Give every candidate its uniform registers, or drop it.

    How many points store every firing is a budget outcome, decided in rank order: each ring
    needs two even UR pairs, a counter and one or two homes free to every EXIT, and its words
    must fit ``word_budget``. Homes count cumulatively, and ``reserve`` more stay out for stamps
    that must always home (dsv4 shared once lost its entry stamp to the rings). The register
    plan's pool is wider, so a refusal here is conservative.

    The setup kit and the mask are taken free from the entry row to every EXIT as well, which
    once kept a gained wait away (D7 gate 2: a setup ``S2R R4`` made the user's ``LDC.64 R4``
    wait). ``entry`` (``entry_scratch``) is given only in planner._plan_once's retry of a
    request whose first plan refused its rings for the registers' sake (``entry_scratch_may_seat``):
    there, when that order seats no ring, the setup
    is arranged again on THE ENTRY SCRATCH (``_ring_setup_again``), and ``state["entry_scratch"]``
    says that its rings are seated so (the plan's note names it). Without ``entry`` this is
    today's code, so a capture that plans today keeps its registers.

    ``mask_in_addr`` is True only in planner._plan_once's last retry (THE MASK IN THE ADDRESS,
    D8): both arrangements take no mask, and each ring's mask is the low half of its own address
    pair (``_seat_rings``), so the whole function keeps one more UR for the rings and the homes.
    ``state["mask_in_addr"]`` then says that rings are seated.

    THE BORROWED RING (D8), with ``lend`` (``windows``, ``entry``, ``last``; trial.
    _plan_immediate_rings): the candidates are seated again by ``_seat_lent`` where the seating
    above leaves one out for want of uniform registers while it seats another, and where it
    seats none in planner._plan_once's last retry (``lend["last"]``). That seating stands only
    when it seats more rings. ``lend["today"]`` then says how many the seating above gave,
    ``state["borrowed"]`` that rings are seated so, and each borrowed ring's candidate takes
    its scoreboard and note (``_RingChoice.lent``). So a trial whose candidates all seat
    above keeps its registers, and so does a request that plans through the earlier retries."""
    w: List[str] = []
    d: Dict[int, str] = {}
    pool = _ur_pool(lv, used)
    free_r = [u for u in lv.free_units("R", lv.busy_to_exit(0)) if f"R{u}" not in used]
    setup, why = _ring_setup(pool, free_r, mask=not mask_in_addr)
    out, kit = ({}, None) if setup is None else _seat_rings(setup, pool, cand, w, d, pairs,
                                                            word_budget, reserve)
    if not out and entry is not None:
        w, d = [], {}
        pool = _ur_pool(lv, used)
        setup, why = _ring_setup_again(pool, free_r, entry, mask=not mask_in_addr)
        out, kit = ({}, None) if setup is None else _seat_rings(setup, pool, cand, w, d, pairs,
                                                                word_budget, reserve)
        if out and state is not None:
            state["entry_scratch"] = True
    if out and mask_in_addr and state is not None:
        state["mask_in_addr"] = True
    if setup is None:
        w.append(why + "; no loop point can store its firings")
        d = {pid: why for pid in cand}
    short = any(str(x).startswith((SETUP_SHORT, RING_SHORT)) for x in d.values())
    if lend is not None and lend["windows"] and short and (out or lend.get("last")):
        got = _seat_lent(lv, cand, used, free_r, pairs, word_budget, reserve, lend)
        if got is not None and len(got[0]) > len(out):
            lend["today"] = len(out)
            out, kit, w, d = got
            for pid, regs in out.items():
                if regs.borrowed:
                    cand[pid].lent()
            if state is not None:
                state.pop("entry_scratch", None)
                state.pop("mask_in_addr", None)
                if any(not regs.borrowed for regs in out.values()):
                    # a ring seated as before keeps its mask in its own address pair
                    state["mask_in_addr"] = True
                state["borrowed"] = True
    warnings.extend(w)
    denied.update(d)
    return out, kit


def _seat_rings(setup: tuple, pool: List[int], cand: Dict[int, _RingChoice], warnings: List[str],
                denied: Dict[int, str], pairs: frozenset, word_budget: Optional[int],
                reserve: int, lend: Optional[tuple] = None
                ) -> Tuple[Dict[int, _RingRegs], Optional[epi_mod.EpilogueKit]]:
    """The rings, in rank order, from what ``pool`` keeps after ``setup`` (``(mask, kit)``). A
    mask of None is THE MASK IN THE ADDRESS: each ring's mask is its own address pair's low
    half, which the firing's ULOP3.LUT writes and the UIMAD.WIDE.U32 then reads and overwrites
    (epilogue.ring_address_rows).

    ``lend`` (THE BORROWED RING, ``_seat_lent``): ``(windows, short, own)``. A candidate in
    ``windows`` takes one UR free to every EXIT, its counter, when ``short(pid, held)`` finds
    the registers its firing borrows (``held``: the setup's URs and the counters so far), and
    shares the kit's pair as its base. Its stamps live in borrowed registers, so it keeps no
    home out of the pool, but for an anchor, which keeps ``own[pid]`` of them."""
    mask, kit = setup
    out: Dict[int, _RingRegs] = {}
    words_used = 0
    reserved = homes_kept = max(0, int(reserve))
    held = {kit.ur_base, kit.ur_base + 1, kit.ur_t, kit.ur_one}
    for pid, ch in cand.items():
        homes = 2 if pid in pairs else 1
        need = RING_ENTRIES * homes + 1
        if word_budget is not None and words_used + need > word_budget:
            why = (f"the ktime buffer has no room for its ring: {need} words per warp, "
                   f"{max(0, word_budget - words_used)} left under the readback budget")
            warnings.append(f"point {pid} stays in loop mode 'last': {why}")
            denied[pid] = why
            continue
        # name only what is kept (reserve is the entry stamp's home)
        for_what = ("the homes of the earlier rings" + (" and the entry stamp" if reserved
                                                        else "")
                    if homes_kept > reserved else "the entry stamp's home")
        kept = f" beside the {homes_kept} kept for {for_what}" if homes_kept else ""
        lent_why = ""
        if lend is not None and pid in lend[0]:
            own = lend[2].get(pid, 0)
            if len(pool) < 1 + own + homes_kept:
                what = (f"{1 + own} URs free to every EXIT for its counter and its {own} stamp "
                        f"home(s)" if own else "1 UR free to every EXIT for its counter")
                why = (f"{RING_SHORT} {what}{kept}, and {len(pool)} uniform register(s) are "
                       f"left")
                warnings.append(f"point {pid} stays in loop mode 'last': {why}")
                denied[pid] = why
                continue
            it = _take_lone(list(pool))
            lent_why = lend[1](pid, held | {it})
            if not lent_why:
                pool.remove(it)
                held.add(it)
                homes_kept += own
                words_used += need
                out[pid] = _RingRegs(base=kit.ur_base, addr=None, iter=it, mask=None,
                                     sb=ch.lend_sb, after=ch.after, post_only=ch.post_only,
                                     borrowed=True)
                continue
            lent_why = "; " + lent_why
        if len(pool) < 5 + homes + homes_kept:
            why = (f"{RING_SHORT} {5 + homes} URs free to every EXIT (two even pairs, a counter "
                   f"and {homes} stamp home(s)){kept}, and {len(pool)} uniform register(s) are "
                   f"left{lent_why}")
            warnings.append(f"point {pid} stays in loop mode 'last': {why}")
            denied[pid] = why
            continue
        # at least six are left, so a counter is there once the pairs are
        left, pairs_left = len(pool), _even_pairs(pool)
        base, addr, it = _take_pair(pool), _take_pair(pool), _take_one(pool)
        if base is None or addr is None or it is None:
            why = (f"{RING_SHORT} two even UR pairs and a counter free to every EXIT, and the "
                   f"{left} uniform register(s) left hold "
                   f"{_counted(pairs_left, 'even pair', 'even pairs')}"
                   + _short_of([_counted(2 - pairs_left, "even pair", "even pairs")]) + lent_why)
            warnings.append(f"point {pid} stays in loop mode 'last': {why}")
            denied[pid] = why
            continue
        words_used += need
        homes_kept += homes
        held |= {base, base + 1, addr, addr + 1, it}
        out[pid] = _RingRegs(base=base, addr=addr, iter=it, mask=addr if mask is None else mask,
                             sb=ch.sb, shared=ch.shared,
                             wait_row=ch.wait_row, after=ch.after, post_only=ch.post_only)
    return out, kit


# Edge kinds that fall through from the previous block: a before-insert there runs on them.
_FT_KINDS = ("ft", "brft", "bsync", "sync")


def _fallthrough_only(facts, row: int) -> bool:
    """Does every path into ``row`` fall through the rows before it? Stricter than
    ``branch_target_rows`` the other way: a BSYNC reconvergence edge is no landing."""
    cfg = facts.cfg_calls if facts.cfg_calls is not None else facts.cfg
    b = cfg.block_of[row]
    if cfg.blocks[b][0] != row:
        return True
    return all(p == b - 1 and k in _FT_KINDS for p, k in cfg.pred.get(b, ()))


# The words of every reason a loop reaching outside ``points.sections`` gives, here and in the
# loop clock's; planner._unstored_retry looks for them in an immediate refusal's reasons.
LEAVES_SECTIONS = "reaches outside the profiled sections"


def _loop_leaves_sections(p, facts, inside) -> Optional[str]:
    """D2.5: why a loop reaching outside ``points.sections`` keeps 'last', or None."""
    if inside is None or p.loop_header is None:
        return None
    cfg = facts.cfg
    body = plan_mod.loop_body_blocks(facts, cfg.block_of[p.loop_header])
    rows = sorted(r for b in body for r in range(*cfg.blocks[b]))
    out = [r for r in rows if r not in inside]
    if not out:
        return None
    return (f"its loop ({rows_ref(rows[0], rows[-1])}) {LEAVES_SECTIONS} at "
            f"{row_ref(out[0])}: a per-iteration capture would add rows there")


# D8 THE LOOP CLOCK ("last"): every loop that holds a captured point records the clock just
# before the warp's last entry and that entry's iteration count, in two registers free from the
# entry row to every EXIT. A direct capture's loop borrows its two for its body alone and stores
# them itself where it ends (D17 THE LOOP STORE).


@dataclass
class _LoopClock:
    """One loop's two registers ("URk" or "Rk") and the points inside its body (D8). ``every``:
    those whose every stamp runs once in every iteration (``_every_iteration``), the only ones
    that end the box. ``ends``: where a loop that borrows its registers stores them
    (``_loop_ends``); () for one whose words the exit block stores. ``starts``: the rows its
    start rows go in front of (``_start_rows``), () for the header alone. ``pass_row``: the row
    behind which a loop counts its passes (``_pass_row``), None for one its latches count."""
    header: int
    latches: tuple
    count: str
    start: str
    direct: bool = False  # a UR start read by one CS2UR.32 (D3's direct capture)
    pids: tuple = ()
    every: tuple = ()
    ends: tuple = ()
    starts: tuple = ()
    pass_row: Optional[int] = None

    def names(self) -> tuple:
        return (self.count, self.start)

    def needs(self) -> tuple:
        """The points a build must time one of for this clock to be worth its registers: those
        that end the box, or any of its loop's where each pass stores its own clock."""
        return self.every if self.pass_row is None else self.pids


def loop_clock_warning(header: int, why: str) -> str:
    """The one sentence a loop without its clock earns (warning code ``loop_clock_off``)."""
    return f"loop at {row_ref(header)} records no start clock or iteration count: {why}"


def _clock_shape(facts, h_row: int, pts, sections, borrow: bool = False) -> tuple:
    """``(latches, body rows, why)`` for the loop at ``h_row``; ``why`` None when the clock fits.

    The start rows are a before-insert at the header, which every entry from outside the body
    must reach by falling through (the back edge lands ON the header row, past them). The
    counter's row is a before-insert at every back-edge BRA, which every path reaches by
    falling through (``_fallthrough_only``). THE COUNTABLE SHAPE (D8) is the rotated,
    bottom-tested loop nvcc emits: every edge out of the body is a latch's fall-through and no
    latch falls through into the body, so each iteration, the last one included, passes exactly
    one latch and the count is the iteration count. ``borrow`` (a direct capture): the header's
    own block may leave the body too (THE TOP TEST). A pass that ends there ran no row behind the
    test, so the latches still count the whole passes. Its entries are ``_start_rows``'s to
    judge. Any other shape is refused by name."""
    cfg = facts.cfg
    hb = cfg.block_of[h_row]
    if h_row == 0:
        return (), frozenset(), "its header is the function's first row, so nothing runs before it"
    if hb not in getattr(cfg, "loop_headers", ()):
        return (), frozenset(), "its header is not a loop header of the CFG of record"
    body = plan_mod.loop_body_blocks(facts, hb)
    rows = frozenset(r for b in body for r in range(*cfg.blocks[b]))
    latches = []
    for u, v in cfg.back_edges:
        if v != hb:
            continue
        r = cfg.blocks[u][1] - 1
        text = facts.texts[r]
        if emit_mod._root(text) != "BRA":
            return (), rows, f"its back edge at {row_ref(r)} is not a BRA ({text.strip()[:40]!r})"
        if not _fallthrough_only(facts, r):
            return (), rows, (f"its back edge {row_ref(r)} is a branch target, so a row inserted "
                              f"before it would be skipped")
        latches.append(r)
    if not latches:
        return (), rows, "it has no back edge"
    latches.sort()
    dominates = plan_mod.cfg_module().dominates
    for r in latches:
        if not dominates(facts.idoms, hb, cfg.block_of[r]):
            # An irreducible loop: a jump into its body bypasses the start rows, so the counter
            # can run before the start clock is read.
            return tuple(latches), rows, (f"its header does not dominate its back edge at "
                                          f"{row_ref(r)} (an irreducible loop), so a warp can "
                                          f"reach the latch without passing the header")
    latch_blocks = {cfg.block_of[r] for r in latches}
    # Whether a BRA can fall through is the CFG's word: its block's own "brft" successor,
    # whatever form the condition takes (a guard, a P or UP operand, .DIV), and kept even where
    # the CFG relabels a retreating fall-through "back".
    for r in latches:
        if any(k == "brft" and v in body for v, k in cfg.raw_succ.get(cfg.block_of[r], ())):
            return tuple(latches), rows, (f"its conditional back edge at {row_ref(r)} falls "
                                          f"through into its body, so one iteration could "
                                          f"count twice")
    for b in sorted(body - {hb} if borrow else body):
        if any(v not in body and not (b in latch_blocks and k == "brft")
               for v, k in cfg.raw_succ.get(b, ())):
            return tuple(latches), rows, (
                f"a warp can leave it at {row_ref(cfg.blocks[b][1] - 1)}, which is "
                + ("neither a latch's fall-through nor its header's own test (a break)" if borrow
                   else "not a latch's fall-through (a break, or a test at its top)")
                + ", so the count would miss its last pass")
    inside = [x for x in facts.exit_rows if x in rows]
    if inside:
        return tuple(latches), rows, (f"an EXIT at {row_ref(inside[0])} inside its body can end "
                                      f"a warp in a pass no latch counts")
    if not borrow and not all(p == hb - 1 and k in _FT_KINDS
                              for p, k in cfg.pred.get(hb, ()) if p not in body):
        return tuple(latches), rows, ("its header is entered by a jump, so no row in front of it "
                                      "runs on every entry")
    return tuple(latches), rows, _clock_leaves_sections(facts, pts, sections)


def _clock_leaves_sections(facts, pts, sections) -> Optional[str]:
    """Why the loop of the points ``pts`` takes no clock under ``points.sections``, or None."""
    for p in pts:
        why = _loop_leaves_sections(p, facts, sections)
        if why is not None:
            return why.replace("a per-iteration capture", "the loop clock")
    return None


def _start_rows(facts, h_row: int, sections) -> tuple:
    """``(rows, why)``: the rows a borrowing loop's start rows go in front of, so that one copy
    runs on every entry (D17 THE LOOP STORE): the header itself where the block before it falls
    in, and the jump that ends each other block outside the body that enters it."""
    cfg = facts.cfg_calls if facts.cfg_calls is not None else facts.cfg
    hb = cfg.block_of[h_row]
    body = plan_mod.loop_body_blocks(facts, hb)
    rows = set()
    for p, kind in cfg.pred.get(hb, ()):
        if p in body:
            continue
        r = cfg.blocks[p][1] - 1
        if p == hb - 1 and kind in _FT_KINDS:
            rows.add(h_row)
        elif emit_mod._root(facts.texts[r]) in ("BRA", "BRX") and _fallthrough_only(facts, r) \
                and (sections is None or r in sections):
            rows.add(r)
        else:
            return (), (f"it is entered from {row_ref(r)}, where no row of ours can run on every "
                        f"entry")
    return tuple(sorted(rows)), None if rows else "no row we can see enters it"


def _pass_row(facts, h_row: int, points, pts, sections, reuse_inside) -> tuple:
    """``(row, why)``: the row behind which a borrowing loop counts its passes where its latches
    cannot (D17 THE PASS STORE). Every pass runs the header's block up to its first branch, so
    the count is the passes begun, the one a break ended included. Outside every captured wait
    and, where one is, outside a reuse window."""
    cfg = facts.cfg
    hb = cfg.block_of[h_row]
    dominates = plan_mod.cfg_module().dominates
    if not all(dominates(facts.idoms, hb, u) for u, v in cfg.back_edges if v == hb):
        return None, ("a warp can enter it behind its header (an irreducible loop), so no row "
                      "runs in every pass")
    why = _clock_leaves_sections(facts, pts, sections)
    if why is not None:
        return None, why
    targets = facts.branch_target_rows()
    start, end = cfg.blocks[hb]
    waits = []
    for p in points:
        sites = _stamp_sites(facts, p, targets)
        # a bracket that reaches out of the block times the loop's own rows wherever they sit
        if all(start <= r < end for r, _side in sites):
            slots = [2 * r + (side == "after") for r, side in sites]
            waits.append((min(slots), max(slots)))
    free = []
    for r in range(start, end):
        if emit_mod._root(facts.texts[r]) in emit_mod.CF_ROOTS:
            break
        if not any(lo < 2 * r + 1 < hi for lo, hi in waits):
            free.append(r)
    if not free:
        return None, ("its header's block is one branch or one captured wait, so no row of ours "
                      "can run in every pass without changing that wait")
    return next((r for r in free if r + 1 == end or not reuse_inside[r + 1]), free[0]), None


def _stamp_sites(facts, p, targets) -> list:
    """``[(row, side)]``: where the emitter puts ``p``'s stamps (``Emitter._emit_shape``). A span
    stamps before its first row and after its last (a peeled wait after each way out). Any other
    point stamps before its row and behind it, but only behind a branch target and only before a
    control-flow row."""
    if p.span:
        return [(p.span[0], "before")] + [(r, "after") for r in (p.post_rows or (p.span[1],))]
    x = p.row
    if emit_mod._root(facts.texts[x]) in emit_mod.CF_ROOTS:
        return [(x, "before")]
    return [(x, "after")] if x in targets else [(x, "before"), (x, "after")]


def _header_leaves(facts, h_row: int, latches) -> bool:
    """Can the header's own block leave the loop at ``h_row`` other than as a latch falling
    through (THE TOP TEST)? Such a loop's last pass ends at the test: it runs the header's
    block once more than the latches count, and no row behind the test."""
    cfg = facts.cfg
    hb = cfg.block_of[h_row]
    body = plan_mod.loop_body_blocks(facts, hb)
    is_latch = hb in {cfg.block_of[r] for r in latches}
    return any(v not in body and not (is_latch and k == "brft")
               for v, k in cfg.raw_succ.get(hb, ()))


def _loop_ends(facts, latches, rows, top_test: bool) -> tuple:
    """``[(row, side)]`` where a loop of THE COUNTABLE SHAPE stores its two words (D17 THE LOOP
    STORE): behind each latch that falls out of it, which a warp runs once, as it leaves. A loop
    its header's test can leave has no such row for every way out, so it stores them in front of
    each latch, in every iteration."""
    if top_test:
        return tuple((r, "before") for r in latches)
    cfg = facts.cfg
    return tuple((r, "after") for r in latches
                 if any(k == "brft" and cfg.blocks[v][0] not in rows
                        for v, k in cfg.raw_succ.get(cfg.block_of[r], ())))


def _borrowed_urs(lv, facts, rows, divergent: bool, used: set, clocks: Dict[int, _LoopClock],
                  held: Dict[int, Optional[frozenset]]) -> tuple:
    """``(URs, rows they are held at)``: the uniform registers a loop with body ``rows`` may hold
    its two words in (D17 THE LOOP STORE). Free at every row of the body, with no kernel write
    still to land there, and not a clock's of a loop that shares a row (``held``: each clock's
    rows). A body with a CALL also runs rows outside it, and one whose lanes part (``divergent``)
    can still be running in some lanes while others run on, so each takes registers free at every
    row and shares them with no loop (None)."""
    own = (None if divergent or any(facts.roots[r] == "CALL" for r in rows)
           else frozenset(rows))
    busy = lv.busy_to_exit(0)
    if own is not None:
        busy = lv.busy_rows(own)
        for r in own:
            busy |= lv.ur_landing[r]
    taken = set(used)
    for h, lc in clocks.items():
        if own is None or held[h] is None or held[h] & own:
            taken.update(lc.names())
    return [u for u in lv.free_units("UR", busy) if f"UR{u}" not in taken], own


def _every_iteration(facts, p, h_row: int, latches, targets, top_test: bool = False) -> bool:
    """Does every stamp of ``p`` run once in every iteration of the loop at ``h_row`` (D8 THE
    EVERY-ITERATION POINTS)? Each stamp site must sit in a block that dominates every latch and
    whose innermost loop is this one. A stamp before a row a branch lands on is skipped by the
    jump (the header's back edges first), and one behind a control-flow row runs
    only on its fall-through, so neither repeats. That also leaves out a bracket around the whole
    loop (its pre runs once, before it) and an mbarrier wait (its bracket is outside the spin
    loop). ``top_test``: the header's block can leave the loop (``_header_leaves``), so a stamp
    in that block runs once more than the latches count and is left out too."""
    cfg, dominates = facts.cfg, plan_mod.cfg_module().dominates
    for r, side in _stamp_sites(facts, p, targets):
        if side == "before" and (r in targets or not _fallthrough_only(facts, r)):
            return False
        if side == "after" and emit_mod._root(facts.texts[r]) in emit_mod.CF_ROOTS:
            return False
        if top_test and cfg.block_of[r] == cfg.block_of[h_row]:
            return False
        if facts.loop_header_row[r] != h_row or not all(
                dominates(facts.idoms, cfg.block_of[r], cfg.block_of[x]) for x in latches):
            return False
    return True


def _r2ur_unheld(facts) -> bool:
    """Can no R2UR of ours be held here? Where R2UR reads its source late (sm_75/80/89) its hold
    needs a scoreboard index no row of the kernel touches (``Emitter.can_hold_r2ur``)."""
    if not scoreboarded("R2UR", facts.arch):
        return False
    used = set()
    for c in facts.ctrl:
        used.update(i for i in (c[2], c[3]) if 0 <= i < 6)
        used.update(i for i in range(6) if c[4] >> i & 1)
    return len(used) == 6


def _spin_of_its_own_loop(p) -> bool:
    """Is ``p`` a D9 spin wait whose own loop is the spin loop? Its bracket sits outside that loop
    and D9 closes its rows to points, so the spin loop is no clock candidate (each
    one got a sentence with advice no one could follow)."""
    return (bool(p.span) and p.kind not in SPAN_KINDS and p.span[0] != p.span[1]
            and p.loop_header == p.span[0])


def _no_registers_why(arch: str, unheld: bool, r_ok: bool, reuse_blocked: bool,
                      borrow: bool = False, alone: bool = False) -> str:
    """Why a loop whose shape fits gets no clock registers. ``unheld``: the counter found one,
    but the start clock could only be uniform and no R2UR hold fits (``_r2ur_unheld``).
    ``alone``: a borrowing loop that shares its registers with no other (``_borrowed_urs``)."""
    if borrow:   # direct capture, on arches whose R2UR needs no hold
        if reuse_blocked:
            return ("the R2UR that fills its uniform start clock cannot sit in the reuse window "
                    "at its header")
        return ("no two uniform registers are free at every row of "
                + ("the kernel for its start clock and its counter, which a loop needs when it "
                   "has a CALL or its lanes can leave it at different times" if alone
                   else "it for its start clock and its counter"))
    if unheld:
        return (f"on {arch} the R2UR that fills a uniform start clock needs a scoreboard index "
                f"for its hold and the kernel uses all six, and "
                + ("no regular register is free from the entry row to every EXIT for it" if r_ok
                   else "its lanes can leave it at different times, so a regular one would "
                   "hold one lane's clock"))
    if reuse_blocked:
        return ("its lanes can leave it at different times, so its start clock needs a uniform "
                "register, and the R2UR that fills one cannot sit in the reuse window at its "
                "header")
    if r_ok:
        return ("no two registers (uniform or regular) are free from the entry row to every "
                "EXIT for its start clock and its counter")
    return ("its lanes can leave it at different times, so it needs two uniform registers free "
            "from the entry row to every EXIT, and they are not")


def _points_by_loop(points) -> Dict[int, list]:
    """``{header row: its points}`` of every loop that is a captured point's own loop."""
    by_h: Dict[int, list] = collections.defaultdict(list)
    for p in points:
        if p.loop_header is not None and p.kind not in ("entry", "exit") \
                and not _spin_of_its_own_loop(p):
            by_h[p.loop_header].append(p)
    return by_h


@dataclass
class _LoopShape:
    """Where one loop's clock rows go, before any register is picked (``_LoopClock`` says what
    each field means). ``rows``: its body. ``why``: why it can have no clock, else None."""
    latches: tuple
    rows: frozenset
    pids: tuple
    why: Optional[str]
    every: tuple = ()
    ends: tuple = ()
    starts: tuple = ()
    pass_row: Optional[int] = None


def _loop_shape(facts, h_row: int, points, own, sections, borrow: bool) -> _LoopShape:
    """THE COUNTABLE SHAPE where the loop at ``h_row`` has it and one of its points runs in every
    iteration; else, in a borrowing (direct) capture, its passes (D17 THE PASS STORE). ``own``:
    the points whose own loop it is."""
    latches, rows, why = _clock_shape(facts, h_row, own, sections, borrow=borrow)
    pids = tuple(sorted(p.pid for p in points if p.row in rows
                        and p.kind not in ("entry", "exit")))
    targets = facts.branch_target_rows()
    top_test = borrow and bool(latches) and _header_leaves(facts, h_row, latches)
    every = tuple(p.pid for p in sorted(points, key=lambda q: q.pid)
                  if p.pid in pids
                  and _every_iteration(facts, p, h_row, latches, targets, top_test))
    if why is None and not every:
        why = ("none of its captured points runs once in every iteration, so no stamp marks "
               "where its last iteration starts")
    shape = _LoopShape(latches, rows, pids, why, every)
    if not borrow or not rows:
        return shape
    shape.starts, no_start = _start_rows(facts, h_row, sections)
    if why is None:
        shape.ends = _loop_ends(facts, latches, rows, top_test)
    if not shape.ends:
        shape.pass_row, shape.why = _pass_row(facts, h_row, points, own, sections,
                                              _reuse_inside_rows(facts, targets))
        shape.every, shape.ends = (), ((shape.pass_row, "after"),)
    shape.why = shape.why or no_start
    return shape


def _loop_clocks(points, facts, lv, used: set, warnings: List[str], *,
                 direct_ur: bool = False, sections=None, off: Optional[str] = None,
                 short: Optional[list] = None, lost: Optional[list] = None,
                 borrow: bool = False,
                 split_rows: frozenset = frozenset()) -> Dict[int, _LoopClock]:
    """``{header row: _LoopClock}`` for every loop that is a captured point's own loop (D8 THE
    LOOP CLOCK), innermost first. Each takes two registers free from the entry row to every
    EXIT: uniform ones where free, else regular ones, which every stamp competes for. A loop
    that cannot keep both records neither and says why; this never refuses. ``borrow`` (a direct
    capture, D17 THE LOOP STORE): each loop takes two uniform registers for its body alone, so a
    clock costs no point and loops that share no row share registers; a loop tested at its top
    counts too, and one no latch can count for counts its passes (D17 THE PASS STORE).
    ``split_rows``: ``lane_split_rows``, for a borrowing plan. ``off``: why no loop
    gets a clock in this plan; each loop whose shape holds says it instead. ``lost`` collects
    the loops that took no clock for want of registers a freed unit could supply (the entry
    timer's, D5), and ``short`` those that regular registers alone would complete, which a
    larger declaration supplies."""
    by_h = _points_by_loop(points)
    if not by_h:
        return {}
    reuse_inside = _reuse_inside_rows(facts, facts.branch_target_rows())
    divergent = set(getattr(facts, "divergent_rows", ()) or ()) | split_rows
    pool_ur = _ur_pool(lv, used)
    pool_r = [] if borrow else [
        u for u in lv.free_units("R", lv.busy_to_exit(0)) if f"R{u}" not in used]
    held: Dict[int, Optional[frozenset]] = {}   # borrow: the rows each clock holds its URs at
    # A UR start goes through an R2UR unless it is read directly; where no hold fits, an R
    # start (one CS2R.32) is the only one the build can place.
    ur_start = direct_ur or not _r2ur_unheld(facts)
    depth = getattr(facts, "loop_depth", None)
    out: Dict[int, _LoopClock] = {}
    for h in sorted(by_h, key=lambda r: (-int(depth[r] if depth is not None else 0), r)):
        shape = _loop_shape(facts, h, points, by_h[h], sections, borrow)
        why = shape.why or off
        if why is None:
            parted = bool({h, *shape.latches} & divergent)
            if borrow:
                pool_ur, held[h] = _borrowed_urs(lv, facts, shape.rows | set(shape.starts),
                                                 parted, used, out, held)
            # A regular register counts and reads the clock per lane, and the exit block stores
            # one elected lane's word: only where every lane runs the loop together.
            r_ok = not borrow and not parted
            # The counter's IADD3 reads its R: never inside a reuse window (THE REUSE WINDOW).
            r_count_ok = r_ok and not any(reuse_inside[r] for r in shape.latches)
            count = (f"UR{pool_ur.pop()}" if pool_ur
                     else f"R{pool_r.pop()}" if pool_r and r_count_ok else None)
            order = ((pool_ur, "UR"), (pool_r, "R")) if r_ok else ((pool_ur, "UR"),)
            if any(reuse_inside[r] for r in shape.starts or (h,)) and not direct_ur:
                # A UR start's R2UR reads its courier R: never inside a reuse window.
                order = ((pool_r, "R"),) if r_ok else ()
            reuse_blocked = not order
            if not ur_start:
                order = tuple(o for o in order if o[1] == "R")
            start = next((f"{kind}{pool.pop()}" for pool, kind in order if pool), None)
            if count is None or start is None:
                for reg in (count, start):
                    if reg is not None:
                        (pool_ur if reg.startswith("UR") else pool_r).append(int(reg.lstrip("UR")))
                why = _no_registers_why(facts.arch, count is not None and not ur_start, r_ok,
                                        reuse_blocked, borrow, borrow and held[h] is None)
                # A reuse window or a lane-divergent loop with no UR start: no register helps.
                if lost is not None and not reuse_blocked and (ur_start or r_ok):
                    lost.append(h)
                # A larger declaration adds only regular registers: short when one can fill
                # each missing register (a counter outside a reuse window, a start allowed an R).
                if short is not None and (count is not None or r_count_ok) \
                        and (start is not None or any(kind == "R" for _, kind in order)):
                    short.append(h)
        if why is not None:
            warnings.append(loop_clock_warning(h, why))
            continue
        out[h] = _LoopClock(header=h, latches=shape.latches, count=count, start=start,
                            direct=direct_ur and start.startswith("UR"), pids=shape.pids,
                            every=shape.every, ends=shape.ends, starts=shape.starts,
                            pass_row=shape.pass_row)
    return out


def direct_loop_words(points, facts) -> int:
    """The record words a direct capture's loops take when every one finds its registers: a
    count and a start clock each, and the last pass's clock where it counts its passes."""
    shapes = [_loop_shape(facts, h, points, own, None, True)
              for h, own in _points_by_loop(points).items()]
    return sum(2 + (s.pass_row is not None) for s in shapes if s.why is None)
