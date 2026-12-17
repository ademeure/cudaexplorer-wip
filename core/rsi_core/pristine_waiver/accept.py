"""Accepting the compiler's own pairs (accept_pair, late_read_overwriters, _pair_paths).

Pure, standard library only.
"""
from __future__ import annotations

import heapq
from typing import Dict, FrozenSet, Optional, Sequence, Tuple

from ..ctrl import only_waits_longer
from . import cfg, guards, model
from .cfg import _listing_row, _preds, _same_row, _succ_of
from .guards import _branches_unperturbed, _reaching
from .model import (
    Program,
    Unread,
    Verdict,
    _kills_at,
    _no,
    _once,
    _writes_at,
    failed_readings,
)
from .standin import _guards_kept, _marker_only
from .tokens import _FLOOR_FAR_CYCLES, CALL_DEPTH, _guard_pred


def _walk_pair_paths(prog: Program, j: int, i: int, reg: Optional[str]) -> Optional[FrozenSet[int]]:
    # the walk's states are (row, the CALLs it entered): a RET goes back to its own CALL only
    first = cfg._ctx_next(prog, j, ())
    if first is None:
        return None
    edges: dict = {}
    reached: set = set()
    todo = list(first)
    while todo:
        s = todo.pop()
        k = s[0]
        if k == i:
            reached.add(s)
            continue
        if k == j or s in edges:
            continue
        if reg is not None:
            try:
                if reg in _kills_at(prog, k):
                    continue  # the window of reg ends here on this path
            except Unread:
                pass          # a row we cannot read kills nothing for sure
        nxt = cfg._ctx_next(prog, k, s[1])
        if nxt is None:
            return None
        edges[s] = nxt
        todo.extend(nxt)
    if not reached:
        return frozenset()
    back: dict = {}
    for s, nxt in edges.items():
        for t in nxt:
            back.setdefault(t, []).append(s)
    rows = {i, j}
    good: set = set()
    todo = [p for r in reached for p in back.get(r, ())]
    while todo:
        s = todo.pop()
        if s not in good:
            good.add(s)
            rows.add(s[0])
            todo.extend(back.get(s, ()))
    return frozenset(rows)


def _pair_paths_one(prog: Program, j: int, i: int, reg: Optional[str]) -> Optional[FrozenSet[int]]:
    """``_pair_paths`` of one register (None: every path), kept on ``prog`` when no register reading
    failed on the way (failed_readings): a tier's records name a pair once per rule and register, and
    accept_pair walks the original twice, so s1's 709 records asked 836 walks 2,313 times."""
    memo = _once(prog, "_pair_paths_memo", dict)
    key = (j, i, reg, CALL_DEPTH)
    if key in memo:
        return memo[key]
    failed = failed_readings(prog)
    got = _walk_pair_paths(prog, j, i, reg)
    if failed_readings(prog) == failed:
        memo[key] = got
    return got


def _pair_paths(prog: Program, j: int, i: int,
                regs: Optional[FrozenSet[str]] = None) -> Optional[FrozenSet[int]]:
    """Every row on a path from producer ``j`` to consumer ``i`` that meets neither row again (the
    two rows included); frozenset() when no such path runs; None when a row such a path may take
    has successors the graph cannot name, because that transfer might land anywhere.

    ``regs``: only the paths on which one of these registers is not surely overwritten before ``i``
    (the union over them). A late read's window ends at the first overwrite on each path, and that
    row is judged as its own pair (``_accept_one_row``), so a path through it is not this pair's."""
    if regs is not None:
        got: set = set()
        for r in sorted(regs):
            one = _pair_paths_one(prog, j, i, r)
            if one is None:
                return None
            got |= one
        return frozenset(got)
    # with no register the walk reads only the program's texts and resolved targets, which are fixed at
    # construction, and CALL_DEPTH, so its answer is kept on the program under all three; a walk with
    # registers is not kept, so a failed reading is retried
    kept, key = _once(prog, "_paths_kept", dict), (j, i, CALL_DEPTH)
    if key not in kept:
        kept[key] = _pair_paths_one(prog, j, i, None)
    return kept[key]


def _accept_conditions(edited: Program, pristine: Program, rows) -> Optional[str]:
    """None while the conditions under which the compiler's pair runs are the original's, else why
    not. ``rows``: the rows of the pair's paths in ``edited``. An edit that only replaced marker
    regions and removed dead rows left every value the compiler could know as it was, because the
    regions hid theirs (core/README.md, "Accepting the compiler's own pairs"), so its pairs need only
    their guards to be written by the compiler's own rows. Any other edit needs every guard still
    computed as the original computed it and every branch that can reach those rows still deciding
    as it did, so the pair runs together only where the compiler's listing let it run."""
    only = _marker_only(edited, pristine)
    if only is None:
        return _guards_kept(edited, pristine, rows)
    branches = _reaching(edited, pristine, rows)
    preds = {_guard_pred(edited.texts[k]) for k in rows} - {None}
    why = guards._slice_unperturbed(edited, pristine, preds, branches=branches) if preds else None
    if not why:
        why = _branches_unperturbed(edited, pristine, branches)
        why = why and ("the edit may change where a branch sends lanes, so the pair may run where the "
                       f"original's never ran: {why}")
    return why and f"{why} (it is not an edit of marker regions alone: {only})"


def _overwriters(prog: Program, i: int, reads) -> Tuple[FrozenSet[int], Optional[str]]:
    """(the rows that may first overwrite a register of ``reads`` on a path from row ``i``, None), or
    (frozenset(), why that window cannot be judged): a row the patch inserted may overwrite one, or a
    transfer the control-flow graph cannot resolve comes first. A walk stops at a sure write. A row of
    the compiler's whose registers cannot be read may write any, so it is one, and the walk goes on.
    A callee the walk entered returns only to its own CALL's next row (``_ctx_next``)."""
    text = (prog.texts[i] or "").strip().rstrip(";")
    out: set = set()

    def unresolved(x, reg):
        return frozenset(), (f"`{(prog.texts[x] or '').strip().rstrip(';')}`, a transfer the control-flow "
                             f"graph cannot resolve, follows `{text}` while it still holds {reg}")

    for reg in sorted(reads):
        seen: set = set()
        todo = cfg._ctx_next(prog, i, ())
        if todo is None:
            return unresolved(i, reg)
        while todo:
            x, st = todo.pop()
            if (x, st) in seen:
                continue
            seen.add((x, st))
            try:
                writes = reg in _writes_at(prog, x)
                kills = writes and reg in _kills_at(prog, x)
            except Unread:
                writes, kills = True, False
            if writes:
                if prog.pcs[x] is None:
                    return frozenset(), (f"the inserted row `{(prog.texts[x] or '').strip().rstrip(';')}` "
                                         f"may overwrite {reg}, which `{text}` still holds")
                out.add(x)
                if kills:
                    continue
            nxt = cfg._ctx_next(prog, x, st)
            if nxt is None:
                return unresolved(x, reg)
            todo.extend(nxt)
    return frozenset(out), None


def late_read_overwriters(prog: Program, i: int) -> Tuple[FrozenSet[int], Optional[str]]:
    """``_overwriters`` of every register row ``i`` reads, its guard among them, for a caller that
    judges a record of that one row itself (kerneltools' force): (the rows that may first
    overwrite one, None), or (frozenset(), why not): a row the patch inserted may overwrite one, a
    transfer the control-flow graph cannot resolve follows the row while it still holds one, or the
    registers of row ``i`` itself cannot be read (another row whose registers cannot be read counts
    as one that writes the register)."""
    try:
        return _overwriters(prog, i, model._reads_at(prog, i))
    except Unread as e:
        return frozenset(), f"the registers of `{(e.text or '').strip().rstrip(';')}` cannot be read"


def _near_rows(prog: Program, rows, j: int, i: int, limit: int) -> FrozenSet[int]:
    """The rows of ``rows`` (a pair's paths) on a path from ``j`` to ``i`` shorter than ``limit`` cycles
    of stalls. Every path shorter than that holds only these rows, so a pair is judged on them, and a
    longer path meets the floor whatever it holds."""
    def run(start, step, weight, stop):
        dist = {start: 0}
        heap = [(0, start)]
        while heap:
            d, k = heapq.heappop(heap)
            if d > dist[k] or (k == stop and k != start):
                continue
            for y in step(k):
                if y in rows:
                    nd = d + weight(k, y)
                    if nd < dist.get(y, limit):
                        dist[y] = nd
                        heapq.heappush(heap, (nd, y))
        return dist
    succ, preds = _succ_of(prog), _preds(prog)
    fwd = run(j, lambda k: succ[k] or (), lambda k, y: prog.stall[k], i)
    back = run(i, lambda k: preds[k], lambda k, y: prog.stall[y], j)
    return frozenset(k for k in rows if k in fwd and k in back and fwd[k] + back[k] < limit)


def _accept_one_row(i: int, edited: Program, pristine: Program, edited_his: Sequence[int],
                    pristine_his: Sequence[int]) -> Verdict:
    """A one-row record (S5, a token row's read scoreboard) on the compiler's own row with its own
    control word. What the record guards is the row's late read of its sources, so every path from the
    row to a later row that may overwrite one of them must be the compiler's, as a pair of those two
    rows is (``_accept_two_rows``, no cycle count cut: rows, words, ways in and out, guards), and an
    overwrite the patch inserted declines. The verdict's rows are every row of those paths."""
    pc = edited.pcs[i] if i < len(edited.pcs) else None
    p = None if pc is None else pristine.row_of(pc)
    if p is None:
        return _no("the one row the record names is one the patch inserted", row=i)
    if not _same_row(edited, i, pristine, p):
        return _no(f"the patch changed {_listing_row(pristine, p)}", row=i)
    if not only_waits_longer(edited_his[i], pristine_his[p]):
        return _no(f"the fill changed the control word of {_listing_row(pristine, p)}", row=i,
                   rewritten=True, rows=(i,), pcs=(pc,))
    try:
        over, why = _overwriters(edited, i, model._reads_at(edited, i))
    except Unread as e:
        return _no(f"the registers of `{(e.text or '').strip().rstrip(';')}` cannot be read")
    if why:
        return _no(why, row=i)
    rows, pcs, rewritten = {i}, {pc}, []
    late = model._reads_at(edited, i)
    for w in sorted(over):
        try:
            regs = late & _writes_at(edited, w)
        except Unread:
            regs = late   # a row we cannot read may write any of them
        # empty only when the walk could not read row w but this reading can: a failed reading is not
        # cached, so the walk counted w as a writer. Judge it on every late read, as an unread row
        regs = regs or late
        v = _accept_two_rows(i, w, edited, pristine, edited_his, pristine_his, fixed_latency=False,
                             regs=regs)
        if not v.waivable:
            v = _no(f"on the way from `{(edited.texts[i] or '').strip().rstrip(';')}` to "
                    f"`{(edited.texts[w] or '').strip().rstrip(';')}`, which overwrites a register the "
                    f"first reads late: {v.why}", **v.detail)
            if not v.detail.get("rewritten"):
                return v
            rewritten.append(v)
        rows.update(v.detail["rows"])
        pcs.update(v.detail["pcs"])
    if rewritten:
        # only the fill's words declined: a refill that pins every window's rows may keep them
        return _no(rewritten[0].why, **{**rewritten[0].detail, "rows": tuple(sorted(rows)),
                                        "pcs": tuple(sorted(pcs))})
    return Verdict(True, "the compiler's own row with its own control word, and every path from it to a "
                         "row that overwrites what it reads late is the compiler's; the record is accepted "
                         "on the compiler's authority, not proven by the verifier",
                   {"accepted": True, "producer": -1, "consumer": i, "producer_pc": None, "consumer_pc": pc,
                    "rows": tuple(sorted(rows)), "pcs": tuple(sorted(pcs)),
                    "marker_only": _marker_only(edited, pristine) is None})


def _accept_two_rows(j: int, i: int, edited: Program, pristine: Program, edited_his: Sequence[int],
                     pristine_his: Sequence[int], fixed_latency: bool,
                     regs: Optional[FrozenSet[str]] = None) -> Verdict:
    """``accept_pair`` of a record with a producer row. ``regs``: the window is a late read of these
    registers, so only paths on which one of them is not yet overwritten are its (``_pair_paths``)."""
    pcs = [edited.pcs[r] if r < len(edited.pcs) else None for r in (j, i)]
    if None in pcs:
        return _no("a row of the pair is one the patch inserted",
                   row=j if pcs[0] is None else i)
    j0, i0 = pristine.row_of(pcs[0]), pristine.row_of(pcs[1])
    if j0 is None or i0 is None:
        return _no("a row of the pair is not in the original program")
    if _pair_paths(pristine, j0, i0, regs) == frozenset():
        return _no("no path of the original runs from the producer to the consumer" if regs is None else
                   "no path of the original reaches the second before an earlier row overwrites that register")
    all_rows = _pair_paths(edited, j, i, regs)
    # the original's paths are asked again on purpose. With `regs` given (a one-row record) a failed
    # register reading is not cached, nor is a walk that met one (_pair_paths_one), so the second walk
    # retries it and a reading that now succeeds is cached for the checks below: one walk declined
    # records that an earlier version accepted when a reading failed and then recovered. Otherwise the second
    # is the first's kept answer
    if all_rows is None or _pair_paths(pristine, j0, i0, regs) is None:
        return _no("a path between the two rows has an indirect transfer or call the control-flow "
                   "graph cannot resolve")
    if not all_rows:
        return _no("no path of the patched program runs from the producer to the consumer")
    # a floor is met on any path of _FLOOR_FAR_CYCLES whatever it holds; a scoreboard window has no such
    # bound (a held source, a load's latency), so every row of its paths is judged. The pair's own rows
    # always are
    near =(_near_rows(edited, all_rows, j, i, _FLOOR_FAR_CYCLES) if fixed_latency else all_rows) | {j, i}
    succ_e, succ_p = _succ_of(edited), _succ_of(pristine)
    preds_e, preds_p = _preds(edited), _preds(pristine)
    edited_rows: Dict[int, int] = {}
    for k in sorted(near):
        if edited.pcs[k] is None:
            return _no(f"the inserted row `{(edited.texts[k] or '').strip().rstrip(';')}` is on a path "
                       "between the rows" + (f" shorter than {_FLOOR_FAR_CYCLES} cycles" if fixed_latency else ""),
                       row=k)
        p = pristine.row_of(edited.pcs[k])
        if p is None:
            return _no("a row on a path between the rows is not in the original program", row=k)
        if not _same_row(edited, k, pristine, p):
            return _no(f"the patch changed {_listing_row(pristine, p)}, on a path between the rows",
                       row=k)
        edited_rows[p] = k

    # every short path of the patched program is one the original ran, at the original's spacing. A
    # patched region's own rows on either side stand in for the rows they replaced
    def ends(prog, rows):
        kept = {prog.pcs[x] for x in rows if prog.pcs[x] is not None and pristine.row_of(prog.pcs[x]) is not None}
        return kept, any(prog.pcs[x] is None or pristine.row_of(prog.pcs[x]) is None for x in rows)

    def origs(rows):
        kept = {pristine.pcs[x] for x in rows if edited.row_of(pristine.pcs[x]) is not None}
        return kept, any(edited.row_of(pristine.pcs[x]) is None for x in rows)

    for p, k in sorted(edited_rows.items()):
        if p != i0:
            if succ_e[k] is None or succ_p[p] is None:
                return _no(f"{_listing_row(pristine, p)}, on a path between the rows, has an unresolved "
                           "transfer", row=k)
            (e_kept, e_new), (o_kept, o_gone) = ends(edited, succ_e[k]), origs(succ_p[p])
            if e_kept != o_kept or (e_new and not o_gone):
                return _no(f"the patch changed where {_listing_row(pristine, p)} goes next, on a path "
                           "between the rows (an inserted or moved row)", row=k)
        if p != j0:
            (e_kept, e_new), (o_kept, o_gone) = ends(edited, preds_e[k]), origs(preds_p[p])
            if e_kept != o_kept or (e_new and not o_gone):
                return _no(f"the patch added a way into {_listing_row(pristine, p)}, on a path between "
                           "the rows", row=k)
    on_path = tuple(sorted(near))
    try:
        why = _accept_conditions(edited, pristine, on_path)
    except Unread as e:
        only = _marker_only(edited, pristine)
        return _no(f"the registers of `{(e.text or '').strip().rstrip(';')}` cannot be read, so the "
                   "pair's guards and the branches that reach it cannot be checked"
                   + (f" (it is not an edit of marker regions alone: {only})" if only else ""))
    if why:
        return _no(why)
    path_pcs = tuple(sorted(pristine.pcs[p] for p in edited_rows))
    for p, k in sorted(edited_rows.items()):
        # a stall raised or a wait added keeps the compiler's spacing or better
        if not only_waits_longer(edited_his[k], pristine_his[p]):
            stall = (f" (stall S{pristine.stall[p]} to S{edited.stall[k]})"
                     if edited.stall[k] != pristine.stall[p] else "")
            return _no(f"the fill changed the control word of {_listing_row(pristine, p)}, on a path "
                       f"between the rows{stall}", row=k, rewritten=True, rows=on_path, pcs=path_pcs)
    return Verdict(True, "the compiler's own pair: both rows and every path between them are "
                         "unchanged, and the pair is accepted on the compiler's authority, not "
                         "proven by the verifier",
                   {"accepted": True, "producer": j, "consumer": i,
                    "producer_pc": pcs[0], "consumer_pc": pcs[1],
                    "rows": on_path, "pcs": path_pcs,
                    "marker_only": _marker_only(edited, pristine) is None})


def accept_pair(j: Optional[int], i: Optional[int], edited: Program, pristine: Program,
                edited_his: Sequence[int], pristine_his: Sequence[int],
                fixed_latency: bool = False) -> Verdict:
    """May the record on producer row ``j`` and consumer row ``i`` of ``edited`` be accepted on the
    compiler's authority (core/README.md, "Accepting the compiler's own pairs")? The rows' words are
    the 64 high bits of the final program, where the control word sits. ``fixed_latency``: the record
    is a floor pair, so a path past ``_FLOOR_FAR_CYCLES`` needs no check; every path of a scoreboard
    record is judged, because nothing bounds its window. A declined pair says why;
    ``detail["rewritten"]`` marks one only the fill's own control words declined, and
    ``detail["rows"]`` and ``detail["pcs"]`` hold its paths' rows of ``edited`` and their original
    addresses, for a refill that pins them and for the check of the words that ship."""
    if i is None or i < 0:
        return _no("the record names no row")
    if j is None or j < 0:
        return _accept_one_row(i, edited, pristine, edited_his, pristine_his)
    return _accept_two_rows(j, i, edited, pristine, edited_his, pristine_his, fixed_latency)
