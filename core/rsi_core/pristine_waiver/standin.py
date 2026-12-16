"""Marker lane-guard and inline-SASS stand-in region proofs.

Pure, standard library only.
"""
from __future__ import annotations

from typing import Callable, FrozenSet, List, Optional, Tuple

from ..sass_text import any_branch, guard_may_skip, has_lane_predicate_operand, may_skip, never_runs
from . import cfg, liveness, model
from .cfg import (
    _backward_defs,
    _defs_reaching,
    _listing_row,
    _pred_writers,
    _preds,
    _reaches_top,
    _same_row,
    _succ_of,
    _writes_reaching,
)
from .liveness import _kept_uniform, _live_in_at
from .model import (
    Program,
    Unread,
    _external_call,
    _kills,
    _kills_at,
    _once,
    _per_pair,
    _roots,
    _target_row,
    _writes_at,
)
from .tokens import (
    _ACCESS_BYTES,
    _CBANK,
    _CONST_REGS,
    _CONTROL_ROOTS,
    _ENDS_LANES,
    _EXIT_ARITH,
    _GIVES_UP_TURN,
    _GUARD_PREFIX,
    _LANE_MASK_RE,
    _LANE_TEST_RE,
    _MARKER_FENCE,
    _MASK_ROOTS,
    _MAYBE_SKIPPED,
    _MEM_OFFSET,
    _MEMORY_ROOTS,
    _MOV64_RE,
    _PLOP3_RE,
    _RECONVERGES,
    _REG_COPY_RE,
    _REUSE,
    _RUN_TRANSFERS,
    _SRZ_RE,
    _STAND_IN_REFUSED,
    _SUBWORD,
    _UNKNOWN_SR,
    _ZERO_MOVE,
    _conv_barrier,
    _guard_pred,
    _opcode_tok,
    _regroup_key,
    _uniform,
    guard_text,
    opcode_root,
)


def _zero_at(prog: Program, k: int, reg: str) -> bool:
    """Is ``reg`` zero when row ``k`` runs: RZ or URZ, or every write of it that may reach ``k`` a
    move of zero (``_ZERO_MOVE``), with launch reaching no path that skips them?"""
    if reg in ("RZ", "URZ"):
        return True
    if k == 0:
        return False
    preds = _preds(prog)

    def check(v: int) -> Optional[Tuple[bool, bool]]:
        t = prog.texts[v]
        if reg in _writes_at(prog, v):
            m = _ZERO_MOVE.match(t or "")
            if m is None or m.group(1) != reg:
                return None
            return True, guard_text(t) is None      # unguarded: this path's last write, a zero
        return False, False

    return _backward_defs(
        prog, preds[k], write_kill=check,
        entry_bail=lambda v: v == 0 or not preds[v],    # launch reaches k with reg unwritten
        require_nonempty=True) is not None


def _marker_address(prog: Program, k: int) -> Optional[Tuple[str, int]]:
    """Base and displacement of a whole-register shared access with a marker displacement."""
    text = prog.texts[k]
    if _roots(prog)[k] not in ("LDS", "STS") or _SUBWORD.search(_opcode_tok(text)):
        return None
    m = _MEM_OFFSET.search(text or "")
    if not m:
        return None
    offset = int(m.group(2), 0)
    return (m[1], offset) if offset % 4 == 1 else None


def _shared_marker_starts(prog: Program) -> tuple:
    """Load, store and repeated load starts across the original. A nonzero or unknown base
    can shift an access onto any marker, even though the access itself cannot be a marker."""
    def find():
        loads, stores, repeated = set(), set(), set()
        for k, root in enumerate(_roots(prog)):
            address = _marker_address(prog, k)
            if address is None:
                continue
            base, offset = address
            start = offset if _zero_at(prog, k, base) else None
            if root == "LDS" and start in loads:
                repeated.add(start)
            (loads if root == "LDS" else stores).add(start)
        return frozenset(loads), frozenset(stores), frozenset(repeated)
    return _once(prog, "_shared_marker_starts", find)


def _marker_conflict(prog: Program, k: int) -> Optional[str]:
    """Why row ``k`` cannot be treated as an independent marker, or None.

    KernelScope gives even an inout binding separate store and load offsets (INLINE_SASS_CONTRACT.md
    §15). A Program can arrive without that manifest. A store may supply a load and two loads
    of one word may agree, so check the whole original before treating the values as independent.
    """
    address = _marker_address(prog, k)
    if address is None or not _zero_at(prog, k, address[0]):
        return "is a memory row and no marker access"
    offset = address[1]
    loads, stores, repeated = _shared_marker_starts(prog)
    load = _roots(prog)[k] == "LDS"
    other = stores if load else loads
    if offset in other or None in other:
        return ("is a load that may start at a store's address" if load else
                "is a store that may start at a load's address")
    if load and (offset in repeated or None in loads):
        return "may read the same marker word as another load"
    return None


def _marker_access(prog: Program, k: int) -> bool:
    return _marker_conflict(prog, k) is None


def _plop3_copy(text: str) -> Optional[Tuple[str, str]]:
    """``(destination, source)`` when ``text`` is a PLOP3 that copies one predicate, read from its
    truth table (a source's bit in the LUT's index is 4, 2 or 1 by position), else None."""
    m = _PLOP3_RE.match(text or "")
    if m is None:
        return None
    lut, src, ops = int(m.group(5), 16), None, []
    for s in m.group(2, 3, 4):
        if s in ("PT", "!PT"):
            ops.append(s == "PT")
        elif src is not None:
            return None         # two variable sources: no copy
        else:
            src = s
            ops.append(None)
    if src is None or src.startswith("!"):
        return None

    def out(v):
        bits = [v if o is None else o for o in ops]
        return bool(lut >> (bits[0] * 4 + bits[1] * 2 + bits[2]) & 1)
    return (m.group(1), src) if out(False) is False and out(True) is True else None


def _copy_source(text: str, dest: str) -> Optional[str]:
    """The register an unguarded register copy (``_REG_COPY_RE``, ``_MOV64_RE``) moves into
    ``dest``, or None when ``text`` is no such copy of it."""
    m = _REG_COPY_RE.match(text or "")
    if m is not None:
        return m.group(2) if m.group(1) == dest else None
    m = _MOV64_RE.match(text or "")
    if m is not None:
        for u in (0, 1):
            if dest == "R%d" % (int(m.group(1)) + u):
                return "R%d" % (int(m.group(2)) + u)
    return None


def _lane_mask(prog: Program, k: int, r: str, depth: int = 0) -> bool:
    """Does register ``r`` hold the lane's SR_EQMASK when row ``k`` runs: is every write of it that
    may reach ``k`` an S2R of SR_EQMASK, or a copy of a register that holds it?"""
    defs = _writes_reaching(prog, k, r)
    if not defs or depth > 4:
        return False
    for d in defs:
        t = prog.texts[d] or ""
        m = _LANE_MASK_RE.match(t)
        if m is not None and m.group(1) == r:
            continue
        src = _copy_source(t, r)
        if src is None or not _lane_mask(prog, d, src, depth + 1):
            return False
    return True


def _lane_true(prog: Program, k: int, p: str, depth: int = 0) -> bool:
    """Is predicate ``p`` true in every lane that runs row ``k``: is every write of it that may
    reach ``k`` the lane guard's test of an SR_EQMASK read (``_lane_mask``), or a copy of a
    predicate that is?"""
    defs = _writes_reaching(prog, k, p)
    if not defs or depth > 4:
        return False
    for d in defs:
        t = prog.texts[d]
        m = _LANE_TEST_RE.match(t or "")
        if m is not None and m.group(1) == p:
            if not _lane_mask(prog, d, m.group(2)):
                return False
            continue
        cp = _plop3_copy(t)
        if cp is None or cp[0] != p or not _lane_true(prog, d, cp[1], depth + 1):
            return False
    return True


def _lane_guarded_marker(prog: Program, k: int) -> bool:
    """Row ``k`` is a marker load (``_marker_access``) under a plain ``@p`` that ``_lane_true``
    proves, so it writes in every lane that runs it: Inline SASS's glue."""
    t = prog.texts[k]
    g, p = guard_text(t), _guard_pred(t)
    return (g is not None and "!" not in g and p is not None and not p.startswith("U")
            and _roots(prog)[k] == "LDS" and _marker_access(prog, k) and _lane_true(prog, k, p))


def _opaque_def(prog: Program, k: int) -> bool:
    """Row ``k``'s result is one the compiler cannot know: a marker load (``_marker_access``) or a
    clock or timer read."""
    root = _roots(prog)[k]
    if root == "LDS":
        return _marker_access(prog, k)
    return root in ("S2R", "CS2R", "S2UR", "CS2UR") and bool(_UNKNOWN_SR.search(prog.texts[k] or ""))


def _region_defs(prog: Program, region: range, pb: int, x: str) -> Optional[FrozenSet[int]]:
    """The rows of ``region`` whose write of ``x`` may be the last before ``pb``, or None when a
    path from the region's entry reaches ``pb`` with no sure write of it (``x`` may then carry its
    value from before the region). A guarded write may not run, so it ends no path, except a marker
    load under the marker lane guard, which runs in every lane (``_lane_guarded_marker``)."""
    def check(v: int) -> Tuple[bool, bool]:
        if x in _writes_at(prog, v):
            kills = (x in _kills_at(prog, v) or (
                _lane_guarded_marker(prog, v)
                and x in _kills(prog, _GUARD_PREFIX.sub("", prog.texts[v]))))
            return True, kills
        return False, False

    return _backward_defs(
        prog, [q for q in _preds(prog)[pb] if q in region],
        write_kill=check,
        step_filter=region.__contains__,
        entry_bail=lambda v: v == region.start)     # (the entry: x unwritten on this path)


def _stand_in_shape(prog: Program, pristine: Program, s: int, e: int
                    ) -> Optional[Tuple[int, int, range]]:
    """``(pa, pb, region)`` when the inserted run ``s..e`` replaces every original row between its
    kept neighbours, and the original entered those rows only from the row above and left them only
    into the row below; else None."""
    a, b = s - 1, e + 1
    if a < 0 or b >= len(prog.texts) or prog.pcs[a] is None or prog.pcs[b] is None:
        return None
    pa, pb = pristine.row_of(prog.pcs[a]), pristine.row_of(prog.pcs[b])
    if pa is None or pb is None or pb <= pa + 1:
        return None
    region = range(pa + 1, pb)
    if any(prog.row_of(pristine.pcs[r]) is not None for r in region):
        return None
    psucc, ppred = _succ_of(pristine), _preds(pristine)
    for r in region:
        if psucc[r] is None or any(y not in region and y != pb for y in psucc[r]):
            return None
        if any(q not in region and not (q == pa and r == pa + 1) for q in ppred[r]):
            return None
    return pa, pb, region


def _markers_overlap(prog: Program, region: range) -> bool:
    """Do two marker accesses of ``region`` share a byte, one of them a load? Markers sit four
    bytes apart whatever their width, so a 64-bit store reaches the next marker's load, which then
    returns a word the region stored, and two loads of one word return equal values. The run
    standing in for the region need not keep either relation."""
    spans = []
    roots = _roots(prog)
    for r in region:
        root = roots[r]
        if root not in ("LDS", "STS"):
            continue
        t = prog.texts[r]
        m = _MEM_OFFSET.search(t or "")
        w = _ACCESS_BYTES.search(_opcode_tok(t))
        lo = int(m.group(2), 0)
        spans.append((lo, lo + (int(w.group(1)) // 8 if w else 4), root == "LDS"))
    # two stores hand on no value: a kept row reads no marker's bytes
    return any(a < d and c < b and (la or lb)
               for i, (a, b, la) in enumerate(spans) for c, d, lb in spans[i + 1:])


def _region_memory_why(pristine: Program, region: range, overlap: bool) -> Optional[str]:
    """Why ``region``'s memory rows are not marker accesses, constant loads and unguarded CTA barriers
    alone, or None. A CTA barrier (``_MARKER_FENCE``, the `fence` option's) orders the marker accesses
    and returns no value, so it tells the compiler nothing about the values the region hands on."""
    roots = _roots(pristine)
    for r in region:
        root = roots[r]
        if root.startswith(_MEMORY_ROOTS) and root not in ("LDC", "LDCU") \
                and not _MARKER_FENCE.match(pristine.texts[r] or ""):
            why = _marker_conflict(pristine, r)
            if why:
                return f"{_listing_row(pristine, r)} {why}"
    if overlap and _markers_overlap(pristine, region):
        return "two of its marker accesses share a byte"
    return None


def _exit_source(text: str) -> bool:
    """May a branch of a stand-in's region decide on what this row writes, given its reads do?
    A clock read, or a move or integer arithmetic on registers and immediates (``_EXIT_ARITH``):
    not a constant-bank operand, which a kept row can read again (a kernel parameter), nor another
    special register or machine state."""
    root = opcode_root(text)
    if root in ("S2R", "CS2R", "S2UR", "CS2UR"):
        return bool(_UNKNOWN_SR.search(text or "") or _SRZ_RE.search(text or ""))
    return root in _EXIT_ARITH and not _CBANK.search(text or "")


def _exit_reads_unknowns(prog: Program, region: range, left: FrozenSet[str]) -> bool:
    """Does a branch of ``region`` decide on anything but values the region makes itself, on every
    path to the branch, from the clock and constants alone? Its exit would then constrain a value
    the run standing in for it need not meet: a loaded or handed-on value (a loop that runs until a
    load equals a register), a register that comes in (lanes that never leave take their values
    with them), or one a kept row can read again (a lane id). A marker loop's branch reads only the
    clock."""
    roots = _roots(prog)
    todo = [(r, x) for r in region if roots[r] in _CONTROL_ROOTS
            for x in model._reads_at(prog, r) - _CONST_REGS]
    seen: set = set()
    while todo:
        r, x = todo.pop()
        if (r, x) in seen:
            continue
        seen.add((r, x))
        if x in left:
            return True
        defs = _defs_reaching(prog, region, r, x)
        if not defs:
            return True
        for d in defs:
            if not _exit_source(prog.texts[d]):
                return True
            todo.extend((d, y) for y in model._reads_at(prog, d) - _CONST_REGS)
    return False


def _marker_unproven(pristine: Program, region: range, pb: int, plive, *, overlap: bool = True,
                     unread: Optional[Callable[[int, str], bool]] = None) -> Optional[str]:
    """Why ``region`` is not a marker region that hides what it hands on (``_opaque_excused``), or
    None when it is. ``plive``: what may be live at the original's row ``pb``; ``overlap`` asks that no
    load share a byte with another marker. The accept rule permits partial overlaps, but both
    rules reject a load that may start at the same address as another load or store.
    ``unread(d, x)``: no row the patch kept reads row ``d``'s write of ``x`` (the accept rule's), so a
    zero move of the region's that only a later region's markers read hands on no value."""
    why = _region_memory_why(pristine, region, overlap)
    if why:
        return why
    w_reg = frozenset().union(*(_writes_at(pristine, r) for r in region))
    left = plive & w_reg                                   # what the region hands on
    for x in sorted(left):
        defs = _region_defs(pristine, region, pb, x)
        if not defs:
            return f"{x} may reach the row after it with no sure write in it"
        bad = sorted(d for d in defs if not _opaque_def(pristine, d) and not (
            unread is not None and _ZERO_MOVE.match(pristine.texts[d] or "") and unread(d, x)))
        if bad:
            return f"{x} may last be written by {_listing_row(pristine, bad[0])}, whose result the compiler can know"
    if _exit_reads_unknowns(pristine, region, left):
        return "a branch in it decides on a value it does not make itself"
    return None


def _opaque_region(prog: Program, pristine: Program, s: int, e: int) -> Optional[range]:
    """The original rows the inserted run ``s..e`` stands in for, or None when it does not
    qualify (``_opaque_excused``)."""
    shape = _stand_in_shape(prog, pristine, s, e)
    if shape is None:
        return None
    pa, pb, region = shape
    b = e + 1
    succ, pred, roots = _succ_of(prog), _preds(prog), _roots(prog)
    for r in range(s, e + 1):
        if pred[r] != [r - 1] or succ[r] != [r + 1]:
            return None
        root = roots[r]
        if root in _CONTROL_ROOTS or root.startswith(_STAND_IN_REFUSED) \
                or _external_call(prog, r):
            return None
    if _region_memory_why(pristine, region, True):
        return None
    w_run = frozenset().union(*(_writes_at(prog, r) for r in range(s, e + 1)))
    live, plive = _live_in_at(prog, b), _live_in_at(pristine, pb)
    if live is None or plive is None:
        return None
    w_reg = frozenset().union(*(_writes_at(pristine, r) for r in region))
    if not ((w_run & live) | (w_run & _kept_uniform(prog))) <= (plive & w_reg):
        return None
    return region if _marker_unproven(pristine, region, pb, plive) is None else None


def _opaque_excused(prog: Program, pristine: Program) -> Tuple[FrozenSet[int], FrozenSet[int]]:
    """``(inserted rows, original rows)``: the inserted runs that stand in for an inline SASS
    block's marker region, and the region rows they replace. The compiler could not know the
    values such a region hands on, so the edited program is the original with those unknown values
    replaced, and any relation the compiler drew between two guards, which holds whatever they
    are, still holds; the guard rule counts neither the run's writes nor the region's
    (core/README.md, "Stand-ins").

    A run qualifies when it is straight (lanes enter it only by falling from the kept row a above
    it and leave it only into the kept row b below), every original row between a and b is gone
    and the original enters those rows only from a and leaves them only into b, no row of the run
    moves control, writes memory or synchronizes, and every register the run writes that a kept
    row may read past it (a uniform one that any kept row reads) is one the region left live. The
    region must be a marker region: its only memory rows are marker accesses, constant loads and
    unguarded CTA barriers (``_MARKER_FENCE``), no condition of its branches derives from a load or
    from a value it hands on, and on every path through it each register it left live was last
    written by a row whose result the compiler cannot know (``_opaque_def``). A register the run
    leaves unwritten then holds a value the original also allowed there."""
    def compute():
        none = (frozenset(), frozenset())
        if _once(prog, "_reaches_top", lambda: _reaches_top(prog)) or \
                _once(pristine, "_reaches_top", lambda: _reaches_top(pristine)):
            return none
        rows_e: set = set()
        rows_p: set = set()
        n, k = len(prog.texts), 0
        while k < n:
            if prog.pcs[k] is not None:
                k += 1
                continue
            s = k
            while k < n and prog.pcs[k] is None:
                k += 1
            region = _opaque_region(prog, pristine, s, k - 1)
            if region is not None:
                rows_e.update(range(s, k))
                rows_p.update(region)
        return frozenset(rows_e), frozenset(rows_p)
    return _per_pair(prog, pristine, "opaque_excused", compute)


def _guards_kept(prog: Program, pristine: Program, rows) -> Optional[str]:
    """Why a guard on the pair's paths is no longer the compiler's own, or None: every write of a guard
    that may reach those rows must be a row of the original (asked of an edit of marker regions alone)."""
    for k in sorted(rows):
        g = _guard_pred(prog.texts[k])
        if g is None:
            continue
        for v in sorted(_pred_writers(prog, k, g)):
            # (an edit of marker regions alone kept each of the compiler's rows as it wrote it, but for a
            # cleared .reuse, which changes no value: only a row the patch inserted can be a new writer)
            if prog.pcs[v] is None or pristine.row_of(prog.pcs[v]) is None:
                return (f"the guard {g} of `{(prog.texts[k] or '').strip().rstrip(';')}` may be written by "
                        f"`{(prog.texts[v] or '').strip().rstrip(';')}`, which the patch wrote, so the pair "
                        "may run where the compiler's listing never let it")
    return None


def _kept_reader(prog: Program, pristine: Program, start: int, reg: str, live) -> bool:
    """Does a row the patch kept read ``reg`` on a walk from the original's row ``start`` (that row
    included), past the rows the patch removed, stopping where ``reg`` is overwritten or no longer live
    (``live``, the original's ``sched_live_in``)? A kept row whose reads cannot be named counts as a
    reader, and so does a transfer the control-flow graph cannot follow. A callee the walk entered
    returns only to its own CALL (``_ctx_next``), as the pair walks do."""
    seen: set = set()
    todo = [(start, ())]
    while todo:
        x, st = todo.pop()
        if (x, st) in seen or reg not in live[x]:
            continue
        seen.add((x, st))
        if prog.row_of(pristine.pcs[x]) is not None:
            try:
                if reg in model._reads_at(pristine, x):
                    return True
            except Unread:
                return True
        if reg not in _kills_at(pristine, x):
            nxt = cfg._ctx_next(pristine, x, st)
            if nxt is None:
                return True
            todo.extend(nxt)
    return False


def _read_by_kept(prog: Program, pristine: Program, r: int, live) -> List[str]:
    """The registers removed row ``r``, which falls only to the next row, writes that a row the patch
    kept may still read (``_kept_reader`` from the next row)."""
    return [reg for reg in sorted(_writes_at(pristine, r)) if _kept_reader(prog, pristine, r + 1, reg, live)]


def _stand_in_run(prog: Program, pristine: Program, s: int, e: int
                  ) -> Tuple[Optional[range], Optional[str]]:
    """(the marker region the inserted run ``s..e`` replaces, None), or (None, why the run is not an
    inline SASS block's replacement of one). This is the shape of a stand-in (``_opaque_region``)
    without its limits on what the run does inside: an accepted pair's rows are not in the run, so
    the run may branch inside itself and touch memory. It must still be entered only from the kept
    row above it and left only into the kept row below it."""
    shape = _stand_in_shape(prog, pristine, s, e)
    at = f"the inserted rows at {s + 1}..{e + 1} of the patched program"
    if shape is None:
        return None, f"{at} do not replace one whole region of the original"
    pa, pb, region = shape
    succ, pred = _succ_of(prog), _preds(prog)
    if succ[s - 1] != [s] or any(q != s - 1 and not s <= q <= e for q in pred[s]):
        return None, f"{at} can be entered other than from the row above them"
    for r in range(s, e + 1):
        if succ[r] is None or any(not s <= y <= e + 1 for y in succ[r]) or _external_call(prog, r):
            return None, (f"`{(prog.texts[r] or '').strip().rstrip(';')}` leaves the inserted rows "
                          "other than into the row below them")
        if r > s and any(not s <= q <= e for q in pred[r]):
            return None, f"a row outside the inserted rows branches into row {r + 1} of the patched program"
    live = liveness._sched_live(pristine)
    if live is None:
        return None, "the original's liveness could not be read"
    w_run = frozenset().union(*(_writes_at(prog, r) for r in range(s, e + 1)))

    def read_past(d: int, x: str) -> bool:
        # the walk follows one thread's paths, but a uniform register the run writes is the whole warp's,
        # so a diverged group it cannot follow reads it wherever a kept row does (_live_writes)
        return _uniform(x) and x in w_run and x in _kept_uniform(prog) or _kept_reader(prog, pristine, d, x, live)
    why = _marker_unproven(pristine, region, pb, live[pb], overlap=False, unread=lambda d, x: not read_past(d + 1, x))
    if why:
        return None, (f"the rows the patch replaced at {pa + 2}..{pb} of the pre-patch listing are not a marker "
                      f"region that hides its values from the compiler: {why}")
    # what the run hands on must be what the region handed on: a register it writes that a kept row
    # still reads past the region, and the region never wrote, held a value the compiler knew. (One
    # only a later region's markers read, the lane guard they share, holds none a kept row needs)
    w_reg = frozenset().union(*(_writes_at(pristine, r) for r in region))
    extra = [x for x in sorted((w_run & live[pb]) - w_reg) if read_past(pb, x)]
    if extra:
        return None, (f"{at} write {extra[0]}, which the original still holds past the rows they replace and a row "
                      "the patch kept may read, but those rows never wrote it, so a value the compiler knew changes")
    return region, None


def _splits_lanes(prog: Program, r: int, run: range) -> bool:
    """May row ``r`` send the lanes that reach it different ways? A row with one successor cannot, nor
    can one whose choice is the warp's: no guard (``@PT``), a uniform predicate's, or one only unguarded
    votes in this run wrote, which holds one value in every lane that voted together (a real block's wait loop
    branches on ``VOTE.ALL P0, P0``), with a target that is no per-lane register (a BRX or JMX reads
    one). A row whose targets cannot be followed may."""
    ss = _succ_of(prog)[r]
    if ss is not None and len(ss) < 2:
        return False
    if ss is None or _roots(prog)[r] in ("BRX", "JMX"):
        return True
    # A lane predicate can also be an operand, even under a uniform guard.
    if has_lane_predicate_operand(prog.texts[r]):
        return True
    g = _guard_pred(prog.texts[r])
    if g is None or _uniform(g):
        return False
    # Votes before the inserted run may have seen different groups of lanes that
    # have since rejoined. Every path needs a vote in this run.
    ws = _defs_reaching(prog, run, r, g)
    roots = _roots(prog)
    return not ws or any(roots[v] != "VOTE" or guard_may_skip(prog.texts[v]) for v in ws)


def _split_lanes_meet_vote(prog: Program, s: int, e: int) -> Optional[str]:
    """Why lanes the inserted run ``s..e`` may split reach a kept row that reads which lanes run
    together before a kept row regroups them, or None. On sm_70 and later only a BSYNC or WARPSYNC
    regroups lanes, and the run holds neither, so lanes a per-lane branch in it split may stay apart
    until one; a kept ``VOTE.ANY`` before it then reads fewer lanes than the original's did, and two
    rows its results kept apart can run together. A BSYNC regroups only the lanes that armed its
    barrier, so it counts only while the split lanes cannot reach a BSSY of that barrier first. (A real
    block's wait loop splits lanes this way, so the edit stays marker-only while no such row is reached)"""
    run = range(s, e + 1)
    split = next((r for r in run if _splits_lanes(prog, r, run)), None)
    if split is None:
        return None
    succ = _succ_of(prog)
    roots = _roots(prog)
    rearmed: set = set()
    while True:
        seen, todo, armed, stopped, reach = set(), [e + 1], set(), set(), None
        while todo and reach is None:
            y = todo.pop()
            if y in seen:
                continue
            seen.add(y)
            text = prog.texts[y] or ""
            key = _regroup_key(text) if prog.pcs[y] is not None else None
            if key is not None and key not in rearmed and not may_skip(text):
                stopped.add(key)
                continue
            if roots[y] == "BSSY":
                armed.add(_conv_barrier(text))
            if prog.pcs[y] is not None and (roots[y] in _MASK_ROOTS or "ACTIVEMASK" in text):
                reach = f"the kept `{text.strip().rstrip(';')}`"
            elif succ[y] is None:
                reach = f"`{text.strip().rstrip(';')}`, whose targets cannot be followed"
            else:
                todo.extend(succ[y])
        if reach is not None:
            return (f"the patch inserted `{(prog.texts[split] or '').strip().rstrip(';')}`, which may send "
                    f"lanes different ways, and they may reach {reach} before a row regroups them, so a vote "
                    "there may read other lanes than the original's")
        # a BSYNC whose barrier the split lanes may arm again regroups only some of them (a BSSY that
        # names no barrier may arm any)
        again = stopped - {"warp"} if None in armed else stopped & armed
        if not again:
            return None
        rearmed |= again


def _run_reconverges(prog: Program, s: int, e: int) -> Optional[Tuple[int, int]]:
    """(BSSY row, BSYNC row) when the inserted run ``s..e`` regroups its own lanes at its end, else None:
    its last row is an unguarded ``BSYNC Bk``, an unguarded ``BSSY Bk`` before it is the run's only other
    row naming Bk and has no control row above it in the run, its target is the row after the run, every
    transfer between them is a direct branch that lands after the BSSY and no further than the BSYNC
    (one to the row after the run would skip the BSYNC), no row that a branch of the run that
    may split the warp reaches sleeps or yields (``_GIVES_UP_TURN``; ``@!PT`` never runs), and no row outside the run names Bk but another inserted run's BSSY or BSYNC (each
    lane holds its own Bk, as ``BMOV.32 R, Bk`` reads it, and ptxas reuses a barrier in sibling regions). Every lane that enters the run then arms Bk, every way out of the run goes through its last row,
    and the BSYNC holds the lanes until all of them that arm Bk arrive, so the lanes leave the run
    together, as they left the straight-line region it replaced (inline SASS bind's own rows around a
    block that may split the warp)."""
    roots = _roots(prog)

    def names(r: int, bar: str) -> bool:
        return roots[r] in _RECONVERGES and _conv_barrier(prog.texts[r] or "") == bar

    last = prog.texts[e] or ""
    bar = _conv_barrier(last)
    if roots[e] != "BSYNC" or bar is None or _MAYBE_SKIPPED.match(last):
        return None
    arms = [r for r in range(s, e) if names(r, bar)]
    if len(arms) != 1 or roots[arms[0]] != "BSSY" or \
            _MAYBE_SKIPPED.match(prog.texts[arms[0]] or ""):
        return None
    b = arms[0]
    if any(roots[r] in _CONTROL_ROOTS for r in range(s, b)):
        return None
    if _target_row(prog, b) != e + 1:
        return None
    for r in range(b + 1, e):
        root = roots[r]
        if never_runs(prog.texts[r]):
            continue                    # @!PT never runs, so it sends no lane anywhere
        if root in _RUN_TRANSFERS and (root not in ("BRA", "JMP") or not b < (_target_row(prog, r) or -1) <= e):
            return None
    # a row that sleeps or yields after a branch of the run that may split the warp (_splits_lanes; a .ANY branch
    # goes together, and a row that never runs sends no lane anywhere), while the lanes may be apart (a back edge
    # counts), as bind's _reconverge refuses it. One the lanes reach together is admitted, untested on silicon
    # (seeding from every branch refused runs bind emits)
    succ = _succ_of(prog)
    after: set = set()
    run = range(s, e + 1)
    todo = [y for q in range(b + 1, e) if _splits_lanes(prog, q, run) and not never_runs(prog.texts[q])
            and not any_branch(prog.texts[q]) for y in (succ[q] or ())]
    while todo:
        y = todo.pop()
        if y in after or not b < y <= e:
            continue
        after.add(y)
        todo.extend([y + 1] if never_runs(prog.texts[y]) else (succ[y] or ()))
    if any(roots[r] in _GIVES_UP_TURN and not never_runs(prog.texts[r]) for r in after):
        return None
    # another row naming Bk: only another inserted run's BSSY or BSYNC, which must close in its own run too or
    # the edit is no marker edit; a kept row's Bk may be live across this run, and re-arming it would end it
    if any(names(r, bar) and (prog.pcs[r] is not None or roots[r] not in ("BSSY", "BSYNC"))
           for r in range(len(prog.texts)) if not s <= r <= e):
        return None
    return b, e


def _marker_only_why(prog: Program, pristine: Program) -> Optional[str]:
    """None when the patch only replaced marker regions and removed dead rows, else why not."""
    if _once(prog, "_reaches_top", lambda: _reaches_top(prog)) or \
            _once(pristine, "_reaches_top", lambda: _reaches_top(pristine)):
        return "the launch reaches a row that may go anywhere"
    roots_e, roots_p = _roots(prog), _roots(pristine)
    covered: set = set()
    n, k, last = len(prog.texts), 0, -1
    while k < n:
        if prog.pcs[k] is not None:
            # the kept rows in the original's order: two rows swapped change what a third reads
            p = pristine.row_of(prog.pcs[k])
            if p is None or p <= last:
                return (f"the patch moved {_listing_row(pristine, p)}" if p is not None else
                        f"row {k + 1} of the patched program names no row of the original")
            last = p
            k += 1
            continue
        s = k
        while k < n and prog.pcs[k] is None:
            k += 1
        # an inserted exit, even a guarded one, ends lanes and a reconvergence row regroups them, so a kept
        # vote below reads other lanes than the original's did; but for the run's own pair that regroups
        # the lanes that entered it at its end (_run_reconverges)
        own_pair = _run_reconverges(prog, s, k - 1)
        for r in range(s, k):
            if own_pair is not None and r in own_pair:
                continue
            if roots_e[r] in _ENDS_LANES | _RECONVERGES:
                return (f"the patch inserted `{(prog.texts[r] or '').strip().rstrip(';')}`, which ends or "
                        "regroups lanes, so a kept vote below it may read other lanes than the original's")
        region, why = _stand_in_run(prog, pristine, s, k - 1)
        if why:
            return why
        # lanes the run splits all wait at its own BSYNC, so none reaches a kept row before they regroup
        why = None if own_pair is not None else _split_lanes_meet_vote(prog, s, k - 1)
        if why:
            return why
        covered.update(region)
    live = None
    for r in range(len(pristine.texts)):
        e = prog.row_of(pristine.pcs[r])
        if e is not None:
            # (a reuse hint cleared because the row it named was replaced changes no value)
            if not _same_row(prog, e, pristine, r) and \
                    _REUSE.sub("", prog.texts[e] or "") != _REUSE.sub("", pristine.texts[r] or ""):
                return f"the patch changed {_listing_row(pristine, r)}"
            continue
        if r in covered:
            continue
        # a row the sweep removed: no control row, dead, and no memory the compiler could relate to a
        # kept row. A removed branch or exit lets lanes run rows the original never ran them through,
        # though it writes no register
        if roots_p[r] in _CONTROL_ROOTS or _succ_of(pristine)[r] != [r + 1]:
            return (f"the patch removed {_listing_row(pristine, r)}, a control row, so lanes it sent "
                    "elsewhere or held may run on")
        if roots_p[r].startswith(_MEMORY_ROOTS) and not _marker_access(pristine, r):
            return f"the patch removed {_listing_row(pristine, r)}, which touches memory"
        if live is None:
            live = liveness._sched_live(pristine)
            if live is None:
                return "the original's liveness could not be read"
        hit = _read_by_kept(prog, pristine, r, live)
        if hit:
            return f"the patch removed {_listing_row(pristine, r)}, whose write of {hit[0]} is still read"
    return None


def _marker_only(prog: Program, pristine: Program) -> Optional[str]:
    """``_marker_only_why``, found once per (edited, original) pair; a row it cannot read is a reason."""
    def compute():
        try:
            return _marker_only_why(prog, pristine)
        except Unread as e:
            return f"the registers of `{(e.text or '').strip().rstrip(';')}` cannot be read"
    return _per_pair(prog, pristine, "marker_only", compute)
