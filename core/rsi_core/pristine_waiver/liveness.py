"""Fast interned Python int-bitset backward liveness and dead-write proofs.

Pure, standard library only.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, List, Optional, Tuple

from . import model
from .cfg import _preds, _reaches_top, _rewritten_writes, _succ_of
from .exit_paths import _exit_only
from .model import (
    Program,
    Unread,
    _kills_at,
    _once,
    _per_pair,
    _private_store,
    _roots,
    _rows_rw,
    _writes_at,
)
from .tokens import (
    _BANK_WRITERS,
    _CONTROL_ROOTS,
    _IMPURE_PREFIXES,
    _TRANSFER_ROOTS,
    _uniform,
)

#: the most distinct register names ``_liveness`` tracks. Real SASS names a few hundred (R0-R255,
#: UR0-UR63, P0-P6, UP0-UP6; the 526 of ``_ALL_REGS`` with an external call), but a row's bit set
#: is as wide as the newest name it holds, so a reading that named one new register a row would
#: need rows x names bits. Past this many the program is refused as unread.
_LIVENESS_NAMES = 2048


def _kept_uniform(prog: Program) -> frozenset:
    rows_rw = _rows_rw(prog)
    return _once(prog, "_kept_u", lambda: frozenset(
        x for r, pc in enumerate(prog.pcs) if pc is not None
        for x in rows_rw[r][0] if _uniform(x)))


def _liveness(prog: Program, escape: bool,
              forced: FrozenSet[int] = frozenset()) -> List[Optional[frozenset]]:
    """Each row's live-out set (None: anything) for ``_live_out``, or with ``escape`` for
    ``_derived_out``, where no kept row and no inserted transfer reads, and an inserted
    register-only row in ``forced`` reads whether or not its result is live. For ``_live_out``
    a result in a uniform register any kept row reads counts as live wherever it is written: a
    diverged sibling group may read it on a path this thread's liveness never walks. (With
    ``escape`` the caller's ``forced`` rows say that more exactly: such a write is dead only
    at launch, ``_dead_where``.)

    The sets are ``int`` bit sets over the register names this call meets (bit i: the i-th name
    met), so the fixpoint's unions and differences allocate no set a row; each distinct answer is
    decoded back to a ``frozenset`` once."""
    roots = _roots(prog)
    n = len(roots)
    if n == 0:
        return []
    succ = _succ_of(prog)
    preds = _preds(prog)
    ku = frozenset() if escape else _kept_uniform(prog)

    reg_id: Dict[str, int] = {}
    id_reg: List[str] = []

    def mask_of(regs) -> int:
        m = 0
        for r in regs:
            idx = reg_id.get(r)
            if idx is None:
                idx = len(id_reg)
                reg_id[r] = idx
                id_reg.append(r)
            m |= 1 << idx
        return m

    ku_mask = mask_of(ku) if ku else 0
    reads_m: List[int] = [0] * n
    kills_m: List[int] = [0] * n
    wr_m: List[int] = [0] * n
    pure = bytearray(n)
    for k in range(n):
        w = _writes_at(prog, k)
        root = roots[k]
        private = _private_store(prog, k)
        if (not private and prog.pcs[k] is None and bool(w)
                and root not in _CONTROL_ROOTS
                and not root.startswith(_IMPURE_PREFIXES)
                and root not in _BANK_WRITERS):
            pure[k] = 1
        wr_m[k] = mask_of(w)
        # Private stored values reach no kept row.
        quiet = private or (escape and (prog.pcs[k] is not None or root in _TRANSFER_ROOTS))
        reads_m[k] = 0 if quiet else mask_of(model._reads_at(prog, k))
        # a kill is only what the row surely writes (``_kills``)
        kills_m[k] = mask_of(_kills_at(prog, k))
        if len(id_reg) > _LIVENESS_NAMES:
            raise Unread(prog.texts[k], f"the program names more than {_LIVENESS_NAMES} registers, "
                                        "more than the waiver's liveness tracks")

    live_in: List[Optional[int]] = [0] * n
    live_out: List[Optional[int]] = [0] * n
    # A backward problem: the last row first (pop takes from the end), so straight code settles
    # in one pass instead of carrying each late read back one row a visit.
    todo = list(range(n))
    queued = bytearray([1]) * n
    while todo:
        k = todo.pop()
        queued[k] = 0
        ss = succ[k]
        if ss is None:
            out: Optional[int] = None
        else:
            out = 0
            for x in ss:
                lx = live_in[x]
                if lx is None:
                    out = None
                    break
                out |= lx
        if out is None:
            new_in: Optional[int] = None
        elif pure[k] and not (wr_m[k] & (out | ku_mask)) and k not in forced:
            new_in = out & ~kills_m[k]     # its result reaches nothing
        else:
            new_in = reads_m[k] | (out & ~kills_m[k])
        live_out[k] = out
        if new_in != live_in[k]:
            live_in[k] = new_in
            for p in preds[k]:
                if not queued[p]:
                    queued[p] = 1
                    todo.append(p)

    decoded: Dict[int, FrozenSet[str]] = {0: frozenset()}
    out_sets: List[Optional[FrozenSet[str]]] = []
    for m in live_out:
        if m is None:
            out_sets.append(None)
        else:
            s = decoded.get(m)
            if s is None:
                regs: List[str] = []
                rem = m
                while rem:
                    lsb = rem & -rem
                    regs.append(id_reg[lsb.bit_length() - 1])
                    rem ^= lsb
                s = decoded[m] = frozenset(regs)
            out_sets.append(s)
    return out_sets


def _live_out(prog: Program) -> List[Optional[frozenset]]:
    """Backward liveness of values reaching kept rows over the edited CFG. Inserted register-only
    rows pass sources on only when their result is live; private stores pass none; unknown
    successors make every reaching row live."""
    got = getattr(prog, "_live_cache", None)
    if got is None:
        got = _liveness(prog, escape=False)
        object.__setattr__(prog, "_live_cache", got)
    return got


def _live_in_at(prog: Program, k: int) -> Optional[frozenset]:
    """What may be live at row ``k``'s entry by the waiver's own liveness; None: anything."""
    out = _live_out(prog)[k]
    if out is None:
        return None
    return model._reads_at(prog, k) | (out - _kills_at(prog, k))


class _RowSets:
    """A liveness answer read a row at a time: ``rows[k]`` as a frozenset, made when asked."""

    __slots__ = ("rows",)

    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, k):
        if isinstance(k, slice):
            return tuple(frozenset(x) for x in self.rows[k])
        return frozenset(self.rows[k])


def _sched_live(prog: Program):
    """``Program.sched_live_in``'s answer, one set a row (``answer[k]``), or None. A list or a
    tuple is copied whole here, since its owner may change it afterwards. Any other sequence is
    read a row at a time when the waiver asks the row: regflow's LiveNames, which cannot change
    once made and which builds a row's set only then (a set for every row of a large kernel is
    hundreds of MiB, and the waiver reads a few)."""
    if prog.sched_live_in is None:
        return None
    got = prog.sched_live_in()
    if got is None or len(got) != len(prog.texts):
        return None
    if isinstance(got, (list, tuple)):
        return tuple(frozenset(x) for x in got)
    return _RowSets(got)


def _live_writes(prog: Program, k: int) -> frozenset:
    """What row ``k`` writes that the edit's liveness says a kept row may read. Thread liveness
    misses diverged sibling reads of warp-wide registers, so a uniform register any kept row
    reads stays live wherever it is written."""
    w = _rows_rw(prog)[k][1]
    live = _live_out(prog)[k]
    if live is None:
        return w
    return (w & live) | (w & _kept_uniform(prog))


def _find_point(prog: Program, pristine: Program, k: int):
    succ, pred = _succ_of(prog), _preds(prog)
    if _once(prog, "_reaches_top", lambda: _reaches_top(prog)):
        return None             # (a row that may go anywhere enters every run)
    r = k
    while prog.pcs[r] is None and r > 0:
        if not pred[r]:
            return "unreachable"
        if pred[r] != [r - 1]:
            return None
        r -= 1
    a = r if prog.pcs[r] is not None else None      # (None: the launch's run)
    if a is None and pred[0]:
        return None
    X = _once(prog, "_exit_only", lambda: _exit_only(prog))
    r = k
    while prog.pcs[r] is None:
        # (successors unknown: a row past the end, which the launch does not reach)
        if succ[r] is None or r + 1 not in succ[r] or any(
                y != r + 1 and y not in X for y in succ[r]):
            return None
        r += 1
    pb = pristine.row_of(prog.pcs[r])
    if a is None:
        return (pb, True) if pb == 0 else None
    pa = pristine.row_of(prog.pcs[a])
    if pa is None or pb != pa + 1 or pb not in (_succ_of(pristine)[pa] or ()):
        return None
    return pb, False


def _point(prog: Program, pristine: Program, k: int):
    """Where inserted row ``k``'s straight run sits in the original (``_dead_at_point``): the
    original row b its lanes go on to and whether the run is the launch's, ``"unreachable"`` when
    nothing enters it, or None."""
    memo = _per_pair(prog, pristine, "points", dict)
    if k in memo:
        return memo[k]
    memo[k] = got = _find_point(prog, pristine, k)
    return got


def _dead_where(prog: Program, pristine: Program, k: int, w: frozenset,
                trust: bool) -> frozenset:
    """What of ``w`` no kept row reads as that register after row ``k``'s run: dead at its
    original row b by the waiver's own liveness of the original, or with ``trust`` by either it
    or the scheduler's (``_dead_at_point``)."""
    at = _point(prog, pristine, k)
    if at == "unreachable":
        return w
    if at is None:
        return frozenset()
    pb, launch = at
    gone = _per_pair(prog, pristine, "rewritten", lambda: _rewritten_writes(prog, pristine))
    kept_u = _kept_uniform(prog)
    cand = frozenset(x for x in w if x not in gone
                     and (launch or not _uniform(x) or x not in kept_u))
    live = _live_in_at(pristine, pb)        # (None: anything)
    if trust:
        sched = _once(pristine, "_sched_live", lambda: _sched_live(pristine))
        if sched is not None:
            # dead by either reading
            live = sched[pb] if live is None else live & sched[pb]
    return frozenset() if live is None else cand - live


def _derived_out(prog: Program, pristine: Program, trust: bool
                 ) -> List[Optional[frozenset]]:
    """``_live_out`` read only by what may carry an inserted value past the inserted rows other
    than as the register itself: an inserted row whose effect is no register (a store no claim
    makes private, an atomic, a lane exchange, a barrier), and an inserted row whose own write a
    kept row may read where it sits (not ``_dead_where``). A register live here may reach a
    kept row through another register, memory or other lanes."""
    forced = set()
    for r, pc in enumerate(prog.pcs):
        w = _live_writes(prog, r) if pc is None else frozenset()
        if w - _dead_where(prog, pristine, r, w, trust):
            forced.add(r)
    return _liveness(prog, escape=True, forced=frozenset(forced))


def _dead_at_point(prog: Program, pristine: Program, k: int,
                   w: frozenset) -> Tuple[frozenset, frozenset]:
    """(what of inserted row ``k``'s writes ``w`` no kept row reads, by the waiver's own liveness of
    the original, and what more by the scheduler's, ``Program.sched_live_in``).

    Lanes enter a straight run of inserted rows only by falling from the kept row a above it, or
    at launch, and leave it only into the kept row b below it or onto an exit path (``_exit_only``):
    the run sits on the original's edge from a to b. A register dead at b in the original is
    written by a kept row before any kept row reads it, on every path from b, and the edit keeps
    those paths and rows (``_kept_edges_preserved``, ``_transfers_kept`` and the lane-exchange
    clause refuse otherwise; a register a deleted or rewritten row writes is never dead here). So
    the run's value of a thread register reaches no kept row as that register (``_dead_where``).
    It must reach none another way either (``_derived_out``): not through an inserted row that
    copies it into a register a kept row then reads, nor through memory or other lanes. A uniform
    register is shared by the warp's diverged groups, which may be elsewhere: it is dead only when
    no kept row reads it, or the run is the launch's, before the warp can split. A run nothing
    enters (after a trap that never returns) runs on no path."""
    none = frozenset()
    own = _dead_where(prog, pristine, k, w, False)
    d = _per_pair(prog, pristine, "derived_own", lambda: _derived_out(prog, pristine, False))[k]
    own = none if d is None else own - d
    if not w - own or _once(pristine, "_sched_live", lambda: _sched_live(pristine)) is None:
        return own, none
    both = _dead_where(prog, pristine, k, w, True)
    d = _per_pair(prog, pristine, "derived_sched", lambda: _derived_out(prog, pristine, True))[k]
    return own, (none if d is None else both - d) - own


def _inserted_writes(prog: Program, pristine: Program, ins: List[int]) -> List[tuple]:
    """(row, what it writes that a kept row may read, what more only the scheduler's liveness
    proves no kept row reads) of the inserted rows that write any."""
    if not ins:
        return []               # (an identity edit, the census: no liveness to read)
    out = []
    for k in ins:
        w = _live_writes(prog, k)
        if w:
            # (the edit's liveness also counts what its own rows read)
            own, trusted = _dead_at_point(prog, pristine, k, w)
            w = w - own - trusted
            if w or trusted:
                out.append((k, w, trusted))
    return out
