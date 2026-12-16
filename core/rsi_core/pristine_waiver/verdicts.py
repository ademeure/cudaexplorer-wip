"""The waiver's verdicts: judge, recheck and differential, the windows each recheck branch reads
(the straight line, a queue's cover, an S5 run), pair_window and guard_slice.

Pure, standard library only.
"""
from __future__ import annotations

import sys
from typing import Callable, Iterable, List, Optional, Tuple

from . import model
from .cfg import _reentered, _same_row
from .guards import _branches_unperturbed, _guards_unperturbed, _reaching
from .model import (
    Program,
    Unread,
    Verdict,
    _landings,
    _mentions,
    _no,
    _no_row,
    _roots,
    _row_writes,
    _target_row,
    _Window,
    _writes_at,
    _writes_predicate,
)
from .tokens import (
    _BARRIER_NONE,
    _CONTROL_ROOTS,
    _MAYBE_SKIPPED,
    _NEVER_PT_PREFIX,
    _QUEUE_COVERS,
    _READING_TRANSFERS,
    _RUN_QUEUES,
    _STRAIGHT_CONTROL,
    ELIGIBLE,
    FLOOR,
    FLOW_BREAKS,
    INSERTED_ROOTS,
    SYNCS_RUN,
    _barrier,
    _in_queue,
    _queue_of,
    _syncs_init,
    guard_text,
    opcode_root,
)

#: What a placement around a waived pair must meet besides keeping out of its ``pair_window`` and
#: writing no member of its ``guard_slice``: whole-program conditions no row or register set
#: expresses. Only the recheck of the placed program checks them all.
PLACEMENT = (
    # every pair
    "no inserted indirect transfer (BRX, BRXU, JMX, JMXU, a RET or a CALL "
    "through a register) unless Program.resolved proves its landings, and no "
    "inserted branch whose target names no row",
    "no inserted transfer that lands inside the window (a queue cover's or an "
    "S5 run's, of mbarrier inits, TMA loads or tensor-core MMAs: any landing "
    "there refuses), and for the line no path by which "
    "control leaving the window reaches a landing inside it again, directly or "
    "through other inserted rows (a trampoline back to an original branch into "
    "the window: _reentered)",
    "the window's kernel rows as written, in order; a conditional branch of the "
    "window that leaves it keeps an original row as its target (never one "
    "retargeted onto an inserted row)",
    # a queue cover (MIO_COVER, BULK_PF_COVER)
    "the pair's consumer keeps its text and stays outside the cover's window",
    # a pair whose guard_slice is not empty (the guard rule applies)
    "no inserted predicate-bank move (R2P, UR2UP) anywhere",
    "no inserted control row anywhere when a kept lane exchange (a vote, a "
    "shuffle, R2UR, a barrier reduction) writes a member of the slice",
    "no inserted transfer that lands on any row of the original, no branch of "
    "the original that lands elsewhere, and no new path between the "
    "original's rows (a deleted exit or branch, a new fall-through, a landing "
    "the original never had)",
    "every control row of the original kept as written, anywhere in the "
    "program (a branch, a DEPBAR, a BSSY / BSYNC, a WARPSYNC rewritten in "
    "place refuses even when its successors stay: _kept_edges_preserved)",
    "every inserted row readable by the program's register reading "
    "(Program.rw): an unreadable row anywhere refuses",
    "no inserted row writes a member of the slice, dead or live, and no "
    "inserted row reads a register an earlier inserted row writes into the "
    "slice (that read makes the write live); a uniform register a kept row "
    "reads anywhere counts as live wherever it is written",
    "the original's definitions of the slice kept as written, the original's "
    "rows in their order",
)


def _window_control(prog: Program, k: int) -> bool:
    """A control row a waived window may not hold: any but a kept row of ``_STRAIGHT_CONTROL``, and
    of those a BAR only when it is unguarded (an edit could stop a guarded one from running). An
    inserted BSSY re-arms its barrier, which moves where a BSYNC resumes lanes, and an inserted
    BAR is a new meeting of the block's threads."""
    root = _roots(prog)[k]
    if root not in _CONTROL_ROOTS:
        return False
    if root not in _STRAIGHT_CONTROL or prog.pcs[k] is None:
        return True
    return root == "BAR" and _MAYBE_SKIPPED.match(prog.texts[k] or "") is not None


def _bar_gaps(edited: Program, pristine: Program, lo: int, hi: int, hi0: int) -> Optional[Verdict]:
    """Refuse when a kept BAR strictly inside the window ``lo..hi`` (consumer at ``hi``; at ``hi0``
    in the original) issues the consumer sooner than in the original: its own stall, or the
    spacing from it to the consumer, is shorter. ptxas may rest the pair on the BAR, and the
    silicon record measured the BAR's own stall (D187), so the window's total spacing alone does
    not keep the premise."""
    roots = _roots(edited)
    for b in range(lo + 1, hi):
        if roots[b] != "BAR" or edited.pcs[b] is None:
            continue
        b0 = pristine.row_of(edited.pcs[b])
        if b0 is None:
            return _no("a BAR of the window has no row in the original")
        own_e, own_p = edited.stall[b], pristine.stall[b0]
        gap_e = sum(edited.stall[r] for r in range(b, hi))
        gap_p = sum(pristine.stall[r] for r in range(b0, hi0))
        if own_e < own_p or gap_e < gap_p:
            return _no(f"the BAR in the window stalls {own_e} cycles and issues the consumer "
                       f"{gap_e} cycles later; the original's are {own_p} and {gap_p}",
                       bar_stall=own_e, pristine_bar_stall=own_p)
    return None


def _syncs_cover(prog: Program, k: int):
    """((c, w), None): the first kernel read-barrier setter after init k (itself an init) and the
    first wait after it, with no rearm between; else (None, why)."""
    n, c = len(prog.texts), None
    for r in range(k + 1, n):
        if prog.pcs[r] is None:
            continue
        if not _syncs_init(prog.texts[r]):
            return None, ("a row other than an mbarrier init sits between it "
                          "and a read barrier of the run")
        if _barrier(prog.rbar[r]) != _BARRIER_NONE:
            c = r
            break
    if c is None:
        return None, "no later init of the run carries a read barrier"
    b = prog.rbar[c]
    for r in range(c + 1, n):
        if (prog.wait[r] >> b) & 1 and prog.pcs[r] is not None:
            return (c, r), None
        if b in (_barrier(prog.wbar[r]), _barrier(prog.rbar[r])):
            return None, "the run's read barrier is re-armed before its wait"
    return None, "the run's read barrier is never waited"


def _queue_cover(prog: Program, k: int, queue):
    """((c, w), None): the first later op of the queue setting a read barrier, unguarded, and the
    first kernel wait on it; else (None, why)."""
    cw, why = _mio_cover(prog, k, queue)
    if cw is not None and guard_text(prog.texts[cw[0]]) is not None:
        return None, f"the covering {queue[2]} is guarded"
    return cw, why


def _indirect_refusal(pristine: Program, edited: Program) -> Verdict:
    """The refusal of a window in a program where control can land anywhere, naming why."""
    what = pristine.indirect_words() or edited.indirect_words()
    return _no(f"the program has {what}, so control can land anywhere and no straight-line "
               "window is known")


def _retained_window(edited: Program, pristine: Program, lo: int, hi: int,
                     original_lo: int, original_hi: int) -> Optional[Verdict]:
    kept = [edited.pcs[r] for r in range(lo, hi + 1) if edited.pcs[r] is not None]
    if kept != [pristine.pcs[r] for r in range(original_lo, original_hi + 1)]:
        return _no("the window's kernel rows are not the original's")
    for r in range(lo, hi + 1):
        pc = edited.pcs[r]
        if pc is not None and not _same_row(edited, r, pristine, pristine.row_of(pc)):
            return _no("a kernel row of the window changed its text")
    return None


def _inserted_window(edited: Program, lo: int, hi: int, inserted, pipe_of,
                     producer_pipe, noun: str, predicate_suffix: str = "") -> Optional[Verdict]:
    roots = _roots(edited)
    for r in inserted:
        text = edited.texts[r]
        root = roots[r]
        if root not in INSERTED_ROOTS:
            return _no_row(r, f"an inserted {root or '?'} row sits in the window")
        if _barrier(edited.wbar[r]) != _BARRIER_NONE or \
                _barrier(edited.rbar[r]) != _BARRIER_NONE:
            return _no_row(r, "an inserted row in the window sets a scoreboard")
        if _writes_predicate(edited, text):
            return _no_row(r, "an inserted row in the window writes a predicate" +
                           predicate_suffix)
        dest = _row_writes(edited, text)
        if any(_mentions(edited, edited.texts[x], dest) for x in range(lo, hi + 1)
               if edited.pcs[x] is not None):
            return _no_row(r, "an inserted row in the window writes a register a "
                           "window row names")
        inserted_pipe = pipe_of(text)
        if producer_pipe is None or inserted_pipe is None or inserted_pipe == producer_pipe:
            return _no_row(r, f"an inserted row in the window may share the {noun}'s "
                           f"pipe ({producer_pipe or 'unknown'})")
    return None


def _window_coverage(edited: Program, pristine: Program, lo: int, hi: int) -> Optional[Verdict]:
    for r in range(lo, hi + 1):
        if edited.pcs[r] is None:
            continue
        p = pristine.row_of(edited.pcs[r])
        if _barrier(edited.wbar[r]) != _barrier(pristine.wbar[p]) or \
                _barrier(edited.rbar[r]) != _barrier(pristine.rbar[p]):
            return _no("a kernel row of the window sets a different scoreboard")
        if (pristine.wait[p] & ~edited.wait[r]) & 0x3F:
            return _no("a kernel row of the window waits on fewer scoreboards")
    return None


def _trusted_words(trust: list) -> str:
    """What a waived verdict adds when the write rule took the scheduler's liveness on trust."""
    if not trust:
        return ""
    n = len(set(trust))
    return ("; %d inserted row%s write%s a register the pair's guards depend on, whose deadness "
            "there rests on the scheduler's liveness (sass_sched regflow) where the waiver's own "
            "reading cannot decide" % (n, "" if n == 1 else "s", "s" if n == 1 else ""))


def _trusted_detail(trust: list) -> dict:
    return {"sched_liveness_rows": tuple(sorted(set(trust)))} if trust else {}


def _run_of(kind: str):
    """``(cover_of, noun)`` of an S5 run kind: ``cover_of(prog, k)`` finds the covering read
    barrier's row and its first kernel wait; ``noun`` names the run's row."""
    if kind == "syncs-run":
        return _syncs_cover, "init"
    queue, noun = _RUN_QUEUES[kind]
    return (lambda prog, k: _queue_cover(prog, k, queue)), noun


def _run_window(key, edited: Program, pristine: Program
                ) -> Tuple[Optional[_Window], Optional[Verdict]]:
    """(window, None): an S5 run's row (``key[3]``: a SYNCS_RUN init, a readb-less TMA load or
    tensor-core MMA) through the first kernel wait on its run's covering read barrier, the same
    row, cover and wait in both programs; else (None, the refusal)."""
    cover_of, noun = _run_of(key[1])
    pc = key[3]
    if key[1] in _RUN_QUEUES:
        for prog in (pristine, edited):
            k = prog.row_of(pc)
            if k is not None and _barrier(prog.rbar[k]) != _BARRIER_NONE:
                return None, _no(f"the {noun} sets a read barrier of its own")
    k0, k = pristine.row_of(pc), edited.row_of(pc)
    if k0 is None or k is None:
        return None, _no(f"the {noun} is gone from a program")
    if not _same_row(edited, k, pristine, k0):
        return None, _no(f"the {noun} changed its text")
    (cw0, why0), (cw, why) = cover_of(pristine, k0), cover_of(edited, k)
    if cw0 is None:
        return None, _no(f"the original's run: {why0}")
    if cw is None:
        return None, _no(f"the edited run: {why}")
    (c0, w0), (c, w) = cw0, cw
    if (edited.pcs[c], edited.pcs[w]) != (pristine.pcs[c0], pristine.pcs[w0]):
        return None, _no("the edit moved the run's read barrier or its wait")
    return _Window(k, w, k0, w0, c, c0), None


def _recheck_run(key, edited: Program, pristine: Program, pipe_of,
                 seen: Optional[dict] = None) -> Verdict:
    """An S5 run (``syncs-run``, ``tma-run``, ``utc-run``): its row, the covering read barrier
    and first wait as written (``_run_window``); the row-to-wait window may only grow.
    ``seen["window"]`` receives it."""
    win, no = _run_window(key, edited, pristine)
    if win is None:
        return no
    if seen is not None:
        seen["window"] = win
    noun = _run_of(key[1])[1]
    k, w, k0, w0 = win.lo, win.hi, win.lo0, win.hi0
    refusal = _retained_window(edited, pristine, k, w, k0, w0)
    if refusal is not None:
        return refusal
    if pristine.has_indirect_branch() or edited.has_indirect_branch():
        return _indirect_refusal(pristine, edited)
    for prog, lo, hi in ((pristine, k0, w0), (edited, k, w)):
        for r in range(lo, hi + 1):
            if _window_control(prog, r):
                return _no("a control row sits in the window")
            # a guarded row inside a queue run's window issues either way, and its writes count
            # in the source check below; at either end, or in an init run, it refuses
            if guard_text(prog.texts[r]) is not None and (noun == "init" or r in (lo, hi)):
                return _no("a guarded row sits in the window")
        land = _landings(prog)
        if land is None:
            return _no("a branch whose target cannot be read, or names no "
                       "row of the program")
        if any(r in land for r in range(lo + 1, hi + 1)):
            return _no("a branch lands inside the window")
        # Sources survive until the wait; its own writes follow the wait.
        srcs = set(model._reads_at(prog, lo))
        for r in range(lo, hi):
            if noun == "init" and prog.pcs[r] is not None and _syncs_init(prog.texts[r]):
                srcs |= model._reads_at(prog, r)
        srcs -= {"URZ", "RZ", "PT", "UPT"}
        for r in range(lo + 1, hi):
            if _writes_at(prog, r) & srcs:
                return _no("a row of the window rewrites a register the run "
                           "reads before the wait")
    ins = [r for r in range(k, w + 1) if edited.pcs[r] is None]
    refusal = _inserted_window(edited, k, w, ins, pipe_of,
                               pipe_of(edited.texts[k]), noun)
    if refusal is not None:
        return refusal
    refusal = _window_coverage(edited, pristine, k, w) or _bar_gaps(edited, pristine, k, w, w0)
    if refusal is not None:
        return refusal
    sp_e = sum(edited.stall[r] for r in range(k, w))
    sp_p = sum(pristine.stall[r] for r in range(k0, w0))
    if sp_e < sp_p:
        return _no(f"the issue spacing from the {noun} to the wait is {sp_e} "
                   f"cycles, the original's is {sp_p}",
                   spacing=sp_e, pristine_spacing=sp_p)
    run = "mbarrier-init run" if noun == "init" else f"{_RUN_QUEUES[key[1]][0][2]} run"
    return Verdict(True, f"ptxas's own {run}, its read barrier "
                         "and wait as the original wrote them",
                   {"key": key, "spacing": sp_e, "pristine_spacing": sp_p,
                    "inserted_rows": len(ins),
                    **({} if noun == "init" else
                       {"cover": (pristine.pcs[win.cover0], pristine.pcs[w0])})})


def _mio_cover(prog: Program, k: int, queue=None):
    """((c, w), None): the first later queue op setting the covering barrier, then the first kernel
    wait. Barriers count setters and release at zero, so later setters only lengthen the wait."""
    _members, attr, noun = (queue or _QUEUE_COVERS[0])[:3]
    n, c = len(prog.texts), None
    for r in range(k + 1, n):
        if prog.pcs[r] is None:
            continue
        if _in_queue(prog.texts[r], queue or _QUEUE_COVERS[0]) and \
                _barrier(getattr(prog, attr)[r]) != _BARRIER_NONE and \
                not _NEVER_PT_PREFIX.match(prog.texts[r] or ""):
            c = r               # (a never-run @!PT op arms nothing)
            break
    if c is None:
        return None, (f"no later {noun} of the queue sets its "
                      f"{'write' if attr == 'wbar' else 'read'} barrier")
    b = getattr(prog, attr)[c]
    for r in range(c + 1, n):
        # First kernel wait; inserted waits can only stall earlier.
        if (prog.wait[r] >> b) & 1 and prog.pcs[r] is not None:
            return (c, r), None
    return None, f"the covering {noun}'s barrier is never waited"


def _mio_window(edited: Program, pristine: Program, k: int, k0: int, queue
                ) -> Tuple[Optional[_Window], Optional[Verdict]]:
    """(window, None): the producer through the first kernel row that waits the covering op's
    barrier, the same covering op and wait in both programs; else (None, the refusal)."""
    noun = queue[2]
    (cw0, why0), (cw, why) = (_mio_cover(pristine, k0, queue),
                              _mio_cover(edited, k, queue))
    if cw0 is None:
        return None, _no(f"the original: {why0}")
    if cw is None:
        return None, _no(f"the edit: {why}")
    (c0, w0), (c, w) = cw0, cw
    if (edited.pcs[c], edited.pcs[w]) != (pristine.pcs[c0], pristine.pcs[w0]):
        return None, _no(f"the edit moved the covering {noun} or its wait")
    return _Window(k, w, k0, w0, c, c0), None


def _recheck_mio(key, edited: Program, pristine: Program, pipe_of,
                 queue=None, seen: Optional[dict] = None) -> Verdict:
    """A barrier-less producer's WAR covered by a later queue op's barrier: MIO by its WRITE
    barrier (predicated-off setters cover too, D140), bulk prefetch by its READ barrier with
    both guards' inputs kept. ``seen`` receives the window and the guard rule's slice."""
    queue = queue or _QUEUE_COVERS[0]
    _members, _attr, noun, what, guards_kept = queue
    _rule, _base, _reg, pcj, pci = key
    k0, k = pristine.row_of(pcj), edited.row_of(pcj)
    i0, i = pristine.row_of(pci), edited.row_of(pci)
    if None in (k0, k, i0, i):
        return _no("a row of the pair is gone from a program")
    for prog, r in ((pristine, k0), (edited, k)):
        if not _in_queue(prog.texts[r], queue):
            return _no(f"the producer is no {noun}")
        if _barrier(prog.wbar[r]) != _BARRIER_NONE or \
                _barrier(prog.rbar[r]) != _BARRIER_NONE:
            return _no("the producer sets a barrier of its own")
    if not _same_row(edited, k, pristine, k0) or \
            not _same_row(edited, i, pristine, i0):
        return _no("a row of the pair changed its text")
    win, no = _mio_window(edited, pristine, k, k0, queue)
    if win is None:
        return no
    if seen is not None:
        seen["window"] = win
    w, w0, c, c0 = win.hi, win.hi0, win.cover, win.cover0
    if k0 <= i0 <= w0 or k <= i <= w:
        return _no("the consumer sits inside the cover's window")
    refusal = _retained_window(edited, pristine, k, w, k0, w0)
    if refusal is not None:
        return refusal
    if pristine.has_indirect_branch() or edited.has_indirect_branch():
        return _indirect_refusal(pristine, edited)
    # Address, size and policy inputs, excluding the guard.
    srcs = {x for x in model._reads_at(pristine, k0)
            if x not in ("RZ", "URZ") and not x.startswith(("P", "UP"))}
    for prog, lo, hi in ((pristine, k0, w0), (edited, k, w)):
        roots = _roots(prog)
        for r in range(lo, hi + 1):
            if roots[r] in _CONTROL_ROOTS:
                return _no("a control row sits in the cover's window")
        land = _landings(prog)
        if land is None:
            return _no("a branch whose target cannot be read, or names no "
                       "row of the program")
        if any(r in land for r in range(lo + 1, hi + 1)):
            return _no("a branch lands inside the cover's window")
        # Only a kept queue load may rewrite the address before the wait:
        # its write follows the producer's read. The wait row writes afterward.
        for r in range(lo + 1, hi):
            if _writes_at(prog, r) & srcs and \
                    not (prog.pcs[r] is not None
                         and _in_queue(prog.texts[r], queue)):
                why = f"a row of the window rewrites the {what} before the wait"
                # Identify an inserted row so the caller can drop its stamp.
                return (_no_row(r, why) if prog is edited and prog.pcs[r] is None
                        else _no(why))
    trust: list = []
    if guards_kept:
        # Prefetch READ cover relies on the relation between both guards.
        # Predicated-off READ cover is measured only for GUARDED_RCOVER_FORMS;
        # preserve guard inputs, lane exchanges and control with the line rule.
        at: list = []
        why_g = _guards_unperturbed(edited, pristine, k, c, "", at=at, seen=seen, trust=trust)
        if why_g is not None:
            return _no(why_g, **({"row": at[0], "rows": tuple(at)} if at else {}))
    ins = [r for r in range(k, w + 1) if edited.pcs[r] is None]
    refusal = _inserted_window(edited, k, w, ins, pipe_of,
                               pipe_of(edited.texts[k]), noun)
    if refusal is not None:
        return refusal
    refusal = _window_coverage(edited, pristine, k, w)
    if refusal is not None:
        return refusal
    sp_e = sum(edited.stall[r] for r in range(k, w))
    sp_p = sum(pristine.stall[r] for r in range(k0, w0))
    if sp_e < sp_p:
        return _no(f"the issue spacing from the {noun} to the wait is {sp_e} "
                   f"cycles, the original's is {sp_p}",
                   spacing=sp_e, pristine_spacing=sp_p)
    return Verdict(True, f"ptxas's own {noun} cover: a later {noun}'s "
                         f"{'write' if queue[1] == 'wbar' else 'read'} "
                         "barrier, waited, as the original wrote it" + _trusted_words(trust),
                   {"key": key, "spacing": sp_e, "pristine_spacing": sp_p,
                    "inserted_rows": len(ins),
                    "cover": (pristine.pcs[c0], pristine.pcs[w0]), **_trusted_detail(trust)})


def _leaves(prog: Program, k: int, lo: int, hi: int) -> bool:
    t = prog.texts[k] or ""
    if _roots(prog)[k] != "BRA" or guard_text(t) is None:
        return False
    r = _target_row(prog, k)
    # the target is an original row (an inserted one is no path ptxas had)
    return r is not None and prog.pcs[r] is not None and not lo <= r <= hi


def _reading_transfer(key, prog: Program, k: int, lo: int, hi: int) -> bool:
    """Row ``k`` is the RAW pair's own consumer and a kept transfer that reads a register the
    producer ``lo`` writes, before it leaves, so the line to it is straight. ptxas writes a
    return address or a switch index a few cycles before its RET.REL.NODEC or BRX. A
    law window still open at the transfer reads no register of the transfer's, and the
    second record a flow break makes, to the issue after it, still has the transfer inside its
    window."""
    return k == hi and key[1] == "raw" and prog.pcs[k] is not None and \
        _roots(prog)[k] in _READING_TRANSFERS and \
        bool(model._reads_at(prog, k) & _writes_at(prog, lo))


def _line_window(key, edited: Program, pristine: Program
                 ) -> Tuple[Optional[_Window], Optional[Verdict]]:
    """(window, None): the producer's row through the consumer's, a forward pair in both
    programs; else (None, the refusal)."""
    _rule, _base, _reg, pcj, pci = key
    j0, i0 = pristine.row_of(pcj), pristine.row_of(pci)
    j, i = edited.row_of(pcj), edited.row_of(pci)
    if j0 is None or i0 is None or not j0 < i0:
        return None, _no("a back edge or a row the original lacks: only a "
                         "forward straight-line pair is waived")
    if j is None or i is None:
        return None, _no("a row of the pair is gone from the edited program")
    if not j < i:
        return None, _no("the edit reordered the pair")
    return _Window(j, i, j0, i0), None


def _recheck_line(key, edited: Program, pristine: Program, pipe_of,
                  seen: Optional[dict] = None) -> Verdict:
    """The straight-line window from the producer to the consumer; ``seen`` receives it and the
    guard rule's slice."""
    win, no = _line_window(key, edited, pristine)
    if win is None:
        return no
    if seen is not None:
        seen["window"] = win
    j, i, j0, i0 = win.lo, win.hi, win.lo0, win.hi0
    # An S7's key names no scoreboard, and an extra wait on one the setter arms is that fast wait
    # itself: the pair is the original's only on the scoreboards its waiting row waits on.
    if key[:2] == ("S7", "fast-wait") and any(
            (edited.wait[i] & ~pristine.wait[i0]) >> b & 1
            for b in {_barrier(edited.wbar[j]), _barrier(edited.rbar[j])} - {_BARRIER_NONE}):
        return _no("the waiting row waits on a scoreboard of the setter that the original's "
                   "does not: a fast wait the edit made")
    # the window: the kernel rows in it are the original's, in order
    refusal = _retained_window(edited, pristine, j, i, j0, i0)
    if refusal is not None:
        return refusal
    # Both programs must be straight, including inserted control and stubs.
    if pristine.has_indirect_branch() or edited.has_indirect_branch():
        return _indirect_refusal(pristine, edited)
    # The BAR of a BAR floor, an outward conditional branch and a transfer that is the pair's
    # own reader preserve the pair's straight, not-taken path.
    bar_pair = key[1] == "bar"
    roots_p, roots_e = _roots(pristine), _roots(edited)
    for k in range(j0, i0 + 1):
        if _window_control(pristine, k) and not (
                bar_pair and k == j0 and roots_p[k] == "BAR") \
                and not _leaves(pristine, k, j0, i0) \
                and not _reading_transfer(key, pristine, k, j0, i0):
            return _no("a control row sits in the window")
    for k in range(j, i + 1):
        if _window_control(edited, k) and not (
                bar_pair and k == j and roots_e[k] == "BAR") \
                and not (edited.pcs[k] is not None and _leaves(edited, k, j, i)) \
                and not _reading_transfer(key, edited, k, j, i):
            return _no("a control row sits in the window",
                       **({"row": k} if edited.pcs[k] is None else {}))
    if _reading_transfer(key, edited, i, j, i) and edited.stall[i] < pristine.stall[i0]:
        # a record through the transfer may count the transfer's own stall
        return _no("the edit shortened the stall of the transfer that ends the window")
    # a guard of the pair reads only what the original gave it
    at: list = []
    trust: list = []
    why = _guards_unperturbed(edited, pristine, j, i, key[1], at=at, seen=seen, trust=trust)
    if why is not None:
        # (``detail.row``/``rows``: the inserted rows the reason rests on)
        return _no(why, **({"row": at[0], "rows": tuple(at)} if at else {}))
    if _landings(pristine) is None or _landings(edited) is None:
        return _no("a branch whose target cannot be read, or names no row of "
                   "the program")
    # An inner landing is safe only if the window cannot reach its source:
    # every producer-to-consumer path then retains this straight-line spacing.
    if _reentered(pristine, j0, i0):
        return _no("a branch lands inside the window")
    if _reentered(edited, j, i):
        return _no("a branch lands inside the window of the edited program")
    # inserted rows: clock/uniform moves, no scoreboard, not the producer's pipe
    ins = [r for r in range(j, i + 1) if edited.pcs[r] is None]
    if ins:
        refusal = _inserted_window(
            edited, j, i, ins, pipe_of, pipe_of(edited.texts[j]), "producer",
            ", which may change what the window's guards do")
        if refusal is not None:
            return refusal
    refusal = _window_coverage(edited, pristine, j, i) or _bar_gaps(edited, pristine, j, i, i0)
    if refusal is not None:
        return refusal
    # A floor pair across a guarded branch out of its window runs on the branch's not-taken line,
    # so only where the branch falls through, and an edit may change where that is: the pair could
    # then run where the original's never ran. The waiver does not try to prove that the
    # branch decides as before, so it keeps no such floor pair. At minimal-pin the fill's raise
    # fallback pads it to the record's own floor instead, where it can (sass_sched.partial, and
    # core/README.md for when), but no other tier may raise the compiler's stalls, so at sb_scope
    # program (barrier-realloc) the fill refuses the pair, and program+stalls re-stalls it.
    if key[0] == FLOOR and any(edited.pcs[k] is not None and _leaves(edited, k, j, i)
                               for k in range(j, i)):
        return _no("a branch leaves the window, and nothing proves it still decides as the "
                   "original's did")
    # A branch outside the window decides whether the pair runs at all: an always-taken branch
    # over it hid it from every run of the original, and an edit that turns the branch's
    # predicate runs it for the first time. This also covers a branch inside a
    # scoreboard window that skips the consumer. A copy's own predicate writes
    # are harmless when they can reach only its own branch.
    scoreboard = key[0] != FLOOR
    branches = _reaching(edited, pristine, range(j, i + 1), scoreboard=scoreboard)
    why = _branches_unperturbed(edited, pristine, branches, scoreboard=scoreboard)
    if why is not None:
        return _no("the edit may change where a branch sends lanes, so the pair may run "
                   "where the original's never ran: " + why)
    sp_e = sum(edited.stall[k] for k in range(j, i))
    sp_p = sum(pristine.stall[k] for k in range(j0, i0))
    if sp_e < sp_p:
        return _no(f"the issue spacing from producer to consumer is {sp_e} "
                   f"cycles, the original's is {sp_p}",
                   spacing=sp_e, pristine_spacing=sp_p)
    if bar_pair and roots_e[i] in FLOW_BREAKS:
        # a BAR floor at a flow break has a second record under the same key, to the issue after
        # the consumer (verify_schedule's t + stalls[i]), so that spacing must hold as well; a
        # BSSY, BAR or DEPBAR consumer is no flow break and has no such record
        in_e, in_p = sp_e + edited.stall[i], sp_p + pristine.stall[i0]
        if in_e < in_p:
            return _no(f"the issue spacing past the flow break that ends the window is {in_e} "
                       f"cycles, the original's is {in_p}", spacing=in_e, pristine_spacing=in_p)
    return Verdict(True, "pre-existing in the original schedule, covered no "
                         "worse by the edit" + _trusted_words(trust),
                   {"key": key, "spacing": sp_e, "pristine_spacing": sp_p,
                    "inserted_rows": len(ins), **_trusted_detail(trust)})


def key_of(h, prog: Program) -> Optional[tuple]:
    """``(rule, class, reg, producer pc, consumer pc)`` of a blocking hazard, or None when its
    class is not eligible or a row has no original pc (an inserted row, a null producer)."""
    if (h.rule, h.kind) == SYNCS_RUN:
        if h.i is None or not 0 <= h.i < len(prog.pcs) or prog.pcs[h.i] is None:
            return None
        t = prog.texts[h.i]
        run = "syncs-run" if _syncs_init(t) else next(
            (kind for kind, (queue, _n) in _RUN_QUEUES.items()
             if guard_text(t) is None and opcode_root(t) in queue[0]), None)
        return None if run is None else (h.rule, run, "", prog.pcs[h.i], prog.pcs[h.i])
    base = ELIGIBLE.get((h.rule, h.kind))
    if base is None or h.j is None or h.i is None or h.j < 0 or h.i < 0:
        return None
    if h.j >= len(prog.pcs) or h.i >= len(prog.pcs):
        return None
    pj, pi = prog.pcs[h.j], prog.pcs[h.i]
    if pj is None or pi is None:
        return None
    return (h.rule, base, h.reg or "", pj, pi)


def _pkg():
    """The package as its callers see it. ``judge`` and ``differential`` call the public
    ``key_of``, ``recheck`` and ``judge`` through it, so a caller that replaces ``pw.recheck``
    (or the others) reaches these calls too, as it did when the waiver was one module."""
    return sys.modules[__package__]


def judge(h, edited: Program, pristine: Program, pristine_keys: set,
          pipe_of: Callable[[str], Optional[str]]) -> Verdict:
    """May the edited program's blocking hazard ``h`` be waived?"""
    pw = _pkg()
    if (h.rule, h.kind) == SYNCS_RUN:
        key = pw.key_of(h, edited)
        if key is None:
            return _no(f"{h.rule} {h.kind} is not a timing pair the waiver "
                       "covers (only an mbarrier init's run, or an unguarded TMA load's "
                       "or tensor-core MMA's, is judged)")
        return pw.recheck(key, edited, pristine, pristine_keys, pipe_of)
    if (h.rule, h.kind) not in ELIGIBLE:
        return _no(f"{h.rule} {h.kind} is not a timing pair the waiver covers")
    toks = (getattr(h, "note", None) or "").split(",")
    if "unsb-overflow" in toks and (h.rule == "S1" or "held" in toks):
        # the summary of a held read or of unscoreboarded writes names only its newest folded
        # row (D180)
        return _no("an overflow summary of a held read or of unscoreboarded writes names only "
                   "its newest folded row, and no window this waiver reads holds the others")
    if h.j is None or h.j < 0 or h.i is None or h.i < 0:
        return _no("no producer row: the verifier could not name one")
    key = pw.key_of(h, edited)
    if key is None:
        # (``detail.row``: the inserted row, for a caller that drops it)
        ins = [k for k in (h.j, h.i)
               if k < len(edited.pcs) and edited.pcs[k] is None]
        return _no("a row of the pair is one the instrumenter inserted",
                   **({"row": ins[0]} if ins else {}))
    return pw.recheck(key, edited, pristine, pristine_keys, pipe_of)


def _recheck(key, edited: Program, pristine: Program, pristine_keys: set,
             pipe_of, seen: Optional[dict] = None) -> Verdict:
    """``recheck``'s verdict, Unread raised. A waiving branch fills ``seen`` with its
    ``"window"`` and, when it runs the guard rule, its ``"guard_slice"``."""
    if key not in pristine_keys:
        return _no("the original program does not flag this pair: it is new",
                   cause="new")
    if key[1] == "syncs-run" or key[1] in _RUN_QUEUES:
        return _recheck_run(key, edited, pristine, pipe_of, seen=seen)
    line = None if seen is None else {}
    v = _recheck_line(key, edited, pristine, pipe_of, seen=line)
    if v.waivable and seen is not None:
        seen.update(line)
    if v.waivable or key[:2] != ("S4", "war"):
        return v
    j0 = pristine.row_of(key[3])
    queue = None if j0 is None else _queue_of(pristine.texts[j0])
    if queue is None:
        return v
    c = _recheck_mio(key, edited, pristine, pipe_of, queue, seen=seen)
    # (the line verdict's detail: the inserted rows it rests on)
    return c if c.waivable else _no(f"{v.why}; nor does a later {queue[2]}'s "
                                    f"waited barrier cover it: {c.why}",
                                    **{**c.detail, **v.detail})


def recheck(key: tuple, edited: Program, pristine: Program, pristine_keys: set,
            pipe_of: Callable[[str], Optional[str]]) -> Verdict:
    """The waiver's conditions for pair ``key`` on ``edited``, whether or not the verifier still
    flags it: the gate on the shipped words runs it on every pair the build waived."""
    try:
        return _recheck(key, edited, pristine, pristine_keys, pipe_of)
    except Unread as e:
        return _no("a row the schema's register data cannot read (`%s`%s): "
                   "nothing that rests on it is waived"
                   % ((e.text or "").strip().rstrip(";"),
                      "; " + e.why if e.why else ""), row=e.text)


def differential(edited_hazards: Iterable, edited: Program,
                 pristine_hazards: Iterable, pristine: Program,
                 pipe_of: Callable[[str], Optional[str]]
                 ) -> Tuple[List[tuple], List[tuple]]:
    """``(refused, waived)``: each a list of ``(hazard, Verdict)``."""
    pw = _pkg()
    pristine_keys = {k for k in (pw.key_of(p, pristine) for p in pristine_hazards)
                     if k is not None}
    refused, waived = [], []
    for h in edited_hazards:
        v = pw.judge(h, edited, pristine, pristine_keys, pipe_of)
        (waived if v.waivable else refused).append((h, v))
    return refused, waived


def _unknown_pipe(text: str) -> Optional[str]:
    return None


def _pair_seen(program: Program, key, pristine: Optional[Program],
               pipe_of, pristine_keys) -> Optional[dict]:
    """What the recheck's deciding branch inspected when it waives the pair, else None. Judged
    afresh on every call: a program changed in place, or another pristine, must not be answered
    from an earlier call. A waiving branch that named no window raises: no rows to keep out is
    never the answer for a waived pair."""
    key = tuple(key)
    if pristine_keys is not None and key not in set(pristine_keys):
        return None
    pristine = program if pristine is None else pristine
    pipe_of = _unknown_pipe if pipe_of is None else pipe_of
    seen: dict = {}
    try:
        v = _recheck(key, program, pristine, {key}, pipe_of, seen=seen)
    except Unread:
        return None
    if not v.waivable:
        return None
    if not isinstance(seen.get("window"), _Window):
        raise RuntimeError(f"the recheck waives {key!r} but its branch named no window")
    return seen


def pair_window(program: Program, key: tuple,
                pristine: Optional[Program] = None,
                pipe_of: Optional[Callable[[str], Optional[str]]] = None,
                pristine_keys: Optional[Iterable[tuple]] = None
                ) -> Optional[FrozenSet[int]]:
    """The rows of ``program`` the recheck inspects for pair ``key`` (the window its waiving branch
    computed, never a second derivation), or None when it does not waive the pair. Necessary, not
    sufficient: see core/README.md and ``PLACEMENT``. ``pristine`` defaults to ``program`` (the
    plan-time question, before a row is inserted); ``pipe_of`` to every pipe unknown. Raises
    RuntimeError when the recheck waives the pair but its branch named no window: a caller
    keeps the pair's rows out by a superset, or refuses."""
    seen = _pair_seen(program, key, pristine, pipe_of, pristine_keys)
    return None if seen is None else seen["window"].rows()


def guard_slice(program: Program, key: tuple,
                pristine: Optional[Program] = None,
                pipe_of: Optional[Callable[[str], Optional[str]]] = None,
                pristine_keys: Optional[Iterable[tuple]] = None
                ) -> Optional[FrozenSet[str]]:
    """The registers and predicates the guard rule computed for pair ``key`` while the recheck
    judged it on ``program``; empty when the rule does not apply, None when the pair is not waived.
    An inserted row must write no member, dead or live. Arguments and raises as for
    ``pair_window``."""
    seen = _pair_seen(program, key, pristine, pipe_of, pristine_keys)
    return None if seen is None else seen.get("guard_slice", frozenset())
