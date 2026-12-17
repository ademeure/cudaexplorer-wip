"""The compiled-own window rule: the verifier records that sit on ptxas's own untouched spacing.

A whole-kernel ``Scheduler.verify`` or ``Scheduler.schedule_kernel`` reports every pair spaced
below the floor model. Some of those pairs are ones ptxas itself spaced that closely, on rows the
schedule leaves as ptxas left them. ``split_own`` sets such a record aside, so that it no longer
refuses the schedule. It runs only where the caller asserts that the reference is the compiled
kernel's own words (the ``compiled_own`` keyword, never inferred) and only in a preset whose
``rsi_core.sched_presets.Preset.own_windows`` is true: nvidia_mimicry, with or without +rows or
+throughput, exact, hardware and conservative_edits. Conservative, ultraslow and
nvidia_mimicry_nocap keep every record, and so does a research knob or a reference-free
Scheduler (``Scheduler._own_windows``).

conservative_edits (the mixed mode) is conservative with this rule in ``verify`` and
nothing else. It runs the conservative Scheduler, which cannot know the preset, so the caller names
it (``verify``'s ``own_preset``); ``schedule_kernel`` takes no such name, so nothing our own
scheduler wrote is set aside in the mixed mode. Clauses 1 and 5 make the rule a whole-kernel one:
it accepts nothing in a kernel where any text, address or control field differs from the
reference's on any row, so every kernel that an edit, a move or our scheduler changed is judged
exactly as conservative judges it. That holds against a reference the caller gives. With no
reference ``verify`` takes the words as their own reference, clauses 1 and 5 then compare the
kernel with itself, and the guarantee rests on the caller's ``compiled_own`` word alone (the
product's word is verdict.compiled: a build's record of these exact bytes).

Here "the reference" is the compiled kernel's own ``(texts, his, addrs)`` and "the candidate" is
the schedule being judged. A record is accepted only when every clause below holds. Otherwise it
stands, exactly as it would without this rule.

1. The whole program is the reference's: as many rows, every text equal and the same addresses.
   If anything differs, nothing is accepted, because a row ptxas never saw in that place could
   change what reaches a window. A reference that carries a row map (fill_partial's) belongs to
   an edit, so it accepts nothing either.
2. The record comes from the verifier's walk (family VERIFY), its kind is exactly raw, war or waw,
   and it is not NVIDIA's contract record. A war record's producer row is the earlier reader. The
   loop-carried "-loop" kinds, the issue-floor break "bar", the LDGSTS fill rule, the contract and
   every other family stay, because their spacing is not one straight run of rows ptxas timed. A
   read the candidate spaces below NVIDIA's contract stands too, even when the walk filed it as an
   ordinary raw record (verify_kernel drops the contract record when a raw floor asks as much).
3. The record has a producer row p before its consumer row c, no route, the path p..c-1 and the
   stall unit, and its spacing is the sum of the candidate's stalls on that path. Then the
   spacing the walk measured is exactly the run of rows the later clauses compare.
4. No row from p to c-1 moves control, and no row from p to c is a transfer the CFG does not
   model, because a branch or call inside the window could bring the consumer a value by a path
   that ptxas's spacing does not describe. A row whose opcode cannot be read counts as one, and
   so does a consumer that jumps to a register or a c[] slot, unless it can never transfer
   (@!PT JMP R4), which the classifier and the verifier read as a NOP.
5. On every row of the kernel, all six control fields (stall, yield, wrtdb, readb, watdb, reuse)
   equal the reference's, so the candidate is ptxas's own schedule and runs cycle for cycle as
   the compiled kernel does. "At least ptxas's stall" is not enough: a wait, a barrier row or a
   busy pipe can hold ptxas's consumer for time its stall sum does not show, that time depends on
   rows before the window, and a candidate that raises those rows makes the same stall sum a
   shorter window (CONSERVATIVE_SAFETY.md, "the dangerous shape").
6. The producer sets no scoreboard (its wrtdb is rsi_core.ctrl.BARRIER_NONE). A scoreboarded
   producer is held by a wait, not by its spacing, so the spacing alone says nothing about it.
7. The window is not all at stall 15, which stays a hazard whoever wrote it (vouch's spv-04).

A pair timed over a branch (``routes``, which only ``Scheduler.verify`` passes). The verifier
times some pairs on a route: the rows the control flow runs from the producer to the consumer over
one or more hops, each from a row to the row it transfers to (D101). Such a record fails clause 3,
which wants one straight run of rows. Clauses 1 and 5 already say that the kernel is NVIDIA's bit
for bit, so every stall on the route is the one ptxas compiled. With ``routes`` such a record is
accepted when clause 2 holds and the route is one the kernel's own branches spell:

- every hop of the route leaves a row whose text names the hop's destination row as its literal
  target, and goes forward. A hop the verifier only assumed (from a jump to a register, a BSYNC
  or any other row it could not resolve) names no such target, so its record stands;
- the hops follow one another forward from the producer to the consumer, and the path is the
  route's rows. So no row is on the path twice and no back edge is: a pair carried round a loop
  stands, whatever kind the verifier gave it;
- the record's spacing is the sum of the candidate's stalls on the path's rows;
- no row of the path and not the consumer is a call, a return or another transfer that clause 4
  refuses in a consumer, or a jump to no named row. The walk does follow calls and returns; the
  rule leaves them out to stay small;
- clauses 6 and 7 hold on the path.

The rule does not prove that the program ever takes the route: two branches on it may test the
same predicate both ways. A route no thread takes carries no hazard, so setting its record aside
loses nothing; what the rule says of a record is that its spacing is the stalls NVIDIA compiled on
a route NVIDIA's branches spell. ``schedule_kernel`` does not pass ``routes``, so no pair that our
own scheduler timed over a branch is set aside.

The module reads no bundle and no posture, so it can be tested without either.
"""

from __future__ import annotations

import re

import analyze_deps
import contract_guard
from rsi_core.ctrl import BARRIER_NONE
from verify_barriers import opcode_tok

from . import vouch
from .surface import STALL, VERIFY

#: the verifier kinds an own window may carry (clause 2)
OWN_KINDS = ("raw", "war", "waw")

_MNEMONIC = re.compile(r"[A-Z][A-Z0-9_]*")


def encoded_controls_match(words, his, ctrls):
    """Bind the verifier's control fields to the complete original instruction words."""
    return len(words) == len(his) == len(ctrls) and all(
        type(word) is int and word >= 0 and word >> 64 == high
        and tuple(ctrl) == analyze_deps.decode_ctrl(high)
        for word, high, ctrl in zip(words, his, ctrls))


def _record_key(record):
    return (record.family, record.kind, record.producer, record.consumer, record.reg,
            record.spacing, record.floor, record.path, record.unit)


def reconcile(original, standing, accepted, checked, disproven):
    """Keep unrelated findings and add any previously hidden by the original walk."""
    old = {_record_key(record) for record in original}
    new = {_record_key(record) for record in checked}
    kept = []
    accepted = list(accepted)
    for record in standing:
        destination = accepted if disproven(record) and _record_key(record) not in new else kept
        destination.append(record)
    kept.extend(record for record in checked if _record_key(record) not in old)
    return kept, accepted


def split_own(records, texts, addrs, ctrls, reference, below_contract, routes=False):
    """(the records that stand, the records accepted) of ``records``, the Spacing records of the
    whole program ``texts`` at ``addrs``. ``ctrls`` holds the candidate's control fields per row,
    as surface.controls gives them (stall, yield, wrtdb, readb, watdb, reuse). ``reference`` is
    the compiled kernel's own ``(texts, his, addrs)``. ``below_contract`` holds the (producer row,
    consumer row, register) of every read the candidate spaces below NVIDIA's contract
    (contract_guard.contract_violations), which always stand. ``routes``: also accept a pair
    timed over a branch. The module docstring states the rule."""
    records = list(records)
    if not _same_program(texts, addrs, ctrls, reference):
        return records, []
    ref = [analyze_deps.decode_ctrl(h) for h in reference[1]]
    if any(tuple(row[:6]) != tuple(was[:6]) for row, was in zip(ctrls, ref)):     # clause 5
        return records, []
    stand, accepted = [], []
    for rec in records:
        own = (rec.producer, rec.consumer, rec.reg) not in below_contract and \
            (_own_window(rec, texts, ctrls) or
             (routes and _own_route(rec, texts, addrs, ctrls)))
        (accepted if own else stand).append(rec)
    return stand, accepted


def _own_route(rec, texts, addrs, ctrls):
    # a pair timed over a branch, on a kernel that clauses 1 and 5 found to be NVIDIA's own
    p, c, n = rec.producer, rec.consumer, len(texts)
    # clause 2
    if rec.family != VERIFY or rec.kind not in OWN_KINDS or rec.unit != STALL or \
            isinstance(rec.raw, contract_guard.ContractRecord):
        return False
    # the route is one the kernel's own branches spell: from the producer on, each hop goes
    # forward to the row that its branch names, and the last one lands at or before the consumer
    hops = _hops(rec.route)
    if not hops:
        return False
    marks = (p,) + sum(hops, ()) + (c,)
    if not all(isinstance(k, int) and 0 <= k < n for k in marks) or \
            not all(a <= b for a, b in zip(marks, marks[1:])) or \
            not all(s < d and _target_pc(texts[s]) == addrs[d] for s, d in hops):
        return False
    # clause 3, on the route's rows, which now run strictly forward from the producer
    path = list(rec.path or ())
    if path != contract_guard.route_rows(p, rec.route, c) or \
            rec.spacing != sum(ctrls[k][0] for k in path):
        return False
    # clause 4, for what the CFG does not model
    if any(_unmodeled(texts[k]) or _no_row_target(texts[k]) for k in path + [c]):
        return False
    # clauses 6 and 7
    return ctrls[p][2] == BARRIER_NONE and not all(ctrls[k][0] >= 15 for k in path)


def _hops(route):
    # the (from row, to row) hops of a verifier route, first to last; None for no route, for a
    # route given only as its rows, and for anything else
    if route is None or isinstance(route, contract_guard.RowsRoute):
        return None
    hops = []
    while route is not None:
        if not (isinstance(route, tuple) and len(route) == 2 and
                isinstance(route[1], tuple) and len(route[1]) == 2):
            return None
        route, hop = route
        hops.append(hop)
    return hops[::-1]


def _target_pc(text):
    # the pc a row's own text names as its literal branch target, or None
    return vouch._target_of(text.split(";", 1)[0].strip())[1]


def _same_program(texts, addrs, ctrls, reference):
    # clause 1
    if reference is None or len(reference) < 3 or \
            (len(reference) > 3 and reference[3] is not None):
        return False
    ref_texts, ref_his, ref_addrs = reference[0], reference[1], reference[2]
    n = len(texts)
    return (len(ref_texts) == len(ref_his) == len(ref_addrs) == len(addrs) == len(ctrls) == n
            and list(ref_texts) == list(texts) and list(ref_addrs) == list(addrs))


def _own_window(rec, texts, ctrls):
    p, c = rec.producer, rec.consumer
    # clause 2
    if rec.family != VERIFY or rec.kind not in OWN_KINDS or \
            isinstance(rec.raw, contract_guard.ContractRecord):
        return False
    # clause 3
    if not (isinstance(p, int) and isinstance(c, int) and 0 <= p < c < len(texts)):
        return False
    window = range(p, c)
    if rec.route is not None or rec.path != tuple(window) or rec.unit != STALL or \
            rec.spacing != sum(ctrls[k][0] for k in window):
        return False
    # clause 4
    if any(_moves_control(texts[k]) for k in window) or _unmodeled(texts[c]) or \
            _no_row_target(texts[c]):
        return False
    # clause 6
    if ctrls[p][2] != BARRIER_NONE:
        return False
    # clause 7
    return not all(ctrls[k][0] >= 15 for k in window)


def _root(text):
    # the opcode's root, read from the text itself, so a transfer that never transfers
    # (@!PT BRA), which the classifier reads as a NOP, still counts as a transfer
    return opcode_tok(text.split(";", 1)[0].strip()).split(".", 1)[0]


def _unmodeled(text):
    # a transfer the CFG does not model (vouch's), or a row whose opcode cannot be read
    root = _root(text)
    return not _MNEMONIC.fullmatch(root) or vouch._unmodeled_transfer(root)


def _moves_control(text):
    # every control test vouch's window rules use: a transfer root, a window control root, a
    # control or flow root (cfg.flow_row), or a literal that names a pc the CFG reads.
    # cfg is imported here, so the package still imports without it (test_barrier_merge)
    from .cfg import flow_row
    root = _root(text)
    return _unmodeled(text) or root.startswith(vouch._TRANSFER_ROOTS) or \
        root in vouch._WINDOW_CONTROL_ROOTS or flow_row(root) or \
        vouch._target_of(text.split(";", 1)[0].strip())[1] is not None


def _no_row_target(text):
    # a consumer that jumps where no row is named: any BRX or JMX, or a BRA or JMP whose target
    # is a register or a c[] slot (the CFG's "indirect" terminators). The root is the
    # classifier's, as the verifier's own records are: a jump that never transfers is a NOP
    from .cfg import indirect
    root = analyze_deps.classify_cached(text, allow_guess=True)[3]
    return indirect(root) or (root in ("BRA", "JMP") and
                              vouch._target_of(text.split(";", 1)[0].strip())[1] is None)
