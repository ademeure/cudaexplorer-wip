"""Delete a proven dead run structurally, then settle its predecessor's stall on the filled program.

fold_run decides a delete from the rows alone: it carries the run's live waits to the next surviving row,
clears the reuse hints the run may have invalidated, gives the predecessor the run's summed stall (at most
15) and marks it JUNCTION. apply-project's fill then judges that program, and settle lowers each marked
stall to the smallest one the scheduler of record accepts on the filled words (plan.py)."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import chain
import re
from typing import Callable, Sequence

from rsi_core import ctrl

from kerneltools.sassedit import common as _common

#: the predecessor's mark: ``JUNCTION=<floor>:<yield>:<old sum>:<reuse>``, the lowest stall settle may give
#: it (a person's own stall, else 1), its own yield before the fold, the stall the deleted run summed to,
#: and the reuse hints it keeps if its settled stall stays below 12
JUNCTION = "JUNCTION="


@dataclass(frozen=True)
class FoldRow:
    word: int | None
    text: str
    index: int = -1
    attrs: str = ""
    origin: str = "new"
    person: bool = False
    target: bool = False

    @property
    def raw(self) -> bool:
        return self.word is None or any(a.startswith("RAW=") for a in self.attrs.split(","))

    @property
    def sets(self) -> int:
        if self.word is None:
            return 0x3f
        return sum(1 << b for b in {ctrl.get(self.word, "wbar"), ctrl.get(self.word, "rbar")} if b != 7)


@dataclass
class FoldResult:
    keep: str | None = None
    updates: dict[int, FoldRow] = field(default_factory=dict)
    wait_mask: int = 0
    old_sum: int = 0
    carriers: list[FoldRow] = field(default_factory=list)


def wait_receiver(rows: Sequence[FoldRow]) -> FoldRow | None:
    """A raw word stops the search; a NOP never receives inherited waits."""
    from kerneltools.sassedit.ldgsts_guard import is_filler
    return next((r for r in rows if r.raw or not (is_nop(r.text) or is_filler(r.text))), None)


def is_nop(text: str) -> bool:
    return re.sub(r"^\{[^}]*\}\s*", "", text.strip()).rstrip(";").strip() == "NOP"


def _items(attrs: str) -> list[str]:
    """Attr tokens as attrs._attr_items splits them, every token kept."""
    return [t for t in re.split(r"[,+]", attrs) if t]


def _fill_owns_stall(attrs: str) -> bool:
    """A filled (SCHED) row whose stall the fill sets. A bare {Sn} row (PIN_STALL) is filled too, but its stall and
    yield are pinned, and it keeps its spacing as a pinned row does (the maintainer's ruling of 2026-12-14)."""
    items = _items(attrs)
    return "SCHED" in items and _common.QRC_SCHED_PIN_STALL_ATTR not in items


def _mark_of(attrs: str) -> tuple[int, int, int, int] | None:
    """A JUNCTION mark's (floor, yield, old sum, reuse hints), or None."""
    token = next((t for t in _items(attrs) if t.startswith(JUNCTION)), None)
    return None if token is None else tuple(int(x) for x in token[len(JUNCTION):].split(":"))


def _changed(row: FoldRow, word: int, added_waits: int = 0, mark: str | None = None) -> FoldRow:
    items = _items(row.attrs)
    for i, token in enumerate(items):
        if token.startswith("AUTOSEAM="):
            op, mask, _bound = token[len("AUTOSEAM="):].split(":")
            items[i] = f"AUTOSEAM={op}:{int(mask) | added_waits}:{word:032x}"
    if mark is not None:
        items = [t for t in items if not t.startswith(JUNCTION)] + [mark]
    return replace(row, word=word, attrs=",".join(items))


# Rows from the decoder have at most one guard. A different spelling
# cannot establish that a transfer is absent.
_ENTRY_OP = re.compile(r"^\s*(?:@!?U?P(?:T|\d+)\s+)?([A-Z][A-Z0-9_]*)(?=[.;\s]|$)")


def _entry_waits(waits: int, before: Sequence[FoldRow], run: Sequence[FoldRow],
                 following: Sequence[FoldRow]) -> int:
    """An index first set after the fold cannot be pending on a straight path from entry.

    A pinned block can introduce such a SET. Require a complete
    prefix through an unconditional EXIT. A loop, call, other transfer or
    partial view keeps the function-wide answer. A conditional EXIT can
    retire lanes but cannot bring a later event back to the deleted row.
    """
    from kerneltools.sassedit.landings_base import _CONTROL_ROOTS

    earlier = later = 0
    for i, row in enumerate(chain(before, run, following)):
        if row.index != i or row.raw or row.target:
            return waits
        match = _ENTRY_OP.match(row.text)
        if not match:
            return waits
        op = match.group(1)
        if op == "EXIT":
            if row.text.strip().rstrip(";").strip() == "EXIT":
                return waits & ~(later & ~earlier)
        elif op in _CONTROL_ROOTS or op in ("RETU", "LONGJMP", "TRAP"):
            return waits
        if i < len(before):
            if 'SCHED' in _items(row.attrs):
                return waits
            earlier |= row.sets
            if waits & earlier == waits:
                return waits
        elif i >= len(before) + len(run):
            later |= row.sets
    return waits


def fold_run(pred: FoldRow | None, run: Sequence[FoldRow], succ: FoldRow | None, *,
             before: Sequence[FoldRow] = (), following: Sequence[FoldRow] = (),
             kernel_entry: bool = False, surviving_setters: int = 0x3f,
             counted: int = 0, window_live: int | None = None,
             clear_sets: bool = False, window_branch: bool = False, carry: bool = False,
             carry_mask: int = 0x3F,
             nop_word: int | Callable[[], int] = 0x7918) -> FoldResult:
    """Return an atomic fold or a reason to keep the entire run unchanged.

    ``before`` ends at the predecessor and ``following`` starts at the successor. The caller supplies
    surviving setters and the window's live indices from the whole function, never from removed rows.
    Planning may clear uncounted SETs; execution clears them with control-only replaces first.
    ``carry_mask`` holds the indices whose waits move to the next row; the run's other waits are
    dropped (see ``rederived_indices``).
    """
    def keep(reason: str) -> FoldResult:
        return FoldResult(keep=reason)

    if not run:
        return keep("empty_run")
    if pred is None or succ is None:
        return keep("function_edge")
    if any(r.index < 0 for r in [pred, *run, succ]) or len({r.index for r in [pred, *run, succ]}) != len(run) + 2:
        return keep("unknown_row_identity")
    if pred.raw or any(r.raw for r in run):
        return keep("raw_word")
    if any(r.sets & counted for r in run):
        return keep("counted_depbar")
    if not clear_sets and any(r.sets for r in run):
        return keep("scoreboard_set")
    waits = 0
    for r in run:
        waits |= ctrl.get(r.word, "wait") & carry_mask
    if window_branch:
        return keep("window_branch_target")
    if window_live is not None and waits & window_live:
        return keep("window_wait")
    if window_live is not None:
        # The start capture drained every index not set on a surviving path in this window.
        waits = 0
    elif kernel_entry:
        waits &= surviving_setters
        if waits and before and before[-1] == pred and following and following[0] == succ:
            waits = _entry_waits(waits, before, run, following)
    following = following or [succ]
    receiver = wait_receiver(following)
    if receiver is None and waits:
        return keep("no_wait_receiver")
    if receiver is not None and receiver.raw:
        return keep("raw_word")
    if waits and any(row.target for row in following[:following.index(receiver) + 1]):
        return keep("branch_target")
    updates = {}
    if waits:
        was = ctrl.get(receiver.word, "wait")
        updates[receiver.index] = _changed(
            receiver, ctrl.put(receiver.word, "wait", was | waits), waits & ~was)
    result = _fold_delay(pred, run, before, carry=carry, nop_word=nop_word)
    if result.keep:
        return result
    result.updates.update(updates)
    result.wait_mask = waits
    return result


# A transfer that may leave the function, where an event the fill cannot see may be issued before
# control comes back (a RET into outside code); a BRA's target is a row of the function.
_LEAVES_FUNCTION = frozenset(("CALL", "RET", "JMP", "JMX", "BRX"))
# A plain load's or store's read barrier covers only the registers it reads, which the fill models.
_PLAIN_MEMORY_ROOTS = frozenset(("LDG", "LDS", "LDL", "STG", "STS", "STL"))


def rederived_indices(rows: Sequence[FoldRow], *, kernel_entry: bool = False) -> int:
    """The scoreboard indices whose waits the project fill derives again, so a deleted row's wait on one
    is dropped rather than moved on with an index the fill renumbers. Only a launchable kernel with a
    NOSEAM row and no transfer that may leave it (a CALL, a RET, or an absolute or indirect jump) has
    any: a region dropped its seam, so apply-project runs a tier that regenerates every SET but an
    explicit row's (D24; plan.py refuses a ladder that could still run minimal-pin), and no event can be
    pending from outside the function, which the fill cannot see.

    An index qualifies when no explicit or PIN_BAR row sets it (attrs._explicit_row, the fill's own pin rule) and
    every row that sets it, anywhere in the function, is unguarded and sets it as a write barrier or as
    a plain load's or store's read barrier: the fill re-covers what those retire from the register
    dependencies it models. A guarded setter, whose guard predicate the fill does not model, any
    other read barrier (an atomic's), a row it cannot decode, or no setter at all keeps the wait, so
    the fill's wait guard pins that producer's index as before."""
    from kerneltools.sassedit import attrs as _attrs
    if (not kernel_entry or not any(_attrs._attrs_have_noseam(row.attrs) for row in rows)
            or any(_opcode(row.text) in _LEAVES_FUNCTION for row in rows)):
        return 0
    kept, setters = 0, 0
    for row in rows:
        setters |= row.sets
        guard = row.text.strip().split(maxsplit=1)[0] if row.text.strip() else ""
        # a PIN_BAR row's scoreboards are pinned like an explicit row's, so the fill keeps its index too
        if (_attrs._explicit_row(row.origin, row.attrs) or _attrs._attrs_have_pin_bar(row.attrs)
                or row.word is None or guard.startswith("@") and guard != "@PT"):
            kept |= row.sets  # an unknown word may set any index
        else:
            rbar = ctrl.get(row.word, "rbar")
            if rbar != ctrl.BARRIER_NONE and _opcode(row.text) not in _PLAIN_MEMORY_ROOTS:
                kept |= 1 << rbar
    return setters & ~kept & 0x3F


def _opcode(text: str, *, transfer: bool = False) -> str:
    """Read the physical root, or its transfer semantics for a control decision."""
    from rsi_core.sass_text import never_transfers
    parts = text.strip().split()
    opcode = parts[1] if parts and parts[0].startswith('@') and len(parts) > 1 else parts[0] if parts else ''
    root = opcode.rstrip(';').split('.')[0]
    return 'NOP' if transfer and never_transfers(text, root) else root


def bakes_addresses(texts: Sequence[str]) -> bool:
    """A function with a row whose address is baked somewhere a later pass does not re-encode (a CALL's
    return, LEPC, an absolute JMP, a jump table), where the fill's NOP pads cannot go (noppad.pad_plan),
    so a fold carries a run's stall past 15 itself (fold_run's ``carry``)."""
    from kerneltools.sassedit.noppad import _BAKED_ROOTS, _root
    return any(_root(t) in _BAKED_ROOTS for t in texts)


def _fold_delay(pred: FoldRow, run: Sequence[FoldRow], before: Sequence[FoldRow], *, carry: bool = False,
                nop_word: int | Callable[[], int] = 0x7918) -> FoldResult:
    """The predecessor takes the run's summed stall, at most 15, until settle lowers it. A predecessor whose
    stall the fill sets (_fill_owns_stall) is the fill's own row and takes no mark."""
    # Removed unflagged reads and yield-0 rows may have been the only reuse-cache invalidation.
    # Only a removed run of yield-1 NOPs, which read nothing, leaves the cache as it was, so only
    # then may a short predecessor keep its hints: otherwise a later read of a register written
    # in between would take the stale cached value.
    invalidated = any(ctrl.get(r.word, "yield") == 0 or _opcode(r.text) != 'NOP' for r in run)
    # a predecessor an earlier fold marked keeps that fold's floor, yield and sum: its word holds the
    # earlier fold's raise, not its own control
    earlier = _mark_of(pred.attrs)
    if earlier is not None:
        floor, yld, base, hints = earlier
    else:
        floor = ctrl.get(pred.word, "stall") if pred.person else 1
        yld, base, hints = ctrl.get(pred.word, "yield"), ctrl.get(pred.word, "stall"), ctrl.get(pred.word, "reuse")
    old_sum = base + sum(ctrl.get(r.word, "stall") for r in run)
    start = min(15, old_sum)
    word = ctrl.put(pred.word, "stall", start)
    if start >= 12:
        # the fill sees a yield-0 row without hints; settle gives the hints back below 12
        word = ctrl.put(ctrl.put(word, "yield", 0), "reuse", 0)
    mark = None
    if not _fill_owns_stall(pred.attrs):
        mark = f"{JUNCTION}{floor}:{yld}:{old_sum}:{0 if invalidated else hints}"
    changes = {pred.index: _changed(pred, word, mark=mark)}
    for row in reversed(before or [pred]):
        if row.raw:
            return FoldResult(keep="raw_word")
        # an earlier fold's mark holds the hints and the yield its row may get back at settle
        held = _mark_of(row.attrs)
        hints = ctrl.get(row.word, "reuse") | (held[3] if held else 0)
        if hints and (row.index != pred.index or invalidated or start >= 12 and mark is None):
            if row.person:
                return FoldResult(keep="person_reuse")
            current = changes.get(row.index, row)
            now = _mark_of(current.attrs)
            changes[row.index] = _changed(
                current, ctrl.put(current.word, "reuse", 0),
                mark=None if now is None else f"{JUNCTION}{now[0]}:{now[1]}:{now[2]}:0")
        own_yield = held[1] if held else ctrl.get(row.word, "yield")
        if (own_yield == 0 and not _fill_owns_stall(row.attrs)) or _opcode(row.text, transfer=True) == 'BRA':
            break
    # where the fill cannot pad (bakes_addresses), NOP carriers after the predecessor hold the run's stall
    # past 15, each marked so settle lowers it on the filled words as it lowers the predecessor
    carriers = []
    rest = old_sum - start if carry else 0
    if rest and callable(nop_word):
        nop_word = nop_word()
    source = [a for a in _items(pred.attrs) if a.startswith("SRC=")]
    if not source and pred.origin != "new":
        source = [f"SRC=@{pred.origin}"]
    while rest > 0:
        stall = min(15, rest)
        word = ctrl.pack({"stall": stall, "yield": int(stall < 12), "wbar": 7, "rbar": 7, "wait": 0,
                          "reuse": 0}, nop_word)
        carriers.append(FoldRow(word, "NOP", attrs=",".join(
            ["PIN", *source, f"{JUNCTION}1:1:{stall}:0"]), person=True))
        rest -= stall
    return FoldResult(updates=changes, old_sum=old_sum, carriers=carriers)


def fold_into_predecessor(words: list[int], attrs: list[str], texts: Sequence[str], origins: Sequence[str],
                          seam: int, removed: Sequence[tuple[int, str]]) -> str:
    """The junction rule for a delete no deadness proof chose (edits.cmd_delete_sass,
    textedit._fold_deleted_rows), on the program with the rows already gone: ``seam`` is the row after
    them and ``removed`` their (word, text). The row before takes their summed stall, at most 15, and a
    mark apply-project settles; reuse hints they may have invalidated are cleared, and a person's row
    (new or PIN) keeps its stall as the floor. Returns a note; raises ValueError on a keep, or past 15
    cycles in a function that bakes addresses, where no pad can go."""
    if seam >= len(words):
        # the run ended the function: no row issues after the row before it, so nothing folds
        return ""

    def person(i):
        return origins[i] == "new" or "PIN" in _items(attrs[i])
    rows = [FoldRow(words[i], texts[i], i, attrs[i], origins[i], person=person(i)) for i in range(seam)]
    run = [FoldRow(w, t, len(words) + k) for k, (w, t) in enumerate(removed)]
    pred = rows[-1]
    result = _fold_delay(pred, run, rows)
    if result.keep:
        raise ValueError(f"the row before them would change in a way no edit may make ({result.keep})")
    if result.old_sum > 15 and bakes_addresses([*texts, *(t for _w, t in removed)]):
        # these verbs add no carrier rows, and the fill cannot pad such a function
        raise ValueError(
            f"absorbing the deleted row's stall would need {result.old_sum} cycles on the predecessor "
            "(max 15) in a function that bakes an address (a CALL's return, LEPC, an absolute JMP or a "
            "jump table), where no NOP can be added after it. Redistribute stalls first (a control edit on "
            "nearby rows)")
    for i, row in result.updates.items():
        words[i], attrs[i] = row.word, row.attrs
    was, now = ctrl.get(pred.word, "stall"), ctrl.get(words[seam - 1], "stall")
    stall = sum(ctrl.get(w, "stall") for w, _t in removed)
    if not stall and was == now:
        return ""
    # apply-project settles every mark, so the stall this note names is an upper bound
    return f"stall+{stall} -> predecessor ({was}->{now}, settled when applied)"


def marked_rows(attrs: Sequence[str]) -> list[int]:
    """The rows a fold marked JUNCTION, in program order."""
    return [i for i, a in enumerate(attrs) if any(t.startswith(JUNCTION) for t in _items(a))]


def rewrite_mark(attrs: list[str], row: int, *, control_set: bool) -> None:
    """An edit rewrote the marked ``row``. Control the edit sets is the person's, so the mark goes and
    apply-project neither settles nor pads it. Control the edit carries over (the fold's raised stall)
    still owes its settle and pads, but the mark's reuse hints described the old instruction, so they
    are cleared."""
    mark = _mark_of(attrs[row])
    if mark is None:
        return
    items = [t for t in _items(attrs[row]) if not t.startswith(JUNCTION)]
    if not control_set:
        items.append(f"{JUNCTION}{mark[0]}:{mark[1]}:{mark[2]}:0")
    attrs[row] = ",".join(items)


def settle(words: list[int], attrs: list[str], need: Callable[[list[int], int], int | None], *,
           may_raise: bool = False) -> list[dict]:
    """Set each marked row, in program order, to ``need(words, row)`` on the filled words (None:
    unresolved), between its mark's floor and the fill's stall. ``may_raise`` (exact, whose fill never
    raises a compiler row) allows up to 15; the pads take the rest. Below 12 the row ships its mark's
    yield and reuse hints, which ``need`` is asked with; from 12, yield 0 and no hints. An unchanged row
    keeps the fill's word. Removes the marks; returns one report per row."""
    out = []
    for j in marked_rows(attrs):
        items = _items(attrs[j])
        token = next(t for t in items if t.startswith(JUNCTION))
        floor, yld, old_sum, hints = _mark_of(attrs[j])
        filled = words[j]
        fill = ctrl.get(filled, "stall")
        words[j] = ctrl.put(filled, "yield", yld)
        got = need(words, j)
        shipped = fill if got is None else min(15 if may_raise else fill, max(int(got), floor))
        if shipped == fill:
            words[j] = filled
        elif shipped >= 12:
            words[j] = ctrl.put(ctrl.put(ctrl.put(filled, "stall", shipped), "yield", 0), "reuse", 0)
        else:
            words[j] = ctrl.put(ctrl.put(ctrl.put(filled, "stall", shipped), "yield", yld), "reuse", hints)
        attrs[j] = ",".join(t for t in items if t != token)
        out.append({"row": j, "old_sum": old_sum, "fill_stall": fill, "need": got, "shipped": shipped})
    return out


def counted_indices(texts: Sequence[str]) -> int:
    """Indices whose counted queues must keep every compiler SET."""
    from rsi_core.sass_text import depbar_form
    mask = 0
    for text in texts:
        form = depbar_form(text)
        if form is not None:
            if not form.known:
                mask |= 0x3f
            elif form.sb is not None and form.count != 0:
                mask |= 1 << form.sb
    return mask


def kernel_entries(cubin: bytes) -> frozenset[str]:
    """Only defined STT_FUNC symbols with NVIDIA's STO_CUDA_ENTRY flag are kernel entries."""
    import struct
    from rsi_core.elf_sections import sections
    table = sections(cubin)
    for symtab in table:
        if symtab.name != '.symtab':
            continue
        if symtab.link >= len(table):
            raise ValueError("the .symtab links no section")
        strtab = table[symtab.link]
        strings = cubin[strtab.offset:strtab.offset + strtab.size]
        entsize = symtab.entsize or 24
        entries = set()
        for i in range(symtab.offset, symtab.offset + symtab.size, entsize):
            nm, info, other, shndx = struct.unpack_from('<IBBH', cubin, i)
            if info & 15 == 2 and other & 0x10 and shndx and nm < len(strings):
                end = strings.find(b'\0', nm)
                if end >= 0:
                    entries.add(strings[nm:end].decode('utf8'))
        return frozenset(entries)
    return frozenset()
