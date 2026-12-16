"""Dual copy: one function, two bodies (SASS Trace's layout, shared)::

    [prologue]         inserted before origin row 0: pinned rows
    [original body]    every row byte-identical
    [copy]             appended after the last row

The caller's prologue branches every warp (BRA.U) to the original row 0 or to the copy; this
module owns the copy and the recipe placing both. The copy carries every reachable row,
unchanged except ``.reuse`` dropped (sound only beside ptxas's own neighbours) and branch
targets turned into displacements inside the copy. A local subroutine is copied with the
function: the copied CALL names the callee's copy and the row baking its return pc bakes the
copy's (:func:`rebake_returns`). A system call's copied LEPC is relabelled to the copy row
after the copied CALL, which joins EIATTR_SYSCALL_OFFSETS; copied EXITs join
EIATTR_EXIT_INSTR_OFFSETS. A jump table's BRX is not copied (its table lands only in the
original): the copy redispatches it (:func:`jump_table_rows`). Caller rows go around each
copied row through :class:`CopyHooks`; errors are the caller's ``fail(kind, message)``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

__all__ = ["CopyHooks", "CopyResult", "copy_body", "jump_table_rows", "TAIL_ROWS",
           "recipe_ops", "strip_reuse", "target_addr", "label_of", "disp",
           "signed_hex", "WG_WAIT_STALL_FLOOR", "PCREL_ROOTS"]

# The least stall on a copied WARPGROUP.DEPBAR: ptxas never writes less (2,221 sm_90a wait rows,
# minimum 2), while the scheduler fills 1. The copy raises the row's stall alone via the
# recipe's per-row ``controls``; the control-law gate reads ``stall >= floor`` back.
WG_WAIT_STALL_FLOOR = 2

_REUSE_RE = re.compile(r"\.reuse\b")
_WG_WAIT_RE = re.compile(r"^\s*(?:@!?U?P\w+\s+)?WARPGROUP\.DEPBAR\b")
LAST_HEX = re.compile(r"(-?0x[0-9a-fA-F]+)\s*;?\s*$")
# Rows whose last hex operand is a code address (the assembler takes a displacement from the
# row's own pc, LEPC too): verify._TARGET_ROOTS minus JMP (refused), BRX (a table base the
# copy redispatches) and RET (a base, not a row).
PCREL_ROOTS = frozenset({"BRA", "BSSY", "WARPSYNC", "BREAK", "CALL", "LEPC"})
# A RET.REL's operand: hex, or the function's own label.
_RET_OPERAND = re.compile(r"(-?0x[0-9a-fA-F]+|`\([^)\s]+\))\s*;?\s*$")
# A baked return pc's immediate (``MOV R10, 0x100``).
_BAKED_IMM = re.compile(r"(0x[0-9a-fA-F]+|\d+)(\s*;?\s*)$")
# Rows that transfer control (a value placed after one runs on one path).
TRANSFER_ROOTS = ("EXIT", "RET", "CALL", "BRX", "BRXU", "JMP", "JMX")


def _row_cls():
    from ..sasstrace.model import Row
    return Row


def _root_of(text: str) -> str:
    from ..sasstrace.slots import root_of
    return root_of(text)


def _row_ref(i: int) -> str:
    from .model import row_ref
    return row_ref(i)


def strip_reuse(text: str) -> str:
    return _REUSE_RE.sub("", text)


def label_of(row: int) -> str:
    return f"st_r{row}"


def signed_hex(v: int) -> str:
    return f"-0x{-v:x}" if v < 0 else f"0x{v:x}"


def disp(n_rows: int) -> str:
    return signed_hex(n_rows * 16)


def target_addr(text: str) -> Optional[int]:
    """The code address a copied row names (its last hex operand), or None."""
    root = _root_of(text)
    if root not in PCREL_ROOTS:
        return None
    # Only COLLECTIVE WARPSYNC branches; a plain one's literal is its lane mask.
    if root == "WARPSYNC" and ".COLLECTIVE" not in text:
        return None
    m = LAST_HEX.search(text)
    return int(m.group(1), 16) if m else None


@dataclass
class CopyHooks:
    """The caller's rows around each copied row (``put(row) -> index``): ``before_row`` at the
    row's first copy index, ``before_user`` right in front of the copied row, ``after_user``
    right behind it."""
    before_row: Optional[Callable] = None
    before_user: Optional[Callable] = None
    after_user: Optional[Callable] = None


@dataclass
class CopyResult:
    copy: list
    copy_origin: List[Optional[int]]  # copy index -> original row (None for ours)
    copy_first: Dict[int, int]  # original row -> its first copy row
    copy_user: Dict[int, int]  # original row -> the copy index of the row itself
    # Copy index of a return-pc baking row -> (compiler's immediate, copy's, CALL's copy index).
    rebaked: Dict[int, Tuple[int, int, int]] = field(default_factory=dict)
    # Copy index of a RET.REL -> the base it returns relative to.
    ret_bases: Dict[int, int] = field(default_factory=dict)

    def labels(self) -> Dict[str, int]:
        return {r.label: k for k, r in enumerate(self.copy) if r.label}


def copy_body(facts, rows: Sequence[int], *, copy_pc0: int,
              fail: Callable[[str, str], Exception],
              hooks: Optional[CopyHooks] = None,
              calls: Optional[Dict[int, int]] = None,
              syscalls: Optional[Dict[int, int]] = None,
              jump_tables: Optional[Dict[int, object]] = None,
              rowfmt: Optional[Callable[[int], str]] = None,
              keep_controls: bool = False,
              tail_loop: bool = False,
              head: Sequence = ()) -> CopyResult:
    """The copy of the reachable ``rows`` of ``facts``, placed at byte ``copy_pc0`` (return pcs
    and RET.REL displacements are absolute). ``calls``: {CALL row: its return-pc baking row};
    ``syscalls``: {CALL row: its LEPC row}; ``jump_tables``: {BRX row: JumpTable}, redispatched
    by the compare chain; ``tail_loop``: append the copy's tail (TAIL_ROWS); ``head``: rows of
    the caller's ahead of the first copied row (D20's copy head, dual._copy_head)."""
    Row = _row_cls()
    R = rowfmt or _row_ref
    hooks = hooks or CopyHooks()
    rows = list(rows)
    jump_tables = dict(jump_tables or {})
    calls = dict(calls or {})
    syscalls = dict(syscalls or {})
    in_copy = set(rows)
    addr_to_row = {a: i for i, a in enumerate(facts.addrs)}
    # Rows a branch lands on carry a label on their first copy row.
    targets = set()
    for i in rows:
        a = target_addr(facts.texts[i])
        if a is None:
            continue
        r = addr_to_row.get(a)
        if r is None or r not in in_copy:
            raise fail(
                "cfg_unresolved",
                f"{R(i)} ({facts.texts[i].strip()!r}) branches to 0x{a:x}, "
                f"which is not a row the copy carries")
        targets.add(r)
    for b, jt in jump_tables.items():
        if b not in in_copy:
            continue
        # Every case head is a landing, and a guarded BRX's fall-through row too.
        lands = [t for _e, t in jt.cases]
        if jt.guard.kind == "P":
            lands.append(b + 1)
        for r in lands:
            if r not in in_copy:
                raise fail(
                    "cfg_unresolved",
                    f"the jump table at {R(b)} ({facts.texts[b].strip()!r}) lands "
                    f"on {R(r)}, which is not a row the copy carries")
            targets.add(r)
    targets.add(rows[0])
    copy: list = []
    copy_origin: List[Optional[int]] = []
    copy_first: Dict[int, int] = {}
    copy_user: Dict[int, int] = {}
    pending: List[Tuple[int, int]] = []  # (copy index of a branch, target row)
    ret_bases: Dict[int, int] = {}

    def put(row, origin: Optional[int] = None) -> int:
        copy.append(row)
        copy_origin.append(origin)
        return len(copy) - 1

    # The caller's rows in front of the first copied row, where the BRA to the copy lands. No
    # copied branch lands on them: a branch to rows[0] lands on its own first copy row.
    for row in head:
        put(row)
    for i in rows:
        text = facts.texts[i]
        first = len(copy)
        copy_first[i] = first
        if hooks.before_row is not None:
            hooks.before_row(i, text, put, i in targets, i in jump_tables)
        if i in jump_tables:
            jump_table_rows(jump_tables[i], put, pending, i)
            if i in targets:
                copy[first].label = label_of(i)
            continue
        if hooks.before_user is not None:
            hooks.before_user(i, text, put)
        user = strip_reuse(text)
        ledger = user
        a = target_addr(text)
        if a is not None:
            pending.append((len(copy), addr_to_row[a]))
            m = LAST_HEX.search(user)
            ledger = user[:m.start(1)] + f"`({label_of(addr_to_row[a])})" + user[m.end(1):]
        elif _root_of(text) == "RET":
            # The base the register adds to, from this row's own pc.
            from ..sasstrace.slots import ret_rel_base
            base = ret_rel_base(text, facts.function)
            m = _RET_OPERAND.search(user)
            if base is None or m is None:
                raise fail(
                    "call",
                    f"{R(i)} ({text.strip()!r}): the copy carries only a "
                    f"RET.REL that returns relative to a known base")
            ret_bases[len(copy)] = base
            user = (user[:m.start(1)] + signed_hex(base - (copy_pc0 + 16 * len(copy)))
                    + user[m.end(1):])
        # The edit owner registers every new EXIT and copied system call in their EIATTRs
        # (apply-project refuses an undeclared EXIT).
        attrs = ("EXIT" if _root_of(text) == "EXIT"
                 else "SYSCALL" if i in syscalls else None)
        control = None
        verbatim = False
        ctrl = getattr(facts, "ctrl", None)
        if keep_controls and getattr(facts, "his", None) is not None:
            verbatim = True
            # D18 verbatim copy: copied rows keep the compiler's control word, so the timed
            # copy runs ptxas's schedule; only our rows are scheduled.
            from .emit import decode_his
            c = decode_his(facts.his[i])
            control = {"stall": int(c[0]), "yield": int(c[1]), "wr_barrier": int(c[2]),
                       "rd_barrier": int(c[3]), "wait_mask": int(c[4])}
        elif _WG_WAIT_RE.search(text):
            ctrl = getattr(facts, "ctrl", None)
            orig = int(ctrl[i][0]) if ctrl is not None and ctrl[i] is not None else 0
            # The stall alone: waits stay the scheduler's.
            control = {"stall": max(WG_WAIT_STALL_FLOOR, orig)}
        copy_user[i] = put(Row(user, control=control, ledger=ledger, attrs=attrs,
                               floor=control is not None and not verbatim), origin=i)
        if hooks.after_user is not None:
            hooks.after_user(i, text, put)
        if i in targets:
            copy[first].label = label_of(i)
    if tail_loop:
        for text, ledger, label in TAIL_ROWS:
            put(Row(text, control=dict(TAIL_CONTROL), ledger=ledger, label=label))
    for bi, tr in pending:
        text = copy[bi].sass
        m = LAST_HEX.search(text)
        copy[bi].sass = text[:m.start(1)] + disp(copy_first[tr] - bi) + text[m.end(1):]
    check_syscall_returns(facts, syscalls, copy, copy_first, copy_user, fail, R)
    rebaked = rebake_returns(facts, calls, copy, copy_first, copy_user, copy_pc0, fail, R)
    return CopyResult(copy=copy, copy_origin=copy_origin, copy_first=copy_first,
                      copy_user=copy_user, rebaked=rebaked, ret_bases=ret_bases)


# The copy's tail: as ptxas ends a function, a BRA to itself then a NOP, both unreachable.
# Without it the copy's last EXIT had no unconditional branch after it to anchor a ktime store
# block (driver._exit_block_anchor).
TAIL_LABEL = "st_tail"
TAIL_ROWS = ((f"BRA {signed_hex(0)}", f"BRA `({TAIL_LABEL})", TAIL_LABEL),
             ("NOP", None, None))
# Pinned: the scheduler fills neither, and no warp issues them.
TAIL_CONTROL = {"stall": 1, "yield": 0, "wr_barrier": 7, "rd_barrier": 7,
                "wait_mask": 0}


def jump_table_rows(jt, put, pending: List[Tuple[int, int]], row: int) -> None:
    """The jump-table seam: the copy's rows in place of the BRX at ``row``: where the guard is
    false a branch to the copy of the next row; per case but the last a compare and branch to
    that case head's copy; the last case is the branch left (the record proves completeness)."""
    Row = _row_cls()

    def branch(head: str, target: int) -> None:
        pending.append((put(Row(f"{head} 0x0",
                                ledger=f"{head} `({label_of(target)})")), target))

    g = jt.guard
    if g.kind == "never":
        put(Row("NOP"))  # @!PT BRX never branches
        return
    if g.kind == "P":
        branch(f"@{'' if g.negated else '!'}P{g.index} BRA", row + 1)
    p = jt.pred
    for e, t in jt.cases[:-1]:
        if jt.uniform:
            put(Row(f"UISETP.EQ.U32.AND UP{p}, UPT, {jt.reg}, 0x{e:x}, UPT"))
            branch(f"BRA.U UP{p},", t)
        else:
            put(Row(f"ISETP.EQ.U32.AND P{p}, PT, {jt.reg}, 0x{e:x}, PT"))
            branch(f"@P{p} BRA", t)
    branch("BRA", jt.cases[-1][1])


def check_syscall_returns(facts, syscalls: Dict[int, int], copy: list,
                          copy_first: Dict[int, int], copy_user: Dict[int, int],
                          fail, rowfmt: Optional[Callable[[int], str]] = None) -> None:
    """Every copied system call returns to the copy row right after it (its relabelled LEPC
    names that row; a CALL writes nothing, so nothing sits between)."""
    R = rowfmt or _row_ref
    for c, lep in sorted(syscalls.items()):
        if c not in copy_user or lep not in copy_user or c + 1 not in copy_first:
            raise fail(
                "call",
                f"the system call at {R(c)} ({facts.texts[c].strip()!r}), its "
                f"LEPC at {R(lep)} and its return {R(c + 1)} must all be in "
                f"the copy")
        k_call, k_lepc = copy_user[c], copy_user[lep]
        if copy_first[c + 1] != k_call + 1:
            raise fail(
                "call",
                f"the copy puts rows between the system call at {R(c)} and "
                f"its return row (emitter bug: a CALL records nothing)")
        m = LAST_HEX.search(copy[k_lepc].sass)
        if m is None or int(m.group(1), 16) != 16 * (k_call + 1 - k_lepc):
            raise fail(
                "call",
                f"the copied LEPC of {R(lep)} ({copy[k_lepc].sass!r}) does not "
                f"name the copy row after its copied CALL (emitter bug)")


def rebake_returns(facts, calls: Dict[int, int], copy: list,
                   copy_first: Dict[int, int], copy_user: Dict[int, int],
                   copy_pc0: int, fail,
                   rowfmt: Optional[Callable[[int], str]] = None
                   ) -> Dict[int, Tuple[int, int, int]]:
    """Point each copied CALL's return into the copy: its baking row gets the pc of the copy row
    after the copied CALL. -> {baking row's copy index: (compiler's immediate, copy's, CALL's
    copy index)}."""
    R = rowfmt or _row_ref
    out: Dict[int, Tuple[int, int, int]] = {}
    for c, b in sorted(calls.items()):
        if c not in copy_user or b not in copy_user or c + 1 not in copy_first:
            raise fail(
                "call",
                f"the CALL at {R(c)} ({facts.texts[c].strip()!r}), the {R(b)} "
                f"that bakes its return pc and its return {R(c + 1)} must all be "
                f"in the copy")
        k_call, k_bake = copy_user[c], copy_user[b]
        if copy_first[c + 1] != k_call + 1:
            raise fail(
                "call",
                f"the copy puts rows between the CALL at {R(c)} and its return "
                f"row (emitter bug: a CALL records nothing)")
        ret = copy_pc0 + 16 * (k_call + 1)
        row = copy[k_bake]
        m = _BAKED_IMM.search(row.sass)
        if m is None or int(m.group(1), 0) != int(facts.addrs[c]) + 16:
            raise fail(
                "call",
                f"{R(b)} ({facts.texts[b].strip()!r}) does not bake the return "
                f"pc 0x{int(facts.addrs[c]) + 16:x} of the CALL at {R(c)}")
        old = int(m.group(1), 0)
        row.sass = row.sass[:m.start(1)] + f"0x{ret:x}" + row.sass[m.end(1):]
        if row.ledger is not None:
            lm = _BAKED_IMM.search(row.ledger)
            row.ledger = row.ledger[:lm.start(1)] + f"0x{ret:x}" + row.ledger[lm.end(1):]
        if k_bake in out:
            raise fail("call", f"{R(b)} bakes the return pc of two CALLs")
        out[k_bake] = (old, ret, k_call)
    return out


def _runs(rows: Sequence) -> List[Tuple[int, int]]:
    """Maximal runs of rows sharing one control word (one op each)."""
    out, start = [], 0
    for k in range(1, len(rows) + 1):
        if k == len(rows) or rows[k].control != rows[start].control:
            out.append((start, k))
            start = k
    return out


def copy_origins(facts, got: "CopyResult") -> list:
    """The copy op's ``copy_origins`` (kernelbox recipe ``insert``: the input
    origin each inserted row copies, None for a row of ours): the copy row
    map every dual copy carries (KernelBox's ``COPYOF`` row attr)."""
    return [None if o is None else facts.origin(o) for o in got.copy_origin]


def recipe_ops(prologue: Sequence, copy: Sequence, *, orig_branch: int,
               copy_branch: int, facts, function: str, fail,
               copy_origins: Optional[list] = None,
               return_proof_origins: Optional[list] = None) -> List[dict]:
    """The recipe operations in application order: the copy first (appended), then the prologue
    before origin row 0, so the prologue's branch finds its target placed. Copy displacements
    are row distance times 16 (one op). The BRA.U to the original row 0 is anchored by origin
    and re-resolved by the edit lane; the BRA to the copy sits in the last prologue op, when
    the layout is final. ``copy_origins`` (:func:`copy_origins`) rides on the copy's op, and so
    does ``return_proof_origins``, the same map for the return-address proof alone (SASS Trace's,
    the reported case), which KernelBox never turns into COPYOF."""
    n_orig = len(facts.texts)
    target = f"cubin0:{function}"
    ops: List[dict] = []
    op = {"op": "insert", "end": True, "position": "before",
          "instructions": [r.sass for r in copy], "target": target}
    if any(r.attrs for r in copy):
        op["attrs"] = [r.attrs or "" for r in copy]
    if copy_origins is not None:
        # the copy row map (dualcopy.copy_origins): every dual copy's
        op["copy_origins"] = list(copy_origins)
    if return_proof_origins is not None:
        op["return_proof_origins"] = list(return_proof_origins)
    if any(r.control is not None for r in copy):
        # Pinned rows between SCHED rows in one op (recipe ``controls``).
        op["controls"] = [dict(r.control) if r.control is not None else None
                          for r in copy]
    _ptxas_desc(op, copy)
    ops.append(op)
    pruns = _runs(prologue)
    for k, (lo, hi) in enumerate(pruns):
        texts = []
        for j in range(lo, hi):
            r = prologue[j]
            t = r.sass
            if j == orig_branch:
                t = t.replace("__ORIG__", disp(hi - j))
            elif j == copy_branch:
                if k != len(pruns) - 1:
                    raise fail("form", "the branch to the copy must sit in the last "
                                       "prologue op (emitter bug)")
                t = t.replace("__COPY__", disp(hi - j + n_orig))
            texts.append(t)
        op = {"op": "insert", "origin": facts.origin(0), "position": "before",
              "instructions": texts, "target": target}
        if k == 0:
            op["expect"] = [_root_of(facts.texts[0])]
        ctrl = prologue[lo].control
        if ctrl is not None:
            op["control"] = dict(ctrl)
        _ptxas_desc(op, prologue[lo:hi])
        ops.append(op)
    return ops


def _ptxas_desc(op: dict, rows: Sequence) -> None:
    """The op's ``ptxas_desc`` (kernelbox recipe ``insert``): the rows of
    ours that ship ptxas's descriptor word on sm_80/sm_89 (``Row.ptxas_desc``,
    regplan.ptxas_desc_rows). Absent when no row does."""
    flags = [bool(getattr(r, "ptxas_desc", False)) for r in rows]
    if any(flags):
        op["ptxas_desc"] = flags
