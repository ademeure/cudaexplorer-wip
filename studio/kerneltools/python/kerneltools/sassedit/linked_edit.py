"""Edit one function inside a linked kernel, in place (KernelScope the reported case, step 2's in-place half).

A persistent megakernel's components are ``__noinline__`` device functions that a whole-program link
keeps inside its one kernel's ``.text`` section (``linked.functions``, layout ``whole-program``). A
real build's kernel holds about 194,000 rows. The whole-kernel text edit runs its fill and its checks
over every row, and it cannot resolve the components' returns, so this edit works on one function's
rows and leaves every other byte of the cubin as it was.

What the edit may do, so that the function keeps its size and its shape:

- A row may change its text (an operand, an immediate, an opcode) and its control span. A changed row
  may write only what the row it replaces wrote. A whole-program link lets each caller keep values in
  the registers its callee never writes, so a new write could overwrite a caller's value. Until
  interprocedural liveness lands (step 3), a row writes nothing its original did not.
- A row may move only within its straight-line run, the rows between two control rows or branch
  targets, so every path still runs the same rows.
- No row is added or deleted, and every control row (a branch, a call, a return, a convergence
  barrier, a collective, an LEPC, a USETMAXREG, a DEPBAR) and every baked return address keeps its
  text and its place. So the function's size, its control flow and its calls' return addresses stay
  as they were, and no other function moves. A size change needs the moved placement, the other half
  of step 2. A stack row (LDL, STL) keeps its text, since it may save or restore a caller's register,
  and a row a relocation patches at load neither moves nor changes.

How it is proven:

- The edited rows go through dehumanize-text against the whole kernel's dump, with every row outside
  the function as it was, so labels and origins read as in a whole-kernel edit.
- The scheduler of record fills the changed rows on the function's rows alone, as a program of their
  own. ptxas drains every scoreboard at a call boundary (fact 1), so no variable-latency
  dependency crosses one, and the check below keeps it so.
- A fixed-latency pair can cross a boundary, so the rows that issue fewer cycles after the function's
  entry or a return point (the row after a CALL, or a row a baked address names) than the scheduler of
  record's largest fixed-latency floor, and those that issue fewer cycles before a CALL or a RET, keep
  their words, at most waiting longer. The cycles are the input's stalls along each path.
- Every CALL and RET waits for every scoreboard that the rows before it may leave open, and a
  scoreboard the input may leave open at one is not touched.
- The scheduler of record's findings on the edited rows are the input's, dependency by dependency and
  no shorter, and its check finished.
- The kernel's ``.nv.info`` tables still hold (``rsi_core.nvinfo_tables``), and every byte of the cubin
  outside the function's rows is the input's, but the reuse bits of a stale .reuse flag: by the
  ruling of 2026-12-04 the edit clears those in the kernel and in any section a launch may run with it, each
  cleared word reads as the same row without its .reuse, and the reply names each by function and row.
"""
from __future__ import annotations

import io
import os
import re
from collections import deque
from pathlib import Path

from rsi_core import ctrl as _ctrl
from rsi_core import nvinfo_tables as _tables
from rsi_core import sass_text as _sass_text

from kerneltools.sassedit import common as _common
from kerneltools.sassedit import linked as _linked

#: rows that keep their text and their place: they shape the control flow, a call's return address, a
#: convergence barrier, a warp's register allocation or a scoreboard wait
CONTROL_ROOTS = frozenset({
    "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CALL", "CALLU", "CALLA", "RET", "RETU", "EXIT",
    "KILL", "BPT", "RTT", "PRET", "LONGJMP", "JCAL", "BREAK", "BSSY", "BSYNC", "BMOV", "WARPSYNC",
    "ENDCOLLECTIVE", "LEPC", "ULEPC", "RPCMOV", "R2B", "B2R", "USETMAXREG", "DEPBAR", "WARPGROUP"})
#: transfers this view does not follow: indirect ones, and JMP, whose target is absolute in the kernel
_INDIRECT_ROOTS = frozenset({"BRX", "BRXU", "JMX", "JMXU", "CALLU", "RETU", "JCAL", "LONGJMP", "JMP"})
_NO_FALL_THROUGH = frozenset({"BRA", "BRX", "BRXU", "JMX", "JMXU", "RET", "RETU", "EXIT", "KILL", "RTT"})
#: the only spellings that never fall through when unguarded and with no predicate operand (BRA.DIV and
#: BRA.U fall through when their condition does not hold)
_UNCONDITIONAL_OPS = frozenset({"BRA", "EXIT", "KILL", "RET.REL.NODEC", "RET.ABS.NODEC", "RET.REL", "RET.ABS"})
#: rows whose text keeps: a stack row may save or restore a register a caller keeps a value in
STACK_ROOTS = frozenset({"LDL", "STL", "ST"})   # (a generic ST may store into the frame)
_GUARD_RE = re.compile(r"^@!?U?P(?:[0-7]|T)\s+")
#: a predicate as the first operand (`RET.REL.NODEC P0, R6`, `BRA.U !UP0, 0x40`): a condition too
_PRED_OPERAND_RE = re.compile(r"^\S+\s+!?U?P(?:[0-7]|T)\s*(?:,|$)")
_HEX_RE = re.compile(r"(-?)0x([0-9a-fA-F]+)")
#: a baked return address: `MOV R6, 0x49d40`, `MOV32I R6, 0x...`, `IMAD.MOV.U32 R6, RZ, RZ, 0x...`
#: a literal moved into a register, uniform ones too: how ptxas bakes a return pc (baked_returns,
#: _returned_to)
_LITERAL_RE = re.compile(r"^(?:U?MOV|U?MOV32I|IMAD\.MOV\.U32)\s+(U?R\d+),\s*(?:U?RZ,\s*U?RZ,\s*)?"
                         r"(0x[0-9a-fA-F]+)\s*;?$")
#: the rows that give zero from zero inputs (a MUFU.EX2 of RZ gives 1, a LOP3 its LUT's bit)
_ZERO_ROOTS = frozenset({"IADD3", "VIADD", "IMAD", "HFMA2", "CS2R", "FADD", "FMUL", "FFMA"})
#: the loads whose value comes from memory, not from the registers they read (LDL: the stack, a holder)
_LOAD_ROOTS = frozenset({"LD", "LDG", "LDS", "LDC", "ULDC", "LDSM", "LDTM", "LDGSTS", "ATOM", "ATOMG", "ATOMS",
                         "RED", "LDGDEPBAR"})
#: the rows that move a value as it is, and so may carry a return address on (and IMAD.MOV)
_COPY_ROOTS = frozenset({"MOV", "MOV32I", "UMOV", "UMOV32I", "R2UR", "SEL", "USEL", "LDL", "STL", "BMOV"})
_ORIGIN_RE = re.compile(r"^\s*\[(0x[0-9a-fA-F]+|NEW)\]", re.I)


class FunctionEditRefused(ValueError):
    """An edit of a function inside a linked kernel that the in-place view cannot prove; ``code``
    names the rule. It is not a gate's refusal kind (``common.refusal``): the edit never ran."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _refuse(code, message):
    return FunctionEditRefused(code, message)


def resolve(cubin_bytes: bytes, function: str) -> _linked.Function:
    """The whole-program function ``function`` names (``linked.resolve``); refuses a kernel or a
    function with a section of its own, which the whole-kernel text edit already edits."""
    try:
        fn = _linked.resolve(cubin_bytes, function)
    except ValueError as e:
        raise _refuse("unknown_function", str(e)) from None
    if fn.layout != _linked.WHOLE_PROGRAM:
        raise _refuse("not_in_kernel", f"{function!r} is {fn.layout} {fn.symbol!r} with a .text section "
                                       f"of its own: edit it whole with the kernel text edit (kernel "
                                       f"{fn.section!r})")
    if fn.size <= 0 or fn.offset % 16 or fn.size % 16:
        raise _refuse("bad_symbol", f"{fn.symbol!r}: offset 0x{fn.offset:x} and size {fn.size} are not "
                                    f"whole rows")
    return fn


# ---------------------------------------------------------------------------------------------------
# the function's lines of a kernel's .hsass text


def _line_pcs(lines):
    """Each line's row pc: a row line's own, a label's the next row's, a comment's None (it belongs to
    nobody), and lines after the last row None."""
    pcs, pending = [None] * len(lines), []
    for i, line in enumerate(lines):
        s = line.strip()
        if _common.LABEL_RE.match(s):
            pending.append(i)
            continue
        m = _ORIGIN_RE.match(line)
        if m is None or m.group(1).upper() == "NEW":
            continue
        pc = int(m.group(1), 16)
        for k in pending:
            pcs[k] = pc
        pending = []
        pcs[i] = pc
    return pcs


def _function_span(lines, fn):
    """``(a, b)``: the lines of ``fn``'s rows and of the labels on them, ``lines[a:b]``."""
    pcs = _line_pcs(lines)
    lo, hi = fn.offset, fn.offset + fn.size
    inside = [i for i, pc in enumerate(pcs) if pc is not None and lo <= pc < hi]
    if not inside:
        raise _refuse("no_rows", f"the kernel's dump holds no row of {fn.symbol!r} "
                                 f"(0x{lo:x} to 0x{hi:x})")
    a, b = inside[0], inside[-1] + 1
    if any(pc is not None and not lo <= pc < hi for pc in pcs[a:b]):
        raise _refuse("no_rows", f"the kernel's dump interleaves {fn.symbol!r}'s rows with another's")
    return a, b


def function_text(kernel_text: str, fn) -> str:
    """The lines of ``kernel_text`` (a kernel's .hsass dump) that hold ``fn``'s rows and labels."""
    lines = kernel_text.splitlines()
    a, b = _function_span(lines, fn)
    return "\n".join(lines[a:b]) + "\n"


def dump_function_text(cubin, function: str, *, ctrl: bool = False):
    """``(text, info)``: function ``function``'s rows as editable .hsass text, with their kernel's pcs
    as origins, and the scope ``{kernel, function, symbol, layout, rows, offset, bytes}``."""
    from kerneltools.sassedit import textedit as _textedit
    fn = resolve(_read(cubin), function)
    text, info = _textedit.dump_kernel_text(cubin, kernel=fn.section, ctrl=ctrl)
    return function_text(text, fn), {**info, "scope": scope_of(fn)}


def scope_of(fn) -> dict:
    lo, hi = fn.rows
    return {"kernel": fn.section, "function": fn.name, "symbol": fn.symbol, "layout": fn.layout,
            "rows": [lo, hi], "offset": fn.offset, "bytes": fn.size}


def _read(cubin) -> bytes:
    """The bytes of the cubin at path ``cubin`` (the dump and the apply read it by path too)."""
    with open(cubin, "rb") as f:
        return f.read()


# ---------------------------------------------------------------------------------------------------
# the rows' control flow, on the scheduler's texts (row i at 16 * i, every target absolute)


def _split(text):
    """``(guarded, opcode, body)`` of one row's text."""
    t = (text or "").strip().rstrip(";").strip()
    m = _GUARD_RE.match(t)
    body = t[m.end():] if m else t
    op = body.split(None, 1)[0] if body else ""
    return bool(m) and not t.startswith("@PT"), op, body


def root_of(text) -> str:
    """The row's opcode root, and NOP for a control row that can never transfer (``@!PT RET``,
    ``CALL.REL !PT``), as each unit's classifier reads it (sass-isa test_raw_control_roots)."""
    root = _split(text)[1].split(".", 1)[0]
    return "NOP" if root in CONTROL_ROOTS and _sass_text.never_transfers(text, root) else root


#: the opcodes whose first operand, when a predicate, is their condition: every sm_100a schema variant that
#: leads with a predicate, less those that write it (ISETP, PLOP3, SHFL, ELECT, LDG, R2UR...)
_PRED_CONDITIONED = _NO_FALL_THROUGH | {"CALL", "BREAK", "BSSY", "BSYNC", "ENDCOLLECTIVE", "JMP", "NANOSLEEP",
                                        "PMTRIG", "WARPSYNC", "YIELD"}


def conditional(text) -> bool:
    """Does the row run only under a condition: an ``@P`` guard (not ``@PT``), or for a transfer a
    predicate as its first operand (an ISETP's first predicate is the one it writes)?"""
    guarded, _op, body = _split(text)
    return guarded or (root_of(text) in _PRED_CONDITIONED and bool(_PRED_OPERAND_RE.match(body)))


def falls_through(text) -> bool:
    """May control go on to the next row: anything but an unconditional transfer in a spelling that
    never falls through."""
    return (root_of(text) not in _NO_FALL_THROUGH or conditional(text)
            or _split(text)[1] not in _UNCONDITIONAL_OPS)


def _target(body):
    """The last literal of ``body`` as a signed int (a branch target), or None."""
    hexes = _HEX_RE.findall(body)
    if not hexes:
        return None
    sign, digits = hexes[-1]
    return -int(digits, 16) if sign else int(digits, 16)


def _index_of(pc, n):
    return pc // 16 if pc is not None and pc % 16 == 0 and 0 <= pc < 16 * n else None


def baked_returns(texts, base: int) -> dict:
    """``{bake row: return row}``: each MOV of a literal, guarded or not, that names a row of this
    function, with the function at ``base`` in its kernel. ptxas bakes a CALL's return address so, and
    the row it names is where the callee returns, an entry like the row after a CALL. A constant that
    only looks like one is read as one, which costs a window and a fixed row."""
    out = {}
    for i, t in enumerate(texts):
        m = _LITERAL_RE.match(_split(t)[2])
        if m:
            k = _index_of(int(m.group(2), 16) - base, len(texts))
            if k is not None:
                out[i] = k
    return out


def _flow(texts, returns=()):
    """``(succ, leaders)``: each row's successors, over-approximated, and the rows control may land on
    other than by falling through: row 0, branch targets, rows after control rows and ``returns`` (the
    rows callees return to; call_edges adds each CALL's edges to the baked rows its callee returns to).
    Raises for an indirect transfer, a JMP, or a branch, a collective label or a convergence target out of
    the function, which this view does not follow."""
    n = len(texts)
    succ = [set() for _ in range(n)]
    leaders = {0} | set(returns)
    collectives, labels, bssy = [], [], []
    for i, t in enumerate(texts):
        _guarded, op, body = _split(t)
        r = root_of(t)
        if r in _INDIRECT_ROOTS or (r == "RET" and not _RET_REG_RE.match(body)):
            # (a RET through RZ goes to its literal, not to a caller: a transfer this view cannot place,
            # and so does a RET in any form but through a register (RET.REL.NODEC Rn, guarded or not).
            # A RET through a register is read as a return to whoever set it: ptxas computes a jump
            # inside a function with BRX or JMX, refused here, its RET reads only the address a caller
            # passed or a CALL's baked MOV set, whose row is a return point with its CALL edges, it does
            # no arithmetic on a return address (an IADD3 on one, an LEPC into one), and it bakes each
            # CALL's own address ahead of it, so a later CALL's callee never reads an earlier bake)
            raise _refuse("indirect_branch", f"row {i} ({t.strip()!r}) is an indirect or absolute transfer, "
                                             f"which the in-place function view does not follow")
        if r == "BRA" or r == "BSSY" or (r == "WARPSYNC" and ".COLLECTIVE" in op):
            j = _index_of(_target(body), n)
            if j is None:
                raise _refuse("branch_out", f"row {i} ({t.strip()!r}) names a row out of the function")
            leaders.add(j)
            if r == "BSSY":
                bssy.append(j)
            else:
                succ[i].add(j)
            if r == "WARPSYNC":
                collectives.append(i)
                labels.append(j)
        if falls_through(t) and i + 1 < n:
            succ[i].add(i + 1)
        if r in CONTROL_ROOTS and i + 1 < n:
            leaders.add(i + 1)
    for i, t in enumerate(texts):
        r = root_of(t)
        if r == "ENDCOLLECTIVE":
            # back to its region's WARPSYNC.COLLECTIVE and on to that one's label: every region's,
            # which only adds paths
            succ[i].update(collectives)
            succ[i].update(labels)
            leaders.update(collectives)
        elif r == "BSYNC":
            succ[i].update(bssy)
    return succ, leaders


def _within(starts, edges, cost, limit):
    """Every row that ``starts`` reach along ``edges`` in fewer than ``limit`` cycles, ``starts``
    included: a step from row i to row j costs ``cost(i, j)``."""
    import heapq
    dist = {s: 0 for s in starts}
    heap = [(0, s) for s in starts]
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist[i]:
            continue
        for j in edges[i]:
            nd = d + cost(i, j)
            if nd < limit and nd < dist.get(j, limit):
                dist[j] = nd
                heapq.heappush(heap, (nd, j))
    return set(dist)


def return_points(texts, base: int) -> set:
    """The rows a callee returns to: each row after a CALL and each row a baked return address names."""
    n = len(texts)
    after = {i + 1 for i, t in enumerate(texts) if root_of(t) == "CALL" and i + 1 < n}
    return after | set(baked_returns(texts, base).values())


def boundary_rows(texts, succ, stalls, floor, returns=None):
    """The rows a fixed-latency pair may tie to code outside the function: those that issue fewer than
    ``floor`` cycles after the entry or a return point (``returns``; the rows after the CALLs when
    None), and those that issue fewer than ``floor`` cycles before a CALL or a RET. ``stalls[i]`` is
    the cycles row i waits before the next row issues. Every row a window counts is in it, so its stall
    can only grow: after a start, a row's cycles are the stalls of the rows from the start up to it;
    before a CALL or a RET, the stalls of the rows strictly between (a row's own stall, which an edit
    outside the window may shrink, never counts for it, nor does the CALL's or the RET's)."""
    n = len(texts)
    pred = [set() for _ in range(n)]
    for i, js in enumerate(succ):
        for j in js:
            pred[j].add(i)
    roots = [root_of(t) for t in texts]
    calls = [i for i, r in enumerate(roots) if r == "CALL"]
    rets = [i for i, r in enumerate(roots) if r == "RET"]
    if returns is None:
        returns = {c + 1 for c in calls if c + 1 < n}
    after = _within([0] + sorted(returns), succ, lambda i, j: stalls[i], floor)
    ends = set(calls + rets)
    before = _within(sorted(ends), pred, lambda i, j: 0 if i in ends else stalls[i], floor)
    return after | before


_DEPBAR_DRAIN_RE = re.compile(r"^DEPBAR\.LE\s+SB([0-5])\s*,\s*(?:0x0|0)\b")


def open_scoreboards(words, texts, succ, returns=()):
    """Per CALL and RET row: the scoreboards (a bit mask) that a path into it may leave set and that its
    own wait does not cover. A path starts at the entry or at a return point (``returns``) with none
    set: the caller and the callee drain every one at a call. A row's wait clears its mask's
    scoreboards before it issues, a ``DEPBAR.LE SBk, 0x0`` clears SBk, any other DEPBAR clears nothing,
    and a row's write and read scoreboards are set after it."""
    n = len(words)
    into = [None] * n
    starts = [0] + sorted(set(returns))
    for s in starts:
        into[s] = 0
    q = deque(starts)
    while q:
        i = q.popleft()
        w = words[i]
        out = into[i] & ~_ctrl.get(w, "wait")
        m = _DEPBAR_DRAIN_RE.match(_split(texts[i])[2])
        if m and not conditional(texts[i]):
            out &= ~(1 << int(m.group(1)))
        for field in ("wbar", "rbar"):
            sb = _ctrl.get(w, field)
            if sb != _ctrl.BARRIER_NONE:
                out |= 1 << sb
        for j in succ[i]:
            if into[j] is None or out & ~into[j]:
                into[j] = (into[j] or 0) | out
                q.append(j)
    found = {}
    for i, t in enumerate(texts):
        if root_of(t) in ("CALL", "RET") and into[i] is not None:
            found[i] = into[i] & ~_ctrl.get(words[i], "wait")
    return found


def straight_runs(texts, leaders):
    """Each row's straight-line run: the runs start at a leader and end at a control row."""
    run, k = [], 0
    for i, t in enumerate(texts):
        if i in leaders and i:
            k += 1
        run.append(k)
        if root_of(t) in CONTROL_ROOTS:
            k += 1
    return run


# ---------------------------------------------------------------------------------------------------
# the edit


def _text_offset(data: bytes, section: str) -> int:
    from elftools.elf.elffile import ELFFile
    elf = ELFFile(io.BytesIO(data))
    sec = elf.get_section_by_name(".text." + section)
    if sec is None:
        raise _refuse("bad_symbol", f"the cubin has no .text.{section}")
    return sec["sh_offset"]


def _row_texts(lines):
    """``{pc: normalized SASS}`` of the row lines among ``lines``."""
    out = {}
    for line in lines:
        m = _common.HUMAN_INSN_RE.match(line)
        if m is not None and m.group("origin").upper() != "NEW":
            out[int(m.group("origin"), 16)] = _common.sass_key(m.group("sass"))
    return out


def _kept_lines(edited_function_text: str):
    """``[(k, line)]``: the lines of ``edited_function_text`` that the splice keeps, each with its line
    number ``k`` in that text, counted from 1 as text.py counts a file's lines. The splice drops a
    ``# base_sha256:`` line, and every label after the text's last row, which names no row of the text (a
    window of rows can end with the next function's label, which the kernel's own lines keep)."""
    kept = [(k, ln) for k, ln in enumerate(edited_function_text.splitlines(), 1)
            if not re.match(r"^\s*#\s*base_sha256:", ln)]
    rows_at = [i for i, (_k, ln) in enumerate(kept) if _ORIGIN_RE.match(ln)]
    if rows_at:
        kept = kept[:rows_at[-1] + 1] + [(k, ln) for k, ln in kept[rows_at[-1] + 1:]
                                         if not _common.LABEL_RE.match(ln.strip())]
    return kept


def _splice_text(kernel_text: str, fn, edited_function_text: str):
    """The kernel's text with ``fn``'s lines replaced by the edited ones. Refuses an origin outside
    the function, a [NEW] row, a deleted one and a control row whose text changed. A refusal that names a
    line names the line of ``edited_function_text`` that holds the row."""
    lines = kernel_text.splitlines()
    a, b = _function_span(lines, fn)
    lo, hi = fn.offset, fn.offset + fn.size
    pristine = _row_texts(lines[a:b])
    kept = _kept_lines(edited_function_text)
    new_lines = [ln for _k, ln in kept]
    edited = _row_texts(new_lines)
    seen = []
    for k, line in kept:
        m = _ORIGIN_RE.match(line)
        if m is None:
            continue
        if m.group(1).upper() == "NEW":
            raise _refuse("size_change", f"line {k} adds a row ([NEW]): the in-place edit keeps the "
                                         f"function's size, and a grown function needs the moved "
                                         f"placement (#5097 step 2)")
        pc = int(m.group(1), 16)
        if not lo <= pc < hi or pc not in pristine:
            raise _refuse("outside_function", f"line {k} names row [0x{pc:x}], which is not a row of "
                                              f"{fn.symbol!r} (0x{lo:x} to 0x{hi:x})")
        if root_of(pristine[pc]) in CONTROL_ROOTS and edited.get(pc) != pristine[pc]:
            raise _refuse("control_changed", f"line {k} changes control row [0x{pc:x}] "
                                             f"({pristine[pc]!r}): control rows keep their text in the "
                                             f"in-place edit")
        seen.append(pc)
    if len(seen) != len(set(seen)):
        dup = sorted({pc for pc in seen if seen.count(pc) > 1})
        raise _refuse("duplicate_row", "the text names a row twice: " + ", ".join("[0x%x]" % p for p in dup))
    missing = sorted(set(pristine) - set(seen))
    if missing:
        raise _refuse("size_change", "the text deletes row(s) " + ", ".join("[0x%x]" % p for p in missing[:8])
                      + ": the in-place edit keeps the function's size (#5097 step 2)")
    return "\n".join(lines[:a] + new_lines + lines[b:]) + "\n"


def _name_the_persons_lines(exc, path: str, kernel_text: str, fn, edited_function_text: str):
    """Rewrite ``exc``, a refusal of the spliced kernel's text at ``path``, so that its location
    ``path:N:`` names the line of ``edited_function_text`` that the spliced line N came from. The person
    edits the function's text, and the SASS pane puts that number on the draft's gutter. It rewrites
    the first ``path:N:`` that starts a line of the message, after at most the failed step's words and
    "error: ". That is where every line refusal of text.py puts its location, and the person's line that
    such a refusal quotes comes after it, in quotes. A line outside the function names no line. It can only
    be a label that the text shares with a later line of the kernel, and then the refusal says that the
    kernel already defines it."""
    path = str(Path(path))      # as dehumanize-text names it
    a = _function_span(kernel_text.splitlines(), fn)[0]
    kept = _kept_lines(edited_function_text)

    def persons(m):
        lead, n = m.group(1), int(m.group(2)) - a - 1
        if 0 <= n < len(kept):
            return f"{lead}{path}:{kept[n][0]}:{m.group(3) or ''}"
        if m.group(3):
            return f"{lead}{path}:{m.group(3)} (the kernel already defines it outside this function)"
        return f"{lead}{path}:"
    at = (r"^((?:workflow step 'dehumanize-text' failed: )?(?:error: )?)" + re.escape(path)
          + r":(\d+):( duplicate label '[^'\n]*')?")
    words = re.sub(at, persons, str(exc), count=1, flags=re.M)
    if words != str(exc):
        exc.args = (words,)


def textedit_function(cubin, function: str, edited_text: str, *, ctrl_mode: str = "auto", sched=None,
                      sched_default=None, floor: int | None = None):
    """``(patched bytes, info)``: ``edited_text`` (``function``'s rows, as ``dump_function_text`` gives
    them) applied in place. Refuses with ``FunctionEditRefused`` (``code`` names the rule) or the
    pipeline's own ValueError; writes nothing (the caller owns the oracle-gated write). ``floor``: the
    fixed-latency floor, in cycles, the boundary windows cover (default: the scheduler of record's
    largest for the cubin's arch, sched.largest_fixed_floor)."""
    from kerneltools.sassedit import attrs as _attrs
    from kerneltools.sassedit import edit_cli as _edit_cli
    from kerneltools.sassedit import jsonl as _jsonl
    from kerneltools.sassedit import sched as _sched
    from kerneltools.sassedit import textedit as _textedit
    from kerneltools.sassedit import tools as _tools

    if ctrl_mode not in _textedit.CTRL_MODES:
        raise ValueError("ctrl_mode %r is not one of %s" % (ctrl_mode, "/".join(_textedit.CTRL_MODES)))
    data = _read(cubin)
    fn = resolve(data, function)
    sm = _tools._sm_from_cubin(Path(cubin))
    choice = _sched.resolve_mode(sched, globals_=[sched_default] if sched_default else ())
    why = _sched.lowering_refusal(choice.sched, sm)
    if why:
        raise _common.refusal("sched", why)
    lo, hi = fn.rows
    with _textedit._scratch("kbox_fnedit_") as td:
        dumpdir = os.path.join(td, "dump")
        _edit_cli._run_workflow(["dump", cubin, dumpdir])
        row = _edit_cli._resize_pick_kernel(dumpdir, fn.section)
        src = os.path.join(dumpdir, row["sass"])
        with open(os.path.join(dumpdir, row["human_sass"])) as f:
            kernel_text = f.read()
        full = _splice_text(kernel_text, fn, edited_text)
        edited_path = os.path.join(td, "edited.hsass")
        with open(edited_path, "w") as f:
            f.write(full)
        new_jsonl = os.path.join(td, "new.sass.jsonl")
        ctrl_report_path = os.path.join(td, "ctrl_report.json")
        try:
            _edit_cli._run_workflow(["dehumanize-text", edited_path, src, new_jsonl, "--ctrl-mode", ctrl_mode,
                                     "--report", ctrl_report_path]
                                    + (["--labels"] if row.get("labels") else []))
        except ValueError as e:
            _name_the_persons_lines(e, edited_path, kernel_text, fn, edited_text)
            raise
        _textedit.check_barrier_allocation(cubin, row["kernel"], edited_text)
        before, borigins = _jsonl._read_text_program_with_meta(Path(src))[:2]
        words, origins, attrs = _jsonl._read_text_program_with_meta(Path(new_jsonl))[:3]
        controls = _textedit._control_info(ctrl_report_path)
    # Only this function's text can change. Manual mode pins even the surrounding kernel.
    controls["pinned_rows"] = [r - lo for r in controls["pinned_rows"] if lo <= r < hi]
    if len(words) != len(before):
        raise _refuse("size_change", f"the kernel went from {len(before)} rows to {len(words)}")
    # every row outside the function is the input's, word for word
    outside = [i for i in range(len(words)) if not lo <= i < hi
               and (words[i] != before[i] or int(origins[i], 0) != 16 * i)]
    if outside:
        raise _refuse("changed_outside", f"{len(outside)} row(s) outside {fn.symbol!r} changed, the first "
                                         f"row {outside[0]} (0x{16 * outside[0]:x})")
    fb, fw = list(before[lo:hi]), list(words[lo:hi])
    forg = [int(o, 0) - fn.offset for o in origins[lo:hi]]
    fattrs = list(attrs[lo:hi])
    n = hi - lo
    btexts = _sched.decode_texts(fb, sm)
    returns = return_points(btexts, fn.offset)
    succ, leaders = _flow(btexts, returns)
    runs = straight_runs(btexts, leaders)
    # control rows and baked return addresses keep their place and their text; other rows stay in their
    # straight-line run
    fixed = {i for i, t in enumerate(btexts) if root_of(t) in CONTROL_ROOTS} | set(baked_returns(btexts, fn.offset))
    for p, o in enumerate(forg):
        q = o // 16
        if q in fixed and q != p:
            raise _refuse("control_moved", f"control row [0x{fn.offset + o:x}] ({btexts[q].strip()!r}) moved: "
                                           f"control rows and baked return addresses keep their place")
        if runs[q] != runs[p]:
            raise _refuse("left_its_run", f"row [0x{fn.offset + o:x}] moved out of its straight-line run "
                                          f"(past a control row or a branch target)")
    ftexts = _sched.decode_texts(fw, sm)
    if "<no-variant>" in ftexts or "<no-variant>" in btexts:
        raise _refuse("undecoded", "a row of the function did not decode with the cubin's schema")
    changed = [p for p in range(n) if ftexts[p] != btexts[forg[p] // 16]]
    for p in changed:
        q = forg[p] // 16
        if q in fixed or root_of(ftexts[p]) in CONTROL_ROOTS:
            raise _refuse("control_changed", f"row [0x{fn.offset + forg[p]:x}] changes a control row or a "
                                             f"baked return address ({btexts[q].strip()!r} -> "
                                             f"{ftexts[p].strip()!r})")
        if root_of(btexts[q]) in STACK_ROOTS or root_of(ftexts[p]) in STACK_ROOTS:
            raise _refuse("stack_row", f"row [0x{fn.offset + forg[p]:x}] changes a stack row "
                                       f"({btexts[q].strip()!r} -> {ftexts[p].strip()!r}): it may save or "
                                       f"restore a register a caller keeps a value in")
    if floor is None:
        floor = _sched.largest_fixed_floor(_sched._sched_arch_for_sm(sm))
    if floor is None:
        raise _refuse("window_short", "the scheduler of record's fixed-latency floors for this arch cannot be "
                                      "read, so the boundary windows cannot be sized")
    _check_relocations(data, fn, fw, fb, forg)
    rw = _sched.row_rw(_sched._sched_arch_for_sm(sm))
    _check_writes(changed, ftexts, btexts, forg, fn, rw)
    clobbers = {}
    seeds = callee_seeds(data, fn, btexts, before, sm, rw, clobbers)
    call_edges(btexts, succ, fn.offset, seeds, rw)
    holders = return_holders(btexts, succ, rw, fn.offset, seeds)
    _check_clobbers(holders, clobbers, fn.symbol)
    _check_computed_returns(btexts, succ, rw, fn.offset, seeds, fn.symbol)
    _check_own_landings(btexts, succ, rw, fn.offset, fn.size, fn.symbol)
    _check_ret_bases(btexts, fn.offset, fn.symbol)
    _check_return_registers(changed, ftexts, btexts, holders, forg, fn, rw)
    _check_order(ftexts, forg, runs, fn, rw)
    # the scheduler of record fills the changed rows on the function's rows alone, its calls and returns
    # read as rows that fall through and end the program (scheduler_view)
    view = _view_words(btexts, sm)
    vb, vw = view(fb), view(fw)
    pending = [p for p, a in enumerate(fattrs) if _attrs._attrs_have_sched_pending(a)]
    tier = None
    if pending:
        explicit = frozenset(p for p, a in enumerate(fattrs) if _attrs._attrs_have_pin(a))
        rel = ["0x%x" % o for o in forg]
        # a text edit of one function (textedit_cubin's function=) asks for the kept-words record
        vw, tier = _sched.reschedule_pending_rows(
            vw, pending, sm=sm, label=fn.name, explicit_rows=explicit, origins=rel, mode=choice.mode,
            reference_words=vb, pristine_words=vb, kept_words=True)
    _check_schedule(vw, vb, forg, sm, fn, _sched)
    written = fw
    fw = [(w & ~_ctrl.CTRL_MASK) | (v & _ctrl.CTRL_MASK) for w, v in zip(fw, vw)]
    # the boundaries: the windows keep their words, at most waiting longer, and every CALL and RET
    # waits for what it waited for
    keep = boundary_rows(btexts, succ, [_ctrl.get(w, "stall") for w in fb], floor, returns)
    touched = sorted(p for p in keep if forg[p] != 16 * p or not waits_longer(fw[p], fb[p]))
    if touched:
        p = touched[0]
        raise _refuse("boundary_window", f"{len(touched)} row(s) within {floor} cycles of the function's entry, "
                                         f"a return point, a CALL or a RET would change, the first "
                                         f"[0x{fn.offset + 16 * p:x}] ({btexts[p].strip()!r}, "
                                         f"{_ctrl.span(fb[p])} -> {_ctrl.span(fw[p])}): a fixed-latency pair "
                                         f"may tie it to code outside the function, so it may only wait longer")
    _check_scoreboards(fw, fb, forg, btexts, succ, returns, changed, fn)
    # the stale .reuse flags of the kernel section, the function's own and those outside it, then those of
    # every other section a launch may run with it
    fw, outside, reuse_note = _clear_stale_reuse(before, fw, fb, forg, attrs, fn, sm)
    from kerneltools.sassedit import cubin as _cubin
    shipped = list(before[:lo]) + list(fw) + list(before[hi:])
    for r, w in outside.items():
        shipped[r] = w
    cleared = {fn.section: (outside, reuse_note)} if reuse_note else {}
    cleared.update(_cubin.clear_connected_reuse(data, {fn.section: shipped}, sm))
    patched = _splice_bytes(data, fn, fw)
    for name, (new, _note) in cleared.items():
        patched = _splice_rows(patched, name, new)
    rows = list(range(0, 16 * len(before), 16))
    for p, o in enumerate(forg):
        rows[lo + p] = fn.offset + o
    ct = _cubin.CubinText(data)
    tables = {name: list(range(0, 16 * len(ct.instructions(name)), 16)) for name in cleared}
    problems = _tables.check_cubin(data, patched, {**tables, fn.section: rows})
    if problems:
        raise _refuse("nvinfo", "the kernel's .nv.info tables would not hold: " + "; ".join(problems[:3]))
    moved = sum(1 for p, o in enumerate(forg) if o != 16 * p)
    ctrl_rows = [p for p in range(n) if (fw[p] & _ctrl.CTRL_MASK) != (fb[forg[p] // 16] & _ctrl.CTRL_MASK)]
    info = {
        "kernel": fn.section, "function": fn.name, "symbol": fn.symbol,
        "scope": {**scope_of(fn), "placement": "in_place",
                  "range": [fn.offset, fn.offset + fn.size], "changed_outside": [],
                  # the words outside the function whose stale .reuse flags the edit cleared, nothing else of them
                  "reuse_cleared_outside": [{"kernel": name, "row": r}
                                            for name, (new, _note) in sorted(cleared.items())
                                            for r in sorted(new)]},
        "n_before": n, "n_after": n, "added": 0, "changed": len(changed), "deleted": 0,
        **controls, "retargeted_branches": 0, "reordered_rows": moved,
        "scheduling": "sass_sched" if pending else "control-preserved",
        "scheduled_rows": len(pending), "sched_tier": tier,
        "ctrl_words_rewritten": len(ctrl_rows),
        "ctrl_rewritten_rows": [{"row": p, "pc": fn.offset + 16 * p,
                                 "before": _ctrl.span(fb[forg[p] // 16]), "after": _ctrl.span(fw[p])}
                                for p in ctrl_rows],
        "boundary": {"floor_cycles": floor, "rows_kept": len(keep)},
        "pinned_rows_changed": _textedit._changed_pins(controls["pinned_rows"], written, fw),
        "sched": _sched.edit_report(choice, {"reuse_cleared": [_name_functions(data, note) for _new, note in (
            cleared[name] for name in sorted(cleared))]} if cleared else {}),
        "line_table": "kept: a row moved within its run keeps the line of the place it moved to",
        "mercury": "kept: the .nv.capmerc text describes the input, as after any .text edit",
    }
    return patched, info


def check_function(cubin, function: str, edited_text: str, *, ctrl_mode: str = "auto", sched=None,
                   sched_default=None, floor: int | None = None) -> dict:
    """The check of an in-place edit of one function: the apply less its write. It runs
    ``textedit_function``, then judges the bytes as the apply's write does (``edit_cli.gated_write``: the
    register budget, the suspension rule and the oracle gate on a file), keeps nothing and drops the
    bytes, so it refuses what the apply refuses. Returns ``info`` with ``check``, whose ``gate.verdict`` is
    ``ok``, ``refuse`` (``code`` names the rule, ``fix`` gives its words) or ``unavailable``, when the trial
    could not finish, as for the whole-kernel check's trial (``textedit._check_fill``). ``info`` is the
    apply's when it finished, so a refusal before that carries no counts."""
    from rsi_core import nvdisasm as _nvd
    from rsi_core import serve_mode
    from kerneltools.sassedit import edit_cli as _edit_cli
    from kerneltools.sassedit import regbudget as _regbudget
    from kerneltools.sassedit import session as _session
    from kerneltools.sassedit import suspension as _suspension
    from kerneltools.sassedit import textedit as _textedit
    info = {}
    # read here, in the caller's scope, which is the apply's: where the apply's gate keeps listings, a failed
    # read of nvdisasm's identity refuses it, and the scope below keeps none
    strict_identity = _nvd.cache_on()

    def refused(code, why):
        # the fix is the refusal without the "refused: " every reader puts before a fix (_check_fill)
        fix = why[len("refused: "):] if why.startswith("refused: ") else why
        return dict(info, check={"ok": True, "gate": {"verdict": "refuse", "code": code, "fix": fix,
                                                       "hazards": [fix]}})

    def unfinished(why):
        return dict(info, check={"ok": True, "fill": {"ok": False, "refused": False, "error": why},
                                 "gate": {"verdict": "unavailable", "error": _textedit._TRIAL_UNFINISHED + why}})

    # as the whole-kernel check's trial apply (textedit._check_fill): nothing is recorded or memoised
    with _session.bound(_session.current()), \
            serve_mode.request_scope(True, memory=serve_mode.memo_in_ram()):
        try:
            patched, info = textedit_function(cubin, function, edited_text, ctrl_mode=ctrl_mode, sched=sched,
                                              sched_default=sched_default, floor=floor)
        except FunctionEditRefused as e:
            return refused(e.code, str(e))
        except ValueError as e:
            if getattr(e, "_kbox_workspace_lost", False):
                raise           # textedit_cubin runs the check once more, as it runs the apply
            if not _textedit._trial_refuses(e):
                return unfinished(str(e))
            return refused(getattr(e, "kind", None) or "sched", str(e))
        # the write's judgements, in gated_write's order (edit_cli.gated_write, verdict.write_cubin)
        base = _read(cubin)
        try:
            _regbudget.check_cubin(patched, base, grow=False)
        except ValueError as e:
            return refused(getattr(e, "kind", None) or "registers", str(e))
        try:
            _suspension.check_cubin(base, patched, "the check of %s" % info["symbol"])
        except ValueError as e:
            return refused(getattr(e, "kind", None) or "sched", str(e))
        with _textedit._scratch("kbox_fncheck_") as td:
            # by file, as the write's gate reads it
            bad = _edit_cli.oracle_gate_bytes(patched, dir=td, strict_identity=strict_identity)
        if isinstance(bad, _edit_cli.GateNotRun):
            return unfinished(str(bad))
        if bad:
            return refused("oracle", str(bad))
    return dict(info, check={"ok": True, "gate": {"verdict": "ok"}})


def waits_longer(new: int, old: int) -> bool:
    """``new`` is ``old``, at most with a longer stall or more scoreboard waits: it issues no earlier."""
    return not (new ^ old) & ~_ctrl.CTRL_MASK and _ctrl.only_waits_longer(new >> 64, old >> 64)


def _view_words(texts, sm):
    """``view(words)``: the words the scheduler of record reads for the function's rows. A CALL becomes
    a NOP and a RET an EXIT, each with the row's control word: the callee and the caller are outside the
    program, ptxas drains every scoreboard at both (open_scoreboards keeps it so), and the boundary
    windows keep the fixed-latency pairs that cross them. Read as calls, they would let control land
    on any row (sass_sched CFG.md, unknown_transfers) and tie rows no path ties."""
    from kerneltools.sassedit import asm as _asm
    from kerneltools.sassedit import session as _session
    with _session.material(sm):
        nop = _asm._assemble_sass_word_quiet("NOP")
        exit_ = _asm._assemble_sass_word_quiet("EXIT")
    stand_in = {"CALL": nop, "RET": exit_}
    roots = [root_of(t) for t in texts]
    for i, (t, r) in enumerate(zip(texts, roots)):
        if r == "RET" and falls_through(t):
            # an EXIT in its place would end the path its condition lets fall through
            raise _refuse("guarded_ret", f"row {i} ({t.strip()!r}) is a conditional RET, which the in-place "
                                         f"function view does not read yet")

    def view(words):
        return [(stand_in[r] & ~_ctrl.CTRL_MASK) | (w & _ctrl.CTRL_MASK) if r in stand_in else w
                for w, r in zip(words, roots)]
    return view


def _sbs(mask):
    return ", ".join("SB%d" % b for b in range(6) if mask >> b & 1)


def _check_scoreboards(fw, fb, forg, texts, succ, returns, changed, fn):
    """Every CALL and RET waits for every scoreboard a path into it may leave open, as in the input. A
    scoreboard the input itself may leave open at one (``held``: a store's, or a wait this walk cannot
    read) is read as possibly in flight, so no row the edit changes, and no control word it rewrites,
    may set it, and none may wait for it less."""
    was = open_scoreboards(fb, texts, succ, returns)
    now = open_scoreboards(fw, texts, succ, returns)
    for p, mask in sorted(now.items()):
        extra = mask & ~was.get(p, 0)
        if extra:
            raise _refuse("open_scoreboard", f"[0x{fn.offset + 16 * p:x}] ({texts[p].strip()!r}) would issue "
                                             f"with scoreboard(s) {_sbs(extra)} still open: a call boundary "
                                             f"must wait for every one")
    held = 0
    for mask in was.values():
        held |= mask
    if not held:
        return
    edited = set(changed)
    for p, w in enumerate(fw):
        old = fb[forg[p] // 16]
        if p not in edited and forg[p] == 16 * p and w == old:
            continue
        sets = {_ctrl.get(w, f) for f in ("wbar", "rbar")} - {_ctrl.BARRIER_NONE}
        olds = {_ctrl.get(old, f) for f in ("wbar", "rbar")} - {_ctrl.BARRIER_NONE}
        # a changed or moved row's scoreboards are new where they now run; a row in its place only adds
        moved = forg[p] != 16 * p
        touched = sum(1 << b for b in (sets if p in edited or moved else sets - olds)) & held
        dropped = _ctrl.get(old, "wait") & ~_ctrl.get(w, "wait") & held
        if touched or dropped:
            raise _refuse("open_scoreboard", f"[0x{fn.offset + forg[p]:x}] changes {_sbs(touched | dropped)}, which "
                                             f"the input may leave open at a CALL or a RET of the function")


def _check_relocations(data, fn, fw, fb, forg):
    """No row a relocation patches at load (a global's address, R_CUDA_ABS32_LO and _HI) may move or
    change: the driver would patch the row now in its place."""
    import io as _io
    from elftools.elf.elffile import ELFFile
    from elftools.elf.relocation import RelocationSection
    elf = ELFFile(_io.BytesIO(data))
    text = ".text." + fn.section
    index = next(i for i, sec in enumerate(elf.iter_sections()) if sec.name == text)
    at = set()
    for sec in elf.iter_sections():
        if isinstance(sec, RelocationSection) and sec["sh_info"] == index:
            at.update(r["r_offset"] for r in sec.iter_relocations())
        elif (sec.name.endswith(text) and "rel" in sec.name[:len(sec.name) - len(text)]
              and ".nv.merc." not in sec.name and sec["sh_size"] > 0):
            # a relocation table of a kind pyelftools does not read: its rows are unknown
            raise _refuse("relocated_row", f"{sec.name} patches the kernel's text at load in a form this check "
                                           f"cannot read")
    if not at:
        return
    for p, w in enumerate(fw):
        pc = fn.offset + 16 * p
        moved = forg[p] != 16 * p or (w & ~_ctrl.CTRL_MASK) != (fb[p] & ~_ctrl.CTRL_MASK)
        if moved and (any(pc <= o < pc + 16 for o in at) or any(fn.offset + forg[p] <= o < fn.offset + forg[p] + 16
                                                                for o in at)):
            raise _refuse("relocated_row", f"[0x{pc:x}] moves or changes a row a relocation patches at load")


_RET_REG_RE = re.compile(r"^RET\S*\s+(?:!?U?P[0-7T],\s*)?(U?R\d+)\b")


#: a changed row's writes when the R/W model cannot read it: it may write anything
EVERY = "*"
#: a holder that stands for the stack: an LDL reloaded the address from it
STACK = "[stack]"
_NAMED_RE = re.compile(r"\b(U?R\d+|U?P[0-6])\b")
#: how far past a register a row the R/W model cannot read may reach (a 256-bit load's eight)
_UNREAD_SPAN = 8


def _pair(reg: str) -> set:
    """A return address's register and the one above it (RET.REL reads the pair, R or UR)."""
    kind = reg.rstrip("0123456789")
    return {reg, "%s%d" % (kind, int(reg[len(kind):]) + 1)}


def _named(text) -> set:
    """Every register a row names, each R or UR register widened to the ``_UNREAD_SPAN`` it may reach,
    and the predicates P0-P6 (UP0-UP6) when it names their bank, PR (UPR), as R2P and P2R do."""
    out = set()
    for bank in re.findall(r"\b(U?)PR\b", text or ""):
        out |= {"%sP%d" % (bank, k) for k in range(7)}
    for name in _NAMED_RE.findall(text or ""):
        if name[0] == "P" or name.startswith("UP"):
            out.add(name)
        else:
            kind, n = name.rstrip("0123456789"), int(name.lstrip("UR"))
            out |= {"%s%d" % (kind, n + k) for k in range(_UNREAD_SPAN)}
    return out


def _destination(body) -> set:
    """The registers a row surely writes: the first it names, and the rest of its pair or quad when
    its opcode says the width (``.64``, ``.128``, IMAD.WIDE, CS2R but CS2R.32). A ``.256`` row counts
    one quad, since its 256 bits may be two quads it names apart (LDG.E.ENL2.256 R8, R4)."""
    # (a leading predicate destination is skipped: LDG.E P0, R6 and SHFL.IDX PT, R6 write R6)
    m = re.match(r"^(\S+)\s+(?:!?U?P(?:[0-7]|T)\s*,\s*)*(U?R)(\d+)\b", body)
    if not m:
        return set()
    op, kind, n = m.group(1), m.group(2), int(m.group(3))
    mods = op.split(".")
    width = (4 if "256" in mods or "128" in mods else
             2 if "64" in mods or op.startswith("IMAD.WIDE") or (mods[0] == "CS2R" and "32" not in mods)
             else 1)
    return {"%s%d" % (kind, n + k) for k in range(width)}


def return_holders(texts, succ, rw, base: int = 0, call_seeds=None, rets: bool = True,
                   sp: bool = True) -> list:
    """For each row, what may hold a return address just after it, walking back from where one is read:
    each RET reads its own (its register and the next: ptxas sets the next to 0 just before the RET),
    and each CALL its callee's: ``call_seeds[row]`` when given (what the callee reads of it at its entry,
    callee_seeds), else the pair of that CALL's baked return address. ``rw(text)``
    is ``(reads, writes)`` of a row, or None. A row that writes a holder hands the address to everything
    it reads (a copy in any form, a uniform register, the guard), and a guarded row keeps the holder too,
    since its guard may skip it. An LDL that writes a holder hands it to the stack, and an STL reached
    while the stack holds it hands it to what the STL stores. A row the R/W model cannot read is taken
    to read and write every register it names, each R register as far as a 256-bit access reaches, and
    keeps what it may write. A CALL hands back what holds after it, since the callee keeps the caller's
    address. The walk joins over every path."""
    n = len(texts)
    pred = [set() for _ in range(n)]
    for i, js in enumerate(succ):
        for j in js:
            pred[j].add(i)
    calls = {i for i, t in enumerate(texts) if root_of(t) == "CALL"}
    seeds = {c: set() for c in calls}
    for b, k in baked_returns(texts, base).items():
        m = re.match(r"^\S+\s+(U?R\d+)", _split(texts[b])[2])
        if not m:
            continue
        # the CALL this address returns from; one whose CALL cannot be told seeds every CALL
        for c in ([k - 1] if k - 1 in calls else sorted(calls)):
            seeds[c] |= _pair(m.group(1))
    for c, held in (call_seeds or {}).items():
        # what the callee itself reads at its entry, when known, rather than the baked pair: ptxas's
        # callees set the pair's upper register themselves before they return
        seeds[c] = set(held)
    after = [set() for _ in range(n)]
    before = [None] * n

    def into(i):
        held = set(after[i])
        body = _split(texts[i])[2]
        r = root_of(texts[i])
        m = _RET_REG_RE.match(body) if r == "RET" else None   # (a RET that can never transfer is a NOP)
        if r == "RET" and not rets:   # (call_edges: what one CALL's callee reads, alone)
            return held if conditional(texts[i]) else set()
        if m:
            # a conditional RET also falls through, where what holds an address for a later RET still does
            return held | _pair(m.group(1)) if conditional(texts[i]) else _pair(m.group(1))
        if r == "RET":   # a return this walk cannot read the register of (_flow refuses it first)
            return held | {EVERY}
        if r == "CALL":
            return held | seeds.get(i, set())
        got = rw(texts[i])
        if got is None:
            named = _named(body) | _named(texts[i][:len(texts[i]) - len(body)])
            if r in ("STL", "ST") and STACK in held:
                return held | named
            if not named & held:
                return held
            return held | named | ({STACK} if r == "LDL" else set())
        reads, writes = set(got[0]), set(got[1])
        if r in ("STL", "ST") and STACK in held:
            return held | reads
        hit = writes & held
        if "R1" not in _destination(body):   # (R1, held everywhere, counts only when a row names it)
            hit.discard("R1")
        if not hit:
            return held
        sure = hit & _destination(body)
        if not sure and r in _LOAD_ROOTS:
            # a load the model lists wider than it names (LD.E R18 as R18 to R21): what it may write
            # comes from memory, so its address registers carry nothing on
            return held
        if not conditional(texts[i]):
            # only the registers the row names are surely written: the model may list more (LD.E R6 as
            # R6 to R9), and a holder a row only may write stays held, its reads joined
            held -= sure
        held |= reads
        if r == "LDL":
            held.add(STACK)
        return held

    work = deque(range(n - 1, -1, -1))
    while work:
        i = work.popleft()
        # R1, the stack pointer, is held everywhere inside the walk (the frame holds saved return pcs),
        # so what it is restored from is held too (``sp``); the sets handed back leave R1 itself out,
        # since every check guards it anyway and it never carries a return pc
        got = into(i) | {"R1"} if sp else into(i)
        if got == before[i]:
            continue
        before[i] = got
        for p in pred[i]:
            if not got <= after[p]:
                after[p] |= got
                work.append(p)
    return [held - {"R1"} for held in after]


def call_edges(texts, succ, base, call_seeds, rw):
    """Add to ``succ`` an edge from each CALL to each row a baked return address names when the bake
    reaches what that CALL's callee reads at its entry (``call_seeds``, callee_seeds): the callee returns
    there. Each CALL's own walk runs seeded at it alone, and the walks repeat until no edge is new, since
    an edge may carry a bake on to more CALLs. A bake just ahead of its CALL, naming the row after it,
    adds the edge the CALL already has."""
    bakes = baked_returns(texts, base)
    calls = sorted(call_seeds)
    changed = bool(bakes)
    while changed:
        changed = False
        for c in calls:
            held = return_holders(texts, succ, rw, base, {d: set(call_seeds[c]) if d == c else set()
                                                          for d in calls}, rets=False)
            for b, k in bakes.items():
                if (EVERY in held[b] or _destination(_split(texts[b])[2]) & held[b]) and k not in succ[c]:
                    succ[c].add(k)
                    changed = True


def _returned_to(texts, held) -> set:
    """The literals a function's MOVs put into a register that carries a return pc from there: the pcs
    it returns to, its own or a callee's. A 0 is the upper half of a return pair. Where ``EVERY`` holds
    every literal counts."""
    out = set()
    for i, t in enumerate(texts):
        m = _LITERAL_RE.match(_split(t)[2])
        if m and int(m.group(2), 16) and m.group(1) != "R1" and (EVERY in held[i] or m.group(1) in held[i]):
            out.add(int(m.group(2), 16))
    return out


def _plain_copy(body) -> bool:
    """Do a copy's register sources appear as they are (no -R8, |R8|, ~R8, R8.H1)?"""
    for operand in (body.split(None, 1)[1].split(",")[1:] if " " in body else ()):
        operand = operand.strip()
        if re.match(r"^[-|~!]+\s*U?R\d+", operand) or re.match(r"^U?R\d+\.(?!reuse\b)", operand):
            return False
    return True


def _constant_source(body) -> bool:
    """Does a row read a literal other than 0 or a constant bank, outside its memory operands?"""
    for operand in (body.split(None, 1)[1].split(",")[1:] if " " in body else ()):
        operand = operand.strip().lstrip("-!|")
        if operand.startswith("[") or operand.startswith("desc["):
            continue
        if "c[" in operand:
            return True
        try:
            if float.fromhex(operand) if operand.lower().startswith("0x") else float(operand):
                return True
        except ValueError:
            continue
    return False


def _zeroing(body) -> bool:
    """Does a row read nothing but zeros (RZ, PT, a 0 literal), as ptxas zeroes a pair's upper half?"""
    for operand in (body.split(None, 1)[1].split(",")[1:] if " " in body else ()):
        operand = operand.strip().lstrip("-!|").rstrip("|")
        if operand in ("RZ", "URZ", "SRZ", "PT", "UPT"):
            continue
        try:
            if not (float.fromhex(operand) if operand.lower().startswith("0x") else float(operand)):
                continue
        except ValueError:
            pass
        return False
    return True


def _check_computed_returns(texts, succ, rw, base, call_seeds, symbol):
    """Refuse ``computed_return`` when a row sets a register that carries a return pc other than by moving
    a value on (a copy, a spill or reload, a bake) or zeroing it: an IADD3 on one, on a copy of one or
    on its upper half, an LEPC, an immediate, a constant bank, a clock. Where it returns cannot be told.
    A copy of a constant that is no bake (a SEL of a literal, a constant bank) refuses too, and so does a
    row the R/W model cannot read that names one. A row counts only the registers both it names and the
    R/W model says it writes, and the walk here leaves out the stack pointer's sources (an alloca's size
    is no return pc)."""
    held = return_holders(texts, succ, rw, base, call_seeds, sp=False)
    for i, t in enumerate(texts):
        body, got = _split(t)[2], rw(t)
        if got is None:
            dest = _destination(body) & held[i]
        elif root_of(t) in _LOAD_ROOTS:   # (a load's wider listing is the model's, its width its name's)
            dest = _destination(body) & set(got[1]) & held[i]
        else:   # (DADD R20 writes R21 too, unnamed)
            dest = set(got[1]) & held[i]
        # a predicate selects which copy runs and computes no pc; return_address guards its writer
        dest = {r for r in dest if not re.match(r"^U?P(?:[0-7]|T)$", r)}
        if not dest:
            continue
        if root_of(t) in _COPY_ROOTS or _split(t)[1].startswith("IMAD.MOV"):
            # a copy moves a register on; a bake is a literal the landing checks read; a copy of any other
            # constant (SEL R20, R20, 0x10, P0; MOV R6, c[0x0][0x160]) is a return pc no check places
            if _LITERAL_RE.match(body) or (_plain_copy(body) and not _constant_source(body)):
                continue
        elif got is not None and root_of(t) in _ZERO_ROOTS and _zeroing(body):
            continue
        raise _refuse("computed_return", f"row {i} of {symbol!r} ({t.strip()!r}) computes a register that "
                                         f"carries a return pc, or the R/W model cannot read it, so where it "
                                         f"returns cannot be told")


_R1_STEP_RE = re.compile(r"^(?:IADD3|VIADD)\s+R1,\s*(?:PT,\s*PT,\s*)?R1,\s*(-?0x[0-9a-fA-F]+)(?:,\s*RZ)?\s*;?$")
_STL_RE = re.compile(r"^STL(\S*)\s+\[R1(?:\+(-?0x[0-9a-fA-F]+))?\]")


def _writes_caller_frame(texts, succ, rw) -> bool:
    """May the function store into its caller's frame: an STL above the stack pointer it was entered
    with, a local store through another register, a generic ST, or a CALL made with R1 above its entry
    (whose callee's frame would overlap the caller's)? It follows R1 from the entry, as ptxas moves it
    (an IADD3 or VIADD of R1 and a literal, a guarded one either way); any other write of R1, named or
    in the R/W model's list, loses it."""
    deltas = [None] * len(texts)   # the R1 offsets each row may run at, or "?" once unknown
    deltas[0] = {0}
    work = [0]
    while work:
        i = work.pop()
        d = deltas[i]
        body = _split(texts[i])[2]
        m = _R1_STEP_RE.match(body)
        got = rw(texts[i])
        writes_r1 = "R1" in _destination(body) or got is None or "R1" in got[1]
        if d != "?" and m:
            out = {x + int(m.group(1), 16) for x in d} | (set(d) if conditional(texts[i]) else set())
        elif d != "?" and not writes_r1:
            out = set(d)
        else:
            out = "?"
        if out != "?" and len(out) > 16:
            out = "?"
        for j in succ[i]:
            old = deltas[j]
            new = "?" if "?" in (old, out) else (out if old is None else old | out)
            if new != old:
                deltas[j] = new
                work.append(j)
    for i, t in enumerate(texts):
        r, body = root_of(t), _split(t)[2]
        if r == "ST":
            return True
        if r == "CALL" and deltas[i] is not None and (deltas[i] == "?" or any(d > 0 for d in deltas[i])):
            return True
        if r != "STL" or deltas[i] is None:
            continue
        m = _STL_RE.match(body)
        if m is None or deltas[i] == "?":
            return True
        mods = m.group(1).split(".")
        width = 16 if "128" in mods else 8 if "64" in mods else 4
        off = int(m.group(2), 16) if m.group(2) else 0
        if any(d + off + width > 0 for d in deltas[i]):
            return True
    return False


def _check_clobbers(held, clobbers, symbol):
    """Refuse ``callee_transfer`` when a callee may write a register its caller keeps a return pc in
    across the CALL (``held`` just after the CALL row), or may store into the caller's frame (``STACK``)
    while the caller keeps one there: the walk passes holders through a CALL, which only a callee that
    leaves them alone makes true."""
    for c, writes in sorted(clobbers.items()):
        hit = sorted((held[c] - {"R1"}) & writes)
        if hit:
            raise _refuse("callee_transfer", f"the callee of row {c} of {symbol!r} may write {', '.join(hit)}, "
                                             f"which carry a return pc across the CALL")


def _check_ret_bases(texts, base, symbol):
    """Refuse ``indirect_branch`` when a RET's relative base is not the section start (ptxas writes
    RET.REL.NODEC Rn -<its own pc>): the register would not be where it returns."""
    for i, t in enumerate(texts):
        if root_of(t) == "RET":
            target = _target(_split(t)[2])
            if target is None or base + 16 * i + target != 0:
                raise _refuse("indirect_branch", f"row {i} of {symbol!r} ({t.strip()!r}) returns with a base other "
                                                 f"than the section start, which this view does not follow")


def _check_own_landings(texts, succ, rw, base, size, symbol):
    """Refuse ``indirect_branch`` when a literal reaches a RET of the function and names one of its own
    rows: a jump through RET (a jump table), whose edge the flow does not have."""
    calls = [i for i, t in enumerate(texts) if root_of(t) == "CALL"]
    held = return_holders(texts, succ, rw, base, {c: set() for c in calls}, sp=False)
    inside = sorted(pc for pc in _returned_to(texts, held) if base <= pc < base + size)
    if inside:
        raise _refuse("indirect_branch", f"a RET of {symbol!r} returns to 0x{inside[0]:x}, a row of its own, "
                                         f"which the in-place function view does not follow")


def callee_seeds(data, fn, texts, kernel_words, sm, rw, clobbers=None) -> dict:
    """``{CALL row: what its callee reads of its return address at its entry}``: the callee's own
    ``return_holders`` at its first row, its own CALLs seeded the same way, so a callee that bakes its
    caller's return pc itself asks nothing of the caller, and one that ends in a bare RET asks for
    both registers. A callee that reloads an address from the stack asks for ``STACK`` too, since this
    walk does not tell its own frame from the caller's. Where the walk cannot prove where a callee lands,
    it refuses ``callee_transfer`` rather than guess, since the callee may land where the caller has no
    window and no scoreboard start: an absolute call (its return address is a relocation), a call
    through a register or to no function start, a call cycle, and a callee, or a callee's callee, that
    cannot be read, whose flow refuses (an unusual RET, an indirect branch, a branch out, a jump through
    RET), or that returns, through a pc it bakes itself, to a row of the caller other than the
    one after its CALL."""
    from kerneltools.sassedit import asm as _asm
    from kerneltools.sassedit import sched as _sched
    from kerneltools.sassedit import session as _session
    calls = [c for c, t in enumerate(texts) if root_of(t) == "CALL"]
    try:
        by_offset = {}
        for f in _linked.functions(data):
            if f.section == fn.section and f.size > 0 and f.layout == _linked.WHOLE_PROGRAM:
                by_offset.setdefault(f.offset, f)
        with _session.material(sm):
            nop = _asm._assemble_sass_word_quiet("NOP")
    except Exception as e:  # noqa: BLE001 - without the callees no CALL can be followed
        if calls:
            raise _refuse("callee_transfer", f"the kernel's functions cannot be listed ({e}), so its callees "
                                             f"cannot be read") from e
        return {}
    entries = {}   # a callee's offset: what it reads at entry, None while its own walk runs
    lands = {}     # a callee's offset: the pcs outside it that it, or a callee of it, returns to
    writes = {}    # a callee's offset: the registers it, or a callee of it, may write

    def seeds(texts, base, outside, clobbers):
        """The seeds of one view's CALLs. A callee's landing in the view must be the row after its CALL,
        and ``outside`` gathers those past the view (they return to its own caller or further)."""
        out = {}
        for c, t in enumerate(texts):
            if root_of(t) != "CALL":
                continue
            op, body = _split(t)[1:]
            if ".REL" not in op:
                raise _refuse("callee_transfer", f"row {c} ({t.strip()!r}) is an absolute call, whose return "
                                                 f"address is a relocation this view does not read")
            target = None if re.search(r"\bU?R\d+\b", body) else _target(body)
            callee = None if target is None else by_offset.get(base + target)
            if callee is None:
                raise _refuse("callee_transfer", f"row {c} ({t.strip()!r}) calls through a register or names "
                                                 f"no function start, so where its callee returns cannot be told")
            out[c] = entry(callee)
            clobbers[c] = writes[callee.offset]
            for pc in sorted(lands.get(callee.offset, ())):
                k = _index_of(pc - base, len(texts))
                if k is None:
                    outside.add(pc)
                elif k != c + 1:
                    raise _refuse("callee_transfer", f"the callee {callee.symbol!r} of row {c} returns to "
                                                     f"0x{pc:x}, not to the row after its CALL")
        return out

    def entry(callee):
        if callee.offset in entries:
            got = entries[callee.offset]
            if got is None:   # a cycle back into a walk still running: its landings are not known yet
                raise _refuse("callee_transfer", f"{callee.symbol!r} is called within a call cycle, so where "
                                                 f"its callees land cannot be told")
            return got
        entries[callee.offset] = None
        try:
            # a NOP ahead of the callee's rows: what holds just after it is what the callee reads at entry
            lo, hi = callee.rows
            ctexts = _sched.decode_texts([nop] + list(kernel_words[lo:hi]), sm)
            base = callee.offset - 16
            csucc, _ = _flow(ctexts, return_points(ctexts, base))
            outside = set()
            cclobbers = {}
            cseeds = seeds(ctexts, base, outside, cclobbers)
            call_edges(ctexts, csucc, base, cseeds, rw)
            held = return_holders(ctexts, csucc, rw, base, cseeds)
            _check_clobbers(held, cclobbers, callee.symbol)
            mine_writes = set().union(*cclobbers.values()) if cclobbers else set()
            for t in ctexts[1:]:
                got = rw(t)
                mine_writes |= set(got[1]) if got is not None else _named(_split(t)[2])
            if _writes_caller_frame(ctexts, csucc, rw):
                mine_writes.add(STACK)
            writes[callee.offset] = mine_writes
            _check_computed_returns(ctexts, csucc, rw, base, cseeds, callee.symbol)
            _check_own_landings(ctexts, csucc, rw, callee.offset, callee.size, callee.symbol)
            _check_ret_bases(ctexts, base, callee.symbol)
            got = held[0]
            mine = range(callee.offset, callee.offset + callee.size)
            plain = return_holders(ctexts, csucc, rw, base, cseeds, sp=False)   # (an alloca size is no landing)
            lands[callee.offset] = {pc for pc in outside | _returned_to(ctexts, plain) if pc not in mine}
        except FunctionEditRefused as e:
            if e.code in ("callee_transfer", "computed_return"):
                raise   # (its own words; an indirect_branch of the callee's is wrapped below)
            # a RET through RZ, an indirect branch or a branch out of the callee: it may land on any
            # row of its caller, which then needs a window and a scoreboard start there
            raise _refuse("callee_transfer", f"the callee {callee.symbol!r} has a transfer this view cannot "
                                             f"place ({e}), so where it lands cannot be told") from e
        except Exception as e:  # noqa: BLE001 - a callee this view cannot read may land anywhere
            raise _refuse("callee_transfer", f"the callee {callee.symbol!r} cannot be read ({e}), so where "
                                             f"it lands cannot be told") from e
        entries[callee.offset] = got
        return got

    return seeds(texts, fn.offset, set(), clobbers if clobbers is not None else {})


def _check_return_registers(changed, ftexts, btexts, holders, forg, fn, rw):
    """No changed row writes R1, or a register that holds a return address where it runs now or where it
    ran, and no changed row replaces one that wrote such a register (a NOP in place of the copy that
    restores the address writes nothing, but the address no longer reaches the RET)."""
    for p in changed:
        q = forg[p] // 16
        held = holders[p] | holders[q] | {"R1"}
        for text in (ftexts[p], btexts[q]):
            got = rw(text)
            writes = set(got[1]) if got else {EVERY}
            hit = sorted(writes if EVERY in held | writes else writes & held)
            if hit:
                raise _refuse("return_address", f"[0x{fn.offset + forg[p]:x}] ({ftexts[p].strip()!r}, was "
                                                f"{btexts[q].strip()!r}) changes a row that writes "
                                                f"{', '.join(hit)}, which holds a return address there (or is "
                                                f"the stack pointer)")


def _check_writes(changed, ftexts, btexts, forg, fn, rw):
    """A changed row writes nothing its original did not (registers, predicates, uniform ones)."""
    for p in changed:
        old = btexts[forg[p] // 16]
        a, b = rw(ftexts[p]), rw(old)
        if a is None or b is None:
            raise _refuse("writes_unknown", f"[0x{fn.offset + forg[p]:x}]: what {ftexts[p].strip()!r} or "
                                            f"{old.strip()!r} writes is not known on this arch")
        extra = sorted(set(a[1]) - set(b[1]))
        if extra:
            raise _refuse("new_write", f"[0x{fn.offset + forg[p]:x}] ({ftexts[p].strip()!r}) writes "
                                       f"{', '.join(extra)}, which the row it replaces did not: a caller may "
                                       f"keep a value there across the call (interprocedural liveness, "
                                       f"#5097 step 3)")


#: roots whose only effect is on registers and predicates, so their order against other rows is the
#: order of what they read and write
PURE_ROOTS = frozenset({
    "FFMA", "FADD", "FMUL", "FMNMX", "FSEL", "FSETP", "FSET", "FCHK", "FRND", "FSWZADD", "HFMA2", "HADD2",
    "HMUL2", "HMNMX2", "HSETP2", "HSET2", "DFMA", "DADD", "DMUL", "DSETP", "IMAD", "IADD3", "IADD", "IABS",
    "IMNMX", "VIMNMX", "VIADD", "VIADDMNMX", "LOP3", "LOP", "SHF", "SHL", "SHR", "LEA", "ISETP", "ISET",
    "SEL", "MOV", "PRMT", "BFE", "BFI", "BMSK", "POPC", "FLO", "BREV", "MUFU", "I2F", "I2FP", "F2I", "F2F",
    "F2FP", "I2I", "I2IP", "FMNMX3", "PLOP3", "P2R", "R2P", "R2UR", "NOP", "YIELD", "UIADD3", "UIMAD",
    "ULOP3", "ULOP", "UMOV", "USHF", "USHL", "USHR", "ULEA", "UISETP", "USEL", "UPRMT", "UFLO", "UPOPC",
    "UBREV", "UBMSK", "UPLOP3", "UP2UR", "UR2UP", "UIABS", "UIMNMX", "UVIADD", "USGXT", "SGXT"})


def _check_order(ftexts, forg, runs, fn, rw):
    """A reorder keeps every pair of rows that depend on each other in their order: one writes what the
    other reads or writes, or neither is a pure register row (a memory access, a barrier, a clock
    read)."""
    pos = {o // 16: p for p, o in enumerate(forg)}
    by_run = {}
    for p, o in enumerate(forg):
        by_run.setdefault(runs[o // 16], []).append(o // 16)
    for rows in by_run.values():
        for x in range(len(rows)):
            for y in range(x + 1, len(rows)):
                a, b = sorted((rows[x], rows[y]))
                if pos[a] < pos[b]:
                    continue
                ta, tb = ftexts[pos[a]], ftexts[pos[b]]
                ra, rb = rw(ta), rw(tb)
                if ra is None or rb is None:
                    raise _refuse("writes_unknown", f"[0x{fn.offset + 16 * a:x}] and [0x{fn.offset + 16 * b:x}] "
                                                    f"swap places, and what one of them reads or writes is not "
                                                    f"known on this arch")
                (reads_a, writes_a), (reads_b, writes_b) = ra, rb
                tied = (set(writes_a) & (set(reads_b) | set(writes_b))) or (set(reads_a) & set(writes_b))
                if tied or (root_of(ta) not in PURE_ROOTS and root_of(tb) not in PURE_ROOTS):
                    why = ("both name " + ", ".join(sorted(tied))) if tied else "neither is a pure register row"
                    raise _refuse("dependent_reorder", f"[0x{fn.offset + 16 * a:x}] ({ta.strip()!r}) and "
                                                       f"[0x{fn.offset + 16 * b:x}] ({tb.strip()!r}) swap "
                                                       f"places, but {why}")


_SHORT_RE = re.compile(r"^(?P<dep>[^:]+):\s*spacing\s+\d+\s*<\s*floor\s+(?P<floor>\d+)\s*"
                       r"\(short by (?P<by>\d+)\)\s*$")


def _findings(row) -> list:
    """A checked row's findings as ``(dependency, floor, shortfall)``; a finding in no such form is
    ``(its text, None, None)``."""
    why = row.get("why") or []
    out = []
    for f in (why if isinstance(why, list) else [why]):
        m = _SHORT_RE.match(str(f).strip())
        out.append((m.group("dep").strip(), int(m.group("floor")), int(m.group("by"))) if m
                   else (str(f).strip(), None, None))
    return out


def _covered(finding, old) -> bool:
    """Does the input's finding list ``old`` hold ``finding``, as short or shorter?"""
    dep, floor, by = finding
    return any(d == dep and (by is None and b is None or by is not None and b is not None and f == floor
                             and b >= by) for d, f, b in old)


def _hazard_covered(h, forg, old) -> bool:
    """Does the input's hazard list ``old`` hold hazard ``h`` of the edited rows: the same kind, producer,
    consumer, register and floor at the consumer's input row, with a spacing no longer than ``h``'s? A
    hazard in another form must appear as it is."""
    if not isinstance(h, dict) or not isinstance(h.get("idx"), int) or not 0 <= h["idx"] < len(forg):
        return any(h == o for o in old)
    key = tuple(h.get(k) for k in ("kind", "producer", "consumer", "reg", "floor"))
    at = forg[h["idx"]] // 16
    return any(isinstance(o, dict) and o.get("idx") == at and tuple(o.get(k) for k in
               ("kind", "producer", "consumer", "reg", "floor")) == key
               and isinstance(o.get("spacing"), int) and isinstance(h.get("spacing"), int)
               and o["spacing"] <= h["spacing"] for o in old)


def check_unfinished(report) -> str:
    """Why a sched_check_words report is no finished check (an error, a cut walk), or ''."""
    for k, v in sorted(report.items()):
        if v and (k == "error" or k.endswith("_error") or k == "barrier_truncated"):
            return f"{k}: {v}"
    return "" if report.get("ok") else "the check did not finish"


def _check_schedule(fw, fb, forg, sm, fn, _sched):
    """The scheduler of record's check of the function's rows: every finding a row has, the same row
    had in the input, for the same dependency and as short or shorter, and the check finished."""
    rel = ["0x%x" % o for o in forg]
    now = _sched.sched_check_words(fw, sm=sm, label=fn.name, origins=rel, reference_words=fb)
    why = check_unfinished(now)
    if why:
        raise _refuse("sched_unavailable", f"the scheduler of record's check of {fn.name!r} did not finish "
                                           f"({why})")
    was = _sched.sched_check_words(fb, sm=sm, label=fn.name, reference_words=fb)
    why = check_unfinished(was)
    if why:
        raise _refuse("sched_unavailable", f"the scheduler of record's check of {fn.name!r}'s input did not "
                                           f"finish ({why})")
    bad = {"short", "illegal", "unset"}
    old = {16 * i: _findings(r) for i, r in enumerate(was.get("rows") or []) if r.get("verdict") in bad}
    verdict = {16 * i: r.get("verdict") for i, r in enumerate(was.get("rows") or [])}
    for p, r in enumerate(now.get("rows") or []):
        if r.get("verdict") not in bad:
            continue
        if r.get("verdict") != "short" and verdict.get(forg[p]) != r.get("verdict"):
            raise _refuse("sched_finding", f"the scheduler of record finds [0x{fn.offset + 16 * p:x}] "
                                           f"{r.get('verdict')}, which the input row was not")
        new = [f for f in _findings(r) if not _covered(f, old.get(forg[p], []))]
        if new or (not _findings(r) and forg[p] not in old):
            raise _refuse("sched_finding", f"the scheduler of record finds at [0x{fn.offset + 16 * p:x}] what "
                                           f"the input did not: {r.get('verdict')} "
                                           f"({'; '.join(f[0] for f in new) or r.get('why')})")
    for h in now.get("hazards") or ():
        if not _hazard_covered(h, forg, was.get("hazards") or ()):
            raise _refuse("sched_finding", f"the scheduler of record finds a hazard the input did not: {h}")


def _clear_stale_reuse(before, fw, fb, forg, attrs, fn, sm):
    """Every .reuse flag of the patched kernel section that reuse_cache's rule does not keep, cleared:
    the function's words ``fw`` with its own flags cleared, ``{row: cleared word}`` of the section's rows outside
    the function, and the note naming them all (None when none is). The input is ``before``, the whole section,
    with ``forg`` naming where each function row came from: a flag whose window the edit left as the input had it
    ships unjudged (reuse_cache.kept_as_input). A flag outside the function is cleared too, by the ruling of
    2026-12-04: only its reuse bits change, and its word must read as the same row without the .reuse
    (reuse_cache.check_redecoded). A flag on a pinned or RAW= row (``attrs``, the section's) refuses
    (``stale_reuse``), though only the person's function rows can carry those marks."""
    from kerneltools.sassedit import attrs as _attrs
    from kerneltools.sassedit import reuse_cache as _reuse
    lo, hi = fn.rows
    words = list(before)
    words[lo:hi] = fw
    source = list(range(len(before)))
    for p, o in enumerate(forg):
        source[lo + p] = lo + o // 16

    def cannot_clear(d):
        a = attrs[d.row]
        if _attrs._attrs_raw_word(a) is not None:
            return "a RAW= row, whose word ships exactly as written"
        if _attrs._attrs_have_pin(a):
            return "a pinned row, whose word ships as written"
        return None

    def hand_written(d):
        p = d.row - lo
        return lo <= d.row < hi and (fw[p] ^ fb[forg[p] // 16]) & ~_ctrl.SCHED_MASK != 0

    new, note = _reuse.clear_words(words, sm, kernel=fn.section, cannot_clear=cannot_clear,
                                   hand_written=hand_written, before=before, source=source)
    outside = {r: w for r, w in new.items() if not lo <= r < hi}
    return [new.get(lo + p, w) for p, w in enumerate(fw)], outside, note


def _name_functions(data: bytes, note: dict) -> dict:
    """``note`` with each cleared flag naming the function that holds its row (the smallest of linked.functions'
    that covers it), or its section when none does."""
    try:
        fns = [f for f in _linked.functions(data) if f.section == note["kernel"] and f.size > 0]
    except ValueError:
        fns = []

    def owner(row):
        hits = [f for f in fns if f.rows[0] <= row < f.rows[1]]
        return min(hits, key=lambda f: f.size).name if hits else note["kernel"]
    return dict(note, flags=[dict(f, function=owner(f["row"])) for f in note["flags"]])


def _splice_bytes(data: bytes, fn, words):
    at = _text_offset(data, fn.section) + fn.offset
    body = b"".join(int(w).to_bytes(16, "little") for w in words)
    if len(body) != fn.size:
        raise _refuse("size_change", f"{len(body)} bytes for a function of {fn.size}")
    out = data[:at] + body + data[at + fn.size:]
    return out


def _splice_rows(data: bytes, section: str, words: dict) -> bytes:
    """``data`` with row ``r`` of .text.``section`` replaced by ``words[r]`` for each row named."""
    base = _text_offset(data, section)
    out = bytearray(data)
    for r, w in words.items():
        out[base + 16 * r:base + 16 * r + 16] = int(w).to_bytes(16, "little")
    return bytes(out)


# ---------------------------------------------------------------------------------------------------
# kbox sass text-edit CUBIN --function NAME


def cmd_textedit_function(a):
    """``text-edit --function``: dump one function of a linked kernel, or apply an edit of it in place
    and write the oracle-gated cubin."""
    import sys
    from kerneltools.sassedit import resize as _resize
    from kerneltools.sassedit import session as _session
    from kerneltools.sassedit import textedit as _textedit
    for flag, on in (("--check", getattr(a, "check", False)),
                     ("--vsass-dry-run", getattr(a, "vsass_dry_run", False)),
                     ("--allow-hazard", getattr(a, "allow_hazard", False)),
                     ("--allow-fence-reorder", getattr(a, "allow_fence_reorder", False))):
        if on:
            return _session.refuse(f"error: {flag} does not combine with --function yet (#5097)", rc=2,
                                   file=sys.stderr)
    if a.dump_only:
        text, info = dump_function_text(a.cubin, a.function, ctrl=bool(getattr(a, "ctrl", False)))
        stamped = _textedit._stamp_base_sha(text, _textedit._cubin_sha256(a.cubin))
        if a.text_out:
            with open(a.text_out, "w") as f:
                f.write(stamped)
            sc = info["scope"]
            _session.emit("wrote editable SASS text for %r in kernel %r (rows %d to %d) to %s"
                          % (sc["symbol"], sc["kernel"], sc["rows"][0], sc["rows"][1] - 1, a.text_out))
        else:
            _session.emit(stamped, end="")
        return 0
    if a.from_file:
        with open(a.from_file) as f:
            edited = f.read()
    elif a.from_stdin:
        edited = sys.stdin.read()
    else:
        return _session.refuse("error: --function needs --from-file or --from-stdin", rc=2, file=sys.stderr)
    bad = _textedit._check_base_sha(edited, a.cubin)
    if bad:
        return _session.refuse("error: " + bad, rc=2, file=sys.stderr)
    if not a.out:
        raise ValueError("text-edit --function needs -o OUT.cubin (or --dump-only)")
    try:
        patched, info = textedit_function(a.cubin, a.function, edited, ctrl_mode=a.ctrl_mode,
                                          sched=getattr(a, "sched", None))
    except FunctionEditRefused as e:
        return _session.refuse(f"refused ({e.code}): {e}", rc=1, kind=e.code, file=sys.stderr)
    if _resize.write_applied(a.cubin, a.out, patched, info, False):
        return 2
    _session.emit(edit_line(info, a.out))
    _textedit._emit_control_feedback(info)
    for r in info["ctrl_rewritten_rows"][:12]:
        _session.emit("  [0x%x] %s -> %s" % (r["pc"], r["before"], r["after"]))
    from kerneltools.sassedit import reuse_cache as _reuse
    for note in info["sched"].get("reuse_cleared") or ():
        _session.emit("  " + _reuse.note_line(note))
    return 0


def edit_line(info: dict, out: str) -> str:
    """The function edit's result line. The function's bytes are named by their first and last offsets in the
    kernel's .text section, and the words outside them, in any section, whose stale .reuse flags the edit cleared
    are counted apart from the function's own clears; the note lines after it list every clear, each with its
    function and row."""
    sc = info["scope"]
    n_out = len(sc["reuse_cleared_outside"])
    return ("text-edited %r in kernel %r in place: %d changed, %d moved, %d filled by the scheduler of record "
            "(tier %s), %d control word(s) rewritten; every byte of the cubin outside the function (bytes 0x%x to "
            "0x%x of .text.%s) kept%s; wrote %s" % (
                sc["symbol"], sc["kernel"], info["changed"], info["reordered_rows"], info["scheduled_rows"],
                info["sched_tier"] or "-", info["ctrl_words_rewritten"], sc["range"][0], sc["range"][1] - 1,
                sc["kernel"], ", except the reuse bits of %d word(s) outside it whose stale .reuse flags it cleared"
                % n_out if n_out else "", out))
