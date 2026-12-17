"""``#NAME`` in a ``__sass__`` row: a plan define's value, written as an immediate (docs/PLAN_DEFINES.md §4).

Before a block binds in one kernel, every ``#NAME`` in the code of its rows (never in a comment) becomes
the value that kernel's plan gives ``NAME``: a ``[sass_defines]`` value, or a numeric ``[defines]`` one.
A define becomes exactly one immediate and nothing else, so ``#NAME`` may stand only where an immediate
token stands, and the row must parse after substitution as it did before, with the value as the
immediate. The assembler then judges the value as it judges any written immediate, and a value the
encoding cannot hold refuses there. A bare ``NAME`` is never substituted. A block whose rows read no
define is returned as the same object, so a build with no defines binds exactly as before.

Refusals, each naming the row's line:

- ``sass_define_unknown``: neither the kernel's plan nor the build gives the name.
- ``sass_define_not_number``: the name is a ``[defines]`` value that C++ reads but the assembler would
  not read as the same number (``clang_setup.define_value_is_number``).
- ``sass_define_position``: ``#NAME`` stands where an immediate does not. That is anywhere but after the
  row's start, a space, a comma, ``[`` or ``+`` and before its end, a space, a comma, ``]`` or ``+``; inside
  a control span ``{...}`` or a quoted string; in a directive row (``.word``, ``.mark``, predicated or
  not); in a row whose opcode the scheduler analyses outside its read and write sets, or whose operands
  reach the marker code nvcc compiles (:data:`DENIED_RE`); or where the value changes how the row parses.
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .errors import InlineSassError
from .manifest import Block, BodyRow
from .rawword import _scan as _code_of_row

SASS_DEFINE_UNKNOWN = "sass_define_unknown"
SASS_DEFINE_NOT_NUMBER = "sass_define_not_number"     # plan_defines.SASS_DEFINE_NOT_NUMBER's code
SASS_DEFINE_POSITION = "sass_define_position"

_REF_RE = re.compile(r"#([A-Za-z_]\w*)")
_BEFORE_OK = " \t,[+"
_AFTER_OK = " \t,]+"
_ADDRESS_VALUE_RE = re.compile(r"-?(?:0x[0-9a-fA-F]+|[0-9]+)")
#: a row's leading control span and guard, before its opcode or directive
_HEAD_RE = re.compile(r"^\s*(?:\{[^}]*\}\s*)?(?:@!?\w+\s+)?")
_OPCODE_RE = re.compile(r"[A-Z][A-Z0-9_]*(?:\.[A-Z0-9_]+)*")
#: Opcode families a define may not set: sass-isa's ``sass_rw.SCHED_NEUTRAL_DENY_RE`` (kept here, because a
#: KernelScope module cannot import sass-isa's tools, root rule 1), with BAR, DEPBAR, CCTL and VOTE as
#: prefixes (CCTLL, VOTEU), and the uniform predicate movers, the barrier-register movers (B2R, R2B, and a
#: BMOV onto or from B0-B15, checked beside this), WARPGROUP and SYNCS besides.
DENIED_RE = re.compile(
    r"^(?:(?:BRA|BRX|BSSY|BSYNC|BREAK|CALL|RET|JMP|JMX|EXIT|KILL|NANOSLEEP|YIELD|WARPSYNC|MEMBAR|ERRBAR"
    r"|MATCH|ELECT|P2R|R2P|UP2UR|UR2UP|B2R|R2B)\b|BAR|DEPBAR|CCTL|VOTE|WARPGROUP|SYNCS)")
#: a barrier register, which BMOV moves to or from: a define may set no operand of such a BMOV
_BARRIER_REG_RE = re.compile(r"\bB(?:1[0-5]|[0-9])\b")
_SPAN_RE = re.compile(r"\{[^}]*\}")


#: a ``#name`` after other text on its line: never a preprocessor directive, which starts its line
_SOURCE_REF_RE = re.compile(rb"(?m)^[ \t]*[^#\s][^\n]*#[A-Za-z_]")


def reads_defines(texts) -> bool:
    """Whether the code of one block's rows ``texts``, in order, holds a ``#NAME`` (a comment's never
    counts): the cheap check before anything is read."""
    texts = list(texts)
    if not any("#" in t for t in texts):
        return False
    in_block = False
    for text in texts:
        code, _bodies, in_block = _code_of_row(text, in_block)
        if _REF_RE.search(code):
            return True
    return False


def source_may_read_defines(src: bytes) -> bool:
    """The same check on a whole source text, before it is rewritten: False when no line holds ``#name``
    after other text, so no ``__sass__`` row can read a define."""
    return bool(_SOURCE_REF_RE.search(src))


def _position(line: int, why: str) -> InlineSassError:
    return InlineSassError(SASS_DEFINE_POSITION, why, line=line)


def _check_row(code: str, refs: Sequence[re.Match], line: int) -> None:
    """Refuse a row in which a ``#NAME`` does not stand where an immediate token stands."""
    name = refs[0].group(1)
    rest = code[_HEAD_RE.match(code).end():]
    if rest.startswith("."):
        raise _position(line, f"#{name} is in a directive row ({rest.split()[0]}), which ships or names "
                              "exactly what is written; a define goes in an instruction's immediate")
    op = _OPCODE_RE.match(rest)
    if op is not None and op.group().split(".")[0] == "BMOV" and _BARRIER_REG_RE.search(_SPAN_RE.sub("", rest)):
        raise _position(line, f"#{name} is an operand of {op.group()} with a barrier register, which the "
                              "scheduler and the marker code track themselves, so a define may not set it")
    if op is not None and DENIED_RE.match(op.group()):
        raise _position(line, f"#{name} is an operand of {op.group()}, whose operands reach the marker code "
                              "nvcc compiles or the scheduler's own analysis, so a define may not set them")
    for m in refs:
        name, before = m.group(1), code[:m.start()]
        prev = before[-1:] or " "
        nxt = code[m.end():m.end() + 1] or " "
        if before.count('"') % 2:
            raise _position(line, f"#{name} is inside a quoted string, which a define never enters")
        if before.count("{") > before.count("}"):
            raise _position(line, f"#{name} is inside a control span {{...}}, which a define never sets")
        if prev not in _BEFORE_OK or nxt not in _AFTER_OK:
            glued = ((before.split() or [""])[-1] if prev.strip() else "") + m.group() \
                + (code[m.end():].split(None, 1) or [""])[0]
            raise _position(line, f"#{name} is glued to other text in {glued!r}: a define is one immediate, "
                                  "standing alone after a space, a comma, '[' or '+' and before a space, a "
                                  "comma, ']' or '+', never part of a register, predicate, label or modifier")


def _value(name: str, values: Optional[Mapping[str, Optional[str]]], line: int, kernel: str) -> str:
    """The value ``#name`` reads in ``kernel``, or a refusal that names why there is none."""
    if not values:
        raise InlineSassError(SASS_DEFINE_UNKNOWN, f"#{name}: no plan gives kernel {kernel} a value for "
                                                   f"{name}. Set {name} under [sass_defines] in the kernel's "
                                                   "plan (on the command line, the plan --plan-file gives), "
                                                   "or under [defines] if C++ reads it too",
                              line=line)
    if name not in values:
        raise InlineSassError(SASS_DEFINE_UNKNOWN, f"#{name} is not a define of kernel {kernel}: its plan and "
                                                   f"build give {', '.join(sorted(values))}. Set {name} under "
                                                   "[sass_defines] in the kernel's plan", line=line)
    value = values[name]
    from ..clang_setup import define_value_is_number
    if not define_value_is_number(value):
        shown = "a bare define" if value is None else repr(value)
        raise InlineSassError(SASS_DEFINE_NOT_NUMBER, f"#{name} reads the C++ define {name}, which is {shown}: "
                                                      "an immediate takes only a number C++ and the assembler "
                                                      "read alike, such as 4, -4, 0x10 or 1.5",
                              line=line)
    return value


def _parsed(text: str, line: int):
    from .syntax import parse_body
    rows = parse_body([(line, text)])
    return rows[0] if len(rows) == 1 else None


def _check_parse(code: str, name: str, new_code: str, line: int) -> None:
    """Refuse when the values change how the row parses: its opcode, guard, control span or operand count,
    or an operand that was only ``#NAME`` and is now not an immediate. A row that does not parse with a
    plain ``0`` in each place is left to the binder, which refuses it in its own words."""
    from .immediates import _kind
    try:
        was = _parsed(_REF_RE.sub("0", code), line)
    except InlineSassError:
        return
    try:
        now = _parsed(new_code, line)
    except InlineSassError as e:
        raise _position(line, f"#{name}: the row no longer parses with the value in it ({e})")
    if was is None or now is None:
        return
    for what in ("opcode", "guard", "span"):
        if getattr(was, what) != getattr(now, what):
            raise _position(line, f"#{name}: the value changes the row's {what} from "
                                  f"{getattr(was, what)!r} to {getattr(now, what)!r}")
    if len(was.operands) != len(now.operands):
        raise _position(line, f"#{name}: the value changes the row's operands from {len(was.operands)} "
                              f"to {len(now.operands)}")
    for a, b in zip(was.operands, now.operands):
        if a == "0" and b != a and _kind(b) is None:
            raise _position(line, f"#{name}: {b!r} does not parse as an immediate")


def substitute_rows(rows: Sequence[BodyRow], values: Optional[Mapping[str, Optional[str]]], *,
                    kernel: str) -> Tuple[List[BodyRow], Dict[str, str]]:
    """``(rows, read)``: ``rows`` with every ``#NAME`` in their code replaced by its value, and
    ``{NAME: value}`` of each define a row read. A row that reads none is the same object. Raises
    :class:`InlineSassError` with a code of this module."""
    out: List[BodyRow] = []
    read: Dict[str, str] = {}
    in_block = False
    for row in rows:
        began_in_block = in_block
        code, _bodies, in_block = _code_of_row(row.text, in_block)
        refs = list(_REF_RE.finditer(code))
        if not refs:
            out.append(row)
            continue
        _check_row(code, refs, row.line)
        mine = {m.group(1): _value(m.group(1), values, row.line, kernel) for m in refs}
        for m in refs:
            before = code[:m.start()]
            if before.count("[") > before.count("]") and not _ADDRESS_VALUE_RE.fullmatch(mine[m.group(1)]):
                raise _position(row.line, f"#{m.group(1)} is {mine[m.group(1)]} in an address, which takes "
                                          "an integer offset")
        new_code = _REF_RE.sub(lambda m: mine[m.group(1)], code)
        _check_parse(code, refs[0].group(1), new_code, row.line)
        read.update(mine)
        # the row's comments go, and a block comment it closes or opens is closed and opened as before
        out.append(replace(row, text=("*/ " if began_in_block else "") + new_code
                           + (" /*" if in_block else "")))
    return out, read


def substitute_block(block: Block, values: Optional[Mapping[str, Optional[str]]], *,
                     kernel: str) -> Tuple[Block, Dict[str, str]]:
    """``(block, read)``: ``block`` with its rows substituted for one kernel, and the defines its rows read.
    A block that reads no define is returned itself, with ``{}``."""
    if not reads_defines(r.text for r in block.body):
        return block, {}
    rows, read = substitute_rows(block.body, values, kernel=kernel)
    return (replace(block, body=rows), read) if read else (block, {})
