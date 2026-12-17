"""A block's own cycle count: the ``cycles(t)`` binder (docs/INLINE_SASS.md §23).

``cycles(t)`` is a 32-bit ``out`` the body never names. Bind wraps the body in ordinary block rows, pinned
where the timing needs it, and the scheduler fills the rest as it fills any row:

    NOP                         {S1 W- R- B-}
    CS2R.32 Vs, SR_CLOCKLO      {S2 B0,1,2,3,4,5}   start, after every scoreboard drains
    <the body>                                      its last row's stall becomes F = max(2, S)
    CS2R.32 $t, SR_CLOCKLO      {S15 Y W- R- B-}    end, in the count's own register
    IADD3 Vs, Vs, 2+F, RZ                           start + 2 + F
    IADD3 $t, -Vs, $t, RZ                           end - start

So ``t`` is the issue distance from the body's first row to its last: one ALU row counts 0, and a chain of
N dependent rows counts N-1 latencies. Both samples are the same CS2R.32, so their read delays cancel. The
count is unsigned, because SR_CLOCKLO wraps and the subtraction is modulo 2^32. The last row needs a stall
the tool knows when it writes the start adjustment, so a last row without a span is pinned at {S2 W- R- B-}.
These rows spell W, R and B out, because a span with only S and Y would leave them to the scheduler.
"""
from __future__ import annotations

import re
from typing import List, Optional

from .errors import InlineSassError
from .manifest import Block, BodyRow
from . import syntax
from .. import vsass_expand
from .syntax import BinderList, ParsedRow

__all__ = ["binder", "check_block", "end_branch", "wrap_rows", "MIN_FINAL_STALL"]

#: the stall the body's last row keeps at least (the maintainer 2026-10-22: final stall = max(2, stall))
MIN_FINAL_STALL = 2
#: the start capture's stall: the body's first row issues this many cycles after the start sample
START_STALL = 2
#: the end capture's stall. A CS2R.32 result is read no sooner than about 15 cycles later (the sm_100a
#: floor), and only the end capture's stall lies between it and the arithmetic: a shorter stall would make
#: the scheduler stretch the body's own rows, or refuse when they are pinned
END_STALL = 15
_V_RE = re.compile(r"(?<![\w$!])V(\d+)\b")


def binder(block: Block) -> Optional[str]:
    """The block's cycles binder, or None."""
    return (block.options or {}).get("cycles")


def check_block(name: Optional[str], parsed_body: List[ParsedRow], *, line: int, col: int) -> None:
    """The refusals of a block that binds the count ``name``, from the rewriter before nvcc runs, or from the bind
    when the preprocessor chose the rows: the body may not name the count, and a block with raw words cannot be
    timed. A block with an ``else`` reference may be: the count exists only in the SASS, so the reference twin runs
    the else body as written and leaves the count as the code before it left it."""
    if name is None:
        return

    def refuse(message: str, at: Optional[int] = None) -> InlineSassError:
        return InlineSassError("syntax", message, line=at or line, col=None if at else col)

    bad = end_branch(parsed_body)
    if bad is not None:
        raise refuse(f"'{syntax._source_row(bad)}' branches to the block's end, past the last row whose stall the count "
                     "subtracts, so a taken branch would be counted wrong. Put the label before a last row "
                     "(done: then {S2} NOP) and branch there", bad.line)
    for r in parsed_body:
        if any(ref.name == name for ref in r.refs):
            raise refuse(f"'{syntax._source_row(r)}' names the cycles binder '{name}': the timing rows write it after "
                         "the body, so the body may not read or write it. Bind another variable", r.line)
    if any(r.word is not None for r in parsed_body):
        raise refuse("cycles(...) on a block with a raw .word row: the tool cannot set a raw word's stall "
                     "or pin the rows around it. Time a block without raw words")


def end_branch(body: List[ParsedRow]) -> Optional[ParsedRow]:
    """A branch to a label after the body's last instruction (the block's end), or None."""
    last = max((k for k, r in enumerate(body) if r.kind == "insn"), default=-1)
    end_labels = {r.label for r in body[last + 1:] if r.kind == "label"}
    return next((r for r in body if r.kind == "insn" and r.branch_target in end_labels), None)


def _used_v(body: List[ParsedRow]) -> List[int]:
    """The plain V scratch numbers the body names, after the dynamic layer's interpolation (V{1+2})."""
    texts = [r.text for r in body if r.kind == "insn" and r.word is None]
    try:
        lines, _env = vsass_expand.expand("\n".join(texts), flat=True)
    except Exception:                                   # noqa: BLE001 -- bind refuses it with its own words
        lines = texts
    return [int(m.group(1)) for t in lines for m in _V_RE.finditer(t)]


def wrap_rows(block: Block, body: List[ParsedRow], binders: BinderList, who: str,
              warnings: List[str]) -> List[ParsedRow]:
    """``body`` between the start rows and the end rows, its last row's stall raised to 2 or pinned there."""
    name = binder(block)
    if name is None:
        return body
    check_block(name, body, line=block.line, col=block.col)
    last = next((r for r in reversed(body) if r.kind == "insn"), None)
    if last is None:
        # the parse refuses it; a hand-built manifest reaches here
        raise InlineSassError("syntax", f"{who}: cycles({name}) needs a last row whose stall the tool "
                              "can set (not a raw word) and no branch past it to the block's end")
    if last.control is None:
        span = "{S%d W- R- B-}" % MIN_FINAL_STALL
        last.span, last.span_norm = span, syntax.normalize_span(span)
        last.control = syntax.span_control(span)
        warnings.append(f"{who}: line {last.line}: cycles({name}) pins the last row's stall at "
                        f"{MIN_FINAL_STALL} with no scoreboards, because the count subtracts it; a "
                        "span on the row sets its own stall and scoreboards, and a load or other "
                        "variable-latency last row whose result is read later needs one with a write "
                        "scoreboard, like {S2 W0}")
    elif last.sb_only:
        # S- leaves the stall to the scheduler, but the count subtracts it, so it is pinned here and the
        # row's scoreboards stay as its span spells them
        warnings.append(f"{who}: line {last.line}: cycles({name}) pins the last row's stall at "
                        f"{MIN_FINAL_STALL}, because the count subtracts it; its S- span leaves the stall "
                        "to the scheduler, and its scoreboards stay as written")
        last.control = {**last.control, "stall": MIN_FINAL_STALL, "yield": 1}
        last.sb_only = False
        last.span = last.span_norm = syntax.normalize_span(_span_of(last.control))
    elif last.control["stall"] < MIN_FINAL_STALL:
        warnings.append(f"{who}: line {last.line}: cycles({name}) raises the last row's stall from "
                        f"S{last.control['stall']} to S{MIN_FINAL_STALL}")
        last.control = dict(last.control, stall=MIN_FINAL_STALL)
        last.span = last.span_norm = syntax.normalize_span(_span_of(last.control))
    final = last.control["stall"]
    used = _used_v(body)
    v = f"V{max(used) + 1 if used else 0}"
    start = [(block.brace_line, "{S1 W- R- B-} NOP"),
             (block.brace_line, "{S%d B0,1,2,3,4,5} CS2R.32 %s, SR_CLOCKLO" % (START_STALL, v))]
    end = [(block.end_line, "{S%d Y W- R- B-} CS2R.32 $%s, SR_CLOCKLO" % (END_STALL, name)),
           (block.end_line, f"IADD3 {v}, {v}, {START_STALL + final:#x}, RZ"),
           (block.end_line, f"IADD3 ${name}, -{v}, ${name}, RZ")]
    pre = syntax.parse_body(start, binders=binders, where=who)
    # A clock behind a held instruction can sample before that hold ends.
    # This NOP's issue is part of the clock capture, so delay folding cannot replace it.
    post = syntax.parse_body(end, binders=binders, where=who)
    return pre + list(body) + post


def _span_of(control) -> str:
    """The span text of a control dict (raw yield 0 = Y)."""
    waits = ",".join(str(k) for k in range(6) if (control["wait_mask"] >> k) & 1)
    return "{S%d%s W%s R%s B%s}" % (
        control["stall"], " Y" if control["yield"] == 0 else "",
        "-" if control["wr_barrier"] == 7 else control["wr_barrier"],
        "-" if control["rd_barrier"] == 7 else control["rd_barrier"], waits or "-")
