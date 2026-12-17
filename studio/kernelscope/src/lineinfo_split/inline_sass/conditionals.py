"""Preprocessor conditionals in a ``__sass__`` body (docs/INLINE_SASS.md §27): ``#if``, ``#ifdef``, ``#ifndef``,
``#elif``, ``#else`` and ``#endif``, each alone on its line, choose which rows are assembled.

The compiler's own preprocessor decides, and nothing here evaluates a condition. The directive lines cut the body
into segments. The rewriter leaves each directive on its line in the marked source, and on the first line of each
segment that a directive governs it declares a constant that shadows one at the block's head. The marker store that
reads the constant, after the last ``#endif``, then goes to the segment's live offset when the preprocessor kept
that line and to its dead offset when it dropped it, as an array binder's markers tell its length. The matcher reads
which of the two each compiled instance holds, and the bind takes that instance's live rows (:func:`live_block`).
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .errors import InlineSassError
from .manifest import Block, Segment
from .rawword import _scan
from .syntax import BinderList, ParsedRow, line_span, parse_body, strip_comments

_WORDS = "if|ifdef|ifndef|elif|else|endif"
#: no other white space: a line with a form feed, say, is no directive here, so it refuses as a row
_DIRECTIVE_RE = re.compile(rf"[ \t]*#[ \t]*({_WORDS})\b(.*)", re.S)
#: a directive after a row on its line, but not where an operand stands (that is a plan define's #NAME), and a mark's
#: quoted name, which may hold any text
_AFTER_ROW_RE = re.compile(rf"(?<=[^\s,\[+])\s*#[ \t]*(?:{_WORDS})\b")
_QUOTED_RE = re.compile(r'"[^"]*"')
#: a backslash, or its trigraph, that joins the next line to this one; the compiler joins past a NUL byte too
_CONTINUED_RE = re.compile(r"(?:\\|\?\?/)[\s\0]*$")
_NAME_RE = re.compile(r"\b[A-Za-z_]\w*")
#: the one name of an #ifdef or #ifndef, in latin-1
_ONE_NAME_RE = re.compile(r"[A-Za-z_$\x80-\xff][\w$\x80-\xff]*")
#: a raw word's row
_WORD_ROW_RE = re.compile(r"^\s*\.word\b")


def _syntax(message: str, line: int) -> InlineSassError:
    return InlineSassError("syntax", message, line=line)


_OWN_LINE = "; a directive in a block is on a line of its own"


def _directive(text: str, code: str, line: int, *, on_brace_line: bool, in_comment: bool) -> Optional[Tuple[str, str]]:
    """``(kind, text for a refusal)`` of a body line that is a conditional directive, None of one that is not. ``code``
    is the line without its comments."""
    m = _DIRECTIVE_RE.fullmatch(code)
    if m is None:
        return None
    kind, rest = m.group(1), m.group(2).strip()
    before, slashes, _comment = text.partition("//")
    shown = before.strip()
    if "\r" in text.removesuffix("\r"):
        shown = text.split("\r", 1)[0].strip()
        raise _syntax(f"'{shown}' holds a carriage return, where the compiler ends the line; end each line with a "
                      "newline", line)
    if on_brace_line:
        raise _syntax(f"'{shown}' shares its line with the block's brace{_OWN_LINE}", line)
    if in_comment or "/*" in text or "*/" in text:
        raise _syntax(f"'{shown}' shares its line with /* or */; a directive in a block takes only a // comment", line)
    if slashes and any(s in before for s in ('"', "'", "__has_")):
        raise _syntax(f"'{text.strip()}' holds // after a quote mark or __has_, where it may be no comment; put any "
                      "comment on a line of its own", line)
    if _CONTINUED_RE.search(text):
        raise _syntax(f"'{text.strip()}' continues on the next line; write the whole directive on one line", line)
    if kind in ("ifdef", "ifndef") and not _ONE_NAME_RE.fullmatch(rest):
        raise _syntax(f"'{shown}': #{kind} takes one name and nothing after it{_OWN_LINE}", line)
    if kind in ("else", "endif") and rest:
        raise _syntax(f"'{shown}': #{kind} takes nothing after it{_OWN_LINE}", line)
    if "{" in before or "}" in before:
        raise _syntax(f"'{shown}' holds a brace; the block's end is found before the compile, which counts braces in a "
                      "condition, so write the condition without one", line)
    return kind, shown


def read_body(body: str, brace_line: int) -> Tuple[List[Tuple[int, str]], List[Tuple[int, str]], List[Segment]]:
    """``(rows, directives, segments)`` of the text between a block's braces, whose opening one is on ``brace_line``:
    its non-blank rows and its directives as ``(line, text)``, and each run of rows that a directive governs. The
    marked source holds each directive as written, so the compiler reads exactly these."""
    lines = [(brace_line + k, text) for k, text in enumerate(body.split("\n")) if text.strip()]
    if "#" not in body:
        return [(line, text.strip()) for line, text in lines], [], []
    end_line = brace_line + body.count("\n")
    rows: List[Tuple[int, str]] = []
    directives: List[Tuple[int, str]] = []
    segments: List[Segment] = []
    strays: List[Tuple[int, str]] = []       # a row that starts with another directive or a misspelt one, or may read as C++
    late: List[InlineSassError] = []         # a directive after a row on its line
    opened: List[Dict[str, Any]] = []        # the #if, #ifdef or #ifndef of each open level
    starts, in_comment = True, False         # whether the next row starts a segment; inside a /* comment
    for line, text in lines:
        began = in_comment
        code, _bodies, in_comment = _scan(text, in_comment)
        got = _directive(text, code, line, on_brace_line=line in (brace_line, end_line), in_comment=began)
        if got is None:
            rows.append((line, text.strip()))
            code = code.strip()
            other = code.startswith(("#", "%:", "??="))
            if other or any(c in code for c in "\"'\\") or code.count("{") != code.count("}"):
                strays.append((line, code))
            if not other and (m := _AFTER_ROW_RE.search(_QUOTED_RE.sub("", code))):
                late.append(_syntax(f"'{m.group().strip()}' shares its line with a row{_OWN_LINE}", line))
            if opened and starts:
                segments.append(Segment(first=line, last=line))
            elif opened:
                segments[-1].last = line
            starts = False
            continue
        kind, shown = got
        if kind.startswith("if"):
            opened.append({"line": line, "text": shown, "else": None})
        elif not opened:
            raise late[0] if late else _syntax(
                f"'{shown}' has no #if, #ifdef or #ifndef above it in this block; a conditional opens and closes inside the "
                "block's braces", line)
        elif kind == "endif":
            opened.pop()
        elif opened[-1]["else"] is not None:
            raise _syntax(f"'{shown}' comes after the #else on line {opened[-1]['else']}; #else is the last branch "
                          "before its #endif", line)
        elif kind == "else":
            opened[-1]["else"] = line
        directives.append((line, text.strip(" \t\r\f\v")))
        starts = True
    if directives and late:
        raise late[0]
    if opened:
        raise _syntax(f"'{opened[-1]['text']}' has no #endif in this block; a conditional opens and closes inside "
                      "the block's braces", opened[-1]["line"])
    for line, code in strays if directives else ():
        # refused here, because a dropped branch is never parsed, and what reads the file's C++ would take a quote, a
        # line's joining backslash or a brace there for its own
        written = code.encode("latin-1").decode("utf-8", "replace")     # as rewrite._u8 reads a row's text
        if any(row.mark is None for row in parse_body([(line, written)], whole=False)):
            raise _syntax(f"'{code}' holds a quote mark, a backslash or an unmatched brace; in a block with a directive "
                          "only a .mark, .begin or .end row may", line)
    return rows, directives, segments


def conditions_reading(blocks: Sequence[Block], names: Iterable[str]) -> Dict[str, int]:
    """``{name: line}``: the first line of a directive in ``blocks`` that holds each of ``names`` outside a comment.
    These are the directives the marked source holds, so every condition the compiler reads is here as it is written;
    what a macro in one expands to is not read."""
    wanted = set(names)
    found: Dict[str, int] = {}
    for block in blocks:
        for line, text in block.directives:
            for name in _NAME_RE.findall(text.split("//", 1)[0])[1:]:       # the first is the directive's word
                if name in wanted:
                    found.setdefault(name, line)
    return found


def _pairs(rows: Sequence[Any]) -> List[Tuple[int, str]]:
    return [r if isinstance(r, tuple) else (r.line, r.text) for r in rows]


def written_rows(rows: Sequence[Any], segments: Sequence[Any], binders: Optional[BinderList] = None,
                 where: str = "") -> List[ParsedRow]:
    """A body parsed as its author wrote it. With ``segments`` those are the rows of every branch, before the
    compile says which lives: each that parses alone. One that does not is refused by the bind when its branch
    lives, in the words it has in a block without a directive."""
    if not segments:
        return parse_body(rows, binders=binders, where=where)
    out: List[ParsedRow] = []
    for line, code in strip_comments(_pairs(rows)):
        try:
            out += parse_body([(line, code)], binders=binders, whole=False)
        except InlineSassError:
            pass
    return out


def has_word(rows: Sequence[Any]) -> bool:
    """Whether a row of any branch is a raw ``.word``: a pasted one is two rows, so it never parses alone."""
    return any(_WORD_ROW_RE.match(code) for _line, code in strip_comments(_pairs(rows)))


def live_block(block: Block, dropped: Sequence[Tuple[int, int]]) -> Block:
    """``block`` with the rows and marks of one compiled instance, whose preprocessor ``dropped`` the rows from the
    first to the last line of each pair (matcher.Instance.dropped)."""
    body = [r for r in block.body if not within(dropped, r.line)]
    if dropped and not any(code.strip() for _line, code in strip_comments(_pairs(body))):
        where = ", ".join(line_span(first, last) for first, last in dropped)
        raise InlineSassError("empty_body", f"the preprocessor dropped every row of this __sass__ block ({where}); "
                              "keep an instruction row outside the conditional, or put the #if around the whole block",
                              line=dropped[0][0])
    return replace(block, body=body, marks=[m for m in block.marks if not within(dropped, m["line"])], directives=[],
                   segments=[])


def within(spans: Sequence[Sequence[int]], line: int) -> bool:
    """Whether ``line`` is on or between the two lines of one of ``spans``."""
    return any(first <= line <= last for first, last in spans)
