"""The textual pre-pass: ``__sass__`` blocks -> marker loops + manifest (docs/INLINE_SASS_CONTRACT.md §3, §13).

Binders go through unaligned shared offsets inside ``do { ... } while (clock() & 3)``; ptxas folds each offset
into an STS/LDS immediate, which the matcher reads back. A replacement spans exactly its block's lines, each
binder's glue on its own line, so nvcc's attribution survives the patch. Sources are bytes, read latin-1 1:1.
"""
from __future__ import annotations

import bisect
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .errors import InlineSassError
from . import arrays, bracket, conditionals, cycles, rawword, ref_blocks
from .markerscan import (ID_MARKER, has_marker_loop, marker_loop_origin,  # noqa: F401
                         marker_loops, reread_directive)
from .manifest import (Binder, Block, BodyRow, Manifest, Marker, Segment, sha256_hex)
from .syntax import (CYCLES_HIDDEN, DEFAULT_SCHED_MODE, DIRECTIVE_KINDS, EXIT_OPCODES,
                     PRINT_CYCLES_MAX, BinderList, BinderSpec, is_digit_separator, mark_name_why, parse_binders,
                     parse_body, print_text_ok, sync_barrier_id)

__all__ = ["RewriteResult", "ReferenceResult", "rewrite_source", "scan_as_built",
           "rewrite_reference", "SUB32_MESSAGE", "TOKEN", "TRACE_TOKEN",
           "DIFF_TOKEN", "BLOCK_TOKENS", "TRACE_BLANK", "MARK_TOKEN",
           "KSCOPE_TOKENS", "has_kscope_token", "has_marker_loop",
           "marker_loop_origin", "marker_loops", "reread_directive"]

TOKEN = "__sass__"
# The CUDA-vs-CUDA block `__trace_diff__(in(x), out(y)) { A } else { B }`: a build compiles A, a block
# trace diffs both.
DIFF_TOKEN = "__trace_diff__"
# Not C++: every build rewrites it, blanked or expanded into probes (tracepoints.py).
TRACE_TOKEN = "__trace__"
# Shorter than the shortest call (`__trace__(x)`), so the blank always pads to the original width.
TRACE_BLANK = "((void)0)"
# A Timeline mark `__mark__("name");` (docs/KTIME_PLAN.md D2.4), blanked by every build; RewriteResult.source_marks
# records where it was.
MARK_TOKEN = "__mark__"
# Tokens that run no code, so a mark after them still precedes the line's first row.
_LEAD_FREE = frozenset(("{", "}", "else", "do"))
# What can end or extend a preprocessor directive (Scanner._skip_preproc): a comment, a literal or a newline
_PREPROC_STOP = re.compile(r"/[/*]|[\"'\n]")
#: A mark after one of these on its line would time the test, not its block.
_LEAD_FLOW = frozenset(("if", "for", "while", "switch"))
# Every KernelScope token a build must consume before nvcc runs.
KSCOPE_TOKENS = (TOKEN, DIFF_TOKEN, TRACE_TOKEN, MARK_TOKEN, *bracket.TOKENS, ref_blocks.TOKEN)

# Every block-opening token, by kind.
BLOCK_TOKENS = {TOKEN: "sass", DIFF_TOKEN: "diff"}

#: The static_assert text for a binder that is not 4, 8 or 16 bytes.
SUB32_MESSAGE = ("inline SASS: a binder must be 4, 8, 16 or 32 bytes; pack smaller values "
                 "into a 32-bit variable (32 bytes need the _2x128 suffix)")
#: The static_assert text for a width suffix that does not match sizeof.
WIDTH_MESSAGE = "inline SASS: {binder} asserts {bits} bits but sizeof({name}) is not {nbytes} bytes"


@dataclass
class RewriteResult:
    marked: bytes            # == src when no block (fast path, byte-identical)
    manifest: Manifest       # empty blocks list when no block
    next_counter: int
    file_label: str = "<src>"  # the marked file keeps the user's name (contract §13)
    # every __trace_diff__ block {id, line, end_line, brace_line, close_line}: traceable, never patched
    diff_blocks: List[Dict[str, int]] = field(default_factory=list)
    # every __mark__ in source order (D2.4): {name, file, line, col, next_line, prev_line}
    source_marks: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def marked_filename(self) -> str:
        """Basename for the marked source: the user's file name whenever one is known (contract §13)."""
        base = os.path.basename(self.file_label.replace("\\", "/"))
        if not base or base == "<src>" or "<" in base or ">" in base:
            return "marked.cu"
        return base


@dataclass
class _RawBlock:
    start: int          # offset of the `__sass__` / `__trace_diff__` token
    paren_open: int
    paren_close: int
    brace_open: int
    brace_close: int    # offset of the closing `}` (inclusive end = brace_close + 1)
    else_kw: int = -1  # the optional else { ... } reference clause (docs/INLINE_SASS.md §14)
    else_brace_open: int = -1
    else_brace_close: int = -1
    # "sass" (machine instructions, patched) or "diff" (both bodies plain CUDA)
    kind: str = "sass"

    @property
    def is_diff(self) -> bool:
        return self.kind == "diff"

    @property
    def token(self) -> str:
        return DIFF_TOKEN if self.kind == "diff" else TOKEN

    @property
    def has_ref(self) -> bool:
        return self.else_kw >= 0

    @property
    def region_end(self) -> int:
        return self.else_brace_close if self.has_ref else self.brace_close


@dataclass(frozen=True)
class SourceBlockKind:
    """A block whose body is plain CUDA the build keeps, which the scanner walks into, so a ``__sass__``
    block, ``__trace__`` or ``__mark__`` inside it is found as anywhere else. ``args``: "string" for one
    plain string literal in parentheses, "string_names" for one followed by comma-separated variable names,
    "clk" for no parentheses, or a string or an lvalue in them followed by such names (bracket.py), "none"
    for no parentheses. ``else_clause``: "never" (an ``else`` after the body is C++'s), "optional" or
    "required"."""
    kind: str
    args: str
    else_clause: str = "never"
    #: what the refusals tell the author to write, when the generic shape says too little
    shape: str = ""


#: every source block, by token; the rewriter lowers each kind (``_lower_clk``)
SOURCE_BLOCKS = {**{tok: SourceBlockKind("clk", args="clk", shape=bracket.SHAPE) for tok in bracket.TOKENS},
                 # lowered before anything else, to one branch per side (ref_blocks.py)
                 ref_blocks.TOKEN: SourceBlockKind("ref", args="none", else_clause="required",
                                                   shape=ref_blocks.SHAPE)}


@dataclass
class _SourceBlock:
    kind: str
    token: str
    start: int          # offset of the token
    brace_open: int
    brace_close: int    # offset of the body's closing `}`
    paren_open: int = -1
    paren_close: int = -1
    text: Optional[str] = None   # args "string", "string_names" and "clk": the literal's contents
    names: List[str] = field(default_factory=list)   # args "string_names" and "clk": the names after it
    store: Optional[str] = None  # args "clk": the lvalue the count is written to, in place of the string
    else_kw: int = -1
    else_brace_open: int = -1
    else_brace_close: int = -1


@dataclass
class _RawTrace:
    start: int          # offset of the `__trace__` token
    paren_open: int
    paren_close: int    # offset of the matching ')'

    @property
    def region_end(self) -> int:
        return self.paren_close


@dataclass
class _RawMark:
    start: int          # offset of the `__mark__` token
    paren_close: int    # offset of the ')' (the blank covers start..here)
    semi: int           # offset of the ';' that ends the statement
    name: str           # the name as UTF-8 text
    next_line: int      # line of the first code after the ';'
    prev_line: Optional[int]   # line of the statement before, or None
    # code before the mark on its statement's line, braces and else/do left out: the line table has no
    # columns, so that code owns the timed row
    lead: str = ""
    #: the statement before this mark is another ``__mark__``
    adjacent: bool = False
    #: offset of the code it times (a block's token when a block follows)
    next_at: int = -1
    #: the loop keyword (``for``, ``while``, ``do``) when the statement it times is a loop
    loop: str = ""
    #: offset of that loop statement's last character (its body's ``}`` or its ``;``), or -1
    loop_end: int = -1
    #: more code follows that last character on its line
    loop_tail: bool = False
    #: offset of the first code inside that loop's body, or -1
    loop_body: int = -1

    @property
    def region_end(self) -> int:
        return self.paren_close


class Scanner:
    """Depth-counting scanner over the latin-1 text (offsets are byte offsets), skipping comments, literals
    and preprocessor lines."""

    def __init__(self, text: str, file_label: str):
        self.t = text
        self.n = len(text)
        self.file_label = file_label
        self._nl = [i for i, ch in enumerate(text) if ch == "\n"]
        self.marks: List[_RawMark] = []
        # every source block (SOURCE_BLOCKS) in source order; scan() fills it
        self.source_blocks: List[_SourceBlock] = []
        # the code tokens scan() walked past (outside blocks, marks and traces)
        self._tok_at: List[int] = []
        self._tok: List[str] = []
        # where each block, trace or mark that scan() stepped over starts: each is a statement it holds no token of
        self._skipped: List[int] = []

    def line_of(self, pos: int) -> int:
        return bisect.bisect_left(self._nl, pos) + 1

    def col_of(self, pos: int) -> int:
        # 1-based byte column; display only
        k = bisect.bisect_left(self._nl, pos)
        start = self._nl[k - 1] + 1 if k > 0 else 0
        return pos - start + 1

    def refuse(self, message: str, pos: int) -> InlineSassError:
        return InlineSassError("syntax", f"{self.file_label}: {message}",
                               line=self.line_of(pos), col=self.col_of(pos))

    def _skip_line_comment(self, i: int) -> int:
        j = self.t.find("\n", i)
        return self.n if j < 0 else j

    def _skip_block_comment(self, i: int) -> int:
        j = self.t.find("*/", i + 2)
        if j < 0:
            raise self.refuse("unterminated /* comment", i)
        return j + 2

    def _skip_literal(self, i: int) -> int:
        q = self.t[i]
        if q == '"' and self._raw_prefix_at(i):
            return self._skip_raw_string(i)
        j = i + 1
        while j < self.n:
            ch = self.t[j]
            if ch == "\\":
                j += 2
                continue
            if ch == q or ch == "\n":
                return j + 1
            j += 1
        return self.n

    def _raw_prefix_at(self, i: int) -> bool:
        """Does the quote at ``i`` open a C++ raw string (the identifier before it is exactly a raw prefix)?"""
        k = i - 1
        while k >= 0 and (self.t[k].isalnum() or self.t[k] == "_"):
            k -= 1
        return self.t[k + 1:i] in ("R", "uR", "u8R", "UR", "LR")

    def _skip_raw_string(self, i: int) -> int:
        """``i`` is at the opening quote of ``R"delim( ... )delim"``; only ``)delim"`` ends it."""
        j = self.t.find("(", i + 1)
        if j < 0 or j - i - 1 > 16 or any(ch in ' \\)"\t\r\n' for ch in self.t[i + 1:j]):
            raise self.refuse("malformed raw string literal (no valid delimiter "
                              "before '(')", i)
        close = ")" + self.t[i + 1:j] + '"'
        k = self.t.find(close, j + 1)
        if k < 0:
            raise self.refuse("unterminated raw string literal", i)
        return k + len(close)

    def _skip_preproc(self, i: int) -> int:
        """The offset of the newline that ends the directive at ``i``. A line continuation (\\ + LF or CRLF)
        continues it, and so does a /* */ comment over lines, which the compiler reads as one space before it reads
        directives. A comment or literal is skipped whole, so a "/*" or // in one starts no comment."""
        t = self.t
        while (m := _PREPROC_STOP.search(t, i)) is not None:
            i = m.start()
            if t.startswith("/*", i):
                i = self._skip_block_comment(i)
            elif t.startswith("//", i):
                i = self._skip_line_comment(i)
            elif t[i] in "\"'":
                if is_digit_separator(t, i):
                    i += 1
                    continue
                i = self._skip_literal(i)
                if t[i - 1] == "\n":
                    i -= 1                  # an unterminated literal ends at its line's end
            else:                           # a newline, which a backslash before it continues
                k = i - 2 if t[i - 1] == "\r" else i - 1
                if t[k] != "\\":
                    return i
                i += 1
        return self.n

    def _at_line_start(self, i: int) -> bool:
        k = i - 1
        while k >= 0 and self.t[k] in " \t":
            k -= 1
        return k < 0 or self.t[k] in "\n\r"

    def _skip_ws_and_comments(self, i: int) -> int:
        while i < self.n:
            ch = self.t[i]
            if ch in " \t\r\n":
                i += 1
            elif self.t.startswith("//", i):
                i = self._skip_line_comment(i)
            elif self.t.startswith("/*", i):
                i = self._skip_block_comment(i)
            else:
                break
        return i

    def _match_bracket(self, i: int, open_ch: str, close_ch: str, *, literals: bool,
                       preproc: bool = False) -> int:
        """``i`` is at ``open_ch``; return the offset of its matching close. ``preproc``: a preprocessor
        line is not code (a CUDA body's ``#define CLOSE }``)."""
        depth = 0
        j = i
        while j < self.n:
            ch = self.t[j]
            if preproc and ch == "#" and self._at_line_start(j):
                j = self._skip_preproc(j)
                continue
            if self.t.startswith("//", j):
                j = self._skip_line_comment(j)
                continue
            if self.t.startswith("/*", j):
                j = self._skip_block_comment(j)
                continue
            if literals and ch == "'" and is_digit_separator(self.t, j):
                j += 1                      # C++14 digit separator (1'000)
                continue
            if literals and ch in "\"'":
                j = self._skip_literal(j)
                continue
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return j
            j += 1
        raise self.refuse(f"unterminated '{open_ch}' (no matching '{close_ch}')", i)

    def blocks(self) -> List[_RawBlock]:
        return self.scan()[0]

    def scan(self) -> Tuple[List[_RawBlock], List["_RawTrace"]]:
        """Every block and ``__trace__`` call in source order. A token inside a parsed block is skipped;
        tracepoints.build_plan refuses those by name."""
        out: List[_RawBlock] = []
        marks: List[_RawTrace] = []
        self.marks = []
        self.source_blocks = []
        self._tok_at, self._tok, self._skipped = [], [], []
        # the last code character and its offset: decides whether a __mark__ is a statement
        last: Tuple[str, int] = ("", -1)
        i = 0
        t = self.t
        while i < self.n:
            ch = t[i]
            if t.startswith("//", i):
                i = self._skip_line_comment(i)
            elif t.startswith("/*", i):
                i = self._skip_block_comment(i)
            elif ch == "'" and is_digit_separator(t, i):
                i += 1                      # C++14 digit separator (1'000)
            elif ch in "\"'":
                j = self._skip_literal(i)
                last = ('"', j - 1)
                self._tok_at.append(i)
                self._tok.append('""')
                i = j
            elif ch == "#" and self._at_line_start(i):
                i = self._skip_preproc(i)
            elif ch == "_" and t.startswith(DIFF_TOKEN, i) \
                    and _is_token_boundary(t, i, i + len(DIFF_TOKEN)):
                self._skipped.append(i)
                out.append(self._block_at(i, kind="diff"))
                i = out[-1].region_end + 1
                last = ("}", i - 1)
            elif ch == "_" and t.startswith(TOKEN, i) and _is_token_boundary(t, i, i + len(TOKEN)):
                self._skipped.append(i)
                out.append(self._block_at(i))
                i = out[-1].region_end + 1
                last = ("}", i - 1)
            elif ch == "_" and (src_tok := _source_token(t, i)) is not None:
                sb = self._source_block_at(i, src_tok)
                self.source_blocks.append(sb)
                # the body is code: walk into it, and keep its `{` so the brace tokens still pair up
                self._tok_at.append(sb.brace_open)
                self._tok.append("{")
                i = sb.brace_open + 1
                last = ("{", sb.brace_open)
            elif ch == "_" and t.startswith(TRACE_TOKEN, i) \
                    and _is_token_boundary(t, i, i + len(TRACE_TOKEN)):
                self._skipped.append(i)
                marks.append(self._trace_at(i))
                i = marks[-1].region_end + 1
                last = (")", i - 1)
            elif ch == "_" and t.startswith(MARK_TOKEN, i) \
                    and _is_token_boundary(t, i, i + len(MARK_TOKEN)):
                self._skipped.append(i)
                self.marks.append(self._mark_at(i, last))
                i = self.marks[-1].region_end + 1
                last = (")", i - 1)
            elif ch.isalnum() or ch == "_":
                j = i + 1
                while j < self.n and (t[j].isalnum() or t[j] == "_"):
                    j += 1
                last = ("a", j - 1)
                self._tok_at.append(i)
                self._tok.append(t[i:j])
                i = j
            else:
                if ch not in " \t\r\n\f\v":
                    last = (ch, i)
                    self._tok_at.append(i)
                    self._tok.append(ch)
                i += 1
        return out, marks

    def _next_code(self, i: int) -> int:
        """First code offset at or after ``i``, past whitespace, comments and preprocessor lines."""
        while i < self.n:
            j = self._skip_ws_and_comments(i)
            if j < self.n and self.t[j] == "#" and self._at_line_start(j):
                i = self._skip_preproc(j)
                continue
            return j
        return self.n

    def _mark_at(self, i: int, last: Tuple[str, int]) -> "_RawMark":
        """``__mark__("name");`` at ``i``; ``last`` is the code character before it."""
        t = self.t
        shape = ('a Timeline mark is the statement __mark__("name"); with a '
                 'name of 1-80 printable characters')
        j = self._skip_ws_and_comments(i + len(MARK_TOKEN))
        if j >= self.n or t[j] != "(":
            raise self.refuse(f"'{MARK_TOKEN}' must be followed by "
                              f"(\"name\"): {shape}", i)
        k = self._skip_ws_and_comments(j + 1)
        if k >= self.n or t[k] != '"':
            raise self.refuse(f"{MARK_TOKEN} takes one string literal, the "
                              f"mark's name: {shape}", i)
        e = k + 1
        while e < self.n and t[e] not in '"\\\n':
            e += 1
        if e >= self.n or t[e] != '"':
            raise self.refuse(f"{MARK_TOKEN}'s name must be one plain string "
                              "literal with no escape or line break: "
                              f"{shape}", i)
        name = _u8(t[k + 1:e])
        why = mark_name_why(name)
        if why is not None:
            raise self.refuse(f"{MARK_TOKEN}(\"{name}\"): {why}", i)
        m = self._skip_ws_and_comments(e + 1)
        if m >= self.n or t[m] != ")":
            raise self.refuse(f"{MARK_TOKEN} takes exactly one argument, the "
                              f"name: {shape}", i)
        p = self._skip_ws_and_comments(m + 1)
        if p >= self.n or t[p] != ";":
            raise self.refuse(f"{MARK_TOKEN}(\"{name}\") must end with ';': "
                              f"{shape}", i)
        prev_ch, prev_at = last
        if prev_ch not in (";", "{", "}", ":"):
            raise InlineSassError(
                "mark_scope",
                f"{self.file_label}: {MARK_TOKEN}(\"{name}\") must be its own "
                "statement in a braced block (after ';', '{', '}' or a label). As the body of an "
                "unbraced if, else or loop it would time a condition, not a point: brace the body",
                line=self.line_of(i), col=self.col_of(i))
        q = self._next_code(p + 1)
        # marks right behind this one time the same next statement (adjacent marks share a row)
        while q < self.n and t.startswith(MARK_TOKEN, q) \
                and _is_token_boundary(t, q, q + len(MARK_TOKEN)):
            end = self._mark_stmt_end(q)
            if end is None:
                break                       # malformed: its own scan refuses it
            q = self._next_code(end + 1)
        if q >= self.n or t[q] == "}":
            raise InlineSassError(
                "mark_scope",
                f"{self.file_label}: {MARK_TOKEN}(\"{name}\") must come before a "
                "statement in its block: a mark times arrival at the next statement, and "
                + ("the file ends here" if q >= self.n else
                   f"line {self.line_of(q)} closes the block")
                + ". Move it above a statement",
                line=self.line_of(i), col=self.col_of(i))
        line = self.line_of(i)
        next_line = self.line_of(q)
        prev_line = self.line_of(prev_at) if prev_ch in (";", "}") else None
        if next_line == line and prev_line == line:
            raise InlineSassError(
                "mark_scope",
                f"{self.file_label}: {MARK_TOKEN}(\"{name}\") shares line {line} "
                "with statements before AND after it; the line table has no columns, "
                "so the two cannot be told apart. Put the mark on its own line",
                line=line, col=self.col_of(i))
        lead = self._lead_code(i, q)
        if lead and _LEAD_FLOW.intersection(self._lead_tokens(i, q)):
            raise InlineSassError(
                "mark_scope",
                f"{self.file_label}: {MARK_TOKEN}(\"{name}\") shares line {next_line} with "
                f"`{lead}` before its statement; the line table has no columns, so the mark "
                "would be timed at that line's first row, the test, which every warp reaches, "
                "not at the statement inside its block. Put the marked statement on its own line",
                line=line, col=self.col_of(i))
        adjacent = bool(self.marks) and last == (";", self.marks[-1].semi)
        s = self._past_pragma_ops(q)        # `_Pragma("unroll 1") for ...` emits no code
        loop = next((kw for kw in _LOOP_KEYWORDS if t.startswith(kw, s)
                     and _is_token_boundary(t, s, s + len(kw))), "")
        loop_end = self._stmt_end(s) if loop else -1
        after = self._next_code(loop_end + 1) if loop_end >= 0 else self.n
        while after < self.n and t[after] in "};" and self.line_of(after) == self.line_of(loop_end):
            after = self._next_code(after + 1)
        if loop and s != q:
            next_line = self.line_of(s)
        return _RawMark(start=i, paren_close=m, semi=p, name=name,
                        next_line=next_line, prev_line=prev_line, lead=lead,
                        adjacent=adjacent, next_at=q, loop=loop, loop_end=loop_end,
                        # closing braces and empty statements emit no row of their own
                        loop_tail=after < self.n and self.line_of(after) == self.line_of(loop_end),
                        loop_body=self._body_at(s, loop) if loop_end >= 0 else -1)

    def _body_at(self, s: int, kw: str) -> int:
        """Offset of the first code inside the body of the loop statement at ``s``, or -1."""
        t = self.t
        try:
            if kw == "do":
                b = self._next_code(s + 2)
            else:
                o = self._next_code(s + len(kw))
                b = self._next_code(self._match_bracket(o, "(", ")", literals=True) + 1)
            b = self._past_pragma_ops(b)
            if b < self.n and t[b] == "{":
                b = self._next_code(b + 1)
        except InlineSassError:
            return -1
        return b if b < self.n and t[b] != "}" else -1

    def _past_pragma_ops(self, q: int) -> int:
        """The first code offset at or after ``q`` past ``_Pragma(...)`` operators."""
        t = self.t
        while t.startswith("_Pragma", q) and _is_token_boundary(t, q, q + 7):
            o = self._next_code(q + 7)
            if o >= self.n or t[o] != "(":
                return q
            try:
                q = self._next_code(self._match_bracket(o, "(", ")", literals=True) + 1)
            except InlineSassError:
                return q
        return q

    def _stmt_end(self, q: int) -> int:
        """Offset of the last character of the statement at ``q`` (a loop's body ``}``, a
        plain statement's ``;``), or -1 when it does not read as one."""
        try:
            return self._stmt_end_at(q, 0)
        except InlineSassError:
            return -1

    def _stmt_end_at(self, q: int, nest: int) -> int:
        t = self.t
        q = self._past_pragma_ops(q)
        if q >= self.n or nest > 64:
            return -1
        if t[q] == "{":
            return self._match_bracket(q, "{", "}", literals=True, preproc=True)
        kw = next((k for k in ("for", "while", "do", "if", "switch") if t.startswith(k, q)
                   and _is_token_boundary(t, q, q + len(k))), None)
        if kw == "do":
            body = self._stmt_end_at(self._next_code(q + 2), nest + 1)
            w = self._next_code(body + 1) if body >= 0 else self.n
            if not (t.startswith("while", w) and _is_token_boundary(t, w, w + 5)):
                return -1
            o = self._next_code(w + 5)
            if o >= self.n or t[o] != "(":
                return -1
            semi = self._next_code(self._match_bracket(o, "(", ")", literals=True) + 1)
            return semi if semi < self.n and t[semi] == ";" else -1
        if kw is not None:
            o = self._next_code(q + len(kw))
            if kw == "if" and t.startswith("constexpr", o) and _is_token_boundary(t, o, o + 9):
                o = self._next_code(o + 9)
            if o >= self.n or t[o] != "(":
                return -1
            end = self._stmt_end_at(
                self._next_code(self._match_bracket(o, "(", ")", literals=True) + 1), nest + 1)
            if kw == "if" and end >= 0:
                e = self._next_code(end + 1)
                if t.startswith("else", e) and _is_token_boundary(t, e, e + 4):
                    return self._stmt_end_at(self._next_code(e + 4), nest + 1)
            return end
        j = q                               # a plain statement: up to its ';'
        while j < self.n:
            ch = t[j]
            if ch in "({[":
                j = self._match_bracket(j, ch, {"(": ")", "{": "}", "[": "]"}[ch],
                                        literals=True) + 1
                continue
            if ch in "\"'":
                j = self._skip_literal(j)
                continue
            if t.startswith("//", j) or t.startswith("/*", j):
                j = self._skip_ws_and_comments(j)
                continue
            if ch == ";":
                return j
            if ch == "}":
                return -1
            j += 1
        return -1

    def _mark_stmt_end(self, i: int) -> Optional[int]:
        """The ';' ending a well-formed ``__mark__("name");`` at ``i``, else None."""
        t, n = self.t, self.n
        j = self._skip_ws_and_comments(i + len(MARK_TOKEN))
        if j >= n or t[j] != "(":
            return None
        k = self._skip_ws_and_comments(j + 1)
        if k >= n or t[k] != '"':
            return None
        e = k + 1
        while e < n and t[e] not in '"\\\n':
            e += 1
        if e >= n or t[e] != '"':
            return None
        if mark_name_why(_u8(t[k + 1:e])) is not None:
            return None                     # _mark_at refuses the name itself
        m = self._skip_ws_and_comments(e + 1)
        if m >= n or t[m] != ")":
            return None
        p = self._skip_ws_and_comments(m + 1)
        return p if p < n and t[p] == ";" else None

    def _lead_items(self, i: int, q: int) -> List[Tuple[int, str]]:
        """``(offset, token)`` of the code before the mark at ``i`` on its statement's line (``q``), braces,
        else and do left out; [] when the statement starts its own line."""
        if self.line_of(q) != self.line_of(i):
            return []
        k = bisect.bisect_left(self._nl, i)
        start = self._nl[k - 1] + 1 if k > 0 else 0
        lo = bisect.bisect_left(self._tok_at, start)
        hi = bisect.bisect_left(self._tok_at, i)
        items = [(a, x) for a, x in zip(self._tok_at[lo:hi], self._tok[lo:hi]) if x not in _LEAD_FREE]
        if items and items[0][1] in ("case", "default") \
                and any(x == ":" for _a, x in items):
            at = next(n for n, (_a, x) in enumerate(items) if x == ":")
            items = items[at + 1:]                  # a label runs no code
        return items

    def _lead_tokens(self, i: int, q: int) -> List[str]:
        return [x for _a, x in self._lead_items(i, q)]

    def _lead_code(self, i: int, q: int) -> str:
        """:meth:`_lead_items` as source text ("" for none)."""
        items = self._lead_items(i, q)
        if not items:
            return ""
        text = self.t[items[0][0]:i]
        text = re.sub(r"__mark__\s*\(\s*\"[^\"]*\"\s*\)\s*;", " ", text)
        text = re.sub(r"/\*.*?\*/|//[^\n]*", " ", text, flags=re.S)
        text = " ".join(text.split()).rstrip("{ ")
        return text[:77] + "..." if len(text) > 80 else text

    def _trace_at(self, i: int) -> "_RawTrace":
        j = self._skip_ws_and_comments(i + len(TRACE_TOKEN))
        if j >= self.n or self.t[j] != "(":
            raise self.refuse(
                "'__trace__' must be followed by '(' one or more expressions "
                "')'; write __trace__(x) or __trace__(x, y)", i)
        pc = self._match_bracket(j, "(", ")", literals=True)
        return _RawTrace(start=i, paren_open=j, paren_close=pc)

    def _block_at(self, i: int, kind: str = "sass") -> _RawBlock:
        tok = DIFF_TOKEN if kind == "diff" else TOKEN
        j = self._skip_ws_and_comments(i + len(tok))
        if j >= self.n or self.t[j] != "(":
            raise self.refuse(f"'{tok}' must be followed by '(' binders ')' '{{' body '}}'; "
                              f"write {tok}(in(x), out(y)) {{ ... }}"
                              + (" else { ... }" if kind == "diff" else ""), i)
        pc = self._match_bracket(j, "(", ")", literals=True)
        k = self._skip_ws_and_comments(pc + 1)
        if k >= self.n or self.t[k] != "{":
            raise self.refuse(f"'{tok}( ... )' must be followed by '{{' body '}}'", i)
        # a diff body is CUDA and may hold literals; a SASS body may not, so a ' operand cannot swallow it
        bc = self._match_bracket(k, "{", "}", literals=(kind == "diff"))
        rb = _RawBlock(start=i, paren_open=j, paren_close=pc, brace_open=k, brace_close=bc, kind=kind)
        self._refuse_marks_in(k + 1, bc, "diff" if kind == "diff" else "sass")
        if kind == "diff":
            # the scanner does not walk a diff block's CUDA body, so a source block there would reach nvcc
            self._refuse_nested_in(k + 1, bc, tuple(SOURCE_BLOCKS), f"a {DIFF_TOKEN} block's body",
                                   "time the diff block from outside it instead")
        # An `else` right after a block always belongs to it (C++ never puts one after a compound
        # statement); a braceless if-body needs braces to keep a C++ else.
        e = self._skip_ws_and_comments(bc + 1)
        if self.t.startswith("else", e) and _is_token_boundary(self.t, e, e + 4):
            eb = self._skip_ws_and_comments(e + 4)
            if eb >= self.n or self.t[eb] != "{":
                raise self.refuse(
                    f"'else' after a {tok} block opens its reference path "
                    "and must be followed by '{ CUDA statements }'; write "
                    f"{tok}( ... ) {{ ... }} else {{ ... }} (a C++ else that "
                    "belongs to an if needs braces around the if-body)", e)
            ebc = self._match_bracket(eb, "{", "}", literals=True)
            body = self.t[eb + 1:ebc]
            self._refuse_marks_in(eb + 1, ebc, "diff" if kind == "diff" else "ref")
            self._refuse_nested_in(eb + 1, ebc, (*BLOCK_TOKENS, *SOURCE_BLOCKS), "an 'else' reference body",
                                   "the reference is the other path, and a block nested in it would have no "
                                   "side of its own")
            rb.else_kw, rb.else_brace_open, rb.else_brace_close = e, eb, ebc
        # a diff block without its second path would just be a scope
        if kind == "diff" and not rb.has_ref:
            raise self.refuse(
                f"'{DIFF_TOKEN}' compares TWO code paths, so it must be "
                "followed by 'else { ... }': write "
                f"{DIFF_TOKEN}(in(x), out(y)) {{ y = <one way>; }} "
                "else { y = <the other way>; }", i)
        return rb

    def _refuse_nested_in(self, lo: int, hi: int, tokens: Tuple[str, ...], where: str, why: str) -> None:
        """Refuse a block token among ``tokens`` in the code of ``self.t[lo:hi]``."""
        body = self.t[lo:hi]
        for nested in tokens:
            if nested not in body:
                continue
            try:
                offs = code_token_offsets(body.encode("latin-1"), file_label=self.file_label, token=nested)
            except InlineSassError:
                offs = [0]                      # unwalkable: fail closed
            if offs:
                raise self.refuse(f"a {nested} block inside {where} is not allowed; {why}", lo + offs[0])

    def _source_block_at(self, i: int, tok: str) -> _SourceBlock:
        kind = SOURCE_BLOCKS[tok]
        shape = {"string": f"{tok}(\"text\") {{ CUDA }}", "string_names": f"{tok}(\"text\", x, y) {{ CUDA }}",
                 "clk": f"{tok} {{ CUDA }}", "none": f"{tok} {{ CUDA }}"}[kind.args]
        if kind.else_clause == "required":
            shape += " else { CUDA }"
        shape = kind.shape or shape
        j = self._skip_ws_and_comments(i + len(tok))
        po = pc = -1
        text = None
        names: List[str] = []
        store = None
        if kind.args == "clk":
            if j < self.n and self.t[j] == "(":
                po, pc = j, self._match_bracket(j, "(", ")", literals=True)
                text, store, names = self._clk_args(i, tok, po, pc, shape)
                j = self._skip_ws_and_comments(pc + 1)
        elif kind.args != "none":
            if j >= self.n or self.t[j] != "(":
                raise self.refuse(f"'{tok}' must be followed by a string in parentheses; write {shape}", i)
            po, pc = j, self._match_bracket(j, "(", ")", literals=True)
            m = re.fullmatch(r'\s*"([^"\\]*)"\s*(?:,(.*))?', self.t[po + 1:pc], re.S)
            if m is None or not print_text_ok(m.group(1)):
                raise self.refuse(f"'{tok}' takes one plain string of printable ASCII, at most "
                                  f"{PRINT_CYCLES_MAX} characters, without quotes or backslashes inside; write "
                                  f"{shape}", i)
            text = m.group(1)
            if m.group(2) is not None:
                names = [x.strip() for x in m.group(2).split(",")]
                bad = next((x for x in names if not re.fullmatch(r"[A-Za-z_]\w*", x)), None)
                if kind.args == "string" or bad is not None or len(set(names)) != len(names):
                    raise self.refuse(f"'{tok}' takes the text, then the names of distinct variables in scope"
                                      + (f", not '{bad}'" if bad else "") + f"; write {shape}", i)
            j = self._skip_ws_and_comments(pc + 1)
        if j >= self.n or self.t[j] != "{":
            raise self.refuse(f"'{tok}' must be followed by its body; write {shape}", i)
        sb = _SourceBlock(kind=kind.kind, token=tok, start=i, brace_open=j,
                          brace_close=self._match_bracket(j, "{", "}", literals=True, preproc=True),
                          paren_open=po, paren_close=pc, text=text, names=names, store=store)
        if kind.else_clause != "never":
            e = self._skip_ws_and_comments(sb.brace_close + 1)
            if self.t.startswith("else", e) and _is_token_boundary(self.t, e, e + 4):
                eb = self._skip_ws_and_comments(e + 4)
                if eb >= self.n or self.t[eb] != "{":
                    raise self.refuse(f"the 'else' of a {tok} must be followed by its body; write {shape}", e)
                sb.else_kw, sb.else_brace_open = e, eb
                sb.else_brace_close = self._match_bracket(eb, "{", "}", literals=True, preproc=True)
            elif kind.else_clause == "required":
                raise self.refuse(f"'{tok}' needs its else body; write {shape}", i)
        return sb

    def _clk_args(self, i: int, tok: str, po: int, pc: int, shape: str
                  ) -> Tuple[Optional[str], Optional[str], List[str]]:
        """A ``__clk__``'s arguments (bracket.py) -> (the text it prints, or None; the lvalue it writes the
        count to, or None; the names after either). A string prints, anything else is an lvalue that takes
        the count, as a ``__sass__`` block's out(...) binding does, and no argument prints the bare count."""
        items = _top_level_items(self.t[po + 1:pc])
        if not items:
            return None, None, []
        first, rest = items[0].strip(), [x.strip() for x in items[1:]]
        text = store = None
        if first.startswith('"'):
            m = re.fullmatch(r'"([^"\\]*)"', first)
            if m is None or not print_text_ok(m.group(1)):
                raise self.refuse(f"'{tok}' prints one plain string of printable ASCII, at most {PRINT_CYCLES_MAX} "
                                  f"characters, without quotes or backslashes inside; write {shape}", i)
            text = m.group(1)
        elif not first or re.search(r"[;{}]", first):
            raise self.refuse(f"'{tok}' takes a string to print or an lvalue to write the count to, not "
                              f"'{first}'; write {shape}", i)
        else:
            store = first
        bad = next((x for x in rest if not re.fullmatch(r"[A-Za-z_]\w*", x)), None)
        if bad is not None or len(set(rest)) != len(rest):
            raise self.refuse(f"'{tok}' takes the text or the lvalue, then the names of distinct variables in scope"
                              + (f", not '{bad}'" if bad else "") + f"; write {shape}", i)
        return text, store, rest

    def _refuse_marks_in(self, a: int, b: int, where: str) -> None:
        """Refuse a Timeline mark a block body ``[a, b)`` cannot hold (D2.4): any ``__mark__``, and a
        ``.mark``/``.begin``/``.end`` row in a CUDA body."""
        body = self.t[a:b]
        if MARK_TOKEN in body:
            try:
                offs = code_token_offsets(body.encode("latin-1"),
                                          file_label=self.file_label,
                                          token=MARK_TOKEN)
            except InlineSassError:
                offs = [0]                        # unwalkable: fail closed
            if offs:
                fix = {"sass": "inside a __sass__ block write .mark name "
                               "(it is exact there)",
                       "ref": "an else reference body is the OTHER path, "
                              "with no rows of the timed build; put the mark before or after the block",
                       "diff": "a __trace_diff__ body is one of two paths; "
                               "put the mark before or after the block"}[where]
                raise InlineSassError(
                    "mark_scope",
                    f"{self.file_label}: {MARK_TOKEN} is not allowed here: "
                    f"{fix}", line=self.line_of(a + offs[0]),
                    col=self.col_of(a + offs[0]))
        if where == "sass":
            return
        for k, raw in enumerate(body.split("\n")):
            s = raw.strip()
            if s.startswith((".mark", ".begin", ".end")) and \
                    s.split(None, 1)[0][1:] in DIRECTIVE_KINDS:
                raise InlineSassError(
                    "mark_scope",
                    f"{self.file_label}: '{s.split(None, 1)[0]}' belongs in a __sass__ body; "
                    f"this body is CUDA: use {MARK_TOKEN}(\"name\"); outside the block instead",
                    line=self.line_of(a) + k)


def _top_level_items(s: str) -> List[str]:
    """``s`` split at the commas outside any brackets, string or character literal; [] when it holds only
    space."""
    if not s.strip():
        return []
    items, depth, cur, k = [], 0, [], 0
    while k < len(s):
        ch = s[k]
        if s.startswith("//", k) or s.startswith("/*", k):
            end = s.find("\n" if ch == "/" and s[k + 1] == "/" else "*/", k + 2)
            k = len(s) if end < 0 else end + (0 if s[k + 1] == "/" else 2)
            cur.append(" ")
            continue
        if ch in "\"'":
            end = k + 1
            while end < len(s) and s[end] != ch:
                end += 2 if s[end] == "\\" else 1
            cur.append(s[k:end + 1])
            k = end + 1
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            items.append("".join(cur))
            cur = []
            k += 1
            continue
        cur.append(ch)
        k += 1
    items.append("".join(cur))
    return items


def _source_token(t: str, i: int) -> Optional[str]:
    """The SOURCE_BLOCKS token at ``i``, or None."""
    return next((tok for tok in SOURCE_BLOCKS if t.startswith(tok, i) and _is_token_boundary(t, i, i + len(tok))),
                None)


# a mark right before one of these times the loop's entry (serve/ktime_marks.py:_loop_entry)
_LOOP_KEYWORDS = ("for", "while", "do")


def _is_token_boundary(t: str, a: int, b: int) -> bool:
    before = t[a - 1] if a > 0 else ""
    after = t[b] if b < len(t) else ""
    return not (before.isalnum() or before == "_") and not (after.isalnum() or after == "_")


def _lambda_st(p: str, name: str) -> str:
    return (
        f"auto {p}{name} = [](int off, auto& v) {{ auto t = v; using T = decltype(t); if constexpr "
        f"(sizeof(T) == 4) {{ asm volatile(\"st.shared.u32 [%0], %1;\" :: \"r\"(off), "
        f"\"r\"(__builtin_bit_cast(unsigned, t)) : \"memory\"); }} else if constexpr (sizeof(T) == 8) "
        f"{{ asm volatile(\"st.shared.u64 [%0], %1;\" :: \"r\"(off), \"l\"(__builtin_bit_cast(unsigned "
        f"long long, t)) : \"memory\"); }} else if constexpr (sizeof(T) == 16) {{ uint4 q = "
        f"__builtin_bit_cast(uint4, t); asm volatile(\"st.shared.v4.u32 [%0], {{%1,%2,%3,%4}};\" :: "
        f"\"r\"(off), \"r\"(q.x), \"r\"(q.y), \"r\"(q.z), \"r\"(q.w) : \"memory\"); }} else {{ "
        f"static_assert(sizeof(T) == 0, \"{SUB32_MESSAGE}\"); }} }};"
    )


# a load from a constant shared address is the same in every lane, so ptxas would treat an out or
# inout as warp-uniform and fold the shuffles, votes and branches that read it. Each load is guarded by
# `lanemask_eq != 0`, true in every lane but not provably so, so ptxas knows nothing of the value a lane ends
# with, and an out's register first holds 0. The matcher proves the guard (region._lane_guards). The read is not
# volatile and the test is made here in C, as a bool, not only in each load's asm, so NVVM shares one read and
# one test across a function's blocks (or one per branch arm) and hoists both out of the user's loops. ptxas
# then holds the predicate across the code between blocks, or redoes the read and the test just before a block
# (sm_89, sm_90a), and the mask dies at its test. Starting an out at the mask kept the mask live into every
# marker loop, and a test in each asm let ptxas redo it inside a user's loop around a block: both cost
# registers and left dead rows in those loops (REWRITER_VERSION 2). The test is a bool declaration rather than
# an assignment of `lm != 0u`, which the splitter would hoist onto a line of its own and so shift every later
# line of the split. The rows ptxas leaves outside the marker loops (the S2R, its test and any P2R that saves
# the test) have no reader once the patch replaces the loops, and the patch turns each one it proves dead into
# a run deleted by the lane-glue proof.
LANE_MASK = ('unsigned {prefix}eq; asm("mov.u32 %0, %%lanemask_eq;" : "=r"({prefix}eq)); '
             'bool {prefix}lm = {prefix}eq;')
# A block without the guard (``lane_guard=False``) passes a mask of 1: ptxas folds every guard away, so no lane
# row lands outside the loop. Only for an out that nothing but a printf reads (the __clk__ count): the
# patch cannot delete a hoisted S2R, and one between the body and the close capture would be timed.
LANE_MASK_OFF = 'unsigned {prefix}lm = 1u;'
_LANE_PRED = ".reg .pred p; setp.ne.u32 p, %{n}, 0;"
# a 128-bit out's four registers start at 0 (LANE_MASK)
_ZERO4 = "mov.u32 %0, 0; mov.u32 %1, 0; mov.u32 %2, 0; mov.u32 %3, 0;"


def _lambda_io(p: str, name: str) -> str:
    return (
        f"auto {p}{name} = [](int so, int lo, unsigned lm, auto& v) {{ auto t = v; using T = decltype(t); if "
        f"constexpr (sizeof(T) == 4) {{ unsigned b = __builtin_bit_cast(unsigned, t); asm volatile(\"{{ "
        f"{_LANE_PRED.format(n=3)} st.shared.u32 [%1], %0; @p ld.shared.u32 %0, [%2]; }}\" : \"+r\"(b) : "
        "\"r\"(so), \"r\"(lo), \"r\"(lm) : \"memory\"); v = "
        f"__builtin_bit_cast(T, b); }} else if constexpr (sizeof(T) == 8) {{ unsigned long long b = "
        f"__builtin_bit_cast(unsigned long long, t); asm volatile(\"{{ {_LANE_PRED.format(n=3)} st.shared.u64 "
        f"[%1], %0; @p ld.shared.u64 %0, [%2]; }}\" : \"+l\"(b) : \"r\"(so), \"r\"(lo), \"r\"(lm) : \"memory\"); "
        f"v = __builtin_bit_cast(T, b); }} else if constexpr (sizeof(T) == 16) {{ uint4 q = "
        f"__builtin_bit_cast(uint4, t); asm volatile(\"{{ {_LANE_PRED.format(n=6)} st.shared.v4.u32 [%4], "
        f"{{%0,%1,%2,%3}}; @p ld.shared.v4.u32 {{%0,%1,%2,%3}}, [%5]; }}\" : "
        "\"+r\"(q.x), \"+r\"(q.y), \"+r\"(q.z), \"+r\"(q.w) : \"r\"(so), \"r\"(lo), \"r\"(lm) : \"memory\"); v = "
        f"__builtin_bit_cast(T, q); }} else {{ static_assert(sizeof(T) == 0, \"{SUB32_MESSAGE}\"); }} }};"
    )


def _lambda_out(p: str, name: str) -> str:
    # never read v: an out binder may be uninitialized (UB); __typeof__ names the type without a read. The
    # register starts at 0, the value ptxas must assume a lane keeps when its guard is false (LANE_MASK)
    return (
        f"auto {p}{name} = [](int lo, int eo, unsigned lm, auto& v) {{ using T = __typeof__(v); if constexpr "
        f"(sizeof(T) == 4) {{ unsigned b; asm volatile(\"{{ {_LANE_PRED.format(n=3)} mov.u32 %0, 0; "
        f"@p ld.shared.u32 %0, [%1]; st.shared.u32 [%2], %0; }}\" : \"=r\"(b) : \"r\"(lo), \"r\"(eo), \"r\"(lm) "
        f": \"memory\"); v = __builtin_bit_cast(T, b); }} else if constexpr (sizeof(T) == 8) {{ unsigned long "
        f"long b; asm volatile(\"{{ {_LANE_PRED.format(n=3)} mov.b64 %0, 0; @p ld.shared.u64 %0, "
        "[%1]; st.shared.u64 [%2], %0; }\" : \"=l\"(b) : \"r\"(lo), \"r\"(eo), \"r\"(lm) : \"memory\"); v = "
        f"__builtin_bit_cast(T, b); }} else if constexpr (sizeof(T) == 16) {{ uint4 q; asm "
        f"volatile(\"{{ {_LANE_PRED.format(n=6)} {_ZERO4} "
        f"@p ld.shared.v4.u32 {{%0,%1,%2,%3}}, [%4]; st.shared.v4.u32 [%5], {{%0,%1,%2,%3}}; }}\" : "
        "\"=r\"(q.x), \"=r\"(q.y), \"=r\"(q.z), \"=r\"(q.w) : \"r\"(lo), \"r\"(eo), \"r\"(lm) : \"memory\"); v = "
        f"__builtin_bit_cast(T, q); }} else {{ static_assert(sizeof(T) == 0, \"{SUB32_MESSAGE}\"); }} }};"
    )


def _lambdas_256(p: str, roles: set) -> str:
    """The ``_2x128`` markers: two 128-bit v4 parts (``lo`` bytes 0..15, ``hi`` 16..31), only the helpers
    ``roles`` call."""
    parts = f"struct {p}P {{ uint4 lo, hi; }};"
    st2 = (
        f"auto {p}st2 = [](int o0, int o1, auto& v) {{ auto t = v; using T = decltype(t); "
        f"static_assert(sizeof(T) == 32, \"{SUB32_MESSAGE}\"); {p}P q = __builtin_bit_cast({p}P, t); "
        f"asm volatile(\"st.shared.v4.u32 [%0], {{%1,%2,%3,%4}};\" :: \"r\"(o0), \"r\"(q.lo.x), \"r\"(q.lo.y), "
        f"\"r\"(q.lo.z), \"r\"(q.lo.w) : \"memory\"); "
        f"asm volatile(\"st.shared.v4.u32 [%0], {{%1,%2,%3,%4}};\" :: \"r\"(o1), \"r\"(q.hi.x), \"r\"(q.hi.y), "
        f"\"r\"(q.hi.z), \"r\"(q.hi.w) : \"memory\"); }};"
    )
    io_half = (f"\"{{ {_LANE_PRED.format(n=6)} st.shared.v4.u32 [%4], {{%0,%1,%2,%3}}; @p ld.shared.v4.u32 "
               f"{{%0,%1,%2,%3}}, [%5]; }}\"")
    io2 = (
        f"auto {p}io2 = [](int s0, int s1, int l0, int l1, unsigned lm, auto& v) {{ auto t = v; using T = "
        f"decltype(t); static_assert(sizeof(T) == 32, \"{SUB32_MESSAGE}\"); {p}P q = __builtin_bit_cast({p}P, t); "
        f"asm volatile({io_half} : \"+r\"(q.lo.x), \"+r\"(q.lo.y), \"+r\"(q.lo.z), \"+r\"(q.lo.w) : \"r\"(s0), "
        f"\"r\"(l0), \"r\"(lm) : \"memory\"); "
        f"asm volatile({io_half} : \"+r\"(q.hi.x), \"+r\"(q.hi.y), \"+r\"(q.hi.z), \"+r\"(q.hi.w) : \"r\"(s1), "
        f"\"r\"(l1), \"r\"(lm) : \"memory\"); "
        f"v = __builtin_bit_cast(T, q); }};"
    )
    # never read v in out2 either (UB)
    out_half = (f"\"{{ {_LANE_PRED.format(n=6)} {_ZERO4} "
                f"@p ld.shared.v4.u32 {{%0,%1,%2,%3}}, [%4]; st.shared.v4.u32 [%5], {{%0,%1,%2,%3}}; }}\"")
    out2 = (
        f"auto {p}out2 = [](int l0, int l1, int e0, int e1, unsigned lm, auto& v) {{ using T = __typeof__(v); "
        f"static_assert(sizeof(T) == 32, \"{SUB32_MESSAGE}\"); {p}P q; "
        f"asm volatile({out_half} : \"=r\"(q.lo.x), \"=r\"(q.lo.y), \"=r\"(q.lo.z), \"=r\"(q.lo.w) : \"r\"(l0), "
        f"\"r\"(e0), \"r\"(lm) : \"memory\"); "
        f"asm volatile({out_half} : \"=r\"(q.hi.x), \"=r\"(q.hi.y), \"=r\"(q.hi.z), \"=r\"(q.hi.w) : \"r\"(l1), "
        f"\"r\"(e1), \"r\"(lm) : \"memory\"); "
        f"v = __builtin_bit_cast(T, q); }};"
    )
    picked = [parts]
    if "in" in roles:
        picked.append(st2)
    if "inout" in roles:
        picked.append(io2)
    if "out" in roles:
        picked.append(out2)
    return " ".join(picked)


# Array binders (docs/INLINE_SASS.md §26). The length may be the compiler's alone (a #define or a constexpr in
# the declaration), so every loop over an array runs inside a captureless lambda that reads it from the array's
# type, and _Pragma("unroll") (a pragma cannot stand mid-line) unrolls it whole: each element's marker then has
# its own constant offset, as a scalar's does. The lambdas name nothing outside themselves, and every name the
# glue adds carries the block's prefix: ref_<k><role>, ref_<j>wb, ref_<name>, at_<name>, and the element-type
# helper cp (syntax.ARRAY_GLUE_NAMES).
_ARRAY_LEN = "(int)(sizeof({a}) / sizeof({a}[0]))"
_ARRAY_FOR = '_Pragma("unroll") for (int i = 0; i < ' + _ARRAY_LEN.format(a="{a}") + '; ++i)'
#: copy a declared array in from its source, and back out to it; the length is the local array's
_ARRAY_COPY_IN = "[](auto& d, auto&& s) {{ " + _ARRAY_FOR.format(a="d") + " d[i] = s[i]; }}({dst}, {src});"
_ARRAY_COPY_OUT = "[](auto&& d, auto& s) {{ " + _ARRAY_FOR.format(a="s") + " d[i] = s[i]; }}({dst}, {src});"
#: a declared array's element type: its source's element, without reference or const
_ARRAY_CP = "auto {p}cp = [](auto x) {{ return x; }};"


def _array_messages(b: BinderSpec, var: str) -> Dict[str, str]:
    """The static_assert texts of one array binder: each says why and what to write."""
    # the binder is one line (syntax.parse_binders), and its text goes into a string literal
    shown = b.text.replace('"', "'").replace("\\", "/")
    src = "the expression after '='" if b.declared else b.name
    # in_128(v[]) is one character from in_x128(v[])
    x128 = (f"; to hold the array in aligned 128-bit groups, write {b.role}{arrays.ALIGN_SUFFIX}(...)"
            if b.width == 128 else "")
    return {
        "not_array": f"inline SASS: {shown}: {src} is not an array, so its length is unknown (a pointer has none). "
                     f"Declare an array, or write the length: {b.role}({b.name}[N] = ...)",
        "incomplete": f"inline SASS: {shown}: {src} is an array of unknown length (an incomplete type). "
                      f"Give the declaration its length, or write it here: {b.role}({b.name}[N] = ...)",
        "runtime": f"inline SASS: {shown}: the length must be known when the kernel compiles: a number, a macro "
                   "or a constexpr, never a variable",
        "length": f"inline SASS: {shown}: {src} does not have the number of elements the "
                  f"{'count says' if b.count_first else 'brackets say'}",
        "element": f"inline SASS: {shown}: an array element must be 4, 8 or 16 bytes, and must not be an array "
                   "itself (bind one row of a 2-D array, like v[] = m[k])",
        "size": f"inline SASS: {shown}: an array holds 1 to {arrays.MAX_ELEMS} elements and at most "
                f"{arrays.MAX_BYTES} bytes",
        "align": f"inline SASS: {shown}: {arrays.ALIGN_SUFFIX} holds the array in aligned 128-bit groups, so its "
                 "size must be a multiple of 16 bytes; drop the suffix, or bind a length that fills whole groups",
        "width": f"inline SASS: {shown}: the width suffix asserts {b.width} bits per element, and the element "
                 f"is not {(b.width or 0) // 8} bytes{x128}",
        "source": f"inline SASS: {shown}: {src} is neither a pointer nor an array. The block copies the elements "
                  "from contiguous memory, so a class with operator[], such as a strided view, would read other "
                  "memory: copy it into a local array first",
    }


def _array_glue(p: str, b: BinderSpec, var: str, offsets: Dict[Tuple[str, str, int], int], mark: str, *,
                first: bool) -> Tuple[List[str], str, List[str]]:
    """One array binder's glue: (what goes on its line, its marker call in the loop, its write-backs). ``mark``
    names the binder's own marker lambda, which _gen_block defines; ``first`` is the block's first declared
    array, which defines the element-type helper. The glue sits on the binder's line, which is all of it:
    syntax.parse_binders refuses an array binder written across lines."""
    # nvcc includes the standard type traits in its CUDA runtime prelude. Its
    # compiler-specific predicates depend on the *host* GCC version, even in
    # device code. A standard trait keeps the checks on the original source line.
    msg = _array_messages(b, var)
    length_text = b.array.length
    expr = b.expr
    a = b.array
    pre: List[str] = []
    post: List[str] = []

    def check(cond: str, key: str) -> None:
        pre.append(f'static_assert({cond}, "{msg[key]}");')
    if a.length is not None:
        check(f"__builtin_constant_p({length_text})", "runtime")
    if b.declared:
        src = f"{p}ref_{b.name}"
        if first:
            pre.append(_ARRAY_CP.format(p=p))
        pre.append(f"auto&& {src} = ({expr});")
        stype = f"__typeof__({src})"
        # the copies go through &src[0], so a class with operator[] (a strided view) would read other memory
        check(f"::std::is_array<{stype}>::value || ::std::is_pointer<{stype}>::value", "source")
        if a.length is None:
            check(f"::std::is_array<{stype}>::value", "not_array")
            check(f"!::std::is_array<{stype}>::value || ::std::extent<{stype}>::value != 0", "incomplete")
            length = _ARRAY_LEN.format(a=src)
        else:
            check(f"!::std::is_array<{stype}>::value || {_ARRAY_LEN.format(a=src)} == ({length_text})", "length")
            length = f"({length_text})"
        check(f"!::std::is_array<__typeof__({src}[0])>::value", "element")
        init = " = {}" if b.role == "out" else ""
        pre.append(f"decltype({p}cp({src}[0])) {var}[{length}]{init};")
        # the first element's address, taken once: another binder may change a pointer p inside the block, and
        # the write-back still goes where p pointed when the block began, as a scalar out(x = p[0])'s does
        at = f"{p}at_{b.name}"
        pre.append(f"auto* {at} = &{src}[0];")
        if b.role != "out":
            pre.append(_ARRAY_COPY_IN.format(dst=var, src=at))
        if b.role != "in":
            post.append(_ARRAY_COPY_OUT.format(dst=at, src=var))
    else:
        check(f"::std::is_array<__typeof__({var})>::value", "not_array")
        check(f"!::std::is_array<__typeof__({var})>::value || ::std::extent<__typeof__({var})>::value != 0", "incomplete")
        if a.length is not None:
            check(f"{_ARRAY_LEN.format(a=var)} == ({length_text})", "length")
        check(f"!::std::is_array<__typeof__({var}[0])>::value", "element")
    esz = f"sizeof({var}[0])"
    check(f"{esz} == 4 || {esz} == 8 || {esz} == 16", "element")
    check(f"{_ARRAY_LEN.format(a=var)} >= 1 && {_ARRAY_LEN.format(a=var)} <= {arrays.MAX_ELEMS} "
          f"&& sizeof({var}) <= {arrays.MAX_BYTES}", "size")
    if b.width is not None:
        check(f"{esz} == {b.width // 8}", "width")
    if a.align128:
        check(f"sizeof({var}) % 16 == 0", "align")
    return pre, _array_markers(p, b, var, offsets, mark), post


def _array_markers(p: str, b: BinderSpec, var: str, offsets: Dict[Tuple[str, str, int], int], mark: str) -> str:
    """The marker call of one array binder inside the loop: its own marker lambda ``mark``, once per element, or
    once per 128-bit group of an _x128 array (as a uint4 at its class's slot, arrays.GROUP_SLOTS)."""
    st = offsets.get((b.name, "store", 0))
    ld = offsets.get((b.name, "load", 0))
    ec = offsets.get((b.name, "echo", 0))
    if not b.array.align128:
        loop = _ARRAY_FOR.format(a="a")
        if b.role == "in":
            return f"[](auto& a, auto& f) {{ {loop} f({st} + 4 * i, a[i]); }}({var}, {p}{mark});"
        if b.role == "inout":
            return (f"[](auto& a, auto& f, unsigned lm) {{ {loop} f({st} + 4 * i, {ld} + 4 * i, lm, a[i]); }}"
                    f"({var}, {p}{mark}, {p}lm);")
        return (f"[](auto& a, auto& f, unsigned lm) {{ {loop} f({ld} + 4 * i, {ec} + 4 * i, lm, a[i]); }}"
                f"({var}, {p}{mark}, {p}lm);")
    # group g of an array of (4 << c)-byte elements sits at slot 64 * c + g
    slot = f"(4 * ({arrays.GROUP_SLOTS} * (sizeof(a[0]) == 4 ? 0 : sizeof(a[0]) == 8 ? 1 : 2) + g))"
    loop = '_Pragma("unroll") for (int g = 0; g < (int)(sizeof(a) / 16); ++g)'
    # reinterpret_cast keeps const: an out or inout const array stops the compile, as an element write would
    get = "uint4 q; __builtin_memcpy(&q, reinterpret_cast<const char*>(&a[0]) + 16 * g, 16);"
    put = "__builtin_memcpy(reinterpret_cast<char*>(&a[0]) + 16 * g, &q, 16);"
    if b.role == "in":
        return f"[](auto& a, auto& f) {{ {loop} {{ {get} f({st} + {slot}, q); }} }}({var}, {p}{mark});"
    if b.role == "inout":
        return (f"[](auto& a, auto& f, unsigned lm) {{ {loop} {{ {get} f({st} + {slot}, {ld} + {slot}, lm, q); "
                f"{put} }} }}({var}, {p}{mark}, {p}lm);")
    return (f"[](auto& a, auto& f, unsigned lm) {{ {loop} {{ uint4 q; f({ld} + {slot}, {ec} + {slot}, lm, q); "
            f"{put} }} }}({var}, {p}{mark}, {p}lm);")


FENCE = 'asm volatile("membar.cta;" ::: "memory");'
# The BAR.SYNC resource marker, spelled barrier.sync.aligned (the same SASS as bar.sync) so that
# pipeline._is_generated_glue_text can tell it from a user's own bar.sync.
SYNC_BARRIER = 'asm volatile("barrier.sync.aligned {barrier};" ::: "memory");'
# pipeline derives its glue vocabulary from LOOP_TAIL, FENCE and ID_MARKER, so they cannot drift apart.
LOOP_TAIL = " } while (clock() & 3);"
# An asm holding only a PTX comment gives the marker loop an exit block of its own. Without it, a block in
# one arm of a multi-way branch exits straight to the shared join, and ptxas rotates the loop, peeling a
# straight-line copy the matcher refuses (sm_120a, CUDA 13.4).
_LOOP_EXIT = 'asm volatile("// {prefix}loop_exit");'
def _var_of(prefix: str, b: BinderSpec) -> str:
    return f"{prefix}{b.name}" if b.declared else b.name


def _gen_block(block: Block, spec: BinderList, offsets: Dict[Tuple[str, str, int], int],
               *, binder_lines: Dict[str, int], nl: str,
               probes_in: Optional[List[str]] = None,
               probes_out: Optional[List[str]] = None,
               barrier_ids=(), lane_guard: bool = True,
               directives: Sequence[Tuple[int, str]] = ()) -> str:
    """The replacement text of one block, laid out per the module docstring. The trace probes sit right
    before and after the marker do-while, on lines the layout owns; nothing outside a loop body is
    scheduled into it, so they never land in the patched region. ``lane_guard=False``: LANE_MASK_OFF."""
    p = block.prefix
    lo, brace, hi = block.line, block.brace_line, block.end_line
    per: Dict[int, List[str]] = {ln: [] for ln in range(lo, hi + 1)}
    calls: List[str] = []
    # (binder glue line, text): what writes a binder's value back to its lvalue once the loop delivered it
    post: List[Tuple[int, str]] = []
    asserts: List[Tuple[int, str]] = []      # (binder glue line, text)
    marker_lines: List[int] = []             # where a binder's own marker lambda sits
    has256 = any(b.width == 256 for b in spec.binders)
    roles = {b.role for b in spec.binders if b.width != 256}
    roles256 = {b.role for b in spec.binders if b.width == 256}
    per[lo].append("{")
    # conditionals.py: each segment's dead offset, which a declaration on the segment's first line shadows with its
    # live one when the preprocessor keeps that line. A name with a digit after ref_ meets no binder's (below)
    flags = [f"{p}ref_{k}segment" for k in range(len(block.segments))]
    if flags:
        per[lo].extend([*(f"constexpr int {f} = {s.off}; (void){f};" for f, s in zip(flags, block.segments)), "{"])
    first_array = next((b for b in spec.binders if b.array is not None and b.declared), None)
    for k, b in enumerate(spec.binders):
        var = _var_of(p, b)
        # glue goes on the line where the binder's text starts (the clamp is a guard only)
        gl = min(max(binder_lines.get(b.name, lo), lo), brace)
        pre = per[gl]
        if b.array is not None:
            # as a scalar's below: the marker lambda and the write-backs are the binder's own, on its line
            mark = f"ref_{k}{b.role}"
            glue, call, back = _array_glue(p, b, var, offsets, mark, first=b is first_array)
            pre.extend(glue)
            pre.append({"in": _lambda_st, "inout": _lambda_io, "out": _lambda_out}[b.role](p, mark))
            calls.append(call)
            post.extend((gl, text) for text in back)
            marker_lines.append(gl)
            continue
        if b.name == CYCLES_HIDDEN and spec.options.cycles == CYCLES_HIDDEN:
            pre.append(f"unsigned {b.name};")
        if b.declared:
            if b.role == "in":
                pre.append(f"auto {var} = ({b.expr});")
            elif b.role == "inout":
                pre.append(f"auto& {p}ref_{b.name} = ({b.expr}); auto {var} = {p}ref_{b.name};")
                post.append((gl, f"{p}ref_{b.name} = {var};"))
            else:
                # value-initialized local of the lvalue's type; __typeof__ drops the reference
                pre.append(f"auto& {p}ref_{b.name} = ({b.expr}); "
                           f"auto {var} = __typeof__({p}ref_{b.name}){{}};")
                post.append((gl, f"{p}ref_{b.name} = {var};"))
        if b.width is not None:
            msg = WIDTH_MESSAGE.format(binder=b.text.replace('"', "'"), bits=b.width,
                                       name=b.name, nbytes=b.width // 8)
            # no codegen, so free to move, but it reads the var: only to a line at or after the glue
            asserts.append((gl, f"static_assert(sizeof({var}) == {b.width // 8}, \"{msg}\");"))
        if b.width == 256:
            if b.role == "in":
                calls.append(f"{p}st2({offsets[(b.name, 'store', 0)]}, "
                             f"{offsets[(b.name, 'store', 1)]}, {var});")
            elif b.role == "inout":
                calls.append(f"{p}io2({offsets[(b.name, 'store', 0)]}, {offsets[(b.name, 'store', 1)]}, "
                             f"{offsets[(b.name, 'load', 0)]}, {offsets[(b.name, 'load', 1)]}, {p}lm, {var});")
            else:
                calls.append(f"{p}out2({offsets[(b.name, 'load', 0)]}, {offsets[(b.name, 'load', 1)]}, "
                             f"{offsets[(b.name, 'echo', 0)]}, {offsets[(b.name, 'echo', 1)]}, {p}lm, {var});")
        else:
            # Each binder's marker helper, and below each write-back, is a lambda of its own, defined right
            # after the binder's glue and called where the code always ran (in the loop, after it). An
            # inlined lambda's rows carry the lambda's line, so they are the binder's: the marker store,
            # the constant load ptxas rematerialises beside it, the write-back's store
            # (docs/INLINE_SASS_CONTRACT.md §13, D7). A ``ref_<k>`` name cannot meet a binder's: a
            # declared name may not start with ref_, and no name starts with a digit.
            mark = f"ref_{k}{b.role}"
            if b.role == "in":
                pre.append(_lambda_st(p, mark))
                calls.append(f"{p}{mark}({offsets[(b.name, 'store', 0)]}, {var});")
            elif b.role == "inout":
                pre.append(_lambda_io(p, mark))
                calls.append(f"{p}{mark}({offsets[(b.name, 'store', 0)]}, {offsets[(b.name, 'load', 0)]}, "
                             f"{p}lm, {var});")
            else:
                pre.append(_lambda_out(p, mark))
                calls.append(f"{p}{mark}({offsets[(b.name, 'load', 0)]}, {offsets[(b.name, 'echo', 0)]}, "
                             f"{p}lm, {var});")
            marker_lines.append(gl)
    calls_after: List[str] = []
    for j, (gl, text) in enumerate(post):
        per[gl].append(f"auto {p}ref_{j}wb = [&]() {{ {text} }};")
        calls_after.append(f"{p}ref_{j}wb();")
    # one store per segment, to the offset its constant holds; the operand is a bare name, which the splitter keeps
    loop: List[str] = [ID_MARKER.format(off=off) for off in [block.id_marker["off"], *flags]]
    if spec.options.fence:
        loop.append(FENCE)
    loop.extend(calls)
    # named-barrier donors so ptxas reserves the resources; the real barriers go in at their positions
    loop.extend(SYNC_BARRIER.format(barrier=b) for b in barrier_ids)
    if spec.options.fence:
        loop.append(FENCE)
    loop_text = "do { " + " ".join(loop) + LOOP_TAIL + " " + _LOOP_EXIT.format(prefix=p)
    if roles & {"out", "inout"} or roles256 & {"out", "inout"}:
        loop_text = (LANE_MASK if lane_guard else LANE_MASK_OFF).format(prefix=p) + " " + loop_text
    block.lane_guard = lane_guard
    # the block's inputs, read after every binder's local copy exists and before the loop
    if probes_in:
        loop_text = " ".join(probes_in) + " " + loop_text

    # the 256-bit pair helpers stay shared, on the slot lines below
    lambdas: List[str] = [_lambdas_256(p, roles256)] if has256 else []

    # free slots: every empty line after the last glue line up to the closing line (text order is
    # execution order), and after the last directive, so no condition governs what they hold
    glue_last = max([ln for ln in range(lo, hi + 1) if per[ln]] or [lo])
    last_directive = max((ln for ln, _text in directives), default=0)
    slots = [ln for ln in range(max(glue_last + 1, brace, last_directive + 1), hi + 1)
             if not per[ln]] or ([hi] if hi > glue_last else [])
    # hi may carry write-backs later but is empty NOW; keep it as a slot.

    def _place(pieces: List[Tuple[str, str]]) -> Dict[int, List[Tuple[str, str]]]:
        """One piece per slot; the overflow shares the last slot (never reorders)."""
        placed: Dict[int, List[Tuple[str, str]]] = {}
        for k, piece in enumerate(pieces):
            ln = slots[k] if k < len(slots) else slots[-1]
            placed.setdefault(ln, []).append(piece)
        return placed

    lambda_pieces = [("lambda", t) for t in lambdas]
    assert_pieces = [("assert", t) for _, t in asserts]
    loop_piece = ("loop", loop_text)

    if not slots:
        # One-line block (lo == brace == hi): everything piles onto it.
        for gl, txt in asserts:
            per[gl].append(txt)
        per[brace].extend(t for _, t in lambda_pieces)
        per[brace].append(loop_text)
        lambda_ln, loop_ln = [brace] if lambdas else [], brace
    else:
        pieces = assert_pieces + lambda_pieces + [loop_piece]
        if len(pieces) > len(slots):
            # degrade: asserts back to their binders' lines, the overflow shares the last slot
            for gl, txt in asserts:
                per[gl].append(txt)
            pieces = lambda_pieces + [loop_piece]
        placed = _place(pieces)
        lambda_ln, loop_ln = [], brace
        for ln in sorted(placed):
            for tag, txt in placed[ln]:
                per[ln].append(txt)
                if tag == "lambda":
                    lambda_ln.append(ln)
                elif tag == "loop":
                    loop_ln = ln
        lambda_ln = sorted(set(lambda_ln))

    # the matcher's lineinfo cross-check reads the placement: lambda asm reports the lambda's line (a
    # binder's own on its glue line, the 256-bit helpers' on a slot), the id marker the loop's
    block.glue_lines = {"lambdas": sorted({int(x) for x in [*lambda_ln, *marker_lines]}),
                        "loop": int(loop_ln)}
    for ln, directive in directives:
        per[ln].append(directive)
    for flag, s in zip(flags, block.segments):
        per[s.first].append(f"constexpr int {flag} = {s.off + 4};")
    # the outputs, after the loop delivered them and before the write-backs
    if probes_out:
        per[hi].extend(probes_out)
    per[hi].extend(calls_after)
    if spec.options.print_cycles is not None:
        # reads the count's variable, which the out glue set from its guarded per-lane load
        count = _var_of(p, spec.binder(spec.options.cycles))
        fmt = spec.options.print_cycles.replace("%", "%%")
        per[hi].append(f'printf("{fmt} %u\\n", __builtin_bit_cast(unsigned, {count}));')
    per[hi].append("} }" if flags else "}")
    return nl.join(" ".join(per[ln]) for ln in range(lo, hi + 1))


_KINDS = {"in": ("store",), "inout": ("store", "load"), "out": ("load", "echo")}


def scan_as_built(text: str, file_label: str = "<src>"):
    """Scan ``text`` as the kernel's own build compiles it, each ``__ref__`` block lowered to its else
    branch (ref_blocks.py) -> ``(text, scanner, blocks, traces)``. The lowered text keeps every offset
    and line, so what a reader finds in it is where the user wrote it."""
    sc = Scanner(text, file_label)
    raw_blocks, raw_traces = sc.scan()
    lowered = ref_blocks.lower(sc, text, raw_blocks, raw_traces, "new")
    if lowered is None:
        return text, sc, raw_blocks, raw_traces
    sc = Scanner(lowered, file_label)
    raw_blocks, raw_traces = sc.scan()
    return lowered, sc, raw_blocks, raw_traces


def code_token_offsets(src: bytes, *, file_label: str = "<src>",
                       token: str = TOKEN) -> List[int]:
    """Offsets of ``token`` in code position, skipping comments, literals and preprocessor lines as the
    block scanner does."""
    sc = Scanner(src.decode("latin-1"), file_label)
    out: List[int] = []
    i, t = 0, sc.t
    while i < sc.n:
        ch = t[i]
        if t.startswith("//", i):
            i = sc._skip_line_comment(i)
        elif t.startswith("/*", i):
            i = sc._skip_block_comment(i)
        elif ch == "'" and is_digit_separator(t, i):
            i += 1
        elif ch in "\"'":
            i = sc._skip_literal(i)
        elif ch == "#" and sc._at_line_start(i):
            i = sc._skip_preproc(i)
        elif ch == "_" and t.startswith(token, i) and _is_token_boundary(t, i, i + len(token)):
            out.append(i)
            i += len(token)
        elif ch.isalnum() or ch == "_":
            j = i + 1
            while j < sc.n and (t[j].isalnum() or t[j] == "_"):
                j += 1
            i = j
        else:
            i += 1
    return out


def has_code_token(src: bytes, *, file_label: str = "<src>",
                   token: str = TOKEN) -> bool:
    """True when ``src`` carries ``token`` in code position, or when the scanner cannot walk it (fail
    closed)."""
    if token.encode("latin-1") not in src:
        return False
    try:
        return bool(code_token_offsets(src, file_label=file_label, token=token))
    except InlineSassError:
        return True


def has_block_token(src: bytes, *, file_label: str = "<src>") -> bool:
    """True when ``src`` opens any block in code position."""
    return any(has_code_token(src, file_label=file_label, token=tok) for tok in BLOCK_TOKENS)


def has_kscope_token(src: bytes, *, file_label: str = "<src>") -> bool:
    """True when ``src`` carries any KernelScope token in code position: none is C++, so it needs the
    pre-pass, and a file still carrying one after it must not reach nvcc."""
    return any(has_code_token(src, file_label=file_label, token=tok) for tok in KSCOPE_TOKENS)


def mark_blank(text: str, rm: "_RawMark") -> str:
    """``__mark__("name")`` -> ``((void)0)`` padded to its width, so the ``;`` stays put."""
    return TRACE_BLANK + _blank(text[rm.start:rm.paren_close + 1][len(TRACE_BLANK):])


def _source_marks(sc: "Scanner", blocks=()) -> List[Dict[str, Any]]:
    # a mark right before a block times it, but the header emits no row: the block's own `{`..`}`
    opens = {rb.start: [sc.line_of(rb.brace_open), sc.line_of(rb.brace_close)] for rb in blocks}
    return [{"name": rm.name, "file": sc.file_label, "line": sc.line_of(rm.start),
             "col": sc.col_of(rm.start), "next_line": rm.next_line,
             "prev_line": rm.prev_line,
             # only when set: an artifact keeps the keys it always had
             **({"lead": rm.lead} if rm.lead else {}),
             **({"adjacent": True} if rm.adjacent else {}),
             **({"loop": rm.loop} if rm.loop else {}),
             **({"loop_end": sc.line_of(rm.loop_end)} if rm.loop and rm.loop_end >= 0 else {}),
             **({"loop_tail": True} if rm.loop and rm.loop_tail else {}),
             **({"loop_body": sc.line_of(rm.loop_body)} if rm.loop and rm.loop_body >= 0 else {}),
             **({"block": opens[rm.next_at]} if rm.next_at in opens else {})}
            for rm in sc.marks]


def _trace_site_text(text: str, st: "_RawTrace", trace, side: str) -> str:
    """What one ``__trace__( ... )`` call becomes: ``((void)0)`` padded to its width without a plan, else
    one comma expression of probes (legal wherever an expression is; arguments recorded in written order).
    The line count never changes."""
    span = text[st.start:st.paren_close + 1]
    if trace is None:
        return TRACE_BLANK + _blank(span[len(TRACE_BLANK):])
    calls = trace.exprs_at(st.start, side)
    body = "".join(f"(void)({c}), " for c in calls)
    out = "(" + body + "(void)0)"
    # the spliced argument text already carries some of the call's newlines: pad only the shortfall
    nl = "\r\n" if "\r\n" in span else "\n"
    return out + nl * max(0, span.count("\n") - out.count("\n"))


def _blank(span: str) -> str:
    """``span`` with every character but newlines turned to a space, so line numbers survive."""
    return "".join(ch if ch in "\r\n" else " " for ch in span)


def _blank_head(span: str, body_close: int) -> str:
    """A block's head in the reference twin, so the twin does not change when only the SASS text does.
    Each line keeps only its line breaks as nvcc reads them: one space, then its CRs (a lone CR is a line, as in
    the SASS build's ``_blank``), each followed by a space unless it ends the line (CRLF). So no CR meets a newline
    it did not meet, and an empty line and an instruction line blank alike. The last line is blanked at its width
    instead, so the else body keeps its columns, when none of the block's own text is on it: the usual ``} else {``
    line, whose first character is the body's closing brace at ``body_close``. A last line that holds the block's
    text, as a block written on one line does, is cut like the others, or every SASS edit would move the else body
    and rebuild the twin."""
    segs = span.split("\n")
    cut = [" " + "\r " * (s.count("\r") - s.endswith("\r")) + "\r" * s.endswith("\r") for s in segs]
    last_start = len(span) - len(segs[-1])
    if not span[last_start:body_close].strip():
        cut[-1] = _blank(segs[-1])
    return "\n".join(cut)


def splice_spans(text: str, spans: List[Tuple[int, int, str]]) -> bytes:
    """``text`` with each ``(start, last, replacement)`` span replaced, as latin-1 bytes."""
    out: List[str] = []
    pos = 0
    for start, end, replacement in sorted(spans):
        out.append(text[pos:start])
        out.append(replacement)
        pos = end + 1
    out.append(text[pos:])
    return "".join(out).encode("latin-1")


def diff_body_text(sc: "Scanner", text: str, rb: _RawBlock, trace,
                    block_id: int, side: str) -> str:
    """A ``__trace_diff__`` block on the side that ships its first body: the body keeps its lines and
    columns, header and ``else`` clause become blanks, and a trace plan wraps the body in its probes as
    ``rewrite_reference`` does on the other side."""
    head = _blank(text[rb.start:rb.brace_open])
    body = text[rb.brace_open:rb.brace_close + 1]
    if trace is not None:
        pre = " ".join(trace.probes_in(block_id, side))
        post = " ".join(trace.probes_out(block_id, side))
        body = "{ " + pre + " " + body + " " + post + " }"
    tail = _blank(text[rb.brace_close + 1:rb.region_end + 1])
    return head + body + tail


def parse_view(text: str, file_label: str = "<src>") -> str:
    """``text`` as plain C++ of the same length, for a parser that reads the user's text by offset (the
    forced unroll): each ``__ref__`` block its else branch, a ``__trace_diff__`` block its first body, a
    source block's header blank, and a ``__sass__`` block, ``__trace__`` or ``__mark__`` blank, as no loop
    of the user's is compiled there. ``text`` itself when the scan refuses (the build's pre-pass says why)."""
    if not any(tok in text for tok in KSCOPE_TOKENS):
        return text
    try:
        # one character per UTF-8 byte, so a blank keeps the byte offsets the parser reports
        lat, sc, raw_blocks, raw_traces = scan_as_built(text.encode("utf-8").decode("latin-1"), file_label)
        spans = [(st.start, st.region_end, _trace_site_text(lat, st, None, "sass")) for st in raw_traces]
        spans += [(rm.start, rm.region_end, mark_blank(lat, rm)) for rm in sc.marks]
        # a __sass__ block is a statement (its marker loop), so it blanks to an empty one: `if (c) ;`
        spans += [(rb.start, rb.region_end, diff_body_text(sc, lat, rb, None, 0, "sass") if rb.is_diff
                   else ";" + _blank(lat[rb.start + 1:rb.region_end + 1])) for rb in raw_blocks]
        spans += [(sb.start, sb.brace_open - 1, _blank(lat[sb.start:sb.brace_open])) for sb in sc.source_blocks]
        return splice_spans(lat, spans).decode("utf-8")
    except (InlineSassError, UnicodeDecodeError):
        return text


def _meeting(ranges: List[Tuple[int, int]]) -> Callable[[int, int], Optional[Tuple[int, int]]]:
    """A lookup of the range among ``ranges`` (physical lines ``(first, last)``) that lines lo to
    hi meet, or None. It bisects the ranges merged where they overlap (keeping the earliest first
    line), so many blocks in a file with many directives cost no more than sorting them."""
    merged: List[Tuple[int, int]] = []
    for lo, hi in sorted(ranges):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    firsts = [lo for lo, _hi in merged]

    def meet(lo: int, hi: int) -> Optional[Tuple[int, int]]:
        i = bisect.bisect_right(firsts, hi) - 1
        return merged[i] if i >= 0 and merged[i][1] >= lo else None
    return meet


def rewrite_source(src: bytes, *, counter_base: int = 0, file_label: str = "<src>",
                   trace=None) -> RewriteResult:
    """Replace every ``__sass__`` block of ``src`` with its marker loop -> marked bytes, manifest, next
    counter; a grammar refusal raises ``InlineSassError``. Every ``__trace__`` call is rewritten too:
    blanked, or expanded into probes when ``trace`` (a tracepoints.TracePlan) builds a block trace's twin."""
    if not isinstance(src, (bytes, bytearray)):
        raise TypeError("rewrite_source wants bytes")
    src = bytes(src)
    manifest = Manifest(file=file_label, source_sha256=sha256_hex(src),
                        counter_base=counter_base, next_counter=counter_base)
    if not any(tok.encode() in src for tok in KSCOPE_TOKENS):
        manifest.marked_sha256 = manifest.source_sha256
        return RewriteResult(marked=src, manifest=manifest, next_counter=counter_base, file_label=file_label)

    written = src.decode("latin-1")
    text, sc, raw_blocks, raw_traces = scan_as_built(written, file_label)
    if not raw_blocks and not raw_traces and not sc.marks and not sc.source_blocks and text is written:
        manifest.marked_sha256 = manifest.source_sha256
        return RewriteResult(marked=src, manifest=manifest, next_counter=counter_base, file_label=file_label)

    counter = counter_base
    from .. import verify     # the directive reading the split's line checks use, read as the preprocessor does
    decoded = src.decode("utf-8", "replace")
    moved = _meeting(verify.moved_lines(decoded, os.path.basename(file_label)))
    held = _meeting(verify.conditional_lines(decoded))
    # every region kind splices through one ordered emit, so a __trace__ between blocks keeps its place
    spans: List[Tuple[int, int, str]] = []
    diff_blocks: List[Dict[str, int]] = []
    for st in raw_traces:
        spans.append((st.start, st.region_end, _trace_site_text(text, st, trace, "sass")))
    for rm in sc.marks:
        spans.append((rm.start, rm.region_end, mark_blank(text, rm)))
    for idx, rb in enumerate(raw_blocks):
        line = sc.line_of(rb.start)
        col = sc.col_of(rb.start)
        end_line = sc.line_of(rb.brace_close)
        if rb.is_diff:
            # a diff block ships its first body as CUDA: it takes an id, no marker counters
            block_id = counter_base + idx
            diff_blocks.append({"id": block_id, "line": line,
                                "end_line": end_line,
                                "brace_line": sc.line_of(rb.brace_open),
                                "close_line": sc.line_of(rb.brace_close)})
            spans.append((rb.start, rb.region_end, diff_body_text(sc, text, rb, trace, block_id, "sass")))
            continue
        # parse the latin-1 slice: binder exprs splice back into latin-1 output
        spec = parse_binders(text[rb.paren_open + 1:rb.paren_close], line=line, col=col)
        body_rows, directives, segments = _body_rows(sc, rb)
        parsed_body = conditionals.written_rows(body_rows, segments, spec, f"{file_label} block {idx}")
        # with segments a pasted word's two rows do not parse alone, and the bind judges the rows that stay
        has_word = conditionals.has_word(body_rows) if segments else rawword.has_words(parsed_body)
        _raw_block_options(spec, has_word, line, col)
        if not segments:
            cycles.check_block(spec.options.cycles, parsed_body, line=line, col=col)
        # D21: ptxas compiles the marker loop as always falling through, so without a fence it may hoist a
        # later load above an EXIT or sink a store below it. An undecoded .word may be an EXIT too.
        if has_word or any(r.kind == "insn" and r.opcode in EXIT_OPCODES for r in parsed_body):
            spec.options.fence = True
        barrier_ids = sorted({bid for row in parsed_body
                              if (bid := sync_barrier_id(row.opcode, row.guard, row.operands))
                              is not None})

        block_id = counter_base + idx

        def binder_at(b: BinderSpec, rb: _RawBlock = rb, line: int = line, col: int = col) -> Tuple[int, int]:
            # Binder position (§13): where the binder's text starts.
            if b.offset < 0:
                return line, col
            b_pos = rb.paren_open + 1 + b.offset
            return sc.line_of(b_pos), sc.col_of(b_pos)

        block, offsets, binder_lines, counter = _new_block(
            block_id, spec, line=line, end_line=end_line, col=col, brace_line=sc.line_of(rb.brace_open),
            counter=counter, binder_at=binder_at, segments=segments)
        block.directives = [(ln, _u8(directive)) for ln, directive in directives]
        block.body = body_rows
        # D2.4: the body's Timeline directives, parsed once for every reader
        block.marks = [{"kind": r.kind, "name": r.mark, "line": r.line}
                       for r in parsed_body if r.kind in DIRECTIVE_KINDS]
        if rb.has_ref:
            # the raw reference body rides the manifest, so the serve builds the twin without re-parsing
            block.ref = {"line": sc.line_of(rb.else_kw),
                         "brace_line": sc.line_of(rb.else_brace_open),
                         "end_line": sc.line_of(rb.else_brace_close),
                         "body": _u8(text[rb.else_brace_open + 1:rb.else_brace_close])}
        manifest.blocks.append(block)

        region = text[rb.start:rb.region_end + 1]
        nl = "\r\n" if "\r\n" in region else "\n"
        replacement = _gen_block(
            block, spec, offsets, binder_lines=binder_lines, nl=nl,
            probes_in=(trace.probes_in(block_id, "sass") if trace else None),
            probes_out=(trace.probes_out(block_id, "sass") if trace else None),
            barrier_ids=barrier_ids, directives=directives)
        if rb.has_ref:
            # the reference clause becomes blank lines in the SASS twin
            tail_nls = text[rb.brace_close + 1:rb.region_end + 1].count("\n")
            replacement += nl * tail_nls
        # same physical line count by construction; a mismatch is a rewriter bug (no assert: python -O)
        want_nl = region.count("\n")
        got_nl = replacement.count("\n")
        if got_nl != want_nl:
            raise InlineSassError(
                "internal",
                f"block {block.id}: the rewrite changed the physical line count ({want_nl} -> "
                f"{got_nl} newlines) — a rewriter bug; refusing to emit a line-shifted file",
                detail={"block": block.id, "want": want_nl, "got": got_nl})
        spans.append((rb.start, rb.region_end, replacement))
    # the blocks a source block generates number after every written block, so a block's id stays its place
    # among the written ones (blocktrace and tracepoints count those alone)
    next_id = counter_base + len(raw_blocks)
    for sb in sc.source_blocks:
        if sb.kind == "clk":
            got, counter = _lower_clk(sc, text, sb, next_id, counter, manifest)
            spans.extend(got)
            next_id += 2
    for block in manifest.blocks:
        # every kind, __clk__'s generated blocks too: a #line directive that renumbers the block's
        # lines, or credits them to another file
        at = (block.line, block.brace_line, block.end_line, block.loop_line(), *block.lambda_lines())
        unknown = held(min(at), max(at))
        block.conditional_line_directive = None if unknown is None else unknown[0]
        block.line_directive = unknown is not None or moved(min(at), max(at)) is not None
    marked = splice_spans(text, spans)
    # that guard covers blocks; this one covers the file, so a __trace__ site cannot shift lineinfo
    if marked.count(b"\n") != src.count(b"\n"):
        raise InlineSassError(
            "internal", f"{file_label}: the rewrite changed the file's line "
            f"count ({src.count(chr(10).encode())} -> {marked.count(chr(10).encode())} "
            "newlines) — a rewriter bug; refusing to emit a line-shifted file")
    # the next file's blocks number from here, so it must pass every id this file used, generated ones too
    counter = max(counter, next_id)
    manifest.next_counter = counter
    manifest.marked_sha256 = sha256_hex(marked)
    manifest.rewriter_version = manifest.version_of_content()
    manifest.validate()
    return RewriteResult(marked=marked, manifest=manifest, next_counter=counter,
                         file_label=file_label, diff_blocks=diff_blocks,
                         source_marks=_source_marks(sc, raw_blocks))


def plain_scope_spans(sc: Scanner, text: str) -> List[Tuple[int, int, str]]:
    """The spans that turn each ``__clk__`` into the plain scope it times (its header blanked, its braces and
    body kept), for the builds that compile CUDA as written: the no-SASS reference twin and ktime's probe
    build."""
    return [(sb.start, sb.brace_open - 1, _blank(text[sb.start:sb.brace_open]))
            for sb in sc.source_blocks if sb.kind == "clk"]


def _new_block(block_id: int, spec: BinderList, *, line: int, end_line: int, col: int, brace_line: int,
               counter: int, binder_at, segments: Sequence[Segment] = ()
               ) -> Tuple[Block, Dict[Tuple[str, str, int], int], Dict[str, int], int]:
    """A manifest block and its marker offsets, numbered from ``counter`` -> (block, offsets, each binder's
    line, the next counter). ``binder_at(b)``: the (line, col) where a binder's text starts."""
    block = Block(id=block_id, prefix=f"__is{block_id}_", line=line, end_line=end_line, col=col,
                  brace_line=brace_line, options=spec.options.to_json())
    block.id_marker = {"off": 1 + 4 * counter}
    counter += 1
    for s in segments:                       # two each: its dead offset and its live one
        block.segments.append(Segment(s.first, s.last, off=1 + 4 * counter))
        counter += 2
    offsets: Dict[Tuple[str, str, int], int] = {}
    binder_lines: Dict[str, int] = {}
    for b in spec.binders:
        b_line, b_col = binder_at(b)
        binder_lines[b.name] = b_line
        # The manifest is display/JSON: show the expr as UTF-8 text.
        mb = Binder(name=b.name, role=b.role, width=b.width, declared=b.declared,
                    expr=None if b.expr is None else _u8(b.expr),
                    line=b_line, col=b_col,
                    array=None if b.array is None else {"length": None if b.array.length is None
                                                         else _u8(b.array.length), "align128": b.array.align128})
        nparts = 2 if b.width == 256 else 1
        # an array reserves its slots (arrays.SLOTS) per kind; the marker names the first
        step = arrays.SLOTS if b.array is not None else 1
        for kind in _KINDS[b.role]:
            for part in range(nparts):
                off = 1 + 4 * counter
                counter += step
                offsets[(b.name, kind, part)] = off
                mb.markers.append(Marker(kind=kind, off=off, part=part))
        block.binders.append(mb)
    return block, offsets, binder_lines, counter


def _loop_line(sc: Scanner, pos: int) -> Optional[int]:
    """The line of the innermost for, while or do whose body holds the code at ``pos``, or None. It reads the
    code tokens scan() walked, through each brace around ``pos`` and the unbraced if or switch heads before
    it, so ``for (;;) if (c) __clk__ { }`` is in a loop. A loop in a caller, or one made with goto, is not."""
    toks, at, skipped = sc._tok, sc._tok_at, sc._skipped

    def head(j: int, nxt: int) -> Optional[int]:
        # j is the token before the statement at nxt: the loop that statement is the body of. A block scan()
        # stepped over between them is the statement a head before it owns (otherwise,
        # in `for (;;) __sass__ { }` then a __clk__, the __clk__ was taken for the loop's body)
        while j >= 0:
            if bisect.bisect_right(skipped, at[j]) != bisect.bisect_left(skipped, nxt):
                return None
            if toks[j] == "]" and j > 0 and toks[j - 1] == "]":
                depth, q = 0, j                        # an attribute such as [[likely]] before the statement
                while q >= 0:
                    depth += {"]": 1, "[": -1}.get(toks[q], 0)
                    if depth == 0:
                        break
                    q -= 1
                j = q - 1
                continue
            if toks[j] == "do":
                return sc.line_of(at[j])
            if toks[j] != ")":
                return None
            depth, p = 0, j
            while p >= 0:
                depth += {")": 1, "(": -1}.get(toks[p], 0)
                if depth == 0:
                    break
                p -= 1
            if p <= 0:
                return None
            if toks[p - 1] in ("for", "while"):
                return sc.line_of(at[p - 1])
            kw = p - 2 if toks[p - 1] == "constexpr" and p >= 2 and toks[p - 2] == "if" else p - 1
            if toks[kw] not in ("if", "switch"):
                return None
            j, nxt = kw - 1, at[kw]
        return None

    k = bisect.bisect_left(at, pos)
    found, depth, j = head(k - 1, pos), 0, k - 1
    while found is None and j >= 0:
        if toks[j] == "}":
            depth += 1
        elif toks[j] == "{":
            if depth == 0:
                found = head(j - 1, at[j])
            else:
                depth -= 1
        j -= 1
    return found


def _lower_clk(sc: Scanner, text: str, sb: _SourceBlock, open_id: int, counter: int,
               manifest: Manifest) -> Tuple[List[Tuple[int, int, str]], int]:
    """``__clk__ { body }``, ``__clk__("text", x, y) { body }`` or ``__clk__(lvalue) { body }`` (bracket.py)
    -> the spans that make its header line's ``{`` the open block and its ``}`` the close block and the print
    or the store, and the next counter. The body stays as written."""
    h_line, c_line = sc.line_of(sb.start), sc.line_of(sb.brace_close)

    def refuse(message: str, at: int) -> InlineSassError:
        return sc.refuse(f"{sb.token}: {message}", at)

    if sc.line_of(sb.brace_open) != h_line:
        raise refuse(f"write the header and its '{{' on one line, as in {bracket.SHAPE}", sb.start)
    if text[text.rfind("\n", 0, sb.start) + 1:sb.start].strip():
        raise refuse("start the line with it, so the open capture's line holds no other code (the proof finds "
                     "the captures by their line)", sb.start)
    eol = text.find("\n", sb.brace_open)
    after = text[sb.brace_open + 1:len(text) if eol < 0 else eol].strip()
    if after and not after.startswith("//"):
        raise refuse("start the body on the line after the '{', so the open capture's line holds no body "
                     "code", sb.brace_open)
    eol = text.find("\n", sb.brace_close)
    tail = text[sb.brace_close + 1:len(text) if eol < 0 else eol].strip()
    if text[text.rfind("\n", 0, sb.brace_close) + 1:sb.brace_close].strip() \
            or (tail and not tail.startswith("//")):
        raise refuse("put the closing '}' on a line of its own, so the close capture's line holds no other "
                     "code (the proof finds the captures by their line)", sb.brace_close)
    from .tracepoints import _escape_word
    word = _escape_word(text[sb.brace_open + 1:sb.brace_close])
    if word is not None:
        raise refuse(f"'{word}' leaves the body, so the close capture and the print would not run on that path; "
                     "keep the body's control flow inside it", sb.brace_open)
    try:
        printed = bracket.format_args(sb.text, sb.names) if sb.text is not None else []
    except ValueError as e:
        raise refuse(str(e), sb.start) from None
    # a bare block prints its count alone, and the line it starts on only when another bare block's count would
    # read the same
    bare = [x for x in sc.source_blocks if x.kind == "clk" and x.text is None and x.store is None]
    label = sb.text if sb.text is not None else f"line {h_line}" if len(bare) > 1 and sb.store is None else ""
    # a printf in a loop makes ptxas keep the shared window's base in a register across the call, unrolled or
    # not, where the matcher did not find its markers when measured (sm_120a, CUDA 13.4, before the reported case)
    loop = _loop_line(sc, sb.start)
    if loop is not None and sb.store is None:
        raise refuse(f"it prints from inside the loop at line {loop}, and a block that prints cannot be timed in a "
                     "loop yet, because the printf call there makes ptxas address the block's markers in a way "
                     f"the build cannot read. Write the count to an lvalue instead, as in {sb.token}(clocks[i]) "
                     "{ ... }, and print it after the loop", sb.start)

    close_id = open_id + 1
    start, count = bracket.names(open_id)
    body_code = re.sub(r"/\*.*?\*/|//[^\n]*", " ", text[sb.brace_open + 1:sb.brace_close], flags=re.S).strip()
    info = {"pair": close_id, "body": [h_line + 1, c_line - 1], "text": sb.text, "file": manifest.file,
            "code": bool(body_code), "token": sb.token, "store": sb.store, "loop": loop}
    nl = "\r\n" if "\r\n" in text else "\n"
    out: List[Tuple[int, int, str]] = []
    # each named value passes through both blocks, so ptxas computes the body's work on it between them
    held = "".join(f", inout({n})" for n in sb.names)
    seen = "".join(f", in({n})" for n in sb.names)
    for role, block_id, binders, rows, line, at in (
            ("open", open_id, f"out({start}), out({count}){held}", bracket.open_rows(h_line, start, count), h_line,
             sb.start),
            ("close", close_id, f"in({start}){seen}, inout({count})", bracket.close_rows(c_line, start, count),
             c_line, sb.brace_close)):
        spec = parse_binders(binders, line=line, col=sc.col_of(at))
        spec.options.bracket = dict(info, role=role, pair=close_id if role == "open" else open_id)
        parse_body(rows, binders=spec, where=f"{manifest.file} {sb.token} at line {h_line}")
        block, offsets, binder_lines, counter = _new_block(
            block_id, spec, line=line, end_line=line, col=sc.col_of(at), brace_line=line, counter=counter,
            binder_at=lambda b, line=line, at=at: (line, sc.col_of(at)))
        block.body = rows
        manifest.blocks.append(block)
        # the close block's one out is the count, which only the print or the store reads
        gen = _gen_block(block, spec, offsets, binder_lines=binder_lines, nl=nl, lane_guard=role == "open")
        # a D larger than a lane's own time would take its count below 0 and print near 4294967296, so the code
        # after the close capture, which the count does not hold, reads it as 0 (several ways were
        # found for D to overshoot; the proof still says when a copy reads fewer). Only the values above
        # 0xFFFF0000, since D is at most a few tens of cycles. A real count that high, about 2 s at 2 GHz, reads 0
        # too, because the 32-bit count cannot tell it from an overshot one
        if role == "close":
            gen += f" if ({count} > 0xFFFF0000u) {count} = 0u;"
        # the body keeps a scope of its own inside the generated one, so the lvalue and the names the close reads
        # are the ones in scope at the header, never a variable the body declares
        if role == "open":
            out.append((sb.start, sb.brace_open, f"{{ unsigned {start}, {count}; {gen} {{"))
        elif sb.store is not None:
            out.append((sb.brace_close, sb.brace_close, f"}} {gen} ({sb.store}) = {count}; }}"))
        else:
            # the text is printf's format: its conversions print the names it leads with, after the body. The
            # lowest active lane prints, so a warp prints one line per capture: elect.sync would pick one with
            # one row, but only from sm_90, and the marked source is every arch's and keeps every line where it
            # is, so it holds no #if
            am, lt = f"__clk{close_id}_am", f"__clk{close_id}_lt"
            args = ", ".join(printed + [count])
            fmt = f"{label} %u\\n" if label else "%u\\n"
            out.append((sb.brace_close, sb.brace_close,
                        f'}} {gen} unsigned {am} = __activemask(), {lt}; asm("mov.u32 %0, %%lanemask_lt;" : '
                        f'"=r"({lt})); if (!({am} & {lt})) printf("{fmt}", {args}); }}'))
    return out, counter


def _u8(s: str) -> str:
    """Latin-1 slice back to UTF-8 text, for manifest display only: spliced text must stay latin-1."""
    return s.encode("latin-1").decode("utf-8", errors="replace")


@dataclass
class ReferenceResult:
    """The no-SASS reference twin: ``reference`` is None when not ``eligible`` (strict=False only)."""
    reference: "bytes | None"
    eligible: bool
    blocks: List[Dict[str, int]]
    file_label: str = "<src>"


def split_view(src: bytes, *, file_label: str = "<src>") -> Tuple[bytes, bytes, List[Tuple[int, int]]]:
    """What a CUDA-operations split of a block trace's twins parses and splices -> ``(text, view,
    held)``. ``text`` is ``src`` as both twins start from (each ``__ref__`` block its else branch);
    ``view`` is ``text`` with every region the twins write differently made plain C++ of the same
    bytes and lines: a ``__sass__`` or ``__trace_diff__`` block and a source block become an empty
    statement, a ``__trace__`` or ``__mark__`` ``((void)0)``. ``held`` lists those regions as
    ``[start, end)``: the split leaves them as written, so both twins take one set of probes outside
    them. A grammar refusal raises ``InlineSassError``."""
    src = bytes(src)
    if not any(tok.encode() in src for tok in KSCOPE_TOKENS):
        return src, src, []
    text, sc, raw_blocks, raw_traces = scan_as_built(src.decode("latin-1"), file_label)
    spans = [(st.start, st.region_end, _trace_site_text(text, st, None, "sass")) for st in raw_traces]
    spans += [(rm.start, rm.region_end, mark_blank(text, rm)) for rm in sc.marks]
    spans += [(rb.start, rb.region_end, ";" + _blank(text[rb.start + 1:rb.region_end + 1]))
              for rb in raw_blocks]
    for sb in sc.source_blocks:
        last = sb.else_brace_close if sb.else_brace_close >= 0 else sb.brace_close
        spans.append((sb.start, last, ";" + _blank(text[sb.start + 1:last + 1])))
    # a __trace__, __mark__ or block inside a source block's body is held with it
    spans = [sp for sp in spans if not any(o is not sp and o[0] <= sp[0] and sp[1] <= o[1]
                                           and (o[0], o[1]) != (sp[0], sp[1]) for o in spans)]
    view = splice_spans(text, spans)
    lowered = text.encode("latin-1")
    if len(view) != len(lowered) or view.count(b"\n") != lowered.count(b"\n"):     # unreachable
        raise InlineSassError("internal", f"{file_label}: the split view moved a byte or a line — a "
                                          "rewriter bug; refusing to split a shifted file")
    return lowered, view, sorted((s, e + 1) for s, e, _r in spans)


def rewrite_reference(src: bytes, *, file_label: str = "<src>",
                      strict: bool = True, counter_base: int = 0,
                      trace=None, old_blank: bool = False) -> ReferenceResult:
    """The no-SASS reference twin: every block replaced by its ``else { ... }`` body, kept verbatim at its
    lines with its braces, and at its columns unless the block's own text shares its first line (_blank_head).
    A block without one cannot build: ``strict`` refuses with code
    ``ref``, else ``eligible=False``. ``trace``/``counter_base`` make this a block trace's reference twin,
    recording the same sub_ids as the SASS twin. ``old_blank`` blanks each block's head as before the reported case, every
    character a space, for tutorial_bundle's check of a twin built then."""
    if not isinstance(src, (bytes, bytearray)):
        raise TypeError("rewrite_reference wants bytes")
    src = bytes(src)
    if not any(tok.encode() in src for tok in KSCOPE_TOKENS):
        return ReferenceResult(reference=src, eligible=True, blocks=[], file_label=file_label)
    text, sc, raw_blocks, raw_traces = scan_as_built(src.decode("latin-1"), file_label)
    if not raw_blocks and not raw_traces and not sc.marks and not sc.source_blocks:
        return ReferenceResult(reference=text.encode("latin-1"), eligible=True, blocks=[], file_label=file_label)
    report: List[Dict[str, int]] = []
    missing: List[Tuple[int, int]] = []          # (block index, line)
    for idx, rb in enumerate(raw_blocks):
        row = {"id": idx, "line": sc.line_of(rb.start),
               "end_line": sc.line_of(rb.brace_close),
               "kind": rb.kind,
               "has_ref": bool(rb.has_ref)}
        if rb.has_ref:
            row["ref_line"] = sc.line_of(rb.else_kw)
            row["ref_end_line"] = sc.line_of(rb.else_brace_close)
        report.append(row)
        if not rb.has_ref:
            missing.append((idx, sc.line_of(rb.start)))
    if missing:
        if strict:
            names = ", ".join(f"block {i} (line {ln})" for i, ln in missing)
            raise InlineSassError(
                "ref",
                f"{file_label}: no reference twin: {names} "
                f"carr{'ies' if len(missing) == 1 else 'y'} no 'else {{ ... }}' reference body; "
                "every __sass__ block needs one (__sass__ is not C++, so a partial reference build "
                f"cannot compile). Add '}} else {{ <the equivalent CUDA> }}' after each block",
                line=missing[0][1],
                detail={"blocks_without_ref": [i for i, _ in missing]})
        return ReferenceResult(reference=None, eligible=False, blocks=report, file_label=file_label)
    spans: List[Tuple[int, int, str]] = []
    for st in raw_traces:
        spans.append((st.start, st.region_end, _trace_site_text(text, st, trace, "ref")))
    for rm in sc.marks:
        spans.append((rm.start, rm.region_end, mark_blank(text, rm)))
    spans.extend(plain_scope_spans(sc, text))
    for idx, rb in enumerate(raw_blocks):
        # everything up to the else's '{' becomes blanks: the body keeps its lines and scope (_blank_head)
        head_text = text[rb.start:rb.else_brace_open]
        head = _blank(head_text) if old_blank else _blank_head(head_text, rb.brace_close - rb.start)
        body = text[rb.else_brace_open:rb.else_brace_close + 1]
        if trace is not None:
            # one compound statement: probes around the body, no newline added
            block_id = int(counter_base) + idx
            pre = " ".join(trace.probes_in(block_id, "ref"))
            post = " ".join(trace.probes_out(block_id, "ref"))
            body = "{ " + pre + " " + body + " " + post + " }"
        spans.append((rb.start, rb.region_end, head + body))
    reference = splice_spans(text, spans)
    if reference.count(b"\n") != src.count(b"\n"):     # unreachable by construction
        raise InlineSassError(
            "internal", f"{file_label}: the reference rewrite changed the "
            f"line count — a rewriter bug; refusing to emit a shifted file")
    return ReferenceResult(reference=reference, eligible=True, blocks=report, file_label=file_label)


def _body_rows(sc: Scanner, rb: _RawBlock) -> Tuple[List[BodyRow], List[Tuple[int, str]], List[Segment]]:
    """The non-blank body rows with their original line numbers, and the preprocessor directives and segments among
    them (conditionals.read_body); a directive's text stays latin-1, to be spliced."""
    body, brace_line = sc.t[rb.brace_open + 1:rb.brace_close], sc.line_of(rb.brace_open)
    rows, directives, segments = conditionals.read_body(body, brace_line)
    return [BodyRow(line=line, text=_u8(t)) for line, t in rows], directives, segments


def _raw_block_options(spec, has_word: bool, line, col) -> None:
    """``arch(...)`` is required on, and ``arch``/``clobber`` legal only on, a
    block that holds a raw word (docs/INLINE_SASS_RAW.md R1a, R3a)."""
    if has_word and spec.options.arch is None:
        raise InlineSassError(
            "raw_arch_missing",
            "this block holds a raw word, and the same bits decode differently "
            "on each arch; name the arch the words are written for, like "
            "__sass__(arch(sm_120a), ...)", line=line, col=col)
    if not has_word and (spec.options.arch is not None or spec.options.clobber):
        raise InlineSassError(
            "syntax", "arch(...) and clobber(...) belong to a block that holds "
            "a raw .word row; this block has none. Remove the option",
            line=line, col=col)


# The safe twin: a stress validation's reference (KNOWN_DEFECTS D147).
def safe_twin(src: bytes, *, file_label: str = "<src>") -> bytes:
    """``src`` with every ``__sass__`` block in ``sched(nvidia_mimicry)``: sched and force options dropped and
    every control span blanked; rows, binders, else clauses and lines kept. ``kbox climb validate``
    compares a below-contract, exact or forced build with it bitwise."""
    from .syntax import _is_span_candidate, split_top_level
    src = bytes(src)
    if TOKEN.encode() not in src:
        return src
    text = src.decode("latin-1")
    sc = Scanner(text, file_label)
    edits: List[Tuple[int, int, str]] = []
    for rb in sc.blocks():
        if rb.kind != "sass":
            continue
        # blank the sched(...) and force items with their comma, keeping every other binder's line and
        # column (a binder may read __LINE__)
        inner = text[rb.paren_open + 1:rb.paren_close]
        chars, pos, kept = list(inner), 0, 0
        parts = split_top_level(inner)
        for n, it in enumerate(parts):
            end_ = pos + len(it) + (1 if n < len(parts) - 1 else 0)   # with its comma
            if re.match(r"^\s*(sched\s*\(|force\s*$)", it):
                for q in range(pos, end_):
                    if chars[q] != "\n":
                        chars[q] = " "
            elif it.strip():
                kept += 1
            pos = end_
        # a comma left after the last kept item (the items after it went)
        for q in range(len(chars) - 1, -1, -1):
            if chars[q] == ",":
                chars[q] = " "
                break
            if not chars[q].isspace():
                break
        head = f"sched({DEFAULT_SCHED_MODE})" + (", " if kept else "")
        edits.append((rb.paren_open + 1, rb.paren_close, head + "".join(chars)))
        i, end = rb.brace_open + 1, rb.brace_close
        while i < end:
            if text.startswith("//", i):
                i = text.find("\n", i, end)
                i = end if i < 0 else i
            elif text.startswith("/*", i):
                j = text.find("*/", i + 2, end)
                i = end if j < 0 else j + 2
            elif text[i] == "{":
                j = text.find("}", i, end)
                if j < 0:
                    break
                if _is_span_candidate(text[i:j + 1]):
                    edits.append((i, j + 1, " " * (j + 1 - i)))
                i = j + 1
            else:
                i += 1
    out, pos = [], 0
    for a, b, rep in sorted(edits):
        out.append(text[pos:a])
        out.append(rep)
        pos = b
    out.append(text[pos:])
    return "".join(out).encode("latin-1")
