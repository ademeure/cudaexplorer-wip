"""The in-file plan: a ``/* #plan ... */`` comment in a ``.cu`` file (docs/PLAN_DEFINES.md §3), and the
one C/C++ lexer the serve's source scans share.

A block comment whose first non-blank line is exactly ``#plan`` holds a TOML plan. It applies to every
``__global__`` function defined below it in the same file, up to the next ``#plan`` block, and it sits on
top of the blocks before it in the file: it takes their stacking keys (:data:`STACKING_KEYS`, the defines
and a few plain settings) unless it sets them itself, and nothing else of theirs, so a kernel's launch and
its checks come only from its own block and its plan file. An empty block (no TOML key) ends the stack and
gives no plan. The explicit plan (the plan file, or a posted plan) merges on top by
:func:`merge_plan_states`.

This module is pure: it reads text and returns data, in time linear in the text. The scan is lexical
and follows C++'s first phases: a backslash-newline joins two lines everywhere (so a ``//`` comment
ending in ``\\`` runs on, and ``__glo\\``/``bal__`` is ``__global__``), and string, raw string and
character literals and comments never open a block. A block inside an ``#if 0`` region still counts
(the scan runs before the preprocessor, so its answer never depends on a define). For the same reason
a kernel a macro defines gets no in-file plan: the scan sees no ``__global__`` at the macro's use, and a
``__global__`` inside a preprocessor directive (``#define KERNEL(n) __global__ void n``) is no kernel.

Offsets inside the module are *logical*, in the text with its line splices removed; line numbers are
always the person's physical lines (:class:`Lexed`).
"""
from __future__ import annotations

import bisect
import copy
import hashlib
import re
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Tuple

PLAN_MARK = "#plan"

#: A refusal code for a ``#plan`` block the scan cannot read.
INFILE_PLAN_SYNTAX = "infile_plan_syntax"
#: A refusal code for two kernels of one written name under different blocks.
INFILE_PLAN_AMBIGUOUS = "infile_plan_ambiguous"


class InfilePlanError(ValueError):
    """A ``#plan`` block that cannot be read, with the person's file line and the words without it."""
    code = INFILE_PLAN_SYNTAX

    def __init__(self, line: int, message: str, code: Optional[str] = None):
        super().__init__(f"line {line}: {message}")
        self.line = line
        self.words = message
        if code is not None:
            self.code = code


@dataclass(frozen=True, eq=False)
class PlanBlock:
    """One ``#plan`` comment: ``open_line`` holds ``/*``, ``close_line`` holds ``*/`` (1-based), and
    ``body`` is the TOML text after the ``#plan`` line, whose first line is the file's ``body_line``.
    ``end`` is the logical offset just past its ``*/``."""
    open_line: int
    close_line: int
    body_line: int
    body: str
    end: int
    #: no TOML key: every body line is blank or a TOML comment (computed once, at the scan)
    empty: bool = False
    #: the block before it in its file that it sits on, None at the file's start or after an empty block,
    #: which ends the stack; that block's own parent continues the stack
    parent: Optional["PlanBlock"] = None


def _no_key(body: str) -> bool:
    return all(not ln.strip() or ln.lstrip().startswith("#") for ln in body.split("\n"))


@dataclass(frozen=True)
class KernelSite:
    """One ``__global__`` function definition or declaration: its name as written, its line, the logical
    offset of its ``__global__``, and whether it is a definition (a body follows its parameters)."""
    name: str
    line: int
    offset: int
    definition: bool


@dataclass(frozen=True)
class FileScan:
    """One file's in-file plans: each defined kernel's ``(line, governing block or None)`` (an empty
    block governs as None), and the comments that look like a block but are not, as ``(line, words)``."""
    kernels: Dict[str, Tuple[int, Optional[PlanBlock]]]
    warnings: List[Tuple[int, str]]


# ---------------------------------------------------------------------------------------------
# The lexer

_SPLICE = re.compile(r"\\\r?\n")
_NEXT = re.compile(r"/\*|//|[\"']")
_NOT_NEWLINE = re.compile(r"[^\n]")
_STRING_STOP = {q: re.compile("[\\\\\n" + q + "]") for q in "\"'"}
# The prefixes a literal may carry: a quote after one of these opens a literal, and ``R`` makes a
# string raw (``R"delim( ... )delim"``). A quote after any other word is no literal: after a number it
# is a digit separator (``1'000``).
_LITERAL_PREFIXES = frozenset({"L", "u", "U", "u8"})
_RAW_PREFIXES = frozenset({p + "R" for p in _LITERAL_PREFIXES} | {"R"})
_RAW_DELIM = re.compile(r'[^ ()\\\t\v\f\n"]{0,16}\(')


def _blank(s: str) -> str:
    return _NOT_NEWLINE.sub(" ", s)


class Lexed:
    """One file, lexed: ``text`` (physical), ``logical`` (its line splices removed), ``code`` (the logical
    text with comments, and literal contents unless kept, blanked to spaces; newlines kept),
    ``comments``, the logical ``(start, end)`` of each ``/* */`` comment's inner text (``unclosed``: the
    last one runs to the end), and ``blanked``, the logical span of every comment, ``//`` ones too."""

    def __init__(self, text: str, keep_literals: bool = False):
        self.text = text
        self._splices: List[Tuple[int, str]] = []       # (logical offset, the removed characters)
        self._shift: List[int] = []                     # characters removed up to and including each
        pieces, prev, removed = [], 0, 0
        for m in _SPLICE.finditer(text):
            pieces.append(text[prev:m.start()])
            self._splices.append((m.start() - removed, m.group()))
            removed += len(m.group())
            self._shift.append(removed)
            prev = m.end()
        self.logical = "".join(pieces) + text[prev:] if self._splices else text
        self._splice_at = [at for at, _s in self._splices]
        self._line_starts = [0] + [m.end() for m in re.finditer("\n", text)]
        self.code, self.comments, self.blanked, self.unclosed = _lex(self.logical, keep_literals)

    def physical(self, offset: int) -> int:
        k = bisect.bisect_right(self._splice_at, offset)
        return offset + (self._shift[k - 1] if k else 0)

    def line(self, offset: int) -> int:
        """The physical line (1-based) of a logical offset."""
        return bisect.bisect_right(self._line_starts, self.physical(offset))

    def physical_code(self) -> str:
        """``code`` with the line splices put back, so its lines and columns are the text's. A splice
        inside a comment is put back blanked, as the rest of the comment is."""
        if not self._splices:
            return self.code
        starts = [a for a, _b in self.blanked]
        out, prev = [], 0
        for at, splice in self._splices:
            out.append(self.code[prev:at])
            k = bisect.bisect_right(starts, at) - 1
            in_comment = k >= 0 and self.blanked[k][0] < at < self.blanked[k][1]
            out.append(" " * (len(splice) - 1) + "\n" if in_comment else splice)
            prev = at
        out.append(self.code[prev:])
        return "".join(out)


def _word_before(t: str, j: int) -> str:
    k = j
    while k > 0 and (t[k - 1].isalnum() or t[k - 1] == "_"):
        k -= 1
    return t[k:j]


def _string_end(t: str, i: int, quote: str) -> Tuple[int, bool]:
    """``(end, closed)`` of the literal whose contents start at ``i``: just past its closing quote, or at
    the newline (or the end) that leaves it unterminated."""
    stop = _STRING_STOP[quote]
    while True:
        m = stop.search(t, i)
        if m is None:
            return len(t), False
        c = t[m.start()]
        if c == "\\":
            i = m.start() + 2
            continue
        if c == quote:
            return m.end(), True
        return m.start(), False


def _lex(t: str, keep_literals: bool):
    out: List[str] = []
    comments: List[Tuple[int, int]] = []
    blanked: List[Tuple[int, int]] = []
    i, n = 0, len(t)
    while i < n:
        m = _NEXT.search(t, i)
        if m is None:
            out.append(t[i:])
            break
        j, tok = m.start(), m.group()
        out.append(t[i:j])
        if tok == "/*":
            e = t.find("*/", j + 2)
            if e < 0:
                comments.append((j + 2, n))
                blanked.append((j, n))
                out.append("  " + _blank(t[j + 2:]))
                return "".join(out), comments, blanked, True
            comments.append((j + 2, e))
            blanked.append((j, e + 2))
            out.append("  " + _blank(t[j + 2:e]) + "  ")
            i = e + 2
            continue
        if tok == "//":
            e = t.find("\n", j)
            e = n if e < 0 else e
            blanked.append((j, e))
            out.append(_blank(t[j:e]))
            i = e
            continue
        word = _word_before(t, j)
        end = closed = None
        if tok == '"' and word in _RAW_PREFIXES:
            rm = _RAW_DELIM.match(t, j + 1)
            if rm is not None:              # R"delim( ... )delim": no escape, newlines inside
                close = t.find(")" + rm.group()[:-1] + '"', rm.end())
                end, closed = (n, False) if close < 0 else (close + len(rm.group()) + 1, True)
        if end is None:
            if tok == "'" and word[:1].isdigit():
                out.append("'")             # a digit separator, inside a number token (1'000, 0xFF'FF)
                i = j + 1
                continue
            end, closed = _string_end(t, j + 1, tok)
        if keep_literals:
            out.append(t[j:end])
        else:
            inner_end = end - 1 if closed else end
            out.append(t[j] + _blank(t[j + 1:inner_end]) + t[inner_end:end])
        i = end
    return "".join(out), comments, blanked, False


def strip_comments(text: str) -> str:
    """``text`` with comments blanked and literals kept, its lines and columns unchanged: the view
    ``defines_list`` scans (serve/defines_ops.py)."""
    return Lexed(text, keep_literals=True).physical_code()


# ---------------------------------------------------------------------------------------------
# Blocks

def _scan_blocks(lx: Lexed) -> Tuple[List[PlanBlock], List[Tuple[int, str]]]:
    blocks: List[PlanBlock] = []
    warnings: List[Tuple[int, str]] = []
    top: Optional[PlanBlock] = None     # the block the next one sits on
    last = len(lx.comments) - 1
    for k, (start, end) in enumerate(lx.comments):
        # the comment as written: its lines are the person's, from the line of its /*
        inner = lx.text[lx.physical(start - 2) + 2:lx.physical(end)]
        if PLAN_MARK not in inner:
            continue
        lines = inner.split("\n")
        # a line that is only a splice's backslash is blank, as the joined text is
        first = next(i for i, ln in enumerate(lines) if ln.strip() not in ("", "\\"))
        head = lines[first].strip()
        open_line = lx.line(start - 2)
        if head != PLAN_MARK:
            if head.startswith(PLAN_MARK) and head[len(PLAN_MARK)].isspace():
                warnings.append((open_line + first,
                                 f"this comment starts with {PLAN_MARK} and more text, so it is an ordinary "
                                 f"comment: a #plan block puts its TOML on the lines below a {PLAN_MARK} line "
                                 "that holds nothing else"))
            continue
        if k == last and lx.unclosed:
            raise InfilePlanError(open_line, f"the {PLAN_MARK} comment is never closed with */")
        body = "\n".join(lines[first + 1:])
        empty = _no_key(body)
        block = PlanBlock(open_line=open_line, close_line=lx.line(end), body_line=open_line + first + 1,
                          body=body, end=end + 2, empty=empty, parent=None if empty else top)
        blocks.append(block)
        top = None if empty else block
    return blocks, warnings


def block_chain(block) -> list:
    """A block (a :class:`PlanBlock`, or a layer dict) and the blocks it sits on, lowest first."""
    chain = []
    while block is not None:
        chain.append(block)
        block = block.parent if isinstance(block, PlanBlock) else block.get("parent")
    return chain[::-1]


def stack_sha256(parent_sha256: Optional[str], text: str) -> str:
    """A stacked block's identity: the sha256 of its parent's identity and its own text's sha256, so an
    edit of any block of the stack changes it, and each block's is computed once, from its parent's."""
    own = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return hashlib.sha256(f"{parent_sha256 or ''}:{own}".encode("ascii")).hexdigest()


def new_layer(file: str, open_line: int, close_line: int, body_line: int, text: str,
              parent: Optional[dict] = None) -> dict:
    """A layer: one block as the serve's sidecar and the CLI keep it, ``{file, open_line, close_line,
    body_line, text, stack_sha256}``, and ``parent``, the layer of the block it sits on, when it sits on
    one (shared by every layer above it, never copied)."""
    layer = {"file": file, "open_line": open_line, "close_line": close_line, "body_line": body_line,
             "text": text, "stack_sha256": stack_sha256(parent["stack_sha256"] if parent else None, text)}
    if parent is not None:
        layer["parent"] = parent
    return layer


def block_layer(file: str, block: PlanBlock, made: Optional[Dict[int, dict]] = None) -> dict:
    """A block's layer (:func:`new_layer`). ``made`` (``{open_line: layer}``, one file's) gives every block
    one layer, so the kernels of a file share the layers their blocks sit on."""
    made = {} if made is None else made
    for b in block_chain(block):
        if b.open_line not in made:
            made[b.open_line] = new_layer(file, b.open_line, b.close_line, b.body_line, b.body,
                                          made[b.parent.open_line] if b.parent is not None else None)
    return made[block.open_line]


def scan_plan_blocks(text: str) -> List[PlanBlock]:
    """Every ``#plan`` block of one file, in order. Raises :class:`InfilePlanError` for one that is never
    closed."""
    return _scan_blocks(Lexed(text))[0]


# ---------------------------------------------------------------------------------------------
# Kernels

# A kernel's name: the identifier right before its parameter list, skipping the words whose
# parentheses come first (``__launch_bounds__(256)``, ``__attribute__((...))``, a ``decltype(...)``
# return type), ``[[...]]`` attribute specifiers, and any template argument list of its return type
# (``typename std::enable_if<(N>0)>::type k(...)``).
_PAREN_WORDS = frozenset({"__launch_bounds__", "__maxnreg__", "__cluster_dims__", "__attribute__",
                          "__declspec", "alignas", "__align__", "decltype", "__decltype", "typeof",
                          "__typeof__", "__typeof"})
_TOKEN_RE = re.compile(r"[A-Za-z_]\w*|::|\S")
_IDENT_START = re.compile(r"[A-Za-z_]")
_GLOBAL_RE = re.compile(r"\b__global__\b")
_DIRECTIVE_RE = re.compile(r"(?m)^[ \t]*#")
_STOPS = frozenset({";", "{", "}", "__global__"})
#: how far past ``__global__`` a declaration is read: a longer one is no kernel the scan sees
_WINDOW = 65536


def _skip_balanced(tokens: Iterator, opener: str = "(", closer: str = ")") -> bool:
    """Consume a balanced ``( ... )`` (or ``[ ... ]``) whose opener was just read; braces inside balance
    too (``int n = int{3}``). False when it runs into ``;`` or a ``__global__`` first, or a ``}`` that
    closes more than it opened."""
    depth, brace = 1, 0
    for m in tokens:
        tok = m.group()
        if tok == "__global__" or (tok == ";" and brace == 0):
            return False
        if tok == "{":
            brace += 1
        elif tok == "}":
            brace -= 1
            if brace < 0:
                return False
        elif tok == opener:
            depth += 1
        elif tok == closer:
            depth -= 1
            if depth == 0:
                return True
    return False


def _skip_template_args(tokens: Iterator) -> bool:
    """Consume a template argument list whose ``<`` was just read; False when it runs into a stop first.
    A ``>`` inside parentheses (``(N>0)``) closes nothing."""
    depth, paren = 1, 0
    for m in tokens:
        tok = m.group()
        if tok in _STOPS:
            return False
        if tok == "(":
            paren += 1
        elif tok == ")":
            paren -= 1
        elif paren == 0 and tok == "<":
            depth += 1
        elif paren == 0 and tok == ">":
            depth -= 1
            if depth == 0:
                return True
    return False


def _has_body(tokens: Iterator) -> bool:
    """Whether the parameter list whose ``(`` was just read is followed by a ``{`` body before a ``;``."""
    if not _skip_balanced(tokens):
        return False
    for m in tokens:
        tok = m.group()
        if tok == "{":
            return True
        if tok in _STOPS:
            return False
    return False


def _kernel_decl(code: str, pos: int) -> Tuple[Optional[str], bool]:
    """``(name, is_definition)`` of the ``__global__`` declaration that starts at ``pos``. Reads at most
    ``_WINDOW`` characters and stops at the next ``__global__``, so a file's scan is linear."""
    tokens = _TOKEN_RE.finditer(code, pos, min(len(code), pos + _WINDOW))
    last_ident: Optional[str] = None
    pending = None
    while True:
        m = pending or next(tokens, None)
        pending = None
        if m is None:
            return None, False
        tok = m.group()
        if tok in _STOPS:
            return None, False
        if tok in _PAREN_WORDS:
            pending = next(tokens, None)
            if pending is not None and pending.group() == "(":
                pending = None
                if not _skip_balanced(tokens):
                    return None, False
            continue
        if tok == "[":                                    # an attribute specifier: [[deprecated("x")]]
            if not _skip_balanced(tokens, "[", "]"):
                return None, False
            continue
        if tok == "<" and last_ident:
            if not _skip_template_args(tokens):
                return None, False
            pending = next(tokens, None)
            if pending is not None and pending.group() == "(":
                return last_ident, _has_body(tokens)      # an explicit specialization: k<4>(...)
            continue
        if tok == "(":
            return (last_ident, _has_body(tokens)) if last_ident else (None, False)
        if _IDENT_START.match(tok):
            last_ident = tok


def _directive_spans(lx: Lexed) -> Tuple[List[int], List[int]]:
    """``(starts, ends)``: the logical span of each preprocessor directive, its splices included, and a
    block comment that runs on from its line too."""
    code, n = lx.code, len(lx.code)
    c_starts = [s for s, _e in lx.comments]
    starts: List[int] = []
    ends: List[int] = []
    for m in _DIRECTIVE_RE.finditer(code):
        if ends and m.start() < ends[-1]:
            continue
        end = code.find("\n", m.start())
        end = n if end < 0 else end
        while end < n:
            k = bisect.bisect_right(c_starts, end) - 1
            if k < 0 or not (lx.comments[k][0] <= end < lx.comments[k][1]):
                break
            end = code.find("\n", lx.comments[k][1])
            end = n if end < 0 else end
        starts.append(m.start())
        ends.append(end)
    return starts, ends


def _scan_kernels(lx: Lexed) -> List[KernelSite]:
    d_starts, d_ends = _directive_spans(lx)
    sites: List[KernelSite] = []
    for m in _GLOBAL_RE.finditer(lx.code):
        k = bisect.bisect_right(d_starts, m.start()) - 1
        if k >= 0 and m.start() < d_ends[k]:
            continue
        name, definition = _kernel_decl(lx.code, m.end())
        if name is not None:
            sites.append(KernelSite(name=name, line=lx.line(m.start()), offset=m.start(),
                                    definition=definition))
    return sites


def scan_kernels(text: str) -> List[KernelSite]:
    """Every ``__global__`` function in one file (outside comments, literals and preprocessor
    directives), in order."""
    return _scan_kernels(Lexed(text))


def _said(block: Optional[PlanBlock]) -> str:
    return f"the #plan block at line {block.open_line}" if block is not None else "no #plan block"


def scan_file(text: str) -> FileScan:
    """One file's kernels and their blocks, from one lex. Only a definition (a site with a body) decides a
    kernel's block: a declaration never does. One written name defined under two different blocks (or
    under a block and under none), as overloads or kernels of two namespaces can be, raises
    :class:`InfilePlanError` with code ``infile_plan_ambiguous`` naming both lines, because the plan's
    files are keyed by the name."""
    lx = Lexed(text)
    blocks, warnings = _scan_blocks(lx)
    ends = [b.end for b in blocks]
    kernels: Dict[str, Tuple[int, Optional[PlanBlock]]] = {}
    for site in _scan_kernels(lx):
        if not site.definition:
            continue
        k = bisect.bisect_right(ends, site.offset) - 1
        block = blocks[k] if k >= 0 and not blocks[k].empty else None
        if site.name not in kernels:
            kernels[site.name] = (site.line, block)
            continue
        line, seen = kernels[site.name]
        if seen is not block:
            raise InfilePlanError(
                site.line, f"kernel {site.name} is defined at line {line} under {_said(seen)} and at line "
                           f"{site.line} under {_said(block)}, and a kernel's plan is found by its name: give "
                           "the two kernels different names, or put both under one block",
                code=INFILE_PLAN_AMBIGUOUS)
    return FileScan(kernels=kernels, warnings=warnings)


def kernel_blocks(text: str) -> Dict[str, PlanBlock]:
    """``{kernel name: its #plan block}`` for one file's kernels that have a non-empty one
    (:func:`scan_file`)."""
    return {name: block for name, (_line, block) in scan_file(text).kernels.items() if block is not None}


def _top_level(s: str) -> List[bool]:
    """For each character of ``s``, whether it sits outside every ``()``, ``[]`` and ``<>``. A ``<`` or
    ``>`` inside parentheses or brackets (``(N>0)``) is an operator, not a template bracket."""
    top, paren, square, angle = [], 0, 0, 0
    for ch in s:
        if ch == "(":
            top.append(paren == square == angle == 0)
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
            top.append(paren == square == angle == 0)
        elif ch == "[":
            top.append(paren == square == angle == 0)
            square += 1
        elif ch == "]":
            square = max(0, square - 1)
            top.append(paren == square == angle == 0)
        elif ch == "<" and paren == square == 0:
            top.append(angle == 0)
            angle += 1
        elif ch == ">" and paren == square == 0 and angle:
            angle -= 1
            top.append(angle == 0)
        else:
            top.append(paren == square == angle == 0)
    return top


def _drop_trailing_group(s: str, opener: str, closer: str) -> str:
    """``s`` without the top-level ``opener ... closer`` group it ends with, if it ends with one."""
    s = s.rstrip()
    if not s.endswith(closer):
        return s
    top = _top_level(s)
    for i in range(len(s) - 1, -1, -1):
        if s[i] == opener and top[i]:
            return s[:i].rstrip()
    return s


def kernel_display_name(spelling: str) -> str:
    """A demangled kernel signature without its parameter list: ``void ns::k<4>`` for
    ``void ns::k<4>(float*)``, the label a person reads."""
    return _drop_trailing_group(spelling, "(", ")")


def kernel_base_name(spelling: str) -> str:
    """A kernel's name as its source writes it before the parameter list, from a demangled signature, a
    qualified name or a display name: ``k`` for ``void ns::k<4>(float*)``, ``(anonymous
    namespace)::k(int)``, ``std::enable_if<((4)>(0)), void>::type k<4>(float*)`` or ``ns::k``. It
    counts depth over ``<>``, ``()`` and ``[]``: it drops the last top-level parameter list, then an
    ABI tag and a trailing ``<...>``, then takes the last top-level ``::`` part after the last top-level
    space. The one rule that pairs a built symbol, a plan file and a ``--kernel`` with a block."""
    s = kernel_display_name(spelling)
    s = _drop_trailing_group(s, "[", "]")             # an ABI tag: k[abi:cxx11]
    s = _drop_trailing_group(s, "<", ">")
    top = _top_level(s)
    space = max((i for i, ch in enumerate(s) if ch == " " and top[i]), default=-1)
    tail = s[space + 1:]
    top = top[space + 1:]
    colon = max((i for i in range(len(tail) - 1) if tail[i:i + 2] == "::" and top[i]), default=-2)
    return tail[colon + 2:] or spelling


def merge_plan_states(base: dict, top: dict) -> dict:
    """``top`` on ``base``: a table both hold merges key by key, one level deep; any other value,
    including one argument's or one shape's table, is replaced whole (docs/PLAN_DEFINES.md §3)."""
    merged = copy.deepcopy(base)
    for key, value in top.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            inner = merged[key]
            for k, v in value.items():
                inner[k] = copy.deepcopy(v)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


#: The top-level keys a ``#plan`` block passes on to the blocks below it in its file (docs/PLAN_DEFINES.md §1).
#: An allow-list: a key is here only if it can change neither a launch's shape (grid, block, shared memory,
#: args, dims, points) nor its verdict (expected values, tolerances, checks, scoring). Every other key of a block
#: is its own kernels' alone.
STACKING_KEYS = ("defines", "sass_defines", "description", "notes", "trace", "capture", "save_h5")
#: the stacking keys in a person's words, for a refusal or a note: "[defines], [sass_defines], ... and save_h5"
STACKING_WORDS = (", ".join(f"[{k}]" if k.endswith("defines") else k for k in STACKING_KEYS[:-1])
                  + " and " + STACKING_KEYS[-1])


def stacks(key) -> bool:
    """Whether a block's top-level ``key`` reaches the kernels of the blocks below it in its file: the one rule of
    what an in-file plan inherits (:data:`STACKING_KEYS`)."""
    return key in STACKING_KEYS


def stack_paths(levels: List[Tuple[dict, int]], own: int, left_out_max: Optional[int] = None
                ) -> Tuple[Dict[tuple, int], Dict[tuple, int], bool]:
    """Which level gives each key of a kernel's plan: ``levels`` are ``(state, depth)`` nearest first (the
    explicit plan as depth ``own + 1`` when there is one, the kernel's own block as ``own``, then each block it
    sits on, 0 the lowest), merged as :func:`merge_plan_states` would merge them bottom up. A path is ``(key,)``
    for a value replaced whole and ``(table, key)`` for a key of a table merged key by key.

    -> ``(inherited, left_out, cut)``: ``{path: depth}`` of the keys a block under ``own`` gives that no nearer
    level sets, split by :func:`stacks` into the ones the kernel takes and the ones left out of its plan, which
    holds at most ``left_out_max`` (None: all; ``cut`` says some were not listed). Time linear in the keys read."""
    inherited: Dict[tuple, int] = {}
    left_out: Dict[tuple, int] = {}
    taken: set = set()
    table: Dict[str, bool] = {}     # a key a nearer level set: True while it is a table farther tables merge into
    cut = False
    for state, depth in levels:
        below = depth < own
        for key, value in state.items():
            if below and not stacks(key) and left_out_max is not None and len(left_out) >= left_out_max:
                cut = True                      # not read: it may hold more keys left out
                continue
            nearer = table.get(key)
            if nearer is False:
                continue                        # a nearer value replaced this key whole
            if isinstance(value, dict):
                table[key] = True
                paths = [(key, sub) for sub in value]
            else:
                table[key] = False
                if nearer:
                    continue                    # a nearer table replaces this value whole
                paths = [(key,)]
            for path in paths:
                if path in taken:
                    continue
                taken.add(path)
                if not below:
                    continue
                if stacks(key):
                    inherited[path] = depth
                elif left_out_max is None or len(left_out) < left_out_max:
                    left_out[path] = depth
                else:
                    cut = True
                    break
    return inherited, left_out, cut


_IDENT_RE = re.compile(r"(?<![\w#])([A-Za-z_]\w*)")
_SASS_HEAD_RE = re.compile(r"\b__sass__\s*\(")
_MACRO_PARAMS_RE = re.compile(r"(?m)^[ \t]*#[ \t]*define[ \t]+\w+\(([^)\n]*)\)[^\n]*")


def _close(code: str, i: int, open_: str, close: str) -> int:
    """The offset just past the bracket that closes the one at ``i``, or the end of ``code``."""
    depth = 0
    for k in range(i, len(code)):
        if code[k] == open_:
            depth += 1
        elif code[k] == close:
            depth -= 1
            if depth == 0:
                return k + 1
    return len(code)


CLUSTER_DIMS = "__cluster_dims__"
_CLUSTER_DIMS_OPEN = re.compile(r"\b" + CLUSTER_DIMS + r"\s*\(")
#: An attribute's arguments are short, so the scan reads no further than this for their closing bracket:
#: an attribute someone is still typing never makes a build read the rest of the file.
_CLUSTER_DIMS_SPAN = 400


def _group(code: str, i: int) -> Optional[str]:
    """The text inside the brackets that open at ``i``, or None when ``code`` ends before they close."""
    end = _close(code, i, "(", ")")
    return code[i + 1:end - 1] if code[i:end].count("(") == code[i:end].count(")") else None


def doubled_cluster_dims(text: str) -> List[Tuple[int, List[str]]]:
    """``(line, the numbers as written)`` of each ``__cluster_dims__((x, y, z))`` in one file's code (outside
    comments and literals): one argument in brackets of its own, with a comma at their top level. Doubled
    brackets make one argument, whose value by C's comma operator is its last number, so nvcc compiles the
    kernel for cluster [z, 1, 1] and says nothing. An argument that holds ``<`` or ``>`` is left alone,
    because its comma may be a template's."""
    if CLUSTER_DIMS not in text:
        return []                                   # the common case: no lex
    lx = Lexed(text)
    found = []
    for m in _CLUSTER_DIMS_OPEN.finditer(lx.code):
        at = m.end() - 1
        arg = (_group(lx.code[at:at + _CLUSTER_DIMS_SPAN], 0) or "").strip()
        inner = _group(arg, 0) if arg.startswith("(") else None
        if inner is None or len(inner) != len(arg) - 2 or "<" in inner or ">" in inner:
            continue                                # not one bracketed argument, or one this scan cannot read
        top = _top_level(inner)
        cuts = [-1] + [k for k, ch in enumerate(inner) if ch == "," and top[k]] + [len(inner)]
        if len(cuts) > 2:
            found.append((lx.line(m.start()), [" ".join(inner[a + 1:b].split()) for a, b in zip(cuts, cuts[1:])]))
    return found


def _without_sass_rows(code: str) -> str:
    """``code`` with the rows of each ``__sass__(binders){rows}`` block blanked, offsets kept: they are
    SASS, not C++, while the binders are C++ and stay."""
    out, last = [], 0
    for m in _SASS_HEAD_RE.finditer(code):
        if m.start() < last:
            continue
        after = _close(code, m.end() - 1, "(", ")")
        brace = after + len(code[after:]) - len(code[after:].lstrip())
        if code[brace:brace + 1] != "{":
            continue
        end = _close(code, brace, "{", "}")
        out += [code[last:brace + 1], _blank(code[brace + 1:end - 1])]
        last = end - 1
    return "".join(out) + code[last:]


def identifier_lines(text: str, names) -> Dict[str, List[int]]:
    """``{name: [lines]}`` where each of ``names`` stands as a bare identifier in ``text``'s C++, read on
    :class:`Lexed`'s logical code (line splices removed, comments and literal contents blanked), at the
    physical line it starts on. Never in a comment, a literal or the rows of a ``__sass__`` block; never as
    ``#name`` (how inline SASS reads a define), a literal's prefix (``L'X'``, ``R"(x)"``), a member or a
    scoped name (``a.name``, ``p->name``, ``Cfg::name``, across lines too) or a function-like macro's
    parameter."""
    wanted = set(names)
    lx = Lexed(text)
    code = _without_sass_rows(lx.code)
    params = [(m.start(), m.end(), {p.strip() for p in m.group(1).split(",")})
              for m in _MACRO_PARAMS_RE.finditer(code)]
    out: Dict[str, List[int]] = {}
    for m in _IDENT_RE.finditer(code):
        name = m.group(1)
        if name not in wanted:
            continue
        if name in _RAW_PREFIXES | _LITERAL_PREFIXES and code[m.end():m.end() + 1] in ("'", '"'):
            continue
        k = m.start() - 1
        while k >= 0 and code[k].isspace():          # whitespace and newlines may part a member from its object
            k -= 1
        if code[k:k + 1] == "." or code[max(k - 1, 0):k + 1] in ("->", "::"):
            continue
        if any(a <= m.start() < b and name in ps for a, b, ps in params):
            continue
        out.setdefault(name, []).append(lx.line(m.start()))
    return out
