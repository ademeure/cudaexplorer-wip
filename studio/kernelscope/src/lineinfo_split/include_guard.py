"""Refuse an escaping ``#include`` / ``#embed`` in posted source before any tool reads it.

The preprocessor resolves includes by reading files, and nvcc's diagnostics echo file
content, so an absolute or tree-escaping include is a read channel into the serve's files
(``#include "/home/<user>/.config/..."``). This scans each posted file and refuses, by name
and line, any directive that:

- is ``#embed`` / ``__has_embed`` (reads an arbitrary file wholesale), or
- is computed (``#include MACRO``: no literal name to check), or
- names an absolute path, or a path that escapes the posted file's tree.

A clean relative name (no ``..``, not absolute) is always safe: every search base — the file's
own directory, the recorded ``-I`` dirs, the toolkit's system dirs — is inside the tree or the
toolkit, so resolution cannot leave it. Toolkit headers reached through angle brackets
(``<cuda_fp16.h>``, ``<cuda/std/cmath>``) are clean relative names and pass.

Comments, string/char/raw literals and ``%:`` digraphs are handled as the compiler does (line
splices joined first, then literals and comments blanked, the digraph mapped only in code) so a
directive quoted in a comment or string is not mistaken for a real one, and a directive split
across lines or hidden behind a comment still is one. An opener with no end is read as gcc reads it,
a comment or raw string to the end of the text and a quote to the end of its line, in one step. This
scan and gcc's preprocessor can still disagree on where a comment or literal ends, so a second reading
leaves each one that spans a line end, or has no end, as code (``_readings``). What it finds there
counts only when it could read outside the tree: an absolute, escaping or computed include, an
``#embed``, the words ``GCC dependency`` as two tokens or in a ``_Pragma`` string, or a line marker
naming a file. So an escaping include written inside a multi-line comment or raw string refuses, and
so do those two words, while a commented-out toolkit include or a ``# 4 warps`` comment line does
not. A third pass (``_line_starts``) reads every line start with gcc's own grammar for a directive's head, in which a
block comment before or after the hash is one blank, and on each ``#if``, ``#elif`` or ``#define``
line it finds (a macro carries the
operator into a condition only from a ``#define``), every ``__has_include()`` operand up to the line's
end or a ``//`` with no quote mark before it in the directive's code, as gcc reads a header name, so a
directive written plainly is judged wherever the scan thought a comment or literal began or ended. A
quoted operand whose name ends in an odd run of backslashes (``"a\\"``) refuses, because the scan reads
the last one as escaping the closing quote and gcc does not, so they end the name, and read the rest of
the line, at different places; a backslash anywhere else in a name ends it at the same quote for both. An
operator a macro spells or pastes together, a ``#pragma`` (the word search above judges ``GCC
dependency``) and a trigraph (``??=`` for the hash, under ``-std=c++14`` or older) are not read as
directives by this pass. The readings and the pass take a directive's operand as gcc takes a header name, past
blanks and whole block comments (an ``#include`` with a comment over two lines before ``<cuda_fp16.h>`` names that
toolkit header in each), and find where it ends by bisection, and the checks of a guest build share one reading of
its source (``one_reading``).

Before scanning, the text is normalized the way nvcc's preprocessor sees it: a leading UTF-8 BOM
dropped and CRLF/bare-CR folded to ``\n`` (else a directive after a bare CR or a BOM stays out of
the scan while nvcc honours it); a NUL byte, which nvcc ignores and compiles past, is refused.

An operand is resolved through the posted tree in nvcc's search order: a quoted name beside the
including file, then each recorded ``-I`` dir (an angle name only the ``-I`` dirs). A name no
base finds goes on into the toolkit/system dirs, and ``#include_next`` skips the includer's own
dir, so either is judged by the name alone: in-tree only if it never climbs above the dir that
resolves it. An angle header name holding a quote or comment character (part of the name to
nvcc, a literal to the scan) refuses.
"""
from __future__ import annotations

import bisect
import collections
import contextlib
import hashlib
import posixpath
import re
import threading
from typing import Dict, List, NamedTuple, Optional, Tuple

from .names import path_size_error

CODE = "include_escapes"
_ESCAPES = "is absolute or escapes the posted source tree"
# The fix that worked for a kernel agent (kernel-lab 002-prims) whose source said
# #include "../src/mk/tma.cuh": post the header inside the build and name it from a search dir.
# Every caller (propose_version, project saves, a project's side compiles) searches the tree root
# when it records no include dirs, so the root-relative spelling holds for all of them; only a
# propose_version files build takes include_dirs of its own choosing.
ESCAPE_HINT = ('post the header with the source, inside the build\'s tree (a one-source build: send '
               'files instead), and include it by a path with no "..", one found beside the '
               'including file or under a directory the build searches. With src/mk/tma.cuh posted, '
               '#include "src/mk/tma.cuh" resolves from the tree root, or, in a propose_version files '
               'build with include_dirs: ["src"] (which then searches only those directories), '
               '#include "mk/tma.cuh"')

# One build scans the whole posted tree twice (the project write-back, then the materialize), and
# the next build again with one file changed. A file's verdict depends only on its path, its text,
# the posted file set and the -I dirs, so it is kept under exactly those (the text by its sha256).
_MEMO_MAX = 2048
_memo: "collections.OrderedDict[tuple, tuple]" = collections.OrderedDict()
_memo_lock = threading.Lock()

# Comments, string/char/raw-string literals and numbers, in ONE alternation matched left to right,
# so a ``/*`` inside a string stays part of the string and a ``"`` inside a comment stays part of
# the comment (whichever token opens first wins) — a two-pass "comments then strings" blank lets a
# ``"/*"`` string swallow a later real directive. A comment or literal is blanked whole, newlines
# too: nvcc reads it as one space, so a directive continues past a multi-line comment
# (``#/*\n*/include``) and text after one is not at a line start. A plain ``"..."`` that is an
# include's own header-name operand is kept. A number is kept, matched so that a C++14 digit
# separator (``1'000``) is part of it and does not open a char literal. gcc takes a letter outside
# ASCII and ``$`` as identifier characters, in a number too (``1é'a`` is one number), and an ``R``
# after one is part of an identifier and opens no raw string, so ``\w`` and ``$`` stand for them. A
# char literal may be empty (``''``), as gcc lexes one. An opener with no end (group ``open``, tried
# after the closed forms) is one token to where gcc stops reading it: a comment or raw string to the
# end of the text, a quote to the end of its line. Taking it whole keeps the scan linear; trying every
# opener inside it again, as the scan once did, took time in the square of the text's length.
_COMMENT_OR_LITERAL = re.compile(
    r'/\*.*?\*/|//[^\n]*'
    r'|(?<![\w$])(?:u8|[uUL])?R"(?P<d>[^()\\\s]{0,16})\(.*?\)(?P=d)"'
    r'|(?P<s>(?:u8|[uUL])?")(?:\\.|[^"\\\n])*"'
    r"|(?:u8|[uUL])?'(?:\\.|[^'\\\n])*'"
    r"|(?P<num>(?<![\w$])\.?[0-9](?:[\w.$]|'+(?=[\w$])|(?<=[eEpP])[+-])*)"
    r'|(?P<open>/\*.*|(?<![\w$])(?:u8|[uUL])?R"[^()\\\s]{0,16}\(.*'
    r"""|(?:u8|[uUL])?"(?:\\.|[^"\\\n])*|(?:u8|[uUL])?'(?:\\.|[^'\\\n])*)""",
    re.S)
# nvcc treats space, tab, form feed and vertical tab between directive tokens as whitespace.
_WS = r"[ \t\f\v]*"
# the tail of an include directive or __has_include()/__has_embed() head, right before its
# ``"..."`` operand (earlier comments on the line already blanked to spaces), so that header-name
# operand is kept (``#if __has_include("x.h")`` is a literal operand, not a string).
_OPERAND_HEAD = re.compile(
    r"(?:#" + _WS + r"(?:include_next|include|import|embed)"
    r"|(?<![A-Za-z0-9_])__has_(?:include_next|include|embed)(?:__)?" + _WS + r"\()" + _WS + r"$")
# how much of the current line the operand-head test reads; a head padded wider than this is
# not seen, so its operand is blanked and the directive refuses (never passes)
_TAIL = 512

# a backslash, optional blanks and a line end: one line splice
_SPLICE = re.compile(r"\\[ \t\f\v]*(?:\r\n|\r|\n)")

# A file-inclusion directive at the start of a logical line: keyword + the rest of the line.
_DIRECTIVE = re.compile(r"^" + _WS + r"(?P<hash>#)" + _WS
                        + r"(?P<kw>include_next|include|import|embed)\b(?P<rest>[^\n]*)", re.M)
# ``__has_include(`` / ``__has_embed(`` anywhere (inside a ``#if``), not in a longer identifier, and gcc 9's
# ``__has_include__(`` spelling of the same operator; a bare ``defined(__has_include)`` / ``#ifdef __has_include`` is
# a feature test, not a read.
_HAS = re.compile(r"(?<![A-Za-z0-9_])__has_(?P<kw>include_next|include|embed)(?:__)?\b" + _WS + r"\(")
# ``GCC dependency`` as two words, in code or inside a string or raw-string literal:
# ``#pragma GCC dependency "path"`` makes the host compiler look at ``path`` and say whether it is
# missing, unreadable or newer than the source. In code the words are the directive itself or the
# argument a macro stringifies into ``_Pragma``, on one line or across lines, with blanks or comments
# between them (_dependency_words). In a literal they are the operand of ``_Pragma``, given there or
# held in a macro. A text scan is a first refusal, not a proof: a macro that pastes a word together
# from parts still reaches the compiler.
_GCC = re.compile(r"(?<![A-Za-z0-9_])GCC\b")
_DEPENDENCY_WORD = re.compile(r"dependency\b")
_SPACES = re.compile(r"\s*")
_DEPENDENCY_IN_LITERAL = re.compile(r"GCC(?:\s|\\[ntfv])+dependency\b")
# a comment in such a literal: a closed one (group 1 holds its ``*/``) is one space, and the text from a ``/*``
# with no ``*/`` after it is left as it is, taken in one step so that a literal full of them costs one pass. Group
# 1, not the match's last two characters, tells them apart, as ``/*/`` at the end matches through ``\Z``.
_COMMENT_IN_LITERAL = re.compile(r"/\*.*?(\*/|\Z)", re.S)
# A _Pragma operator and its string (group raw or plain), with blanks and block comments between them, as gcc reads
# them. A match takes whatever it can, a comment, raw string or quote with no end included, and the parts after the
# operator's name are optional, so every match succeeds where it starts and the pattern reads the text once.
_GAP = r"(?:\s|/\*(?:[^*]|\*(?!/))*(?:\*/|\Z))*"
_PRAGMA_OPERATOR = re.compile(
    r"(?<![\w$])_Pragma(?![\w$])" + _GAP + r"(?:\(" + _GAP
    + r'(?:(?:u8|[uUL])?R"(?P<d>[^()\\\s]{0,16})\((?P<raw>.*?)(?:\)(?P=d)"|\Z)'
    + r'|(?:u8|[uUL])?"(?P<plain>(?:\\.|[^"\\\n])*)"?)?)?', re.S)
# a universal character name spells a letter of either word (``depen\u0064ency``)
_UCN = re.compile(r"\\u([0-9A-Fa-f]{4})|\\U([0-9A-Fa-f]{8})")

# The line-start pass (_line_starts). gcc can begin a directive only at a line start of the joined text, and from
# there its grammar is short: blanks and whole block comments, which may cross line ends, then the hash or ``%:``,
# then blanks and block comments again, then the directive's name. Reading every line start that way finds every
# directive gcc can read, whatever the scan made of the comments and literals around it. A splice that gcc keeps
# lies inside a raw string, so joining it never removes a line start where gcc could begin a directive. gcc reads
# ``__has_include()`` and its kin only in an ``#if`` or ``#elif``, and a macro carries one there only from a
# ``#define``, so the pass looks for them on those three kinds of line alone, from the directive's name to the end of
# the line's code (_Heads.line_end). The pass parses no literal, since a literal is what the scan may misread, so that
# stretch takes in the line's one-line comments and literals too, and the operator's words there refuse, as in
# ``#define DOC "__has_include(x)"``. The words are left to the two readings everywhere else: in a ``//`` comment that
# ends such a line's code, and in a comment, literal or code on any other line, where the first reading blanks a
# one-line comment or literal and the second reads one over several lines as code.
# A gap of more than _HEAD_COMMENTS comments in a row, and a header name longer than _OPERAND_MAX characters, are
# refused rather than read on, by the readings and the pass alike (_Heads.operand).
_HEAD_COMMENTS = 16
_OPERAND_MAX = 4096
_UNREAD = (f"a line whose head holds more than {_HEAD_COMMENTS} comments in a row, or a header name longer than "
           f"{_OPERAND_MAX} characters, which the include scan does not read past")
_BLANKS = re.compile(r"[ \t\f\v]*")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+")
_HAS_CALL = re.compile(r"(?<![A-Za-z0-9_$])__has_(?P<kw>include_next|include|embed)(?:__)?(?![A-Za-z0-9_$])")
# what after ``#line`` names no file: a plain number
_PLAIN_LINE = re.compile(_WS + r"[0-9]+" + _WS + r"(?:\n|\Z)")


def _join_splices(text: str) -> Tuple[str, List[int]]:
    """``text`` with ``\\<newline>`` line splices removed, and a parallel list giving the
    original 1-based line of each surviving character."""
    out: List[str] = []
    line_at: List[int] = []
    line, pos = 1, 0
    # whole segments between splices, so the per-character work stays in C (a 25 KB kernel took
    # 7 ms one character at a time, the bulk of the NVRTC path's eligibility check)
    for m in _SPLICE.finditer(text):
        line = _segment(text[pos:m.start()], line, out, line_at) + 1
        pos = m.end()
    _segment(text[pos:], line, out, line_at)
    return "".join(out), line_at


def _segment(seg: str, line: int, out: List[str], line_at: List[int]) -> int:
    """Append ``seg`` and the line of each of its characters (a newline belongs to the line it
    ends); the line its last character is on."""
    out.append(seg)
    parts = seg.split("\n")
    for k, part in enumerate(parts):
        line_at.extend([line + k] * (len(part) + (k < len(parts) - 1)))
    return line + len(parts) - 1


def _code_digraph(s: str) -> str:
    return s.replace("%:", "# ")                        # 2 chars -> 2 chars; keeps length


def _scanned(text: str, spans_as_code: bool = False) -> Tuple[str, List[int], str]:
    """``(code with comments/literals blanked and digraphs mapped, char->line, joined text)``:
    ``text`` with line splices joined, then each comment or literal blanked. Every step keeps
    length, so an offset in the scanned string indexes the line map and the joined text alike.

    The ``%:`` -> ``#`` digraph is mapped only in code, never inside a comment or a
    string/char/raw literal: a ``%:`` in a raw-string delimiter (``R"%:(...)%:"``) or body is
    literal text, not a digraph, and mapping it blindly first would corrupt the delimiter and
    expose the literal's contents to the directive scan.

    ``spans_as_code``: the second reading (:func:`_readings`), in which a comment or literal that
    spans a line end, or has no end, is left as code."""
    joined, line_at = _join_splices(text)
    out: List[str] = []
    tail = ""                                   # the end of the current scanned line
    pos = 0
    for m in _COMMENT_OR_LITERAL.finditer(joined):
        code = _code_digraph(joined[pos:m.start()])    # digraph maps in code only
        nl = code.rfind("\n")
        tail = (code[nl + 1:] if nl >= 0 else tail + code)[-_TAIL:]
        tok = m.group(0)
        if spans_as_code and ("\n" in tok or m.group("open") is not None):
            tok = _code_digraph(tok)
        elif m.group("num") is None and not (m.group("s") is not None and _OPERAND_HEAD.search(tail)):
            tok = " " * len(tok)                # a comment or literal: one space to nvcc, blanked
        out += (code, tok)                      # a number or an include's "..." name is kept
        tail = (tail + tok).rsplit("\n", 1)[-1][-_TAIL:]
        pos = m.end()
    out.append(_code_digraph(joined[pos:]))
    return "".join(out), line_at, joined


def _readings(text: str) -> Tuple[List[str], List[int], str]:
    """``([code, ...], char->line, joined text)``: :func:`_scanned`'s code of ``text``, then, when it differs, a
    second reading in which every comment or literal that spans a line end or has no end is left as code. This
    scan and a compiler's preprocessor can disagree on where a comment or literal ends (a splice inside a raw
    string for gcc, and NVRTC's front end was never checked against an opener with no end), and a directive the
    compiler reads as code inside a span the scan blanked would pass unseen. A directive starts a line, so the span
    that hides it holds a line end or runs to the end of the text. Most such spans are plain comments, so what only
    the second reading finds counts only when it could read outside the tree (:func:`_reaches_out`,
    :func:`_dependency_words`, _PRAGMA_OPERATOR, _NAMED_MARKER)."""
    s, line_at, joined = _scanned(text)
    loose = _scanned(text, spans_as_code=True)[0]
    return ([s] if loose == s else [s, loose]), line_at, joined


def _reaches_out(kw: str, operand: Optional[str]) -> bool:
    """A directive the second reading or the line-start pass finds counts when it could read outside the tree: an
    ``#embed`` or ``__has_embed()``, a computed one (no literal operand), one whose name is absolute or climbs with
    ``..``, or a quoted one that this scan and gcc end at different places (:func:`_ends_apart`). A plain relative
    name, such as a commented-out toolkit header, is left to the first reading."""
    if "embed" in kw or operand is None:
        return True
    if _ends_apart(operand):
        return True
    name = operand[1:-1].replace("\\", "/")
    t = posixpath.normpath(name) if name else ""
    return _is_absolute(name) or t == ".." or t.startswith("../") or '"' in name


def _ends_apart(operand: str) -> bool:
    """Whether this scan and gcc end the header name ``operand`` at different places: a quoted name that ends in an odd
    run of backslashes (``"a\\"``), the last of which the scan reads as escaping the closing quote, so it reads on,
    while gcc, for which a backslash in a header name escapes nothing, ends the name there. A backslash anywhere else
    in a name, as in ``"win\\compat.h"``, ends it at the same quote for both."""
    name = operand[1:-1]
    return operand[0] == '"' and (len(name) - len(name.rstrip("\\"))) % 2 == 1


def _is_absolute(name: str) -> bool:
    return name.startswith(("/", "\\")) or bool(re.match(r"[A-Za-z]:", name))


def _destringized(m: re.Match) -> str:
    """The string of a _PRAGMA_OPERATOR match as gcc destringizes it for the pragma line it reads: a raw string's body
    as written, and a plain string's with each backslash and quote, and each backslash and backslash, made the one
    character after the backslash; empty when the operand is no literal."""
    if m.group("raw") is not None:
        return m.group("raw")
    return re.sub(r'\\(["\\])', r"\1", m.group("plain") or "")


def _names_dependency(text: str) -> bool:
    """Whether a literal, or a _Pragma operand's destringized text, names ``GCC dependency`` as _Pragma reads its
    string, as a line of code: a comment is white space and a universal character name is its letter."""
    text = _UCN.sub(lambda u: chr(int(u.group(1) or u.group(2), 16)), text)
    text = _COMMENT_IN_LITERAL.sub(lambda c: " " if c.group(1) else c.group(0), text)
    return bool(_DEPENDENCY_IN_LITERAL.search(text))


def _dependency_words(code: str) -> List[int]:
    """The offset of each token GCC in a reading's ``code`` that the word dependency follows as the next token, past
    blanks and comments, each of which gcc reads as a blank. The first reading has blanked every comment already. In
    the second reading (_readings) a comment or literal over lines is code, so the words count wherever they stand
    there, prose in such a comment included: gcc may read the span as code, where the words can head a ``#pragma``
    line or be the argument a macro stringizes into ``_Pragma``. The walk from a GCC passes a block comment whole, to
    the first ``*/`` after its ``/*``, and a ``//`` comment to its line's end, each found by bisection, and stops at
    a block comment with no end, as gcc reads no token past one. Where a walk ends is kept for every offset it read
    on from, so the walks of all the GCC tokens one gap holds take each step once."""
    heads = [m.start() for m in _GCC.finditer(code)]
    if not heads:
        return []
    closers = [m.start() for m in re.finditer(r"\*/", code)]
    line_ends = [m.start() for m in re.finditer("\n", code)]
    ends: Dict[int, int] = {}                   # where the walk from an offset ends, -1 inside an endless comment
    out: List[int] = []
    for at in heads:
        pos, walked = at + 3, []
        while pos not in ends:
            walked.append(pos)
            pos = _SPACES.match(code, pos).end()
            if code.startswith("/*", pos):
                k = bisect.bisect_left(closers, pos + 2)
                if k == len(closers):
                    pos = -1
                    break
                pos = closers[k] + 2
            elif code.startswith("//", pos):
                k = bisect.bisect_left(line_ends, pos)
                pos = line_ends[k] if k < len(line_ends) else len(code)
            else:
                break
        else:
            pos = ends[pos]
        for state in walked:
            ends[state] = pos
        if pos >= 0 and _DEPENDENCY_WORD.match(code, pos):
            out.append(at)
    return out


class _Heads:
    """A joined text with what the line-start pass looks up in it by bisection, rather than by reading the text
    again: the sorted offsets of its line starts, of every block-comment opener and closer, of every ``//`` and of
    every quote mark. ``_past`` keeps, per closer, where the blanks after it end, and ``_ends`` where the directive
    line read on from a step of :meth:`line_end` ends, by the step's offset and whether a quote mark came in the code
    before it, so each is found at most twice however many heads reach it."""

    def __init__(self, joined: str):
        self.text = joined
        self.starts = [0] + [m.end() for m in re.finditer("\n", joined)]
        self.openers = [m.start() for m in re.finditer(r"/\*", joined)]
        self.closers = [m.start() for m in re.finditer(r"\*/", joined)]
        self.slashes = [m.start() for m in re.finditer(r"(?=//)", joined)]     # overlapping, so /// holds two
        self.quotes = [m.start() for m in re.finditer(r"[\"']", joined)]
        # where a header name that opens with the key may end: its next quote, or its next >
        self.name_ends = {'"': [q for q in self.quotes if joined[q] == '"'],
                          "<": [m.start() for m in re.finditer(">", joined)]}
        self._past: Dict[int, int] = {}
        self._ends: Dict[Tuple[int, bool], int] = {}
        self._names: Dict[int, str] = {}       # each header name read, by the offset it starts at

    def _closer(self, opener: int) -> Optional[int]:
        """The index in ``closers`` of the ``*/`` that ends a comment opened at ``opener``, or None when none does."""
        k = bisect.bisect_left(self.closers, opener + 2)
        return k if k < len(self.closers) else None

    def skip(self, pos: int) -> Tuple[Optional[int], bool]:
        """``(offset, crowded)``: past the blanks and whole block comments from ``pos``. The offset is None at a
        comment with no end (gcc reads the rest of the text as that one comment), and past _HEAD_COMMENTS comments
        in a row, when ``crowded`` is True."""
        text = self.text
        pos = _BLANKS.match(text, pos).end()
        for _ in range(_HEAD_COMMENTS):
            if not text.startswith("/*", pos):
                return pos, False
            k = self._closer(pos)
            if k is None:
                return None, False
            if k not in self._past:
                self._past[k] = _BLANKS.match(text, self.closers[k] + 2).end()
            pos = self._past[k]
        return (None, True) if text.startswith("/*", pos) else (pos, False)

    def operand(self, pos: int) -> Tuple[Optional[int], Optional[str], bool]:
        """``(start, name, read)`` of the literal operand after ``pos``, as gcc reads a header name past blanks and
        whole block comments (:meth:`skip`), a quoted one ending at its next quote since a backslash escapes nothing
        there: ``"name"`` or ``<name>`` with its quotes or brackets and the offset it starts at, or two Nones when no
        literal is there or it has no end on its line. ``read`` is False when the pass does not read on, past
        _HEAD_COMMENTS comments in a row or for a name longer than _OPERAND_MAX characters. The name's end is found by
        bisection in the sorted marks, reading none of its characters, so operands that start apart but share one
        line, such as a run of ``__has_include(<`` with no ``>``, cost no more together than the text, and
        the heads that reach one operand past a shared comment share one copy of it."""
        pos, crowded = self.skip(pos)
        if pos is None:
            return None, None, not crowded
        ends = self.name_ends.get(self.text[pos:pos + 1])
        if ends is None:
            return None, None, True
        k = bisect.bisect_right(self.starts, pos)
        line_end = self.starts[k] - 1 if k < len(self.starts) else len(self.text)
        j = bisect.bisect_right(ends, pos)
        stop = ends[j] if j < len(ends) and ends[j] < line_end else None       # the closing quote or bracket
        if stop is None or stop + 1 - pos > _OPERAND_MAX:
            return None, None, (line_end if stop is None else stop) - pos < _OPERAND_MAX
        if pos not in self._names:
            self._names[pos] = self.text[pos:stop + 1]
        return pos, self._names[pos], True

    def line_end(self, pos: int) -> int:
        """Where the code of the directive line read on from ``pos`` ends. The walk reads the code left to right. It
        passes a block comment whole, to the first ``*/`` after its ``/*``, since gcc reads one as a blank, line ends
        and all, so a ``/*`` that a comment's ``*/`` and a ``*`` after it spell opens nothing. It stops at a ``//``,
        which leaves its comment out, or else at the first line end outside a comment, and a ``/*`` with no ``*/``
        after it stops it at its line's end, as gcc reads no code past one. Up to the first quote mark in the code
        everything read is code to gcc too, a quote mark inside a comment being the comment's text. Past it a literal
        may hold what follows, a raw string over lines among them, and the walk parses no literal, since a literal is
        what the scan may misread. So no ``//`` stops the walk there, and every ``/*`` counts as an opener, one inside
        a literal too, which can only make the line longer. Each step is a bisection in the sorted marks, and each
        step's answer is kept by its offset and quote state, so all the heads' walks together take each step once."""
        walked = []
        quoted = False
        while (pos, quoted) not in self._ends:
            walked.append((pos, quoted))
            k = bisect.bisect_right(self.starts, pos)
            end = self.starts[k] - 1 if k < len(self.starts) else len(self.text)
            opener = self._next(self.openers, pos, end)
            if not quoted:
                slash = self._next(self.slashes, pos, end)
                quote = self._next(self.quotes, pos, end)
                if slash < min(opener, quote):
                    end = slash                         # a // in the code ends it, its comment left out
                    break
                if quote < opener:
                    pos, quoted = quote + 1, True       # a literal may open here
                    continue
            if opener == end:
                break                                   # no comment opens on the rest of this line
            c = self._closer(opener)
            if c is None:
                break                                   # a comment with no end: gcc reads no code past it
            pos = self.closers[c] + 2                   # past the comment, on this line or a later one
        else:
            end = self._ends[(pos, quoted)]
        for state in walked:
            self._ends[state] = end
        return end

    @staticmethod
    def _next(marks: List[int], pos: int, end: int) -> int:
        """The first offset in the sorted ``marks`` from ``pos`` and before ``end``, or ``end`` when there is none."""
        k = bisect.bisect_left(marks, pos)
        return marks[k] if k < len(marks) and marks[k] < end else end


def _line_starts(heads: _Heads) -> Tuple[List[Tuple[int, str, str, Optional[str]]], List[int], List[int]]:
    """The line-start pass over the joined text ``heads`` indexes: ``(includes, markers, unread)``. ``includes``
    holds ``(offset, keyword, what, operand)`` for every ``#include``, ``#include_next``, ``#import`` and ``#embed``
    gcc can read at a line start, and every ``__has_include()``, ``__has_include_next()`` and ``__has_embed()`` on an
    ``#if``, ``#elif`` or ``#define`` line found that way, from its name through its end (:meth:`_Heads.line_end`),
    with the operand read as gcc reads a header-name (None when it is not a literal). ``markers`` holds the offset of
    every ``#line`` or ``# <number>`` line that may name a file, and ``unread`` the offset of every directive the pass
    does not read on (_UNREAD). Every row is a candidate whatever the scan made of the text around it, so a caller
    counts only those that could read outside the tree (:func:`_reaches_out`).

    Several line starts can reach one hash, several hashes one directive name and several calls one ``(``, each past a
    shared comment, so each of those is read once, from the first that reaches it. The searched lines are searched
    once, however they overlap, each comment's end is found by bisection, and so is each step of a searched line's
    walk to its end, which all the heads share (:meth:`_Heads.line_end`), and each operand's end
    (:meth:`_Heads.operand`): the pass takes time in proportion to n log n for n characters, besides one copy of the
    operand, at most _OPERAND_MAX characters, from each offset where one starts."""
    joined = heads.text
    includes: List[Tuple[int, str, str, Optional[str]]] = []
    markers: List[int] = []
    unread: List[int] = []
    hashes, names, parens = set(), set(), set()
    searched_from: List[int] = []               # where the rest of each #if, #elif and #define line starts
    for start in heads.starts:
        at, crowded = heads.skip(start)
        if crowded:
            unread.append(start)
        if at is None or at in hashes or not joined.startswith(("#", "%:"), at):
            continue
        hashes.add(at)
        pos, crowded = heads.skip(at + (1 if joined[at] == "#" else 2))
        if crowded:
            unread.append(at)
        if pos is None or pos in names:
            continue
        names.add(pos)
        name = _NAME.match(joined, pos)
        kw = name.group(0) if name else ""
        if kw in ("include", "include_next", "import", "embed"):
            _start, operand, read = heads.operand(name.end())
            if read:
                includes.append((at, kw, "#" + kw, operand))
            else:
                unread.append(at)
        elif kw in ("if", "elif", "define"):
            searched_from.append(name.end())
        elif kw == "line" and not _PLAIN_LINE.match(joined, name.end()):
            markers.append(at)
        elif kw[:1].isdigit():
            # gcc reads a comment between the number and the file name as a blank
            pos, crowded = heads.skip(name.end())
            if crowded or (pos is not None and joined.startswith('"', pos)):
                markers.append(at)
    searched = 0                                # the lines are searched up to here
    for start in sorted(searched_from):
        end = heads.line_end(start)
        # a line's code ends at a line end or a //, which no call spans, so a stretch already searched is left out
        # whole
        for m in _HAS_CALL.finditer(joined, max(start, searched), end):
            pos, crowded = heads.skip(m.end())
            if crowded:
                unread.append(m.start())
            if pos is None or pos in parens or not joined.startswith("(", pos):
                continue
            parens.add(pos)
            _start, operand, read = heads.operand(pos + 1)
            if read:
                includes.append((m.start(), m.group("kw"), f"__has_{m.group('kw')}()", operand))
            else:
                unread.append(m.start())
        searched = max(searched, end)
    return includes, markers, unread


class _Read(NamedTuple):
    """A normalized text as every check of it reads it (:func:`_read`)."""
    readings: List[str]                         # the first reading's code, then the second's when it differs
    line_at: List[int]                          # the 1-based line of each character of the joined text
    joined: str
    heads: _Heads
    includes: List[Tuple[int, str, str, Optional[str]]]     # the line-start pass's finds (_line_starts)
    markers: List[int]
    unread: List[int]


_kept = threading.local()                      # each thread's readings kept inside one_reading()


@contextlib.contextmanager
def one_reading():
    """Inside it, every check of a text shares one reading of it (:func:`_read`), and the readings are dropped at its
    end, so none outlives the checks. A guest build checks its source three times in a row (:func:`operands`,
    :func:`refusal` and :func:`line_markers`, in serve/guest_build.py), and its source may be kept no longer than
    the build."""
    _kept.reads = {}
    try:
        yield
    finally:
        _kept.reads = None


def _read(text: str) -> _Read:
    """``text`` (normalized) read for every check of it: its two readings (:func:`_readings`) and the line-start pass
    (:func:`_line_starts`), read once inside :func:`one_reading`."""
    reads = getattr(_kept, "reads", None)
    if reads is not None and text in reads:
        return reads[text]
    readings, line_at, joined = _readings(text)
    heads = _Heads(joined)
    r = _Read(readings, line_at, joined, heads, *_line_starts(heads))
    if reads is not None:
        reads[text] = r
    return r


def _dirset(fileset) -> set:
    """Every directory the posted tree contains (prefixes of the file relpaths), plus the root
    ``""``. A ``..`` only resolves through a directory that exists, as on a real filesystem."""
    dirs = {""}
    for f in fileset:
        parts = f.split("/")
        for i in range(1, len(parts)):          # every prefix but the basename
            dirs.add("/".join(parts[:i]))
    return dirs


def _resolve(base: str, name: str, fileset, dirset) -> str:
    """How nvcc's search at one base ``base`` (a tree-relative directory, ``""`` the root) would
    resolve a relative quoted ``name``, resolving ``..`` through the posted tree as the filesystem
    does — ``"FOUND"`` (a posted file, nvcc stops here), ``"NOTFOUND"`` (no such path in-tree, nvcc
    tries the next base) or ``"ESCAPE"`` (it climbs above the tree root, where it would read a
    server file outside the posted tree)."""
    parts = [c for c in base.split("/") if c and c != "."]
    out = 0                                     # >0 once resolution has climbed above the root
    comps = name.split("/")
    for i, c in enumerate(comps):
        if c in ("", "."):
            continue
        if c == "..":
            if out or not parts:
                out += 1                        # at/above the root, ``..`` leaves the tree
            else:
                parts.pop()
            continue
        if out:
            continue                            # already outside: deeper names stay outside
        cand = "/".join(parts + [c])
        if i == len(comps) - 1:
            return "FOUND" if cand in fileset else "NOTFOUND"
        if cand in dirset:
            parts.append(c)
        else:
            return "NOTFOUND"                   # a missing intermediate directory: nvcc's ENOENT
    return "ESCAPE" if out else "NOTFOUND"


def _include_escapes(file_dir: str, name: str, bracket: str, include_next: bool, fileset, dirset,
                     include_dirs) -> bool:
    """An include operand reads outside the posted tree. nvcc searches a quoted name beside the
    including file first, then each recorded ``-I`` dir in order (an angle name only the ``-I``
    dirs), takes the first base that holds the file, and past them goes on into the toolkit and
    system dirs. So the name is in-tree when a base finds it before any base climbs out of the
    tree. When no base finds it, or for ``#include_next`` (which skips the includer's own dir and
    every dir up to the one the includer came from, so an earlier hit does not stop it), it stays
    in-tree only if it never climbs above whatever dir resolves it. The file set alone misses a
    name that falls through to a shallower ``-I`` dir or a toolkit dir and climbs out there."""
    if _is_absolute(name):
        return True
    nm = name.replace("\\", "/")
    if not include_next:
        for base in ([file_dir] if bracket == '"' else []) + list(include_dirs):
            verdict = _resolve(base, nm, fileset, dirset)
            if verdict == "FOUND":
                return False                    # nvcc stops at the first base that holds the file
            if verdict == "ESCAPE":
                return True
    t = posixpath.normpath(nm)
    return t == ".." or t.startswith("../")


_DEPENDENCY = ('the words "GCC dependency", in code, in a string or in a comment over lines, can spell #pragma GCC '
               "dependency, which makes the compiler look at a file by path and say whether it exists")
# what the refusal says to do about it, in place of the include hint
DEPENDENCY_HINT = ('remove or reword that text: a string may say "a dependency of GCC", and no kernel '
                   "needs #pragma GCC dependency")


def _heads_in(s: str) -> List[Tuple[int, str, str, int]]:
    """Every file-inclusion head in one reading's code ``s``, as ``(offset, keyword, what, where its operand may
    start)``: each ``#include``, ``#include_next``, ``#import`` and ``#embed`` at a line start, and each
    ``__has_include(``, ``__has_include_next(`` and ``__has_embed(``. The operand is read in the joined text as gcc reads
    a header name (:meth:`_Heads.operand`), past blanks and whole block comments, so ``#include /* a comment
    over lines */ <cuda_fp16.h>`` reads the same in both readings."""
    return ([(m.start("hash"), m.group("kw"), "#" + m.group("kw"), m.start("rest")) for m in _DIRECTIVE.finditer(s)]
            + [(m.start(), m.group("kw"), f"__has_{m.group('kw')}()", m.end()) for m in _HAS.finditer(s)])


def _altered(first: str, s: str, start: int, name: str) -> bool:
    """Whether the reading ``s`` changed the operand ``name`` that starts at ``start``, which every reader refuses,
    other than by blanking whole a quoted name the first reading ``first`` kept. The second reading leaves a comment
    over lines as code, so in ``#include /* over\\n lines */ "types.h"`` it does not see the directive before the
    name and blanks the name as a string literal, which ends where the first reading's name ends, since both readings
    cut the text into the same pieces. The name a reader judges is the joined text's, gcc's own, either way, so this
    decides only whether to refuse it besides."""
    if s.startswith(name, start):
        return False
    return not (first.startswith(name, start) and s.count(" ", start, start + len(name)) == len(name))


def _offenders(rel: str, text: str, fileset, dirset, include_dirs) -> List[Tuple[int, str]]:
    """``(offset, why)`` for each refusable directive in one file's scanned text, in either reading
    (:func:`_readings`)."""
    r = _read(text)
    readings, joined = r.readings, r.joined
    file_dir = posixpath.dirname(rel)
    out: List[Tuple[int, str]] = []

    def judge(at: int, kw: str, what: str, operand: Optional[str], altered: bool = False) -> None:
        """Record why ``what`` at ``at`` refuses, if it does, by its literal ``operand`` as the text spells it (None
        for a computed one). ``altered``: the scan blanked or mapped something inside the operand."""
        if kw == "embed":
            out.append((at, f"{what} reads an arbitrary file"))
        elif operand is None:
            out.append((at, f"a computed {what} with no literal \"...\"/<...> name"))
        elif altered or (operand[0] == "<" and any(c in operand for c in ('"', "'", "/*", "//"))):
            # nvcc reads a quote, comment or %: inside <...> as part of the header name, not a
            # literal or comment to blank (blanking hid "/../../x" in <"/../../x">)
            out.append((at, f"the header name {operand!r} holds quote or comment characters"))
        elif _ends_apart(operand):
            # the scan reads the last backslash of an odd run before the closing quote as escaping it and gcc does
            # not, so they end the name, and read the rest of the line, at different places
            out.append((at, f"the {what} name {operand!r} ends in a backslash, where this scan and the compiler "
                            "end the name at different places"))
        elif _include_escapes(file_dir, operand[1:-1], operand[0], kw == "include_next", fileset,
                              dirset, include_dirs):
            out.append((at, f"the {what} path {operand[1:-1]!r} {_ESCAPES}"))

    for k, s in enumerate(readings):
        for at, kw, what, pos in _heads_in(s):
            start, name, read = r.heads.operand(pos)
            if not read:
                out.append((at, _UNREAD))
            else:                               # the literal as the text spells it, and whether the scan changed it
                judge(at, kw, what, name, name is not None and _altered(readings[0], s, start, name))
        # the offsets below are of the scanned text unless a universal character name shortened it,
        # and then the first one found names the directive's line closely enough for the refusal
        code = _UCN.sub(lambda u: chr(int(u.group(1) or u.group(2), 16)), s) if "\\" in s else s
        out += [(min(at, len(s) - 1), _DEPENDENCY) for at in _dependency_words(code)]
        if k:
            # a _Pragma that the scan read as part of a comment or literal over lines is code here, with its string
            out += [(m.start(), _DEPENDENCY) for m in _PRAGMA_OPERATOR.finditer(s)
                    if _names_dependency(_destringized(m))]
    for m in _COMMENT_OR_LITERAL.finditer(joined):
        if m.group(0)[:2] in ("//", "/*") or m.group("num") is not None:
            continue
        if _names_dependency(m.group(0)):
            out.append((m.start(), _DEPENDENCY))
    # every directive gcc can read, judged as the first reading's are, whatever the scan made of the text around it
    for at, kw, what, operand in r.includes:
        judge(at, kw, what, operand)
    out += [(at, _UNREAD) for at in r.unread]
    return list(dict.fromkeys(out))             # a directive several readings find once


def _offenders_memo(rel: str, text: str, fileset: frozenset, dirset,
                    include_dirs) -> List[Tuple[int, str]]:
    """:func:`_offenders`, kept per (path, text sha256, file set, dirs)."""
    key = (rel, hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest(),
           fileset, tuple(include_dirs))
    with _memo_lock:
        hit = _memo.get(key)
        if hit is not None:
            _memo.move_to_end(key)
            return list(hit)
    out = _offenders(rel, text, fileset, dirset, include_dirs)
    with _memo_lock:
        _memo[key] = tuple(out)
        while len(_memo) > _MEMO_MAX:
            _memo.popitem(last=False)
    return out


def _line_text(text: str, line: int) -> str:
    lines = text.split("\n")
    raw = lines[line - 1] if 1 <= line <= len(lines) else ""
    return raw.strip()[:200]


def _normalize(text: str) -> str:
    """Posted text as nvcc's preprocessor sees it before the scan: a leading UTF-8 BOM dropped
    and every CRLF/bare-CR folded to ``\\n``. Without this a bare CR (which ends a ``//`` comment
    and starts a line for nvcc, but not for a ``\\n``-based scan) or a leading BOM (nvcc strips it,
    the ``#`` scan does not) can keep a real directive out of the scan while nvcc honours it."""
    if text.startswith("\ufeff"):
        text = text[1:]
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text


def _norm_dir(d: str) -> str:
    """A tree-relative include dir as a resolution base: ``""`` for the root (``.`` or empty)."""
    t = posixpath.normpath(d.replace("\\", "/"))
    return "" if t == "." else t


def refusal(files: Dict[str, str], include_dirs=()) -> Optional[dict]:
    """A structured 400 refusal for the first escaping directive across ``files`` (``{relpath:
    text}``; one entry for the single-file form), or None when every include is in-tree.

    ``include_dirs`` are the build's recorded ``-I`` dirs (tree-relative). A quoted include is
    resolved against the including file's own directory and then each of these, exactly as nvcc
    searches, because a name that lands in-tree beside the file can still fall through to a
    shallower ``-I`` dir and escape there. When no ``-I`` is recorded the build still searches the
    tree root, so the root is the implicit search dir.

    A file path or include dir past names.path_size_error's caps is refused first (code
    ``bad_request``), before the scan builds every directory above every path and splits each
    include dir once per directive.
    """
    include_dirs = list(include_dirs)           # read twice below
    for kind, paths in (("a posted file path", files), ("an include directory", include_dirs)):
        for rel in paths:
            too_big = path_size_error(rel.replace("\\", "/")) if isinstance(rel, str) else None
            if too_big is not None:
                return {"ok": False, "stage": "request", "code": "bad_request",
                        "error": f"{kind} {too_big}; nothing was compiled"}
    fileset = {posixpath.normpath(r.replace("\\", "/"))
               for r in files if isinstance(r, str)}
    dirset = _dirset(fileset)
    frozen = frozenset(fileset)                 # one key object shared by this call's files
    # the build's quoted-include search dirs, tree-relative; an escaping -I is refused elsewhere,
    # and with none recorded the build searches the tree root (so the root is the base)
    eff_dirs = [b for b in (_norm_dir(d) for d in include_dirs)
                if b != ".." and not b.startswith("../")] or [""]
    for rel, text in files.items():
        if not isinstance(rel, str) or not isinstance(text, str):
            continue
        nrel = posixpath.normpath(rel.replace("\\", "/"))
        text = _normalize(text)
        nul = text.find("\x00")
        if nul >= 0:                            # nvcc ignores NUL and compiles on; the scan cannot
            line = text.count("\n", 0, nul) + 1
            return _refuse(rel, "a NUL byte in posted source (nvcc ignores it and compiles on, "
                           "so the include scan cannot be trusted past it)", line,
                           _line_text(text, line))
        offenders = _offenders_memo(nrel, text, frozen, dirset, eff_dirs)
        if not offenders:
            continue
        offset, why = min(offenders)
        line_at = _join_splices(text)[1]
        line = line_at[min(offset, len(line_at) - 1)] if line_at else 1
        if why == _DEPENDENCY:
            return dict(_refuse(rel, why, line, _line_text(text, line), hint=DEPENDENCY_HINT),
                        error=f"{rel}: {why}; nothing was compiled")
        return _refuse(rel, why, line, _line_text(text, line),
                       hint=ESCAPE_HINT if why.endswith(_ESCAPES) else None)
    return None


def directives(text: str) -> List[Tuple[int, str, str]]:
    """Every file-inclusion directive in ``text`` as ``(line, keyword, line text)``, in line
    order: ``#include``, ``#include_next``, ``#import``, ``#embed``, ``__has_include()`` and
    ``__has_embed()``, found by the scan :func:`refusal` judges escapes with. A NUL byte counts as
    one (keyword ``NUL``) because the scan cannot be trusted past it. Empty when the text includes
    nothing (KernelScope's NVRTC path takes only such a source)."""
    return scan(text)[0]


def _spots(text: str) -> Tuple[str, Optional[str], List[Tuple[int, str, Optional[str]]]]:
    """One scan of ``text``: ``(normalized text, its code or None past a NUL byte, [(line, keyword, operand)])``
    for every file-inclusion directive in line order, its operand ``"name"`` or ``<name>`` with its quotes or
    brackets, or None for a computed one. A NUL byte is one directive, keyword ``NUL``. The directives are the first
    reading's, and those only the second reading or the line-start pass finds that could read outside the tree
    (:func:`_readings`, :func:`_line_starts`, :func:`_reaches_out`); a head whose operand is not read, or that the
    pass does not read, is listed as a computed one, which every reader refuses. The code is the first reading's."""
    text = _normalize(text)
    nul = text.find("\x00")
    if nul >= 0:
        return text, None, [(text.count("\n", 0, nul) + 1, "NUL", None)]
    r = _read(text)
    readings, line_at = r.readings, r.line_at

    def line_of(at: int) -> int:
        return line_at[min(at, len(line_at) - 1)] if line_at else 1

    def operand(s: str, pos: int) -> Optional[str]:
        """The literal operand after ``pos`` (:meth:`_Heads.operand`), or None when there is none, the pass does not
        read it, or the scan changed it in this reading (:func:`_altered`)."""
        start, name, read = r.heads.operand(pos)
        return name if read and name is not None and not _altered(readings[0], s, start, name) else None

    def rows(s: str) -> List[Tuple[int, str, Optional[str]]]:
        return [(line_of(at), what, operand(s, pos)) for at, _kw, what, pos in _heads_in(s)]

    found = rows(readings[0])
    later = [rows(s) for s in readings[1:]]
    later.append([(line_of(at), what, op) for at, _kw, what, op in r.includes]
                 + [(line_of(at), "#include", None) for at in r.unread])
    for more in later:
        seen = set(found)
        found += [row for row in dict.fromkeys(more) if row not in seen and _reaches_out(row[1], row[2])]
    return text, readings[0], sorted(found, key=lambda f: f[:2])


def operands(text: str) -> List[Tuple[int, str, Optional[str]]]:
    """:func:`directives` with each one's literal operand in place of its line text, ``(line, keyword,
    operand)``: ``"name"`` or ``<name>`` with its quotes or brackets, or None for a computed one and for a NUL
    byte. A guest build takes a toolkit header alone by this (serve/guest_build.py)."""
    return _spots(text)[2]


_LINE_MARKER = re.compile(r"^" + _WS + r"#" + _WS + r"(?:line\b|[0-9])", re.M)
# in the second reading (_readings), a marker counts only when it may name a file: ``#line`` followed by anything but
# a plain number, or ``# <number> "file"`` with blanks or block comments on its line before the name, each of which
# gcc reads as a blank; a ``# 4 warps`` line in a comment is prose
_NAMED_MARKER = re.compile(r"^" + _WS + r"#" + _WS
                           + r"(?:line\b(?!" + _WS + r"[0-9]+" + _WS + r"$)"
                           + r'|[0-9]+(?:[ \t\f\v]|/\*(?:[^*\n]|\*(?!/))*\*/)*")', re.M)


def line_markers(text: str) -> List[int]:
    """The source line of every ``#line`` and ``# <number>`` marker in ``text`` (a NUL-free text), each of which sets
    the line and file the compiler reports: the first reading's, and those only the second reading or the line-start
    pass finds that may name a file (_readings, _NAMED_MARKER, _line_starts), with every head the pass does not read.
    A guest build refuses them (serve/guest_build.py)."""
    r = _read(_normalize(text))
    line_at = r.line_at
    return sorted({line_at[min(m.start(), len(line_at) - 1)]
                   for k, s in enumerate(r.readings) for m in (_LINE_MARKER if k == 0 else _NAMED_MARKER).finditer(s)}
                  | {line_at[min(at, len(line_at) - 1)] for at in r.markers + r.unread if line_at})


def code(text: str) -> str:
    """``text`` as the scan sees it: line splices joined, comments and literals blanked to spaces
    (an include's own ``"..."`` name kept) and ``%:`` digraphs mapped, so a word inside a comment
    or a string never reads as code."""
    return _scanned(_normalize(text))[0]


def scan(text: str) -> Tuple[List[Tuple[int, str, str]], Optional[str]]:
    """:func:`directives` and :func:`code` from one scan of ``text`` (no code past a NUL byte)."""
    text, s, found = _spots(text)
    return [(line, kw, _line_text(text, line)) for line, kw, _operand in found], s


def _refuse(rel: str, why: str, line: int, text: str, hint: Optional[str] = None) -> dict:
    out = {"ok": False, "stage": "request", "code": CODE,
           "error": f"{rel}: {why} — posted source may include only paths inside its own "
                    "tree and the toolkit's <...> headers; nothing was compiled",
           "detail": {"file": rel, "line": line, "text": text}}
    if hint:
        out["hint"] = hint
    return out
