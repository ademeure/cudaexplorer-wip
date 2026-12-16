"""Find inline-SASS marker loops in source or preprocessed text, read the way gcc and cicc read it."""
from __future__ import annotations

import bisect
import re
from typing import List, Optional, Tuple

# The statement that opens every marker loop: rewrite emits it, and pipeline's glue vocabulary reads it.
ID_MARKER = 'asm volatile("st.shared.u32 [%0], %1;" :: "r"({off}), "r"(0u) : "memory");'


def _marker_statement_re() -> "re.Pattern[bytes]":
    """The id marker statement in every spelling a compile can give it: a macro may respell ``asm`` and its
    qualifiers (``#define asm __asm__``) and the preprocessor respaces tokens; literal operands stay."""
    head = "asm volatile"
    assert ID_MARKER.startswith(head + "(")
    tokens = re.findall(r'"(?:\\.|[^"\\])*"|\{off\}|::|\w+|\S', ID_MARKER[len(head):])
    rest = r"\s*".join(
        r"(?P<off>\d+)" if t == "{off}" else r":\s*:" if t == "::"
        else re.escape(t)
        for t in tokens)
    word = r"(?![A-Za-z0-9_$\x80-\xff])"
    return re.compile((
        r"(?<![A-Za-z0-9_$\x80-\xff])(?:__asm__|__asm|asm)" + word
        + r"(?:\s+(?:__volatile__|__volatile|volatile|__inline__|__inline"
        + r"|inline|goto)" + word + r")*\s*" + rest).encode())


_MARKER_STATEMENT_RE = _marker_statement_re()
# The id marker's template string: one literal token no macro or spacing changes, so text without it holds
# no marker.
_MARKER_TEMPLATE = re.match(r'[^"]*("[^"]*")', ID_MARKER).group(1).encode()
assert _MARKER_STATEMENT_RE.search(ID_MARKER.format(off=4).encode())


# Translation phases 1-2 as gcc runs them for nvcc: trigraphs (only in ISO C++14 and older), CR/CRLF line
# ends, then backslash-newline splices (blanks allowed before the newline); ``??/`` splices too.
_TRIGRAPHS = {b"=": b"#", b"/": b"\\", b"'": b"^", b"(": b"[", b")": b"]",
              b"!": b"|", b"<": b"{", b">": b"}", b"-": b"~"}
_PHASES_12 = {
    False: re.compile(rb"(?P<splice>\\[ \t\f\v]*(?:\r\n|\r|\n))|(?P<cr>\r\n?)"),
    True: re.compile(rb"(?P<splice>(?:\\|\?\?/)[ \t\f\v]*(?:\r\n|\r|\n))"
                     rb"|(?P<cr>\r\n?)|\?\?(?P<tri>[=/'()!<>-])"),
}

# Phase 3 tokens that decide what is code: a #pragma line (no pragma compiles its text into a store,
# measured on CUDA 13.4), comments, include header names, identifiers, pp-numbers and literals.
# ``separators``: C++14 lets ' separate digits inside a pp-number; C++11 does not.
def _phase_3(separators: bool):
    sep = rb"|'(?=[A-Za-z0-9_$\x80-\xff])" if separators else b""
    return re.compile(
        rb"(?P<pragma>^[ \t]*(?:#|%:)[ \t]*pragma(?![A-Za-z0-9_$\x80-\xff])"
        rb"[^\n]*)"
        rb"|(?P<comment>//[^\n]*|/\*.*?(?:\*/|\Z))"
        rb"|(?P<header>^[ \t]*(?:#|%:)[ \t]*(?:include|include_next|import)"
        rb"[ \t]*<[^>\n]*>?|__has_include(?:_next)?[ \t]*\([ \t]*<[^>\n]*>?)"
        rb"|(?P<ident>[A-Za-z_$\x80-\xff][A-Za-z0-9_$\x80-\xff]*)"
        rb"|(?P<number>\.?[0-9](?:[eEpP][+-]" + sep +
        rb"|[A-Za-z0-9_$\x80-\xff.])*)"
        rb'|(?P<literal>"(?:\\.|[^"\\\n])*"?'
        rb"|'(?:\\.|[^'\\\n])*'?)", re.S | re.M)


_PHASE_3 = {True: _phase_3(True), False: _phase_3(False)}
_RAW_PREFIXES = frozenset((b"R", b"u8R", b"uR", b"UR", b"LR"))
# a raw string's delimiter, read from the original text (phases 1-2 are undone inside it)
_RAW_DELIMITER = re.compile(rb"([^ ()\\\t\v\f\r\n]{0,16})\(")
# Where gcc and cicc may read a raw string differently: gcc undoes a splice inside it, cicc (reading
# gcc's output) splices it (measured, CUDA 13.4); a trigraph likewise.
_SPLIT_READING = re.compile(rb"(?:\\|\?\?/)[ \t\f\v]*[\r\n]|\?\?[=/'()!<>-]")
#: a backslash-newline splice (phase 2)
_SPLICE = re.compile(rb"\\[ \t\f\v]*[\r\n]")
# a #pragma right after a comment on its line still starts the line (gcc reads the comment as a space)
_PRAGMA_AT = re.compile(
    rb"[ \t]*(?:#|%:)[ \t]*pragma(?![A-Za-z0-9_$\x80-\xff])[^\n]*")


def _ends_on_its_line(logical: bytes, start: int, end: int, lexer) -> bool:
    """Does the rest of a directive line open nothing a later line could close (a comment or raw string)?"""
    pos = start
    while True:
        m = lexer.search(logical, pos)
        if m is None or m.start() >= end:
            return True
        if m.end() > end:
            return False                # a comment that runs on
        if m.lastgroup == "ident" and m.group(0) in _RAW_PREFIXES \
                and logical[m.end():m.end() + 1] == b'"':
            return False                # a raw string may run on
        pos = m.end()


def _phases_12(text: bytes, trigraphs: bool):
    """-> ``(logical text, marks)``: ``marks`` pairs, at every point where
    the two drift apart, a logical offset with its original offset."""
    out = bytearray()
    lmarks, omarks = [0], [0]
    pos = 0
    for m in _PHASES_12[trigraphs].finditer(text):
        s, e = m.span()
        out += text[pos:s]
        lmarks.append(len(out))
        omarks.append(s)
        if m.group("splice") is None:
            out += b"\n" if m.group("cr") is not None else _TRIGRAPHS[m.group("tri")]
        lmarks.append(len(out))
        omarks.append(e)
        pos = e
    out += text[pos:]
    return bytes(out), (lmarks, omarks)


def _code_of(text: bytes, trigraphs: bool, separators: bool = True,
             preprocessed: bool = False) -> bytes:
    """The logical text with comments and raw strings blanked (newlines kept), lexed as the compiler does.

    Blanking holds only while gcc and cicc agree: never with a trigraph, and not from the first raw string
    holding a splice on. In ``preprocessed`` text (gcc -C keeps comments for cicc) a comment, like a
    #pragma line that opens nothing, is blanked only while they agree."""
    logical, (lmarks, omarks) = _phases_12(text, trigraphs)
    code = bytearray(logical)
    lexer = _PHASE_3[separators]
    agree = re.search(rb"\?\?[=/'()!<>-]", text) is None

    def blank(s, e):
        code[s:e] = re.sub(rb"[^\n]", b" ", logical[s:e])

    pos = 0
    while True:
        m = lexer.search(logical, pos)
        if m is None:
            return bytes(code)
        s, e = m.span()
        pos = e
        if m.lastgroup == "pragma":
            kw = logical.index(b"pragma", s) + len(b"pragma")
            if agree and _ends_on_its_line(logical, kw, e, lexer):
                blank(s, e)
            else:               # read on from the keyword, as code
                pos = kw
        elif m.lastgroup == "comment":
            if agree or not preprocessed:
                blank(s, e)
                start = code.rfind(b"\n", 0, e) + 1
                d = _PRAGMA_AT.match(logical, e) if agree and not bytes(
                    code[start:e]).strip(b" \t\f\v") else None
                if d is not None:
                    kw = logical.index(b"pragma", e) + len(b"pragma")
                    if _ends_on_its_line(logical, kw, d.end(), lexer):
                        blank(e, d.end())
                        pos = d.end()
        elif m.lastgroup == "ident" and m.group(0) in _RAW_PREFIXES \
                and logical[e:e + 1] == b'"':
            # a raw string: its delimiter and body are the ORIGINAL bytes
            k = bisect.bisect_right(lmarks, e) - 1
            opening = omarks[k] + (e - lmarks[k])
            d = _RAW_DELIMITER.match(text, opening + 1)
            if d is None:
                continue        # no raw string (the compile refuses it)
            close = text.find(b")" + d.group(1) + b'"', d.end())
            if close < 0:
                continue        # unterminated (the compile refuses it)
            closing = close + len(d.group(1)) + 1       # its closing quote
            k = bisect.bisect_right(omarks, closing) - 1
            pos = lmarks[k] + (closing - omarks[k]) + 1
            if _SPLIT_READING.search(text, opening, closing):
                agree = False
            if agree:
                blank(e, pos)


def _code_readings(text: bytes, preprocessed: bool):
    """``_code_of`` of every reading of the compile's unknown mode (trigraphs, digit separators), lazily;
    none when no reading can hold a marker loop."""
    tri = (False, True) if b"??" in text else (False,)
    sep = (True, False) if b"'" in text else (True,)
    # cheap first: with no splice, CR or ??, the logical text is the text itself
    if b"\r" not in text and b"??" not in text \
            and _SPLICE.search(text) is None:
        if _MARKER_TEMPLATE not in text:
            return
    elif not any(_MARKER_TEMPLATE in _phases_12(text, t)[0] for t in tri):
        return
    for t in tri:
        for s in sep:
            yield _code_of(text, t, s, preprocessed)


def _marker_loop_in(text: bytes, preprocessed: bool):
    """-> ``(code text, match)`` of the first marker loop in code over every reading, or None."""
    for code in _code_readings(text, preprocessed):
        m = _MARKER_STATEMENT_RE.search(code)
        if m is not None:
            return code, m
    return None


def has_marker_loop(text) -> bool:
    """Does this source text hold an inline-SASS marker loop in code (not a comment or raw string)?

    That text is the marker twin a failed inline build leaves on disk; run unpatched, its misaligned stores
    fault the GPU. Any reading of the unknown compile mode counts, in any spelling a macro gives ``asm``."""
    if isinstance(text, str):
        text = text.encode("utf-8", "surrogateescape")
    return _marker_loop_in(text or b"", preprocessed=False) is not None


#: a line marker of preprocessed text: ``# 12 "dir/h.cuh" 1``
_LINE_MARKER = re.compile(rb'^#(?:line)?[ \t]+[0-9]+[ \t]+"((?:\\.|[^"\\\n])*)"',
                          re.M)
# A directive cicc would act on again in a .ii: it re-preprocesses ``<name>.cpp1.ii``, so a kept #define
# (-dD, -dU, -dN, -fdirectives-only) expands again and an #include (-dI) rereads a file (CUDA 13.4).
_REREAD_DIRECTIVE = re.compile(
    rb"^[ \t]*(?:#|%:|\?\?=)[ \t]*(define|undef|include|include_next|import"
    rb"|if|ifdef|ifndef|elif|elifdef|elifndef|else|endif)"
    rb"(?![A-Za-z0-9_$\x80-\xff])", re.M)


def reread_directive(preprocessed) -> Optional[str]:
    """The first directive in preprocessed text that cicc would act on again, as ``"#define"``, or None.
    Read in code only: ``-C`` keeps comments whose lines start ``#if``."""
    if isinstance(preprocessed, str):
        preprocessed = preprocessed.encode("utf-8", "surrogateescape")
    text = preprocessed or b""
    if _REREAD_DIRECTIVE.search(text) is None:
        return None
    for t in ((False, True) if b"??" in text else (False,)):
        m = _REREAD_DIRECTIVE.search(_code_of(text, t, True, False))
        if m is not None:
            return "#" + m.group(1).decode()
    return None


def marker_loop_origin(preprocessed) -> Optional[str]:
    """The file a marker loop in preprocessed text (nvcc's ``<name>.cpp1.ii``) came from: the last line
    marker before it, "" for none; None when no loop is in code. A comment counts as code once the
    compilers may read the text apart."""
    if isinstance(preprocessed, str):
        preprocessed = preprocessed.encode("utf-8", "surrogateescape")
    found = _marker_loop_in(preprocessed or b"", preprocessed=True)
    if found is None:
        return None
    code, m = found
    where = b""
    for lm in _LINE_MARKER.finditer(code, 0, m.start()):
        where = lm.group(1)
    return _marker_file(where)


def _marker_file(where: bytes) -> str:
    """A line marker's file name, its escapes undone."""
    return re.sub(rb"\\(.)", rb"\1", where).decode("utf-8", "surrogateescape")


def marker_loops(preprocessed) -> List[List[Tuple[str, int]]]:
    """Every marker loop in code in preprocessed text, per reading that holds any: ``(file, id marker
    offset)`` in text order. A block trace's SASS twin holds its own loops on purpose, so the first loop's
    file cannot tell those from one another build left in a header (trace_scan._own_markers_refusal)."""
    if isinstance(preprocessed, str):
        preprocessed = preprocessed.encode("utf-8", "surrogateescape")
    out: List[List[Tuple[str, int]]] = []
    for code in _code_readings(preprocessed or b"", preprocessed=True):
        marks = [(lm.end(), lm.group(1)) for lm in _LINE_MARKER.finditer(code)]
        ends = [e for e, _ in marks]
        found = []
        for m in _MARKER_STATEMENT_RE.finditer(code):
            i = bisect.bisect_right(ends, m.start()) - 1
            found.append((_marker_file(marks[i][1]) if i >= 0 else "", int(m.group("off"))))
        if found:
            out.append(found)
    return out
