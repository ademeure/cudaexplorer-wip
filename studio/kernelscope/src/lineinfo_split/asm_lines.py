"""Each instruction of an inline PTX block, and each of its operands, on the source line it was
written on (docs/INLINE_PTX_LINEINFO.md).

NVVM gives a whole ``asm`` block the statement's line. On sm_100 and later it also writes a ``.loc``
before each template line, numbered as the statement's line plus k, which is wrong unless the template
is written one instruction per line starting on the ``asm`` line. Between the front end and
ptxas, :func:`rewrite_ptx` puts a ``.loc`` before every instruction of every block it can match to
its template in the source, naming the line that instruction's text is on, and moves an operand's
glue there too: the instructions under the statement's line that compute only an input's register,
and the moves, conversions and stores that read an output's. ``.loc`` emits no code, so ptxas's machine
code is unchanged and only the line table moves. A block it cannot match keeps the statement's line
for every instruction (NVVM's inner guesses dropped); a file it may not read is left as NVVM wrote it.

Two halves: :func:`asm_sites` reads a source text, and :func:`rewrite_ptx` edits a PTX text.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

__all__ = ["Operand", "Site", "asm_sites", "has_asm_token", "Piece", "asm_layout", "rewrite_ptx", "Rewrite"]


@dataclass
class Operand:
    """One ``"constraint"(expr)`` of an asm statement: its number in the template (outputs first),
    its symbolic ``[name]`` if any, its constraint and the source line it starts on."""
    index: int
    name: Optional[str]
    constraint: str
    line: int

    @property
    def is_output(self) -> bool:
        return self.constraint.startswith(("=", "+"))


@dataclass
class Site:
    """One asm statement: the line of its ``asm`` keyword, each non-blank template line with the
    source line its first character is on, and its operands. ``template`` is None when the template
    is not a run of plain string literals (a macro, a raw or prefixed string), or when ``why`` says
    the line holds more than one statement. ``operands`` is None when an operand is not spelled
    ``[name] "constraint"(expr)`` (a macro constraint), so no operand number can be trusted.
    ``splits`` names the template lines whose PTX statements start on more than one source line
    (``asm("mov.u32 %0, %1;"`` then ``"add.u32 %0, %0, 1;"`` on the next line, with no ``\\n``):
    template line index -> [(the number of statements before a run that starts on a new line, that
    line)], the line's first run being the template line's own."""
    line: int
    template: Optional[List[Tuple[str, int]]]
    operands: Optional[List[Operand]] = field(default_factory=list)
    why: str = ""
    splits: Dict[int, List[Tuple[int, int]]] = field(default_factory=dict)


_ASM_KW = re.compile(rb"(?<![\w$])(?:asm|__asm__|__asm)(?![\w$])")
#: a line splice: a backslash, any white space but a newline, then the newline
_LINE_SPLICE = re.compile(rb"\\[ \t\f\v]*\r?\n")
#: the next place the scan must look at: a comment, a literal, a directive, or (group 1) a keyword
_SCAN = re.compile(rb"//|/\*|\"|'|#|(?<![\w$])(asm|__asm__|__asm)(?![\w$])")
_QUALIFIER = re.compile(rb"\s*(?:volatile|__volatile__|goto|inline)(?![\w$])")
#: white space, comments and line splices (a macro's asm spans its lines with them)
_WS = re.compile(rb"(?:\s|\\[ \t\f\v]*\r?\n|/\*.*?\*/|//[^\n]*)*", re.S)
_SIMPLE_ESC = {ord("n"): "\n", ord("t"): "\t", ord("r"): "\r", ord("v"): "\v", ord("f"): "\f",
               ord("a"): "\a", ord("b"): "\b", ord("\\"): "\\", ord('"'): '"', ord("'"): "'",
               ord("?"): "?"}


def has_asm_token(src: bytes) -> bool:
    """Could ``src`` hold an asm statement at all: an asm keyword outside comments and literals? A
    macro body's counts, since its expansion is an asm statement whose sm_100+ inner .loc guesses the
    edit drops. Only a file that names the keyword somewhere pays the scan."""
    if _ASM_KW.search(src) is None:
        return False
    i = 0
    while True:
        m = _SCAN.search(src, i)
        if m is None:
            return False
        if m.group(1) is not None:
            return True
        i = m.start()
        if _is_directive(src, i):
            # only a #define's body is code that can expand to an asm statement (`#define X asm(...)`), not
            # its comments or literals (`#define NOTE "asm"`), and no directive's apostrophe opens a literal
            # (`#error it's old`); a comment inside it is a space (`#/**/define`)
            end = _skip_code(src, i)
            text = _code_only(src[i:end])
            d = _DIRECTIVE_NAME.match(text)
            if d is not None and d.group(1) == b"define" and _ASM_KW.search(text, d.end()):
                return True
            i = max(end, i + 1)
            continue
        if src[i:i + 1] == b"#":
            i += 1
            continue
        skip = _skip_code(src, i)
        i = i + 1 if skip is None else max(skip, i + 1)


#: a #define or an #undef, the macro it names, and the "(" right after the name that makes it function-like
_DIRECTIVE_NAME = re.compile(rb"#[ \t]*(define|undef)[ \t]+([A-Za-z_$][\w$]*)(\()?")


def _code_only(src: bytes) -> bytes:
    """``src`` with each comment and each literal turned to spaces, newlines kept, so what a pattern
    finds in it is code. A directive's own words stay; only its comments and literals go. A quote
    that is not a raw string's ends with its line, as no literal can span one, so an unclosed one
    (`#error it's old`, a stray quote in an `#if 0` arm) hides nothing after it."""
    out = bytearray(src)
    i = 0
    while True:
        m = _SCAN.search(src, i)
        if m is None:
            return bytes(out)
        i = m.start()
        if m.group(1) is not None or src[i:i + 1] == b"#":
            i = m.end()
            continue
        end = _skip_code(src, i)
        if end is None:
            i += 1
            continue
        if src[i:i + 1] in (b'"', b"'") and src[i - 1:i] != b"R":
            end = min(end, _line_end(src, i))
        out[i:end] = re.sub(rb"[^\n]", b" ", src[i:end])
        i = max(end, i + 1)


def _line_end(src: bytes, i: int) -> int:
    """The newline that ends the line ``src[i]`` is on, past any line splice, or the end of ``src``."""
    j = i
    while True:
        k = src.find(b"\n", j)
        if k < 0:
            return len(src)
        b = src.rfind(b"\\", j, k)
        if b < 0 or not _LINE_SPLICE.match(src, b):
            return k
        j = k + 1


def _skip_ws(src: bytes, i: int) -> int:
    return _WS.match(src, i).end()


def _string_end(src: bytes, i: int) -> int:
    """Just past the plain string literal that opens at ``src[i] == '"'``."""
    j = i + 1
    while j < len(src) and src[j:j + 1] != b'"':
        j += 2 if src[j:j + 1] == b"\\" else 1
    return j + 1


def _decode(src: bytes, a: int, b: int):
    """The characters of the literal body ``src[a:b]``, each with its source offset."""
    out = []
    i = a
    while i < b:
        c = src[i]
        if c != 0x5C:
            out.append((chr(c), i))
            i += 1
            continue
        e = src[i + 1] if i + 1 < b else 0
        if e in _SIMPLE_ESC:
            out.append((_SIMPLE_ESC[e], i))
            i += 2
        elif 0x30 <= e <= 0x37:
            j = i + 1
            while j < min(b, i + 4) and 0x30 <= src[j] <= 0x37:
                j += 1
            out.append((chr(int(src[i + 1:j], 8)), i))
            i = j
        elif e == ord("x"):
            j = i + 2
            while j < b and chr(src[j]) in "0123456789abcdefABCDEF":
                j += 1
            out.append((chr(int(src[i + 2:j] or b"0", 16) & 0xFF), i))
            i = j
        else:
            out.append((chr(e), i))
            i += 2
    return out


def _line_starts(src: bytes) -> List[int]:
    starts = [0]
    for m in re.finditer(rb"\n", src):
        starts.append(m.end())
    return starts


def _line_of(starts: List[int], off: int) -> int:
    lo, hi = 0, len(starts) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if starts[mid] <= off:
            lo = mid
        else:
            hi = mid - 1
    return lo + 1


def _ident_char(b: bytes) -> bool:
    return bool(b) and (b.isalnum() or b in (b"_", b"$"))


def _skip_code(src: bytes, i: int) -> Optional[int]:
    """Past a comment, a literal or a preprocessor line at ``i``, or None when ``i`` starts none."""
    if src.startswith(b"//", i):
        j = i
        while True:                       # a line splice carries the comment onto the next line
            k = src.find(b"\n", j)
            if k < 0:
                return len(src)
            if not src[j:k].rstrip(b" \t\r\f\v").endswith(b"\\"):
                return k
            j = k + 1
    if src.startswith(b"/*", i):
        j = src.find(b"*/", i + 2)
        return len(src) if j < 0 else j + 2
    c = src[i:i + 1]
    if c == b'"' and src[i - 1:i] == b"R" and (i < 2 or not _ident_char(src[i - 2:i - 1])
                                               or src[i - 2:i - 1] in (b"u", b"U", b"L", b"8")):
        # a raw string: R"delim( ... )delim"
        p = src.find(b"(", i)
        q = src.find(b")" + src[i + 1:p] + b'"', p) if p > 0 else -1
        return len(src) if q < 0 else q + (p - i) + 1
    if c == b'"':
        return _string_end(src, i)
    if c == b"'" and i > 0 and _ident_char(src[i - 1:i]) \
            and not _CHAR_PREFIX.search(src, max(0, i - 3), i):
        return i + 1                      # a digit separator (1'000)
    if c == b"'":                         # a character literal, u8'x', u'x', U'x' and L'x' too
        j = i + 1
        while j < len(src) and src[j:j + 1] != b"'":
            j += 2 if src[j:j + 1] == b"\\" else 1
        return j + 1
    if _is_directive(src, i):
        # a directive, continuations included: a macro's asm is not a site of this file
        j = i
        while True:
            k = src.find(b"\n", j)
            if k < 0:
                return len(src)
            if src[k - 1:k] == b"\\" or src[k - 2:k] == b"\\\r":
                j = k + 1
                continue
            return k
    return None


#: the encoding prefix of a character literal, ending just before its quote
_CHAR_PREFIX = re.compile(rb"(?<![\w$])(?:u8|u|U|L)\Z")


def _is_directive(src: bytes, i: int) -> bool:
    """Does a preprocessor directive start at ``src[i]``, a ``#`` with only blanks before it?"""
    return src[i:i + 1] == b"#" and not src[src.rfind(b"\n", 0, i) + 1:i].strip()


#: what a label of a template may hold, %= included (`DONE%=:`)
_LABEL_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_$%=.")


def _starts(cur, line_of: Callable[[int], int]) -> List[Tuple[int, int, int, bool]]:
    """Where a piece of one template line may begin: each brace and label at the head of a statement,
    and each statement's own first character, as (its index in ``cur``, the line's characters with
    their source offsets; the number of statements before it; its line, ``line_of(offset)``; whether
    it is a statement's own start). A statement ends at a ``;`` before any ``//`` comment and is on
    the line of its own start, so a brace or a label in the piece before (`"{"` then `"mov.u32 ..."`)
    claims nothing of it."""
    out: List[Tuple[int, int, int, bool]] = []
    n, head, idx = 0, True, 0
    while idx < len(cur):
        ch = cur[idx][0]
        if ch == "/" and idx + 1 < len(cur) and cur[idx + 1][0] == "/":
            break
        if ch in _ASCII_WS:
            idx += 1
            continue
        if head:
            j = idx
            while j < len(cur) and cur[j][0] in _LABEL_CHARS:
                j += 1
            k = j
            while k < len(cur) and cur[k][0] in _ASCII_WS:
                k += 1
            # a label's colon, not the first of an opcode's "::" (`ld.global.L1::evict_last`, `.shared::cta`)
            if ch in "{}" or (j > idx and k < len(cur) and cur[k][0] == ":"
                              and (k + 1 == len(cur) or cur[k + 1][0] != ":")):
                out.append((idx, n, line_of(cur[idx][1]), False))
                idx = idx + 1 if ch in "{}" else k + 1
                continue
            out.append((idx, n, line_of(cur[idx][1]), True))
            head = False
        if ch == ";":
            n, head = n + 1, True
        idx += 1
    return out


def _runs(starts: List[Tuple[int, int, int, bool]]) -> List[Tuple[int, int]]:
    """The statements of one template line that start on another source line than the statement
    before, as (the number of statements before it, its line), from :func:`_starts`; the first
    statement's line is the template line's own."""
    own = [(n, line) for _, n, line, is_own in starts if is_own]
    return [(n, line) for (n, line), (_, before) in zip(own[1:], own) if line != before]


def _template(src: bytes, i: int, starts: List[int]):
    """The template's non-blank lines from the literal run at ``i``, each line's runs of statements
    on later source lines (:attr:`Site.splits`) and the offset past it, or ``(None, {}, i)`` when
    ``src[i]`` opens no plain string literal."""
    chars = []
    j = _skip_ws(src, i)
    if src[j:j + 1] != b'"' or (j > 0 and (chr(src[j - 1]).isalnum() or src[j - 1:j] == b"_")):
        return None, {}, i
    while src[j:j + 1] == b'"':
        k = _string_end(src, j)
        chars += _decode(src, j + 1, k - 1)
        j = _skip_ws(src, k)
    if src[j:j + 1] not in (b":", b")"):
        return None, {}, j        # a macro, a raw or prefixed string: not a plain run
    lines, splits, cur = [], {}, []
    for ch, off in chars + [("\n", -1)]:
        if ch != "\n":
            cur.append((ch, off))
            continue
        text = "".join(c for c, _ in cur)
        first = next((o for c, o in cur if not c.isspace()), None)
        if first is not None and not text.strip().startswith("//"):
            points = _starts(cur, lambda off: _line_of(starts, off))
            # the line's first statement names it, not a brace or a label before it on an earlier line
            own = next((line for _, _, line, is_own in points if is_own), _line_of(starts, first))
            if runs := _runs(points):
                splits[len(lines)] = runs
            lines.append((text, own))
        cur = []
    return lines, splits, j


def _operands(src: bytes, i: int, starts: List[int]) -> Tuple[Optional[List[Operand]], int]:
    """The output and input operands after the template, and the offset of the closing ``)``. The
    operands are None when one is not spelled ``[name] "constraint"(expr)``."""
    ops: List[Operand] = []
    known = True
    section, depth, j = -1, 1, i
    pending: Optional[int] = None
    name: Optional[str] = None
    cons: List[str] = []
    while j < len(src) and depth > 0:
        if _is_directive(src, j):
            known = False                 # #if arms: both would be counted, and numbering shift
        skip = _skip_code(src, j)
        c = src[j:j + 1]
        if depth == 1 and section in (0, 1) and skip is None and not c.isspace() \
                and c not in (b'"', b"[", b"(", b")", b",", b":"):
            known = False                 # a macro constraint (REG(a)): numbering would shift
        if c == b'"' and depth == 1 and section in (0, 1):
            k = _string_end(src, j)
            if pending is None:
                pending = j
            cons.append(src[j + 1:k - 1].decode("utf-8", "replace"))
            j = k
            continue
        if skip is not None:
            j = skip
            continue
        if c == b"[" and depth == 1 and section in (0, 1):
            k = src.find(b"]", j)
            if pending is None:
                pending = j
            name = src[j + 1:k].decode("utf-8", "replace").strip()
            j = k + 1
            continue
        if c == b"(":
            if depth == 1 and section in (0, 1) and pending is not None:
                ops.append(Operand(len(ops), name, "".join(cons), _line_of(starts, pending)))
                pending, name, cons = None, None, []
            depth += 1
        elif c == b")":
            depth -= 1
        elif c == b":" and depth == 1:
            section += 1
        j += 1
    return (ops if known else None), j - 1


def _statement(src: bytes, kw_end: int, kw_line: int, starts: List[int]) -> Tuple[Optional[Site], int]:
    """The asm statement whose keyword ends at ``kw_end`` and the offset of its closing ``)``, or
    ``(None, kw_end)`` when no ``(`` follows the word."""
    j = kw_end
    while True:
        q = _QUALIFIER.match(src, j)
        if not q:
            break
        j = q.end()
    j = _skip_ws(src, j)
    if src[j:j + 1] != b"(":
        return None, kw_end
    template, splits, k = _template(src, j + 1, starts)
    ops, end = _operands(src, k, starts) if template is not None else ([], k)
    return Site(kw_line, template, ops, splits=splits), end


#: a line that starts a directive, in _code_only's text
_DIRECTIVE_AT = re.compile(rb"^[ \t\f\v]*#", re.M)
_IDENT = re.compile(rb"[A-Za-z_$][\w$]*")
#: a whole identifier, not the tail of one or of a number
_WORD = re.compile(rb"(?<![\w$])[A-Za-z_$][\w$]*")


@dataclass
class _Macro:
    """A macro whose expansion holds an asm statement: whether it is function-like, the part of the file where a
    use of it is this definition's (from just past its ``#define`` to its first ``#undef``), and the site its uses
    get (:func:`_asm_macros`)."""
    function_like: bool
    defined_at: int
    until: int
    site: Site


def _asm_macros(src: bytes, starts: List[int]) -> Dict[bytes, _Macro]:
    """Every macro of ``src`` whose expansion holds an asm statement, its own or another such macro's, by name.
    NVVM names a block a macro expands to by the line the macro is used on, so :func:`asm_sites` keys the site
    there. The site holds the template on the body's own lines when the macro is defined once and its body is one
    asm statement with a plain string template that uses no other such macro; else it holds no template, and says
    why. The operands' expressions are the macro's arguments, written where it is used, so their glue stays on that
    line (operands None)."""
    code = _code_only(src)
    defs: Dict[bytes, List[Tuple[bool, int, int, int]]] = {}    # name -> [(function-like, at, body, end)]
    undefs: Dict[bytes, List[int]] = {}
    for h in _DIRECTIVE_AT.finditer(code):
        at = h.end() - 1
        d = _DIRECTIVE_NAME.match(code, at)
        if d is None:
            continue
        name = d.group(2)
        if d.group(1) == b"undef":
            undefs.setdefault(name, []).append(at)
            continue
        end = _skip_code(code, at)        # a comment before the # is blanks there, as to the preprocessor
        body = d.end()
        if d.group(3):                    # past the parameter list
            close = code.find(b")", body, end)
            body = end if close < 0 else close + 1
        defs.setdefault(name, []).append((bool(d.group(3)), at, body, end))
    words = {name: {w for _, _, a, b in ds for w in _IDENT.findall(code, a, b)} for name, ds in defs.items()}
    direct = {name for name, ds in defs.items() if any(_ASM_KW.search(code, a, b) for _, _, a, b in ds)}
    expands = set(direct)
    grew = True
    while grew:                           # a macro whose body uses one that expands to asm expands to it too
        grew = False
        for name in defs.keys() - expands:
            if words[name] & expands:
                expands.add(name)
                grew = True
    out: Dict[bytes, _Macro] = {}
    for name in expands:
        (function_like, at, body, end), *more = defs[name]
        until = min([u for u in undefs.get(name, []) if u > at], default=len(src))
        site = None
        if more:
            why = "the macro used there is defined more than once"
        elif name not in direct:
            why = "the macro used there expands to another macro's asm"
        elif (words[name] & expands) - {name}:
            why = "the macro used there expands to more than one asm statement"
        elif len(kws := list(_ASM_KW.finditer(code, body, end))) > 1:
            why = "the macro used there holds more than one asm statement"
        else:
            site, close = _statement(src, kws[0].end(), _line_of(starts, kws[0].start()), starts)
            if site is None or site.template is None or close >= end:
                site = None
            why = "the macro used there is not one asm statement with a plain string template"
        if site is None:
            site = Site(_line_of(starts, body), None, None, why=why)
        else:
            site.operands = None
        out[name] = _Macro(function_like, at, until, site)
    return out


def asm_sites(src: bytes) -> Dict[int, Site]:
    """Every asm statement of ``src`` that a scan of its code finds, keyed by the line of its
    keyword (the line NVVM's ``.loc`` names for its block), and every use of a macro of ``src``
    that expands to one, keyed by the line it is used on (:func:`_asm_macros`)."""
    sites: Dict[int, Site] = {}
    if not has_asm_token(src):
        return sites
    starts = _line_starts(src)
    macros = _asm_macros(src, starts)
    used: Dict[int, Set[bytes]] = {}          # line -> the names of those macros used on it
    i = 0
    n = len(src)
    m = _SCAN.search(src)
    while i < n:
        if m is not None and m.start() < i:   # the next comment, literal, directive or keyword, found once
            m = _SCAN.search(src, i)
        # each identifier looked up once, however many macros there are
        u = next((w for w in _WORD.finditer(src, i, m.start() if m else n) if w.group(0) in macros), None) \
            if macros else None
        if u is not None:
            mac = macros[u.group(0)]
            after = _skip_ws(src, u.end())
            # a use before its #define or after its #undef, or a function-like name with no call, expands to nothing
            if mac.defined_at < u.start() < mac.until and (not mac.function_like or src[after:after + 1] == b"("):
                used.setdefault(_line_of(starts, u.start()), set()).add(u.group(0))
            i = u.end()
            continue
        if m is None:
            break
        i = m.start()
        if m.group(1) is None:            # a comment, a literal or a directive opens here
            skip = _skip_code(src, i)
            i = i + 1 if skip is None else max(skip, i + 1)
            continue
        kw_line = _line_of(starts, i)
        site, end = _statement(src, m.end(), kw_line, starts)
        if site is None:
            i = m.end()
            continue
        if kw_line in sites:
            # NVVM names both blocks by that one line, so neither can be told which template is its
            sites[kw_line] = Site(kw_line, None, None, why="two asm statements start on that line")
        else:
            sites[kw_line] = site
        i = max(end, m.end())
    for line, names in used.items():
        # every expansion of one macro on a line has its template, but no block tells two templates apart
        if line in sites:
            sites[line] = Site(line, None, None, why="an asm statement and a macro that expands to one share that line")
        elif len(names) > 1:
            sites[line] = Site(line, None, None, why="two macros that expand to asm are used on that line")
        else:
            sites[line] = macros[next(iter(names))].site
    return sites


# ---- the split's layout of one statement ------------------------------------------------------

@dataclass
class Piece:
    """One line of an asm statement as the split lays it out (:func:`asm_layout`). ``kind`` is
    "head" (the keyword and its open parenthesis), "ptx" (one template line), "operand" (one
    ``[name] "constraint"(expr)``, the ``:`` or ``,`` before it first in ``code``) or "tail" (the
    clobbers and ``);``). ``code`` is the one line the split emits; ``span`` the source bytes the
    piece stands for (a template line's text without its leading whitespace or ``\\n``)."""
    kind: str
    code: str
    span: Tuple[int, int]
    operand: Optional[Operand] = None


_PLAIN_WS = re.compile(rb"[ \t\r\n\f\v]*")
#: the whitespace characters of a template line: ASCII only, since a byte of a UTF-8 character
#: decodes as a lone chr() and chr(0xA0) or chr(0x85) would read as space, ending a span mid-character
_ASCII_WS = frozenset(" \t\r\n\f\v")
#: what may stand between a layout's operands: section colons, commas and whitespace
_SEPARATOR = re.compile(rb"[\s:,]*")


def _paren_end(src: bytes, i: int, end: int) -> Optional[int]:
    """Just past the ``)`` matching the ``(`` at ``i``, or None when a comment, a raw string or a
    directive lies inside (an operand the layout cannot put on one line exactly)."""
    depth, j = 0, i
    while j < end:
        c = src[j:j + 1]
        if src.startswith((b"//", b"/*"), j) or src.startswith(b'R"', j):
            return None
        if c == b"\n" and src[_PLAIN_WS.match(src, j + 1).end():][:1] == b"#":
            return None
        if c in (b'"', b"'"):
            j = _skip_code(src, j) or j + 1
            continue
        if c == b"(":
            depth += 1
        elif c == b")":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return None


def asm_layout(src: bytes, start: int, end: int,
               repl: Tuple[Tuple[int, int, str], ...] = ()) -> Optional[List[Piece]]:
    """The asm statement ``src[start:end]`` (through its ``;``) as one piece per line: the keyword,
    each template line, each operand, the clobbers. Adjacent string literals concatenate, so a
    template line is re-spelled as the literal pieces it is made of, and the asm string NVVM reads
    is unchanged. ``repl`` (offset, end, text) replaces hoisted operand expressions. None when the
    statement is not one the layout can re-spell exactly: a macro, ``asm goto``, a prefixed or raw
    string, a comment or directive between its tokens, a replacement outside an operand, or a line
    splice (a backslash and newline, white space between them too, as GCC and Clang read it), which
    joins two physical lines before the lexer runs, so a cut or a joined operand beside one would move
    or break the text."""
    if _LINE_SPLICE.search(src, start, end):
        return None
    m = _ASM_KW.match(src, start)
    if m is None:
        return None
    j = m.end()
    while True:
        q = _QUALIFIER.match(src, j)
        if not q:
            break
        if q.group(0).strip() == b"goto":
            return None
        j = q.end()
    j = _PLAIN_WS.match(src, j).end()
    if src[j:j + 1] != b"(":
        return None
    head_end = j + 1
    # the template: plain literals with only whitespace between them
    lits: List[Tuple[int, int]] = []
    k = _PLAIN_WS.match(src, head_end).end()
    while src[k:k + 1] == b'"':
        if _ident_char(src[k - 1:k]):
            return None                   # a prefixed literal (u8"..", L"..")
        e = _string_end(src, k)
        lits.append((k + 1, e - 1))
        k = _PLAIN_WS.match(src, e).end()
    if not lits or src[k:k + 1] not in (b":", b")"):
        return None
    chars: List[Tuple[str, int, int]] = []          # (character, its offset, its literal)
    for li, (a, b) in enumerate(lits):
        chars += [(ch, off, li) for ch, off in _decode(src, a, b)]
    ends = [chars[p + 1][1] if p + 1 < len(chars) and chars[p + 1][2] == chars[p][2]
            else lits[chars[p][2]][1] for p in range(len(chars))]
    groups: List[List[int]] = [[]]
    for p, (ch, _, _) in enumerate(chars):
        groups[-1].append(p)
        if ch == "\n":
            groups.append([])
    # a whitespace-only template line joins the next one, a trailing one the last
    lines: List[List[int]] = []
    carry: List[int] = []
    for g in groups:
        if any(chars[p][0] not in _ASCII_WS for p in g):
            lines.append(carry + g)
            carry = []
        else:
            carry += g
    if not lines:
        return None
    lines[-1] += carry
    # a template line whose statements, braces or labels sit on several source lines (Site.splits) is cut
    # before each one that starts another source line, so the split gives each its own line and Part, as the
    # line edit gives each statement its line
    cut_lines: List[List[int]] = []
    for g in lines:
        points = _starts([chars[p][:2] for p in g], lambda off: src.count(b"\n", start, off))
        bounds = [0] + [idx for (idx, _, line, _), (_, _, before, _) in zip(points[1:], points)
                        if line != before] + [len(g)]
        cut_lines += [g[a:b] for a, b in zip(bounds, bounds[1:])]
    head = b" ".join(src[start:head_end].split()).decode("utf-8", "replace")
    pieces = [Piece("head", head, (start, head_end))]
    for g in cut_lines:
        frags: List[Tuple[int, int]] = []
        for p in g:
            if frags and chars[p][2] == chars[frags[-1][0]][2]:
                frags[-1] = (frags[-1][0], p)
            else:
                frags.append((p, p))
        code = " ".join('"' + src[chars[a][1]:ends[b]].decode("utf-8", "replace") + '"' for a, b in frags)
        text = [p for p in g if chars[p][0] not in _ASCII_WS]
        pieces.append(Piece("ptx", code, (chars[text[0]][1], ends[text[-1]])))
    # the operands, then the tail
    section, pos, index = -1, k, 0
    used = [False] * len(repl)
    while True:
        sep = _SEPARATOR.match(src, pos).end()
        section += src.count(b":", pos, sep)
        c = src[sep:sep + 1]
        if section >= 2 or c not in (b'"', b"["):
            break
        o0, o = sep, sep
        name = None
        if c == b"[":
            q = src.find(b"]", o, end)
            if q < 0:
                return None
            name = src[o + 1:q].decode("utf-8", "replace").strip()
            o = _PLAIN_WS.match(src, q + 1).end()
        cons = []
        while src[o:o + 1] == b'"':
            e = _string_end(src, o)
            cons.append(src[o + 1:e - 1].decode("utf-8", "replace"))
            o = _PLAIN_WS.match(src, e).end()
        if not cons or src[o:o + 1] != b"(":
            return None
        o1 = _paren_end(src, o, end)
        if o1 is None:
            return None
        text, at = [], o0
        for r, (a, b, t) in enumerate(repl):
            if o0 <= a and b <= o1:
                text += [src[at:a].decode("utf-8", "replace"), t]
                at, used[r] = b, True
        text.append(src[at:o1].decode("utf-8", "replace"))
        lead = " ".join(src[pos:sep].decode("ascii", "replace").split())
        body = " ".join("".join(text).replace("\r", " ").split("\n"))
        op = Operand(index, name, "".join(cons), 0)
        pieces.append(Piece("operand", (lead + " " + body).strip(), (o0, o1), op))
        index += 1
        pos = o1
    if not all(used):
        return None
    tail = src[pos:end]
    if b"//" in tail or b"/*" in tail or b"\n#" in tail or b'R"' in tail:
        return None
    code = b""
    for tok in re.findall(rb'"(?:[^"\\\n]|\\.)*"|[^\s"]+', tail):
        code += tok if not code or tok[:1] in b",);" else b" " + tok    # `: "memory", "cc");`
    pieces.append(Piece("tail", code.decode("utf-8", "replace"), (pos, end)))
    return pieces


# ---- the PTX half ----------------------------------------------------------------------------

_LOC = re.compile(r"^(\s*)\.loc\s+(\d+)\s+(\d+)\s+(\d+)(.*)$")
_FILE = re.compile(r'^\s*\.file\s+(\d+)\s+"((?:[^"\\]|\\.)*)"')
_FUNC = re.compile(r"^\s*(?:\.\w+\s+)*\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([\w$]+)")
_BEGIN, _END = "// begin inline asm", "// end inline asm"
_LABEL = re.compile(r"^\s*[\w$]+:\s*$")
_LEAD_LABEL = re.compile(r"^[\w$]+:\s*")
#: a #line directive or a "# 42" line marker, in code (_code_only), where a block comment before it is
#: blanks (`/* x */ #line 5`) and one in a comment or a literal is gone
_RENUMBERS = re.compile(rb"^[ \t\f\v]*#[ \t]*(?:line\b|\d)", re.M)
_RENUMBER_WORDS = re.compile(rb"#[^\n]*(?:line|\d)")      # a cheap first look, comments between included


def _renumbers(src: bytes) -> bool:
    """Does a #line directive or a "# 42" line marker renumber what a ``.loc`` of ``src`` means? A
    false yes only leaves the file as NVVM wrote it."""
    return _RENUMBER_WORDS.search(src) is not None and _RENUMBERS.search(_code_only(src)) is not None
_REG = re.compile(r"%[A-Za-z_$][\w$.]*")
_OPERAND_REF = re.compile(r"%(\d+|\[[\w$]+\]|=|%)")
#: opcodes that write no register: their first operand is read (an address or a target)
_NO_DEST = ("st", "red", "bar", "bra", "call", "ret", "exit", "prefetch", "membar", "fence", "trap",
            "brkpt", "stmatrix", "griddepcontrol", "cp")
#: what counts as an output's glue right after the block: copies, conversions and stores
_POST_GLUE = ("mov", "cvt", "cvta", "st")
#: what may not count as an input's glue: anything that writes memory or moves control
_PRE_NOT = ("st", "red", "atom", "bar", "bra", "call", "ret", "exit", "membar", "fence", "trap")


@dataclass
class Rewrite:
    """What :func:`rewrite_ptx` did: the edited text, and per inline asm block a dict
    ``{"function", "file", "line", "aligned", "placed", "why", "insns": [(line, ptx)], "glue": [(line, ptx)]}``
    (``line`` is the statement's, ``insns`` each instruction's own line and text, ``placed`` whether
    the input already carried those lines)."""
    ptx: str
    blocks: List[dict]

    @property
    def changed(self) -> bool:
        return any(b["aligned"] or b.get("dropped") for b in self.blocks)


def _opcode(line: str) -> str:
    """The opcode root of a PTX instruction line (``ld.global.f32`` -> ``ld``), guard skipped."""
    s = line.strip()
    if s.startswith("@"):
        s = s.split(None, 1)[1] if " " in s else ""
    return s.split(None, 1)[0].split(".", 1)[0] if s else ""


def _first_operand(rest: str) -> Tuple[str, str]:
    """A PTX operand list split after its first operand, a ``{...}`` vector or ``[...]`` address
    whole, and the comma after it dropped."""
    rest = rest.strip()
    if rest[:1] in ("{", "["):
        k = rest.find("}" if rest[0] == "{" else "]")
        if k >= 0:
            tail = rest[k + 1:].lstrip()
            return rest[:k + 1], tail[1:] if tail.startswith(",") else tail
    first, _, others = rest.partition(",")
    return first, others


def _dest_and_srcs(line: str) -> Tuple[Set[str], Set[str]]:
    """The registers a PTX instruction writes and those it reads. A vector destination writes each
    of its registers; an address in first place (``cp.async [%r1], ...``) is read."""
    s = line.split("//", 1)[0].strip().rstrip(";")
    guard: Set[str] = set()
    if s.startswith("@"):
        g, _, s = s.partition(" ")
        guard = set(_REG.findall(g))
    _, _, rest = s.strip().partition(" ")
    if _opcode(line) in _NO_DEST or "," not in rest:
        return set(), guard | set(_REG.findall(rest))
    first, others = _first_operand(rest)
    if first.startswith("["):
        return set(), guard | set(_REG.findall(rest))
    return set(_REG.findall(first)), guard | set(_REG.findall(others))


def _is_insn(line: str) -> bool:
    s = line.strip()
    return bool(s) and not s.startswith(("//", ".", "{", "}")) and not _LABEL.match(line)


def _line_regs(line: str) -> Tuple[Set[str], Set[str]]:
    """Writes and reads of every instruction on one PTX line (a template line may hold several,
    and braces or ``.reg`` declarations beside them)."""
    dests: Set[str] = set()
    srcs: Set[str] = set()
    for stmt in line.split("//", 1)[0].split(";"):
        # a scope brace or a label may open the statement; a vector operand's braces stay
        s = _LEAD_LABEL.sub("", stmt.strip().lstrip("{}").strip())
        if not s or s.startswith("."):
            continue
        d, r = _dest_and_srcs(s)
        dests |= d
        srcs |= r
    return dests, srcs


def _shape(t: str):
    """A template line as a pattern over its PTX line, each ``%n`` or ``%[name]`` a capture (a
    repeat must be the same text), and the operand references in capture order; None when the
    pattern does not compile."""
    out, refs, pos = [], [], 0
    for m in _OPERAND_REF.finditer(t):
        out.append(re.escape(t[pos:m.start()]))
        ref = m.group(1)
        if ref == "%":
            out.append("%")
        elif ref == "=":
            out.append(r"\d+")
        elif ref.strip("[]") in refs:
            out.append(rf"(?:\{refs.index(ref.strip('[]')) + 1})")
        else:
            out.append(r"([^\s,;\[\]{}()]+)")
            refs.append(ref.strip("[]"))
        pos = m.end()
    out.append(re.escape(t[pos:]))
    body = re.sub(r"(?:\\[ \t]|[ \t])+", r"\\s*", "".join(out))
    try:
        return re.compile(r"\s*" + body + r"\s*"), refs
    except re.error:
        return None


def _fits(template_line: str, ptx_line: str) -> bool:
    """Is ``ptx_line`` what NVVM makes of ``template_line``, each operand reference filled in?"""
    got = _shape(template_line)
    return got is not None and got[0].fullmatch(ptx_line) is not None


def _ends_statement(ptx_line: str) -> bool:
    """Does the line end where a statement may: after ``;``, a brace or a label's colon?"""
    s = ptx_line.split("//", 1)[0].rstrip()
    return s.endswith((";", "{", "}", ":"))


@dataclass
class _Block:
    begin: int                   # input index of "// begin inline asm"
    end: int                     # input index of "// end inline asm"
    before: re.Match             # the statement's .loc: NVVM's state at the block and after it
    site: Optional[Site]
    report: dict
    lines: Dict[int, int] = field(default_factory=dict)       # input index -> its source line
    tpl: Dict[int, str] = field(default_factory=dict)         # input index -> its template line
    joined: Dict[int, str] = field(default_factory=dict)      # ... and the PTX text that line makes
    # input index -> where _emit cuts that PTX line for a run on a later line: [(offset, its line)]
    cuts: Dict[int, List[Tuple[int, int]]] = field(default_factory=dict)
    func_start: int = 0                                       # input index of its function's header


def rewrite_ptx(ptx: str, read_source: Callable[[str], Optional[bytes]]) -> Rewrite:
    """``ptx`` with a ``.loc`` per instruction of each inline asm block of a file whose text
    ``read_source(path)`` returns (None: that file's blocks stay as NVVM wrote them)."""
    lines = ptx.split("\n")
    files: Dict[int, str] = {}
    for ln in lines:
        m = _FILE.match(ln)
        if m:
            files[int(m.group(1))] = m.group(2)
    texts: Dict[str, Optional[Dict[int, Site]]] = {}

    def sites_of(idx: int) -> Optional[Dict[int, Site]]:
        path = files.get(idx)
        if path is None:
            return None
        if path not in texts:
            src = read_source(path)
            # a #line directive or a "# 42" line marker renumbers what a .loc means, so no line of
            # that file can be trusted: it stays as NVVM wrote it, inner guesses and all
            texts[path] = None if src is None or _renumbers(src) else asm_sites(src)
        return texts[path]

    # every read of each register, by function (a PTX register is its function's own): the index of
    # the function's header line and the register
    reads: Dict[Tuple[int, str], int] = {}
    in_block = False
    fn_at = 0
    for idx, ln in enumerate(lines):
        if _FUNC.match(ln):
            fn_at = idx
        s = ln.strip()
        if s in (_BEGIN, _END):
            in_block = s == _BEGIN
            continue
        if _is_insn(ln) or (in_block and s and not s.startswith(("//", ".loc"))):
            for r in _line_regs(ln)[1]:
                reads[(fn_at, r)] = reads.get((fn_at, r), 0) + 1

    blocks: List[_Block] = []
    loc_at: List[Optional[re.Match]] = [None] * len(lines)    # NVVM's own .loc state at each line
    func_starts: List[int] = []
    # a statement's .loc (file, line, inline chain) -> the instructions outside blocks under it
    keyed: Dict[tuple, List[int]] = {}
    state: Optional[re.Match] = None
    func: Optional[str] = None
    i = 0
    while i < len(lines):
        ln = lines[i]
        fm = _FUNC.match(ln)
        if fm:
            func, state = fm.group(1), None
            func_starts.append(i)
        lm = _LOC.match(ln)
        if lm:
            state = lm
        loc_at[i] = state
        if ln.strip() == _BEGIN:
            j = i + 1
            while j < len(lines) and lines[j].strip() != _END:
                j += 1
            for k in range(i + 1, min(j + 1, len(lines))):
                loc_at[k] = state
            blk = _plan_block(lines, i, j, state, func, files, sites_of)
            if blk is not None:
                blk.func_start = func_starts[-1] if func_starts else 0
                blocks.append(blk)
            # NVVM's sm_100+ inner .loc lines are text it printed, not a location it moved to: it
            # writes no .loc before what follows under the statement's own location, an
            # unrolled copy of the same asm statement included, so the state stays the statement's
            i = j + 1
            continue
        if state is not None and _is_insn(ln):
            keyed.setdefault(_loc_key(state), []).append(i)
        i += 1

    moved: Dict[int, Tuple[int, re.Match]] = {}      # input index -> (operand line, block .loc)
    for blk in blocks:
        if blk.report["aligned"]:
            nxt = bisect.bisect_right(func_starts, blk.begin)
            _plan_glue(lines, blk, loc_at, reads, keyed,
                       func_starts[nxt] if nxt < len(func_starts) else len(lines), moved)
    return Rewrite(_emit(lines, blocks, moved), [b.report for b in blocks])


def _loc_key(m: re.Match) -> tuple:
    """What makes two ``.loc`` lines the same statement: the file, the line and the inline chain."""
    return m.group(2), m.group(3), m.group(5).strip()


def _plan_block(lines, i, j, before, func, files, sites_of) -> Optional[_Block]:
    rep = {"function": func, "file": None, "line": None, "aligned": False, "placed": False, "why": "",
           "insns": [], "glue": []}
    if before is None:
        return None
    sites = sites_of(int(before.group(2)))
    if sites is None:
        return None                       # a file the build does not own: as NVVM wrote it
    rep["file"], rep["line"] = files.get(int(before.group(2))), int(before.group(3))
    blk = _Block(i, j, before, sites.get(int(before.group(3))), rep)
    body = [(k, lines[k]) for k in range(i + 1, j)
            if not _LOC.match(lines[k]) and lines[k].strip() and not lines[k].strip().startswith("//")]
    site = blk.site
    if site is not None and site.why:
        rep["why"] = site.why
    elif site is None or not site.template:
        rep["why"] = "no asm statement with a plain string template starts on that line"
    elif any("/*" in t or "*/" in t for t, _ in site.template):
        # a .loc inside an open block comment would be read as comment, and the line it names lost
        rep["why"] = "the template holds a PTX block comment"
    else:
        plan, rep["why"] = _align(body, site)
        if plan is not None:
            rep["aligned"] = True
            for t, placed, joined, cuts in plan:
                first = placed[0][0]
                blk.tpl[first], blk.joined[first] = site.template[t][0], joined
                for k, src_line, _ in placed:
                    blk.lines[k] = src_line
                if cuts:
                    blk.cuts[first] = cuts
                    bounds = [0] + [c for c, _ in cuts] + [len(joined)]
                    pieces = zip([placed[0][1]] + [ln for _, ln in cuts],
                                 [joined[a:b] for a, b in zip(bounds, bounds[1:])])
                else:
                    pieces = [(src_line, text) for _, src_line, text in placed]
                rep["insns"] += [(ln, text.strip()) for ln, text in pieces if text.strip() not in ("{", "}")]
    rep["dropped"] = (not rep["aligned"]) and any(_LOC.match(lines[k]) for k in range(i + 1, j))
    rep["placed"] = rep["aligned"] and _already_placed(lines, blk)
    return blk


def _statement_ends(ptx_line: str) -> List[int]:
    """The offset just past each ``;`` of a PTX line, before any ``//`` comment."""
    return [m.end() for m in re.finditer(";", ptx_line.split("//", 1)[0])]


def _align(body: List[Tuple[int, str]], site: Site):
    """The PTX lines of each template line in ``body`` (input index, text), or (None, why not):
    ``[(template index, [(input index, its source line, its text)], the PTX text they make, cuts)]``.
    A template line whose statements run onto later source lines (:attr:`Site.splits`) is one PTX
    line as NVVM wrote it, which :func:`_emit` cuts before each later run (``cuts``: [(offset in the
    text, the run's line)]), or the lines that cut made, in PTX this edit wrote before (the PTX
    pane's copy of a two-step build), each on its own run's line."""
    tpl, splits = site.template, site.splits
    later = sum(len(runs) for runs in splits.values())
    recut = later > 0 and len(body) == len(tpl) + later
    if len(body) != len(tpl) and not recut:
        return None, f"{len(body)} PTX lines against {len(tpl)} template lines"
    if not all(_ends_statement(b) for _, b in body):
        # a .loc between the halves of one instruction would break it
        return None, "a PTX line of the block does not end its instruction"
    out, p = [], 0
    for t, (text, line) in enumerate(tpl):
        runs = splits.get(t, [])
        group = body[p:p + (len(runs) + 1 if recut and runs else 1)]
        p += len(group)
        joined = "".join(b for _, b in group)
        if not _fits(text, joined):
            return None, "a PTX line does not match its template line"
        ends = _statement_ends(joined)
        if runs and len(ends) < runs[-1][0]:
            return None, "a PTX line's statements do not match its template line's"
        cuts = [(ends[n - 1], ln) for n, ln in runs]
        if len(group) > 1:
            bounds = [0] + [c for c, _ in cuts] + [len(joined)]
            if [joined[a:b] for a, b in zip(bounds, bounds[1:])] != [b for _, b in group]:
                return None, "the PTX lines of a template line are not cut where its pieces change line"
            lines_of = [line] + [ln for _, ln in runs]
            out.append((t, [(k, lines_of[r], b) for r, (k, b) in enumerate(group)], joined, []))
        else:
            out.append((t, [(group[0][0], line, joined)], joined, cuts))
    return out, ""


def _already_placed(lines, blk: _Block) -> bool:
    """Does every instruction of the aligned ``blk`` already sit under a .loc naming its own line, the
    nearest one inside the block or else the statement's? So it is in PTX this edit wrote (the PTX
    pane's copy of a two-step build), or where NVVM's sm_100+ guesses happen to be right. A line the
    edit must still cut (pieces on two lines) is not."""
    if blk.cuts:
        return False
    cur = blk.before
    for k in range(blk.begin + 1, blk.end):
        m = _LOC.match(lines[k])
        if m:
            cur = m
        elif k in blk.lines and lines[k].strip() not in ("{", "}") and \
                (cur.group(2) != blk.before.group(2) or int(cur.group(3)) != blk.lines[k]):
            return False
    return True


def _operand_regs(lines, blk: _Block) -> Dict[int, str]:
    """Operand number -> the PTX register NVVM put in its place, read off the aligned lines."""
    site = blk.site
    by_name = {op.name: op.index for op in site.operands if op.name}
    regs: Dict[int, str] = {}
    for k, t in blk.tpl.items():
        got = _shape(t)
        if got is None:
            continue
        pat, refs = got
        m = pat.fullmatch(blk.joined.get(k, lines[k]))
        if m is None:
            continue
        for ref, val in zip(refs, m.groups()):
            idx = int(ref) if ref.isdigit() else by_name.get(ref)
            if idx is not None and _REG.fullmatch(val):
                regs.setdefault(idx, val)
    return regs


def _plan_glue(lines, blk: _Block, loc_at, reads: Dict[Tuple[int, str], int],
               keyed: Dict[tuple, List[int]], func_end: int,
               moved: Dict[int, Tuple[int, re.Match]]) -> None:
    """Which instructions of ``blk``'s function are one operand's glue. After the block: the run of
    copies, conversions and stores right behind it that read one output's register (or a copy of
    it), then any later one of those NVVM put under the statement's own ``.loc`` (it may schedule a
    store past the next statement). Before it: the instructions under the statement's ``.loc``
    whose result only that operand's chain reads. Registers tell an unrolled copy's glue apart."""
    site = blk.site
    if site.operands is None:
        return                            # no operand number can be trusted (a macro constraint)
    ops = {op.index: op for op in site.operands}
    regs = _operand_regs(lines, blk)
    stmt = int(blk.before.group(3))
    mine = keyed.get(_loc_key(blk.before), [])
    plan: Dict[int, int] = {}
    # after the block
    derived = {regs[k]: k for k, op in ops.items() if op.is_output and k in regs}

    def claim_after(p: int) -> bool:
        dest, srcs = _dest_and_srcs(lines[p])
        owners = {derived[r] for r in srcs if r in derived}
        if len(owners) != 1 or _opcode(lines[p]) not in _POST_GLUE:
            return False
        k = owners.pop()
        for d in dest:
            derived[d] = k
        plan[p] = k
        return True

    p = blk.end + 1
    while derived and p < len(lines) and _is_insn(lines[p]) and loc_at[p] is blk.before \
            and claim_after(p):
        p += 1
    for q in mine:
        if p <= q < func_end and derived:
            claim_after(q)
    # before the block: every read of a register that the block or claimed glue makes is counted;
    # an instruction is an operand's when all reads of its result are that operand's
    owner: Dict[str, Set[int]] = {}
    counted: Dict[str, int] = {}
    for k, op in ops.items():
        if k in regs and not op.constraint.startswith("="):
            owner.setdefault(regs[k], set()).add(k)
    for k in blk.lines:
        for r in _line_regs(lines[k])[1]:
            counted[r] = counted.get(r, 0) + 1
    for q in reversed(mine):
        if not owner:
            break
        if not blk.func_start <= q < blk.begin:
            continue
        s = lines[q]
        if _opcode(s) in _PRE_NOT:
            continue
        dest, srcs = _dest_and_srcs(s)
        if len(dest) == 1:
            d = next(iter(dest))
            ks = owner.get(d, set())
            if len(ks) == 1 and reads.get((blk.func_start, d), 0) == counted.get(d, 0):
                k = next(iter(ks))
                plan[q] = k
                for r in srcs:
                    owner.setdefault(r, set()).add(k)
                    counted[r] = counted.get(r, 0) + 1
    for at, k in sorted(plan.items()):
        if ops[k].line != stmt and at not in moved:
            # the statement's .loc gives the file and the inline chain; _emit restores the state
            moved[at] = (ops[k].line, blk.before)
            blk.report["glue"].append((ops[k].line, lines[at].strip()))


def _loc(m: re.Match, line_no: int) -> str:
    return f"{m.group(1)}.loc\t{m.group(2)} {line_no} {m.group(4)}{m.group(5)}"


def _emit(lines: List[str], blocks: List[_Block], moved: Dict[int, Tuple[int, re.Match]]) -> str:
    """The edited PTX. ``state`` is the ``.loc`` line in effect in the output, restored after
    every line given a ``.loc`` of its own."""
    by_begin = {b.begin: b for b in blocks}
    out: List[str] = []
    state: Optional[str] = None
    i = 0
    while i < len(lines):
        blk = by_begin.get(i)
        if blk is None:
            if i in moved and state is not None:
                line_no, m = moved[i]
                out += [_loc(m, line_no), lines[i], state]
            else:
                out.append(lines[i])
                if _LOC.match(lines[i]):
                    state = lines[i]
            i += 1
            continue
        changed = blk.report["aligned"] or blk.report["dropped"]
        for k in range(blk.begin, blk.end + 1 if blk.end < len(lines) else len(lines)):
            ln = lines[k]
            if changed and k not in (blk.begin, blk.end) and _LOC.match(ln):
                continue                  # NVVM's own guess inside the block
            if k in blk.cuts:
                # one PTX line of pieces on several lines: each run its own line, under its own .loc
                at = 0
                out.append(_loc(blk.before, blk.lines[k]))
                for c, line_no in blk.cuts[k]:
                    out += [ln[at:c], _loc(blk.before, line_no)]
                    at = c
                out.append(ln[at:])
                continue
            if k in blk.lines and ln.strip() not in ("{", "}"):
                out.append(_loc(blk.before, blk.lines[k]))
            out.append(ln)
            if _LOC.match(ln):
                state = ln
        if changed:
            # the statement's own line again, not NVVM's last inner guess, for what follows
            # the block under no .loc of its own
            state = blk.before.string
            out.append(state)
        i = blk.end + 1
    return "\n".join(out)
