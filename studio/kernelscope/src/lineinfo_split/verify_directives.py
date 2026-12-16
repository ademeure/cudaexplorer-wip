"""Reading a source's #line directives the way the preprocessor does, for the split's line checks:
:func:`line_facts`, :func:`moved_lines`, :func:`conditional_lines`, :func:`logical_lines` and
:func:`has_line_directive`. verify.py re-exports every name here."""
from __future__ import annotations

import bisect
import re
from typing import Iterator, List, NamedTuple, Optional, Tuple


# The directive scan reads a file's bytes as Latin-1, one character per byte, because nvcc reads
# the bytes and not the text a decoder makes of them. An identifier character is an ASCII letter,
# digit, _ or $, or a whole UTF-8 character as gcc decodes one: the shortest form and no surrogate,
# with the old five- and six-byte forms too, even a character no identifier may hold. nvcc's device
# compile reads them the same way, so a lone byte, an overlong form or a surrogate ends the
# identifier or number before it.
_ID = (r"(?:[A-Za-z0-9_$]|[\xc2-\xdf][\x80-\xbf]|\xe0[\xa0-\xbf][\x80-\xbf]|[\xe1-\xec\xee\xef][\x80-\xbf]{2}"
       r"|\xed[\x80-\x9f][\x80-\xbf]|\xf0[\x90-\xbf][\x80-\xbf]{2}|[\xf1-\xf7][\x80-\xbf]{3}"
       r"|\xf8[\x88-\xbf][\x80-\xbf]{3}|[\xf9-\xfb][\x80-\xbf]{4}|\xfc[\x84-\xbf][\x80-\xbf]{4}|\xfd[\x80-\xbf]{5})")
# one token of source for the directive scan: a line's end, blanks (NUL among them, as nvcc reads
# it, though a byte order mark inside a file starts an identifier), a comment, a directive's # (or
# %:), a raw string's start, a pp-number as gcc reads one (a digit separator only before an
# identifier character, a sign after an exponent), a string or character literal (cut at its
# line's end), an identifier (so $R"( starts no raw string), or one other character. nvcc compiles
# C++11 or later, so raw strings are always read.
_SCAN = re.compile(r"""(?P<nl>\r\n?|\n)|(?P<ws>[ \t\f\v\0]+)|(?P<bc>/\*)|(?P<lc>//[^\r\n]*)|(?P<hash>\#|%:)
    |(?P<raw>(?:u8|u|U|L)?R"(?P<delim>[^ ()\\\t\v\f\r\n]{0,16})\()|(?P<num>\.?[0-9](?:[eEpP][+-]|'(?=ID)|ID|\.)*)
    |(?P<lit>"(?:\\.|[^"\\\r\n])*"?|'(?:\\.|[^'\\\r\n])*'?)|(?P<word>ID+)|(?P<other>.)""".replace("ID", _ID),
                   re.S | re.X)
# a directive's next token: a comment (a block comment may run over lines and the directive with
# it), a raw string (which may too), a string or character literal (cut at its line's end), a
# pp-number, an identifier, or one other character
_DIRECTIVE_TOKEN = re.compile(r"""/\*.*?(?:\*/|\Z)|//[^\r\n]*|(?:u8|u|U|L)?R"([^ ()\\\t\v\f\r\n]{0,16})\((?:.*?\)\1"|.*)
    |"(?:\\.|[^"\\\r\n])*"?|'(?:\\.|[^'\\\r\n])*'?|\.?[0-9](?:[eEpP][+-]|'(?=ID)|ID|\.)*|ID+|.""".replace("ID", _ID),
                              re.S | re.X)
_NUMBER = re.compile(r"[0-9]+")


def _directive_words(text: str, i: int) -> Tuple[List[str], int]:
    """The tokens of the directive whose # ends just before ``text[i]``, comments dropped, up to
    the first line end outside a comment, and where that line end is."""
    out = []
    while True:
        while i < len(text) and text[i] in " \t\f\v\0":
            i += 1
        if i >= len(text) or text[i] in "\r\n":
            return out, i
        m = _DIRECTIVE_TOKEN.match(text, i)
        i = m.end()
        if not m.group().startswith(("/*", "//")):
            out.append(m.group())


def _scan_directives(s: str, scan=_SCAN, at: Optional[List[int]] = None) -> List[List[str]]:
    """The words of each directive in ``s``, whose line splices are joined, read in one pass. A #
    counts when only blanks and comments come before it on its line, or after a comment that
    spans lines, which errs towards more directives. ``at`` gets each directive's start and end
    offsets in ``s``, its # and the line end that closes it."""
    out, i, n, start = [], 0, len(s), True
    while i < n:
        m = scan.match(s, i)
        kind, i = m.lastgroup, m.end()
        if kind == "nl":
            start = True
        elif kind == "bc":
            j = s.find("*/", i)
            if j < 0:
                break                       # a comment to the end: nvcc refuses the file
            start = start or s.find("\n", i, j) >= 0 or s.find("\r", i, j) >= 0
            i = j + 2
        elif kind == "hash" and start:
            words, i = _directive_words(s, i)
            if at is not None:
                at.append((m.start(), i))
            out.append(words)
            start = False
        elif kind == "raw":
            j = s.find(")" + m.group("delim") + '"', i)
            if j < 0:
                break
            i, start = j + len(m.group("delim")) + 2, False
        elif kind not in ("ws", "lc"):
            start = False
    return out


def _directives_of(data: bytes) -> List[List[List[str]]]:
    """The words of every directive in a file whose bytes are ``data``, in order, once for each way
    the preprocessor may read it: without trigraphs and, when the text has any, with them. It joins
    line splices first, reads comments as the preprocessor does and skips a byte order mark at the
    file's start."""
    return [_scan_directives(_SPLICE.sub("", s)) for s in _readings(data)]


_SPLICE = re.compile(r"\\[ \t\f\v\0]*(?:\r\n?|\n)")
_LINE_END = re.compile(r"\r\n?|\n")
# a reading with neither the word "line" nor a # before a number, splices joined, has no #line or
# linemarker, so line_facts needs no scan of it
_MAY_RENUMBER = re.compile(r"(?<![A-Za-z0-9_$])line(?![A-Za-z0-9_$])"
                           r"|(?:#|%:)[ \t\f\v\0]*(?:/\*.*?\*/[ \t\f\v\0]*)*[0-9]", re.S)


def _readings(data: bytes) -> Tuple[str, ...]:
    """A file's bytes as the directive scan reads them, one character per byte, without a byte
    order mark at its start: once as they are and, when they hold any, once with trigraphs."""
    text = data.decode("latin-1")           # one character per byte, as _ID reads them
    if text.startswith("\xef\xbb\xbf"):
        text = text[3:]
    return (text,) + ((text.replace("??=", "#").replace("??/", "\\"),) if "??" in text else ())


_C_ESCAPE = re.compile(r"\\(?:([0-7]{1,3})|x([0-9A-Fa-f]+)|u([0-9A-Fa-f]{4})|U([0-9A-Fa-f]{8})|(.))", re.S)
_C_SIMPLE = {"n": 10, "t": 9, "r": 13, "a": 7, "b": 8, "f": 12, "v": 11, "\\": 92, "'": 39, '"': 34, "?": 63}


def _c_string(body: str) -> Optional[str]:
    """The text of a string literal whose characters between the quotes are ``body``, one per
    byte as the scan reads them, with its escapes decoded as the preprocessor decodes a #line's
    file name ("\\153.cu" is "k.cu") and cut at a NUL, as nvcc cuts it, or None for an escape
    this cannot decode exactly."""
    out, last = bytearray(), 0
    for m in _C_ESCAPE.finditer(body):
        out += body[last:m.start()].encode("latin-1")
        octal, hexa, u4, u8, simple = m.groups()
        if octal or hexa:
            value = int(octal or hexa, 8 if octal else 16)
            if value > 0xFF:
                return None
            out.append(value)
        elif u4 or u8:
            try:
                out += chr(int(u4 or u8, 16)).encode("utf-8")
            except (ValueError, UnicodeEncodeError):
                return None
        elif simple in _C_SIMPLE:
            out.append(_C_SIMPLE[simple])
        else:
            return None
        last = m.end()
    out += body[last:].encode("latin-1")
    return out.split(b"\0", 1)[0].decode("utf-8", "replace")


def line_facts(text: str, own: Optional[str] = None) -> Tuple[Optional[dict], List[dict], Optional[dict]]:
    """What the #line directives and GNU linemarkers of a file whose text is ``text`` say about
    its line table, read as the directive scan reads them (comments, strings and raw strings
    skipped, line splices joined, trigraphs both ways, a directive in an #if 0 block counted):
    the first whose operands are not a plain number and a string literal, or None; each that
    names a file by a string literal; and the first plain one that begins a run of the file's own
    lines whose numbers an earlier line took, or None (_repeated_run). Each is {"line": its physical line, "directive": its words}, a
    named one with "names": the named file's basename, its escapes decoded and "/" the only
    separator, as nvcc on Linux names it. A literal with an escape this cannot decode counts as not
    plain. Such a macro operand may set any number and name any file, a named file is credited
    with code from this one, and a repeated number names two of the file's lines at once. ``own``
    is the file's basename: the lines after a directive that names it are the file's own again,
    and those after one that names another file are not, until one names it."""
    unplain, named, repeat = None, [], None
    for r in _line_runs(text, own):
        named += r.named
        repeat = repeat or _repeated_run(r.runs, r.total)
        if r.unplain:
            unplain = r.unplain[0]
            break
    return unplain, named, repeat


def moved_lines(text: str, own: Optional[str] = None) -> List[Tuple[int, int]]:
    """The physical lines ``(first, last)`` of a file whose text is ``text`` that its #line
    directives and GNU linemarkers number otherwise than their place, or credit to another file,
    in any reading line_facts makes (so a directive in an #if 0 block counts too). A directive
    whose operands are not plain leaves every line after it unknown, so those count as moved."""
    out = []
    for r in _line_runs(text, own):
        for (_, after, first, mine, _what), until in zip(r.runs, [x[0] for x in r.runs[1:]] + [r.total + 1]):
            if (first != after + 1 or not mine) and after + 1 < until:
                out.append((after + 1, until - 1))
        out += [(u["line"], r.total) for u in r.unplain[:1]]
    return out


def conditional_lines(text: str) -> List[Tuple[int, int]]:
    """The physical lines ``(first, last)`` of ``text`` that a #line directive or GNU linemarker
    inside a conditional region (#if, #ifdef, #ifndef, #elif or #else) numbers, in any reading
    line_facts makes: from that directive's own line, ``first``, to the line before the next
    directive. Whether the preprocessor keeps such a directive depends on a condition this does
    not evaluate, so those lines have no known number. The next directive outside a conditional
    region numbers the lines after it again, whatever came before it."""
    out = []
    for r in _line_runs(text, None):
        held, firsts = set(r.held), [first for first, _last, _num in r.spans] + [r.total + 1]
        out += [(first, until - 1) for first, until in zip(firsts, firsts[1:]) if first in held]
    return out


def logical_lines(text: str) -> List[Optional[int]]:
    """The line the compiler reports for each physical line of ``text`` (one per piece of
    ``text.split("\\n")``), its #line directives and GNU linemarkers read as line_facts reads
    them. A directive's own lines are None, and so is each line a directive whose operands are
    not plain leaves unknown, or that the readings with and without trigraphs number apart."""
    n = text.count("\n") + 1
    out: Optional[List[Optional[int]]] = None
    for r in _line_runs(text, None):
        nums: List[Optional[int]] = []
        line, number = 1, 1
        for first, last, num in r.spans + [(n + 1, n, None)]:
            nums += [None if number is None else number + k for k in range(first - line)]
            nums += [None] * (last + 1 - first)
            line, number = last + 1, num
        out = nums if out is None else [a if a == b else None for a, b in zip(out, nums)]
    return out[:n]


def has_line_directive(text: str) -> bool:
    """Whether ``text`` holds a #line directive or a GNU linemarker in any reading line_facts makes."""
    return any(r.spans for r in _line_runs(text, None))


class _Reading(NamedTuple):
    """What one reading of a file (line_facts) says of its #line directives and GNU linemarkers:
    its runs of lines, each the directive's first and last physical lines (0 for the file's first
    run), the number the run's first line takes, whether the run is the file's own, and the
    directive; the directives whose operands are not plain, and those that name a file; the
    reading's physical line count; every directive's first and last physical lines with the
    number the line after it takes (None when not plain); and the first physical line of each
    that lies inside a conditional region."""
    runs: List[tuple]
    unplain: List[dict]
    named: List[dict]
    total: int
    spans: List[Tuple[int, int, Optional[int]]]
    held: List[int]


def _line_runs(text: str, own: Optional[str]) -> Iterator[_Reading]:
    """Each reading of ``text`` (line_facts), as a _Reading. A reading with no directive that may
    renumber is one run of the file's own lines."""
    for s in _readings(text.encode("utf-8")):
        joined, cuts, kept, last = [], [], 0, 0
        for m in _SPLICE.finditer(s):        # where each splice was, to count the lines it joined
            joined.append(s[last:m.start()])
            kept += m.start() - last
            cuts.append(kept)
            last = m.end()
        joined.append(s[last:])
        flat, at = "".join(joined), []
        runs, unplain, named, spans, held = [(0, 0, 1, True, None)], [], [], [], []
        if not _MAY_RENUMBER.search(flat):
            yield _Reading(runs, unplain, named, 0, spans, held)
            continue
        # where each line end starts, found once: a bisect then gives any offset's line
        ends, depth = [m.start() for m in _LINE_END.finditer(flat)], 0
        for words, (pos, end) in zip(_scan_directives(flat, at=at), at):
            head = words[0] if words else ""
            if head in ("if", "ifdef", "ifndef"):
                depth += 1
            elif head == "endif":
                depth = max(depth - 1, 0)
            operands = (words[1:] if head == "line" else words if _NUMBER.fullmatch(head) else None)
            if operands is None:
                continue
            what = {"line": _physical_line(ends, cuts, pos),
                    "directive": (("#" if words[0] == "line" else "# ") + " ".join(words))
                    .encode("latin-1").decode("utf-8", "replace")}
            name = operands[1] if len(operands) > 1 else None
            literal = (_c_string(name[1:-1]) if name is not None and len(name) > 1
                       and name[0] == name[-1] == '"' else None)
            if depth:
                held.append(what["line"])
            last_line = _physical_line(ends, cuts, end)
            if not (operands and _NUMBER.fullmatch(operands[0])) or (name is not None and literal is None):
                unplain.append(what)
                spans.append((what["line"], last_line, None))
                continue
            spans.append((what["line"], last_line, int(operands[0])))
            if literal is not None:
                named.append(dict(what, names=literal.rsplit("/", 1)[-1]))
            # the run begins after the directive's last line, which a splice may put below its first
            runs.append((what["line"], last_line, int(operands[0]),
                         literal.rsplit("/", 1)[-1] == own if literal is not None else runs[-1][3], what))
        yield _Reading(runs, unplain, named, _physical_line(ends, cuts, len(flat)), spans, held)


def _physical_line(ends: List[int], cuts: List[int], pos: int) -> int:
    """The physical line of offset ``pos`` in a text whose line ends start at offsets ``ends`` and
    whose line splices were joined at offsets ``cuts``: each splice joined one line end."""
    return bisect.bisect_left(ends, pos) + bisect.bisect_right(cuts, pos) + 1


def _repeated_run(runs: List[tuple], total: int) -> Optional[dict]:
    """The directive that begins the first run of a file's own lines (line_facts) whose numbers an
    earlier run already took, or None; ``total`` is the file's physical line count. The line map
    that places a row reads no file names and keeps a number's first line, so a number an earlier
    line took under any name, the file's own or another file's, hides the own line that takes it
    again. A later run taking an earlier own line's number hides nothing of the file's."""
    taken = []
    for (_, after, first, own, what), until in zip(runs, [r[0] for r in runs[1:]] + [total + 1]):
        lo, hi = first, first + until - after - 2
        if own and what is not None and lo <= hi and any(a <= hi and lo <= b for a, b in taken):
            return what
        if lo <= hi:
            taken.append((lo, hi))
    return None


def _line_names_a_file(readings: List[List[List[str]]]) -> bool:
    """Whether a #line directive or a GNU linemarker in a file whose directives are ``readings``
    (_directives_of) may name a file. The line table then names that file for the code after it,
    which the check cannot tell from the file's own. Only "#line N" and "# N" with N a plain
    number name none. A #line whose operand is anything else, a macro included, keeps its file
    whole, because what a macro expands to can depend on a paste, a pragma or a definition in any
    file of the build, which no scan of one file can know; and nvcc reads a relative name beside
    the file it is in. The scan errs towards yes, so a directive in an #if 0 block counts too."""
    for directives in readings:
        for words in directives:
            head = words[0] if words else ""
            if head == "line" and not (len(words) == 2 and _NUMBER.fullmatch(words[1])):
                return True
            if _NUMBER.fullmatch(head) and len(words) > 1:
                return True
    return False


def _file_bytes(path: str) -> bytes:
    """A file's bytes for the directive scan; a file that cannot be read reads as a #line that
    names a file."""
    try:
        with open(path, "rb") as fh:
            return fh.read()
    except OSError:
        return b'#line 1 "unreadable"\n'
