"""Where the preprocessor found each file it included, for the person's-own-file ruling.

KernelScope refuses a project file that is not UTF-8 because it decodes, rewrites or stores the
person's own source; a file only nvcc reads loses nothing. So a header under the project that the
compile found only through a header-search directory inside the project (``-I third_party/lib``) is
exempt, and one found beside a file of the person's or through an ``-I`` of the project directory
itself is the person's. This module tells the two apart for one inclusion (:func:`found_in`), from
what a preprocessor said about it: the path it built (the directory it searched, then the name),
the including file, and the directive's own spelling, read from the including file
(:func:`name_at_offset` for libclang's byte offsets, :func:`name_at_line` for a line marker's
lines). When the directive cannot be read, as for ``#include MACRO``, the search is run again for
every directory that could have found the file (:func:`_simulated`).
"""
from __future__ import annotations

import os
import re
from typing import Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple


class Inclusion(NamedTuple):
    """One ``#include`` a compile or a parse followed. ``spelled``: the included file's path as the
    preprocessor built it, the directory it searched followed by the name. ``includer``: the path of
    the file that holds the directive (the file itself, never a ``#line`` name), or None for the
    command line. ``name`` and ``quoted``: the name the directive spelt and whether it was quoted
    (``"x.h"``) or angled (``<x.h>``), both None when the directive could not be read."""
    spelled: str
    includer: Optional[str]
    name: Optional[str] = None
    quoted: Optional[bool] = None


_INCLUDE_HEAD = re.compile(rb"[ \t\f\v]*#[ \t\f\v]*include(?:_next)?\b")
# a line directive in a file's own text: #line N ["FILE"], or the GNU form # N ["FILE"]
_LINE_DIRECTIVE = re.compile(rb'[ \t\f\v]*#[ \t\f\v]*(?:line[ \t\f\v]+)?(\d+)(?:[ \t\f\v]+"((?:[^"\\\n]|\\.)*)")?')


def _header_name(text: bytes, at: int) -> Tuple[Optional[str], Optional[bool]]:
    """The header name that ``text[at:]`` starts with, after blanks and block comments -> ``(name,
    quoted)``, or ``(None, None)`` for a macro, a ``//`` comment or anything else. A name is decoded
    as UTF-8, a byte UTF-8 cannot read kept as a surrogate, as a line marker's path is."""
    i, n = at, len(text)
    while i < n:
        if text[i:i + 1] in b" \t\f\v\n":
            i += 1
        elif text.startswith(b"/*", i):
            j = text.find(b"*/", i + 2)
            if j < 0:
                return None, None
            i = j + 2
        else:
            break
    close = {b'"': b'"', b"<": b">"}.get(text[i:i + 1])
    if close is None:
        return None, None
    j = text.find(close, i + 1)
    if j < 0 or b"\n" in text[i + 1:j]:
        return None, None
    return text[i + 1:j].decode("utf-8", "surrogateescape"), close == b'"'


def name_at_offset(data: bytes, offset: int) -> Tuple[Optional[str], Optional[bool]]:
    """The name of the directive whose header name starts at byte ``offset`` of ``data`` (libclang's
    inclusion offset), or ``(None, None)`` for a macro include."""
    return _header_name(data, offset)


def _newline_outside_comments(text: bytes) -> bool:
    """Does ``text`` hold a line end outside every block comment (so it is more than one directive)?"""
    i = 0
    while True:
        nl, open_ = text.find(b"\n", i), text.find(b"/*", i)
        if nl < 0:
            return False
        if open_ < 0 or nl < open_:
            return True
        close = text.find(b"*/", open_ + 2)
        if close < 0:
            return False
        i = close + 2


def name_at_line(lines: Sequence[bytes], line: int) -> Tuple[Optional[str], Optional[bool]]:
    """The name of the ``#include`` that ends on physical ``line`` (1-based) of a file split into
    ``lines`` -> ``(name, quoted)``, or ``(None, None)`` when no readable directive ends there. A line
    marker that returns to the including file names the line after the whole directive, which a
    backslash or a block comment may carry over several lines, so the directive may start above it:
    lines are joined where a backslash ends one, and a comment counts as a blank."""
    if not 0 < line <= len(lines):
        return None, None
    for start in range(line, max(0, line - 32), -1):
        text = re.sub(rb"\\\r?\n", b"", b"\n".join(lines[start - 1:line]))
        m = _INCLUDE_HEAD.match(text)
        if m is None:
            if start < line and _newline_outside_comments(text):
                return None, None
            continue
        if _newline_outside_comments(text[m.end():]) and start < line:
            return None, None
        return _header_name(text, m.end())
    return None, None


def physical_line(lines: Sequence[bytes], logical: int, renames: Sequence[Tuple[int, str]]) -> Optional[int]:
    """The physical line of ``logical``, a line number as the preprocessor counted it in a file split
    into ``lines``, or None. Without a line directive in the file's own text the two are the same.
    With one, the file's numbering restarts after each directive that took effect: ``renames`` are the
    markers the preprocessor wrote while in this file before the inclusion, ``(line, name)``, and each
    one that a directive of the file's own spells is where that directive took effect (a directive in
    a block the preprocessor skipped writes none, and a marker that only resynchronises the count
    matches none). A wrong match reads another line, whose name the caller holds to the path the
    preprocessor built."""
    directives = []
    for i, text in enumerate(lines):
        m = _LINE_DIRECTIVE.match(text)
        if m is not None:
            name = m.group(2)
            directives.append((i + 1, int(m.group(1)),
                               None if name is None else re.sub(rb"\\(.)", rb"\1", name).decode(
                                   "utf-8", "surrogateescape")))
    if not directives:
        return logical
    phys_start, logical_start, nxt = 1, 1, 0
    for mark_line, mark_name in renames:
        for t in range(nxt, len(directives)):
            at, number, name = directives[t]
            if number == mark_line and (name is None or name == mark_name):
                phys_start, logical_start, nxt = at + 1, number, t + 1
                break
    got = phys_start + (logical - logical_start)
    return got if 0 < got <= len(lines) else None


def search_order(includer: Optional[str], quoted: bool, search_dirs: Sequence[str]) -> List[str]:
    """The directories the preprocessor tries for a name, in order: the including file's own first
    for a quoted name, then the header-search directories."""
    return ([os.path.dirname(includer)] if quoted and includer else []) + list(search_dirs)


def _simulated(real: str, includer: Optional[str], quoted: Optional[bool],
               search_dirs: Sequence[str]) -> Set[str]:
    """Every directory that could have found the file ``real`` for a directive that cannot be read:
    for each searched directory D that holds it, the name would be its path below D, and D counts
    when the preprocessor's own search for that name, in its order, finds this file first. An unknown
    kind (``quoted`` None) tries both orders."""
    found: Set[str] = set()
    for q in ((True, False) if quoted is None else (quoted,)):
        order = [os.path.realpath(d) for d in search_order(includer and os.path.realpath(includer), q,
                                                          search_dirs)]
        for d in dict.fromkeys(order):
            if not real.startswith(d.rstrip(os.sep) + os.sep):
                continue
            rel = real[len(d.rstrip(os.sep)) + 1:]
            first = next((e for e in order if os.path.isfile(os.path.join(e, rel))), None)
            if first is not None and os.path.realpath(os.path.join(first, rel)) == real:
                found.add(first)
    return found


def found_in(inc: Inclusion, search_dirs: Sequence[str]) -> Tuple[Set[str], bool]:
    """The real directories ``inc`` may have been found in -> ``(dirs, simulated)``: the one its path
    names, less the name, when the directive's name was read and that path ends in it, else every
    directory a search for some name could have found it in (:func:`_simulated`, ``simulated`` True;
    empty when none could, which no exemption covers)."""
    name = inc.name
    if name and (inc.spelled == name or inc.spelled.endswith("/" + name)):
        head = inc.spelled[:-len(name)]
        return {os.path.realpath(head or ".")}, False
    return _simulated(os.path.realpath(inc.spelled), inc.includer, inc.quoted, search_dirs), True


def header_search_dirs(values: Iterable[Tuple[str, Optional[str]]]) -> List[str]:
    """The header-search directories of ``(option, value)`` pairs (trace_scan._header_search_values), in
    the order the preprocessor searches them: every ``-I`` and ``--include-path`` first, then every
    ``-isystem`` and ``--system-include``, each value split at commas as nvcc splits it."""
    plain, system = [], []
    for name, value in values:
        if not value or name in ("-include", "--pre-include"):
            continue
        (system if name in ("-isystem", "--system-include") else plain).extend(value.split(","))
    return plain + system
