"""Which user include directories cannot change a toolkit PCH (clang_setup.toolkit_pch).

A trace parses a private copy of its source and passes the copy's directory as ``-I``, so a PCH
keyed on every argument was built anew for every trace. A PCH built without the user's ``-I``
directories (the "lean" arguments) serves such a unit too, when no lookup its preamble makes
could find anything in those directories.

Every lookup a preamble makes is spelled in a file it read, by an ``#include`` family directive
or a ``__has_include`` family probe, or by an ``-include`` argument; and the files it reads are
the ones its lookups found. A directory takes part in a lookup of a relative name only when it
holds that name's first component, or, for a name with a ``..`` component, the whole name. So
when no stripped directory holds any of them, each lookup finds what it found without those
directories, the preamble reads the same files and expands the same macros, and the PCH is the
one the full arguments would build. :func:`scan` records those names when a PCH is built, and
answers "opaque" whenever it cannot be sure it saw every spelling: a name spelled by a macro, a
raw string literal, an unreadable file, a pragma that renames or looks up a header."""
from __future__ import annotations

import os
import re
from typing import Iterable, List, Optional

SCHEMA = "lineinfo_split/pch-names@1"

# a line splice: removed before anything else is read (translation phase 2)
_SPLICE_RE = re.compile(r"\\[ \t\f\v]*(?:\r\n|\n\r|\r|\n)")
# clang ends a line at a lone carriage return too, which ends a // comment and a directive
_NEWLINE_RE = re.compile(r"\r\n?")
# comments, literals and numbers, the only places where '#', '"', "'" or '/' do not mean what
# they seem; a number may hold digit separators, which are not character literals
_LEX_RE = re.compile(r"""
    (?P<lc>//[^\n]*)
  | (?P<bc>/\*.*?(?:\*/|\Z))
  | (?P<raw>(?<![A-Za-z0-9_$])(?:u8|u|U|L)?R")
  | (?P<str>"(?:[^"\\\n]|\\.)*(?:"|$))
  | (?P<chr>'(?:[^'\\\n]|\\.)*(?:'|$))
  | (?P<num>(?<![A-Za-z0-9_$])\.?[0-9](?:[eEpP][+-]|'(?=[0-9A-Za-z_])|[0-9A-Za-z_.])*)
""", re.S | re.M | re.X)
# In the text pass 1 leaves, a comment or character literal is \x01 and a string literal is
# "\x00<n>\x00". Neither byte can be part of a header name, so a name that holds one was cut up
# by something pass 1 read as a comment or literal, where clang reads a header name: opaque.
_WS = r"[ \t\v\f\x01]"       # clang's horizontal whitespace, and pass 1's blanks
# A directive is matched wherever it stands, not only at the start of a line: a false match only
# adds a name or makes the scan opaque, and never hides one.
_DIRECTIVE_RE = re.compile(
    r"(?:#|%:)" + _WS + r"*(?:include_next|include|import|embed)(?![A-Za-z0-9_$])" + _WS + "*")
_PROBE_RE = re.compile(r"(?<![A-Za-z0-9_$])(?:__has_include_next|__has_include|__has_embed)"
                       r"(?![A-Za-z0-9_$])" + _WS + "*")
_HEADER_RE = re.compile(r'<([^>\n]*)>|"\x00(\d+)\x00"')
# where a probe's name is only tested for being a macro (#ifdef __has_include, defined(...))
_PROBE_TESTED_RE = re.compile(
    r"(?:defined" + _WS + r"*\(?|(?:#|%:)" + _WS + r"*(?:ifdef|ifndef|elifdef|elifndef))"
    + _WS + r"*\Z")
# pragmas that rename a header or look one up (clang's #pragma include_alias, GCC dependency)
_PRAGMA_LOOKUP_RE = re.compile(r"(?<![A-Za-z0-9_$])(?:include_alias|dependency)(?![A-Za-z0-9_$])")


class _Opaque(Exception):
    pass


class _Names:
    def __init__(self) -> None:
        self.first: set = set()
        self.dotdot: set = set()

    def add(self, name: str) -> None:
        """Record what a lookup of ``name`` needs a directory to hold. A backslash is a
        separator to clang under -fms-extensions and a plain character otherwise, so a name
        that holds one is recorded both ways."""
        if not name or "\x00" in name or "\x01" in name:
            raise _Opaque(f"an unreadable header name {name!r}")
        for form in {name, name.replace("\\", "/")}:
            if form.startswith("/"):
                continue                 # an absolute name searches no directory
            parts = [p for p in form.split("/") if p not in ("", ".")]
            if not parts:
                raise _Opaque(f"a header name with no file {name!r}")
            self.first.add(parts[0])
            if ".." in parts:
                self.dotdot.add(form)


def _strip(text: str):
    """Pass 1: the text with comments and character literals blanked and each string literal
    replaced by a numbered placeholder, and the string literals' bodies."""
    out: List[str] = []
    strings: List[Optional[str]] = []
    at = 0
    for m in _LEX_RE.finditer(text):
        kind = m.lastgroup
        if kind == "raw":
            raise _Opaque("a raw string literal")
        out.append(text[at:m.start()])
        at = m.end()
        if kind == "str":
            body = m.group()
            strings.append(body[1:-1] if len(body) > 1 and body.endswith('"') else None)
            out.append('"\x00%d\x00"' % (len(strings) - 1))
        elif kind == "num":
            out.append(m.group())        # verbatim: a header name may hold one (<sm_90.h>)
        else:
            out.append("\x01")
    out.append(text[at:])
    return "".join(out), strings


def _header_at(code: str, strings, at: int) -> str:
    m = _HEADER_RE.match(code, at)
    if m is None:
        raise _Opaque("a header name that is neither <...> nor \"...\" (a macro)")
    if m.group(1) is not None:
        return m.group(1)
    body = strings[int(m.group(2))]
    if body is None or "\\" in body:
        raise _Opaque("a quoted header name with an escape or no end")
    return body


def scan_text(text: str, names: _Names) -> None:
    """Add the names ``text`` spells; raise :class:`_Opaque` when unsure of one."""
    code, strings = _strip(_NEWLINE_RE.sub("\n", _SPLICE_RE.sub("", text)))
    if _PRAGMA_LOOKUP_RE.search(code) or any(
            s is not None and _PRAGMA_LOOKUP_RE.search(s) for s in strings):
        raise _Opaque("a pragma that may rename or look up a header")
    for m in _DIRECTIVE_RE.finditer(code):
        names.add(_header_at(code, strings, m.end()))
    for m in _PROBE_RE.finditer(code):
        if code.startswith("(", m.end()):
            at = m.end() + 1
            while at < len(code) and code[at] in " \t\v\f\x01":
                at += 1
            names.add(_header_at(code, strings, at))
            continue
        line = code[code.rfind("\n", 0, m.start()) + 1:m.start()]
        if not _PROBE_TESTED_RE.search(line):
            raise _Opaque("a __has_include family name used other than as a probe")


def scan(paths: Iterable[str], spellings: Iterable[str] = (),
         opaque: Optional[str] = None) -> dict:
    """The sidecar of a PCH whose preamble read ``paths`` and looked up ``spellings`` from its
    arguments: the first components and ``..`` names its lookups spell, or why that is not known
    (``opaque``, also when the caller already knows a reason)."""
    names = _Names()
    try:
        if opaque:
            raise _Opaque(opaque)
        for s in spellings:
            names.add(s)
        for p in sorted(set(paths)):
            try:
                with open(p, "rb") as f:
                    data = f.read()
            except OSError as e:
                raise _Opaque(f"cannot read {p}: {e.strerror}")
            scan_text(data.decode("utf-8", "surrogateescape"), names)
    except _Opaque as e:
        return {"schema": SCHEMA, "opaque": str(e), "first": [], "dotdot": []}
    return {"schema": SCHEMA, "opaque": None, "first": sorted(names.first),
            "dotdot": sorted(names.dotdot)}


#: the language standards in which clang never reads trigraphs by default: the GNU modes, C23
#: and later, C++17 and later. Any other standard (an ISO C before C23, a C++ before C++17, or a
#: name this list does not know) may enable them.
_NO_TRIGRAPH_STD_RE = re.compile(
    r"gnu.*|c\+\+(?:17|1z|20|2a|23|2b|26|2c)|c(?:23|2x|2y)|iso9899:(?:2023|2024)")
def trigraphs_possible(args) -> bool:
    """Might clang read trigraphs (``??=`` for ``#``) under ``args``? Read as clang's driver
    reads them (Options.td): ``-std=`` and ``--std=`` joined, ``--std`` separate, ``-ansi`` and
    ``--ansi``, and any option that names trigraphs (``-trigraphs``, ``--trigraphs``,
    ``-ftrigraphs``, even ``-fno-trigraphs``, whose order the scan does not weigh). Another
    option spelled ``-std...`` or ``--std...`` (but ``-stdlib``) is a yes too."""
    args = list(args)
    for i, a in enumerate(args):
        if "trigraph" in a.lower() or a in ("-ansi", "--ansi"):
            return True
        if a in ("-std", "--std"):
            value = args[i + 1] if i + 1 < len(args) else ""
        elif a.startswith(("-std=", "--std=")):
            value = a.split("=", 1)[1]
        elif a.startswith(("-std", "--std")) and not a.startswith(("-stdlib", "--stdlib")):
            return True
        else:
            continue
        if not _NO_TRIGRAPH_STD_RE.fullmatch(value):
            return True
    return False


def blind(d: str, first_folded: frozenset, dotdot) -> bool:
    """Can directory ``d`` take part in none of the lookups a sidecar lists? ``first_folded`` are
    its first components case-folded, so that a case-insensitive file system errs towards "not
    blind". A missing directory holds nothing, as clang skips it; any other error is a no."""
    try:
        entries = os.listdir(d)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    if any(e.casefold() in first_folded for e in entries):
        return False
    return not any(os.path.lexists(os.path.join(d, s)) for s in dotdot)
