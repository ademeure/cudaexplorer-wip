"""The names each library header declares, so Go to Definition can find which header a name the
person's own files do not declare comes from (serve/library_ops.py, ``library_symbol``).

A short, dumb tokenizer: it only shortlists the headers worth the page's own declarations scan
(webui/srcide.js), which decides. A name counts as a type-like declaration when it follows
``#define``, ``struct``, ``class``, ``union``, ``enum``, ``namespace`` (past attributes and
attribute macros such as ``_CCCL_TYPE_VISIBILITY_DEFAULT``), ``using ... =`` or ends a
``typedef``, and as a function-like one when ``(`` follows it outside any function's body.

A header is tokenized only when the name asked for occurs in its text at all, so the first ask reads
each header the build read (checking its sha256) and scans only the few that hold the name. Both are
pure functions of the header's bytes, so the process keeps a scan, and the text of a header not yet
scanned (up to ``_TEXT_MAX_BYTES``), by the header's sha256: a later ask reads no file.
"""
from __future__ import annotations

import re
import threading
from collections import OrderedDict
from typing import Dict, Optional

from rsi_core import forksafe

from . import library_sources

#: what a name is in a header: declared as a type, macro, alias or namespace, or as a function
TYPE, FUNCTION = 0, 1
#: scanned headers kept in the process, by sha256 (a CUB build reads about 500 headers)
_MEMO_MAX = 4096
#: the text of headers not yet scanned kept in the process, in bytes (a CUB build's are about 6 MB)
_TEXT_MAX_BYTES = 32 << 20

_NOISE = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'', re.S)
_DEFINE = re.compile(r'^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)', re.M)
_DIRECTIVE = re.compile(r'^[ \t]*#(?:[^\n\\]|\\.)*', re.M | re.S)
# between the keyword and the name: [[...]], alignas(...), __attribute__((...)) and the like, and an
# all-capitals macro with an underscore, such as _CCCL_TYPE_VISIBILITY_DEFAULT or CUB_DEPRECATED. A
# word attribute is a whole word, so a name (struct SM90_TMA_LOAD, struct __half) is never cut in two.
_TAG = re.compile(r'\b(?:struct|class|union|enum(?:\s+(?:class|struct))?|namespace)\s+'
                  r'(?:(?:\[\[[^\]]*\]\]|alignas\s*\([^()]*\)|'
                  r'(?:__\w+|_*[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)\b(?:\s*\([^()]*\))?)\s*)*([A-Za-z_]\w*)')
_USING = re.compile(r'\busing\s+([A-Za-z_]\w*)\s*=')
_TYPEDEF = re.compile(r'\btypedef\b[^;{}]*?([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*;')
_TOKEN = re.compile(r'([A-Za-z_]\w*)\s*\(|[{}]|\)')
_BODY_AFTER = re.compile(r'\)\s*(?:(?:const|volatile|noexcept(?:\s*\([^()]*\))?|override|final|mutable|'
                         r'->\s*[\w:<>,\s*&]+)\s*)*$')
_KEYWORDS = frozenset("if for while switch return sizeof alignof decltype static_assert catch throw "
                      "new delete operator defined requires noexcept alignas typeid".split())


def names_in(text: str) -> Dict[str, int]:
    """``{name: TYPE or FUNCTION}`` of what ``text`` declares, TYPE winning."""
    out: Dict[str, int] = {}
    for m in _DEFINE.finditer(text):
        out[m.group(1)] = TYPE
    code = _DIRECTIVE.sub(" ", _NOISE.sub(" ", text))
    for pattern in (_TAG, _USING, _TYPEDEF):
        for m in pattern.finditer(code):
            out[m.group(1)] = TYPE
    bodies, last_close = [], -1        # bodies: one flag per open brace, a function's body or not
    for m in _TOKEN.finditer(code):
        tok = m.group(0)
        if tok == ")":
            last_close = m.start()
        elif tok == "{":
            bodies.append(last_close >= 0 and bool(_BODY_AFTER.search(code, last_close, m.start())))
        elif tok == "}":
            if bodies:
                bodies.pop()
        elif not any(bodies):
            name = m.group(1)
            before = code[max(0, m.start() - 2):m.start()]
            if name not in _KEYWORDS and not before.endswith((".", "->")):
                out.setdefault(name, FUNCTION)
    return out


_MEMO: Dict[str, Dict[str, int]] = forksafe.fresh({})
_TEXT: "OrderedDict[str, str]" = forksafe.fresh(OrderedDict())
_TEXT_BYTES: Dict[str, int] = forksafe.fresh({})      # "n": the length of the texts in _TEXT
_LOCK = forksafe.fresh(threading.Lock())


def _text(root: str, label: str, sha256: str) -> Optional[str]:
    """The header's text while it has ``sha256`` (library_sources.read), kept by its hash."""
    with _LOCK:
        text = _TEXT.get(sha256)
        if text is not None:
            _TEXT.move_to_end(sha256)
            return text
    text, _why = library_sources.read(root, label, sha256)
    if text is not None:
        with _LOCK:
            if sha256 not in _TEXT:
                _TEXT[sha256] = text
                _TEXT_BYTES["n"] = _TEXT_BYTES.get("n", 0) + len(text)
            while _TEXT and _TEXT_BYTES["n"] > _TEXT_MAX_BYTES:
                _TEXT_BYTES["n"] -= len(_TEXT.popitem(last=False)[1])
    return text


def names_with(root: str, label: str, sha256: str, symbol: str) -> Optional[Dict[str, int]]:
    """:func:`names_in` of the library header ``label`` under ``root``, or None when its text does
    not hold ``symbol`` at all or it no longer has ``sha256`` (library_sources.read). A scanned
    header is kept in the process, and then answers for any name."""
    with _LOCK:
        hit = _MEMO.get(sha256)
    if hit is not None:
        return hit
    text = _text(root, label, sha256)
    if text is None or symbol not in text:
        return None
    got = names_in(text)
    with _LOCK:
        if len(_MEMO) >= _MEMO_MAX:
            _MEMO.pop(next(iter(_MEMO)))
        _MEMO[sha256] = got
        _TEXT_BYTES["n"] = _TEXT_BYTES.get("n", 0) - len(_TEXT.pop(sha256, ""))   # the scan answers for it now
    return got
