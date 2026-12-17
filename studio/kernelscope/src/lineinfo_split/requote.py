"""The source line under a compiler message, put back by the serve.

Every compile of a person's text runs with ``--brief-diagnostics=true`` (nvtools.NO_QUOTED_LINE), so
the compiler prints ``file(line): error: message`` and no source text: its own quote came from the
text it compiled, every header included, and so could show anyone a line of a header that only the
studio's owner may read. :func:`requote` adds one
line under each message it recognises, read from one of two places only. A file of the person's
own gives its line from their own text: for a build and the compile advisor as they posted it, never
the compiled copy, which a pre-pass may have rewritten, and for the preprocessed view's main file as
it is on disk.
A library header gives its line as ``library_source`` would show it, through the same roots and
reader, and a root only the owner reads gives anyone else one line that names the file instead.
Any other file, such as one a ``#line`` names, and any message shape not listed here get nothing.
The added line is indented as the compiler's quote was and is never a message itself, but the
readers that find messages in this text are unanchored (nvtools._ERROR_LINE, webui/livestatus.js
diagOf), so a quoted line that holds ``file(N): error`` reads as one there, as it did when the
compiler quoted it.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Tuple

from . import library_sources

# the front end's (cudafe++ in nvcc, and NVRTC) and gcc's message lines, anchored where they print them.
# A line number has at most nine digits: a #line can give a file any name, one that looks like a
# message with thousands of digits included, which int() refuses.
_FRONT_END = re.compile(r"(\S.*?)\((\d{1,9})\): (?:catastrophic error|error|warning|remark|note)\b")
_GCC = re.compile(r"(\S.*?):(\d{1,9}):\d+: (?:fatal error|error|warning|note):")
# the longest line quoted: one long minified line under every message must not grow a reply by its
# size each time
_LINE_MAX = 400


@dataclass(frozen=True)
class QuoteContext:
    """Which files of a compile are the person's own, and who reads its messages."""
    #: the person's files as they posted them, by their path below a tree
    posted: Mapping[str, str]
    #: the directories the compile read those files under; a last part ending in "*" stands for
    #: every name that begins with the rest (a build's proof links)
    trees: Tuple[str, ...]
    #: the workspace whose settings name the roots only the owner reads
    data_dir: Optional[str]
    #: a person's workspace, not the owner's (the serve's ``cfg.private_workspace``)
    private: bool


def for_reader(cfg, posted: Mapping[str, object], trees) -> QuoteContext:
    """The context for whoever the serve's ``cfg`` answers, keeping the posted values that are text."""
    return QuoteContext(posted={rel: t for rel, t in posted.items() if isinstance(t, str)},
                        trees=tuple(trees), data_dir=cfg.data_dir,
                        private=getattr(cfg, "private_workspace", False))


def requote(text: str, ctx: QuoteContext) -> str:
    """``text`` with one quoted line under each message that names a line of the person's own
    files or of a library header (see the module's docstring)."""
    own, label, hidden = _own_files(ctx), None, None
    lines: Dict[object, Optional[List[str]]] = {}
    out: List[str] = []
    for ln in (text or "").split("\n"):
        out.append(ln)
        front_end = _FRONT_END.match(ln)
        m = front_end or _GCC.match(ln)
        if m is None:
            continue
        path, n, quote = m.group(1), int(m.group(2)), None
        rel = own(path)
        if rel is not None:
            quote = _line(lines, rel, lambda: ctx.posted[rel], n)
        elif front_end is not None and os.path.isabs(path):     # gcc's: the person's own files only
            label = label or library_sources.labeller()
            hit = label(path)
            if hit is not None:
                if hidden is None:
                    hidden = library_sources.hidden_from(ctx.data_dir, ctx.private)
                quote = (f"{hit[1]}: {library_sources.owner_only_reason(hit[0])}" if hit[0] in hidden
                         else _line(lines, path, lambda: library_sources.read_at(path), n))
        if quote is not None:
            out.append("  " + quote)
    return "\n".join(out)


def _own_files(ctx: QuoteContext) -> Callable[[str], Optional[str]]:
    """``path -> its posted path`` for a path below one of ``ctx.trees`` that names a posted file,
    else None. Only the text is matched, under each tree's spelling and its real path, so nothing
    is opened."""
    pats = set()
    for tree in ctx.trees:
        head, tail = os.path.split(tree.rstrip(os.sep))
        name = re.escape(tail[:-1]) + "[^/]*" if tail.endswith("*") else re.escape(tail)
        pats.update(re.escape(h) + "/" + name for h in (head, os.path.realpath(head)))
    if not pats or not ctx.posted:
        return lambda path: None
    # the longest first, so a shadow tree inside the kernel's directory wins over that directory
    found = re.compile("(?:%s)/(.+)" % "|".join(sorted(pats, key=len, reverse=True))).fullmatch

    def own(path: str) -> Optional[str]:
        m = found(path)
        rel = os.path.normpath(m.group(1)) if m else None
        return rel if rel in ctx.posted else None
    return own


def _line(lines: Dict[object, Optional[List[str]]], key: object, text: Callable[[], Optional[str]],
          n: int) -> Optional[str]:
    """Line ``n`` of the text ``text()`` gives, read and split once per ``key``, or None."""
    if key not in lines:
        got = text()
        lines[key] = got.split("\n") if isinstance(got, str) else None
    got = lines[key]
    if got is None or not 1 <= n <= len(got):
        return None
    line = got[n - 1].rstrip("\r")
    return line if len(line) <= _LINE_MAX else line[:_LINE_MAX] + " ..."
