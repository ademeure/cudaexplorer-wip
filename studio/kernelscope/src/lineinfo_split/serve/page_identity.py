"""The one identity of a serve's code and web UI, so a page can tell it is talking to another serve.

The page is only ever served by its own serve, and the two ship together. They can still part: a
deploy or a restart swaps the serve's code under a page that stays open, and a change to the web UI
files makes the page on screen older than the files the serve now hands out. In both cases the page
should be reloaded, and it cannot know that unless the serve says what it is.

:func:`identity` is that word. It digests two things: :data:`CODE`, the source of the
``lineinfo_split`` package as it was when this process imported this module (at serve start), and
:func:`webui_token`, the content digest of the web UI's top-level scripts and stylesheets as they
are now. The shell stamps it in a ``<meta name="kg-identity">`` at the end of its head (handler.py
``_maybe_serve_shell``) and ``GET /api/status`` reports it as ``identity``, so a page whose stamp
differs from the status it reads shows a reload bar (webui/panes_base.js ``noteIdentity``).
"""
from __future__ import annotations

import hashlib
import os
import threading
from rsi_core import forksafe
from pathlib import Path

from ..share_store import open_served_file

_PACKAGE = Path(__file__).resolve().parents[1]


def _code_digest() -> str:
    """The package's Python source, read once: every ``.py`` file under ``lineinfo_split``, by its
    path relative to the package and its bytes. A file that cannot be read counts as ``?``."""
    h = hashlib.sha256()
    for d, dirs, files in os.walk(_PACKAGE):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for name in sorted(files):
            if not name.endswith(".py"):
                continue
            p = os.path.join(d, name)
            h.update(os.path.relpath(p, _PACKAGE).encode() + b"\0")
            try:
                with open(p, "rb") as f:
                    h.update(f.read())
            except OSError:
                h.update(b"?")
            h.update(b"\0")
    return h.hexdigest()[:16]


#: the code this serve started with; a file edited after start does not change it
CODE = _code_digest()

# The token is a content digest of every webui js/css file, not the newest mtime: the shell's ?v=
# URLs are immutable for a year, and an rsync that keeps times left an mtime token in place.
# Memoised on every file's (inode, size, mtime_ns, ctime_ns) signature.
TOKEN_MEMO: dict = {}          # webui_dir -> (signature by file name, token)
TOKEN_LOCK = forksafe.fresh(threading.Lock())
# One digest is made at a time, and a request that waited for it takes it from the memo: at a cold start every
# page load at once read and hashed every file (8 MB, 12 s on a busy disk; the front's largest CPU item in run 5
# of the reported case)
TOKEN_MAKE_LOCK = forksafe.fresh(threading.Lock())


def file_signature(st: os.stat_result) -> tuple:
    from ..statkey import from_stat
    return from_stat(st)


def webui_token(webui_dir: str, private_roots=()) -> str:
    """The content digest of ``webui_dir``'s top-level ``.js`` and ``.css`` files, or ``"0"`` when
    the directory cannot be listed."""
    sig = _signature(webui_dir)
    if sig is None:
        return "0"
    with TOKEN_LOCK:
        hit = TOKEN_MEMO.get(webui_dir)
    if hit is not None and hit[0] == sig:
        return hit[1]
    with TOKEN_MAKE_LOCK:
        # looked at again, as the files may have changed while this request waited
        sig = _signature(webui_dir)
        if sig is None:
            return "0"
        with TOKEN_LOCK:
            hit = TOKEN_MEMO.get(webui_dir)
        if hit is not None and hit[0] == sig:
            return hit[1]                       # made while this request waited
        return _make_token(webui_dir, sig, private_roots)


def _signature(webui_dir: str):
    """Each top-level ``.js`` and ``.css`` file's signature by name, or None when the directory cannot be listed."""
    sig = {}
    try:
        with os.scandir(webui_dir) as it:
            for e in it:
                if e.name.endswith((".js", ".css")) and e.is_file():
                    sig[e.name] = file_signature(e.stat())
    except OSError:
        return None
    return sig


def _make_token(webui_dir: str, sig: dict, private_roots) -> str:
    """webui_token's digest of the files ``sig`` names, kept in the memo under that signature."""
    h = hashlib.sha256()
    for name in sorted(sig):
        h.update(name.encode() + b"\0")
        try:
            with open_served_file(os.path.join(webui_dir, name), refuse=private_roots) as f:
                h.update(f.read())
        except OSError:
            h.update(b"?")
        h.update(b"\0")
    token = h.hexdigest()[:16]
    with TOKEN_LOCK:
        TOKEN_MEMO[webui_dir] = (sig, token)
    return token


def identity(webui_dir, private_roots=()) -> str:
    """This serve's code and its web UI files as they are now, as 16 hex digits."""
    token = webui_token(webui_dir, private_roots) if webui_dir else "0"
    return hashlib.sha256(f"{CODE}\0{token}".encode()).hexdigest()[:16]
