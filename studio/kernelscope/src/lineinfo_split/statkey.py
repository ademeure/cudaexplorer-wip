"""The stat identity of a file's bytes (moved here from serve/validate.py, which re-exports
it as ``_stat_key``)."""
from __future__ import annotations

import os


def from_stat(st) -> tuple:
    """The stat identity tuple from an ``os.stat_result``."""
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def inode_key(st) -> tuple:
    """The ``(st_dev, st_ino)`` identity of an ``os.stat_result``."""
    return (st.st_dev, st.st_ino)


def stat_tag(st) -> str:
    """String tag of ``from_stat(st)``."""
    return f"{st.st_dev}:{st.st_ino}:{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}"


def stat_key(path: str):
    """The stat identity of a file's bytes, or None when unstattable.

    Shared by ``versions.py`` and ``serve/buildmemo.py``, which are only correct
    if they key the same way; it lives outside serve/ so that versions.py, and the
    plan reader through it, need no serve. ``ctime_ns`` matters: a rewrite can restore mtime
    but not ctime.
    """
    try:
        st = os.stat(path)
    except OSError:
        return None
    return from_stat(st)


def still(path: str, key) -> bool:
    """Whether ``path`` still has the stat key ``key`` taken before it was read, so what was read
    may be kept under that key: a file rewritten during the read is not kept as either version."""
    return key is not None and stat_key(path) == key
