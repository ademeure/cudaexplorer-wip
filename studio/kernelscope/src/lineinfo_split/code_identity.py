"""Which code made a persisted entry.

KernelScope's persisted caches that store values computed by Python (the product memo, the ktime
build, attempt and SASS trace memos, the pristine cache, the kept ``sass_pipe`` answers and the
launch memo) each record the code of the process that made an entry, through
``rsi_core.identity.code(entry=False)`` (:func:`code_of` says why the entry script is left out):
:func:`record` keeps that code's map beside the cache, in ``<cache dir>/_code``, and returns its
sha for the entry to hold, and :func:`holds` says on a hit whether the code that made the entry is
the code this process would make it with. The sha is never part of a key, because two processes
with the same code may have loaded different modules.

While the code is unknown (a module's file changed after the process started, which happens in a
dev checkout edited under a running serve), :func:`record` returns None and :func:`holds` is
False, so such a process keeps and serves nothing on disk. A memory-only memo needs none of this,
since the code cannot change under a running process.
"""
from __future__ import annotations

import contextlib
import os
import threading
from typing import Dict, Optional

from rsi_core import forksafe, identity

from . import request_memo

DIRNAME = "_code"
#: code maps kept per cache (one per module set that wrote an entry, 40-60 KB each); an entry whose
#: map was pruned is a miss in another process, never a stale hit
KEEP_MAPS = 32


def code_of() -> Optional[identity.Code]:
    """The code this process loaded, the script it was started with left out. Every cache here
    holds values that lineinfo_split and the modules it imports compute, never the entry script
    (the ``lineinfo-split`` console script, a serve's launcher, a test runner), so a serve, a
    command and a worker share entries. A module run with -m is the entry too and is left out, so a
    process that runs one imports it under its own name as well when its values depend on it
    (the starting kernels' bake: serve/starting_bake.py:main). identity.code also leaves out
    multiprocessing's ``__mp_main__``, only another name for ``__main__``. Tests replace this name
    to stand in other code."""
    return identity.code(entry=False)


_LOCK = forksafe.fresh(threading.Lock())    # guards _MAPS
_MAPS: Dict[str, identity.CodeMaps] = forksafe.fresh({})


def _maps(cache_dir: str) -> identity.CodeMaps:
    root = os.path.join(os.fspath(cache_dir), DIRNAME)
    with _LOCK:
        got = _MAPS.get(root)
        if got is None:
            # the lambda reads code_of when called, so a test's stand-in reaches every cache
            got = _MAPS[root] = identity.CodeMaps(root, code_of=lambda: code_of())
        return got


def record(cache_dir: str) -> Optional[str]:
    """The sha naming this process's code, its map kept in ``cache_dir``; None when the code is
    unknown or its map cannot be written, and then nothing may be stored."""
    c = code_of()
    if c is None:
        return None
    maps = _maps(cache_dir)
    path = os.path.join(maps.root, c.sha + ".json")
    new = not os.path.exists(path)
    try:
        maps.save(c)
    except OSError:
        return None
    if new:
        _prune(maps.root, c.sha)
    else:
        with contextlib.suppress(OSError):
            os.utime(path)              # the newest used is the last pruned
    return c.sha


def holds(cache_dir: str, sha) -> bool:
    """Whether an entry recorded as ``sha`` was made by the code this process would make it with.
    A map that held is checked once per request (request_memo), not once per entry: a map another
    kind of process saved names hundreds of modules this one never loaded, each checked by its
    file (4 ms an entry)."""
    if not isinstance(sha, str):
        return False
    maps = _maps(cache_dir)
    seen = request_memo.memo("code_maps")
    if seen is not None and (maps.root, sha) in seen:
        return True
    ok = maps.holds(sha)
    if ok and seen is not None:
        seen[(maps.root, sha)] = True
    return ok


def known() -> bool:
    """Whether this process can say which code it runs (else its persisted caches keep nothing)."""
    return code_of() is not None


def _prune(root: str, keep_sha: str) -> None:
    try:
        rows = []
        with os.scandir(root) as it:
            for e in it:
                if e.name.endswith(".json") and e.name != keep_sha + ".json":
                    with contextlib.suppress(OSError):
                        rows.append((e.stat().st_mtime_ns, e.path))
    except OSError:
        return
    rows.sort()
    for _mt, path in rows[:max(0, len(rows) - (KEEP_MAPS - 1))]:
        with contextlib.suppress(OSError):
            os.unlink(path)
