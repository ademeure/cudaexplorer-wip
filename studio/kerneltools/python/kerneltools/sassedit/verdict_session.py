"""Bound the proofs a serve owner's verdict directory holds to the owner's byte budget.

Negative facts cannot be evicted independently: losing one could make an older
positive record valid again. A full store therefore fails closed as a whole
until the owner's directory is deleted with its kernel.

Walking the whole store on every write cost each inline SASS press about 10 ms on a store of 900 files, and
more as a session grows it toward MAX_FILES. So a process walks a store once, at its first write there,
and then keeps the store's size in ``.bound``. That is an upper bound, because every write passes through
:func:`room` and adds at most its own bytes and one file, and the walk runs again whenever the bound would
pass the budget, so the store fills at the write a walk would refuse. ``.bound`` is a ledger the store's
only writer keeps under its lock, not a cache of the walk. It names the directory it was measured in, so a
copy elsewhere is walked again, and a write that bypassed it (a release from before it, during a rollback)
is counted at the next process's first walk. Which stores this process walked is kept in ``_WALKED``, a
few hundred paths at most, and a forked child starts with none, so an older release writing after the fork
is counted at the child's first write too. A store dropped from there is only walked again.
"""
from __future__ import annotations

import contextlib
import errno
import fcntl
import os
from pathlib import Path

from rsi_core import forksafe, serve_mode
from rsi_core.io import atomic_write_bytes

MAX_BYTES = 32 << 20
MAX_FILES = 16384
BOUND = ".bound"
# how many walked stores a process remembers (a keep-nothing request's store is new each time)
WALKED_MAX = 256
# store path -> True once this process walked it and wrote its bound, so it may trust that bound. A forked
# child trusts no bound its parent walked: an older release may write after the fork
_WALKED: dict = forksafe.fresh({})


def _read_bound(p: Path, st):
    """The (bytes, files) the bound file holds, or None when it is missing, unreadable or names another
    directory than ``st``."""
    try:
        total, count, dev, ino = (int(x) for x in (p / BOUND).read_bytes().split())
    except (OSError, ValueError):
        return None
    return (total, count) if (dev, ino) == (st.st_dev, st.st_ino) else None


def _measure(root: str):
    """The exact (bytes, files) under ``root``, leaving out the bound file."""
    total = count = 0
    bound = os.path.join(root, BOUND)
    for directory, _dirs, names in os.walk(root, followlinks=False):
        for name in names:
            path = os.path.join(directory, name)
            if path != bound:
                total += os.stat(path, follow_symlinks=False).st_size
                count += 1
    return total, count


@contextlib.contextmanager
def room(root, incoming):
    p = Path(root)
    p.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (p / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (p / ".full").exists():
            raise OSError(errno.ENOSPC, "the session's verification store is full")
        # the owner's byte budget, or 0 outside a local_memo_scope
        limit = min(MAX_BYTES, (serve_mode.local_memo_owner() or (None, 0))[1] // 8)
        st = os.stat(p)
        held = _read_bound(p, st) if str(p) in _WALKED else None
        measured = held is None or held[0] + incoming > limit or held[1] + 1 > MAX_FILES
        if measured:
            held = _measure(str(p))
        total, count = held[0] + incoming, held[1] + 1
        if total > limit or count > MAX_FILES:
            (p / ".full").touch(mode=0o600)
            raise OSError(errno.ENOSPC, "the session's verification store is full")
        # Before the write, so a write that fails or dies leaves the bound above the store. Its temporary file
        # sits beside the store, so a writer killed here leaves nothing inside it uncounted.
        atomic_write_bytes(p / BOUND, b"%d %d %d %d\n" % (total, count, st.st_dev, st.st_ino),
                           fsync=False, create_mode=0o600, tmp_dir=p.parent)
        if measured:
            # only once the bound holds the walk: a bound left stale by a failed write is never trusted
            from kerneltools.sassedit.session import memo_put
            memo_put(_WALKED, str(p), True, cap=WALKED_MAX)
        yield
