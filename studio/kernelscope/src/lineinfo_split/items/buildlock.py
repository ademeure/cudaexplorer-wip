"""The interprocess build lock: one exclusive flock per ``(data dir, name)``, the kernel's write lock.

op_lock serializes ops within one server only. A build clears and rewrites ``<workdir>/<name>/``,
so without this a second server could overwrite the sources between this build's hashing and its
compile, and the memo would pin the other server's code under this build's key. The lock file
lives in the data dir (items.heads.kernel_lock_path): a workdir belongs to one data dir, so it also
serializes two servers that share the workdir, and a CLI writing into a serve's data dir from a
workdir of its own takes the serve's lock.
"""
from __future__ import annotations

import contextlib
import fcntl
import threading

from .. import stages


class BuildLockHandle:
    """What :func:`build_lock` yields: whether it is busy, and a way to defer the unlock.

    The compile-error fast path answers while the cancelled background build still owns
    ``<workdir>/<name>/``; the flock is the only thing a second server sharing the workdir can see,
    so it must outlive the build, not the request.
    """

    def __init__(self, fh=None, locked: bool = False):
        self.busy = False             # a non-blocking take found another holder
        self._fh, self._locked = fh, locked
        self._deferred = False
        self._mu = threading.Lock()   # guards the three fields below
        self._released = False
        self._holds = 0
        self._pending = False         # a deferred release waiting on holds

    def release(self) -> None:
        with self._mu:
            if self._released or self._fh is None:
                return
            self._released = True
        if self._locked:
            with contextlib.suppress(OSError):
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        with contextlib.suppress(OSError):
            self._fh.close()

    def defer_unlock(self):
        self._deferred = True

        def release():
            with self._mu:
                if self._holds:
                    self._pending = True
                    return
            self.release()
        return release

    def hold(self) -> bool:
        """Keep the lock past a deferred release until :meth:`unhold`; False once already released."""
        with self._mu:
            if self._released:
                return False
            self._holds += 1
            return True

    def unhold(self) -> None:
        with self._mu:
            self._holds -= 1
            go = self._holds == 0 and self._pending
            self._pending = self._pending and not go
        if go:
            self.release()


@contextlib.contextmanager
def build_lock(data_dir: str, name: str, *, blocking: bool = True):
    """Exclusive interprocess flock for one ``(data dir, name)`` build: the kernel's write lock
    (items.heads.kernel_lock_path), which every writer of the kernel takes, so it is re-entrant
    within a thread: a nested take yields a handle that releases nothing. The kernel's family hold
    (items.family.ensure) is taken first, as the lock order says.

    A lock that cannot be opened or flocked refuses before any build can write.
    Scope is one op: a phased build's stale commit is closed by the upgrade's token check instead.
    ``blocking=False`` yields ``busy`` instead of waiting.
    """
    from .. import items
    path = items.heads.kernel_lock_path(data_dir, name)
    with items.heads.kernel_lock_reused(path) as held:
        if held is not None:
            yield BuildLockHandle()
            return
    with items.family.ensure(data_dir, name, what="a build"):
        # its own span, so a queued minute reads as a queue
        with stages.span("lock"):
            fh, state = items.heads.kernel_flock(path, blocking)
        if state == "busy":
            handle = BuildLockHandle()
            handle.busy = True
            yield handle
            return
        handle = BuildLockHandle(fh, locked=True)
        try:
            with items.heads.kernel_lock_hold(path):
                yield handle
        finally:
            if not handle._deferred:
                handle.release()
