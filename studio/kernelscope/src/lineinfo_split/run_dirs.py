"""A call's own directory under a shared workdir. A serve's workdir is shared, and two traces
of one kernel once read each other's cubins, so each call works in a locked ``run-*``
directory of its own (:func:`run_dir`), removed after unless the call keeps it. Pruning
removes what no live call holds: dead directories, and kept ones past the newest
:data:`KEPT_RUN_DIRS`. Only directories this code marked are ever touched."""
from __future__ import annotations

import contextlib
import errno
import fcntl
import os
import shutil
import stat
import tempfile
import time
from typing import Optional

RUN_MARK = ".kscope-run"       # names a directory this code made; a live call holds its lock
# when the call that made it kept it: a timestamp orders kept evidence more precisely than mtime
KEPT_MARK = ".kscope-kept"
KEPT_RUN_DIRS = 4
# one prune per base at a time: concurrent partial scans over-retain
PRUNE_LOCK = ".kscope-prune"


def _dead_run_dirs(base: str):
    """The ``run-*`` directories under ``base`` that a call made and no live call holds ->
    ``[(path, fd, kept_ns)]``, each lock taken for the caller to release; ``kept_ns`` None
    where the call kept nothing."""
    found = []
    try:
        entries = list(os.scandir(base))
    except OSError:
        return found
    for entry in entries:
        if not entry.name.startswith("run-"):
            continue
        try:
            if not entry.is_dir(follow_symlinks=False):
                continue
            fd = os.open(os.path.join(entry.path, RUN_MARK),
                         os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except OSError:
            continue
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise OSError(errno.EINVAL, "not a run marker")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            continue
        found.append((entry.path, fd, _kept_ns(entry.path)))
    return found


def _kept_ns(path: str) -> Optional[int]:
    """When the call that made ``path`` kept it, or None if it did not."""
    try:
        fd = os.open(os.path.join(path, KEPT_MARK), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError:
        return None
    try:
        raw = os.read(fd, 64)
        try:
            return int(raw)
        except ValueError:
            return os.fstat(fd).st_mtime_ns
    except OSError:
        return 0
    finally:
        os.close(fd)


def prune_run_dirs(base: str, keep: int = KEPT_RUN_DIRS) -> None:
    """Remove what no call needs from ``base``: dead unkept directories, and kept ones past
    the newest ``keep``; one prune per base at a time. Best effort: a base it cannot lock or
    read is left as it is."""
    try:
        lock = os.open(os.path.join(base, PRUNE_LOCK), os.O_CREAT
                       | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    except OSError:
        return
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        dead = _dead_run_dirs(base)
        spared = {d[0] for d in sorted((d for d in dead if d[2] is not None),
                                       key=lambda d: d[2], reverse=True)[:keep]}
        for path, fd, _ in dead:
            try:
                if path not in spared:
                    shutil.rmtree(path, ignore_errors=True)
            finally:
                os.close(fd)
    except OSError:
        return
    finally:
        os.close(lock)


def _hold_run_dir(path: str) -> Optional[int]:
    """Mark ``path`` as a live call's (locked before the marker is named) -> the fd, or None
    where the filesystem takes no lock (unmarked directories are never pruned)."""
    new = os.path.join(path, RUN_MARK + ".new")
    fd = os.open(new, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_CLOEXEC
                 | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
    except OSError:
        os.close(fd)
        return None
    os.rename(new, os.path.join(path, RUN_MARK))
    return fd


class RunDir:
    """A call's own directory (:func:`run_dir`): set ``keep`` to keep it."""

    def __init__(self, path: str):
        self.path, self.held, self.keep = path, False, False


@contextlib.contextmanager
def run_dir(base: str):
    """A locked ``run-*`` directory under ``base`` for this call alone (a :class:`RunDir`);
    pruning never touches a live one."""
    os.makedirs(base, exist_ok=True)
    prune_run_dirs(base)
    run = RunDir(tempfile.mkdtemp(prefix="run-", dir=base))
    fd = None
    try:
        fd = _hold_run_dir(run.path)
        run.held = fd is not None
        yield run
    finally:
        kept = run.keep and run.held
        try:
            if kept:
                with contextlib.suppress(OSError), open(
                        os.path.join(run.path, KEPT_MARK), "w") as f:
                    f.write(str(time.time_ns()))
            else:
                shutil.rmtree(run.path, ignore_errors=True)
        finally:
            if fd is not None:
                os.close(fd)
        if kept:
            prune_run_dirs(base)
