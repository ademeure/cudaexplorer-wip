"""One scratch directory per test run ($TMPDIR/rsi-test-runs-<uid>/<pid>-<start>-*), named in ENV so
xdist workers, nested sessions and subprocesses share it, removed when the outermost process exits
and reclaimed by the next run after a SIGKILL. An explicit ENV is used as is."""
from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile

from rsi_core import pidreclaim

#: the variable that names the run's directory; children inherit it
ENV = "RSI_TEST_RUN_DIR"
_PURPOSE = "rsi-test-runs"
_NAME = pidreclaim.NAME
# the pid-and-start-time judgement lives in rsi_core.pidreclaim
_start = pidreclaim.start_time
_alive = pidreclaim.alive
_own_dir = pidreclaim.own_dir


def _parent():
    return pidreclaim.parent(_PURPOSE)


def reclaim(parent=None) -> list:
    """Remove this user's run directories whose creator has exited; return their paths."""
    return pidreclaim.reclaim(parent or _parent())


def _remove_at_exit(path: str, owner: int) -> None:
    # a forked child inherits this handler; only the creator removes
    if os.getpid() != owner:
        return
    # exit handlers run last-in first-out: when multiprocessing was imported
    # first, its join of the non-daemon children still running comes AFTER
    # this one, so join them here, before their directory goes
    mp = sys.modules.get("multiprocessing")
    if mp is not None:
        try:
            for child in mp.active_children():
                if not child.daemon:
                    child.join()
        except Exception:       # noqa: BLE001 - never fail the exit over it
            pass
    shutil.rmtree(path, ignore_errors=True)


def run_dir() -> str:
    """The run's scratch directory: ENV when set (made again if gone), else a new one this process
    removes at exit."""
    have = os.environ.get(ENV)
    if have:
        os.makedirs(have, exist_ok=True)
        return have
    pid = os.getpid()
    # no private parent: a flat directory, still removed at exit (a
    # SIGKILLed run leaks this one; the parent is the normal case)
    path = pidreclaim.make(_PURPOSE, flat_prefix=f"rsi-test-run-{pid}-")
    os.environ[ENV] = path
    atexit.register(_remove_at_exit, path, pid)
    return path


def subdir(name: str, *, per_process: bool = False) -> str:
    """``<run dir>/<name>`` (``<name>-<pid>`` with per_process), made if missing."""
    path = os.path.join(run_dir(), f"{name}-{os.getpid()}" if per_process else name)
    os.makedirs(path, exist_ok=True)
    return path


def mkdtemp(prefix: str) -> str:
    """A fresh directory inside the run's, gone when the run's is."""
    return tempfile.mkdtemp(prefix=prefix, dir=run_dir())
