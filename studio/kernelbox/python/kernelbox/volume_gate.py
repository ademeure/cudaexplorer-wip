"""One gate between a container's task-store reloads and commits and its file I/O on the mount
.

Modal's ``Volume.reload()`` (modal 1.5.5, Volume v1) takes the mount away for as long as it runs,
so a file that another thread was creating, renaming, stat'ing or reading in that time is missing
(ENOENT). It keeps a closed file this container has not committed. On dev kg-speed-h on
2026-11-12 a reload took 0.9 to 1.9 s, and with reloads beside them 141 of 160 staged publishes
and 10 of 12 reads of a committed file failed. ``Volume.commit()`` reloads the mount too, unless
the service answers ``skip_reload``. It did answer so there (no ENOENT beside 10 commits while
another container committed 17 times, and none of that container's files came in), but that is
the service's choice, so a commit is kept apart from file I/O in the same way as a reload.

So a thread does its file I/O on the mount inside ``GATE.inside()``, and a reload or a commit
goes through ``GATE.reload(fn)`` or ``GATE.commit(fn)``, which run ``fn`` only while nobody is
inside and let nobody in until it ends. A caller is served by the first run of its kind that
starts after it asked, so the requests that wait at once share one reload, and the writes made
before a commit starts share that commit. A thread that comes to the gate waits for at most the
one run in flight or queued when it came, and goes in before the next run starts, so
back-to-back runs cannot starve file I/O; a queued run holds back the threads that come after
it, so file I/O cannot starve a run. Both waits are bounded and end in :class:`VolumeBusy`,
whose message names it. ``inside()`` is re-entrant per thread, and a thread inside must not
reload or commit: it leaves the gate first. Hold the gate for file work only, never across a
network call, a sleep or a sweep's commit. Where nothing reloads or commits through the gate (a
GPU container, a local server) ``inside()`` never waits."""
from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections import Counter

#: How long a thread waits to get inside, and a reload or a commit for its run to end.
WAIT_S = 30.0


class VolumeBusy(RuntimeError):
    """The gate could not be passed within its bound: nothing on the mount was touched."""


class VolumeGate:
    def __init__(self, wait_s: float = WAIT_S):
        self._cv = threading.Condition()
        self._inside = 0              # threads inside (each counted once, however deep)
        self._entering = Counter()    # threads waiting to get inside, by the run count they came at
        self._running = None          # the kind of the run in flight, else None
        self._ended = 0               # runs ended, of any kind
        self._waiting = {"reload": 0, "commit": 0}   # callers waiting for a run not started yet
        self._started = {"reload": 0, "commit": 0}   # runs started, per kind (they end in order)
        self._errors = {"reload": {}, "commit": {}}  # recent run number -> the exception it raised
        self._depth = threading.local()
        self._wait_s = wait_s

    def _queued(self) -> bool:
        return any(self._waiting.values())

    def _may_enter(self, came: int) -> bool:
        """Held back by a run in flight, or by a queued one until a run has ended since it came."""
        return self._running is None and (not self._queued() or self._ended > came)

    @contextlib.contextmanager
    def inside(self):
        depth = getattr(self._depth, "n", 0)
        if depth == 0:
            deadline = time.monotonic() + self._wait_s
            with self._cv:
                came = self._ended
                self._entering[came] += 1
                try:
                    while not self._may_enter(came):
                        left = deadline - time.monotonic()
                        if left <= 0:
                            raise VolumeBusy(
                                "task_store_reloading: the task-store volume has been reloading "
                                f"or committing for over {self._wait_s:.0f} s, which takes the "
                                "mount away, so nothing was read or written; call again")
                        self._cv.wait(left)
                finally:
                    self._entering[came] -= 1
                    if not self._entering[came]:
                        del self._entering[came]
                self._inside += 1
        self._depth.n = depth + 1
        try:
            yield
        finally:
            self._depth.n = depth
            if depth == 0:
                with self._cv:
                    self._inside -= 1
                    self._cv.notify_all()

    def to_thread(self, fn, *args):
        """``fn(*args)`` on a worker thread inside the gate, as an awaitable, so neither a reload
        nor the wait for one holds the event loop."""
        def run():
            with self.inside():
                return fn(*args)
        return asyncio.to_thread(run)

    def reload(self, fn) -> None:
        """Wait for a reload that starts after this call, running ``fn`` (the Volume's reload)
        in it when no other caller does; raises what that reload raised."""
        self._run("reload", fn)

    def commit(self, fn) -> None:
        """The same for a commit, so every write made before this call is in it."""
        self._run("commit", fn)

    def _run(self, kind: str, fn) -> None:
        if getattr(self._depth, "n", 0):
            raise RuntimeError(f"a thread inside the task-store gate asked for a {kind}; leave "
                               f"the gate first, or the {kind} waits for itself")
        deadline = time.monotonic() + self._wait_s
        with self._cv:
            mine = self._started[kind] + 1          # the first run of this kind from now on
            self._waiting[kind] += 1
            while self._started[kind] < mine:
                # this caller starts it once nobody is inside and every thread that has been
                # let in since the last run ended has gone in
                if self._running is None and self._inside == 0 \
                        and not any(c < self._ended for c in self._entering):
                    self._started[kind] = mine
                    self._waiting[kind] = 0         # every caller waiting is served by this run
                    self._running = kind
                    break
                try:
                    self._wait_until(deadline, kind)
                except VolumeBusy:
                    if self._started[kind] < mine:
                        self._waiting[kind] -= 1
                        self._cv.notify_all()
                    raise
            else:
                while self._running == kind and self._started[kind] == mine:
                    self._wait_until(deadline, kind, "finish")    # another caller runs it
                if mine not in self._errors[kind]:      # forgotten: no outcome is no success
                    raise VolumeBusy(f"task_store_busy: the outcome of the task-store volume's "
                                     f"{kind} this call waited for is no longer known; call again")
                error = self._errors[kind][mine]
                if error is not None:
                    raise error
                return
        error = None
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 - every caller this run serves gets it
            error = exc
        finally:
            with self._cv:
                self._running = None
                self._ended += 1
                errors = self._errors[kind]
                errors[mine] = error
                for old in [n for n in errors if n < mine - 64]:
                    del errors[old]
                self._cv.notify_all()
        if error is not None:
            raise error

    def _wait_until(self, deadline: float, kind: str, what: str = "run") -> None:
        left = deadline - time.monotonic()
        if left <= 0:
            raise VolumeBusy(
                f"task_store_busy: the task-store volume's {kind} did not {what} within "
                f"{self._wait_s:.0f} s, because file I/O or another reload or commit held the "
                "mount; call again")
        self._cv.wait(left)


#: The one gate of this process's task-store mount.
GATE = VolumeGate()
