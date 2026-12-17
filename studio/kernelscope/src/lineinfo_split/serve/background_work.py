"""The work a lane worker still runs for its person after its op has replied, counted so the idle reap
never retires the worker under it.

Each kind of such work takes one ``Hold`` in the thread that starts it, before the op's reply is sent,
and gives it back when the work ends, usually by running the work's thread target through
``Hold.around``. The kinds today are the deferred inline-SASS tail (its verdict, its report-only mode
diff, and so the reference twin's verdict, whose tail runs in the kernel's own worker;
inline_sass_apply._DeferredTail), the background split refine (split_refine.SplitRefineJob), the early
GPU run (early_run.EarlyRunJob, whose thread may start after the phase-A reply while the parked build
still keeps the worker) and the .h5 prune of a run that an op wrote on the loop's own thread, which the
loop runs after the op's reply (op_worker._worker_loop, run_h5.prunes_after_reply). A new kind of
background work takes a hold too, or the reaper may retire its worker under it.

The worker reports ``status()`` on its control channel's peak RSS answer (op_worker._control_loop), and
the reaper (worker_pool._reap_idle_lanes) retires a worker only once an answer it asked for after the
lane's last op says no hold is out. A hold out for STUCK_S no longer counts, so a hold that leaks pins a
worker for at most that long, and never unprotects the holds taken after it.

The count is process-wide and spans ops, so unlike a warm worker's other globals it is never reset
between ops.

``WARMING`` counts the worker's own warm-up threads in the same way, each started by ``start_warm_up``: the
prewarm (op_worker._worker_main) and its assembler start (op_worker._prewarm_phases), and the loads that an
op's warm-up may leave running after the op has replied (textedit._op_sass_edit_warm; inline_sass_warm's
warm_in_scope, kick_build_warmers and warm_beside). The worker reports it on the same answer, and while any
live worker says one runs, the serve holds a young ask for the zygote back
(worker_pool._start_zygote_when_quiet). The reaper does not read it.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Dict, Optional, Tuple

#: past this long above zero the count is taken as stuck and no longer keeps its worker
STUCK_S = 30 * 60.0


class Counter:
    """The holds out, each with the time it was taken. A hold out for STUCK_S is taken as leaked and no
    longer counts, so one leaked hold never stops the newer holds beside it from protecting the worker."""

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()     # guards _taken and _next
        self._taken: Dict[int, float] = {}   # each hold out: its token and when it was taken, on _clock
        self._next = 0

    def take(self) -> int:
        with self._lock:
            self._next += 1
            self._taken[self._next] = self._clock()
            return self._next

    def give(self, token: int) -> None:
        with self._lock:
            self._taken.pop(token, None)

    def status(self) -> Tuple[int, float]:
        """``(holds out for less than STUCK_S, seconds the oldest of those has been out)``."""
        with self._lock:
            now = self._clock()
            ages = [now - t for t in self._taken.values() if now - t <= STUCK_S]
            return len(ages), max(ages, default=0.0)


#: this process's one count (a test swaps in its own, so a hold left by another test never counts)
COUNT = Counter()

#: this process's warm-ups running, which the zygote's quiet start waits out (a test swaps in its own too)
WARMING = Counter()


class Hold:
    """One hold on ``counter`` (the background-work count unless named), taken when it is made and given back
    once."""

    def __init__(self, counter: Optional[Counter] = None):
        self._counter = COUNT if counter is None else counter
        self._token = self._counter.take()

    def give_back(self) -> None:
        """Give the hold back; a second call does nothing."""
        self._counter.give(self._token)

    def around(self, target: Callable) -> Callable:
        """``target`` wrapped to give this hold back when it returns or raises. The starter calls
        ``give_back`` itself if the thread never starts."""
        def run(*args, **kwargs):
            try:
                return target(*args, **kwargs)
            finally:
                self.give_back()
        return run


def status() -> Tuple[int, float]:
    """``(holds out for less than STUCK_S, seconds the oldest of those has been out)`` in this process."""
    return COUNT.status()


def start_warm_up(name: str, target: Callable, *args, **kwargs) -> threading.Thread:
    """Run ``target(*args, **kwargs)`` on a daemon thread called ``name``, counted in WARMING from before the
    thread starts until it returns or raises, so no status answer in between misses it. -> the started thread.
    A thread that cannot start gives its count back and raises."""
    hold = Hold(WARMING)
    thread = threading.Thread(target=hold.around(target), args=args, kwargs=kwargs, daemon=True, name=name)
    try:
        thread.start()
    except BaseException:
        hold.give_back()
        raise
    return thread
