"""A warm GPU container's own idle stop, an upper bound on how long it lives after its last input.

Modal keeps a trusted GPU container up long past its pool's scaledown window. On 2026-10-20 three
cold single dispatches on RTX-PRO-6000, two with the 5 s deploy window and one with 2 s
(``gpu_warm set keep_warm_s 0``, which calls ``update_autoscaler``), each idled about 37 s from
the call's end to Modal's ``finished_at`` (37.07, 37.47 and 37.35 s, measured with TaskGetInfo),
and Modal billed the whole lifetime. So the container counts its own inputs, and once none has
run for the window in force it asks Modal to send it no more, which makes it exit
(``modal.experimental.stop_fetching_inputs``). The window stays Modal's too, so Modal may still
stop the container sooner. This class only adds the upper bound.

The request is graceful, so it takes effect when the container's pending wait for its next input
ends: on kg-runspeed4 a container stopped at 2 s or 5 s still finished about 13 s after
its last call, while one that took a late input after the request finished 1.5 s after that
input. An input that arrives after the request still runs.

A thread of its own reads the pool's stop time (gpu_warm stop, mcp/pool_stop.py), apart from the
window's, so a read of one that never returns cannot hide the other, because a warm container bills
every second and a graceful stop takes about 13 s. Each input says when its router sent it
(``spawned_at``) and whether the container refused it, and the container asks Modal to end it at
once (``hard_stop``) once it knows a stop time and all of these hold:

- no input that it took (did not refuse) and that was not clearly sent before the stop
  (``_gpu_cancel.sent_before_stop``) is running or has run on it, so a container that took work
  sent after the stop is left alone, and an input that says no send time counts as such work;
- the container was up before the stop, which it knows when a read of its own found no stop, or
  an earlier one, and a later read found this one; or it refused an input that was clearly sent
  before the stop. So a container that was warm at the stop goes at once, even with an input from
  before the stop still running (a stop with force cancelled that call first); one that Modal boots
  later for an input from before the stop refuses that input (``_gpu_cancel.refusal``) and goes at
  once; and an old stop time never ends a container that started after it and refused nothing.
  The container's own clock takes no part, so no lag of it can end a container booted after the
  stop. The cost: a container whose first read answered only after the stop (one up for less than
  a read period, or behind a Dict outage) is left to its idle stop, and can bill its whole idle
  window.

Before it asks, the container settles what a hard stop would lose (``drain``: the task-store
commits a finished call left behind), then decides again under its lock, and the decision and the
"stop asked" flag are one step there. So no input it took that was sent after the stop runs when
the stop is sent: one that came during the drain keeps the container up, and one that comes after
the flag waits doing nothing. Once Modal has taken the non-graceful stop the end is certain, so it
waits with no limit of its own (Modal's task timeout bounds it): Modal cancels a hard-stopped
container's running inputs and runs them on another container (``modal container stop --help``),
so it loses no work. When the request fails, or Modal refuses it and the container falls back to a
graceful stop (``hard_stop`` returns False), which lets running inputs finish, it runs here at once.
An input whose router deadline (``start_by``) passes while it waits here or is moved is refused by
the container that takes it next (``_gpu_cancel.refusal``), and its caller reads the router's usual
"cancelled before it started" words. A failed hard stop is not tried again for the same stop, but
a newer stop tries again.

Each such refusal and the hard stop log one line with the epoch and the seconds since the
container started, so one real run can measure how long a stopped pool still bills.

It is stdlib only (``_gpu_cancel`` imports Modal only inside its functions) and holds its state on
the instance, one per container."""
from __future__ import annotations

import math
import sys
import threading
import time
from contextlib import contextmanager

from ._gpu_cancel import sent_before_stop

# How often the stop thread looks, and how often the window in force is read again (sooner
# while reads fail).
CHECK_PERIOD_S = 0.25
REREAD_S = 2.0
REREAD_FAILING_S = 0.5
# No stop before one read of the window has succeeded, so a short Modal Dict outage cannot cut a
# raised keep-warm window to the deploy default; past this long without one (the Dict down, or a
# read that never returns), the deploy default applies.
FIRST_READ_WAIT_S = 30.0
# At Modal's longest documented scaledown window or more, the container leaves its stop to Modal.
# This is not a cheap kill switch: KBOX_TRUSTED_GPU_IDLE_S=1200 also sets Modal's own window.
OFF_AT_S = 1200
# After this many failed stop requests in a row the container waits STOP_BACKOFF_S, then tries
# again.
STOP_TRIES = 3
STOP_BACKOFF_S = 30.0


def _stderr(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


class Input:
    """One input as the container's IdleStop sees it: when its router sent it (``spawned_at``, the
    router's epoch, or None when the router did not say), and whether the container refused it,
    which the GPU method sets (``refused``)."""

    def __init__(self, spawned_at):
        self.spawned_at = spawned_at
        self.refused = False


class IdleStop:
    """Ask Modal to stop this container once no input has run for the window in force, and end it
    at once after a stop of its pool (module docstring).

    ``read_window()`` returns ``(window_s, source)`` and raises when it cannot read; a failed or
    unusable read keeps the last value, which starts as ``default_s``. ``stop()`` asks Modal to
    stop the container. ``read_stop_at()`` returns the pool's stop time (the router's epoch) or
    None, and ``hard_stop()`` ends the container at once; without them there is no pool stop.
    ``hard_stop()`` returns False when Modal refused the non-graceful stop and it asked for a
    graceful one instead. ``drain()`` settles what a hard stop would lose, before the final look.
    Every input runs inside
    ``input()``. ``refresh()`` and ``check()`` are steps of the background threads ``start()``
    runs, so a test drives them with its own clocks: ``clock`` for the idle window, ``wall`` for
    the log lines' epochs."""

    def __init__(self, *, default_s: float, read_window, stop, pool: str = "",
                 default_source: str = "deploy default", clock=time.monotonic, log=_stderr,
                 check_period_s: float = CHECK_PERIOD_S, reread_s: float = REREAD_S,
                 first_read_wait_s: float = FIRST_READ_WAIT_S, off_at_s: float = OFF_AT_S,
                 read_stop_at=None, hard_stop=None, drain=None, wall=time.time):
        self._read_window, self._stop, self._clock, self._sink = read_window, stop, clock, log
        self._read_stop_at, self._hard_stop, self._wall = read_stop_at, hard_stop, wall
        self._drain = drain
        self.pool = pool
        self.check_period_s, self.reread_s, self.off_at_s = check_period_s, reread_s, off_at_s
        self.first_read_wait_s = first_read_wait_s
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._active = 0
        # The container's start counts as the last input's end, so one that never gets an input
        # stops too.
        self._started = self._last_end = clock()
        self.started_epoch = wall()
        self.window_s = float(default_s)
        self.window_source = default_source
        self._read_ok = False
        self._read_failing = False
        self._first_read_waited = False
        self.stop_asked = False
        self.stop_epoch = None
        self.stop_reason = "idle stop"     # what the exit line names the request
        self._stop_failures = 0
        self._retry_at = None
        self.late_inputs = 0
        # The pool's stop (gpu_warm stop): the last stop time read, None for none.
        self.pool_stop_at = None
        self._stop_read_ok = False
        self._stop_read_failing = False
        self._up_before = None              # the stop time it saw arrive, so it was up before it
        self._running: list = []            # the Input of each input running now
        self._took_unsent = False           # it took an input that said no send time
        self._newest_taken = None           # the newest send time of an input it took
        self._oldest_refused = None         # the oldest send time of an input it refused
        self.hard_stop_asked = False
        self._hard_stop_failed_for = None    # the stop time whose hard stop failed
        self._unpark = threading.Event()    # set when the hard stop did not go: parked inputs run

    @contextmanager
    def input(self, spawned_at=None):
        """One input (a run, a profile or a boot) while the block runs, sent by its router at
        ``spawned_at``. -> its Input, whose ``refused`` the block sets when it refuses it."""
        call = Input(spawned_at)
        with self._lock:
            self._active += 1
            self._running.append(call)
            late = self.stop_asked or self.hard_stop_asked
            if late:
                self.late_inputs += 1
            hard, stop_at = self.hard_stop_asked, self.pool_stop_at
        park = hard and not sent_before_stop(spawned_at, stop_at)
        if late and not hard:
            self._log(f"[trusted_gpu] an input arrived after the {self.stop_reason} was asked "
                      f"({self.pool}); it runs first")
        elif park:
            self._log(f"[trusted_gpu] an input sent after the pool's stop arrived during this "
                      f"container's hard stop ({self.pool}); it waits doing nothing, so Modal "
                      f"runs it on another container when this one ends")
        elif hard:
            self._log(f"[trusted_gpu] an input sent before the pool's stop arrived during this "
                      f"container's hard stop ({self.pool}); it runs only until the container ends")
        try:
            if park:
                self._unpark.wait()         # set only when the hard stop did not go
                self._log(f"[trusted_gpu] the hard stop did not go, so the input that waited runs "
                          f"here ({self.pool})")
            yield call
        finally:
            with self._lock:
                self._active -= 1
                self._running.remove(call)
                self._last_end = self._clock()
                self._count_ended(call)
                stop_at = self.pool_stop_at
            if call.refused and sent_before_stop(call.spawned_at, stop_at):
                self._log(f"[trusted_gpu] refused an input sent at epoch {call.spawned_at:.3f}, "
                          f"before the pool's stop at epoch {stop_at:.3f}: at epoch "
                          f"{self._wall():.3f}, {self._clock() - self._started:.2f} s after this "
                          f"container started ({self.pool})")

    def _count_ended(self, call: Input) -> None:
        """Keep what the pool stop asks of an input that ended. Caller holds ``_lock``."""
        sent = call.spawned_at
        if call.refused:
            if sent is not None and (self._oldest_refused is None or sent < self._oldest_refused):
                self._oldest_refused = sent
        elif sent is None:
            self._took_unsent = True
        elif self._newest_taken is None or sent > self._newest_taken:
            self._newest_taken = sent

    def refresh(self) -> None:
        """Read the window in force and the pool's stop time once each, keeping the last value of
        one whose read fails. The threads read each in a loop of its own."""
        self._refresh_window()
        if self._read_stop_at is not None:
            self._refresh_stop_at()

    def _refresh_window(self) -> None:
        try:
            window, source = self._read_window()
            window = float(window)
            if not math.isfinite(window) or window < 0:
                raise ValueError(f"window {window!r}")
        except BaseException as exc:  # noqa: BLE001 - any failed read keeps the last value: an
            # SDK CancelledError must not end the read thread, or a later gpu_warm set goes unseen
            with self._lock:
                first = not self._read_failing
                self._read_failing = True
                kept = self.window_s
            if first:
                self._log(f"[trusted_gpu] idle window read failed ({type(exc).__name__}: "
                          f"{str(exc)[:200]}); {self.pool} keeps {kept:g} s")
            return
        with self._lock:
            self._read_ok = True
            self._read_failing = False
            changed = (window, source) != (self.window_s, self.window_source)
            self.window_s, self.window_source = window, str(source)
        if changed:
            off = (" (at this length the container leaves its stop to Modal)"
                   if window >= self.off_at_s else "")
            self._log(f"[trusted_gpu] idle window for {self.pool}: {window:g} s ({source}){off}")

    def _refresh_stop_at(self) -> None:
        try:
            stop_at = self._checked_stop_at()
        except BaseException as exc:  # noqa: BLE001 - a failed read keeps the last stop time, as
            # a failed window read keeps its window
            with self._lock:
                first = not self._stop_read_failing
                self._stop_read_failing = True
            if first:
                self._log(f"[trusted_gpu] pool stop time read failed ({type(exc).__name__}: "
                          f"{str(exc)[:200]}); {self.pool} keeps the last one")
            return
        self._took_stop_at(stop_at)

    def _checked_stop_at(self):
        """One read of the pool's stop time -> the router's epoch, or None for no stop. Raises
        when the read fails or holds something that is not a time."""
        stop_at = self._read_stop_at()
        if stop_at is None:
            return None
        if isinstance(stop_at, bool) or not isinstance(stop_at, (int, float)) \
                or not math.isfinite(stop_at):
            raise ValueError(f"stop time {stop_at!r}")
        return float(stop_at)

    def _took_stop_at(self, stop_at) -> None:
        with self._lock:
            changed = stop_at != self.pool_stop_at
            if changed and stop_at is not None and self._stop_read_ok:
                self._up_before = stop_at   # an earlier read found none, or an older one
            self.pool_stop_at = stop_at
            self._stop_read_ok = True
            self._stop_read_failing = False
        if changed and stop_at is not None:
            self._log(f"[trusted_gpu] {self.pool} was stopped at epoch {stop_at:.3f} "
                      f"(gpu_warm stop); this container started at epoch "
                      f"{self.started_epoch:.3f}")

    def stop_at_now(self):
        """The pool's stop time for an input's refusal (``_gpu_cancel.refusal``), or None: the one
        the read thread holds, or on a container whose first read has not answered yet, one read
        now, which the hard stop then uses too. Raises when that read fails."""
        with self._lock:
            if self._stop_read_ok or self._read_stop_at is None:
                return self.pool_stop_at
        stop_at = self._checked_stop_at()
        self._took_stop_at(stop_at)
        return stop_at

    def _hard_stop_due(self) -> bool:
        """Whether the pool's stop ends this container at once (module docstring). Caller holds
        ``_lock``."""
        stop_at = self.pool_stop_at
        if stop_at is None or self._hard_stop is None or self.hard_stop_asked \
                or self.stop_asked or self._hard_stop_failed_for == stop_at:
            return False
        # Work sent after the stop that it took, running or done, keeps it up. An input still
        # running counts as taken until its method refuses it.
        took_new = self._took_unsent or (
            self._newest_taken is not None and not sent_before_stop(self._newest_taken, stop_at))
        took_new = took_new or any(not c.refused and not sent_before_stop(c.spawned_at, stop_at)
                                   for c in self._running)
        if took_new:
            return False
        # Up before the stop by its own reads, not by its clock, which may lag the router's.
        return self._up_before == stop_at or sent_before_stop(self._oldest_refused, stop_at)

    def _hard_stop_if_due(self) -> bool:
        """End the container at once when the pool's stop asks it -> True once Modal took the
        stop, or took the graceful one it fell back to. One that failed is logged and not tried
        again for the same stop time: the idle stop still applies, and a newer stop tries again.
        The drain runs first, then the decision is taken again with the flag in one step under
        the lock, so an input taken during the drain keeps the container up, and one that comes
        after the flag parks (``input``)."""
        with self._lock:
            if not self._hard_stop_due():
                return False
        if self._drain is not None:
            try:
                self._drain()
            except BaseException as exc:  # noqa: BLE001 - the stop still goes ahead
                self._log(f"[trusted_gpu] the drain before the hard stop failed "
                          f"({type(exc).__name__}: {str(exc)[:200]})")
        with self._lock:
            if not self._hard_stop_due():
                return False                # work came in meanwhile
            self.hard_stop_asked = True     # an input that starts from here on counts as late
            self.stop_reason = "pool stop"
            stop_at = self.pool_stop_at
            self._unpark.clear()
        epoch = self._wall()
        self._log(f"[trusted_gpu] hard stop for the pool stop at epoch {stop_at:.3f}: asking Modal "
                  f"to end this container now, at epoch {epoch:.3f}, "
                  f"{self._clock() - self._started:.2f} s after it started ({self.pool})")
        try:
            hard = self._hard_stop()
        except BaseException as exc:  # noqa: BLE001 - the idle stop still ends it later
            with self._lock:
                self.hard_stop_asked = False
                self._hard_stop_failed_for = stop_at
                self.stop_reason = "idle stop"
            self._unpark.set()
            self._log(f"[trusted_gpu] hard stop request failed ({type(exc).__name__}: "
                      f"{str(exc)[:200]}); the idle stop still applies")
            return False
        with self._lock:
            self.stop_epoch = epoch
            if hard is False:               # a graceful stop: what comes now runs first
                self.hard_stop_asked = False
                self.stop_asked = True
                self.stop_reason = "graceful stop after the pool stop"
        if hard is False:
            self._unpark.set()
            self._log(f"[trusted_gpu] Modal refused the hard stop, so this container asked for a "
                      f"graceful one: an input that comes now runs first ({self.pool})")
        return True

    def check(self) -> bool:
        """End the container at once after its pool's stop, else ask Modal to stop it when no
        input has run for the window -> True once either request went through, so the stop
        thread can end."""
        if self._hard_stop_if_due():
            return True
        with self._lock:
            if self.stop_asked or self.hard_stop_asked:
                return True
            now = self._clock()
            if self._active or self.window_s >= self.off_at_s:
                return False
            if self._retry_at is not None and now < self._retry_at:
                return False
            note = False
            if not self._read_ok:
                if now - self._started < self.first_read_wait_s:
                    return False
                note = not self._first_read_waited
                self._first_read_waited = True
            idle = now - self._last_end
            go = idle >= self.window_s
            if go:
                # Set under the lock, so an input that starts from here on counts as late.
                self.stop_asked = True
            window, source = self.window_s, self.window_source
        if note:
            self._log(f"[trusted_gpu] no idle window read succeeded in "
                      f"{self.first_read_wait_s:g} s; {self.pool} uses {window:g} s ({source})")
        if not go:
            return False
        epoch = time.time()
        try:
            self._stop()
        except BaseException as exc:  # noqa: BLE001 - Modal's own window still applies meanwhile
            with self._lock:
                self.stop_asked = False
                self._stop_failures += 1
                tries = self._stop_failures
                backoff = tries >= STOP_TRIES
                if backoff:
                    self._stop_failures = 0
                    self._retry_at = self._clock() + STOP_BACKOFF_S
            self._log(f"[trusted_gpu] idle stop request failed ({type(exc).__name__}: "
                      f"{str(exc)[:200]})"
                      + (f"; trying again in {STOP_BACKOFF_S:g} s" if backoff else ""))
            return False
        with self._lock:
            self.stop_epoch = epoch
            self._retry_at = None
        self._log(f"[trusted_gpu] idle stop: no input for {idle:.2f} s, window {window:g} s "
                  f"({source}), {self.pool}; asked Modal to stop this container at epoch "
                  f"{epoch:.3f}")
        return True

    def _log(self, line: str) -> None:
        # A log write that fails (stderr gone at shutdown) must not end a thread or leave a stop
        # asked but never sent.
        try:
            self._sink(line)
        except BaseException:  # noqa: BLE001
            pass

    def exit_line(self, epoch: float, pool_close_s: float) -> str:
        """The container's one exit line, which says how long the exit came after the request."""
        if self.stop_epoch is None:
            return (f"[trusted_gpu] exit at epoch {epoch:.3f} with no idle stop asked; worker pool "
                    f"closed in {pool_close_s:.2f} s")
        return (f"[trusted_gpu] exit at epoch {epoch:.3f}, {epoch - self.stop_epoch:.2f} s after "
                f"the {self.stop_reason} request, {self.late_inputs} late input(s); worker pool "
                f"closed in {pool_close_s:.2f} s")

    def start(self) -> None:
        loops = [(self._window_loop, "kbox-idle-window"), (self._stop_loop, "kbox-idle-stop")]
        if self._read_stop_at is not None:
            loops.append((self._stop_read_loop, "kbox-pool-stop-read"))
        for target, name in loops:
            threading.Thread(target=target, name=name, daemon=True).start()

    def close(self) -> None:
        self._done.set()

    def _window_loop(self) -> None:
        while True:
            self._refresh_window()
            if self._done.wait(REREAD_FAILING_S if self._read_failing else self.reread_s):
                return

    def _stop_read_loop(self) -> None:
        while True:
            self._refresh_stop_at()
            if self._done.wait(REREAD_FAILING_S if self._stop_read_failing else self.reread_s):
                return

    def _stop_loop(self) -> None:
        while not self._done.wait(self.check_period_s):
            if self.check():
                self._done.set()          # the reads end too
                return
