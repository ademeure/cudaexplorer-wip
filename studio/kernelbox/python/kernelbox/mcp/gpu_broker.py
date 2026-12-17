"""KernelBox's turn on a GPU it shares through a cuda-queue broker (``KBOX_GPU_BROKER``).

The broker hands the GPU to one tenant at a time by policy.
KernelBox asks for a turn while it has GPU work: the first dispatch takes it, and it is given
back as soon as no dispatch holds or waits for a GPU slot, as with the file lease
(``gpu_queue._GPULease``). A turn is never held idle, so there is no prefetch. After each item of
a dispatch (``BrokerLease.item_done``), between a dispatch and the next one in the queue
(``_Turn.PASSING``), and whenever a dispatch starts or ends while others run on the turn, it
offers the turn to a waiting peer. The broker's policy decides whether the turn has lasted long
enough: with ``peer_slice_ms`` it says yield only after KernelBox has held the GPU that long, and
only when a peer of the same priority waits. Every dispatch then stops at its next item boundary
(``_Turn.DRAINING``), new ones wait, and the GPU goes to the peer once all of them stand there or
have ended, so a peer waits for the end of the items that are running and no
measurement is cut in half. A dispatch with no items (run_harness, a single run) is one item: it
keeps the turn until it ends, bounded only by its progress deadline (``progress_window_s``).
Every value that shapes the turns is a field of the broker's per-app policy, which its
web console edits live: KernelBox only asks, and holds no scheduling setting of its own. Unlike the
file lease it does not wait 150 ms for the clocks after a peer's turn: that wait is for a trainer
that power-caps the GPU, and a broker's peers have been seen to leave the clocks at their maximum.

The broker ends a turn that is not renewed within the app's ``explicit_lease_ms``, and its watchdog
then SIGKILLs the process that holds the lease. So a dedicated controller process holds it
(``gpu_broker_controller.py``), never this server, and KernelBox renews it whenever work progresses:
at a dispatch's admission, after each finished item, and when the turn passes to a queued dispatch,
at most every ``RENEW_MAX_S`` and four times per lease at least. One thread (``_sync``) makes the
requests that wait for the broker, each with a bound; ``item_done`` renews the turn, asks whether
to hand over, and parks the dispatch's thread at its boundary.
"""
import asyncio
import contextlib
import contextvars
import enum
import logging
import os
import select
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

from kernelbox._undead_workers import undead_worker_ages_s
from kernelbox._worker_ipc import PREEMPT_EVENT, WorkerPreemptedError
from kernelbox.mcp import settings

log = logging.getLogger("kbox.mcp")

#: renew the turn at most this often while work progresses (and four times per lease at least).
#: Each renewal is a row in the broker's history, and the progress deadline is the lease less two
#: of these intervals: 280 s of a 300 s lease.
RENEW_MAX_S = 10.0
#: a check, refresh or release answers in about a millisecond; past this the controller is lost
ANSWER_TIMEOUT_S = 5.0
#: a shorter explicit_lease_ms for kernelbox is warned about: the progress deadline, about half a
#: short lease, would stop ordinary items, and one slow answer could outlast a renewal interval
MIN_LEASE_S = 4 * ANSWER_TIMEOUT_S
#: how long a kept turn waits for the queued dispatch it passes to, which takes it at once
PASS_S = 0.05
#: after a lost controller the next demand starts a new one at once; repeated losses back off to this
RETRY_MAX_S = 60.0
CONTROLLER = Path(__file__).with_name("gpu_broker_controller.py")

class WaitClock:
    """The time a dispatch spent off the GPU, the running wait included. One thread starts and
    stops it while others read it, so its state is one tuple that each update replaces whole: a
    read never sees a wait both added to the total and still running. An event loop may wait for
    it to stop (``stopped``)."""

    def __init__(self):
        self._state = (0.0, None)       # (the finished waits' total, since when one runs, or None)
        self._lock = threading.Lock()   # guards _watchers
        self._watchers = []             # (loop, future) to resolve at the next stop

    def start(self) -> None:
        total, _ = self._state
        self._state = (total, time.monotonic())

    def stop(self) -> None:
        total, since = self._state
        if since is not None:
            self._state = (total + time.monotonic() - since, None)
        with self._lock:
            watchers, self._watchers = self._watchers, []
        for loop, future in watchers:
            # A waiter that gave up may have left its loop behind, closed: a stop never raises
            # into its dispatch for that, nor leaves the other waiters unwoken.
            if not future.done():
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(_resolve, future)

    def stopped(self) -> "asyncio.Future":
        """A future of the running loop, done once the clock stops (at once if it is stopped)."""
        future = asyncio.get_running_loop().create_future()
        with self._lock:
            if self._state[1] is None:
                future.set_result(None)
            else:               # (dropping the ones their waiters gave up on)
                self._watchers = [(loop, f) for loop, f in self._watchers if not f.done()]
                self._watchers.append((future.get_loop(), future))
        return future

    def seconds(self) -> float:
        total, since = self._state
        return total + (time.monotonic() - since if since is not None else 0.0)

    @property
    def running(self) -> bool:
        return self._state[1] is not None


def _resolve(future) -> None:
    if not future.done():
        future.set_result(None)


#: Per dispatch: a WaitClock of its waits for its broker turn between items. sched counts them as
#: queue time.
TURN_WAIT: contextvars.ContextVar = contextvars.ContextVar("kbox_broker_turn_wait", default=None)
# Per dispatch: the lease's loss count when its admission ended. A later loss leaves it without
# a turn for the rest of its items, even once new demand has a new grant.
_EPOCH: contextvars.ContextVar = contextvars.ContextVar("kbox_broker_epoch", default=None)


def waited_s(clock: "WaitClock | None") -> float:
    """Seconds on ``clock``, or 0 without one."""
    return 0.0 if clock is None else clock.seconds()


def device_scope(env) -> str:
    """The GPUs to reserve: those of CUDA_VISIBLE_DEVICES when it names whole UUIDs, or indices in the
    PCI order the broker counts in; else the whole node, which is never too few."""
    names = [v.strip() for v in (env.get("CUDA_VISIBLE_DEVICES") or "").split(",") if v.strip()]
    if names and all(n.startswith("GPU-") and len(n) == 40 for n in names):
        return ",".join(names)
    if names and all(n.isdigit() for n in names) and env.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID":
        return ",".join(names)
    return "*"


class _Turn(enum.Enum):
    NONE = "none"           # no grant, or one is being asked for
    HELD = "held"           # the broker granted this server the GPU
    PASSING = "passing"     # a dispatch ended while another waits for its slot: is a peer owed it?
    DRAINING = "draining"   # a peer is owed the GPU: every dispatch stops at its next item boundary
    HANDOVER = "handover"   # all stand at a boundary: the GPU goes to the peer, then comes back
    LOST = "lost"           # the controller failed: work runs without a turn until new demand


class _ControllerLost(RuntimeError):
    pass


class _StartFailed(_ControllerLost):
    """A new controller did not come up: a loss with no controller to show for it."""


class BrokerLease:
    """The broker's turn, with the file lease's interface: ``take`` / ``hold`` / ``drop`` count the
    dispatches that want the GPU, and ``item_done`` renews the turn and offers it to a peer after
    each item. A wait for the broker ends after ``drain_max_s`` (``KBOX_GPU_LEASE_DRAIN_MAX_S``):
    a dispatch whose turn was not granted, or did not come back from the peer, runs anyway and its
    result carries ``lease_undrained``, as with the file lease. A wait for KernelBox's own
    dispatches has no such bound: while the turn drains, a dispatch stopped at a boundary and a
    new one alike wait for the handover, however long the running items take, as they would for
    a GPU slot. Their progress deadlines bound those items, and a peer waits for no item that
    started after it was owed the GPU."""

    #: gpu_lease_prefetch does nothing here: a turn held ahead of a run is a turn held idle
    prefetches = False
    #: item_done may wait for the turn to come back, which sched keeps off the progress clock
    hands_over = True

    def __init__(self, socket_path: str, sdk: str, drain_max_s: float = 10.0):
        try:
            mode = os.stat(socket_path).st_mode
        except FileNotFoundError:
            # The broker may start after this server (at boot): the first dispatch asks it.
            log.warning("GPU broker: %s does not exist yet; dispatches run without a turn until "
                        "the broker is up", socket_path)
        except OSError as exc:              # unreadable: no later start of the broker fixes that
            raise RuntimeError(f"KBOX_GPU_BROKER={socket_path!r}: {exc.strerror or exc}. Let this "
                               "server's user reach the broker's admission socket, or unset "
                               "it.") from None
        else:
            if not stat.S_ISSOCK(mode):
                raise RuntimeError(f"KBOX_GPU_BROKER={socket_path!r} is not a socket. Name the "
                                   "broker's admission socket (/run/cuda-queue/admit.sock), or "
                                   "unset it.")
        if not (Path(sdk) / "gpuqueue" / "client.py").is_file():
            raise RuntimeError(f"KBOX_GPU_BROKER_SDK={sdk!r} holds no gpuqueue/client.py. Name the "
                               "cuda-queue checkout the broker runs from (/opt/cuda-queue).")
        self._socket, self._sdk, self._drain_max_s = socket_path, sdk, drain_max_s
        self._scope = device_scope(settings.cuda_device_env())
        self._cv = threading.Condition()    # guards the state below
        self._held = 0                      # dispatches that hold the GPU or wait for it
        self._parked = 0                    # of those, the ones that run no item now
        self._turn = _Turn.NONE
        self._epoch = 0                     # turns lost so far
        self._lease_s = None                # the broker's explicit_lease_ms, from its last answer
        self._short_lease_warned = None     # the short lease warned about (_note_time)
        self._renewed = 0.0                 # the last grant or renewal
        self._renew_asked = False           # a dispatch was admitted onto a live turn
        self._checks_asked = 0              # checks asked: a dispatch started or ended on a turn
        self._checks_done = 0               # of those, the ones an answer has settled
        self._pass_until = 0.0              # PASSING: how long the queued dispatch may take
        self._handover_at = 0.0             # HANDOVER: since when
        self._losses = 0                    # controllers lost since the last grant
        self._lost_proc = None              # the controller whose loss counted last
        self._retry_at = 0.0                # LOST: when new demand may start a new controller
        self._syncing = False               # the _sync thread runs
        self._talk = threading.Lock()       # one request at a time to the controller
        self._proc = None
        self._async_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future]] = []

    def _wake_async_locked(self) -> None:
        """Resolve queued hold() futures on their owning loops; caller holds ``self._cv``."""
        if not self._async_waiters:
            return
        waiters, self._async_waiters = self._async_waiters, []
        for loop, fut in waiters:
            if not fut.done():
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(_resolve, fut)

    def progress_window_s(self, configured: float) -> float:
        """The progress deadline of a dispatch (``KBOX_GPU_LEASE_PROGRESS_S``) under this lease: short
        enough that KernelBox stops a stalled dispatch before the broker's deadline, which counts
        from a renewal up to one renewal interval older than the dispatch's last progress."""
        if self._lease_s is None:
            return configured
        return max(0.001, min(configured, self._lease_s - 2 * self._renew_every()))

    # -- what dispatches call ------------------------------------------------------------------

    def take(self) -> int:
        """Count one more holder, with no wait for the grant. A dispatch admitted onto a running
        turn has ``_sync`` ask the broker whether a peer is owed the GPU, as does one that ends
        while others run (``drop``): dispatches that overlap with no item boundary inside them
        (run_harness, single runs) would otherwise keep the turn from the peer for as long as
        they overlap. -> the count of checks asked so far, which ``hold`` waits to see settled."""
        with self._cv:
            self._held += 1
            self._see_dead_controller()
            if self._turn is _Turn.LOST and time.monotonic() >= self._retry_at:
                self._turn = _Turn.NONE     # new demand: a new controller asks again
            if self._turn in (_Turn.HELD, _Turn.DRAINING):
                self._renew_asked = True    # an admission is progress
            if self._turn is _Turn.HELD:
                self._checks_asked += 1
            self._kick()
            return self._checks_asked

    def drop(self, successor: bool = False) -> None:
        """One holder fewer. ``successor``: another dispatch waits for the GPU slot this one frees,
        so if this was the last holder the turn passes to it unless a peer is owed the GPU. If
        others still run, the end of this one is a boundary at which a peer may be owed it."""
        with self._cv:
            self._held -= 1
            if not self._held and self._turn is _Turn.DRAINING:
                self._turn = _Turn.HELD     # nobody left to stop; the pass or release decides
            if successor and not self._held and self._turn is _Turn.HELD:
                self._turn = _Turn.PASSING
                self._pass_until = time.monotonic() + PASS_S
            elif self._held and self._turn is _Turn.HELD:
                self._checks_asked += 1
            self._maybe_hand_over()
            self._kick()

    async def hold(self, wait: bool = True) -> bool:
        """Take, then wait for the turn (polled, so a cancelled caller just stops), counted as
        parked meanwhile so a handover never waits for it. On a running turn it waits for the
        broker's answer to the check its admission asked for, and when a peer is owed the GPU it
        waits for the handover and the turn after the peer's. The dispatch is stamped with the loss
        count under the lock that sees its answer, so a later loss always shows. -> False when the
        turn did not come within ``drain_max_s`` of asking, or of the handover, or the controller
        is lost."""
        check = self.take()
        if not wait:
            with self._cv:
                _EPOCH.set(self._epoch)
            return True
        with self._cv:
            self._parked += 1
            self._maybe_hand_over()
        parked = True
        try:
            deadline, retried = time.monotonic() + self._drain_max_s, False
            loop = asyncio.get_running_loop()
            while True:
                entry = None
                wait_s = 0.0
                with self._cv:
                    self._see_dead_controller()
                    now = time.monotonic()
                    # A new dispatch never starts while the turn drains, or a chain of them would
                    # keep it from the peer. It waits for the running ones, as it would for their
                    # GPU slots, and the bound counts from the handover, as theirs does.
                    if self._turn is _Turn.DRAINING:
                        deadline = now + self._drain_max_s
                    elif self._turn is _Turn.HANDOVER:
                        deadline = self._handover_at + self._drain_max_s
                    # Seen and left in one step: no handover may count it as parked once it has
                    # seen the grant and is about to run.
                    if self._turn is _Turn.HELD and (self._checks_done >= check
                                                     or now >= deadline):
                        self._parked, parked = self._parked - 1, False
                        _EPOCH.set(self._epoch)
                        return True
                    lost = self._turn is _Turn.LOST
                    if lost and not retried and now >= self._retry_at:
                        retried, lost = True, False     # lost while it waited: ask again, once
                        self._turn = _Turn.NONE
                        self._kick()
                    if lost or now >= deadline:
                        _EPOCH.set(self._epoch)
                        break
                    fut = loop.create_future()
                    entry = (loop, fut)
                    self._async_waiters.append(entry)
                    rem_s = max(0.0, deadline - now)
                    if self._turn in (_Turn.HELD, _Turn.DRAINING) or self._syncing:
                        # Bound silently dead controller detection even if no RPC wakes us.
                        rem_s = min(rem_s, 0.25)
                    wait_s = max(0.001, rem_s)
                timer = loop.call_later(wait_s, _resolve, fut)
                try:
                    await fut
                finally:
                    timer.cancel()
                    if not fut.done():
                        fut.cancel()
                    with self._cv:
                        with contextlib.suppress(ValueError):
                            self._async_waiters.remove(entry)
            log.warning("GPU broker: no turn on the GPU within %.1f s; running anyway",
                        self._drain_max_s)
            return False
        finally:
            if parked:
                with self._cv:
                    self._parked -= 1

    def item_done(self, more: bool) -> bool:
        """An item of a dispatch finished, in the dispatch's thread. Finished work renews the
        broker's deadline for the turn. When ``more`` items follow and a peer is owed the GPU (the
        broker says so after this turn's slice, or another dispatch already stopped for it), wait
        here until every dispatch stands at a boundary, the peer has had its turn and the next one
        has come. A stop of the dispatch (``PREEMPT_EVENT``) during that wait raises
        WorkerPreemptedError, so its next item never starts. -> False when the next item has no
        turn: the controller was lost since the dispatch's admission, or the turn did not come
        back within ``drain_max_s``."""
        with self._cv:
            self._see_dead_controller()
            if self._turn not in (_Turn.HELD, _Turn.DRAINING):
                return False
        # A dispatch admitted before a loss has no turn of its own (_granted_locked says so), but
        # it still runs on the GPU, so it renews and stops for a handover like the rest.
        self._renew_if_due()
        if not more:
            return self._granted()
        with self._cv:
            asked = self._turn is _Turn.HELD
        if asked and self._quick("check") == "yield":
            with self._cv:
                if self._turn is _Turn.HELD:
                    self._start_drain()
        granted = self._park()
        # The progress window restarts when the wait ends, so the lease must not be older than a
        # renewal interval then, however long the wait was, and whether or not this dispatch's
        # own turn survived: it runs on the GPU all the same.
        self._renew_if_due()
        return granted

    def turn_kept(self) -> bool:
        """At the end of a dispatch, in its context: whether it still holds the turn it was
        admitted with. It catches a loss in a dispatch that reports no items (run_harness)."""
        with self._cv:
            self._see_dead_controller()
            return self._granted_locked()

    async def prefetch(self, seconds: float) -> None:
        """Nothing: the turn is taken by the run itself (``prefetches``)."""

    # -- a handover at item boundaries ----------------------------------------------------------

    def _park(self) -> bool:
        """Wait at this item boundary while the turn drains or is handed over (dispatch thread).
        While the turn drains the dispatch waits for the others to reach their boundaries, however
        long their items take: their progress deadlines bound those, and if it went on, the peer
        would wait for its next item too, which began after the peer was owed the GPU. The handover
        itself ends after ``drain_max_s``. The whole wait is queue time, which the dispatch's own
        timeout leaves out: another dispatch's item, or the peer's turn, is no work of its own."""
        clock, stop = TURN_WAIT.get(), PREEMPT_EVENT.get()
        with self._cv:
            if self._turn not in (_Turn.DRAINING, _Turn.HANDOVER):
                return self._granted_locked()
            self._parked += 1
            if clock is not None:
                clock.start()
            try:
                self._maybe_hand_over()
                while self._turn in (_Turn.DRAINING, _Turn.HANDOVER):
                    if stop is not None and stop.is_set():
                        raise WorkerPreemptedError(
                            "Stopped while KernelBox waited for its next turn on the GPU.")
                    if self._turn is _Turn.HANDOVER:
                        # _sync drives the controller and sees it fail; only the peer may not end
                        if time.monotonic() - self._handover_at >= self._drain_max_s:
                            log.warning("GPU broker: the turn did not come back within %.1f s "
                                        "after a handover; the dispatch goes on beside the peer",
                                        self._drain_max_s)
                            return False
                    self._cv.wait(0.02)
                    self._see_dead_controller()     # a drain waits on work, not the controller
                return self._granted_locked()
            finally:
                self._parked -= 1
                if clock is not None:
                    clock.stop()

    def _start_drain(self) -> None:
        """A peer is owed the GPU: every dispatch stops at its next item boundary (under ``_cv``)."""
        self._turn = _Turn.DRAINING
        self._wake_async_locked()
        self._maybe_hand_over()

    def _renew_if_due(self) -> None:
        """Restart the broker's deadline for a held turn if a renewal interval has passed."""
        with self._cv:
            due = (self._turn in (_Turn.HELD, _Turn.DRAINING)
                   and time.monotonic() - self._renewed >= self._renew_every())
        if due:
            self._renew()

    def _see_dead_controller(self) -> None:
        """A turn whose controller has exited is lost (under ``_cv``): seen at once by whichever
        dispatch looks, with no round trip to the broker."""
        if self._turn in (_Turn.HELD, _Turn.DRAINING) and not self._controller_alive():
            self._mark_lost("the controller exited while it held the turn", self._proc)

    def _maybe_hand_over(self) -> None:
        """DRAINING with every holder at a boundary: hand the GPU over (under ``_cv``). A killed
        worker that may still run on the GPU calls the handover off; the peer waits for the next
        boundary."""
        if self._turn is not _Turn.DRAINING or not self._held or self._parked < self._held:
            return
        if undead_worker_ages_s():
            self._turn = _Turn.HELD
        else:
            self._turn, self._handover_at = _Turn.HANDOVER, time.monotonic()
            self._kick()
        self._cv.notify_all()
        self._wake_async_locked()

    def _granted(self) -> bool:
        with self._cv:
            return self._granted_locked()

    def _granted_locked(self) -> bool:
        return self._turn in (_Turn.HELD, _Turn.DRAINING) and _EPOCH.get() == self._epoch

    # -- the grant follows the holders ---------------------------------------------------------

    def _kick(self) -> None:
        """Start ``_sync``, or wake it if it waits for work (under ``_cv``)."""
        if not self._syncing:
            self._syncing = True
            threading.Thread(target=self._sync, name="kbox-gpu-broker", daemon=True).start()
        else:
            self._cv.notify_all()
            self._wake_async_locked()

    def _next_step(self) -> "str | None":
        """The request that brings the turn in line with the holders (under ``_cv``), or None."""
        if self._turn is _Turn.HANDOVER:
            return "handover"
        if self._turn is _Turn.PASSING:
            return "pass"
        if self._turn is _Turn.NONE and self._held:
            return "acquire"
        if self._turn is _Turn.HELD and self._held and self._checks_done < self._checks_asked:
            return "check"
        if self._turn in (_Turn.HELD, _Turn.DRAINING) and self._renew_asked:
            return "renew"
        if self._turn in (_Turn.HELD, _Turn.DRAINING) and undead_worker_ages_s():
            return "keep"                   # a killed worker may still run on the GPU
        if self._turn is _Turn.HELD and not self._held:
            return "release"
        return None                         # LOST waits for new demand past its backoff (take)

    def _sync(self) -> None:
        while True:
            with self._cv:
                step = self._next_step()
                if step is None and self._held and self._turn in (_Turn.HELD, _Turn.DRAINING):
                    # A dispatch that kills its worker and waits for it to die makes no request
                    # to wake this thread, yet the turn needs renewing meanwhile ("keep").
                    self._cv.wait(min(1.0, self._renew_every() / 2))
                    continue
                if step is None:
                    self._syncing = False
                    return
                if step == "renew":
                    self._renew_asked = False
                checks = self._checks_asked     # the checks this request's answer settles
            if step == "renew":
                self._renew_if_due()
                continue
            if step == "keep":
                # The turn stays, renewed as the file lease's heartbeat is, so the broker never
                # gives the peer the GPU beside the killed worker, nor while a dispatch waits for
                # that worker to exit before it starts (no item renews the turn then).
                self._renew_if_due()
                time.sleep(min(0.1, self._renew_every() / 2))
                continue
            if step == "release":
                with self._cv:
                    if self._held or self._turn is not _Turn.HELD or undead_worker_ages_s():
                        continue            # a dispatch took the turn again, or a worker died hard
                    # From here a new holder waits for the next grant: this one is going.
                    self._turn = _Turn.NONE
            with self._talk:
                try:
                    answer = self._request(step)
                except _ControllerLost as exc:
                    self._lost(exc)
                    continue
            with self._cv:
                # Every answer settles the checks asked before its request, not one a dispatch
                # admitted while it was on its way asked for: a new grant needs none.
                self._checks_done = max(self._checks_done, checks)
                if step == "check":
                    if answer == "yield" and self._turn is _Turn.HELD and self._held:
                        self._start_drain()
                elif step == "pass" and answer.startswith("ok"):   # the queued dispatch keeps it
                    self._turn = _Turn.HELD
                    self._cv.notify_all()
                    self._wake_async_locked()
                    # No longer than a renewal interval: nothing renews the turn meanwhile.
                    wait = min(self._pass_until - time.monotonic(), self._renew_every())
                    self._cv.wait_for(lambda: self._held, max(0.0, wait))
                elif answer == "released":
                    self._turn = _Turn.NONE
                else:
                    self._turn, self._losses = _Turn.HELD, 0
                self._cv.notify_all()
                self._wake_async_locked()

    def _request(self, step: str) -> str:
        """``step``'s requests to the controller, each bounded (under ``_talk``). A grant or a
        renewal answers with the lease's remaining time, which paces the renewals."""
        if self._controller_alive():
            pass
        elif step == "acquire":
            self._proc = None               # so a start that fails is a loss of its own
            self._proc = self._start()
        else:                               # a grant to pass, hand over or release died with it
            raise _ControllerLost(f"{step}: the controller exited")
        wait = self._drain_max_s + ANSWER_TIMEOUT_S
        if step == "acquire":
            return self._note_time(self._ask("acquire", wait))
        if step == "handover":
            return self._note_time(self._ask("handover", wait))
        if step == "release":
            return self._ask("release", ANSWER_TIMEOUT_S)
        if step == "check":
            return self._ask("check", ANSWER_TIMEOUT_S)
        # pass: the queued dispatch keeps the turn unless a peer is owed the GPU
        if (self._ask("check", ANSWER_TIMEOUT_S) == "yield" and not undead_worker_ages_s()):
            return self._ask("release", ANSWER_TIMEOUT_S)
        return self._note_time(self._ask("refresh", ANSWER_TIMEOUT_S))

    def _renew(self) -> None:
        """Restart the broker's deadline for the turn: work progressed (any thread)."""
        answer = self._quick("refresh")
        if answer is not None:
            self._note_time(answer)

    def _note_time(self, answer: str) -> str:
        """``granted MS`` or ``ok MS``: the lease runs MS more milliseconds from now."""
        ms = float(answer.split()[1])
        with self._cv:
            self._renewed = time.monotonic()
            if ms > 0:
                self._lease_s = ms / 1000
            lease_s, warned = self._lease_s, self._short_lease_warned
            # Once per configured lease: the broker reports the time left, a few ms under the
            # lease it was configured with, so a length within a second of the last is that one.
            warn = (lease_s is not None and round(lease_s) < MIN_LEASE_S
                    and (warned is None or abs(lease_s - warned) > 1.0))
            if warn:
                self._short_lease_warned = lease_s
                window = self.progress_window_s(float("inf"))
        if warn:
            log.warning("GPU broker: kernelbox's explicit_lease_ms is about %.0f s, under the "
                        "%.0f s KernelBox needs: the progress deadline of a dispatch becomes "
                        "%.1f s, so a longer item is stopped. Raise it in the broker's policy "
                        "(300000 by default)", lease_s, MIN_LEASE_S, window)
        return answer

    def _renew_every(self) -> float:
        return RENEW_MAX_S if self._lease_s is None else min(RENEW_MAX_S, self._lease_s / 4)

    # -- the controller ------------------------------------------------------------------------

    def _start(self) -> subprocess.Popen:
        """A new controller, connected to the broker (under ``_talk``)."""
        # The SDK alone on its path: the controller imports nothing of KernelBox.
        env = settings.child_env(PYTHONPATH=self._sdk)
        try:
            proc = subprocess.Popen(
                [sys.executable, "-s", "-B", str(CONTROLLER), self._socket, self._scope],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True, bufsize=1)
        except OSError as exc:
            raise _StartFailed(f"cannot start {CONTROLLER.name}: {exc}") from None
        ready = ""
        if select.select([proc.stdout], [], [], ANSWER_TIMEOUT_S)[0]:
            ready = proc.stdout.readline().strip()
        if ready != "ready":
            proc.kill()
            proc.wait()
            raise _StartFailed(ready or "the controller did not connect to the broker")
        return proc

    def _controller_alive(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    def _ask(self, command: str, timeout: float) -> str:
        """One request and its answer within ``timeout`` (under ``_talk``). Requests and answers
        alternate, so the pipe never buffers more than the one answer ``select`` waits for."""
        proc = self._proc
        if proc is None:
            raise _ControllerLost(f"{command}: no controller runs")
        try:
            proc.stdin.write(command + "\n")
            proc.stdin.flush()
            if not select.select([proc.stdout], [], [], timeout)[0]:
                raise _ControllerLost(f"no answer to {command} within {timeout:g} s")
            answer = proc.stdout.readline().strip()
        except (OSError, ValueError) as exc:
            raise _ControllerLost(f"{command}: {exc}") from None
        if not answer or answer.startswith("error"):
            raise _ControllerLost(f"{command}: {answer or 'the controller exited'}")
        return answer

    def _quick(self, command: str) -> "str | None":
        """A request that answers at once (check, refresh), made while a turn is held, when
        ``_sync`` makes only bounded ones. -> None when the controller is lost."""
        with self._talk:
            try:
                return self._ask(command, ANSWER_TIMEOUT_S)
            except _ControllerLost as exc:
                self._lost(exc)
                return None

    def _lost(self, exc: Exception) -> None:
        """The controller failed (under ``_talk``): stop it, which frees its grant in the broker
        once it has exited, and run without a turn until new demand starts a new controller. A
        request made after the controller was already lost and counted changes nothing."""
        proc = self._proc
        if proc is None and not isinstance(exc, _StartFailed):
            return
        if proc is not None:
            proc.kill()
            proc.wait()
        with self._cv:
            self._mark_lost(str(exc), proc)
            self._proc = None

    def _mark_lost(self, why: str, proc) -> None:
        """The turn is gone with controller ``proc``, or None when it failed to start (under
        ``_cv``). Every dispatch admitted before stays without one, and repeated losses wait longer
        and longer before new demand tries a new controller. A controller's death counts once,
        though a dispatch and ``_sync`` may both see it, and new demand may already have asked
        again in between."""
        if proc is not None and proc is self._lost_proc:
            return
        self._lost_proc = proc
        log.warning("GPU broker: %s; dispatches run without a turn until a new one is granted", why)
        self._losses += 1
        backoff = 0.0 if self._losses == 1 else min(RETRY_MAX_S, 0.5 * 2 ** (self._losses - 2))
        self._turn, self._epoch = _Turn.LOST, self._epoch + 1
        self._retry_at = time.monotonic() + backoff
        self._checks_done = self._checks_asked
        self._cv.notify_all()
        self._wake_async_locked()
