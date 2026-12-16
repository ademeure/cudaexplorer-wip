"""A pool of pre-started KernelBox workers that sessions check workers out of."""
from __future__ import annotations

import contextlib
import os
import threading
import time
import traceback

from . import _arena_pool, run_sanitizer
from ._worker_spawn import (
    _PRELOAD_S_PER_OTHER_DEVICE, _discard_ready_handle, _free_arenas_once_dead, _preload_worker_arenas,
    _spawn_worker_daemon,
    _terminate_worker_handle, _worker_checkout_wait_s, _worker_prealloc_wait_s, _worker_connect_timeout_s,
)


# the container's pool; single-use containers leave it None
_DEFAULT_WORKER_POOL = None


# A reserve worker this close to its idle exit is never handed out: it could exit before its
# caller connects.
_IDLE_EXIT_MARGIN_S = 10.0

# A ready worker that dies on its own is reaped at most this long after, and one nearing its
# idle exit is stopped and reaped at the margin above. Otherwise both would stay zombies until
# the next checkout.
_READY_WATCH_S = 60.0

# The most workers a pool keeps ready or starting while a batch says it will check out more
# (``expect``). Each holds its own CUDA context, so the cap bounds the GPU memory the look-ahead
# takes, and it matches the largest reserve a warm container may ask for.
_EXPECT_AHEAD_MAX = 4


def _handle_is_live(handle) -> bool:
    if handle.proc.poll() is not None:
        return False
    if getattr(handle, "sock", None) is not None:
        return True
    return bool(handle.sock_path and os.path.exists(handle.sock_path))


def _near_idle_exit(handle) -> bool:
    deadline = getattr(handle, "idle_deadline", None)
    return deadline is not None and time.monotonic() >= deadline - _IDLE_EXIT_MARGIN_S


#: how long a timed item's hold_refills waits for pool work in flight (a worker start, a reap)
#: before its first timed launch; phased timing waits the same (_session_phased.POOL_WAIT_S)
HOLD_WAIT_S = 30.0


def pool_overlap(info, phases=None) -> list:
    """What another context's pool work may have overlapped, from a ``hold_refills`` block's
    info: work still in flight when the hold's wait ended, and what the hold could not prevent
    (``during``). Empty when nothing did; ``phases`` names the timed phases it covers."""
    if not isinstance(info, dict):
        return []
    tag = {"phases": list(phases)} if phases else {}
    out = []
    if info.get("still_in_flight"):
        out.append({**tag, "in_flight": info["still_in_flight"]})
    if info.get("during"):
        out.append({**tag, "during": info["during"]})
    return out


def set_default_worker_pool(pool) -> None:
    """The caller owns the pool's lifetime; this registry never closes it."""
    global _DEFAULT_WORKER_POOL  # noqa: PLW0603 - the container's one registry, set at startup
    _DEFAULT_WORKER_POOL = pool


def default_worker_pool():
    """A pool whose pre-spawned clean worker a session checks out instead of
    paying spawn, CUDA init and arena map on its critical path."""
    return _DEFAULT_WORKER_POOL


class KernelWorkerPool:
    """Reserve of never-used worker daemons. A checked-out worker is
    single-use, so no module globals or daemon state cross task boundaries."""

    def __init__(self, reserve=1, max_reaping=64, profile_ncu=None,
                 prealloc_arenas=None, prealloc_limit=None, spawn_env=None,
                 defer_refill=False, idle_timeout_s=None, gpu_count=1,
                 side_prealloc_sizes=None):
        # refills use the install-time env, never a payload's; None keeps the live env
        self.spawn_env = dict(spawn_env) if spawn_env is not None else None
        self.reserve = max(0, int(reserve or 0))
        self.max_reaping = max(1, int(max_reaping or 1))
        self.profile_ncu = profile_ncu
        # Deferred pools refill only after their owner releases batch mappings.
        self.defer_refill = bool(defer_refill)
        # a reserve worker exits after this long unused (None: the daemon's spawn default)
        self.idle_timeout_s = idle_timeout_s
        # every worker of an N-GPU pool holds contexts on all N devices before its checkout, and
        # its preallocated arenas have a replica on each; a session takes one only when it runs
        # on the same count (dev.py), and a used worker is never handed out again
        if isinstance(gpu_count, bool) or not isinstance(gpu_count, int) or not 1 <= gpu_count <= 8:
            raise ValueError(f"KernelWorkerPool gpu_count must be an integer from 1 to 8, not {gpu_count!r}")
        self.gpu_count = gpu_count
        self.prealloc_arenas = ({**prealloc_arenas, "gpu_count": gpu_count}
                                if prealloc_arenas and gpu_count > 1 else prealloc_arenas)
        self._explicit_side_prealloc = bool(
            prealloc_arenas and prealloc_arenas.get("side_arena_sizes")
            and any(int(s) > 0 for s in prealloc_arenas["side_arena_sizes"]))
        self._side_prealloc_defaults = (
            tuple(int(s) for s in side_prealloc_sizes)
            if side_prealloc_sizes is not None else (0, 0, 0, 0))
        if len(self._side_prealloc_defaults) != 4:
            raise ValueError(f"side_prealloc_sizes must have 4 entries, got {len(self._side_prealloc_defaults)}")
        self._active_side_sizes = (
            tuple(int(s) for s in prealloc_arenas["side_arena_sizes"])
            if self._explicit_side_prealloc else (0, 0, 0, 0))
        if prealloc_limit is None:
            prealloc_limit = self.reserve
        self.prealloc_limit = max(0, min(self.reserve, int(prealloc_limit))) if prealloc_arenas else 0
        self._ready = []
        self._spawning = 0
        self._spawning_prealloc = 0
        self._preallocating_ready = 0
        self._reaping = 0
        self._reap_waiting = []     # discarded ready workers waiting for a reaper (max_reaping)
        self._closed = False
        self._last_error = None
        self._watching = False
        self._watch_wake = threading.Event()        # a new ready worker or close() ends the watcher's sleep
        self._cond = threading.Condition()
        self._holds = 0             # hold_refills blocks in progress: no spawn or reap starts meanwhile
        self._expected = []         # one [count] per expect() block: the checkouts it still expects
        self._discard_landing = 0   # spawns in flight that an ended expect() block no longer needs

    def start(self, *, wait=False, count=None):
        with self._cond:
            self._ensure_target_locked(target=count)
        if wait:
            self.wait_ready(count=count)

    def wait_ready(self, timeout_s=None, count=None):
        """Wait until ``count`` (by default the reserve) workers are ready, or no start is in
        flight -> False when ``timeout_s`` ran out first, or when the pool was closed with a start
        still in flight (as at the server's exit), else True."""
        if self.reserve <= 0:
            return True
        target = self.reserve if count is None else max(0, min(self.reserve, int(count)))
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        with self._cond:
            while (not self._closed and len(self._ready) < target
                   and (self._spawning > 0 or self._preallocating_ready > 0)):
                remaining = 0.1 if deadline is None else deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=min(0.1, remaining))
            if self._closed and (self._spawning > 0 or self._preallocating_ready > 0):
                return False
        return True

    @contextlib.contextmanager
    def expect(self, count, *, side_arena_sizes=None):
        """A batch that will check out ``count`` workers one after another (one per session that
        takes its worker from this pool). On entry the pool starts that many, up to
        _EXPECT_AHEAD_MAX counting the ones it has, all at once, and waits for the starts in
        flight for up to one start's connect-and-preload budget (_start_budget_s). Then it starts
        nothing new, and reaps nothing, until the block ends. A start still waiting for its
        worker's socket can outlast that wait and land during the block, so what keeps a worker
        start (a new CUDA context) out of a session's timed part is that item's own hold_refills,
        which waits longer and reports what it could not keep out. A checkout past the started
        ones spawns its own worker on its own path.
        Without this, every session after the first waited a whole worker start (about 0.25 s on
        RTX PRO 6000) because the reserve refills one worker at a time. Workers stay
        single-use: this only starts them sooner. However the block ends, the workers it started
        and nobody took are retired, so the pool goes back to its reserve rather than hold their
        CUDA contexts until they idle out, and then it refills to that reserve."""
        record = [max(0, int(count or 0))]
        held = False
        try:
            with self._cond:
                if side_arena_sizes is not None and any(int(s) > 0 for s in side_arena_sizes):
                    self._update_active_side_sizes_locked(side_arena_sizes)
                self._expected.append(record)
                if not self.defer_refill:
                    self._ensure_target_locked()
                # as close() waits; a start still waiting for its socket can outlast it
                deadline = time.monotonic() + self._start_budget_s()
                while ((self._spawning or self._preallocating_ready) and not self._closed
                       and time.monotonic() < deadline):
                    self._cond.wait(timeout=min(0.05, max(0.0, deadline - time.monotonic())))
                self._holds += 1
                held = True
            yield
        finally:
            with self._cond:
                self._expected = [r for r in self._expected if r is not record]
                self._trim_to_target_locked()
                if held:
                    self._holds -= 1
                    if not self._holds:
                        if not self.defer_refill:
                            self._ensure_target_locked()
                        self._watch_wake.set()      # the reaps the block deferred go now

    def _trim_to_target_locked(self):
        """Retire never-used workers past the target: ones still starting are discarded as they
        land (``_spawn_one``), then ready plain ones, so a preallocated worker stays."""
        extra = len(self._ready) + self._spawning + self._preallocating_ready - self._target_locked()
        landing = max(0, min(extra, self._spawning - self._discard_landing))
        self._discard_landing += landing
        extra -= landing
        if extra <= 0:
            return
        self._ready.sort(key=lambda h: getattr(h, "arena_state", None) is not None)
        for handle in self._ready[:extra]:
            self._reap_later_locked(handle)
        del self._ready[:extra]

    def _took_expected_locked(self):
        """A checkout handed out a worker: the oldest expect() block still counting has one less
        to come."""
        for record in self._expected:
            if record[0] > 0:
                record[0] -= 1
                return

    def _target_locked(self):
        """The workers to keep ready or starting: the reserve, or more while a batch expects
        more checkouts (``expect``)."""
        ahead = min(sum(r[0] for r in self._expected), _EXPECT_AHEAD_MAX)
        return max(self.reserve, ahead)

    def checkout(self, required_input_arena_size=None, required_output_arena_size=None,
                 required_side_arena_sizes=None):
        with self._cond:
            if self._closed:
                raise RuntimeError("KernelWorkerPool is closed")
        if self.reserve <= 0:
            return _spawn_worker_daemon(profile_ncu=self.profile_ncu, prealloc_arenas=self.prealloc_arenas)
        with self._cond:
            if self._closed:
                raise RuntimeError("KernelWorkerPool is closed")
            self._update_active_side_sizes_locked(required_side_arena_sizes)
            self._ensure_target_locked()
            required = (required_input_arena_size, required_output_arena_size,
                        required_side_arena_sizes)
            overall_deadline = time.monotonic() + self._wait_s(_worker_checkout_wait_s())
            prealloc_deadline = None
            if self._should_wait_for_prealloc_locked(required):
                # the checkout wait bounds in-flight refills too: a blocked
                # pre-exec refill must not keep the synchronous spawn away
                prealloc_deadline = min(time.monotonic() + self._wait_s(_worker_prealloc_wait_s()),
                                        overall_deadline)
            while (not self._ready and not self._closed
                   and (self._spawning > 0 or self._preallocating_ready > 0)
                   and time.monotonic() < overall_deadline):
                self._cond.wait(timeout=min(0.05, max(0.0, overall_deadline - time.monotonic())))
            if self._closed:
                raise RuntimeError("KernelWorkerPool is closed")
            while self._ready:
                self._sort_ready_for_checkout_locked(required)
                if (prealloc_deadline is not None and getattr(self._ready[0], "arena_state", None) is None
                        and self._should_wait_for_prealloc_locked(required)):
                    remaining = prealloc_deadline - time.monotonic()
                    if remaining > 0:
                        self._cond.wait(timeout=min(0.05, remaining))
                        continue
                handle = self._ready.pop(0)
                if _handle_is_live(handle) and not _near_idle_exit(handle):
                    self._took_expected_locked()
                    if not self.defer_refill:
                        self._ensure_target_locked()
                    return handle
                self._reap_later_locked(handle)
            self._ensure_target_locked()
        # no ready worker: spawn without preallocation, since an arena setup's
        # recvmsg has no deadline and must stay off the critical path
        handle = self._spawn_direct(None)
        with self._cond:
            closed = self._closed
            self._last_error = None             # the host starts workers again: refill
            self._took_expected_locked()
            if not self.defer_refill:
                self._ensure_target_locked()        # a no-op once closed
        if closed:
            _discard_ready_handle(handle)
            raise RuntimeError("KernelWorkerPool is closed")
        return handle

    def _wait_s(self, one_gpu_s):
        """A checkout's wait for pool work in flight. A refill of an N-GPU pool makes a context on
        each device (1.0 to 1.5 s for two on B200), and a worker spawned instead would
        make the same contexts on the item's path, so the wait grows with the count, up to the
        30 s ceiling of KBOX_WORKER_CHECKOUT_WAIT_S."""
        return min(one_gpu_s * self.gpu_count, max(one_gpu_s, 30.0))

    def _start_budget_s(self):
        """One worker start's budget once its worker's socket exists: the connect, handshake and
        arena setup, plus an N-GPU preload. expect() and close() wait this long for the starts in
        flight. A start still waiting for that socket has up to its own start budget
        (_worker_start_timeout_s, 30 s) and can outlast the wait."""
        return _worker_connect_timeout_s() + 1.0 + _PRELOAD_S_PER_OTHER_DEVICE * (self.gpu_count - 1)

    def close(self, timeout_s=None):
        if timeout_s is None:
            # not the 30 s ready budget, so a Modal exit handler finishes inside its 30 s;
            # a spawn still in flight discards its worker on its own thread once it sees closed.
            # An N-GPU preload's reply has more room (_preload_reply_budget_s: 19 s for 8 GPUs),
            # and the wait covers it.
            timeout_s = self._start_budget_s()
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._cond:
            self._closed = True
            ready = list(self._ready) + self._reap_waiting
            self._ready.clear()
            self._reap_waiting = []
            self._cond.notify_all()
        self._watch_wake.set()
        for handle in ready:
            _discard_ready_handle(handle)
        with self._cond:
            while (self._spawning > 0 or self._reaping > 0
                   or self._preallocating_ready > 0):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=min(0.1, remaining))

    def retire_unused(self, handle):
        """A worker checkout handed out that its session never used (a refusal came first): it is
        discarded on a reaper thread, so the refusal comes at once and none of its teardown (a
        preallocated worker's arena sync) runs on the session's thread. It goes back to no ready
        list, because its checkout already counted (_took_expected_locked, expect()). A closed
        pool drains no reap queue, so there it is discarded at once, as retire_used does."""
        with self._cond:
            closed = self._closed
            if not closed:
                self._reap_later_locked(handle)
        if closed:
            _discard_ready_handle(handle)

    def retire_used(self, handle):
        if handle is None:
            return
        proc = getattr(handle, "proc", None)
        sock_path = getattr(handle, "sock_path", None)
        fits_file = getattr(handle, "fits_path", None)
        sock = getattr(handle, "sock", None)
        # kill and unlink first, so a used worker cannot serve its old socket
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()
        with contextlib.suppress(Exception):  # an already reaped or foreign proc: the reaper decides
            if proc is not None and proc.poll() is None:
                proc.kill()
        for path in (sock_path, fits_file):
            if path:
                with contextlib.suppress(OSError):
                    os.unlink(path)
        with self._cond:
            while not self._closed and self._reaping >= self.max_reaping:
                self._cond.wait(timeout=0.05)
            closed = self._closed
            if not closed:
                # a reaper now, or the wait list when no thread can start: the handle carries the
                # session's arenas, which only a discard frees
                self._reap_later_locked(handle)
        if closed:
            # free only after confirmed death: a dying worker may still map named chunks
            _discard_ready_handle(handle)

    def _in_flight_locked(self):
        return {k: v for k, v in (("spawning", self._spawning),
                                  ("preallocating", self._preallocating_ready),
                                  ("reaping", self._reaping)) if v}

    @contextlib.contextmanager
    def hold_refills(self, *, wait_s=30.0):
        """Wait up to ``wait_s`` for the spawns, preallocations and reaps in flight, then start
        no new one until the block ends, when the pool refills to its target. Phased timing
        measures inside it, because a refill zeroes arenas
        and starts a worker that creates its own CUDA context, and GPU work from another context
        time-slices with the measured stream. The ready-worker watcher reaps nothing meanwhile
        either, because a reap tears a worker's context down and frees its arenas in this
        process's context. Yields ``{waited_s, in_flight, still_in_flight}``: what was in flight
        at the start, and what still was when the wait ended. When the block ends the same dict
        gains ``during``: the other-context GPU work the hold could not prevent (a ready worker
        whose own idle exit fell inside it, or work still in flight at its end), empty when
        there was none."""
        t0 = time.monotonic()
        with self._cond:
            self._holds += 1
            before = self._in_flight_locked()
            deadline = t0 + max(0.0, float(wait_s))
            while self._in_flight_locked() and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=min(0.05, remaining))
            info = {"waited_s": round(time.monotonic() - t0, 3), "in_flight": before,
                    "still_in_flight": self._in_flight_locked()}
            t_held = time.monotonic()
            dead_before = {id(h) for h in self._ready if h.proc.poll() is not None}
        try:
            yield info
        finally:
            with self._cond:
                now = time.monotonic()
                during = []
                for h in self._ready:
                    dl = getattr(h, "idle_deadline", None)
                    if (dl is not None and t_held <= dl <= now) or (
                            id(h) not in dead_before and h.proc.poll() is not None):
                        # its daemon exits on its own idle timeout, and its context goes with it
                        during.append({"what": "a ready worker's own idle exit fell inside the "
                                               "hold", "pid": getattr(h.proc, "pid", None)})
                busy = self._in_flight_locked()
                if busy:
                    during.append({"what": "pool work in flight as the hold ended",
                                   "in_flight": busy})
                info["during"] = during
                self._holds -= 1
                if not self._holds:
                    if not self.defer_refill:
                        self._ensure_target_locked()
                    self._watch_wake.set()      # the reaps the hold deferred go now

    def force_refill(self):
        """A dev server's test hook (benchmark.phased_dev.force_refill, docs/design/
        PHASED_TIMING.md §13.2): start one refill now, exactly as a checkout starts one, past any
        hold_refills block and the reserve's target, so a measurement can show what a refill
        during the measured phase does. Returns a dict the refill's thread fills in: ``t0`` and
        ``t1`` (monotonic s; ``t1`` None while it runs), ``prealloc`` and ``error``."""
        info = {"t0": time.monotonic(), "t1": None, "prealloc": False, "error": None}
        with self._cond:
            if self._closed:
                info["error"] = "the pool is closed"
                info["t1"] = info["t0"]
                return info
            prealloc_this = bool(self.prealloc_arenas) and self.prealloc_limit > 0
            info["prealloc"] = prealloc_this
            earlier = self._last_error
            self._spawning += 1
            if prealloc_this:
                self._spawning_prealloc += 1

        def run():
            try:
                self._spawn_one(prealloc_this)
                with self._cond:
                    err = self._last_error
                if err is not None and err is not earlier:
                    info["error"] = f"{type(err).__name__}: {err}"[:300]
            finally:
                info["t1"] = time.monotonic()
        threading.Thread(target=run, daemon=True, name="kbox-worker-forced-refill").start()
        return info

    def ready_sockets(self) -> dict:
        """{socket path: daemon process} of the ready workers whose daemon is alive now. A warm
        profile's cleanup reads it at the start of its hold (kernelbox._warm_profile_guard): a
        ready worker whose daemon exits on its own idle timeout during the hold (``hold_refills``'
        ``during``) removes its socket, and only such a socket may go. A worker whose daemon is
        already dead is left out."""
        with self._cond:
            return {h.sock_path: h.proc for h in self._ready
                    if getattr(h, "sock_path", None) and h.proc.poll() is None}

    def stats(self):
        with self._cond:
            return {
                "reserve": self.reserve,
                "defer_refill": self.defer_refill,
                "ready": len(self._ready),
                "ready_prealloc": self._ready_prealloc_locked(),
                "spawning": self._spawning,
                "spawning_prealloc": self._spawning_prealloc,
                "preallocating_ready": self._preallocating_ready,
                "reaping": self._reaping,
                "reap_waiting": len(self._reap_waiting),
                "closed": self._closed,
                "profile_ncu": bool(self.profile_ncu),
                "prealloc_arenas": bool(self.prealloc_arenas),
                "prealloc_limit": self.prealloc_limit,
                "last_error": (str(self._last_error)
                               if self._last_error is not None else None),
            }

    def _ready_prealloc_locked(self):
        return sum(1 for handle in self._ready
                   if getattr(handle, "arena_state", None) is not None)

    @staticmethod
    def _arena_state_fits(arena_state, required):
        """Preallocated arenas at least ``required`` = (input, output[, side_sizes]); None fits any."""
        if not arena_state:
            return False
        req_in, req_out = required[0], required[1]
        if req_in is None or req_out is None:
            return True
        if (int(arena_state.get("input_arena_size", 0)) < int(req_in)
                or int(arena_state.get("output_arena_size", 0)) < int(req_out)):
            return False
        req_sides = required[2] if len(required) > 2 else None
        if req_sides and any(req_sides):
            state_sides = arena_state.get("side_arena_sizes") or (0, 0, 0, 0)
            if len(state_sides) < 4:
                return False
            return all(int(state_sides[k]) >= int(req_sides[k]) for k in range(4))
        return True

    def _effective_prealloc_arenas_locked(self):
        if not self.prealloc_arenas:
            return None
        base = dict(self.prealloc_arenas)
        active = getattr(self, "_active_side_sizes", (0, 0, 0, 0))
        explicit = getattr(self, "_explicit_side_prealloc", False)
        if any(active):
            base["side_arena_sizes"] = active
        elif not explicit:
            base.pop("side_arena_sizes", None)
        return base

    def _update_active_side_sizes_locked(self, required_side_arena_sizes):
        explicit = getattr(self, "_explicit_side_prealloc", False)
        defaults = getattr(self, "_side_prealloc_defaults", (0, 0, 0, 0))
        if required_side_arena_sizes and any(int(s) > 0 for s in required_side_arena_sizes):
            if any(defaults):
                cap = _arena_pool.side_cap_bytes()
                prev = getattr(self, "_active_side_sizes", (0, 0, 0, 0))
                adaptive = []
                for k in range(4):
                    req = int(required_side_arena_sizes[k])
                    prior = int(prev[k]) if k < len(prev) else 0
                    if req > 0 or prior > 0:
                        target = max(req, prior, defaults[k])
                        adaptive.append(min(cap, target) if cap > 0 else target)
                    else:
                        adaptive.append(0)
                if cap > 0:
                    # Keep (s_in + s_out) per die within the per-side pool cap so sticky
                    # high-water growth never evicts a sibling slot from _arena_pool.
                    for d in (0, 1):
                        s_in, s_out = 2 * d, 2 * d + 1
                        if adaptive[s_in] + adaptive[s_out] <= cap:
                            continue
                        req_in = int(required_side_arena_sizes[s_in])
                        req_out = int(required_side_arena_sizes[s_out])
                        if req_in > 0 and req_out == 0:
                            rem = cap - adaptive[s_in]
                            adaptive[s_out] = rem if rem >= defaults[s_out] else 0
                        elif req_out > 0 and req_in == 0:
                            rem = cap - adaptive[s_out]
                            adaptive[s_in] = rem if rem >= defaults[s_in] else 0
                        elif req_in > 0 and req_out > 0:
                            cur_in = min(cap, max(req_in, defaults[s_in]))
                            cur_out = min(cap, max(req_out, defaults[s_out]))
                            if cur_in + cur_out <= cap:
                                adaptive[s_in] = min(adaptive[s_in], cap - cur_out)
                                adaptive[s_out] = min(adaptive[s_out], cap - adaptive[s_in])
                            else:
                                adaptive[s_in] = cur_in
                                adaptive[s_out] = cur_out
                self._active_side_sizes = tuple(adaptive)
        elif not explicit:
            self._active_side_sizes = (0, 0, 0, 0)

    def _sort_ready_for_checkout_locked(self, required):
        """For unplaced checkouts: fitting 2-arena workers first, then side-arena workers, then
        plain ones. For placed checkouts: fitting side-arena workers first, then fitting 2-arena
        workers (which append missing side slots), then plain ones, then side-mapped workers whose
        in/out fit (which replace outgrown side slots without remapping in/out)."""
        want_sides = bool(len(required) > 2 and required[2] and any(int(s) > 0 for s in required[2]))
        req_unplaced = (required[0], required[1])
        has_fit = any(self._arena_state_fits(getattr(h, "arena_state", None), required)
                      or (want_sides and self._arena_state_fits(getattr(h, "arena_state", None), req_unplaced))
                      for h in self._ready)

        def preference(handle):
            arena_state = getattr(handle, "arena_state", None)
            has_side_mapped = bool(arena_state and any(
                int(s) > 0 for s in (arena_state.get("side_arena_sizes") or ())))
            if want_sides:
                if self._arena_state_fits(arena_state, required):
                    return 0
                if not has_side_mapped and self._arena_state_fits(arena_state, req_unplaced):
                    return 1
                if arena_state is None:
                    return 2 if has_fit else 0
                if self._arena_state_fits(arena_state, req_unplaced):
                    return 3
                return 4
            if self._arena_state_fits(arena_state, req_unplaced):
                return 1 if has_side_mapped else 0
            return 3 if arena_state is not None else 2 if has_fit else 0
        self._ready.sort(key=preference)

    def _should_prealloc_next_locked(self):
        return bool(self.prealloc_arenas) and self.prealloc_limit > 0 and (
            self._ready_prealloc_locked() + self._spawning_prealloc + self._preallocating_ready
            < self.prealloc_limit)

    def _should_wait_for_prealloc_locked(self, required):
        """A preallocating worker that would fit is on its way and no ready one fits."""
        if self._spawning_prealloc <= 0 and self._preallocating_ready <= 0:
            return False
        effective = self._effective_prealloc_arenas_locked()
        if (required[0] is None or required[1] is None
                or not self._arena_state_fits(effective, required)):
            return False
        return not any(self._arena_state_fits(getattr(h, "arena_state", None), required)
                       for h in self._ready)

    def _ensure_target_locked(self, target=None):
        # no run takes a pooled worker while the deploy-wide sanitizer is on
        # (one_off_eval._build_session), so none is pre-started then; nor after a start the host
        # refused for good (retryable False: HMM on, no Landlock), where each start would make a
        # CUDA context only to be refused again; a checkout's own start then names the refusal,
        # and one that works lets the reserve fill again
        if self._closed or self.reserve <= 0 or run_sanitizer.deploy_wide() or self._holds \
                or getattr(self._last_error, "retryable", True) is False:
            return
        target = self._target_locked() if target is None else max(0, min(self.reserve, int(target)))
        self._drop_expired_ready_locked()
        self._promote_ready_workers_locked()
        for _ in range(target - len(self._ready) - self._spawning - self._preallocating_ready):
            prealloc_this = self._should_prealloc_next_locked()
            self._spawning += 1
            if prealloc_this:
                self._spawning_prealloc += 1
            try:
                threading.Thread(target=self._spawn_one, args=(prealloc_this,), daemon=True,
                                 name="kbox-worker-reserve").start()
            except BaseException:
                # no thread to be had: this start never began, so it must not count as in
                # flight, or checkouts, wait_ready and close() would wait for it to their bounds
                self._spawning -= 1
                if prealloc_this:
                    self._spawning_prealloc -= 1
                raise

    def _drop_expired_ready_locked(self):
        """Reap reserve workers that left on their idle timeout, or soon will, so the refill
        replaces them rather than counting them."""
        live, expired = [], []
        for h in self._ready:
            if h.proc.poll() is None and not _near_idle_exit(h):
                live.append(h)
            else:
                expired.append(h)
        self._ready = live
        for handle in expired:
            self._reap_later_locked(handle)

    def _reap_later_locked(self, handle):
        """Discard a ready worker on a reaper thread: freeing a preallocated worker's arenas
        syncs the parent context, which can take a minute and must not hold the pool lock.
        With max_reaping threads busy, the next one to finish takes it."""
        if self._reaping >= self.max_reaping:
            self._reap_waiting.append(handle)
            return
        self._reaping += 1
        try:
            threading.Thread(target=self._reap_one, args=(handle,), daemon=True,
                             name="kbox-worker-reaper").start()
        except RuntimeError:                     # no thread to be had: a later reaper or close()
            self._reaping -= 1
            self._reap_waiting.append(handle)

    def _promote_ready_workers_locked(self):
        while self._should_prealloc_next_locked():
            idx = next((i for i, h in enumerate(self._ready)
                        if getattr(h, "arena_state", None) is None), None)
            if idx is None:
                return
            handle = self._ready.pop(idx)
            self._preallocating_ready += 1
            threading.Thread(target=self._prealloc_ready_worker, args=(handle,), daemon=True,
                             name="kbox-worker-prealloc").start()

    def _prealloc_ready_worker(self, handle):
        promoted = error = None
        with self._cond:
            prealloc = self._effective_prealloc_arenas_locked() or self.prealloc_arenas
        try:
            if _handle_is_live(handle):
                prealloc_sides = prealloc.get("side_arena_sizes")
                prealloc_kw = {"gpu_count": prealloc.get("gpu_count", 1)}
                if prealloc_sides and any(prealloc_sides):
                    prealloc_kw["side_arena_sizes"] = prealloc_sides
                handle_sock = getattr(handle, "sock", None)
                if handle_sock is not None:
                    prealloc_kw["sock"] = handle_sock
                arena_state = _preload_worker_arenas(
                    handle.sock_path, prealloc.get("input_arena_size", 0),
                    prealloc.get("output_arena_size", 0), proc=handle.proc,
                    **prealloc_kw)
                promoted = handle._replace(arena_state=arena_state)
            else:
                _terminate_worker_handle(handle, force=True)
        except BaseException as exc:
            error = exc
            _discard_ready_handle(handle)       # the worker dies first
            _free_arenas_once_dead(handle.proc, getattr(exc, "_kbox_arenas", None))
        with self._cond:
            self._preallocating_ready -= 1
            close_handle = self._add_ready_locked(promoted, error)
            self._ensure_target_locked()
        if close_handle is not None:
            _discard_ready_handle(close_handle)

    def _add_ready_locked(self, handle, error):
        """Make a new worker ready and keep why one failed -> the worker to discard when closed."""
        if self._closed:
            return handle
        if handle is not None:
            self._ready.append(handle)
            self._watch_ready_locked()
        if error is not None:
            self._last_error = error
        self._cond.notify_all()
        return None

    def _watch_ready_locked(self):
        """Start the thread that reaps ready workers as they leave, or wake the running one, since
        a worker that took longer to start can carry an earlier deadline. Without it, a quiet
        server kept each exited reserve worker as a zombie until its next checkout."""
        if self._closed:
            return
        if self._watching:
            self._watch_wake.set()
            return
        self._watching = True
        try:
            threading.Thread(target=self._watch_ready, daemon=True,
                             name="kbox-worker-watch").start()
        except RuntimeError:                     # no thread to be had: the next checkout reaps them
            self._watching = False

    def _watch_ready(self):
        """Sleep until the next ready worker's idle-exit margin or the next poll, then reap what
        left. This never refills, so a quiet pool ends empty and its GPU memory stays free. A
        worker left waiting because its reaper thread could not start gets another try at each
        poll."""
        def margins():
            return [h.idle_deadline - _IDLE_EXIT_MARGIN_S for h in self._ready
                    if getattr(h, "idle_deadline", None) is not None]
        next_poll = time.monotonic() + _READY_WATCH_S
        try:
            while True:
                with self._cond:
                    self._watch_wake.clear()     # an add or close after this ends the wait below
                    now = time.monotonic()
                    if not self._closed and (now >= next_poll or any(m <= now for m in margins())):
                        # While a phased measurement holds the pool, a reap would tear a context
                        # down and free arenas in this process's context (§6.3): it waits, and
                        # the hold's end wakes this thread.
                        if not self._holds:
                            self._drop_expired_ready_locked()
                            if now >= next_poll and self._reap_waiting and not self._reaping:
                                self._reap_later_locked(self._reap_waiting.pop(0))
                        next_poll = now + _READY_WATCH_S
                    stranded = self._reap_waiting and not self._reaping
                    if self._closed or not (self._ready or stranded):
                        self._watching = False
                        return
                    # only a test that patches _near_idle_exit keeps a worker past its margin: it
                    # waits for the next poll rather than spinning
                    due = min([next_poll] + [m for m in margins() if m > now])
                self._watch_wake.wait(timeout=due - now)
        except BaseException:
            with self._cond:
                self._watching = False           # the next ready worker starts a new watcher
            raise

    def _spawn_direct(self, prealloc_arenas):
        """Frozen pool env and preallocated arenas; posix_spawn unless ncu needs fork/exec."""
        idle = {} if self.idle_timeout_s is None else {"idle_timeout_s": self.idle_timeout_s}
        return _spawn_worker_daemon(
            profile_ncu=self.profile_ncu,
            prealloc_arenas=prealloc_arenas or None,
            env_override=self.spawn_env, allow_posix_spawn=self.profile_ncu is None, **idle)

    def _spawn_one(self, prealloc_this=False):
        """Start one worker and make it ready. The start stops counting as in flight in the lock
        hold that decides what becomes of its worker, so no reader counts one worker both as ready
        and as spawning. A worker that must be discarded is the exception: its start
        counts until the discard ends, because close() waits for it."""
        handle = error = None
        if prealloc_this:
            with self._cond:
                prealloc = self._effective_prealloc_arenas_locked()
        else:
            prealloc = None
        try:
            handle = self._spawn_direct(prealloc if prealloc_this else None)
        except BaseException as exc:
            error = exc
        with self._cond:
            if self._discard_landing > 0:
                # an ended expect() block started it and needs it no more (a failed start takes its
                # mark too; the reported case is a way a mark can still outlive the spawns in flight)
                self._discard_landing -= 1
                close_handle = handle
            else:
                close_handle = self._add_ready_locked(handle, error)
            if close_handle is None:
                self._end_spawn_locked(handle, prealloc_this)
        if close_handle is not None:
            try:
                _discard_ready_handle(close_handle)
            finally:                # a discard that raised must not leave its start in flight
                with self._cond:
                    self._end_spawn_locked(handle, prealloc_this)

    def _end_spawn_locked(self, handle, prealloc_this):
        self._spawning -= 1
        if prealloc_this:
            self._spawning_prealloc -= 1
        self._cond.notify_all()
        if handle is not None and not self.defer_refill:
            self._ensure_target_locked()            # a no-op once closed

    def _reap_one(self, handle):
        """Discard ``handle``, then each worker waiting for a reaper. The count drops in the lock
        hold that finds the wait list empty, so a worker queued meanwhile is never stranded."""
        while True:
            try:
                _discard_ready_handle(handle)
            except Exception:                    # noqa: BLE001 - the waiting workers still go
                traceback.print_exc()
            except BaseException:
                # none is expected on a daemon thread; the waiting workers still get a reaper
                with self._cond:
                    self._reaping -= 1
                    if self._reap_waiting:
                        self._reap_later_locked(self._reap_waiting.pop(0))
                    self._cond.notify_all()
                raise
            with self._cond:
                if not self._reap_waiting:
                    self._reaping -= 1
                    self._cond.notify_all()
                    return
                handle = self._reap_waiting.pop(0)
