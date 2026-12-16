"""Bounded per-ServerState CPU worker pool for heavy MCP validation, hashing, and crypto.

Keeps asyncio's default executor reserved for GPU dispatches and Modal RPCs while enforcing a
strict cap on combined submitted + running tasks, propagating per-request ContextVars, and
avoiding os.register_at_fork hooks by binding worker and lock state lazily to each PID.
"""
from __future__ import annotations

import asyncio
import collections
import contextvars
import os
import queue
import threading

INLINE_THRESHOLD_BYTES = 64 << 10
DEFAULT_MAX_PENDING = 32


class CpuPoolBusy(RuntimeError):
    """Raised when CpuPool's combined submitted + running capacity is full."""

    def __init__(self, max_pending: int):
        from kernelbox.failures import ErrorCode
        self.code = ErrorCode.CPU_POOL_BUSY
        self.retry_after_s = 1.0
        super().__init__(
            f"busy: CPU validation pool is full ({max_pending} tasks in flight); retry shortly."
        )


def _run_box(box: list):
    ctx, fn, args, kwargs = box
    box.clear()
    return ctx.run(fn, *args, **kwargs)


def _finish_future(afut: asyncio.Future) -> None:
    if not afut.done():
        afut.set_result(None)


def _cancel_future(afut: asyncio.Future) -> None:
    if not afut.done():
        afut.cancel()


def _schedule_wake(afut: asyncio.Future, *, cancel: bool = False) -> None:
    if afut.done():
        return
    cb = _cancel_future if cancel else _finish_future
    try:
        afut.get_loop().call_soon_threadsafe(cb, afut)
    except RuntimeError:
        pass  # event loop already closed


def approx_payload_bytes(obj, *, cap: int = INLINE_THRESHOLD_BYTES) -> int:
    """Cheaply estimate whether a JSON-like payload crosses ``cap`` without serializing it."""
    total = 0
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            total += len(cur) + 2
        elif isinstance(cur, (bytes, bytearray, memoryview)):
            total += len(cur)
        elif isinstance(cur, dict):
            total += 2 + 4 * len(cur)
            if total >= cap:
                return total
            for k, v in cur.items():
                if isinstance(k, str):
                    total += len(k) + 2
                if total >= cap:
                    return total
                stack.append(v)
            continue
        elif isinstance(cur, (list, tuple)):
            total += 2 + 2 * len(cur)
            if total >= cap:
                return total
            stack.extend(cur)
            continue
        else:
            total += 8
        if total >= cap:
            return total
    return total


class _PoolState:
    """Per-PID runtime state so post-fork children never touch inherited parent locks."""

    __slots__ = (
        "pid",
        "lock",
        "wake",
        "drop_bin",
        "busy",
        "worker_tokens",
        "spawning_tokens",
        "next_id",
        "pending",
        "orphans",
        "closed",
    )

    def __init__(self, pid: int, *, closed: bool = False):
        self.pid = pid
        self.lock = threading.RLock()
        self.wake: queue.SimpleQueue = queue.SimpleQueue()
        self.drop_bin: list[list] = []
        self.busy = 0
        self.worker_tokens: set[object] = set()
        self.spawning_tokens: set[object] = set()
        self.next_id = 0
        self.pending: collections.OrderedDict = collections.OrderedDict()
        self.orphans: collections.OrderedDict = collections.OrderedDict()
        self.closed = closed


class CpuPool:
    """Bounded PID-safe worker thread pool owned by ServerState."""

    def __init__(self, *, max_workers: int | None = None,
                 max_pending: int = DEFAULT_MAX_PENDING):
        cpus = os.cpu_count() or 2
        self._max_workers = max(2, min(4, cpus)) if max_workers is None else max(1, int(max_workers))
        self._max_pending = max(1, int(max_pending))
        cur_pid = os.getpid()
        ps = _PoolState(cur_pid)
        self._state = ps
        self._states: dict[int, _PoolState] = {cur_pid: ps}
        self._thread_seq = 0

    def _get_state(self) -> _PoolState:
        cur_pid = os.getpid()
        ps = self._states.get(cur_pid)
        if ps is None:
            # dict.setdefault is atomic under the GIL so racing child threads share one fresh state.
            ps = self._states.setdefault(cur_pid, _PoolState(cur_pid, closed=self._state.closed))
            self._state = ps
            for old_pid in list(self._states):
                if old_pid != cur_pid:
                    self._states.pop(old_pid, None)
        return ps

    @property
    def _lock(self) -> threading.RLock:
        return self._get_state().lock

    @property
    def _busy(self) -> int:
        return self._get_state().busy

    @_busy.setter
    def _busy(self, value: int) -> None:
        self._get_state().busy = value

    @property
    def _pending(self) -> collections.OrderedDict:
        return self._get_state().pending

    @_pending.setter
    def _pending(self, value: collections.OrderedDict) -> None:
        self._get_state().pending = value

    @property
    def _orphans(self) -> collections.OrderedDict:
        return self._get_state().orphans

    @property
    def _worker_tokens(self) -> set[object]:
        return self._get_state().worker_tokens

    @_worker_tokens.setter
    def _worker_tokens(self, value: set[object]) -> None:
        self._get_state().worker_tokens = value

    @property
    def _spawning_tokens(self) -> set[object]:
        return self._get_state().spawning_tokens

    @property
    def _workers(self) -> int:
        return len(self._get_state().worker_tokens)

    @property
    def _spawning(self) -> int:
        return len(self._get_state().spawning_tokens)

    @property
    def _starting(self) -> int:
        return len(self._get_state().spawning_tokens)

    @property
    def _closed(self) -> bool:
        return self._get_state().closed

    def _notify_worker(self, ps: _PoolState) -> None:
        if ps.wake.qsize() < self._max_workers:
            ps.wake.put(None)

    def _wait_worker(self, ps: _PoolState) -> None:
        ps.wake.get()

    def _defer_clear(self, ps: _PoolState, items: list) -> None:
        if items:
            ps.drop_bin.append(items)

    def _drain_drop_bin(self, ps: _PoolState) -> None:
        if ps.lock._is_owned():
            return
        while True:
            with ps.lock:
                if not ps.drop_bin:
                    return
                to_drop = ps.drop_bin
                ps.drop_bin = []
            if ps.lock._is_owned():
                with ps.lock:
                    ps.drop_bin.extend(to_drop)
                return
            for lst in to_drop:
                lst.clear()
            to_drop.clear()

    def _move_pending_to_orphans_locked(self, ps: _PoolState, exc: BaseException) -> None:
        for entry in tuple(ps.pending.values()):
            if not entry[2][0] and not entry[0].cancelled():
                entry[2][1] = exc
        ps.orphans.update(ps.pending)
        ps.pending.clear()

    def _drain_orphans(self, ps: _PoolState) -> None:
        while True:
            with ps.lock:
                if not ps.orphans:
                    return
                k, entry = ps.orphans.popitem(last=False)
                self._defer_clear(ps, entry[1])
            try:
                self._drain_drop_bin(ps)
                _schedule_wake(entry[0])
            except BaseException:
                with ps.lock:
                    ps.orphans[k] = entry
                raise

    @property
    def in_flight(self) -> int:
        ps = self._get_state()
        with ps.lock:
            count = ps.busy + len(ps.pending) + len(ps.spawning_tokens)
        self._drain_drop_bin(ps)
        return count

    def _worker_loop(self, ps: _PoolState, slot: list[int], tok: object) -> None:
        worker_exc: BaseException | None = None
        try:
            with ps.lock:
                if slot[0] == 2:
                    ps.worker_tokens.discard(tok)
                    return
                ps.worker_tokens.add(tok)
                slot[0] = 1
            self._drain_drop_bin(ps)
            while True:
                job_id = 0
                entry = None
                busy_held = False
                woke = False
                try:
                    with ps.lock:
                        if ps.closed:
                            ps.wake.put(None)
                            return
                        if ps.pending:
                            job_id, entry = ps.pending.popitem(last=False)
                            ps.busy += 1
                            busy_held = True
                    if entry is None:
                        self._wait_worker(ps)
                        continue
                    res = None
                    exc_obj: BaseException | None = None
                    box = entry[1]
                    state = entry[2]
                    out = entry[3]
                    with ps.lock:
                        already_cancelled = state[0] or entry[0].cancelled()
                    if already_cancelled:
                        box.clear()
                    else:
                        try:
                            res = _run_box(box)
                        except BaseException as exc:  # noqa: BLE001 — forwarded via boxed state
                            exc_obj = exc
                    with ps.lock:
                        if not already_cancelled and not state[0] and not entry[0].cancelled():
                            if exc_obj is not None:
                                out.append(False)
                                out.append(exc_obj)
                            else:
                                out.append(True)
                                out.append(res)
                        # Release capacity before waking afut waiters so sequential calls see in_flight updated.
                        if busy_held and ps.busy > 0:
                            ps.busy -= 1
                        busy_held = False
                finally:
                    if busy_held:
                        with ps.lock:
                            if ps.busy > 0:
                                ps.busy -= 1
                        busy_held = False
                    res = None
                    exc_obj = None
                    box = state = out = None
                    if entry is not None:
                        try:
                            _schedule_wake(entry[0])
                            woke = True
                        finally:
                            if not woke:
                                with ps.lock:
                                    if not entry[2][0] and entry[2][1] is None and not entry[3]:
                                        entry[2][1] = RuntimeError("CpuPool worker exited unexpectedly")
                                    ps.orphans[job_id] = entry
                            entry = None
        except BaseException as exc:
            worker_exc = exc
            raise
        finally:
            has_orphans = False
            with ps.lock:
                slot[0] = 2
                ps.worker_tokens.discard(tok)
                if ps.closed:
                    ps.wake.put(None)
                elif not ps.worker_tokens and not ps.spawning_tokens and ps.pending:
                    err = worker_exc if worker_exc is not None else RuntimeError("CpuPool worker exited unexpectedly")
                    self._move_pending_to_orphans_locked(ps, err)
                has_orphans = bool(ps.orphans)
            self._drain_drop_bin(ps)
            if has_orphans:
                self._drain_orphans(ps)

    async def run(self, fn, *args, **kwargs):
        """Run ``fn(*args, **kwargs)`` on the bounded pool with caller ContextVars propagated."""
        ps = self._get_state()
        ctx = contextvars.copy_context()
        box = [ctx, fn, args, kwargs]
        # Clear argument refs before any await so cancellation at eager-yield or wait retains none.
        ctx = fn = args = kwargs = None
        if ps.lock._is_owned():
            # Yield out of synchronous re-entrant calls (e.g., eager_task_factory inside GC __del__).
            try:
                await asyncio.sleep(0)
            except BaseException:
                ps = self._get_state()
                with ps.lock:
                    self._defer_clear(ps, box)
                self._drain_drop_bin(ps)
                raise
            ps = self._get_state()
        loop = asyncio.get_running_loop()
        afut = loop.create_future()
        state: list = [False, None]
        out: list = []
        entry = [afut, box, state, out]
        if ps.orphans:
            self._drain_orphans(ps)
        job_id = 0
        spawn_seq: int | None = None
        slot = [0]
        tok = object()
        try:
            with ps.lock:
                if ps.closed:
                    raise RuntimeError("CpuPool is closed")
                in_flight_now = ps.busy + len(ps.pending) + len(ps.spawning_tokens)
                if in_flight_now >= self._max_pending:
                    raise CpuPoolBusy(self._max_pending)
                total_workers = len(ps.worker_tokens) + sum(
                    1 for t in ps.spawning_tokens if t not in ps.worker_tokens
                )
                if total_workers < self._max_workers and (in_flight_now + 1 > total_workers):
                    ps.spawning_tokens.add(tok)
                    spawn_seq = self._thread_seq
                    self._thread_seq += 1
                else:
                    ps.next_id += 1
                    job_id = ps.next_id
                    ps.pending[job_id] = entry
                    if ps.closed:
                        if ps.pending.pop(job_id, None) is not None:
                            self._defer_clear(ps, entry[1])
                        job_id = 0
                        raise RuntimeError("CpuPool is closed")
                    self._notify_worker(ps)
            self._drain_drop_bin(ps)

            if spawn_seq is not None:
                t = threading.Thread(
                    target=self._worker_loop,
                    args=(ps, slot, tok),
                    name=f"kbox-mcp-cpu-{spawn_seq}",
                    daemon=True,
                )
                t.start()
                with ps.lock:
                    if slot[0] == 2:
                        raise RuntimeError("CpuPool worker exited before starting")
                    if slot[0] == 0:
                        ps.worker_tokens.add(tok)
                        slot[0] = 1
                    ps.spawning_tokens.discard(tok)
                    if ps.closed:
                        raise RuntimeError("CpuPool is closed")
                    ps.next_id += 1
                    job_id = ps.next_id
                    ps.pending[job_id] = entry
                    if ps.closed:
                        if ps.pending.pop(job_id, None) is not None:
                            self._defer_clear(ps, entry[1])
                        job_id = 0
                        raise RuntimeError("CpuPool is closed")
                    self._notify_worker(ps)
                self._drain_drop_bin(ps)
        except BaseException as run_exc:
            has_orphans = False
            job_handled = False
            box_queued = False
            interrupted: BaseException | None = None
            while True:
                try:
                    with ps.lock:
                        if slot[0] == 0 and tok not in ps.worker_tokens:
                            # Abort any OS thread started right before interrupt before dropping spawning_tokens.
                            slot[0] = 2
                        ps.spawning_tokens.discard(tok)
                        if job_id and not job_handled:
                            state[0] = True
                            removed_self = ps.pending.pop(job_id, None)
                            job_handled = True
                            if removed_self is not None:
                                self._defer_clear(ps, box)
                            box_queued = True
                        elif not job_id and not box_queued:
                            self._defer_clear(ps, box)
                            box_queued = True
                        if not ps.closed and not ps.worker_tokens and not ps.spawning_tokens and ps.pending:
                            self._move_pending_to_orphans_locked(ps, run_exc)
                        has_orphans = bool(ps.orphans)
                    break
                except KeyboardInterrupt as ki:
                    interrupted = ki
            self._drain_drop_bin(ps)
            if has_orphans:
                self._drain_orphans(ps)
            if interrupted is not None:
                raise interrupted from run_exc
            raise

        try:
            await afut
        except BaseException as wait_exc:
            state[0] = True
            if not afut.done():
                afut.cancel()
            cleanup_done = False
            interrupted = None
            while True:
                try:
                    with ps.lock:
                        if state[1] is not None:
                            self._defer_clear(ps, [state[1]])
                            state[1] = None
                        if out:
                            self._defer_clear(ps, list(out))
                            out.clear()
                        if not cleanup_done:
                            cleanup_done = True
                            removed_entry = ps.pending.pop(job_id, None)
                            if removed_entry is None:
                                removed_entry = ps.orphans.pop(job_id, None)
                            if removed_entry is not None:
                                self._defer_clear(ps, removed_entry[1])
                    break
                except KeyboardInterrupt as ki:
                    interrupted = ki
            self._drain_drop_bin(ps)
            if interrupted is not None:
                raise interrupted from wait_exc
            raise

        with ps.lock:
            orphan_err = state[1]
            state[1] = None
            if orphan_err is not None:
                if out:
                    self._defer_clear(ps, list(out))
                    out.clear()
            else:
                if len(out) < 2:
                    raise asyncio.CancelledError()
                ok, val = out[0], out[1]
                out.clear()
        self._drain_drop_bin(ps)
        if orphan_err is not None:
            raise orphan_err
        if ok:
            return val
        raise val

    async def run_if_large(self, size_bytes: int, fn, *args, **kwargs):
        """Run inline under ``INLINE_THRESHOLD_BYTES`` or offload to the bounded pool."""
        if size_bytes < INLINE_THRESHOLD_BYTES:
            return fn(*args, **kwargs)
        return await self.run(fn, *args, **kwargs)

    def close(self) -> None:
        ps = self._get_state()
        with ps.lock:
            ps.closed = True
            ps.wake.put(None)
        self._drain_drop_bin(ps)
        self._drain_orphans(ps)
        while True:
            with ps.lock:
                if not ps.pending:
                    break
                k, entry = ps.pending.popitem(last=False)
                afut, box, state, out = entry
                state[0] = True
                if state[1] is not None:
                    self._defer_clear(ps, [state[1]])
                    state[1] = None
                if out:
                    self._defer_clear(ps, list(out))
                    out.clear()
                self._defer_clear(ps, box)
            try:
                self._drain_drop_bin(ps)
                _schedule_wake(afut, cancel=True)
            except BaseException:
                with ps.lock:
                    ps.pending[k] = entry
                raise
        self._drain_drop_bin(ps)
