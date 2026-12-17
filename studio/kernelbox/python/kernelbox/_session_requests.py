"""KernelSession's single worker requests outside a launch: sync, event timing,
the profiler range, L2 flushes and the scratch memset."""
from __future__ import annotations

import struct

from . import _kernel_time
from ._kernel_time import count_kernel_report, note_unreported, note_window
from ._session_worker import status_error
from ._worker_proto import (
    _L2_FLUSH_CLEAN, _L2_FLUSH_CLEAN_ONLY, _L2_FLUSH_CLEAR_OUTPUTS,
    _L2_FLUSH_EVICT, _L2_FLUSH_POISON_OUTPUTS, _WORKER_FLAG_KERNEL_TIME, _WORKER_FLAG_SYNC,
    _WORKER_MAX_EVENT_POOL, _WORKER_REQ_DRAIN_EVENTS, _WORKER_REQ_END_TIMING,
    _WORKER_REQ_L2_FLUSH, _WORKER_REQ_NOOP, _WORKER_REQ_PROFILE_START,
    _WORKER_REQ_PROFILE_STOP, _WORKER_REQ_START_TIMING, _WORKER_REQ_SYNC,
    _WORKER_FLAG_REPLICATE, _WORKER_MAX_REPLICA_READ, _WORKER_REQ_READ_REPLICA,
    _WORKER_REQ_STOP_BACKGROUND,
    _pack_worker_cfg,
)


class _RequestsMixin:
    """Sync, timing, profiler, L2 flush and scratch requests to the worker."""

    def _queue_lightweight_req(self, request_type, flags=0, timeout_ms=0, recv_extra=0):
        return self._queue_request(
            _pack_worker_cfg(request_type, flags=flags, timeout_ms=timeout_ms),
            recv_extra=recv_extra)

    def _sync_flags(self, sync):
        """(flags, timeout_ms) of a request that does or does not sync the worker stream."""
        return (_WORKER_FLAG_SYNC, self._worker_timeout_ms()) if sync else (0, 0)

    def _settle(self, results, message):
        """Check flushed replies and fill the copy-backs -> the last reply's elapsed_ms."""
        if results:
            self._check_worker_results(results, message)
        self._flush_copybacks()
        return results[-1][1] if results else 0.0

    def _reporting_request(self, request_type, flags, message):
        """Send a request that waits for the stream and whose reply also reports the kernel time
        (WORKER_FLAG_KERNEL_TIME, _kernel_time), flushing the queue with it -> its elapsed_ms.
        With KBOX_TIME_SPLIT=0 it asks for no report."""
        report = _kernel_time.TIME_SPLIT_ON
        results = self._queue_lightweight_req(
            request_type, flags | (_WORKER_FLAG_KERNEL_TIME if report else 0),
            self._worker_timeout_ms(), recv_extra=4 if report else 0)
        results.extend(self.flush())        # it raises when the worker was gone with the queue
        # counted before a failed queued request raises: the worker started its count over
        if report and results[-1][0] == 0:
            count_kernel_report(self, struct.unpack("<f", results[-1][2])[0])
        return self._settle(results, message)

    def sync(self):
        """Sync the worker stream (flushing the queue first) -> elapsed_ms when timing."""
        tape = getattr(self, '_wire_tape', None)
        if tape is not None:
            tape.append(("sync",))
        return self._reporting_request(_WORKER_REQ_SYNC, 0, "Worker sync failed")

    def noop(self, payload_bytes=0):
        """IPC round trip with no GPU work, plus ``payload_bytes`` extra bytes."""
        if payload_bytes <= 0:
            self._worker_send_recv(_pack_worker_cfg(_WORKER_REQ_NOOP))
            return
        if payload_bytes > 1 << 30:
            raise ValueError(
                f"noop payload_bytes={payload_bytes} exceeds cap {1 << 30}. Benchmark IPC with "
                "a smaller synthetic payload.")
        self._worker_send_recv(_pack_worker_cfg(_WORKER_REQ_NOOP, n=payload_bytes),
                               extra_data=[b'\x00' * payload_bytes])

    def _stop_background_output(self, index):
        """Deliver a stop flag to every replica before joining background work."""
        status, _ = self._worker_send_recv(_pack_worker_cfg(
            _WORKER_REQ_STOP_BACKGROUND, n=index, timeout_ms=self._worker_timeout_ms()))
        if status:
            self._handle_worker_status_error(status, "Worker background stop failed")

    def _read_replica(self, index, gpu, offset, nbytes, *, replicate=False):
        """Bytes ``[offset, offset + nbytes)`` of output ``index`` as GPU ``gpu`` holds them,
        after the launches before it. ``replicate`` first copies GPU zero's arenas to the
        others, as the next RUN would, so the bytes are what each GPU will launch from; the
        next RUN then needs no copy of its own."""
        out = bytearray()
        flags = _WORKER_FLAG_REPLICATE if replicate else 0
        while len(out) < nbytes:
            step = min(nbytes - len(out), _WORKER_MAX_REPLICA_READ)
            status, _, data = self._worker_send_recv(_pack_worker_cfg(
                _WORKER_REQ_READ_REPLICA, n=index, grid=(gpu, step, 0), flags=flags,
                timeout_ms=self._worker_timeout_ms(), chunk_size=offset + len(out)),
                recv_extra=step)
            if status:
                self._handle_worker_status_error(
                    status, f"Worker read of output {index} on GPU {gpu} failed")
            if flags:
                self._replicate_pending = False
                flags = 0
            out += data
        return bytes(out)

    def start_timing(self, sync=False):
        """Queue a start event on the worker stream (``sync`` drains it first)."""
        note_window(self, True)
        self._check_worker_results(
            self._queue_lightweight_req(_WORKER_REQ_START_TIMING, *self._sync_flags(sync)),
            "Worker start_timing failed")

    def end_timing(self, sync=True):
        """Record the end event -> elapsed_ms when ``sync`` (which flushes the queue)."""
        note_window(self, False)
        if sync:
            return self._reporting_request(_WORKER_REQ_END_TIMING, _WORKER_FLAG_SYNC,
                                           "Worker end_timing failed")
        note_unreported(self)               # the worker counts the window at its next wait
        self._check_worker_results(self._queue_lightweight_req(_WORKER_REQ_END_TIMING),
                                   "Worker end_timing failed")

    def profile_start(self, sync=True):
        """Enable attached profiler collection in the worker CUDA context."""
        self._profiler_request(_WORKER_REQ_PROFILE_START, sync, "Worker profiler start failed")

    def profile_stop(self, sync=True):
        """Disable attached profiler collection in the worker CUDA context."""
        self._profiler_request(_WORKER_REQ_PROFILE_STOP, sync, "Worker profiler stop failed")

    def _profiler_request(self, request_type, sync, message):
        flags, timeout_ms = self._sync_flags(sync)
        status, _elapsed = self._worker_send_recv(
            _pack_worker_cfg(request_type, flags=flags, timeout_ms=timeout_ms))
        if status != 0:
            self._handle_worker_status_error(status, message)

    @property
    def scratch_va(self):
        """Worker-side scratch VA; 0 until the first call's SETUP."""
        return self._scratch_va

    def drain_timed_events(self, expected_count):
        """Flush the queue, sync once, and return the per-launch elapsed_ms that
        TIME_LAUNCH accumulated since the last drain. ``expected_count`` fixes
        the reply at that many floats (zero-padded on error); a failed drain or
        queued RUN raises RuntimeError."""
        expected_count = int(expected_count)
        if not (0 <= expected_count <= _WORKER_MAX_EVENT_POOL):
            raise ValueError(
                f"drain_timed_events: expected_count {expected_count} out of "
                f"range [0, {_WORKER_MAX_EVENT_POOL}] (the worker's event pool "
                f"cap); a larger count would force a multi-GB IPC payload")
        cfg = _pack_worker_cfg(_WORKER_REQ_DRAIN_EVENTS, n=expected_count,
                               timeout_ms=self._worker_timeout_ms())
        drain_idx = len(self._recv_queue)
        self._send_queue.extend(cfg)
        self._recv_queue.append(expected_count * 4)
        results = self.flush()
        if drain_idx >= len(results):
            raise RuntimeError(
                f"drain_timed_events: expected drain response at index "
                f"{drain_idx}, only got {len(results)} responses")
        for i, r in enumerate(results[:drain_idx]):
            if r[0] != 0:
                raise status_error(r[0], f"drain_timed_events: queued command #{i} failed "
                                         f"with worker status={r[0]}")
        if len(results[drain_idx]) != 3:
            raise RuntimeError(
                "drain_timed_events: drain response missing extra payload")
        status, count_f, extra = results[drain_idx]
        if status != 0:
            raise status_error(status,
                               f"drain_timed_events: worker drain failed (status={status}); "
                               f"the stream may be in an error state and any earlier "
                               f"pooled event data is lost")
        if int(count_f) != expected_count:
            raise RuntimeError(
                f"drain_timed_events: expected {expected_count} events, "
                f"worker had {int(count_f)}")
        self._flush_copybacks()
        return list(struct.unpack(f"<{expected_count}f",
                                  extra[:expected_count * 4]))

    def l2_flush(self, count=1, value=0, clean=None, clean_only=None, *, mode=None,
                 clear_outputs=False, poison_outputs=False):
        """Prepare L2 (default mode "memset_read"), asynchronously on the worker stream.

        memset_read memsets the scratch kernels are handed, then reads a buffer
        no kernel is handed, leaving clean lines no kernel can hit; read is the
        sweep only; memset is the sweep then the memset (dirty lines; the sweep
        drops evict_last lines). This is eviction, not invalidation.
        ``clear_outputs`` clears the bound outputs first (0xFF with
        ``poison_outputs``) so the sweep evicts them; it needs a read sweep.
        The legacy clean/clean_only flags cannot mix with ``mode``."""
        from rsi_core.l2_policy import L2_MODES
        if mode is not None and (clean is not None or clean_only is not None):
            raise ValueError("use mode or legacy clean flags, not both")
        for name, flag in (("clean", clean), ("clean_only", clean_only)):
            if flag is not None and not isinstance(flag, bool):
                raise ValueError(f"{name} must be a boolean")
        if mode is None:
            mode = ("read" if clean_only
                    else "memset_read" if clean or clean is None else "memset")
        if mode not in L2_MODES:
            raise ValueError(f"mode must be one of {L2_MODES}")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("count must be a nonnegative integer")
        if clear_outputs and mode not in ("read", "memset_read"):
            raise ValueError("clear_outputs needs a read sweep after it "
                             "(mode read or memset_read), got %r" % (mode,))
        if not count or mode == "none":
            return
        flags = (_L2_FLUSH_CLEAN_ONLY if mode == "read" else
                 _L2_FLUSH_CLEAN if mode == "memset_read" else _L2_FLUSH_EVICT)
        first = flags
        if clear_outputs:
            first |= _L2_FLUSH_CLEAR_OUTPUTS
            if poison_outputs:
                first |= _L2_FLUSH_POISON_OUTPUTS
        for k in range(count if mode == "read" else 1):
            # n is the sweep count, smem the memset value; only the first request clears outputs
            cfg = _pack_worker_cfg(_WORKER_REQ_L2_FLUSH, n=count, smem=value,
                                   flags=first if k == 0 else flags)
            self._check_worker_results(
                self._queue_request(cfg), "Worker l2_flush failed")

    def zero_scratch(self):
        """Memset scratch to 0: no L2_FLUSH_EVICT, so no sweep."""
        cfg = _pack_worker_cfg(_WORKER_REQ_L2_FLUSH, n=1, smem=0, flags=0)
        self._check_worker_results(
            self._queue_request(cfg), "Worker zero_scratch failed")
