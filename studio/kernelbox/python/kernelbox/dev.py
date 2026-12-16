"""KernelSession: compile a kernel once, run it in a worker daemon, recompile when its source
changes; `dev()` is the one-call entry point.

Kernels compile through NVRTC in-process (~5-15 ms) and launch in a persistent worker process
over a Unix socket (the wire format is _worker_proto); inputs and outputs live in VMM arenas
both processes map. This module owns the transport (queue, flush, one round trip); the rest of
the session is split by concern into the _session_*.py mixins: entries (the per-kernel entries,
the worker-side pointers, one-shot and watch), arena (the parent's VMM arenas and the persistent
SETUP), run (the persistent RUN), bench, layout, io, requests, compile, worker and phased.

Quick start::

    import kernelbox as kbox

    # One-liner: compile, run, get output
    out = kbox.dev("add_one.cu", "seq", n=8, dtype="int32")

    # Persistent session with auto-recompile on file edit
    s = kbox.Session("add_one.cu")
    out = s(torch.arange(1024, device="cuda", dtype=torch.int32))

    # Watch mode: re-runs on every file save
    kbox.dev("add_one.cu", "seq", n=1024, ref=lambda x: (x[0]+1,), watch=True)
"""

import atexit
import contextlib
import os
import socket
import struct
import time  # noqa: F401

import torch
from rsi_core.mathmode import math_mode  # noqa: F401

from ._bench_format import WorkerTimeoutError
from ._display import _BOLD, _CYAN, _DIM, _GREEN, _RED, _YELLOW, _log, _preview  # noqa: F401
from ._kernel_handle import _KernelHandle
from . import _kernel_time  # noqa: F401
from ._kernel_time import (  # noqa: F401
    count_kernel_report, new_kernel_time, note_new_connection, note_queue_emptied, note_unreported,
)
from .nvrtc import resolve_math
from .param_packing import (  # noqa: F401
    GpuId, NumGpu, _ParamRef, WorkerPtr, _build_kernel_params_buffer, build_param_buffer,
    _coerce_triton_params, _has_tma_params,
)
from ._per_kernel import expand_per_kernel  # noqa: F401
from ._session_arena import _ArenaMixin
from ._session_bench import _BenchMixin, _timed  # noqa: F401
from ._session_compile import _CompileMixin
from ._session_entries import (  # noqa: F401
    _EntriesMixin, _KERNEL_DEFAULTS, _KernelField, _apply_triton_meta, _entry_attr,
    _pool_for_count, _require_one_source, _resolve_inputs,
)
from ._session_io import _IOMixin
from ._session_layout import _LayoutMixin
from ._session_phased import _PhasedMixin
from ._session_requests import _RequestsMixin
from ._session_run import _RunMixin, _grid_for_params, _run_flags  # noqa: F401
from ._session_state import (  # noqa: F401
    KERNEL_TABLE_ATTRS, _ArenaState, _KernelTable, _StateSlot, _WorkerTransport, bind_state,
    reset_arenas as _reset_session_arenas,
)
from ._session_worker import _WorkerMixin
from ._spec_parse import _parse_spec_string, _resolve_dtype  # noqa: F401
from ._tma import _TMADesc, _TMADescBuilder  # noqa: F401
from ._verify import _verify  # noqa: F401
from ._worker_ipc import (  # noqa: F401
    WorkerPreemptedError, WorkerStartError, _SenderCache, _default_kernel_timeout_s, _fnv1a,
    _ipc_recv_all, _ipc_send_all, _ipc_send_and_close_fds, _ipc_send_fd, _ipc_send_fds,
)
# Tests patch worker_caps, _pack_worker_cfg, _pack_globals_block, _allocate_parent_arena_pair and
# _export_arena_fds on this module. The session methods that moved to _session_arena and
# _session_run read those five through it (_session_arena._dev_attr), so such a patch still
# reaches them; keep the five bound here. Every other name this module no longer calls stays
# bound for the code that imports it from here.
from ._worker_proto import (  # noqa: F401
    _DTYPE_CODE, _WORKER_FLAG_ARENA_APPEND, _WORKER_FLAG_ARENA_REPLACE,
    _WORKER_FLAG_BACKGROUND, _WORKER_FLAG_COOPERATIVE,
    _WORKER_FLAG_GLOBALS, _WORKER_FLAG_KERNEL_PARAMS, _WORKER_FLAG_KERNEL_TIME,
    _WORKER_FLAG_NO_EVENTS, _WORKER_FLAG_NO_HEALTH, _WORKER_FLAG_NO_MEMSET, _WORKER_FLAG_NO_SYNC,
    _WORKER_FLAG_PASS_SCRATCH, _WORKER_FLAG_POISON_CLEAR, _WORKER_FLAG_TIME_LAUNCH,
    _WORKER_REQ_ARENA_SETUP, _WORKER_REQ_BIND_LAYOUT,
    _WORKER_FLAG_REPLICATE, _WORKER_REQ_RELEASE, _WORKER_REQ_RUN, _pack_globals_block, _pack_worker_cfg,
    _split_global_reads, _worker_request_name, require_cuda_device,
    _WORKER_CAP_ARENA_APPEND, _WORKER_CAP_ARENA_REPLACE, _WORKER_CAP_BATCH_SCM_RIGHTS,
    worker_caps,
)
from ._worker_spawn import (  # noqa: F401
    _allocate_parent_arena_pair, _allocate_parent_arenas, _allocate_parent_side_slots,
    _close_fds_safe, _connect_worker, _export_arena_fds, _pack_worker_setup_layout,
)


class KernelSession(_EntriesMixin, _ArenaMixin, _RunMixin, _BenchMixin, _LayoutMixin, _IOMixin,
                    _RequestsMixin, _CompileMixin, _WorkerMixin, _PhasedMixin):
    """Fast-iteration kernel development session: compiles once, recompiles
    when the source file changes.

    Example::

        s = KernelSession("add_one.cu")
        out = s(torch.arange(8, device="cuda", dtype=torch.int32))
    """

    _kernels = _StateSlot("_kernels", _KernelTable)

    # bounded respawns: a deterministic fault must not cause a kill/spawn loop
    _RESPAWN_WINDOW_S = 30.0
    _RESPAWN_WINDOW_CAP = 5
    # past this many queued bytes, flush: the worker's replies could fill while we still send
    _QUEUE_FLUSH_THRESHOLD = 262144
    # allocation-time bytes, never stale output from an earlier launch
    ARENA_SLACK_BYTE = 0x00

    def __init__(self, kernel_path=None, func_name=None, outputs=1, defines=None,
                 timeout=None, grid=None, block=None, smem=None,
                 out_dtype=None, kernel_source=None,
                 triton_fn=None, triton_constexprs=None,
                 kernel_scratch_mib=0, triton_meta=None,
                 worker_pool=None, profile_ncu=None, worker_sanitizer=None,
                 prebuilt_cubin_hook=None,
                 worker_coredump=None, math=None, gpu_count=None, multi_gpu=None,
                 exec_side=None, exec_supplemental=False, exec_sm_count=None,
                 exec_coschedule=None):
        """Create a session; compiles the kernel now.

        Exactly one of kernel_path, kernel_source (str, or cubin bytes) or
        triton_fn. ``outputs`` is a count or a list of spec strings
        ("float32", "int32;n=4k"). ``timeout`` is the worker dispatch timeout
        (KBOX_KERNEL_TIMEOUT_S, default 0.75 s); on expiry the worker is
        killed. ``worker_pool`` lends a prestarted clean worker that this
        session still owns and kills. ``profile_ncu`` spawns the worker under
        ncu with profiling off until profile_start. ``prebuilt_cubin_hook(
        source, kernel_path, defines)`` runs before NVRTC: cubin bytes replace
        the compile, None compiles, a raise fails closed (ITERATE.md, Inline
        SASS). ``exec_side`` (0 or 1) runs the worker on that locality domain's
        SMs in a green context, with the domain's supplemental SMs too under
        ``exec_supplemental``; "any" runs it on every domain's guaranteed SMs,
        ``exec_sm_count`` on fewer of them and ``exec_coschedule`` sets the
        split's coscheduledSmCount. ``math`` is how CUDA source compiles: None or "fast" is fast
        math (``--use_fast_math``, the default), "ieee" opts out, a list of
        NVRTC math switches (``--prec-div=true``, ...) overrides only the
        settings it names; ``session.math`` names the build's."""
        from kerneltools.launch_limits import resolve_gpu_count
        request = {"gpu_count": gpu_count, "multi_gpu": multi_gpu}
        gpu_count = resolve_gpu_count(request)
        if gpu_count == "auto":
            gpu_count = resolve_gpu_count(request, available=torch.cuda.device_count())
        if gpu_count > 1 and profile_ncu is not None and profile_ncu is not False:
            raise ValueError("multi-GPU NCU profiling requires whole-process replay; "
                             "the worker currently supports only kernel replay")
        _require_one_source(kernel_path, kernel_source, triton_fn)
        self._transport = _WorkerTransport(
            timeout=_default_kernel_timeout_s() if timeout is None else timeout,
            kernel_time=new_kernel_time(),
            owns_lifecycle=True,
        )
        self._arena_state = _ArenaState()
        self._kernels = _KernelTable(
            math_flags=resolve_math(math),
            raw_outputs=outputs,
            user_scratch_mib=kernel_scratch_mib,
            prebuilt_cubin_hook=prebuilt_cubin_hook,
            gpu_count=gpu_count,
            replicate_pending=gpu_count > 1,
        )
        self._init_worker_options(_pool_for_count(worker_pool, gpu_count), profile_ncu, worker_sanitizer,
                                  worker_coredump, exec_side, exec_supplemental,
                                  exec_split=(exec_sm_count, exec_coschedule))

        require_cuda_device()
        torch.cuda.init()
        if gpu_count > 1 and gpu_count > torch.cuda.device_count():
            raise ValueError(f"gpu_count={gpu_count}, but only {torch.cuda.device_count()} CUDA devices are visible")
        if gpu_count > 1 and torch.cuda.current_device() != 0:
            raise ValueError("multi-GPU sessions require CUDA device 0 as the primary device")
        # bind this thread's driver context: a cached torch allocation may make no binding call
        from . import vmm
        vmm.ensure_context()

        self._active_kernel_index = 0
        self._entries = self._make_kernel_entries(
            kernel_path=kernel_path, kernel_source=kernel_source, triton_fn=triton_fn,
            func_name=func_name, defines=defines, grid=grid, block=block, smem=smem,
            out_dtype=out_dtype, triton_constexprs=triton_constexprs)
        self._kernel_handles = tuple(_KernelHandle(self, i) for i in range(len(self._entries)))
        self._entries[0]  # an empty source list refuses (IndexError) before the file checks
        for entry in self._entries:
            if entry['kernel_path'] is not None and not os.path.isfile(entry['kernel_path']):
                raise FileNotFoundError(f"Kernel file not found: {entry['kernel_path']}")
        if triton_meta is not None:
            metas = triton_meta if isinstance(triton_meta, list) else [triton_meta]
            for entry, meta in zip(self._entries, metas):
                _apply_triton_meta(entry, meta, self._user_scratch_mib)

        # CUDA kernels compile eagerly; Triton waits for runtime types
        for i in range(len(self._entries)):
            self._select_kernel(i)
            if not self._triton_mode:
                self._recompile_cubin()
        self._select_kernel(0)
        # unregistered at cleanup, so module reloads do not pin dead sessions
        self._atexit_stop_worker = self._stop_worker
        atexit.register(self._atexit_stop_worker)

    def _init_worker_options(self, worker_pool, profile_ncu, worker_sanitizer, worker_coredump,
                             exec_side=None, exec_supplemental=False, exec_split=(None, None)):
        """The worker's pool and tooling. A pooled daemon was spawned without ncu, the sanitizer,
        the coredump env or a green context, so each of those needs a private worker.
        ``exec_split`` is ``(exec_sm_count, exec_coschedule)``."""
        self._worker_pool = worker_pool
        self._init_exec_side(exec_side, exec_supplemental, worker_pool=worker_pool,
                             profile_ncu=profile_ncu, sm_count=exec_split[0],
                             coschedule=exec_split[1])
        self._worker_sanitizer = worker_sanitizer
        self._worker_coredump = worker_coredump
        self._profile_ncu = None
        if profile_ncu:
            from ._ncu_profile import normalize_ncu_config
            self._profile_ncu = normalize_ncu_config(profile_ncu)
        for name, wanted, why in (
                ("profile_ncu", self._profile_ncu, ""),
                ("worker_sanitizer", worker_sanitizer, " (a pooled daemon was spawned without the tool)"),
                ("worker_coredump", worker_coredump,
                 " (a pooled daemon was spawned without the coredump env)")):
            if wanted and worker_pool is not None:
                raise ValueError(f"{name} requires a private worker, not worker_pool{why}")

    # -- lifecycle ------------------------------------------------------------------------------

    def _invalidate_persistent_state(self):
        self._arena_state.invalidate_persistent()

    def _invalidate_worker_cache(self):
        self._transport.invalidate_cache()

    def _close_connection(self):
        self._transport.close_connection(self)

    def close(self):
        """Release the worker and GPU memory now; sessions made in a loop leak
        both until GC otherwise."""
        self._settle_copybacks(teardown=True)
        try:
            if self._worker_pool is not None:
                # Ask the pooled worker to RELEASE before placed buffers are freed; without
                # an acknowledgement, only confirmed death lets them go.
                released = False
                with contextlib.suppress(Exception):
                    # the arenas ride the retired handle: the pool's reaper frees them, and pools
                    # them only once this daemon is confirmed dead (_discard_ready_handle)
                    released = self._release_persistent(free_arenas=False)
                has_placed = bool(self._placed_bufs or self._placed_pending_free)
                has_replaced = bool(getattr(self, "_replaced_pending_free", ()))
                if has_placed or has_replaced:
                    if not released:
                        self._stop_worker(force=True)
                    # parent unmap before the kill avoids context-cleanup stalls
                    if has_placed:
                        self._free_placed_bufs()
                    if has_replaced:
                        self._flush_replaced_pending_free()
                self._worker_pool.retire_used(self._detach_worker_handle())
            else:
                self._stop_worker()
        finally:
            self._free_vmm_chunks()
            self._free_placed_bufs()

    def reconfigure(self, kernel_source, outputs=1, grid=None, block=None, smem=None):
        """Swap kernel source and config, reusing the worker (batch mode); the
        arenas are re-SETUP on the next call if the layout changed."""
        self._kernel_source = kernel_source
        self._raw_outputs = outputs
        self.default_grid = grid
        self.default_block = block
        self.default_smem = smem or 0
        self._source_hash = None
        self._cubin = None
        self._cubin_hash = None
        self._cubin_hashed = None
        self._is_cubin = False
        self._triton_mode = False
        self.kernel_path = None
        self._func_name_override = None
        self._defines = None
        self._detected_name = self._detect_name_with_fallback(kernel_source)
        self._clear_output_cache()
        self._persistent_input_ptrs = ()
        self._recompile_cubin()

    def __del__(self):
        transport = self.__dict__.get("_transport")
        if transport is None or not transport.owns_lifecycle:
            return
        try:
            self.close()
        except (OSError, TypeError, AttributeError, ImportError):
            # interpreter shutdown, or the worker or socket is already gone
            pass

    # -- the transport --------------------------------------------------------------------------

    def _ensure_connection(self):
        if self._sock is not None:
            if self._worker_proc is None or self._worker_proc.poll() is not None:
                self._close_connection()
            else:
                return
        self._ensure_worker()
        if self._sock is not None:
            return
        # a connect or handshake failure before any request: discard the worker
        try:
            self._sock = _connect_worker(self._worker_sock_path, self._timeout, self._worker_proc)
        except WorkerStartError:
            self._stop_worker(force=True)
            raise
        self._worker_caps = worker_caps(self._sock)
        note_new_connection(self)           # the worker's kernel-time count starts over

    def _connect_keeping_arenas(self, request=None):
        """``_ensure_connection``, refusing by name when it replaced a worker that was gone with a
        pooled one that brought arenas of its own. That adoption freed the arenas this
        session held, which the next request was prepared for: an ARENA_SETUP would hand the new
        worker their fds, a BIND would bind the new arenas without the inputs copied into the old
        ones, and a RUN or a read would compute on or return other bytes, all without an error.
        Nothing is sent. The adoption dropped the persistent state, so the next call binds its layout
        on the new worker's arenas from the start. A worker that maps none keeps this session's
        arenas, and each request then goes as before."""
        proc, chunks = self._worker_proc, list(self._vmm_chunks or ())
        self._ensure_connection()
        if chunks and self._worker_proc is not proc and list(self._vmm_chunks or ()) != chunks:
            what = f"{_worker_request_name(request)} request" if request is not None else "arena setup"
            raise RuntimeError(
                f"the worker was gone, and the pooled worker that took its place brought arenas of its "
                f"own, which freed the arenas this {what} was prepared for: nothing was sent, and the "
                f"next call binds its layout on the new worker's arenas")

    def _queue_request(self, cfg_bytes, extra_data=None, recv_extra=0):
        """Queue a request for batched sending (no fds). Past the threshold it
        flushes, since the worker's replies could fill while we still send;
        returns that flush's results."""
        self._refuse_if_poisoned()
        self._send_queue.extend(cfg_bytes)
        for data in extra_data or ():
            self._send_queue.extend(data)
        self._recv_queue.append(recv_extra)
        if len(self._send_queue) > self._QUEUE_FLUSH_THRESHOLD:
            return self.flush()
        return []

    @contextlib.contextmanager
    def _worker_round_trip(self, unsent_fds=None, request=None):
        """The failure handling of every request: a timeout kills the worker (it respawns on the
        next call) and raises WorkerTimeoutError, preemption kills it with the in-flight kernel,
        a lost connection drops the bound state. ``unsent_fds`` are closed whatever the error."""
        def close_unsent():
            if unsent_fds is not None:
                _close_fds_safe(unsent_fds)
        try:
            yield
        except socket.timeout:
            close_unsent()
            _log(f"Worker timed out after {self._timeout:.1f}s, killing and respawning", _YELLOW)
            self._fire_hang_hook("before_kill")
            self._stop_worker(force=True)
            self._fire_hang_hook("after_kill")
            name = _worker_request_name(request)
            what = "Kernel execution" if name == "RUN" else f"Worker request {name}"
            error = WorkerTimeoutError(
                f"{what} timed out after {self._timeout:.1f}s. "
                f"Worker has been killed and will respawn on next call.")
            error._kbox_worker_request = name
            raise error
        except WorkerPreemptedError:
            close_unsent()
            _log("Worker preempted while waiting, killing", _YELLOW)
            self._stop_worker(force=True)
            raise
        except OSError as e:
            close_unsent()
            # salvage reads the outputs before the worker-loss state drops
            self._fire_error_hook(f"the worker connection failed: {type(e).__name__}: {e}")
            self._invalidate_persistent_state()
            self._close_connection()
            raise
        except BaseException as exc:            # an interrupt mid-send too
            close_unsent()
            if isinstance(exc, Exception):
                # The caller's own error (a malformed reply, its callback's): the caller decides
                # about the worker, and the phased run already stops it, once.
                raise
            # An interrupt can land anywhere in the exchange, so the stream may hold half a request
            # or an unread reply: drop the bound state, the connection and the worker.
            for method_name, kwargs in (
                ("_invalidate_persistent_state", {}),
                ("_close_connection", {}),
                ("_stop_worker", {"force": True}),
            ):
                fn = getattr(self, method_name, None)
                if callable(fn):
                    fn(**kwargs)
            raise

    def flush(self):
        """Send the queued requests in one write and read every reply:
        (status, elapsed_ms[, extra bytes])."""
        if not self._recv_queue:
            return []
        queued = len(self._recv_queue)
        self._ensure_connection()
        if not self._recv_queue:            # the worker was gone, and its queue went with it
            raise RuntimeError(f"the worker exited with {queued} queued requests unsent, and a "
                               "new worker has taken its place")
        sock = self._sock
        send_buf = bytes(self._send_queue)
        recv_sizes = list(self._recv_queue)
        self._send_queue.clear()
        self._recv_queue.clear()
        note_queue_emptied(self)
        self._wire_seq = getattr(self, '_wire_seq', 0) + len(recv_sizes)
        with self._worker_round_trip():
            _ipc_send_all(sock, send_buf)
            # one read of every reply: each is 8 bytes and its extra, which an error pads
            replies = _ipc_recv_all(sock, sum(8 + r for r in recv_sizes))
            results, at = [], 0
            for recv_extra in recv_sizes:
                reply = struct.unpack_from('<If', replies, at)
                at += 8
                if recv_extra > 0:
                    reply += (replies[at:at + recv_extra],)
                    at += recv_extra
                results.append(reply)
            return results

    def _worker_send_recv(self, cfg_bytes, extra_data=None, fds=None,
                          recv_extra=0):
        """Send cfg, data and fds; receive (status, ms[, extra]). A timeout raises WorkerTimeoutError."""
        # the fds are ours from here: a refusal, a failed drain or a failed connect before the send
        # closes them, or the arenas they export stay allocated (both xhigh reads of 2c03100e0e)
        unsent_fds = list(fds) if fds else []
        try:
            # a retired session sends nothing; settle the queue first
            self._refuse_if_poisoned()
            if self._recv_queue:
                self._check_worker_results(
                    self.flush(), "Worker request failed while draining the queue")
            # a replayable tape counts every request actually sent
            self._wire_seq = getattr(self, '_wire_seq', 0) + 1
            self._connect_keeping_arenas(cfg_bytes)
        except BaseException:
            _close_fds_safe(unsent_fds)     # never sent: they are still ours
            raise
        sock = self._sock
        with self._worker_round_trip(unsent_fds, request=cfg_bytes):
            _ipc_send_all(sock, cfg_bytes)
            for data in extra_data or ():
                _ipc_send_all(sock, data)
            # an fd leaves the list only once sent and closed: a retry must not close a reused number
            # sent, then dropped from the list, then closed: an interrupt between the last two
            # leaks one fd rather than closing a number another thread may have reused
            if unsent_fds:
                batch_cap = bool((self._worker_caps if getattr(self, "_worker_caps", None) is not None
                                  else worker_caps(sock)) & _WORKER_CAP_BATCH_SCM_RIGHTS)
                _ipc_send_and_close_fds(sock, unsent_fds, batch_cap=batch_cap,
                                        send_fd_fn=_ipc_send_fd, send_fds_fn=_ipc_send_fds)
            status, elapsed_ms = struct.unpack('<If', _ipc_recv_all(sock, 8))
            if recv_extra > 0:
                return status, elapsed_ms, _ipc_recv_all(sock, recv_extra)
            return status, elapsed_ms

bind_state(KernelSession, "_kernels", KERNEL_TABLE_ATTRS)
for _key in _KERNEL_DEFAULTS:
    setattr(KernelSession, _entry_attr(_key), _KernelField(_key))
del _key


def dev(kernel_path, *inputs, outputs=1, n=None, dtype=None, out_dtype=None,
        ref=None, watch=False, func_name=None, grid=None, block=None,
        atol=1e-5, rtol=1e-5, seed=None, smem=0, defines=None, quiet=False):
    """Compile, run and optionally verify a CUDA kernel: the one-call entry point.

    Inputs are tensors, Python lists or spec strings: "zeros", "ones",
    "const:V", "seq", "seq:K", "rand", "rand:A:B", "randn", "randn:M:S", each
    with optional per-input overrides ("randn;dtype=float16", "seq;n=2k").
    ``outputs`` is a count (dtype and n from the inputs) or a list of specs
    ("float32", "float16;n=1", "int32;n=4k"). ``ref`` is a callable(inputs)
    returning expected tensors, or the tensors themselves. ``watch`` re-runs
    on every save.

    Example::

        dev("add_one.cu", "seq", n=1024, dtype="int32",
            ref=lambda inp: (inp[0] + 1,))
    """
    dtype = _resolve_dtype(dtype)
    if seed is not None:
        torch.manual_seed(seed)
    if n is None:
        n = next((inp.numel() for inp in inputs if isinstance(inp, torch.Tensor)), None)
        if n is None:
            n = 1024
            _log("Using default n=1024 (override with n= or --n)", _DIM)
    resolved = _resolve_inputs(inputs, n, dtype)
    s = Session(kernel_path, func_name=func_name, outputs=outputs, defines=defines)
    if watch:
        s.watch(*resolved, ref=ref, n=n, atol=atol, rtol=rtol,
                grid=grid, block=block, smem=smem, out_dtype=out_dtype)
        return None
    return s.run(*resolved, ref=ref, n=n, atol=atol, rtol=rtol,
                 grid=grid, block=block, smem=smem, out_dtype=out_dtype,
                 quiet=quiet)


Session = KernelSession
