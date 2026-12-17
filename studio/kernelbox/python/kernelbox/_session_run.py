"""Persistent kernel RUN, parameter packing, tape recording, and release for KernelSession."""

import struct

import torch

from . import _kernel_time
from ._display import _DIM, _log
from ._kernel_time import count_kernel_report, note_unreported
from ._session_arena import _dev_attr
from ._tma import _TMADesc
from ._worker_ipc import _fnv1a
from ._worker_proto import (
    _DTYPE_CODE,
    _WORKER_FLAG_BACKGROUND,
    _WORKER_FLAG_COOPERATIVE,
    _WORKER_FLAG_GLOBALS,
    _WORKER_FLAG_KERNEL_PARAMS,
    _WORKER_FLAG_KERNEL_TIME,
    _WORKER_FLAG_NO_EVENTS,
    _WORKER_FLAG_NO_HEALTH,
    _WORKER_FLAG_NO_MEMSET,
    _WORKER_FLAG_NO_SYNC,
    _WORKER_FLAG_PASS_SCRATCH,
    _WORKER_FLAG_POISON_CLEAR,
    _WORKER_FLAG_REPLICATE,
    _WORKER_FLAG_TIME_LAUNCH,
    _WORKER_REQ_RELEASE,
    _WORKER_REQ_RUN,
    _pack_globals_block,
    _pack_worker_cfg,
    _split_global_reads,
)
from .param_packing import (
    GpuId,
    NumGpu,
    WorkerPtr,
    _ParamRef,
    _build_kernel_params_buffer,
    _coerce_triton_params,
    _has_tma_params,
    build_param_buffer,
)


def _run_flags(*, clear_outputs, poison_clear, sync, time_launch, cooperative, background,
               globals_block, pass_scratch, kernel_params):
    """The RUN request's flag word."""
    flags = _WORKER_FLAG_NO_EVENTS | _WORKER_FLAG_NO_HEALTH
    if _kernel_time.TIME_SPLIT_ON:
        # every RUN asks for the kernel-time report, which only a synchronous one carries
        flags |= _WORKER_FLAG_KERNEL_TIME
    if not clear_outputs:
        flags |= _WORKER_FLAG_NO_MEMSET
    elif poison_clear:
        flags |= _WORKER_FLAG_POISON_CLEAR      # poison applies only when outputs are cleared
    if not sync and not time_launch:
        flags |= _WORKER_FLAG_NO_SYNC
    if time_launch:
        flags |= _WORKER_FLAG_TIME_LAUNCH
    if cooperative:
        flags |= _WORKER_FLAG_COOPERATIVE
    if globals_block:
        flags |= _WORKER_FLAG_GLOBALS
    if background:
        # the worker replies at once; the next sync joins the launch
        flags |= _WORKER_FLAG_BACKGROUND | _WORKER_FLAG_NO_SYNC
    if pass_scratch:
        flags |= _WORKER_FLAG_PASS_SCRATCH
    if kernel_params:
        flags |= _WORKER_FLAG_KERNEL_PARAMS
    return flags


def _grid_for_params(n, grid_block):
    """Opaque custom params hide n from the worker, so the grid is sized here."""
    gx, gy, gz, bx, by, bz = grid_block
    if gx != 0:
        return grid_block
    gx = (n + (bx if bx > 0 else 256) - 1) // (bx if bx > 0 else 256)
    gy, gz = gy or 1, gz or 1
    if bx == 0:
        bx, by, bz = 256, 1, 1
    return gx, gy, gz, bx, by, bz


class _RunMixin:
    """Persistent RUN dispatch, param packing, and release."""

    # -- persistent RUN -------------------------------------------------------------------------

    def _run_persistent(self, out_specs, n, grid=None, block=None, smem=0,
                        params=None, sync=True, clear_outputs=True,
                        time_launch=False, poison_clear=False,
                        cooperative=False, globals_ops=None, background=False,
                        want_outputs=True):
        """Launch through the retained worker mappings (``want_outputs=False``
        skips output wrappers). Queued launches return wrappers at once; their
        copies fill on sync."""
        if not self._persistent_setup:
            raise RuntimeError("Cannot RUN without prior SETUP")
        # copy earlier queued outputs before this RUN overwrites their arena
        self._settle_copybacks()
        cooperative = bool(cooperative)
        if cooperative and self._triton_mode:
            # the driver refuses Triton's param-buffer ABI for cooperative launches
            raise ValueError(
                "cooperative=True is not supported for Triton kernels: they "
                "launch through the param-buffer ABI "
                "(CU_LAUNCH_PARAM_BUFFER_POINTER), which the driver refuses "
                "for cooperative launches. Use a CUDA C kernel with "
                "cooperative_groups::this_grid(), or drop cooperative.")
        func_name_bytes = self.func_name.encode('utf-8')
        if self._triton_mode:
            # Triton compilation may resolve defaults after the call's configuration
            if block is None or block == 0:
                block = self._triton_num_warps * 32
            if smem is None or smem == 0:
                smem = self._triton_shared
        grid_block = self._pack_grid_block(grid, block)
        primary_dtype = out_specs[0][0] if out_specs else torch.float32
        if cooperative:
            # counted on the wire flag, not the plan's request
            self._cooperative_launch_count = getattr(self, "_cooperative_launch_count", 0) + 1
        # one_off_run._scrub_before_launch: a module an earlier grouped item
        # launched gets its globals back before this item's first launch of it
        # (an item with a background step runs alone)
        resets = getattr(self, "_module_resets", None)
        resets = resets.pop(self._active_cubin_hash(), None) if resets else None
        if resets:
            globals_ops = [*resets, *(globals_ops or ())]
        # globals follow params; a read comes back with the reply
        globals_block, read_total, read_names = _dev_attr("_pack_globals_block", _pack_globals_block)(
            globals_ops)
        self._last_global_reads = {}
        if background and time_launch:
            raise ValueError("a background launch cannot be timed (TIME_LAUNCH)")
        if read_total and (not sync or time_launch or background):
            raise ValueError("a module-global read needs a synchronous launch "
                             "(sync=True, not time_launch, not background)")

        self._run_n = n
        param_buf, kernel_params = b'', False
        if params is not None or self.gpu_count > 1:
            param_buf, kernel_params = self._pack_params(params, cooperative)
            grid_block = _grid_for_params(n, grid_block)
        flags = _run_flags(
            clear_outputs=clear_outputs, poison_clear=poison_clear, sync=sync,
            time_launch=time_launch, cooperative=cooperative, background=background,
            globals_block=globals_block,
            pass_scratch=self._kernel_scratch_mib > 0 and params is None,
            kernel_params=kernel_params)
        if self.gpu_count > 1 and self._replicate_pending:
            flags |= _WORKER_FLAG_REPLICATE
            self._replicate_pending = False
        triton_scratch_bytes = (self._triton_global_scratch_size
                                + self._triton_profile_scratch_size)
        send_func_name, send_cubin, hash_words, cubin_hash = self._cubin_to_send(func_name_bytes)
        cfg = _dev_attr("_pack_worker_cfg", _pack_worker_cfg)(
            _WORKER_REQ_RUN, dtype=_DTYPE_CODE.get(primary_dtype, 1), n=n,
            is_cubin=1 if self._is_cubin else 0,
            func_name_len=len(send_func_name),
            kernel_data_len=len(send_cubin),
            num_inputs=self._persistent_num_inputs,
            num_outputs=self._persistent_num_outputs,
            timeout_ms=self._worker_timeout_ms(),
            grid=grid_block[:3], block=grid_block[3:],
            smem=smem or 0,
            reserved=(*hash_words, 0),
            flags=flags, param_buffer_len=len(param_buf),
            scratch_mib=self._kernel_scratch_mib,
            scratch_zero_offset=(self._triton_scratch_offset
                                 if triton_scratch_bytes > 0 else 0),
            scratch_zero_bytes=triton_scratch_bytes,
            chunk_size=self._vmm_chunk_size)
        extra = [b for b in (send_func_name, send_cubin, param_buf, globals_block) if b]

        if not background:                  # a background kernel is never counted
            note_unreported(self)           # until a synchronous RUN's reply reports it
        replied = sync and not time_launch   # queued and timed RUNs reply at the next sync
        if not replied:
            self._check_worker_results(self._queue_request(cfg, extra_data=extra),
                                       "Kernel execution failed in worker")
            status, elapsed_ms = 0, 0.0
        elif read_total:
            status, elapsed_ms, read_bytes = self._worker_send_recv(
                cfg, extra_data=extra, recv_extra=read_total)
            if status == 0:
                self._last_global_reads = _split_global_reads(read_bytes, read_names)
        else:
            status, elapsed_ms = self._worker_send_recv(cfg, extra_data=extra)
        # a replayed tape must not reset the globals again
        self._record_tape(cfg, extra, read_total, read_names,
                          ordered=replied and not background and not resets)
        if status != 0:
            self._handle_worker_status_error(status, "Kernel execution failed in worker")
        if replied and not background:      # a background RUN replies at once, unsynced
            count_kernel_report(self, elapsed_ms)

        # Optimistic for queued RUNs: the worker nulls g_last_func on a load
        # failure, so a later fast RUN refuses rather than run stale code.
        if send_cubin:
            self._sender_cache.insert(cubin_hash)
        self._last_cubin_hash = cubin_hash
        self._last_func_name = func_name_bytes
        self._launch_ms = 0.0                # the reply's float is the kernel-time report
        if not want_outputs:
            return None
        return self._current_outputs(out_specs, deferred=(not sync) or bool(time_launch))

    @property
    def gpu_count(self):
        return getattr(self, "_gpu_count", 1)

    def gpu_id(self, dtype="uint32"):
        """A kernel scalar filled with its device index, including zero on a single GPU."""
        return GpuId(dtype)

    def num_gpu(self, dtype="uint32"):
        """A kernel scalar filled with the actual number of participating devices."""
        return NumGpu(dtype)

    def _pack_params(self, params, cooperative):
        import numpy as np
        if params is None:
            params = ([_ParamRef("input", i) for i in range(self._persistent_num_inputs)]
                      + [_ParamRef("output", i) for i in range(self._persistent_num_outputs)]
                      + [np.uint32(self._run_n)])
            if self._kernel_scratch_mib:
                params.insert(0, WorkerPtr(self._scratch_va, kind="scratch"))
        params = list(params)
        images = []
        abi = False
        for device in range(self.gpu_count):
            values = [getattr(np, p.dtype)(self.gpu_count if isinstance(p, NumGpu) else device)
                      if isinstance(p, GpuId) else p for p in params]
            if self.gpu_count > 1 and any(isinstance(p, WorkerPtr) and p.kind == "raw" for p in values):
                raise ValueError("multi-GPU params need input, output or scratch pointers; raw pointers cannot be rebased")
            if self.gpu_count > 1 and any(isinstance(p, _TMADesc) for p in values):
                raise ValueError("multi-GPU requires a lazy tensor-map builder, not an encoded descriptor")
            image, abi = self._pack_params_one(values, cooperative, device * (1 << 40))
            images.append(image)
        return b"".join(images), abi

    def _pack_params_one(self, params, cooperative, offset=0):
        """(param buffer, uses the kernelParams ABI) for explicit ``params``."""
        worker_vas = tuple(p + offset for p in self._worker_vas)
        scratch_va = self._scratch_va + offset if self._scratch_va else 0
        if self._triton_mode:
            triton_types = getattr(self, '_triton_param_types', None)
            if triton_types:
                params = _coerce_triton_params(params, triton_types)
            # Triton PTX uses .align 1 on pointer params: tight packing
            param_buf = build_param_buffer(
                params, worker_vas, self._persistent_num_inputs,
                ptr_align=1, scratch_va=scratch_va)
            global_va = profile_va = 0
            if self._triton_global_scratch_size > 0:
                global_va = scratch_va + self._triton_scratch_offset
            if self._triton_profile_scratch_size > 0:
                profile_va = (scratch_va + self._triton_scratch_offset
                              + self._triton_global_scratch_size)
            # implicit Triton scratch pointers keep natural u64 alignment
            param_buf += bytes((-len(param_buf)) % 8)
            return param_buf + struct.pack('<QQ', global_va, profile_va), False
        if _has_tma_params(params) or cooperative:
            # cooperative needs kernelParams; TMA maps may use either ABI
            # (param_packing has the measured proof)
            return _build_kernel_params_buffer(
                params, worker_vas, self._persistent_num_inputs,
                scratch_va=scratch_va), True
        return build_param_buffer(params, worker_vas, self._persistent_num_inputs,
                                   scratch_va=scratch_va), False

    def _active_cubin_hash(self):
        """The active kernel's cubin hash (FNV-1a, as the worker computes it), memoized on the
        bytes object itself. The memo keeps a reference to the object it hashed, so no other
        object can share its identity, whereas an id() alone is reused once the object is freed.
        A mutable buffer is hashed every time, because its contents can change under one id."""
        cubin = self._cubin
        if (not isinstance(cubin, bytes) or self._cubin_hash is None
                or getattr(self, '_cubin_hashed', None) is not cubin):
            self._cubin_hash = _fnv1a(cubin)
            self._cubin_hashed = cubin
        return self._cubin_hash

    def _cubin_to_send(self, func_name_bytes):
        """(func name, cubin, (hash lo, hash hi), cubin hash) for a RUN: nothing when the worker's
        last launch was this cubin and function (one cubin may hold several kernels); the name
        and the hash words (cfg reserved[0:2]) when the worker holds the cubin; else name and
        cubin. The sender cache updates only once the RUN is sent."""
        cubin_data = self._cubin
        cubin_hash = self._active_cubin_hash()
        if cubin_hash == self._last_cubin_hash and func_name_bytes == self._last_func_name:
            return b'', b'', (0, 0), cubin_hash
        if self._sender_cache.contains(cubin_hash):
            return (func_name_bytes, b'',
                    (cubin_hash & 0xFFFFFFFF, (cubin_hash >> 32) & 0xFFFFFFFF), cubin_hash)
        return func_name_bytes, cubin_data, (0, 0), cubin_hash

    def _record_tape(self, cfg, extra, read_total, read_names, ordered):
        """Append this RUN to a recording tape; one with no ordered reply (queued, timed,
        background) voids it."""
        tape = getattr(self, '_wire_tape', None)
        if tape is None:
            return
        if not ordered:
            tape.append(None)
            return
        step = getattr(self, '_tape_step', None) or (None, None)
        tape.append(("run", step[0], step[1], cfg, tuple(extra), read_total, list(read_names)))

    def _release_persistent(self, free_arenas=True):
        """RELEASE, then free; without an acknowledgement the worker is stopped
        first, since a missing reply does not prove the chunks are detached.
        ``free_arenas=False`` (close() on a pool worker) keeps acknowledged arenas for the
        worker's handle, whose reaper pools them once the daemon is confirmed dead."""
        if not self._persistent_setup:
            return False
        self._settle_copybacks(teardown=True)
        released = False
        try:
            status, _ = self._worker_send_recv(
                _dev_attr("_pack_worker_cfg", _pack_worker_cfg)(_WORKER_REQ_RELEASE))
            released = status == 0
        except Exception as e:
            _log(f"Warning: RELEASE failed: {e}", _DIM)
        if not released:
            _log("Warning: the worker did not acknowledge RELEASE; stopping "
                 "it before its arenas are freed", _DIM)
            self._stop_worker(force=True)
        self._invalidate_persistent_state()
        if free_arenas or not released:
            self._free_vmm_chunks()
        return released

    def _dispatch_to_worker(self, input_tensors, out_specs, n,
                            grid=None, block=None, smem=0,
                            params=None, sync=True, clear_outputs=True,
                            time_launch=False, cooperative=False):
        """Compile, bind the persistent mappings (SETUP again on a layout change), RUN."""
        self._recompile_cubin(input_tensors=input_tensors,
                              out_specs=out_specs, params=params)
        self._ensure_persistent_layout(input_tensors, out_specs, n)
        return self._run_persistent(out_specs, n, grid, block, smem,
                                    params=params, sync=sync,
                                    clear_outputs=clear_outputs,
                                    time_launch=time_launch,
                                    cooperative=cooperative)
