"""A KernelSession's inputs and outputs: resolving them, the triton signature,
output views and copy-backs."""
from __future__ import annotations

import inspect
import weakref

import torch

from ._display import _YELLOW, _log
from ._kernel_handle import _KernelHandle
from ._output_buffers import _TORCH_DTYPE_TO_TYPESTR, _resolve_outputs, _vmm_to_tensor
from .param_packing import GpuId, _ParamRef, WorkerPtr
from ._per_kernel import expand_per_kernel
from ._spec_parse import _resolve_dtype
from ._worker_proto import _WORKER_BUF_PLACED_BIT, _decode_arena_offset, _dtype_elem_size


class _IOMixin:
    """Inputs, outputs, triton signatures and output copy-backs."""

    def _build_triton_signature(self, fn, input_tensors, out_specs,
                                params=None):
        """The compiled parameter ABI from ordered pointers and scalars; scalar width matters."""
        import numpy as np
        runtime_names = [
            name for name, param in inspect.signature(fn.fn).parameters.items()
            if name not in self._triton_constexprs
            and not (param.annotation is not inspect.Parameter.empty
                     and 'constexpr' in str(param.annotation))
        ]
        pointer_types = {
            torch.float32: "*fp32", torch.float16: "*fp16",
            torch.float64: "*fp64", torch.bfloat16: "*bf16",
            torch.int32: "*i32", torch.int64: "*i64",
            torch.int8: "*i8", torch.uint8: "*u8", torch.bool: "*i1",
        }
        scalar_types = {
            np.dtype('int8'): "i8", np.dtype('int16'): "i16",
            np.dtype('int32'): "i32", np.dtype('int64'): "i64",
            np.dtype('uint8'): "u8", np.dtype('uint16'): "u16",
            np.dtype('uint32'): "u32", np.dtype('uint64'): "u64",
            np.dtype('float16'): "fp16", np.dtype('float32'): "fp32",
            np.dtype('float64'): "fp64",
        }
        if params is None:
            params = ([_ParamRef('input', i) for i in range(len(input_tensors))]
                      + [_ParamRef('output', i) for i in range(len(out_specs))])
        signature = {}
        for i, name in enumerate(runtime_names):
            value = params[i] if i < len(params) else None
            if isinstance(value, (_ParamRef, WorkerPtr)):
                if value.kind == 'input':
                    dtype = input_tensors[value.index].dtype
                elif value.kind == 'output':
                    dtype = out_specs[value.index][0]
                else:
                    signature[name] = "*i8"
                    continue
                if dtype not in pointer_types:
                    raise ValueError(
                        f"dtype {dtype} has no Triton pointer type; typing it "
                        f"as *fp32 would write past its buffer. Supported: "
                        f"{sorted(str(d) for d in pointer_types)}")
                signature[name] = pointer_types[dtype]
            elif isinstance(value, GpuId):
                signature[name] = scalar_types[np.dtype(value.dtype)]
            elif isinstance(value, np.generic):
                signature[name] = scalar_types.get(value.dtype, "i32")
            elif isinstance(value, float):
                signature[name] = "fp64"
            elif isinstance(value, bool):
                signature[name] = "i1"
            elif isinstance(value, int):
                signature[name] = "i64" if abs(value) > 0x7FFFFFFF else "i32"
            else:
                signature[name] = "i32"
        return signature

    def update_triton_fn(self, fn, constexprs=None):
        self._triton_fn = fn
        if constexprs is not None:
            self._triton_constexprs = constexprs
        self._source_hash = None

    def update_triton_fns(self, fns, constexprs=None):
        if not isinstance(fns, (list, tuple)):
            raise TypeError("update_triton_fns() requires a list/tuple")
        constexprs = constexprs or [{}] * len(fns)
        constexpr_list = expand_per_kernel(constexprs, len(self._entries), 'triton_constexprs')
        if len(fns) != len(self._entries):
            raise ValueError("update_triton_fns() length mismatch")
        for entry, fn, constexprs in zip(self._entries, fns, constexpr_list):
            entry.update(triton_fn=fn, triton_constexprs=constexprs or {}, source_hash=None)
        self._select_kernel(0)

    def update_source(self, source):
        self._kernel_source = source
        self._source_hash = None

    def update_sources(self, sources):
        if not isinstance(sources, (list, tuple)):
            raise TypeError("update_sources() requires a list/tuple")
        if len(sources) != len(self._entries):
            raise ValueError("update_sources() length mismatch")
        for entry, source in zip(self._entries, sources):
            entry.update(kernel_source=source, source_hash=None)
        self._select_kernel(0)

    def update_defaults(self, grid=None, block=None, smem=None, out_dtype=None):
        columns = [expand_per_kernel(value, len(self._entries), name) for name, value in
                   (("grid", grid), ("block", block), ("smem", smem), ("out_dtype", out_dtype))]
        for i in range(len(self._entries)):
            self._select_kernel(i)
            (self.default_grid, self.default_block, self.default_smem,
             self.default_out_dtype) = (column[i] for column in columns)
        self._select_kernel(0)

    def _resolve_inputs_and_outputs(self, inputs, n=None, out_dtype=None,
                                    grid=None, block=None, smem=None,
                                    params=None, extra_params=None,
                                    output_context=None, output_vars=None):
        if params is not None and extra_params is not None:
            raise ValueError("Cannot specify both params and extra_params")

        grid = self.default_grid if grid is None else grid
        block = self.default_block if block is None else block
        smem = (self.default_smem or 0) if smem is None else smem
        out_dtype = self.default_out_dtype if out_dtype is None else out_dtype

        inputs_list = list(inputs)
        for i, t in enumerate(inputs_list):
            if isinstance(t, torch.Tensor) and not t.is_cuda:
                _log(f"Warning: input[{i}] is on CPU, moving to CUDA", _YELLOW)
                inputs_list[i] = t.cuda()
        inputs = tuple(inputs_list)

        auto_n_from_no_inputs = n is None and not inputs
        if n is None:
            n = inputs[0].numel() if inputs else 1024

        default_dt = inputs[0].dtype if inputs else torch.float32
        if isinstance(self._raw_outputs, int) and out_dtype is not None:
            if isinstance(out_dtype, (list, tuple)):
                out_specs = [(_resolve_dtype(d), n) for d in out_dtype]
            else:
                d = _resolve_dtype(out_dtype)
                out_specs = [(d, n)] * self.num_outputs
        else:
            expr_context = None
            if output_context is not None or output_vars is not None:
                from .launch_plan import build_expr_context
                expr_context = build_expr_context(
                    list(inputs), extra_context=output_context,
                    variables=output_vars)
            out_specs = _resolve_outputs(
                self._raw_outputs, default_dt, n, expr_context)
            if auto_n_from_no_inputs and out_specs:
                n = max(int(count) for _, count in out_specs)

        if extra_params is not None:
            import numpy as np
            params = ([_ParamRef('input', i) for i in range(len(inputs))]
                      + [_ParamRef('output', i) for i in range(self.num_outputs)]
                      + [np.uint32(n), *extra_params])

        return inputs, out_specs, n, grid, block, smem, params

    def _normalize_step_spec(self, step, default_n, default_clear_outputs):
        if isinstance(step, _KernelHandle):
            step = {'kernel': step}
        if not isinstance(step, dict):
            raise TypeError(
                "kernel_mode() steps must be dicts or kernel handles")
        if 'kernel' not in step:
            raise ValueError("kernel_mode() step is missing 'kernel'")

        kernel = step['kernel']
        if isinstance(kernel, _KernelHandle):
            if kernel._session is not self:
                raise ValueError("kernel_mode() step uses a kernel from another session")
            kernel_index = kernel._index
        elif isinstance(kernel, int):
            kernel_index = kernel
        else:
            raise TypeError(
                "kernel_mode() step 'kernel' must be a handle or kernel index")

        if kernel_index < 0 or kernel_index >= self.kernel_count:
            raise IndexError(f"kernel index out of range: {kernel_index}")
        if step.get('params') is not None and step.get('extra_params') is not None:
            raise ValueError("kernel_mode() step cannot specify both params and extra_params")
        cooperative = step.get('cooperative', False)
        if not isinstance(cooperative, bool):
            raise TypeError(f"step key 'cooperative' must be a bool, got {cooperative!r}")

        return {
            'kernel_index': kernel_index,
            'n': step.get('n', default_n),
            'grid': step.get('grid'),
            'block': step.get('block'),
            'smem': step.get('smem'),
            'params': step.get('params'),
            'extra_params': step.get('extra_params'),
            'sync': bool(step.get('sync', False)),
            'clear_outputs': bool(step.get('clear_outputs', default_clear_outputs)),
            'poison_clear': bool(step.get('poison_clear', False)),
            'cooperative': cooperative,
            # background RUNs use the second stream
            'globals': step.get('globals'),
            'background': bool(step.get('background', False)),
        }

    def _current_outputs(self, out_specs, deferred=False):
        """Zero-copy output views, or bfloat16 copies. A deferred copy waits for
        sync; an immediate one is waited for before a later launch can clear the arena."""
        # bfloat16 has no zero-copy view: its copy is rebuilt every launch
        has_copy_backed_output = any(
            dt not in _TORCH_DTYPE_TO_TYPESTR for dt, _ in out_specs)
        if (self._cached_out_tensors is not None
                and self._cached_out_specs == out_specs
                and not has_copy_backed_output):
            return self._cached_out_tensors

        outs = []
        for i, (dt, on) in enumerate(out_specs):
            ptr = self._output_ptr(i)
            if deferred and dt not in _TORCH_DTYPE_TO_TYPESTR:
                t = self._copyback_tensor(on, dt)
                self._pending_copybacks.append((weakref.ref(t), ptr, on, dt))
                outs.append(t)
            else:
                outs.append(_vmm_to_tensor(ptr, on, dt))
        if has_copy_backed_output and not deferred:
            from . import vmm
            vmm.wait_null_stream()
        result = tuple(outs)
        self._cached_out_tensors = None if has_copy_backed_output else result
        self._cached_out_specs = None if has_copy_backed_output else out_specs
        return result

    def _output_ptr(self, i):
        off = self._output_offsets[i]
        if off & _WORKER_BUF_PLACED_BIT:
            return self._placed_bufs[("out", i)][2]
        slot, byte_off = _decode_arena_offset(off, is_output=True)
        return self._vmm_chunks[slot][2] + byte_off

    def _output_byte_views(self, out_specs, indices):
        """The arena bytes of selected outputs (a bfloat16 output's tensor is a copy)."""
        views = {}
        for i in indices:
            dt, on = out_specs[i]
            nbytes = int(on) * torch.empty(0, dtype=dt).element_size()
            views[i] = _vmm_to_tensor(self._output_ptr(i), nbytes, torch.uint8)
        return views

    def _clear_output_cache(self):
        self._arena_state.clear_output_cache()

    @staticmethod
    def _copyback_tensor(n, dtype):
        return torch.empty(n, dtype=dtype, device='cuda')

    def _flush_copybacks(self):
        """Fill live copy-backs and wait; tensors the caller dropped are skipped."""
        live = [(t, ptr, n, dt) for ref, ptr, n, dt in self._pending_copybacks
                if (t := ref()) is not None]
        if live:
            from . import vmm
            for t, ptr, n, dt in live:
                vmm.memcpy_dtod(t.data_ptr(), ptr, n * _dtype_elem_size(dt))
            vmm.wait_null_stream()
        # only now: a copy that raised leaves the records for a retry
        self._pending_copybacks = []

    def _settle_copybacks(self, teardown=False):
        """Fill pending copy-backs before the mappings move; only teardown tolerates a dead worker."""
        pending = getattr(self, "_pending_copybacks", None)
        if not pending or not any(
                ref() is not None for ref, *_ in pending):
            self._pending_copybacks = []
            return
        try:
            self.sync()
        except Exception:
            if not teardown:
                raise
            self._pending_copybacks = []
