"""CUDA argument images: one alignment/append pipeline for both worker launch ABIs."""
import struct
from itertools import islice

import torch

from . import _display
from ._tma import _TMADesc, _TMADescBuilder
from ._worker_helpers import _Ptr

_ALLOWED_PACK_CHARS = frozenset("BbHhIiLlQqfd")
_MAX_PACK_BYTES_PARAM = 16 * 1024 * 1024
_MAX_PACK_BUFFER_BYTES = 32 * 1024 * 1024
_MAX_PACK_PARAMS = 65536
_MAX_KERNEL_PARAMS = 64  # worker kernelParams array; ordinary buffers have no offset table.
_TRITON_SCALAR_TO_NUMPY = {
    "i1": "uint8", "i8": "int8", "i16": "int16", "i32": "int32", "i64": "int64",
    "u1": "uint8", "u8": "uint8", "u16": "uint16", "u32": "uint32", "u64": "uint64",
    "fp16": "float16", "fp32": "float32", "f32": "float32", "fp64": "float64",
    "bf16": "float16",  # bf16 scalars use float16 storage in the existing ABI.
}


class GpuId:
    """A scalar replaced with the worker's zero-based device index at launch."""
    name = "gpu_id"
    def __init__(self, dtype="uint32"):
        if dtype not in ("int32", "uint32", "int64", "uint64"):
            raise ValueError(f"{self.name} dtype must be int32, uint32, int64 or uint64")
        self.dtype = dtype


class NumGpu(GpuId):
    """A scalar replaced with the number of participating devices at launch."""
    name = "num_gpu"


class _ParamRef:
    __slots__ = ('kind', 'index')

    def __init__(self, kind, index):
        self.kind = kind
        self.index = index


class WorkerPtr(_Ptr):
    def __new__(cls, value, kind='raw', index=None, offset=0):
        return _Ptr.__new__(cls, value, kind, index, offset)

    def __repr__(self):
        if self.kind == 'raw':
            return f"WorkerPtr({int.__repr__(self)})"
        return (f"WorkerPtr({int.__repr__(self)}, kind={self.kind!r}, "
                f"index={self.index!r}, offset={self.offset!r})")


def _log_triton_coercion(message):
    _display._log(message, _display._DIM)


def _coerce_triton_params(params, param_types):
    import numpy as np
    if param_types is None or len(param_types) == 0:
        return params
    result = list(params)
    for i, (param, ty) in enumerate(zip(result, param_types)):
        if isinstance(param, (_ParamRef, WorkerPtr, _TMADesc)) or (
                isinstance(ty, str) and (ty.startswith('*') or ty == 'nvTmaDesc')):
            continue
        name = _TRITON_SCALAR_TO_NUMPY.get(ty)
        if name is None:
            continue
        dtype = np.dtype(name)
        if isinstance(param, np.generic):
            if param.dtype != dtype:
                result[i] = dtype.type(param)
                _log_triton_coercion(
                    f"Coerced params[{i}] from {param.dtype} to {dtype} "
                    f"(Triton signature expects {ty})")
        elif isinstance(param, bool):
            result[i] = np.uint8(1 if param else 0)
        elif isinstance(param, (int, float)):
            result[i] = dtype.type(param)
    return result


def _resolve_worker_ptr_value(ptr, worker_vas, num_inputs, scratch_va=0):
    if ptr.kind == 'input':
        return worker_vas[ptr.index] + ptr.offset
    if ptr.kind == 'output':
        return worker_vas[num_inputs + ptr.index] + ptr.offset
    if ptr.kind == 'scratch':
        return scratch_va + ptr.offset
    return int(ptr)


def _check_buffer_budget(current_size, added, context):
    if current_size + added > _MAX_PACK_BUFFER_BYTES:
        raise ValueError(
            f"{context}: packed buffer would exceed {_MAX_PACK_BUFFER_BYTES} bytes "
            f"({current_size} + {added}). Reduce the param "
            "list or move large blobs to a device pointer.")


def _extend_checked(buf, payload, context):
    _check_buffer_budget(len(buf), len(payload), context)
    buf.extend(payload)


def _check_count(count):
    if count > _MAX_PACK_PARAMS:
        raise ValueError(
            f"params has {count} entries, max {_MAX_PACK_PARAMS}. "
            "Kernel launch parameter lists should be small; move "
            "bulk data into tensors or scratch memory.")


def _pack(params, worker_vas, num_inputs, ptr_align, scratch_va, offsets, kernel_params):
    import numpy as np
    try:
        count = len(params)
    except TypeError:
        count = None
    _check_count(count or 0)
    if kernel_params and count is None:
        params = list(islice(params, _MAX_KERNEL_PARAMS + 1))
        count = len(params)
    if kernel_params and count > _MAX_KERNEL_PARAMS:
        raise ValueError(
            f"kernelParams launch supports at most {_MAX_KERNEL_PARAMS} "
            f"params (got {count}): the C worker builds "
            f"void *args[{_MAX_KERNEL_PARAMS}] (WORKER_MAX_KERNEL_PARAMS "
            "in kbox_protocol.h) and rejects larger counts. Pack related "
            "scalars into a struct ({'pack': ...}) or move bulk data to "
            "a pointer.")
    _check_count(count or 0)
    buf = bytearray()
    for i, param in enumerate(params):
        if i >= _MAX_PACK_PARAMS:
            raise ValueError(f"params has more than {_MAX_PACK_PARAMS} entries, "
                             f"max {_MAX_PACK_PARAMS}")
        context = f"params[{i}]"
        if isinstance(param, WorkerPtr):
            va = _resolve_worker_ptr_value(param, worker_vas, num_inputs, scratch_va)
            payload, align = struct.pack('<Q', va), ptr_align
        elif isinstance(param, _ParamRef):
            index = param.index if param.kind == 'input' else num_inputs + param.index
            payload, align = struct.pack('<Q', worker_vas[index]), ptr_align
        elif isinstance(param, _TMADescBuilder):
            if param.kind == 'scratch':
                va = scratch_va
            else:
                index = param.index if param.kind == 'input' else num_inputs + param.index
                va = worker_vas[index]
            payload, align = param.resolve(va).data, 128
        elif isinstance(param, _TMADesc):
            payload, align = param.data, 128
        elif isinstance(param, np.generic):
            payload, align = param.tobytes(), min(param.dtype.itemsize, 8)
        elif isinstance(param, tuple) and len(param) == 2:
            fmt, value = param
            for char in fmt.lstrip("0123456789"):
                if char not in _ALLOWED_PACK_CHARS:
                    raise ValueError(
                        f"{context}: pack format char {char!r} not in "
                        f"allowlist {sorted(_ALLOWED_PACK_CHARS)}. Only "
                        "scalar types (B/b/H/h/I/i/L/l/Q/q/f/d) are "
                        "safe for a `(fmt, value)` tuple param — "
                        "pointers use {'ptr': kind}, bytes use {'bytes': b64}.")
            align, payload = min(struct.calcsize(fmt), 8), None
        elif isinstance(param, bytes):
            if len(param) > _MAX_PACK_BYTES_PARAM:
                raise ValueError(
                    f"{context}: bytes param too large: {len(param)} bytes "
                    f"(max {_MAX_PACK_BYTES_PARAM}). Move large buffers "
                    "to a pointer (kernel.in_ptr/out_ptr) or scratch.")
            payload, align = param, 1
        elif isinstance(param, bool):
            payload, align = bytes([param]), 1
        elif isinstance(param, torch.Tensor) and param.ndim == 0:
            value = param.cpu().numpy()
            payload, align = value.tobytes(), min(value.dtype.itemsize, 8)
        elif isinstance(param, (int, float)):
            raise TypeError(
                f"params[{i}]: bare {type(param).__name__} is ambiguous — "
                f"use np.uint32({param}), np.float32({param}), etc.")
        else:
            raise TypeError(f"params[{i}]: unsupported type {type(param)}")
        pad = (-len(buf)) % align if align > 1 else 0
        _extend_checked(buf, bytes(pad), f"{context} padding")
        if offsets is not None:
            offsets.append(len(buf))
        if isinstance(param, tuple):
            payload = struct.pack(f'<{fmt}', value)
        _extend_checked(buf, payload, context)
    if not kernel_params:
        return bytes(buf)
    header = struct.pack('<' + 'I' * (len(offsets) + 1), len(offsets), *offsets)
    _check_buffer_budget(len(buf), len(header), "kernel params header")
    return header + bytes(buf)


def build_param_buffer(params, worker_vas, num_inputs, ptr_align=8, scratch_va=0,
                        offsets_out=None):
    return _pack(params, worker_vas, num_inputs, ptr_align, scratch_va, offsets_out, False)


def _build_kernel_params_buffer(params, worker_vas, num_inputs, scratch_va=0):
    return _pack(params, worker_vas, num_inputs, 8, scratch_va, [], True)


def _has_tma_params(params):
    return any(isinstance(param, (_TMADesc, _TMADescBuilder)) for param in params)
