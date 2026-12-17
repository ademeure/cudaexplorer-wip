"""Output buffers: zero-copy VMM pointers as torch tensors (``__cuda_array_interface__``, with a
DtoD copy for bfloat16) and outputs= spec normalization."""
from __future__ import annotations

import torch

from ._spec_parse import _parse_output_spec


class _CUDAPtr:
    """Wraps a raw CUDA device pointer for torch.as_tensor via __cuda_array_interface__."""
    __slots__ = ('__cuda_array_interface__',)

    def __init__(self, ptr, shape, typestr):
        self.__cuda_array_interface__ = {
            'shape': shape, 'typestr': typestr,
            'data': (ptr, False), 'version': 3,
        }


_TORCH_DTYPE_TO_TYPESTR = {
    torch.float32: '<f4', torch.float16: '<f2', torch.float64: '<f8',
    torch.int32: '<i4', torch.int16: '<i2', torch.int64: '<i8',
    torch.int8: '<i1', torch.uint8: '<u1', torch.bool: '|b1',
}


def _vmm_to_tensor(ptr, n, dtype):
    """A torch CUDA tensor on a VMM pointer, zero-copy where the dtype allows."""
    typestr = _TORCH_DTYPE_TO_TYPESTR.get(dtype)
    if typestr is not None:
        return torch.as_tensor(_CUDAPtr(ptr, (n,), typestr), device='cuda')
    # No __cuda_array_interface__ for bfloat16: copy.
    from . import vmm
    from ._worker_proto import _dtype_elem_size
    elem_sz = _dtype_elem_size(dtype)
    t = torch.empty(n, dtype=dtype, device='cuda')
    vmm.memcpy_dtod(t.data_ptr(), ptr, n * elem_sz)
    return t


def _resolve_outputs(outputs, default_dtype, default_n, context=None):
    """An outputs spec -> [(dtype, n)]: a count, one spec string ("float32;n=16"), or a list of
    spec strings or torch dtypes."""
    if isinstance(outputs, int):
        return [(default_dtype, default_n)] * outputs
    if isinstance(outputs, str):
        # A bare string is one spec; iterating it would parse characters.
        outputs = [outputs]

    result = []
    for spec in outputs:
        if isinstance(spec, torch.dtype):
            result.append((spec, default_n))
        elif isinstance(spec, str):
            result.append(_parse_output_spec(
                spec, default_dtype, default_n, context))
        else:
            raise ValueError(
                f"Invalid output spec: {spec!r}\n"
                f"  Expected: int, dtype string, or \"dtype;n=N\".\n"
                f"  Examples: \"float32\", \"float16;n=1\", 2")
    return result


# A declared seam for kernelscope's kbox_runner (docs/PUBLIC_API.md): frozen name.
TORCH_DTYPE_TO_TYPESTR = _TORCH_DTYPE_TO_TYPESTR
