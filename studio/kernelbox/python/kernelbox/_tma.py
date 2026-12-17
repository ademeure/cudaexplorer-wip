"""In-process TMA descriptor builders (torch for dtypes).
``_worker_helpers`` has its own numpy-only builder for the hardened planner.
cuda.bindings.driver is imported at call time so this imports on CPU-only hosts."""
from __future__ import annotations

import struct

import torch


class _TMADesc:
    """A 128-byte CUtensorMap kernel parameter (``KernelSession.tma_desc()``), packed at
    128-byte alignment: raw bytes, or a lazy builder resolving worker VAs."""
    __slots__ = ('data',)

    def __init__(self, data: bytes):
        assert len(data) == 128, (
            f"TMA descriptor must be 128 bytes, got {len(data)}")
        self.data = data


# torch dtype -> the name of the CUtensorMapDataType member it encodes as. The table names
# members rather than numbers because hand-copied numbers were wrong here once (int32 was 4,
# which is UINT64, and int8 was 12, which is TFLOAT32_FTZ). _tma_data_type resolves a name
# against cuda.bindings at call time.
_TORCH_DTYPE_TO_TMA = {
    torch.float32: "CU_TENSOR_MAP_DATA_TYPE_FLOAT32",
    torch.float16: "CU_TENSOR_MAP_DATA_TYPE_FLOAT16",
    torch.bfloat16: "CU_TENSOR_MAP_DATA_TYPE_BFLOAT16",
    torch.float64: "CU_TENSOR_MAP_DATA_TYPE_FLOAT64",
    torch.int32: "CU_TENSOR_MAP_DATA_TYPE_INT32",
    torch.uint8: "CU_TENSOR_MAP_DATA_TYPE_UINT8",
    # The enum has no INT8. A TMA tile copy moves the bytes unchanged, so UINT8 loads and
    # stores int8 data exactly.
    torch.int8: "CU_TENSOR_MAP_DATA_TYPE_UINT8",
}


def _tma_data_type(dtype):
    """The ``cu.CUtensorMapDataType`` member a torch dtype encodes as, or ValueError naming
    the supported dtypes."""
    name = _TORCH_DTYPE_TO_TMA.get(dtype)
    if name is None:
        raise ValueError(
            f"Unsupported dtype for TMA: {dtype}. "
            f"Valid: {', '.join(str(d) for d in _TORCH_DTYPE_TO_TMA)}.")
    from cuda.bindings import driver as cu
    return getattr(cu.CUtensorMapDataType, name)


# Torch-free geometry, re-exported (the MCP validates plans without torch).
from ._tma_geometry import (  # noqa: E402,F401
    _INTERLEAVE_32B, check_tma_offset, tma_global_alignment,
    tma_reach_bytes)


class _TMADescBuilder:
    """A TMA descriptor resolved at param-buffer time, when worker VAs exist; the map starts
    ``offset`` bytes into the buffer."""
    __slots__ = ('kind', 'index', 'dtype', 'rank', 'shape', 'strides',
                 'box_shape', 'elem_strides', 'swizzle', 'l2_promo',
                 'oob_fill', 'interleave', 'offset')

    def __init__(self, kind, index, dtype, shape, box_shape,
                 strides=None, elem_strides=None,
                 swizzle=0, l2_promo=0, oob_fill=0, interleave=0,
                 offset=0):
        self.kind = kind      # 'input' or 'output'
        self.index = index
        self.offset = check_tma_offset(offset, interleave)
        self.dtype = dtype
        self.rank = len(shape)
        self.shape = tuple(shape)
        self.strides = tuple(strides) if strides is not None else None
        self.box_shape = tuple(box_shape)
        self.elem_strides = (tuple(elem_strides)
                             if elem_strides is not None else None)
        self.swizzle = swizzle
        self.l2_promo = l2_promo
        self.oob_fill = oob_fill
        self.interleave = interleave

    def resolve(self, worker_va):
        """The CUtensorMap at the resolved worker VA plus ``offset``."""
        address = int(worker_va) + self.offset
        align = tma_global_alignment(self.interleave)
        if address % align:
            raise ValueError(
                f"tma_desc {self.kind}[{self.index}]: global address "
                f"{address:#x} (buffer {int(worker_va):#x} + offset "
                f"{self.offset}) is not {align}-byte aligned, which "
                "cuTensorMapEncodeTiled requires")
        return _create_tma_desc(
            global_address=address,
            dtype=self.dtype,
            shape=self.shape,
            strides=self.strides,
            box_shape=self.box_shape,
            elem_strides=self.elem_strides,
            swizzle=self.swizzle,
            l2_promo=self.l2_promo,
            oob_fill=self.oob_fill,
            interleave=self.interleave,
        )


def _create_tma_desc(global_address, dtype, shape, box_shape,
                     strides=None, elem_strides=None,
                     swizzle=0, l2_promo=0, oob_fill=0, interleave=0):
    """Encode a 128-byte CUtensorMap (``cuTensorMapEncodeTiled``). ``shape``, ``box_shape``,
    ``strides`` (bytes, rank-1 entries; None: contiguous) and ``elem_strides`` are
    innermost-first; ``swizzle``, ``l2_promo``, ``oob_fill`` and ``interleave`` are the
    CU_TENSOR_MAP_* enums. Errors name the offending shape, strides, swizzle and fill."""
    from cuda.bindings import driver as cu

    rank = len(shape)
    tma_data_type = _tma_data_type(dtype)

    elem_size = dtype.itemsize

    # Contiguous: cumulative byte products. CUDA wants >= 1 stride entry even at rank 1.
    if strides is None:
        strides_bytes = []
        stride = elem_size
        for i in range(rank - 1):
            stride *= shape[i]
            strides_bytes.append(stride)
        if not strides_bytes:
            strides_bytes.append(elem_size)
        strides = tuple(strides_bytes)

    if elem_strides is None:
        elem_strides = (1,) * rank

    global_dim = [cu.cuuint64_t(s) for s in shape]
    global_strides = [cu.cuuint64_t(s) for s in strides]
    box_dim = [cu.cuuint32_t(s) for s in box_shape]
    e_strides = [cu.cuuint32_t(s) for s in elem_strides]

    err, tmap = cu.cuTensorMapEncodeTiled(
        tma_data_type,
        rank,
        global_address,
        global_dim,
        global_strides,
        box_dim,
        e_strides,
        cu.CUtensorMapInterleave(interleave),
        cu.CUtensorMapSwizzle(swizzle),
        cu.CUtensorMapL2promotion(l2_promo),
        cu.CUtensorMapFloatOOBfill(oob_fill),
    )
    if err != 0:
        try:
            err_name = cu.CUresult(err).name
        except Exception:
            err_name = str(err)
        raise RuntimeError(
            f"cuTensorMapEncodeTiled failed: {err_name}\n"
            f"  dtype={dtype}, rank={rank}, addr={hex(global_address)}\n"
            f"  shape={shape}, strides={strides}\n"
            f"  box_shape={box_shape}, elem_strides={elem_strides}\n"
            f"  swizzle={swizzle}, l2_promo={l2_promo}, oob_fill={oob_fill}")

    # The 128 raw bytes of the opaque field (16 x uint64).
    raw = b''
    for qword in tmap.opaque:
        raw += struct.pack('<Q', int(qword))
    assert len(raw) == 128
    return _TMADesc(raw)
