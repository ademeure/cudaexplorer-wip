"""Torch-free tensor-map geometry (alignment, offset check, byte reach) for the MCP server's
plan validation; ``_tma.py`` imports torch and re-exports these."""
from __future__ import annotations


# The one interleave raising the globalAddress alignment (cuda.h).
_INTERLEAVE_32B = 2


def tma_global_alignment(interleave=0) -> int:
    """``globalAddress`` alignment for ``cuTensorMapEncodeTiled``: 16, or 32 under
    INTERLEAVE_32B (the 16U4/16U6 types needing 32 have no torch dtype here)."""
    return 32 if interleave == _INTERLEAVE_32B else 16


def check_tma_offset(offset, interleave=0, what="tma_desc") -> int:
    """A map's byte ``offset`` into its buffer, validated: a non-negative int keeping the
    driver's alignment. Interleaved maps refuse: their reach is not the stride sum."""
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError(f"{what} 'offset' must be a non-negative int "
                         f"(bytes into the buffer), got {offset!r}")
    if offset and interleave:
        raise ValueError(f"{what} 'offset' {offset} with interleave "
                         f"{interleave}: an interleaved map's reach is not "
                         "the stride sum, so it cannot be bounded inside its "
                         "buffer; bind it at the buffer's base")
    align = tma_global_alignment(interleave)
    if offset % align:
        raise ValueError(f"{what} 'offset' {offset} is not a multiple of "
                         f"{align}: cuTensorMapEncodeTiled needs a "
                         f"{align}-byte aligned global address")
    return offset


def tma_reach_bytes(elem_size, shape, strides=None) -> int:
    """How far past its address a map reaches: ``elem_size * shape[0] + sum((shape[i] - 1) *
    strides[i - 1])`` (``strides`` None = packed). Out-of-bounds TMA reads nothing."""
    shape = [int(d) for d in shape]
    if strides is None:
        strides, acc = [], elem_size
        for d in shape[:-1]:
            acc *= d
            strides.append(acc)
    return elem_size * shape[0] + sum(
        (d - 1) * int(s) for d, s in zip(shape[1:], strides))
