"""Opt-in PyTorch workarounds for legacy releases missing uint16/uint32/uint64 bitwise CUDA kernels.

Call ``apply_all()`` explicitly if targeting an older PyTorch release that lacks these kernels.
Nothing is registered automatically on import.
"""

import logging
import re
import warnings

import torch

logger = logging.getLogger(__name__)

# Workaround 1: unsigned-int bitwise ops (PyTorch <= 2.10).
#
# Older PyTorch releases lacked CUDA kernels for lshift, rshift, bitwise_or on uint16/32/64.
# Registering via torch.library.impl replaces the ENTIRE CUDA dispatch key (all dtypes),
# so these fallbacks handle bool, signed integers, scalar type promotion, and logical right
# shifts (without sign extension) uniformly.

_UNSIGNED_TO_SIGNED = {
    torch.uint16: torch.int16,
    torch.uint32: torch.int32,
    torch.uint64: torch.int64,
}


def _scalar_to_tensor(val: int | bool, out_dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Materialize a Python int/bool scalar as a 0-D tensor of ``out_dtype`` without overflow."""
    if out_dtype == torch.bool:
        return torch.tensor(bool(val), dtype=torch.bool, device=device)
    ival = int(val)
    bits = torch.iinfo(out_dtype).bits
    masked = ival & ((1 << bits) - 1)
    sign_bit = 1 << (bits - 1)
    signed_val = masked - (1 << bits) if (masked & sign_bit) else masked
    target = _UNSIGNED_TO_SIGNED.get(out_dtype, out_dtype)
    t = torch.tensor(signed_val, dtype=target, device=device)
    return t.view(out_dtype) if target is not out_dtype else t


def _coerce_shift_operands(self: torch.Tensor, other):
    """Align ``self`` and ``other`` to their PyTorch promoted dtype before shifting."""
    out_dtype = torch.result_type(self, other)
    lhs = self.to(out_dtype) if self.dtype != out_dtype else self
    if isinstance(other, torch.Tensor):
        rhs = other.to(out_dtype) if other.dtype != out_dtype else other
    else:
        rhs = other
    return lhs, rhs, out_dtype


def _logical_rshift(self: torch.Tensor, other):
    lhs, rhs, out_dtype = _coerce_shift_operands(self, other)
    signed = _UNSIGNED_TO_SIGNED.get(out_dtype)
    if signed is None:
        return torch.bitwise_right_shift(lhs, rhs)
    s_lhs = lhs.view(signed)
    bits = torch.iinfo(signed).bits
    max_signed = (1 << (bits - 1)) - 1
    if isinstance(rhs, torch.Tensor):
        s_rhs = rhs.view(signed) if rhs.dtype in _UNSIGNED_TO_SIGNED else rhs
        pos = torch.bitwise_right_shift(s_lhs, 1) & max_signed
        too_big = (s_rhs >= bits) | (s_rhs < 0)
        safe_shift = torch.where(too_big, 1, s_rhs)
        shifted = torch.bitwise_right_shift(pos, torch.clamp(safe_shift - 1, min=0))
        out = torch.where(too_big, 0, torch.where(s_rhs == 0, s_lhs, shifted))
        return out.view(out_dtype)
    shift = int(rhs)
    if shift == 0:
        return lhs
    if shift >= bits or shift < 0:
        return torch.zeros_like(lhs)
    pos = torch.bitwise_right_shift(s_lhs, 1) & max_signed
    return torch.bitwise_right_shift(pos, shift - 1).view(out_dtype)


def _logical_lshift(self: torch.Tensor, other):
    lhs, rhs, out_dtype = _coerce_shift_operands(self, other)
    signed = _UNSIGNED_TO_SIGNED.get(out_dtype)
    if signed is None:
        return torch.bitwise_left_shift(lhs, rhs)
    s_rhs = rhs.view(signed) if isinstance(rhs, torch.Tensor) and rhs.dtype in _UNSIGNED_TO_SIGNED else rhs
    return torch.bitwise_left_shift(lhs.view(signed), s_rhs).view(out_dtype)


def _bitwise_or_kernel(self, other):
    if not isinstance(self, torch.Tensor):
        if isinstance(other, torch.Tensor):
            return _bitwise_or_kernel(other, self)
        return self | other

    out_dtype = torch.result_type(self, other)
    lhs = self.to(out_dtype) if self.dtype != out_dtype else self
    if isinstance(other, torch.Tensor):
        rhs = other.to(out_dtype) if other.dtype != out_dtype else other
    else:
        rhs = _scalar_to_tensor(other, out_dtype, self.device)

    signed = _UNSIGNED_TO_SIGNED.get(out_dtype)
    if signed is not None:
        a = lhs.view(signed)
        b = rhs.view(signed)
        return torch.bitwise_not(torch.bitwise_and(torch.bitwise_not(a), torch.bitwise_not(b))).view(out_dtype)
    return torch.bitwise_not(torch.bitwise_and(torch.bitwise_not(lhs), torch.bitwise_not(rhs)))


def _patch_uint_bitwise_ops():
    registrations = [
        (_logical_lshift, [
            "aten::__lshift__.Scalar", "aten::__lshift__.Tensor",
        ]),
        (_logical_rshift, [
            "aten::__rshift__.Scalar", "aten::__rshift__.Tensor",
        ]),
        (_bitwise_or_kernel, [
            "aten::bitwise_or.Scalar", "aten::bitwise_or.Tensor",
        ]),
    ]
    registered = []
    for impl_fn, aten_names in registrations:
        for aten_name in aten_names:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    torch.library.impl(aten_name, "cuda")(impl_fn)
                registered.append(aten_name)
            except Exception:
                pass
    if registered:
        logger.info("Workaround: registered uint bitwise CUDA ops: %s",
                     ", ".join(registered))


_applied = False


def apply_all(*, force: bool = False):
    """Apply legacy PyTorch uint bitwise CUDA workarounds (only needed on PyTorch < 2.11)."""
    global _applied
    if _applied:
        return
    if not force:
        m = re.match(r"^(\d+)\.(\d+)", torch.__version__)
        if m is not None and (int(m.group(1)), int(m.group(2))) >= (2, 11):
            return
    _applied = True
    _patch_uint_bitwise_ops()
