"""Floating-point error metrics: dtype-aware ULP distance and an IEEE-754
error taxonomy. Compares a candidate array against a higher-precision
truth and returns an ErrorSpectrum that keeps per-element arrays, counts
pathologies (spurious/missing inf and NaN, sign flips, flush-to-zero)
separately from rounding error, and runs on CPU (numpy, lazy torch).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Mapping, Sequence

import numpy as np

from numscope._util import json_value as _jsonable


@dataclass(frozen=True)
class DtypeParams:
    """IEEE-754-ish format parameters: mantissa_bits are stored fraction bits (precision p
    = mantissa_bits + 1); emin_normal is the smallest normal exponent.
    """

    name: str
    mantissa_bits: int
    emin_normal: int
    max_finite: float

    @property
    def smallest_subnormal(self) -> float:
        return 2.0 ** (self.emin_normal - self.mantissa_bits)

    @property
    def smallest_normal(self) -> float:
        return 2.0 ** self.emin_normal


# float8_e4m3fn: bias 7, 3 mantissa bits, max finite 448, smallest normal 2**-6, no infinity
# (the top code is NaN; see _F8E4M3_MAGNITUDES).
_DTYPE_TABLE: dict[str, DtypeParams] = {
    "float8_e4m3fn": DtypeParams("float8_e4m3fn", 3, -6, 448.0),
    "float16": DtypeParams("float16", 10, -14, 65504.0),
    "bfloat16": DtypeParams("bfloat16", 7, -126, 3.3895313892515355e38),
    "float32": DtypeParams("float32", 23, -126, 3.4028234663852886e38),
    "float64": DtypeParams("float64", 52, -1022, 1.7976931348623157e308),
}

_DTYPE_ALIASES: dict[str, str] = {
    "half": "float16",
    "fp16": "float16",
    "f16": "float16",
    "bf16": "bfloat16",
    "float": "float32",
    "fp32": "float32",
    "f32": "float32",
    "single": "float32",
    "double": "float64",
    "fp64": "float64",
    "f64": "float64",
    # Only e4m3 is on the grid; do not alias e5m2 here.
    "e4m3": "float8_e4m3fn",
    "f8e4m3": "float8_e4m3fn",
    "fp8e4m3": "float8_e4m3fn",
    "fp8_e4m3": "float8_e4m3fn",
    "float8_e4m3": "float8_e4m3fn",
}


def dtype_params(dtype: Any) -> DtypeParams:
    """Resolve a torch/numpy dtype, scalar type or string to DtypeParams (idempotent)."""
    if isinstance(dtype, DtypeParams):
        return dtype
    name = _dtype_name(dtype)
    name = _DTYPE_ALIASES.get(name, name)
    if name not in _DTYPE_TABLE:
        raise ValueError(
            f"Unsupported float dtype {dtype!r} (resolved to {name!r}); "
            f"known: {sorted(_DTYPE_TABLE)} + aliases {sorted(_DTYPE_ALIASES)}"
        )
    return _DTYPE_TABLE[name]


def _dtype_name(dtype: Any) -> str:
    if isinstance(dtype, str):
        return dtype.lower().replace("torch.", "").strip()
    s = str(dtype).lower()
    if s.startswith("torch."):
        return s[len("torch."):]
    try:
        return np.dtype(dtype).name
    except (TypeError, ValueError):
        return s


def is_float_dtype(dtype: Any) -> bool:
    """True if ``dtype`` resolves to a supported float format
    (fp8 e4m3fn / fp16 / bf16 / fp32 / fp64)."""
    try:
        dtype_params(dtype)
        return True
    except ValueError:
        return False


def to_float64(x: Any, *, exact: bool = False) -> np.ndarray:
    """Flat float64 copy preserving inf/NaN; bf16/fp16 widen losslessly through torch.
    ``exact`` refuses integers that float64 rounds, for values that are compared."""
    if _is_torch_tensor(x):
        import torch  # local import keeps the core numpy-only at import time

        t = x.detach().cpu()
        if t.is_complex():
            raise ValueError(
                "complex values are unsupported by NumScope's real-valued error metrics"
            )
        if t.is_floating_point():
            # Some Torch floating formats (BF16/float8) have no NumPy dtype.
            t = t.to(torch.float64)
        elif t.dtype == torch.bool:
            t = t.to(torch.int64)
        arr = t.numpy()
    else:
        arr = np.asarray(x)
    if np.iscomplexobj(arr):
        raise ValueError(
            "complex values are unsupported by NumScope's real-valued error metrics"
        )
    if exact and arr.dtype.kind in "iuO":
        _require_exact_float64(arr.reshape(-1))
    elif exact and isinstance(x, (list, tuple)):
        # NumPy may already have rounded a list that mixes ints and floats.
        _require_exact_float64(np.asarray(x, dtype=object).reshape(-1))
    return np.asarray(arr, dtype=np.float64).reshape(-1)


def _require_exact_float64(arr: np.ndarray) -> None:
    """Refuse integers that float64 rounds: 2**53 + 1 would compare equal to 2**53. An object
    array is checked element by element, since NumPy never inferred one dtype for it."""
    values = arr.astype(np.float64)
    # Rounding is monotonic, so only values at or past 2**53 can have moved.
    big = np.abs(values) >= 2.0 ** 53
    if any(isinstance(i, (int, np.integer)) and int(v) != int(i)
           for v, i in zip(values[big].tolist(), arr[big].tolist())):
        raise ValueError(
            "integer values past 2**53 do not convert to float64 exactly; "
            "compare integer outputs with compare_exact"
        )


def _array_shape(x: Any) -> tuple[int, ...]:
    shape = getattr(x, "shape", None)
    if shape is None:
        shape = np.asarray(x).shape
    return tuple(int(s) for s in shape)


def infer_dtype(x: Any, fallback: Any | None = None) -> str:
    """Canonical dtype name of a tensor or array, else fallback (or float32)."""
    if _is_torch_tensor(x):
        name = _dtype_name(x.dtype)
        if is_float_dtype(name):
            return _DTYPE_ALIASES.get(name, name)
        if x.is_floating_point():
            dtype_params(x.dtype)  # raise a precise unsupported-float error
    elif isinstance(x, np.ndarray):
        name = _dtype_name(x.dtype)
        if is_float_dtype(name):
            return _DTYPE_ALIASES.get(name, name)
        if np.issubdtype(x.dtype, np.floating):
            dtype_params(x.dtype)  # typed floats must not silently use fp32
    if fallback is not None:
        return _DTYPE_ALIASES.get(_dtype_name(fallback), _dtype_name(fallback))
    return "float32"


def _is_torch_tensor(x: Any) -> bool:
    return type(x).__module__.startswith("torch") and hasattr(x, "detach")


def float_hex(value: Any, dtype: Any) -> str:
    """Bit-pattern for a scalar on the requested dtype grid."""
    name = dtype_params(dtype).name
    v = float(value)
    # Overflow to infinity is the requested narrow-grid representation, not a
    # condition callers can act on, so keep these diagnostic conversions quiet.
    with np.errstate(over="ignore", invalid="ignore"):
        if name == "float32":
            return f"0x{np.array(v, dtype=np.float32).view(np.uint32).item():08x}"
        if name == "float64":
            return f"0x{np.array(v, dtype=np.float64).view(np.uint64).item():016x}"
        if name == "float16":
            return f"0x{np.array(v, dtype=np.float16).view(np.uint16).item():04x}"
        if name == "bfloat16":
            bits = _bf16_rounded_code(np.array(v, dtype=np.float64)).item()
            return f"0x{bits:04x}"
        if name == "float8_e4m3fn":
            bits = _f8e4m3_code(np.array(v, dtype=np.float64)).item()
            return f"0x{bits:02x}"
    return ""


def ulp_size(values: np.ndarray, dtype: Any) -> np.ndarray:
    """Spacing of the dtype grid at each value: the distance to the next representable
    value above |x|. frexp keeps power-of-two boundaries exact; subnormals and zero
    share the smallest-subnormal spacing.
    """
    p = dtype_params(dtype)
    ax = np.abs(np.asarray(values, dtype=np.float64))
    finite = np.isfinite(ax)
    zero = ax == 0
    # frexp gives |x| in [2**(e-1), 2**e), so the binade exponent is e - 1.
    mant, exp = np.frexp(np.where(finite, ax, 1.0))
    binexp = exp - 1
    # frexp(0) gives exp=0 (binexp=-1), so pin zero to the subnormal binade
    # explicitly; subnormals already have very-negative exp and clamp up.
    binexp = np.where(zero, p.emin_normal, binexp)
    binexp = np.maximum(binexp, p.emin_normal)
    out = np.exp2((binexp - p.mantissa_bits).astype(np.float64))
    out = np.where(finite, out, np.inf)
    return out


def _float_bits_to_ordered(bits: np.ndarray, width: int) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.uint64)
    mask = np.uint64((1 << width) - 1) if width < 64 else np.uint64(0xFFFFFFFFFFFFFFFF)
    sign = np.uint64(1 << (width - 1))
    # Shift the negative half by one so -0 and +0 share one coordinate. This
    # keeps the numerical lattice continuous: -minsub -> either signed zero is
    # one step, and -minsub -> +minsub is two, with no phantom zero between.
    negative = (((~bits) & mask) + np.uint64(1)) & mask
    return np.where((bits & sign) != 0, negative, bits | sign).astype(np.uint64)


def _ordered_to_float_bits(ordered: np.ndarray, width: int) -> np.ndarray:
    ordered = np.asarray(ordered, dtype=np.uint64)
    mask = np.uint64((1 << width) - 1) if width < 64 else np.uint64(0xFFFFFFFFFFFFFFFF)
    sign = np.uint64(1 << (width - 1))
    # Invert the collapsed-zero mapping above. The shared zero coordinate is
    # decoded as +0; its numeric value is identical to -0 for interpolation.
    standard_negative = ordered.copy()
    below_zero = ordered < sign
    standard_negative[below_zero & (ordered != 0)] -= np.uint64(1)
    negative_bits = (~standard_negative) & mask
    return np.where(below_zero, negative_bits, ordered & ~sign).astype(np.uint64)


def _bf16_rounded_code(values: np.ndarray) -> np.ndarray:
    rounded = _round_to_bf16(np.asarray(values, dtype=np.float64))
    u = rounded.astype(np.float32).view(np.uint32).astype(np.uint64)
    return u >> np.uint64(16)


def _build_f8e4m3_magnitudes() -> np.ndarray:
    """The 128 positive float8_e4m3fn magnitudes indexed by code
    (exponent_field * 8 + mantissa), strictly increasing so searchsorted
    inverts it. Code 0x7F is NaN in hardware but +inf here, the same virtual
    top-binade step fp16/bf16 get; otherwise every overflow would collapse
    onto 448 with 0 ULP error. Non-finite operands never reach a ULP number.
    """
    codes = np.arange(128, dtype=np.float64)
    exponent = np.floor(codes / 8.0)
    mantissa = codes - 8.0 * exponent
    subnormal = mantissa * 2.0 ** -9              # exponent field 0
    normal = (1.0 + mantissa / 8.0) * np.exp2(exponent - 7.0)
    values = np.where(exponent == 0, subnormal, normal)
    values[127] = np.inf                          # virtual top (hw: NaN)
    return values


_F8E4M3_MAGNITUDES: np.ndarray = _build_f8e4m3_magnitudes()


def _f8e4m3_code(values: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even e4m3fn code; NaN and overflow map to the top code."""
    rounded = _round_to_f8e4m3(np.asarray(values, dtype=np.float64))
    magnitude = np.abs(rounded)
    # searchsorted puts NaN past the end; clip folds it onto the NaN code.
    index = np.searchsorted(_F8E4M3_MAGNITUDES, magnitude)
    index = np.clip(index, 0, 127).astype(np.uint64)
    sign = np.signbit(rounded).astype(np.uint64) << np.uint64(7)
    return (index | sign).astype(np.uint64)


def _rounded_bits(values: np.ndarray, dtype: Any) -> tuple[np.ndarray, int]:
    name = dtype_params(dtype).name
    a = np.asarray(values, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        if name == "float16":
            return a.astype(np.float16).view(np.uint16).astype(np.uint64), 16
        if name == "float32":
            return a.astype(np.float32).view(np.uint32).astype(np.uint64), 32
        if name == "float64":
            return a.astype(np.float64).view(np.uint64), 64
        if name == "bfloat16":
            return _bf16_rounded_code(a), 16
        if name == "float8_e4m3fn":
            return _f8e4m3_code(a), 8
    raise ValueError(f"cannot map {name} onto a ULP lattice")


def _values_from_bits(bits: np.ndarray, dtype: Any) -> np.ndarray:
    name = dtype_params(dtype).name
    bits = np.asarray(bits, dtype=np.uint64)
    if name == "float16":
        return bits.astype(np.uint16).view(np.float16).astype(np.float64)
    if name == "float32":
        return bits.astype(np.uint32).view(np.float32).astype(np.float64)
    if name == "float64":
        return bits.astype(np.uint64).view(np.float64)
    if name == "bfloat16":
        u32 = (bits.astype(np.uint32) << np.uint32(16))
        return u32.view(np.float32).astype(np.float64)
    if name == "float8_e4m3fn":
        code = bits & np.uint64(0xFF)
        magnitude = _F8E4M3_MAGNITUDES[(code & np.uint64(0x7F)).astype(np.intp)]
        return np.where((code & np.uint64(0x80)) != 0, -magnitude, magnitude)
    raise ValueError(f"cannot decode {name} from a ULP lattice")


def _ulp_lattice_parts(values: np.ndarray, dtype: Any) -> tuple[np.ndarray, np.ndarray]:
    """Integer lattice coordinate and local fractional offset, kept apart because adding a
    tiny fraction to a coordinate near 2**31 loses it before the subtraction.
    """
    v = np.asarray(values, dtype=np.float64)
    bits, width = _rounded_bits(v, dtype)
    ordered = _float_bits_to_ordered(bits, width)
    rounded = _values_from_bits(bits, dtype)

    # A finite value past the overflow midpoint rounds to inf, which cannot be an interpolation
    # endpoint; continue from signed max-finite with the virtual top-binade step.
    overflowed = np.isfinite(v) & np.isinf(rounded)
    if overflowed.any():
        base = np.copysign(dtype_params(dtype).max_finite, v[overflowed])
        base_bits, _ = _rounded_bits(base, dtype)
        ordered[overflowed] = _float_bits_to_ordered(base_bits, width)
        rounded[overflowed] = base

    offset = np.zeros(v.shape, dtype=np.float64)
    finite = np.isfinite(v) & np.isfinite(rounded)
    high = finite & (rounded > v)
    low = finite & (rounded < v)

    if high.any():
        upper = ordered[high]
        lower = upper - np.uint64(1)
        lower_v = _values_from_bits(_ordered_to_float_bits(lower, width), dtype)
        upper_v = rounded[high]
        spacing = upper_v - lower_v
        # The lower neighbour underflowed to -inf: use the
        # binade spacing at rounded as the virtual step.
        nf = ~np.isfinite(spacing)
        if nf.any():
            sp = ulp_size(upper_v, dtype)
            spacing = np.where(nf, sp, spacing)
        with np.errstate(invalid="ignore", divide="ignore"):
            offset[high] = (v[high] - upper_v) / spacing

    if low.any():
        lower = ordered[low]
        upper = lower + np.uint64(1)
        lower_v = rounded[low]
        upper_v = _values_from_bits(_ordered_to_float_bits(upper, width), dtype)
        spacing = upper_v - lower_v
        # The upper neighbour overflowed to +inf: use the top-binade spacing so values above
        # max-finite do not report 0 ULP.
        nf = ~np.isfinite(spacing)
        if nf.any():
            sp = ulp_size(lower_v, dtype)
            spacing = np.where(nf, sp, spacing)
        with np.errstate(invalid="ignore", divide="ignore"):
            offset[low] = (v[low] - lower_v) / spacing

    return ordered, offset


def _ulp_lattice_distance(
    candidate: np.ndarray,
    truth: np.ndarray,
    dtype: Any,
) -> tuple[np.ndarray, np.ndarray]:
    oc, fc = _ulp_lattice_parts(candidate, dtype)
    ot, ft = _ulp_lattice_parts(truth, dtype)
    ge = oc >= ot
    magnitude = np.where(ge, oc - ot, ot - oc).astype(np.float64)
    integer_delta = np.where(ge, magnitude, -magnitude)
    signed = integer_delta + fc - ft
    return np.abs(signed), signed


def _ulp_lattice_distance_f64(c: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact float64 ULP distance (unsigned, signed). Coordinates
    exceed 2**53, so difference in uint64 and convert only the
    small magnitude; distances beyond 2**63 saturate.
    """
    cb = np.asarray(c, dtype=np.float64).view(np.uint64)
    tb = np.asarray(t, dtype=np.float64).view(np.uint64)
    oc = _float_bits_to_ordered(cb, 64)
    ot = _float_bits_to_ordered(tb, 64)
    # Directional, not circular: a circular shortcut through the NaN bit-space flips the sign
    # for extreme opposite-sign operands.
    ge = oc >= ot
    mag_u = np.where(ge, oc - ot, ot - oc).astype(np.uint64)
    mag = mag_u.astype(np.float64)
    signed = np.where(ge, mag, -mag)
    return mag, signed


def ulp_error(candidate: np.ndarray, truth: np.ndarray, dtype: Any) -> np.ndarray:
    """Unsigned ULP distance on the ordered target-dtype lattice; NaN where either operand
    is non-finite, 0 for exact equality (including +0 vs -0).
    """
    c = np.asarray(candidate, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    both_finite = np.isfinite(c) & np.isfinite(t)
    with np.errstate(invalid="ignore", divide="ignore"):
        if dtype_params(dtype).name == "float64":
            err, _ = _ulp_lattice_distance_f64(c, t)
        else:
            err, _ = _ulp_lattice_distance(c, t, dtype)
    err = np.where(both_finite, err, np.nan)
    err = np.where(both_finite & (c == t), 0.0, err)
    return err


def signed_ulp_error(candidate: np.ndarray, truth: np.ndarray, dtype: Any) -> np.ndarray:
    """Signed ULP error (+ means candidate reads high);
    exposes systematic bias an unsigned metric hides.
    """
    c = np.asarray(candidate, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    both_finite = np.isfinite(c) & np.isfinite(t)
    with np.errstate(invalid="ignore", divide="ignore"):
        if dtype_params(dtype).name == "float64":
            _, err = _ulp_lattice_distance_f64(c, t)
        else:
            _, err = _ulp_lattice_distance(c, t, dtype)
    err = np.where(both_finite, err, np.nan)
    # Same clamp as ulp_error, or +0 vs -0 reports a spurious 1 ULP.
    err = np.where(both_finite & (c == t), 0.0, err)
    return err


def round_to_dtype(values: Any, dtype: Any) -> np.ndarray:
    """Round-to-nearest-even image on the dtype grid, as float64: the ULP-0 target. NumPy-only."""
    p = dtype_params(dtype)
    a = np.asarray(values, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        if p.name == "float64":
            return a.copy()
        if p.name == "float32":
            return a.astype(np.float32).astype(np.float64)
        if p.name == "float16":
            return a.astype(np.float16).astype(np.float64)
        if p.name == "bfloat16":
            return _round_to_bf16(a)
        if p.name == "float8_e4m3fn":
            return _round_to_f8e4m3(a)
    raise ValueError(f"cannot round to {p.name}")


def _round_to_bf16(a: np.ndarray) -> np.ndarray:
    """Going through float32 double-rounds values beside a BF16
    midpoint; scaling by the binade spacing keeps the RNE
    decision in float64 (the scaled magnitude is at most 256).
    """
    values = np.asarray(a, dtype=np.float64)
    magnitude = np.abs(values)
    finite_nonzero = np.isfinite(magnitude) & (magnitude != 0)
    _, exponent = np.frexp(np.where(finite_nonzero, magnitude, 1.0))
    spacing = np.exp2((np.maximum(exponent - 1, -126) - 7).astype(np.float64))
    with np.errstate(over="ignore", invalid="ignore"):
        rounded = np.rint(magnitude / spacing) * spacing
    rounded = np.where(rounded > _DTYPE_TABLE["bfloat16"].max_finite, np.inf, rounded)
    return np.copysign(rounded, values)


def _round_to_f8e4m3(a: np.ndarray) -> np.ndarray:
    """Same method as _round_to_bf16 (scaled magnitude at most
    16). Past the top midpoint (464) this returns inf where
    hardware stores NaN; both are non-finite to the taxonomy.
    """
    values = np.asarray(a, dtype=np.float64)
    magnitude = np.abs(values)
    finite_nonzero = np.isfinite(magnitude) & (magnitude != 0)
    _, exponent = np.frexp(np.where(finite_nonzero, magnitude, 1.0))
    spacing = np.exp2((np.maximum(exponent - 1, -6) - 3).astype(np.float64))
    with np.errstate(over="ignore", invalid="ignore"):
        rounded = np.rint(magnitude / spacing) * spacing
    rounded = np.where(rounded > _DTYPE_TABLE["float8_e4m3fn"].max_finite,
                       np.inf, rounded)
    return np.copysign(rounded, values)


def bf16_rne_bits(values: Any, *, zero_subnormal_equal: bool = True) -> np.ndarray:
    """BF16 RNE bits normalised for value comparison: one quiet NaN, +0 for both zeros and,
    by default, subnormals equal to zero.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        values64 = np.asarray(values, dtype=np.float64)
    bits = _bf16_rounded_code(values64).astype(np.uint16)
    exp = bits & np.uint16(0x7F80)
    mant = bits & np.uint16(0x007F)
    is_nan = (exp == np.uint16(0x7F80)) & (mant != 0)
    if zero_subnormal_equal:
        bits = np.where(exp == 0, np.uint16(0), bits).astype(np.uint16)
    bits = np.where(is_nan, np.uint16(0x7FC0), bits).astype(np.uint16)
    bits = np.where((bits & np.uint16(0x7FFF)) == 0, np.uint16(0), bits)
    return bits.astype(np.uint16)


def bf16_rne_mismatch(
    candidate: Any, truth: Any, *, zero_subnormal_equal: bool = True
) -> np.ndarray:
    """Per-element 0/1 mismatch after BF16 RNE and normalised equality."""
    c = bf16_rne_bits(candidate, zero_subnormal_equal=zero_subnormal_equal)
    t = bf16_rne_bits(truth, zero_subnormal_equal=zero_subnormal_equal)
    return (c != t).astype(np.float64)


# Mutually exclusive categories in category_codes()'s priority order; FINITE is the fall-through.
FINITE = "finite"
NAN_MATCH = "nan_match"
INF_MATCH = "inf_match"
SPURIOUS_NAN = "spurious_nan"
MISSING_NAN = "missing_nan"
SPURIOUS_INF = "spurious_inf"
MISSING_INF = "missing_inf"
WRONG_SIGN_INF = "wrong_sign_inf"
SIGN_ERROR = "sign_error"
FLUSH_TO_ZERO = "flush_to_zero"
FLUSH_SUBNORMAL_TO_ZERO = "flush_subnormal_to_zero"
SPURIOUS_NONZERO = "spurious_nonzero"

CATEGORIES: tuple[str, ...] = (
    FINITE,
    NAN_MATCH,
    INF_MATCH,
    SPURIOUS_NAN,
    MISSING_NAN,
    SPURIOUS_INF,
    MISSING_INF,
    WRONG_SIGN_INF,
    SIGN_ERROR,
    FLUSH_TO_ZERO,
    FLUSH_SUBNORMAL_TO_ZERO,
    SPURIOUS_NONZERO,
)

_CATEGORY_CODE = {name: i for i, name in enumerate(CATEGORIES)}

# Categories that are almost never just rounding: look at these first.
PATHOLOGY_CATEGORIES: frozenset[str] = frozenset(
    {
        SPURIOUS_NAN,
        MISSING_NAN,
        SPURIOUS_INF,
        MISSING_INF,
        WRONG_SIGN_INF,
        SIGN_ERROR,
        FLUSH_TO_ZERO,
        FLUSH_SUBNORMAL_TO_ZERO,
        SPURIOUS_NONZERO,
    }
)

CATEGORY_DESCRIPTIONS: dict[str, str] = {
    FINITE: "both finite & comparable; magnitude error captured in ULPs",
    NAN_MATCH: "both NaN (agreement)",
    INF_MATCH: "both same-signed infinity (agreement)",
    SPURIOUS_NAN: "candidate NaN, reference finite/inf — produced a NaN it shouldn't",
    MISSING_NAN: "reference NaN, candidate not — failed to produce a NaN",
    SPURIOUS_INF: "candidate inf, reference finite — overflowed when it shouldn't",
    MISSING_INF: "reference inf, candidate finite — clamped/failed to overflow",
    WRONG_SIGN_INF: "both inf, opposite sign",
    SIGN_ERROR: "both finite, opposite (nonzero) sign",
    FLUSH_TO_ZERO: "reference normal nonzero, candidate exactly 0 — normal-range flush-to-zero",
    FLUSH_SUBNORMAL_TO_ZERO: "reference below-normal nonzero, candidate exactly 0 — subnormal/tiny FTZ behavior",
    SPURIOUS_NONZERO: "reference exactly 0, candidate nonzero",
}

# Single source of truth for the HTML reports. Pathologies use vivid colours outside the
# green->red finite-error ramp so they stand out.
CATEGORY_COLORS: dict[str, str] = {
    FINITE: "#37b24d",
    NAN_MATCH: "#ced4da",
    INF_MATCH: "#adb5bd",
    SPURIOUS_NAN: "#000000",
    MISSING_NAN: "#00c2ff",
    SPURIOUS_INF: "#ff00c3",
    MISSING_INF: "#9b3dff",
    WRONG_SIGN_INF: "#1d4ed8",
    SIGN_ERROR: "#ff1493",
    FLUSH_TO_ZERO: "#00b8a3",
    FLUSH_SUBNORMAL_TO_ZERO: "#12d6c5",
    SPURIOUS_NONZERO: "#5b21b6",
}


def category_codes(
    candidate: np.ndarray,
    truth: np.ndarray,
    dtype: Any | None = None,
) -> np.ndarray:
    """Each element's category as its index in CATEGORIES (uint8). The candidate is read
    as represented, so a bf16 inf stays inf."""
    c = np.asarray(candidate, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)

    c_nan, t_nan = np.isnan(c), np.isnan(t)
    c_inf, t_inf = np.isinf(c), np.isinf(t)
    c_fin, t_fin = np.isfinite(c), np.isfinite(t)
    same_sign_inf = c_inf & t_inf & (np.sign(c) == np.sign(t))
    diff_sign_inf = c_inf & t_inf & (np.sign(c) != np.sign(t))
    # signbit (not c*t) so tiny opposite-sign values don't underflow the product
    # to 0, and so +0 vs -0 is *not* flagged as a sign error.
    opp_sign = c_fin & t_fin & (c != 0) & (t != 0) & (np.signbit(c) != np.signbit(t))

    flush = c_fin & t_fin & (t != 0) & (c == 0)
    if dtype is not None:
        p = dtype_params(dtype)
        flush_subnormal = flush & (np.abs(t) < p.smallest_normal)
    else:
        flush_subnormal = np.zeros(c.shape, dtype=bool)
    flush_normal = flush & ~flush_subnormal

    conditions = [
        c_nan & t_nan,
        c_nan & ~t_nan,
        t_nan & ~c_nan,
        same_sign_inf,
        diff_sign_inf,
        c_inf & t_fin,
        t_inf & c_fin,
        opp_sign,
        flush_normal,
        flush_subnormal,
        c_fin & t_fin & (t == 0) & (c != 0),
    ]
    choices = [
        NAN_MATCH,
        SPURIOUS_NAN,
        MISSING_NAN,
        INF_MATCH,
        WRONG_SIGN_INF,
        SPURIOUS_INF,
        MISSING_INF,
        SIGN_ERROR,
        FLUSH_TO_ZERO,
        FLUSH_SUBNORMAL_TO_ZERO,
        SPURIOUS_NONZERO,
    ]
    # small-int codes, not strings: counting or masking 4M names as Python objects took seconds
    return np.select(conditions, [_CATEGORY_CODE[c] for c in choices], default=0).astype(np.uint8)


# Upper-inclusive thresholds for "fraction within N ULP"; 0.0 is the exact-match bucket.
ULP_THRESHOLDS: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0, 256.0)


def _pctl_dict(vals: np.ndarray, qs: Sequence[float]) -> dict[str, float]:
    if vals.size == 0:
        return {f"p{q:g}": float("nan") for q in qs}
    pct = np.atleast_1d(np.percentile(vals, qs))
    return {f"p{q:g}": float(v) for q, v in zip(qs, pct)}


def code_counts(code: np.ndarray) -> dict[str, int]:
    """``{category_name: count}`` of a ``category_codes`` array in canonical order, omitting
    empty categories."""
    counts = np.bincount(code, minlength=len(CATEGORIES))
    return {name: int(n) for name, n in zip(CATEGORIES, counts) if n}


@dataclass(repr=False)
class ErrorSpectrum:
    """Multi-axis error result for one comparison; keeps per-element arrays so any
    aggregate can be derived. Build with compare_arrays.
    """

    candidate: np.ndarray            # float64, flat
    truth: np.ndarray                # float64, flat
    dtype: str                       # candidate dtype name (the ULP grid)
    code: np.ndarray                 # uint8 index into CATEGORIES per element
    ulp: np.ndarray                  # |error| in ULPs; NaN for non-finite pairs
    signed_ulp: np.ndarray           # signed ULP error (+ = candidate high)
    rel: np.ndarray                  # |c-t|/|t|; NaN where t==0 or non-finite
    abs: np.ndarray                  # |c-t|; NaN for non-finite pairs
    truth_label: str = "golden"      # what the truth came from
    shape: tuple[int, ...] = ()      # original (pre-flatten) output shape, for multi-index positions
    meta: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"ErrorSpectrum(dtype={self.dtype!r}, n={self.n}, {self.headline()})"

    @property
    def n(self) -> int:
        return int(self.candidate.size)

    @cached_property
    def finite_mask(self) -> np.ndarray:
        """Elements where both operands are finite (ULP error is meaningful)."""
        return np.isfinite(self.ulp)

    @cached_property
    def _has_multi_index(self) -> bool:
        return len(self.shape) > 1 and int(np.prod(self.shape)) == self.n

    @cached_property
    def magnitude_mask(self) -> np.ndarray:
        """Ordinary finite elements for magnitude summaries; special finite categories
        (sign errors, flushes) do not set the ULP scale.
        """
        return self.finite_mask & (self.code == _CATEGORY_CODE[FINITE])

    def in_categories(self, names) -> np.ndarray:
        """Boolean mask of the elements whose category is one of ``names``."""
        want = np.zeros(len(CATEGORIES), dtype=bool)
        want[[_CATEGORY_CODE[n] for n in names]] = True
        return want[self.code]

    @cached_property
    def _bits_correct_values(self) -> np.ndarray:
        p = dtype_params(self.dtype).mantissa_bits + 1
        u = self.ulp
        bits = np.full(u.shape, np.nan, dtype=np.float64)
        finite = np.isfinite(u)
        bits[finite & (u <= 0.5)] = float(p)
        needs_loss = finite & (u > 0.5)
        with np.errstate(divide="ignore", invalid="ignore"):
            loss = np.floor(np.log2(np.maximum(u[needs_loss], 1.0))) + 1.0
        bits[needs_loss] = float(p) - loss
        bits = np.clip(bits, 0.0, float(p))
        return bits

    def bits_correct(self) -> np.ndarray:
        """Correct significand bits per element from the ULP error, clamped to [0, p]: <=
        0.5 ULP counts as full precision, then each power-of-two ULP bucket costs a bit
        (fp32: 1 ULP -> 23, 2-3 -> 22). Uses ULP distance, not mantissa XOR, so a 1-ULP
        carry costs one bit. NaN for non-finite pairs.
        """
        return self._bits_correct_values

    def category_counts(self) -> dict[str, int]:
        """``{category_name: count}`` in canonical order, omitting empty categories."""
        return code_counts(self.code)

    def pathology_count(self) -> int:
        """Number of elements in a pathology category (spurious/missing inf/NaN,
        sign error, flush-to-zero, spurious-nonzero) — i.e. not ordinary rounding."""
        counts = self.category_counts()
        return sum(v for k, v in counts.items() if k in PATHOLOGY_CATEGORIES)

    def ulp_percentiles(self, qs: Sequence[float] = (50, 90, 99, 100)) -> dict[str, float]:
        """Percentiles of ULP error over finite pairs, as ``{"p<q>": value}``."""
        return _pctl_dict(self.ulp[self.magnitude_mask], qs)

    def bits_percentiles(self, qs: Sequence[float] = (1, 50, 99)) -> dict[str, float]:
        """Percentiles of bits-correct over finite pairs."""
        vals = self.bits_correct()
        return _pctl_dict(vals[self.magnitude_mask & np.isfinite(vals)], qs)

    def ulp_stats(self) -> dict[str, float]:
        """``{"mean", "rms", "max"}`` of ULP error over finite pairs."""
        vals = self.ulp[self.magnitude_mask]
        if vals.size == 0:
            return {"mean": float("nan"), "rms": float("nan"), "max": float("nan")}
        return {
            "mean": float(vals.mean()),
            "rms": float(np.sqrt(np.mean(vals**2))),
            "max": float(vals.max()),
        }

    def fraction_within(self, thresholds: Sequence[float] = ULP_THRESHOLDS) -> dict[str, float]:
        """Fraction of finite pairs within each ULP threshold, ``{"<t>": frac}``."""
        vals = self.ulp[self.magnitude_mask]
        if vals.size == 0:
            return {f"{t:g}": float("nan") for t in thresholds}
        return {f"{t:g}": float(np.mean(vals <= t)) for t in thresholds}

    def bias_ulp(self) -> float:
        """Mean signed ULP error over finite pairs (+ = candidate reads high)."""
        vals = self.signed_ulp[self.magnitude_mask]
        return float(vals.mean()) if vals.size else float("nan")

    def abs_stats(self) -> dict[str, Any]:
        """Absolute error ``|c-t|`` over every finite pair (special finite
        categories included: a sign error or a flush is an absolute error
        too): ``{"max", "mean", "p99", "at"}``, ``at`` the element of the max
        (index, pos, candidate, truth) or None without a finite pair."""
        idx = np.flatnonzero(self.finite_mask)
        if idx.size == 0:
            nan = float("nan")
            return {"max": nan, "mean": nan, "p99": nan, "at": None}
        vals = self.abs[idx]
        i = int(idx[int(np.argmax(vals))])
        at = self._point_record(i)
        top = float(vals.max())
        # Scale by the max: a plain sum near the float64 ceiling overflows to inf.
        mean = top * float(np.mean(vals / top)) if 0.0 < top < np.inf else top
        return {"max": top, "mean": mean,
                "p99": float(np.percentile(vals, 99)),
                "at": {k: at[k] for k in ("index", "pos", "candidate", "truth")}}

    def rel_percentiles(self, qs: Sequence[float] = (50, 99, 100)) -> dict[str, float]:
        """Percentiles of relative error ``|c-t|/|t|`` (t≠0), as ``{"p<q>": value}``."""
        return _pctl_dict(self.rel[self.magnitude_mask & np.isfinite(self.rel)], qs)

    def ulp_histogram(self, n_bins: int = 24) -> dict[str, Any]:
        """Log-spaced histogram of finite ULP error; bin 0 holds exact matches."""
        vals = self.ulp[self.magnitude_mask]
        if vals.size == 0:
            return {"edges": [], "counts": [], "exact": 0}
        exact = int(np.sum(vals == 0))
        pos = vals[vals > 0]
        if pos.size == 0:
            return {"edges": [0.0], "counts": [], "exact": exact}
        lo = float(pos.min())
        hi = max(pos.max(), lo * 10)
        edges = np.logspace(np.log10(lo), np.log10(hi), n_bins + 1)
        # Guard against logspace endpoint rounding: every
        # positive error must land in exactly one bin.
        edges[0] = lo
        edges[-1] = hi
        counts, _ = np.histogram(pos, bins=edges)
        return {"edges": edges.tolist(), "counts": counts.tolist(), "exact": exact}

    def worst(self, k: int = 16) -> list[dict[str, Any]]:
        """Top-k elements by ULP error, then any pathology elements not already included."""
        order: list[int] = []
        # Exact matches are not offenders; padding with
        # them makes an exact report look like it has work.
        fin = self.magnitude_mask & (self.ulp > 0)
        if fin.any():
            fin_idx = np.flatnonzero(fin)
            top = fin_idx[np.argsort(self.ulp[fin_idx])[::-1][:k]]
            order.extend(int(i) for i in top)
        path_mask = self.in_categories(PATHOLOGY_CATEGORIES)
        for i in np.flatnonzero(path_mask):
            if int(i) not in order:
                order.append(int(i))
            if len(order) >= 2 * k:
                break
        out = []
        for i in order[: 2 * k]:
            out.append(self._point_record(int(i)))
        return out

    def worst_by_relative_error(
        self, k: int = 16, *, min_ulp_percentile: float = 50
    ) -> list[dict[str, Any]]:
        """Top-k finite relative-error offenders after excluding low-ULP noise."""
        vals = self.ulp[self.magnitude_mask]
        if vals.size == 0:
            return []
        min_ulp = float(np.percentile(vals, min_ulp_percentile))
        mask = self.magnitude_mask & np.isfinite(self.rel) & (self.ulp > min_ulp)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return []
        order = idx[np.argsort(self.rel[idx])[::-1][:k]]
        return [self._point_record(int(i)) for i in order]

    def _point_record(self, i: int) -> dict[str, Any]:
        multi = self._has_multi_index
        return {
            "index": int(i),
            "pos": [int(x) for x in np.unravel_index(i, self.shape)] if multi else [int(i)],
            "category": CATEGORIES[int(self.code[i])],
            "candidate": _jsonable(self.candidate[i]),
            "truth": _jsonable(self.truth[i]),
            "candidate_hex": float_hex(self.candidate[i], self.dtype),
            "truth_hex": float_hex(self.truth[i], self.dtype),
            "ulp": _jsonable(self.ulp[i]),
            "rel": _jsonable(self.rel[i]),
            "abs": _jsonable(self.abs[i]),
            "bits": _jsonable(self.bits_correct()[i]),
        }

    def regime_by_truth_magnitude(self, n_bins: int = 40) -> dict[str, Any]:
        """ULP percentiles bucketed by log10(|truth|): a Herbie-style accuracy-vs-value
        plot carrying the distribution per bucket.
        """
        fin = self.magnitude_mask
        t = np.abs(self.truth[fin])
        u = self.ulp[fin]
        nz = t > 0
        if not nz.any():
            return {"bins": []}
        logt = np.log10(t[nz])
        u = u[nz]
        lo, hi = float(logt.min()), float(logt.max())
        if hi <= lo:
            hi = lo + 1.0
        edges = np.linspace(lo, hi, n_bins + 1)
        idx = np.clip(np.digitize(logt, edges) - 1, 0, n_bins - 1)
        bins = []
        for b in range(n_bins):
            sel = idx == b
            if not sel.any():
                continue
            ub = u[sel]
            bins.append(
                {
                    "log10_truth_lo": float(edges[b]),
                    "log10_truth_hi": float(edges[b + 1]),
                    "count": int(sel.sum()),
                    "p50": float(np.percentile(ub, 50)),
                    "p90": float(np.percentile(ub, 90)),
                    "max": float(ub.max()),
                }
            )
        return {"bins": bins}

    def summary(self) -> dict[str, Any]:
        """Compact JSON-safe summary of counts, ULP stats,
        bias, relative and absolute error, plus a headline. Computed once, like the masks: a
        compare and its HTML report both ask, and 4M elements took 1.6 s each time.
        """
        return copy.deepcopy(self._summary)

    @cached_property
    def _summary(self) -> dict[str, Any]:
        counts = self.category_counts()
        n = self.n
        return {
            "n": n,
            "dtype": self.dtype,
            "truth": self.truth_label,
            "categories": {k: {"count": v, "frac": v / n} for k, v in counts.items()},
            "pathologies": self.pathology_count(),
            "finite_compared": int(self.magnitude_mask.sum()),
            "finite_pairs": int(self.finite_mask.sum()),
            "ulp": {**self.ulp_stats(), **self.ulp_percentiles()},
            "bits_correct": self.bits_percentiles(),
            "bf16_rne": self.bf16_rne_summary(),
            "within_ulp": self.fraction_within(),
            "bias_ulp": self.bias_ulp(),
            "rel": self.rel_percentiles(),
            "abs": self.abs_stats(),
            "headline": self.headline(),
        }

    def bf16_rne_summary(self) -> dict[str, Any]:
        """Whether candidate and truth round to the same BF16
        value: would BF16 consumers see a difference?
        """
        mism = bf16_rne_mismatch(self.candidate, self.truth)
        n = int(mism.size)
        count = int(np.sum(mism > 0.5))
        return {
            "mismatch_count": count,
            "mismatch_frac": float(count / n) if n else float("nan"),
            "match_frac": float(1.0 - count / n) if n else float("nan"),
            "zero_subnormal_equal": True,
        }

    def headline(self) -> str:
        """One-line verdict for terminals / LLM glance."""
        np_ = self.pathology_count()
        fin = self.finite_mask
        if not fin.any() and np_ == 0:
            return "no comparable elements"
        if np_:
            counts = self.category_counts()
            worst = max(
                (k for k in counts if k in PATHOLOGY_CATEGORIES),
                key=lambda k: counts[k],
            )
            return f"{np_}/{self.n} pathological ({worst}); see categories"
        p99 = self.ulp_percentiles((99,))["p99"]
        mx = self.ulp_stats()["max"]
        return (f"p99={p99:.3g} ULP, max={mx:.3g} ULP, "
                f"max abs={self.abs_stats()['max']:.3g}")


def compare_arrays(
    candidate: Any,
    truth: Any,
    dtype: Any | None = None,
    *,
    truth_label: str = "golden",
    shape: tuple[int, ...] | None = None,
    meta: Mapping[str, Any] | None = None,
) -> ErrorSpectrum:
    """Compare a candidate against a higher-precision truth. dtype
    selects the ULP grid (inferred from the candidate, default
    float32); shape gives worst offenders multi-index positions.
    """
    candidate_shape = _array_shape(candidate)
    truth_shape = _array_shape(truth)
    if candidate_shape != truth_shape:
        raise ValueError(
            f"candidate and truth shape differs: {candidate_shape} vs {truth_shape}"
        )
    if dtype is None:
        dtype = infer_dtype(candidate, fallback="float32")
    dt = dtype_params(dtype)

    if shape is None:
        shape = tuple(getattr(candidate, "shape", ()) or ())
    c = to_float64(candidate, exact=True)
    t = to_float64(truth, exact=True)
    if c.size != t.size:
        raise ValueError(
            f"candidate and truth differ in size: {c.size} vs {t.size}"
        )

    code = category_codes(c, t, dt)
    signed = signed_ulp_error(c, t, dt)
    ulp = np.abs(signed)
    # A difference beyond float64's range reads as inf, never as agreement.
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        rel = np.where(
            np.isfinite(c) & np.isfinite(t) & (t != 0),
            np.abs(c - t) / np.abs(t),
            np.nan,
        )
        absv = np.where(np.isfinite(c) & np.isfinite(t), np.abs(c - t), np.nan)

    return ErrorSpectrum(
        candidate=c,
        truth=t,
        dtype=dt.name,
        code=code,
        ulp=ulp,
        signed_ulp=signed,
        rel=rel,
        abs=absv,
        truth_label=truth_label,
        shape=tuple(int(s) for s in (shape or ())),
        meta=dict(meta or {}),
    )


# ULP is meaningless for integer and boolean outputs, so they get a plain exact-match path.

EXACT = "exact"
MISMATCH = "mismatch"


def to_int64(x: Any) -> np.ndarray:
    """Flat int64 array (bool -> 0/1) for exact comparison."""
    if _is_torch_tensor(x):
        t = x.detach().cpu()
        if str(t.dtype) == "torch.bool":
            t = t.to(__import__("torch").int64)
        arr = t.numpy()
    else:
        arr = np.asarray(x)
    return np.asarray(arr).astype(np.int64).reshape(-1)


def _to_exact_array(x: Any) -> np.ndarray:
    """Flatten an integer/bool array without narrowing its native values."""
    if _is_torch_tensor(x):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    if arr.dtype.kind not in "biu":
        raise ValueError(f"exact comparison requires integer/bool arrays, got {arr.dtype}")
    return arr.reshape(-1)


def _exact_equal(candidate: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Value-correct equality across signed/unsigned integer widths."""
    if candidate.dtype.kind == "u" and truth.dtype.kind == "i":
        return (truth >= 0) & (candidate.astype(np.uint64) == truth.astype(np.uint64))
    if candidate.dtype.kind == "i" and truth.dtype.kind == "u":
        return (candidate >= 0) & (candidate.astype(np.uint64) == truth.astype(np.uint64))
    return candidate == truth


@dataclass(repr=False)
class ExactComparison:
    """Result of an exact (integer/boolean) candidate-vs-truth comparison."""

    candidate: np.ndarray
    truth: np.ndarray
    equal: np.ndarray
    dtype: str = "int64"

    def __repr__(self) -> str:
        return f"ExactComparison(dtype={self.dtype!r}, n={self.n}, {self.headline()})"

    @property
    def n(self) -> int:
        return int(self.candidate.size)

    @property
    def n_exact(self) -> int:
        return int(self.equal.sum())

    @property
    def n_mismatch(self) -> int:
        return int((~self.equal).sum())

    def mismatch_fraction(self) -> float:
        """Fraction of elements that differ (0.0 when all match)."""
        return self.n_mismatch / self.n if self.n else 0.0

    def worst(self, k: int = 16) -> list[dict[str, Any]]:
        """Up to ``k`` mismatching elements as ``{index, candidate, truth}``."""
        idx = np.flatnonzero(~self.equal)[:k]
        return [
            {"index": int(i), "candidate": int(self.candidate[i]), "truth": int(self.truth[i])}
            for i in idx
        ]

    def headline(self) -> str:
        """One-line verdict, e.g. 'exact match on all N' or 'M/N mismatches (x%)'."""
        if self.n == 0:
            return "no comparable elements"
        if self.n_mismatch == 0:
            return f"exact match on all {self.n}"
        return f"{self.n_mismatch}/{self.n} mismatches ({self.mismatch_fraction()*100:.3g}%)"

    def summary(self) -> dict[str, Any]:
        """Compact JSON-safe dict: n, dtype, exact/mismatch counts, fraction, headline."""
        return {
            "n": self.n,
            "dtype": self.dtype,
            "kind": "exact",
            "exact": self.n_exact,
            "mismatch": self.n_mismatch,
            "mismatch_frac": self.mismatch_fraction(),
            "headline": self.headline(),
        }


def compare_exact(candidate: Any, truth: Any, dtype: Any | None = None) -> ExactComparison:
    """Exact element-wise comparison for integer/boolean outputs."""
    candidate_shape = _array_shape(candidate)
    truth_shape = _array_shape(truth)
    if candidate_shape != truth_shape:
        raise ValueError(
            f"candidate and truth shape differs: {candidate_shape} vs {truth_shape}"
        )
    c = _to_exact_array(candidate)
    t = _to_exact_array(truth)
    if c.size != t.size:
        raise ValueError(f"candidate and truth differ in size: {c.size} vs {t.size}")
    name = _dtype_name(dtype) if dtype is not None else _dtype_name(c.dtype)
    return ExactComparison(candidate=c, truth=t, equal=_exact_equal(c, t), dtype=name)
