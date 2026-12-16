"""Deterministic fake-quantization (quantize, then dequantize) of input values.

Input bytes come from two places: KernelBox's worker (torch, ``one_off_eval._generate_input``) and
KernelScope's host (numpy, ``mcp_exec._seed_bytes*``). Two implementations would drift, and both
sides of a compare would say "nvfp4" while holding different bytes. So the transform is defined
once, here, and ``test_quantize.py`` pins numpy == torch bit for bit. Neither is imported at module
load (the MCP container has no torch); the backend follows the value passed.

Every rounding decision is an integer one. A minifloat is a sorted list of magnitudes: quantizing
is a searchsorted over midpoints and a table lookup. Ties-to-even is folded into the table (odd
midpoints nudged down one f32 ULP), so one ``side='left'`` search needs no extra passes. Block
scales are exponent arithmetic on f32 bits, never ``log2()``, whose last ulp differs between
numpy's libm and CUDA's. The rest (f32 divide and multiply, max, copysign) is IEEE-exact on both.

NaN passes through and +/-Inf saturates (``cvt.rn.satfinite``): rejecting would cost a device sync
per input, and searchsorted on NaN is unspecified in both libraries. The generator is on every
eval's critical path: O(n) with no temporary larger than the input.

Spec ``{"kind": "fake_quant", "format": "nvfp4", "block": 16, "axis": -1}``; the canonical echo
adds ``"schema": "kernelbox/input-transform@1"``."""
from __future__ import annotations

import contextlib
import hashlib
import json
import struct
from typing import Any

TRANSFORM_SCHEMA = "kernelbox/input-transform@1"

# (exp_bits, mantissa_bits, ieee_specials, drop_top_codes): ieee_specials reserves the top exponent
# for inf/NaN; drop_top_codes counts top magnitudes that are not finite (e4m3fn spends its all-ones
# code on NaN, so its max is 448).
_MINIFLOAT_PARAMS = {
    "e2m1": (2, 1, False, 0),   # 8 codes, all finite, max 6.0
    "e4m3": (4, 3, False, 1),   # OCP e4m3fn: no inf, one NaN code, max 448
    "e5m2": (5, 2, True, 0),    # IEEE-style: inf/NaN at the top exponent
}

# elem: the per-element round trip; scale: the block scale encoding (None: unblocked);
# block: the default block length.
_FORMATS: dict[str, dict[str, Any]] = {
    # NVFP4: E2M1 data with a UE4M3 scale per 16.
    "nvfp4":    {"elem": "e2m1", "scale": "ue4m3", "block": 16},
    # OCP Microscaling: a shared UE8M0 exponent per 32.
    "mxfp4":    {"elem": "e2m1", "scale": "ue8m0", "block": 32},
    "mxfp8":    {"elem": "e4m3", "scale": "ue8m0", "block": 32},
    "fp8_e4m3": {"elem": "e4m3", "scale": None, "block": None},
    "fp8_e5m2": {"elem": "e5m2", "scale": None, "block": None},
    "bf16":     {"elem": "bf16", "scale": None, "block": None},
    "f16":      {"elem": "f16", "scale": None, "block": None},
}

SUPPORTED_FORMATS = tuple(sorted(_FORMATS))
SUPPORTED_KINDS = ("fake_quant",)

_MIN_BLOCK = 2
_MAX_BLOCK = 1024

# Values that are exact caller bytes or deliberately pathological: a transform refuses them
# (one_off_eval._generate_input re-checks after the merge).
FORBIDDEN_DISTRIBUTIONS = frozenset({"raw", "file", "special"})


def _f32(value: float) -> float:
    """Round to the nearest f32: every table entry must be exact, or the backends would
    round the constant differently."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _f32_prev(value: float) -> float:
    """The largest f32 strictly below ``value`` (> 0), by bit arithmetic."""
    bits = struct.unpack("<I", struct.pack("<f", _f32(value)))[0]
    return struct.unpack("<f", struct.pack("<I", bits - 1))[0]


def _minifloat_magnitudes(name: str) -> list[float]:
    """Every finite non-negative magnitude, sorted: subnormals, then normals per exponent."""
    ebits, mbits, ieee_specials, drop_top = _MINIFLOAT_PARAMS[name]
    bias = (1 << (ebits - 1)) - 1
    step = 1.0 / (1 << mbits)
    mags = [_f32(m * step * 2.0 ** (1 - bias)) for m in range(1 << mbits)]
    top_e = (1 << ebits) - 1
    for e in range(1, top_e + 1):
        if ieee_specials and e == top_e:
            break
        for m in range(1 << mbits):
            mags.append(_f32((1.0 + m * step) * 2.0 ** (e - bias)))
    for _ in range(drop_top):
        mags.pop()
    return mags


def _rne_boundaries(mags: list[float]) -> list[float]:
    """Boundaries for which one ``side='left'`` search rounds to nearest, ties to even. A value
    on boundary[i] lands on code i (rounds down), right for even i; odd boundaries are nudged
    one f32 ULP down so ties go up to the even code. No f32 lies between ``prev(mid)`` and
    ``mid``, so non-ties are unaffected."""
    bounds = []
    for i in range(len(mags) - 1):
        mid = _f32((mags[i] + mags[i + 1]) * 0.5)
        bounds.append(mid if i % 2 == 0 else _f32_prev(mid))
    return bounds


_TABLE_CACHE: dict[str, tuple[list[float], list[float], int, float]] = {}


def _minifloat_table(name: str):
    """(magnitudes, rne_boundaries, emax, max_magnitude); ``emax`` is the OCP MX element max
    exponent that places the UE8M0 block scale."""
    cached = _TABLE_CACHE.get(name)
    if cached is not None:
        return cached
    mags = _minifloat_magnitudes(name)
    bounds = _rne_boundaries(mags)
    max_mag = mags[-1]
    emax = struct.unpack("<I", struct.pack("<f", max_mag))[0]
    emax = ((emax >> 23) & 0xFF) - 127
    entry = (mags, bounds, emax, max_mag)
    _TABLE_CACHE[name] = entry
    return entry


# 2**-9, the smallest positive e4m3fn: a zero NVFP4 block scale would make 0/0, so it is clamped
# here, as hardware does, and an all-zero block dequantizes to exactly zero.
_UE4M3_MIN_POS = _f32(2.0 ** -9)


_NULL_CTX = contextlib.nullcontext()

# Past this many boundaries numpy binary-searches; small enough that the int8 sum cannot overflow.
_CMPSUM_MAX_BOUNDARIES = 16


class _NumpyBackend:
    kind = "numpy"

    def __init__(self, np):
        self.np = np
        self._const: dict[tuple, Any] = {}

    def to_f32(self, x):
        return x.astype(self.np.float32, copy=False)

    def to_dtype(self, x, dtype):
        return x.astype(dtype, copy=False)

    def dtype_of(self, x):
        return x.dtype

    def is_float(self, x):
        return x.dtype.kind == "f"

    def const(self, key, values):
        got = self._const.get(key)
        if got is None:
            got = self.np.asarray(values, dtype=self.np.float32)
            self._const[key] = got
        return got

    def abs(self, x):
        return self.np.abs(x)

    def amax_last(self, x):
        return x.max(axis=-1, keepdims=True)

    def searchsorted(self, boundaries, values):
        # Measured on 16.7M f32: searchsorted 152 ms, this comparison sum 16 ms.
        # ``count(v > b[j])`` is side='left' by definition; e4m3/e5m2's ~126
        # boundaries stay on the binary search.
        if len(boundaries) <= _CMPSUM_MAX_BOUNDARIES:
            code = (values > boundaries[0]).astype(self.np.int8)
            for i in range(1, len(boundaries)):
                code += values > boundaries[i]
            return code
        return self.np.searchsorted(boundaries, values, side="left")

    def take(self, table, idx):
        return table[idx]

    def copysign(self, mag, ref):
        return self.np.copysign(mag, ref)

    def reshape(self, x, shape):
        return x.reshape(shape)

    def shape_of(self, x):
        return tuple(x.shape)

    def bits_i32(self, x):
        return self.np.ascontiguousarray(x, dtype=self.np.float32).view(
            self.np.int32)

    def from_bits_i32(self, b):
        return self.np.ascontiguousarray(b, dtype=self.np.int32).view(
            self.np.float32)

    def clip_i32(self, x, lo, hi):
        return self.np.clip(x, lo, hi)

    def where(self, cond, a, b):
        return self.np.where(cond, a, b)

    def maximum_scalar(self, x, value):
        return self.np.maximum(x, self.np.float32(value))

    def where_zero(self, cond, x):
        return self.np.where(cond, self.np.float32(0.0), x)

    def f16_roundtrip(self, x):
        return x.astype(self.np.float16).astype(self.np.float32)

    def numeric_ctx(self):
        # Saturating to +/-inf is the correct IEEE result (torch does it silently); without this
        # input generation sprays RuntimeWarnings.
        return self.np.errstate(over="ignore", invalid="ignore")


class _TorchBackend:
    kind = "torch"

    def __init__(self, torch):
        self.torch = torch
        self._const: dict[tuple, Any] = {}

    def to_f32(self, x):
        return x.to(self.torch.float32)

    def to_dtype(self, x, dtype):
        return x.to(dtype)

    def dtype_of(self, x):
        return x.dtype

    def is_float(self, x):
        return x.is_floating_point()

    def const(self, key, values):
        # Per (table, device): re-copying the table per input costs a launch and a PCIe round trip.
        got = self._const.get(key)
        if got is None:
            got = self.torch.tensor(values, dtype=self.torch.float32,
                                    device=key[-1])
            self._const[key] = got
        return got

    def abs(self, x):
        return x.abs()

    def amax_last(self, x):
        return x.amax(dim=-1, keepdim=True)

    def searchsorted(self, boundaries, values):
        # int32 indices: the index tensor is input-sized and the tables hold <= 128 entries.
        return self.torch.bucketize(values, boundaries, right=False,
                                    out_int32=True)

    def take(self, table, idx):
        return table[idx]

    def copysign(self, mag, ref):
        return self.torch.copysign(mag, ref)

    def reshape(self, x, shape):
        return x.reshape(shape)

    def shape_of(self, x):
        return tuple(x.shape)

    def bits_i32(self, x):
        return x.contiguous().view(self.torch.int32)

    def from_bits_i32(self, b):
        return b.contiguous().view(self.torch.float32)

    def clip_i32(self, x, lo, hi):
        return self.torch.clamp(x, lo, hi)

    def where(self, cond, a, b):
        return self.torch.where(cond, a, b)

    def maximum_scalar(self, x, value):
        return x.clamp_min(value)

    def where_zero(self, cond, x):
        return self.torch.where(cond, 0.0, x)

    def f16_roundtrip(self, x):
        return x.to(self.torch.float16).to(self.torch.float32)

    def numeric_ctx(self):
        return _NULL_CTX


_BACKENDS: dict[str, Any] = {}


def _backend_for(x):
    root = type(x).__module__.split(".")[0]
    if root == "torch":
        got = _BACKENDS.get("torch")
        if got is None:
            import torch
            got = _BACKENDS["torch"] = _TorchBackend(torch)
        return got
    if root == "numpy":
        got = _BACKENDS.get("numpy")
        if got is None:
            import numpy
            got = _BACKENDS["numpy"] = _NumpyBackend(numpy)
        return got
    raise TypeError(
        "input transform needs a numpy ndarray or a torch Tensor, got "
        f"{type(x).__module__}.{type(x).__name__}")


def _device_key(be, x):
    if be.kind == "torch":
        return x.device
    return "cpu"


_SPEC_KEYS = frozenset({"kind", "format", "block", "axis", "schema"})


def normalize_transform(raw: Any, *, label: str = "transform") -> dict | None:
    """Validate a transform spec -> its canonical form, or None. Fail-closed on every unknown
    key and value: the echo lets a client compare what it asked for with what ran."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{label} must be a dict when provided")
    unknown = sorted(set(raw) - _SPEC_KEYS)
    if unknown:
        raise ValueError(
            f"{label}: unknown key(s) {unknown}; allowed keys are "
            f"{sorted(_SPEC_KEYS - {'schema'})}")
    schema = raw.get("schema")
    if schema is not None and schema != TRANSFORM_SCHEMA:
        raise ValueError(
            f"{label}.schema must be {TRANSFORM_SCHEMA!r} when given, got "
            f"{schema!r}")
    kind = raw.get("kind", "fake_quant")
    if kind not in SUPPORTED_KINDS:
        raise ValueError(
            f"{label}.kind {kind!r} unsupported; allowed: "
            f"{list(SUPPORTED_KINDS)}")
    fmt = raw.get("format")
    if not isinstance(fmt, str) or fmt.lower() not in _FORMATS:
        raise ValueError(
            f"{label}.format must be one of {list(SUPPORTED_FORMATS)}, got "
            f"{fmt!r}")
    fmt = fmt.lower()
    info = _FORMATS[fmt]
    canon: dict[str, Any] = {
        "schema": TRANSFORM_SCHEMA,
        "kind": kind,
        "format": fmt,
    }
    if info["block"] is None:
        for key in ("block", "axis"):
            if key in raw:
                raise ValueError(
                    f"{label}.{key} is not valid for format {fmt!r} (it has "
                    "no block scale; the quantization is per-element)")
        return canon
    block = raw.get("block", info["block"])
    if isinstance(block, bool) or not isinstance(block, int):
        raise ValueError(f"{label}.block must be an int")
    if not _MIN_BLOCK <= block <= _MAX_BLOCK or (block & (block - 1)):
        raise ValueError(
            f"{label}.block must be a power of two in "
            f"[{_MIN_BLOCK}, {_MAX_BLOCK}], got {block}")
    axis = raw.get("axis", -1)
    if isinstance(axis, bool) or not isinstance(axis, int) or axis != -1:
        raise ValueError(
            f"{label}.axis must be -1 (block scales run along the LAST axis, "
            f"matching the hardware layout); got {axis!r}")
    canon["block"] = block
    canon["axis"] = -1
    return canon


def canonical_json(canon: dict | None) -> str:
    return json.dumps(canon, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def transform_fingerprint(canon: dict | None) -> str:
    """Stable hex digest of a canonical transform, folded into a compare fingerprint so
    different transforms refuse to compare."""
    return hashlib.sha256(canonical_json(canon).encode("utf-8")).hexdigest()


def describe_transform(canon: dict | None) -> str:
    """Short human/display string, e.g. ``fake_quant:nvfp4/block16``."""
    if not canon:
        return "none"
    text = f"{canon['kind']}:{canon['format']}"
    if canon.get("block"):
        text += f"/block{canon['block']}"
    return text


def transforms_equal(a: dict | None, b: dict | None) -> bool:
    """Echo comparison of two canonical transforms."""
    return canonical_json(a) == canonical_json(b)


def _quant_magnitude(be, ax, fmt_name: str, device_key):
    """Quantize non-negative magnitudes: one searchsorted and one gather. +inf saturates to the
    max; the caller masks NaN first."""
    mags, bounds, _, _ = _minifloat_table(fmt_name)
    bnd = be.const(("bnd", fmt_name, device_key), bounds)
    lut = be.const(("lut", fmt_name, device_key), mags)
    return be.take(lut, be.searchsorted(bnd, ax))


def _ue8m0_scale(be, amax, elem_emax: int, device_key):
    """OCP MX shared scale 2 ** (floor(log2(amax)) - elem_emax), from the f32 exponent field."""
    bits = be.bits_i32(amax)
    exp = (bits >> 23) & 0xFF          # biased exponent; 0 for zero/subnormal
    exp = exp - (127 + elem_emax)
    # Clamp so the scale stays a normal f32: a subnormal one makes the divide
    # lossy, differently per backend.
    exp = be.clip_i32(exp, -126, 127)
    return be.from_bits_i32((exp + 127) << 23)


def _bf16_roundtrip(be, x32):
    """f32 -> bf16 -> f32 round-to-nearest-even on bits: numpy has no bfloat16. Rounds to
    nearest even as ``seed_patterns.bf16_bits_from_f32`` does, but passes inf and NaN bits through."""
    bits = be.bits_i32(x32)
    mag = bits & 0x7FFFFFFF
    special = mag >= 0x7F800000          # inf / NaN: pass the bits through
    # Zeroing special lanes first keeps ``mag + 0x8000`` inside int32.
    safe = be.where(special, mag * 0, mag)
    rounded = (safe + 0x7FFF + ((safe >> 16) & 1)) & -0x10000
    out = be.where(special, bits, (bits & -0x80000000) | rounded)
    return be.from_bits_i32(out)


def apply_transform(x, canon: dict | None):
    """A new array of the same shape and dtype with a canonical transform
    applied; ``x`` is never mutated."""
    if not canon:
        return x
    be = _backend_for(x)
    if not be.is_float(x):
        raise ValueError(
            f"input transform {describe_transform(canon)} needs a floating "
            "dtype; quantizing an integer/bool buffer is meaningless")
    fmt = canon["format"]
    info = _FORMATS[fmt]
    elem = info["elem"]
    out_dtype = be.dtype_of(x)
    dev = _device_key(be, x)

    with be.numeric_ctx():
        return be.to_dtype(_apply(be, be.to_f32(x), canon, info, elem, dev),
                           out_dtype)


def _apply(be, x32, canon, info, elem, dev):
    if elem == "bf16":
        return _bf16_roundtrip(be, x32)
    if elem == "f16":
        out = be.f16_roundtrip(x32)
        # numpy's f32->f16 NaN is 0x7E00, CUDA's 0x7FFF: equal values, different bytes, and inputs
        # cross as bytes. Restore the original NaN bits.
        return be.where(x32 != x32, x32, out)

    _, _, elem_emax, max_mag = _minifloat_table(elem)

    # NaN lanes get garbage indices and are restored by the final ``where``. NaN must still stay
    # out of the block amax: one NaN would set its block's scale and corrupt the other 15.
    ax = be.abs(x32)
    isnan = ax != ax

    if info["scale"] is None:
        deq = _quant_magnitude(be, ax, elem, dev)
    else:
        shape = be.shape_of(x32)
        block = canon["block"]
        if not shape:
            raise ValueError(
                f"input transform {describe_transform(canon)} needs at least "
                "a 1-D buffer (block scales run along the last axis)")
        last = shape[-1]
        if last % block:
            raise ValueError(
                f"input transform {describe_transform(canon)}: last dimension "
                f"{last} is not a multiple of block {block} -- block scales "
                "must tile the last axis exactly (reshape the input or pick a "
                "block that divides it)")
        blocked = tuple(shape[:-1]) + (last // block, block)
        axb = be.reshape(be.where_zero(isnan, ax), blocked)
        amax = be.amax_last(axb)
        if info["scale"] == "ue4m3":
            # NVFP4: the scale is amax/6 rounded to unsigned e4m3, never zero.
            scale = _quant_magnitude(be, amax / max_mag, "e4m3", dev)
            scale = be.maximum_scalar(scale, _UE4M3_MIN_POS)
        elif info["scale"] == "ue8m0":
            scale = _ue8m0_scale(be, amax, elem_emax, dev)
        else:                                    # pragma: no cover - table bug
            raise AssertionError(f"unknown scale encoding {info['scale']!r}")
        deq = _quant_magnitude(be, axb / scale, elem, dev) * scale
        deq = be.reshape(deq, shape)

    out = be.copysign(deq, x32)
    return be.where(isnan, x32, out)     # NaN keeps its original bit pattern


__all__ = [
    "TRANSFORM_SCHEMA",
    "SUPPORTED_FORMATS",
    "SUPPORTED_KINDS",
    "FORBIDDEN_DISTRIBUTIONS",
    "normalize_transform",
    "canonical_json",
    "transform_fingerprint",
    "describe_transform",
    "transforms_equal",
    "apply_transform",
]
