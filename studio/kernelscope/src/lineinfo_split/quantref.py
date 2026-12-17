"""Numpy-only reference numerics for the low-precision example kernels (examples/deepseek/):
encode, decode and block-quantize the FP8, FP4 and bf16 bytes a plan builds on the host.
These are format definitions, not heuristics.

bf16  : 1 sign, 8 exponent (bias 127), 7 mantissa; the top half of a float32, RNE.
e4m3  : OCP FP8 E4M3FN, 1/4 (bias 7)/3. No infinity; 0x7F is +NaN, 0xFF -NaN; max 448 (0x7E).
e2m1  : FP4, 1/2 (bias 1)/1; magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6; bit 3 is the sign.
ue8m0 : unsigned power-of-two block scale, code s = 2**(s - 127); 0 is 2**-127, 255 is NaN.

Block quantization: one scale per `block` values along the last axis, the smallest power of two
keeping the block inside the element format, ``ceil(log2(amax / fmax))``; codes are
``round(value / scale)``. OCP MX instead uses ``2**(floor(log2(amax)) - emax)``, which can be
one power smaller and then saturates the block maximum. Rounding up clips nothing and gives
every element the same half-step error bound, at about 0.5 bit of mantissa: the kernels are
judged element by element, and a clipped maximum would make the error depend on the value a
reordered sum moves. Matching an MX producer bit for bit needs the MX rule (not implemented).
"""
from __future__ import annotations

import math

import numpy as np

__all__ = [
    "f32_to_bf16_bits", "bf16_bits_to_f32", "round_to_bf16",
    "E4M3_LUT", "E4M3_MAX", "decode_e4m3", "encode_e4m3",
    "E2M1_LUT", "E2M1_MAX", "decode_e2m1_packed", "encode_e2m1_packed",
    "decode_ue8m0", "encode_ue8m0",
    "quantize_e4m3_blocks", "dequant_e4m3_blocks",
    "quantize_e2m1_blocks", "dequant_e2m1_blocks",
    "silu",
]

E4M3_MAX = np.float32(448.0)      # code 0x7E, the largest finite e4m3 value
E2M1_MAX = np.float32(6.0)        # code 0x7, the largest finite e2m1 value

# values per chunk in the block quantizers: ~100 MB peak even for 7168 x 7168
_CHUNK_VALUES = 1 << 22


def f32_to_bf16_bits(a) -> np.ndarray:
    """float32 -> bf16 bits, RNE (add 0x7FFF plus the lowest kept bit, then shift). Every NaN
    becomes 0x7FC0, since the add could turn a NaN into infinity."""
    x = np.ascontiguousarray(a, dtype=np.float32)
    u = x.view(np.uint32)
    lowest_kept = (u >> np.uint32(16)) & np.uint32(1)
    with np.errstate(over="ignore"):
        rounded = (u + np.uint32(0x7FFF) + lowest_kept) >> np.uint32(16)
    bits = rounded.astype(np.uint16)
    return np.where(np.isnan(x), np.uint16(0x7FC0), bits).astype(np.uint16)


def bf16_bits_to_f32(bits) -> np.ndarray:
    """The 16 bits of bf16 -> float32. Every bf16 value is exact in f32."""
    b = np.ascontiguousarray(bits, dtype=np.uint16)
    return (b.astype(np.uint32) << np.uint32(16)).view(np.float32)


def round_to_bf16(a) -> np.ndarray:
    """float32 values exactly representable in bf16: for buffers a kernel reads as
    `__nv_bfloat16`, so host and GPU agree on the value the run path narrows."""
    return bf16_bits_to_f32(f32_to_bf16_bits(a))


def _magnitude_code(x: np.ndarray, mant_bits: int, exp_bias: int,
                    max_code: int) -> np.ndarray:
    """|x| -> a minifloat magnitude code, RNE: the float32 exponent field plus the top
    `mant_bits`, rebiased, so one integer add-and-shift at memory speed. Below
    2**(1 - exp_bias) values sit on a fixed grid (subnormals and the first normal run) and the
    code is a rounded integer. Overflow and infinity saturate to `max_code`; NaN is the caller's."""
    shift = 23 - mant_bits
    half = np.uint32((1 << (shift - 1)) - 1)   # +half+lowest = ties to even
    a = np.abs(np.ascontiguousarray(x, dtype=np.float32))
    mag = a.view(np.uint32)
    lowest = (mag >> np.uint32(shift)) & np.uint32(1)
    with np.errstate(over="ignore"):
        idx = (mag + half + lowest) >> np.uint32(shift)
    big = idx.astype(np.int32) - np.int32((127 - exp_bias) << mant_bits)
    steps_per_one = np.float32(2.0) ** (exp_bias - 1 + mant_bits)
    on_grid = a < np.float32(2.0) ** (1 - exp_bias)      # False for NaN too
    small = np.rint(np.where(on_grid, a, np.float32(0.0)) * steps_per_one)
    code = np.where(on_grid, small.astype(np.int32), big)
    np.clip(code, 0, max_code, out=code)
    return code.astype(np.uint8)


def _build_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        exp = (code >> 3) & 0xF
        mant = code & 7
        if exp == 0:
            value = mant * 2.0 ** -9          # subnormal: mant/8 * 2**-6
        elif exp == 0xF and mant == 7:
            value = float("nan")              # the only NaN codes: 0x7F, 0xFF
        else:
            value = (1.0 + mant / 8.0) * 2.0 ** (exp - 7)
        # copysign, not a multiply: bit 7 is the sign of the NaN codes too
        lut[code] = np.float32(math.copysign(value, sign))
    return lut


#: all 256 e4m3 codes -> float32 (0x7F +NaN, 0xFF -NaN)
E4M3_LUT = _build_e4m3_lut()
E4M3_LUT.flags.writeable = False

def decode_e4m3(codes) -> np.ndarray:
    """e4m3 codes -> float32; every code round-trips through `encode_e4m3`."""
    c = np.ascontiguousarray(codes, dtype=np.uint8)
    return E4M3_LUT[c]


def encode_e4m3(a) -> np.ndarray:
    """float32 -> e4m3 codes, RNE on the code. Overflow saturates to 448 (0x7E) where torch's
    cast gives NaN; a block quantizer wants saturation. Signs survive: -0.0 is 0x80, NaN keeps its."""
    x = np.ascontiguousarray(a, dtype=np.float32)
    neg = np.signbit(x).astype(np.uint8)
    code = _magnitude_code(x, mant_bits=3, exp_bias=7, max_code=0x7E)
    code |= (neg << np.uint8(7))
    nan = np.isnan(x)
    if nan.any():
        nan_code = np.where(neg.astype(bool), np.uint8(0xFF), np.uint8(0x7F))
        code = np.where(nan, nan_code, code).astype(np.uint8)
    return code


def _build_e2m1_lut() -> np.ndarray:
    lut = np.zeros(16, dtype=np.float32)
    for code in range(16):
        sign = -1.0 if code & 0x8 else 1.0
        exp = (code >> 1) & 0x3
        mant = code & 1
        if exp == 0:
            value = mant * 0.5                # subnormal: mant/2 * 2**0
        else:
            value = (1.0 + mant / 2.0) * 2.0 ** (exp - 1)
        lut[code] = np.float32(sign * value)
    return lut


#: all 16 e2m1 codes -> float32; there are no NaN codes
E2M1_LUT = _build_e2m1_lut()
E2M1_LUT.flags.writeable = False

def _encode_e2m1_codes(a) -> np.ndarray:
    """float32 -> 4-bit e2m1 codes, one per byte; NaN and infinity saturate to 6."""
    x = np.ascontiguousarray(a, dtype=np.float32)
    code = _magnitude_code(x, mant_bits=1, exp_bias=1, max_code=0x7)
    code |= (np.signbit(x).astype(np.uint8) << np.uint8(3))
    return code


def encode_e2m1_packed(a) -> np.ndarray:
    """float32 -> packed e2m1, two per byte along a halved even last axis: element 2i in the
    low nibble, 2i+1 in the high. RNE; above 6 saturates."""
    x = np.ascontiguousarray(a, dtype=np.float32)
    if x.shape[-1] % 2:
        raise ValueError("the last axis must have an even length to pack e2m1")
    code = _encode_e2m1_codes(x)
    low = code[..., 0::2]
    high = code[..., 1::2]
    return (low | (high << np.uint8(4))).astype(np.uint8)


def decode_e2m1_packed(packed) -> np.ndarray:
    """Packed e2m1 -> float32 (low nibble first), the inverse of `encode_e2m1_packed`."""
    b = np.ascontiguousarray(packed, dtype=np.uint8)
    out = np.empty(b.shape[:-1] + (b.shape[-1] * 2,), dtype=np.float32)
    out[..., 0::2] = E2M1_LUT[b & np.uint8(0xF)]
    out[..., 1::2] = E2M1_LUT[b >> np.uint8(4)]
    return out


def decode_ue8m0(codes) -> np.ndarray:
    """ue8m0 codes -> 2**(code - 127); code 255 is NaN, not 2**128."""
    c = np.ascontiguousarray(codes, dtype=np.uint8)
    # 2**128 overflows float32: code 255 takes exponent 0, then becomes NaN
    nan = c == 255
    exp = np.where(nan, 0, c.astype(np.int32) - 127)
    out = np.ldexp(np.float64(1.0), exp).astype(np.float32)
    return np.where(nan, np.float32(np.nan), out).astype(np.float32)


def encode_ue8m0(scale) -> np.ndarray:
    """A wanted scale -> ``ceil(log2(scale)) + 127``. Rounding up keeps `value / scale` inside
    the element format. NaN -> 255; +Inf -> 254 (255 is NaN); zero and negatives -> 0; finite
    scales outside 2**-127 .. 2**127 clamp to 0 or 254."""
    s = np.ascontiguousarray(scale, dtype=np.float64)
    ok = np.isfinite(s) & (s > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.ceil(np.log2(np.where(ok, s, 1.0)))
    code = np.clip(e + 127.0, 0.0, 254.0)
    code = np.where(ok, code, np.where(s > 0.0, 254.0, 0.0))
    return np.where(np.isnan(s), 255.0, code).astype(np.uint8)


def _check_2d_blocks(w: np.ndarray, block: int, name: str):
    if w.ndim != 2:
        raise ValueError(f"{name} must be 2-D [N, K], got shape {w.shape}")
    if block < 1 or w.shape[1] % block:
        raise ValueError(f"K={w.shape[1]} must be a multiple of block={block}")


def quantize_e4m3_blocks(w, block: int = 128):
    """float32 [N, K] -> (e4m3 codes [N, K], ue8m0 scales [N, K/block]), scale
    ``ceil(log2(amax/448))``; an all-zero block gets 127 and dequantizes to exact zeros. For
    finite `w` no scale reaches 0 or 255 (unless amax < ~2.6e-36) and no code is NaN; the
    deepseek kernels rely on that."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    _check_2d_blocks(w, block, "w")
    n, k = w.shape
    nb = k // block
    codes = np.empty((n, k), dtype=np.uint8)
    scales = np.empty((n, nb), dtype=np.uint8)
    step = max(1, _CHUNK_VALUES // k)
    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        blk = w[r0:r1].reshape(r1 - r0, nb, block)
        amax = np.abs(blk).max(axis=2)
        sc = encode_ue8m0(amax / E4M3_MAX)
        sc[amax == 0] = 127
        scales[r0:r1] = sc
        value = decode_ue8m0(sc)[:, :, None]
        codes[r0:r1] = encode_e4m3(blk / value).reshape(r1 - r0, k)
    return codes, scales


def dequant_e4m3_blocks(codes, scales, block: int = 128) -> np.ndarray:
    """(e4m3 codes [N, K], ue8m0 scales [N, K/block]) -> float32 [N, K]."""
    c = np.ascontiguousarray(codes, dtype=np.uint8)
    _check_2d_blocks(c, block, "codes")
    n, k = c.shape
    nb = k // block
    s = np.ascontiguousarray(scales, dtype=np.uint8).reshape(n, nb)
    out = E4M3_LUT[c].reshape(n, nb, block) * decode_ue8m0(s)[:, :, None]
    return out.reshape(n, k)


def quantize_e2m1_blocks(w, block: int = 32):
    """float32 [N, K] -> (packed e2m1 [N, K/2], ue8m0 scales [N, K/block]), scale
    ``ceil(log2(amax/6))``; all-zero blocks get 127. For finite `w` no scale reaches 0 or 255
    (unless amax < ~3.5e-38); the deepseek kernels rely on that."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    _check_2d_blocks(w, block, "w")
    n, k = w.shape
    if k % 2:
        raise ValueError(f"K={k} must be even to pack two e2m1 per byte")
    nb = k // block
    packed = np.empty((n, k // 2), dtype=np.uint8)
    scales = np.empty((n, nb), dtype=np.uint8)
    step = max(1, _CHUNK_VALUES // k)
    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        blk = w[r0:r1].reshape(r1 - r0, nb, block)
        amax = np.abs(blk).max(axis=2)
        sc = encode_ue8m0(amax / E2M1_MAX)
        sc[amax == 0] = 127
        scales[r0:r1] = sc
        value = decode_ue8m0(sc)[:, :, None]
        packed[r0:r1] = encode_e2m1_packed((blk / value).reshape(r1 - r0, k))
    return packed, scales


def dequant_e2m1_blocks(packed, scales, block: int = 32) -> np.ndarray:
    """(PACKED e2m1 [N, K/2], ue8m0 scales [N, K/block]) -> float32 [N, K]."""
    p = np.ascontiguousarray(packed, dtype=np.uint8)
    if p.ndim != 2:
        raise ValueError(f"packed must be 2-D [N, K/2], got shape {p.shape}")
    n, k = p.shape[0], p.shape[1] * 2
    if k % block:
        raise ValueError(f"K={k} must be a multiple of block={block}")
    nb = k // block
    s = np.ascontiguousarray(scales, dtype=np.uint8).reshape(n, nb)
    out = decode_e2m1_packed(p).reshape(n, nb, block) * decode_ue8m0(s)[:, :, None]
    return out.reshape(n, k)


def silu(x) -> np.ndarray:
    """SiLU `x / (1 + exp(-x))` in float32; for x < 0 it uses `x*e / (1 + e)`, e = exp(x),
    so exp cannot overflow."""
    a = np.ascontiguousarray(x, dtype=np.float32)
    neg = a < 0
    e = np.exp(np.where(neg, a, -a).astype(np.float32))
    return np.where(neg, a * e / (np.float32(1.0) + e),
                    a / (np.float32(1.0) + e)).astype(np.float32)
