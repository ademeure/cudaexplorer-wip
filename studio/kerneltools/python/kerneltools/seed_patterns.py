"""Deterministic seed patterns for ``run_cubin@1`` seeds: a recipe the worker
expands right before the launch instead of bytes on the wire.

The worker and KernelScope's host reference both import this one module, so
the bytes cannot drift between them. The format (every pattern, the
quantized pairs, fast and mix fills, digests) is
studio/kernelbox/docs/SEED_PATTERNS.md. Pure numpy, CPU only.
"""
from __future__ import annotations

import math
import threading
import types
from typing import Iterator, Optional

import numpy as np

from rsi_core import digest as _digest

from .seed_mix import MIX_SEG_MAX  # noqa: F401  (a mix segment's most bytes, for a GPU route)
# Output-spec spellings, pattern/tuning vocabularies, and check_elem live in run_echoes with no
# NumPy so the KernelBox MCP router can validate pattern seeds and serve status without importing
# NumPy on its event loop.
from .run_echoes import (
    AWQ_PATTERNS, ELEM_BYTES, LEGACY_PATTERNS, LONG_ELEM_SPELLINGS, PATTERNS,
    QUANT_PATTERNS, TUNING_KEYS, TUNING_VALUES, check_elem,
)

# the largest seed a recipe may expand to (the worker's buffer cap)
MAX_EXPAND_BYTES = 8 * 1024 * 1024 * 1024

# The tables below never change at run time, so they are read-only (MappingProxyType, tuples, a
# read-only array): KernelBox's generator token (GeneratorToken, at the end) then compares them as
# objects, and a change in place cannot slip past it.

# u8, except the scale halves that store real numbers
QUANT_ELEM = types.MappingProxyType({**{p: "u8" for p in QUANT_PATTERNS},
                                      "e4m3_f32_randn_scales": "f32",
                                      "u4_awq_scales": "bf16", "u4_awq_zeros": "bf16"})

_INT_ELEMS = ("i32", "u32", "i64", "u64", "i16", "u16", "i8", "u8")
ELEM_ONLY = types.MappingProxyType({"randbytes": ("u8",),
                                     "rand": ("f32", "f64", "f16", "bf16"),
                                     "perm": _INT_ELEMS, "offsets": _INT_ELEMS,
                                     **{p: (e,) for p, e in QUANT_ELEM.items()}})

QUANT_PARAM_KEYS = ("std", "lo", "hi", "cols", "block", "group", "pair",
                    "signed", "frac")
PERM_PARAM_KEYS = ("pool", "group")
RANDINT_PARAM_KEYS = ("lo", "hi")
RANDN_PARAM_KEYS = ("std", "mean")
OFFSETS_PARAM_KEYS = ("total",)
# every integer up to this magnitude is exact in the float elem
FLOAT_EXACT_INT = types.MappingProxyType({"f32": 1 << 24, "f64": 1 << 53, "f16": 1 << 11,
                                          "bf16": 1 << 8})
# Each perm group draws a whole permutation of [0, pool) (8 * pool bytes):
# pool=2**31 allocated 16 GiB. A partial Fisher-Yates would change the bytes
# of every shipped plan, so larger pools are refused instead.
PERM_POOL_MAX = 1 << 24
# pattern -> (format, is the scale half)
PAIRED = types.MappingProxyType({
    "e4m3_randn": ("e4m3", False), "e4m3_randn_scales": ("e4m3", True),
    "e2m1_randn": ("e2m1", False), "e2m1_randn_scales": ("e2m1", True),
    "q2_randn": ("q2", False), "q2_randn_scales": ("q2", True),
    "nvfp4_randn": ("nvfp4", False), "nvfp4_randn_scales": ("nvfp4", True),
    "e4m3_f32_randn": ("e4m3_f32", False),
    "e4m3_f32_randn_scales": ("e4m3_f32", True),
    # the AWQ triple: codes, then two halves derived like scales
    "u4_awq": ("u4_awq", False), "u4_awq_scales": ("u4_awq", True),
    "u4_awq_zeros": ("u4_awq", True)})
AWQ_PART = types.MappingProxyType({"u4_awq": "codes", "u4_awq_scales": "scales",
                                   "u4_awq_zeros": "zeros"})
# std is upstream KernelBench-Hard's weight scale
AWQ_DEFAULT_GROUP = 128
AWQ_DEFAULT_STD = 0.02
# upstream's clamp_min
AWQ_MIN_RANGE = 1e-8
# codes per storage byte, and scale-half bytes per group
ROW_GROUP_FORMATS = types.MappingProxyType({"e2m1": (2, 1), "q2": (4, 2), "nvfp4": (2, 1),
                                            "e4m3_f32": (1, 4)})
DEFAULT_GROUP = types.MappingProxyType({"e2m1": 32, "q2": 16, "nvfp4": 16, "e4m3_f32": 128})
# rows per chunk of the per-row-group formats; the chunk owns the generator
ROW_CHUNK = 64
# a 16K-element Gaussian block tops out near 4 sigma
AMAX_SIGMAS = 4.0
E4M3_MAX = 448.0
E2M1_MAX = 6.0
E5M2_MAX = 57344.0
# over immutable bytes, so its write flag cannot be turned back on
E2M1_LEVELS = np.frombuffer(np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
                                     dtype=np.float32).tobytes(), dtype=np.float32)
Q2_LLOYD_ITERS = 10

# in output bytes: L2-resident, and a whole block-row of most weight layouts
FAST_TILE_BYTES = 64 << 10
FAST_MIN_TILE_BYTES = 4 << 10
FAST_BLOCK_BYTES = 8 << 20
# golden ratio, 32-bit: the odd stride of the per-repeat rotation
FAST_STRIDE = 0x9E3779B1
# The AWQ triple is drawn in full (a tiled weight repeats whole groups a
# kernel could exploit), and randint is a small index fill.
FAST_PATTERNS = ("randn", "randbytes") + tuple(
    p for p in QUANT_PATTERNS if p not in AWQ_PATTERNS)
# the counter-hashed pool fill (seed_mix): memory speed with no period
FAST_MIX = "mix"
MIX_PATTERNS = ("randn", "rand", "randbytes")
WRAP_PATTERNS = ("seq", "linspace")
# TUNING_KEYS, TUNING_VALUES, ELEM_BYTES and check_elem are re-exported from run_echoes above.

# storage element -> (numpy dtype of the bytes, is_float)
ELEMS = types.MappingProxyType({
    "f32": (np.float32, True), "f64": (np.float64, True),
    "f16": (np.float16, True), "bf16": (np.uint16, True),
    "i32": (np.int32, False), "u32": (np.uint32, False),
    "i64": (np.int64, False), "u64": (np.uint64, False),
    "i16": (np.int16, False), "u16": (np.uint16, False),
    "i8": (np.int8, False), "u8": (np.uint8, False),
})

SCHEMA = "kernelbox/seed-pattern@1"


def bf16_bits_from_f32(arr: np.ndarray) -> np.ndarray:
    """f32 -> bf16 bits, round to nearest even, NaN -> 0x7FC0. The one copy: KernelScope's
    plan evaluator and seed bytes call it too."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    u = arr.view(np.uint32)
    nan = np.isnan(arr)
    rounded = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) \
        >> np.uint32(16)
    out = rounded.astype(np.uint16)
    out[nan] = np.uint16(0x7FC0)
    return out


# a multiple of 4, so a word never straddles a chunk edge
BITS_CHUNK_BYTES = 32 << 20

# Patterns whose every element is the same value, so a buffer of them is one element's bytes repeated.
# Built that way, a 2 GiB u8 constant costs 2 host bytes per buffer byte instead of 10 (an int64 array,
# then its narrowing, then its bytes), a stream of it never holds the buffer, and a worker can fill a
# device buffer with the word instead of copying bytes there.
UNIFORM_PATTERNS = ("zero", "constant")
UNIFORM_CHUNK_BYTES = 32 << 20


def _repeat_word(word: bytes, count: int) -> bytes:
    """``word * count``, at memory speed: the word is written as one little-endian unsigned integer."""
    return np.full(count, int.from_bytes(word, "little"), dtype=f"<u{len(word)}").tobytes()


def bits_word(value, label: str = "seed") -> int:
    """``bits``'s 32-bit word; also takes the signed spelling. A silently
    truncated poison value is worse than none, so anything else refuses."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"{label}: pattern 'bits' needs an INTEGER 'value' — the 32-bit "
            f"word to repeat (got {type(value).__name__} {value!r}). A float "
            "value belongs to 'constant'.")
    v = int(value)
    if -(1 << 31) <= v < 0:
        v += 1 << 32
    if not 0 <= v <= 0xFFFFFFFF:
        raise ValueError(
            f"{label}: pattern 'bits' value {value!r} is not a 32-bit word "
            "(0..4294967295, or -2147483648..-1 for the same bits)")
    return v


def _bits_bytes(nbytes: int, word: int) -> bytes:
    if nbytes <= 0:
        return b""
    return np.full((nbytes + 3) // 4, word,
                   dtype="<u4").tobytes()[:nbytes]


def check_randn(elem: str, params: Optional[dict],
                label: str = "seed") -> Optional[tuple]:
    """``(std, mean)`` or None when both are absent (the historical fill);
    std defaults to 1."""
    p = dict(params or {})
    unknown = sorted(set(p) - set(RANDN_PARAM_KEYS))
    if unknown:
        raise ValueError(f"{label}: pattern 'randn' got unknown param(s) "
                         f"{unknown} (accepted: {list(RANDN_PARAM_KEYS)})")
    if not p:
        return None

    def _num(k):
        v = p[k]
        if isinstance(v, bool) or not isinstance(
                v, (int, float, np.integer, np.floating)) \
                or not math.isfinite(float(v)):
            raise ValueError(f"{label}: pattern 'randn' {k!r} must be a "
                             f"finite number (got {v!r})")
        return float(v)
    std = _num("std") if "std" in p else 1.0
    if std <= 0:
        raise ValueError(f"{label}: pattern 'randn' 'std' must be a finite "
                         f"number > 0 (got {p['std']!r})")
    mean = _num("mean") if "mean" in p else 0.0
    if elem in ELEMS and not ELEMS[elem][1]:
        raise ValueError(f"{label}: pattern 'randn' takes "
                         f"{'/'.join(sorted(p))} on a float elem only (this "
                         f"buffer is {elem}): an integer randn truncates "
                         "toward zero, so a scaled one is another fill — "
                         "use 'randint' for bounded integers")
    return std, mean


def _values(pattern: str, elem: str, n: int, seed: int, salt: int,
            value, wrap: Optional[int] = None,
            affine: Optional[tuple] = None) -> np.ndarray:
    """Values in the wide type each historical producer computed in (f64 for
    f32/f64, f32 for f16/bf16, int64 for ints), before narrowing to storage."""
    np_store, is_float = ELEMS[elem]
    wide_f = elem in ("f16", "bf16")      # the extension computed in f32
    if pattern in ("lis", "seq", "linspace"):
        i = np.arange(n, dtype=np.int64)
        if wrap is not None and pattern in WRAP_PATTERNS:
            i %= int(wrap)
    if pattern == "zero":
        return np.zeros(n, dtype=np.float32 if is_float else np.int64)
    if pattern == "lis":
        if not is_float:
            return i + salt
        if wide_f:
            return (((i + salt * 5) % 13).astype(np.float32) * np.float32(0.5)
                    + np.float32(0.5))
        return ((i + salt * 5) % 13).astype(np.float64) * 0.5 + 0.5
    if pattern == "constant":
        if not is_float:
            return np.full(n, int(value), dtype=np.int64)
        return np.full(n, float(value),
                       dtype=np.float32 if wide_f else np.float64)
    if pattern == "seq":
        if not is_float:
            return i
        return i.astype(np.float32) if wide_f else i.astype(np.float64)
    if pattern == "linspace":
        if not is_float:
            return i
        span = (int(wrap) if wrap is not None else n) - 1
        if wide_f:
            return i.astype(np.float32) * np.float32(1.0 / span if span > 0
                                                     else 0.0)
        step = 1.0 / span if span > 0 else 0.0
        return i.astype(np.float64) * step
    if pattern == "randn":
        rng = np.random.default_rng((int(seed) & 0xFFFFFFFF) * 1000003
                                    + int(salt))
        vals = rng.standard_normal(n)
        if affine is not None:
            # same draws, then the plain fill's narrowing: std 1, mean 0 is unchanged
            std, mean = affine
            if std != 1.0:
                vals *= std
            if mean != 0.0:
                vals += mean
        if not is_float:
            return vals.astype(np.int64)           # int(): toward zero
        # bf16 went through f32 first (the extension's asarray(f32))
        return vals.astype(np.float32) if elem == "bf16" else vals
    if pattern == "rand":
        if not is_float:
            raise ValueError(
                f"seed pattern 'rand' is float only; got elem {elem!r} — "
                "for bounded random integers use 'randint' (or 'perm' for "
                "distinct ones).")
        rng = np.random.default_rng((int(seed) & 0xFFFFFFFF) * 1000003
                                    + int(salt))
        vals = rng.random(n)
        return vals.astype(np.float32) if elem == "bf16" else vals
    if pattern == "randbytes":
        if elem not in ELEM_ONLY["randbytes"]:
            raise ValueError(
                f"seed pattern 'randbytes' is u8 only; got elem {elem!r} "
                "— a full-range byte pattern has no meaning in a wider "
                "element. Use 'randn' for a numeric fill.")
        # randn's generator, drawn int64 and narrowed after: dtype=uint8
        # would draw another stream
        rng = np.random.default_rng((int(seed) & 0xFFFFFFFF) * 1000003
                                    + int(salt))
        return rng.integers(0, 256, size=n).astype(np.uint8)
    raise ValueError(f"unknown seed pattern {pattern!r} (one of {PATTERNS})")


# ---- quantized random fills ----------------------------------------------
# The minifloat casts match torch's c10 fp8 casts bit for bit on clamped
# input; callers clamp first so no NaN/inf code comes out.

def _rne_minifloat(x: np.ndarray, mbits: int, bias: int) -> np.ndarray:
    """Clamped f32 -> 8-bit minifloat codes, round to nearest even."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    sign = u & np.uint32(0x80000000)
    a = u ^ sign
    shift = 23 - mbits
    min_normal = np.uint32((127 + 1 - bias) << 23)
    denorm_bits = np.array([(127 + 23 - (bias - 1 + mbits)) << 23],
                           dtype=np.uint32)
    denorm_f = denorm_bits.view(np.float32)[0]
    out = np.empty(a.shape, dtype=np.uint8)
    small = a < min_normal
    if small.any():
        fa = (a[small].view(np.float32) + denorm_f).astype(np.float32)
        out[small] = (fa.view(np.uint32) - denorm_bits[0]).astype(np.uint8)
    big = ~small
    if big.any():
        ab = a[big]
        mant_odd = (ab >> np.uint32(shift)) & np.uint32(1)
        b = ab + np.uint32(((bias - 127) << 23) & 0xFFFFFFFF)
        b = b + np.uint32((1 << (shift - 1)) - 1)
        b = b + mant_odd
        out[big] = (b >> np.uint32(shift)).astype(np.uint8)
    out |= (sign >> np.uint32(24)).astype(np.uint8)
    return out


def encode_e4m3(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float32), -E4M3_MAX, E4M3_MAX)
    return _rne_minifloat(x, 3, 7)


def encode_e5m2(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float32), -E5M2_MAX, E5M2_MAX)
    return _rne_minifloat(x, 2, 15)


def decode_e5m2(b: np.ndarray) -> np.ndarray:
    """e5m2 -> f32 by the dsv4 decoders' rule (exponent 31 is the max finite)."""
    b = np.asarray(b).astype(np.int32)
    sign = np.where(b & 0x80, np.float32(-1.0), np.float32(1.0))
    e = (b >> 2) & 0x1F
    m = (b & 3).astype(np.float32)
    normal = (np.float32(1.0) + m / np.float32(4.0)) \
        * np.exp2((e - 15).astype(np.float32))
    mag = np.where(e == 0, m * np.float32(2.0 ** -16),
                   np.where(e == 31, np.float32(E5M2_MAX), normal))
    return (sign * mag).astype(np.float32)


def encode_e2m1(x: np.ndarray) -> np.ndarray:
    """f32 -> e2m1 nibbles (sign in bit 3), clamped to ±6. e2m1 is a
    minifloat, so the RNE cast is the hardware's ties-to-even level rule."""
    x = np.clip(np.asarray(x, dtype=np.float32), -E2M1_MAX, E2M1_MAX)
    c = _rne_minifloat(x, 1, 1)
    return ((c & np.uint8(0x7F)) | ((c >> np.uint8(7)) << np.uint8(3))) \
        .astype(np.uint8)


def decode_e4m3(b: np.ndarray) -> np.ndarray:
    """e4m3 -> f32; the NaN codes 0x7F/0xFF decode as NaN."""
    b = np.asarray(b).astype(np.int32)
    sign = np.where(b & 0x80, np.float32(-1.0), np.float32(1.0))
    e = (b >> 3) & 0xF
    m = (b & 7).astype(np.float32)
    normal = (np.float32(1.0) + m / np.float32(8.0)) \
        * np.exp2((e - 7).astype(np.float32))
    mag = np.where(e == 0, m * np.float32(2.0 ** -9), normal)
    mag = np.where((b & 0x7F) == 0x7F, np.float32(np.nan), mag)
    return (sign * mag).astype(np.float32)


def decode_e2m1(nib: np.ndarray) -> np.ndarray:
    nib = np.asarray(nib).astype(np.int32)
    mag = E2M1_LEVELS[nib & 7]
    return np.where(nib & 8, -mag, mag).astype(np.float32)


def nvfp4_global_scale(std: float = 1.0) -> float:
    """``2^ceil(log2(4 * std / (6 * 448)))``: a 4-sigma group's scale lands
    near the top of e4m3."""
    return float(2.0 ** math.ceil(math.log2(
        AMAX_SIGMAS * float(std) / (E2M1_MAX * E4M3_MAX))))


def _host_array(buf, dtype) -> np.ndarray:
    if isinstance(buf, (bytes, bytearray, memoryview)):
        return np.frombuffer(buf, dtype=dtype)
    arr = np.ascontiguousarray(buf)
    return arr.reshape(-1).view(np.uint8).view(dtype) \
        if arr.dtype != np.dtype(dtype) else arr.reshape(-1)


def _unpack_nibbles(codes: np.ndarray, cols: int) -> np.ndarray:
    b = _host_array(codes, np.uint8).reshape(-1, cols // 2)
    out = np.empty((b.shape[0], cols), dtype=np.uint8)
    out[:, 0::2] = b & np.uint8(0xF)
    out[:, 1::2] = b >> np.uint8(4)
    return out


def dequant_nvfp4(codes, scales, *, cols: int, group: int = 16,
                  std: float = 1.0) -> np.ndarray:
    """Host reference weights of an ``nvfp4_randn`` pair, f32 ``[rows, cols]``."""
    nib = _unpack_nibbles(codes, cols)
    sc = decode_e4m3(_host_array(scales, np.uint8)
                     .reshape(nib.shape[0], cols // group))
    gs = np.float32(nvfp4_global_scale(std))
    return (decode_e2m1(nib) * np.repeat(sc, group, axis=1) * gs) \
        .astype(np.float32)


def dequant_e4m3_f32(codes, scales, *, cols: int, group: int = 128
                     ) -> np.ndarray:
    """Host reference weights of an ``e4m3_f32_randn`` pair."""
    c = _host_array(codes, np.uint8).reshape(-1, cols)
    sc = _host_array(scales, np.float32).reshape(c.shape[0], cols // group)
    return (decode_e4m3(c) * np.repeat(sc, group, axis=1)).astype(np.float32)


def quantize_nvfp4(x: np.ndarray, gs: float):
    """``x`` f32 ``[G, group]`` -> (e2m1 nibbles, ue4m3 scale bytes). A code
    saturates at 6 when the scale cast rounded down."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    gs = np.float32(gs)
    amax = np.abs(x).max(axis=1)
    s_code = encode_e4m3(amax / (np.float32(E2M1_MAX) * gs))
    denom = decode_e4m3(s_code) * gs
    safe = np.where(denom > 0, denom, np.float32(1.0))[:, None]
    q = np.where(denom[:, None] > 0, x / safe, np.float32(0.0))
    return encode_e2m1(q.astype(np.float32)), s_code


def quantize_e4m3_f32(x: np.ndarray):
    """``x`` f32 ``[G, group]`` -> (e4m3 codes, f32 scales, 1.0 for a zero row)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    amax = np.abs(x).max(axis=1)
    scale = np.where(amax > 0, amax / np.float32(E4M3_MAX),
                     np.float32(1.0)).astype(np.float32)
    return encode_e4m3((x / scale[:, None]).astype(np.float32)), scale


def quantize_q2(x: np.ndarray):
    """dsv4 refs_synth.quantize_q2 in numpy: ``x`` f32 ``[G, group]`` ->
    (codes, s1, s2)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    g_n, group = x.shape
    ax = np.abs(x)
    idx = ax.argmax(axis=1)                       # first max on ties
    g = np.arange(g_n)
    s1_byte = encode_e5m2(x[g, idx])
    rem = np.ones(x.shape, dtype=bool)
    rem[g, idx] = False
    nz = rem & (x != 0)
    cnt = nz.sum(axis=1)
    den = np.maximum(cnt, 1).astype(np.float32)
    s2 = (ax * nz).sum(axis=1, dtype=np.float32) / den
    s2 = np.where(cnt > 0, s2, np.float32(0)).astype(np.float32)
    for _ in range(Q2_LLOYD_ITERS):
        sel = rem & (ax > (s2 / np.float32(2))[:, None])
        cnt = sel.sum(axis=1)
        upd = (ax * sel).sum(axis=1, dtype=np.float32) \
            / np.maximum(cnt, 1).astype(np.float32)
        s2 = np.where(cnt > 0, upd, s2).astype(np.float32)
    s2_byte = encode_e5m2(s2)
    half = (decode_e5m2(s2_byte) / np.float32(2))[:, None]
    pos = rem & (x > half)
    neg = rem & (x < -half)
    codes = pos.astype(np.uint8) + np.uint8(3) * neg.astype(np.uint8)
    codes[g, idx] = 2
    zero_g = (x == 0).all(axis=1)
    if zero_g.any():
        s1_byte = np.where(zero_g, np.uint8(0), s1_byte)
        s2_byte = np.where(zero_g, np.uint8(0), s2_byte)
        codes[zero_g] = 0
    return codes, s1_byte, s2_byte


def nat_exp(std: float, fmax: float) -> int:
    """The checkpoint's ceil-pow2(amax/fmax) exponent at a 4-sigma block max."""
    e = 127 + math.ceil(math.log2(AMAX_SIGMAS * float(std) / fmax))
    return int(min(254, max(1, e)))


def _p_int(p: dict, key: str, default, lo: int, label: str):
    v = p.get(key, default)
    if v is None:
        raise ValueError(f"{label}: pattern needs {key!r} (an int >= {lo})")
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) \
            or int(v) < lo:
        raise ValueError(f"{label}: {key!r} must be an int >= {lo}, got "
                         f"{v!r}")
    return int(v)


def quant_params(pattern: str, count: int, *, salt: int = 0,
                 params: Optional[dict] = None, label: str = "seed") -> dict:
    """Validated params with defaults and derived rows and chunk counts. A
    count that does not match the layout is a plan bug: refused."""
    p = dict(params or {})
    unknown = sorted(set(p) - set(QUANT_PARAM_KEYS))
    if unknown:
        raise ValueError(f"{label}: unknown fill param(s) {unknown} "
                         f"(accepted: {list(QUANT_PARAM_KEYS)})")
    out = {"pattern": pattern}
    if pattern in ("ue8m0", "e5m2"):
        top = 254 if pattern == "ue8m0" else 30
        dflt = 127 if pattern == "ue8m0" else 15
        lo = _p_int(p, "lo", dflt, 0 if pattern == "e5m2" else 1, label)
        hi = _p_int(p, "hi", dflt, lo, label)
        if hi > top or lo > hi:
            raise ValueError(f"{label}: {pattern} needs "
                             f"{1 if pattern == 'ue8m0' else 0} <= lo <= "
                             f"hi <= {top}, got lo={lo} hi={hi}")
        out.update(lo=lo, hi=hi)
        if pattern == "e5m2":
            s = p.get("signed", False)
            if not isinstance(s, bool):
                raise ValueError(f"{label}: 'signed' must be a bool")
            out["signed"] = s
        for k in ("std", "cols", "block", "group", "pair", "frac"):
            if k in p:
                raise ValueError(f"{label}: {k!r} has no meaning for "
                                 f"pattern {pattern!r}")
        return out
    if pattern not in PAIRED:                # e4m3_uniform and the aliases
        if p:
            raise ValueError(f"{label}: pattern {pattern!r} takes no params "
                             f"(got {sorted(p)})")
        return out
    fmt, is_scales = PAIRED[pattern]
    if fmt == "u4_awq":
        return _awq_params(pattern, count, salt, p, out, label)
    if "frac" in p:
        raise ValueError(f"{label}: 'frac' (fractional zero-points) only "
                         f"means something on the AWQ fills {list(AWQ_PATTERNS)}"
                         f", not {pattern!r}")
    std = p.get("std", 1.0)
    if isinstance(std, bool) or not isinstance(std, (int, float)) \
            or not math.isfinite(std) or std <= 0:
        raise ValueError(f"{label}: 'std' must be a finite number > 0")
    cols = _p_int(p, "cols", None, 1, label)
    pair = _p_int(p, "pair", int(salt), 0, label)
    out.update(format=fmt, scales=is_scales, std=float(std), cols=cols,
               pair=pair & 0xFFFFFFFF)
    if "signed" in p:
        raise ValueError(f"{label}: 'signed' has no meaning for {pattern!r}")
    if fmt == "e4m3":
        if "group" in p:
            raise ValueError(f"{label}: e4m3 fills take 'block', not 'group'")
        block = _p_int(p, "block", 128, 1, label)
        ncb = -(-cols // block)
        if is_scales:
            if count % ncb:
                raise ValueError(
                    f"{label}: {count} scale bytes is not a whole number of "
                    f"block-rows of {ncb} (cols {cols} / block {block})")
            nrb = count // ncb
            rows = None
        else:
            if count % cols:
                raise ValueError(f"{label}: {count} code bytes is not a "
                                 f"whole number of rows of {cols}")
            rows = count // cols
            nrb = -(-rows // block)
        fmax = E4M3_MAX
        out.update(block=block, ncb=ncb, nrb=nrb, rows=rows, chunks=nrb)
    else:
        if "block" in p:
            raise ValueError(f"{label}: {fmt} fills take 'group', not "
                             "'block'")
        group = _p_int(p, "group", DEFAULT_GROUP[fmt], 1, label)
        per_byte, sc_bytes = ROW_GROUP_FORMATS[fmt]
        if cols % group or cols % per_byte:
            raise ValueError(f"{label}: cols {cols} must be a multiple of "
                             f"group {group} and of {per_byte}")
        if fmt in ("nvfp4", "e4m3_f32") and group % per_byte:
            raise ValueError(f"{label}: {fmt} group {group} must be a "
                             f"multiple of {per_byte} (whole bytes per group)")
        ngroups = cols // group
        # per_row counts elems: u8, or f32 for the e4m3_f32 scales
        per_row = (ngroups * sc_bytes // ELEM_BYTES[
                       "f32" if fmt == "e4m3_f32" else "u8"]
                   if is_scales else cols // per_byte)
        if count % per_row:
            unit = ("f32 values" if is_scales and fmt == "e4m3_f32"
                    else "bytes")
            raise ValueError(f"{label}: {count} {unit} is not a whole number "
                             f"of rows ({per_row} {unit} per row for "
                             f"{pattern} at cols {cols}, group {group})")
        rows = count // per_row
        fmax = E4M3_MAX if fmt == "e4m3_f32" else E2M1_MAX
        out.update(group=group, ngroups=ngroups, rows=rows,
                   chunks=-(-rows // ROW_CHUNK))
    if fmt in ("q2", "nvfp4", "e4m3_f32"):
        for k in ("lo", "hi"):
            if k in p:
                raise ValueError(f"{label}: {fmt} scales come from the "
                                 f"sample; {k!r} has no meaning for "
                                 f"{pattern!r}")
        if fmt == "nvfp4":
            out["gs"] = nvfp4_global_scale(std)
    else:
        e_nat = nat_exp(std, fmax)
        lo = _p_int(p, "lo", e_nat, 1, label)
        hi = _p_int(p, "hi", max(lo, e_nat) if "lo" in p else e_nat, lo,
                    label)
        if hi > 254 or lo > hi:
            raise ValueError(f"{label}: needs 1 <= lo <= hi <= 254, got "
                             f"lo={lo} hi={hi}")
        out.update(lo=lo, hi=hi)
    return out


def _awq_params(pattern: str, count: int, salt: int, p: dict, out: dict,
                label: str) -> dict:
    """``quant_params`` for one AWQ part; K comes from the count."""
    for k in ("lo", "hi", "block", "signed"):
        if k in p:
            raise ValueError(f"{label}: {k!r} has no meaning for the AWQ fill "
                             f"{pattern!r} (it takes std, cols, group, pair, "
                             "frac)")
    std = p.get("std", AWQ_DEFAULT_STD)
    if isinstance(std, bool) or not isinstance(std, (int, float)) \
            or not math.isfinite(std) or std <= 0:
        raise ValueError(f"{label}: 'std' must be a finite number > 0")
    cols = _p_int(p, "cols", None, 1, label)
    group = _p_int(p, "group", AWQ_DEFAULT_GROUP, 2, label)
    if group % 2:
        raise ValueError(f"{label}: AWQ group {group} must be even — two "
                         "int4 codes share a byte along K, and a byte must "
                         "not straddle two groups")
    pair = _p_int(p, "pair", int(salt), 0, label)
    frac = p.get("frac", False)
    if not isinstance(frac, bool):
        raise ValueError(f"{label}: 'frac' must be a bool (got {frac!r})")
    part = AWQ_PART[pattern]
    if count % cols:
        raise ValueError(f"{label}: {count} elements is not a whole number "
                         f"of rows of cols {cols} for {pattern!r}")
    rows = count // cols
    k = 2 * rows if part == "codes" else group * rows
    if part == "codes" and k % group:
        raise ValueError(f"{label}: {count} code bytes is K = {k} rows of "
                         f"{cols} (two int4 per byte along K), and group "
                         f"{group} does not divide K")
    out.update(format="u4_awq", part=part, scales=part != "codes",
               std=float(std), cols=cols, group=group,
               pair=pair & 0xFFFFFFFF, frac=frac, k=k, rows=rows,
               chunks=k // group)
    return out


# ---- the AWQ int4 triple ---------------------------------------------------

def _bf16_round(x: np.ndarray):
    bits = bf16_bits_from_f32(x)
    return bits, (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)


def quantize_u4_awq(x: np.ndarray, frac: bool = False):
    """AWQ int4 of ``x`` f32 ``[group, cols]`` -> (codes, scale bf16 bits,
    zero bf16 bits). Codes use the stored bf16 scale and zero, so the triple
    means exactly this weight."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    wmin = x.min(axis=0)
    wmax = x.max(axis=0)
    scale = np.maximum(wmax - wmin, np.float32(AWQ_MIN_RANGE)) \
        / np.float32(15.0)
    s_bits, s_f = _bf16_round(scale.astype(np.float32))
    z = np.clip(-wmin / s_f, np.float32(0.0), np.float32(15.0))
    if not frac:
        z = np.rint(z)                  # round half to even, like torch
    z_bits, z_f = _bf16_round(z.astype(np.float32))
    q = x / s_f[None, :]
    q += z_f[None, :]
    np.rint(q, out=q)
    np.clip(q, np.float32(0.0), np.float32(15.0), out=q)
    return q.astype(np.uint8), s_bits, z_bits


def dequant_u4_awq(codes, scales, zeros, *, cols: int,
                   group: int = AWQ_DEFAULT_GROUP) -> np.ndarray:
    """Host reference weights of a ``u4_awq`` triple, f32 ``[K, cols]``."""
    b = _host_array(codes, np.uint8).reshape(-1, cols)
    k = 2 * b.shape[0]
    q = np.empty((k, cols), dtype=np.float32)
    q[0::2] = b & np.uint8(0xF)
    q[1::2] = b >> np.uint8(4)

    def _bf16(v):
        bits = _host_array(v, np.uint16).reshape(-1, cols)
        return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
    s = _bf16(scales)
    z = _bf16(zeros)
    if s.shape[0] * group != k or z.shape != s.shape:
        raise ValueError(f"dequant_u4_awq: codes hold K = {k} rows, scales "
                         f"{s.shape[0]} and zeros {z.shape[0]} groups of "
                         f"{group}")
    return ((q - np.repeat(z, group, axis=0))
            * np.repeat(s, group, axis=0)).astype(np.float32)


def _awq_chunks(q: dict, seed: int) -> Iterator[np.ndarray]:
    group, cols, std = q["group"], q["cols"], q["std"]
    part = q["part"]
    # reused buffers: a fresh multi-MB array per chunk costs more in page faults
    z = np.empty(group * cols, dtype=np.float64)
    x = np.empty((group, cols), dtype=np.float32)
    for c in range(q["chunks"]):
        _chunk_rng(seed, q["pair"], c).standard_normal(out=z)
        z *= std
        x.reshape(-1)[:] = z            # f64 -> f32, round to nearest
        codes, s_bits, z_bits = quantize_u4_awq(x, q["frac"])
        if part == "codes":
            yield (codes[0::2] | (codes[1::2] << np.uint8(4))).reshape(-1)
        else:
            bits = s_bits if part == "scales" else z_bits
            yield np.ascontiguousarray(bits, dtype="<u2").view(np.uint8)


#: threads :func:`awq_triple_bytes` draws a large triple's chunks on
AWQ_THREADS = 8

# AWQ parts drawn with a sibling and not yet asked for, handed out once:
# otherwise each part's expansion draws the whole sample again.
_AWQ_SIBLINGS: dict = {}
AWQ_SIBLING_BYTES = 1 << 30
_AWQ_LOCK = threading.Lock()


def awq_triple_key(spec: dict, *, nbytes: Optional[int] = None,
                   label: str = "seed") -> tuple:
    """Every parameter a ``u4_awq*`` part's sample depends on: parts with one
    key share one sample."""
    a = recipe_args(spec, nbytes=nbytes, label=label)
    if a["pattern"] not in AWQ_PATTERNS or a["fast"] or a["wrap"]:
        raise ValueError(f"{label}: not a plain AWQ part ({a['pattern']!r})")
    q = quant_params(a["pattern"], a["count"], salt=a["salt"], params=a["params"],
                     label=label)
    return ("u4_awq", int(a["seed"]) & 0xFFFFFFFF, q["pair"], q["cols"], q["group"],
            q["std"], q["frac"], q["k"])


def awq_triple_bytes(key: tuple) -> dict:
    """All three AWQ parts from one pass over the sample. Host-side speed
    only; the worker expands each part alone."""
    _fmt, seed, pair, cols, group, std, frac, k = key
    q = {"group": group, "cols": cols, "std": std, "pair": pair, "frac": frac,
         "chunks": k // group}
    out = {"u4_awq": np.empty(k // 2 * cols, dtype=np.uint8),
           "u4_awq_scales": np.empty(k // group * cols * 2, dtype=np.uint8),
           "u4_awq_zeros": np.empty(k // group * cols * 2, dtype=np.uint8)}
    nc, ns = group // 2 * cols, cols * 2

    def one(c):
        # chunk c has its own generator; quantized once for all three parts
        z = np.empty(group * cols, dtype=np.float64)
        _chunk_rng(seed, pair, c).standard_normal(out=z)
        z *= std
        x = z.astype(np.float32).reshape(group, cols)
        codes, s_bits, z_bits = quantize_u4_awq(x, frac)
        out["u4_awq"][c * nc:(c + 1) * nc] = \
            (codes[0::2] | (codes[1::2] << np.uint8(4))).reshape(-1)
        out["u4_awq_scales"][c * ns:(c + 1) * ns] = \
            np.ascontiguousarray(s_bits, dtype="<u2").view(np.uint8)
        out["u4_awq_zeros"][c * ns:(c + 1) * ns] = \
            np.ascontiguousarray(z_bits, dtype="<u2").view(np.uint8)

    n = q["chunks"]
    workers = min(AWQ_THREADS, n)
    if workers > 1 and k * cols >= (1 << 22):
        # numpy releases the GIL: about 3x faster on 8 threads
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, range(n)))
    else:
        for c in range(n):
            one(c)
    return {p: a.tobytes() for p, a in out.items()}


# ---- fast fills: one tile, then rotated copies --------------------------
# Pure functions of the recipe, so host and worker roll identically.

def fast_tile_bytes(fast, label: str = "seed"):
    """Tile size in bytes, FAST_MIX, or None when fast is off."""
    if fast is None or fast is False:
        return None
    if fast is True:
        return FAST_TILE_BYTES
    if fast == FAST_MIX:
        return FAST_MIX
    if isinstance(fast, bool) or not isinstance(fast, (int, np.integer)):
        raise ValueError(
            f"{label}: 'fast' must be \"mix\", true/false, or the tile size "
            f"in bytes (an int >= {FAST_MIN_TILE_BYTES}); got {fast!r}")
    v = int(fast)
    if v < FAST_MIN_TILE_BYTES:
        raise ValueError(
            f"{label}: 'fast' tile of {v} bytes is below the "
            f"{FAST_MIN_TILE_BYTES}-byte floor — a tile that small repeats "
            "inside one warp's access")
    return v


def check_fast(pattern: str, fast, label: str = "seed"):
    """``fast_tile_bytes``, refusing a pattern with no stream to tile."""
    tile = fast_tile_bytes(fast, label)
    if tile == FAST_MIX:
        if pattern not in MIX_PATTERNS:
            raise ValueError(
                f"{label}: 'fast': \"mix\" covers {list(MIX_PATTERNS)}, not "
                f"{pattern!r}" + (" — a quantized fill takes 'fast': true or "
                                  "a tile size in bytes"
                                  if pattern in FAST_PATTERNS else ""))
        return tile
    if tile is not None and pattern in AWQ_PATTERNS:
        raise ValueError(
            f"{label}: 'fast' is refused on the AWQ fill {pattern!r} — its "
            "int4 weights are drawn in full, because a tiled weight repeats "
            "whole groups and a kernel could exploit that")
    if tile is not None and pattern == "randint":
        raise ValueError(
            f"{label}: 'fast' has no meaning for pattern 'randint' — it is "
            "a bounded index fill (lengths, offsets), drawn in full")
    if tile is not None and pattern == "rand":
        raise ValueError(
            f"{label}: 'fast' on 'rand' takes only \"mix\", never a tile "
            "(true or a size in bytes). A plan without a [task] table or an "
            "eval digest already draws the mix fill when its fast is absent "
            "or true, and any other plan must say fast = \"mix\"")
    if tile is not None and pattern not in FAST_PATTERNS:
        raise ValueError(
            f"{label}: 'fast' has no meaning for pattern {pattern!r} — it "
            "tiles a RANDOM stream, and this pattern is an index or "
            f"constant function already at memory speed (fast patterns: "
            f"{list(FAST_PATTERNS)})")
    return tile


def wrap_period(pattern: str, wrap, label: str = "seed") -> Optional[int]:
    """``wrap``'s period, or None; refuses a pattern with no index."""
    if wrap is None:
        return None
    if isinstance(wrap, bool) or not isinstance(wrap, (int, np.integer)) \
            or int(wrap) < 1:
        raise ValueError(f"{label}: 'wrap' must be an int >= 1 (the period "
                         f"the index counts up to); got {wrap!r}")
    if pattern not in WRAP_PATTERNS:
        raise ValueError(
            f"{label}: 'wrap' has no meaning for pattern {pattern!r} — it "
            "cycles an INDEX, and this pattern has none (wrap patterns: "
            f"{list(WRAP_PATTERNS)})")
    return int(wrap)


def _fast_shift(index: int, span: int) -> int:
    if span <= 1:
        return 0
    return int(((int(index) + 1) * FAST_STRIDE) % span)


def _roll_into(dst: np.ndarray, tile: np.ndarray, shift: int) -> None:
    """``dst[:] = np.roll(tile, shift, axis=0)[:len(dst)]`` without a temporary."""
    n = len(tile)
    take = len(dst)
    s = int(shift) % n
    head = min(take, s)
    if head:
        dst[:head] = tile[n - s:n - s + head]
    if take > s:
        dst[s:take] = tile[:take - s]


def _tile_fill(dst: np.ndarray, tile: np.ndarray, *, rotate: bool = True
               ) -> None:
    """Fill ``dst`` with ``tile`` repeated. A fast fill rotates each repeat;
    a wrapped index fill repeats exactly."""
    tile_n = len(tile)
    first = min(tile_n, len(dst))
    dst[:first] = tile[:first]
    pos, rep = first, 1
    while pos < len(dst):
        take = min(tile_n, len(dst) - pos)
        _roll_into(dst[pos:pos + take], tile,
                   _fast_shift(rep, tile_n) if rotate else 0)
        pos += take
        rep += 1


def _tile_roll_chunks(tile: np.ndarray, count: int, *, rotate: bool = True
                      ) -> Iterator[np.ndarray]:
    """``_tile_fill`` streamed, block by block."""
    tile_n, eb = tile.shape
    yield tile.reshape(-1)
    left = int(count) - tile_n
    per_block = max(1, (FAST_BLOCK_BYTES // eb) // tile_n)
    buf = np.empty((per_block * tile_n, eb), dtype=np.uint8)
    rep = 1
    while left > 0:
        pos = 0
        while pos < len(buf) and left > 0:
            take = min(tile_n, left, len(buf) - pos)
            _roll_into(buf[pos:pos + take], tile,
                       _fast_shift(rep, tile_n) if rotate else 0)
            pos += take
            left -= take
            rep += 1
        yield buf[:pos].reshape(-1)


def _period_tile(pattern: str, elem: str, period: int, value,
                 wrap: int, label: str) -> np.ndarray:
    return np.frombuffer(
        pattern_bytes(pattern, elem, period, value=value, wrap=wrap,
                      label=label), dtype=np.uint8).reshape(period, -1)


def _wrap_chunks(pattern: str, elem: str, count: int, value, period: int,
                 label: str) -> Iterator[np.ndarray]:
    if period >= count:
        yield np.frombuffer(pattern_bytes(pattern, elem, count, value=value,
                                          wrap=period, label=label),
                            dtype=np.uint8)
        return
    yield from _tile_roll_chunks(
        _period_tile(pattern, elem, period, value, period, label),
        count, rotate=False)


def _fast_tile(pattern: str, elem: str, count: int, seed: int, salt: int,
               value, tile_bytes: int, label: str,
               params: Optional[dict] = None) -> Optional[np.ndarray]:
    """The fast fill's tile, or None when one tile covers the buffer. The
    tile is the generator's own prefix."""
    eb = ELEM_BYTES[elem]
    tile_n = max(1, int(tile_bytes) // eb)
    if tile_n >= count:
        return None
    return np.frombuffer(
        pattern_bytes(pattern, elem, tile_n, seed=seed, salt=salt,
                      value=value, params=params, label=label),
        dtype=np.uint8).reshape(tile_n, eb)


def _fast_legacy_chunks(pattern: str, elem: str, count: int, seed: int,
                        salt: int, value, tile_bytes: int, label: str,
                        params: Optional[dict] = None
                        ) -> Iterator[np.ndarray]:
    tile = _fast_tile(pattern, elem, count, seed, salt, value, tile_bytes,
                      label, params)
    if tile is None:
        yield np.frombuffer(pattern_bytes(pattern, elem, count, seed=seed,
                                          salt=salt, value=value,
                                          params=params, label=label),
                            dtype=np.uint8)
        return
    yield from _tile_roll_chunks(tile, count)


def _fast_quant_plan(q: dict, tile_bytes: int) -> dict:
    """Tile and rotations from the format's params only, so the codes and
    scales halves roll together and every group keeps its scale. ``gb`` 0
    means the layout has no whole-byte groups: neither half rotates them."""
    fmt, is_scales, cols = q["format"], q["scales"], q["cols"]
    if fmt == "e4m3":
        block, ncb = q["block"], q["ncb"]
        code_chunk = block * cols
        # a block-row shares one scale row, so rotating rows inside it is safe
        row_span = 1 if is_scales else block
        groups, group_ok = ncb, (cols % block == 0)
        gb = 1 if is_scales else block
    else:
        group, ngroups = q["group"], q["ngroups"]
        per_byte, sc = ROW_GROUP_FORMATS[fmt]
        code_chunk = ROW_CHUNK * (cols // per_byte)
        row_span = ROW_CHUNK
        groups, group_ok = ngroups, (group % per_byte == 0)
        gb = sc if is_scales else group // per_byte
    tiles = min(q["chunks"],
                max(1, -(-int(tile_bytes) // max(1, code_chunk))))
    return {"tiles": tiles, "row_span": row_span, "groups": groups,
            "gb": gb if group_ok else 0}


def _fast_roll(base: np.ndarray, nrows: int, chunk: int, fp: dict
               ) -> np.ndarray:
    """One repeated chunk, rotated by whole rows and scale groups."""
    out = base
    r = _fast_shift(chunk, fp["row_span"])
    if r:
        out = np.roll(out, r, axis=0)
    if fp["gb"]:
        g = _fast_shift(chunk, fp["groups"])
        if g:
            out = np.roll(out, g * fp["gb"], axis=1)
    return np.ascontiguousarray(out[:nrows]).reshape(-1)


def _chunk_rng(seed: int, pair: int, chunk: int):
    return np.random.default_rng([int(seed) & 0xFFFFFFFF,
                                  int(pair) & 0xFFFFFFFF, int(chunk)])


def _col_scale(exps: np.ndarray, width: int, cols: int) -> np.ndarray:
    """ue8m0 exponents -> the exact f32 multiplier 2^(127 - e) per column."""
    mul = np.exp2((127 - exps.astype(np.int64)).astype(np.float32))
    return np.repeat(mul, width)[:cols].astype(np.float32)


_UNIFORM_CHUNK_ELEMS = 1 << 20


def _quant_chunks(pattern: str, count: int, seed: int, salt: int,
                  params: Optional[dict], label: str,
                  fast: Optional[int] = None) -> Iterator[np.ndarray]:
    """The quantized fill's bytes, chunk by chunk. With ``fast`` (tile
    bytes) later chunks are rotations of the first."""
    q = quant_params(pattern, count, salt=salt, params=params, label=label)
    if not fast and pattern in ("e2m1_uniform", "q2_uniform", "ue8m0", "e4m3_uniform"):
        lo, hi = ((q["lo"], q["hi"] + 1) if pattern == "ue8m0"
                  else (0, 254) if pattern == "e4m3_uniform" else (0, 256))
        rng = np.random.default_rng((int(seed) & 0xFFFFFFFF) * 1000003 + int(salt))
        for offset in range(0, count, _UNIFORM_CHUNK_ELEMS):
            # Keep the historical int64 RNG draws and their order.
            values = rng.integers(lo, hi, size=min(_UNIFORM_CHUNK_ELEMS, count - offset))
            if pattern == "e4m3_uniform":
                values += values >= 127
            yield values.astype(np.uint8)
        return
    if pattern in ("e2m1_uniform", "q2_uniform"):
        yield from _fast_legacy_chunks("randbytes", "u8", count, seed,
                                       salt, 0, fast, label)
        return
    if pattern in ("e4m3_uniform", "ue8m0", "e5m2"):
        def _single(n):
            rng = np.random.default_rng((int(seed) & 0xFFFFFFFF) * 1000003
                                        + int(salt))
            if pattern == "e4m3_uniform":
                v = rng.integers(0, 254, size=n)
                # skip 0x7F; 0x80.. follow
                return (v + (v >= 127)).astype(np.uint8)
            if pattern == "ue8m0":
                return rng.integers(q["lo"], q["hi"] + 1,
                                    size=n).astype(np.uint8)
            e = rng.integers(q["lo"], q["hi"] + 1, size=n)
            m = rng.integers(0, 4, size=n)
            b = (e << 2) | m
            if q["signed"]:
                b = b | (rng.integers(0, 2, size=n) << 7)
            return b.astype(np.uint8)
        tile_n = max(1, int(fast)) if fast else count
        if tile_n >= count:
            yield _single(count)
            return
        yield from _tile_roll_chunks(_single(tile_n).reshape(tile_n, 1),
                                     count)
        return
    fmt, is_scales = q["format"], q["scales"]
    if fmt == "u4_awq":
        yield from _awq_chunks(q, seed)   # never fast (check_fast refuses)
        return
    std, cols, pair = q["std"], q["cols"], q["pair"]
    fp = _fast_quant_plan(q, fast) if fast else None
    tiles: list = []
    if fmt == "e4m3":
        block, ncb, nrb, rows = q["block"], q["ncb"], q["nrb"], q["rows"]
        for c in range(nrb):
            nrows = 1 if is_scales else min(block, rows - c * block)
            if fp is not None and c >= fp["tiles"]:
                yield _fast_roll(tiles[c % fp["tiles"]], nrows, c, fp)
                continue
            rng = _chunk_rng(seed, pair, c)
            exps = rng.integers(q["lo"], q["hi"] + 1, size=ncb)
            if is_scales:
                arr = exps.astype(np.uint8).reshape(1, ncb)
            else:
                z = rng.standard_normal(nrows * cols)
                x = (z * std).astype(np.float32).reshape(nrows, cols)
                x *= _col_scale(exps, block, cols)[None, :]
                arr = encode_e4m3(x).reshape(nrows, cols)
            if fp is not None:
                tiles.append(arr)
            yield arr.reshape(-1)
        return
    group, ngroups, rows = q["group"], q["ngroups"], q["rows"]
    for c in range(q["chunks"]):
        nrows = min(ROW_CHUNK, rows - c * ROW_CHUNK)
        if fp is not None and c >= fp["tiles"]:
            yield _fast_roll(tiles[c % fp["tiles"]], nrows, c, fp)
            continue
        rng = _chunk_rng(seed, pair, c)
        if fmt in ("nvfp4", "e4m3_f32"):
            # scales from the sample, both halves
            z = rng.standard_normal(nrows * cols)
            x = (z * std).astype(np.float32).reshape(nrows * ngroups, group)
            if fmt == "nvfp4":
                nib, sc = quantize_nvfp4(x, q["gs"])
                if is_scales:
                    arr = sc.astype(np.uint8).reshape(nrows, ngroups)
                else:
                    nib = nib.reshape(nrows, cols)
                    arr = (nib[:, 0::2] | (nib[:, 1::2] << np.uint8(4))) \
                        .astype(np.uint8)
            else:
                codes, sc = quantize_e4m3_f32(x)
                arr = (np.ascontiguousarray(sc, dtype="<f4")
                       .view(np.uint8).reshape(nrows, ngroups * 4)
                       if is_scales else codes.reshape(nrows, cols))
        elif fmt == "e2m1":
            exps = rng.integers(q["lo"], q["hi"] + 1, size=nrows * ngroups)
            if is_scales:
                arr = exps.astype(np.uint8).reshape(nrows, ngroups)
            else:
                z = rng.standard_normal(nrows * cols)
                x = (z * std).astype(np.float32).reshape(nrows * ngroups,
                                                         group)
                x *= _col_scale(exps, group, nrows * cols) \
                    .reshape(nrows * ngroups, group)
                nib = encode_e2m1(x).reshape(nrows, cols)
                arr = (nib[:, 0::2] | (nib[:, 1::2] << np.uint8(4))) \
                    .astype(np.uint8)
        else:
            z = rng.standard_normal(nrows * cols)
            x = (z * std).astype(np.float32).reshape(nrows * ngroups, group)
            codes, s1, s2 = quantize_q2(x)
            if is_scales:
                arr = np.stack((s1, s2), axis=-1).astype(np.uint8) \
                    .reshape(nrows, ngroups * 2)
            else:
                cd = codes.reshape(nrows, cols)
                arr = (cd[:, 0::4] | (cd[:, 1::4] << np.uint8(2))
                       | (cd[:, 2::4] << np.uint8(4))
                       | (cd[:, 3::4] << np.uint8(6))).astype(np.uint8)
        if fp is not None:
            tiles.append(arr)
        yield arr.reshape(-1)


# ---- mix fills -------------------------------------------------------------

def _mix_check(pattern: str, elem: str, params, label: str):
    """The full draw's element rules -> ``(std, mean)``."""
    if pattern == "rand" and not ELEMS[elem][1]:
        raise ValueError(
            f"seed pattern 'rand' is float only; got elem {elem!r} — for "
            "bounded random integers use 'randint' (or 'perm' for distinct "
            "ones).")
    if pattern == "randbytes" and elem not in ELEM_ONLY["randbytes"]:
        raise ValueError(
            f"seed pattern 'randbytes' is u8 only; got elem {elem!r} — a "
            "full-range byte pattern has no meaning in a wider element. Use "
            "'randn' for a numeric fill.")
    if pattern == "randn":
        return check_randn(elem, params, label) or (1.0, 0.0)
    if params:
        raise ValueError(f"{label}: pattern {pattern!r} takes no fill params "
                         f"(got {sorted(params)})")
    return 1.0, 0.0


def _writable_bytes(nbytes: int):
    """A new ``bytes`` and a writable view over it, so a multi-GiB fill is
    written once in place instead of copied by tobytes(). Never write through
    the view after handing out the bytes. ``(None, None)`` without the C API."""
    import ctypes
    try:
        api = ctypes.pythonapi
        mk = api.PyBytes_FromStringAndSize
        mk.restype = ctypes.py_object
        mk.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t]
        at = api.PyBytes_AsString
        at.restype = ctypes.c_void_p
        at.argtypes = [ctypes.py_object]
    except (AttributeError, ValueError):
        return None, None
    b = mk(None, nbytes)
    if nbytes == 0:
        return b, np.empty(0, np.uint8)
    arr = np.ctypeslib.as_array(
        (ctypes.c_uint8 * nbytes).from_address(at(b)))
    return b, arr


def _mix_bytes(pattern: str, elem: str, count: int, seed: int, salt: int,
               params, label: str) -> bytes:
    from . import seed_mix
    std, mean = _mix_check(pattern, elem, params, label)
    nbytes = count * ELEM_BYTES[elem]
    raw, arr = _writable_bytes(nbytes)
    store = ELEMS[elem][0]
    if raw is None:
        out = np.empty(count, store)
        seed_mix.mix_fill(out, pattern, elem, count, seed=seed, salt=salt,
                           std=std, mean=mean)
        return out.tobytes()
    seed_mix.mix_fill(arr.view(store), pattern, elem, count, seed=seed,
                       salt=salt, std=std, mean=mean)
    del arr
    return raw


def _mix_chunks(pattern: str, elem: str, count: int, seed: int, salt: int,
                params, label: str) -> Iterator[bytes]:
    from . import seed_mix
    std, mean = _mix_check(pattern, elem, params, label)
    store = ELEMS[elem][0]
    per = max(1, FAST_BLOCK_BYTES // ELEM_BYTES[elem])
    buf = np.empty(min(per, max(count, 1)), store)
    for lo in range(0, count, per):
        n = min(per, count - lo)
        seed_mix.mix_fill(buf[:n], pattern, elem, count, seed=seed,
                           salt=salt, std=std, mean=mean, lo=lo)
        yield buf[:n].tobytes()


def mix_randbytes_parts(count: int, *, seed: int = 0, salt: int = 0):
    """What the randbytes mix fill of ``count`` bytes is made of, for a GPU route (KernelBox's
    ``_seed_device``): ``(a, b, c, segments)``, the three cached read-only uint8 pools and one int64
    row per segment, ``(start, end, a offset, b offset, c offset, flip)``. Byte ``start + t`` is
    ``a[a offset + t] ^ b[b offset + t] ^ c[c offset + t] ^ flip``, flip being 0xFF where the
    segment complements A. None for at most seed_mix.MIX_DIRECT_MAX bytes, one iid draw."""
    from . import seed_mix
    if count <= seed_mix.MIX_DIRECT_MAX:
        return None
    pools = seed_mix._pools("randbytes", np.uint8, seed_mix._key("randbytes", seed, salt), 1.0)
    starts, a_off, b_off, c_off, h2 = seed_mix.segments(count, pools.keys)
    flip = (h2 & np.uint64(1)).astype(np.int64) * 0xFF
    return pools.a, pools.b, pools.c, np.stack(
        [starts[:-1], starts[1:], a_off, b_off, c_off, flip], axis=1)


def _quant_elem_check(pattern: str, elem: str) -> None:
    allowed = ELEM_ONLY[pattern]
    if elem not in allowed:
        raise ValueError(
            f"seed pattern {pattern!r} is {'/'.join(allowed)} only; got elem "
            f"{elem!r} — a quantized format has one storage element")


def iter_pattern_bytes(pattern: str, elem: str, count: int, *,
                       seed: int = 0, salt: int = 0, value=0,
                       params: Optional[dict] = None, fast=None, wrap=None,
                       label: str = "seed") -> Iterator[bytes]:
    """``pattern_bytes`` as chunks, so a multi-GiB fill can be hashed
    without holding it. It checks a recipe in ``pattern_bytes``' order: its
    first checks (``pattern_head``), then the quantized, randint, perm and
    offsets fills with their own params, then the fill params every other
    pattern refuses, then each fill's own rules. So the plan evaluator, which
    hashes this stream, refuses a recipe with two faults for the one the
    worker names (a stream that checked ``fast`` and ``wrap``
    before the pattern, or a mix fill's element rule before its params, would not)."""
    count, tile, period = pattern_head(pattern, elem, count, fast, wrap, label)
    if pattern in QUANT_PATTERNS:
        _quant_elem_check(pattern, elem)
        for arr in _quant_chunks(pattern, count, seed, salt, params, label,
                                 fast=tile):
            yield arr.tobytes()
        return
    if pattern == "randint":
        for arr in _randint_chunks(elem, count, seed, salt, params, label):
            yield arr.tobytes()
        return
    if pattern in ("perm", "offsets"):
        # expanded whole, as before: each checks its own params, as in pattern_bytes
        yield pattern_bytes(pattern, elem, count, seed=seed, salt=salt,
                            value=value, params=params, label=label)
        return
    if pattern == "randn":
        check_randn(elem, params, label)
    elif params:
        raise ValueError(f"{label}: pattern {pattern!r} takes no fill params "
                         f"(got {sorted(params)})")
    if period is not None:
        for arr in _wrap_chunks(pattern, elem, count, value, period, label):
            yield arr.tobytes()
        return
    if tile == FAST_MIX:
        yield from _mix_chunks(pattern, elem, count, seed, salt, params,
                               label)
        return
    if tile is not None:
        for arr in _fast_legacy_chunks(pattern, elem, count, seed, salt,
                                       value, tile, label, params or None):
            yield arr.tobytes()
        return
    if pattern == "bits":
        # a multi-GiB poison pool must not materialize
        word = bits_word(value, label)
        left = count * ELEM_BYTES[elem]
        while left > 0:
            n = min(left, BITS_CHUNK_BYTES)
            yield _bits_bytes(n, word)
            left -= n
        return
    if pattern in UNIFORM_PATTERNS and count > 0:
        # a multi-GiB constant must not materialize to be hashed: one element, repeated chunk by chunk.
        # An empty one takes the general path below, which narrows no element.
        word = pattern_bytes(pattern, elem, 1, seed=seed, salt=salt, value=value, label=label)
        if count * len(word) > MAX_EXPAND_BYTES:
            # the whole-buffer expansion cannot hold it either, so the stream refuses it too
            raise ValueError(f"{label}: pattern of {count * len(word)} "
                             f"bytes exceeds the {MAX_EXPAND_BYTES}-byte cap")
        block = _repeat_word(word, min(count, max(1, UNIFORM_CHUNK_BYTES // len(word))))
        left = count * len(word)
        while left > 0:
            n = min(left, len(block))
            yield block if n == len(block) else block[:n]
            left -= n
        return
    # randn's params forwarded, so the expander checks them again: a hashing
    # caller must never bless a recipe the expander refuses
    yield pattern_bytes(pattern, elem, count, seed=seed, salt=salt,
                        value=value, params=params, label=label)


def check_perm(elem: str, count: int, params: Optional[dict],
               label: str = "seed") -> tuple:
    """``(pool, group)`` without drawing; ``_perm_bytes`` runs this first so a
    check-only caller refuses in the generator's words."""
    np_store, is_float = ELEMS[elem]
    if is_float:
        raise ValueError(f"{label}: pattern 'perm' is integer only; got "
                         f"elem {elem!r} — an index has no float meaning")
    p = dict(params or {})
    unknown = sorted(set(p) - set(PERM_PARAM_KEYS))
    if unknown:
        raise ValueError(f"{label}: pattern 'perm' got unknown param(s) "
                         f"{unknown} (accepted: {list(PERM_PARAM_KEYS)})")
    if "pool" not in p:
        raise ValueError(f"{label}: pattern 'perm' needs 'pool' — the "
                         "size of the value range [0, pool)")
    pool = int(p["pool"])
    group = int(p.get("group", pool))
    if pool < 1 or not 1 <= group <= pool:
        raise ValueError(f"{label}: pattern 'perm' needs pool >= 1 and "
                         f"1 <= group <= pool (got pool={pool}, "
                         f"group={group})")
    if pool > PERM_POOL_MAX:
        raise ValueError(f"{label}: pattern 'perm' pool {pool} is over the "
                         f"cap of {PERM_POOL_MAX}: each group materializes a "
                         f"whole permutation of [0, pool), so this fill "
                         f"would allocate {pool * 8 >> 20} MiB no matter how "
                         f"small group ({group}) and count ({count}) are")
    if count % group != 0:
        raise ValueError(f"{label}: pattern 'perm' needs count to be a "
                         f"multiple of group (got count={count}, "
                         f"group={group})")
    if pool - 1 > np.iinfo(np_store).max:
        raise ValueError(f"{label}: pattern 'perm' pool {pool} does not "
                         f"fit elem {elem!r}")
    return pool, group


def check_randint(elem: str, count: int, params: Optional[dict],
                  label: str = "seed") -> tuple:
    """``(lo, hi)`` without drawing; ``_randint_chunks`` runs this first."""
    if elem not in ELEMS:
        raise ValueError(f"unknown elem {elem!r} (one of {sorted(ELEMS)})")
    p = dict(params or {})
    unknown = sorted(set(p) - set(RANDINT_PARAM_KEYS))
    if unknown:
        raise ValueError(f"{label}: pattern 'randint' got unknown param(s) "
                         f"{unknown} (accepted: {list(RANDINT_PARAM_KEYS)})")
    for k in RANDINT_PARAM_KEYS:
        v = p.get(k)
        if v is None:
            raise ValueError(f"{label}: pattern 'randint' needs 'lo' and 'hi' "
                             "— the INCLUSIVE integer range [lo, hi]")
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{label}: pattern 'randint' {k!r} must be an "
                             f"int (got {type(v).__name__} {v!r})")
    lo, hi = int(p["lo"]), int(p["hi"])
    if lo > hi:
        raise ValueError(f"{label}: pattern 'randint' needs lo <= hi (got "
                         f"lo={lo}, hi={hi})")
    # the draw is int64 and takes the exclusive end hi + 1
    if lo < -(1 << 63) or hi > (1 << 63) - 2:
        raise ValueError(f"{label}: pattern 'randint' range [{lo}, {hi}] "
                         "is past the int64 draw (-2^63 .. 2^63 - 2)")
    np_store, is_float = ELEMS[elem]
    if is_float:
        top = FLOAT_EXACT_INT[elem]
        if max(abs(lo), abs(hi)) > top:
            raise ValueError(f"{label}: pattern 'randint' range [{lo}, {hi}] "
                             f"is not exactly representable in {elem} — "
                             f"every integer in it must be, and {elem} holds "
                             f"all integers only up to +-{top}")
    else:
        info = np.iinfo(np_store)
        if lo < int(info.min) or hi > int(info.max):
            raise ValueError(f"{label}: pattern 'randint' range [{lo}, {hi}] "
                             f"does not fit elem {elem!r} ({int(info.min)}.."
                             f"{int(info.max)})")
    if int(count) < 0:
        raise ValueError("count must be >= 0")
    return lo, hi


def _randint_chunks(elem: str, count: int, seed: int, salt: int,
                    params: Optional[dict], label: str
                    ) -> Iterator[np.ndarray]:
    """``randint`` bytes in chunks; chunked draws are the same stream."""
    lo, hi = check_randint(elem, count, params, label)
    rng = np.random.default_rng((int(seed) & 0xFFFFFFFF) * 1000003
                                + int(salt))
    np_store = ELEMS[elem][0]
    for off in range(0, int(count), _UNIFORM_CHUNK_ELEMS):
        v = rng.integers(lo, hi + 1, size=min(_UNIFORM_CHUNK_ELEMS,
                                              int(count) - off))
        if elem == "bf16":
            out = bf16_bits_from_f32(v.astype(np.float32))
        else:
            out = v.astype(np_store)
        yield out.view(np.uint8).reshape(-1)


def check_offsets(elem: str, count: int, params: Optional[dict],
                  label: str = "seed") -> tuple:
    """``(total, parts)`` without building anything."""
    if elem not in ELEMS:
        raise ValueError(f"unknown elem {elem!r} (one of {sorted(ELEMS)})")
    if ELEMS[elem][1]:
        raise ValueError(f"{label}: pattern 'offsets' is integer only; got "
                         f"elem {elem!r} — an offset has no float meaning")
    p = dict(params or {})
    unknown = sorted(set(p) - set(OFFSETS_PARAM_KEYS))
    if unknown:
        raise ValueError(f"{label}: pattern 'offsets' got unknown param(s) "
                         f"{unknown} (accepted: {list(OFFSETS_PARAM_KEYS)})")
    total = p.get("total")
    if total is None:
        raise ValueError(f"{label}: pattern 'offsets' needs 'total' — the "
                         "item count the offsets split over count - 1 parts")
    if isinstance(total, bool) or not isinstance(total, (int, np.integer)) \
            or int(total) < 0:
        raise ValueError(f"{label}: pattern 'offsets' 'total' must be an "
                         f"int >= 0 (got {total!r})")
    total = int(total)
    count = int(count)
    if count < 2:
        raise ValueError(f"{label}: pattern 'offsets' needs count >= 2 "
                         f"(parts + 1 offsets; got count={count})")
    if total > int(np.iinfo(ELEMS[elem][0]).max):
        raise ValueError(f"{label}: pattern 'offsets' total {total} does "
                         f"not fit elem {elem!r}")
    return total, count - 1


def _offsets_bytes(elem: str, count: int, params: Optional[dict],
                   label: str) -> bytes:
    total, parts = check_offsets(elem, count, params, label)
    q, r = divmod(total, parts)
    # u64 totals past 2^63 need unsigned arithmetic; every term fits
    wide = np.uint64 if elem == "u64" else np.int64
    i = np.arange(count, dtype=wide)
    return (i * wide(q) + np.minimum(i, wide(r))).astype(
        ELEMS[elem][0]).tobytes()


def _perm_bytes(elem: str, count: int, seed: int, salt: int,
                params: Optional[dict], label: str) -> bytes:
    np_store = ELEMS[elem][0]
    pool, group = check_perm(elem, count, params, label)
    rng = np.random.default_rng((int(seed) & 0xFFFFFFFF) * 1000003
                                + int(salt))
    out = np.empty(count, dtype=np.int64)
    for g in range(count // group):
        out[g * group:(g + 1) * group] = rng.permutation(pool)[:group]
    return out.astype(np_store).tobytes()


def pattern_head(pattern: str, elem: str, count: int, fast=None, wrap=None,
                 label: str = "seed") -> tuple:
    """``pattern_bytes``' first checks, in its order: the elem, the pattern, the count, then a
    ``fast`` or ``wrap`` the pattern does not take -> ``(count, tile, period)``. ``pattern_bytes``
    and ``iter_pattern_bytes`` both run them first, so the worker's expansion and plan evaluation's
    stream refuse a recipe with two faults for the same one. KernelBox's device
    routes serve only their own patterns, and check the rest as ``expand`` does
    (``_seed_device._checked_args``)."""
    if elem not in ELEMS:
        raise ValueError(f"unknown elem {elem!r} (one of {sorted(ELEMS)})")
    if pattern not in PATTERNS:
        raise ValueError(f"unknown seed pattern {pattern!r} (one of {PATTERNS})")
    count = int(count)
    if count < 0:
        raise ValueError("count must be >= 0")
    return count, check_fast(pattern, fast, label), wrap_period(pattern, wrap, label)


def pattern_bytes(pattern: str, elem: str, count: int, *, seed: int = 0,
                  salt: int = 0, value=0, params: Optional[dict] = None,
                  fast=None, wrap=None, label: str = "seed") -> bytes:
    """The storage bytes of ``count`` elements of ``elem`` filled with
    ``pattern``. ``fast=None`` is the full draw. A KernelScope plan's randn,
    rand or randbytes fill usually resolves to ``fast="mix"``, so pass the
    resolved recipe's own ``fast`` to get its bytes."""
    count, tile, period = pattern_head(pattern, elem, count, fast, wrap, label)
    if pattern in AWQ_PATTERNS and not tile:
        # an AWQ triple shares one sample: draw it once, keep the siblings
        _quant_elem_check(pattern, elem)
        q = quant_params(pattern, count, salt=salt, params=params, label=label)
        key = ("u4_awq", int(seed) & 0xFFFFFFFF, q["pair"], q["cols"], q["group"],
               q["std"], q["frac"], q["k"])
        with _AWQ_LOCK:
            raw = _AWQ_SIBLINGS.pop((key, pattern), None)
        if raw is None:
            parts = awq_triple_bytes(key)
            raw = parts.pop(pattern)
            with _AWQ_LOCK:
                for part, b in parts.items():
                    _AWQ_SIBLINGS[(key, part)] = b
                while sum(len(b) for b in _AWQ_SIBLINGS.values()) > AWQ_SIBLING_BYTES:
                    _AWQ_SIBLINGS.pop(next(iter(_AWQ_SIBLINGS)))
        if len(raw) != count * ELEM_BYTES[elem]:
            raise ValueError(f"{label}: pattern {pattern!r} produced {len(raw)} "
                             f"bytes for a count of {count} {elem}")
        return raw
    if pattern in QUANT_PATTERNS:
        _quant_elem_check(pattern, elem)
        nbytes = count * ELEM_BYTES[elem]
        out = np.empty(nbytes, dtype=np.uint8)
        pos = 0
        for chunk in _quant_chunks(pattern, count, seed, salt, params,
                                   label, fast=tile):
            n = len(chunk)
            out[pos:pos + n] = chunk
            pos += n
        if pos != nbytes:
            raise ValueError(f"{label}: pattern {pattern!r} produced {pos} "
                             f"bytes for a count of {count} {elem}")
        return out.tobytes()
    if pattern == "perm":
        return _perm_bytes(elem, count, seed, salt, params, label)
    if pattern == "offsets":
        return _offsets_bytes(elem, count, params, label)
    if pattern == "randint":
        out = np.empty(count * ELEM_BYTES[elem], dtype=np.uint8)
        pos = 0
        for chunk in _randint_chunks(elem, count, seed, salt, params, label):
            out[pos:pos + len(chunk)] = chunk
            pos += len(chunk)
        return out.tobytes()
    affine = check_randn(elem, params, label) if pattern == "randn" else None
    if params and pattern != "randn":
        raise ValueError(f"{label}: pattern {pattern!r} takes no fill params "
                         f"(got {sorted(params)})")
    if tile == FAST_MIX:
        return _mix_bytes(pattern, elem, count, seed, salt, params, label)
    if period is not None and period < count:
        # one period repeated: a 1 GiB seq never builds a 2 GiB index array
        out = np.empty((count, ELEM_BYTES[elem]), dtype=np.uint8)
        _tile_fill(out, _period_tile(pattern, elem, period, value, period,
                                     label), rotate=False)
        return out.reshape(-1).tobytes()
    if tile is not None:
        # generate one tile and rotate the rest straight into the output
        t = _fast_tile(pattern, elem, count, seed, salt, value, tile, label,
                       params or None)
        if t is not None:
            out = np.empty((count, ELEM_BYTES[elem]), dtype=np.uint8)
            _tile_fill(out, t)
            return out.reshape(-1).tobytes()
    if pattern == "bits":
        return _bits_bytes(count * ELEM_BYTES[elem], bits_word(value, label))
    if pattern in UNIFORM_PATTERNS and count > 1:
        # one element through the same narrowing as every other, then its bytes repeated
        return _repeat_word(_value_bytes(pattern, elem, 1, seed, salt, value, period, affine), count)
    return _value_bytes(pattern, elem, count, seed, salt, value, period, affine)


def _value_bytes(pattern: str, elem: str, count: int, seed: int, salt: int, value,
                 period: Optional[int], affine: Optional[tuple]) -> bytes:
    """The storage bytes of ``count`` values of a legacy pattern, narrowed from the wide type each
    producer computed in."""
    np_store, is_float = ELEMS[elem]
    vals = _values(pattern, elem, count, seed, salt, value, period, affine)
    if elem == "bf16":
        return bf16_bits_from_f32(np.asarray(vals, np.float32)).tobytes()
    if is_float:
        return np.asarray(vals).astype(np_store).tobytes()
    if getattr(vals, "dtype", None) == np_store:
        # already storage width: an int64 round trip would double peak memory
        return vals.tobytes()
    # integers: wrap-around narrowing, like ctypes assignment
    return np.asarray(vals, np.int64).astype(np_store).tobytes()


def recipe_args(spec: dict, *, nbytes: Optional[int] = None,
                label: str = "seed") -> dict:
    """Validate a wire recipe's envelope before allocating or streaming it."""
    if not isinstance(spec, dict):
        raise ValueError(f"{label}: a pattern seed must be a dict")
    pattern = spec.get("pattern")
    elem = check_elem(spec.get("elem"), label=label)
    count = spec.get("count")
    if count is None:
        if nbytes is None:
            raise ValueError(f"{label}: pattern seed needs 'count'")
        if nbytes % ELEM_BYTES[elem]:
            raise ValueError(f"{label}: buffer is {nbytes} bytes, not a "
                             f"multiple of {elem}")
        count = nbytes // ELEM_BYTES[elem]
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"{label}: 'count' must be a non-negative int")
    for k in ("seed", "salt"):
        v = spec.get(k, 0)
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"{label}: {k!r} must be an int")
    # refuse before materializing: count=10**12 must not allocate
    if nbytes is not None and count * ELEM_BYTES[elem] != nbytes:
        raise ValueError(f"{label}: pattern expands to "
                         f"{count * ELEM_BYTES[elem]} bytes, the buffer is "
                         f"{nbytes}")
    if count * ELEM_BYTES[elem] > MAX_EXPAND_BYTES:
        raise ValueError(f"{label}: pattern of {count * ELEM_BYTES[elem]} "
                         f"bytes exceeds the {MAX_EXPAND_BYTES}-byte cap")
    # Params ride flat beside seed/salt and the legal set is per pattern, so
    # `pool` cannot ride a quantized recipe (nor `std` a perm). The set is
    # closed: a misspelt "pairr" must refuse, not default to other bytes.
    fill_keys = (PERM_PARAM_KEYS if pattern == "perm" else
                 RANDINT_PARAM_KEYS if pattern == "randint" else
                 RANDN_PARAM_KEYS if pattern == "randn" else
                 OFFSETS_PARAM_KEYS if pattern == "offsets" else
                 QUANT_PARAM_KEYS)
    known = {"pattern", "elem", "count", "seed", "salt", "value",
             "sha256", "digest", "fast", "wrap", *fill_keys}
    unknown = sorted(set(spec) - known)
    if unknown:
        raise ValueError(f"{label}: unknown recipe key(s) {unknown} — a "
                         f"{pattern!r} seed recipe takes {sorted(known)}")
    params = {k: spec[k] for k in fill_keys if k in spec}
    return dict(pattern=pattern, elem=elem, count=count,
                seed=int(spec.get("seed", 0)), salt=int(spec.get("salt", 0)),
                value=spec.get("value", 0), params=params or None,
                fast=spec.get("fast"), wrap=spec.get("wrap"), label=label)


def expand(spec: dict, *, nbytes: Optional[int] = None,
           label: str = "seed", echo: bool = False):
    """Expand a wire recipe, checking its exact size and optional digest."""
    alg = digest_alg(spec, label=label)
    raw = pattern_bytes(**recipe_args(spec, nbytes=nbytes, label=label))
    if nbytes is not None and len(raw) != nbytes:
        raise ValueError(f"{label}: pattern expands to {len(raw)} bytes, the "
                         f"buffer needs exactly {nbytes}")
    want = _digest.recipe_digest(spec)
    if want is None and not echo:
        return raw
    got = _digest.of_bytes(raw, alg)
    check_digest(spec, got, label=label)
    return (raw, pattern_echo(want, got)) if echo else raw


def pattern_echo(asked: Optional[str], got: str) -> dict:
    """The worker's echo: ``digest``, plus the old ``sha256`` key for a
    sha256 (what older clients read)."""
    echo = {"source": "pattern", "digest": got}
    hexd = _digest.sha256_hex(got)
    if hexd is not None:
        echo["sha256"] = hexd
    return echo


def check_digest(spec: dict, got: str, *, label: str = "seed") -> None:
    """Refuse bytes whose digest ``got`` is not the one ``spec`` asked for."""
    want = _digest.recipe_digest(spec)
    if want is None or got == want:
        return
    alg, got_hex = _digest.parse(got)
    want_hex = _digest.parse(want)[1]
    raise ValueError(
        f"{label}: the worker expanded pattern {spec.get('pattern')!r} "
        f"(seed {spec.get('seed', 0)}, salt {spec.get('salt', 0)}) to {alg} "
        f"{got_hex[:16]}…, the caller expected {want_hex[:16]}… — the caller "
        "hashed other bytes: most often a launch plan evaluated under "
        "older fill rules (its saved <plan>.resolved.json carries the old "
        "digest; re-evaluate the plan, stating 'salt' where its reference "
        "data needs one), else a caller whose generator differs from "
        f"this worker's (worker numpy {np.__version__}); refusing rather "
        "than running on different bytes")


def digest_alg(spec: dict, *, label: str = "seed") -> str:
    """The digest's algorithm, sha256 when it names none; refuses one this
    worker cannot check."""
    try:
        want = _digest.recipe_digest(spec)
    except ValueError as e:
        raise ValueError(f"{label}: {e}") from None
    alg = "sha256" if want is None else _digest.parse(want)[0]
    if alg not in _digest.available():
        raise ValueError(f"{label}: this worker cannot check a {alg} digest: "
                         f"{_digest.unavailable_words(alg)}; refusing rather "
                         "than running on unchecked bytes (a caller reads the "
                         "algorithms it checks from server_status "
                         "capabilities.run_cubin_seed_digests)")
    return alg


def recipe_digest_of(spec: dict, algs, *, nbytes: Optional[int] = None,
                     label: str = "seed") -> dict:
    """``{alg: digest}`` of the expansion for each of ``algs``, streamed. A
    caller holding a digest the worker cannot check sends another one."""
    args = recipe_args({k: v for k, v in spec.items()
                        if k not in ("digest", "sha256")},
                       nbytes=nbytes, label=label)
    hs = {a: _digest.hasher(a) for a in dict.fromkeys(algs)}
    size = 0
    for chunk in iter_pattern_bytes(**args):
        for h in hs.values():
            h.update(chunk)
        size += len(chunk)
    if nbytes is not None and size != nbytes:
        raise ValueError(f"{label}: pattern expands to {size} bytes, the "
                         f"buffer needs exactly {nbytes}")
    return {a: h.digest() for a, h in hs.items()}



# ---- the generator's identity: what a KernelBox device route is proven against --

#: values bound here that change at run time by design: a cache of a recipe's sibling bytes (each
#: entry immutable bytes). The generator token checks that each is still the same object, not what
#: it holds. seed_mix names its own.
_RUN_TIME_STATE = frozenset({"_AWQ_SIBLINGS"})
_SCALARS = (type(None), bool, int, float, complex, str, bytes)
#: the values whose contents can change in place: a token compares what they hold
_WATCHED = (dict, types.MappingProxyType, list, tuple, set, frozenset, bytearray, np.ndarray,
            types.FunctionType)
_EMPTY_CELL = object()
_MISSING = object()                            # a name a namespace no longer binds


def _frozen(value) -> bool:
    """Can nothing inside ``value`` change: a scalar or a class, or a tuple, frozenset or read-only
    mapping of such values?"""
    if isinstance(value, _SCALARS) or isinstance(value, type):
        return True
    if isinstance(value, (tuple, frozenset)):
        return all(_frozen(v) for v in value)
    if isinstance(value, types.MappingProxyType):
        return all(_frozen(v) for v in value.values())
    return False


def _cell(cell):
    try:
        return cell.cell_contents
    except ValueError:                                  # a cell not yet filled
        return _EMPTY_CELL


def _plain_number(dtype) -> bool:
    """Is ``dtype`` a plain built-in number type: one of numpy's own bool, integer, float or
    complex types, with no fields, no subarray shape and no metadata (titles come only with
    fields)? Nothing about such a dtype can change in place, so the token keeps it by reference.
    Any other can: a structured dtype's field names can be renamed in place, under a dtype that
    still compares equal, and its titles and metadata
    hold objects of their own."""
    return (issubclass(dtype.type, (np.bool_, np.number)) and dtype.type.__module__ == "numpy"
            and dtype.fields is None and dtype.subdtype is None and dtype.metadata is None)


class _UnwatchableArray(ValueError):
    """An array of a dtype the token does not watch (:func:`_plain_number`), met in a snapshot."""

    def __init__(self, dtype):
        super().__init__(f"an array of dtype {dtype!r}")
        self.dtype = dtype


def _snapshot(value, depth=0):
    """What ``value`` holds, spelled out so that two snapshots compare equal only while nothing in
    it changed: a container's items, an array's bytes with the dtype, shape and strides it reads
    them through (numpy lets a caller change those without writing a byte),
    a function's code, defaults, keyword defaults and closure. Any other object stands for itself
    (compared by identity, or by value when immutable). Six levels deep at most, so a closure that
    holds itself ends. An array whose dtype is not a plain built-in number type raises
    :class:`_UnwatchableArray`."""
    if isinstance(value, _SCALARS) or depth > 6:
        return value
    if isinstance(value, types.FunctionType):
        closure = value.__closure__
        return (value, value.__code__, _snapshot(value.__defaults__, depth + 1),
                _snapshot(value.__kwdefaults__, depth + 1),
                None if closure is None else tuple(_snapshot(_cell(c), depth + 1) for c in closure))
    if isinstance(value, np.ndarray):
        if not _plain_number(value.dtype):
            raise _UnwatchableArray(value.dtype)
        return (np.ndarray, value.dtype, value.shape, value.strides, value.tobytes())
    if isinstance(value, (dict, types.MappingProxyType)):
        return (dict,) + tuple((k, _snapshot(v, depth + 1)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return (type(value),) + tuple(_snapshot(v, depth + 1) for v in value)
    if isinstance(value, (set, frozenset)):
        return (frozenset, frozenset(value))
    if isinstance(value, bytearray):
        return (bytearray, bytes(value))
    return value


class GeneratorToken:
    """The generator that turns a recipe into bytes, as it stood when the token was taken: every
    value bound at module level in this module and in seed_mix (the functions, the classes, the
    tables and constants) and every attribute of their own classes, with what each holds that could
    change in place: a function's code, defaults, keyword defaults and closure contents (six levels
    deep), a container's items, and an array's bytes with its dtype, shape and strides. And
    seed_mix's C fill, which must be the one the process's first load returned (taking a token
    never loads it). :meth:`holds` says whether all of that still stands.

    KernelBox takes a token when it loads its device routes and turns every route and seed cache
    off once it no longer holds, so they assume the generator is fixed for the life of the process.
    The tables that never change at run time are read-only: mappings behind MappingProxyType and
    tuples, which a token compares as objects, and arrays over immutable bytes, whose bytes,
    dtype, shape and strides it compares.

    It watches only arrays of a plain built-in number type: bool, integer, float or complex, with
    no fields, subarray shape, titles or metadata. Any other dtype can change in place (a
    structured dtype's field names can be renamed under a dtype that still compares equal) or holds
    objects of its own, so neither keeping it nor copying it could be trusted.
    Taking a token refuses such an array with a ValueError that names
    where it is bound and its dtype, and KernelBox then turns every route and seed cache off for
    that process and logs why once, so no Run fails because of it. Neither module binds such an
    array today.

    What it guards, and what it does not. A token catches the generator changing the ways code
    changes in a running process: a reload, a rebound or patched function or method, a swapped
    ``__code__``, a changed constant, default or table, and another C fill. Deliberate tampering
    with private state inside the process is outside it: state more than six levels deep in a
    closure, state behind a bound method or any other object that stands for itself (one that is
    not a container, an array or a function, compared as itself), the dict under a read-only
    mapping, or the private records the token reads (seed_mix's ``_FIRST_FILL``). A plan cannot
    reach that state: a plan is data, and the kernels run in a separate process. Python code that
    runs in the worker process can, such as the test file a person hands KernelBox's iterate
    runtime, whose ``run()`` and ``kernel_mode()`` run in that process unless the session is
    isolated (``kernelbox._iter_runtime``). That code could as well patch hashlib or the echo
    itself, so state it changes there is that person's own deliberate tampering, which is outside
    the token. Code below these two modules (numpy, ctypes, the digests) is assumed fixed, and the
    caches each module fills at run time (``_RUN_TIME_STATE``) are compared as objects: their
    entries are bytes, or arrays over immutable bytes, computed from a recipe alone."""

    def __init__(self):
        from . import seed_mix
        self._seed_mix = seed_mix
        self._bound = []                                # (namespace, its names, their values then)
        self._watched = []                              # the values whose contents can change
        places = []                                     # where each of them is bound
        for module in (globals(), vars(seed_mix)):
            run_time = module.get("_RUN_TIME_STATE", frozenset())
            own = module.get("_FILL_STATE", frozenset())     # the C fill: checked on its own
            classes = [v for v in module.values()
                       if isinstance(v, type) and v.__module__ == module["__name__"]]
            # A module's own dunders (__builtins__, and __warningregistry__, which grows with each
            # new warning) make no bytes, so only their bindings are compared.
            skipped = run_time | {k for k in module if k.startswith("__")}
            spaces = [(module, module["__name__"])]
            spaces += [(vars(c), f"{module['__name__']}.{c.__name__}") for c in classes]
            for space, where in spaces:
                names = [k for k in space if not (space is module and k in own)]
                self._bound.append((space, names, [space[k] for k in names]))
                for k in names:
                    if (isinstance(space[k], _WATCHED) and not _frozen(space[k])
                            and not (space is module and k in skipped)):
                        self._watched.append(space[k])
                        places.append(f"{where}.{k}")
        self._contents = []
        for place, value in zip(places, self._watched):
            try:
                self._contents.append(_snapshot(value))
            except _UnwatchableArray as e:
                raise ValueError(
                    f"the seed generator token cannot watch {place}: it is or holds an array of "
                    f"dtype {e.dtype!r}, and the token watches only arrays of a plain built-in "
                    "number type (bool, integer, float or complex, with no fields, subarray shape, "
                    "titles or metadata), whose dtype cannot change in place") from None

    def _fill_holds(self) -> bool:
        """Is seed_mix's C fill the one the process's first load returned? Taking a token never
        loads it (that would cost every worker some 70 ms at import, mix fills or
        not), so until that load no fill may be bound, and after it ``_LIB`` must be the fill
        seed_mix recorded then (a token that took whatever ``_LIB`` held at
        its next look would take a fill swapped in after the load as the proven one). It reads both under
        the lock the load publishes them under (else a check from another thread
        between the two would answer "changed"), so a check during the first load waits for it. It
        takes that lock through ``seed_mix._lib_lock()``, so a check in a forked child never waits
        on a lock the parent's thread held."""
        sm = self._seed_mix
        with sm._lib_lock():
            first, fill = sm._FIRST_FILL, sm._LIB
        return fill is None if first is None else fill is first[0]

    def _held(self) -> list:
        return [_snapshot(v) for v in self._watched]

    def holds(self) -> bool:
        """Is every object the token names still in place, holding what it held? Names a namespace
        gained later are not compared (Python adds ``__warningregistry__`` to a module that
        warned), and a value counts as the same when it is equal, as an identical object always
        is."""
        try:
            for space, names, values in self._bound:
                if [space.get(k, _MISSING) for k in names] != values:
                    return False
            return self._fill_holds() and self._held() == self._contents
        except ValueError:                              # an array compared by ==: no truth value
            return False


def generator_token() -> GeneratorToken:
    """The generator as it stands now (:class:`GeneratorToken`)."""
    return GeneratorToken()
