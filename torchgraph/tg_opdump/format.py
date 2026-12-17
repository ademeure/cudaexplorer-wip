"""The torchgraph op-dump format: its id, the storage encodings, and the one
decode of a stored tensor.

numpy only. ``decode`` turns a stored array plus its dataset attributes into
the tensor's values and its true dtype name. It is the only place that knows
what a ``stored_as`` spelling means; every reader (torch_graph, kernelbox,
kernelscope, numscope) goes through it or through ``read.to_torch``.

A dataset records its storage in two attributes: ``torch_dtype`` (the true
dtype, e.g. ``"torch.bfloat16"``) and ``stored_as`` (how the values were
stored; absent means ``native``). The spellings are the closed vocabulary
below; ``encoding()`` maps each to a short canonical name and raises
``UnknownEncoding`` for anything else, so a new spelling can never be read
as something it is not.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

FORMAT = "torchgraph-opdump@2"
FORMAT_V1 = "torchgraph-opdump@1"   # no _meta.format: replay_script attributes

__all__ = ["FORMAT", "FORMAT_V1", "ENCODINGS", "UnknownEncoding", "attr_str",
           "encoding", "true_dtype", "decode", "fp8_table", "ITEMSIZE"]


class UnknownEncoding(ValueError):
    """A ``stored_as`` spelling outside the closed vocabulary."""


# stored_as spelling -> (encoding, the true dtype it implies or None).
# Value encodings store the tensor's values (exactly, or rounded when the
# name says lossy/rounded); raw_u8 encodings store the tensor's bytes.
ENCODINGS: dict[str, tuple[str, str | None]] = {
    "native": ("native", None),
    "float32_from_bfloat16": ("f32_from_bf16", "bfloat16"),
    "float32_from_float16": ("f32_from_f16", "float16"),
    "float16_from_bfloat16": ("f16_from_bf16", "bfloat16"),
    "float16_lossy_from_bfloat16": ("f16_lossy_from_bf16", "bfloat16"),
    "float16_lossy_from_float32": ("f16_lossy_from_f32", "float32"),
    "float32_rounded_bf16": ("f32_rounded_bf16", "float32"),
    "raw_uint8_from_float8_e4m3fn": ("raw_u8_e4m3fn", "float8_e4m3fn"),
    "raw_uint8_from_float8_e5m2": ("raw_u8_e5m2", "float8_e5m2"),
    "raw_uint8_from_float8_e8m0fnu": ("raw_u8_e8m0fnu", "float8_e8m0fnu"),
    "raw_uint8_from_float8_e4m3fnuz": ("raw_u8_e4m3fnuz", "float8_e4m3fnuz"),
    "raw_uint8_from_float8_e5m2fnuz": ("raw_u8_e5m2fnuz", "float8_e5m2fnuz"),
    "raw_uint8_from_int8": ("raw_u8_int8", "int8"),
    "raw_uint8_from_uint8": ("raw_u8_uint8", "uint8"),
    "raw_uint8_from_bool": ("raw_u8_bool", "bool"),
    # v1-only spellings: the v1 writer's catch-all stored these dtypes as
    # float32 values (exact for uint16). The v2 writer stores them natively.
    "float32_from_uint16": ("f32_from_u16", "uint16"),
    "float32_from_uint32": ("f32_from_u32", "uint32"),
    "float32_from_uint64": ("f32_from_u64", "uint64"),
}
_RAW_PREFIX = "raw_uint8_from_"

# Bytes per element of every true dtype a reader can meet.
ITEMSIZE = {
    "float64": 8, "float32": 4, "float16": 2, "bfloat16": 2,
    "float8_e4m3fn": 1, "float8_e5m2": 1, "float8_e8m0fnu": 1,
    "float8_e4m3fnuz": 1, "float8_e5m2fnuz": 1,
    "int64": 8, "int32": 4, "int16": 2, "int8": 1,
    "uint64": 8, "uint32": 4, "uint16": 2, "uint8": 1, "bool": 1,
    "complex128": 16, "complex64": 8,
}

# True dtypes numpy can hold; the rest (bf16, fp8) decode to float32 values.
_NUMPY_DTYPES = {"float64", "float32", "float16", "int64", "int32", "int16",
                 "int8", "uint64", "uint32", "uint16", "uint8", "bool",
                 "complex128", "complex64"}


def attr_str(v: Any) -> str:
    """An HDF5 string attribute as ``str`` (h5py may hand back bytes)."""
    if isinstance(v, bytes):
        return v.decode("utf-8")
    if isinstance(v, np.ndarray) and v.shape == ():
        return attr_str(v.item())
    return "" if v is None else str(v)


def _dtype_name(s: str) -> str:
    return s[len("torch."):] if s.startswith("torch.") else s


def encoding(attrs: Mapping[str, Any]) -> str:
    """The canonical encoding name of a dataset, from its ``stored_as``."""
    spelling = attr_str(attrs.get("stored_as", "")) or "native"
    known = ENCODINGS.get(spelling)
    if known is not None:
        return known[0]
    # The raw bytes of any other 1-byte dtype (e.g. a float4 pack): its
    # meaning is unambiguous, so it stays readable as bytes (read.to_torch
    # views them); decode() refuses it unless numpy holds the dtype.
    rest = spelling[len(_RAW_PREFIX):]
    if spelling.startswith(_RAW_PREFIX) and rest.isidentifier():
        return "raw_u8_" + rest.replace("float8_", "", 1)
    raise UnknownEncoding(
            f"stored_as={spelling!r} is not a torchgraph-opdump encoding "
            f"(known: {sorted(ENCODINGS)})") from None


def true_dtype(attrs: Mapping[str, Any], storage_dtype: Any) -> str:
    """The tensor's true dtype name (``"bfloat16"``, ``"float32"``, ...).

    ``torch_dtype`` names it when present (op dumps and kbox-flat files both
    set it); otherwise the dtype ``stored_as`` implies, else the stored
    numpy dtype. A ``torch_dtype`` that disagrees with the dtype
    ``stored_as`` implies is refused: the two readings give different
    values (raw fp8 bytes read as e4m3fn or as e5m2), and the writer never
    writes such a pair."""
    td = attr_str(attrs.get("torch_dtype", ""))
    spelling = attr_str(attrs.get("stored_as", "")) or "native"
    implied = ENCODINGS.get(spelling, (None, None))[1]
    if implied is None and spelling.startswith(_RAW_PREFIX):
        implied = spelling[len(_RAW_PREFIX):]
    if td:
        td = _dtype_name(td)
        if implied is not None and td != implied:
            raise UnknownEncoding(
                f"stored_as={spelling!r} implies {implied}, but torch_dtype "
                f"says {td}: conflicting metadata, refusing to guess")
        return td
    return implied or str(np.dtype(storage_dtype))


# -- fp8 lookup tables ---------------------------------------------------------

def _minifloat(ebits: int, mbits: int, bias: int, *, fn: bool,
               uz: bool) -> np.ndarray:
    """All 256 values of an 8-bit float with a sign bit.

    ``fn``: no infinities; the all-ones exponent is still a normal binade
    except for the all-ones mantissa, which is NaN (e4m3fn). ``uz``:
    "unsigned zero", the -0 code 0x80 is the only NaN (the fnuz formats).
    Otherwise IEEE-like: the all-ones exponent is inf (mantissa 0) or NaN."""
    codes = np.arange(256, dtype=np.int64)
    sign = np.where(codes >> 7, -1.0, 1.0)
    e = (codes >> mbits) & ((1 << ebits) - 1)
    m = (codes & ((1 << mbits) - 1)).astype(np.float64)
    frac = m / (1 << mbits)
    val = np.where(e == 0, frac * 2.0 ** (1 - bias),
                   (1.0 + frac) * 2.0 ** (e - bias))
    val = sign * val
    emax = (1 << ebits) - 1
    mmax = (1 << mbits) - 1
    if uz:
        val[0x80] = np.nan
    elif fn:
        val[(e == emax) & (m == mmax)] = np.nan
    else:
        val[(e == emax) & (m == 0)] = sign[(e == emax) & (m == 0)] * np.inf
        val[(e == emax) & (m != 0)] = np.nan
    return val.astype(np.float32)


def _e8m0() -> np.ndarray:
    """float8_e8m0fnu: exponent only, 2**(code - 127); code 255 is NaN."""
    codes = np.arange(256, dtype=np.float64)
    val = np.exp2(codes - 127.0)
    val[255] = np.nan
    return val.astype(np.float32)


_FP8_BUILDERS = {
    "float8_e4m3fn": lambda: _minifloat(4, 3, 7, fn=True, uz=False),
    "float8_e5m2": lambda: _minifloat(5, 2, 15, fn=False, uz=False),
    "float8_e4m3fnuz": lambda: _minifloat(4, 3, 8, fn=True, uz=True),
    "float8_e5m2fnuz": lambda: _minifloat(5, 2, 16, fn=True, uz=True),
    "float8_e8m0fnu": _e8m0,
}
_FP8_TABLES: dict[str, np.ndarray] = {}


def fp8_table(dtype: str) -> np.ndarray:
    """The 256-entry float32 value table of one fp8 dtype (read-only)."""
    t = _FP8_TABLES.get(dtype)
    if t is None:
        t = _FP8_BUILDERS[dtype]()
        t.setflags(write=False)
        _FP8_TABLES[dtype] = t
    return t


# -- the one decode --------------------------------------------------------------

def decode(stored: Any, attrs: Mapping[str, Any]) -> tuple[np.ndarray, str]:
    """-> (values, true dtype name) of one stored dataset.

    ``values`` holds the tensor's values in the true dtype when numpy has
    it, and in float32 otherwise (bfloat16, the fp8 formats); every value is
    exact. Lossy encodings (``f16_lossy_*``, ``f32_rounded_bf16``) give the
    stored, rounded values, since those are all the file holds. The function
    is elementwise, so a chunk of a dataset decodes the same as the whole."""
    arr = np.asarray(stored)
    enc = encoding(attrs)
    true = true_dtype(attrs, arr.dtype)
    if enc.startswith("raw_u8_"):
        if arr.dtype != np.uint8:
            raise UnknownEncoding(
                f"{enc} needs uint8 storage, found {arr.dtype}")
        if true in _FP8_BUILDERS:
            return fp8_table(true)[arr], true
        if true in _NUMPY_DTYPES and ITEMSIZE[true] == 1:
            return arr.view(np.dtype(true)), true
        raise UnknownEncoding(
            f"no numpy decode for the raw bytes of {true!r}; "
            "tg_opdump.to_torch can still view them")
    if true in _NUMPY_DTYPES:
        return (arr if arr.dtype == np.dtype(true)
                else arr.astype(np.dtype(true))), true
    if true == "bfloat16" or true in _FP8_BUILDERS:
        return (arr if arr.dtype == np.float32
                else arr.astype(np.float32)), true
    raise UnknownEncoding(
        f"cannot decode true dtype {true!r} stored as {arr.dtype} ({enc})")
