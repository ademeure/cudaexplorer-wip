"""Per-buffer spec-string grammar for ``dev()`` and ``kbox run``, and the dtype map; touches no
GPU state."""
from __future__ import annotations

import torch

# the count parser is torch-free, so the MCP router sizes specs with it at submit
from ._spec_bytes import _MAX_N_VALUE, _check_n_value, _parse_n_value  # noqa: F401  (re-exported)


_DTYPE_MAP = {
    "float32": torch.float32, "float": torch.float32, "f32": torch.float32,
    "float64": torch.float64, "double": torch.float64, "f64": torch.float64,
    "float16": torch.float16, "half": torch.float16, "f16": torch.float16,
    "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
    "int8": torch.int8, "i8": torch.int8,
    "int16": torch.int16, "i16": torch.int16,
    "int32": torch.int32, "int": torch.int32, "i32": torch.int32,
    "int64": torch.int64, "long": torch.int64, "i64": torch.int64,
    "uint8": torch.uint8, "u8": torch.uint8,
    "uint32": torch.int32,
    "bool": torch.bool,
}


def _resolve_dtype(dtype):
    if dtype is None:
        return torch.float32
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        if dtype in _DTYPE_MAP:
            return _DTYPE_MAP[dtype]
        raise ValueError(
            f"Unknown dtype '{dtype}'. "
            f"Valid: {', '.join(_DTYPE_MAP)}")
    return dtype


def _parse_spec_string(spec_str, default_dtype, default_n):
    """``'randn;dtype=float16;n=2048'`` -> (spec, dtype, n), defaults filling what is absent:
    ``"rand:0:1;dtype=float;n=4k"`` -> ``("rand:0:1", float32, 4096)``."""
    parts = spec_str.split(";")
    spec = parts[0]
    buf_dtype = default_dtype
    buf_n = default_n
    for part in parts[1:]:
        part = part.strip()
        if part.startswith("dtype="):
            buf_dtype = _resolve_dtype(part[6:])
        elif part.startswith("n="):
            buf_n = _parse_n_value(part[2:])
    return spec, buf_dtype, buf_n


def _parse_output_spec(spec_str, default_dtype, default_n, context=None):
    """An output spec -> (dtype, n): ``"float32"``, ``"float16;n=1"``, ``"int32;n=4k"``."""
    parts = spec_str.split(";")
    dtype_str = parts[0].strip()
    dt = _resolve_dtype(dtype_str) if dtype_str else default_dtype
    on = default_n
    for part in parts[1:]:
        part = part.strip()
        if part.startswith("n="):
            raw_n = part[2:]
            try:
                on = _parse_n_value(raw_n)
            except ValueError:
                if context is None:
                    raise
                from .safe_eval import safe_eval_int
                # An expression is another way to write the count, not a way around the cap.
                on = _check_n_value(safe_eval_int(raw_n, context), raw_n,
                                    where="_parse_output_spec")
    return dt, on
