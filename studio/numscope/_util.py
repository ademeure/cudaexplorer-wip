"""Tiny shared helpers (dependency-free) used across numscope modules."""

from __future__ import annotations

import math
from typing import Any


def json_value(x: Any) -> Any:
    """JSON-friendly scalar: NaN -> "nan", ±inf -> "inf"/"-inf", else float."""
    v = float(x)
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return v


def finite_or_none(x: Any) -> float | None:
    """Plot-friendly scalar: finite float, or None for NaN/±inf (so a renderer
    can skip undefined points)."""
    v = float(x)
    return None if (math.isnan(v) or math.isinf(v)) else v


def fmt_scalar(v: Any) -> str:
    """Compact human/LLM-readable scalar for diagnosis text. Accepts an
    already-stringified "nan"/"inf", None, or a number."""
    if isinstance(v, str):
        return v
    if v is None:
        return "—"
    if v == 0:
        return "0"
    a = abs(v)
    return f"{v:.3e}" if (a >= 1e4 or a < 1e-3) else f"{v:.4g}"
