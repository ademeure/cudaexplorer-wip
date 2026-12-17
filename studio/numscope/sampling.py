"""Input sampling across the whole float range, recorded in a SampleSpec so every aggregate
is stated as a function of its distribution and error can be plotted against input. The
broad-spectrum sampler spans subnormals to overflow in both signs and appends IEEE
special values, so over/underflow and NaN are always exercised.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from numscope.metrics import dtype_params, round_to_dtype


@dataclass
class SampleSpec:
    """A record of how a sample was drawn — embedded in reports so the input
    distribution is never implicit."""

    kind: str
    dtype: str
    n: int
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "dtype": self.dtype, "n": self.n, **self.detail}


def special_values(dtype: Any, *, signed: bool = True, with_nonfinite: bool = True) -> np.ndarray:
    """The canonical IEEE-754 special / boundary values for ``dtype`` (float64)."""
    p = dtype_params(dtype)
    vals = [
        0.0,
        p.smallest_subnormal,
        p.smallest_subnormal * 2,
        p.smallest_normal,
        p.smallest_normal * (1 + 2.0**-p.mantissa_bits),  # just above the subnormal/normal seam
        2.0**-p.mantissa_bits,  # ~ machine epsilon scale
        0.5,
        1.0,
        1.0 + 2.0**-p.mantissa_bits,  # 1 + eps
        2.0,
        math.e,
        math.pi,
        p.max_finite,
        p.max_finite / 2,
    ]
    arr = np.array(vals, dtype=np.float64)
    if signed:
        arr = np.concatenate([arr, -arr, np.array([-0.0])])
    if with_nonfinite:
        nf = [math.inf, math.nan] + ([-math.inf] if signed else [])
        arr = np.concatenate([arr, np.array(nf, dtype=np.float64)])
    # round finite entries onto the dtype grid (they mostly already are)
    finite = np.isfinite(arr)
    arr[finite] = round_to_dtype(arr[finite], dtype)
    return arr


def broad_spectrum(
    dtype: Any,
    n: int = 4000,
    *,
    signed: bool = True,
    include_special: bool = True,
    min_exp: int | None = None,
    max_exp: int | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, SampleSpec]:
    """Log-uniform magnitudes from subnormal to the overflow boundary, both signs, rounded
    to the dtype grid, plus special values -> (values_float64, spec). Values are exact
    dtype inputs kept as float64 for a full-precision golden. Special values are always
    appended, so tiny n can be exceeded; spec.n is the true size.
    """
    p = dtype_params(dtype)
    if min_exp is None:
        min_exp = p.emin_normal - p.mantissa_bits  # reach into the subnormals
    if max_exp is None:
        max_exp = int(math.floor(math.log2(p.max_finite)))  # top finite binade

    rng = np.random.default_rng(seed)
    specials = special_values(dtype, signed=signed) if include_special else np.empty(0)
    n_rand = max(n - specials.size, 0)

    exps = rng.uniform(float(min_exp), float(max_exp), n_rand)
    mags = np.exp2(exps)
    if signed:
        mags = mags * rng.choice(np.array([-1.0, 1.0]), n_rand)
    vals = round_to_dtype(mags, dtype)

    out = np.concatenate([vals, specials]) if specials.size else vals
    spec = SampleSpec(
        kind="broad_spectrum",
        dtype=p.name,
        n=int(out.size),
        detail={
            "min_exp": int(min_exp),
            "max_exp": int(max_exp),
            "signed": bool(signed),
            "include_special": bool(include_special),
            "n_special": int(specials.size),
            "seed": int(seed),
            "note": "log-uniform |x| over [2^min_exp, 2^max_exp], rounded to dtype grid",
        },
    )
    return out, spec


def linear_range(lo: float, hi: float, n: int, dtype: Any) -> tuple[np.ndarray, SampleSpec]:
    """Evenly spaced inputs over ``[lo, hi]`` rounded onto the dtype grid."""
    p = dtype_params(dtype)
    vals = round_to_dtype(np.linspace(lo, hi, n), dtype)
    return vals, SampleSpec("linear_range", p.name, int(vals.size), {"lo": lo, "hi": hi})


def near_value(
    center: float, n: int, dtype: Any, *, width_ulp: float = 64.0
) -> tuple[np.ndarray, SampleSpec]:
    """Cluster ``n`` samples within ``±width_ulp`` ULPs of ``center`` — for
    zooming in on a critical point (e.g. an overflow threshold)."""
    from numscope.metrics import ulp_size

    p = dtype_params(dtype)
    u = float(ulp_size(np.array([center]), dtype)[0])
    vals = round_to_dtype(np.linspace(center - width_ulp * u, center + width_ulp * u, n), dtype)
    return vals, SampleSpec(
        "near_value", p.name, int(vals.size), {"center": center, "width_ulp": width_ulp}
    )


# Per-op trouble spots worth oversampling, as functions of the dtype params.
def critical_points(name: str, dtype: Any) -> list[float]:
    """Known numerically-sensitive input values for op ``name`` in ``dtype``
    (overflow thresholds, poles, branch boundaries). Empty if none are known."""
    p = dtype_params(dtype)
    ln2 = math.log(2.0)
    # exp overflows once x*log2(e) exceeds the max exponent.
    exp_overflow = (math.log2(p.max_finite)) * ln2  # ln(max_finite)
    exp_underflow = (p.emin_normal - p.mantissa_bits) * ln2  # ln(smallest subnormal)

    table: dict[str, list[float]] = {
        "exp": [exp_overflow, exp_underflow, 0.0, 1.0, -1.0, 88.0, -88.0],
        "expm1": [0.0, exp_overflow, -1.0, 1e-8, -1e-8],
        "log": [0.0, 1.0, p.smallest_subnormal, p.smallest_normal, p.max_finite],
        "log1p": [0.0, -1.0, 1e-8, -1e-8, math.e - 1],
        "log2": [0.0, 1.0, 2.0, 0.5],
        "log10": [0.0, 1.0, 10.0, 0.1],
        "sqrt": [0.0, p.smallest_subnormal, 1.0, p.max_finite],
        "rsqrt": [0.0, p.smallest_subnormal, 1.0, p.max_finite],
        "reciprocal": [0.0, p.smallest_subnormal, 1.0, p.max_finite],
        "sigmoid": [0.0, exp_overflow, -exp_overflow, 30.0, -30.0],
        "silu": [0.0, exp_overflow, -exp_overflow, 30.0, -30.0],
        "softplus": [0.0, exp_overflow, -exp_overflow, 20.0, -20.0],
        "tanh": [0.0, 10.0, -10.0, 1e-8],
        "gelu": [0.0, 5.0, -5.0, 10.0, -10.0],
        "gelu_tanh": [0.0, 5.0, -5.0, 10.0, -10.0],
        "erf": [0.0, 5.0, -5.0],
        "sin": [0.0, math.pi, math.pi / 2, 1e6, -1e6],  # large-arg range reduction
        "cos": [0.0, math.pi, math.pi / 2, 1e6, -1e6],
        "tan": [0.0, math.pi / 2, -math.pi / 2],
        "asin": [-1.0, 1.0, 0.0],
        "acos": [-1.0, 1.0, 0.0],
        "atanh": [-1.0, 1.0, 0.0],
    }
    pts = table.get(name, [])
    return [float(v) for v in pts if math.isfinite(v)]
