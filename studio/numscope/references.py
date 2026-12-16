"""Two references for two accuracy questions. Fidelity to ideal math: golden() evaluates in
arbitrary precision via mpmath and rounds to float64 (an fp64 library result carries up
to ~1 ULP of its own error). Excess error beyond rounding: dtype_reference() is the
correctly rounded result in the candidate's dtype, so a bf16 kernel matching it sits at
the dtype floor. mpmath is imported lazily, only for golden().
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from numscope.metrics import round_to_dtype, to_float64


# Op name -> callable(mp, mpf) -> mpf/mpc, built
# lazily so importing numscope never imports mpmath.
def _build_mpmath_funcs() -> dict[str, Callable[[Any, Any], Any]]:
    funcs: dict[str, Callable[[Any, Any], Any]] = {
        # exponential / logarithmic
        "exp": lambda m, x: m.e**x,
        "exp2": lambda m, x: m.mpf(2) ** x,
        "expm1": lambda m, x: m.expm1(x),
        "log": lambda m, x: m.log(x),
        "ln": lambda m, x: m.log(x),
        "log2": lambda m, x: m.log(x, 2),
        "log10": lambda m, x: m.log10(x),
        "log1p": lambda m, x: m.log1p(x),
        # powers / roots
        "sqrt": lambda m, x: m.sqrt(x),
        "rsqrt": lambda m, x: 1 / m.sqrt(x),
        # mpmath.cbrt takes the principal complex root of
        # negatives; kernels use the real, sign-preserving one.
        "cbrt": lambda m, x: m.sign(x) * m.root(abs(x), 3),
        "square": lambda m, x: x * x,
        "reciprocal": lambda m, x: 1 / x,
        # trig
        "sin": lambda m, x: m.sin(x),
        "cos": lambda m, x: m.cos(x),
        "tan": lambda m, x: m.tan(x),
        "asin": lambda m, x: m.asin(x),
        "acos": lambda m, x: m.acos(x),
        "atan": lambda m, x: m.atan(x),
        # hyperbolic
        "sinh": lambda m, x: m.sinh(x),
        "cosh": lambda m, x: m.cosh(x),
        "tanh": lambda m, x: m.tanh(x),
        "asinh": lambda m, x: m.asinh(x),
        "acosh": lambda m, x: m.acosh(x),
        "atanh": lambda m, x: m.atanh(x),
        # special / activations
        "erf": lambda m, x: m.erf(x),
        "erfc": lambda m, x: m.erfc(x),
        "sigmoid": lambda m, x: 1 / (1 + m.e ** (-x)),
        "silu": lambda m, x: x / (1 + m.e ** (-x)),
        "softplus": lambda m, x: m.log1p(m.e**x),
        # exact (erf-based) GELU
        "gelu": lambda m, x: x * (1 + m.erf(x / m.sqrt(2))) / 2,
        # tanh-approx GELU, to measure the approximation against exact gelu.
        "gelu_tanh": lambda m, x: 0.5
        * x
        * (1 + m.tanh(m.sqrt(2 / m.pi) * (x + 0.044715 * x**3))),
        # plain
        "abs": lambda m, x: abs(x),
        "neg": lambda m, x: -x,
    }
    return funcs


_MPMATH_CACHE: dict[str, Callable[[Any, Any], Any]] | None = None


def _mpmath_funcs() -> dict[str, Callable[[Any, Any], Any]]:
    global _MPMATH_CACHE
    if _MPMATH_CACHE is None:
        _MPMATH_CACHE = _build_mpmath_funcs()
    return _MPMATH_CACHE


class _LazyFuncNames:
    """Set-like view of golden names that imports mpmath
    only when iterated or tested (MPMATH_FUNCS).
    """

    # Kept in sync with _build_mpmath_funcs() so asking for a name does not import mpmath.
    _NAMES = frozenset(
        {
            "exp", "exp2", "expm1", "log", "ln", "log2", "log10", "log1p",
            "sqrt", "rsqrt", "cbrt", "square", "reciprocal",
            "sin", "cos", "tan", "asin", "acos", "atan",
            "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
            "erf", "erfc", "sigmoid", "silu", "softplus", "gelu", "gelu_tanh",
            "abs", "neg",
        }
    )

    def __contains__(self, name: object) -> bool:
        return name in self._NAMES

    def __iter__(self):
        return iter(sorted(self._NAMES))

    def __len__(self) -> int:
        return len(self._NAMES)

    def __repr__(self) -> str:
        return f"MPMATH_FUNCS({sorted(self._NAMES)})"


MPMATH_FUNCS = _LazyFuncNames()


def has_golden(name: str) -> bool:
    """True if a true (mpmath) golden is available for op ``name``."""
    return name in MPMATH_FUNCS


def available_golden() -> list[str]:
    """Sorted names of unary ops that have a true (mpmath) golden."""
    return sorted(MPMATH_FUNCS)


def golden(name: str, x: Any, *, dps: int = 50) -> np.ndarray:
    """True value of unary op name at x in dps digits, as flat float64.
    Domain errors give NaN, overflow +-inf; non-finite inputs map to
    mpmath's extended-real result where defined, else NaN.
    """
    if name not in MPMATH_FUNCS:
        raise KeyError(
            f"no golden for {name!r}; available: {available_golden()}. "
            f"Use dtype_reference()/a caller-supplied fp64 callable instead."
        )
    import mpmath as mp

    fn = _mpmath_funcs()[name]
    xs = to_float64(x)
    out = np.empty(xs.shape, dtype=np.float64)
    old_dps = mp.mp.dps
    mp.mp.dps = dps
    try:
        for i, xi in enumerate(xs):
            out[i] = _eval_one(mp, name, fn, float(xi))
    finally:
        mp.mp.dps = old_dps
    return out


def _eval_one(mp: Any, name: str, fn: Callable[[Any, Any], Any], xi: float) -> float:
    if math.isnan(xi):
        return math.nan
    if name == "erfc" and xi >= 28.0:
        # erfc(28) < 2**-1136, safely below half the smallest float64.
        return 0.0
    if name == "erfc" and xi <= -28.0:
        return 2.0
    if name == "rsqrt" and xi < 0.0:
        # mpmath versions disagree on rsqrt(-inf); real kernels return NaN.
        return math.nan
    if xi == 0.0:
        if name == "cbrt":
            return xi  # real cbrt is sign-preserving, including -0.0
        if name == "reciprocal":
            return math.copysign(math.inf, xi)
        if name == "rsqrt":
            # rsqrt(x)=1/sqrt(x); sqrt(-0.0)=-0.0, so rsqrt(-0.0)=-inf (matches torch).
            return math.copysign(math.inf, xi)
    try:
        v = fn(mp, mp.mpf(xi))
    except (ValueError, ZeroDivisionError, OverflowError):
        # e.g. log(0) raises in mpmath; NaN, which the taxonomy flags.
        return math.nan
    # complex result => outside the real domain => NaN (matches real op)
    if isinstance(v, mp.mpc):
        if v.imag != 0:
            return math.nan
        v = v.real
    try:
        return float(v)
    except OverflowError:
        return math.inf if v > 0 else -math.inf


# fp64 (libm) reference, the same one kbox_fp64.py uses (numpy f64 == torch
# f64 here): a convenient CPU switch from true math. The authoritative fp64
# reference for a real kernel is the kernelbox/registry output.
_NUMPY_FP64: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "exp": np.exp, "expm1": np.expm1, "exp2": np.exp2,
    "log": np.log, "log2": np.log2, "log10": np.log10, "log1p": np.log1p,
    "sqrt": np.sqrt, "cbrt": np.cbrt, "square": np.square, "reciprocal": np.reciprocal,
    "rsqrt": lambda x: 1.0 / np.sqrt(x),
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh,
    "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
}


def has_fp64_reference(name: str) -> bool:
    return name in _NUMPY_FP64


def fp64_reference(name: str, x: Any) -> np.ndarray:
    """Float64 library evaluation of op name (the kbox_fp64 truth); it carries libm's own
    ~0.5-1 ULP, so comparing against both shows practical vs true error.
    """
    if name not in _NUMPY_FP64:
        raise KeyError(f"no fp64 reference for {name!r}")
    with np.errstate(all="ignore"):
        return _NUMPY_FP64[name](to_float64(x)).astype(np.float64)


def dtype_reference(name: str, x: Any, dtype: Any, *, dps: int = 50) -> np.ndarray:
    """Correctly rounded result of op name in dtype (golden rounded to the grid): the ULP-0
    target that isolates excess error.
    """
    g = golden(name, x, dps=dps)
    return round_to_dtype(g, dtype)
