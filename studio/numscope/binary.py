"""Binary-op accuracy as a 2D (a, b) error map: cancellation lives on the a ~ b diagonal,
division blows up along b -> 0, pow misbehaves near negative bases, which a 1D plot
cannot show. The per-element taxonomy and ULP machinery is reused on the flattened grid,
so a BinaryReport carries the unary report's counts and offenders plus heatmap().
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from numscope._util import finite_or_none as _jsonable
from numscope.metrics import (
    ErrorSpectrum,
    compare_arrays,
    dtype_params,
    round_to_dtype,
    to_float64,
)


_BINARY_NAMES = frozenset(
    {"add", "sub", "mul", "div", "pow", "atan2", "hypot", "maximum", "minimum"}
)

_NUMPY_EDGE_FUNCS: dict[str, Callable[[Any, Any], Any]] = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "pow": np.power,
    "atan2": np.arctan2,
    "hypot": np.hypot,
    "maximum": np.maximum,
    "minimum": np.minimum,
}


def has_binary_golden(name: str) -> bool:
    """True if a binary golden (add/sub/mul/div/pow/atan2/hypot/max/min) exists for ``name``."""
    return name in _BINARY_NAMES


def available_binary_golden() -> list[str]:
    """Sorted names of binary ops that have a golden reference."""
    return sorted(_BINARY_NAMES)


def _binary_funcs(mp: Any) -> dict[str, Callable[[Any, Any], Any]]:
    return {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
        "div": lambda a, b: a / b,
        "pow": lambda a, b: mp.power(a, b),
        "atan2": lambda a, b: mp.atan2(a, b),
        "hypot": lambda a, b: mp.hypot(a, b),
        "maximum": lambda a, b: a if a >= b else b,
        "minimum": lambda a, b: a if a <= b else b,
    }


def golden_binary(name: str, a: Any, b: Any, *, dps: int = 50) -> np.ndarray:
    """True value of a binary op over paired inputs as flat float64, with IEEE-style edges
    (x/0 -> +-inf, 0/0 NaN, domain errors NaN) and overflow to +-inf.
    """
    if name not in _BINARY_NAMES:
        raise KeyError(f"no binary golden for {name!r}; have {available_binary_golden()}")
    import mpmath as mp

    fn = _binary_funcs(mp)[name]
    af, bf = to_float64(a), to_float64(b)
    if af.size != bf.size:
        raise ValueError(f"binary inputs differ in size: {af.size} vs {bf.size}")
    out = np.empty(af.shape, dtype=np.float64)
    old = mp.mp.dps
    mp.mp.dps = dps
    try:
        for i in range(af.size):
            out[i] = _eval_pair(mp, name, fn, float(af[i]), float(bf[i]))
    finally:
        mp.mp.dps = old
    return out


def _eval_pair(mp: Any, name: str, fn: Callable[[Any, Any], Any], a: float, b: float) -> float:
    # mpmath follows principal-value rules while kernels follow IEEE/libm at NaN, infinity and
    # signed zero, so only those edge inputs go through NumPy.
    if not (math.isfinite(a) and math.isfinite(b)) or a == 0.0 or b == 0.0:
        with np.errstate(all="ignore"):
            # Use the array ufunc loop: NumPy's scalar
            # power disagrees with it for (-inf)**fraction.
            return float(_NUMPY_EDGE_FUNCS[name](np.array([a]), np.array([b]))[0])
    try:
        va, vb = mp.mpf(a), mp.mpf(b)
        v = fn(va, vb)
    except (ValueError, ZeroDivisionError, OverflowError):
        return math.nan
    if isinstance(v, mp.mpc):
        if v.imag != 0:
            return math.nan
        v = v.real
    try:
        return float(v)
    except OverflowError:
        return math.inf if v > 0 else -math.inf


def binary_axis(
    dtype: Any, n: int = 96, *, signed: bool = True, min_exp: int | None = None,
    max_exp: int | None = None, with_special: bool = True,
) -> np.ndarray:
    """Sorted representative values for one grid axis: log-spaced magnitudes of both signs
    rounded to the dtype, plus special values.
    """
    p = dtype_params(dtype)
    if min_exp is None:
        min_exp = p.emin_normal // 2          # avoid an all-subnormal axis half
    if max_exp is None:
        max_exp = int(math.floor(math.log2(p.max_finite))) - 1
    k = max(n // (2 if signed else 1), 2)
    mags = np.exp2(np.linspace(float(min_exp), float(max_exp), k))
    vals = np.concatenate([-mags[::-1], mags]) if signed else mags
    if with_special:
        sp = [0.0, 1.0, -1.0] if signed else [0.0, 1.0]
        vals = np.concatenate([vals, np.array(sp, dtype=np.float64)])
    vals = np.unique(round_to_dtype(vals, dtype))   # unique + sorted
    return vals


@dataclass(repr=False)
class BinaryReport:
    op: str
    candidate_dtype: str
    a_axis: np.ndarray             # sorted 1D, len Na
    b_axis: np.ndarray             # sorted 1D, len Nb
    a_flat: np.ndarray             # row-major over (b, a): A[j,i]=a_axis[i]
    b_flat: np.ndarray
    truth: np.ndarray
    truth_label: str
    spec: ErrorSpectrum            # per-cell taxonomy / ULP over the flattened grid
    meta: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:  # avoid dumping the grid arrays
        return (f"BinaryReport(op={self.op!r}, candidate_dtype={self.candidate_dtype!r}, "
                f"grid={self.a_axis.size}x{self.b_axis.size})")

    @property
    def shape(self) -> tuple[int, int]:
        return (self.b_axis.size, self.a_axis.size)

    def _grid(self, flat: np.ndarray) -> np.ndarray:
        return np.asarray(flat, dtype=float).reshape(self.shape)

    def heatmap(self) -> dict[str, Any]:
        """2D payload: per-cell values for each metric (null where undefined), the
        category index and an ``exact`` mask of cells with zero error. ULP/rel/abs are
        log10, so an exact cell has no value there; bits is linear.
        """
        from numscope.metrics import dtype_params

        def grid(flat):
            return flat.reshape(self.shape)

        ulp = grid(self.spec.ulp)
        rel = grid(self.spec.rel)
        ab = grid(self.spec.abs)
        bits = grid(self.spec.bits_correct())
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ulp = np.where(np.isfinite(ulp) & (ulp > 0), np.log10(ulp), np.nan)
            log_rel = np.where(np.isfinite(rel) & (rel > 0), np.log10(rel), np.nan)
            log_abs = np.where(np.isfinite(ab) & (ab > 0), np.log10(ab), np.nan)
        cat_idx = grid(self.spec.code)
        def rows(g):
            return [[_jsonable(v) for v in r] for r in g]
        return {
            "a_axis": [_jsonable(v) for v in self.a_axis],
            "b_axis": [_jsonable(v) for v in self.b_axis],
            "p_bits": dtype_params(self.candidate_dtype).mantissa_bits + 1,
            "metrics": [
                {"key": "ulp", "label": "ULP error", "log": True, "higher_better": False},
                {"key": "rel", "label": "relative error", "log": True, "higher_better": False},
                {"key": "abs", "label": "absolute error", "log": True, "higher_better": False},
                {"key": "bits", "label": "correct mantissa bits", "log": False, "higher_better": True},
            ],
            "ulp": rows(log_ulp), "rel": rows(log_rel), "abs": rows(log_abs), "bits": rows(bits),
            "category": cat_idx.astype(int).tolist(),
            "exact": (ulp == 0).tolist(),
        }

    def worst_with_inputs(self, k: int = 16) -> list[dict[str, Any]]:
        """Top-k worst cells with their operands a and b added."""
        out = self.spec.worst(k)
        for w in out:
            w["a"] = _jsonable(self.a_flat[w["index"]])
            w["b"] = _jsonable(self.b_flat[w["index"]])
        return out

    def verdict(self) -> str:
        """One-line verdict for the whole (a,b) grid (the spectrum headline)."""
        return self.spec.headline()

    def diagnose(self) -> str:
        """Natural-language analysis of the error map (verdict,
        magnitude, dominant pathology, worst cell).
        """
        from numscope._util import fmt_scalar
        from numscope.metrics import PATHOLOGY_CATEGORIES

        s = self.spec
        p99 = s.ulp_percentiles((99,))["p99"]
        parts = [
            f"{self.op} (binary) [{self.candidate_dtype}] vs {self.truth_label}: {self.verdict()}.",
            f"p99 {p99:.3g} ULP over {self.a_axis.size}×{self.b_axis.size} (a,b) cells.",
        ]
        path = {k: v for k, v in s.category_counts().items() if k in PATHOLOGY_CATEGORIES}
        if path:
            worst_cat = max(path, key=lambda k: path[k])
            parts.append(f"Dominant pathology: {worst_cat} ({path[worst_cat]} cells).")
        w = self.worst_with_inputs(1)
        if w:
            parts.append(
                f"Worst cell: a={fmt_scalar(w[0]['a'])}, b={fmt_scalar(w[0]['b'])} → "
                f"{w[0]['category']} (ulp={fmt_scalar(w[0]['ulp'])})."
            )
        return " ".join(parts)

    def render(self) -> str:
        """Terminal summary: grid size, verdict, ULP percentiles, pathology breakdown."""
        from numscope.metrics import PATHOLOGY_CATEGORIES

        s = self.spec
        p = s.ulp_percentiles((50, 99, 100))
        w1 = s.fraction_within((1.0,))["1"]
        lines = [
            f"numscope · {self.op} (binary) · candidate={self.candidate_dtype} · truth={self.truth_label}",
            f"  grid: {self.a_axis.size}×{self.b_axis.size} = {s.n} cells",
            f"  verdict: {self.verdict()}",
            f"  ULP: p50={p['p50']:.3g} p99={p['p99']:.3g} max={p['p100']:.3g}  "
            f"within 1 ULP={w1*100:.2f}%",
        ]
        path = {k: v for k, v in s.category_counts().items() if k in PATHOLOGY_CATEGORIES}
        if path:
            lines.append("  pathologies:")
            for k, v in sorted(path.items(), key=lambda kv: -kv[1]):
                lines.append(f"    {k:<18} {v:>8}  ({v / s.n * 100:.2f}%)")
        return "\n".join(lines)

    def summary(self) -> dict[str, Any]:
        """Compact JSON-safe dict: op/dtype/truth, grid size and the spectrum summary."""
        return {
            "op": self.op,
            "candidate_dtype": self.candidate_dtype,
            "truth": self.truth_label,
            "grid": {"a": int(self.a_axis.size), "b": int(self.b_axis.size)},
            **self.spec.summary(),
        }

    def to_dict(self, *, worst_k: int = 24) -> dict[str, Any]:
        """Full JSON-safe report including heatmap(), counts,
        histogram, worst cells, verdict and diagnosis.
        """
        return {
            "op": self.op,
            "candidate_dtype": self.candidate_dtype,
            "truth": self.truth_label,
            "binary": True,
            "summary": self.summary(),
            "heatmap": self.heatmap(),
            "categories": self.spec.category_counts(),
            "histogram": self.spec.ulp_histogram(),
            "worst": self.worst_with_inputs(worst_k),
            "verdict": self.verdict(),
            "diagnosis": self.diagnose(),
            "meta": self.meta,
        }


def profile_binary(
    name: str,
    candidate: Any,
    dtype: Any,
    *,
    n_side: int = 96,
    signed: bool = True,
    truth: Any | None = None,
    a_axis: Any | None = None,
    b_axis: Any | None = None,
    dps: int = 50,
) -> BinaryReport:
    """Profile a binary op over a 2D (a, b) grid. candidate is outputs (row-major over (b,
    a)) or a callable (A_flat, B_flat) -> out; truth defaults to the mpmath golden.
    """
    dt = dtype_params(dtype)
    av = to_float64(a_axis) if a_axis is not None else binary_axis(dt.name, n_side, signed=signed)
    bv = to_float64(b_axis) if b_axis is not None else binary_axis(dt.name, n_side, signed=signed)
    A, B = np.meshgrid(av, bv, indexing="xy")  # A[j,i]=av[i], B[j,i]=bv[j]
    a_flat, b_flat = A.reshape(-1), B.reshape(-1)

    if truth is not None:
        truth_vals = to_float64(truth, exact=True)
        truth_label = "supplied"
    elif has_binary_golden(name):
        truth_vals = golden_binary(name, a_flat, b_flat, dps=dps)
        truth_label = f"golden(mpmath dps={dps})"
    else:
        raise ValueError(
            f"no binary golden for {name!r}; pass truth= or use one of "
            f"{available_binary_golden()}"
        )

    if callable(candidate):
        # Pathological cells are the point: silence numpy's FP warnings.
        with np.errstate(all="ignore"):
            cand_vals = to_float64(candidate(a_flat, b_flat), exact=True)
    else:
        cand_vals = to_float64(candidate, exact=True)
        if cand_vals.size != a_flat.size:
            raise ValueError(
                f"candidate has {cand_vals.size} values but the grid has {a_flat.size}"
            )

    spec = compare_arrays(cand_vals, truth_vals, dt.name, truth_label=truth_label)
    return BinaryReport(
        op=name, candidate_dtype=dt.name, a_axis=av, b_axis=bv,
        a_flat=a_flat, b_flat=b_flat, truth=truth_vals, truth_label=truth_label,
        spec=spec, meta={"n_side": n_side, "signed": signed},
    )
