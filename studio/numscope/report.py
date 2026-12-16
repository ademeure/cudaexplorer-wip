"""AccuracyReport: one candidate and the correctly rounded floors of some dtypes, all
measured against one shared truth (mpmath golden or a supplied fp64 reference). Sharing
the truth puts every series on one ULP axis, so the gap between the candidate and its
own dtype floor is the excess error the kernel adds.

to_dict() is the machine/LLM artifact, render() the
terminal view, plot_data() feeds numscope.html.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from numscope._util import fmt_scalar as _fmt
from numscope._util import json_value as _jsonable
from numscope.metrics import (
    PATHOLOGY_CATEGORIES,
    ErrorSpectrum,
    _array_shape,
    compare_arrays,
    dtype_params,
    round_to_dtype,
    to_float64,
)
from numscope.report_plot import (
    PlotPayload,
    _DEFAULT_FLOOR_EXP,
    _axis_short_name,
    _f,
    _floor_label,
    _inv_symlog,
    _symlog,
)
from numscope.references import fp64_reference, golden, has_fp64_reference, has_golden
from numscope.sampling import SampleSpec, broad_spectrum, critical_points

# Dtype floors drawn for context; the candidate's own dtype is always included.
_DEFAULT_FLOORS = ("float32", "bfloat16", "float16")

# Candidate vs correctly rounded same-dtype: the
# genuine-defect signal (dtype-inherent overflow cancels out).
_EXCESS = "excess (vs round-to-nearest)"


def _diagnostic_values(point: Mapping[str, Any]) -> str:
    """Use extra digits only when a difference would disappear in the compact display."""
    candidate, truth = point["candidate"], point["truth"]
    left, right = _fmt(candidate), _fmt(truth)
    if left == right and candidate != truth:
        # Print the shortest decimals that round-trip. Use single precision only
        # when it preserves both numbers, including a higher-precision reference.
        pair = (candidate, truth)
        with np.errstate(over="ignore", under="ignore"):
            single = np.asarray(pair, dtype=np.float32)
        shown = single if np.array_equal(single, pair) else pair
        left, right = (str(value).removesuffix(".0") for value in shown)
    return f"candidate={left}, truth={right}"


@dataclass(repr=False)
class AccuracyReport(PlotPayload):
    op: str
    candidate_dtype: str
    inputs: np.ndarray                       # float64 abscissa (unary x); may hold inf/nan
    truth: np.ndarray                        # float64 reference values (the primary ref)
    truth_label: str
    sample: dict[str, Any]
    series: dict[str, ErrorSpectrum]         # label -> spectrum (all vs primary `truth`)
    primary: str = "candidate"
    # False when inputs is a proxy (|truth| or output magnitude), e.g. multi-input ops via
    # compare_outputs, which only see outputs.
    x_is_input: bool = True
    # Extra x-axes: name -> per-element values aligned 1:1 with the output.
    input_axes: dict[str, np.ndarray] = field(default_factory=dict)
    # Overrides the primary abscissa's name (e.g. "reduction size K").
    x_label: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    # Extra named references the candidate can be
    # measured against (e.g. an fp64 reference kernel).
    extra_refs: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        items = [(str(label), values) for label, values in self.extra_refs.items()]
        labels = [label for label, _values in items]
        if len(labels) != len(set(labels)):
            raise ValueError("reference labels must be unique after string conversion")
        self.truth_label = str(self.truth_label)
        if self.truth_label in labels:
            raise ValueError(
                f"extra reference label {self.truth_label!r} collides with the primary truth"
            )
        self.extra_refs = dict(items)

    def __repr__(self) -> str:  # avoid dumping inputs/truth/series arrays
        return (f"AccuracyReport(op={self.op!r}, candidate_dtype={self.candidate_dtype!r}, "
                f"series={list(self.series)}, n={self.inputs.size})")

    @property
    def candidate(self) -> ErrorSpectrum:
        return self.series[self.primary]

    @property
    def references(self) -> dict[str, np.ndarray]:
        """All references the plot can switch between (primary first)."""
        return {self.truth_label: self.truth, **self.extra_refs}

    def axes(self) -> dict[str, np.ndarray]:
        """Selectable x-axes: the primary abscissa plus any 1:1 input axes (in: <name>)."""
        primary = self.x_label or ("input value" if self.x_is_input else "output value")
        out: dict[str, np.ndarray] = {primary: self.inputs}
        for name, vals in self.input_axes.items():
            out[f"in: {self._input_axis_name(name)}"] = vals
        return out

    def _input_axis_name(self, name: str) -> str:
        short = _axis_short_name(f"in: {name}")
        owner = str(self.meta.get("output_name") or self.op)
        if ":" in short and short.rsplit(":", 1)[1] == owner:
            short = short.rsplit(":", 1)[0]
        return short

    @staticmethod
    def _floor_of(values: np.ndarray) -> int:
        """Smallest finite nonzero |value| binade: the per-axis
        ladder floor, so the smallest |x| maps to +-1.
        """
        ax = np.abs(np.asarray(values, dtype=np.float64))
        ax = ax[np.isfinite(ax) & (ax > 0)]
        return _DEFAULT_FLOOR_EXP if ax.size == 0 else int(math.floor(math.log2(float(ax.min()))))

    @staticmethod
    def _axis_floors(values: np.ndarray) -> tuple[int, int, int]:
        """(floor, compact_floor, clipped_floor) in one pass. compact clamps a few
        near-zero samples onto the first tick; clipped also skips one large empty
        exponent gap before the main population.
        """
        ax = np.abs(np.asarray(values, dtype=np.float64))
        ax = ax[np.isfinite(ax) & (ax > 0)]
        raw = _DEFAULT_FLOOR_EXP if ax.size == 0 else int(math.floor(math.log2(float(ax.min()))))
        if ax.size < 32:
            return raw, raw, raw
        exps = np.floor(np.log2(ax))
        p05 = int(math.floor(float(np.percentile(exps, 5))))
        compact = raw if p05 - raw <= 48 else max(raw, p05 - 2)
        uexps = np.unique(exps.astype(np.int64))
        if uexps.size < 2:
            return raw, compact, compact
        gaps = uexps[1:] - uexps[:-1]
        gap_idx = int(np.argmax(gaps))
        clipped = compact if int(gaps[gap_idx]) < 32 else max(compact, int(uexps[gap_idx + 1]) - 2)
        return raw, compact, clipped

    @property
    def coord_floor_exp(self) -> int:
        return self._floor_of(self.inputs)

    def regime_by_input(self, label: str | None = None, n_bins: int = 48,
                        axis: str | None = None) -> dict[str, Any]:
        """ULP-error percentiles (p5/p50/p95/max) per bin of axis (default
        primary) for series label (default primary): {"bins": [{coord,
        x_repr, count, p05, p50, p95, max}], "n_bins", "axis"}.
        """
        spec = self.series[label or self.primary]
        all_axes = self.axes()
        xname = axis if axis in all_axes else next(iter(all_axes))
        x = all_axes[xname]
        floor_exp = self._floor_of(x)
        fin = spec.magnitude_mask & np.isfinite(x)
        if not fin.any():
            return {"bins": [], "n_bins": n_bins, "axis": xname}
        coord = _symlog(x[fin], floor_exp)
        u = spec.ulp[fin]
        lo, hi = float(coord.min()), float(coord.max())
        if hi <= lo:
            hi = lo + 1.0
        edges = np.linspace(lo, hi, n_bins + 1)
        idx = np.clip(np.digitize(coord, edges) - 1, 0, n_bins - 1)
        bins = []
        for b in range(n_bins):
            sel = idx == b
            if not sel.any():
                continue
            ub = u[sel]
            cmid = 0.5 * (edges[b] + edges[b + 1])
            bins.append(
                {
                    "coord": float(cmid),
                    "x_repr": _inv_symlog(cmid, floor_exp),
                    "count": int(sel.sum()),
                    "p05": float(np.percentile(ub, 5)),
                    "p50": float(np.percentile(ub, 50)),
                    "p90": float(np.percentile(ub, 90)),
                    "p95": float(np.percentile(ub, 95)),
                    "max": float(ub.max()),
                }
            )
        return {"bins": bins, "n_bins": n_bins, "axis": xname}

    def worst_with_inputs(self, label: str | None = None, k: int = 16) -> list[dict[str, Any]]:
        """Top-k worst elements of a series: {index, pos, category,
        candidate, truth, ulp, rel}, plus input when x_is_input and inputs
        when 1:1 inputs exist. Multi-input ops locate elements by pos.
        """
        spec = self.series[label or self.primary]
        return self._annotate_inputs(spec.worst(k))

    def worst_relative_with_inputs(
        self, label: str | None = None, k: int = 16
    ) -> list[dict[str, Any]]:
        """Top relative-error elements after excluding <=p50 ULP elements."""
        spec = self.series[label or self.primary]
        return self._annotate_inputs(spec.worst_by_relative_error(k, min_ulp_percentile=50))

    def _annotate_inputs(self, points: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for point in points:
            i = point["index"]
            if self.x_is_input:
                point["input"] = _jsonable(self.inputs[i])
            if self.input_axes:
                point["inputs"] = {self._input_axis_name(n): _jsonable(v[i])
                                   for n, v in self.input_axes.items()}
        return points

    def summary(self) -> dict[str, Any]:
        """Compact JSON-safe dict: op/dtype/truth/sample, each series' summary(), the
        verdict and the diagnosis (to_dict() has the full report).
        """
        return {
            "op": self.op,
            "candidate_dtype": self.candidate_dtype,
            "truth": self.truth_label,
            "sample": self.sample,
            "primary": self.primary,
            "series": {k: v.summary() for k, v in self.series.items()},
            "verdict": self.verdict(),
            "diagnosis": self.diagnose(),
        }

    def diagnose(self) -> str:
        """Grounded natural-language analysis: verdict, where across the input range the
        error concentrates, the gap to the dtype floor and the worst sample. Descriptive
        only; it never guesses causes.
        """
        cand = self.candidate
        parts = [f"{self.op} [{self.candidate_dtype}] vs {self.truth_label}: {self.verdict()}."]
        axes = self.axes()
        # Multi-input reports use output magnitude as the primary axis; prefer a real aligned
        # input axis so the prose names the input regime.
        diagnostic_axes = list(axes)[1:] if self.input_axes else list(axes)[:1]
        regimes = [self.regime_by_input(axis=name) for name in diagnostic_axes]
        regimes = [regime for regime in regimes if regime.get("bins")]
        chosen = max(
            regimes,
            key=lambda regime: max(bin_["p90"] for bin_ in regime["bins"]),
            default=None,
        )
        bins = chosen["bins"] if chosen else []
        if bins:
            wb = max(bins, key=lambda b: b["p90"])
            if wb["p90"] > 1.0:
                parts.append(
                    f"Finite error concentrates near {chosen['axis']}≈{_fmt(wb['x_repr'])} "
                    f"(p90 {wb['p90']:.3g} ULP there)."
                )
            else:
                parts.append(f"Finite error stays low across the range (max-bin p90 {wb['p90']:.3g} ULP).")
        axis_payload, _ = self._axis_arrays_for_spec(cand)
        slice_payload = self._position_slices(cand, axis_payload, limit=1)
        global_p99 = cand.ulp_percentiles((99,))["p99"]
        notable_slices = []
        for axis, payload in slice_payload.items():
            if not payload["slices"]:
                continue
            row = payload["slices"][0]
            maximum = row["max_ulp"]
            if row["pathologies"] or (
                maximum is not None
                and maximum > max(8.0, global_p99 * 4.0 if math.isfinite(global_p99) else 8.0)
            ):
                notable_slices.append(
                    f"{axis}={row['value']} (pathologies={row['pathologies']}, "
                    f"p99={_fmt(row['p99_ulp'])}, max={_fmt(maximum)} ULP; "
                    f"top 1 of {payload['n_slices']} slices)"
                )
        if notable_slices:
            parts.append("Worst output slice(s): " + "; ".join(notable_slices) + ".")
        floor_key = _floor_label(self.candidate_dtype)
        if floor_key in self.series and floor_key != self.primary:
            fp99 = self.series[floor_key].ulp_percentiles((99,))["p99"]
            cp99 = cand.ulp_percentiles((99,))["p99"]
            if math.isfinite(fp99) and fp99 > 0 and math.isfinite(cp99) and cp99 > fp99 * 2:
                parts.append(f"≈{cp99 / fp99:.0f}× the {self.candidate_dtype} rounding floor.")
        worst = self.worst_with_inputs(k=1)
        if worst:
            w = worst[0]
            where = self._point_location(w)
            parts.append(
                f"Worst element: {where} → {w['category']} "
                f"(ulp={_fmt(w['ulp'])}, {_diagnostic_values(w)})."
            )
            pathology = next(
                (
                    point for point in self.worst_with_inputs(k=8)
                    if point["category"] in PATHOLOGY_CATEGORIES
                    and point["index"] != w["index"]
                ),
                None,
            )
            if pathology:
                parts.append(
                    f"Pathology example: {self._point_location(pathology)} → "
                    f"{pathology['category']} ({_diagnostic_values(pathology)})."
                )
        return " ".join(parts)

    def _point_location(self, point: Mapping[str, Any]) -> str:
        where = (
            f"input={_fmt(point['input'])}"
            if "input" in point
            else f"output[{','.join(map(str, point['pos']))}]"
        )
        if point.get("inputs"):
            context = ", ".join(
                f"{name}={_fmt(value)}" for name, value in point["inputs"].items()
            )
            where += f" with {context}"
        return where

    def _excess(self) -> ErrorSpectrum | None:
        """The excess series _assemble built, never a candidate that shares its label."""
        if self.meta.get("excess_series") != _EXCESS:
            return None
        return self.series.get(_EXCESS)

    def defect_count(self) -> int:
        """Elements the verdict calls defects: the excess series' pathologies, or with no excess
        series every candidate pathology, since none of them can be shown dtype-inherent."""
        excess = self._excess()
        return (excess if excess is not None else self.candidate).pathology_count()

    def verdict(self) -> str:
        """One-line verdict: genuine defects (excess vs correctly rounded same dtype)
        first, then dtype-inherent over/underflow vs true math. Without an excess series
        nothing separates the two, so it is the candidate's own headline.
        """
        cand = self.candidate
        excess = self._excess()
        if excess is None:
            return cand.headline()
        parts: list[str] = []
        if excess is not None:
            nb = excess.pathology_count()
            if nb:
                counts = excess.category_counts()
                worst = max(
                    (k for k in counts if k in PATHOLOGY_CATEGORIES),
                    key=lambda k: counts[k],
                )
                parts.append(f"{nb}/{excess.n} genuine defects (worst: {worst})")
            p99 = excess.ulp_percentiles((99,))["p99"]
            mx = excess.ulp_stats()["max"]
            if math.isfinite(p99):
                tag = "excess error" if not nb else "excess"
                parts.append(f"{tag} p99={p99:.3g} ULP, max={mx:.3g} ULP")
        # dtype-inherent over/underflow shows up only when comparing to true math
        inherent = cand.pathology_count() - excess.pathology_count()
        if inherent > 0:
            parts.append(f"{inherent} dtype-inherent over/underflow vs math")
        return "; ".join(parts) if parts else cand.headline()

    def to_dict(self, *, worst_k: int = 16) -> dict[str, Any]:
        """Full JSON-safe report: summary() plus per-series
        histogram, regimes and top worst_k offenders.
        """
        d: dict[str, Any] = {
            "op": self.op,
            "candidate_dtype": self.candidate_dtype,
            "truth": self.truth_label,
            "sample": self.sample,
            "primary": self.primary,
            "x_is_input": self.x_is_input,
            "verdict": self.verdict(),
            "diagnosis": self.diagnose(),
            "series": {},
            "meta": self.meta,
        }
        for label, spec in self.series.items():
            axis_payload, _x_axes = self._axis_arrays_for_spec(spec)
            d["series"][label] = {
                **spec.summary(),
                "histogram": spec.ulp_histogram(),
                "regime_by_input": self.regime_by_input(label),
                "regime_by_axis": {
                    axis: self.regime_by_input(label, axis=axis)
                    for axis in self.axes()
                },
                "regime_by_truth": spec.regime_by_truth_magnitude(),
                "worst": self.worst_with_inputs(label, worst_k),
                "worst_rel_gt_p50_ulp": self.worst_relative_with_inputs(label, worst_k),
                "metadata_breakdown": self._metadata_breakdown(spec, axis_payload),
                "position_slices": self._position_slices(spec, axis_payload),
                "nonfinite_examples": self._nonfinite_examples(spec, axis_payload),
                "special_examples": self._special_examples(spec, axis_payload),
            }
        return d




















    def render(self) -> str:
        """Terminal summary: header, verdict, per-series ULP table
        and the genuine-defect / dtype-inherent breakdown.
        """
        lines = [
            f"numscope · {self.op} · candidate={self.candidate_dtype} · truth={self.truth_label}",
            f"  sample: {self.sample.get('kind','?')} n={self.sample.get('n','?')} "
            f"({self.sample.get('note','')})",
            f"  verdict: {self.verdict()}",
            "",
        ]
        width = max(len(k) for k in self.series)
        lines.append(
            f"  {'series'.ljust(width)}   p50      p99      max     within1ULP  flag(s)"
        )
        for label, spec in self.series.items():
            p = spec.ulp_percentiles((50, 99, 100))
            w1 = spec.fraction_within((1.0,))["1"]
            marker = "*" if label == self.primary else (
                "Δ" if spec is self._excess() else " ")
            lines.append(
                f" {marker}{label.ljust(width)}  {_f(p['p50'])} {_f(p['p99'])} "
                f"{_f(p['p100'])}   {w1*100:6.2f}%   {spec.pathology_count():>6}"
            )
        # genuine defects come from the excess series (dtype overflow cancels out)
        excess = self._excess()
        if excess is not None:
            defects = {
                k: v for k, v in excess.category_counts().items() if k in PATHOLOGY_CATEGORIES
            }
            lines.append("")
            if defects:
                lines.append(f"  genuine defects (vs correctly-rounded {self.candidate_dtype}):")
                for k, v in sorted(defects.items(), key=lambda kv: -kv[1]):
                    lines.append(f"    {k:<18} {v:>8}  ({v/excess.n*100:.2f}%)")
            elif excess.n == 0:
                lines.append("  genuine defects: none found, as nothing was compared")
            else:
                # No pathology is no claim of accuracy: the excess ULP error above says that.
                lines.append(f"  genuine defects: none (no pathology against the correctly "
                             f"rounded {self.candidate_dtype} value)")
            # dtype-inherent over/underflow (only visible vs true math)
            inh = self.candidate.pathology_count() - excess.pathology_count()
            if inh > 0:
                lines.append(f"  dtype-inherent over/underflow vs math: {inh}")
        elif self.candidate.pathology_count():
            lines.append(f"  pathologies vs {self.truth_label}: "
                         f"{self.candidate.pathology_count()} (no excess series separates "
                         "genuine defects from dtype-inherent over/underflow)")
        return "\n".join(lines)


def profile_op(
    name: str,
    candidate: Any,
    dtype: Any,
    *,
    inputs: Any | None = None,
    sample_n: int = 4000,
    seed: int = 0,
    floors: Sequence[str] | None = None,
    truth: Any | None = None,
    refs: Mapping[str, Any] | None = None,
    dps: int = 50,
) -> AccuracyReport:
    """Profile unary op name. candidate is an output array or a callable inputs
    -> out; without inputs a broad-spectrum sample plus critical points is
    drawn. truth defaults to the mpmath golden; refs add switchable
    references, and an "fp64 (libm)" one is added when available.
    """
    dt = dtype_params(dtype)
    xs, truth_vals, truth_label, sample_dict = _prepare(name, dt, inputs, sample_n, seed, truth, dps)
    extra = _resolve_refs(refs, xs, auto_fp64_op=name, truth=truth)
    return _assemble(
        op=name,
        dtype=dt,
        inputs=xs,
        truth=truth_vals,
        truth_label=truth_label,
        sample=sample_dict,
        candidate=_eval_candidate(candidate, xs),
        floors=floors,
        extra_refs=extra,
    )


def profile_candidates(
    name: str,
    candidates: Mapping[str, Any],
    dtype: Any,
    *,
    inputs: Any | None = None,
    sample_n: int = 4000,
    seed: int = 0,
    floors: Sequence[str] | None = None,
    truth: Any | None = None,
    refs: Mapping[str, Any] | None = None,
    dps: int = 50,
) -> AccuracyReport:
    """Profile several candidates for one op against one golden; each becomes an overlaid
    series and the first is primary.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")
    candidate_items = [(str(label), cand) for label, cand in candidates.items()]
    candidate_labels = [label for label, _cand in candidate_items]
    if len(candidate_labels) != len(set(candidate_labels)):
        raise ValueError("candidate labels must be unique after string conversion")
    dt = dtype_params(dtype)
    xs, truth_vals, truth_label, sample_dict = _prepare(name, dt, inputs, sample_n, seed, truth, dps)
    extra = _resolve_refs(refs, xs, auto_fp64_op=name, truth=truth)

    series: dict[str, ErrorSpectrum] = {}
    for label, cand in candidate_items:
        series[label] = compare_arrays(
            _eval_candidate(cand, xs), truth_vals, dt.name, truth_label=truth_label
        )
    primary = candidate_labels[0]

    floor_dtypes = _add_precision_floors(
        series, truth_vals, dt.name, floors, truth_label, reject_collision=True,
    )

    return AccuracyReport(
        op=name, candidate_dtype=dt.name, inputs=xs, truth=truth_vals,
        truth_label=truth_label, sample=sample_dict, series=series, primary=primary,
        meta={"floor_dtypes": floor_dtypes, "candidates": candidate_labels},
        extra_refs=extra,
    )


def profile_reduction(
    candidate_reduce: Callable[[np.ndarray], float],
    dtype: Any,
    *,
    name: str = "sum",
    sizes: Sequence[int] | None = None,
    trials: int = 64,
    truth_reduce: Callable[[np.ndarray], float] | None = None,
    distribution: str = "normal",
    scale: float = 1.0,
    seed: int = 0,
    floors: Sequence[str] | None = None,
) -> AccuracyReport:
    """Profile a reduction as error vs size N: candidate_reduce(vec) reduces a float64
    vector in its own dtype, truth_reduce defaults to math.fsum. distribution: "normal",
    "positive" (no cancellation) or "mixed" (catastrophic cancellation).
    """
    dt = dtype_params(dtype)
    if sizes is None:
        sizes = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384, 65536]
    if truth_reduce is None:
        def truth_reduce(v):
            return math.fsum(v.tolist())
    rng = np.random.default_rng(seed)

    cand, truth, ns = [], [], []
    for N in sizes:
        for _ in range(trials):
            v = rng.standard_normal(int(N)).astype(np.float64) * scale
            if distribution == "positive":
                v = np.abs(v)
            cand.append(float(candidate_reduce(v)))
            truth.append(float(truth_reduce(v)))
            ns.append(float(N))

    sample = {
        "kind": "reduction", "dtype": dt.name, "n": len(cand),
        "sizes": list(map(int, sizes)), "trials": trials, "distribution": distribution,
        "note": "x-axis is reduction size N; ULP error of the scalar result vs a "
                "correctly-rounded (fsum/fp64) reference",
    }
    return profile_arrays(
        np.array(cand), np.array(truth), dt.name, op=name, inputs=np.array(ns),
        truth_label="fsum/fp64", floors=floors, sample=sample,
        x_label="reduction size N",
    )


def profile_sweep(
    run: Callable[[int, Any], tuple[Any, Any]],
    dtype: Any,
    *,
    sizes: Sequence[int],
    trials: int = 8,
    op: str = "sweep",
    size_label: str = "reduction size K",
    truth_label: str = "fp64",
    seed: int = 0,
    floors: Sequence[str] | None = None,
) -> AccuracyReport:
    """Profile error vs a swept reduction/contraction size (matmul K, dot products), which
    a single run cannot expose per output element. run(size, rng) returns (candidate,
    truth) of matching shapes; every element is tagged with its size and all runs pool
    into one report keyed by size_label.
    """
    dt = dtype_params(dtype)
    rng = np.random.default_rng(seed)
    cand_parts, truth_parts, size_parts = [], [], []
    for s in sizes:
        for _ in range(trials):
            c, t = run(int(s), rng)
            c = to_float64(c, exact=True).reshape(-1)
            t = to_float64(t, exact=True).reshape(-1)
            if c.size != t.size:
                raise ValueError(f"run({s}) returned candidate/truth of different sizes "
                                 f"({c.size} vs {t.size})")
            cand_parts.append(c)
            truth_parts.append(t)
            size_parts.append(np.full(c.size, float(s)))
    cand = np.concatenate(cand_parts)
    truth = np.concatenate(truth_parts)
    sizes_arr = np.concatenate(size_parts)
    sample = {
        "kind": "sweep", "dtype": dt.name, "n": int(cand.size),
        "sizes": [int(s) for s in sizes], "trials": trials,
        "note": f"x-axis is {size_label}; ULP error of each output element vs an "
                f"fp64 reference, pooled over {trials} trials per size",
    }
    return profile_arrays(
        cand, truth, dt.name, op=op, inputs=sizes_arr, truth_label=truth_label,
        floors=floors, sample=sample, x_label=size_label,
    )


def _prepare(
    name: str, dt: Any, inputs: Any | None, sample_n: int, seed: int, truth: Any | None, dps: int
) -> tuple[np.ndarray, np.ndarray, str, dict[str, Any]]:
    """Resolve inputs and the truth array shared by the builders."""
    if inputs is None:
        xs, sample = broad_spectrum(dt.name, sample_n, seed=seed)
        cps = critical_points(name, dt.name)
        if cps:
            xs = np.concatenate([xs, round_to_dtype(np.array(cps, float), dt.name)])
            sample.n = int(xs.size)
            sample.detail["n_critical_points"] = len(cps)
        sample_dict = sample.to_dict()
    else:
        xs = to_float64(inputs)
        sample_dict = SampleSpec("custom", dt.name, int(xs.size)).to_dict()

    if truth is not None:
        return xs, to_float64(truth, exact=True), "supplied", sample_dict
    if has_golden(name):
        return xs, golden(name, xs, dps=dps), f"golden(mpmath dps={dps})", sample_dict
    raise ValueError(
        f"no golden for {name!r}; pass truth=<fp64 array> explicitly "
        f"(or use one of {sorted(__import__('numscope').available_golden())})"
    )


def profile_arrays(
    candidate: Any,
    truth: Any,
    dtype: Any,
    *,
    op: str = "candidate",
    inputs: Any | None = None,
    truth_label: str = "supplied",
    floors: Sequence[str] | None = None,
    refs: Mapping[str, Any] | None = None,
    input_axes: Mapping[str, Any] | None = None,
    sample: Mapping[str, Any] | None = None,
    x_label: str | None = None,
) -> AccuracyReport:
    """Profile any candidate vs truth arrays. Without inputs, |truth| is the
    x-axis and the report is output-keyed. input_axes become selectable
    x-axes when they align element-for-element (other shapes are ignored,
    never flattened wrongly). x_label renames the primary abscissa.
    """
    dt = dtype_params(dtype)
    out_shape = _array_shape(candidate)
    truth_shape = _array_shape(truth)
    if out_shape != truth_shape:
        raise ValueError(f"candidate and truth shape differs: {out_shape} vs {truth_shape}")
    cand_vals = to_float64(candidate, exact=True)
    truth_vals = to_float64(truth, exact=True)
    if inputs is None:
        xs = truth_vals.copy()
    else:
        xs = to_float64(inputs)
        if xs.size != cand_vals.size:
            raise ValueError(f"inputs have {xs.size} values but output has {cand_vals.size}")
        input_shape = _array_shape(inputs)
        if input_shape != out_shape and input_shape != (cand_vals.size,):
            raise ValueError(
                f"inputs shape {input_shape} does not align with output shape "
                f"{out_shape}; pass the same shape or an explicit flat "
                f"length-{cand_vals.size} axis"
            )
    # keep only input axes that align element-for-element with the output
    ax = {}
    for n, v in (input_axes or {}).items():
        axis_shape = _array_shape(v)
        if axis_shape == out_shape or axis_shape == (cand_vals.size,):
            ax[str(n)] = to_float64(v)
    sample_dict = dict(sample) if sample else SampleSpec("arrays", dt.name, int(cand_vals.size)).to_dict()
    return _assemble(
        op=op,
        dtype=dt,
        inputs=xs,
        truth=truth_vals,
        truth_label=truth_label,
        sample=sample_dict,
        candidate=cand_vals,
        floors=floors,
        extra_refs=_resolve_refs(refs, xs),
        shape=out_shape,
        x_is_input=inputs is not None,
        input_axes=ax,
        x_label=x_label,
    )


def _assemble(
    *,
    op: str,
    dtype: Any,
    inputs: np.ndarray,
    truth: np.ndarray,
    truth_label: str,
    sample: dict[str, Any],
    candidate: np.ndarray,
    floors: Sequence[str] | None,
    extra_refs: dict[str, np.ndarray] | None = None,
    shape: tuple[int, ...] = (),
    x_is_input: bool = True,
    input_axes: dict[str, np.ndarray] | None = None,
    x_label: str | None = None,
) -> AccuracyReport:
    dt = dtype_params(dtype)
    series: dict[str, ErrorSpectrum] = {}
    # Candidate vs true math, including dtype-inherent
    # overflow (not a bug; see the excess series).
    series["candidate"] = compare_arrays(
        candidate, truth, dt.name, truth_label=truth_label, shape=shape
    )

    # Excess vs the correctly rounded same-dtype value: dtype-inherent overflow becomes
    # inf_match, so only real defects survive.
    rounded_cand = round_to_dtype(truth, dt.name)
    series[_EXCESS] = compare_arrays(
        candidate, rounded_cand, dt.name, truth_label=f"RN-{dt.name}", shape=shape
    )

    # Dtype floors: the candidate's own dtype plus any requested.
    floor_dtypes = _add_precision_floors(series, truth, dt.name, floors, truth_label)

    return AccuracyReport(
        op=op,
        candidate_dtype=dt.name,
        inputs=inputs,
        truth=truth,
        truth_label=truth_label,
        sample=sample,
        series=series,
        primary="candidate",
        x_is_input=x_is_input,
        input_axes=dict(input_axes or {}),
        x_label=x_label,
        meta={"floor_dtypes": floor_dtypes, "excess_series": _EXCESS},
        extra_refs=dict(extra_refs or {}),
    )


def _add_precision_floors(
    series: dict[str, ErrorSpectrum],
    truth: np.ndarray,
    candidate_dtype: str,
    floors: Sequence[str] | None,
    truth_label: str,
    *,
    reject_collision: bool = False,
) -> list[str]:
    """Append ordered floors; unknown floors stay in provenance without a series."""
    requested = list(dict.fromkeys([
        candidate_dtype, *(floors if floors is not None else _DEFAULT_FLOORS),
    ]))
    for dtype in requested:
        try:
            rounded = round_to_dtype(truth, dtype)
        except ValueError:
            continue
        label = _floor_label(dtype)
        if reject_collision and label in series:
            raise ValueError(
                f"candidate label {label!r} collides with an automatic precision floor"
            )
        series[label] = compare_arrays(rounded, truth, dtype, truth_label=truth_label)
    return requested


def _resolve_refs(
    refs: Mapping[str, Any] | None,
    xs: np.ndarray,
    *,
    auto_fp64_op: str | None = None,
    truth: Any | None = None,
) -> dict[str, np.ndarray]:
    """Resolve extra references; with auto_fp64_op and no
    explicit truth, add the op's "fp64 (libm)" reference.
    """
    items = [(str(label), value) for label, value in (refs or {}).items()]
    labels = [label for label, _value in items]
    if len(labels) != len(set(labels)):
        raise ValueError("reference labels must be unique after string conversion")
    extra = {label: _eval_candidate(value, xs) for label, value in items}
    if (
        auto_fp64_op is not None
        and truth is None
        and has_fp64_reference(auto_fp64_op)
        and "fp64 (libm)" not in extra
    ):
        extra["fp64 (libm)"] = fp64_reference(auto_fp64_op, xs)
    return extra














def _eval_candidate(candidate: Any, xs: np.ndarray) -> np.ndarray:
    if callable(candidate):
        # Pathological inputs are deliberate; the resulting
        # inf/nan is the signal, so numpy warnings are noise.
        with np.errstate(all="ignore"):
            out = candidate(xs)
        return to_float64(out, exact=True)
    vals = to_float64(candidate, exact=True)
    if vals.size != xs.size:
        raise ValueError(
            f"candidate has {vals.size} values but {xs.size} inputs were used"
        )
    return vals










