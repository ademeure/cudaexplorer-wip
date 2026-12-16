"""AccuracyReport's plot payload for numscope.html: sampled points, full-data bins, examples and the axis helpers they share."""

from __future__ import annotations

import math
import os
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np

from numscope._util import finite_or_none as _num
from numscope._util import json_value as _jsonable
from numscope.metrics import (
    CATEGORIES,
    FINITE,
    FLUSH_SUBNORMAL_TO_ZERO,
    FLUSH_TO_ZERO,
    INF_MATCH,
    MISSING_INF,
    MISSING_NAN,
    NAN_MATCH,
    PATHOLOGY_CATEGORIES,
    SIGN_ERROR,
    SPURIOUS_INF,
    SPURIOUS_NAN,
    SPURIOUS_NONZERO,
    WRONG_SIGN_INF,
    ErrorSpectrum,
    bf16_rne_bits,
    bf16_rne_mismatch,
    code_counts,
    compare_arrays,
    dtype_params,
    float_hex,
    round_to_dtype,
)


def _profile_enabled() -> bool:
    return os.environ.get("NUMSCOPE_PROFILE_HTML", "").lower() in {"1", "true", "yes"}


def _profile_log(label: str, started: float) -> None:
    if _profile_enabled():
        print(f"[numscope-plot] {label} {time.monotonic() - started:.6f}s", file=sys.stderr)


# Selectable y metrics: scale drives the JS axis;
# higher_better flips the reading for mantissa bits.
_PLOT_METRICS = [
    {"key": "ulp", "label": "ULP error", "scale": "log", "higher_better": False},
    {"key": "rel", "label": "relative error", "scale": "log", "higher_better": False},
    {"key": "abs", "label": "absolute error", "scale": "log", "higher_better": False},
    {"key": "bits", "label": "correct mantissa bits", "scale": "linear", "higher_better": True},
    {"key": "signed", "label": "signed ULP (bias)", "scale": "symlinear", "higher_better": False},
]


_NONFINITE_CATEGORIES = (
    SPURIOUS_NAN,
    MISSING_NAN,
    SPURIOUS_INF,
    MISSING_INF,
    WRONG_SIGN_INF,
    NAN_MATCH,
    INF_MATCH,
)


_NONFINITE_MATCH_CATEGORIES = frozenset({NAN_MATCH, INF_MATCH})


_SPECIAL_LOCATOR_CATEGORIES = tuple(name for name in CATEGORIES if name != FINITE)


_SPECIAL_ATTENTION_CATEGORIES = frozenset(
    {
        SPURIOUS_NAN,
        MISSING_NAN,
        SPURIOUS_INF,
        MISSING_INF,
        WRONG_SIGN_INF,
        SIGN_ERROR,
        SPURIOUS_NONZERO,
        FLUSH_TO_ZERO,
        FLUSH_SUBNORMAL_TO_ZERO,
    }
)


def _top_indices(
    values: np.ndarray,
    mask: np.ndarray,
    limit: int,
    *,
    largest: bool = True,
) -> np.ndarray:
    """Deterministic top-k indices for sampler pinning."""
    idx = np.flatnonzero(mask & np.isfinite(values))
    if limit <= 0 or idx.size == 0:
        return np.asarray([], dtype=np.int64)
    vals = np.asarray(values)[idx]
    if idx.size > limit:
        key = -vals if largest else vals
        take = np.argpartition(key, limit - 1)[:limit]
        idx = idx[take]
        vals = vals[take]
    order = np.lexsort((idx, -vals if largest else vals))
    return idx[order].astype(np.int64)


def _float_point_bits(values: np.ndarray, dtype: Any) -> dict[str, Any]:
    """Compact bit-pattern payload for sampled point hovers."""
    name = dtype_params(dtype).name
    arr = np.asarray(values)
    with np.errstate(over="ignore", invalid="ignore"):
        if name == "float32":
            bits = arr.astype(np.float32).view(np.uint32)
            return {"bits": [int(x) for x in bits], "hex_width": 8}
        if name == "float64":
            # JavaScript numbers cannot exactly hold arbitrary uint64 bit patterns.
            bits = arr.astype(np.float64).view(np.uint64)
            return {"hex": [f"0x{int(x):016x}" for x in bits], "hex_width": 16}
        if name == "float16":
            bits = arr.astype(np.float16).view(np.uint16)
            return {"bits": [int(x) for x in bits], "hex_width": 4}
        if name == "bfloat16":
            # The BF16 value nearest each sample: truncating float32's high half used the wrong
            # rounding and double-rounded float64 references at BF16 midpoints.
            bits = bf16_rne_bits(arr, zero_subnormal_equal=False)
            return {"bits": [int(x) for x in bits], "hex_width": 4}
    return {"hex": ["" for _ in arr], "hex_width": 0}


def _named_point_bits(label: str, payload: Mapping[str, Any]) -> dict[str, Any]:
    key = "bits" if "bits" in payload else "hex"
    return {f"{label}_{key}": payload[key]}


def _axis_role(name: str) -> str | None:
    """Semantic role for synthetic aligned axes injected by report generators."""
    if not name.startswith("in: "):
        return None
    short = name.removeprefix("in: ").split(":", 1)[0]
    if short == "local_pos":
        return "position"
    if short in {"cumulative_axis_pos", "non_cumulative_axis_pos", "op_axis_pos"}:
        return "operation_position"
    if short.startswith("out_dim") and short.removeprefix("out_dim").isdigit():
        return "tensor_position"
    if short.endswith("_reduction_size"):
        return "reduction_size"
    if (
        short.endswith("_finite_count")
        or short.endswith("_nan_count")
        or short.endswith("_posinf_count")
        or short.endswith("_neginf_count")
    ):
        return "reduction_count"
    if short in {"case_id", "shape_id", "seed", "special_profile_id"}:
        return "metadata"
    return None


def _axis_short_name(name: str) -> str:
    short = str(name)
    if short.startswith("abs: "):
        short = short.removeprefix("abs: ")
    if short.startswith("in: "):
        short = short.removeprefix("in: ")
    if ":" in short:
        head, tail = short.rsplit(":", 1)
        if tail.startswith("out") and tail[3:].isdigit():
            short = head
    return short


def _axis_display_name(name: str, role: str | None = None) -> str:
    short = _axis_short_name(name)
    if name.startswith("abs: "):
        return f"abs({short})"
    if name == "pos":
        return "global_pos (aggregate)"
    if role == "position":
        return "local_pos (within case)"
    if role == "operation_position":
        if short == "cumulative_axis_pos":
            return "cumulative axis pos (within case)"
        if short == "non_cumulative_axis_pos":
            return "non-cumulative axis pos (within case)"
        return "op axis pos (within case)"
    if role == "tensor_position":
        dim = short.removeprefix("out_dim")
        return f"output dim {dim} pos (within case)"
    if role == "reduction_size":
        return f"{short.removesuffix('_reduction_size')} reduction size"
    if role == "reduction_count":
        base = (
            short.removesuffix("_finite_count")
            .removesuffix("_nan_count")
            .removesuffix("_posinf_count")
            .removesuffix("_neginf_count")
        )
        if short.endswith("_finite_count"):
            kind = "finite count"
        elif short.endswith("_nan_count"):
            kind = "NaN count"
        elif short.endswith("_posinf_count"):
            kind = "+inf count"
        else:
            kind = "-inf count"
        return f"{base} slice {kind}"
    if role == "metadata":
        return f"{short} (case metadata)"
    for suffix, label in (
        ("_slice_sum", "slice sum"),
        ("_slice_mean", "slice mean"),
        ("_slice_min", "slice min"),
        ("_slice_max", "slice max"),
        ("_slice_absmax", "slice absmax"),
        ("_slice_rms", "slice RMS"),
    ):
        if short.endswith(suffix):
            return f"{short.removesuffix(suffix)} {label}"
    return short


def _axis_description(name: str, role: str | None = None) -> str:
    if name.startswith("abs: "):
        source = name.removeprefix("abs: ")
        return f"Absolute-value view of {_axis_display_name(source, _axis_role(source))}; folds positive and negative finite values by magnitude."
    if name == "pos":
        return (
            "Global index after concatenating every selected case; useful for "
            "debugging report layout, not a per-shape coordinate."
        )
    if role == "position":
        return (
            "Position inside each individual output/case before reports "
            "concatenate cases. This is a row-major flat index, not a tensor "
            "dimension coordinate."
        )
    if role == "operation_position":
        short = _axis_short_name(name)
        if short == "non_cumulative_axis_pos":
            return (
                "Logical coordinate along the non-cumulative tensor dimension "
                "inside each individual case."
            )
        return (
            "Logical coordinate along the operation-selected tensor dimension "
            "inside each individual case; for cumsum/cumprod this is the "
            "cumulative axis coordinate."
        )
    if role == "tensor_position":
        return (
            "Logical output tensor coordinate inside each individual case. "
            "Unlike local_pos, this follows one tensor dimension after "
            "row-major flattening."
        )
    if role == "reduction_size":
        return "Number of input elements reduced to produce each output element."
    if role == "reduction_count":
        return (
            "Count of finite/NaN/infinite values inside the input slice reduced "
            "to produce each output element."
        )
    if role == "metadata":
        return "Synthetic case metadata from report generation, not a tensor axis."
    short = _axis_short_name(name)
    if "_slice_" in short:
        return (
            "Summary statistic of the input slice reduced to produce each "
            "output element; this is a many-input-to-one-output coordinate."
        )
    if name.startswith("in: "):
        return "Input value aligned element-for-element with this output."
    return "Output/reference coordinate used for plotting."


def _float_axis_entry(name: str, floors: tuple[int, int, int], *, transform: str | None = None, source_axis: str | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": name,
        "kind": "float",
        "floor": int(floors[0]),
        "compact_floor": int(floors[1]),
        "clipped_floor": int(floors[2]),
    }
    if transform is not None:
        entry["transform"] = transform
        entry["source_axis"] = source_axis
    return entry


def _decorate_axis(axis: dict[str, Any]) -> dict[str, Any]:
    role = axis.get("role")
    name = str(axis.get("name", ""))
    axis.setdefault("display_name", _axis_display_name(name, role))
    axis.setdefault("description", _axis_description(name, role))
    return axis


def _floor_label(dtype_name: str) -> str:
    return f"{dtype_name} floor"


# Data-independent floor (2**-1074); reports use a data-derived floor so samples fill the axis.
_DEFAULT_FLOOR_EXP = -1074


def _symlog(x: np.ndarray, floor_exp: int | None = None) -> np.ndarray:
    """Signed log2-magnitude float-ladder coordinate: sign(x) * (log2|x| - floor_exp + 1),
    0 at zero. Strictly monotonic and odd, resolving every binade; floor_exp makes the
    smallest magnitude map to +-1.
    """
    fe = _DEFAULT_FLOOR_EXP if floor_exp is None else floor_exp
    x = np.asarray(x, dtype=np.float64)
    ax = np.abs(x)
    nz = (ax > 0) & np.isfinite(ax)
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = np.log2(np.where(nz, ax, 1.0)) - fe + 1.0
    return np.where(nz, np.sign(x) * mag, 0.0)


def _inv_symlog(coord: float, floor_exp: int | None = None) -> Any:
    fe = _DEFAULT_FLOOR_EXP if floor_exp is None else floor_exp
    if abs(coord) < 1e-12:
        return 0.0
    log2mag = abs(coord) - 1.0 + fe
    if log2mag > 1023:  # beyond float64 range
        return _jsonable(math.copysign(math.inf, coord))
    return _jsonable(math.copysign(2.0 ** log2mag, coord))


def _f(v: float) -> str:
    if v != v:  # nan
        return "    nan"
    if math.isinf(v):
        return "    inf"
    return f"{v:7.3g}"


_BIN_QS = np.array((5, 10, 50, 75, 90, 95, 99), dtype=np.float64) / 100


def _sorted_percentiles(s: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """``np.percentile(s, 100 * quantiles)`` of an already sorted, non-empty ``s``, by numpy's
    own linear-method arithmetic: one sort a bin beats percentile's multi-kth partition 4x."""
    n = s.size
    vi = (n - 1) * quantiles
    lo = np.clip(np.floor(vi), 0, n - 1)
    hi = np.minimum(lo + 1, n - 1)
    # numpy's quirk: an index at or past the end lerps with gamma 1, so it returns b itself and a
    # [-0.0] bin keeps its sign
    gamma = np.where(vi >= n - 1, 1.0, vi - lo)
    a, b = s[lo.astype(np.intp)], s[hi.astype(np.intp)]
    d = b - a
    return np.where(gamma >= 0.5, b - d * (1 - gamma), a + d * gamma)


def _count_le(edges: np.ndarray, c: np.ndarray) -> np.ndarray:
    """``np.searchsorted(edges, c, side="right")`` (how many edges are <= each value) for evenly
    spaced ascending ``edges`` and finite ``c``: a guess from arithmetic, moved by an edge where it
    is one off, and searchsorted itself where the edges do not ascend or the guess is further off (a
    degenerate span). The binary search took 86 ms per 4M values, a fifth of a report."""
    if np.any(edges[1:] < edges[:-1]):   # np.linspace over a subnormal span need not ascend
        return np.searchsorted(edges, c, side="right")
    n = edges.size
    span = edges[-1] - edges[0]
    with np.errstate(all="ignore"):
        guess = np.floor((c - edges[0]) * ((n - 1) / span)) + 1 if span > 0 else np.zeros_like(c)
    k = np.clip(np.nan_to_num(guess, nan=0.0), 0, n).astype(np.intp)
    padded = np.r_[edges, np.inf]
    for _ in range(2):           # the guess is right or one edge off, unless the span is degenerate
        up = padded[k] <= c
        down = (k > 0) & (padded[k - 1] > c)
        if not (up.any() or down.any()):
            return k
        k += up
        k -= down
    return np.searchsorted(edges, c, side="right")


class PlotPayload:
    """The plot/JSON payload half of AccuracyReport (mixed into it)."""

    def _scatter_selection(
        self,
        spec: ErrorSpectrum,
        scatter_max: int,
        *,
        scatter_random: int = 0,
        scatter_seed: int = 0,
    ) -> tuple[np.ndarray, list[str], dict[str, Any]]:
        """Indices to plot: every disagreement category, bounded NaN/inf agreement
        representatives, uniform position coverage and an optional random sample.
        Full-data bin lines do not use it.
        """
        finite_x = np.isfinite(self.inputs)
        attention = spec.in_categories(_SPECIAL_ATTENTION_CATEGORIES)
        keep_attention = np.flatnonzero(attention)

        # Matched NaN/inf regions can be huge for cumulative ops: keep a few deterministic
        # representatives, not a tensor dump.
        matched_per_cat = max(4, min(64, max(1, scatter_max // 20)))
        matched_parts = [
            self._representative_indices(
                np.flatnonzero(spec.in_categories((category,))),
                matched_per_cat,
            )
            for category in _NONFINITE_MATCH_CATEGORIES
        ]
        keep_matched = (
            np.unique(np.concatenate([part for part in matched_parts if part.size]))
            if any(part.size for part in matched_parts)
            else np.asarray([], dtype=np.int64)
        )
        keep_special = np.unique(np.concatenate([keep_attention, keep_matched]))

        finite_error = finite_x & np.isfinite(spec.ulp) & spec.in_categories((FINITE,))
        worst_per_metric = max(4, min(128, max(1, scatter_max // 40)))
        p50_ulp = (
            float(np.nanpercentile(spec.ulp[finite_error], 50))
            if finite_error.any() else 0.0
        )
        keep_worst_parts = [
            _top_indices(spec.ulp, finite_error, worst_per_metric),
            _top_indices(spec.abs, finite_error, worst_per_metric),
            _top_indices(
                spec.rel,
                finite_error & (spec.ulp >= p50_ulp),
                worst_per_metric,
            ),
            _top_indices(spec.bits_correct(), finite_error, worst_per_metric, largest=False),
        ]
        keep_worst = (
            np.unique(np.concatenate([part for part in keep_worst_parts if part.size]))
            if any(part.size for part in keep_worst_parts)
            else np.asarray([], dtype=np.int64)
        )
        special_mask = np.zeros(spec.n, dtype=bool)
        special_mask[keep_special] = True
        special_mask[keep_worst] = True

        rest = np.flatnonzero(finite_x & ~special_mask)
        budget = max(scatter_max - keep_special.size - keep_worst.size, 0)
        random_budget = min(max(int(scatter_random), 0), budget, rest.size)
        uniform_budget = max(budget - random_budget, 0)
        uniform = rest
        if rest.size > uniform_budget:
            uniform = (
                rest[np.linspace(0, rest.size - 1, uniform_budget).astype(int)]
                if uniform_budget else rest[:0]
            )
        random = rest[:0]
        if random_budget:
            rng = np.random.default_rng(int(scatter_seed))
            random = rng.choice(rest, size=random_budget, replace=False)
        idx = np.unique(np.concatenate([keep_special, keep_worst, uniform, random]))
        idx.sort()
        origin_by_index: dict[int, str] = {}
        for i in keep_attention:
            origin_by_index[int(i)] = "special"
        for i in keep_matched:
            origin_by_index.setdefault(int(i), "matched_special")
        for i in keep_worst:
            origin_by_index.setdefault(int(i), "worst_error")
        for i in uniform:
            origin_by_index.setdefault(int(i), "uniform")
        for i in random:
            origin_by_index[int(i)] = "random"
        origins = [origin_by_index.get(int(i), "uniform") for i in idx]
        meta = {
            "full_n": int(spec.n),
            "pathology_n": int(keep_attention.size),
            "special_n": int(keep_special.size),
            "matched_special_n": int(keep_matched.size),
            "worst_error_n": int(sum(origin == "worst_error" for origin in origins)),
            "uniform_n": int(uniform.size),
            "random_n": int(random.size),
            "random_unique_n": int(sum(origin == "random" for origin in origins)),
            "scatter_n": int(idx.size),
            "scatter_max": int(scatter_max),
            "scatter_random": int(scatter_random),
            "scatter_seed": int(scatter_seed),
            "policy": (
                "all candidate-disagreement special points, bounded deterministic "
                "representatives of matched NaN/inf points, pinned worst-error "
                "points by ULP/absolute/relative/correct-mantissa-bits, then a "
                "deterministic uniform linspace sample over finite output positions, "
                "plus an optional deterministic random sample from the same "
                "finite-position pool"
            ),
        }
        return idx, origins, meta

    def _point_record_with_axes(
        self,
        spec: ErrorSpectrum,
        axis_payload: Mapping[str, np.ndarray],
        i: int,
    ) -> dict[str, Any]:
        out = spec._point_record(i)
        input_axes: dict[str, Any] = {}
        metadata: dict[str, Any] = {}
        for name, values in self.axes().items():
            if i >= len(values):
                continue
            role = _axis_role(name)
            raw = float(values[i])
            if role in {"metadata", "position", "operation_position", "tensor_position"} and math.isfinite(raw):
                val: Any = int(round(raw))
            else:
                val = _jsonable(raw)
            input_axes[name] = val
            if role in {"metadata", "position", "operation_position", "tensor_position"}:
                metadata[name.removeprefix("in: ").split(":", 1)[0]] = val
        # Keep generator metadata axes even when they are not in self.axes().
        for name, values in axis_payload.items():
            role = _axis_role(name)
            if role not in {"metadata", "position", "operation_position", "tensor_position"} or i >= len(values):
                continue
            short = name.removeprefix("in: ").split(":", 1)[0]
            if short in metadata:
                continue
            raw = float(values[i])
            metadata[short] = int(round(raw)) if math.isfinite(raw) else _jsonable(raw)
        if input_axes:
            out["input_axes"] = input_axes
        if metadata:
            out["metadata"] = metadata
        return out

    @staticmethod
    def _representative_indices(idxs: np.ndarray, limit: int) -> np.ndarray:
        idxs = np.asarray(idxs, dtype=np.int64)
        if idxs.size <= max(limit, 0):
            return idxs
        if limit <= 0:
            return idxs[:0]
        picks = np.linspace(0, idxs.size - 1, min(limit, idxs.size)).astype(np.int64)
        return idxs[np.unique(picks)]

    def _nonfinite_examples(
        self,
        spec: ErrorSpectrum,
        axis_payload: Mapping[str, np.ndarray],
        *,
        limit_per_category: int = 8,
        mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Bounded examples of NaN/inf agreement and disagreement: sparse, high-signal, and
        with exact bit patterns for the HTML.
        """
        return self._category_examples(
            spec,
            axis_payload,
            categories=_NONFINITE_CATEGORIES,
            limit_per_category=limit_per_category,
            mask=mask,
        )

    def _special_examples(
        self,
        spec: ErrorSpectrum,
        axis_payload: Mapping[str, np.ndarray],
        *,
        limit_per_category: int = 8,
        mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Examples for every special category, finite
        pathologies included (the HTML locator table).
        """
        return self._category_examples(
            spec,
            axis_payload,
            categories=_SPECIAL_LOCATOR_CATEGORIES,
            limit_per_category=limit_per_category,
            mask=mask,
        )

    def _category_examples(
        self,
        spec: ErrorSpectrum,
        axis_payload: Mapping[str, np.ndarray],
        *,
        categories: Sequence[str],
        limit_per_category: int,
        mask: np.ndarray | None,
    ) -> dict[str, Any]:
        base = np.ones(spec.n, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        out: dict[str, Any] = {}
        for category in categories:
            idxs = np.flatnonzero(base & spec.in_categories((category,)))
            if not idxs.size:
                continue
            chosen = self._representative_indices(idxs, limit_per_category)
            if category in _NONFINITE_MATCH_CATEGORIES:
                severity = "matched_reference"
            elif category in _SPECIAL_ATTENTION_CATEGORIES:
                severity = "candidate_disagrees"
            else:
                severity = "special_finite"
            out[category] = {
                "count": int(idxs.size),
                "shown": int(chosen.size),
                "severity": severity,
                "examples": [
                    self._point_record_with_axes(spec, axis_payload, int(i))
                    for i in chosen
                ],
            }
        return out

    def _axis_arrays_for_spec(self, spec: ErrorSpectrum) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
        float_axes = self.axes()
        add_out = self.x_is_input
        roles = {n: _axis_role(n) for n in float_axes}
        floors = {
            n: self._axis_floors(v)
            for n, v in float_axes.items()
            if roles.get(n) is None
        }
        if add_out:
            floors["output value"] = self._axis_floors(spec.candidate)

        axes: dict[str, np.ndarray] = {}
        x_axes: list[dict[str, Any]] = []
        for n, values in float_axes.items():
            arr = np.asarray(values, dtype=np.float64)
            role = roles.get(n)
            if role is not None:
                axes[n] = arr
                finite = arr[np.isfinite(arr)]
                size = int(finite.max()) + 1 if finite.size else int(arr.size)
                x_axes.append({
                    "name": n,
                    "kind": "linear",
                    "n": max(1, size),
                    "role": role,
                })
            else:
                f = floors[n]
                axes[n] = _symlog(arr, f[0])
                x_axes.append(_float_axis_entry(n, f))
                abs_name = f"abs: {n}"
                axes[abs_name] = _symlog(np.abs(arr), f[0])
                x_axes.append(_float_axis_entry(abs_name, f, transform="abs", source_axis=n))
        if add_out:
            f = floors["output value"]
            axes["output value"] = _symlog(spec.candidate, f[0])
            x_axes.append(_float_axis_entry("output value", f))
            axes["abs: output value"] = _symlog(np.abs(spec.candidate), f[0])
            x_axes.append(_float_axis_entry("abs: output value", f, transform="abs", source_axis="output value"))
        pos_axes = self._position_axes()
        shape = tuple(spec.shape or self.candidate.shape or ())
        if pos_axes:
            required_rank = max(d for _nm, d, _sz in pos_axes) + 1
            primary_shape = tuple(self.candidate.shape or ())
            if len(shape) < required_rank and primary_shape and int(np.prod(primary_shape)) == spec.n:
                shape = primary_shape
        if pos_axes and shape and int(np.prod(shape)) == spec.n:
            idx = np.arange(spec.n)
            multi = np.unravel_index(idx, shape)
            for nm, d, _sz in pos_axes:
                axes[nm] = np.asarray(multi[d], dtype=np.float64)

        x_axes += [{"name": nm, "kind": "linear", "n": sz} for nm, _d, sz in pos_axes]
        return axes, [_decorate_axis(axis) for axis in x_axes]

    def _metadata_breakdown(
        self,
        spec: ErrorSpectrum,
        axis_payload: Mapping[str, np.ndarray],
    ) -> dict[str, Any]:
        """Catastrophic/special outcomes grouped by synthetic metadata axes (seed,
        case_id): NaN/inf mismatches deserve a direct table.
        """
        special_cats = set(_NONFINITE_CATEGORIES) | set(_SPECIAL_ATTENTION_CATEGORIES)
        case_rows = self.meta.get("cases") if isinstance(self.meta, Mapping) else None
        cases_by_id = {
            idx: row for idx, row in enumerate(case_rows or [])
            if isinstance(row, Mapping)
        }
        local_pos_axis = next(
            (
                values for name, values in axis_payload.items()
                if _axis_role(name) == "position"
            ),
            None,
        )

        def short_name(name: str) -> str:
            return name.removeprefix("in: ").split(":", 1)[0]

        def example_for(sel: np.ndarray) -> dict[str, Any] | None:
            idxs = np.flatnonzero(sel)
            if not idxs.size:
                return None
            path = idxs[spec.in_categories(PATHOLOGY_CATEGORIES)[idxs]]
            if path.size:
                i = int(path[0])
            else:
                finite = idxs[np.isfinite(spec.ulp[idxs])]
                i = int(finite[np.argmax(spec.ulp[finite])]) if finite.size else int(idxs[0])
            out: dict[str, Any] = {
                "index": i,
                "category": CATEGORIES[int(spec.code[i])],
                "candidate": _jsonable(spec.candidate[i]),
                "truth": _jsonable(spec.truth[i]),
                "candidate_hex": float_hex(spec.candidate[i], spec.dtype),
                "truth_hex": float_hex(spec.truth[i], spec.dtype),
                "ulp": _num(spec.ulp[i]),
                "abs": _num(spec.abs[i]),
                "rel": _num(spec.rel[i]),
            }
            if local_pos_axis is not None and i < len(local_pos_axis):
                out["local_pos"] = int(round(float(local_pos_axis[i])))
            return out

        def summarize(
            sel: np.ndarray,
            *,
            axis: str,
            value: int,
            include_special_examples: bool,
        ) -> dict[str, Any]:
            category_counts = code_counts(spec.code[sel])
            finite_ulp = spec.ulp[sel & spec.magnitude_mask]
            total = int(sel.sum())
            pathologies = sum(
                int(category_counts.get(cat, 0)) for cat in PATHOLOGY_CATEGORIES
            )
            nonfinite_bad = sum(
                int(category_counts.get(cat, 0))
                for cat in (
                    "spurious_nan",
                    "missing_nan",
                    "spurious_inf",
                    "missing_inf",
                    "wrong_sign_inf",
                )
            )
            case_meta = cases_by_id.get(value) if axis == "case_id" else None
            row = {
                "axis": axis,
                "value": int(value),
                "n": total,
                "finite_compared": int(finite_ulp.size),
                "exact_frac": (
                    float(np.mean(finite_ulp == 0.0)) if finite_ulp.size else None
                ),
                "within1_frac": (
                    float(np.mean(finite_ulp <= 1.0)) if finite_ulp.size else None
                ),
                "p99_ulp": (
                    _num(np.percentile(finite_ulp, 99)) if finite_ulp.size else None
                ),
                "max_ulp": _num(finite_ulp.max()) if finite_ulp.size else None,
                "nan_match": int(category_counts.get("nan_match", 0)),
                "inf_match": int(category_counts.get("inf_match", 0)),
                "nonfinite_bad": nonfinite_bad,
                "pathologies": pathologies,
                "special": sum(
                    int(category_counts.get(cat, 0)) for cat in special_cats
                ),
                "categories": category_counts,
                "example": example_for(sel),
            }
            if include_special_examples:
                special_examples = self._special_examples(
                    spec,
                    axis_payload,
                    limit_per_category=2,
                    mask=sel,
                )
                if special_examples:
                    row["special_examples"] = special_examples
                    row["nonfinite_examples"] = {
                        k: v for k, v in special_examples.items()
                        if k in _NONFINITE_CATEGORIES
                    }
            if case_meta:
                row["case"] = str(case_meta.get("case") or "")
                row.update({key: case_meta.get(key) for key in (
                    "case_id", "shape", "shape_id", "estimated_elements", "seed",
                    "variant", "special_profile", "special_profile_id", "run_count",
                    "output_numels", "output_shapes", "total_output_elements", "passed",
                    "verify_message", "case_report_html",
                )})
            return row

        payload: dict[str, Any] = {}
        for axis_name, values in axis_payload.items():
            if _axis_role(axis_name) != "metadata":
                continue
            axis = short_name(axis_name)
            arr = np.asarray(values, dtype=np.float64)
            finite = np.isfinite(arr)
            if not finite.any():
                continue
            rounded = np.zeros(arr.shape, dtype=np.int64)
            rounded[finite] = np.rint(arr[finite]).astype(np.int64)
            vals = np.unique(rounded[finite])
            include_examples = axis != "case_id"
            rows = [
                summarize(
                    finite & (rounded == int(value)),
                    axis=axis,
                    value=int(value),
                    include_special_examples=include_examples,
                )
                for value in vals
            ]
            payload[axis] = rows
        return payload

    def _position_slices(
        self,
        spec: ErrorSpectrum,
        axis_payload: Mapping[str, np.ndarray],
        *,
        limit: int = 16,
    ) -> dict[str, Any]:
        """Bounded quantitative summaries of the worst output-index slices."""
        payload: dict[str, Any] = {}
        for axis, _dim, size in self._position_axes():
            if axis not in axis_payload:
                continue
            coords = np.rint(np.asarray(axis_payload[axis])).astype(np.int64)
            valid = (coords >= 0) & (coords < size)
            bin_counts = np.bincount(coords[valid], minlength=size)
            pathology = spec.in_categories(PATHOLOGY_CATEGORIES) & valid
            pathology_counts = np.bincount(coords[pathology], minlength=size)
            maxima = np.full(size, -np.inf, dtype=np.float64)
            finite = spec.magnitude_mask & np.isfinite(spec.ulp) & valid
            np.maximum.at(maxima, coords[finite], spec.ulp[finite])
            present = np.flatnonzero(bin_counts)
            order = present[
                np.lexsort((present, -maxima[present], -pathology_counts[present]))
            ][:limit]
            rows = []
            # Masks only for the bounded top-k, not every coordinate.
            for value in order:
                selected = coords == value
                ulp = spec.ulp[selected & spec.magnitude_mask]
                categories = code_counts(spec.code[selected])
                pathologies = sum(categories.get(cat, 0) for cat in PATHOLOGY_CATEGORIES)
                rows.append({
                    "value": int(value),
                    "n": int(selected.sum()),
                    "p50_ulp": _num(np.percentile(ulp, 50)) if ulp.size else None,
                    "p90_ulp": _num(np.percentile(ulp, 90)) if ulp.size else None,
                    "p99_ulp": _num(np.percentile(ulp, 99)) if ulp.size else None,
                    "max_ulp": _num(ulp.max()) if ulp.size else None,
                    "pathologies": int(pathologies),
                    "categories": categories,
                })
            n_slices = int(np.count_nonzero(bin_counts))
            payload[axis] = {
                "n_slices": n_slices,
                "shown": len(rows),
                "slices": rows,
            }
        return payload

    def _full_bins(
        self,
        spec: ErrorSpectrum,
        refs: Mapping[str, np.ndarray],
        axis_payload: Mapping[str, np.ndarray],
        *,
        n_bins: int = 72,
        axis_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        allowed_axes = None if axis_names is None else set(axis_names)
        payload: dict[str, Any] = {}
        for rk, ref in refs.items():
            rspec = spec if rk == self.truth_label else compare_arrays(
                spec.candidate, ref, spec.dtype
            )
            bits = rspec.bits_correct()
            metrics = {
                "ulp": rspec.ulp,
                "rel": rspec.rel,
                "abs": rspec.abs,
                "bits": bits,
                "signed": rspec.signed_ulp,
            }
            payload[rk] = {}
            for metric in metrics:
                payload[rk][metric] = {}
            base = rspec.in_categories((FINITE,))
            for axis_name, coord in axis_payload.items():
                if allowed_axes is not None and axis_name not in allowed_axes:
                    continue
                plan = self._axis_bin_plan(coord, base, n_bins=n_bins)
                for metric, values in metrics.items():
                    payload[rk][metric][axis_name] = self._metric_bin_rows(
                        plan,
                        values,
                        worst_mode="min" if metric == "bits" else "max",
                    )
        return payload

    @staticmethod
    def _axis_bin_plan(
        coord: np.ndarray,
        valid: np.ndarray,
        *,
        n_bins: int = 72,
    ) -> dict[str, Any] | None:
        fin = np.asarray(valid, dtype=bool) & np.isfinite(coord)
        if not fin.any():
            return None
        c = np.asarray(coord, dtype=np.float64)[fin]
        lo, hi = float(c.min()), float(c.max())
        if hi <= lo:
            hi = lo + 1.0
        edges = np.linspace(lo, hi, n_bins + 1)
        which = np.clip(_count_le(edges, c) - 1, 0, n_bins - 1)
        # a stable sort of 16-bit keys is a radix sort: 4M int64 keys took 70 ms each
        order = np.argsort(which.astype(np.int16) if n_bins < 2**15 else which, kind="stable")
        which = which[order]
        c = c[order]
        source_idx = np.flatnonzero(fin)[order]
        starts = np.r_[0, np.flatnonzero(which[1:] != which[:-1]) + 1]
        stops = np.r_[starts[1:], which.size]
        return {
            "edges": edges,
            "which": which,
            "coord": c,
            "source_idx": source_idx,
            "starts": starts,
            "stops": stops,
        }

    @staticmethod
    def _metric_bin_rows(
        plan: dict[str, Any] | None,
        values: np.ndarray,
        *,
        worst_mode: str = "max",
    ) -> list[dict[str, Any]]:
        if plan is None:
            return []
        edges = plan["edges"]
        which = plan["which"]
        coord = plan["coord"]
        source_idx = plan["source_idx"]
        starts = plan["starts"]
        stops = plan["stops"]
        # in bin order once, not one gather per bin
        values = np.asarray(values, dtype=np.float64)[source_idx]
        rows: list[dict[str, Any]] = []
        for start, stop in zip(starts, stops):
            b = int(which[start])
            vb = values[start:stop]
            cb = coord[start:stop]
            finite = np.isfinite(vb)
            if not finite.any():
                continue
            vb = np.sort(vb[finite])
            cb = cb[finite]
            q05, q10, q50, q75, q90, q95, q99 = _sorted_percentiles(vb, _BIN_QS)
            mn = float(vb[0])
            mx = float(vb[-1])
            if worst_mode == "min":
                worst = mn
            elif worst_mode == "abs":
                worst = mx if abs(mx) >= abs(mn) else mn
            else:
                worst = mx
            rows.append({
                "cc": float(0.5 * (edges[b] + edges[b + 1])),
                "lo": float(edges[b]),
                "hi": float(edges[b + 1]),
                "xmin": float(cb.min()),
                "xmax": float(cb.max()),
                "p05": _num(q05),
                "p10": _num(q10),
                "p50": _num(q50),
                "p75": _num(q75),
                "p90": _num(q90),
                "p95": _num(q95),
                "p99": _num(q99),
                "min": _num(mn),
                "max": _num(mx),
                "worst": _num(worst),
                "n": int(vb.size),
            })
        return rows

    @staticmethod
    def _percentile_bin_rows(
        coord: np.ndarray,
        values: np.ndarray,
        valid: np.ndarray,
        *,
        n_bins: int = 72,
        worst_mode: str = "max",
    ) -> list[dict[str, Any]]:
        plan = PlotPayload._axis_bin_plan(
            coord,
            np.asarray(valid, dtype=bool) & np.isfinite(values),
            n_bins=n_bins,
        )
        return PlotPayload._metric_bin_rows(
            plan,
            values,
            worst_mode=worst_mode,
        )

    @staticmethod
    def _priority_full_bin_axes(
        x_axes: Sequence[Mapping[str, Any]],
        limit: int = 8,
    ) -> list[str]:
        """Axes worth full-data percentile lines; precomputing every axis makes HTML
        generation slower than the GPU run. Others keep sampled points.
        """
        by_name = {str(axis.get("name")): axis for axis in x_axes}
        chosen: list[str] = []

        def add(name: str | None) -> None:
            if not name or name not in by_name or name in chosen or len(chosen) >= limit:
                return
            chosen.append(name)

        def add_abs(name: str | None) -> None:
            if name and not name.startswith("abs: "):
                add(f"abs: {name}")

        real_float = [
            str(axis.get("name"))
            for axis in x_axes
            if axis.get("kind") == "float"
            and axis.get("role") is None
            and not str(axis.get("name")).startswith("abs: ")
            and str(axis.get("name")) != "output value"
        ]
        first_real = real_float[0] if real_float else None
        add(first_real)
        add_abs(first_real)
        add("output value")
        add("abs: output value")
        for role in ("operation_position", "tensor_position", "position"):
            add(next((str(axis.get("name")) for axis in x_axes if axis.get("role") == role), None))
        for axis in x_axes:
            add(str(axis.get("name")))
        return chosen

    def _position_axes(self) -> list[tuple[str, int, int]]:
        """Output-position axes (name, dim_index, size) for the 2D spatial error view; only
        when elements are genuine output positions (a multi-dim output, or a 1-D
        non-unary one). Reduced dims never appear.
        """
        shape = tuple(self.candidate.shape or ())
        n = self.candidate.n
        if not shape or int(np.prod(shape)) != n:
            return []
        if len(shape) == 1:
            return [] if self.x_is_input else [("pos", 0, int(shape[0]))]
        return [(f"pos dim{d} [{s}]", d, int(s)) for d, s in enumerate(shape) if s > 1]

    def plot_data(
        self,
        scatter_max: int = 6000,
        *,
        scatter_random: int = 0,
        scatter_seed: int = 0,
        full_bins: bool = True,
    ) -> dict[str, Any]:
        """JSON payload for numscope.html: per series, downsampled points with every metric
        against each reference and category indices, plus menus and special-input
        counts. Each point carries its coordinate on every selectable axis (xc); x_axes
        says each axis' kind (float ladder with a floor, or linear with size n).
        """
        refs = self.references
        ref_keys = list(refs)
        series_payload = {}
        focus_meta = self.meta.get("comparison_focus")
        focus_baseline_label = (
            str(focus_meta.get("baseline_series") or "")
            if isinstance(focus_meta, Mapping) else ""
        )
        focus_reference_label = (
            str(focus_meta.get("reference") or "")
            if isinstance(focus_meta, Mapping) else ""
        )
        full_bin_ref_keys = [
            key for key in (self.truth_label, focus_reference_label)
            if key and key in refs
        ]
        full_bin_refs = {key: refs[key] for key in dict.fromkeys(full_bin_ref_keys)}
        primary_scatter_idx: np.ndarray | None = None
        primary_scatter_origins: list[str] = []
        primary_scatter_meta: dict[str, Any] = {}
        if self.primary in self.series:
            started = time.monotonic()
            (
                primary_scatter_idx,
                primary_scatter_origins,
                primary_scatter_meta,
            ) = self._scatter_selection(
                self.series[self.primary],
                scatter_max,
                scatter_random=scatter_random,
                scatter_seed=scatter_seed,
            )
            _profile_log(f"{self.op}:scatter_selection:{self.primary}", started)
        primary_axis_payload: dict[str, np.ndarray] | None = None
        primary_x_axes: list[dict[str, Any]] | None = None
        for label, spec in self.series.items():
            series_started = time.monotonic()
            should_sample_points = (
                label == self.primary
                or label == focus_baseline_label
                or not full_bins
            )
            if should_sample_points:
                if label == self.primary and primary_scatter_idx is not None:
                    idx = primary_scatter_idx.copy()
                    origins = list(primary_scatter_origins)
                    sampling_meta = dict(primary_scatter_meta)
                elif (
                    label == focus_baseline_label
                    and primary_scatter_idx is not None
                    and spec.n == self.series[self.primary].n
                ):
                    idx = primary_scatter_idx.copy()
                    origins = list(primary_scatter_origins)
                    sampling_meta = {
                        **primary_scatter_meta,
                        "policy": (
                            "reuses the primary candidate's sampled flat indices "
                            "so CUDA-vs-FP64 and FP32-ATen-vs-FP64 points are "
                            "hover-comparable one-to-one"
                        ),
                        "aligned_to_series": self.primary,
                    }
                else:
                    idx, origins, sampling_meta = self._scatter_selection(
                        spec,
                        scatter_max,
                        scatter_random=scatter_random,
                        scatter_seed=scatter_seed,
                    )
                    if label != self.primary:
                        sampling_meta = {
                            **sampling_meta,
                            "policy": (
                                "sampled focus-baseline series so FP32-vs-FP64 "
                                "views can show hoverable points without promoting "
                                "all context series to full point payloads"
                            ),
                        }
            else:
                idx = np.asarray([], dtype=np.int64)
                origins = []
                sampling_meta = {
                    "full_n": int(spec.n),
                    "pathology_n": 0,
                    "special_n": 0,
                    "matched_special_n": 0,
                    "worst_error_n": 0,
                    "uniform_n": 0,
                    "random_n": 0,
                    "random_unique_n": 0,
                    "scatter_n": 0,
                    "scatter_max": int(scatter_max),
                    "scatter_random": int(scatter_random),
                    "scatter_seed": int(scatter_seed),
                    "policy": (
                        "line-only series; sampled point payload is emitted "
                        "only for the primary candidate to keep HTML reports compact"
                    ),
                }
            # Non-primary series are line-only but still need full-data
            # bins, so their axis coordinates are built here.
            needs_axis_payload = should_sample_points or full_bins
            started = time.monotonic()
            if needs_axis_payload:
                axis_payload, x_axes = self._axis_arrays_for_spec(spec)
            else:
                axis_payload, x_axes = {}, []
            _profile_log(f"{self.op}:axis_arrays:{label}", started)
            if label == self.primary and needs_axis_payload:
                primary_axis_payload = dict(axis_payload)
                primary_x_axes = list(x_axes)
            linear_axis_names = {axis["name"] for axis in x_axes if axis.get("kind") == "linear"}
            full_bin_axes = self._priority_full_bin_axes(x_axes) if full_bins else []
            # Metrics are recomputed per reference, so the reference is switchable live.
            byref: dict[str, Any] = {}
            started = time.monotonic()
            candidate_sample = np.asarray(spec.candidate).reshape(-1)[idx]
            for rk in ref_keys:
                ref_values = np.asarray(refs[rk]).reshape(-1)[idx]
                rspec = compare_arrays(
                    candidate_sample,
                    ref_values,
                    spec.dtype,
                )
                bits = rspec.bits_correct()
                ref_bits = _float_point_bits(ref_values, spec.dtype)
                byref[rk] = {
                    "cat": rspec.code.tolist(),
                    "ulp": [_num(v) for v in rspec.ulp],
                    "rel": [_num(v) for v in rspec.rel],
                    "abs": [_num(v) for v in rspec.abs],
                    "bits": [_num(v) for v in bits],
                    "bf16_rne_mismatch": [
                        _num(v)
                        for v in bf16_rne_mismatch(candidate_sample, ref_values)
                    ],
                    "signed": [_num(v) for v in rspec.signed_ulp],
                    "categories": rspec.category_counts(),
                    "truth": [_jsonable(v) for v in ref_values],
                    "hex_width": int(ref_bits.get("hex_width") or 0),
                }
                byref[rk].update(_named_point_bits("truth", ref_bits))
            _profile_log(f"{self.op}:byref:{label}", started)
            started = time.monotonic()
            xc = {
                n: [
                    int(c) if n in linear_axis_names else _num(c)
                    for c in values[idx]
                ]
                for n, values in axis_payload.items()
            }
            _profile_log(f"{self.op}:xc:{label}", started)
            started = time.monotonic()
            cand_bits = _float_point_bits(spec.candidate[idx], spec.dtype)
            truth_bits = _float_point_bits(spec.truth[idx], spec.dtype)
            point = {
                "index": [int(i) for i in idx],
                "pos": [
                    [int(x) for x in np.unravel_index(int(i), spec.shape)]
                    if len(spec.shape) > 1 and int(np.prod(spec.shape)) == spec.n
                    else [int(i)]
                    for i in idx
                ],
                "candidate": [_jsonable(spec.candidate[i]) for i in idx],
                "truth": [_jsonable(spec.truth[i]) for i in idx],
                "sample_origin": origins,
                "hex_width": max(int(cand_bits.get("hex_width") or 0), int(truth_bits.get("hex_width") or 0)),
            }
            point.update(_named_point_bits("candidate", cand_bits))
            point.update(_named_point_bits("truth", truth_bits))
            _profile_log(f"{self.op}:point:{label}", started)
            emit_full_bins = full_bins
            emit_primary_tables = label == self.primary
            started = time.monotonic()
            binned_payload = (
                self._full_bins(
                    spec,
                    (full_bin_refs or refs) if label == self.primary else refs,
                    axis_payload,
                    axis_names=full_bin_axes,
                )
                if emit_full_bins else {}
            )
            _profile_log(f"{self.op}:full_bins:{label}", started)
            started = time.monotonic()
            table_spec = spec
            table_axis_payload = axis_payload
            metadata_breakdown_sampled = False
            if (
                emit_primary_tables
                and not full_bins
                and idx.size
                and idx.size < spec.n
            ):
                table_spec = compare_arrays(
                    candidate_sample,
                    np.asarray(spec.truth).reshape(-1)[idx],
                    spec.dtype,
                    shape=(int(idx.size),),
                )
                table_axis_payload = {
                    name: np.asarray(values)[idx]
                    for name, values in axis_payload.items()
                }
                metadata_breakdown_sampled = True
            metadata_breakdown = (
                self._metadata_breakdown(table_spec, table_axis_payload)
                if emit_primary_tables else {}
            )
            nonfinite_examples = (
                self._nonfinite_examples(table_spec, table_axis_payload)
                if emit_primary_tables else {}
            )
            special_examples = (
                self._special_examples(table_spec, table_axis_payload)
                if emit_primary_tables else {}
            )
            histogram = spec.ulp_histogram()
            summary = spec.summary()
            emit_worst = should_sample_points or label == self.primary
            worst = self.worst_with_inputs(label, 12) if emit_worst else []
            worst_rel = (
                self.worst_relative_with_inputs(label, 12) if emit_worst else []
            )
            _profile_log(f"{self.op}:tables:{label}", started)
            series_payload[label] = {
                "dtype": spec.dtype,
                "p_bits": dtype_params(spec.dtype).mantissa_bits + 1,
                "xc": xc,
                "points": point,
                "byref": byref,
                "binned": binned_payload,
                "full_bin_axes": full_bin_axes,
                "metadata_breakdown": metadata_breakdown,
                "metadata_breakdown_sampled": metadata_breakdown_sampled,
                "nonfinite_examples": nonfinite_examples,
                "special_examples": special_examples,
                "histogram": histogram,
                "summary": summary,
                "worst": worst,
                "worst_rel_gt_p50_ulp": worst_rel,
                "sampling": sampling_meta,
            }
            _profile_log(f"{self.op}:series_total:{label}", series_started)
        started = time.monotonic()
        focus_payload = self._comparison_focus_payload(
            refs,
            series_payload,
            primary_axis_payload or {},
            axis_names=(
                self._priority_full_bin_axes(primary_x_axes or [])
                if full_bins else []
            ),
        )
        _profile_log(f"{self.op}:focus_payload", started)
        # Series share axes except the output-value floor,
        # so the first series' metadata serves the menus.
        started = time.monotonic()
        first_spec = next(iter(self.series.values()))
        _first_axes, x_axes = self._axis_arrays_for_spec(first_spec)
        _profile_log(f"{self.op}:first_axes", started)
        return {
            "x_axes": x_axes,
            "op": self.op,
            "candidate_dtype": self.candidate_dtype,
            "truth": self.truth_label,
            "primary": self.primary,
            "sample": self.sample,
            "verdict": self.verdict(),
            "coord_floor": self.coord_floor_exp,
            "x_is_input": self.x_is_input,
            "metrics": _PLOT_METRICS,
            "references": ref_keys,
            "series": series_payload,
            "special_inputs": self._special_input_summary(),
            "focus": focus_payload,
            "full_bins_enabled": bool(full_bins),
        }

    def _comparison_focus_payload(
        self,
        refs: Mapping[str, np.ndarray],
        series_payload: Mapping[str, Any],
        axis_payload: Mapping[str, np.ndarray],
        *,
        axis_names: Sequence[str] | None = None,
    ) -> dict[str, Any] | None:
        meta = self.meta.get("comparison_focus")
        if not isinstance(meta, Mapping):
            return None
        baseline_label = str(meta.get("baseline_series") or "")
        reference_label = str(meta.get("reference") or "")
        if (
            not baseline_label
            or not reference_label
            or baseline_label not in self.series
            or reference_label not in refs
        ):
            return None
        focus_ref = np.asarray(refs[reference_label], dtype=np.float64)
        if meta.get("round_reference_to_dtype", True):
            focus_ref = round_to_dtype(focus_ref, self.candidate.dtype)
        cuda = compare_arrays(
            self.candidate.candidate,
            focus_ref,
            self.candidate.dtype,
            truth_label=reference_label,
            shape=self.candidate.shape,
        )
        baseline = compare_arrays(
            self.series[baseline_label].candidate,
            focus_ref,
            self.series[baseline_label].dtype,
            truth_label=reference_label,
            shape=self.series[baseline_label].shape,
        )
        primary_points = (series_payload.get(self.primary) or {}).get("points") or {}
        sample_idx = np.asarray(primary_points.get("index") or [], dtype=np.int64)
        summary: dict[str, Any] = {}
        sample: dict[str, Any] = {}
        binned: dict[str, Any] = {}

        def percentiles(values: np.ndarray, prefix: str, qs: Sequence[int]) -> dict[str, Any]:
            results = np.percentile(values, qs) if values.size else [None] * len(qs)
            return {f"{prefix}_p{q:02d}": _num(v) if v is not None else None
                    for q, v in zip(qs, results)}

        for name, cand_vals, base_vals in (
            ("ulp", cuda.ulp, baseline.ulp),
            ("rtol", cuda.rel, baseline.rel),
            ("abs", cuda.abs, baseline.abs),
        ):
            delta = cand_vals - base_vals
            mask = (
                np.isfinite(cand_vals) & np.isfinite(base_vals) & np.isfinite(delta)
                & cuda.in_categories((FINITE,)) & baseline.in_categories((FINITE,))
            )
            total = int(mask.sum())
            delta_fin = delta[mask]
            prefix = "" if name == "ulp" else f"{name}_"
            relations = {"worse": int((delta_fin > 0).sum()),
                         "same": int((delta_fin == 0).sum()),
                         "better": int((delta_fin < 0).sum())}
            summary[f"{prefix}finite_compared"] = total
            summary.update({f"{prefix}{key}": count for key, count in relations.items()})
            summary.update({f"{prefix}{key}_frac": count / total if total else None
                            for key, count in relations.items()})
            summary[f"delta_{name}_min"] = _num(delta_fin.min()) if total else None
            summary.update(percentiles(delta_fin, f"delta_{name}", (1, 5, 50, 95, 99)))
            summary[f"delta_{name}_max"] = _num(delta_fin.max()) if total else None
            for label, values, spec in (("candidate", cand_vals, cuda),
                                        ("baseline", base_vals, baseline)):
                finite_values = values[mask]
                summary.update(percentiles(finite_values, f"{label}_{name}", (50, 95, 99)))
                summary[f"{label}_{name}_max"] = _num(finite_values.max()) if total else None
                if name == "ulp":
                    summary[f"{label}_within1"] = float(np.mean(finite_values <= 1)) if total else None
                    summary[f"{label}_exact_frac"] = float(np.mean(finite_values == 0)) if total else None
                    summary.update(percentiles(spec.bits_correct()[mask], f"{label}_bits", (1, 50, 99)))
            sampled_delta = delta[sample_idx]
            relation = np.where(sampled_delta > 0, 1, np.where(sampled_delta < 0, -1, 0))
            sample["relation" if name == "ulp" else f"relation_{name}"] = [int(x) for x in relation]
            sample.update({f"{key}_{name}": [_num(x) for x in values[sample_idx]]
                           for key, values in (("delta", delta), ("candidate", cand_vals),
                                               ("baseline", base_vals))})
            binned["binned" if name == "ulp" else f"binned_{name}"] = self._signed_delta_bins(
                delta, mask, axis_payload, axis_names=axis_names,
            )
        # Keep numeric samples before their bit fields, as in the wire payload.
        sampled_values = {"candidate": self.candidate.candidate[sample_idx],
                          "baseline": self.series[baseline_label].candidate[sample_idx],
                          "reference": focus_ref[sample_idx]}
        sample.update({label: [_jsonable(x) for x in values]
                       for label, values in sampled_values.items()})
        for label, values in sampled_values.items():
            dtype = self.series[baseline_label].dtype if label == "baseline" else self.candidate.dtype
            bits = _float_point_bits(values, dtype)
            sample[f"{label}_hex_width"] = int(bits.get("hex_width") or 0)
            sample.update(_named_point_bits(label, bits))
        return {
            "kind": "candidate_vs_baseline_reference",
            "candidate_series": self.primary,
            "baseline_series": baseline_label,
            "reference": reference_label,
            "metric": "ulp_rtol_abs",
            "summary": summary,
            "sample": sample,
            **binned,
        }

    @staticmethod
    def _signed_delta_bins(
        values: np.ndarray,
        finite: np.ndarray,
        axis_payload: Mapping[str, np.ndarray],
        *,
        n_bins: int = 72,
        axis_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        allowed_axes = None if axis_names is None else set(axis_names)
        payload: dict[str, Any] = {}
        for axis_name, coord in axis_payload.items():
            if allowed_axes is not None and axis_name not in allowed_axes:
                continue
            fin = finite & np.isfinite(coord) & np.isfinite(values)
            payload[axis_name] = PlotPayload._percentile_bin_rows(
                coord,
                values,
                fin,
                n_bins=n_bins,
                worst_mode="abs",
            )
        return payload

    def _special_input_summary(self) -> dict[str, Any]:
        """Outcomes for non-finite/zero inputs (the band
        Herbie ignores), keyed by candidate category.
        """
        x = self.inputs
        special = ~np.isfinite(x) | (x == 0)
        if not special.any():
            return {}
        return code_counts(self.candidate.code[special])
