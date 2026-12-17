"""Multi-output comparison: a kernel's M outputs against its reference's M outputs
(registry aten expected, an FP64 kernel, ...), each on its own dtype grid, as one
MultiOutputReport with per-output analysis (full ULP/taxonomy for floats, exact match
for int/bool) and an aggregate. numscope never runs kernels; it only compares arrays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from numscope.metrics import (
    ExactComparison,
    _array_shape,
    compare_exact,
    infer_dtype,
    is_float_dtype,
)
from numscope.report import profile_arrays


class InputBundleError(ValueError):
    """The provided output bundles cannot be read or compared as a pair."""


@dataclass(repr=False)
class MultiOutputReport:
    """Per-output accuracy for a multi-output kernel vs its reference."""

    op: str
    outputs: dict[str, Any]          # name -> AccuracyReport (float) | ExactComparison (int/bool)
    meta: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"MultiOutputReport(op={self.op!r}, outputs={self.names})"

    @property
    def names(self) -> list[str]:
        return list(self.outputs)

    def worst_output(self) -> str | None:
        """Worst output by hard defects, then rare peak and tail severity."""
        best = None
        best_score = (-1.0, -1.0, -1.0, -1.0, -1.0)
        for name, rep in self.outputs.items():
            if isinstance(rep, ExactComparison):
                hard = rep.n_mismatch
                score = (
                    float(hard > 0),
                    rep.mismatch_fraction(),
                    float(hard),
                    float("inf") if hard else 0.0,
                    0.0,
                )
            else:
                spectrum = rep.candidate
                hard = spectrum.pathology_count()
                p99 = rep.candidate.ulp_percentiles((99,))["p99"]
                maximum = spectrum.ulp_stats()["max"]
                score = (
                    float(hard > 0),
                    hard / spectrum.n if spectrum.n else 0.0,
                    float(hard),
                    maximum if np.isfinite(maximum) else -1.0,
                    p99 if np.isfinite(p99) else -1.0,
                )
            if score > best_score:
                best, best_score = name, score
        return best

    def headline(self) -> str:
        """One-line summary: output count and the worst output's own headline."""
        n = len(self.outputs)
        worst = self.worst_output()
        if worst is None:
            return f"{n} outputs"
        rep = self.outputs[worst]
        tag = rep.headline() if isinstance(rep, ExactComparison) else rep.candidate.headline()
        if n == 1:
            return f"Output '{worst}' · {tag}"
        return f"{n} outputs · worst output '{worst}' · {tag}"

    def diagnose(self) -> str:
        """Grounded per-output natural-language analysis for humans / LLMs."""
        parts = [f"{self.op} · {self.headline()}"]
        for name, rep in self.outputs.items():
            if isinstance(rep, ExactComparison):
                parts.append(f"'{name}' (exact {rep.dtype}): {rep.n_mismatch}/{rep.n} mismatch.")
            else:
                parts.append(f"'{name}': {rep.diagnose()}")
        return " ".join(parts)

    def summary(self) -> dict[str, Any]:
        """Compact JSON-safe dict: op, n_outputs, worst_output, headline,
        diagnosis, and each output's per-output summary()."""
        out = {}
        for name, rep in self.outputs.items():
            if isinstance(rep, ExactComparison):
                out[name] = rep.summary()
            else:
                # Keep the established candidate-spectrum keys
                # plus the compact excess-vs-floor evidence.
                out[name] = {
                    **rep.candidate.summary(),
                    "verdict": rep.verdict(),
                    "diagnosis": rep.diagnose(),
                }
        return self._envelope(out)


    def to_dict(self) -> dict[str, Any]:
        """Full JSON-safe report: each output's full to_dict() (or exact panel),
        keyed by name, plus the roll-up (worst_output, headline, diagnosis)."""
        out = {}
        for name, rep in self.outputs.items():
            out[name] = ({"kind": "exact", **rep.summary(), "worst": rep.worst()}
                         if isinstance(rep, ExactComparison) else rep.to_dict())
        return self._envelope(out)

    def _envelope(self, outputs: dict[str, Any]) -> dict[str, Any]:
        return {
            "op": self.op, "n_outputs": len(self.outputs),
            "worst_output": self.worst_output(), "headline": self.headline(),
            "diagnosis": self.diagnose(), "outputs": outputs, "meta": self.meta,
        }

    def render(self) -> str:
        """Compact terminal table: one row per output (dtype, n, within-1-ULP,
        p99 ULP / mismatches) under the headline."""
        lines = [f"numscope · {self.op}",
                 f"  {self.headline()}", ""]
        w = max((len(n) for n in self.outputs), default=6)
        lines.append(f"  {'output'.ljust(w)}  dtype       n      within1ULP   p99 ULP    flag(s)")
        for name, rep in self.outputs.items():
            if isinstance(rep, ExactComparison):
                lines.append(f"  {name.ljust(w)}  {rep.dtype:<9} {rep.n:>7}   exact:{rep.n_exact}"
                             f"  mismatch:{rep.n_mismatch}")
            else:
                sp = rep.candidate
                p99 = sp.ulp_percentiles((99,))["p99"]
                w1 = sp.fraction_within((1.0,))["1"]
                lines.append(f"  {name.ljust(w)}  {sp.dtype:<9} {sp.n:>7}   {w1*100:6.2f}%   "
                             f"{p99:>8.3g}   {sp.pathology_count():>6}")
        return "\n".join(lines)


def compare_outputs(
    candidate: Any,
    reference: Any,
    *,
    op: str = "kernel",
    names: Sequence[str] | None = None,
    dtypes: Any | None = None,
    inputs: Any | None = None,
    floors: Sequence[str] | None = None,
    refs: Mapping[str, Any] | None = None,
) -> MultiOutputReport:
    """Compare a kernel's output bundle (array, list or {name: array}) with a reference
    bundle of the same count/keys. Floats get an AccuracyReport, int/bool an
    ExactComparison; dtypes overrides inference. inputs that align 1:1 with an output
    become its selectable x-axes; other names are recorded in
    meta["input_axis_provenance"].
    """
    cand = _as_named(candidate, names)
    ref = _as_named(reference, names)
    if set(cand) != set(ref):
        raise InputBundleError(f"candidate outputs {list(cand)} != reference outputs {list(ref)}")
    dt_map = _dtype_map(dtypes, cand)
    in_map = _as_named(inputs, None) if inputs is not None else {}

    outputs: dict[str, Any] = {}
    axis_provenance: dict[str, Any] = {}
    for name in cand:
        c, r = cand[name], ref[name]
        c_float, r_float = _is_float_array(c), _is_float_array(r)
        c_exact, r_exact = _is_exact_array(c), _is_exact_array(r)
        if (c_float, c_exact) != (r_float, r_exact):
            raise InputBundleError(
                f"output {name!r} dtype kind differs between candidate and reference"
            )
        if not (c_float or c_exact):
            raise InputBundleError(f"output {name!r} has unsupported dtype kind")
        n_out = _numel(c)
        out_shape = _array_shape(c)
        ref_shape = _array_shape(r)
        if out_shape != ref_shape:
            raise InputBundleError(
                f"output {name!r} shape differs between candidate {out_shape} and reference {ref_shape}"
            )
        axes = {}
        ignored_nonaligned = []
        ignored_other_output = []
        for k, v in in_map.items():
            input_shape = _array_shape(v)
            explicitly_flat = input_shape == (n_out,)
            if input_shape != out_shape and not explicitly_flat:
                ignored_nonaligned.append(str(k))
                continue
            # Synthetic axes suffixed ":<output>" belong to that output only.
            key = str(k)
            owner = key.rsplit(":", 1)[1] if ":" in key else None
            if owner in cand and owner != name:
                ignored_other_output.append(key)
                continue
            axes[key] = v
        if in_map:
            aligned_names = [
                key.rsplit(":", 1)[0]
                if ":" in key and key.rsplit(":", 1)[1] == name
                else key
                for key in axes
            ]
            axis_provenance[name] = {
                "used": aligned_names if c_float else [],
                "ignored_nonaligned": ignored_nonaligned,
                "ignored_owned_by_other_output": ignored_other_output,
            }
            if c_exact:
                axis_provenance[name]["ignored_exact_output"] = aligned_names
        dt = dt_map.get(name)
        if dt is not None and not (is_float_dtype(dt) or _is_exact_dtype(dt)):
            raise InputBundleError(f"output {name!r} has unsupported dtype override {dt!r}")
        if dt is not None and is_float_dtype(dt) != c_float:
            raise InputBundleError(f"output {name!r} dtype override kind differs from its data")
        if dt is None:
            dt = infer_dtype(c) if c_float else None
        if dt is not None and is_float_dtype(dt):
            out_refs = None
            if refs is not None:
                out_refs = {
                    str(label): (
                        value[name]
                        if isinstance(value, Mapping) and name in value
                        else value
                    )
                    for label, value in refs.items()
                }
            output_report = profile_arrays(
                c, r, dt, op=name, truth_label="reference", floors=floors, refs=out_refs,
                input_axes=axes or None,
            )
            output_report.meta["output_name"] = name
            outputs[name] = output_report
        else:
            outputs[name] = compare_exact(c, r, dtype=dt)
    meta: dict[str, Any] = {"n_outputs": len(outputs)}
    if axis_provenance:
        meta["input_axis_provenance"] = axis_provenance
    return MultiOutputReport(op=op, outputs=outputs, meta=meta)


def _as_named(x: Any, names: Sequence[str] | None) -> dict[str, Any]:
    if isinstance(x, Mapping):
        items = [(str(k), v) for k, v in x.items()]
        keys = [key for key, _value in items]
        if len(keys) != len(set(keys)):
            raise ValueError("output names must be unique after string conversion")
        return dict(items)
    if _is_array_like(x):
        return {str(names[0]) if names else "out0": x}
    # list/tuple of outputs
    seq = list(x)
    keys = [str(name) for name in names] if names else [f"out{i}" for i in range(len(seq))]
    if len(keys) != len(seq):
        raise ValueError(f"got {len(seq)} outputs but {len(keys)} names")
    if len(keys) != len(set(keys)):
        raise ValueError("output names must be unique after string conversion")
    return dict(zip(keys, seq))


def _dtype_map(dtypes: Any, cand: dict[str, Any]) -> dict[str, Any]:
    if dtypes is None:
        return {}
    if isinstance(dtypes, Mapping):
        result = {str(k): v for k, v in dtypes.items()}
        unknown = set(result) - set(cand)
        if unknown:
            raise InputBundleError(
                f"dtype overrides name unknown outputs {sorted(unknown)}; "
                f"available outputs: {list(cand)}"
            )
        return result
    if isinstance(dtypes, (list, tuple)):
        if len(dtypes) != len(cand):
            raise ValueError(
                f"got {len(dtypes)} dtype overrides for {len(cand)} outputs"
            )
        return dict(zip(cand.keys(), dtypes, strict=True))
    return {name: dtypes for name in cand}  # single dtype for all outputs


def _is_array_like(x: Any) -> bool:
    return isinstance(x, np.ndarray) or (
        type(x).__module__.startswith("torch") and hasattr(x, "detach")
    )


def _numel(x: Any) -> int:
    """Element count without converting to numpy (torch bf16 has no numpy dtype)."""
    n = getattr(x, "numel", None)
    if callable(n):
        return int(n())                       # torch tensor
    s = getattr(x, "size", None)
    if isinstance(s, int):
        return s                              # numpy array .size attribute
    return int(np.asarray(x).size)            # list / scalar (never bf16)


def _is_float_array(x: Any) -> bool:
    if type(x).__module__.startswith("torch") and hasattr(x, "is_floating_point"):
        return bool(x.is_floating_point())
    arr = np.asarray(x)
    return np.issubdtype(arr.dtype, np.floating)


def _is_exact_array(x: Any) -> bool:
    if type(x).__module__.startswith("torch") and hasattr(x, "dtype"):
        try:
            return np.dtype(str(x.dtype).removeprefix("torch.")).kind in "biu"
        except (TypeError, ValueError):
            return False
    return np.asarray(x).dtype.kind in "biu"


def _is_exact_dtype(dtype: Any) -> bool:
    name = str(dtype).lower().removeprefix("torch.")
    try:
        return np.dtype(name).kind in "biu"
    except (TypeError, ValueError):
        return False
