"""Self-contained interactive HTML reports (vanilla JS, inline SVG/canvas). Three renderers
share _shared.css and _render (sentinel tokens, not str.format, so template braces
survive): to_html (AccuracyReport, the 1D accuracy-vs-input plot with live controls,
special-inputs band, spectrum, ULP distribution, worst offenders), to_html_binary (the
2D (a, b) heatmap) and to_html_multi (a per-output table with each output's report in an
iframe). save_html dispatches by type. < and > are escaped in the embedded JSON so
sub-report HTML cannot break the page.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from numscope.metrics import (
    CATEGORIES,
    CATEGORY_COLORS,
    CATEGORY_DESCRIPTIONS,
    PATHOLOGY_CATEGORIES,
)
from numscope.report import AccuracyReport

_TEMPLATE = Path(__file__).with_name("_report_template.html")
_BINARY_TEMPLATE = Path(__file__).with_name("_binary_template.html")
_MULTI_TEMPLATE = Path(__file__).with_name("_multi_template.html")
_SHARED_CSS = Path(__file__).with_name("_shared.css").read_text()


def _profile_enabled() -> bool:
    return os.environ.get("NUMSCOPE_PROFILE_HTML", "").lower() in {"1", "true", "yes"}


def _profile_log(label: str, started: float) -> None:
    if _profile_enabled():
        print(f"[numscope-html] {label} {time.monotonic() - started:.6f}s", file=sys.stderr)


def _legend_payload() -> dict[str, Any]:
    return {
        "categories": list(CATEGORIES),
        "descriptions": CATEGORY_DESCRIPTIONS,
        "pathologies": sorted(PATHOLOGY_CATEGORIES),
        "colors": CATEGORY_COLORS,
    }


def _render(
    template: Path, payload: dict[str, Any], title: str | None, default_title: str,
    path: str | Path | None,
) -> str | Path:
    """Inject shared CSS, title and JSON payload into a template."""
    started = time.monotonic()
    html = template.read_text()
    _profile_log("template_read", started)
    started = time.monotonic()
    html = html.replace("/*__SHARED_CSS__*/", _SHARED_CSS)
    html = html.replace("__TITLE__", _escape(title or default_title))
    payload_json = _safe_json(payload)
    _profile_log("safe_json", started)
    started = time.monotonic()
    # Raw JSON in a non-executable application/json script keeps __proto__ an ordinary property
    # without quoting the payload twice.
    html = html.replace('"__NUMSCOPE_DATA__"', payload_json)
    _profile_log("template_replace", started)
    if path is not None:
        started = time.monotonic()
        Path(path).write_text(html)
        _profile_log("write_text", started)
        return Path(path)
    return html


def to_html_binary(
    report: Any,
    path: str | Path | None = None,
    *,
    title: str | None = None,
) -> str | Path:
    """Render a BinaryReport (2D a,b error map) to a self-contained HTML page."""
    payload = {"report": report.to_dict(), "legend": _legend_payload()}
    return _render(_BINARY_TEMPLATE, payload, title, f"numscope · {report.op} (a,b)", path)


def to_html(
    report: AccuracyReport,
    path: str | Path | None = None,
    *,
    title: str | None = None,
    scatter_max: int = 2500,
    scatter_random: int = 0,
    scatter_seed: int = 0,
    full_bins: bool = True,
) -> str | Path:
    """Render ``report`` to a self-contained HTML string (or write to ``path``)."""
    if hasattr(report, "heatmap") and not hasattr(report, "plot_data"):
        return to_html_binary(report, path, title=title)
    started = time.monotonic()
    plot = report.plot_data(
        scatter_max=scatter_max,
        scatter_random=scatter_random,
        scatter_seed=scatter_seed,
        full_bins=full_bins,
    )
    _profile_log("plot_data", started)
    started = time.monotonic()
    payload: dict[str, Any] = {
        "report": _html_accuracy_report_payload(report, plot),
        "plot": plot,
        "legend": _legend_payload(),
    }
    _profile_log("payload_wrap", started)
    return _render(_TEMPLATE, payload, title, f"numscope · {report.op}", path)


def to_html_multi(
    report: Any,
    path: str | Path | None = None,
    *,
    title: str | None = None,
    scatter_max: int = 1500,
    scatter_random: int = 0,
    scatter_seed: int = 0,
    full_bins: bool = True,
) -> str | Path:
    """A summary table over all outputs plus a selector that swaps each output's
    single-output report into its own iframe (no id collisions).
    """
    from numscope.metrics import ExactComparison

    if len(report.outputs) == 1:
        name, rep = next(iter(report.outputs.items()))
        if not isinstance(rep, ExactComparison):
            display = replace(rep, op=f"{report.op} · {name}")
            return to_html(
                display,
                path,
                title=title or f"numscope · {report.op}",
                scatter_max=scatter_max,
                scatter_random=scatter_random,
                scatter_seed=scatter_seed,
                full_bins=full_bins,
            )

    subreports: list[str] = []
    rows: list[dict[str, Any]] = []
    for name, rep in report.outputs.items():
        if isinstance(rep, ExactComparison):
            subreports.append(_exact_panel(name, rep))
            rows.append({
                "name": name, "kind": "exact", "dtype": rep.dtype, "n": rep.n,
                "headline": rep.headline(), "mismatch": rep.n_mismatch,
                "within1": None, "p99": None, "bitsP99": None, "pathologies": None,
            })
        else:
            subreports.append(to_html(  # type: ignore[arg-type]
                rep,
                scatter_max=scatter_max,
                scatter_random=scatter_random,
                scatter_seed=scatter_seed,
                full_bins=full_bins,
            ))
            sp = rep.candidate
            rows.append({
                "name": name, "kind": "float", "dtype": sp.dtype, "n": sp.n,
                "headline": rep.verdict(),
                "within1": sp.fraction_within((1.0,))["1"],
                "p99": sp.ulp_percentiles((99,))["p99"],
                "bitsP99": sp.bits_percentiles((99,))["p99"],
                "pathologies": sp.pathology_count(), "mismatch": None,
            })
    payload = {
        "op": report.op,
        "names": report.names,
        "worst": report.worst_output(),
        "rows": rows,
        "subreports": subreports,
    }
    return _render(_MULTI_TEMPLATE, payload, title,
                   f"numscope · {report.op} ({len(rows)} outputs)", path)


def _exact_panel(name: str, rep: Any) -> str:
    """Tiny self-contained HTML panel for an exact (int/bool) output."""
    worst = rep.worst(40)
    rows = "".join(
        f"<tr><td>{w['index']}</td><td>{w['candidate']}</td><td>{w['truth']}</td></tr>"
        for w in worst
    )
    frac = rep.mismatch_fraction() * 100
    # Zero elements compared nothing: neutral, not the green of a match.
    color = "#5f6b7a" if rep.n == 0 else "#2f9e44" if rep.n_mismatch == 0 else "#c92a2a"
    return f"""<!doctype html><meta charset="utf-8"><body style="font-family:-apple-system,system-ui,sans-serif;margin:16px;color:#1b1f24">
<h3 style="margin:0 0 6px;overflow-wrap:anywhere">{_escape(name)} <span style="color:#5f6b7a;font-weight:400">· exact comparison · {_escape(rep.dtype)} · n={rep.n}</span></h3>
<div style="font-family:ui-monospace,monospace;font-size:15px;color:{color};margin-bottom:12px">{_escape(rep.headline())}</div>
<div style="font-family:ui-monospace,monospace;font-size:13px">exact: {rep.n_exact} &nbsp; mismatch: {rep.n_mismatch} ({frac:.3g}%)</div>
{'<table style="border-collapse:collapse;font-family:ui-monospace,monospace;font-size:12.5px;margin-top:12px"><tr><th style="text-align:left;padding:4px 10px">index</th><th style="text-align:left;padding:4px 10px">actual out</th><th style="text-align:left;padding:4px 10px">expected out</th></tr>' + rows + '</table>' if worst else f'<div style="color:{color};margin-top:10px">no mismatches</div>' if rep.n else ''}
</body>"""


def save_html(report: Any, path: str | Path, **kw: Any) -> Path:
    """Write a report to ``path`` and return it. Dispatches by report type:
    BinaryReport -> heatmap; MultiOutputReport -> multi-output; else 1D."""
    if hasattr(report, "outputs") and hasattr(report, "worst_output"):
        return to_html_multi(report, path, **kw)  # type: ignore[return-value]
    return to_html(report, path, **kw)  # type: ignore[return-value]


def _html_accuracy_report_payload(report: AccuracyReport, plot: dict[str, Any]) -> dict[str, Any]:
    """Smaller payload for the browser: summaries and worst-offender rows (to_dict() stays
    the JSON artifact; regime data is already in plot).
    """
    return {
        "op": report.op,
        "candidate_dtype": report.candidate_dtype,
        "truth": report.truth_label,
        "sample": report.sample,
        "primary": report.primary,
        "x_is_input": report.x_is_input,
        "verdict": report.verdict(),
        # The header's mark reads this count, never the verdict's wording.
        "defects": report.defect_count(),
        "series": {
            label: {
                **(series.get("summary") or {}),
                "worst": series.get("worst") or [],
                "worst_rel_gt_p50_ulp": series.get("worst_rel_gt_p50_ulp") or [],
            }
            for label, series in (plot.get("series") or {}).items()
        },
        "meta": report.meta,
    }


def _safe_json(obj: Any) -> str:
    # Coerce numpy scalars and map stray NaN/Inf so the payload is valid JSON.
    try:
        s = json.dumps(obj, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError):
        s = json.dumps(json_safe(obj), allow_nan=False, separators=(",", ":"))
    # Escape < and > so "</script>" in a string cannot close the
    # host tag; JS reads the escapes as the same characters.
    return s.replace("<", "\\u003c").replace(">", "\\u003e")


def json_safe(o: Any) -> Any:
    """Convert numpy scalars and non-finite floats into JSON-serializable values."""
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float):
        if math.isnan(o):
            return None
        if math.isinf(o):
            return "inf" if o > 0 else "-inf"
        return o
    if isinstance(o, dict):
        return {str(k): json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    return o


def _escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )
