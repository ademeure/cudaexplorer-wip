"""Hermetic, bounded ``POST /api/correlate`` operation."""
from __future__ import annotations

import os
from typing import Tuple

from ..correlation import CorrelationError, correlate
from .compare_ops import _read_json, _safe_data_file
from .validate import _OpConfig, unknown_keys

#: every key /api/correlate reads (correlation.correlate reads the rest)
_CORRELATE_KEYS = frozenset({"comparison", "anchor", "top_k", "min_common",
                             "raw_interpretation", "include_self", "candidates",
                             "against"})


def _comparison_file(cfg: _OpConfig, token: str):
    """The one catalogued comparison (mindex.json) a file name or id names,
    or ``(None, (code, payload))`` when it is missing, ambiguous or not a
    comparison schema."""
    idx = _read_json(os.path.join(cfg.data_dir, "mindex.json")) or {}
    hits = [e for e in (idx.get("matches") or [])
            if e.get("file") == token or e.get("comparison_id") == token]
    if len(hits) != 1:
        return None, (404 if not hits else 409,
                      {"ok": False, "stage": "resolve",
                       "code": "unknown_comparison" if not hits else "ambiguous_comparison",
                       "error": (f"comparison {token!r} not found" if not hits
                                 else f"comparison {token!r} is ambiguous")})
    path = _safe_data_file(cfg.data_dir, hits[0].get("file"))
    art = _read_json(path) if path else None
    if not art or art.get("schema") not in {
            "lineinfo-split/comparison@1", "lineinfo-split/tdiff@1",
            "lineinfo-split/value-wave@1"}:
        return None, (409, {"ok": False, "stage": "resolve",
                            "error": "catalogued comparison is missing or has "
                                     "an unsupported schema"})
    return art, None


def _op_correlate(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Correlate one selected value-wave series against a bounded candidate set."""
    err = unknown_keys(body, _CORRELATE_KEYS, "correlate")
    if err is not None:
        return err
    token = body.get("comparison")
    if not isinstance(token, str) or not token:
        return 400, {
            "ok": False, "stage": "request",
            "error": "missing 'comparison' file/id",
        }
    artifact, error = _comparison_file(cfg, token)
    if error:
        return error
    try:
        projection = correlate(artifact, body)
    except CorrelationError as exc:
        return exc.status, {
            "ok": False, "stage": exc.stage, "error": str(exc),
            **exc.details,
        }
    return 200, {
        "ok": True, "stage": "done",
        "comparison_id": projection.get("comparison_id") or token,
        "correlation": projection,
    }
