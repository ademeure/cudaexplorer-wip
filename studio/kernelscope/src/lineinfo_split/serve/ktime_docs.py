"""Stored ktime@1 documents read back (D12): once per worker, then from memory."""
from __future__ import annotations

import collections
import json
import os
import threading
from typing import Optional, Tuple

from rsi_core import forksafe

from .. import stages
from ..captures import payload_path
from ..ktime import wire as _wire
from ..ktime.model import coded_has_provenance, coded_warnings
from .run import req400
from .validate import _OpConfig


# A stored ktime@1 document is 30-40 MB for a big kernel, and a paged client asks many times per
# capture, so the decoded document (and its catalog row) stays in this worker under the file's
# size and mtime. The byte cap is on the decoded size (Python objects cost ~2.5-5x their JSON),
# so it binds before four 40 MB documents hold ~0.8 GB in one lane worker.
_DOC_CACHE_MAX_ENTRIES = 4
_DOC_CACHE_MAX_BYTES = 512 * 1024 * 1024
_DOC_DECODED_PER_RAW_BYTE = 4
_DOC_CACHE: "collections.OrderedDict[str, dict]" = forksafe.fresh(collections.OrderedDict())
_DOC_CACHE_LOCK = forksafe.fresh(threading.Lock())
_RUN_PATH: dict = forksafe.fresh({})          # run_id -> cached path (a follow-up page's shortcut)
_MEMO_EPOCH = 0


def _doc_cache_clear() -> None:
    with _DOC_CACHE_LOCK:
        _DOC_CACHE.clear()
        _RUN_PATH.clear()


def _stat_sig(path: str):
    from ..statkey import from_stat
    return from_stat(os.stat(path))


def _stored_doc_size(cfg: _OpConfig, row: dict, doc) -> dict:
    """``wire.measure(doc)`` for a stored document, at most once per cached document.

    Always measured, never guessed from the file: indentation, UTF-8, normalization and Python's
    number spellings (1e9 reads back as 1000000000.0) make the file size inexact.
    """
    path = payload_path(cfg.data_dir, row["ktime_file"])
    with _DOC_CACHE_LOCK:
        ent = _DOC_CACHE.get(path)
        ent = ent if ent is not None and ent.get("doc") is doc else None
        if ent is not None and "measured" in ent:
            return ent["measured"]
    with stages.span("doc_measure"):
        sized = _wire.measure(doc)
    with _DOC_CACHE_LOCK:
        if ent is not None and _DOC_CACHE.get(path) is ent:
            ent["measured"] = sized
    return sized


def doc_memo(cfg: _OpConfig, row: dict, doc, name: str) -> Optional[dict]:
    """A dict that lives as long as the cached entry of ``doc`` (dropped with it when the file
    changes or the cache evicts it), for a value derived from the document alone and whatever
    the caller keys it by; None when ``doc`` is not the cached copy."""
    try:
        path = payload_path(cfg.data_dir, row["ktime_file"])
    except Exception:  # noqa: BLE001 - no stored file: nothing to keep a value beside
        return None
    with _DOC_CACHE_LOCK:
        ent = _DOC_CACHE.get(path)
        if ent is None or ent.get("doc") is not doc:
            return None
        return ent.setdefault(name, {})


def normalize_doc(doc):
    if isinstance(doc, dict):
        from ..ktime.model import dedupe_warnings, retired_warning
        doc["warnings"] = dedupe_warnings(doc.get("warnings"))
        if isinstance(doc.get("warnings_coded"), list):
            doc["warnings_coded"] = [w for w in doc["warnings_coded"] if not retired_warning(w)]
    if isinstance(doc, dict) and ("warnings_coded" not in doc
                                  or not coded_has_provenance(doc.get("warnings_coded"))):
        # older documents get the engine's classifier on read, so every stored run groups alike
        doc["warnings_coded"] = coded_warnings(doc.get("warnings"))
    s = doc.get("summary") if isinstance(doc, dict) else None
    if (isinstance(s, dict) and "loop_uncaptured" not in s and doc.get("capture_mode") != "hang"):
        # Derived once here (the cache holds the normalized document), not per page. ``derived``:
        # the stored headline lacks the warning, so the lens adds it.
        from .. import ktime_digest as _digest
        lu = _digest.loop_uncaptured_view(doc)
        if lu is not None:
            s["loop_uncaptured"] = dict(lu, derived=True)
    if isinstance(doc, dict):
        from .ktime_refusals import PRODUCER_LINES_AUTHOR, PRODUCER_LINES_KEY, user_producer_lines
        if doc.get(PRODUCER_LINES_KEY) != PRODUCER_LINES_AUTHOR:
            # stored before its producer lines were mapped: they are the split copy's line-table
            # lines, so they are read back under split_line / producer_split_line, never as the
            # author's (lesson agents 2026-10-16: "line 491" of a 487-line file)
            user_producer_lines(doc, b"", "", None, stamp=False)
    if isinstance(doc, dict) and isinstance(doc.get("hang"), dict):
        # a hang capture stored under older rules claims nothing today's engine would not
        from ..ktime import hang as _hang
        _hang.recheck(doc)
    return doc


def _load_doc(cfg: _OpConfig, row: dict):
    """The stored document of ``row``, cached while the file is unchanged; raises like a plain read."""
    with _DOC_CACHE_LOCK:
        epoch = _MEMO_EPOCH
    path = payload_path(cfg.data_dir, row["ktime_file"])
    sig = _stat_sig(path)
    with _DOC_CACHE_LOCK:
        ent = _DOC_CACHE.get(path)
        if ent is not None and ent["sig"] == sig:
            _DOC_CACHE.move_to_end(path)
            stages.note(ktime_doc_cache_hits=1)
            return ent["doc"]
    with stages.span("doc_read"):
        with open(path, "rb") as f:
            raw = f.read()
    with stages.span("doc_load"):
        doc = normalize_doc(json.loads(raw))
    stages.note(ktime_doc_cache_misses=1, ktime_doc_bytes=len(raw))
    with _DOC_CACHE_LOCK:
        if epoch != _MEMO_EPOCH:
            return doc
        _DOC_CACHE[path] = {"sig": sig, "doc": doc, "row": row,
                            "bytes": len(raw) * _DOC_DECODED_PER_RAW_BYTE}
        _DOC_CACHE.move_to_end(path)
        if isinstance(row.get("id"), str):
            _RUN_PATH[row["id"]] = path
        while len(_DOC_CACHE) > _DOC_CACHE_MAX_ENTRIES or (
                len(_DOC_CACHE) > 1
                and sum(e["bytes"] for e in _DOC_CACHE.values()) > _DOC_CACHE_MAX_BYTES):
            gone, _ = _DOC_CACHE.popitem(last=False)
            for run in [r for r, p in _RUN_PATH.items() if p == gone]:
                del _RUN_PATH[run]
    return doc


def _cached_lifetime_note(run_id) -> Optional[dict]:
    with _DOC_CACHE_LOCK:
        ent = _DOC_CACHE.get(_RUN_PATH.get(run_id)) if run_id in _RUN_PATH else None
        return ent.get("lifetime_note") if ent else None


def _keep_lifetime_note(run_id, got: dict) -> None:
    with _DOC_CACHE_LOCK:
        ent = _DOC_CACHE.get(_RUN_PATH.get(run_id)) if run_id in _RUN_PATH else None
        if ent is not None:
            ent["lifetime_note"] = got


def _cached_row(run_id: str, name, function, patch_id):
    """A cached run's catalog row if its file is unchanged and it matches every filter, else None."""
    with _DOC_CACHE_LOCK:
        path = _RUN_PATH.get(run_id)
        ent = _DOC_CACHE.get(path) if path else None
        row = ent["row"] if ent else None
    if row is None:
        return None
    try:
        if _stat_sig(path) != ent["sig"]:
            return None
    except OSError:
        return None
    if (name is not None and row.get("artifact") != name) \
            or (function is not None and row.get("function") != function) \
            or (patch_id is not None and row.get("patch_id") != patch_id):
        return None
    return row


def _failure_record(cfg: _OpConfig, rid: str, body: dict) -> Tuple[int, dict]:
    """ktime_get {run_id: "rf_..."}: the failure journal's whole record of a run that stored nothing."""
    named = sorted(k for k in ("name", "function", "patch_id", "list_only",
                               "warp_format", "warps_page", "summary_only")
                   if k in body)
    if named:
        return req400(f"a failed run's record (rf_…) has no document to page or "
                       f"filter: send run_id alone (not {', '.join(named)})")
    from . import failed_runs
    rec, why = failed_runs.read_full(cfg.data_dir, rid)
    if rec is None:
        return 404, {"ok": False, "stage": "request", "code": "unknown_run",
                     "error": why or f"no failed run {rid!r}",
                     "hint": "runs {name} lists the stored and the failed runs"}
    return 200, {"ok": True, "stage": "ktime-failure", "run_id": rid,
                 "name": rec.get("artifact"), "function": rec.get("function"),
                 **({"launch_plan_mismatch": rec["launch_plan_mismatch"]}
                    if rec.get("launch_plan_mismatch") else {}),
                 "failed_run": rec}
