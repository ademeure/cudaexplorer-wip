"""A short journal of runs that failed before they could be stored.

A stored run (sassrun, ktime, profile, sasstrace, a bench_pair's pair) is an rindex row; one that
fails on the way, usually at the GPU boundary, stores nothing and used to leave
only an op-log line without its words. Each failure of a ``KINDS`` op past
request validation gets a row (id ``rf_`` + hex, never a run id) with the op's
``stage``, ``code``, ``error`` and ``hint``, appended from the dispatch tail.
The newest ``KEEP`` stay, except in a person's backend, where their size limit
(serve/usage.py) removes the oldest instead. ``runs`` lists them beside stored runs and
``sass_trace_get`` names them when no trace was stored.

Each row is a ``failed`` item of the row's kernel, so kernel removal
and expiry take it like any run. The journal is advisory: a failed write never changes the op's
answer, and an unreadable item lists nothing rather than refusing. Rows keep ``ERROR_CHARS`` of the
error; the whole ``error``, ``hint``, ``detail`` and ``phase`` go to the item's ``full.json``
(bounded by ``FULL_MAX_BYTES``, ``detail`` cut first), read by ``ktime_get {run_id: "rf_..."}`` via
:func:`read_full`.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import List, Optional, Tuple

from ..stamps import utc_stamp

SCHEMA = "lineinfo-split/failed-runs@1"
KIND = "failed"
# op -> the rindex kind its stored run would have
KINDS = {"sassrun": "sassrun", "ktime": "ktime", "profile": "profile",
         "sass_trace": "sasstrace", "bench_pair": "pair"}
KEEP = 200
ERROR_CHARS = 1200
HINT_CHARS = 400
# a journal bigger than this is not read (KEEP rows are far under it)
_MAX_BYTES = 4 * 1024 * 1024
# the whole-text file inside each item, and its bound
FULL_SCHEMA = "lineinfo-split/failed-run@1"
from ..items.run_items import FAILED_FULL_FILE as FULL_FILE
FULL_MAX_BYTES = 256 * 1024
# other string fields (artifact, function, actor) are cut too, keeping row and file bounded
ROW_FIELD_CHARS = 512
# not failed runs: a malformed request (nothing ran), ``done`` (rindex has it),
# a busy lane, a cancel, ``ktime-check`` (blockers are its answer), and ``build_unadmitted``
# (nothing that needs the proof ran, and the personal front sends it once more as a build where it can:
# phased.unadmitted_refusal)
_NOT_A_RUN_STAGES = frozenset({"request", "dry-run", "done", "busy", "cancelled",
                               "ktime-check", "build_unadmitted"})


def _cut(text, n: int) -> Optional[str]:
    if not isinstance(text, str) or not text:
        return None
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n - 1] + "…"


# the most of an op's own words a filled-in ``error`` quotes
WORDS_CHARS = 2000


def error_words(tool: str, payload: dict) -> str:
    """The ``error`` for a refusal that gave none: the op's ``stderr``,
    ``errors``, ``reason`` or ``message``, else a sentence saying so. Shared by
    the /mcp reply (mcp_binding._refusal_words), the op log and this journal."""
    stage = payload.get("stage") if isinstance(payload.get("stage"), str) else None
    said = None
    for key in ("stderr", "errors", "reason", "message"):
        v = payload.get(key)
        if isinstance(v, list):
            v = "; ".join(str(x) for x in v[:5])
        if isinstance(v, str) and v.strip():
            said = f"{key}: " + " ".join(v.split())[:WORDS_CHARS]
            break
    where = f"at stage {stage!r}" if stage else "with no stage"
    return (f"{tool} failed {where}: {said}" if said else
            f"{tool} failed {where} and gave no error words; status "
            "(recent ops) and runs list it")


def answered(http: int, payload: dict, tool: str = "the operation") -> dict:
    """A failed answer as the client receives it, with the dispatcher's ``code``
    (``serve._with_refusal_code``) and :func:`error_words` filled in, so the op
    log and journal never disagree with the reply."""
    from . import _with_refusal_code
    out = dict(payload)
    if out.get("stage") == "done":
        return out                  # a finished verdict, not a refusal
    _with_refusal_code(http, out)
    err = out.get("error")
    if err is None or (isinstance(err, str) and not err.strip()):
        out["error"] = error_words(tool, out)
    return out


def error_text(err) -> Optional[str]:
    """An ``error`` as one log line: text as is, structured errors as JSON."""
    if err is None:
        return None
    if not isinstance(err, str):
        err = json.dumps(err, separators=(",", ":"), default=str)
    return err if err.strip() else None


def is_failed_run(op_name: str, payload) -> bool:
    if op_name not in KINDS or not isinstance(payload, dict):
        return False
    if payload.get("ok") is not False:
        return False
    if payload.get("dry_run") or payload.get("plan_only"):
        return False
    if payload.get("op_effects_persisted"):
        # stored, then its history write failed: runs lists it, status says why
        return False
    stage = payload.get("stage")
    return isinstance(stage, str) and bool(stage) and stage not in _NOT_A_RUN_STAGES


def _mode(op_name: str, body: dict, payload: dict) -> Optional[str]:
    if op_name != "sassrun":
        return None
    mode = payload.get("mode")
    if isinstance(mode, str) and mode:
        return mode
    if body.get("compare"):
        return "compare"
    if body.get("bench"):
        return "bench"
    return None


def row_for(op_name: str, body: dict, payload: dict, actor: str = "unknown") -> dict:
    """The journal row of one failed run (``body`` is the request). Its error and hint lose a KernelBox
    URL before they are cut (saved_endpoint.py), so a cut never leaves part of a host."""
    from .. import saved_endpoint
    body = body if isinstance(body, dict) else {}

    def pick(*vals):
        return next((v for v in vals if v is not None), None)

    where = payload.get("where") if isinstance(payload.get("where"), dict) else {}
    gpu = payload.get("gpu") if isinstance(payload.get("gpu"), dict) else {}
    name = pick(payload.get("name"), body.get("name"))
    function = pick(payload.get("function"), payload.get("kernel"), body.get("function"))
    patch_id = pick(payload.get("patch_id"), body.get("patch_id"))
    error = saved_endpoint.redact_text(error_text(payload.get("error")))
    row = {
        "id": "rf_" + hashlib.sha256(
            f"{time.time_ns()}:{os.getpid()}:{os.urandom(8).hex()}".encode()
        ).hexdigest()[:24],
        "kind": KINDS[op_name],
        "op": op_name,
        "created_at": utc_stamp(),
        "artifact": name if isinstance(name, str) else None,
        "function": function if isinstance(function, str) else None,
        "patch_id": patch_id if isinstance(patch_id, int)
        and not isinstance(patch_id, bool) else None,
        "gpu_type": pick(payload.get("gpu_type"), where.get("gpu_type"),
                         gpu.get("device_name"), body.get("gpu_type")),
        "ok": False,
        "stage": payload.get("stage") if isinstance(payload.get("stage"), str) else None,
        "code": payload.get("code") if isinstance(payload.get("code"), str) else None,
        "error": _cut(error, ERROR_CHARS),
        "actor": actor,
    }
    mode = _mode(op_name, body, payload)
    if mode:
        row["mode"] = mode
    hint = _cut(saved_endpoint.redact_text(payload.get("hint")), HINT_CHARS)
    if hint:
        row["hint"] = hint
    # a refusal's five or six words for a person (ktime/refusal_short.py): fixed sentences of ours
    if isinstance(payload.get("short"), str):
        row["short"] = payload["short"]
    for key in ("elapsed_ms", "killed"):
        if payload.get(key) is not None:
            row[key] = payload[key]
    from .plan_versions import listed
    row.update(listed(payload))
    if not isinstance(row["gpu_type"], str):
        row["gpu_type"] = None
    for key, value in list(row.items()):
        if key not in ("error", "hint") and isinstance(value, str) \
                and len(value) > ROW_FIELD_CHARS:
            row[key] = value[:ROW_FIELD_CHARS - 1] + "…"
    return row


def full_of(payload: dict) -> dict:
    """The per-record file's content: ``error`` and ``hint`` uncut, ``detail``, ``phase``."""
    out = {"error": error_text(payload.get("error")),
           "hint": payload.get("hint") if isinstance(payload.get("hint"), str) else None}
    for key in ("detail", "phase", "deadline", "build_memo", "launch_plan_mismatch"):
        if payload.get(key) is not None:
            out[key] = payload[key]
    return out


def _full_bytes(row: dict, full: dict) -> bytes:
    """The record file's bytes within FULL_MAX_BYTES: ``detail`` is cut to a
    head first (``detail_cut``); words are kept up to a sixteenth of the bound
    each (``words_cut``, which no real refusal reaches)."""
    def enc(d):
        return json.dumps(d, separators=(",", ":"), default=str).encode("utf-8")
    # the row's cut error is the journal's; the file has it whole
    doc = {"schema": FULL_SCHEMA, "id": row["id"],
           "row": {k: v for k, v in row.items() if k != "error"}, **full}
    data = enc(doc)
    if len(data) <= FULL_MAX_BYTES:
        return data
    cut = []
    for key in ("error", "hint"):
        v = doc.get(key)
        if isinstance(v, str) and len(v) > FULL_MAX_BYTES // 16:
            doc[key] = v[:FULL_MAX_BYTES // 16] + "…"
            cut.append(key)
    if cut:
        doc["words_cut"] = cut
    raw = json.dumps(doc.pop("detail", None), separators=(",", ":"), default=str)

    def with_head(room: int) -> bytes:
        return enc(dict(doc, detail_cut={"bytes": len(raw), "kept": room,
                                         "head": raw[:room]}))
    if len(enc(dict(doc, detail_cut={"bytes": len(raw), "kept": 0, "head": ""}))) \
            > FULL_MAX_BYTES:
        # beyond the bound the other facts go (said), so the file always fits
        doc["extras_cut"] = [k for k in ("phase", "deadline", "build_memo",
                                         "launch_plan_mismatch")
                             if doc.pop(k, None) is not None]
    # the longest head that fits (escaping makes byte counts irregular)
    lo, hi = 0, len(raw)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(with_head(mid)) <= FULL_MAX_BYTES:
            lo = mid
        else:
            hi = mid - 1
    return with_head(lo)


def record(data_dir: str, row: dict, full: Optional[dict] = None) -> None:
    """Store ``row`` as a ``failed`` item, keeping the newest ``KEEP`` outside a person's backend
    (inside one, their size limit removes the oldest). With ``full``, its whole text is the item's
    ``full.json`` and the row says ``full: true``. Raises on a write failure (the caller treats the
    journal as advisory)."""
    from .. import items, saved_endpoint
    from .validate import _sanitize_name
    # the error words keep a KernelBox URL as its endpoint's digest (saved_endpoint.py)
    clean = saved_endpoint.saved(row)
    doc, files = clean, None
    if full:
        doc = dict(clean, full=True)
        files = {FULL_FILE: _full_bytes(clean, saved_endpoint.saved(full))}
    art = row.get("artifact")
    # the kernel the op ran against: a request without a name is "live"'s, as the op reads it
    items.publish(data_dir, KIND, row["id"], doc, files,
                  kernel=_sanitize_name(art if isinstance(art, str) else ""))
    if full:
        row["full"] = True
    from rsi_core import serve_mode
    if serve_mode.is_private_backend():
        return    # a person's size limit (serve/usage.py) is the one rule in their workspace
    every = items.list_items(data_dir, KIND)
    if len(every) > KEEP:
        items.remove(data_dir, [(KIND, it["id"]) for it in every[:-KEEP]], retire_readers=False)


def read_full(data_dir: str, rid: str) -> Tuple[Optional[dict], Optional[str]]:
    """``(row with its whole text, None)``, or ``(None, why)`` when no failed run ``rid`` is
    kept."""
    from .. import items
    try:
        it = items.get(data_dir, KIND, rid) if isinstance(rid, str) else None
    except items.ItemError as e:
        if e.code != "bad_item_id":
            return None, f"failed run {rid!r} is unreadable: {e}"
        it = None
    if it is None:
        return None, (f"no failed run {rid!r} on this serve (it was never recorded, "
                      "or retention removed it)")
    out = dict(it["meta"])
    if out.get("full"):
        from ..items.views import read_json_stat
        fpath = items.path(data_dir, KIND, rid, FULL_FILE)
        doc, st = read_json_stat(fpath, FULL_MAX_BYTES)
        if st is not None and isinstance(doc, dict) \
                and doc.get("schema") == FULL_SCHEMA and doc.get("id") == rid:
            for key in ("error", "hint", "detail", "detail_cut", "words_cut",
                        "extras_cut", "phase", "deadline", "build_memo",
                        "launch_plan_mismatch"):
                if doc.get(key) is not None:
                    out[key] = doc[key]
            out["error_whole"] = True
        else:
            out["full_unreadable"] = (f"{fpath} is not this failure's record; "
                                      "the row's words are cut")
    return out, None


def read(data_dir: str, *, kernels=None) -> Tuple[Optional[List[dict]], Optional[str]]:
    """``(rows oldest first, None)``, or ``(None, why)`` when a kept one cannot be read."""
    from .. import items
    try:
        if kernels is None:
            got = items.list_items(data_dir, KIND)
        else:
            got = [item for kernel in sorted(set(kernels))
                   for item in items.list_items(data_dir, KIND, kernel=kernel)]
            got.sort(key=lambda item: (item['published_ns'], item['id']))
    except items.ItemError as e:
        return None, f"the failed runs of {data_dir} cannot be read: {e}"
    return [dict(it["meta"]) for it in got if isinstance(it.get("meta"), dict)], None


def verdict(row: dict, chars: int = 160) -> str:
    """``FAILED at <stage> (<code>): <error>``, cut to about ``chars``, then
    ``; plan differs: <keys>`` when the row has ``plan_differs``."""
    text = f"FAILED at {row.get('stage') or 'an unknown stage'}"
    if row.get("code"):
        text += f" ({row['code']})"
    if row.get("error"):
        text += ": " + (_cut(row["error"], chars) or "")
    if isinstance(row.get("plan_differs"), list) and row["plan_differs"]:
        # its state launched otherwise than under the plan it was made under
        text += "; plan differs: " + ", ".join(str(k) for k in row["plan_differs"])
    return text


__all__ = ["SCHEMA", "KIND", "KINDS", "KEEP", "is_failed_run", "row_for", "record",
           "read", "verdict", "answered", "error_words", "error_text",
           "full_of", "read_full", "FULL_FILE", "FULL_MAX_BYTES"]
