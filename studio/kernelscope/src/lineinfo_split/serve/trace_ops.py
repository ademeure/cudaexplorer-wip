"""Stored CUDA value traces, read back in pages an agent can afford:
``trace_list`` (the catalog, newest first), ``trace_get`` (a trace's verdict and
the waveform's lanes x instances, via trace_view, filtered and paged),
``trace_diff`` (two traces aligned by trace.diff_traces, stored as ``tdiff@1``)
and ``trace_explain`` (explain.py over stored traces, nothing recaptured).

``/api/trace`` stores each trace (often tens of MB) as a capture item whose row
tindex lists (captures.py).
All four are hermetic, and a trace file is served only when its bytes hash to
the catalog's ``trace_sha256`` (else ``trace_stale``).
"""
from __future__ import annotations

import collections
import contextlib
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from typing import List, Optional, Tuple

from rsi_core import forksafe

from .. import captures, items
from .. import json_indent, trace as trace_mod
from ..stamps import stamp_key, utc_stamp
from ..statkey import stat_key
from .. import trace_view as tv
from . import plan_versions
from .math_ab import lead_with_math_warning, version_nvcc_flags
from .validate import _OpConfig, _ms, _sanitize_name, refuse, unknown_keys

__all__ = ["_op_trace_list", "_op_trace_get", "_op_trace_diff", "_op_trace_explain",
           "TRACE_LIST_KEYS", "TRACE_GET_KEYS", "TRACE_DIFF_KEYS", "TRACE_EXPLAIN_KEYS"]

TRACE_LIST_KEYS = frozenset({"name", "function", "kind", "limit", "offset", "format"})
TRACE_GET_KEYS = frozenset({"id", "name", "function", "warp", "lanes", "lines", "parts",
                            "iter", "offset", "limit", "format", "side"})
BLOCK_SIDES = ("sass", "ref")
TRACE_DIFF_KEYS = frozenset({"a", "b", "threads", "store"})
TRACE_EXPLAIN_KEYS = frozenset({"id", "name", "function", "against", "sources"})

LIST_KINDS = ("trace", "diff", "all")
LIST_FORMATS = ("text", "json")
LIST_DEFAULT, LIST_MAX = 50, 1000
GET_DEFAULT, GET_MAX = 64, 4096
# per-thread lines in trace_diff's text (diverging threads first)
DIFF_THREADS_DEFAULT, DIFF_THREADS_MAX = 16, 4096
THREADS_MAX_LANES = 4
_TINDEX = "tindex.json"
_TINDEX_SCHEMA = "lineinfo-split/tindex@1"

# (path, stat identity, trace_sha256) -> (bytes, parsed trace), read only. Bytes are hashed on every
# read; only the parse is saved. Two entries: a trace can be hundreds of MB.
_CACHE: "collections.OrderedDict[tuple, tuple]" = forksafe.fresh(collections.OrderedDict())
_CACHE_MAX = 2
# a parse takes 10-20x the JSON bytes: bigger files are parsed per request,
# and kept files total at most twice this
_CACHE_FILE_MAX = 64 << 20
_CACHE_LOCK = forksafe.fresh(threading.Lock())
_MEMO_EPOCH = 0


def _req400(msg: str, code: str = "bad_request") -> Tuple[int, dict]:
    return refuse(400, "request", code, msg)


def _read_json(path: str) -> Optional[dict]:
    try:
        with items.views.open_file(path) as f:
            got = json.load(f)
        return got if isinstance(got, dict) else None
    except (OSError, ValueError):
        return None


def _safe_file(data_dir: str, filename) -> Optional[str]:
    """A catalog row's file as a path under the data dir (captures.data_file), or None."""
    return captures.data_file(data_dir, filename)


def _tindex(cfg: _OpConfig, *, kernel=None) -> Tuple[Optional[dict], Optional[Tuple[int, dict]]]:
    from ..json_indent import json_sanitize
    _schema, lists = captures.VIEW_ROWS['tindex']
    doc = {'schema': _TINDEX_SCHEMA}
    for key, kind, typ in lists:
        doc[key] = captures.rows(cfg.data_dir, kind, typ, kernel=kernel)
    return json_sanitize(doc), None


def _str_filter(body: dict, key: str):
    v = body.get(key)
    if v is not None and (not isinstance(v, str) or not v):
        return None, _req400(f"'{key}' must be a non-empty string or absent")
    return v, None


def _page_args(body: dict, default: int, cap: int):
    offset, limit = body.get("offset", 0), body.get("limit", default)
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        return None, _req400("'offset' must be an int >= 0")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= cap:
        return None, _req400(f"'limit' must be an int 1..{cap}")
    return (offset, limit), None


def _newest_first(rows: list) -> list:
    """Catalog rows newest first by created_at, the later row on a tie."""
    return [r for _i, r in sorted(enumerate(rows), key=lambda x: (
        stamp_key(x[1].get("created_at")), x[0]), reverse=True)]


def _flags(row: dict) -> str:
    out = []
    if row.get("deadlock"):
        out.append(row.get("hang_verdict") or "deadlock")
    for key in ("overflow", "cap_reached"):
        if row.get(key):
            out.append(key)
    if (row.get("device_cap") or {}).get("truncated"):
        out.append("device_cap")
    bt = row.get("block_trace")
    if isinstance(bt, dict):
        out.append(f"block:{bt.get('side')}")
    if isinstance(row.get("seeded"), dict):
        out.append("recorded")              # a tutorial recording
    differs = plan_versions.listed(row).get("plan_differs")
    if differs:
        out.append("plan_differs:" + "+".join(differs))
    return ",".join(out)


_TRACE_COLUMNS = ("id", "created_at", "artifact", "kernel", "records", "subexprs",
                  "flags", "version_id")
_DIFF_COLUMNS = ("file", "created_at", "artifact", "a", "b", "kind", "verdict",
                 "a_trace_id", "b_trace_id")


def _diff_verdict(row: dict) -> str:
    v = row.get("verdict")
    if isinstance(v, dict) and isinstance(v.get("text"), str):
        return v["text"]
    # a row stored before the verdict keeps its old words
    if (row.get("inputs") or {}).get("same") is False:
        return "inputs differ"
    if row.get("n_compared") == 0 and not row.get("exit_moved"):   # a row from before the field holds no count
        return "nothing compared" if row.get("n_paired") else "nothing paired"
    if row.get("identical"):
        return "identical" if row.get("complete", True) else "identical (partial)"
    fl = row.get("first_line")
    return f"differs (first at line {fl})" if fl is not None else "differs"


def _op_trace_list(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """The stored CUDA value traces (and trace diffs), newest first: one row each."""
    t0 = time.monotonic()
    err = unknown_keys(body, TRACE_LIST_KEYS, "trace_list")
    if err is not None:
        return err
    name, err = _str_filter(body, "name")
    if err is not None:
        return err
    function, err = _str_filter(body, "function")
    if err is not None:
        return err
    kind = body.get("kind", "trace")
    if kind not in LIST_KINDS:
        return _req400(f"'kind' must be one of {list(LIST_KINDS)}")
    fmt = body.get("format", "text")
    if fmt not in LIST_FORMATS:
        return _req400(f"'format' must be one of {list(LIST_FORMATS)}")
    got, err = _page_args(body, LIST_DEFAULT, LIST_MAX)
    if err is not None:
        return err
    offset, limit = got
    idx, err = _tindex(cfg, kernel=name)
    if err is not None:
        return err
    rows = []
    if kind in ("trace", "all"):
        for r in _newest_first([r for r in idx.get("kernels") or [] if isinstance(r, dict)]):
            if name is not None and r.get("artifact") != name:
                continue
            if function is not None and function not in (r.get("kernel"), r.get("symbol")):
                continue
            row = {"kind": "trace", "id": r.get("id"), "created_at": r.get("created_at"),
                   "artifact": r.get("artifact"), "kernel": r.get("kernel"),
                   "records": r.get("records"), "subexprs": r.get("subexprs"),
                   "flags": _flags(r), "version_id": r.get("version_id"),
                   # only when true, as the stored row says it: a trace of a verbatim build
                   **({"verbatim": True} if r.get("verbatim") else {})}
            if isinstance(r.get("block_trace"), dict):
                row["side"] = r["block_trace"].get("side")
            if isinstance(r.get("seeded"), dict):
                # a tutorial recording: steps name it by id
                row["seeded"] = r["seeded"]
            row.update(plan_versions.listed(r))
            row["read"] = {"op": "trace_get", "id": r.get("id")}      # the call that reads it whole
            rows.append(row)
    if kind in ("diff", "all"):
        for r in _newest_first([r for r in idx.get("tdiffs") or [] if isinstance(r, dict)]):
            if name is not None and r.get("artifact") != name:
                continue
            if function is not None and function not in (r.get("a"), r.get("b"),
                                                         r.get("kernel")):
                continue
            rows.append({"kind": "diff", "file": r.get("file"),
                         "created_at": r.get("created_at"), "artifact": r.get("artifact"),
                         "a": r.get("a"), "b": r.get("b"), "diff_kind": r.get("kind"),
                         "verdict": _diff_verdict(r), "a_trace_id": r.get("a_trace_id"),
                         "b_trace_id": r.get("b_trace_id"),
                         **{k: True for k in ("a_verbatim", "b_verbatim") if r.get(k)}})
    if kind == "all":
        # one newest-first order over traces and diffs; created_at has second
        # resolution, so the file's mtime breaks ties
        def _mtime(r):
            p = _safe_file(cfg.data_dir, r.get("file") or "")
            try:
                return os.stat(p).st_mtime_ns if p else 0
            except OSError:
                return 0
        file_of = {r.get("id"): r.get("file") for r in idx.get("kernels") or []
                   if isinstance(r, dict)}
        for r in rows:
            r["_t"] = (stamp_key(r.get("created_at")),
                       _mtime({"file": file_of.get(r.get("id")) if r["kind"] == "trace"
                               else r.get("file")}))
        rows.sort(key=lambda r: r["_t"], reverse=True)
        for r in rows:
            r.pop("_t")
    page = rows[offset:offset + limit]
    out = {"ok": True, "stage": "trace_list", "total": len(rows), "offset": offset,
           "count": len(page), "elapsed_ms": _ms(t0)}
    if offset + len(page) < len(rows):
        out["next_offset"] = offset + len(page)
    if fmt == "json":
        out["rows"] = page
        return 200, out
    # a column line whenever the row kind changes
    lines, last = [], None
    for r in page:
        cols = _TRACE_COLUMNS if r["kind"] == "trace" else _DIFF_COLUMNS
        if r["kind"] != last:
            lines.append("\t".join(cols))
            last = r["kind"]
        vals = [r.get("diff_kind") if c == "kind" else r.get(c) for c in cols]
        lines.append("\t".join("" if v is None else str(v) for v in vals))
    out["text"] = "\n".join(lines) + ("\n" if lines else "")
    out["how"] = ("trace_get {id} reads a trace; trace_diff {a, b} compares two; "
                  "trace_explain {id} explains one")
    return 200, out


def _resolve(cfg: _OpConfig, token, name, function, what: str, side=None):
    with _CACHE_LOCK:
        epoch = _MEMO_EPOCH
    """``(row, trace, None)`` for a trace id or file, or the newest trace of
    ``name`` (narrowed by ``function`` and a block trace's ``side``), else
    ``(None, None, refusal)``."""
    if isinstance(token, str) and token.startswith('tr_') and '.' not in token and captures._item_id(token):
        selected = captures.row(cfg.data_dir, captures.CAPTURE, captures.TRACE, token)
        rows = [selected] if selected is not None else []
    else:
        idx, err = _tindex(cfg, kernel=name)
        if err is not None:
            return None, None, err
        rows = [r for r in idx.get("kernels") or [] if isinstance(r, dict)]
    if token is not None:
        if not isinstance(token, str) or not token:
            return None, None, _req400(f"'{what}' must be a trace id (tr_…) or its file")
        hits = [r for r in rows if token in (r.get("id"), r.get("file"))]
        if len(hits) > 1:
            hits = _newest_first(hits)[:1]
        if not hits:
            return None, None, refuse(404, "request", "unknown_trace",
                                      f"no stored trace {token!r}",
                                      hint="trace_list {name} lists the stored traces")
        row = hits[0]
    else:
        if not isinstance(name, str) or not name:
            return None, None, _req400(f"pass '{what}' (a trace id from trace_list) or "
                                       "'name' (the artifact whose newest trace you want)")
        if function is not None and (not isinstance(function, str) or not function):
            return None, None, _req400("'function' must be a non-empty string or absent")
        hits = [r for r in rows if r.get("artifact") == name
                and (function is None or function in (r.get("kernel"), r.get("symbol")))]
        if hits and side is not None:
            hits = [r for r in hits if (r.get("block_trace") or {}).get("side") == side]
            if not hits:
                return None, None, refuse(
                    404, "request", "unknown_trace",
                    f"no block trace of {name!r}" + (f" function {function!r}" if function else "")
                    + f" has a {side!r} side stored",
                    hint="trace {name, function, scope: \"block\"} captures both paths; "
                         "trace_list {name} lists what is stored")
        if not hits:
            return None, None, refuse(
                404, "request", "unknown_trace",
                f"no CUDA value trace stored for {name!r}"
                + (f" function {function!r}" if function else "") + " yet",
                hint="trace {name, function} captures one")
        # the newest whose file is here: a newer one whose file was swept is skipped and named
        ordered = _newest_first(hits)
        here = [r for r in ordered if (lambda p: p is not None and os.path.isfile(p))(
            _safe_file(cfg.data_dir, r.get("file")))]
        if not here:
            return None, None, refuse(
                404, "trace", "trace_missing",
                f"the {len(ordered)} stored trace(s) of {name!r}"
                + (f" function {function!r}" if function else "")
                + " have no file on this serve",
                hint="trace {name, function} captures one (scope: \"block\" for a block "
                     "trace); trace_list {name} lists the stored ids")
        row = here[0]
        skipped = [r.get("id") for r in ordered[:ordered.index(row)]]
        if skipped:
            row = dict(row, _skipped=skipped)
    path = _safe_file(cfg.data_dir, row.get("file"))
    if path is None or not os.path.isfile(path):
        return None, None, refuse(404, "trace", "trace_missing",
                                  f"trace {row.get('id')!r}: its file {row.get('file')!r} "
                                  "is not on this serve",
                                  hint="trace_list {name} lists the stored ids; trace "
                                       "{name, function} captures a new one")
    # hash every read (a same-size edit with its mtime restored passes a stat); cache only the parse
    sig = stat_key(path)
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as e:
        return None, None, refuse(500, "trace", "trace_unreadable", f"{path}: {e}")
    want = row.get("trace_sha256")
    if not want or hashlib.sha256(raw).hexdigest() != want:
        return None, None, refuse(
            409, "trace", "trace_stale",
            f"trace {row.get('id')!r}: the file's bytes do not hash to the catalog's "
            "trace_sha256; refusing to answer from it", hint="trace it again")
    key = (path, sig, want)
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return row, hit[1], None
    size = len(raw)
    try:
        t = json.loads(raw)
    except ValueError as e:
        return None, None, refuse(500, "trace", "trace_unreadable", f"{row.get('file')}: {e}")
    del raw
    if not isinstance(t, dict) or t.get("schema") != "lineinfo-split/trace@1":
        return None, None, refuse(409, "trace", "trace_malformed",
                                  f"{row.get('file')} is not a lineinfo-split/trace@1 file")
    if size <= _CACHE_FILE_MAX and sig is not None and stat_key(path) == sig:
        with _CACHE_LOCK:
            if epoch != _MEMO_EPOCH:
                return row, t, None
            _CACHE[key] = (size, t)
            _CACHE.move_to_end(key)
            while len(_CACHE) > _CACHE_MAX or \
                    sum(n for n, _t in _CACHE.values()) > 2 * _CACHE_FILE_MAX:
                _CACHE.popitem(last=False)
    return row, t, None


def _copy_for_view(t: dict) -> dict:
    """A shallow copy that normalize_lane_iters may renumber without touching the cached parse."""
    if t.get("lane_iters") or t.get("collapsed"):
        return t
    out = dict(t)
    out["records"] = [dict(r) for r in t.get("records") or []]
    return out


def _op_trace_get(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """A stored CUDA value trace: its verdict and a page of the waveform (lanes x instances)."""
    t0 = time.monotonic()
    err = unknown_keys(body, TRACE_GET_KEYS, "trace_get")
    if err is not None:
        return err
    fmt = body.get("format", "matrix")
    if fmt not in tv.FORMATS:
        return _req400(f"'format' must be one of {list(tv.FORMATS)}: matrix (the "
                       "waveform as text), json (the instances as objects) or threads "
                       "(each lane's records in order)")
    warp = body.get("warp")
    if warp is not None and (isinstance(warp, bool) or not isinstance(warp, int) or warp < 0):
        return _req400("'warp' must be a warp index (int) or absent (the first)")
    filters = {}
    for key in ("lanes", "lines", "parts", "iter"):
        try:
            filters[key] = tv.parse_intervals(body.get(key))
        except ValueError as e:
            return _req400(f"'{key}': {e} (\"0-7,16\", an int or a list of ints)")
    got, err = _page_args(body, GET_DEFAULT, GET_MAX)
    if err is not None:
        return err
    offset, limit = got
    side = body.get("side")
    if side is not None and side not in BLOCK_SIDES:
        return _req400(f"'side' must be one of {list(BLOCK_SIDES)}: a block trace's path (sass: "
                       "this kernel's, ref: its twin's), or absent")
    if side is not None and body.get("id") is not None:
        return _req400("'side' picks among the traces of a 'name'; with 'id' the id decides: "
                       "drop one")
    row, t, err = _resolve(cfg, body.get("id"), body.get("name"), body.get("function"), "id",
                           side=side)
    if err is not None:
        return err
    t = _copy_for_view(t)
    ws = tv.warps_of(t)
    if warp is not None and warp not in ws:
        return refuse(404, "request", "warp_not_traced",
                      f"warp {warp} has no records in trace {row.get('id')}; it holds "
                      f"warps {tv._lane_text(ws) or 'none'}",
                      detail={"warps": tv._lane_text(ws), "n_warps": len(ws)})
    insts, shown, all_lanes, w = tv.select(t, warp=warp, lanes=filters["lanes"],
                                           lines=filters["lines"], parts=filters["parts"],
                                           iters=filters["iter"])
    page = insts[offset:offset + limit]
    out = {"ok": True, "stage": "trace_get", "id": row.get("id"), "file": row.get("file"),
           "artifact": row.get("artifact"), "kernel": row.get("kernel"),
           "version_id": row.get("version_id"), "created_at": row.get("created_at"),
           **_trace_build(cfg, row, t),
           **({"launch_plan_mismatch": row["launch_plan_mismatch"]}
              if row.get("launch_plan_mismatch") else {}),
           "summary": tv.summary(t), "warp": w,
           "lanes": tv._lane_text(shown), "lanes_of_warp": len(all_lanes),
           "instances": {"offset": offset, "count": len(page), "matched": len(insts)},
           "elapsed_ms": 0}
    if offset + len(page) < len(insts):
        out["next_offset"] = offset + len(page)
    _bt = t.get("block_trace")
    _cap = _bt.get("capture") if isinstance(_bt, dict) else None
    _im = _cap.get("iteration_model") if isinstance(_cap, dict) else None
    if isinstance(_im, str) and _im:
        # a block trace keeping one firing keeps the last (iter 0)
        out["iteration_model"] = _im
    if isinstance(t.get("block_comparison"), dict):
        out["comparison"] = _block_comparison(cfg, row, t["block_comparison"])
    if row.get("_skipped"):
        out["skipped"] = {"ids": row["_skipped"][:8],
                          "why": "newer traces whose files are not on this serve"}
    if fmt == "matrix":
        out["text"] = tv.matrix_text(t, page, shown, first=offset)
    elif fmt == "json":
        out["rows"] = tv.instances_json(t, page, shown)
    else:
        from ..explain import _thread_waveform
        lanes = shown[:THREADS_MAX_LANES]
        sub_t = tv.threads_of(t, page, lanes, w)
        tids = sorted({r.get("tid") for r in sub_t["records"]})
        out["text"] = "\n".join(_thread_waveform(sub_t, tids, max_records=10 ** 9)) + "\n"
        out["lanes"] = tv._lane_text(lanes)
        if len(shown) > THREADS_MAX_LANES:
            out["note"] = (f"threads shows at most {THREADS_MAX_LANES} lanes; pass lanes "
                           "to pick them")
    out["elapsed_ms"] = _ms(t0)
    return 200, out


def _build_mode(cfg: _OpConfig, vid, name) -> Optional[str]:
    """The mode version ``vid`` of ``name`` was built in: "verbatim" (verify "off", every
    statement whole) or "split"; None when nothing says. look_measure.built_verbatim is the one
    rule: a build record says it alone, and only a record from before records said it has its
    artifact read (tens of MB on a megakernel), once per version. A version with no build record
    at all is read from its own artifact."""
    from ..versions import built_version, is_verbatim, resolve_snapshot
    from .look_measure import built_verbatim
    said = built_verbatim(cfg.data_dir, vid, name)
    if said is not None:
        return "verbatim" if said else "split"
    if built_version(cfg.data_dir, vid, name) is not None or not (isinstance(vid, str) and vid):
        return None
    try:
        _desc, art = resolve_snapshot(cfg.data_dir, vid, require_cubin=False, kernel=name)
    except Exception:                       # noqa: BLE001 — the record's answer stands
        return None
    return "verbatim" if is_verbatim(art) else None


def _trace_mode(cfg: _OpConfig, row: dict, t: dict) -> str:
    """The mode of the build a stored trace ran on, "verbatim" or "split": what the trace says
    (``verbatim``, true or false), else, for a trace from before traces said it, its build's."""
    if row.get("verbatim") or t.get("verbatim") is True:
        return "verbatim"
    if t.get("verbatim") is False:
        return "split"
    return _build_mode(cfg, row.get("version_id"), row.get("artifact")) or "split"


def _mixed_modes(mode_a: str, mode_b: str) -> Optional[dict]:
    """``{a, b, note}`` when traces A and B ran on builds of different modes (_trace_mode), as the
    server compare's compare_ops.mixed_modes says it of two builds; else None."""
    if mode_a == mode_b:
        return None
    return {"a": mode_a, "b": mode_b, "note": (
        f"A ran on a {mode_a} build and B on a {mode_b} build. A verbatim build (verify \"off\") "
        "keeps every statement whole and its trace records the plain split, while a line-split "
        "build's trace keeps whole what that build kept whole, so a sub-expression only one side "
        "records is not a change to the source.")}


def _trace_build(cfg: _OpConfig, row: dict, t: dict) -> dict:
    """``build_mode``, the mode of the build a stored trace ran on, and ``other_build`` when that
    build is not its kernel's current one: a trace of another build, of the other mode above all,
    shows values that build computed, which no part of the current build joins."""
    from .. import versions
    name, vid = row.get("artifact"), row.get("version_id")
    mode = _trace_mode(cfg, row, t)
    out = {"build_mode": mode}
    try:
        current = versions.alias_version_id(cfg.data_dir, f"{name}.json") if name else None
    except Exception:                       # noqa: BLE001 — a note only
        current = None
    if not current or not vid or versions.content_id(current) == versions.content_id(vid):
        return out
    now = _build_mode(cfg, current, name)
    out["other_build"] = {
        "version_id": vid, "build_mode": mode, "current_version_id": current,
        **({"current_build_mode": now} if now else {}),
        "note": (f"this trace ran on {vid}, a {mode} build, not on {name}'s current build {current}"
                 + (f" ({now})" if now else "") + ": its values are that build's"
                 + (", and a trace of one mode joins no part of a build of the other"
                    if now and now != mode else "")
                 + f"; trace {{name: {name!r}}} captures the current build")}
    return out


def _block_comparison(cfg: _OpConfig, row: dict, stored: dict) -> dict:
    """A block trace's SASS side's stored comparison (blocktrace_ops.persist), as the trace's live reply said it: with
    the stored diff's file and both sides' ids, which its row names because the sides are stored before it."""
    diffs = [r for r in captures.rows(cfg.data_dir, captures.COMPARE, captures.TDIFF, kernel=row.get("artifact"))
             if r.get("kind") == "block_trace" and r.get("a_trace_id") == row.get("id")]
    newest = diffs[-1] if diffs else {}
    return {**stored, **({"file": newest["file"]} if newest.get("file") else {}),
            "sides": {"sass": row.get("id"), "ref": newest.get("b_trace_id")}}


def _op_trace_diff(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Diff two stored CUDA value traces: first divergence, dataflow context, per-thread; stored as tdiff@1."""
    t0 = time.monotonic()
    err = unknown_keys(body, TRACE_DIFF_KEYS, "trace_diff")
    if err is not None:
        return err
    threads = body.get("threads", DIFF_THREADS_DEFAULT)
    if isinstance(threads, bool) or not isinstance(threads, int) \
            or not 0 <= threads <= DIFF_THREADS_MAX:
        return _req400(f"'threads' must be an int 0..{DIFF_THREADS_MAX} (per-thread lines "
                       "in the text)")
    store = body.get("store", True)
    if not isinstance(store, bool):
        return _req400("'store' must be true (write the tdiff@1 into the catalog, the "
                       "default) or false (answer only: a page's compare with a state)")
    for side in ("a", "b"):
        if not isinstance(body.get(side), str) or not body[side]:
            return _req400(f"'{side}' must be a stored trace id (tr_…) or file: a = the "
                           "reference, b = the trace under test")
    ra, ta, err = _resolve(cfg, body["a"], None, None, "a")
    if err is not None:
        return err
    rb, tb, err = _resolve(cfg, body["b"], None, None, "b")
    if err is not None:
        return err
    for row, t in ((ra, ta), (rb, tb)):
        why = trace_mod.trace_diff_problem(t)
        if why:
            return refuse(409, "trace", "trace_malformed",
                          f"trace {row.get('id')!r} cannot be diffed: {why}")
    why = trace_mod.iteration_models_differ(ta, tb)
    if why:
        return refuse(409, "trace", "iteration_models_differ",
                      f"traces {ra.get('id')!r} (A) and {rb.get('id')!r} (B) cannot be diffed: {why}")
    # diff_traces renumbers a legacy trace in place: diff copies
    td = trace_mod.diff_traces(_copy_for_view(ta), _copy_for_view(tb))
    s = td["summary"]
    # never silently: traces of a verbatim and a line-split build record different splits
    modes = {"a": _trace_mode(cfg, ra, ta), "b": _trace_mode(cfg, rb, tb)}
    mixed = _mixed_modes(modes["a"], modes["b"])
    fname = None
    if store:
        fname = _store_tdiff(cfg, ra, rb, td, s, modes)
    from ..cli import _tdiff_exit
    one = s["verdict"]
    verdict = {0: "identical", 1: "differ", 4: "identical over the captured records only",
               5: "inputs differ: no verdict",
               6: "nothing compared: no verdict" if one.get("reason") == "nothing_compared"
               else "nothing paired: no verdict" if one.get("reason") == "nothing_paired"
               else one["text"],
               }.get(_tdiff_exit(s), "differ")
    fd = s.get("first_diff")
    return 200, lead_with_math_warning({
        "ok": True, "stage": "trace_diff", "file": fname, "stored": bool(store),
        "a": ra.get("id"), "b": rb.get("id"),
        "verdict": verdict, "outcome": one["outcome"], "verdict_text": one["text"],
        "identical": s.get("identical"), "complete": s.get("complete", True),
        "threads_compared": s.get("threads_compared"),
        "threads_diverged": s.get("threads_diverged"),
        "n_compared": s.get("n_compared"), "n_equal": s.get("n_equal"), "n_paired": s.get("n_paired"),
        "first_diff": json_indent.json_sanitize(
            {k: fd.get(k) for k in ("tid", "line", "text", "iter", "a_value", "b_value")}
        ) if fd else None,
        "a_verbatim": modes["a"] == "verbatim", "b_verbatim": modes["b"] == "verbatim",
        **({"mixed_modes": mixed} if mixed else {}),
        "text": ((mixed["note"] + "\n\n") if mixed else "")
        + trace_mod.to_text_diff(td, per_thread_max=threads),
        "elapsed_ms": _ms(t0)},
        *(version_nvcc_flags(cfg.data_dir, row.get("version_id")) for row in (ra, rb)))


def _store_tdiff(cfg: _OpConfig, ra: dict, rb: dict, td: dict, s: dict, modes: dict) -> str:
    """Write a tdiff@1 under the data dir, register it in ``tdiffs``, return its name. ``modes``:
    each side's build mode (_trace_mode), which the row names when a side is verbatim."""
    body_bytes = json.dumps(json_indent.json_sanitize(td), sort_keys=True,
                            separators=(",", ":"), ensure_ascii=False,
                            allow_nan=False).encode()
    sha = hashlib.sha256(body_bytes).hexdigest()
    fname = (f"{_sanitize_name(str(ra.get('artifact') or 'trace'))}__"
             f"{_sanitize_name(str(ra.get('id')))}_vs_{_sanitize_name(str(rb.get('id')))}"
             f".{sha[:10]}.tdiff.json")
    row = captures.publish_tdiff(cfg.data_dir, fname, body_bytes, {
        "name": f"{ra.get('kernel')} vs {rb.get('kernel')}",
        "a": ra.get("kernel"), "b": rb.get("kernel"), "kind": "trace_diff",
        "artifact": ra.get("artifact"), "a_trace_id": ra.get("id"),
        "b_trace_id": rb.get("id"), "identical": s.get("identical"),
        "complete": s.get("complete", True), "partial": s.get("partial"),
        "inputs": s.get("inputs"), "threads_diverged": s.get("threads_diverged"),
        "first_line": (s["first_diff"] or {}).get("line") if s.get("first_diff") else None,
        "n_compared": s.get("n_compared"), "n_paired": s.get("n_paired"), "verdict": s.get("verdict"),
        "tdiff_sha256": sha, "created_at": utc_stamp(),
        **({"exit_moved": s["exit_moved"]} if s.get("exit_moved") else {}),
        # only when true, so a diff of two line-split traces keeps the row it had
        **{f"{side}_verbatim": True for side, mode in modes.items() if mode == "verbatim"}},
        kernel=str(ra.get("artifact") or ""))
    del body_bytes
    _prune_diffs(cfg.data_dir, kernel=str(ra.get("artifact") or ""))
    return row["file"]


# diffs trace_diff keeps per artifact (its own rows only)
DIFFS_KEPT = 50


def _prune_diffs(data_dir: str, keep: Optional[int] = None, *, kernel=None) -> None:
    """Keep trace_diff's own diffs (``kind: trace_diff`` with a ``tdiff_sha256``) to the newest
    ``keep`` per artifact. Advisory: a failure never fails the diff."""
    keep = DIFFS_KEPT if keep is None else keep
    with contextlib.suppress(OSError, items.ItemError):
        captures.cap(data_dir, captures.COMPARE, captures.TDIFF, ("artifact",), keep,
                     kernel=kernel, select=lambda r: r.get("kind") == "trace_diff"
                     and bool(r.get("tdiff_sha256")))


def _source_file(tmp: str, t: dict, kernel: str) -> str:
    """Write the traced source text into ``tmp`` and return its path: the
    bundle must split what was traced, not a source edited since."""
    base = os.path.basename(str(t.get("source_file") or "")) or f"{_sanitize_name(kernel)}.cu"
    path = os.path.join(tmp, base)
    with open(path, "w") as f:
        f.write(t.get("source") or "")
    return path


def _op_trace_explain(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """explain over STORED traces: verdict, stuck frontier, NaN/Inf and the dependency chain (vs a reference with against)."""
    t0 = time.monotonic()
    err = unknown_keys(body, TRACE_EXPLAIN_KEYS, "trace_explain")
    if err is not None:
        return err
    sources = body.get("sources", True)
    if not isinstance(sources, bool):
        return _req400("'sources' must be true or false (the source and split listings)")
    row, t, err = _resolve(cfg, body.get("id"), body.get("name"), body.get("function"), "id")
    if err is not None:
        return err
    against = body.get("against")
    ref_row = ref = None
    if against is not None:
        ref_row, ref, err = _resolve(cfg, against, None, None, "against")
        if err is not None:
            return err
        # the explain diffs the reference (A) against this trace (B), record by record
        why = trace_mod.iteration_models_differ(ref, t)
        if why:
            return refuse(409, "trace", "iteration_models_differ",
                          f"trace {row.get('id')!r} (B, the id trace) cannot be explained against "
                          f"{ref_row.get('id')!r} (A, the against trace): {why}")
    for r, tr in ((row, t), (ref_row, ref)):
        if tr is not None and not isinstance(tr.get("source"), str):
            return refuse(409, "trace", "no_source",
                          f"trace {r.get('id')!r} carries no source text to split")
    from .. import explain as ex
    from .patches import _find_source
    live = _find_source(cfg, row.get("artifact") or "")
    extra = [os.path.dirname(live)] if live else []
    tmp = tempfile.mkdtemp(prefix="ks_explain_")
    try:
        if ref is None:
            path = _source_file(tmp, t, row.get("kernel") or "k")
            got = ex.build_single_bundle(
                path, row.get("kernel"), t.get("arch"), t.get("grid"), t.get("block"), 0,
                trace=tv.numeric_copy(t), includes=[tmp] + extra, layers=False,
                sources=sources)
        else:
            da, db = os.path.join(tmp, "a"), os.path.join(tmp, "b")
            os.makedirs(da)
            os.makedirs(db)
            a_path = _source_file(da, ref, ref_row.get("kernel") or "k")
            b_path = _source_file(db, t, row.get("kernel") or "k")
            ref_live = _find_source(cfg, ref_row.get("artifact") or "")
            a_extra = [os.path.dirname(ref_live)] if ref_live else []
            # --against is the reference (A); the trace asked about is B
            got = ex.build_diff_bundle(
                a_path, ref_row.get("kernel"), b_path, row.get("kernel"), t.get("arch"),
                t.get("grid"), t.get("block"), 0,
                traces=(tv.numeric_copy(ref), tv.numeric_copy(t)),
                includes=([da] + a_extra, [db] + extra), layers=False, sources=sources)
    except Exception as e:                       # the split can refuse a source
        return refuse(200, "explain", "explain_failed", f"{type(e).__name__}: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if "error" in got:
        return refuse(200, "explain", "explain_failed", str(got["error"]))
    data = got.get("data") or {}
    # the reference (A, against) and the trace asked about (B), as the bundle names them
    mode_b = _trace_mode(cfg, row, t)
    mode_a = _trace_mode(cfg, ref_row, ref) if ref_row else None
    mixed = _mixed_modes(mode_a, mode_b) if ref_row else None
    return 200, {"ok": True, "stage": "trace_explain", "id": row.get("id"),
                 "against": ref_row.get("id") if ref_row else None,
                 "mode": data.get("mode"), "verdict": data.get("verdict"),
                 "aligned": data.get("aligned"), "verbatim": mode_b == "verbatim",
                 **({"against_verbatim": mode_a == "verbatim"} if ref_row else {}),
                 **({"mixed_modes": mixed} if mixed else {}),
                 "markdown": (f"> {mixed['note']}\n\n" + (got.get("markdown") or "")
                              if mixed else got.get("markdown")),
                 "elapsed_ms": _ms(t0)}
