"""``POST /api/compare``: hermetic comparison of two catalogued artifacts or
immutable versions. Mutable aliases are snapshotted, provenance-matching traces
reused, and one ``comparison@1`` stored as a compare item that names its inputs and
carries its mindex row (captures.py).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from typing import Optional, Tuple

from .. import captures, items
from ..comparison import build_comparison, comparison_filename
from ..occupancy import canon_arch
from ..stamps import stamp_key
from ..versions import resolve_snapshot, snapshot_version
from .look_measure import verify_of
from .math_ab import lead_with_math_warning
from .validate import _OpConfig, _ms, advanced_arch_refusal, refuse, unknown_keys

_COMPARE_KEYS = frozenset({"a", "b", "trace_a", "trace_b", "sass_trace_a", "sass_trace_b",
                           "format", "changed_only", "limit"})
COMPARISON_GET_KEYS = frozenset({"comparison", "offset", "limit", "changed_only", "format",
                                 "series"})
_VIEW_FORMATS = ("text", "json")
ROWS_DEFAULT, ROWS_MAX = 64, 4096


def mixed_modes(art_a: dict, art_b: dict) -> Optional[dict]:
    """``{a, b, note}`` when the two sides were built in different verify modes (look_measure.verify_of),
    each side's mode and what that does to the match, else None."""
    a, b = verify_of(art_a), verify_of(art_b)
    if a == b:
        return None
    return {"a": a, "b": b, "note": (
        f"A was built with verify \"{a}\" and B with verify \"{b}\". A verbatim side (\"off\") has one part "
        "per statement where a split side has one per sub-expression, so their parts match by statement "
        "at best, and a part only the split side has is not a change to the source.")}


def _view_args(body: dict, fmt_default: str):
    fmt = body.get("format", fmt_default)
    if fmt not in _VIEW_FORMATS:
        return None, refuse(400, "request", "bad_request",
                            f"'format' must be one of {list(_VIEW_FORMATS)}")
    changed = body.get("changed_only", True)
    if not isinstance(changed, bool):
        return None, refuse(400, "request", "bad_request",
                            "'changed_only' must be true (rows whose SASS or values "
                            "changed) or false (every aligned row)")
    offset, limit = body.get("offset", 0), body.get("limit", ROWS_DEFAULT)
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        return None, refuse(400, "request", "bad_request", "'offset' must be an int >= 0")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= ROWS_MAX:
        return None, refuse(400, "request", "bad_request",
                            f"'limit' must be an int 1..{ROWS_MAX}")
    return (fmt, changed, offset, limit), None


def _view_page(view: dict, fmt: str, changed: bool, offset: int, limit: int) -> dict:
    """A page of aligned rows: the head, then rows as text or objects."""
    from ..comparison import comparison_head, comparison_rows, comparison_text
    rows = comparison_rows(view, changed_only=changed)
    page = rows[offset:offset + limit]
    out = {"head": comparison_head(view),
           "rows_page": {"offset": offset, "count": len(page), "matched": len(rows),
                         "changed_only": changed}}
    if offset + len(page) < len(rows):
        out["next_offset"] = offset + len(page)
    if fmt == "text":
        out["text"] = comparison_text(page)
    else:
        from ..versions import _strict_json
        out["rows"] = _strict_json(page)
    return out


class _UnknownTrace(Exception):
    """A named trace resolving to no single capture; ``ambiguous`` when it names
    several (not absence: no restart hint)."""

    def __init__(self, msg: str, ambiguous: bool = False):
        super().__init__(msg)
        self.ambiguous = ambiguous


def _read_json(path: str) -> Optional[dict]:
    try:
        with items.views.open_file(path, "rb") as f:
            # a kernel's artifact is its version's payload, which may be gzip-encoded
            got = json.loads(items.decode_payload(f.read()))
        return got if isinstance(got, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _safe_data_file(data_dir: str, filename: str) -> Optional[str]:
    """A catalog row's file as a path under the data dir (captures.data_file), or None."""
    return captures.data_file(data_dir, filename)


def _artifact_candidates(data_dir: str, token: str) -> list:
    from ..catalog_heads import picker_candidates
    return picker_candidates(data_dir, token)


def _live_cubin(cfg: _OpConfig, entry: dict) -> Optional[str]:
    fname = str(entry.get("file") or "")
    stem = fname[:-5] if fname.endswith(".json") else fname
    rel = cfg.cubins.get(stem) or os.path.join(stem, stem + ".cubin")
    path = os.path.join(cfg.workdir, rel)
    return path if os.path.isfile(path) else None


# the version spellings a side takes ("patch:1" must name "patch:k:p1")
_VERSION_FORMS = ("a side is an artifact name (its current build, or current:<name>), "
                  "a version id v_<24 hex> (a build's version_id), or a patch "
                  "patch:<name>:p<n> such as patch:k:p1 (patches {name} lists them)")


def _stored_side(desc: dict, snap, token: str):
    """A stored version as a side, or why it cannot be one."""
    from ..versions import is_slim, slim_refusal
    if snap is None and is_slim(desc):
        return None, slim_refusal(desc)          # a slim version's listing is built again first
    if not snap or snap.get("schema") != "lineinfo-split/artifact@1":
        return None, (409, {"ok": False, "stage": "resolve",
                            "error": f"version {token!r} has no readable artifact snapshot"})
    return (desc, snap, None), None


def _resolve_artifact(cfg: _OpConfig, token, side: str):
    if not isinstance(token, str) or not token:
        return None, (400, {"ok": False, "stage": "request",
                            "error": f"'{side}' must be an artifact filename "
                                     "or immutable version id"})
    # Catalogued names and current:<name> are mutable: freeze the bytes current
    # now. Immutable ids and patch aliases resolve to stored snapshots, so an
    # old snapshot cannot pin "current" after a rebuild.
    immutable_selector = token.startswith(("v_", "patch:"))
    if immutable_selector:
        # a side names no kernel: a version id names its one build
        desc, snap = resolve_snapshot(cfg.data_dir, token, kernel=None)
        if desc is not None:
            return _stored_side(desc, snap, token)
    current_token = token.removeprefix("current:")
    entries = _artifact_candidates(cfg.data_dir, current_token)
    if not entries and not immutable_selector:
        # keep a custom immutable alias no index selector claims
        desc, snap = resolve_snapshot(cfg.data_dir, token, kernel=None)
        if desc is not None:
            return _stored_side(desc, snap, token)
    if not entries:
        return None, (404, {"ok": False, "stage": "resolve", "code": "unknown_version",
                            "error": f"unknown {side} version {token!r}",
                            "hint": _VERSION_FORMS})
    if len(entries) != 1:
        return None, (409, {"ok": False, "stage": "resolve",
                            "error": f"{side} {token!r} matches {len(entries)} "
                                     "artifacts; pass the exact .json filename",
                            "matches": [e.get("file") for e in entries]})
    entry = entries[0]
    name = str(entry["file"]).removesuffix(".json")
    try:
        with items.heads.kernel_lock(cfg.data_dir, name, blocking=False):
            return _freeze_artifact(cfg, entry, side)
    except items.ItemError as e:
        status = 503 if e.code in ("family_lock_unavailable", "kernel_lock_unavailable") else 409
        return None, (status, {"ok": False, "stage": "snapshot", "code": e.code, "error": str(e)})


def _freeze_artifact(cfg: _OpConfig, entry: dict, side: str):
    """Read and freeze a current build while its kernel's write lock is held."""
    path = _safe_data_file(cfg.data_dir, entry.get("file"))
    from .validate import _stat_key
    art_stat = _stat_key(path) if path else None
    art = _read_json(path) if path else None
    if not art or art.get("schema") != "lineinfo-split/artifact@1":
        return None, (409, {"ok": False, "stage": "resolve",
                            "error": f"{side} artifact {entry.get('file')!r} "
                                     "is missing or not artifact@1"})
    try:
        # reuse_proven: ``art`` was just read and the cubin is the live one, so
        # a proven current version is reused
        desc = snapshot_version(
            cfg.data_dir, art, artifact_file=entry["file"],
            label=entry.get("kernel"), index_entry=entry,
            cubin_path=_live_cubin(cfg, entry), reuse_proven=True,
            art_stat=art_stat)
    except Exception as e:
        code = e.code if isinstance(e, items.ItemError) else None
        return None, (409, {"ok": False, "stage": "snapshot", **({"code": code} if code else {}),
                            "error": f"could not freeze {side}: "
                                     f"{type(e).__name__}: {e}"})
    return (desc, art, entry), None


def _source_sha16(trace: dict) -> Optional[str]:
    src = trace.get("source")
    if not isinstance(src, str):
        return None
    return hashlib.sha256(src.encode()).hexdigest()[:16]


def _payload_sha256(payload: dict, *, omit=()) -> str:
    body = {k: v for k, v in payload.items() if k not in set(omit)}
    return hashlib.sha256(json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False).encode()).hexdigest()


def _trace_capture(cfg: _OpConfig, version: dict, explicit, side: str,
                   *, direct: bool = False):
    """One catalog capture with its payload's version checked."""
    label = "direct SASS trace" if direct else "trace"
    typ = captures.SASS_TRACE if direct else captures.TRACE
    named = isinstance(explicit, str) and explicit not in ("", "auto")
    if named:
        with items.reading(cfg.data_dir) as db:
            ids = [r[0] for r in db.execute(
                "SELECT iid FROM pubs INDEXED BY pubs_capture_row_id "
                "WHERE kind='capture' AND json_extract(document,'$.meta.type')=? "
                "AND json_extract(document,'$.meta.row.id')=? UNION "
                "SELECT iid FROM pubs INDEXED BY pubs_capture_row_file "
                "WHERE kind='capture' AND json_extract(document,'$.meta.type')=? "
                "AND json_extract(document,'$.meta.row.file')=?", (typ, explicit, typ, explicit))]
        entries = [row for iid in ids
                   if (row := captures.row(cfg.data_dir, captures.CAPTURE, typ, iid)) is not None]
    else:
        from ..versions import artifact_of
        kernel = artifact_of(version)
        entries = captures.rows(cfg.data_dir, captures.CAPTURE, typ, kernel=kernel) if kernel else []
    hits = [e for e in entries
            if (explicit in (e.get("file"), e.get("id")) if named else
                e.get("version_id") == version.get("id"))]
    note = ""
    if len(hits) > 1 and not named:
        hits = [max(enumerate(hits), key=lambda x: (
            stamp_key(x[1].get("created_at")), x[0], str(x[1].get("id") or "")))[1]]
        note = " (newest provenance match selected)"
    if len(hits) != 1:
        if named:
            raise _UnknownTrace(f"{side} {label} {explicit!r} "
                                f"{'not found' if not hits else 'is ambiguous'}",
                                ambiguous=bool(hits))
        why = ("skipped rather than guessing" if direct else
               "value layer skipped rather than guessing")
        return None, None, f"{side} {label} auto-selection found {len(hits)} candidates; {why}"
    entry = hits[0]
    if entry.get("version_id") != version.get("id"):
        label = "direct SASS trace" if direct else "source trace"
        return None, None, (f"{side} {label} does not belong to the exact "
                            "immutable version id; skipped as stale")
    path = _safe_data_file(cfg.data_dir, entry.get("file"))
    trace = _read_json(path) if path else None
    schema = "sass-trace" if direct else "trace"
    if not trace or trace.get("schema") != f"lineinfo-split/{schema}@1":
        label = "direct SASS trace" if direct else f"trace {entry.get('file')!r}"
        return None, None, f"{side} {label} is missing/malformed"
    # source traces check their content hash before payload identity (_trace_for's order)
    if direct and trace.get("version_id") != version.get("id"):
        return None, None, f"{side} direct SASS trace payload has a stale version id"
    return entry, trace, note


def _trace_for(cfg: _OpConfig, version: dict, _art: dict, explicit,
               side: str):
    if explicit in (False, "none"):
        return None, f"{side} value trace disabled"
    if (version.get("capabilities") or {}).get("source_trace") is False:
        return None, (f"{side} source trace is unavailable for "
                      f"{(version.get('lineage') or {}).get('kind', 'this')} "
                      "version; recompiling source would not observe its "
                      "executed cubin")
    entry, trace, auto_note = _trace_capture(cfg, version, explicit, side)
    if entry is None:
        return None, auto_note
    expected_payload_sha = entry.get("trace_sha256")
    if not expected_payload_sha or \
            _payload_sha256(trace) != expected_payload_sha:
        return None, (f"{side} trace {entry.get('file')!r} content hash is "
                      "missing or stale; skipped as untrusted")
    if trace.get("version_id") != version.get("id"):
        return None, f"{side} source trace payload has a stale version id"
    expected_artifact = (version.get("hashes") or {}).get("artifact_sha256")
    payload_artifact = trace.get("artifact_sha256")
    catalog_artifact = entry.get("artifact_sha256")
    if not expected_artifact or payload_artifact != expected_artifact or \
            (catalog_artifact and catalog_artifact != payload_artifact):
        return None, (
            f"{side} source trace complete-artifact hash is missing or stale; "
            "skipped as untrusted")
    want = version.get("hashes", {}).get("source_sha256", "")[:16]
    actual = _source_sha16(trace)
    catalogued = entry.get("source_sha16")
    if catalogued and actual and catalogued != actual:
        return None, (f"{side} trace {entry.get('file')!r} catalog source "
                      "hash disagrees with its payload; skipped as untrusted")
    if want and actual != want:
        return None, (f"{side} trace {entry.get('file')!r} source hash "
                      "does not match this immutable version; skipped as stale")
    return trace, (f"{side} trace: {entry.get('file')} "
                   f"({len(trace.get('records') or [])} records)"
                   f"{auto_note}")


def _sass_trace_for(cfg: _OpConfig, version: dict, _art: dict, explicit,
                    side: str):
    if explicit in (False, "none"):
        return None, f"{side} direct SASS trace disabled"
    entry, trace, auto_note = _trace_capture(cfg, version, explicit, side, direct=True)
    if entry is None:
        return None, auto_note
    expected_trace_sha = entry.get("trace_sha256")
    if not expected_trace_sha or \
            _payload_sha256(trace, omit=("id",)) != expected_trace_sha:
        return None, (
            f"{side} direct SASS trace content hash is missing or stale; "
            "skipped as untrusted")
    expected_cubin = (version.get("hashes") or {}).get("cubin_sha256")
    captured_cubin = trace.get("captured_cubin_sha256")
    catalogued_cubin = entry.get("captured_cubin_sha256")
    if catalogued_cubin and captured_cubin != catalogued_cubin:
        return None, (
            f"{side} direct SASS trace catalog cubin hash disagrees with its "
            "payload; skipped as untrusted")
    if not expected_cubin or not captured_cubin or \
            captured_cubin != expected_cubin:
        return None, (
            f"{side} direct SASS trace has no byte-exact captured cubin hash "
            "for this immutable version; skipped as untrusted")
    trace_arch = trace.get("arch") or entry.get("arch")
    selected_arch = (version.get("target") or {}).get("arch")
    # canonical arch names: SM103a is not stale
    if (trace_arch and selected_arch
            and (canon_arch(trace_arch) or trace_arch)
            != (canon_arch(selected_arch) or selected_arch)):
        return None, f"{side} direct SASS trace architecture is stale"
    kernel = trace.get("kernel") or entry.get("kernel")
    functions = set((version.get("target") or {}).get("functions") or [])
    if not isinstance(kernel, str) or kernel not in functions:
        return None, f"{side} direct SASS trace kernel is not in this version"
    sha = version.get("hashes", {}).get("source_sha256")
    if sha and trace.get("source_sha256") and trace["source_sha256"] != sha:
        return None, f"{side} direct SASS trace source hash is stale"
    cov = trace.get("coverage") or {}
    qualifier = ("INVALID fidelity gate" if not trace.get("gate_ok")
                 else "PARTIAL/clamped" if cov.get("clamped")
                 else "fidelity-gated")
    return trace, (f"{side} direct SASS trace: {entry.get('file')} "
                   f"({qualifier}, {cov.get('dynamic_events', 0)} events)"
                   f"{auto_note}")


def _mindex_entry(view: dict, filename: str) -> dict:
    funcs = []
    for f in (view.get("match", {}).get("functions") or []):
        st = f.get("stats") or {}
        funcs.append({
            "a": f.get("a"), "b": f.get("b"),
            "pct_a": st.get("pct_a"), "pct_b": st.get("pct_b"),
            "unmatched_a": st.get("unmatched_a"),
            "unmatched_b": st.get("unmatched_b"),
            "tiers": st.get("tiers") or {},
        })
    wave = view.get("value_wave", {})
    return {
        "name": view.get("name"), "file": filename,
        "schema": view.get("schema"), "comparison_id": view.get("id"),
        "reference_id": view.get("reference", {}).get("id"),
        "candidate_id": view.get("candidate", {}).get("id"),
        "a": view.get("a", {}).get("kernel"),
        "b": view.get("b", {}).get("kernel"),
        "arch": view.get("arch"), "has_values": view.get("has_values", False),
        "value_mode": wave.get("summary", {}).get("mode"),
        "functions": funcs,
    }


def _op_compare(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """POST /api/compare {a, b, trace_a?, trace_b?, sass_trace_a?, sass_trace_b?}."""
    t0 = time.monotonic()
    err = unknown_keys(body, _COMPARE_KEYS, "compare")
    if err is not None:
        return err
    view_fmt = body.get("format")
    if view_fmt is not None and view_fmt not in _VIEW_FORMATS:
        return refuse(400, "request", "bad_request",
                      f"'format' must be one of {list(_VIEW_FORMATS)} or absent (the "
                      "summary only)")
    if view_fmt is None and ("changed_only" in body or "limit" in body):
        return refuse(400, "request", "bad_request",
                      "'changed_only' and 'limit' shape the rows page: send 'format' "
                      "(text or json) with them")
    if view_fmt is not None:
        got, err = _view_args(body, view_fmt)
        if err is not None:
            return err
    got_a, err = _resolve_artifact(cfg, body.get("a"), "a")
    if err:
        return err
    got_b, err = _resolve_artifact(cfg, body.get("b"), "b")
    if err:
        return err
    va, art_a, _ea = got_a
    vb, art_b, _eb = got_b
    # A mutable name and an older version can point at different build targets.
    if refused := advanced_arch_refusal("compare", art_a.get("arch"), art_b.get("arch")):
        return refused
    try:
        ta, na = _trace_for(cfg, va, art_a, body.get("trace_a", "auto"), "A")
        tb, nb = _trace_for(cfg, vb, art_b, body.get("trace_b", "auto"), "B")
        sta, nsa = _sass_trace_for(
            cfg, va, art_a, body.get("sass_trace_a", "auto"), "A")
        stb, nsb = _sass_trace_for(
            cfg, vb, art_b, body.get("sass_trace_b", "auto"), "B")
    except _UnknownTrace as e:
        return refuse(409 if e.ambiguous else 404, "request",
                      "ambiguous_trace" if e.ambiguous else "unknown_trace",
                      f"{e}: name a trace file or id from GET /tindex.json "
                      "(sindex.json for a direct SASS trace), 'auto', or 'none'")
    if refused := advanced_arch_refusal("compare", *(t.get("arch") for t in (ta, tb, sta, stb) if t)):
        return refused
    notes = [na, nb, nsa, nsb]
    # never silently: parts of a verbatim side and a split side match by statement at best
    mixed = mixed_modes(art_a, art_b)
    if mixed is not None:
        notes.append(mixed["note"])
    if (ta is None) != (tb is None):
        notes.append("only one side has a valid trace: its values remain "
                     "visible, but no cross-side value verdict is claimed")
    if (sta is None) != (stb is None):
        notes.append(
            "only one side has a valid direct SASS trace: its per-lane values "
            "remain visible, but no cross-side direct-value verdict is claimed")
    view = build_comparison(
        art_a, art_b, reference=va, candidate=vb,
        trace_a=ta, trace_b=tb,
        sass_trace_a=sta, sass_trace_b=stb,
        name=f"{va.get('label')} vs {vb.get('label')}", notes=notes)
    # the one-sided wave stays; rebuild the static match without values, free of "need both traces"
    if (ta is None) != (tb is None):
        from ..match import match_artifacts
        view["match"] = match_artifacts(art_a, art_b)
    filename = comparison_filename(va, vb, view["id"])
    kernel = captures.version_kernel(va) or captures.version_kernel(vb)
    if kernel is None:
        return refuse(409, "resolve", "version_without_kernel",
                      "neither version names the kernel it was built as, so the comparison "
                      "would belong to no kernel")
    # dump_json's bytes once, so the catalog carries their hash: comparison_get
    # answers only from a file that still has it
    from ..json_indent import json_sanitize
    body_bytes = json.dumps(json_sanitize(view)).encode()
    entry = _mindex_entry(view, filename)
    entry["comparison_sha256"] = hashlib.sha256(body_bytes).hexdigest()
    # its inputs: the two versions and the traces it joined
    refs = [("version", va["id"]), ("version", vb["id"])] + [
        (captures.CAPTURE, t["id"]) for t in (ta, tb, sta, stb)
        if isinstance(t, dict) and isinstance(t.get("id"), str)]
    # the same comparison again (its id is its inputs) takes the older one's place
    doc = captures.publish(cfg.data_dir, captures.COMPARE, view["id"], captures.MATCH,
                           {filename: body_bytes}, row=entry, row_files={"file": filename},
                           kernel=kernel, refs=refs, replace=True)
    del body_bytes
    filename = doc["meta"]["row"]["file"]
    with contextlib.suppress(OSError, items.ItemError):    # retention never fails the compare
        captures.cap(cfg.data_dir, captures.COMPARE, captures.MATCH, ("a", "b"),
                     kernel=kernel, select=lambda r: isinstance(r.get("comparison_id"), str))
    out = {
        "ok": True, "stage": "done", "file": filename,
        "comparison_id": view["id"], "reference_id": va["id"],
        "candidate_id": vb["id"],
        "value_mode": view["value_wave"]["summary"]["mode"],
        "summary": view["value_wave"]["summary"],
    }
    if mixed is not None:
        out["mixed_modes"] = mixed
    if view_fmt is not None:
        fmt, changed, _off, limit = got
        page = _view_page(view, fmt, changed, 0, limit)
        page.pop("head", None)
        out.update(page)
    out["elapsed_ms"] = _ms(t0)
    return 200, lead_with_math_warning(out, art_a.get("nvcc_flags"), art_b.get("nvcc_flags"))


def _op_comparison_get(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """A STORED comparison (comparison@1) paged: its summary, then the aligned SASS rows with values."""
    t0 = time.monotonic()
    err = unknown_keys(body, COMPARISON_GET_KEYS, "comparison_get")
    if err is not None:
        return err
    got, err = _view_args(body, "text")
    if err is not None:
        return err
    fmt, changed, offset, limit = got
    want_series = body.get("series", False)
    if not isinstance(want_series, bool):
        return refuse(400, "request", "bad_request",
                      "'series' must be true (the value series of both sides, what "
                      "correlate takes) or false (the aligned rows)")
    token = body.get("comparison")
    if not isinstance(token, str) or not token:
        return refuse(400, "request", "bad_request",
                      "'comparison' must be a comparison_id (cmp_…) or its file, as "
                      "compare answered")
    mpath = os.path.join(cfg.data_dir, "mindex.json")
    idx = _read_json(mpath)
    if idx is None or idx.get("schema") != "lineinfo-split/mindex@1" \
            or not isinstance(idx.get("matches", []), list):
        return refuse(409, "request", "mindex_unreadable",
                      "mindex.json is not a readable lineinfo-split/mindex@1 catalog; "
                      "refusing to answer 'no such comparison'")
    hits = [e for e in idx.get("matches") or [] if isinstance(e, dict)
            and token in (e.get("comparison_id"), e.get("file"))]
    if not hits:
        return refuse(404, "request", "unknown_comparison",
                      f"no stored comparison {token!r}",
                      hint="compare {a, b} makes one")
    entry = hits[-1]
    path = _safe_data_file(cfg.data_dir, entry.get("file"))
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except (OSError, TypeError):
        return refuse(404, "request", "comparison_unreadable",
                      f"comparison {token!r}: its file is not on this serve")
    want = entry.get("comparison_sha256")
    if not want:
        return refuse(409, "request", "comparison_unverified",
                      f"comparison {token!r} was stored before the catalog kept its hash, "
                      "so its file cannot be verified", hint="run compare {a, b} again")
    if hashlib.sha256(raw).hexdigest() != want:
        return refuse(409, "request", "comparison_stale",
                      f"comparison {token!r}: the file's bytes do not hash to the "
                      "catalog's comparison_sha256; refusing to answer from it",
                      hint="run compare {a, b} again")
    try:
        view = json.loads(raw)
    except ValueError:
        view = None
    if not isinstance(view, dict) or view.get("schema") != "lineinfo-split/comparison@1" \
            or view.get("id") != entry.get("comparison_id"):
        return refuse(409, "request", "comparison_unreadable",
                      f"comparison {token!r}: its file is not the comparison@1 the "
                      "catalog names")
    if want_series:
        from ..comparison import comparison_head, comparison_series, series_text
        rows = comparison_series(view)
        page = rows[offset:offset + limit]
        out = {"ok": True, "stage": "comparison_get", "file": entry.get("file"),
               "head": comparison_head(view),
               "series_page": {"offset": offset, "count": len(page), "total": len(rows)},
               **({"text": series_text(page)} if fmt == "text" else {"series": page}),
               **({"next_offset": offset + len(page)} if offset + len(page) < len(rows)
                  else {}),
               "elapsed_ms": _ms(t0)}
        return 200, out
    out = {"ok": True, "stage": "comparison_get", "file": entry.get("file"),
           **_view_page(view, fmt, changed, offset, limit), "elapsed_ms": _ms(t0)}
    return 200, out
