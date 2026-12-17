"""Stored profiles read back: profile_get, profile_diff, profile_source and the report download.

A stored profile is the ``kind: "profile"`` row of the run catalog with its parsed
``profile-record@1`` on it: no second store to go stale. No op here touches a GPU; only
profile_source may run ncu on the serve host, to extract a page from a stored ``.ncu-rep``.
"""
from __future__ import annotations

import hashlib
import json
from typing import Optional, Tuple


from .. import items
from ..stamps import stamp_epoch
from . import profile_diff
from .math_ab import lead_with_math_warning, version_nvcc_flags
from .profile_reports import (_SHA256_RE, _extract_report_bytes, _profiled_cubin, _read_page, plain_report,
                              _read_stored_report, _row_summary, _source_view, _validated_view,
                              report_downloads, report_ext_of)
from .profile_request import _RUN_ID_RE
from .run import req400, load_runs
from .validate import (_OpConfig, _req_name, checked, keys_hint, raise_bad_request, raise_refusal,
                       Refusal, returns_refusals)

Reply = Tuple[int, dict]

PROFILE_DIFF_KEYS = frozenset({"name", "run_id", "ref_run_id", "vs"})
_PROFILE_SOURCE_KEYS = frozenset({"name", "function", "run_id", "sass_sha256",
                                  "top", "min_share", "reason", "with_text",
                                  "format", "boundary"})
PROFILE_GET_KEYS = frozenset({"name", "run_id", "function", "patch_id", "boundary"})
_PREVIOUS_LISTED = 8


def _profile_source_read(body: dict) -> bool:
    """The column's stored page read, without a row view that can disassemble a cubin."""
    return (body.get("sass_sha256") is not None and body.get("run_id") is None
            and _validated_view(body) == (None, None))


def profile_rows(cfg: _OpConfig, name: Optional[str] = None) -> list:
    """Every catalogued profile that carries a parsed record, newest first, each as its captures
    are now (:func:`as_kept`)."""
    rows = [dict(e, profile=dict(e["profile"], gpu_type=e.get("gpu_type")))
            for e in load_runs(cfg, name)
            if isinstance(e, dict) and e.get("kind") == "profile"
            and e.get("ok") is True
            and isinstance(e.get("profile"), dict)
            and (name is None or e.get("artifact") == name)]
    rows.reverse()
    return [as_kept(cfg, e) for e in rows]


_REPORT_GONE = "the .ncu-rep recorded for this run is no longer kept (retention removed it)"
_PAGE_GONE = "the per-instruction page recorded for this run is no longer kept"


def as_kept(cfg: _OpConfig, row: dict) -> dict:
    """``row`` with ``stored`` read from its captures: the row records what the run stored, and a
    report or page whose capture item is gone since (retention, a removal) reads as not stored,
    ``gone``, with why. So no answer of the serve takes a stored flag the items disagree with."""
    from .profile_reports import page_capture_id, report_capture_id
    rid = row.get("id")
    if not isinstance(rid, str):
        return row

    def gone(block, iid) -> bool:
        return isinstance(block, dict) and bool(block.get("stored")) \
            and items.get(cfg.data_dir, "capture", iid) is None
    rec = row["profile"]
    rep, src = rec.get("report"), row.get("source")
    rep_gone, src_gone = gone(rep, report_capture_id(rid)), gone(src, page_capture_id(rid))
    shown = report_downloads(rep, rid) if isinstance(rep, dict) else rep
    if not (rep_gone or src_gone) and shown is rep:
        return row
    row = dict(row)
    if shown is not rep:
        row["profile"] = dict(rec, report=shown)
        if isinstance(row.get("report"), dict):
            row["report"] = shown
    if rep_gone:
        lost = {k: v for k, v in rep.items() if k not in ("download", "plain_download")}
        lost.update(stored=False, gone=True, why=_REPORT_GONE)
        row["profile"] = dict(rec, report=lost)
        if isinstance(row.get("report"), dict):
            row["report"] = lost
    if src_gone:
        row["source"] = dict(src, stored=False, gone=True, code="source_gone", why=_PAGE_GONE)
    return row


def _unknown_key_refusal(body: dict, allowed: frozenset, op: str) -> Optional[Reply]:
    unknown = sorted(set(body) - allowed)
    if not unknown:
        return None
    return 400, {"ok": False, "stage": "request", "code": "unknown_key",
                 "error": f"/api/{op}: unknown request key(s) {unknown}",
                 "detail": {"unknown": unknown, "allowed": sorted(allowed - {"boundary"})},
                 "hint": keys_hint(op)}


# ---------------------------------------------------------------------------------------------
# The reference a profile is diffed against


def _reference_version_id(cfg: _OpConfig, name: str) -> Optional[str]:
    """The version the ``ref:<name>`` alias pins: the reference every compare verdict uses."""
    from ..versions import alias_version_id
    vid = alias_version_id(cfg.data_dir, f"ref:{name}")
    return vid if isinstance(vid, str) else None


def _rows_with_twin(cfg: _OpConfig, name: str) -> list:
    """``name``'s profiles and its reference twin's, newest first: the twin is part of its kernel
    (serve/ref_blocks_build.py), so a profile of it is the kernel's profile of its reference."""
    from ..names import is_twin, twin_name
    names = {name} if is_twin(name) else {name, twin_name(name)}
    return [e for e in profile_rows(cfg) if e.get("artifact") in names]


def _pick_reference_profile(cfg: _OpConfig, name: str, ref_vid: str,
                            cur_rec: Optional[dict]) -> Tuple[Optional[dict], dict]:
    """The pinned version's baseline profile to diff against, and how it was chosen.

    Newest original-stack profile with a matching compare_key, else the same mode, else any (so a
    refusal names real differences); then the same over every stack. Never the profile itself.
    """
    cands = [e["profile"] for e in _rows_with_twin(cfg, name)
             if e.get("version_id") == ref_vid
             and not (cur_rec is not None
                      and e.get("id") == cur_rec.get("run_id"))]
    meta = {"version_id": ref_vid, "candidates": len(cands)}
    if not cands:
        meta["selected_by"] = "none"
        return None, meta
    ck = (cur_rec or {}).get("compare_key")
    originals = [r for r in cands if r.get("stack_version") == "original"]
    mode = (ck or {}).get("profile_mode")
    pool, prefix = (originals, "original_") if originals else (cands, "")
    for how, pick in (
            ("compare_key_match", ck is not None and next(
                (r for r in pool if r.get("compare_key") == ck), None)),
            ("same_mode", mode is not None and next(
                (r for r in pool if (r.get("compare_key") or {}).get("profile_mode") == mode),
                None))):
        if pick:
            meta["selected_by"] = prefix + how
            return pick, meta
    meta["selected_by"] = "newest_original" if originals else "newest"
    return pool[0], meta


def _mode_hint(cfg: _OpConfig, name: str, ref_vid: str, cur_rec: Optional[dict]) -> Optional[str]:
    """A profile_mode_mismatch's fix: the modes the reference has, and the call that matches one."""
    mode = ((cur_rec or {}).get("compare_key") or {}).get("profile_mode")
    cands = [e["profile"] for e in _rows_with_twin(cfg, name)
             if e.get("version_id") == ref_vid
             and e.get("id") != (cur_rec or {}).get("run_id")]
    pool = [r for r in cands if r.get("stack_version") == "original"] or cands
    have = sorted({(r.get("compare_key") or {}).get("profile_mode") for r in pool} - {None})
    if not have or mode in have:
        return None
    fn = ((cur_rec or {}).get("compare_key") or {}).get("kernel")
    return (f"the reference version has no {mode!r} profile (it has: "
            + ", ".join(repr(m) for m in have) + "): profile {name: "
            + json.dumps(name) + (f", function: {json.dumps(fn)}" if fn else "")
            + f", profile: {json.dumps(have[0])}}} gives one it diffs against")


def diff_against_reference(cfg: _OpConfig, name: str, cur_rec: Optional[dict]) -> dict:
    """This profile against the reference's, or a structured refusal naming what differs."""
    ref_vid = _reference_version_id(cfg, name)
    if ref_vid is None:
        d = profile_diff.no_reference_refusal(cur_rec, name=name)
        d["reference_selection"] = {"version_id": None, "candidates": 0, "selected_by": "none"}
        return d
    ref_rec, meta = _pick_reference_profile(cfg, name, ref_vid, cur_rec)
    d = profile_diff.diff_records(cur_rec, ref_rec)
    d["reference_selection"] = meta
    if "profile_mode_mismatch" in (d.get("codes") or ()) and not d.get("hint"):
        hint = _mode_hint(cfg, name, ref_vid, cur_rec)
        if hint:
            d["hint"] = hint
    return d


def _diff_against_previous(rows: list, cur_row: dict) -> dict:
    """``vs: "previous"``: this profile against the newest earlier comparable one of the kernel.

    Earlier is by recorded time (a reseed re-appends old rows). Two records that both lack a
    compared field are "can't tell", never picked; with none comparable it refuses.
    """
    cur = cur_row["profile"]
    earlier = _earlier_of_kernel(rows, cur_row)
    listed, pick = [], None
    for e in earlier:
        blockers = profile_diff.comparability(cur, e["profile"])
        unknown = [] if blockers else _unstated(cur, e["profile"])
        verdict = False if blockers else (None if unknown else True)
        if verdict is True and pick is None:
            pick = e
        if len(listed) < _PREVIOUS_LISTED:
            listed.append({"run_id": e.get("id"), "created_at": e.get("created_at"),
                           "version_id": e.get("version_id"),
                           "stack_version": e.get("stack_version"),
                           "cubin_sha256": e.get("cubin_sha256"),
                           "gpu_type": e.get("gpu_type"), "gpu": e.get("gpu"), "comparable": verdict,
                           **({"seeded": {"build_match": (e.get("seeded") or {}).get("build_match")}}
                              if e.get("seeded") else {}),
                           "codes": sorted({b["code"] for b in blockers}),
                           "unknown": unknown})
    if pick is not None:
        d = profile_diff.diff_records(cur, pick["profile"])
    else:
        why = _no_previous_why(cur, earlier)
        d = profile_diff.refusal(cur, None, [profile_diff._blocker(
            "no_previous_comparable", "reference", None, None, why)])
        d["error"] = why
    d["reference_selection"] = {"selected_by": "previous_comparable",
                                "run_id": pick.get("id") if pick else None,
                                "version_id": pick.get("version_id") if pick else None,
                                "candidates": len(earlier)}
    d["previous"] = listed
    for side, row in (("current", cur_row), ("reference", pick)):
        if row and row.get("seeded") and isinstance(d.get(side), dict):
            d[side]["seeded"] = {"build_match": (row.get("seeded") or {}).get("build_match")}
    return d


def _earlier_of_kernel(rows: list, cur_row: dict) -> list:
    """The kernel's profiles recorded before ``cur_row``, newest first."""
    cur = cur_row["profile"]
    kernel = (cur.get("compare_key") or {}).get("kernel")
    t = stamp_epoch(cur_row.get("created_at"))
    if t is not None:
        # by the moment each stamp names: a UTC row and an older zone-less one compare as times
        timed = [(et, e) for e in rows if e.get("id") != cur_row.get("id")
                 and (et := stamp_epoch(e.get("created_at"))) is not None and et < t]
        earlier = [e for _et, e in sorted(timed, key=lambda p: p[0], reverse=True)]
    else:
        ids = [e.get("id") for e in rows]
        earlier = rows[ids.index(cur_row["id"]) + 1:]
    return [e for e in earlier
            if (e["profile"].get("compare_key") or {}).get("kernel") == kernel]


def _unstated(cur: dict, rec: dict) -> list:
    """The compared fields neither record states (no default either): "can't tell"."""
    def stated(key, field):
        if field in profile_diff._ABSENT_MEANS_FREE:
            return True
        v = key.get(field)
        return (v if v is not None else profile_diff._KEY_DEFAULTS.get(field)) is not None
    ck, rk = cur.get("compare_key") or {}, rec.get("compare_key") or {}
    return [f for f, _code, _label in profile_diff._COMPARE_FIELDS
            if not (stated(ck, f) and stated(rk, f))]


def _no_previous_why(cur: dict, earlier: list) -> str:
    if not earlier:
        return "no earlier profile of this kernel is stored"
    first = profile_diff.comparability(cur, earlier[0]["profile"])
    reason = ("; ".join(b["detail"] for b in first[:2]) if first else
              "the newest one does not state " + ", ".join(_unstated(cur, earlier[0]["profile"])))
    return (f"none of the {len(earlier)} earlier profile(s) of this kernel can be "
            f"diffed against it: {reason}")


# ---------------------------------------------------------------------------------------------
# The ops


@returns_refusals
def _op_profile_diff(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Diff two ALREADY-STORED profiles. No boundary call, no GPU, no spend.

    ``{name}``                      the newest stored profile vs the reference
    ``{name, run_id}``              that profile vs the reference
    ``{name, run_id, ref_run_id}``  an explicit pair (any two stored profiles)
    """
    name = checked(*_req_name(body))
    rows = profile_rows(cfg, name)
    if not rows:
        return 200, {"ok": False, "stage": "profile-diff", "name": name,
                     "schema": profile_diff.PROFILE_DIFF_SCHEMA,
                     "comparable": False, "codes": ["no_current"],
                     "blockers": [],
                     "error": f"no profile has been stored for {name!r} yet "
                              "— run /api/profile once"}
    want = _run_id_arg(body, "run_id")
    cur = rows[0]["profile"] if want is None else _stored_profile(rows, want, f" for {name!r}")
    vs = body.get("vs")
    if vs is not None and vs != "previous":
        raise_bad_request("'vs' must be \"previous\" (the previous comparable profile of this "
                          "kernel), or absent for the reference")
    ref_want = body.get("ref_run_id")
    if vs is not None and ref_want is not None:
        raise_bad_request("pass 'vs' or 'ref_run_id', not both")
    if vs == "previous":
        d = _diff_against_previous(rows, next(e for e in rows if e["profile"] is cur))
    elif ref_want is not None:
        ref = _stored_profile(profile_rows(cfg), _run_id_arg(body, "ref_run_id"), "")
        d = profile_diff.diff_records(cur, ref)
        d["reference_selection"] = {"version_id": ref.get("version_id"),
                                    "candidates": 1,
                                    "selected_by": "explicit_ref_run_id"}
    else:
        d = diff_against_reference(cfg, name, cur)
    d["name"] = name
    return 200, lead_with_math_warning(d, *(
        version_nvcc_flags(cfg.data_dir, (d.get(side) or {}).get("version_id"))
        for side in ("reference", "current")), labels=("reference", "current"))


def _run_id_arg(body: dict, key: str) -> Optional[str]:
    """A profile run id field, or None when absent."""
    value = body.get(key)
    if value is not None and (not isinstance(value, str) or not _RUN_ID_RE.match(value)):
        raise_bad_request(f"'{key}' must be a profile run id (rn_…)")
    return value


def _stored_profile(rows: list, run_id: str, scope: str) -> dict:
    """The record of the stored profile ``run_id``; 404 when no row holds it."""
    rec = next((e["profile"] for e in rows if e.get("id") == run_id), None)
    if rec is None:
        raise Refusal((404, {"ok": False, "stage": "request",
                             "error": f"no stored profile with run_id {run_id!r}{scope}"}))
    return rec


def resolve_profile_report(cfg: _OpConfig, query: dict) -> dict:
    """``GET /api/profile_report?run_id=…`` -> bytes, or a refusal with the HTTP code in ``_code``.

    The legacy URL returns the recorded bytes; format=plain unpacks them for the page.
    The no-bytes cases stay distinct for the download button: 404 no such run, 409 a profile with
    no report (never requested, or not returned), 410 a recorded report whose file is gone.
    """
    formats = query.get("format", ["stored"])
    if (not isinstance(formats, list) or len(formats) != 1
            or formats[0] not in ("plain", "stored")):
        return {"ok": False, "_code": 400, "stage": "request", "code": "report_format",
                "error": "format must be plain or stored"}
    run_id = (query.get("run_id") or [""])[0]
    if not isinstance(run_id, str) or not _RUN_ID_RE.match(run_id):
        return {"ok": False, "_code": 400, "stage": "request",
                "error": "missing or malformed ?run_id= (a profile run id, "
                         "rn_…)"}
    row = next((e for e in profile_rows(cfg) if e.get("id") == run_id), None)
    if row is None:
        return {"ok": False, "_code": 404, "stage": "request",
                "code": "unknown_run",
                "error": f"no stored profile with run_id {run_id!r}"}
    rec = row["profile"]
    rep = rec.get("report") or {}
    if rep.get("gone"):
        return {"ok": False, "_code": 410, "stage": "profile-report", "code": "report_gone",
                "run_id": run_id, "error": rep.get("why") or _REPORT_GONE,
                "hint": "re-run the profile with \"report\": true"}
    if not rep.get("stored"):
        requested = bool(rep.get("requested"))
        return {
            "ok": False, "_code": 409, "stage": "profile-report",
            "code": "no_report" if not requested else "report_unavailable",
            "run_id": run_id,
            "requested": requested,
            "error": (rep.get("why")
                      or "this profile carries no raw .ncu-rep"),
            "hint": ("re-run /api/profile for this kernel with "
                     "\"report\": true (and profile=\"sections\" or \"full\" "
                     "so the report has sections to show)")
            if not requested else
            ("when the error says the report is over the limit, profile "
             "fewer sections or fewer launches and re-run — the worker "
             "never truncates a report, because half an .ncu-rep is not a "
             "file Nsight can open"),
            "profile": {"artifact": rec.get("artifact"),
                        "stack_version": rec.get("stack_version"),
                        "mode": (rec.get("compare_key") or {}).get(
                            "profile_mode")},
        }
    got, bad = _read_stored_report(cfg, rep, run_id, stage="profile-report")
    if bad is not None:
        return bad
    if formats[0] == "stored":
        return {"ok": True, **got, "bytes": len(got["data"]), "run_id": run_id}
    # The page downloads the plain .ncu-rep; metadata's explicit stored URL keeps its byte identity.
    try:
        data, fname = plain_report(got["data"], got["filename"])
    except ValueError as e:
        return {"ok": False, "_code": 500, "stage": "profile-report", "code": "report_unpack",
                "run_id": run_id, "error": f"the stored {got['filename']} could not be unpacked into an .ncu-rep: {e}"}
    return {"ok": True, "data": data, "filename": fname,
            "bytes": len(data), "run_id": run_id,
            "sha256": hashlib.sha256(data).hexdigest()}


@returns_refusals
def _op_profile_source(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """The per-instruction NCU page of a stored profile
    (kernelscope/ncu_source@1, docs/NCU_SOURCE.md): per SASS row, the warp
    stall samples (all and not-issued, by reason) and the executed counts.
    No GPU.  ``run_id`` names one profile; ``sass_sha256`` (the digest of the
    listing's [addr, encoding] pairs) picks the newest page OF THAT LISTING;
    neither picks the newest page of ``function``.  When ``run_id`` or
    ``function`` alone picks a profile whose page was never extracted but
    whose .ncu-rep is stored, the page is extracted on demand (needs ncu on
    the serve host); a ``sass_sha256`` request matches stored pages only."""
    name = checked(*_req_name(body))
    raise_refusal(_unknown_key_refusal(body, _PROFILE_SOURCE_KEYS, "profile_source"))
    function = body.get("function")
    want_sha = body.get("sass_sha256")
    if function is not None and (not isinstance(function, str) or not function):
        raise_bad_request("'function' must be the kernel symbol")
    run_id = _run_id_arg(body, "run_id")
    if want_sha is not None and (not isinstance(want_sha, str) or not _SHA256_RE.match(want_sha)):
        raise_bad_request("'sass_sha256' must be 64 lowercase hex digits: the sha256 of the "
                          "listing's [[addr, encoding], …] JSON")
    if run_id is None and function is None:
        raise Refusal(req400("name a 'function' (the newest page of that kernel) "
                              "or a 'run_id'", "missing_function"))
    view = checked(*_validated_view(body))
    row, how = checked(*_source_row(profile_rows(cfg, name), name, function, run_id, want_sha))
    from . import ncu_source as ns
    doc, extracted, refusal = _source_page(cfg, name, row, stored_only=how == "sass_sha256")
    if refusal is not None:
        return 200, refusal
    head = {"ok": True, "schema": ns.SCHEMA, "name": name,
            "run_id": row.get("id"), "selected_by": how,
            "extracted": extracted, "profile": _row_summary(row)}
    if view is None:
        return 200, {**head, "page": doc}
    return _source_view(cfg, name, row, doc, head, view)


def _source_row(rows: list, name: str, function, run_id, want_sha):
    """``(row, selected_by, refusal)``: the profile whose page a profile_source request reads."""
    if run_id is not None:
        row = next((e for e in rows if e.get("id") == run_id), None)
        if row is None:
            return None, None, (404, {"ok": False, "stage": "request", "code": "unknown_run",
                                      "error": f"no stored profile with run_id {run_id!r} "
                                               f"for {name!r}"})
        return row, "run_id", None
    mine = [e for e in rows if function in (
        e.get("function"),
        ((e.get("profile") or {}).get("compare_key") or {}).get("kernel"),
        (e.get("source") or {}).get("function"))]
    if not mine:
        return None, None, (200, {"ok": False, "stage": "profile-source",
                                  "code": "no_profile", "name": name,
                                  "function": function,
                                  "error": f"{function} of {name!r} has not been "
                                           "profiled yet"})
    # Newest first, a page of counts alone (mode metrics, no stall samples) too: an older sampled page may be of
    # another build or another launch of the same SASS, so its counts would stand beside the new profile's card.
    paged = [e for e in mine if (e.get("source") or {}).get("stored")]
    if want_sha is None:
        return (paged[0] if paged else mine[0]), "newest", None
    row = next((e for e in paged if e["source"].get("sass_sha256") == want_sha), None)
    if row is None:
        latest = mine[0]
        return None, None, (200, {
            "ok": False, "stage": "profile-source",
            "code": "no_matching_profile", "name": name,
            "function": function,
            "error": "no stored per-instruction page is of the SASS "
                     "on screen: the kernel was profiled as another "
                     "build (or before this listing existed)",
            "hint": "profile again to fill the SASS pane's ncu column",
            "latest": {**_row_summary(latest),
                       "source": latest.get("source")}})
    return row, "sass_sha256", None


def _source_page(cfg: _OpConfig, name: str, row: dict, *, stored_only: bool = False):
    """``(page, extracted, refusal)``: the stored page, re-derived from the stored report when
    the page is absent or from an older parser. An old verified page stands when re-deriving it
    fails; an absent page still refuses."""
    from . import ncu_source as ns
    src = row.get("source") or {}
    doc = _read_page(cfg, src, row.get("id")) if src.get("stored") else None
    # A SASS-column read uses the stored page and never starts ncu on another lane.
    if stored_only:
        return doc, False, None if doc is not None else _no_page_refusal(name, row, src)
    rep = (row.get("profile") or {}).get("report") or {}
    stale = doc is not None and doc.get("parser") != ns.PARSER_VERSION
    if doc is not None and not (stale and rep.get("stored")):
        return doc, False, None

    def failed(refusal: dict):
        return doc, False, (None if stale else refusal)
    if not rep.get("stored"):
        return failed(_no_page_refusal(name, row, src))
    cubin = _profiled_cubin(cfg, name, row)
    if cubin is None:
        return failed({"ok": False, "stage": "profile-source", "code": "cubin_gone", "name": name,
                       "run_id": row.get("id"),
                       "error": "the cubin this profile ran is no longer on "
                                "disk, so its page cannot be lined up with "
                                "its SASS",
                       "profile": _row_summary(row)})
    # ncu reads verified private bytes, never the mutable report file again
    got, bad = _read_stored_report(cfg, rep, str(row.get("id")), stage="profile-source")
    if bad is not None:
        bad.pop("_code", None)
        return failed({**bad, "name": name, "profile": _row_summary(row)})
    try:
        return _extract_page(name, row, got, cubin), True, None
    except ns.NcuSourceError as e:
        return failed({"ok": False, "stage": "profile-source", "name": name,
                       "run_id": row.get("id"), **e.as_dict(), "profile": _row_summary(row)})


def _no_page_refusal(name: str, row: dict, src: dict) -> dict:
    code = src.get("code") or ("source_gone" if src.get("stored") else "no_source")
    return {"ok": False, "stage": "profile-source", "code": code,
            "name": name, "run_id": row.get("id"),
            "error": (src.get("why") if not src.get("stored")
                      else None)
            or ("this profile has no per-instruction page and no "
                "stored .ncu-rep to read one from"
                if not src.get("stored") else
                "the stored page is missing or changed on disk"),
            "hint": src.get("hint")
            or "profile with mode full (the default), detailed "
               "or sections",
            "profile": _row_summary(row)}


def _extract_page(name: str, row: dict, got: dict, cubin: bytes) -> dict:
    symbol = ((row.get("profile") or {}).get("compare_key")
              or {}).get("kernel") or row.get("function")
    return _extract_report_bytes(
        got["data"], ext=report_ext_of(got["filename"]),
        cubin=cubin, symbol=symbol, arch=None,
        meta={"run_id": row.get("id"), "artifact": name,
              "stack_version": row.get("stack_version"),
              "patch_id": row.get("patch_id"),
              "version_id": (row.get("profile") or {}).get(
                  "version_id"),
              "cubin_sha256": row.get("cubin_sha256"),
              "profile_mode": row.get("profile_mode"),
              "created_at": row.get("created_at"),
              "gpu_type": row.get("gpu_type"),
              "launch": row.get("launch"),
              "gpu": row.get("gpu")})


@returns_refusals
def _op_profile_get(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """One stored profile, read back: the rindex row's ``profile`` record
    (profile-record@1: compare key, metrics, summary, stalls, clock,
    report), its ``ncu_summary``, the report and per-instruction page
    metadata and the row's summary.  No GPU, no ncu: what ``profile``
    answered, for a run an agent did not keep the reply of.

    ``{name, run_id}`` names one run; ``{name}`` (narrowed by ``function``
    and ``patch_id``) is the newest stored profile.  Every named field
    filters, as in ktime_get and sass_trace_get."""
    name = checked(*_req_name(body))
    raise_refusal(_unknown_key_refusal(body, PROFILE_GET_KEYS, "profile_get"))
    run_id = _run_id_arg(body, "run_id")
    function = body.get("function")
    if function is not None and (not isinstance(function, str) or not function):
        raise_bad_request("'function' must be the kernel whose stored profile you want, or "
                          "absent for any kernel of this artifact")
    patch_id = body.get("patch_id")
    if patch_id is not None and (isinstance(patch_id, bool)
                                 or not isinstance(patch_id, int) or patch_id < 0):
        raise_bad_request("'patch_id' must be a recorded patch id (int), 0 for the original "
                          "cubin, or absent for any")
    row = next((e for e in profile_rows(cfg, name)
                if (run_id is None or e.get("id") == run_id)
                and (function is None or e.get("function") == function)
                and (patch_id is None or e.get("patch_id") == patch_id)), None)
    if row is None:
        asked = [f"for {name!r}"] + ([f"function {function!r}"] if function else []) \
            + ([f"patch_id {patch_id}"] if patch_id is not None else [])
        # no profile yet is normal (200); an unknown named run is a 404
        return (404 if run_id else 200), {"ok": False, "stage": "request",
                     "code": "unknown_run" if run_id else "no_profile",
                     "error": (f"no stored profile with run_id {run_id!r} "
                               if run_id else "no stored profile ")
                              + " ".join(asked),
                     "hint": "runs {name, kind: \"profile\"} lists the "
                             "stored profiles"}
    rec = row["profile"]
    return 200, {"ok": True, "name": name, "run_id": row.get("id"),
                 "function": row.get("function"),
                 "patch_id": row.get("patch_id"),
                 "stack_version": row.get("stack_version"),
                 "version_id": row.get("version_id"),
                 "cubin_sha256": row.get("cubin_sha256"),
                 **{k: row[k] for k in ("measured_version_id", "measured_from")
                    if row.get(k)},
                 "gpu_type": row.get("gpu_type"), "gpu": row.get("gpu"),
                 "runner": row.get("runner"),
                 "created_at": row.get("created_at"),
                 "profile_mode": row.get("profile_mode"),
                 # the NCU that took it; null on a profile from before KernelBox sent it
                 "ncu_version": rec.get("ncu_version"),
                 **({"seeded": row["seeded"]} if row.get("seeded") else {}),
                 "profile": _row_summary(row),
                 "ncu_summary": row.get("ncu_summary"),
                 "report": rec.get("report") or row.get("report"),
                 "source": _source_summary(cfg, row.get("source"), row.get("id")),
                 "launch": row.get("launch"),
                 **({"launch_plan_mismatch": row["launch_plan_mismatch"]}
                    if row.get("launch_plan_mismatch") else {}),
                 "sections": row.get("sections"),
                 "elapsed_ms": row.get("elapsed_ms"),
                 "record": rec,
                 "next": "profile_source {name, run_id} for the per-instruction "
                         "page; profile_diff {name, run_id} against the "
                         "reference"}


def _source_summary(cfg: _OpConfig, source, run_id):
    """Run ``run_id``'s page metadata with the verified page's summary, read on demand (never
    persisted on the index row)."""
    if not (isinstance(source, dict) and source.get("stored")):
        return source
    from . import ncu_source as ns
    doc = _read_page(cfg, source, run_id)
    source = dict(source)
    if doc is not None:
        source["summary"] = ns.summary_of(doc)
    else:
        source.update(code="source_gone",
                      why="the stored per-instruction page is missing or "
                          "changed on disk")
    return source
