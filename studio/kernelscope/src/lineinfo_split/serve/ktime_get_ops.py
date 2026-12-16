"""ktime_get: stored ktime runs read back, and the run rows other readers filter (D12).

A stored run is a ``kind: "ktime"`` row of the run catalog plus its ktime@1 document; the
documents themselves are read and cached by ktime_docs. Every named filter narrows: another
kernel's numbers are a wrong answer, never a fallback.

``run_filters`` and ``resolve_run`` are the one way ktime_get, ktime_report, ktime_query and
ktime_diff find the run a request names, with one set of refusal words.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Tuple

from .. import ktime_sides, stages
from . import plan_versions
from ..ktime import wire as _wire
from .ktime_docs import (_cached_lifetime_note, _cached_row, _failure_record,
                         _keep_lifetime_note, _load_doc, _stored_doc_size, doc_memo)
from ..ktime_lens import apply_lifetime_note, lens_summary, lifetime_note_of, with_lens_warning
from ..occupancy import per_sm_limits
from .run import req400, load_runs, MEASURED_KEYS
from .validate import (_ms, _OpConfig, bool_arg, checked, raise_bad_request, raise_refusal,
                       returns_refusals, unknown_keys as _unknown_keys)

Reply = Tuple[int, dict]

LIST_RUNS_HINT = ("ktime_get with the artifact's name and list_only: true lists the "
                  "runs this serve holds; a run id from another serve is not here")
# the refusals' hint, which the page also matches (webui/boundary_catalog.js)
RUNS_HINT = "ktime_get {name, list_only: true} lists the stored ktime runs"
_KTIME_GET_KEYS = frozenset({"run_id", "name", "function", "patch_id", "list_only",
                             "warp_format", "warps_page", "summary_only"})
_LISTED_RUNS = 12
# run_id's word for the newest stored run of the named artifact
LATEST = "latest"
# a run_id ending so names the run by its document's file (x.ktime.json, or an item's ktime.json)
DOC_FILE_SUFFIX = "ktime.json"


@dataclass(frozen=True)
class RunFilters:
    """The run a ktime read names, each field checked (run_filters). ``run_id`` is a run id
    (rn_…), a failed run's record id (rf_…) where the op reads one, ``LATEST``, a document file,
    or None for the newest run of ``name``."""
    run_id: Optional[str]
    name: Optional[str]
    function: Optional[str]
    patch_id: Optional[int]


def _run_forms(failed_ok: bool) -> str:
    return ("a run id (rn_…)" + (", a failed run's record id (rf_…)" if failed_ok else "")
            + ", \"latest\" (the newest run of 'name') or the run's document file "
              "(….ktime.json)")


def run_id_refusal(value, key: str = "run_id", failed_ok: bool = False) -> Optional[str]:
    """Why ``value`` of ``key`` names no stored ktime run (the words of a 400), or None."""
    if isinstance(value, str) and (value.startswith("rn_") or value == LATEST
                                   or value.endswith(DOC_FILE_SUFFIX)
                                   or failed_ok and value.startswith("rf_")):
        return None
    if isinstance(value, str) and value.startswith("rf_"):
        return (f"'{key}' {value!r} is a failed run's record id, and a failed run stored no "
                f"ktime document: ktime_get {{run_id: {value!r}}} reads its record")
    return f"'{key}' must name a stored ktime run: {_run_forms(failed_ok)}"


def run_filters(body: dict, key: str = "run_id", failed_ok: bool = False) -> RunFilters:
    """The run filters of ``body`` (its run is ``body[key]``), each checked; a wrong-typed one
    refuses (400) rather than being dropped as absent, since every named field filters."""
    run_id, name = body.get(key), body.get("name")
    function, patch_id = body.get("function"), body.get("patch_id")
    if run_id is not None:
        raise_bad_request(run_id_refusal(run_id, key, failed_ok))
    if run_id is None and not isinstance(name, str):
        raise_bad_request(f"pass '{key}' (a stored ktime run) or 'name' (the artifact whose "
                          "newest ktime you want)")
    if name is not None and not isinstance(name, str):
        raise_bad_request("'name' must be the artifact's name (a string), or absent")
    if run_id == LATEST and name is None:
        raise_bad_request(f"'{key}': \"latest\" is the newest ktime run of an artifact: "
                          "pass 'name' beside it")
    if function is not None and (not isinstance(function, str) or not function):
        raise_bad_request("'function' must be the kernel symbol whose stored ktime you want, "
                          "or absent for the newest of any kernel of this artifact")
    if patch_id is not None and (isinstance(patch_id, bool) or not isinstance(patch_id, int)
                                 or patch_id < 0):
        raise_bad_request("'patch_id' must be a recorded patch id (int), 0 for the original "
                          "cubin, or absent for any")
    return RunFilters(run_id=run_id, name=name, function=function, patch_id=patch_id)


def _doc_file_key(path: str) -> str:
    """A document file as a stored run names it: ``items/<kind>/<id>/<file>`` with any
    publication suffix (``@…``) dropped, else its file name."""
    parts = path.replace("\\", "/").split("/")
    if len(parts) >= 4 and parts[-4] == "items":
        return "/".join(("items", parts[-3], parts[-2].split("@", 1)[0], parts[-1]))
    return parts[-1]


def run_matches(run_id: Optional[str], row: dict) -> bool:
    """Whether stored run ``row`` is the run ``run_id`` names (None and LATEST: any run)."""
    if run_id is None or run_id == LATEST:
        return True
    if run_id.endswith(DOC_FILE_SUFFIX):
        f = row.get("ktime_file")
        return isinstance(f, str) and _doc_file_key(f) == _doc_file_key(run_id)
    return row.get("id") == run_id


def resolve_run(cfg: _OpConfig, filters: RunFilters, runs: list
                ) -> Tuple[Optional[dict], Optional[Reply]]:
    """``(row, refusal)``: the newest stored ktime run of ``runs`` (the run catalog read for
    ``filters.name``) that ``filters`` names, or the 404 saying what was asked and what exists."""
    if filters.run_id in (None, LATEST):
        rows = ktime_rows(cfg, filters.name, filters.function, filters.patch_id, runs)
        row = next(iter(rows), None)
    else:
        # a named run's function is judged against that run's own symbol, as the reads always
        # did, not against every kernel of the catalog (where a plain name may be ambiguous)
        named = [r for r in ktime_rows(cfg, filters.name, None, filters.patch_id, runs)
                 if run_matches(filters.run_id, r)]
        row = next((r for r in named if spelling_match(named, filters.function)(r)), None)
    if row is None:
        return None, _no_run(cfg, filters, runs)
    return row, None


def spelling_match(rows: list, function: Optional[str]):
    """A predicate on stored run rows: the kernel is ``function`` as asked, as its symbol, or as
    that symbol's plain name, so a run started by either spelling is found by either."""
    if function is None:
        return lambda e: True
    syms = sorted({e.get("symbol") for e in rows if isinstance(e, dict)
                   and isinstance(e.get("symbol"), str)} - {function})
    sym = None
    if syms:
        from ..entries import resolve_among
        sym, _why = resolve_among(syms, function)
    return lambda e: function in (e.get("function"), e.get("symbol")) or (
        sym is not None and e.get("symbol") == sym)


def ktime_rows(cfg: _OpConfig, name: Optional[str] = None,
               function: Optional[str] = None,
               patch_id: Optional[int] = None,
               runs: Optional[list] = None) -> list:
    """Stored ktime run rows, newest first, narrowed by every named field."""
    if runs is None:
        runs = load_runs(cfg, name)
    rows = [e for e in runs
            if isinstance(e, dict) and e.get("kind") == "ktime"
            and e.get("ok") is True and e.get("ktime_file")
            and (name is None or e.get("artifact") == name)
            and (patch_id is None or e.get("patch_id") == patch_id)]
    same = spelling_match(rows, function)
    rows = [e for e in rows if same(e)]
    rows.reverse()
    return rows


def run_listing(rows: list, cfg=None) -> list:
    """The newest runs as the pane's reload list shows them."""
    from ..ktime import hang as _hang
    if cfg is not None:
        from .run_gpu import with_capture_gpu
        rows = [with_capture_gpu(cfg, r) for r in rows[:_LISTED_RUNS]]
    # a hang run recorded under older rules lists with its claims hedged; the reported case: a run measured
    # on a changed kernel or an unverified build leads its row with its label, ahead of its numbers
    return [{**({"schedule_label": r["schedule_label"], "schedule": r.get("schedule")}
                if r.get("schedule_label") else {}),
             "run_id": r.get("id"), "created_at": r.get("created_at"),
             "headline": _hang.listed_headline(r), "function": r.get("function"),
             "gpu_type": r.get("gpu_type"), "gpu": r.get("gpu"), "loops": r.get("loops"),
             "patch_id": r.get("patch_id"),
             **({"measured_from": r["measured_from"],
                 "measured_version_id": r.get("measured_version_id")}
                if r.get("measured_from") else {}),
             **plan_versions.listed(r),
             **({"seeded": r["seeded"]} if r.get("seeded") else {})}
            for r in rows[:_LISTED_RUNS]]


def summary_only_flag(body: dict) -> Tuple[bool, Optional[Reply]]:
    """``(summary_only, refusal)``: the lens and the per-point table, no document (KB, not MB)."""
    flag = body.get("summary_only", False)
    if not isinstance(flag, bool):
        return False, req400("'summary_only' must be true or false (true: the lens and "
                              "the per-point table, no document)")
    if flag and ("warp_format" in body or "warps_page" in body):
        return False, req400("'summary_only' sends no warps: drop 'warp_format' / "
                              "'warps_page', or page the document without it")
    if flag and body.get("list_only") is True:
        return False, req400("'list_only' returns the run list and 'summary_only' one run's "
                              "lens: send one of them")
    return flag, None


def summary_reply(payload: dict) -> dict:
    """``payload`` with its document replaced by the per-point table and shard PC maps by sizes.

    A PC map has a row per instrumented PC, the bulk of a summary after the points; the stored
    run keeps them.
    """
    from .. import ktime_digest as digest
    doc = payload.get("ktime")
    out = {k: v for k, v in payload.items() if k != "ktime"}
    if isinstance(doc, dict):
        out["points"] = digest.point_table(doc)
        out["summary_only"] = True
        dropped = digest.opcode_dropped(doc)       # the reported case item 5, as summary_view carries it
        if dropped:
            out["opcode_dropped"] = dropped
        # a capture that recorded fewer warps, or ran as direct capture where it asked for the
        # ring, says so in the document, which this reply drops
        for said in ("readback_cut", "capture_fallback"):
            if doc.get(said):
                out[said] = doc[said]
    if isinstance(out.get("shard_patches"), list):
        out["shard_patches"] = [_shard_sizes(r) for r in out["shard_patches"]]
    return out


def _shard_sizes(row):
    if not isinstance(row, dict):
        return row
    out = {k: v for k, v in row.items() if k not in ("pc_map", "new_pcs")}
    for k in ("pc_map", "new_pcs"):
        if isinstance(row.get(k), (dict, list)):
            out[k + "_n"] = len(row[k])
    return out


@dataclass(frozen=True)
class _GetRequest:
    run: RunFilters
    list_only: bool
    summary_only: bool
    page: Optional[dict]
    warp_format: object


@returns_refusals
def _op_ktime_get(cfg: _OpConfig, body: dict, *, in_process: bool = False) -> Tuple[int, dict]:
    """A STORED ktime@1 document: ``{name}`` -> the newest for that
    artifact, narrowed by ``function`` and ``patch_id`` when the caller
    names them; ``{run_id}`` -> that run (run_filters lists its forms). Hermetic.

    ``in_process``: a server-side reader digests the whole document, so it never goes without its
    warps. ``warp_format: "columns-v1"`` sends warps as columns and ``warps_page`` one page of
    them (docs/KTIME_PLAN.md "Paged warp transport").
    """
    raise_refusal(_unknown_keys(body, _KTIME_GET_KEYS, "ktime_get"))
    t_op = time.monotonic()
    run_id = body.get("run_id")
    if isinstance(run_id, str) and run_id.startswith("rf_"):
        return _failure_record(cfg, run_id, body)
    req = _get_request(body)
    run = req.run
    # a follow-up page of a run this worker already holds: no catalog read
    row = runs = None
    if (run.run_id and run.run_id.startswith("rn_") and req.page is not None
            and req.page["offset"] > 0 and not req.list_only):
        row = _cached_row(run.run_id, run.name, run.function, run.patch_id)
    if row is None:
        stages.progress("loading", "run catalog")
        with stages.span("run_catalog"):
            runs = load_runs(cfg, run.name)
        if req.list_only:
            rows = [r for r in ktime_rows(cfg, run.name, run.function, run.patch_id, runs)
                    if run_matches(run.run_id, r)]
            stages.phase_end()
            return 200, {"ok": True, "stage": "ktime-list", "name": run.name,
                         "elapsed_ms": _ms(t_op), "runs": run_listing(rows, cfg)}
        row, refusal = resolve_run(cfg, run, runs)
        if refusal is not None:
            stages.phase_end()
            return refusal
    stages.progress("loading", "stored document")
    try:
        doc = _load_doc(cfg, row)
    except (OSError, ValueError) as e:
        stages.phase_end()
        return 500, {"ok": False, "stage": "ktime-get",
                     "error": f"stored ktime document unreadable: {e}"}
    stages.progress("encoding",
                    "the lens and the per-point table" if req.summary_only
                    else "one page of warps as columns" if req.page is not None
                    else "warps as columns" if req.warp_format == _wire.COLUMNS_FORMAT
                    else "the whole document")
    payload = _stored_payload(cfg, row, doc, req, runs)
    if in_process:
        # a server-side reader may open the run's database beside its document (ktime_report)
        payload["ktime_file"] = row["ktime_file"]
    elif not req.summary_only and req.page is None:
        # a whole document over the limit goes without its warps
        payload = _wire.withhold_warps(payload, _stored_doc_size(cfg, row, doc))
    out = (summary_reply(payload) if req.summary_only
           else _wire.encode_reply(payload, req.warp_format, page=req.page))
    stages.phase_end()
    out["elapsed_ms"] = _ms(t_op)
    return 200, out


def _listed_runs(cfg: _OpConfig) -> list:
    """The explicit unfiltered list, without encoding or parsing a whole catalog."""
    return load_runs(cfg)


def _get_request(body: dict) -> _GetRequest:
    """The filters and reply format of a ktime_get, each checked."""
    run = run_filters(body, failed_ok=True)
    # before the page check: beside summary_only a page is the contradiction
    summary_only = checked(*summary_only_flag(body))
    page, why = _wire.validate_warps_page(body.get("warps_page"), body.get("warp_format"))
    raise_bad_request(why)
    list_only = bool_arg(body, "list_only", "'list_only' must be true or false")
    return _GetRequest(run=run, list_only=list_only, summary_only=summary_only, page=page,
                       warp_format=_wire.page_format(page, body.get("warp_format")))


def _other_kind(run_id: str, runs: list) -> Optional[str]:
    """The words for a run id of the catalog that is not a ktime run, naming the ktime run to
    pass when it is one's timed base launch (``time: true``); None when no row has the id."""
    other = next((r for r in runs if isinstance(r, dict) and r.get("id") == run_id
                  and r.get("kind") != "ktime"), None)
    if other is None:
        return None
    ktime_id = other.get("ktime_run_id") or next(
        (r.get("id") for r in runs if isinstance(r, dict) and r.get("kind") == "ktime"
         and r.get("timed_run_id") == run_id), None)
    words = f"{run_id!r} is a {other.get('kind') or 'stored'} run, not a ktime run"
    if ktime_id:
        return (f"{words}: it is the timed base launch of ktime run {ktime_id!r}, so pass "
                f"run_id {ktime_id!r}")
    return f"{words}. {LIST_RUNS_HINT}"


def _no_run(cfg: _OpConfig, filters: RunFilters, runs: list) -> Reply:
    """The 404 for a request no stored run matches: what was asked for, and what exists."""
    named = [f"artifact {filters.name!r}"] if isinstance(filters.name, str) else []
    if filters.function is not None:
        named.append(f"function {filters.function!r}")
    if filters.patch_id is not None:
        named.append(f"patch_id {filters.patch_id}")
    asked = filters.run_id not in (None, LATEST)
    other = _other_kind(filters.run_id, runs) if asked else None
    if other is not None:
        why = other
    elif asked:
        why = (f"no stored ktime run {filters.run_id!r}"
               + (" matching " + ", ".join(named) if named else "")
               + f". {LIST_RUNS_HINT}")
        if filters.run_id.endswith(DOC_FILE_SUFFIX):
            why += (". A document file names a run only when it is a stored run's own file; "
                    "lineinfo-split ktime-report FILE reads a file of yours")
    else:
        # never another kernel's document: name the kernels that have one
        have = sorted({r.get("function") for r in ktime_rows(cfg, filters.name, None, None, runs)
                       if r.get("function")})
        why = ("no ktime has been stored for " + ", ".join(named)
               + " yet — run /api/ktime once"
               + (f". Stored ktime kernels for this artifact: "
                  f"{have}" if have else ""))
    return 404, {"ok": False, "stage": "request",
                 "code": "unknown_run" if asked else "no_stored_ktime", "error": why,
                 "hint": RUNS_HINT}


def _stored_payload(cfg: _OpConfig, row: dict, doc: dict, req: _GetRequest,
                    runs: Optional[list]) -> dict:
    """The reply for one stored run: its row's facts, the document, the lens and its notes."""
    payload = {"ok": True, "stage": "ktime-get", "name": row.get("artifact"),
               "function": row.get("function"), "run_id": row.get("id"),
               "patch_id": row.get("patch_id"),
               "stack_version": row.get("stack_version"),
               **{k: row[k] for k in MEASURED_KEYS if k in row},
               "gpu_type": row.get("gpu_type"), "launch": row.get("launch"),
               "execution": doc.get("run_provenance") or {},
               **({"launch_plan_mismatch": row["launch_plan_mismatch"]} if row.get("launch_plan_mismatch") else {}),
               "created_at": row.get("created_at"),
               **({"seeded": row["seeded"]} if row.get("seeded") else {}),
               # A document stored before the serve wrote the arch's per-SM limits gets them here, and a
               # stored key wins. The cached doc itself is never changed, and the whole-reply limit is still
               # judged on the stored document's size, which these two keys pass by about 45 bytes.
               "ktime": {**per_sm_limits(doc.get("arch")), **doc},
               "summary": ktime_sides.apply(lens_summary(doc), cfg.data_dir, doc,
                                                          doc_memo(cfg, row, doc, "sides")),
               # the kept instrumented cubin per shard, so a reload can still open its SASS (a
               # capture from an older store names a retained patch instead of a file)
               "shard_patches": [
                   {"shard": sm.get("id"),
                    **{k: sm[k] for k in ("patch_id", "cubin_file") if sm.get(k) is not None},
                    "new_pcs": sm.get("new_pcs"),
                    "pc_map": sm.get("pc_map")}
                   for sm in (doc.get("shards") or [])
                   if sm.get("patch_id") is not None or sm.get("cubin_file")]}
    if req.page is None or req.page["offset"] == 0:
        # every stored ktime of the artifact, not only this kernel's: it is the pane's reload list
        if runs is None:
            with stages.span("run_catalog"):
                runs = load_runs(cfg, row.get("artifact"))
        payload["runs"] = run_listing(ktime_rows(cfg, row.get("artifact"), None, None, runs), cfg)
    # the lifetime note rides the cached document, else is read from the catalog
    got = _cached_lifetime_note(row.get("id")) if runs is None else None
    if got is None:
        if runs is None:
            with stages.span("run_catalog"):
                runs = load_runs(cfg, row.get("artifact"))
        got = lifetime_note_of(
            ktime_rows(cfg, row.get("artifact"), row.get("function"), None, runs),
            row.get("id"), row)
        _keep_lifetime_note(row.get("id"), got)
    apply_lifetime_note(payload["summary"], got)
    return with_lens_warning(payload)
