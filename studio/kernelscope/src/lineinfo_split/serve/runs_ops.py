"""POST /api/runs: the stored runs, one compact row each, newest first.

Rows come from ``<data_dir>/rindex.json`` (the file the History pane reads
whole), filtered and paged, projected to what an agent picks a run by: run_id,
kind, created_at, artifact, function, patch_id, gpu, ok, median_us, verdict.
``gpu`` names the board that ran. A matching catalog label stays compact
(``RTX-PRO-6000``); a different board uses the result's ``gpu.device_name``.
Without a device identity, an old row keeps the label it recorded.
``verdict`` is what the row recorded, never inferred: a plan's expected verdict,
a compare's acceptance verdict, a ktime or sasstrace headline (cut to
``HEADLINE_CHARS``), or a profile's NCU duration, and ``plan differs: grid`` when the
run's state launched otherwise than under the plan it was made under (a JSON
row also carries ``plan_differs``, the keys). ``median_us`` joins the bench
ledger by ``run_id`` for the page's sassrun and pair artifacts (a compare's other
side is ``base_median_us``/``base_side``; a bench_pair row's are b's time and a's).

In an item store the rows are read from the run items, never by parsing the
whole rindex.json: ``run_id`` reads that run and its notes, ``name`` that
kernel's runs (the index's kernel column), and the unfiltered listing only the
newest ``offset + limit`` runs in the index's publication order, with the total
counted there. A filter no index column holds (``function``, ``kind``,
``version_id`` without ``name``) still reads every run. A data dir without an
item store reads a plain rindex.json with exp_tree's reader (no symlink,
size-capped), its projection cached by the bytes' identity. No index is no
runs; an unreadable one refuses ``rindex_unreadable``. Runs that failed before storing come from the
failure journal (serve/failed_runs.py) as ``rf_...`` rows with ``ok: false`` and
a ``FAILED at <stage>`` verdict, interleaved by ``created_at``; an unreadable
journal is only a note.

JSON rows carry the build fields recorded (``version_id``, ``stack_version``,
``cubin_sha256``, ``measured_version_id``, ``measured_from: "look"``). The
``version_id`` key keeps one version's runs (look mode,
docs/ux/HISTORY_STATE_CONTRACTS.md §2.6), each labelled ``state_match``:
``exact`` (its measured version or cubin hash) or ``probable`` (it names the
version on the base stack and no field disagrees); ``unmatched`` counts the
other stored runs, those of another state or of none the row can name. A failed
try (an ``rf_`` row) measured no state, so it is neither listed nor counted
there. An unknown version refuses 404 ``unknown_version``.

``run_id`` is the one run a reply named, a web-UI run's included (``run_result``
holds only runs sent with ``wait_s`` that went pending), answered whole: ``run``,
its row as stored (the failure journal's for an ``rf_`` id, with its uncut words),
for a sassrun ``bench``, its bench-ledger rows (the timing the index does not
carry), and ``table``, the buffer table the Overview draws of a sassrun that read
buffers back (serve/run/records.py ``table_of``: each buffer's head values and the
figures of its check, in the reply's shape, with ``h5_path`` while the run's .h5 is
there). A run stored before that table was kept, or whose stored table is
malformed (records.py ``stored_table``), has none. The other filters still narrow; no such run refuses 404 ``unknown_run``,
which names the run's .h5 export and its time when one was written under the id.
A phase-A run (serve/phase_a_runs.py) is stored when its build's verify lands:
until then its id refuses 409 ``phase_a_run_verifying``, and one its build never
stored refuses 404 ``phase_a_run_not_stored`` with the ``reason``.
"""
from __future__ import annotations

import heapq
import itertools
import json
import os
import re
import stat
import threading
import time
from typing import List, Optional, Tuple

from kerneltools import gpu_catalog

from rsi_core import forksafe

from .. import items
from ..items import run_pages, views
from ..stamps import stamp_key
from lineinfo_split.items import run_items
from .run_gpu import with_capture_gpu
from . import exptree, plan_versions
from .exptree import _cut
from .validate import _OpConfig, _ms, refuse, unknown_keys

__all__ = ["_op_runs", "RUNS_KEYS", "KINDS", "FORMATS", "COLUMNS"]

RUNS_KEYS = frozenset({"name", "function", "kind", "limit", "offset", "format",
                       "version_id", "run_id", "kinds", "rows_limit", "history"})
KINDS = ("sassrun", "ktime", "profile", "sasstrace", "pair")
# the kinds whose times live in the bench ledger
_BENCH_KINDS = ("sassrun", "pair")
# text: a legend line, then one TSV line a run; json: row objects
FORMATS = ("text", "json")
# TSV columns (a compare's JSON row may add base_median_us and base_side)
COLUMNS = ("run_id", "kind", "created_at", "artifact", "function", "patch_id",
           "gpu", "gpu_type", "ok", "median_us", "verdict")
BUILD_FIELDS = ("version_id", "stack_version", "cubin_sha256", "measured_version_id")
_VERSION_RE = re.compile(r"^v_[0-9a-f]{6,64}$")
RINDEX_SCHEMA = "lineinfo-split/rindex@1"
DEFAULT_LIMIT = 50
MAX_LIMIT = 1000
HEADLINE_CHARS = 120
FAILED_SHOWN = 3
_MAX_NAME = 200
_MAX_FUNCTION = 4096
# rn_ (a stored run) or rf_ (a failed one) and its hex; tests and seeds use other letters
_RUN_ID_RE = re.compile(r"^r[nf]_[0-9A-Za-z]{1,125}$")
# what the agents' listing (kinds, rows_limit, no version_id) leaves out of its rows: runs {run_id} has them
_UNLISTED = ("cubin_sha256", "device", "gpu_type", "patch_id")

# realpath -> ((dev, ino, mtime_ns, size), projected rows newest first), per process
_CACHE: dict = forksafe.fresh({})
_CACHE_MAX = 4
_CACHE_LOCK = forksafe.fresh(threading.Lock())
_CACHE_EPOCH = 0


def _cache_clear(scope=None) -> None:
    global _CACHE_EPOCH
    with _CACHE_LOCK:
        _CACHE_EPOCH += 1
        if scope is None:
            _CACHE.clear()
            _BOARDS.clear()
        else:
            key = os.path.realpath(scope)
            for path in [path for path, entry in _CACHE.items() if entry[2] == key]:
                _CACHE.pop(path, None)


def _str(v) -> Optional[str]:
    return v if isinstance(v, str) and v else None


items.on_forget_scope(_cache_clear)


# {"boards": the catalog's boards}, read once per process; a catalog that fails to load is not kept. A
# clear drops the key and leaves the boards a caller may be reading whole
_BOARDS: dict = forksafe.fresh({})


def _catalog_boards() -> dict:
    """``{gpu_type: board}`` of the GPU catalog's entries that name their board
    (``facts.device_name``), in catalog order, through the declared ``load_catalog``; empty
    when the catalog does not load here, and then read again on the next call."""
    got = _BOARDS.get("boards")
    if got is not None:
        return got
    try:
        from kerneltools import gpu_catalog
        out = {}
        for g in gpu_catalog.load_catalog()["gpus"]:
            board = ((g.get("facts") or {}).get("device_name") or {}).get("value")
            if isinstance(g.get("gpu_type"), str) and isinstance(board, str) and board.strip():
                out.setdefault(g["gpu_type"], board.strip())
    except Exception:        # no catalog here: rows keep the names they recorded
        return {}
    _BOARDS["boards"] = out
    return out


def _catalog_gpu(device: Optional[str], boards: dict) -> Optional[str]:
    """The first catalog gpu_type whose board is ``device`` (case-insensitive), else None."""
    want = (device or "").strip().lower()
    return next((t for t, b in boards.items() if want and b.lower() == want), None)


def _routing_label(row: dict, device: Optional[str]) -> Optional[str]:
    gpu = row.get("gpu") if isinstance(row.get("gpu"), dict) else {}
    return (_str(row.get("gpu_type")) or _str(gpu.get("gpu_type_requested"))
            or _catalog_gpu(device, _catalog_boards()))


def _gpu_column(row: dict, device: Optional[str]) -> Optional[str]:
    return gpu_catalog.result_gpu_name(_routing_label(row, device), device)


def _fmt(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".")


def _verdict(row: dict) -> Optional[str]:
    """What the row recorded about its result, as one short phrase."""
    kind = row.get("kind")
    parts = []
    if kind == "sassrun":
        if row.get("mode") == "compare":
            acc = row.get("acceptance")
            if isinstance(acc, dict) and isinstance(acc.get("pass"), bool):
                text = "compare " + ("PASS" if acc["pass"] else "FAIL")
                tier = exptree._int_or_none(acc.get("tier"))
                if tier is not None:
                    text += f" tier {tier}"
                reasons = acc.get("reasons")
                if not acc["pass"] and isinstance(reasons, list) and reasons:
                    text += ": " + _cut(reasons[0], 60)
                parts.append(text)
            else:
                # fail closed: no evaluator block is not a pass
                parts.append("compare not evaluated")
            # a pinned reference held to today's [expected] (run_outcome._reference_expected)
            # leads, because the stored-run chip shows only the first phrase
            o = row.get("outcome") if isinstance(row.get("outcome"), dict) else {}
            if str(o.get("note") or "").startswith("the reference"):
                parts.insert(0, "reference expected " + {"fail": "FAIL", "unverified": "UNVERIFIED"}
                             .get(o.get("state"), "not evaluated"))
            # kernel-lab 005: a reference built with other defines makes the call
            # one between two programs; after the compare's result, which the chip shows first
            if isinstance(row.get("built_defines"), dict):
                parts.append("defines differ from the reference")
        exp = row.get("expected")
        if row.get("mode") == "compare" and exptree.legacy_expected_pass(row):
            parts.append("expected not evaluated")
        elif isinstance(exp, dict) and isinstance(exp.get("pass"), bool):
            text = "expected " + ("PASS" if exp["pass"] else "FAIL")
            failed = [str(f) for f in exp.get("failed") or []
                      if isinstance(f, (str, int))] \
                if isinstance(exp.get("failed"), list) else []
            if not exp["pass"] and failed:
                shown = failed[:FAILED_SHOWN] + (["…"] if len(failed) > FAILED_SHOWN
                                                 else [])
                text += " (" + ", ".join(_cut(f, 40) for f in shown) + ")"
            parts.append(text)
    elif kind == "pair":
        # bench_pair: b's call against a in one dispatch, and the outputs it stands on
        t = row.get("timing") if isinstance(row.get("timing"), dict) else {}
        call = t.get("call")
        delta = exptree._num(t.get("delta_pct"))
        text = ("pair " + (f"{call} {delta:+.1f} %" if call in ("FASTER", "SLOWER", "PARITY")
                           and delta is not None
                           else call or "no call")
                + (f" ({t['why_code']})" if t.get("why_code") else "")
                # D8: a PARITY the tail charge made, which the delta alone contradicts
                + ("; faster only without its own slow launches"
                   if call == "PARITY" and exptree._num(t.get("tail_charge_us")) else ""))
        state = (row.get("outputs") or {}).get("state") \
            if isinstance(row.get("outputs"), dict) else None
        if state:
            text += f"; outputs {state}"
        vouched = [x for x in t.get("vouched") or () if x in ("a", "b")]
        v = row.get("vouch") if isinstance(row.get("vouch"), dict) else {}
        if vouched and v:
            # PAIR_VOUCH: where the vouch checked them, never read as the timed outputs, and
            # "at the timed launch" first, so the headline's cut keeps it
            from .pair_ops import _where
            at = sorted({_where((v.get(x) or {}).get("plan"), (v.get(x) or {}).get("shape"))
                         for x in vouched})
            text += (" at the timed launch; "
                     + ("b compared with a" if v.get("mode") == "same"
                        else f"{' and '.join(vouched)} checked")
                     + f" at {' and '.join(at)}")
        parts.append(_cut(text, HEADLINE_CHARS))
    elif kind in ("ktime", "sasstrace"):
        headline = row.get("headline")
        if kind == "ktime":
            from ..ktime import hang as _hang
            headline = _hang.listed_headline(row)
        if isinstance(headline, str) and headline:
            parts.append(_cut(headline, HEADLINE_CHARS))
    if kind == "sassrun":
        # an unverified schedule is never a clean pass
        uv = row.get("unverified_schedule")
        if isinstance(uv, dict):
            parts.insert(0, "UNVERIFIED schedule: "
                         + _cut(str(uv.get("reason") or uv.get("kind") or "unverified"), 60))
    elif kind == "profile":
        summary = row.get("ncu_summary")
        ns = exptree._num(summary.get("duration_ns")) \
            if isinstance(summary, dict) else None
        if ns is not None:
            parts.append(f"ncu {_fmt(ns / 1000.0)} us")
    differs = plan_versions.listed(row).get("plan_differs")
    if differs:
        # its state launched otherwise than under the plan it was made under
        parts.append("plan differs: " + ", ".join(differs))
    return "; ".join(parts) or None


def _project(row: dict, *, failed: bool = False) -> Optional[dict]:
    """An index row as a listing row (before the bench join), or None without an id."""
    run_id = row["id"] if failed else _str(row.get("id"))
    if run_id is None:
        return None
    kind = _str(row.get("kind"))
    mode = _str(row.get("mode"))
    gpu = row.get("gpu")
    device = _str(gpu.get("device_name")) if isinstance(gpu, dict) else None
    out = {"run_id": run_id,
           "kind": f"{kind}/{mode}" if kind == "sassrun" and mode else kind,
           "created_at": _str(row.get("created_at")),
           "artifact": _str(row.get("artifact")),
           "function": _str(row.get("function")),
           "patch_id": exptree._int_or_none(row.get("patch_id")),
           "gpu": _gpu_column(row, device),
           "gpu_type": _routing_label(row, device), "device": device,
           "ok": row["ok"] if isinstance(row.get("ok"), bool) else None,
           "verdict": None if failed else _verdict(row)}
    if failed:
        from . import failed_runs
        out.update(gpu=_str(row.get("gpu_type")), ok=False,
                   verdict=failed_runs.verdict(row, HEADLINE_CHARS),
                   stage=_str(row.get("stage")), code=_str(row.get("code")),
                   error=_str(row.get("error")), _kind=kind, _failed=True,
                   **({"plan_differs": row["plan_differs"]}
                      if isinstance(row.get("plan_differs"), list) else {}),
                   # the journal row itself, for run_id (the journal is small and not cached)
                   _row=row)
        return out
    # Keep only the source row here; the capture file has its own identity on every read.
    if kind in ("ktime", "sasstrace") and not device:
        out["_capture_row"] = row
    # the measured build (JSON rows only)
    for k in BUILD_FIELDS:
        v = _str(row.get(k))
        if v is not None:
            out[k] = v
    # a saved state's measure-only run is that state's, never the working copy's
    if _str(row.get("measured_from")) is not None:
        out["measured_from"] = row["measured_from"]
    # a tutorial recording is labelled "recorded on <GPU>" (JSON rows only)
    if isinstance(row.get("seeded"), dict):
        out["seeded"] = row["seeded"]
    out.update(plan_versions.listed(row))
    # filter keys ride under a private name, never in a reply
    out["_kind"] = kind
    if row.get("ktime_run_id"):
        out["_ktime_timed"] = True        # a ktime capture's own timed launch (serve/ktime_timed.py)
    out["_reader"] = _reader(row)
    return out


def _reader(row: dict) -> Optional[str]:
    """The op that reads a stored run whole when its row holds what that op reads, else None (runs)."""
    if row.get("ok") is not True:
        return None
    kind = row.get("kind")
    if kind == "ktime" and row.get("ktime_file"):
        return "ktime_get"
    if kind == "sasstrace" and isinstance(row.get("sasstrace_file"), str):
        return "sass_trace_get"
    if kind == "profile" and isinstance(row.get("profile"), dict):
        return "profile_get"
    return None


def _read_call(row: dict) -> dict:
    """The call that reads a listed run whole: its kind's reader, else runs {run_id}."""
    op = row.get("_reader") or "runs"
    return {"op": op, "run_id": row["run_id"], **({"name": row["artifact"]} if op == "profile_get" else {})}


def _zone() -> tuple:
    """The local zone time.mktime reads (set by time.tzset), which a zone-less stamp's key needs."""
    return time.timezone, time.altzone, time.daylight, time.tzname


def _merge_key(row: dict):
    """A row's created_at parsed for the failure journal's merge, kept on the row: a cached index
    row parses once per index (the cache is keyed by the local zone too), and only once a journal needs it."""
    t = row.get("_t")
    if t is None:
        t = row["_t"] = stamp_key(row["created_at"])
    return t


def _index_path(data_dir: str) -> Tuple[str, Optional[str]]:
    """The run index's path, and why it must not be read (else None)."""
    path = exptree._catalog_path(data_dir, "rindex.json")
    real = os.path.realpath(path)
    base = os.path.realpath(data_dir)
    try:
        inside = os.path.commonpath((base, real)) == base
    except ValueError:
        inside = False
    if not inside:
        # O_NOFOLLOW guards only the last component: a symlinked parent would aim outside the data dir
        return path, (f"{path} resolves outside the data dir ({real}); refusing "
                      "to read it")
    return path, None


def _index_rows(data_dir: str) -> Tuple[Optional[List[dict]], Optional[str]]:
    """(projected rows newest first, None), ([], None) without an index, or
    (None, why) when it exists but cannot be read."""
    with _CACHE_LOCK:
        epoch = _CACHE_EPOCH
    path, why = _index_path(data_dir)
    if why is not None:
        return None, why
    real = os.path.realpath(path)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return [], None
    except OSError as e:
        return None, f"{path}: {e}"
    from ..statkey import from_stat
    if stat.S_ISREG(st.st_mode):
        # a zone-less stamp's sort key is local time
        key = (from_stat(st), _zone())
        with _CACHE_LOCK:
            hit = _CACHE.get(real)
        if hit is not None and hit[0] == key:
            return hit[1], None
    doc, fst = views.read_json_stat(path, exptree.MAX_JSON_BYTES)
    if fst is None:
        return None, (f"{path} is not a readable run index (a symlink, not a "
                      "regular file, over 64 MB, or not JSON)")
    if not isinstance(doc, dict) or doc.get("schema") != RINDEX_SCHEMA \
            or not isinstance(doc.get("runs"), list):
        return None, (f"{path} is not a {RINDEX_SCHEMA} document "
                      "({\"schema\", \"runs\": [...]})")
    rows = [p for p in (_project(r) for r in doc["runs"] if isinstance(r, dict))
            if p is not None]
    rows.reverse()
    key = (from_stat(fst), _zone())
    with _CACHE_LOCK:
        if epoch == _CACHE_EPOCH:
            while len(_CACHE) >= _CACHE_MAX and real not in _CACHE:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[real] = (key, rows, os.path.realpath(data_dir))
    return rows, None


# _whole's default: read the row again from a plain run index file
_REREAD = object()


def _whole(cfg: _OpConfig, row: dict, full=_REREAD) -> Tuple[Optional[dict], List[dict]]:
    """A listed run as stored: its row (the run index's, or the failure journal's) and
    a sassrun's bench-ledger rows. In an item store ``full`` is the row the listing read from
    the run's own item; a plain index file's listing cache keeps projections only, so its
    row is read again (None when it is gone meanwhile)."""
    rid = row["run_id"]
    if row.get("_failed"):
        from . import failed_runs
        # its uncut words from its record file, else the journal row the listing read
        full, _why = failed_runs.read_full(cfg.data_dir, rid)
        return full or row["_row"], []
    if full is _REREAD:
        path, why = _index_path(cfg.data_dir)
        doc = None if why else exptree._read_json(path)
        runs = doc.get("runs") if isinstance(doc, dict) else None
        full = next((r for r in reversed(runs) if isinstance(r, dict) and r.get("id") == rid),
                    None) if isinstance(runs, list) else None
    bench: List[dict] = []
    d = (exptree._safe_artifact_dir(cfg.workdir, row["artifact"])
         if row["_kind"] in _BENCH_KINDS and row["artifact"] else None)
    if d is not None:
        led = exptree._read_json(os.path.join(d, "bench_ledger.json"),
                                 exptree.MAX_LEDGER_BYTES)
        entries = led.get("entries") if isinstance(led, dict) else None
        if isinstance(entries, list):
            bench = [e for e in entries if isinstance(e, dict) and e.get("run_id") == rid]
    return with_capture_gpu(cfg, full) if full is not None else None, bench


# ---- an item store's runs, read narrowly ------------------------------------------------------
# In an item store every run is a run item (items/run_items.py), and the rindex view is a layout of
# those items. A listing reads only what it answers: one run by its id, one kernel's runs by the
# index's kernel column, or the newest page of all runs in the index's publication order. Each row
# is the one the view lays out (the run's meta with its notes merged), so the reply is the one the
# whole-file read gave. A data dir without an item store keeps reading a plain rindex.json.


def _stored_row(data_dir: str, rid: str) -> Tuple[Optional[dict], Optional[str]]:
    """``(the stored run's row as the view shows it, None)``, ``(None, None)`` when no such run is
    stored (a damaged one included, which the view leaves out), or ``(None, why)``."""
    try:
        return run_items.row(data_dir, rid), None
    except items.ItemError as e:
        if e.code == "item_unreadable":
            return None, None
        return None, f"run {rid} could not be read ({e.code}: {e})"


def _kernel_rows(data_dir: str, names) -> Tuple[Optional[List[dict]], Optional[str]]:
    with items.reading(data_dir) as db:
        nested = db.in_transaction
        if not nested:
            db.execute("BEGIN")
        try:
            return _kernel_rows_snapshot(data_dir, names)
        finally:
            if not nested:
                db.rollback()


def _kernel_rows_snapshot(data_dir, names):
    """Projected candidate rows newest first, selected by their own or their notes' artifact.
    The caller confirms the merged artifact, so a later note may move a run between targets.
    """
    from ..items import history_keys, lookups
    keyed = []
    try:
        docs = lookups.listed_documents(data_dir, 'run', history_keys.runs_for_artifacts(data_dir, names))
        notes = run_items.notes_of(data_dir, (doc['id'] for doc in docs))
        keyed.extend(((doc.get('published_ns') or 0, doc['id']), run_items.merge_notes(doc, notes))
                     for doc in docs)
    except items.ItemError as error:
        return None, f"the runs of {', '.join(sorted(names))} could not be read ({error.code}: {error})"
    # the view's order is publication order, then id; a listing reads it newest first
    keyed.sort(key=lambda kr: kr[0], reverse=True)
    return [p for p in (_project(r) for _key, r in keyed) if p is not None], None


def _kernel_kinds(data_dir, name, function, kinds):
    """Each requested kind's newest row, without traversing the kernel's earlier runs."""
    kernel = run_items.kernel_of({"artifact": name})
    if not kernel:
        return None
    with items.reading(data_dir) as db:
        nested = db.in_transaction
        if not nested:
            db.execute("BEGIN")
        try:
            if run_pages.kernel_has_notes(data_dir, kernel):
                return None
            rows = []
            for kind in kinds:
                row = run_pages.newest_kind(data_dir, kernel, name, kind, function)
                projected = _project(row) if row is not None else None
                if projected is not None:
                    rows.append(projected)
                    if kind == "sassrun" and projected.get("_ktime_timed"):
                        plain = run_pages.newest_kind(data_dir, kernel, name, kind, function,
                                                     plain=True)
                        p = _project(plain) if plain is not None else None
                        if p is not None:
                            rows.append(p)
            return rows
        finally:
            if not nested:
                db.rollback()


def _streamed(data_dir: str, *, batch=256):
    """Every run's projected row newest first, read from the index a batch at a time, each with
    only its own notes. A listing filtered by what no index column holds (function, kind,
    version, kinds without a name) reads all of it."""
    source = iter(run_pages.newest_first(data_dir, "run", batch=batch))
    while True:
        rows = list(itertools.islice(source, batch))
        if not rows:
            return
        notes = run_items.notes_of(data_dir, (rid for rid, _clock, _raw in rows))
        for _rid, _clock, raw in rows:
            projected = _project(run_items.merge_notes(json.loads(raw), notes))
            if projected is not None:
                yield projected


def _store_page(data_dir: str, failed: List[dict], offset: int,
                limit: int) -> Tuple[List[dict], int]:
    """``(the page from offset, the total)`` of the unfiltered listing, the failure journal's rows
    interleaved as the whole listing interleaves them: only the newest ``offset + limit`` runs are
    read, and the total is counted in the index."""
    n = run_pages.count(data_dir, "run")
    merged = heapq.merge(_streamed(data_dir, batch=min(256, max(1, offset + limit))), failed,
                         key=_merge_key, reverse=True)
    return list(itertools.islice(merged, offset, offset + limit)), n + len(failed)


def _h5_export(cfg: _OpConfig, run_id: str,
               name: Optional[str] = None) -> Optional[Tuple[str, str]]:
    """``(workdir-relative path, UTC time)`` of the .h5 export written under ``run_id``
    (``<workdir>/<name>/runs/<run_id>.h5``, under ``name`` when given), or None: the evidence
    that a run without a record happened on this serve, and when."""
    import glob
    from .validate import _sanitize_name
    base = os.path.realpath(cfg.workdir)
    sub = glob.escape(_sanitize_name(name)) if name is not None else "*"
    for p in sorted(glob.glob(os.path.join(glob.escape(cfg.workdir), sub, "runs",
                                           run_id + ".h5"))):
        real = os.path.realpath(p)
        if os.path.islink(p) or os.path.commonpath((base, real)) != base:
            continue
        try:
            t = os.path.getmtime(p)
        except OSError:
            continue
        return (os.path.relpath(real, base),
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)))
    return None


def _failed_rows(data_dir: str, *, kernels=None) -> Tuple[List[dict], Optional[str]]:
    """The failure journal as listing rows newest first, and why it could not be read."""
    from . import failed_runs
    got, why = failed_runs.read(data_dir, kernels=kernels)
    out = [_project(r, failed=True) for r in reversed(got or [])]
    return out, why


def _bench_join(cfg: _OpConfig, page: List[dict]) -> Tuple[dict, dict]:
    """{run_id: {side: median_us}} for the page's sassrun and pair rows from their
    bench ledgers, and notes on what was not read. A pair's two rows share its run id,
    so they are keyed by ``pair_side`` ("a", "b"), or a's time would overwrite b's."""
    from .ledger_ops import _entry_median_ms
    wanted: dict = {}
    for r in page:
        if r["_kind"] in _BENCH_KINDS and r["artifact"] and not r.get("_failed"):
            wanted.setdefault(r["artifact"], set()).add(r["run_id"])
    notes: dict = {}
    names = sorted(wanted)
    if len(names) > exptree.MAX_LEDGERS:
        notes["bench_truncated"] = len(names) - exptree.MAX_LEDGERS
        names = names[:exptree.MAX_LEDGERS]
    budget = exptree.MAX_LEDGER_TOTAL_BYTES
    found: dict = {}
    for name in names:
        d = exptree._safe_artifact_dir(cfg.workdir, name)
        if d is None:
            notes.setdefault("unsafe_names", []).append(name[:80])
            continue
        if budget <= 0:
            notes["ledger_budget_exhausted"] = True
            break
        path = os.path.join(d, "bench_ledger.json")
        led, st = views.read_json_stat(path, min(exptree.MAX_LEDGER_BYTES, budget))
        if st is None:
            if os.path.lexists(path):
                notes.setdefault("ledgers_unreadable", []).append(name[:80])
            continue
        budget -= st.st_size
        entries = led.get("entries") if isinstance(led, dict) else None
        if not isinstance(entries, list):
            notes.setdefault("ledgers_unreadable", []).append(name[:80])
            continue
        ids = wanted[name]
        for e in entries:
            if not isinstance(e, dict) or not isinstance(e.get("run_id"), str) \
                    or e["run_id"] not in ids:
                continue
            if isinstance(e.get("timing_withheld"), str):
                # a withheld ABBA round: the reason instead of a time
                found.setdefault(e["run_id"], {})["timing_withheld"] = \
                    (0.0, e["timing_withheld"][:300])
                continue
            ms = _entry_median_ms(e)
            if ms is None:
                continue
            side = (_str(e.get("pair_side")) if e.get("mode") == "pair" else None) \
                or _str(e.get("side")) or "original"
            t = exptree._num(e.get("t")) or 0.0
            sides = found.setdefault(e["run_id"], {})
            if side not in sides or t >= sides[side][0]:
                sides[side] = (t, ms * 1000.0)
    return {rid: {s: us for s, (_t, us) in sides.items()}
            for rid, sides in found.items()}, notes


def _with_gpu(cfg, row: dict) -> dict:
    source = row.get("_capture_row")
    if source is None:
        return row
    got = with_capture_gpu(cfg, source)
    gpu = got.get("gpu") if isinstance(got.get("gpu"), dict) else {}
    device = _str(gpu.get("device_name"))
    return dict(row, gpu=_gpu_column(got, device), gpu_type=_routing_label(got, device),
                device=device)


def _with_bench(row: dict, sides: Optional[dict]) -> dict:
    out = {k: v for k, v in row.items() if not k.startswith("_")}
    if sides and "timing_withheld" in sides:
        # a withheld ABBA round: its sides' times belong to no one, so say why
        out["timing_withheld"] = sides["timing_withheld"]
        return out
    if sides:
        # a pair's b is the side being worked on, and a its baseline
        subject = next((s for s in ("patched", "original", "b") if s in sides),
                       sorted(sides)[0])
        out["median_us"] = round(sides[subject], 3)
        base = next((s for s in ("ref", "original", "patched", "a")
                     if s in sides and s != subject), None)
        if base is not None:
            out["base_median_us"] = round(sides[base], 3)
            out["base_side"] = base
    return out


def _stored(row: dict) -> bool:
    """A run a pane can read: a refused try (an rf_ row of the failure journal) stored nothing."""
    return not row.get("_failed") and not str(row.get("run_id") or "").startswith("rf_")


def _kinds_reply(cfg: _OpConfig, rows, match, name, function, kinds, vid, vcubin, rows_limit,
                 fwhy, t0, history=()) -> Tuple[int, dict]:
    """``runs {kinds}``: each kind's newest stored run in one reply, as the Output pane reads
    them when a kernel opens (webui/outputpane_traces.js arriveStored), where it was one listing
    a kind and up to eight more pages each. ``newest``: the copy's own newest run of each kind,
    under ``name`` alone (a run measured from a look is that saved state's). With ``version_id``:
    ``rows``, each kind's stored runs of that state with their ``state_match`` (of the first
    ``rows_limit`` matched, 50 by default, as the page's listing kept them), ``unmatched`` per kind,
    ``newest_any``, each kind's newest stored run of any state under ``name`` alone (a
    tutorial's recording the state may show, labelled as another build's), and for the kinds the
    ``history`` key names, ``history``: each one's newest stored runs of any state under ``name``,
    as many as ``rows``, which the result tabs' pickers list beside the state's own. Without it,
    ``rows_limit`` lists each kind's newest stored runs. The sassrun the page draws as its last
    run carries its stored buffer table (:func:`_attach_tables`). When that run is a ktime
    capture's timed launch, the run this listing would draw without timed launches stands in its
    place, with its table, if it ran the same cubin, as the live page keeps that run on screen;
    else the timed launch stays. The replacement comes from these same
    snapshot rows; the narrow reader includes one indexed plain candidate."""
    by_kind = {k: [r for r in match if r["_kind"] == k] for k in kinds}
    # the name alone: version_id widens match to the agent copies, whose runs are no copy's own
    own = [r for r in rows if (name is None or r["artifact"] == name)
           and (function is None or r["function"] == function)]
    newest = {k: next((r for r in own if r["_kind"] == k and _stored(r)
                       and r.get("measured_from") != "look"), None) for k in kinds}
    out = {"ok": True, "stage": "runs", "kinds": list(kinds)}
    notes: dict = {}

    def joined(group):
        """``group``'s rows projected, each with its bench median: one join a group, as each listing
        the page read made its own, so one group's ledgers never crowd out another's."""
        bench, why = _bench_join(cfg, [r for r in group if r is not None])
        # over every join: names in any, ledgers left unread summed, a budget spent in any
        for k, v in why.items():
            if isinstance(v, list):
                notes[k] = sorted(set(notes.get(k, [])) | set(v))
            elif isinstance(v, bool):
                notes[k] = notes.get(k, False) or v
            else:
                notes[k] = notes.get(k, 0) + v
        return [None if r is None else
                {k: v for k, v in _with_bench(_with_gpu(cfg, r), bench.get(r["run_id"])).items()
                 if v is not None or k in ("run_id", "kind", "ok")} for r in group]
    if vid is not None:
        cap = rows_limit or DEFAULT_LIMIT
        listed, unmatched = {}, {}
        for k in kinds:
            kept, n = [], 0
            for r in by_kind[k]:
                if r.get("_failed"):
                    continue          # a failed try measured no state
                m = _state_match(r, vid, vcubin)
                if m is None:
                    n += 1
                elif len(kept) < cap:
                    kept.append(dict(r, state_match=m))
            # the page kept the stored ones of the listing's page
            listed[k], unmatched[k] = [r for r in kept if _stored(r)], n
        # the plain listing's walk: the name alone, without the copies version_id widens it to
        newest_any = {k: next((r for r in own if r["_kind"] == k and _stored(r)), None) for k in kinds}
        # the kinds asked for, each one's newest stored runs of every state, as the result tabs' pickers list them
        history = {k: [r for r in own if r["_kind"] == k and _stored(r)][:cap] for k in history}
    elif rows_limit is not None:
        # the agents' listing of every version's results, newest first by when each ran: publication order
        # would put a recording seeded again ahead of a newer run
        listed = {k: sorted((r for r in by_kind[k] if _stored(r)), key=_merge_key, reverse=True)[:rows_limit]
                  for k in kinds}
    # the sassrun the page draws: with version_id the first of the state's rows, else the newest
    drawn = None
    if "sassrun" in kinds:
        drawn = (listed["sassrun"] or [None])[0] if vid is not None else newest["sassrun"]
    if (drawn or {}).get("_ktime_timed") and drawn.get("cubin_sha256"):
        if vid is not None:
            plain = next((dict(r, state_match=m) for r in by_kind["sassrun"]
                          if _stored(r) and not r.get("_ktime_timed")
                          and (m := _state_match(r, vid, vcubin)) is not None), None)
        else:
            plain = next((r for r in own if r["_kind"] == "sassrun" and _stored(r)
                          and not r.get("_ktime_timed") and r.get("measured_from") != "look"), None)
        if plain and plain.get("cubin_sha256") == drawn["cubin_sha256"]:
            if vid is not None:
                rest = [r for r in listed["sassrun"] if r["run_id"] != plain["run_id"]]
                listed["sassrun"] = ([plain] + rest)[:rows_limit or DEFAULT_LIMIT]
            else:
                newest["sassrun"] = plain
    out["newest"] = dict(zip(kinds, joined([newest[k] for k in kinds])))
    if vid is not None or rows_limit is not None:
        out["rows"] = {k: joined(listed[k]) for k in kinds}
    if vid is None and rows_limit is not None:
        # the agents' listing: each row with the call that reads it whole, without the build and routing
        # fields no agent picks a row by, and without the name and function the filters say once
        said = {"artifact": name, "function": function}

        def agents(row, src):
            kept = {f: v for f, v in row.items() if f not in _UNLISTED and (v is None or said.get(f) != v)}
            return dict(kept, read=_read_call(src))
        out["rows"] = {k: [agents(r, src) for r, src in zip(out["rows"][k], listed[k])] for k in kinds}
    if vid is not None:
        out["unmatched"] = unmatched
        out["newest_any"] = dict(zip(kinds, joined([newest_any[k] for k in kinds])))
        if history:
            out["history"] = {k: joined(part) for k, part in history.items()}
    _attach_tables(cfg, out)
    filters = {k: v for k, v in (("name", name), ("function", function), ("version_id", vid))
               if v is not None}
    if filters:
        out["filters"] = filters
    if fwhy:
        notes["failed_runs_unreadable"] = fwhy
    if notes:
        out["notes"] = notes
    out["elapsed_ms"] = _ms(t0)
    return 200, out


def _attach_tables(cfg: _OpConfig, out: dict) -> None:
    """The buffer table stored with the one sassrun the Overview draws as its last run
    (webui/outputpane_traces.js arriveStored: ``newest``, or with ``version_id`` the first of
    ``rows``, else ``newest_any``), as that entry's ``table`` (run/records.py stored_table), so a
    reload draws the card with its table from this one reply. Only that run's payload is read, the
    reply carries the table once, and the index rows never carry one."""
    if not run_pages.is_store(cfg.data_dir):
        return
    from .run.records import stored_table
    if "newest_any" in out:
        # look mode: the looked state's first run, else a seeded recording of any state (the page
        # shows no other state's run of yours)
        first = ((out.get("rows") or {}).get("sassrun") or [None])[0]
        top = (out.get("newest_any") or {}).get("sassrun")
        e = first or (top if (top or {}).get("seeded") else None)
    else:
        e = (out.get("newest") or {}).get("sassrun")
    rid = str((e or {}).get("run_id") or "")
    if not rid.startswith("rn_"):
        return
    try:
        table = stored_table(cfg, rid)
    except Exception:                           # the table is advisory: the listing still answers
        return
    if table:
        e["table"] = table


def _state_match(row: dict, vid: str, cubin: Optional[str]) -> Optional[str]:
    """"exact", "probable" or None: how a row measured version ``vid`` (frozen cubin ``cubin``)."""
    measured, sha = row.get("measured_version_id"), row.get("cubin_sha256")
    if measured == vid:
        return "exact"
    if measured is not None:
        # a row naming the state it measured belongs to that state alone, even
        # when another state has the same bytes
        return None
    if cubin and sha == cubin:
        return "exact"
    if row.get("version_id") != vid:
        return None
    # a patch run of the named version ran other bytes, as does a row naming other bytes
    if row.get("stack_version") not in (None, "original", "p0"):
        return None
    # or a patch id (rows older than stack_version)
    if row.get("patch_id") not in (None, 0):
        return None
    if measured is not None or (sha is not None and cubin):
        return None
    return "probable"


def _tsv_line(row: dict) -> str:
    cells = []
    for col in COLUMNS:
        v = row.get(col)
        if col == "ok":
            cell = {True: "ok", False: "fail"}.get(v, "-")
        elif col == "median_us" and v is not None:
            cell = _fmt(v)
            if row.get("base_side"):
                cell += f" ({row['base_side']} {_fmt(row['base_median_us'])})"
        elif v is None:
            cell = "-"
        else:
            cell = str(v)
        cells.append(" ".join(cell.split()) or "-")
    return "\t".join(cells)


def _op_runs(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Stored runs (sassrun, ktime, profile, sasstrace) and the ones that failed before storing, newest first: one compact row a run with its verdict and bench median. Hermetic.
"""
    err = unknown_keys(body, RUNS_KEYS, "runs")
    if err is not None:
        return err
    t0 = time.monotonic()
    name, function, kind = body.get("name"), body.get("function"), body.get("kind")
    if name is not None and (not isinstance(name, str) or not name
                             or len(name) > _MAX_NAME):
        return refuse(400, "request", "bad_request",
                      "'name' must be an artifact name (the filter), or absent")
    if function is not None and (not isinstance(function, str) or not function
                                 or len(function) > _MAX_FUNCTION):
        return refuse(400, "request", "bad_request",
                      "'function' must be a kernel name (the filter), or absent")
    if kind is not None and kind not in KINDS:
        return refuse(400, "request", "bad_request",
                      f"'kind' must be one of {list(KINDS)}, or absent")
    limit = body.get("limit", DEFAULT_LIMIT)
    if isinstance(limit, bool) or not isinstance(limit, int) \
            or not 1 <= limit <= MAX_LIMIT:
        return refuse(400, "request", "bad_request",
                      f"'limit' must be an int 1..{MAX_LIMIT} (rows a page)")
    offset = body.get("offset", 0)
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        return refuse(400, "request", "bad_request",
                      "'offset' must be an int >= 0 (a reply's next_offset)")
    fmt = body.get("format", "text")
    if fmt not in FORMATS:
        return refuse(400, "request", "bad_request",
                      f"'format' must be one of {list(FORMATS)}: text (a legend, "
                      "then one TSV line a run) or json (row objects)")
    history, asked = body.get("history"), body.get("kinds") or ()
    if history is not None and (body.get("version_id") is None or name is None or not isinstance(history, list)
                                or not all(isinstance(k, str) and k in asked for k in history)):
        return refuse(400, "request", "bad_request",
                      "'history' (with name, version_id and kinds) must list some of the kinds: "
                      "their newest stored runs of every state",
                      hint="a kernel's stored results of every version, each with the call that reads it: "
                           "runs {name, function, kinds, rows_limit, format: \"json\"}, and trace_list {name, "
                           "format: \"json\"} for its CUDA traces")
    vid = body.get("version_id")
    vcubin = None
    if vid is not None:
        if not isinstance(vid, str) or not _VERSION_RE.match(vid):
            return refuse(400, "request", "bad_request",
                          "'version_id' must be a version id (v_<hex>): the runs "
                          "that measured that version")
        from ..versions import descriptor_in, descriptor_of, thinned_of
        from .look_measure import members
        # the version as a build of the named kernel's family (its agents' copies and its
        # reference twin measure it too), or with no name the one build of it there is
        desc = (descriptor_in(cfg.data_dir, vid, members(cfg.data_dir, cfg.workdir, name)) if name
                else descriptor_of(cfg.data_dir, vid, kernel=None))
        thinned = False
        if desc is None:
            kernels = members(cfg.data_dir, cfg.workdir, name) if name else [None]
            thinned = any(thinned_of(cfg.data_dir, vid, kernel=k) is not None for k in kernels)
        if not isinstance(desc, dict) and not thinned:
            return refuse(404, "request", "unknown_version",
                          f"no version {vid} in this serve's catalog")
        vcubin = _str(((desc or {}).get("hashes") or {}).get("cubin_sha256"))
    kinds, rows_limit = body.get("kinds"), body.get("rows_limit")
    if kinds is not None:
        if (not isinstance(kinds, list) or not kinds or len(set(map(str, kinds))) != len(kinds)
                or any(k not in KINDS for k in kinds)):
            return refuse(400, "request", "bad_request",
                          f"'kinds' must be a list of distinct kinds from {list(KINDS)}")
        clash = [k for k in ("kind", "run_id", "offset", "limit") if body.get(k) is not None]
        if body.get("format") == "text":
            clash.append("format: text (kinds answers JSON rows)")
        if clash:
            return refuse(400, "request", "bad_request",
                          f"'kinds' answers each kind's newest run: drop {clash}")
    if rows_limit is not None and (kinds is None or isinstance(rows_limit, bool)
                                   or not isinstance(rows_limit, int)
                                   or not 1 <= rows_limit <= MAX_LIMIT):
        return refuse(400, "request", "bad_request",
                      f"'rows_limit' (with 'kinds') must be an int 1..{MAX_LIMIT}: each kind's rows")
    run_id = body.get("run_id")
    if run_id is not None and (not isinstance(run_id, str) or not _RUN_ID_RE.fullmatch(run_id)):
        return refuse(400, "request", "bad_request",
                      "'run_id' must be a run id (rn_…, or a failed run's rf_…): that "
                      "one run, whole")
    if run_id is not None and offset:
        return refuse(400, "request", "bad_request",
                      "'offset' pages a listing and 'run_id' names one run: drop 'offset'")
    store = run_pages.is_store(cfg.data_dir)
    stored = None
    if run_id is not None:
        if store:
            # a stored run is answered from its own item, so no phase-A record is looked for
            # (refusal answers None for a stored run) and no artifact directory is globbed
            stored, why = _stored_row(cfg.data_dir, run_id)
            if why is not None:
                return refuse(500, "rindex", "rindex_unreadable", why,
                              hint="the run's item is the serve's own record")
        if stored is None:
            # a phase-A run's record waits for its build's verify; this read stores it if the
            # verify landed and nothing stored it yet (serve/phase_a_runs.py)
            from . import phase_a_runs
            held = phase_a_runs.refusal(cfg, run_id, name)
            if held is not None:
                return held
            if store:
                stored, why = _stored_row(cfg.data_dir, run_id)
                if why is not None:
                    return refuse(500, "rindex", "rindex_unreadable", why,
                                  hint="the run's item is the serve's own record")

    # a state's runs list under the target and its agents' copies (§2.7)
    names = {name}
    if name is not None and vid is not None:
        from .agent_copy import family
        from ..names import is_twin, twin_name
        names = set(family(cfg.workdir, name))
        names |= {twin_name(n) for n in names if not is_twin(n)}
    failed, fwhy = _failed_rows(cfg.data_dir, kernels=names if name is not None else None)
    if store and name is not None and kinds is not None and vid is None and rows_limit is None:
        selected = _kernel_kinds(cfg.data_dir, name, function, kinds)
        if selected is not None:
            return _kinds_reply(cfg, selected, selected, name, function, kinds, vid, vcubin,
                                rows_limit, fwhy, t0)
    if store and run_id is None and name is None and function is None and kind is None \
            and vid is None and kinds is None:
        page, total = _store_page(cfg.data_dir, failed, offset, limit)
        return _page_reply(cfg, body, page, total, offset, fmt, None, None, fwhy, t0)
    if not store:
        rows, why = _index_rows(cfg.data_dir)
        if rows is None:
            return refuse(500, "rindex", "rindex_unreadable", why,
                          hint="the run index is the serve's own record; move the "
                               "file aside to start a fresh one")
    elif run_id is not None:
        rows = [p for p in (_project(stored),) if p is not None] if stored is not None else []
    elif name is not None:
        rows, why = _kernel_rows(cfg.data_dir, names)
        if rows is None:
            return refuse(500, "rindex", "rindex_unreadable", why,
                          hint="the run items are the serve's own record")
    else:
        rows = list(_streamed(cfg.data_dir))
    if failed:
        if store and name is not None:
            # one kernel's rows merge with that kernel's failed tries only, so where a try lists
            # never depends on another kernel's runs
            failed = [r for r in failed if r["artifact"] in names]
        # interleave the two sources by created_at
        rows = list(heapq.merge(rows, failed, key=_merge_key, reverse=True))
    match = [r for r in rows
             if (name is None or r["artifact"] in names)
             and (function is None or r["function"] == function)
             and (kind is None or r["_kind"] == kind)
             and (run_id is None or r["run_id"] == run_id)]
    if kinds is not None:
        return _kinds_reply(cfg, rows, match, name, function, kinds, vid, vcubin, rows_limit, fwhy, t0,
                            history or ())
    unmatched = 0
    if vid is not None:
        kept = []
        for r in match:
            if r.get("_failed"):
                # a failed try measured no state, so it is no stored run "of another state"
                continue
            m = _state_match(r, vid, vcubin)
            if m is None:
                unmatched += 1
            else:
                kept.append(dict(r, state_match=m))
        match = kept
    whole = None
    if run_id is not None:
        # a row rewritten away between the listing's read and this one is gone too
        whole = _whole(cfg, match[0], stored if store else _REREAD) if match else (None, [])
        if whole[0] is None:
            others = [k for k in ("name", "function", "kind", "version_id")
                      if body.get(k) is not None]
            # an export under the named artifact (or any, with no name) is evidence; the other
            # filters may only have missed a stored run
            seen = (_h5_export(cfg, run_id, name)
                    if not [k for k in others if k != "name"] else None)
            if seen is not None:
                # the run happened here, after any restart: say so, so no hint blames one
                return refuse(404, "request", "unknown_run",
                              f"no stored run {run_id!r} on this serve: an .h5 export was "
                              f"written under this id at {seen[1]} ({seen[0]}), but no run "
                              "record was stored for it",
                              hint="a pending-apply run, or a phase-A run whose build never "
                                   "verified, writes its export but no record: run the kernel "
                                   "again for a stored run (runs {name} lists the stored ones)",
                              h5_path=seen[0], made_at=seen[1])
            return refuse(404, "request", "unknown_run",
                          f"no stored run {run_id!r} on this serve"
                          + (f" that matches {', '.join(others)}" if others else ""),
                          hint="runs {name} lists the stored runs and failed attempts")
    return _page_reply(cfg, body, match[offset:offset + limit], len(match), offset, fmt,
                       unmatched if vid is not None else None, whole, fwhy, t0)


def _page_reply(cfg: _OpConfig, body: dict, page: List[dict], total: int, offset: int, fmt: str,
                unmatched: Optional[int], whole, fwhy, t0) -> Tuple[int, dict]:
    """The listing's reply for ``page``, the rows from ``offset`` of the ``total`` that matched."""
    name, function, kind = body.get("name"), body.get("function"), body.get("kind")
    vid, run_id = body.get("version_id"), body.get("run_id")
    bench, notes = _bench_join(cfg, page)
    out_rows = [_with_bench(_with_gpu(cfg, r), bench.get(r["run_id"])) for r in page]
    more = offset + len(page) < total
    out = {"ok": True, "stage": "runs", "total": total, "offset": offset,
           "count": len(page)}
    if unmatched is not None:
        out["unmatched"] = unmatched
    if more:
        out["next_offset"] = offset + len(page)
    filters = {k: v for k, v in (("name", name), ("function", function),
                                 ("kind", kind), ("version_id", vid),
                                 ("run_id", run_id)) if v is not None}
    if filters:
        out["filters"] = filters
    if fmt == "text":
        legend = (f"# {len(page)} of {total} runs, newest first, from offset "
                  f"{offset}" + (f"; next_offset {out['next_offset']}" if more else "")
                  + ". gpu_type is the routing label for reruns. Tab-separated: " + " ".join(COLUMNS)
                  + " (ok: the run executed; the verdict says whether it passed)")
        out["text"] = "\n".join([legend] + [_tsv_line(r) for r in out_rows])
    else:
        out["rows"] = [{k: v for k, v in r.items() if v is not None
                        or k in ("run_id", "kind", "ok")} for r in out_rows]
    if whole is not None:
        full = whole[0]
        if full is not None and full.get("kind") == "profile" and isinstance(full.get("profile"), dict):
            from .profile_read_ops import as_kept
            full = as_kept(cfg, full)
        out["run"] = full
        if whole[1]:
            out["bench"] = whole[1]
        if whole[0] is not None and run_id.startswith("rn_") and run_pages.is_store(cfg.data_dir):
            # the Overview's buffer table for a reload, stored beside the row (run/records.py)
            from .run.records import stored_table
            table = stored_table(cfg, run_id)
            if table:
                out["table"] = table
    if fwhy:
        notes["failed_runs_unreadable"] = fwhy
    if notes:
        out["notes"] = notes
    out["elapsed_ms"] = _ms(t0)
    return 200, out
