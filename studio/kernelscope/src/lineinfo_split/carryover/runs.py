"""Runs and captures of an old store, as the item store holds them.

- A ``rindex.json`` row becomes a ``run`` item whose ``meta`` is the row, with the paths it names
  rewritten to the items that now hold those files. Its .h5 files and power series
  (``W/<name>/runs/``, or the store blob when the file is gone) become ``payload`` items the run
  owns, its ktime and SASS trace documents (``D/ktime/``, ``D/sasstrace/``) and its NCU report and
  page (``D/ncu_reports/``) captures it owns. A saved .h5 copy (``D/h5/``) is a payload of its run.
- The failed-run journal (``W/failed_runs.json`` and ``W/failed_runs.d/``) becomes ``failed`` items.
- The rows of ``tindex.json``, ``sindex.json`` and ``mindex.json`` become ``capture`` and
  ``compare`` items holding the files they name, with the row in ``meta`` (captures.py).
"""
from __future__ import annotations

import copy
import os
import re
from typing import Dict, Iterable, Optional, Tuple

from .. import captures, items
from ..names import _sanitize_name
from lineinfo_split.items.run_items import FAILED_FULL_FILE, kernel_of
from lineinfo_split.items.run_payloads import H5, H5_EXPORT, PHASED, POWER_RAW, item_role, payload_id
from .plan import Plan, stamp_ns
from .source import OldPair, data_file, is_plain_file, read_json

_RID = re.compile(r"rn_[0-9a-f]{24}")
_H5_COPY = re.compile(r"(.+)__(rn_[0-9a-f]{24})\.h5")
_POWER = {PHASED: ".phased.json.gz", POWER_RAW: ".power_raw.json.gz"}
# The old journal's directory is part of the source format, independent of the new reader.
_OLD_FAILED_DIR = "failed_runs.d"
# the files a run's row names inside D, by row key, and the capture that holds them now
_SASSTRACE = {"sasstrace_file": captures.SASSTRACE_DOC, "records_file": captures.SASSTRACE_RECORDS}


def _mtime_ns(path: str) -> Optional[int]:
    try:
        return os.lstat(path).st_mtime_ns
    except FileNotFoundError:
        return None


class _Runs:
    def __init__(self, old: OldPair, plan: Plan):
        self.old, self.plan, self.report = old, plan, plan.report
        self.blobs = old.run_blobs()
        self.rows: Dict[str, dict] = {}         # carried run id -> its row
        self.kernels: Dict[str, str] = {}       # carried run id -> its kernel
        self.side_files: Dict[str, str] = {}    # a pair side's .h5 file id -> the pair's run id

    def collect(self) -> None:
        stamps = {r["id"]: r["t_ns"] for r in self.old.rows("runs", "id, t_ns")}
        rows = self.old.catalog("rindex.json", "runs")
        for row in rows:
            self.report.saw("run")
            rid = row.get("id") if isinstance(row, dict) else None
            where = f"data/rindex.json run {rid}"
            if not isinstance(rid, str) or not _RID.fullmatch(rid):
                self.report.skip(where, "a run row without an rn_<24 hex> id")
                continue
            kernel = kernel_of(row)
            created = stamp_ns(row.get("created_at")) or stamps.get(rid)
            meta = copy.deepcopy(row)
            if not self.plan.item("run", rid, meta, kernel=kernel, where=where, created_ns=created):
                continue
            # Only accepted runs may claim source paths. The inventory reports every other file.
            payloads = self._payloads(rid, kernel, meta)
            capture_items = self._run_captures(rid, kernel, meta, created)
            self.rows[rid], self.kernels[rid] = meta, kernel
            for spec in payloads:
                self.report.saw("payload")
                self.plan.item("payload", spec["id"], spec["meta"], kernel=kernel, owner=("run", rid),
                               where=spec["where"], created_ns=spec["created_ns"],
                               role=item_role(spec["meta"]["role"]), files=spec["files"])
            for spec in capture_items:
                self.report.saw("capture")
                self.plan.item("capture", spec["id"], spec["meta"], kernel=kernel,
                               owner=("run", rid), where=where, created_ns=created,
                               role=spec.get("role", "record"), files=spec["files"])

    # ---- a run's payloads ---------------------------------------------------------------------

    def _payload_file(self, rid: str, kernel, fname: str, blob_key: Optional[str]):
        """The old file of one of run ``rid``'s payloads (the store's blob when the work file is
        gone), as an item file, or None."""
        path = os.path.join(self.old.work, kernel, "runs", fname) if kernel else None
        if path is not None and is_plain_file(path):
            return self.plan.file(path), path
        blob = self.old.blob_path((self.blobs.get(rid) or {}).get(blob_key)) if blob_key else None
        if blob is not None:
            return self.plan.file(blob), blob
        return None, None

    def _payloads(self, rid: str, kernel, meta: dict) -> list:
        out = []

        def add(role: str, fname: str, blob_key: Optional[str], **extra):
            data, path = self._payload_file(rid, kernel, fname, blob_key)
            where = f"work/{kernel}/runs/{fname}"
            if data is None:
                return None
            iid = payload_id(rid, role, fname)
            out.append({"id": iid, "meta": {"run_id": rid, "role": role, **extra, "file": fname},
                        "files": {fname: data}, "where": where, "created_ns": _mtime_ns(path)})
            return items.ref("payload", iid, fname)

        sides = meta.get("sides") if isinstance(meta.get("sides"), dict) else None
        if sides:
            for s in sorted(sides):
                side = sides[s] if isinstance(sides[s], dict) else {}
                rel = side.get("h5_path")
                if not isinstance(rel, str) or not rel:
                    continue
                fname = os.path.basename(rel)
                ref = add(H5, fname, "h5" if fname == rid + ".h5" else None, side=s)
                if ref is None:
                    self.report.skip(f"work/{rel}", f"pair run {rid}'s side {s} .h5 is missing; "
                                     "the run is carried without it")
                    continue
                side["h5_path"] = ref
                self.side_files[fname[:-len(".h5")]] = rid
        else:
            add(H5, rid + ".h5", "h5")
        for role, suffix in _POWER.items():
            add(role, rid + suffix, role)
        return out

    def _run_captures(self, rid: str, kernel, meta: dict, created) -> list:
        """The captures run ``rid`` owns (ktime, SASS trace, NCU report and page), with the row's
        paths rewritten to them."""
        out = []
        files = {}
        rel = meta.get("ktime_file")
        if isinstance(rel, str):
            path = data_file(self.old, rel)
            if path is None:
                self.report.skip(f"data/{rel}", f"run {rid}'s ktime document is missing; the run "
                                 "is carried without it")
            else:
                files[captures.KTIME_DOC] = self.plan.file(path)
                meta["ktime_file"] = items.ref("capture", rid, captures.KTIME_DOC)
        if files:
            out.append({"id": rid, "meta": {"type": captures.KTIME}, "files": files})
        files = {}
        for key, name in _SASSTRACE.items():
            rel = meta.get(key)
            if not isinstance(rel, str):
                continue
            path = data_file(self.old, rel)
            if path is None:
                self.report.skip(f"data/{rel}", f"run {rid}'s SASS trace file is missing; the "
                                 "run is carried without it")
                continue
            files[name] = self.plan.file(path)
            meta[key] = items.ref("capture", rid, name)
        if files:
            if out:
                self.report.skip(f"data/rindex.json run {rid}", "a run with both a ktime and a "
                                 "SASS trace capture; only the ktime one is carried")
            else:
                out.append({"id": rid, "meta": {"type": captures.SASSTRACE}, "files": files})
        out.extend(self._ncu(rid, meta))
        out.extend(self._numscope(rid, meta))
        return out

    def _numscope(self, rid: str, meta: dict) -> list:
        """Keep accuracy-report links embedded in a run's verdict, each owned by that run."""
        out, seen = [], {}
        pending = [meta]
        while pending:
            block = pending.pop()
            if isinstance(block, list):
                pending.extend(block)
                continue
            if not isinstance(block, dict):
                continue
            pending.extend(block.values())
            rel = block.get("html_file")
            if not (isinstance(rel, str) and rel.startswith("reports/")
                    and rel.endswith(".numscope.html")):
                continue
            path = data_file(self.old, rel)
            if path is None:
                self.report.skip(f"data/{rel}", f"run {rid}'s accuracy report is missing")
                continue
            if rel not in seen:
                fname = os.path.basename(rel)
                stem = fname[:-len(".numscope.html")]
                iid = "ns_" + stem + "." + rid
                seen[rel] = items.ref("capture", iid, fname)
                out.append({"id": iid, "meta": {"type": captures.NUMSCOPE},
                            "files": {fname: self.plan.file(path)}})
            block["html_file"] = seen[rel]
        return out

    def _ncu(self, rid: str, meta: dict) -> list:
        out = []
        prof = meta.get("profile") if isinstance(meta.get("profile"), dict) else {}
        rep = prof.get("report") if isinstance(prof.get("report"), dict) else meta.get("report")
        for block, iid, role, extra in (
                (rep, captures.report_capture_id(rid), "payload", {"role": "report"}),
                (meta.get("source"), captures.page_capture_id(rid), "record", {"role": "source"})):
            if not (isinstance(block, dict) and block.get("stored")):
                continue
            fname = os.path.basename(str(block.get("filename") or ""))
            path = data_file(self.old, f"ncu_reports/{fname}") if fname else None
            if path is None:
                self.report.skip(f"data/ncu_reports/{fname}", f"profile run {rid}'s stored "
                                 f"{extra['role']} file is missing; the run is carried without it")
                continue
            m = {"type": captures.NCU, **extra, "run_id": rid}
            if extra["role"] == "report":
                m["bytes"] = os.lstat(path).st_size
            out.append({"id": iid, "meta": m, "files": {fname: self.plan.file(path)},
                        "role": role})
        return out

    # ---- saved .h5 copies -------------------------------------------------------------------

    def h5_copies(self) -> None:
        top = os.path.join(self.old.data, "h5")
        try:
            names = sorted(os.listdir(top))
        except FileNotFoundError:
            return
        for fname in names:
            path = os.path.join(top, fname)
            where = f"data/h5/{fname}"
            m = _H5_COPY.fullmatch(fname)
            if m is None or not is_plain_file(path):
                self.report.skip(where, "not a saved run .h5 (<name>__<run id>.h5)")
                continue
            self.report.saw("h5_export")
            name, rid = m.groups()
            rid = self.side_files.get(rid, rid)
            owner = ("run", rid) if rid in self.rows else None
            kernel = self.kernels.get(rid, name)
            self.plan.item("payload", payload_id(rid, H5_EXPORT, fname),
                           {"run_id": rid, "role": H5_EXPORT, "file": fname}, kernel=kernel,
                           owner=owner, where=where, created_ns=_mtime_ns(path),
                           files={fname: self.plan.file(path)})


def _failed(old: OldPair, plan: Plan) -> None:
    """The failed-run journal -> ``failed`` items (serve/failed_runs.py:record)."""
    doc = read_json(os.path.join(old.work, "failed_runs.json"))
    rows = doc.get("runs") if isinstance(doc, dict) else None
    for row in rows or []:
        plan.report.saw("failed")
        rid = row.get("id") if isinstance(row, dict) else None
        where = f"work/failed_runs.json {rid}"
        if not isinstance(rid, str):
            plan.report.skip(where, "a failed-run row without an id")
            continue
        files = {}
        full = os.path.join(old.work, _OLD_FAILED_DIR, rid + ".json")
        if is_plain_file(full):
            files[FAILED_FULL_FILE] = plan.file(full)
        elif row.get("full"):
            plan.report.skip(f"work/{_OLD_FAILED_DIR}/{rid}.json", "a failed run's whole "
                             "text is missing; its row is carried without it")
        art = row.get("artifact")
        plan.item("failed", rid, dict(row, full=True) if files else row,
                  kernel=_sanitize_name(art if isinstance(art, str) else ""), where=where,
                  created_ns=stamp_ns(row.get("created_at")), files=files)


# ---- the capture catalogs ---------------------------------------------------------------------

def _monotonic(rows: Iterable[Tuple[dict, Optional[int]]]):
    """Each row with a creation time that keeps the catalog's order (the views order captures by
    it): the row's own time, moved just past the one before when it would come earlier."""
    last = 0
    for row, ns in rows:
        ns = max(ns or 0, last + 1)
        last = ns
        yield row, ns


class _Catalogs:
    def __init__(self, old: OldPair, plan: Plan, descs: Dict[str, dict]):
        self.old, self.plan, self.report, self.descs = old, plan, plan.report, descs

    def _version_kernel(self, vid) -> Optional[str]:
        return captures.version_kernel(self.descs.get(vid)) if isinstance(vid, str) else None

    def _publish_row(self, kind: str, typ: str, iid, row: dict, kernel, created_ns, where,
                     file_keys=("file",), refs=()) -> None:
        self.report.saw(f"{kind}:{typ}")
        meta_row = copy.deepcopy(row)
        files = {}
        for key in file_keys:
            name = row.get(key)
            if not isinstance(name, str) or not name:
                continue
            path = data_file(self.old, name) if os.path.basename(name) == name else None
            if path is None:
                self.report.skip(f"data/{name}", f"{where} names this file, which is missing; "
                                 "the row is carried without it")
                continue
            files[name] = self.plan.file(path)
            meta_row[key] = items.ref(kind, iid, name)
        meta = {"type": typ, "row": meta_row}
        refs = [{"kind": k, "id": i} for k, i in refs if isinstance(i, str) and i]
        if refs:
            meta["refs"] = refs
        self.plan.item(kind, iid, meta, kernel=kernel, where=where, created_ns=created_ns,
                       files=files)

    def _objects(self, rows, kind: str, typ: str, where: str) -> list:
        return self.report.objects(rows or [], f"{kind}:{typ}", f"data/{where}")

    def collect(self) -> None:
        doc = self.old.catalog_doc("tindex.json")
        rows = self._objects(doc.get("kernels"), captures.CAPTURE, captures.TRACE,
                             "tindex.json kernels")
        for row, ns in _monotonic((r, stamp_ns(r.get("created_at"))) for r in rows):
            served = isinstance(row.get("id"), str) and row["id"].startswith("tr_")
            iid = row["id"] if served else captures.cli_id("ct_", str(row.get("file")))
            kernel = row.get("artifact") if served else row.get("kernel")
            self._publish_row(captures.CAPTURE, captures.TRACE, iid, row, kernel, ns,
                              f"data/tindex.json trace {iid}")
        rows = self._objects(doc.get("tdiffs"), captures.COMPARE, captures.TDIFF,
                             "tindex.json tdiffs")
        for row, ns in _monotonic((r, stamp_ns(r.get("created_at"))) for r in rows):
            iid = captures.cli_id("td_", str(row.get("file")))
            kernel = row.get("artifact") or row.get("a") or row.get("kernel")
            self._publish_row(captures.COMPARE, captures.TDIFF, iid, row, kernel, ns,
                              f"data/tindex.json tdiff {row.get('file')}",
                              file_keys=("file", "a_file", "b_file"),
                              refs=[(captures.CAPTURE, row.get("a_trace_id")),
                                    (captures.CAPTURE, row.get("b_trace_id"))])
        rows = self._objects(self.old.catalog_doc("sindex.json").get("traces"), captures.CAPTURE,
                             captures.SASS_TRACE, "sindex.json traces")
        for row, ns in _monotonic((r, stamp_ns(r.get("created_at"))) for r in rows):
            kernel = row.get("artifact") or self._version_kernel(row.get("version_id"))
            if isinstance(kernel, str) and kernel.endswith(".json"):
                kernel = kernel[:-len(".json")]
            self._publish_row(captures.CAPTURE, captures.SASS_TRACE, row.get("id"), row, kernel,
                              ns, f"data/sindex.json trace {row.get('id')}")
        rows = self._objects(self.old.catalog_doc("mindex.json").get("matches"), captures.COMPARE,
                             captures.MATCH, "mindex.json matches")
        for row, ns in _monotonic((r, stamp_ns(r.get("created_at"))) for r in rows):
            cid = row.get("comparison_id")
            if isinstance(cid, str) and cid.startswith("cmp_"):
                iid = cid
                kernel = (self._version_kernel(row.get("reference_id"))
                          or self._version_kernel(row.get("candidate_id")))
                refs = [("version", row.get("reference_id")), ("version", row.get("candidate_id"))]
            else:
                iid = captures.cli_id("mx_", str(row.get("file")))
                kernel, refs = str(row.get("a") or row.get("file")), []
            self._publish_row(captures.COMPARE, captures.MATCH, iid, row, kernel, ns,
                              f"data/mindex.json match {row.get('file')}", refs=refs)


def collect(old: OldPair, plan: Plan, descs: Dict[str, dict]) -> None:
    runs = _Runs(old, plan)
    runs.collect()
    runs.h5_copies()
    _failed(old, plan)
    _Catalogs(old, plan, descs).collect()
    # Old catalogs may retain useful comparison results after an input was removed.
    # Preserve their original IDs and bytes, but only materialized inputs are native
    # dependencies. Ordinary comparison publication keeps its strict input check.
    for record in plan.items[captures.COMPARE]:
        refs = record['meta'].get('refs', ())
        kept = []
        for ref in refs:
            if plan.has(ref['kind'], ref['id']):
                kept.append(ref)
            else:
                plan.report.notes.append(
                    f"Comparison {record['id']} keeps input {ref['kind']}/{ref['id']} "
                    "descriptively; no corresponding input item was planned.")
        if kept:
            record['meta']['refs'] = kept
        else:
            record['meta'].pop('refs', None)
