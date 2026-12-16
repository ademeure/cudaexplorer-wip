"""The run catalog (rindex.json) and the version a run or capture measured."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import stat
import time
from typing import Optional

from ... import stages
from ...stamps import utc_stamp
from ..validate import _OpConfig


def new_run_id() -> str:
    """A fresh event id (rn_ + 24 hex), not a content hash: identical launches are two runs."""
    return "rn_" + hashlib.sha256(
        f"{time.time_ns()}:{os.getpid()}:{os.urandom(8).hex()}".encode()
    ).hexdigest()[:24]


def persist_run_record(cfg: _OpConfig, entry: dict, run_id: Optional[str] = None,
                       keep=None, created_ns: Optional[int] = None) -> Optional[str]:
    """Store one run manifest as its ``run`` item (items/run_items.py) -> the run id; the rindex
    view re-renders with it. A re-persist of a stored id replaces that run, which moves its row to
    the end. ``keep``, a predicate over the row stored under the id now (None for none), is asked
    under the persist lock: True leaves that row and writes nothing (-> None). ``created_ns`` is
    the run's own time for a run stored by a later op (serve/phase_a_runs.py).

    An entry's ``table`` (:func:`table_of`) is stored beside the row, as the run's ``table``
    payload, so the run index rows never carry it."""
    from lineinfo_split import saved_endpoint
    from lineinfo_split.items import run_items
    # a KernelBox URL leaves as its endpoint's digest, in the record's words too: a run held from
    # before records kept digests (serve/phase_a_runs.py) still names its URL (saved_endpoint.py)
    entry = saved_endpoint.saved(entry)
    table = entry.pop("table", None)
    entry.setdefault("created_at", utc_stamp())
    # The cfg actor wins unconditionally, or a request body could claim another principal.
    entry["actor"] = getattr(cfg, "actor", None) or "unknown"
    rid = run_id or entry.get("id") or new_run_id()
    entry["id"] = rid
    with stages.span("persist:rindex"):
        if run_items.publish_run(cfg.data_dir, entry, keep=keep, created_ns=created_ns) is None:
            return None
    store_table(cfg, run_items.kernel_of(entry), rid, table)
    return rid


# ---- the buffer table a stored run keeps -------------------------------------------
# A reload draws a stored run's Overview table from the subset of its reply that the table reads
# (webui/outputpane_render.js singleRowsOf, compareRowsOf and bufTableHtml), in the reply's own
# shape, so the page renders it as it renders a live reply and never computes a compare itself.

# each output's fields the table reads; `values` is cut to the reply's head, and `full` (below) to
# the name of a head-only run's whole copy, which tells the page the .h5 can page in more
_OUTPUT_KEYS = ("param", "name", "role", "elem", "count", "read_back", "shape", "values",
                "full_truncated", "full_elements")
# a check's figures (an output's expected verdict, a compare row): the row's words and its detail
_CHECK_KEYS = ("pass", "ok", "allclose", "exact", "not_compared", "reason", "why", "atol", "rtol",
               "max_abs", "max_rel", "max_abs_diff", "max_rel_diff", "n_bad", "mismatches",
               "n_diff", "numel", "first_diff_index", "first_diffs", "worst", "zero_ref_diffs",
               # an expected judged row by row as sets (verdict._host_set_verdict)
               "compare", "set_row", "rows", "bad_rows", "n_bad_at_least")
_COMPARE_KEYS = ("param", "name", "role", "elem", "shape", "count", "read_back", "probe", "identical",
                 "within_tol", "not_judged", "compared", "whole_by", "judged_elements",
                 "unverified_beyond_window", "tail_unverified", "differs_beyond_window",
                 "whole_unavailable") + _CHECK_KEYS
_EVALUATED_KEYS = ("role", "skipped", "pass", "identical")
_SCALAR = (str, int, float, bool, type(None))
# the keys the page reads as lists, what each item is, and how many it keeps: the first
# differences (the page's FIRST_DIFFS) and the one largest difference
_LISTS = {"values": (_SCALAR, None), "shape": (int, None), "first_diffs": (dict, 3),
          "worst": (dict, 1)}
# How many of a compare's original values a stored table keeps where the reply carried them whole:
# the most an opened row shows (outputpane_render.js MORE_N), since the run's .h5 does not hold
# that side then (its ref_ holds the plan's expected values, or there is no file).
_MORE_N = 256


def _flat(d: dict) -> dict:
    return {k: v for k, v in d.items() if isinstance(k, str) and isinstance(v, _SCALAR)}


def _picked(d: dict, keys, values_n: int) -> dict:
    """``d``'s ``keys`` that it has with the type the page reads (a value, or a list of the kind
    _LISTS names), cut to what the table shows: ``values_n`` values, the first differences and
    the largest one."""
    out = {}
    for k in keys:
        if k not in d:
            continue
        v = d[k]
        if k == "worst" and isinstance(v, dict):        # a compare row's one largest difference
            out[k] = _flat(v)
        elif k in _LISTS and isinstance(v, list):
            item, n = _LISTS[k]
            v = v[:values_n if k == "values" else n]
            if all(isinstance(x, item) for x in v):
                out[k] = [_flat(x) for x in v] if item is dict else v
        elif v is None or (k not in _LISTS and isinstance(v, _SCALAR)):
            out[k] = v[:200] if isinstance(v, str) and k in ("reason", "why", "not_judged") else v
    return out


def _outputs(side, roles: dict, cap: int, values_n: int) -> list:
    out = []
    side = side if isinstance(side, dict) else {}
    for o in (side.get("outputs") if isinstance(side.get("outputs"), list) else [])[:cap]:
        if not isinstance(o, dict):
            continue
        row = _picked(o, _OUTPUT_KEYS, values_n)
        # the picked param, so a list or dict one from a damaged store is never a key
        if not row.get("role") and roles.get(row.get("param")):
            row["role"] = roles[row["param"]]
        if isinstance(o.get("full"), dict) and isinstance(o["full"].get("file"), str):
            row["full"] = {"file": o["full"]["file"]}
        if isinstance(o.get("expected_verdict"), dict):
            row["expected_verdict"] = _picked(o["expected_verdict"], _CHECK_KEYS, values_n)
        out.append(row)
    return out


def _dict(x) -> dict:
    return x if isinstance(x, dict) else {}


def table_of(payload: dict) -> Optional[dict]:
    """What a stored run keeps of its sassrun reply for the Overview's buffer table, in the reply's
    shape: a single run's ``outputs``, or a compare's ``original`` and ``patched`` outputs, its
    ``run.compare`` rows and ``verdict.evaluated``. Each buffer keeps its head values (at most
    abi.HEAD_ELEMS) and the figures its row shows, and a run keeps at most the buffers one launch
    carries (kerneltools.launch_limits.WORKER_MAX_BUFFERS), which is every row the table draws.
    A compare's original side keeps up to _MORE_N values: it is read from the reply after
    readback.trim_compare_values, which leaves that side whole only where the .h5 does not hold
    it, so the page reads the same datasets for it as for the live reply. None for a run that read
    no buffer back.

    It is also the one definition of a stored table: :func:`stored_table` answers only a table
    that this keeps whole."""
    from ...abi import HEAD_ELEMS
    from ...mcp_exec import worker_max_buffers
    from ...json_indent import json_sanitize
    cap = worker_max_buffers() or 16
    params = payload.get("params") if isinstance(payload.get("params"), list) else ()
    roles = {i: p.get("role") for i, p in enumerate(params)
             if isinstance(p, dict) and p.get("kind") == "buffer" and p.get("role")}
    if payload.get("mode") != "compare":
        outs = _outputs(payload, roles, cap, HEAD_ELEMS)
        if not outs:
            return None
        return json_sanitize({"outputs": outs, **({"input_set": payload["input_set"]}
                                                  if isinstance(payload.get("input_set"), dict)
                                                  else {})})
    original = _outputs(payload.get("original"), roles, cap, _MORE_N)
    patched = _outputs(payload.get("patched"), roles, cap, HEAD_ELEMS)
    if not (original and patched):
        return None
    names = {o.get("name") for o in patched}
    verdict = _dict(payload.get("verdict"))
    evaluated = {}
    for name, e in _dict(verdict.get("evaluated")).items():
        if name in names and isinstance(e, dict):
            evaluated[name] = _picked(e, _EVALUATED_KEYS, 0)
            if isinstance(e.get("checks"), list):
                evaluated[name]["checks"] = [
                    {**{k: c.get(k) if isinstance(c.get(k), _SCALAR) else None
                        for k in ("key", "threshold")},
                     **({"pass": c["pass"]} if isinstance(c.get("pass"), bool) else {})}
                    for c in e["checks"][:8] if isinstance(c, dict)]
    rows = _dict(payload.get("run")).get("compare")
    out = {"mode": "compare", "original": {"outputs": original}, "patched": {"outputs": patched},
           "run": {"compare": [_picked(c, _COMPARE_KEYS, 0)
                               for c in (rows if isinstance(rows, list) else [])[:cap]
                               if isinstance(c, dict)]},
           "verdict": {"evaluated": evaluated,
                       **({"predicate": True} if verdict.get("predicate") else {})}}
    if payload.get("reference"):
        out["reference"] = True            # the sides are ref and current (sideNames)
    if isinstance(payload.get("input_set"), dict):
        out["input_set"] = payload["input_set"]
    return json_sanitize(out)


def store_table(cfg: _OpConfig, name: Optional[str], rid: str, table: Optional[dict]) -> None:
    """Store ``table`` (:func:`table_of`) as stored run ``rid``'s ``table`` payload. Advisory: the
    run stands without it, and a reload shows the run with no table."""
    from ... import items
    from lineinfo_split.items import run_payloads
    if not table:
        return
    try:
        run_payloads.publish_bytes(cfg.data_dir, name, rid, run_payloads.TABLE, None, table=table)
    except (OSError, items.ItemError):
        pass


def stored_table(cfg: _OpConfig, run_id: str) -> Optional[dict]:
    """The buffer table stored with run ``run_id`` (:func:`table_of`), with ``h5_path`` while the
    run's .h5 is there (an opened row reads past the head from it), or None: a run stored before
    the reported case, one that read no buffer back, or a table that :func:`table_of` would not keep whole
    (an imported or damaged store), so the page never draws one this serve did not write."""
    from ... import items
    from lineinfo_split.items import run_payloads
    try:
        doc = run_payloads.newest(cfg.data_dir, run_id, run_payloads.TABLE)
        table = ((doc or {}).get("meta") or {}).get("table")
        if not isinstance(table, dict) or table_of(table) != table:
            return None
        h5 = run_payloads.newest(cfg.data_dir, run_id, run_payloads.H5, run_id + ".h5")
    except items.ItemError:
        return None
    return dict(table, h5_path=run_payloads.ref(h5)) if h5 is not None else table


def attach_run_payload(cfg: _OpConfig, run_id, name: str, role: str, rel: str,
                       **meta) -> Optional[str]:
    """Move the workdir-relative scratch file ``rel`` into stored run ``run_id``'s payload item
    (items/run_payloads.py) -> its reference (``items/payload/<id>/<file>``, data-dir relative),
    or None when the run is not stored (the file stays scratch) or ``rel`` is not a regular file
    under ``W/<name>/runs/``."""
    from ... import items
    from lineinfo_split.items import run_payloads
    from ..validate import _artifact_subdir
    d, err = _artifact_subdir(cfg.workdir, name, "runs")
    src = os.path.join(os.path.realpath(cfg.workdir), rel) if isinstance(rel, str) else None
    # only a file this run wrote in its kernel's runs directory, never a link planted there
    if err is not None or src is None or os.path.dirname(src) != os.path.realpath(d) \
            or os.path.islink(src):
        return None
    try:
        return run_payloads.attach(cfg.data_dir, name, run_id, role, src, **meta)
    except (OSError, items.ItemError):
        return None                     # advisory: the file stays scratch, under the run-file cap


def catalog_path(cfg: _OpConfig) -> str:
    """The rindex view, which every run's publish renders again."""
    return os.path.join(cfg.data_dir, "rindex.json")


def load_runs(cfg: _OpConfig, name: Optional[str] = None) -> list:
    """Canonical run rows, in publication order, queried by the selected kernel when named."""
    from lineinfo_split.items import run_items
    return run_items.kernel_rows(cfg.data_dir, name)


def run_row_persisted(cfg: _OpConfig, run_id: Optional[str]) -> bool:
    """Is ``run_id`` a stored run?"""
    from lineinfo_split.items import run_items
    return bool(run_id) and run_items.stored(cfg.data_dir, run_id)


def artifact_version_id(cfg: _OpConfig, name: str) -> Optional[str]:
    """The immutable version id aliased to `<name>.json`, or None."""
    try:
        from ...versions import alias_version_id
        return alias_version_id(cfg.data_dir, f"{name}.json")
    except Exception:
        return None


# the fields measured_build stamps; a stored-capture reply copies the ones its row has
MEASURED_KEYS = ("cubin_sha256", "measured_version_id", "dispatched_cubin_sha256",
                 # a saved state's measure-only run (serve/look_measure.py)
                 "measured_from")


def version_of_build(cfg: _OpConfig, name: str, pid, sha256) -> Optional[str]:
    """The saved version whose frozen cubin is ``sha256``: the one the alias of patch ``pid`` (the
    working build's for 0) names right now, when its cubin is exactly these bytes, else None,
    never a guess."""
    if isinstance(pid, bool) or not isinstance(pid, int) or not isinstance(sha256, str):
        return None
    try:
        from ...versions import alias_version_id, descriptor_of
        alias = f"patch:{name}:p{pid}" if pid else f"{name}.json"
        cand = alias_version_id(cfg.data_dir, alias)
        desc = descriptor_of(cfg.data_dir, cand, kernel=name) if cand else None
        if ((desc or {}).get("hashes") or {}).get("cubin_sha256") == sha256:
            return cand
    except Exception:
        return None
    return None


def measured_build(cfg: _OpConfig, name: str, pid: int, cubin: bytes,
                   dispatched: Optional[bytes] = None) -> dict:
    """Which build a capture measured: the gated bytes' sha256 and the version frozen with it.

    Only when the alias for this patch still names a matching version, else None,
    never a guess. `dispatched` (a cluster-injected copy) adds its own sha."""
    sha = hashlib.sha256(cubin).hexdigest()
    out = {"cubin_sha256": sha, "measured_version_id": version_of_build(cfg, name, pid, sha)}
    if dispatched is not None and dispatched != cubin:
        out["dispatched_cubin_sha256"] = hashlib.sha256(dispatched).hexdigest()
    return out
