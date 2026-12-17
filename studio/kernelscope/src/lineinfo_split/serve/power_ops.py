"""``power_get``: a timed run's interval table or raw power series, from the run's own payloads
(items/run_payloads.py). It never calls KernelBox: a
series KernelScope has not copied yet, or whose copy failed, is answered with where it stands and
the boundary that holds it (serve/power_store.py copies it in the background)."""
from __future__ import annotations

import glob
import os
from typing import Optional, Tuple

from . import power_store
from .validate import _OpConfig, _sanitize_name, refuse

POWER_GET_KEYS = frozenset({"run_id", "name", "side", "round", "part", "columns", "rows"})
PARTS = ("intervals", "series")
SIDES = ("original", "patched", "a", "b")
# a Compare times 4 rounds and bench_pair up to pair_ops.ROUNDS_MAX (16), and each round's
# handle must read back (tests/test_power_store.py pins the two together)
ROUNDS = range(0, 16)


def _bad(why: str, **extra) -> Tuple[int, dict]:
    return refuse(400, "request", "bad_request", why, **extra)


def _locate(cfg: _OpConfig, run_id: str, name: Optional[str], kind: str
            ) -> Tuple[Optional[str], Optional[str]]:
    """``(the payload file of run_id, the artifact it is under)`` in the workdir, under
    ``name`` when given; ``(None, None)`` when none is there."""
    base = os.path.realpath(cfg.workdir)
    sub = glob.escape(_sanitize_name(name)) if name is not None else "*"
    pattern = os.path.join(glob.escape(cfg.workdir), sub, "runs",
                           run_id + power_store._SUFFIX[kind])
    for p in sorted(glob.glob(pattern)):
        real = os.path.realpath(p)
        if os.path.islink(p) or os.path.commonpath((base, real)) != base:
            continue
        return p, os.path.basename(os.path.dirname(os.path.dirname(p)))
    return None, None


def _payload(cfg, run_id, name, kind) -> Tuple[Optional[dict], Optional[str]]:
    """The run's payload document and the artifact it is under: its payload item once the run is
    stored, else the scratch file a run not stored yet left in the workdir."""
    from lineinfo_split.items import run_payloads
    item = run_payloads.newest(cfg.data_dir, run_id, kind)
    if item is not None and (name is None or item.get("kernel") == _sanitize_name(name)):
        doc = power_store.read_payload(run_payloads.file_path(cfg.data_dir, item))
        if doc is not None:
            return doc, item.get("kernel")
    path, art = _locate(cfg, run_id, name, kind)
    return (power_store.read_payload(path) if path else None), art


def _range(v, what: str, n: int):
    if v is None:
        return 0, n, None
    if not (isinstance(v, list) and len(v) == 2
            and all(isinstance(x, int) and not isinstance(x, bool) for x in v)
            and 0 <= v[0] <= v[1]):
        return None, None, f"'{what}' must be [first, end): two integers, 0 <= first <= end"
    return v[0], min(v[1], n), None


def _op_power_get(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """A stored timed run's phased interval table (part "intervals", the wire table: columns, column_meta, rows) or raw power series (part "series"), by run_id, and for a Compare or a pair by side and round."""
    from .validate import unknown_keys
    bad = unknown_keys(body, POWER_GET_KEYS, "power_get")
    if bad is not None:
        return bad
    rid = body.get("run_id")
    if not isinstance(rid, str) or not power_store._RUN_ID_RE.match(rid):
        return _bad("'run_id' must be a run id (rn_ and 24 hex digits), as a timed run's "
                    "power_get handle names it")
    name = body.get("name")
    if name is not None and (not isinstance(name, str) or not name):
        return _bad("'name' must be the artifact the run belongs to, or absent")
    part = body.get("part", "intervals")
    if part not in PARTS:
        return _bad(f"'part' must be one of {list(PARTS)}")
    side = body.get("side")
    if side is not None and side not in SIDES:
        return _bad(f"'side' must be one of {list(SIDES)} (a Compare's or a pair's), or absent "
                    "for a single run or a ktime base")
    rnd = body.get("round", 0)
    if isinstance(rnd, bool) or not isinstance(rnd, int) or rnd not in ROUNDS:
        return _bad(f"'round' must be an integer from {ROUNDS.start} to {ROUNDS.stop - 1}")
    kind = power_store.KIND_PHASED if part == "intervals" else power_store.KIND_RAW
    doc, art = _payload(cfg, rid, name, kind)
    if doc is not None and name is not None and doc.get("name") not in (None, "", name):
        return refuse(404, "request", "not_found",
                      f"run {rid!r} belongs to {doc.get('name')!r}, not {name!r}")
    head = {"ok": True, "stage": "done", "run_id": rid, "name": art or name, "part": part,
            **({"side": side} if side else {}), "round": rnd}
    if doc is not None and doc.get("withheld"):
        return refuse(409, "request", "power_withheld",
                      f"run {rid!r}'s times were withheld, and its interval table and series "
                      f"go with them: {doc['withheld']}", run_id=rid)
    key = side or power_store.SINGLE
    entry = ((doc or {}).get("entries") or {}).get(key, {}).get(str(rnd)) if doc else None
    if part == "series":
        # a series has no table to page, so a key it cannot honour is refused,
        # never dropped
        extra = sorted(k for k in ("columns", "rows") if k in body)
        if extra:
            return _bad(f"{extra} page the interval table (part \"intervals\"); a raw series "
                        "comes back whole")
        return _series(cfg, rid, head, doc, entry, key)
    if entry is None:
        why = (f"run {rid!r} kept no interval table" + (f" for side {side!r}" if side else "")
               + f" in round {rnd}" if doc is not None else
               f"no interval table is stored for run {rid!r}: an unphased run, a run with "
               "no run id (a pending apply), or one retention has removed")
        return refuse(404, "request", "not_found", why,
                      hint="a phased run's reply names it: its benchmark.phased.power_get")
    block = entry.get("block") or {}
    iv = block.get("intervals") or {}
    cols, rows = list(iv.get("columns") or []), list(iv.get("rows") or [])
    want = body.get("columns")
    if want is not None:
        if not (isinstance(want, list) and all(isinstance(c, str) for c in want)):
            return _bad("'columns' must be a list of the table's column names")
        missing = [c for c in want if c not in cols]
        if missing:
            return _bad(f"no column(s) {missing}; the table has {cols}")
    a, b, why = _range(body.get("rows"), "rows", len(rows))
    if why:
        return _bad(why)
    picked = cols if want is None else [c for c in cols if c in want]
    at = [cols.index(c) for c in picked]
    meta = iv.get("column_meta") or {}
    return 200, {**head, "schema": block.get("schema"), "settings": block.get("settings"),
                 "order": entry.get("order"), "rows_total": len(rows), "row_range": [a, b],
                 "columns": picked,
                 "column_meta": {c: m for c, m in meta.items() if c in picked},
                 "rows": [[r[i] for i in at] for r in rows[a:b]]}


def _series(cfg, rid: str, head: dict, doc, entry, key) -> Tuple[int, dict]:
    if entry is not None:
        body = entry.get("body") or {}
        return 200, {**head, "series": "copied" if (doc or {}).get("artifact") else "inline",
                     "kind": body.get("kind"), "body": body}
    led = power_store.run_series(cfg.data_dir, rid)
    # a given-up copy leaves its answer in the run's own payload, which outlives the ledger's
    # closed entry
    gave_up = power_store.failed_series(doc, key, head["round"])
    if gave_up is not None:
        led = {"state": "failed", "boundary": gave_up.get("boundary"), "why": gave_up.get("why")}
    if led is not None and led["state"] in ("pending", "failed"):
        return refuse(409, "request", f"power_series_{led['state']}",
                      (f"run {rid!r}'s raw series is still on KernelBox (boundary "
                       f"{led['boundary'] or '(the single one)'!r}): CUDA Explorer copies it in "
                       "the background" if led["state"] == "pending" else
                       f"run {rid!r}'s raw series could not be copied from KernelBox: "
                       f"{led.get('why') or 'the copy failed'}"),
                      run_id=rid, series=led["state"], boundary=led["boundary"],
                      handle={"op": "power_get", "run_id": rid, "series": led["state"],
                              "boundary": led["boundary"]})
    return refuse(404, "request", "not_found",
                  f"no raw power series is stored for run {rid!r}"
                  + (f" ({key} side)" if key != power_store.SINGLE else "")
                  + ": the run asked for none, its readings were unavailable, or retention "
                    "has removed it")
