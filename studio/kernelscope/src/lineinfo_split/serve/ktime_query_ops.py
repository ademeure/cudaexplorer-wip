"""POST /api/ktime_query: SQL over a stored ktime run, found as ``/api/ktime_get``
finds it. Its ``ktime_db@1`` database is a cache built on first use outside the item store,
keyed by the capture's publication (ktime_db.py:db_path_for), and queried read-only under the
``ktime-sql`` guard, row cap and time limit; the reply is compact TSV.
``sql: ".schema"`` describes every column.
"""
from __future__ import annotations

import sqlite3
import time
from typing import Tuple

from .. import ktime_db
from .. import stages
from .run import req400, load_runs
from .validate import _OpConfig, _ms, returns_refusals, unknown_keys
from .ktime_docs import _load_doc
from .ktime_get_ops import LIST_RUNS_HINT, resolve_run, run_filters

__all__ = ["_op_ktime_query", "KTIME_QUERY_KEYS", "TIMEOUT_MAX_S"]

KTIME_QUERY_KEYS = frozenset({"run_id", "name", "function", "patch_id", "sql", "limit",
                              "timeout_s"})
# the serve's query time limit, below the CLI's: a lane is shared
TIMEOUT_MAX_S = 30.0


@returns_refusals
def _op_ktime_query(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """SQL over a stored ktime run: every warp, point and kept firing as tables (kernelscope/ktime_db@1, built and cached with the run on first use), read-only, answered as compact TSV. Hermetic."""
    err = unknown_keys(body, KTIME_QUERY_KEYS, "ktime_query")
    if err is not None:
        return err
    t_op = time.monotonic()
    run = run_filters(body)
    sql = body.get("sql")
    if not isinstance(sql, str) or not sql.strip():
        return req400("'sql' must be one SELECT (or WITH) statement, or \".schema\" for the "
                       "tables and views")
    limit = body.get("limit", ktime_db.ROWS_DEFAULT)
    if isinstance(limit, bool) or not isinstance(limit, int) \
            or not 1 <= limit <= ktime_db.ROWS_MAX:
        return req400(f"'limit' (the row cap) must be an int 1..{ktime_db.ROWS_MAX}; page "
                       "with LIMIT/OFFSET in the SQL")
    timeout_s = body.get("timeout_s", ktime_db.TIMEOUT_DEFAULT_S)
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) \
            or not 0 < timeout_s <= TIMEOUT_MAX_S:
        return req400(f"'timeout_s' must be a number of seconds, 0 < t <= {TIMEOUT_MAX_S:g}")
    stages.progress("loading", "run catalog")
    with stages.span("run_catalog"):
        runs = load_runs(cfg, run.name)
    row, refusal = resolve_run(cfg, run, runs)
    if refusal is not None:
        stages.phase_end()
        return refusal
    from .. import captures
    try:
        path = captures.payload_path(cfg.data_dir, row["ktime_file"])
    except FileNotFoundError as e:
        stages.phase_end()
        return 404, {"ok": False, "stage": "ktime-query", "code": "ktime_gone",
                     "error": f"run {row.get('id')!r}'s ktime document is no longer kept ({e})",
                     "hint": LIST_RUNS_HINT}
    stages.progress("loading", "the run's database")
    try:
        with stages.span("ktime_db"):
            db, built = ktime_db.ensure(path, lambda: _load_doc(cfg, row), run_id=row.get("id"))
    except (OSError, ValueError, sqlite3.Error) as e:
        stages.phase_end()
        return 500, {"ok": False, "stage": "ktime-query", "code": "db_build",
                     "error": f"cannot build the run's database: {e}"}
    stages.progress("query", "")
    try:
        with stages.span("ktime_sql"):
            text, res = ktime_db.answer(db, sql, limit=limit, timeout_s=timeout_s)
    except ValueError as e:
        stages.phase_end()
        return req400(str(e), "bad_sql", hint="sql: \".schema\" lists the tables, views and "
                                                "columns")
    except (OSError, sqlite3.Error) as e:
        stages.phase_end()
        return 500, {"ok": False, "stage": "ktime-query", "code": "db_open",
                     "error": f"cannot read the run's database {db}: {e}"}
    stages.phase_end()
    # a run measured on a changed kernel or an unverified build leads with its label, from
    # its database or, for a database built before the label row, from its catalog row
    label = ktime_db.schedule_label_of(db) or row.get("schedule_label")
    out = {**({"schedule_label": label} if label else {}),
           "ok": True, "stage": "ktime-query", "run_id": row.get("id"),
           "name": row.get("artifact"), "function": row.get("function"), "text": text}
    if res is not None:
        out.update(rows=res["shown"], more=res["more"])
    if built is not None:
        out["built"] = {"bytes": built["bytes"], "ms": built["ms"]}
    out["elapsed_ms"] = _ms(t_op)
    return 200, out
