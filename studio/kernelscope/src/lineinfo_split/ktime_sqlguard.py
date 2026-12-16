"""The read-only query guard of the ktime database (``ktime_db.py``).

Agent SQL runs in a child process started from this file alone (``python -I -S``, stdlib only),
so any statement can be stopped. The child sets hard limits on itself (address space, CPU, file
size; temp tables in memory), opens the database read-only and refuses it unless its
``sqlite_master`` is exactly the builder's (so no crafted view or trigger runs), sets SQLite's
limits and an authorizer allowing SELECT, READ, FUNCTION and RECURSIVE only, and runs the one
statement under a progress handler with ``median()`` / ``pctl()`` / ``us()`` defined, writing
the capped answer as JSON. The parent kills it at the time limit plus ``GRACE_S`` (one long VM
step is stopped too). No ``lineinfo_split`` import: the child starts in ~50 ms.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import sqlite3
import sys
import time
import urllib.parse
from array import array

#: bounds: SQL text and made strings, result columns and LIKE/GLOB patterns, TSV cells and bytes,
#: values median()/pctl() hold, VM steps between clock looks, the child's address space and the
#: wall seconds past the time limit before the parent kills it
SQL_MAX_CHARS = 20_000
VALUE_MAX_BYTES = 1 << 18
COLUMNS_MAX = 64
LIKE_PATTERN_MAX = 200
CELL_MAX = 200
TEXT_MAX_BYTES = 200_000
AGG_MAX_VALUES = 5_000_000
PROGRESS_STEPS = 1000
MEM_MAX_BYTES = 1536 << 20
GRACE_S = 3.0

__all__ = ["SQL_MAX_CHARS", "VALUE_MAX_BYTES", "COLUMNS_MAX", "LIKE_PATTERN_MAX", "CELL_MAX",
           "TEXT_MAX_BYTES", "AGG_MAX_VALUES", "MEM_MAX_BYTES", "GRACE_S", "open_ro",
           "add_functions", "deadline", "run_query", "serve", "cell"]


class _Stop(Exception):
    """A Python aggregate stopped the query (time, values budget or bad argument: ``Guard.why``)."""


class Guard:
    """One connection's bounds while a statement runs: the deadline and the values held."""

    def __init__(self):
        self.deadline = math.inf
        self.values = 0
        self.why = None

    def tick(self) -> int:
        if time.monotonic() > self.deadline:
            self.why = self.why or "time"
            return 1
        return 0

    def hold(self, n: int) -> None:
        self.values += n
        if self.values > AGG_MAX_VALUES:
            self.why = self.why or "values"
            raise _Stop()
        if not self.values & 0xFFF and self.tick():
            raise _Stop()


class Con(sqlite3.Connection):
    """A connection that carries its guard."""
    guard: Guard


@contextlib.contextmanager
def deadline(con, seconds: float):
    """Run statements on ``con`` under a time limit."""
    g = getattr(con, "guard", None)
    if g is None:
        g = con.guard = Guard()
    g.deadline, g.values, g.why = time.monotonic() + seconds, 0, None
    con.set_progress_handler(g.tick, PROGRESS_STEPS)
    try:
        yield g
    finally:
        con.set_progress_handler(None, 0)
        g.deadline = math.inf


def _aggregates(g: Guard):
    """``median(x)`` and ``pctl(x, q)``; ints and reals kept apart so no integer is rounded,
    text and blobs skipped."""

    class _Vals:
        def __init__(self):
            self.i = array("q")
            self.f = array("d")

        def _add(self, x):
            if x is None or isinstance(x, (str, bytes)):
                return
            g.hold(1)
            (self.i if isinstance(x, int) else self.f).append(x)

        def _sorted(self):
            if g.tick():
                raise _Stop()
            n = len(self.i) + len(self.f)
            g.values -= n
            v = sorted(list(self.i) + list(self.f)) if self.f else sorted(self.i)
            self.i, self.f = array("q"), array("d")
            return v

    def _num(x):
        return int(x) if isinstance(x, float) and x.is_integer() and abs(x) < 2 ** 53 else x

    class Median(_Vals):
        def step(self, x):
            self._add(x)

        def finalize(self):
            v = self._sorted()
            if not v:
                return None
            h = len(v) >> 1
            if len(v) % 2:
                return _num(v[h])
            a, b = v[h - 1], v[h]
            if isinstance(a, int) and isinstance(b, int) and not (a + b) % 2:
                return (a + b) // 2          # exact, however large
            return _num((a + b) / 2)

    class Pctl(_Vals):
        """``pctl(x, q)``: nearest rank as ``ktime/report.py _stats``: element floor(n * q / 100)."""

        def __init__(self):
            super().__init__()
            self.q = None

        def step(self, x, q):
            if self.q is None:
                if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0 <= q <= 100:
                    g.why = g.why or "q"
                    raise _Stop()
                self.q = q
            self._add(x)

        def finalize(self):
            v = self._sorted()
            if not v:
                return None
            return _num(v[min(len(v) - 1, int(len(v) * self.q // 100))])

    return Median, Pctl


#: authorizer actions allowed (read, select, function, recursive CTE); everything else is denied
_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
            getattr(sqlite3, "SQLITE_RECURSIVE", 33)}
_DENIED_FUNCTIONS = frozenset({"load_extension", "fts3_tokenizer", "readfile", "writefile",
                               "edit", "sqlite_dbpage", "zipfile", "sqlar_compress",
                               "sqlar_uncompress", "shell_add_schema", "shell_module_schema",
                               "shell_putsnl", "shell_escape_crnl", "shell_idquote",
                               "sha3_query", "eval"})


def _authorizer(action, arg1, arg2, _db, _trigger):
    if action not in _ALLOWED:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and str(arg2 or "").lower() in _DENIED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def open_ro(path: str, expected, names, schema: str) -> Con:
    """``path`` read-only with SQLite's limits, refused (ValueError) unless every
    ``sqlite_master`` SQL is in ``expected`` and all ``names`` exist."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no ktime database at {path}")
    con = sqlite3.connect(f"file:{urllib.parse.quote(os.path.abspath(path))}?mode=ro",
                          uri=True, check_same_thread=False, factory=Con)
    try:
        con.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
        con.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, SQL_MAX_CHARS)
        con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, VALUE_MAX_BYTES)
        con.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, COLUMNS_MAX)
        con.setlimit(sqlite3.SQLITE_LIMIT_LIKE_PATTERN_LENGTH, LIKE_PATTERN_MAX)
        con.execute("PRAGMA query_only = ON")
        # sorts and temp b-trees in memory, under the address-space limit, never on disk
        con.execute("PRAGMA temp_store = MEMORY")
        want = set(expected)
        with deadline(con, 2.0):
            rows = con.execute("SELECT type, name, sql FROM sqlite_master").fetchall()
        for typ, name, sql in rows:
            if sql is None:
                ok = typ == "index" and str(name).startswith("sqlite_autoindex_")
            else:
                ok = typ in ("table", "view") and sql in want
            if not ok:
                raise ValueError(f"{path} is not a {schema} database of this version (its "
                                 f"schema holds {typ} {name!r}): rebuild it with ktime-db")
        have = {name for _t, name, _s in rows}
        missing = [n for n in names if n not in have]
        if missing:
            raise ValueError(f"{path} is not a {schema} database of this version (no "
                             f"{missing[0]}): rebuild it with ktime-db")
    except BaseException:
        con.close()
        raise
    return con


def add_functions(con: Con, ghz=None) -> None:
    """``median`` / ``pctl`` / ``us``, then the authorizer (their own statements run before it)."""
    if ghz is None:
        with deadline(con, 2.0):
            row = con.execute("SELECT value FROM meta WHERE key = 'clock_ghz'").fetchone()
        ghz = row[0] if row else None
    g = ghz if isinstance(ghz, (int, float)) and not isinstance(ghz, bool) and ghz > 0 else None
    if not hasattr(con, "guard"):
        con.guard = Guard()
    median_cls, pctl_cls = _aggregates(con.guard)
    con.create_aggregate("median", 1, median_cls)
    con.create_aggregate("pctl", 2, pctl_cls)
    con.create_function("us", 1, lambda x: None if x is None or g is None
                        or isinstance(x, (str, bytes)) else round(x / g / 1000.0, 3),
                        deterministic=True)
    con.set_authorizer(_authorizer)


def cell(v) -> str:
    """One TSV cell: NULL empty, reals to 3 decimals, blobs x'hex', text escaped and cut."""
    if v is None:
        return ""
    if isinstance(v, float):
        if v.is_integer() and abs(v) < 1e15:
            return str(int(v))
        return f"{v:.3f}".rstrip("0").rstrip(".")
    if isinstance(v, bytes):
        return "x'" + v[:32].hex() + ("..." if len(v) > 32 else "") + "'"
    s = str(v)
    if len(s) > CELL_MAX:
        s = s[:CELL_MAX - 1] + "~"
    return s.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n").replace("\r", "\\r")


def _clip(v):
    if isinstance(v, str) and len(v) > CELL_MAX:
        return v[:CELL_MAX]
    if isinstance(v, bytes):
        return cell(v)
    return v


def _sql_error(e: Exception) -> str:
    msg = str(e)
    if "not authorized" in msg or "prohibited" in msg or "authorization denied" in msg \
            or "readonly" in msg or "read-only" in msg:
        return ("refused: this database is read-only for queries: SELECT (and WITH) over "
                "its tables and views only; no writes, ATTACH, PRAGMA or DDL. .schema lists "
                "the tables")
    if "one statement at a time" in msg:
        return "one statement per query (no ';' between two)"
    if "too many columns" in msg:
        return f"{msg}: at most {COLUMNS_MAX} result columns"
    if "LIKE or GLOB pattern too complex" in msg:
        return f"{msg}: a LIKE or GLOB pattern is at most {LIKE_PATTERN_MAX} characters"
    if "out of memory" in msg:
        return (f"the query needs more than {MEM_MAX_BYTES >> 20} MB: narrow it (a WHERE on "
                "point, warp or sm)")
    return msg


def _limit_error(g: Guard, timeout_s: float) -> str:
    if g.why == "q":
        return "pctl(x, q): q must be a number 0..100"
    if g.why == "values":
        return (f"median() / pctl() hold at most {AGG_MAX_VALUES} values at once in one "
                "query: narrow it (a WHERE on point, warp or sm)")
    return (f"the query ran past its time limit ({timeout_s:g} s): narrow it (a WHERE on "
            "point, warp or sm; a LIMIT)")


def run_query(con: Con, sql: str, limit: int, timeout_s: float) -> dict:
    """One statement -> ``{columns, rows, shown, more, more_exact, capped, ms}`` within ``limit``
    rows and TEXT_MAX_BYTES, counting further rows within the time limit. ValueError when refused,
    failed, or bounded before the first row."""
    t0 = time.monotonic()
    rows = []
    more = 0
    exact = True
    columns = []
    with deadline(con, timeout_s) as g:
        try:
            cur = con.execute(sql)
            columns = [d[0] for d in cur.description or ()]
            if not columns:
                raise ValueError("the statement returned no columns: give a SELECT")
            size = len("\t".join(cell(c) for c in columns).encode()) + 1
            full = False
            for row in cur:
                if len(rows) < limit and not full:
                    row = [_clip(v) for v in row]
                    n = sum(len(cell(v).encode()) + 1 for v in row)
                    if size + n <= TEXT_MAX_BYTES:
                        size += n
                        rows.append(row)
                        continue
                    full = True
                more += 1
        except (sqlite3.OperationalError, sqlite3.DatabaseError) as e:
            if g.why == "time" and (rows or more):
                exact = False
            elif g.why:
                raise ValueError(_limit_error(g, timeout_s)) from None
            else:
                raise ValueError(_sql_error(e)) from None
        except (sqlite3.Warning, sqlite3.ProgrammingError, MemoryError) as e:
            raise ValueError(_sql_error(e) if not isinstance(e, MemoryError)
                             else _sql_error(Exception("out of memory"))) from None
    return {"columns": columns, "rows": rows, "shown": len(rows), "more": more,
            "more_exact": exact, "capped": len(rows) < limit and more > 0 and full,
            "ms": int((time.monotonic() - t0) * 1000)}


def serve(req: dict) -> dict:
    """``{path, sql, limit, timeout_s, expected, names, schema}`` -> ``{ok: true, ...}`` or
    ``{ok: false, error}``: the child's whole job (tests call it in-process)."""
    try:
        con = open_ro(req["path"], req["expected"], req["names"], req["schema"])
    except (OSError, ValueError, sqlite3.Error) as e:
        return {"ok": False, "error": str(e)}
    try:
        add_functions(con)
        return {"ok": True, **run_query(con, req["sql"], req["limit"], req["timeout_s"])}
    except (ValueError, sqlite3.Error) as e:
        return {"ok": False, "error": str(e)}
    finally:
        con.close()


def _limit_self(timeout_s: float) -> None:
    """The child's hard limits; OSError / ValueError when one cannot be set (then refused)."""
    import resource
    cpu = int(math.ceil(timeout_s)) + 2
    for what, soft, hard in ((resource.RLIMIT_AS, MEM_MAX_BYTES, MEM_MAX_BYTES),
                             (resource.RLIMIT_CPU, cpu, cpu + 1),
                             (resource.RLIMIT_FSIZE, 0, 0),
                             (resource.RLIMIT_CORE, 0, 0)):
        old_soft, old_hard = resource.getrlimit(what)
        if old_hard != resource.RLIM_INFINITY and old_hard < hard:
            hard = old_hard
            soft = min(soft, hard)
        resource.setrlimit(what, (soft, hard))


def _main() -> int:
    req = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    try:
        _limit_self(float(req["timeout_s"]))
    except (OSError, ValueError) as e:
        out = {"ok": False, "error": f"the query process could not set its limits ({e}): "
                                     "refused rather than run unbounded"}
    else:
        out = serve(req)
    sys.stdout.buffer.write(json.dumps(out, ensure_ascii=True).encode())
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(_main())
