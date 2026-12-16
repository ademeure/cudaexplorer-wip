"""Stage ledger: the durable history of where each op's wall clock went, at
``<workdir>/.stages/`` (the live op log dies at restart).

:func:`_record_op_stages` (advisory) appends at most one row per op from the
dispatch tail; :func:`_op_stage_ledger` and the CLI ``stage-ledger`` verb read it::

    {"t": epoch_int, "op": "recompile", "name": "gemm", "ok": true,
     "stage": "done", "total_ms": 4210, "elapsed_ms": 4260,
     "ms": {"parse": 30, "split": 12, "nvcc": 3900, "disasm": 210},
     "pkg": "1.2.3", "arch": "sm_120", "version_id": "...",
     "cubin_sha256": "...", "function": "kern", "gpu_type": "L4"}

``ms`` is ``stages.compact()`` measured in the worker; ``handler_ms`` is the HTTP
handler's wall to this row; ``host`` its blocks. Every row carries what it built,
where and with which code, and the read reports the distinct groups, so nobody
reads a median across two kernels as a trend. Nothing here is content-hashed:
wall clock in an artifact id would destroy dedup.

On disk: ``stage_ledger.json`` (the base, rewritten only by a fold) and
``stage_ledger.jsonl`` (the tail, one locked ``os.write`` per row). Past
``_TAIL_FOLD_BYTES`` the tail is renamed to a fold file, merged into the base
with its token under ``folded``, then unlinked; readers merge base + unlisted
fold files + tail, so a crash loses or doubles nothing. Readers lock shared and
skip a torn last line. Every file is opened ``O_NOFOLLOW``, with the errno set
and refusal shared with ``ledger_ops``.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import statistics
import sys
import time
from typing import Optional, Tuple

from rsi_core.io import atomic_write_json

from .. import __version__, stages
from . import ledger_ops
from .ledger_ops import LedgerRefusal
from .validate import _OpConfig, _ms

_STAGE_SCHEMA = "lineinfo-split/stage_ledger@1"
_STAGE_DIR = ".stages"                  # shared with stages.py's partial flush
_STAGE_FILE = "stage_ledger.json"
_TAIL_FILE = "stage_ledger.jsonl"
_FOLD_PREFIX = _TAIL_FILE + ".fold-"

# 300-700 bytes a row: a fold every few hundred ops instead of one per op.
_TAIL_FOLD_BYTES = 256 * 1024
# Folded tokens the base remembers; extras make a stale fold file harmless longer.
_FOLDED_KEEP = 4

# ~250 bytes a row: 2000 rows load whole and hold a week of nvcc times.
_LEDGER_MAX_ENTRIES = 2000

# Identity read from the payload, top level first, then its ``run`` block.
_IDENTITY_KEYS = ("arch", "function", "version_id", "cubin_sha256",
                  "gpu_type", "kind")

# stages.note() counters ride along: "nvcc got slower" and "we call nvcc twice
# as often" look the same otherwise.
_MAX_COUNTERS = 16
_MAX_COUNTER_STR = 64

# Ops whose rows would be noise: reading the ledger must not grow it, and
# launch_preview, readback_preview (each change of the page's run settings), sass_lint
# (every idle pause) and sass_edit_warm (a background kick) would evict the build rows. Also skips their .stages partial flush.
_SKIP_OPS = frozenset(("stage_ledger", "launch_preview", "readback_preview", "sass_lint",
                       "sass_edit_warm"))

# The summary is O(stages) but rows are O(history).
_DEFAULT_LIMIT = 200
_MAX_LIMIT = _LEDGER_MAX_ENTRIES


def stage_ledger_path(workdir: str) -> str:
    """The base file.  The lock sidecar is this path plus ``.lock``."""
    return os.path.join(workdir, _STAGE_DIR, _STAGE_FILE)


def _stage_tail_path(workdir: str) -> str:
    return os.path.join(workdir, _STAGE_DIR, _TAIL_FILE)


def _fold_token() -> str:
    """Wall clock first, so leftover folds replay in cut order, then entropy."""
    return f"{time.time_ns():020d}-{os.urandom(4).hex()}"


def _fold_paths(workdir: str) -> dict:
    """``{token: path}`` of every fold file; the open that follows refuses symlinks."""
    d = os.path.join(workdir, _STAGE_DIR)
    out = {}
    try:
        names = os.listdir(d)
    except OSError:
        return out
    for fn in names:
        if fn.startswith(_FOLD_PREFIX) and len(fn) > len(_FOLD_PREFIX):
            out[fn[len(_FOLD_PREFIX):]] = os.path.join(d, fn)
    return out


_WORDS = {"ledger": "the stage ledger", "feature": "stage telemetry"}


def _open_nofollow(path: str, flags: int, mode: int = 0o644) -> int:
    return ledger_ops._open_nofollow(path, flags, mode, **_WORDS)


def _read_ledger_json(path: str):
    return ledger_ops._read_ledger_json(path, **_WORDS)


def _read_tail_lines(path: str) -> Tuple[list, int]:
    """``(rows, skipped)`` of one JSONL file, ``([], 0)`` when absent. A bad line
    (a crash mid-append) is skipped, not fatal. A symlink is refused."""
    try:
        fd = _open_nofollow(path, os.O_RDONLY)
    except FileNotFoundError:
        return [], 0
    with os.fdopen(fd, "rb") as f:
        raw = f.read()
    rows, skipped = [], 0
    for line in raw.split(b"\n"):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            skipped += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            skipped += 1
    return rows, skipped


@contextlib.contextmanager
def _ledger_lock(path: str, shared: bool = False):
    """The flock on ``<path>.lock``, exclusive for writers, shared for readers;
    never truncated. Yields False when a shared lock's sidecar cannot be opened
    (a read-only workdir): the reader then reads unlocked."""
    parent = os.path.dirname(path) or "."
    try:
        if not shared:
            os.makedirs(parent, exist_ok=True)
        lock_fd = _open_nofollow(path + ".lock",
                                 os.O_RDONLY if shared
                                 else os.O_CREAT | os.O_RDWR)
    except LedgerRefusal:
        raise
    except OSError:
        if shared:
            yield False
            return
        raise
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield True
    finally:
        os.close(lock_fd)


def _base_or_empty(path: str) -> dict:
    """The base for a writer: missing or corrupt is rebuilt empty."""
    try:
        idx = _read_ledger_json(path)
    except (OSError, ValueError):
        idx = None
    if not isinstance(idx, dict) or not isinstance(idx.get("entries"), list) \
            or idx.get("schema") != _STAGE_SCHEMA:
        idx = {"schema": _STAGE_SCHEMA, "entries": []}
    folded = idx.get("folded")
    idx["folded"] = [t for t in folded if isinstance(t, str)] \
        if isinstance(folded, list) else []
    return idx


def _fold_tail(workdir: str) -> None:
    """Move the tail into the base; the caller holds the exclusive lock.

    (1) rename the tail to a fold file, (2) write the base with its rows and
    token under ``folded``, (3) unlink it. Readers skip listed tokens, so no
    crash point loses or doubles a row; leftovers are folded or cleared first."""
    base_path = stage_ledger_path(workdir)
    tail_path = _stage_tail_path(workdir)
    idx = _base_or_empty(base_path)
    done = set(idx["folded"])
    pending = []
    for tok, fp in sorted(_fold_paths(workdir).items()):
        if tok in done:
            with contextlib.suppress(OSError):
                os.unlink(fp)               # step 3 of a crashed fold
        else:
            pending.append((tok, fp))
    tok = _fold_token()
    fold_path = os.path.join(workdir, _STAGE_DIR, _FOLD_PREFIX + tok)
    try:
        os.rename(tail_path, fold_path)      # (1)
    except FileNotFoundError:
        fold_path = None
    if fold_path is not None:
        pending.append((tok, fold_path))
    rows = list(idx["entries"])
    for _t, fp in pending:
        rows.extend(_read_tail_lines(fp)[0])
    idx["entries"] = rows[-_LEDGER_MAX_ENTRIES:]
    idx["folded"] = (idx["folded"] + [t for t, _p in pending])[-_FOLDED_KEEP:]
    # (2), never through a symlink; no fsync, as the tail's rows have none
    atomic_write_json(base_path, idx, separators=(",", ":"), sort_keys=True, mode=0o644,
                      fsync=False)
    for _t, fp in pending:
        with contextlib.suppress(OSError):
            os.unlink(fp)                   # (3)


def _merged_entries(workdir: str, base: dict) -> Tuple[list, int]:
    """``(entries, skipped)``: base + unfolded fold files + tail, oldest first, capped."""
    folded = base.get("folded")
    done = set(t for t in folded if isinstance(t, str)) \
        if isinstance(folded, list) else set()
    rows = list(base.get("entries") or [])
    skipped = 0
    for tok, fp in sorted(_fold_paths(workdir).items()):
        if tok in done:
            continue
        r, sk = _read_tail_lines(fp)
        rows.extend(r)
        skipped += sk
    r, sk = _read_tail_lines(_stage_tail_path(workdir))
    rows.extend(r)
    skipped += sk
    return rows[-_LEDGER_MAX_ENTRIES:], skipped


def _int_ms(value) -> Optional[int]:
    """A whole-millisecond duration, or None; a bool is corruption."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    return None


def _identity(payload: dict) -> dict:
    """Build-identity fields for grouping. Top level wins over ``run``: it
    states the arch compiled for, ``run`` describes execution."""
    run = payload.get("run") if isinstance(payload.get("run"), dict) else {}
    out = {}
    for key in _IDENTITY_KEYS:
        v = payload.get(key)
        if v is None:
            v = run.get(key)
        if isinstance(v, (str, int)) and not isinstance(v, bool):
            out[key] = v
    return out


def _counters(timings: dict) -> dict:
    """The ``stages.note()`` scalars, bounded in count and in string length."""
    c = timings.get("counters")
    if not isinstance(c, dict):
        return {}
    out = {}
    for k, v in c.items():
        if len(out) >= _MAX_COUNTERS:
            break
        if isinstance(v, str):
            out[str(k)] = v[:_MAX_COUNTER_STR]
        elif isinstance(v, (int, float)):
            out[str(k)] = v
    return out


def _row_from_op(op_name: str, rec: dict, payload: dict,
                 now: Optional[int] = None) -> Optional[dict]:
    """Pure: (op, op-log record, payload) -> the row, or None when the op
    recorded no spans (an empty row would drag medians toward zero)."""
    if not isinstance(payload, dict) or op_name in _SKIP_OPS:
        return None
    timings = payload.get("timings")
    if not isinstance(timings, dict) or timings.get("partial"):
        # a killed op's partial timings would skew the medians
        return None
    compact = stages.compact(timings)
    if not compact:
        return None
    compact = dict(compact)
    total = _int_ms(compact.pop("total", None))
    if total is None:
        total = _int_ms(timings.get("total_ms"))
    rec = rec if isinstance(rec, dict) else {}
    row = {
        "t": int(time.time()) if now is None else int(now),
        "op": op_name,
        "name": rec.get("name") if isinstance(rec.get("name"), str)
        else payload.get("name"),
        "ok": bool(rec.get("ok", payload.get("ok"))),
        "stage": rec.get("stage") or payload.get("stage"),
        "total_ms": total,
        # the op's own claim; the gap to total_ms is dispatch and pipe overhead
        "elapsed_ms": _int_ms(rec.get("elapsed_ms")),
        "handler_ms": _int_ms(rec.get("handler_ms")),
        "ms": {k: v for k, v in ((k, _int_ms(v)) for k, v in compact.items())
               if v is not None},
        "pkg": __version__,
    }
    row.update(_identity(payload))
    # sum_ms / ms is the achieved parallelism, which compact() cannot carry: a
    # build whose union time holds while its sum collapses lost parallelism.
    roll = timings.get("rollup")
    if isinstance(roll, dict):
        sums = {}
        for k, v in roll.items():
            if isinstance(v, dict) and k in row["ms"]:
                iv = _int_ms(v.get("sum_ms"))
                if iv is not None:
                    sums[k] = iv
        if sums:
            row["sum_ms"] = sums
    counters = _counters(timings)
    if counters:
        row["counters"] = counters
    # The parent's own blocks (accept, admit, queue...), under their own key:
    # without them "slow or queued?" has no answer.
    host = timings.get("host")
    if isinstance(host, dict):
        hrow = {k: v for k, v in ((k, _int_ms(v)) for k, v in host.items())
                if v}
        if hrow:
            row["host"] = hrow
    if isinstance(rec.get("usage"), dict):
        # the op's slot wait and hold, CPU seconds, GPU wait, peak MiB and worker spawns
        # (dispatch.py), so a window of ops gives each kind's spread
        row["usage"] = rec["usage"]
    if timings.get("truncated"):
        # the span list hit stages._MAX_SPANS; the rollup stays exact
        row["truncated"] = True
    return {k: v for k, v in row.items() if v is not None}


def _append_rows(workdir: str, rows: list) -> int:
    """Append rows to the tail under the exclusive lock, one ``os.write`` of
    whole lines, folding past ``_TAIL_FOLD_BYTES``. Returns the count."""
    if not rows:
        return 0
    lines = []
    for r in rows:
        line = json.dumps(r, separators=(",", ":"), sort_keys=True,
                          allow_nan=False)
        lines.append(line.encode("utf-8") + b"\n")
    base_path = stage_ledger_path(workdir)
    tail_path = _stage_tail_path(workdir)
    with _ledger_lock(base_path):
        fd = _open_nofollow(tail_path, os.O_RDWR | os.O_APPEND | os.O_CREAT)
        try:
            size = os.fstat(fd).st_size
            # end a line a crash left unterminated, or the next row glues onto it
            if size and os.pread(fd, 1, size - 1) != b"\n":
                lines.insert(0, b"\n")
            os.write(fd, b"".join(lines))
            size = os.fstat(fd).st_size
        finally:
            os.close(fd)
        if size >= _TAIL_FOLD_BYTES:
            _fold_tail(workdir)
    return len(rows)


def _record_op_stages(workdir: str, op_name: str, rec: dict,
                      payload: dict) -> None:
    """The dispatch-tail hook. Advisory: telemetry never turns a success into a 500."""
    try:
        row = _row_from_op(op_name, rec, payload)
        if row is None:
            return
        _append_rows(workdir, [row])
    except LedgerRefusal as e:
        # still advisory, but an operator must see a planted link
        print(f"[stage-ledger] {e}", file=sys.stderr)
    except Exception:
        pass


def load_stage_ledger(workdir: str) -> dict:
    """The merged ledger, or an empty one when absent. A malformed base raises
    ValueError and a symlink LedgerRefusal: the read must not answer "no
    stages recorded". A bad tail line is skipped and counted."""
    path = stage_ledger_path(workdir)
    with _ledger_lock(path, shared=True):
        try:
            d = _read_ledger_json(path)
        except (OSError, ValueError) as e:
            raise ValueError(f"stage ledger {path} is unreadable: {e}")
        if d is None:
            d = {"schema": _STAGE_SCHEMA, "entries": []}
        if not isinstance(d, dict) or not isinstance(d.get("entries"), list):
            raise ValueError(f"stage ledger {path} must be a JSON object "
                             "with an 'entries' list")
        entries, skipped = _merged_entries(workdir, d)
    out = {"schema": d.get("schema", _STAGE_SCHEMA), "entries": entries}
    if skipped:
        out["skipped"] = skipped
    return out


def row_stage_ms(entry: dict) -> list:
    """(stage, ms) pairs of one row; a bad row contributes what it can."""
    out = []
    ms = entry.get("ms")
    if isinstance(ms, dict):
        for name, v in ms.items():
            iv = _int_ms(v)
            if iv is not None:
                out.append((str(name), iv))
    # ``total`` as a pseudo-stage: one table answers "did the op regress" too
    total = _int_ms(entry.get("total_ms"))
    if total is not None:
        out.append(("total", total))
    return out


def stage_summary(entries: list) -> list:
    """Per (op, stage): n, median, last, min, max in ms, slowest median first.
    Median, because one cold nvcc among twenty warm ones is this data's shape;
    ``last`` follows file order, the true append order."""
    buckets: dict = {}
    sums: dict = {}
    for e in entries:
        if not isinstance(e, dict):
            continue
        op = e.get("op")
        op = op if isinstance(op, str) else "?"
        row_sums = e.get("sum_ms") if isinstance(e.get("sum_ms"), dict) else {}
        for name, ms in row_stage_ms(e):
            buckets.setdefault((op, name), []).append(ms)
            sv = _int_ms(row_sums.get(name))
            if sv is not None:
                sums.setdefault((op, name), []).append(sv)
    out = []
    for (op, name), vals in buckets.items():
        rec = {"op": op, "stage": name, "n": len(vals),
               "median_ms": round(statistics.median(vals), 1),
               "last_ms": vals[-1], "min_ms": min(vals), "max_ms": max(vals)}
        # only for self-overlapping stages: median_sum_ms / median_ms is parallelism
        if (op, name) in sums:
            rec["median_sum_ms"] = round(statistics.median(sums[(op, name)]),
                                         1)
        out.append(rec)
    out.sort(key=lambda d: (d["op"], -d["median_ms"], d["stage"]))
    return out


def stage_groups(entries: list, limit: int = 50) -> list:
    """The distinct (op, name, arch, pkg) groups: a median across them is a
    mixture, and this shows the reader a filter still mixes."""
    seen: dict = {}
    for e in entries:
        if not isinstance(e, dict):
            continue
        key = (e.get("op"), e.get("name"), e.get("arch"), e.get("pkg"))
        seen[key] = seen.get(key, 0) + 1
    rows = [{"op": k[0], "name": k[1], "arch": k[2], "pkg": k[3], "n": n}
            for k, n in seen.items()]
    rows.sort(key=lambda d: -d["n"])
    return rows[:limit]


def _str_opt(body: dict, key: str) -> Tuple[Optional[str], Optional[tuple]]:
    v = body.get(key)
    if v is None:
        return None, None
    if not isinstance(v, str) or not v:
        return None, (400, {"ok": False, "stage": "request",
                            "error": f"'{key}' must be a non-empty string "
                                     "(a ledger filter) or absent"})
    return v, None


# the dispatcher refuses any other key; docs live in serve/op_schemas.py
STAGE_LEDGER_KEYS = frozenset({"op", "name", "arch", "limit", "summary"})


def _op_stage_ledger(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """POST /api/stage_ledger {op?, name?, arch?, limit?, summary?} -> the
    server's stage-timing history plus the table that answers "did stage X
    regress": per (op, stage), how many samples, the MEDIAN and the LAST.

    ``summary: true`` suppresses ``entries``.  Otherwise ``limit``
    (default 200, 0 = none) caps the NEWEST rows returned.  Filters match
    the row identity exactly; read ``groups`` to check the filter groups
    like with like.

    Hermetic: it reads one JSON file under the workdir."""
    t0 = time.monotonic()
    op, err = _str_opt(body, "op")
    if err is not None:
        return err
    name, err = _str_opt(body, "name")
    if err is not None:
        return err
    arch, err = _str_opt(body, "arch")
    if err is not None:
        return err
    limit = body.get("limit", _DEFAULT_LIMIT)
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0 \
            or limit > _MAX_LIMIT:
        return 400, {"ok": False, "stage": "request",
                     "error": f"'limit' must be an integer 0..{_MAX_LIMIT} "
                              f"(default {_DEFAULT_LIMIT}) or absent"}
    try:
        ledger = load_stage_ledger(cfg.workdir)
    except LedgerRefusal as e:
        return 500, {"ok": False, "stage": "stage-ledger", "error": str(e)}
    except ValueError as e:
        return 500, {"ok": False, "stage": "stage-ledger",
                     "error": f"{e} — delete the file to start a fresh "
                              "ledger (this refuses rather than answer 'no "
                              "stages recorded', which reads as a fact)"}
    entries = [e for e in ledger["entries"] if isinstance(e, dict)]
    if op is not None:
        entries = [e for e in entries if e.get("op") == op]
    if name is not None:
        entries = [e for e in entries if e.get("name") == name]
    if arch is not None:
        entries = [e for e in entries if e.get("arch") == arch]
    rows = [] if body.get("summary") else entries[-limit:] if limit else []
    out = {"ok": True, "stage": "done",
           "filter": {"op": op, "name": name, "arch": arch},
           "n": len(entries), "entries": rows,
           "summary": stage_summary(entries), "groups": stage_groups(entries),
           "max_entries": _LEDGER_MAX_ENTRIES,
           "path": stage_ledger_path(cfg.workdir),
           "tail_path": _stage_tail_path(cfg.workdir),
           "elapsed_ms": _ms(t0)}
    if ledger.get("skipped"):
        out["skipped"] = ledger["skipped"]
    return 200, out
