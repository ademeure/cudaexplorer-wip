"""A call log: one JSON line per call a server answers, in ``<dir>/calls.jsonl``, so the owner
sees which tools are used, by whom and how they ended. KernelScope's serve
(``lineinfo_split/serve/calllog.py``) and KernelBox's MCP server (``kernelbox/mcp/app.py``) write
one, and ``studio/kernelscope/scripts/calllog_report.py`` summarises one.

A record holds the call's facts, never what it carried (no body, source, token, header value or
file):

    {"time": "2026-10-14T06:40:01Z", "op": "sassrun", "transport": "mcp", "tool": "run",
     "client": "claude-code", "actor": "agent:kscope", "ms": 45012, "outcome": "pending"}

The caller names the transport and the client, and passes the ops it keeps out of the log
(``quiet``). ``outcome`` is ``ok``, ``pending`` (a run past its wait), ``failed`` (a finished
negative answer, ``ok: false`` at stage ``done``), ``refused`` (any other ``ok: false``; ``code`` is
the refusal's) or ``error`` (HTTP 5xx or an internal failure).

Appends are one ``os.write`` under a lock. Past SEGMENT_BYTES, or at each ``prune``, the file is renamed ``calls-<UTC time>.jsonl``, and only the newest segments that fit in KEEP_SEGMENTS x SEGMENT_BYTES
stay, none cut KEEP_DAYS UTC days ago, so the log stays under (KEEP_SEGMENTS + 1) x SEGMENT_BYTES and a record lives at
most KEEP_DAYS + 1 days: a record names its actor, a person's id among them, and a person's id may
outlive their delete by a bounded time only (studio/cloud/docs/PERSON_DATA.md). A kept segment never
changes name or bytes, so a mirror (studio/cloud/persist.py saves KernelScope's ``work/.calllog/``)
copies it once. A failed write drops the record and never fails the call.
"""
from __future__ import annotations

import json
import os
import re
import stat
import sys
import threading
import time
from typing import Any, Optional, Tuple

FILE = "calls.jsonl"
SEGMENT_BYTES = 1 << 20          # ~6,000 records
KEEP_SEGMENTS = 7
KEEP_DAYS = 14
_LOCK = threading.Lock()
_WARNED: list = []
_TOKEN = re.compile(r"[^A-Za-z0-9._:/@+-]")
_ROTATED = re.compile(r"calls-\d{8}T\d{12}Z\.jsonl")


def token(value, limit: int = 64) -> Optional[str]:
    """``value`` as a short plain token: a name the client chose must not grow or break a line."""
    if not isinstance(value, str) or not value.strip():
        return None
    return _TOKEN.sub("_", value.strip())[:limit]


def outcome_of(code: int, payload: Any) -> Tuple[str, Optional[str]]:
    """``(outcome, code)`` of a reply: ``ok``, ``pending``, ``failed``, ``refused`` or ``error``."""
    if not isinstance(payload, dict):
        return ("ok", None) if 200 <= code < 300 else ("error", None)
    if payload.get("pending") is True:
        return "pending", None
    ok = payload.get("ok")
    if ok is True or (ok is None and 200 <= code < 300):
        return "ok", None
    if payload.get("stage") == "done" and code < 500:
        return "failed", token(payload.get("code"))
    why = token(payload.get("code") or payload.get("stage")) or str(code)
    return ("error" if code >= 500 or payload.get("stage") == "internal" else "refused"), why


def append(log_dir: str, rec: dict) -> None:
    """Append ``rec`` as one line to ``log_dir``'s log, rotating past SEGMENT_BYTES; raises on a
    failed write."""
    line = (json.dumps(rec, separators=(",", ":")) + "\n").encode()
    path = os.path.join(log_dir, FILE)
    # O_NONBLOCK: a FIFO planted at the log's name refuses instead of blocking the server
    flags = (os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_CLOEXEC | os.O_NONBLOCK
             | getattr(os, "O_NOFOLLOW", 0))
    with _LOCK:
        try:
            fd = os.open(path, flags, 0o600)
        except FileNotFoundError:
            os.makedirs(log_dir, exist_ok=True)
            fd = os.open(path, flags, 0o600)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise OSError(f"{path} is not a regular file")
            os.write(fd, line)
            size = os.fstat(fd).st_size
        finally:
            os.close(fd)
        if size >= SEGMENT_BYTES:
            _rotate(log_dir, time.time())


def prune(log_dir: str, now: "float | None" = None) -> None:
    """Cut the live file into a segment and drop the segments cut KEEP_DAYS or more UTC days ago, so, called once a
    day, no record outlives KEEP_DAYS + 1 days even in a log nobody writes to: a self-hosted studio's supervisor
    calls it when the UTC day turns (kernelgod.py:rotate_logs)."""
    now = time.time() if now is None else now
    with _LOCK:
        try:
            st = os.lstat(os.path.join(log_dir, FILE))
            cut = stat.S_ISREG(st.st_mode) and st.st_size > 0
        except OSError:
            cut = False
        _rotate(log_dir, now, rename=cut)


def _rotate(log_dir: str, t: float, rename: bool = True) -> None:
    """Rename the live file to a segment (unless not ``rename``), then keep the newest segments that fit in
    KEEP_SEGMENTS x SEGMENT_BYTES and are younger than KEEP_DAYS (callers hold _LOCK). A budget of bytes, not a
    count, because a prune cuts a small segment every day. Another process (the serve, the supervisor) may rotate
    or remove the same files meanwhile, which costs nothing here."""
    if rename:
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(t)) + "%06d" % (t % 1 * 1e6)
        try:
            os.replace(os.path.join(log_dir, FILE), os.path.join(log_dir, f"calls-{stamp}Z.jsonl"))
        except FileNotFoundError:              # another process rotated it first
            pass
    try:
        rotated = sorted((n for n in os.listdir(log_dir) if _ROTATED.fullmatch(n)), reverse=True)
    except FileNotFoundError:
        return
    # by UTC day, so a daily prune a moment earlier than the cut was still drops its segment on the day it is due
    oldest_day = time.strftime("%Y%m%d", time.gmtime(t - KEEP_DAYS * 86400))
    kept_bytes, full = 0, False
    for n in rotated:                          # newest first, so once one does not fit, no older one is kept
        path = os.path.join(log_dir, n)
        try:
            full = full or kept_bytes + os.lstat(path).st_size > KEEP_SEGMENTS * SEGMENT_BYTES
            if full or n[6:14] <= oldest_day:
                os.unlink(path)
            else:
                kept_bytes += os.lstat(path).st_size
        except FileNotFoundError:
            pass


def record(log_dir: str, op: str, transport: str, code: int, payload, *, t0=None, actor=None,
           tool=None, client=None, quiet=frozenset(), off_hint: str = "",
           outcome: Optional[Tuple[str, Optional[str]]] = None) -> None:
    """Append one call's record to ``log_dir``, unless ``op`` is in ``quiet``. ``t0`` is the
    call's ``time.monotonic()`` start, ``outcome`` an ``(outcome, code)`` the caller decided
    (else :func:`outcome_of` reads it from the HTTP ``code`` and ``payload``), and ``off_hint``
    names how to turn the log off in the one warning a failed write prints. Never raises."""
    try:
        if op in quiet:
            return
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "op": token(op),
               "transport": transport}
        for key, value in (("tool", token(tool)), ("client", client)):
            if value:
                rec[key] = value
        rec["actor"] = token(actor) or "unknown"
        if t0 is not None:
            rec["ms"] = int(max(0.0, time.monotonic() - t0) * 1000)
        rec["outcome"], why = outcome or outcome_of(code, payload)
        why = token(why)
        if why:
            rec["code"] = why
        append(log_dir, rec)
    except Exception as e:                     # noqa: BLE001 — the log never fails a call
        if not _WARNED:
            _WARNED.append(True)
            try:                               # a broken stderr must not fail the call either
                print(f"[calllog] call log in {log_dir} not written"
                      + (f" ({off_hint} turns it off)" if off_hint else "")
                      + f": {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            except Exception:                  # noqa: BLE001
                pass
