"""Import records shared by the import ops: the per-artifact marker
(``import.json``), the import event log, and the request helpers both the bundle
and the launch paths use."""
from __future__ import annotations

import base64
import binascii
import json
import os
import threading
import time
from typing import Callable, List, Optional, Tuple

from rsi_core import forksafe
from rsi_core.io import locked

from .. import import_artifact as _ia
from ..launch.records import (  # noqa: F401
    MARKER, MARKER_SCHEMA, index_row, is_imported, read_marker)
from .validate import _atomic_output, _OpConfig


EVENTS_FILE = "import_events.jsonl"
# events kept; the log is compacted to this many when it doubles
MAX_EVENTS = 1000
MAX_WAIT_S = 25.0
# long-polls held at once; more answer busy with retry_ms
MAX_WAITERS = 16


def _refuse(http: int, stage: str, code: str, error: str, **extra
            ) -> Tuple[int, dict]:
    return http, {"ok": False, "stage": stage, "code": code, "error": error,
                  **extra}


def _b64(value, what: str, cap: int):
    if not isinstance(value, str):
        return None, _refuse(400, "request", "bad_type",
                             f"'{what}' must be a base64 string")
    if len(value) > (cap * 4) // 3 + 8:
        return None, _refuse(413, "request", "too_big",
                             f"'{what}' is over {cap} bytes once decoded; "
                             "send a bigger bundle in chunks "
                             "({upload, seq, data_b64, last}, then "
                             "{upload, commit: true})")
    try:
        data = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as e:
        return None, _refuse(400, "request", "bad_base64",
                             f"'{what}' is not base64: {e}")
    if len(data) > cap:
        return None, _refuse(413, "request", "too_big",
                             f"'{what}' decodes to {len(data)} bytes, over "
                             f"the {cap}-byte cap; send it in chunks")
    return data, None


def _bundle():
    from .._capture import bundle_module
    return bundle_module()


def marker_path(cfg: _OpConfig, name: str) -> str:
    return os.path.join(cfg.workdir, name, MARKER)


def imported_refusal(name: str, rec: dict, verb: str, *,
                     http: int = 409, hint: Optional[str] = None
                     ) -> Tuple[int, dict]:
    """Source-reading verbs name the imported binary instead of suggesting recompile (§9)."""
    dsl = (rec or {}).get("dsl") or "other"
    frozen, change = _ia.read_only_why(dsl)
    return http, {
        "ok": False, "stage": "request", "code": "imported_artifact",
        "name": name,
        "error": (f"{name!r} is an imported {_ia.imported_what(dsl)}: {verb} needs the "
                  f"CUDA source this serve compiled, and an import has none ({frozen})"),
        "hint": hint or f"an imported kernel is viewed, SASS-edited and diffed; {change}"}


def _events_path(data_dir: str) -> str:
    return os.path.join(data_dir, EVENTS_FILE)


def read_events(data_dir: str) -> List[dict]:
    out = []
    try:
        with open(_events_path(data_dir)) as f:
            for line in f:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if isinstance(ev, dict) and isinstance(ev.get("seq"), int):
                    out.append(ev)
    except OSError:
        pass
    return out


def append_event(data_dir: str, ev: dict) -> int:
    """Append one event under the log's lock -> its ``seq``."""
    with locked(_events_path(data_dir), mkdir=False):
        evs = read_events(data_dir)
        seq = (evs[-1]["seq"] if evs else 0) + 1
        ev = dict(ev, seq=seq)
        if len(evs) >= 2 * MAX_EVENTS:
            keep = evs[-(MAX_EVENTS - 1):] + [ev]
            with _atomic_output(_events_path(data_dir), "w",
                                fsync=False) as f:
                for e in keep:
                    f.write(json.dumps(e, sort_keys=True) + "\n")
        else:
            with open(_events_path(data_dir), "a") as f:
                f.write(json.dumps(ev, sort_keys=True) + "\n")
    return seq


_WAITERS = threading.BoundedSemaphore(MAX_WAITERS)
_WAITERS_PID = os.getpid()
_WAITERS_LOCK = forksafe.fresh(threading.Lock())


def _waiters() -> threading.BoundedSemaphore:
    """Return the process-local poll semaphore, resetting it once after fork."""
    global _WAITERS, _WAITERS_PID
    pid = os.getpid()
    if pid != _WAITERS_PID:
        with _WAITERS_LOCK:
            if pid != _WAITERS_PID:
                _WAITERS = threading.BoundedSemaphore(MAX_WAITERS)
                _WAITERS_PID = pid
    return _WAITERS


def events_payload(data_dir: str, since: Optional[int], wait: float,
                   name: Optional[str] = None,
                   gone: Optional[Callable[[], bool]] = None) -> dict:
    """Events after ``since``, optionally by name and long-polled; without a
    cursor, the current sequence and no history. ``gone`` says the serve is
    closing, which ends the long poll at once."""
    wait = max(0.0, min(float(wait), MAX_WAIT_S))
    if since is None:
        evs = read_events(data_dir)
        return {"ok": True, "events": [], "seq": evs[-1]["seq"] if evs else 0}

    def pick():
        evs = read_events(data_dir)
        last = evs[-1]["seq"] if evs else 0
        new = [e for e in evs if e["seq"] > since and e.get("kind") != "cursor"
               and (name is None or e.get("name") == name)]
        return new, last

    new, last = pick()
    if new or wait <= 0:
        return {"ok": True, "events": new, "seq": last}
    waiters = _waiters()
    if not waiters.acquire(blocking=False):
        return {"ok": True, "events": [], "seq": last, "busy": True,
                "retry_ms": 1000}
    try:
        path = _events_path(data_dir)
        from ..statkey import stat_key
        deadline = time.monotonic() + wait
        seen = None
        while time.monotonic() < deadline and not (gone is not None and gone()):
            key = stat_key(path)
            if key != seen:
                seen = key
                new, last = pick()
                if new:
                    break
            time.sleep(0.25)
        return {"ok": True, "events": new, "seq": last}
    finally:
        waiters.release()
