"""A new person's first-open hints, kept in their store so they hold across devices and reloads.

the maintainer 2026-10-31: the target menu in the header is how a person picks the other demos and explores, so
their very first open points at it, in red until they click it, and never again. A store made for a
new person records the hint as pending (serve/personal_backend.py, beside the starting install's
begin). The first page session that shows it, once a kernel is on screen, claims it with that
session's id (POST /api/first_open {claim, session}), so a reload of that page stays red and any
other page, device or later open is never red; the person's first click on the menu clicks it, and
then no page shows it. A store without the record, which is every person and workspace from before
this shipped, shows no hint.
"""
from __future__ import annotations

import json
import os
import re
import threading
from typing import Dict, Optional

FILE = ".first_open.json"
SCHEMA = "kscope-first-open@2"
#: the hints a new store starts with: "targets" is the header's target menu (webui/breadcrumb.js)
HINTS = ("targets",)
PENDING, STARTED, CLICKED = "pending", "started", "clicked"
SESSION = re.compile(r"[A-Za-z0-9_-]{8,64}")

# one person's serve answers their page's calls on several threads: a claim reads and writes the record
_LOCK = threading.Lock()


def _path(data_dir: str) -> str:
    return os.path.join(data_dir, FILE)


def _read(data_dir: str) -> dict:
    try:
        with open(_path(data_dir)) as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return {}
    return rec if isinstance(rec, dict) and rec.get("schema") == SCHEMA else {}


def _write(data_dir: str, rec: dict) -> None:
    from rsi_core.io import atomic_write_json
    atomic_write_json(_path(data_dir), rec)


def _hint(rec: dict, hint: str) -> dict:
    h = (rec.get("hints") or {}).get(hint)
    return h if isinstance(h, dict) else {}


def start(data_dir: str) -> None:
    """Record every hint as pending in a new store; a store that has a record keeps it."""
    with _LOCK:
        if not os.path.lexists(_path(data_dir)):
            _write(data_dir, {"schema": SCHEMA, "hints": {h: {"state": PENDING} for h in HINTS}})


def open_hints(data_dir: str) -> Dict[str, Optional[str]]:
    """The hints not clicked yet, each with the page session that claimed it (None: none yet)."""
    rec = _read(data_dir)
    out = {}
    for h in HINTS:
        state = _hint(rec, h)
        if state.get("state") in (PENDING, STARTED):
            out[h] = state.get("session") if state.get("state") == STARTED else None
    return out


def claim(data_dir: str, hint: str, session: str) -> bool:
    """``session`` shows ``hint``: True when it is the first to, or the one that did."""
    with _LOCK:
        rec = _read(data_dir)
        state = _hint(rec, hint)
        if state.get("state") == STARTED:
            return state.get("session") == session
        if state.get("state") != PENDING:
            return False
        rec["hints"][hint] = {"state": STARTED, "session": session}
        _write(data_dir, rec)
        return True


def click(data_dir: str, hint: str) -> bool:
    """The person clicked what ``hint`` points at: no page shows it again. True when it was open."""
    with _LOCK:
        rec = _read(data_dir)
        if _hint(rec, hint).get("state") not in (PENDING, STARTED):
            return False
        rec["hints"][hint] = {"state": CLICKED}
        _write(data_dir, rec)
        return True
