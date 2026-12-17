"""The settings table of the person's page, as that page reports it while an agent folder is attached
(docs/PAIR_LOOP.md "Settings"), so an MCP agent reads what the page shows (the MCP tool page_settings).

The page is the source: it posts its table on every change and every few minutes, and an MCP read
says how old its copy is. Only this process's memory holds it, as the JSON the page sent: the newest
report per workspace and kernel, at most MAX_KERNELS kernels per workspace, each dropped TTL_S after its report by a timer (so
nothing outlives the page by long, and nothing reaches the disk). An agent changes a setting through
the agent folder's go {set}, never here. A public serve offers none of it: its callers are many
people, and the kernel name alone does not say whose page a table came from.
"""
from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict
from typing import Tuple

from rsi_core import forksafe

MAX_KERNELS = 64
TTL_S = 1800
MAX_BYTES = 512 * 1024
NAME_MAX = 200
REPORT_KEYS = frozenset({"name", "settings"})

_LOCK = forksafe.fresh(threading.Lock())
# (workspace root, kernel) -> report, oldest report first
_HELD: OrderedDict = forksafe.fresh(OrderedDict())
_TIMER = None


def _forget(root=None):
    with _LOCK:
        _HELD.clear()


def _bad(code: str, error: str) -> Tuple[int, dict]:
    return 400, {"ok": False, "stage": "request", "code": code, "error": error}


def _kernel(name) -> str:
    """The kernel as list_kernels names it: the page's artifact name loses its .json."""
    name = name.strip()
    return name[:-5] if name.endswith(".json") else name


def _expire(now: float) -> None:
    for k in [k for k, (at, _wall, _rows) in _HELD.items() if now - at > TTL_S]:
        del _HELD[k]


def _arm(now: float) -> None:
    """Under _LOCK: one timer, for the oldest report's end. A forked child's copy of its parent's
    timer is not alive, so the child arms its own."""
    global _TIMER
    if (_TIMER is not None and _TIMER.is_alive()) or not _HELD:
        return
    first = next(iter(_HELD.values()))[0]
    _TIMER = threading.Timer(max(0.0, first + TTL_S - now) + 0.5, _sweep)
    _TIMER.daemon = True
    _TIMER.start()


def _sweep() -> None:
    global _TIMER
    with _LOCK:
        _TIMER = None
        now = time.monotonic()
        _expire(now)
        _arm(now)


PUBLIC_WHY = ("a public serve keeps no page's settings: read them in the agent folder's "
              "kscope-extra.json (settings), or get [\"settings\"] for the whole table")


def _refused_public() -> Tuple[int, dict]:
    return 403, {"ok": False, "stage": "request", "code": "public_serve", "error": PUBLIC_WHY}


def report(body, public: bool = False) -> Tuple[int, dict]:
    """POST /api/page_settings {name, settings}: the page's table for the kernel on screen."""
    if public:
        return _refused_public()
    if not isinstance(body, dict) or set(body) - REPORT_KEYS:
        return _bad("unknown_key", "page_settings takes name and settings only")
    name, rows = body.get("name"), body.get("settings")
    if not isinstance(name, str) or not name.strip() or len(name) > NAME_MAX:
        return _bad("bad_name", "name must be the kernel on screen")
    if not isinstance(rows, list) or not all(isinstance(r, dict) and isinstance(r.get("id"), str) for r in rows):
        return _bad("bad_settings", "settings must be a list of rows, each with an id")
    text = json.dumps(rows, separators=(",", ":"))
    if len(text) > MAX_BYTES:
        return _bad("too_big", f"settings must be at most {MAX_BYTES} bytes as JSON")
    now = time.monotonic()
    key = _kernel(name)
    with _LOCK:
        _expire(now)
        _HELD[key] = (now, time.time(), text)
        _HELD.move_to_end(key)
        while len(_HELD) > MAX_KERNELS:
            _HELD.popitem(last=False)
        _arm(now)
    return 200, {"ok": True, "name": _kernel(name), "rows": len(rows)}


def read(name, public: bool = False) -> Tuple[int, dict]:
    """The newest table a page reported for kernel `name`, with its age."""
    if public:
        return _refused_public()
    if not isinstance(name, str) or not name.strip():
        return _bad("bad_name", "name the kernel, as list_kernels does")
    now = time.monotonic()
    with _LOCK:
        _expire(now)
        held = _HELD.get(_kernel(name))
    if held is None:
        return 404, {"ok": False, "stage": "request", "code": "no_page",
                     "error": f"No page with an agent folder attached has shown {_kernel(name)!r} "
                              f"in the last {TTL_S // 60} minutes",
                     "hint": "Open the kernel in CUDA Explorer and attach the agent folder (watch, then Agent); "
                             "the folder's kscope-extra.json holds the same values"}
    at, wall, text = held
    return 200, {"ok": True, "name": _kernel(name),
                 "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(wall)),
                 "age_s": round(now - at, 1), "settings": json.loads(text),
                 "next": 'change one with the agent folder\'s go: {"id": "<new>", "set": {"<id>": <value>}}'}


from .. import items as _items
_items.on_forget_scope(_forget)
