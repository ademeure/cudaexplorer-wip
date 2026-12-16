"""Push for a phased build: the page holds one request open, answered the moment its build has news.

A phased build's worker announces two kinds of news while the build goes on (``announce``):
``view`` (phase B wrote the whole parts view to ``data/<name>.fast.json``) and ``verdict`` (phase
B's identity proof returned, before the artifact stage and the upgrade's save; the board keeps the
first verdict of a build). In a
worker the news goes up its progress pipe (``stages.signal``) and the serve posts it on this
process's board (``op_runner._note_progress``); the upgrade's end closes the build's entry
(``dispatch``). ``GET /api/build_watch?name=&token=&have=`` (handler_api) waits for the first news
after sequence ``have`` and answers a view with the file's own bytes, so the view reaches the page
in one trip with no polling. For a page that shows one function's slice (docs/COMPILE_LATENCY.md):
``&views=0`` skips the views, and ``&views=announce`` says a view landed without its bytes, so the
page reads its function's slice of ``<name>.fast.json`` through GET /api/artifact_slice.

The page's poll of the fast view stays the fallback for a serve without this route and for a
dropped connection (``webui/livebuild.js``). Nothing here is evidence: the upgrade's own reply is
still the result of record, and a verdict says only what the proof found before the save.
"""
from __future__ import annotations

import threading
from rsi_core import forksafe
import time
from typing import Callable, Dict, Optional, Tuple

from .. import stages

# News kinds; anything else on the progress pipe is not this module's.
KINDS = frozenset({"view", "verdict"})
# What a phase-A reply says when this serve pushes (webui/livebuild.js waits on the route then):
# 2 = the hold also takes views=0 and views=announce.
PROTOCOL = 2

MAX_WAIT_S = 30.0
# how often a long poll that can tell its serve is closing checks for that
_GONE_CHECK_S = 1.0
_MAX_ENTRIES = 128           # builds remembered, the least recently touched dropped first
_TTL_S = 900.0               # an entry nobody touches goes after this
_MAX_EVENTS = 16             # per build: a whole view or two, one verdict
_MAX_HOLDERS = 32            # requests held at once; past it a request answers "busy" at once

_cond = forksafe.fresh(threading.Condition())
_board: Dict[Tuple[str, str], dict] = {}
_holders = [0]


def _entry(name: str, token: str) -> dict:
    key = (name, token)
    ent = _board.get(key)
    if ent is None:
        now = time.monotonic()
        for k in [k for k, e in _board.items() if now - e["t"] > _TTL_S]:
            _board.pop(k, None)
        while len(_board) >= _MAX_ENTRIES:
            _board.pop(min(_board, key=lambda k: _board[k]["t"]), None)
        ent = _board[key] = {"events": [], "seq": 0, "done": None, "t": now}
    return ent


def _ids(data) -> Optional[Tuple[str, str]]:
    if not isinstance(data, dict):
        return None
    name, token = data.get("name"), data.get("token")
    if isinstance(name, str) and name and isinstance(token, str) and token:
        return name, token
    return None


def announce(kind: str, data: dict) -> None:
    """The build's news, from the process that runs it: up the worker's progress pipe (a no-op
    outside a worker) and onto this process's board (what an in-process op's watcher reads)."""
    data = dict(data, at_epoch_ms=int(time.time() * 1000))
    stages.signal(kind, data)
    post(kind, data)


def post(kind: str, data: dict) -> None:
    """Put one piece of news on the board; advisory, never raises."""
    try:
        ids = _ids(data)
        if kind not in KINDS or ids is None:
            return
        with _cond:
            ent = _entry(*ids)
            if len(ent["events"]) >= _MAX_EVENTS:
                return
            # one verdict per build: phase B tells it as the proof returns, and the upgrade's
            # collect tells it again in case no op carried the first
            if kind == "verdict" and any(e.get("kind") == "verdict" for e in ent["events"]):
                return
            ent["seq"] += 1
            ent["t"] = time.monotonic()
            ev = {k: v for k, v in data.items() if k not in ("name", "token")}
            ev.update(kind=kind, seq=ent["seq"])
            ent["events"].append(ev)
            _cond.notify_all()
    except Exception:
        pass


def end(name: Optional[str], token: Optional[str], outcome: str) -> None:
    """The build's upgrade answered (``outcome``, its stage): a waiter returns now."""
    try:
        ids = _ids({"name": name, "token": token})
        if ids is None:
            return
        with _cond:
            ent = _entry(*ids)
            ent["done"] = str(outcome)
            ent["t"] = time.monotonic()
            _cond.notify_all()
    except Exception:
        pass


def wait(name: str, token: str, have: int, wait_s: float, views: bool = True,
         gone: Optional[Callable[[], bool]] = None) -> dict:
    """The first news after sequence ``have`` -> the event (``kind`` view or verdict, ``seq``), or
    ``{"kind": "ended" | "timeout" | "busy", "seq": have}``. Never creates an entry: a token the
    board has not heard of waits for its first news. ``views=False``: a client that shows one
    function's slice is told only the verdict and the end, never sent the whole view. ``gone``
    says the serve is closing: the wait then ends at once, as a timeout, and frees its holder."""
    with _cond:
        if _holders[0] >= _MAX_HOLDERS:
            return {"kind": "busy", "seq": have}
        _holders[0] += 1
        try:
            deadline = time.monotonic() + max(0.0, min(float(wait_s), MAX_WAIT_S))
            while True:
                ent = _board.get((name, token))
                if ent is not None:
                    ent["t"] = time.monotonic()
                    news = next((e for e in ent["events"]
                                 if e["seq"] > have and (views or e["kind"] != "view")), None)
                    if news is not None:
                        return dict(news)
                    if ent["done"] is not None:
                        return {"kind": "ended", "seq": have, "outcome": ent["done"]}
                left = deadline - time.monotonic()
                if left <= 0 or (gone is not None and gone()):
                    return {"kind": "timeout", "seq": have}
                # a closing serve wakes no condition, so a wait that can tell checks each second
                _cond.wait(left if gone is None else min(left, _GONE_CHECK_S))
        finally:
            _holders[0] -= 1


def forget_family(kernels) -> None:
    """Drop completed notifications whose kernel was removed under exclusive admission."""
    with _cond:
        for key in [key for key in _board if key[0] in kernels]:
            _board.pop(key)
        _cond.notify_all()


def reset() -> None:
    """Forget every build (tests)."""
    with _cond:
        _board.clear()
        _cond.notify_all()
