"""``sass_fastload`` on a studio: did the SASS edits load from the image's bake?

KernelBox's ``server_status`` reports per scheduler engine whether its fast-load
tables and rw_synth tier came from the baked cache ("hit") or were built
("built"), plus the verifier identity's bake state. In a studio the edits run
in op workers, so the serve asks each live worker on its control channel
(``{"cold_start": seq}``, :func:`worker_snapshot`) and reports every answer with
its age, merged in KernelBox's shape (``engines``, ``identity``).

``state``: "loaded" (a worker built an engine), "not loaded yet" (none has,
never reported as "hit") or "unknown" (a worker did not answer; ``why`` says
why). "built" or "unknown" only means a slower first edit, never another
answer. Answers are a TTL cache refreshed on a daemon thread, so the polled
``/api/status`` never waits; the MCP ``status`` tool may wait briefly for a
worker that never answered.
"""
from __future__ import annotations

import itertools
import os
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

NOT_LOADED = "not loaded yet"
LOADED = "loaded"
UNKNOWN = "unknown"

TTL_S = 2.0
ASK_TIMEOUT_S = 0.5

_SEQ = itertools.count(1)
# The SASS editor's package, found by this one name in sys.modules because a status query never
# imports it. The kerneltools move retargets this literal, and test_status_fastload.py's real-module
# test fails if the name and the loaded package ever part.
_EDITOR = "kerneltools.sassedit"
# what the editor's cold_start() imports; it runs only once they are loaded
_COLD_START_MODULES = (_EDITOR + ".sched", _EDITOR + ".identity")
# a worker record's cache id (a pid can be reused)
_IDS = itertools.count(1)
# set while a query is out with no answer read yet
PENDING = "_fastload_pending"

_RESIDENT = __name__.rsplit(".", 2)[0] + ".inline_sass.resident"


def worker_snapshot() -> dict:
    """This worker's ``sass_fastload``: ``cold_start()`` once a SASS op loaded
    the scheduler bridge and identity module (else ``{"engines": {}}``), plus
    ``inline_engines``: the process's engines (sass_sched.engines, one cache for
    both) it did not list. Imports nothing: a status query must never start a load."""
    se = sys.modules.get(_EDITOR)
    out: dict = {"engines": {}}
    if se is not None and all(m in sys.modules for m in _COLD_START_MODULES):
        try:
            out = dict(se.cold_start())
        except Exception as e:
            out = {"engines": {}, "error": "%s: %s" % (type(e).__name__, e)}
    res = sys.modules.get(_RESIDENT)
    loads = getattr(res, "engine_loads", None) if res is not None else None
    if loads is not None:
        try:
            got = {k: v for k, v in loads().items() if k not in out.get("engines", {})}
            if got:
                out["inline_engines"] = got
        except Exception as e:
            out["inline_error"] = "%s: %s" % (type(e).__name__, e)
    return out


def answer(msg: dict) -> dict:
    """The control channel's reply to ``{"cold_start": seq}``."""
    return {"cold_start": msg.get("cold_start"), "pid": os.getpid(),
            "snap": worker_snapshot()}


def is_answer(reply) -> bool:
    """A cold_start reply, which the cancel reader skips when a timed-out query left one queued."""
    return isinstance(reply, dict) and "cold_start" in reply


def ask(w: dict, timeout: float = ASK_TIMEOUT_S) -> Tuple[Optional[dict], str]:
    """Ask worker ``w`` for its snapshot -> ``(snap, "")`` or ``(None, why)``.
    Never waits for the channel lock (a cancel wins; the next refresh asks). A
    timeout does not retire the channel: the late reply is tagged for the next
    reader. At most one query is out per worker (``w[PENDING]``), so a worker
    that stops reading can never fill the pipe and block a cancel."""
    ctl, lock = w.get("ctl"), w.get("ctl_lock")
    if ctl is None or lock is None:
        return None, "its control channel is closed"
    if not lock.acquire(blocking=False):
        return None, "its control channel is busy (a cancel)"
    try:
        try:
            if not w.get(PENDING):
                ctl.send({"cold_start": next(_SEQ)})
                w[PENDING] = True
            deadline = time.monotonic() + timeout
            while True:
                left = deadline - time.monotonic()
                if left <= 0 or not ctl.poll(left):
                    return None, "it did not answer within %.1f s (busy)" % timeout
                reply = ctl.recv()
                if not is_answer(reply):
                    # a peak RSS answer that was waiting: taken, or its worker is never asked again and
                    # its warm-up outcome and peak never reach the serve
                    from .worker_pool import _accept_status
                    _accept_status(w, reply)
                    continue
                # the one query out: its answer is this worker's newest
                w[PENDING] = False
                snap = reply.get("snap")
                if isinstance(snap, dict):
                    return snap, ""
                return None, "it answered without a snapshot"
        except (OSError, EOFError, ValueError) as e:
            return None, "its control channel failed: %s" % type(e).__name__
    finally:
        lock.release()


def _loaded(snap: dict) -> bool:
    """A scheduler engine was built here; an identity read alone is not a load."""
    return bool(snap.get("engines") or snap.get("inline_engines"))


def _engine_rank(e: dict) -> tuple:
    def r(v):
        return {"built": 2, "unknown": 1}.get(v, 0)
    return (r(e.get("tables")), r(e.get("rw_synth")))


def merge(rows: List[dict]) -> dict:
    """The studio's ``sass_fastload`` from per-worker rows. ``engines`` and
    ``inline_engines`` keep each "<arch>/<mode>" from the worst worker ("built"
    over "unknown" over "hit", then newest) with its ``lane``; ``identity`` the
    worst worker that read the bake, else ``{"baked": "not read"}``."""
    out: dict = {}
    if any(r.get("state") == LOADED for r in rows):
        out["state"] = LOADED
    elif any(r.get("state") == UNKNOWN for r in rows):
        out["state"] = UNKNOWN
    else:
        out["state"] = NOT_LOADED
    for key in ("engines", "inline_engines"):
        best: Dict[str, Tuple[tuple, dict]] = {}
        for r in rows:
            for name, e in (r.get(key) or {}).items():
                if not isinstance(e, dict):
                    continue
                rank = _engine_rank(e) + (-(r.get("age_s") or 0.0),)
                if name not in best or rank > best[name][0]:
                    best[name] = (rank, dict(e, lane=r.get("lane")))
        if best or key == "engines":
            out[key] = {n: v for n, (_k, v) in sorted(best.items())}
    ident, irank = None, None
    for r in rows:
        i = r.get("identity")
        if not isinstance(i, dict) or i.get("baked") in (None, "not read"):
            continue
        rank = (i.get("baked") != "loaded",
                int(i.get("hashed") or 0) + int(i.get("parsed") or 0))
        if irank is None or rank > irank:
            ident, irank = dict(i, lane=r.get("lane")), rank
    out["identity"] = ident if ident is not None else {"baked": "not read"}
    out["workers"] = rows
    return out


def _wid(w: dict) -> Optional[int]:
    """A worker record's cache key, assigned on first sight (never its pid)."""
    if w.get("proc") is None:
        return None
    wid = w.get("_fastload_id")
    if wid is None:
        wid = w["_fastload_id"] = next(_IDS)
    return wid


class FastloadCache:
    """Per-worker answers, refreshed off the request path. ``list_workers()``
    returns ``[(lane_key, worker_record)]``; ``ask_fn`` is :func:`ask`."""

    def __init__(self, list_workers: Callable[[], List[Tuple[str, dict]]],
                 ask_fn: Callable = ask, ttl_s: float = TTL_S):
        self._list = list_workers
        self._ask = ask_fn
        self._ttl = ttl_s
        self._lock = threading.Lock()
        # keyed by _wid, never by pid
        self._answers: Dict[int, dict] = {}    # -> {"t", "snap", "lane"}
        self._why: Dict[int, str] = {}         # -> why it did not answer
        self._asked: set = set()               # records a refresh has asked
        self._t = 0.0                          # last refresh start
        self._done = threading.Event()
        self._done.set()
        self._closed = False

    def close(self) -> None:
        """Forget a removed workspace and prevent an in-flight refresh from restoring it."""
        with self._lock:
            self._closed = True
            self._answers.clear()
            self._why.clear()
            self._asked.clear()
            self._list = tuple

    def _refresh(self, workers: List[Tuple[str, dict]]) -> None:
        try:
            for lane, w in workers:
                with self._lock:
                    if self._closed:
                        return
                wid = _wid(w)
                if wid is None:
                    continue
                snap, why = self._ask(w)
                with self._lock:
                    if self._closed:
                        return
                    if snap is not None:
                        self._answers[wid] = {"t": time.monotonic(),
                                              "snap": snap, "lane": lane}
                        self._why.pop(wid, None)
                    else:
                        self._why[wid] = why
        finally:
            self._done.set()

    def status(self, wait_s: float = 0.0) -> dict:
        """``sass_fastload`` now, kicking a refresh past the TTL; waits up to
        ``wait_s`` only when a live worker never answered (first look after a deploy)."""
        try:
            workers = list(self._list())
        except Exception:
            workers = []
        live = {_wid(w): (lane, getattr(w.get("proc"), "pid", None))
                for lane, w in workers}
        live.pop(None, None)
        now = time.monotonic()
        with self._lock:
            if self._closed:
                return merge([])
            # a retired worker's answer goes with it
            for wid in [k for k in self._answers if k not in live]:
                del self._answers[wid]
            for wid in [k for k in self._why if k not in live]:
                del self._why[wid]
            self._asked &= set(live)
            unanswered = [p for p in live if p not in self._answers]
            # the TTL holds, except for a worker never asked
            kick = bool(live) and self._done.is_set() and (
                now - self._t >= self._ttl or any(p not in self._asked for p in live))
            if kick:
                self._t = now
                self._asked |= set(live)
                self._done.clear()
        if kick:
            threading.Thread(target=self._refresh, args=(workers,),
                             name="sass-fastload-refresh", daemon=True).start()
        if unanswered and wait_s > 0:
            self._done.wait(wait_s)
        now = time.monotonic()
        rows = []
        with self._lock:
            for wid, (lane, pid) in sorted(live.items(),
                                           key=lambda kv: (str(kv[1][0]), kv[0])):
                a = self._answers.get(wid)
                if a is None:
                    rows.append({"lane": lane, "pid": pid, "state": UNKNOWN,
                                 "why": self._why.get(wid)
                                 or "asked; ask again in a moment"})
                    continue
                snap = a["snap"]
                row = {"lane": lane, "pid": pid,
                       "state": LOADED if _loaded(snap) else NOT_LOADED,
                       "age_s": round(now - a["t"], 1)}
                row.update(snap)
                if wid in self._why:
                    # answered before but not on the last ask: say why it is old
                    row["why"] = self._why[wid]
                rows.append(row)
        return merge(rows)
