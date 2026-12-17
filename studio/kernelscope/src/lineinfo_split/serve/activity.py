"""What agents and scripts are doing on this serve, kept for their person's open page
(``GET /api/activity``, read by ``webui/agentactivity.js``; docs/design/PAIR_LOOP_DESIGN.md b2).

Each person has two small maps in memory: the work their agents run now (a build, a run, a
capture or an edit, added when the one dispatch admits it and removed when it answers), and per
kernel name the newest version id an agent's build or edit made and how many of its runs and
captures landed. What counts as work is the op table's own (``work_of``). Each person has their
own count of changes, so one person's numbers say nothing of another's work. A long poll
answers once that count moves past the caller's cursor, and the page compares the maps to
decide whether to read its catalog again (the newer-version dot) or its stored runs.

Not kept: requests a browser sends (the page's own work, which it knows already), the work a
person's own serve does for them by itself (``SERVE_OWN``), reads and polls (they are not work),
and anything refused before admission. An entry holds the request's
facts, never what it carried (no body, source, token, header value or output).

A reader sees only its own person's entries (``person``: an agent counts for its listed owner),
so on a shared serve nobody sees another person's agents. A reader who is nobody is answered at
once with ``for_you: false``, which tells its page to stop asking.
"""
from __future__ import annotations

import os
import re
import threading
import time
from collections import OrderedDict
from typing import Callable, Optional

from .principal import person_of

MAX_WAIT_S = 25.0
# long polls held open at once; beyond that a poll answers ``busy`` with ``retry_ms`` (watch.py's rule)
MAX_WAITERS = 32
BUSY_RETRY_MS = 1000
# per person: the work running now, and the kernels whose newest ids are kept; and the people kept
MAX_RUNNING = 64
MAX_KERNELS = 256
MAX_PEOPLE = 256
_PLAIN = re.compile(r"[A-Za-z0-9._:/@+-]{1,255}")


def _plain(value) -> Optional[str]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        value = str(value)
    return value if isinstance(value, str) and _PLAIN.fullmatch(value) else None


def person(actor, public: bool = False) -> Optional[str]:
    """The person whose page sees ``actor``'s work (``principal.person_of``). A public serve's
    unsigned loopback caller (``human:public``) is everyone at once, so nobody. On a serve with no
    gateway key and not public, the loopback human is the only person, so an agent whose token
    lists no owner is theirs."""
    p = person_of(actor)
    if p == "human:public":
        return None
    if p and p.startswith("agent:") and not public and not os.environ.get("KSCOPE_ACTOR_KEY"):
        return os.environ.get("KSCOPE_LOCAL_ACTOR") or "human:local"
    return p


# ops that make a state but are no build: their running line says "is working on"
_NOT_BUILDS = frozenset(("checkout", "reset", "kernel_new", "import_binary"))


def work_of(op: str, body=None) -> Optional[dict]:
    """What the page calls ``op``, from the op table itself; None for a read or a poll, which is
    not work (the table marks it hermetic for this request). A run or a capture is
    ``{"verb": ...}``, its UI verb (``ui_verbs``; a run with a bench is a timed run, ``time``). A
    build, its upgrade and a rebuild are ``{"build": True}``; any other work (a checkout, a reset,
    a new kernel, an edit of a plan) is ``{}``."""
    from .exptree import TREE_OPS
    from .op_table import _OPERATIONS, _op_is_hermetic
    body = body if isinstance(body, dict) else {}
    o = _OPERATIONS.get(op)
    if o is None or _op_is_hermetic(op, body):
        return None
    if o.ui_verbs:
        timed = "time" in o.ui_verbs and bool(body.get("bench"))
        return {"verb": "time" if timed else o.ui_verbs[0]}
    builds = (op in TREE_OPS and op not in _NOT_BUILDS) or op.endswith("_upgrade") or op == "rebuild"
    return {"build": True} if builds else {}


# Work a person's own serve does for them by itself, which their page already shows in its own words: the install
# of a new person's starting kernels (personal_backend.py dispatches tutorial_offer as the person, and app_nav.js
# awaitStartingKernel says "Your starting kernels are being built"). Kept, it read "an agent is working on a kernel"
# to a new person who has no agent. An agent's own call of the op is an agent's work, and stays.
SERVE_OWN = frozenset(("tutorial_offer",))


class Feed:
    """The serve's per-person running work and newest ids, and their long poll."""

    def __init__(self):
        self._cond = threading.Condition()
        self._waiters = 0
        # person -> {"seq": that person's own count of changes, "running": OrderedDict[key -> entry],
        #            "latest": OrderedDict[name -> {"version_id", "runs"}]}; one person's numbers say
        #            nothing of another's work
        self._people: "OrderedDict[str, dict]" = OrderedDict()

    def _of(self, who: str) -> dict:
        p = self._people.get(who)
        if p is None:
            p = self._people[who] = {"seq": 0, "running": OrderedDict(), "latest": OrderedDict()}
            while len(self._people) > MAX_PEOPLE:
                self._people.popitem(last=False)
        self._people.move_to_end(who)
        return p

    def started(self, op: str, body, *, actor: str, browser: bool = False,
                public: bool = False) -> Optional[dict]:
        """Record the start of an admitted op -> the handle ``ended`` takes, or None (not kept)."""
        work = work_of(op, body)
        who = person(actor, public)
        serve_own = op in SERVE_OWN and not str(actor or "").startswith("agent:")
        if browser or serve_own or work is None or who is None:
            return None
        entry = dict(work, op=op, actor=_plain(actor) or "unknown", t=round(time.time(), 3))
        name = _plain(body.get("name")) if isinstance(body, dict) else None
        if name:
            entry["name"] = name
        with self._cond:
            p = self._of(who)
            p["seq"] += 1
            key = p["seq"]                    # the change's own number names the op
            p["running"][key] = entry
            while len(p["running"]) > MAX_RUNNING:
                p["running"].popitem(last=False)
            self._cond.notify_all()
        return {"key": key, "who": who, "entry": entry}

    def ended(self, handle: Optional[dict], code: int, payload) -> None:
        """Record the answer of the op ``handle`` started: it stops running, a good build's version id
        becomes its kernel's newest, and a good run or capture counts one more run. Never raises."""
        if not handle:
            return
        try:
            entry = handle["entry"]
            good = isinstance(payload, dict) and payload.get("ok") is True and 200 <= code < 300
            # a run's reply names the version it ran, which is no new version
            vid = _plain(payload.get("version_id")) if good and not entry.get("verb") else None
            ran = good and bool(entry.get("verb"))
            name = (_plain(payload.get("name")) if isinstance(payload, dict) else None) or entry.get("name")
            with self._cond:
                p = self._of(handle["who"])
                p["running"].pop(handle["key"], None)
                if name and (vid or ran):
                    ids = p["latest"].pop(name, {})
                    if vid:
                        ids["version_id"] = vid
                    if ran:
                        ids["runs"] = ids.get("runs", 0) + 1
                    p["latest"][name] = ids
                    while len(p["latest"]) > MAX_KERNELS:
                        p["latest"].popitem(last=False)
                p["seq"] += 1
                self._cond.notify_all()
        except Exception:                      # noqa: BLE001 — the feed never fails an op
            pass

    def snapshot(self, reader: Optional[str], since: Optional[int], wait: float = 0.0,
                 gone: Optional[Callable[[], bool]] = None) -> dict:
        """``reader``'s running work and newest ids, held up to ``wait`` s (MAX_WAIT_S at most) until
        they change after the reader's own cursor ``since`` (none: at once). A cursor past the
        reader's count (an older boot's) answers at once too. ``gone`` says the serve is closing,
        which ends the hold at once."""
        out = {"ok": True, "now": round(time.time(), 3)}
        if reader is None:
            return dict(out, seq=0, for_you=False, running=[], latest={})
        wait = max(0.0, min(float(wait or 0.0), MAX_WAIT_S)) if since is not None else 0.0
        deadline = time.monotonic() + wait
        with self._cond:
            p = self._people.get(reader)
            if since is not None and since > (p["seq"] if p else 0):
                wait = 0.0
            waiting = wait > 0 and self._waiters < MAX_WAITERS
            if waiting:
                self._waiters += 1
            try:
                while waiting:
                    p = self._people.get(reader)
                    left = deadline - time.monotonic()
                    if (p and p["seq"] > since) or left <= 0 or (gone is not None and gone()):
                        break
                    # a closing serve wakes no condition, so a hold that can tell checks each second
                    self._cond.wait(left if gone is None else min(left, 1.0))
            finally:
                if waiting:
                    self._waiters -= 1
            p = self._people.get(reader) or {"seq": 0, "running": {}, "latest": {}}
            out.update(seq=p["seq"],
                       running=[dict(e, key=k) for k, e in p["running"].items()],
                       latest={n: dict(ids) for n, ids in p["latest"].items()})
            if wait > 0 and not waiting:
                out.update(busy=True, retry_ms=BUSY_RETRY_MS)
            return out


def feed_of(srv) -> Optional[Feed]:
    feed = getattr(srv, "activity", None)
    return feed if isinstance(feed, Feed) else None


def started(srv, op: str, body, request) -> Optional[dict]:
    """dispatch.py's hook after admission. Never raises."""
    try:
        feed = feed_of(srv)
        if feed is None:
            return None
        return feed.started(op, body, actor=getattr(request, "actor", "unknown"),
                            browser=bool(getattr(request, "browser", False)),
                            public=bool(getattr(srv, "public", False)))
    except Exception:                          # noqa: BLE001
        return None


def ended(srv, handle, code: int, payload) -> None:
    feed = feed_of(srv)
    if feed is not None:
        feed.ended(handle, code, payload)
