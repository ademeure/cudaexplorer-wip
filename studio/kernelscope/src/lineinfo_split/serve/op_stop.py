"""A lane worker's cooperative stop of the op it runs (docs/CONCURRENCY.md "/api/cancel").

The worker registers every op it runs here under the op's nonce (op_worker.run_op_here), and its
control channel's ``{"stop_op": nonce, "grace": s}`` asks that op to stop. The serve asks only a
job :func:`op_stops` names, and marks its config (``cfg.op_stops``), so only such an op gets its
handle from :func:`of`. It looks at the handle at its checkpoints, and the builds it starts take
it as their cancel, so a stop kills their compilers by process group. An op that never looks runs
on, and the canceller kills the worker once the grace is over, as it would without this.

The handle's :meth:`OpStop.commit` is the op's last checkpoint: from it the op answers its own
result, and a stop asked after it changes nothing, unless the op takes the commit back with
nothing written (:meth:`OpStop.reopen`), when that stop applies. Before it, a stop wins, and the
op answers ``stage: "cancelled"``. Work a stop cannot take back (an early GPU run already
dispatched) makes the op refuse a stop while it runs, so the canceller kills the worker at once.
A stopped op that cannot show its build's helpers ended says so (:meth:`OpStop.cannot_stop`), and
the stop's answer reads ``running``, so the canceller kills the worker and its session sweep takes
what is left.
"""
from __future__ import annotations

import collections
import contextlib
import threading
from rsi_core import forksafe
import time
from typing import Callable, Dict, List, Optional

# what the op-side stop says it did, read by ask()
ASKED, COMMITTED, BUSY = "asked", "committed", "busy"

# Nonces remembered after their op ended, and stops asked before their op began. Both only
# need to cover the few ms a job spends in the pipe and the reply on its way back.
_KEEP = 64


class OpStop:
    """One op's stop: what the control channel sets, and what the op's checkpoints and tool waits
    read. ``is_set`` is the cancel callable its tools poll."""

    def __init__(self, nonce: str, armed: bool = False):
        self.nonce = nonce
        self.armed = armed                   # the op looks at this stop (cfg.op_stops)
        self._lock = threading.Lock()
        self._asked = threading.Event()
        self._committed = False
        self._late = False                   # a stop came after the commit (see reopen)
        self._hooks: List[Callable[[], None]] = []
        self._busy: List[Callable[[], bool]] = []
        self.stopped = False                 # the op answered because of the stop
        self.stuck: Optional[str] = None     # what of the stopped build would not end
        self.said: Optional[str] = None      # the last answer an ask gave: running, finished...
        self.ended = threading.Event()       # the op has returned
        self.settled = threading.Event()     # the op returned, or said it cannot stop

    def is_set(self) -> bool:
        return self._asked.is_set()

    def request(self) -> str:
        """Ask the op to stop -> ASKED, COMMITTED (it answers its own result from here) or BUSY
        (it runs work a stop cannot take back, so it was not asked)."""
        with self._lock:
            if self._committed:
                self._late = True
                return COMMITTED
            if not self._asked.is_set():
                if any(_holds(b) for b in self._busy):
                    return BUSY
                self._asked.set()
            hooks, self._hooks = self._hooks, []
        for fn in hooks:
            _quietly(fn)
        return ASKED

    def on_stop(self, fn: Callable[[], None]) -> None:
        """Call ``fn`` (the cancel of a build the op started) when a stop is asked, at once when
        one already was, and never once the op committed."""
        with self._lock:
            if self._committed:
                return
            if not self._asked.is_set():
                self._hooks.append(fn)
                return
        _quietly(fn)

    def hold_off(self, start: Callable[[], None], busy: Callable[[], bool]) -> bool:
        """Run ``start`` (work a stop cannot take back) unless a stop was asked first -> whether
        it ran. While ``busy()`` holds afterwards, a stop is refused. Under the lock, so a stop
        and the start never cross."""
        with self._lock:
            if self._asked.is_set():
                return False
            start()
            self._busy.append(busy)
            return True

    def commit(self) -> bool:
        """The op's last checkpoint -> True: it answers its own result, and a later stop changes
        nothing. False: a stop came first, and the op answers cancelled."""
        with self._lock:
            if self._asked.is_set():
                return False
            self._committed = True
            self._hooks = []
            return True

    def reopen(self) -> bool:
        """Take the commit back: the op committed to a result it then could not publish, having
        written nothing (a memo replay that declined), and builds instead -> True: carry on.
        False: a stop came after the commit, it applies now, and the op answers cancelled."""
        with self._lock:
            self._committed = False
            if self._late:
                self._asked.set()
            return not self._asked.is_set()

    def cannot_stop(self, what: str) -> bool:
        """The stop reached the op, but ``what`` of its build would not end: the stop's answer
        reads ``running`` from now, so the canceller kills the worker (op_stop.ask) -> whether a
        canceller acts on that: an ask is waiting for this op now, or the last one said
        ``running``. After a ``finished`` (a stop the op took back with :meth:`reopen`) none does:
        the canceller waits for the op's own answer instead."""
        self.stuck = what
        self.settled.set()
        with _COND:
            return _ASKING.get(self.nonce, 0) > 0 or self.said == "running"


def _holds(busy: Callable[[], bool]) -> bool:
    try:
        return bool(busy())
    except Exception:
        return True                          # cannot tell: refuse, and the kill decides


def _quietly(fn: Callable[[], None]) -> None:
    with contextlib.suppress(Exception):
        fn()


_COND = forksafe.fresh(threading.Condition())
_LIVE: Dict[str, OpStop] = {}
_ENDED: "collections.OrderedDict[str, bool]" = collections.OrderedDict()
_EARLY: "collections.OrderedDict[str, None]" = collections.OrderedDict()
_ASKING: Dict[str, int] = {}                 # asks in progress, by nonce (OpStop.cannot_stop)


def _trim(d: "collections.OrderedDict") -> None:
    while len(d) > _KEEP:
        d.popitem(last=False)


def begin(nonce, armed: bool = False) -> Optional[OpStop]:
    """Register the op this process is about to run; None without a nonce (a direct call).
    ``armed``: the serve marked it as a job that looks at its stop (``cfg.op_stops``)."""
    if not isinstance(nonce, str) or not nonce:
        return None
    stop = OpStop(nonce, armed=bool(armed))
    with _COND:
        _LIVE[nonce] = stop
        early = nonce in _EARLY
        _EARLY.pop(nonce, None)
        _COND.notify_all()
    if early:
        stop.request()                       # its stop came before it did
    return stop


def end(stop: Optional[OpStop]) -> None:
    if stop is None:
        return
    with _COND:
        if _LIVE.get(stop.nonce) is stop:
            del _LIVE[stop.nonce]
        _ENDED[stop.nonce] = stop.stopped
        _trim(_ENDED)
        stop.ended.set()
        stop.settled.set()
        _COND.notify_all()


def of(cfg) -> Optional[OpStop]:
    """The running op's own handle, by its config's nonce, when the serve marked the op as one
    that looks at its stop; None otherwise (outside a worker, or any other op)."""
    nonce = getattr(cfg, "op_nonce", None)
    if not isinstance(nonce, str) or not nonce:
        return None
    with _COND:
        stop = _LIVE.get(nonce)
    return stop if stop is not None and stop.armed else None


def asked(stop: Optional[OpStop]) -> bool:
    return stop is not None and stop.is_set()


def ask(nonce: str, grace: float) -> dict:
    """The control channel's stop of op ``nonce`` -> ``{"stopped", "jobs", "finished",
    "running"}``, the shape of a phase-B stop's answer: ``stopped`` once the op returned because
    of it, ``finished`` when it answers its own result (it ended first, or had committed),
    ``running`` when it did not return within ``grace``, refused the stop or cannot show its
    build ended (:meth:`OpStop.cannot_stop`), and ``jobs: 0`` when no op of that nonce began
    within ``grace``."""
    with _COND:
        _ASKING[nonce] = _ASKING.get(nonce, 0) + 1
    out: Optional[dict] = None
    try:
        out = _ask(nonce, grace)
        return out
    finally:
        with _COND:
            left = _ASKING.pop(nonce, 1) - 1
            if left > 0:
                _ASKING[nonce] = left
            stop = _LIVE.get(nonce)
            said = _said_of(out)
            if stop is not None and said is not None:
                stop.said = said


def _said_of(out: Optional[dict]) -> Optional[str]:
    """One word for an ask's answer: running, stopped, finished, or None (no op, or none)."""
    if not out or not out.get("jobs"):
        return None
    return "running" if out["running"] else ("stopped" if out["stopped"] else "finished")


def _ask(nonce: str, grace: float) -> dict:
    out = {"stopped": False, "jobs": 0, "finished": 0, "running": 0}
    deadline = time.monotonic() + max(0.0, grace)
    with _COND:
        stop = _LIVE.get(nonce)
        if stop is None and nonce not in _ENDED:
            # the job may still be in the pipe: its op begins asked
            _EARLY[nonce] = None
            _trim(_EARLY)
            _COND.wait_for(lambda: nonce in _LIVE or nonce in _ENDED,
                           max(0.0, deadline - time.monotonic()))
            stop = _LIVE.get(nonce)
        if stop is None:
            if nonce in _ENDED:
                # it began asked and is already over, or it answered before the stop
                out.update(jobs=1, **({"stopped": True} if _ENDED[nonce] else {"finished": 1}))
            return out
    out["jobs"] = 1
    said = stop.request()
    if said == COMMITTED:
        out["finished"] = 1
        return out
    if said == BUSY:
        out["running"] = 1
        return out
    if not stop.settled.wait(max(0.0, deadline - time.monotonic())) or stop.stuck:
        out["running"] = 1
    elif stop.stopped:
        out["stopped"] = True
    else:
        out["finished"] = 1
    return out


def op_stops(op_name: str, body) -> bool:
    """Whether a job of ``op_name`` with ``body`` looks at its stop: a phased recompile, whose
    build checks it from its build lock to its phase-A reply (serve/recompile.py)."""
    return op_name == "recompile" and isinstance(body, dict) and bool(body.get("phased"))
