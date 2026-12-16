"""The inline-SASS deferred tail's primitives: patch generations, pipeline join events and the
idle gate. What the tail runs lives in inline_sass_apply; consumers join it here, by its patch or,
through the bytes it checks, by those bytes (:func:`checks_of`).
"""
from __future__ import annotations

import contextlib
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from rsi_core import forksafe


# Per-artifact patch generation in this process: the deferred pipeline checks its generation before
# each expensive step, so a superseded one records its state instead of burning a redump.
_PATCH_GEN: dict = forksafe.fresh({})
_PATCH_GEN_LOCK = forksafe.fresh(threading.Lock())


def bump_patch_generation(data_dir: str, name: str) -> int:
    key = (os.path.abspath(data_dir), name)
    with _PATCH_GEN_LOCK:
        _PATCH_GEN[key] = _PATCH_GEN.get(key, 0) + 1
        return _PATCH_GEN[key]


def patch_generation(data_dir: str, name: str) -> int:
    with _PATCH_GEN_LOCK:
        return _PATCH_GEN.get((os.path.abspath(data_dir), name), 0)


@dataclass(frozen=True)
class _PipelineEvents:
    sha256: str                                                         # the bytes its check judges
    snapshot: threading.Event = field(default_factory=threading.Event)  # version written (or failed)
    verdict: threading.Event = field(default_factory=threading.Event)   # verification landed
    analysis: threading.Event = field(default_factory=threading.Event)  # tables published in-process


# A continuous family lease excludes delete/recreate until every deferred half finishes.
# Data-root ownership also keeps independent stores' equally named patches apart.
_PIPELINES: dict = forksafe.fresh({})
_PIPELINES_LOCK = forksafe.fresh(threading.Lock())


def _key(data_dir: str, name: str, pid) -> tuple:
    return (os.path.abspath(data_dir), name, str(pid))


def arm_pipeline(data_dir: str, name: str, pid, sha256: str) -> None:
    """Arm the already-leased patch's join events; ``sha256`` names the bytes its check judges."""
    with _PIPELINES_LOCK:
        _PIPELINES[_key(data_dir, name, pid)] = _PipelineEvents(str(sha256).lower())


def checks_of(data_dir: str, sha256) -> list:
    """``[(kernel, patch id)]`` of the checks of the bytes ``sha256`` names still running in this
    process, newest patch first: the run gate joins them by the bytes, whichever patch, version or
    kernel names those bytes (serve/patches.py:_judged)."""
    root, sha = os.path.abspath(data_dir), str(sha256 or "").lower()
    with _PIPELINES_LOCK:
        found = [(name, pid) for (r, name, pid), events in _PIPELINES.items()
                 if r == root and events.sha256 == sha]
    return sorted(found, key=lambda check: int(check[1]) if check[1].isdigit() else -1, reverse=True)


def _pipeline(data_dir: str, name: str, pid):
    with _PIPELINES_LOCK:
        return _PIPELINES.get(_key(data_dir, name, pid))


def finish_analysis(data_dir: str, name: str, pid) -> None:
    events = _pipeline(data_dir, name, pid)
    if events is not None:
        events.analysis.set()


def finish_snapshot(data_dir: str, name: str, pid) -> None:
    events = _pipeline(data_dir, name, pid)
    if events is not None:
        # no analysis can follow a settled snapshot half: wake both
        events.analysis.set()
        events.snapshot.set()


def finish_pipeline(data_dir: str, name: str, pid) -> None:
    with _PIPELINES_LOCK:
        events = _PIPELINES.pop(_key(data_dir, name, pid), None)
    if events is not None:
        for ev in (events.snapshot, events.verdict, events.analysis):
            ev.set()


def _wait_pipeline(name: str, patch_id, milestone: Callable[[_PipelineEvents], threading.Event],
                   timeout: float, data_dir: str) -> bool:
    if not name or patch_id is None:
        return True
    from . import items
    try:
        with items.family.ensure(data_dir, name, what="join inline-SASS pipeline"):
            if not items.heads.alive(data_dir, name):
                return True
            _kick_bg(data_dir, name, patch_id)
            events = _pipeline(data_dir, name, patch_id)
            return True if events is None else milestone(events).wait(timeout)
    except items.ItemError:
        return True


def wait_version_snapshot(name: str, patch_id, timeout: float = 20.0, *, data_dir: str) -> bool:
    """Join one patch's deferred version snapshot; False only on a timeout.

    It only joins the pipeline: the caller re-reads the patch record either way.
    """
    return _wait_pipeline(name, patch_id, lambda ev: ev.snapshot, timeout, data_dir)


def wait_patch_verification(name: str, patch_id, timeout: float = 60.0, *, data_dir: str) -> bool:
    """Join one patch's whole deferred pipeline; the caller re-reads the verdict."""
    return _wait_pipeline(name, patch_id, lambda ev: ev.verdict, timeout, data_dir)


def wait_snapshot_analysis(name: str, patch_id, timeout: float = 20.0, *, data_dir: str) -> bool:
    """Join the pipeline up to the in-process table publication, before the catalog write."""
    return _wait_pipeline(name, patch_id, lambda ev: ev.analysis, timeout, data_dir)


# The background tail (verification, then the mode-diff stamp) starts after a short idle grace, on
# a joiner's kick, or at a cap: started with the reply it fought the next patch's bind for the GIL
# (7 ms idle against ~850 ms under a tail). The version snapshot is not gated: the latency
# recompute the UI fires after every patch waits for it.
_BG_GRACE_S = float(os.environ.get("KSCOPE_BG_IDLE_GRACE_S", "0.25"))
_BG_CAP_S = 10.0
_BG_KICKS: dict = forksafe.fresh({})
_BG_KICKS_LOCK = forksafe.fresh(threading.Lock())
# "active", the ops in flight in this process, and "last_end", when the last one ended (none in a
# forked child), guarded by _OPS_LOCK
_OPS: dict = forksafe.fresh({})
_OPS_LOCK = forksafe.fresh(threading.Lock())


def idle_grace_s() -> float:
    """How long the tail waits for the lane to idle; 0 runs it at once."""
    return _BG_GRACE_S


def wait_idle(timeout: float) -> bool:
    """Wait until no op runs in this process and the last one ended the idle grace ago -> True,
    or False once ``timeout`` passes first. A kicked tail waits here before its optional work."""
    deadline = time.monotonic() + timeout
    while True:
        with _OPS_LOCK:
            idle = (_OPS.get("active", 0) == 0
                    and time.monotonic() - _OPS.get("last_end", 0.0) >= _BG_GRACE_S)
        if idle:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


@contextlib.contextmanager
def op_bracket():
    """Mark one op in flight, so a deferred tail waits for the lane to idle."""
    with _OPS_LOCK:
        _OPS["active"] = _OPS.get("active", 0) + 1
    try:
        yield
    finally:
        with _OPS_LOCK:
            _OPS["active"] -= 1
            _OPS["last_end"] = time.monotonic()


def _kick_bg(data_dir: str, name: str, pid) -> None:
    with _BG_KICKS_LOCK:
        ev = _BG_KICKS.get(_key(data_dir, name, pid))
    if ev is not None:
        ev.set()


def start_when_idle(name: str, pid, target: Callable[[bool], None], *, data_dir: str,
                    ended: Optional[Callable[[], None]] = None) -> None:
    """Run the continuously leased target after idle grace or a joining reader's kick. ``ended`` runs as the
    thread ends, whatever it raised, even where the family lease's wrapper raised before the target ran."""
    from . import items
    with items.family.ensure(data_dir, name, what='schedule inline-SASS tail'):
        target = items.heads.carried(target, what='inline-SASS idle tail')
    kick = threading.Event()
    key = _key(data_dir, name, pid)
    with _BG_KICKS_LOCK:
        _BG_KICKS[key] = kick

    def _gate_then_run() -> None:
        try:
            _wait_then_run()
        finally:
            if ended is not None:
                ended()

    def _wait_then_run() -> None:
        woke_idle = True
        try:
            if _BG_GRACE_S > 0:
                deadline = time.monotonic() + _BG_CAP_S
                while not kick.is_set():
                    with _OPS_LOCK:
                        active = _OPS.get("active", 0) > 0
                        quiet = time.monotonic() - _OPS.get("last_end", 0.0) >= _BG_GRACE_S
                    # the cap bounds the wait only between ops, never into a running one
                    if not active and (quiet or time.monotonic() >= deadline):
                        break
                    kick.wait(0.05)
                woke_idle = not kick.is_set()
        finally:
            with _BG_KICKS_LOCK:
                _BG_KICKS.pop(key, None)
        target(woke_idle)

    try:
        threading.Thread(target=_gate_then_run, daemon=True, name=f"inline-sass-bgtail-{name}-p{pid}").start()
    except BaseException:
        with _BG_KICKS_LOCK:      # no gate will ever pop it
            _BG_KICKS.pop(key, None)
        raise


def forget(data_dir, kernels):
    """Retire completed control records while the deleted families are exclusive."""
    data_dir, kernels = os.path.abspath(data_dir), set(kernels)
    with _PATCH_GEN_LOCK:
        for key in list(_PATCH_GEN):
            if key[0] == data_dir and key[1] in kernels:
                _PATCH_GEN.pop(key, None)
    with _PIPELINES_LOCK:
        events = [_PIPELINES.pop(key) for key in list(_PIPELINES)
                  if key[0] == data_dir and key[1] in kernels]
    for record in events:
        for event in (record.snapshot, record.analysis, record.verdict):
            event.set()
    with _BG_KICKS_LOCK:
        for key in list(_BG_KICKS):
            if key[0] == data_dir and key[1] in kernels:
                _BG_KICKS.pop(key).set()


def _forget_idle(data_dir):
    from .items import family
    with _PATCH_GEN_LOCK:
        keys = list(_PATCH_GEN)
    scopes = {}
    for root, kernel in keys:
        if (data_dir is None or root == data_dir) and not family.held_in_process(root, kernel):
            scopes.setdefault(root, set()).add(kernel)
    for root, kernels in scopes.items():
        forget(root, kernels)


from . import items as _items
_items.on_forget_scope(_forget_idle)
