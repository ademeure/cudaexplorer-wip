"""A concurrent shadow-tree reader must be proven stopped before the tree is rewritten or
removed: bounded joins, a confirmed kill, and a cap on abandoned join watchdogs."""
from __future__ import annotations

import os
import threading
import warnings
from typing import Dict, Optional


# how long a shadow-tree write waits for a concurrent reader before killing it: the reader
# is a real compile, so this only guards against a wedged tool
SHADOW_READER_JOIN_TIMEOUT_S = float(os.environ.get("KSCOPE_SHADOW_READER_TIMEOUT_S", "900"))


class ShadowReaderError(RuntimeError):
    """A concurrent shadow-tree reader could not be PROVEN finished."""


# slack past the reader's own timeout before we stop believing it
SHADOW_READER_JOIN_GRACE_S = float(os.environ.get("KSCOPE_SHADOW_READER_GRACE_S", "5"))


# how many abandoned join watchdogs may exist, so a long-lived serve cannot accumulate them
SHADOW_READER_WATCHDOG_MAX = int(os.environ.get("KSCOPE_SHADOW_WATCHDOG_MAX", "16"))

_watchdog_lock = threading.Lock()
_watchdog_live = 0


def _live_watchdogs() -> int:
    """Join watchdogs started and not yet returned (the leak, measured)."""
    with _watchdog_lock:
        return _watchdog_live


def _watchdog_admit() -> bool:
    global _watchdog_live
    with _watchdog_lock:
        if _watchdog_live >= SHADOW_READER_WATCHDOG_MAX:
            return False
        _watchdog_live += 1
        return True


def _watchdog_release() -> None:
    global _watchdog_live
    with _watchdog_lock:
        _watchdog_live -= 1


def _bounded_join(job, timeout: float):
    """Return (finished, exception) without waiting beyond the admitted timeout.
    A watchdog bounds readers that ignore timeout arguments; capacity refusal
    cannot count as termination evidence."""
    box: Dict[str, object] = {}
    try:
        cell = {"join": job.join}
    except AttributeError as exc:
        return False, exc         # no join() at all: unproven, same as a raise

    def _run():
        try:
            fn = cell.pop("join", None)
            if fn is None:
                return            # we gave up before this thread even started
            try:
                try:
                    box["done"] = bool(fn(timeout=timeout))
                except TypeError:
                    # a join() without a timeout: honour its boolean
                    box["done"] = bool(fn())
            except BaseException as exc:
                box["exc"] = exc
            finally:
                del fn            # a late return still releases the reader
        finally:
            _watchdog_release()
    if not _watchdog_admit():
        cell.clear()
        warnings.warn(
            "kernelscope: %d shadow-reader join watchdogs are already stuck "
            "(KSCOPE_SHADOW_WATCHDOG_MAX=%d) — refusing to start another and "
            "treating this reader as unfinished, which sends it to the kill "
            "path.  Something is wedging compiles: they are not coming back."
            % (_live_watchdogs(), SHADOW_READER_WATCHDOG_MAX),
            RuntimeWarning, stacklevel=2)
        return False, None
    t = threading.Thread(target=_run, daemon=True, name="kscope-shadow-reader-join")
    try:
        t.start()
    except BaseException:
        # the body never ran: give the admission back
        _watchdog_release()
        cell.clear()
        raise
    t.join(timeout + SHADOW_READER_JOIN_GRACE_S)
    if t.is_alive():
        # outlived our deadline: unfinished; clearing the cell keeps a late thread off it
        cell.clear()
        return False, None
    return bool(box.get("done", False)), box.get("exc")


def prove_reader_terminated(job, timeout: Optional[float] = None) -> bool:
    """Return only after the reader is proven stopped, or raise ShadowReaderError.
    Join/cancel answers must provide actual evidence; silence, timeout or an
    unreadable process state cannot authorize rewriting the shadow tree."""
    if job is None:
        return True
    if timeout is None:
        timeout = SHADOW_READER_JOIN_TIMEOUT_S
    done, join_exc = _bounded_join(job, timeout)
    if done and join_exc is None:
        confirm = getattr(job, "confirm_no_survivors", None)
        if confirm is not None:
            confirm()             # raises unless the sweep COMPLETED and was
        return True               # empty; never downgraded to a False here
    # the join proved nothing: escalate to a kill and confirm it
    cancel = getattr(job, "cancel", None)
    cancel_exc = None
    confirmed = False
    if cancel is not None:
        try:
            confirmed = bool(cancel())
        except ShadowReaderError:
            raise                      # already the right error, said better
        except BaseException as exc:
            cancel_exc = exc
    if confirmed:
        return False
    why = ("join() raised %r" % (join_exc,) if join_exc is not None
           else "the reader did not finish within %ss" % timeout)
    if cancel is None:
        why += " and the reader exposes no cancel()"
    elif cancel_exc is not None:
        why += " and cancel() raised %r" % (cancel_exc,)
    else:
        why += " and cancel() did not confirm termination"
    raise ShadowReaderError(
        "the concurrent shadow-tree reader could not be proven finished: "
        + why + " — refusing to touch the shadow tree with a possibly-live "
        "compile reading it") from (join_exc or cancel_exc)


class _ShadowReaderGuard:
    """Own concurrent reader validity through shadow reemission and cleanup.
    Join/prove termination before mutation; abort exceptional exits and invalidate
    partial output. Unknown lifetime raises rather than racing a live reader."""

    def __init__(self, on_shadow_ready=None):
        self._factory = on_shadow_ready
        self._job = None
        self._started = False
        self._lock = threading.RLock()
        self.valid = True

    def started(self, shadow_main: str) -> None:
        """The tree now exists on disk: hand it to the reader (once)."""
        with self._lock:
            if self._factory is None or self._started:
                return
            self._started = True
            try:
                self._job = self._factory(shadow_main)
            except Exception:
                self._job = None

    def quiesce(self, timeout: Optional[float] = None) -> None:
        """Block until nothing is reading the shadow tree.  May raise."""
        with self._lock:
            job = self._job
            if job is None:
                return
            finished = prove_reader_terminated(job, timeout=timeout)
            # only now: if the line above raised, a later abort() retries the kill
            self._job = None
            if not finished:
                # killed mid-read: its output is void, not an empty pane
                self.valid = False

    def superseded(self, timeout: Optional[float] = None) -> None:
        with self._lock:
            self.quiesce(timeout=timeout)
            if self._started:
                self.valid = False

    def abort(self, original: Optional[BaseException] = None) -> None:
        """Exceptional exit: nobody downstream will ever join this reader."""
        try:
            self.superseded(timeout=0.5)
        except BaseException as cleanup:
            if original is not None and cleanup is not original:
                raise cleanup from original
            raise
