"""Optional request-local deadline, shared across nested host and MCP work.

CPU work checks at phase boundaries. Process owners still provide the hard
backstop; this module neither interrupts Python nor cancels shared requests.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import math
import os
import signal
import subprocess
import threading
import time


# Failures that say nothing about the work itself: a tool that failed, timed out, could not be
# started or was killed by a signal (run, below), a resident worker that crashed, a batch that
# died or ran part of its steps, an audit that could not run, the box's own failures where a
# fallback catches them (transient_if_box). Each is noted in the list of every
# noting_transient() block it happens in, nested ones too, which the threads a build starts share
# (they run in a copy of its context); a forked planner child ships its notes back with its
# answer (ktime/driver/forks.py). A build that carried on past one (the single copy, the late
# wait off, a modelled duration control, another plan) is not the build a healthy retry makes, so
# the ktime build memo keeps none (ktime/memo.py, store's ``transient``).
_TRANSIENT: ContextVar = ContextVar("transient_failures", default=())


@contextmanager
def noting_transient():
    """Within the block, :func:`transient` notes each failure in the list this yields."""
    seen: list = []
    token = _TRANSIENT.set(_TRANSIENT.get() + (seen,))
    try:
        yield seen
    finally:
        _TRANSIENT.reset(token)


def transient(exc):
    """Note ``exc``, a failure that says nothing about the work, and hand it back to raise."""
    note = f"{type(exc).__name__}: {str(exc)[:200]}"
    for seen in _TRANSIENT.get():
        seen.append(note)
    return exc


# The box's failures, not verdicts on the kernel: memory, a file or process call, a timeout. A
# missing file is one too: a cleaner or a crashed step can take a file the build made, and its
# class does not say otherwise. A tool that is not installed looks the same, but
# no caller carries on past one, so noting it changes nothing that is kept.
BOX_FAILURES = (MemoryError, OSError, subprocess.TimeoutExpired)


def transient_if_box(exc):
    """``exc``, noted by :func:`transient` when it is one of the box's failures. For a fallback
    that catches every exception: its other exceptions are the same for the same input."""
    if isinstance(exc, BOX_FAILURES):
        transient(exc)
    return exc


def _ended(result):
    """``result``, noted when a signal killed its tool (the kernel's OOM killer, a reaper): what
    such a tool printed says nothing about its input."""
    if result.returncode < 0:
        name = os.path.basename(str(result.args[0] if isinstance(result.args, (list, tuple))
                                    else result.args))
        transient(RuntimeError(f"{name} was killed by signal {-result.returncode}"))
    return result


class ToolFailure(RuntimeError):
    code = "ktime_tool_failed"
    detail = None

    def __init__(self, *args):
        super().__init__(*args)
        transient(self)     # every tool failure and timeout, the deadline's too


class ToolTimeout(ToolFailure, TimeoutError):
    code = "ktime_tool_timeout"


class BudgetExpired(ToolTimeout):
    code = "ktime_deadline"

    def __init__(self):
        super().__init__("the total ktime budget expired; no further build or GPU work was started")


_STATE = ContextVar("operation_budget", default=(None, False, None))


def after(seconds):
    if seconds is None:
        return None
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise ValueError("total_timeout must be a finite positive number of seconds")
    try:
        valid = math.isfinite(seconds) and seconds > 0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("total_timeout must be a finite positive number of seconds")
    return time.monotonic() + seconds


def current():
    return _STATE.get()[0]


def left(limit=None):
    end = current()
    if end is None:
        return limit
    remaining = end - time.monotonic()
    if remaining <= 0:
        raise BudgetExpired()
    return remaining if limit is None else min(limit, remaining)


@contextmanager
def scope(deadline=None, *, group_owned=False, isolated=False):
    """``isolated``: the block's tools start their own process group (reaped
    whole on a deadline) and record no cleanup for the outer owner, whatever
    the outer scope owns: a caller's own budget stop (ktime {check: true}'s
    planner slice) must not retire the op's worker. The deadline still
    never exceeds the outer one."""
    inherited = current()
    if deadline is not None:
        try:
            valid = (not isinstance(deadline, bool)
                     and isinstance(deadline, (int, float)) and math.isfinite(deadline))
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError("deadline must be a finite absolute monotonic time")
    end = inherited if deadline is None else deadline if inherited is None else min(inherited, deadline)
    cleanup = _STATE.get()[2]
    if isolated:
        token = _STATE.set((end, False, []))
    else:
        token = _STATE.set((end, group_owned or _STATE.get()[1],
                            cleanup if cleanup is not None else []))
    try:
        left()
        yield
    finally:
        _STATE.reset(token)


def needs_cleanup():
    return bool(_STATE.get()[2])


def bounded(fn):
    """Public library entry points accept an optional absolute deadline."""
    @wraps(fn)
    def call(*args, **kwargs):
        with scope(kwargs.get("deadline")):
            return fn(*args, **kwargs)
    return call


def sleep(seconds):
    time.sleep(left(seconds))
    left()


def run(cmd, *, timeout=None, cancel=None, on_spawn=None, **kwargs):
    """Clamp an owned tool wait; reap on timeout, cancellation or unwind. ``on_spawn(proc)``
    sees the started process before the wait. A tool killed by a signal, one that could not be
    started and one the plain path timed out are noted (:func:`transient`)."""
    timeout = left(timeout)
    if current() is None and cancel is None and on_spawn is None:
        try:
            return _ended(subprocess.run(cmd, timeout=timeout, **kwargs))
        except (OSError, subprocess.TimeoutExpired) as exc:
            transient_if_box(exc)
            raise
    if not hasattr(os, "killpg"):
        raise ToolFailure("ktime process-group deadlines require a POSIX host")
    data = kwargs.pop("input", None)
    capture = kwargs.pop("capture_output", False)
    if capture:
        kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if data is not None:
        kwargs["stdin"] = subprocess.PIPE
    # SDK/HTTP already own a hard group backstop. Do not escape it.
    own_group = not _STATE.get()[1]
    # Its own process group, which a timeout or cancel kills, inside the caller's session, which
    # the serve's kill of an op worker sweeps. A new session escaped that sweep, so nvcc, cicc and
    # ptxas outlived their killed worker.
    try:
        proc = subprocess.Popen(cmd, process_group=0 if own_group else None, **kwargs)
    except OSError as exc:      # the box could not start it (EAGAIN, ENOMEM, EMFILE, a lost cwd)
        transient_if_box(exc)
        raise
    end = None if timeout is None else time.monotonic() + timeout
    cancelled = False
    try:
        if on_spawn is not None:
            on_spawn(proc)
        while True:
            remaining = None if end is None else max(0, end - time.monotonic())
            wait = remaining
            if cancel is not None:
                wait = .05 if remaining is None else min(.05, remaining)
            try:
                out, err = proc.communicate(data, timeout=wait)
                break
            except subprocess.TimeoutExpired:
                data = None  # communicate retains any unsent input itself
                cancelled = cancel is not None and cancel()
                if (not cancelled and cancel is not None
                        and (end is None or time.monotonic() < end)):
                    continue
                raise
    except BaseException as exc:
        if not own_group:
            _STATE.get()[2].append(True)
        # the guarded kills (rsi_core.pidreclaim): a group <= 1 (every
        # process) or this process's own is refused, never signalled
        from rsi_core import pidreclaim
        try:
            if own_group:
                pidreclaim.signal_group(proc.pid, signal.SIGKILL)
            else:
                # the outer operation owner reaps the whole group
                pidreclaim.signal_popen(proc, signal.SIGKILL)
        except ProcessLookupError:      # gone, or refused (SignalRefused)
            pass
        # Never decode the failed output again during cleanup.
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired as cleanup_error:
            if not cancelled:
                raise ToolFailure("ktime could not reap its killed tool within 2s") from cleanup_error
            # A cancel's caller has its answer elsewhere (a race it lost, or its own stop), so a
            # killed tool that a loaded kernel has not retired yet is reaped behind it instead of
            # failing the caller's build.
            threading.Thread(target=proc.wait, daemon=True, name="reap-cancelled-tool").start()
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
        if cancelled:
            return subprocess.CompletedProcess(cmd, -9, "", "[compile cancelled]")
        left()  # distinguish the total budget from a shorter tool timeout
        if isinstance(exc, subprocess.TimeoutExpired):
            raise ToolTimeout(f"ktime tool exceeded its {timeout:g}s stage budget") from exc
        if isinstance(exc, Exception):
            raise ToolFailure(f"ktime tool wait failed: {type(exc).__name__}: {exc}") from exc
        raise
    left()
    return _ended(subprocess.CompletedProcess(cmd, proc.returncode, out, err))
