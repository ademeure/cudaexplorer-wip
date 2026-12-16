"""Killed GPU workers that have not exited yet. Such a worker may still hold its context and a
running kernel, and a worker or a run started beside it would share the GPU with that kernel, so
every worker start and a run's first GPU work wait here until none lives, and are refused once
the oldest has lived _UNDEAD_REFUSE_S past its SIGKILL (code gpu_recovering). Torch-free, so a
server without torch (the Modal MCP router) answers gpu_queue, which reads the list."""
from __future__ import annotations

import contextlib
import subprocess
import threading
import time

from rsi_core import forksafe

from . import _progress
from ._worker_ipc import PREEMPT_EVENT, WorkerPreemptedError, WorkerStartError, _say, _start_error

#: Killed workers not yet seen to exit, each with the monotonic time of its SIGKILL. A session's
#: kill and a failed start's are noted at the kill; a pool's idle worker only once it outlives its
#: death wait (reap_killed_worker). undead_worker_ages_s prunes those poll() sees exited; one held by
#: a pidfd (_worker_spawn._LeftInGroup) closes it at the poll that sees it exit, the poll that drops it.
_UNDEAD: list = []
#: Those that outlived their death wait, whose alarm is armed: one alarm per worker (note_survivor).
_ALARMED: list = []
#: Guards both lists. Nothing is polled while it is held: a sanitizer's poll can note the worker it left on this
#: list (_worker_spawn._stop_its_group_before_reaping), and the lock is not reentrant. Free in a forked child, so a
#: child forked while another thread held it can still start a worker.
_UNDEAD_LOCK = forksafe.fresh(threading.Lock())

#: A run held back by a killed worker waits until that worker has lived this long past its SIGKILL,
#: and is refused from then on: within its watchdog plus 15 s the next run runs alone or is refused.
_UNDEAD_REFUSE_S = 15.0

#: A killed worker alive this long past its SIGKILL raises the operator's alarm (_alarm_if_alive).
_UNDEAD_ALARM_S = 60.0

#: What a run's gpu_queue row says it waits for meanwhile (the waiting_for of mcp/gpu_queue.py).
UNDEAD_WAITING_FOR = "an earlier run's stopped worker to leave the GPU"


def note_undead_worker(proc, killed_at: float) -> None:
    """Record a worker SIGKILLed at monotonic ``killed_at``, once: nothing starts beside it until
    poll() sees it exit."""
    with _UNDEAD_LOCK:
        if not any(p is proc for p, _t in _UNDEAD):
            _UNDEAD.append((proc, killed_at))


def note_survivor(proc, killed_at: float) -> None:
    """A worker that may outlive its SIGKILL: noted, and the operator's alarm armed once, for one
    line if it still lives _UNDEAD_ALARM_S after the kill. The alarm is a timer thread that holds
    ``proc`` until it fires, also for a worker that exits at once, as one a sanitizer left can, which
    is noted right at its kill; the thread then only reads its cached exit."""
    note_undead_worker(proc, killed_at)
    with _UNDEAD_LOCK:
        if any(p is proc for p in _ALARMED):
            return
        _ALARMED.append(proc)
    with contextlib.suppress(RuntimeError):     # no new thread at interpreter shutdown: no alarm
        alarm = threading.Timer(max(0.0, killed_at + _UNDEAD_ALARM_S - time.monotonic()),
                                _alarm_if_alive, (proc, killed_at))
        alarm.daemon = True
        alarm.start()


def _alarm_if_alive(proc, killed_at: float) -> None:
    """One line in the serve's journal for a killed worker still on the list and alive: a fixed
    marker and its pid, nothing of the run it ran."""
    with _UNDEAD_LOCK:
        listed = any(p is proc for p, _t in _UNDEAD)
    if listed and proc.poll() is None:
        _say(f"stuck_gpu_worker: worker pid {getattr(proc, 'pid', '?')} is still alive "
             f"{time.monotonic() - killed_at:.0f} s after its SIGKILL (stuck in the driver?); "
             f"no run starts on this GPU until it exits")


def _seen_exited(proc) -> bool:
    """Whether a poll saw ``proc`` exit. A poll that raises cannot tell, so the worker stays on the list: every
    worker start and the GPU broker's handover read the list, and an error here would stop them part way (a left
    process's poll reads /proc, which can fail for want of a descriptor)."""
    try:
        return proc.poll() is not None
    except Exception:  # noqa: BLE001 - it cannot tell: the worker stays listed, and no reader of the list fails
        return False


def undead_worker_ages_s() -> list:
    """Seconds since the SIGKILL of each killed worker still alive. Each is polled with the list's lock let go,
    because a poll may note another (a sanitizer's, the worker it left), and those it saw exit are then dropped by
    identity, so one noted meanwhile stays. The ages are taken after the polls, so one noted meanwhile is never
    younger than 0 s. A poll that raises keeps its worker on the list (_seen_exited)."""
    with _UNDEAD_LOCK:
        noted = [p for p, _t in _UNDEAD]
    gone = [p for p in noted if _seen_exited(p)]
    with _UNDEAD_LOCK:
        _UNDEAD[:] = [(p, t) for p, t in _UNDEAD if not any(p is q for q in gone)]
        _ALARMED[:] = [p for p in _ALARMED if any(p is q for q, _t in _UNDEAD)]
        now = time.monotonic()
        return [max(0.0, now - t) for _p, t in _UNDEAD]


def reap_killed_worker(proc, timeout_s: float, killed_at: float) -> bool:
    """Wait up to ``timeout_s`` for a worker SIGKILLed at ``killed_at`` -> whether it exited. One
    still alive is a survivor (note_survivor), so nothing starts beside it while it lives."""
    try:
        proc.wait(timeout=timeout_s)
        return True
    except subprocess.TimeoutExpired:
        note_survivor(proc, killed_at)
        return False


def gpu_recovering_error(age_s: float) -> WorkerStartError:
    """The refusal of a run while a killed worker, ``age_s`` past its SIGKILL, has not exited."""
    return _start_error(
        f"a run before this one was stopped, but its worker process has still not left "
        f"the GPU {age_s:.0f} s after it was killed, so a new run would share the GPU with it",
        "gpu_recovering", True)


def wait_out_undead_workers() -> None:
    """Return once no killed worker is alive. Meanwhile wait, and refuse once one has lived
    _UNDEAD_REFUSE_S past its SIGKILL; a set PREEMPT_EVENT (the caller stopped waiting) ends the
    wait first. A wait tells the dispatch's progress watcher: gpu_recovering, then
    gpu_recovering_end however it ends."""
    ages = undead_worker_ages_s()
    if not ages:
        return
    stop = PREEMPT_EVENT.get()
    _progress.note("gpu_recovering", waiting_for=UNDEAD_WAITING_FOR)
    try:
        while ages:
            # before the refusal: a batch runs a preempted item again, but keeps a refusal
            if stop is not None and stop.is_set():
                raise WorkerPreemptedError("preempted while waiting for a killed worker to exit")
            oldest = max(ages)
            if oldest >= _UNDEAD_REFUSE_S:
                raise gpu_recovering_error(oldest)
            pause = min(0.1, _UNDEAD_REFUSE_S - oldest)
            if stop is None:
                time.sleep(pause)
            else:
                stop.wait(pause)
            ages = undead_worker_ages_s()
    finally:
        _progress.note("gpu_recovering_end")
