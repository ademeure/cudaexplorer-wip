"""Thread-safe jobs behind the batch tools: monotone states (finished means
the dispatch ended, not that items passed), bounded in time and count, and
lost on a server restart."""
from __future__ import annotations

from types import MappingProxyType

import asyncio
import contextlib
import logging
import sys
import threading
import time
import uuid
from collections import defaultdict
from typing import Any, Callable, Optional

from kernelbox.mcp.settings import env_value
from kernelbox._gpu_cancel import CancelledBeforeStart
from kernelbox.mcp import gpu_queue, spend

log = logging.getLogger("kbox_mcp.batch_jobs")

TERMINAL = frozenset({"finished", "failed", "cancelled"})
# Late progress/probes cannot move a job backwards.
_RANK = MappingProxyType({"queued": 0, "gpu_importing": 0, "admitted": 1,
                         "on_modal": 2, "running": 3, "collecting": 4})

PROBE_INTERVAL_S = 1.5
PROBE_TIMEOUT_S = 6.0
# A deadline words Modal's pool counters only from a probe this recent (three probe periods), and
# otherwise says placement unknown: older counters may predate a container that took the call.
PROBE_FRESH_S = 3 * PROBE_INTERVAL_S
# A run this long on Modal with no GPU is flagged (gpu_wait.slow): Modal may have none of that type
# free (10-14: RTX PRO 6000 runs waited 191-430 s for one; a container starts in 4-5 s).
GPU_WAIT_SLOW_S = 10.0
# Long-poll stays inside typical 60 s proxy/client inactivity limits.
MAX_WAIT_S = 30.0
WAIT_UNTIL = ("end", "change")

ITEMS_DONE_NOTE = ("this run sends all its items back in one call, so the "
                   "count shows when it ends")

UNKNOWN_SID_MSG = (
    "Unknown or inaccessible submission_id: {sid}. It may have expired "
    "(results are kept for a bounded time), been cancelled, belong to a "
    "different agent, or predate a server restart.")
#: The words every drop of an ended job's result says (DROPPED_MSG, DROPPED_BIG_MSG, DROPPED_READ_MSG,
#: TABLE_DROPPED_MSG). Clients
#: read them as "this job ended and its result is gone", unlike a lost run that may still be going, so a cancel of
#: such a job is done and nothing is sent again: rsi_core._mcp_journal._DROPPED, KernelScope's
#: kbox_shapes._DROPPED_RE.
RESULT_DROPPED = "result was dropped"
# A result the byte budget dropped (BatchJobStore.fit_results): it ran to its end, so it says so.
DROPPED_MSG = (
    "This run finished, but its result was dropped before it was read: KernelBox keeps at most "
    "{budget} of finished results, and other results took the room. Run it again (submission {sid}).")
# A result larger than the whole budget, dropped first so it never pushes out everyone else's
DROPPED_BIG_MSG = (
    "This run finished, but its result was dropped before it was read: at {size} it is larger than "
    "the {budget} KernelBox keeps for finished results. Run it again with fewer or smaller outputs "
    "(submission {sid}).")
# A result the byte budget dropped after a caller had collected it, which goes before any nobody has collected
DROPPED_READ_MSG = (
    "This run finished and a caller collected it, but its result was dropped since: KernelBox keeps at most "
    "{budget} of finished results, and drops those already collected first. Run it again if you need it "
    "(submission {sid}).")
# The dropped ids remembered for DROPPED_MSG, the oldest forgotten first
DROPPED_KEPT = 256


def held_bytes(value) -> int:
    """About the bytes ``value`` holds: each object's own size (sys.getsizeof) over a result
    envelope's nested dicts, lists and tuples, so a result of many small strings and numbers counts
    their objects too, not only their text. An object reached twice counts twice, which only
    overcounts."""
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        size += sum(held_bytes(k) + held_bytes(v) for k, v in value.items())
    elif isinstance(value, (list, tuple)):
        size += sum(held_bytes(v) for v in value)
    return size

#: A job the full table dropped to make room (BatchJobStore.create), as its own caller reads it. It begins with
#: UNKNOWN_SID_MSG's words, so an older client still reads the job as gone, and says RESULT_DROPPED, so a client
#: tells it from a lost run. A result the byte budget dropped says DROPPED_MSG instead.
TABLE_DROPPED_MSG = (
    "Unknown or inaccessible submission_id: {sid}. This job ended, but its result was dropped {ago:.0f} s later, "
    "{why}, because this server's table of {max_jobs} batch submissions was full. Run it again, and collect its "
    "result with batch_result as soon as it ends.")
DROPPED_UNREAD = "before any caller had collected its result (an unread result is kept at least {keep:g} s)"
DROPPED_READ = "after a caller had read how it ended"
#: A submission refused while the table is full, or its free slots are held for callers that waited longer
#: (BatchJobStore.create). KernelScope matches its start to wait for a slot (kbox_shapes.TABLE_FULL_RE).
TABLE_FULL_MSG = (
    "the server holds {held} of its {max_jobs} batch submissions, and gives each slot it frees to the caller "
    "refused longest ago, callers holding no uncollected result of their own first: this one is number {place} in "
    "line for a slot, and keeps its place in line while it is sent again within {keep:g} s. A slot frees when a "
    "caller collects a result, or {unread_keep:g} s after a job whose result nobody collected ends.")
#: How many of the table's last free slots a caller holding an ended result it has not collected may not take
#: (BatchJobStore.create), so a caller that collects each result finds one free while a caller that never collects
#: holds the rest. A table under 64 slots keeps one for each 16 it has, so a small one, such as a test's of 2,
#: never bars such a caller from a table that is nearly empty. Without it, a hog that never collects refilled
#: the whole table each time its results aged out, and a fair person waited about 50 s for each run. A caller whose
#: ended result the full table dropped before anyone collected it counts as holding one for LET_DROP_S after the
#: drop (a hog sending each run under whichever of 65 person ids held none passed the reserve).
TABLE_RESERVE = 4
#: How long such a drop counts: longer than the about 65 s in which a hog that never collects has each of its ids'
#: results dropped again, and shorter than KernelScope's 300 s wait for a place (kbox_client.LINE_WAIT_MAX_S), so a
#: fair person whose result an outage let the table drop still gets in. Asking about
#: the dropped job does not clear it, because a hog could ask about each of its own for free.
LET_DROP_S = 180.0
#: The refusal of such a caller at those slots. It starts as TABLE_FULL_MSG does, so KernelScope waits and sends it
#: again (kbox_shapes.TABLE_FULL_RE) while its follow collects the result. ``why`` is RESERVE_HOLDS, which names the
#: oldest result for a caller that lost track of it, or RESERVE_LET_DROP.
TABLE_RESERVE_MSG = (
    "the server holds {held} of its {max_jobs} batch submissions, and gives each slot it frees to the caller "
    "refused longest ago, keeping its {kept} for callers that hold no uncollected result of their own: this caller "
    "{why}.")
RESERVE_HOLDS = "holds {uncollected}; collect {them} with batch_result, then send this again"
RESERVE_LET_DROP = (
    "let the full table drop the result of {sid} {ago:.0f} s ago without collecting it, which counts as holding one "
    "for up to {let_drop:g} s after the drop; send this again, and collect each result with batch_result as soon as "
    "it ends")


class TableFull(RuntimeError):
    """The job table's refusal while it is full (TABLE_FULL_MSG), which no one caller caused, so its tool gives
    the token's rate charge back where it charged before the table (tools/batch.py, and run_harness in
    tools/run.py), and the call keeps its place in line for a slot."""

    _failure_code = "table_full"


# Modal 1.5.4 call graphs came back empty for spawned batches.
CALL_GRAPH_PROBE = env_value("batch_call_graph")


def _batch_error_is_timeout(exc: BaseException) -> bool:
    from kernelbox.mcp import sched
    if isinstance(exc, gpu_queue._AgentGPULimitExceeded):
        return False
    if isinstance(exc, (sched.EvaluationTimeout, TimeoutError,
                        asyncio.TimeoutError)):
        return True
    low = str(exc).lower()
    return any(w in low for w in (
        "timed out", "time limit exceeded", "deadline exceeded", "stalled for"))


def probe_modal(fc, fn) -> dict:
    """Modal placement facts; an RPC error is diagnostic only."""
    out: dict = {"probe_at": time.monotonic()}
    if fn is not None:
        try:
            st = fn.get_current_stats()
            out["backlog"] = int(getattr(st, "backlog", 0) or 0)
            out["runners"] = int(getattr(st, "num_total_runners", 0) or 0)
            out["running_inputs"] = int(
                getattr(st, "num_running_inputs", 0) or 0)
        except Exception as exc:  # noqa: BLE001
            out["probe_error"] = f"stats: {type(exc).__name__}: {exc}"
    if fc is not None:
        try:
            call_id = getattr(fc, "object_id", None)
            graph = fc.get_call_graph()
            stack = list(graph or [])
            while stack:
                info = stack.pop()
                if getattr(info, "function_call_id", None) == call_id:
                    out["task_id"] = getattr(info, "task_id", "") or ""
                    st = getattr(info, "status", None)
                    out["input_status"] = getattr(st, "name", str(st))
                    break
                stack.extend(getattr(info, "children", None) or [])
        except Exception as exc:  # noqa: BLE001 — diagnostic only
            out["probe_error"] = (out.get("probe_error", "") + " "
                                  + f"call_graph: {type(exc).__name__}: "
                                  f"{exc}").strip()
    return out


def refine_on_modal(modal: dict) -> str:
    # Counters are per function: placement is proven only with running inputs and no backlog.
    if not isinstance(modal, dict):
        return "on_modal"
    if modal.get("task_id"):
        return "placed"
    if "runners" not in modal:
        return "on_modal"
    runners = int(modal.get("runners") or 0)
    if runners == 0:
        return "starting"
    backlog = int(modal.get("backlog") or 0)
    running = int(modal.get("running_inputs") or 0)
    if running >= 1 and backlog == 0:
        return "placed"
    if running == 0:
        return "queued_on_modal"
    return "on_modal"


def _backlog_doubt(modal: dict, lead: str) -> str:
    """``lead`` and the doubt that goes with a quoted backlog, or "" for a backlog of 0. Modal keeps
    a call cancelled before placement in its function's backlog for minutes, so the count
    can hold inputs nobody waits for."""
    if not int(modal.get("backlog") or 0):
        return ""
    return f"{lead} can include calls cancelled before placement that Modal has not dropped yet"


def _a_gpu(gpu: Optional[str]) -> str:
    if not gpu:
        return "a GPU"
    return ("an " if gpu[:1].upper() in "AEFHILMNORSX" else "a ") + gpu


def default_gpu_label(st) -> Optional[str]:
    s = getattr(st, "settings", None)
    if s is None or getattr(s, "gpu_backend", None) != "modal":
        return None
    return getattr(s, "modal_gpu", None) or None


def result_summary(envelope) -> Optional[dict]:
    results = envelope.get("results") if isinstance(envelope, dict) else None
    if not isinstance(results, list):
        return None
    total = len(results)
    ok = sum(1 for r in results if isinstance(r, dict) and r.get("ok") is True)
    failed = total - ok
    from kernelbox.mcp.tools.run import not_ok_parts
    parts = not_ok_parts(results)
    why = f" ({', '.join(parts)})" if parts else ""
    if total == 0:
        outcome = "finished: the batch returned no items"
    elif failed == 0:
        outcome = ("finished: the item is ok" if total == 1 else
                   f"finished: all {total} items ok")
        outcome += "; read batch_result for the outputs"
    elif total == 1:
        outcome = (f"finished: the item failed{why}; read batch_result for "
                   f"the error")
    else:
        head = f"all {total}" if ok == 0 else f"{failed} of {total}"
        outcome = (f"finished: {head} items failed{why}; read batch_result "
                   f"for the errors")
    return {"items_ok": ok, "items_failed": failed, "items_total": total,
            "all_failed": total > 0 and ok == 0, "outcome": outcome}


class BatchJob:
    """Worker-thread progress and event-loop reads share ``_lock``."""

    def __init__(self, submission_id: str, agent: str, *, n_items: int,
                 gpu_type: Optional[str], loop,
                 queue_snapshot: Optional[Callable[[], Any]] = None,
                 timeout_s: Optional[float] = None,
                 client: Optional[str] = None,
                 tool: Optional[str] = None,
                 detached: bool = True,
                 gpu_label: Optional[str] = None,
                 placement_wait_s: Optional[float] = None,
                 trusted: bool = False):
        self.submission_id = submission_id
        self.agent = agent
        self.client = client
        self.n_items = n_items
        self.gpu_type = gpu_type
        self.gpu_label = gpu_label
        self.timeout_s = timeout_s
        # the call's own wait for a Modal placement (sched._placement_allowance_s); None: the server's
        self.placement_wait_s = placement_wait_s
        self.tool = tool
        # its calls go to the trusted warm pool of its GPU type, which a gpu_warm stop ends
        # (mcp/pool_stop.py)
        self.trusted = bool(trusted)
        self.detached = bool(detached)      # a blocking call's job: on its pending reply
        # whose share of the result budget its result counts in (BatchJobStore.check_room): the token, all its
        # sub-clients together, or one person of a person-tier token, which BatchJobStore.create sets
        self.share_of = (agent, None)
        self.abandoned = False
        self.compact = False
        self.compactor: Optional[Callable[[dict], dict]] = None
        self.exc: Optional[BaseException] = None
        self.created_at = time.time()
        self.t0 = time.monotonic()
        self.state = "queued"
        self.history: list[dict] = [{"state": "queued", "t_s": 0.0}]
        self.info: dict = {}
        self.modal: dict = {}
        self.fc = None
        self.fn = None
        self.result: Optional[dict] = None
        self.result_bytes = 0               # what its result holds, counted once at finish (held_bytes)
        self.summary: Optional[dict] = None
        self.items_done: Optional[int] = None
        self.error: Optional[str] = None
        self.timed_out = False
        self.cancelled = False
        self.cut_unplaced = False       # stopped at its placement allowance (sched._wait_parked)
        # a caller has been told how the job ended (tools/batch.py): only then may the table drop it
        # to make room (BatchJobStore.create)
        self.read = False
        # the keys of each item that selected batch_results gave its caller so far, {item: keys}: once they cover
        # every key of every item, the job is read too (result_select.whole); and of each value collected in
        # pages, the spans of it they gave, {(item, field): [(start, end)]}, which give its key once they cover it
        self.items_read: dict = {}
        self.pages_read: dict = {}
        # Set by a submit_cubin_batch dispatch (sched._wait_parked): called on the loop after each
        # probe, in its own step, and as the job leaves on_modal, so a parked job that no longer
        # reads as having no container up is counted on a GPU slot again at once.
        self.on_probe: Optional[Callable[[], None]] = None
        # Set by BatchJobStore.create: its byte budget's trim, run on the loop as this job's result
        # lands, so results that end while nobody polls are trimmed too.
        self.on_result: Optional[Callable[[], None]] = None
        self.retry_after_s: Optional[float] = None
        # The spend limit's refusal as (code, error, hint), which batch_result raises again, so a page
        # reads the code it would read from a blocking call. Other refusals keep their text, which
        # clients read for a retry.
        self.refusal: Optional[tuple] = None
        self.ended_at: Optional[float] = None     # monotonic
        self.task: Optional[asyncio.Task] = None
        self._loop = loop
        self._lock = threading.Lock()
        self._event = asyncio.Event()
        self._queue_snapshot = queue_snapshot

    def start(self, body, tasks) -> None:
        self.task = asyncio.create_task(self.run(body))
        tasks.add(self.task)
        self.task.add_done_callback(tasks.discard)
        self.task.add_done_callback(self._part_ended)

    @staticmethod
    def _part_ended(fut) -> None:
        # Loop thread. A finished part's exception is retrieved, so it is never logged as left unread.
        if not fut.cancelled():
            fut.exception()

    async def run(self, body) -> None:
        from kernelbox import _progress
        driver_log = logging.getLogger("kbox.mcp")
        blocking = self.tool is not None
        if blocking:
            def hook(event, **info):
                self.hook(event, **info)
            hook.blocking = True
        else:
            hook = self.hook
        token = _progress.PROGRESS.set(hook)
        stop_token = gpu_queue._gpu_stop_var.set(self.stop)
        job_token = gpu_queue._batch_job_var.set(None if blocking else self)
        placement_token = gpu_queue._gpu_placement_var.set(self.placement_wait)
        gpu_job_token = gpu_queue._gpu_job_var.set(self)
        dispatch = probe = None
        try:
            dispatch = asyncio.ensure_future(body())
            # the dispatch alone holds the payload from here, and the job ends only with it
            body = None
            dispatch.add_done_callback(self._part_ended)
            while True:
                done, _ = await asyncio.wait({dispatch}, timeout=PROBE_INTERVAL_S)
                if done:
                    break
                # beside the dispatch, one at a time: a slow read never delays seeing its end
                if (probe is None or probe.done()) and self.probe_due():
                    probe = asyncio.ensure_future(self.probe_async())
            reply = dispatch.result()
            if not blocking:
                self.finish(reply)
                reply["batch"] = {"state": self.state,
                                  "submission_id": self.submission_id,
                                  "history": [dict(h) for h in self.history],
                                  "timeline": self.timeline(),
                                  **({"modal": {k: v for k, v in self.modal.items()
                                                if k != "probe_at"}} if self.modal else {})}
                driver_log.info("submit_cubin_batch done sid=%s ok=%s %s",
                                self.submission_id, reply.get("ok"), self.timeline())
        except asyncio.CancelledError as exc:
            if dispatch is not None and not dispatch.done():
                dispatch.cancel()
            if not self.cancelled:          # a stop's own words stay (``stop``)
                self.fail("cancelled before it finished", cancelled=True,
                          exc=exc if blocking else None)
            raise
        except Exception as exc:
            # a GPU container refused a call the router had already given up on: cancelled
            cancelled = isinstance(exc, CancelledBeforeStart)
            timed_out = not cancelled and _batch_error_is_timeout(exc)
            retry = getattr(exc, "retry_after_s", None)
            if retry is None and timed_out:
                retry = gpu_queue.RETRY_AFTER_S
            if isinstance(exc, spend.CapReached):
                self.refusal = (exc.code, exc.error, exc.hint)
            self.cut_unplaced = bool(getattr(exc, "unplaced", False))
            self.fail(str(exc), timed_out=timed_out, cancelled=cancelled, retry_after_s=retry,
                      exc=exc if blocking else None)
            if timed_out and blocking:
                # a blocking caller reads what Modal showed at the deadline in its refusal too
                with self._lock:
                    self.exc = _with_deadline_note(exc, self.describe_end())
            if not blocking:
                driver_log.info("submit_cubin_batch failed sid=%s timed_out=%s state=%s: %s",
                                self.submission_id, self.timed_out, self.state, _loggable(exc))
            elif self.detached:
                driver_log.info("%s failed sid=%s timed_out=%s (after its pending reply): %s",
                                self.tool, self.submission_id, self.timed_out, _loggable(exc))
        except BaseException as exc:
            if blocking:
                if dispatch is not None and not dispatch.done():
                    dispatch.cancel()
                self.fail(f"{type(exc).__name__}: {exc}", exc=exc)
            raise
        else:
            if blocking:
                self.finish(reply)
                if self.detached:
                    driver_log.info("%s done sid=%s (after its pending reply) %s",
                                    self.tool, self.submission_id, self.timeline())
        finally:
            if probe is not None and not probe.done():
                probe.cancel()
            _progress.PROGRESS.reset(token)
            gpu_queue._gpu_stop_var.reset(stop_token)
            gpu_queue._batch_job_var.reset(job_token)
            gpu_queue._gpu_placement_var.reset(placement_token)
            gpu_queue._gpu_job_var.reset(gpu_job_token)
            body = dispatch = probe = None

    def stop(self, why: str) -> bool:
        """``gpu_queue_cancel``'s stop, on the loop: the job ends cancelled with ``why`` as its
        error, which batch_result reports and a blocking caller gets as its refusal (never a
        CancelledError, which would end the SDK's session task group). -> whether it still ran."""
        task = self.task
        if self.terminal or task is None or task.done():
            return False
        self.fail(why, cancelled=True, exc=RuntimeError(why) if self.tool is not None else None)
        task.cancel()
        return True

    def _wake(self) -> None:
        """Caller holds ``_lock``, or a waiter can hold an event nobody sets."""
        ev, self._event = self._event, asyncio.Event()
        loop = self._loop
        try:
            if loop is not None and loop.is_running():
                loop.call_soon_threadsafe(ev.set)
            else:
                ev.set()
        except RuntimeError:
            pass

    def transition(self, state: str, **info: Any) -> None:
        with self._lock:
            if self.state in TERMINAL:
                return
            if state not in TERMINAL and _RANK.get(state, 0) < \
                    _RANK.get(self.state, 0):
                return
            left_modal = self.state == "on_modal" and state in ("running", "collecting")
            if info:
                self.info.update({k: v for k, v in info.items()
                                  if v is not None})
            if state != self.state:
                self.state = state
                self.history.append(
                    {"state": state,
                     "t_s": round(time.monotonic() - self.t0, 3)})
                if state in TERMINAL:
                    self.ended_at = time.monotonic()
            self._wake()
        if left_modal:
            self._run_on_loop(self._probed)

    def _probed(self) -> None:
        if self.on_probe is not None:      # read now: the dispatch may have ended meanwhile
            self.on_probe()

    def _run_on_loop(self, fn: Callable[[], None]) -> None:
        """``fn`` now on the job's loop (the same step, for a probe there), else soon on it."""
        loop = self._loop
        try:
            here = asyncio.get_running_loop() is loop
        except RuntimeError:
            here = loop is None
        if here:
            fn()
        elif loop.is_running():
            loop.call_soon_threadsafe(fn)

    def hook(self, event: str, **info: Any) -> None:
        if event == "gpu_app":
            self.transition("gpu_importing", gpu_app={
                k: info.get(k) for k in ("state", "importing_s", "waited_s", "message")
                if info.get(k) is not None})
        elif event == "queued":
            # What the job waits for, and its place in line.
            with self._lock:
                self.info.pop("position", None)
            self.transition("queued", waiting_for=info.get("waiting_for"),
                            position=info.get("position"))
        elif event == "admitted":
            self.transition("admitted", queue_wait_s=info.get("queue_wait_s"))
        elif event == "spawning":
            self.transition("admitted", spawn_attempt=info.get("attempt"))
        elif event == "spawned":
            with self._lock:
                if info.get("fc") is not None:
                    self.fc = info["fc"]
                if info.get("fn") is not None:
                    self.fn = info["fn"]
            self.transition("on_modal", call_id=info.get("call_id"),
                            spawn_attempt=info.get("attempt"))
        elif event == "session":
            self.transition("running", dispatch="session")
        elif event == "running":            # a local or remote-ssh dispatch
            self.transition("running", dispatch=info.get("dispatch"))
        elif event == "collecting":
            self.transition("collecting")
        elif event == "item_done":
            self.items_progress(info.get("done"))

    def items_progress(self, done: Any) -> None:
        if isinstance(done, bool) or not isinstance(done, int) or done < 0:
            return
        with self._lock:
            if self.state in TERMINAL:
                return
            self.items_done = min(done, self.n_items)
            self._wake()

    def finish(self, envelope: dict) -> None:
        try:
            summary = result_summary(envelope)
        except Exception:  # noqa: BLE001 — a summary never costs the result
            summary = None
        size = held_bytes(envelope)
        with self._lock:
            self.result = envelope
            self.result_bytes = size
            self.summary = summary
        self.transition("finished")
        if self.on_result is not None:
            with contextlib.suppress(RuntimeError):     # a closed loop: the next gc trims instead
                self._loop.call_soon_threadsafe(self.on_result)

    def fail(self, error: str, *, timed_out: bool = False,
             cancelled: bool = False,
             retry_after_s: Optional[float] = None,
             exc: Optional[BaseException] = None) -> None:
        # ``exc`` is kept: a blocking call rethrows this exact object.
        with self._lock:
            self.error = error
            self.timed_out = bool(timed_out)
            self.cancelled = bool(cancelled)
            self.retry_after_s = retry_after_s
            self.exc = exc
        self.transition("cancelled" if cancelled else "failed")

    def settle(self, how: str) -> str:
        """Detach loses to an end; a disconnect cancels only if neither won."""
        with self._lock:
            if how == "detach":
                if self.state in TERMINAL or self.abandoned:
                    return "ended"
                self.detached = True
                return "detached"
            if self.detached:
                return "detached"
            if self.state in TERMINAL:
                return "ended"
            self.abandoned = True
            return "cancel"

    def _modal_t_s(self) -> Optional[float]:
        return next((h["t_s"] for h in reversed(self.history) if h["state"] == "on_modal"), None)

    def probe_due(self) -> bool:
        """Probe Modal's placement for a detached job on Modal, and for a blocking one only past
        GPU_WAIT_SLOW_S there (most end sooner), so its pending reply knows."""
        t_s = self._modal_t_s()
        return self.state == "on_modal" and self.fc is not None and t_s is not None and (
            self.detached or time.monotonic() - self.t0 - t_s >= GPU_WAIT_SLOW_S)

    def gpu_wait(self) -> Optional[dict]:
        """While Modal's counters say no GPU took the job: its GPU, since when (epoch s) and for
        how long; past GPU_WAIT_SLOW_S, ``slow`` and what to do. None when it may be running."""
        t_s = self._modal_t_s()
        if self.state != "on_modal" or t_s is None or \
                refine_on_modal(self.modal) not in ("starting", "queued_on_modal"):
            return None
        waited = time.monotonic() - self.t0 - t_s
        gpu = self.gpu_type or self.gpu_label
        out = {"gpu_type": gpu, "since": round(self.created_at + t_s, 3),
               "waited_s": round(waited, 1)}
        if waited >= GPU_WAIT_SLOW_S:
            out.update(slow=True, hint=(
                f"waiting {waited:.0f} s for {_a_gpu(gpu)} on Modal; Modal may have none free: "
                "batch_cancel, or run it again on another gpu_type (gpu_catalog lists them)"))
        return out

    def no_container_at(self) -> Optional[float]:
        """The time.monotonic() of the last probe when, within PROBE_FRESH_S, it read Modal's
        counters showing no container of the job's GPU type up while the job is on Modal (the
        "starting" state); else None, whatever else the read showed or when there was none."""
        with self._lock:
            m = self.modal
            at = m.get("probe_at")
            if self.state != "on_modal" or at is None or time.monotonic() - at > PROBE_FRESH_S \
                    or refine_on_modal(m) != "starting":
                return None
            return at

    def placement_wait(self) -> Optional[dict]:
        """gpu_queue's read of the job (gpu_queue._gpu_placement_var): ``gpu_wait`` while it
        runs, and after an end that found it still unplaced (a cancel or a deadline) the wait it
        had, while its dispatch winds down, so its row never turns back to running."""
        if self.state not in TERMINAL:
            return self.gpu_wait()
        t_s = self._modal_t_s()
        if t_s is None or self.ended_at is None or any(h["state"] == "running" for h in self.history) \
                or refine_on_modal(self.modal) not in ("starting", "queued_on_modal"):
            return None
        return {"gpu_type": self.gpu_type or self.gpu_label,
                "waited_s": round(self.ended_at - self.t0 - t_s, 1)}

    def probe(self) -> None:
        """One read of Modal's placement facts, then its effect (``probe_async`` reads off the
        loop)."""
        read = self._read_placement()
        if read is not None:
            self._apply_placement(*read)

    def _read_placement(self) -> Optional[tuple]:
        """Modal's facts for the job's call, by RPC (any thread). -> (its call, the facts)."""
        with self._lock:
            fc, fn, state = self.fc, self.fn, self.state
            skip_graph = (not CALL_GRAPH_PROBE
                          or self.modal.get("graph_empty", False))
        if state != "on_modal" or fc is None:
            return None
        facts = probe_modal(None if skip_graph else fc, fn)
        if not skip_graph and "task_id" not in facts \
                and "call_graph:" not in str(facts.get("probe_error", "")):
            facts["graph_empty"] = True     # stop paying for empty RPCs
        return fc, facts

    def _apply_placement(self, fc, facts: dict) -> None:
        """The facts' effect, on the loop: a placed job runs (``transition``), and the dispatch
        hears of the read (``on_probe``)."""
        with self._lock:
            # Only for the same call, still on Modal.
            if self.state != "on_modal" or self.fc is not fc:
                return
            if "runners" not in facts:      # stats unread: earlier counters would claim a wait
                self._forget_counters()
            self.modal.update(facts)
            placed = refine_on_modal(self.modal) == "placed"
            if not placed:
                self._wake()      # a poller waiting on wait_s sees new facts
        if placed:
            self.transition("running", task_id=facts.get("task_id"),
                            placement=("call_graph" if facts.get("task_id")
                                       else "inferred_from_stats"))
        self._probed()

    def _forget_counters(self) -> None:
        """Caller holds ``_lock``."""
        for k in ("runners", "backlog", "running_inputs"):
            self.modal.pop(k, None)

    async def probe_async(self) -> None:
        try:
            read = await asyncio.wait_for(asyncio.to_thread(self._read_placement),
                                          timeout=PROBE_TIMEOUT_S)
            if read is not None:
                self._apply_placement(*read)
        except Exception as exc:  # noqa: BLE001 — never break the driver
            with self._lock:
                self._forget_counters()   # unread in time: they would claim a wait
                self.modal["probe_error"] = f"{type(exc).__name__}: {exc}"
            self._probed()

    @property
    def code(self) -> Optional[str]:
        """A timed-out job's refusal code (mcp/sched.py EvaluationTimeout)."""
        return "gpu_timeout" if self.timed_out else None

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL

    @property
    def never_admitted(self) -> bool:
        """Whether the job never got to its admission to the GPU: refused there, as a person's try while the GPU
        line for all people is full, or cancelled while it waited. It ran nothing, so its result is only words."""
        return all(_RANK.get(h["state"], 0) < _RANK["admitted"] for h in self.history)

    def waiting_message(self) -> Optional[str]:
        st = self.state
        gpu = self.gpu_type or self.gpu_label
        head = f"waiting for {_a_gpu(gpu)}"
        so_far = f"{time.monotonic() - self.t0:.0f} s so far"
        if st == "queued":
            what, place = self.info.get("waiting_for"), self.info.get("position")
            if what:
                where = f"place {place} in line, " if place is not None else ""
                return f"{head}: it waits for {what} ({where}{so_far})"
            return f"{head}: in this server's GPU admission queue ({so_far})"
        if st == "admitted":
            return f"{head}: asking Modal for one ({so_far})"
        if st != "on_modal":
            return None
        m = self.modal
        r = refine_on_modal(m)
        what = gpu or "GPU"
        # no container had taken it as of the last probe (gpu_queue's waiting_for_placement)
        placing = f"waiting for placement on {_a_gpu(gpu)}"
        if r == "starting":
            return (f"{placing}: Modal has no {what} container up and is starting one (a cold "
                    f"start, or no {what} capacity right now; {so_far})")
        if r == "queued_on_modal":
            doubt = _backlog_doubt(m, "that count")
            return (f"{placing}: queued on Modal behind {m.get('backlog', '?')} input(s) on "
                    f"{m.get('runners', '?')} container(s) ({doubt}{'; ' if doubt else ''}"
                    f"{so_far})")
        if r == "placed":
            return None
        return f"{head} on Modal: placement not known yet ({so_far})"

    def status_label(self) -> str:
        st = self.state
        if st == "on_modal":
            r = refine_on_modal(self.modal)
            return "running" if r == "placed" else r
        if st == "failed" and self.timed_out:
            return "timed_out"
        return st

    async def wait_change(self, wait_s: float, until: str = "end") -> None:
        wait_s = max(0.0, min(float(wait_s), MAX_WAIT_S))
        deadline = time.monotonic() + wait_s
        while True:
            # The event before the state: a concurrent transition then wakes it.
            ev = self._event
            left = deadline - time.monotonic()
            if self.terminal or left <= 0:
                return
            try:
                await asyncio.wait_for(ev.wait(), timeout=left)
            except asyncio.TimeoutError:
                return
            if until == "change":
                return

    def _items_done(self) -> dict:
        if self.state == "finished" and self.summary is not None:
            return {"items_done": self.summary.get("items_total")}
        if self.items_done is not None:
            return {"items_done": self.items_done}
        if self.state in ("queued", "gpu_importing", "admitted"):
            return {"items_done": 0}
        if self.state in TERMINAL:
            return {"items_done": None}
        return {"items_done": None, "items_done_note": ITEMS_DONE_NOTE}

    def timeline(self) -> dict:
        t = {h["state"]: h["t_s"] for h in self.history}
        end = (self.ended_at - self.t0) if self.ended_at is not None \
            else (time.monotonic() - self.t0)
        placed = t.get("running")
        got = t.get("collecting")
        out: dict = {"placed": placed is not None,
                     "submit_to_placed_s": round(placed if placed is not None
                                                 else end, 3)}
        if placed is not None:
            out["placed_to_finished_s"] = round(
                (got if got is not None else end) - placed, 3)
        if got is not None:
            out["collecting_s"] = round(end - got, 3)
        out["total_s"] = round(end, 3)
        return out

    def status(self) -> dict:
        with self._lock:
            now = time.monotonic()
            last_t = self.history[-1]["t_s"] if self.history else 0.0
            in_state = (self.ended_at - self.t0 - last_t
                        if self.ended_at is not None
                        else now - self.t0 - last_t)
            out = {
                "submission_id": self.submission_id,
                "status": self.status_label(),
                "state": self.state,
                "terminal": self.terminal,
                "elapsed_s": round((self.ended_at if self.ended_at is not None
                                    else now) - self.t0, 3),
                "in_state_s": round(max(0.0, in_state), 3),
                "history": [dict(h) for h in self.history],
                "items": self.n_items,
                "gpu_type": self.gpu_type,
                "timeout_s": self.timeout_s,
                "mode": ("run_cubin_batch_async" if self.tool is None
                         else "detached"),
            }
            if self.tool is not None:
                out["tool"] = self.tool
            if self.modal:
                out["modal"] = {k: v for k, v in self.modal.items()
                                if k != "probe_at"}
            if self.info.get("call_id"):
                out.setdefault("modal", {})["call_id"] = self.info["call_id"]
            for k in ("queue_wait_s", "dispatch", "spawn_attempt",
                      "placement"):
                if self.info.get(k) is not None:
                    out[k] = self.info[k]
            if self.state == "queued":
                for k in ("waiting_for", "position"):
                    if self.info.get(k) is not None:
                        out[k] = self.info[k]
            if self.state == "gpu_importing" and self.info.get("gpu_app"):
                out["gpu_app"] = dict(self.info["gpu_app"])
                out["message"] = self.info["gpu_app"].get("message")
            else:
                waiting = self.waiting_message()
                if waiting:
                    out["message"] = waiting
            gpu_wait = self.gpu_wait()
            if gpu_wait is not None:
                out["gpu_wait"] = gpu_wait
            if (self.info.get("gpu_app") or {}).get("waited_s") is not None:
                out["gpu_app_wait_s"] = self.info["gpu_app"]["waited_s"]
            out.update(self._items_done())
            if self.state == "finished" and self.summary is not None:
                out.update(self.summary)
            if self.state == "failed":
                out["error"] = self.error
                out["timed_out"] = self.timed_out
                if self.code is not None:
                    out["code"] = self.code
                if self.retry_after_s is not None:
                    out["queued_id"] = self.submission_id
                    out["retry_after_s"] = self.retry_after_s
            if self.state == "cancelled":
                out["error"] = self.error
            out["timeline"] = self.timeline()
        snap = self._queue_snapshot
        if snap is not None:
            try:
                q = snap()
                if isinstance(q, dict):
                    out["gpu_queue"] = {k: q.get(k) for k in
                                        ("waiting", "concurrency", "active_count")
                                        if q.get(k) is not None}
            except Exception:  # noqa: BLE001
                pass
        return out

    def describe_end(self) -> str:
        tl = self.timeline()
        label = self.status_label()
        if self.cut_unplaced:
            return ""                   # its own words say what was seen
        if self.state == "failed" and self.timed_out:
            if tl.get("placed"):
                return (f"[state at the deadline: running on a GPU for "
                        f"{tl.get('placed_to_finished_s', 0):.1f} s after "
                        f"{tl['submit_to_placed_s']:.1f} s of waiting; the "
                        f"kernel or a launch in the batch may hang]")
            why = self._never_placed_why()
            waited = tl["submit_to_placed_s"]
            if why.startswith("placement unknown"):
                return (f"[state at the deadline: {waited:.1f} s in, {why}; whether it ran is not "
                        f"known]")
            if why.startswith("Modal showed"):
                # pool counters, never this call's: an observation, not a proof nothing ran
                return (f"[state at the deadline: no container seen for it in {waited:.1f} s "
                        f"({why}); the pool looked cold or short of this GPU type, most likely "
                        f"not the kernel]")
            return (f"[state at the deadline: never placed on a GPU in {waited:.1f} s ({why}); "
                    f"not the kernel]")
        return f"[state at the end: {label}]"

    def _never_placed_why(self) -> str:
        """Why a timed-out job had no placement, claiming no more than was seen. Only the router's
        own states (its admission queue, the GPU image's import) prove nothing was sent. Modal's
        pool counters say what the pool showed, and only from a probe within PROBE_FRESH_S of the
        deadline. A spawn in flight, a state past on_modal or an older or missing probe is
        "placement unknown"."""
        st = next((h["state"] for h in reversed(self.history)
                   if h["state"] not in TERMINAL), self.state)
        m = self.modal
        if st == "gpu_importing":
            g = self.info.get("gpu_app") or {}
            return ("KernelBox's GPU image was still importing"
                    + (f" ({g['importing_s']:.0f} s in)" if isinstance(
                        g.get("importing_s"), (int, float)) else ""))
        if st == "queued":
            return "waiting in the server's GPU admission queue"
        if st == "admitted":
            return "placement unknown: the Modal spawn had not returned"
        if st != "on_modal":
            return f"placement unknown: last state {st}"
        if "runners" not in m:
            return "placement unknown: the probe did not answer"
        if (self.ended_at or time.monotonic()) - m.get("probe_at", float("-inf")) > PROBE_FRESH_S:
            return f"placement unknown: no probe in the last {PROBE_FRESH_S:g} s"
        r = refine_on_modal(m)
        if r == "starting":
            return "Modal showed no container of this GPU type up"
        if r == "queued_on_modal":
            return (f"placement unknown: {m.get('runners')} container(s) up running no input "
                    f"(idle or still booting) and {m.get('backlog')} input(s) queued"
                    + _backlog_doubt(m, ", a count that"))
        return (f"placement unknown: {m.get('running_inputs')} running and {m.get('backlog')} "
                f"queued on the same {m.get('runners')} container(s), ours may be either"
                + _backlog_doubt(m, ", and the queued count"))


def _with_deadline_note(exc, note: str):
    """``exc`` (a deadline's EvaluationTimeout) with ``note`` before its operator sentence, which
    stays the tail; any other exception as it was."""
    from kernelbox.mcp import sched
    if not isinstance(exc, sched.EvaluationTimeout):
        return exc
    head, sep, operator = str(exc).partition(" (operator: ")
    noted = sched.EvaluationTimeout(f"{head} {note}{sep}{operator}", queued_id=exc.queued_id,
                                    retry_after_s=exc.retry_after_s)
    noted.__cause__ = exc.__cause__
    return noted


def _loggable(exc: BaseException):
    """A failed batch's exception as the log may show it: its type only when nothing of a user may
    be kept (rsi_core.serve_mode), because its text can quote a kernel's name or source."""
    from rsi_core import serve_mode
    return type(exc).__name__ if serve_mode.keep_nothing() else exc


#: How many ended jobs one client may hold whose end no caller has read (``BatchJob.read``) when it submits. A
#: client is a token, all its sub-clients together, or one person under the persons' token. Past this cap the
#: client's next submission is refused. The cap is judged at submit, so a client that never collects can still hold
#: 7 unread jobs and its 8 unfinished ones (per_agent_cap), which end unread: 15 slots, so the default 64 serve 4
#: such clients. Past UNREAD_KEEP_S its results give up their slots to callers waiting for one.
UNREAD_CAP = 8
#: How long an ended job nobody has read is safe from being dropped to make room (BatchJobStore.create).
UNREAD_KEEP_S = 60.0
#: One caller's finished results nobody has collected may hold at most 1/RESULT_SHARE of the byte
#: budget (KBOX_MCP_BATCH_RESULT_MAX_BYTES) before its next submission is refused (check_room), and the
#: budget drops collected results before any uncollected one, and the uncollected results of a caller past
#: its share before anyone else's (fit_results). So uncollected results
#: go only when all callers' together pass the budget: when four or more callers each hold near
#: their share, or when a caller's unfinished jobs (at most per_agent_cap) end past its share.
RESULT_SHARE = 4


def _who(agent: str, client, person) -> str:
    """The caller a refusal of the job table names: one ``person`` of the persons' token, or the token ``agent``,
    all its sub-clients together when the caller is one (``client``)."""
    if person is not None:
        return f"person {person} of agent {agent}"
    return f"agent {agent}" + ("" if client is None else " (every sub-client of the token together)")


class BatchJobStore:

    def __init__(self, per_agent_cap: int = 8, ttl_s: float = 600.0,
                 max_jobs: int = 64, max_result_bytes: int = 0, unread_cap: int = UNREAD_CAP,
                 unread_keep_s: float = UNREAD_KEEP_S):
        self.per_agent_cap = per_agent_cap
        self.ttl_s = float(ttl_s)
        self.max_jobs = max_jobs
        # the bytes all kept finished results may hold (KBOX_MCP_BATCH_RESULT_MAX_BYTES); 0 is no budget
        self.max_result_bytes = int(max_result_bytes)
        self.unread_cap = unread_cap
        self.unread_keep_s = float(unread_keep_s)
        self._by_id: dict[str, BatchJob] = {}
        self._by_agent: dict[str, set] = defaultdict(set)
        # id -> (agent, client, its size if it alone was larger than the budget, else None, whether a
        # caller had collected it) of each result fit_results dropped, for DROPPED_MSG, DROPPED_BIG_MSG
        # and DROPPED_READ_MSG
        self._dropped: dict[str, tuple] = {}
        # the jobs create dropped, newest last, as {sid: (agent, client, read, ended_at, dropped_at)}, so their
        # own callers read why they are gone (:meth:`table_dropped`); at most 4 tables' worth
        self._table_dropped: dict[str, tuple] = {}
        # the callers waiting for a slot while the table is full (:meth:`create`), in the one line that orders a
        # person's place in the GPU line for all people too (state.py hands it to the GPU queue)
        self._line = gpu_queue._PlaceLine()

    def gc(self, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        for sid, job in list(self._by_id.items()):
            if job.ended_at is not None and now - job.ended_at > self.ttl_s:
                self.remove(sid)
        self.fit_results()

    def fit_results(self) -> None:
        """Drop kept finished results until the rest fit the byte budget, so results nobody collected
        cannot fill the server's memory. Results a caller has collected (``BatchJob.read``) go first,
        oldest first, so a caller that collects each result at once never pushes out one that waits to
        be collected; then a result larger than the whole budget, so that one caller's result never
        pushes out everyone else's; then the oldest of a caller whose uncollected results hold more than
        its share (1/RESULT_SHARE, judged only when it submits, so its unfinished jobs can end past it),
        its newest included, so that caller's burst never pushes out another caller's result; then the
        oldest, and the newest uncollected one that fits stays. A caller already waiting on a job
        (batch_result with wait_s) holds it and still gets it."""
        budget = self.max_result_bytes
        if not budget:
            return
        kept = sorted((j for j in self._by_id.values()
                       if j.detached and j.ended_at is not None and j.result_bytes),
                      key=lambda j: j.ended_at)
        total = sum(j.result_bytes for j in kept)
        uncollected = [j for j in kept if not j.read]
        share, held = budget // RESULT_SHARE, defaultdict(int)
        for job in uncollected:
            held[job.share_of] += job.result_bytes
        first = [j for j in kept if j.read] + [j for j in uncollected if j.result_bytes > budget]
        fits = [j for j in uncollected if j.result_bytes <= budget]          # oldest first
        while total > budget:
            over = [j for j in fits if held[j.share_of] > share]
            if first:
                job = first.pop(0)
            elif over or len(fits) > 1:
                job = (over or fits)[0]
                fits.remove(job)
            else:
                break
            total -= job.result_bytes
            if not job.read:
                held[job.share_of] -= job.result_bytes
            too_big = job.result_bytes if job.result_bytes > budget else None
            self._dropped[job.submission_id] = (job.agent, job.client, too_big, job.read)
            while len(self._dropped) > DROPPED_KEPT:
                del self._dropped[next(iter(self._dropped))]
            self.remove(job.submission_id)

    def dropped(self, sid: str) -> Optional[tuple]:
        """(agent, client, its bytes when it alone was larger than the budget, else None, whether a
        caller had collected it) of a result fit_results dropped, or None."""
        return self._dropped.get(sid)

    def _past_keep(self, job: BatchJob, now: float) -> bool:
        """Whether nobody has read ``job`` and it ended more than ``unread_keep_s`` ago, so that
        :meth:`create` may drop it."""
        return job.ended_at is not None and not job.read and now - job.ended_at > self.unread_keep_s

    def _droppable(self, now: float) -> list:
        """The ended jobs :meth:`create` may drop to make room, in the order it drops them: first those a caller
        has been told the end of (``BatchJob.read``), then those nobody has read that ended more than
        ``unread_keep_s`` ago, each the jobs never admitted to the GPU first (``BatchJob.never_admitted``: a try
        the GPU line for all people refused, which ran nothing), then oldest first. A
        job that just ended stays until it is read or that time passes, so a burst of other submissions, such as
        tries the GPU line for all people refuses while KernelScope waits for a place, never pushes out a result
        its caller is about to read."""
        ended = sorted((j for j in self._by_id.values() if j.ended_at is not None),
                       key=lambda j: (not j.never_admitted, j.ended_at))
        return [j for j in ended if j.read] + [j for j in ended if self._past_keep(j, now)]

    def table_dropped(self, sid: str) -> Optional[dict]:
        """``{agent, client, words}`` of a job :meth:`create` dropped, the words saying why it is gone, else
        None. Only its own caller may be told (tools/batch.py)."""
        gone = self._table_dropped.get(sid)
        if gone is None:
            return None
        agent, client, read, ended_at, dropped_at = gone
        why = DROPPED_READ if read else DROPPED_UNREAD.format(keep=self.unread_keep_s)
        return {"agent": agent, "client": client,
                "words": TABLE_DROPPED_MSG.format(sid=sid, max_jobs=self.max_jobs, ago=dropped_at - ended_at,
                                                  why=why)}

    def open_count(self) -> int:
        return sum(1 for j in self._by_id.values() if not j.terminal and j.detached)

    def pending(self, agent: str, person=None) -> int:
        """The unfinished jobs of one token, ``agent``, all its sub-clients together, or with ``person`` of that
        one person only (a sub-client of the persons' token). A blocking call counts from creation, before its
        pending reply."""
        jobs = (self._by_id.get(sid) for sid in self._by_agent.get(agent, ()))
        return sum(1 for j in jobs if j is not None and (person is None or j.client == person) and not j.terminal)

    def _unread_jobs(self, agent: str, person=None) -> list:
        """The ended jobs whose end no caller has read yet of one token, ``agent``, all its sub-clients together,
        or with ``person`` of that one person only (a sub-client of the persons' token)."""
        jobs = (self._by_id.get(sid) for sid in self._by_agent.get(agent, ()))
        return [j for j in jobs if j is not None and (person is None or j.client == person)
                and j.ended_at is not None and not j.read]

    def unread(self, agent: str, person=None) -> int:
        """How many of :meth:`_unread_jobs` there are."""
        return len(self._unread_jobs(agent, person))

    def check_room(self, agent: str, client=None, *, person: bool = False) -> None:
        """Refuse a new job of ``agent`` (its sub-client ``client``) past its cap of unfinished jobs, or of unread
        ended ones, or while its unread results hold 1/RESULT_SHARE of the byte budget, each of which counts per
        token, every sub-client together, and per person for a person
        (``person``: the caller is person tier, so each sub-client is one person). Otherwise a token that
        sent each job under another X-Kbox-Client would get 8 unread jobs per sub-id, so 8 sub-ids would hold all 64 slots.
        And were the persons' token's 8 unfinished jobs counted for every person together, three people
        with 3, 3 and 2 runs would refuse everyone else while the GPU line for all people held 8 of its 18 calls; that
        line, judged at each admission, is the bound over all people together."""
        self.gc()
        mine = client if person else None
        if self.pending(agent, mine) >= self.per_agent_cap:
            who = f"agent {agent}" if mine is None else f"person {mine} of agent {agent}"
            raise RuntimeError(
                f"{who} has {self.per_agent_cap} unfinished batch "
                f"submissions; collect or cancel one before submitting "
                f"another" + (
                    "" if client is None or mine is not None else
                    " (the cap counts every sub-client of the token; if none "
                    "of them is yours, wait for one to finish)"))
        if self.unread(agent, mine) >= self.unread_cap:
            # The client's own new submission is refused rather than its oldest unread job dropped: a result is
            # never thrown away before its caller read it, except by the byte budget (fit_results), and only this
            # client's submissions wait on it.
            raise RuntimeError(
                f"{_who(agent, client, mine)} has {self.unread_cap} ended batch submissions whose results it has not "
                f"collected; collect one with batch_result before submitting another (each is kept up to "
                f"{self.ttl_s:g} s after it ends)")
        # Only detached results count, as in fit_results: a blocking call's caller reads its result from the call.
        share = self.max_result_bytes // RESULT_SHARE
        held = sum(j.result_bytes for j in self._unread_jobs(agent, mine) if j.detached)
        if share and held >= share:
            raise RuntimeError(
                f"{_who(agent, client, mine)} holds {held / (1 << 20):.0f} MiB of finished batch results it has "
                f"not collected, 1/{RESULT_SHARE} of the {self.max_result_bytes / (1 << 20):.0f} MiB this KernelBox "
                "keeps; collect one with batch_result before submitting another")

    def create(self, agent: str, *, person: bool = False, **kw) -> BatchJob:
        """A new job; ``person``: its caller is person tier (:meth:`check_room`). Once the table is full, each
        slot it can free (:meth:`_droppable`) goes to the caller refused longest ago (``_line``,
        gpu_queue._PlaceLine), callers that hold no result of their own still inside ``unread_keep_s`` first, and
        a dropped job's own caller then reads why it is gone (:meth:`table_dropped`). Were a
        slot to go to whichever submission came first, a hog that never collects would take each read slot within a
        tenth of a second, and every slot its old results freed by sending each try under a fresh person id. An earlier rule
        barred a caller holding such a result from those slots, which also barred a token's other sub-clients and
        a caller whose only one was its own; such a caller now only goes after the others, as a hog always does.
        A person's call let in keeps its place until its admission to the GPU, which the same line orders
        (gpu_queue._check_agent_cap), and holds no free GPU place while it waits for a slot here. A
        caller holding an ended result it has not collected may not take the last TABLE_RESERVE free slots, except
        by exchanging one of its own collected results for the new job, and is told to collect it first.
        Nor may a caller whose ended result this table dropped before anyone collected it, for up to
        LET_DROP_S after the drop."""
        client = kw.get("client")
        caller = (agent, client)
        call = gpu_queue._line_call_var.get()
        now = time.monotonic()
        try:
            self.check_room(agent, client=client, person=person)
        except RuntimeError:
            self._line.done(caller, call, now)          # refused for its own count, so it waits for no slot
            raise
        droppable = self._droppable(now)
        holding = {(j.agent, j.client) for j in self._by_id.values()
                   if j.ended_at is not None and not j.read and not self._past_keep(j, now)}
        free = self.max_jobs - len(self._by_id) + len(droppable)
        uncollected = sorted((j for j in self._by_id.values()
                              if (j.agent, j.client) == caller and j.ended_at is not None and not j.read),
                             key=lambda j: j.ended_at)
        # A caller that let the full table drop a result it never collected counts as holding one for LET_DROP_S, so
        # a hog sending each run under whichever of its person ids holds none still meets the reserve.
        let_drop = None if uncollected else max(
            ((sid, dropped_at) for sid, (a, c, read, _ended, dropped_at) in self._table_dropped.items()
             if (a, c) == caller and not read and now - dropped_at <= LET_DROP_S),
            key=lambda d: d[1], default=None)
        reserve = min(TABLE_RESERVE, self.max_jobs // 16) if uncollected or let_drop else 0
        # Inside the reserve, such a caller may still exchange one of its own collected results for the new job, so
        # one that collects a result may send again, while one that never collects has none to give. The result
        # goes, so it counts once (otherwise the reserve would keep a caller from the slot it had just freed).
        own_read = [j for j in droppable if (j.agent, j.client) == caller and j.read] if reserve else []
        open_to_it = max(0, free - len(own_read) - reserve)
        place = self._line.turn(caller, call, "table", open_to_it + len(own_read), now,
                                after="gpu" if person else None, first=lambda c: c not in holding)
        if place and place - 1 < free:
            # Only the reserve kept it out, so it gives up its place in line, which would otherwise stand ahead of
            # callers who may take the slot it may not.
            self._line.done(caller, call, now)
            if uncollected:
                n, oldest = len(uncollected), uncollected[0].submission_id
                why = RESERVE_HOLDS.format(
                    uncollected=(f"an ended batch submission, {oldest}, whose result it has not collected" if n == 1
                                 else f"{n} ended batch submissions whose results it has not collected, the oldest "
                                      f"{oldest}"),
                    them="it" if n == 1 else "them")
            else:
                why = RESERVE_LET_DROP.format(sid=let_drop[0], ago=now - let_drop[1], let_drop=LET_DROP_S)
            raise TableFull(TABLE_RESERVE_MSG.format(
                held=len(self._by_id), max_jobs=self.max_jobs,
                kept="last free slot" if reserve == 1 else f"last {reserve} free slots", why=why))
        if place:
            raise TableFull(TABLE_FULL_MSG.format(
                held=len(self._by_id), max_jobs=self.max_jobs, place=place, keep=self._line.keep_s,
                unread_keep=self.unread_keep_s))
        drop = max(0, len(self._by_id) + 1 - self.max_jobs)
        if own_read and not open_to_it:          # it got in only by giving up one of its own collected results
            droppable = own_read[:1] + [j for j in droppable if j is not own_read[0]]
            drop = max(drop, 1)
        for j in droppable[:drop]:
            self._table_dropped[j.submission_id] = (j.agent, j.client, j.read, j.ended_at, now)
            self.remove(j.submission_id)
        while len(self._table_dropped) > 4 * self.max_jobs:
            self._table_dropped.pop(next(iter(self._table_dropped)))
        sid = uuid.uuid4().hex[:12]
        job = BatchJob(sid, agent, **kw)
        if person:
            job.share_of = caller                   # each person of the token has a share of their own
        if self.max_result_bytes:
            job.on_result = self.fit_results
        self._by_id[sid] = job
        self._by_agent[agent].add(sid)
        return job

    def get(self, sid: str) -> Optional[BatchJob]:
        self.gc()
        return self._by_id.get(sid)

    def unfinished(self, agent_prefix: str) -> list:
        """The jobs not yet ended whose agent starts with ``agent_prefix``."""
        return [j for j in list(self._by_id.values())
                if not j.terminal and j.agent.startswith(agent_prefix)]

    def remove(self, sid: str) -> None:
        job = self.discard(sid)
        if job is not None:
            t = job.task
            if t is not None and not t.done():
                t.cancel()

    def discard(self, sid: str) -> Optional[BatchJob]:
        """Drop a job."""
        job = self._by_id.pop(sid, None)
        if job is not None:
            self._by_agent[job.agent].discard(sid)
        return job
