"""GPU dispatch: hold a queue slot while a backend runs (``_run_with_gpu``), and
``_run_batch_with_gpu_yielding``, which hands the slot of a background batch to
a waiting human between items and can preempt an item mid-run. The queues
themselves live in ``gpu_queue``."""
import asyncio
import contextlib
import contextvars
import functools
import inspect
import logging
import re
import threading
import time

from kernelbox.mcp import auth
from kernelbox.mcp import gpu_broker
from kernelbox.mcp import spend
from kernelbox.mcp.gpu_queue import (
    RETRY_AFTER_S, GPURefusal, _AgentGPULimitExceeded, _batch_job_var, _in_batch_job, _lease_notes_var,
    _PriorityGPUQueue, _retry_advice)
from kernelbox.mcp.settings import ASYNC_PLACEMENT_MAX_S

log = logging.getLogger("kbox.mcp")


class EvaluationTimeout(GPURefusal):
    """The server's own evaluation deadline passed (the async batch tools match the type). Its
    code is ``gpu_timeout``: the call may have run, all or in part, so it may be billed. No
    deadline is ever worded as "nothing ran" from Modal's word: its per-call record (the call
    graph) is best effort and came back empty for KernelBox's calls, and the pool's counters
    cannot tell a single-use container that ran the call and exited from none."""
    code = "gpu_timeout"




# Each local dispatch has a separate deadline, even when several hold the same .want file.
_lease_watch = contextvars.ContextVar("kernelbox_local_lease_watch", default=None)


class _LeaseWatch:
    def __init__(self, window):
        self.loop = asyncio.get_running_loop()
        self.timeout = asyncio.timeout(None)
        self.window = window        # -> the deadline in s, read at each start: a broker lease
        self.start = None           #    shortens it once its first grant tells its length
        self.closed = False
        self.stopped = False        # paused for a wait for a broker turn

    @property
    def seconds(self) -> float:
        return self.window()

    def paused(self, active: bool) -> None:
        """From a dispatch thread: a wait for a broker turn stops the clock, and the next item
        starts a fresh window."""
        if not self.closed:
            self.loop.call_soon_threadsafe(self._pause if active else self._resume, self.loop.time())

    def _pause(self, at):
        # Only a deadline still ahead when the item finished stops: an overdue one still fires,
        # however late the loop runs this.
        if (self.start is not None and not self.closed and not self.timeout.expired()
                and at < self.timeout.when()):
            self.start, self.stopped = None, True
            self.timeout.reschedule(None)

    def _resume(self, at):
        # The window restarts when the wait ended, not when a busy loop gets here, so a later
        # report queued behind this one still sees whether its item overran.
        if self.stopped:
            self.stopped = False
            if not self.closed and not self.timeout.expired():
                self.start = at
                self.timeout.reschedule(at + self.seconds)

    def held(self, active):
        if self.closed or self.timeout.expired():
            return
        self.start = self.loop.time() if active else None
        self.timeout.reschedule(self.start + self.seconds if active else None)

    def completed(self):
        # The worker reports item completion from a thread. A late report from a
        # previous admission (or after expiry) cannot bring its lease back.
        if not self.closed:
            self.loop.call_soon_threadsafe(self._refresh, self.loop.time())

    def _refresh(self, at):
        # Judged at the time the item finished, not when a busy loop gets here: a completion
        # reported before the deadline extends it. A deadline that already fired stays fired.
        if (self.start is not None and at >= self.start and not self.timeout.expired()
                and at < self.timeout.when() < at + self.seconds):
            self.timeout.reschedule(at + self.seconds)


def _watch_local_lease(dispatch):
    """Every dispatch (_run_with_gpu, _run_batch_with_gpu_yielding) under a co-tenant lease: it
    records what the lease notes about it (``_note_undrained``) for the envelope of whichever tool
    dispatched it (``run_tools._batch_envelope``), and stops when no work renews the lease for its
    progress window."""
    @functools.wraps(dispatch)
    async def watched(st, *args, **kwargs):
        from kernelbox.backends import get_config
        if _lease_notes_var.get() is None:
            # Left set once the dispatch returns, so the tool's envelope reads it. Each MCP request
            # and each batch job runs in a task of its own, so it ends with its call.
            _lease_notes_var.set({})
        if not (st.settings.gpu_lease or st.settings.gpu_broker) or get_config().gpu != "local":
            return await dispatch(st, *args, **kwargs)
        watch = _LeaseWatch(lambda: st.gpu_lease.progress_window_s(st.settings.gpu_lease_progress_s))
        token = _lease_watch.set(watch)
        try:
            async with watch.timeout:
                return await dispatch(st, *args, **kwargs)
        except TimeoutError:
            if watch.timeout.expired():
                raise EvaluationTimeout(
                    f"No completed GPU work renewed the co-tenant lease within {watch.seconds:g} s. "
                    "The lease stays reserved until the dispatch and its stopped workers finish.") from None
            raise
        finally:
            watch.start = None
            watch.closed = True
            _lease_watch.reset(token)
    return watched


def _secs(x) -> str:
    return f"{round(max(0.0, float(x)), 1):g}"


def _took_of(import_s: float, queue_s: float) -> str:
    """'the import took Xs of it and the GPU queue Ys' (parts of at least 0.05 s), or ''."""
    parts = []
    if import_s >= 0.05:
        parts.append(("the import", import_s))
    if queue_s >= 0.05:
        parts.append(("the GPU queue", queue_s))
    if not parts:
        return ""
    first = f"{parts[0][0]} took {_secs(parts[0][1])}s of it"
    return first + "".join(f" and {who} {_secs(s)}s" for who, s in parts[1:])


#: The sentence a submit_cubin_batch job's end gives when its call could have asked to wait longer.
#: KernelScope drops it for an op that cannot send the key (kbox_client._PLACEMENT_LONGER_RE), so
#: change both together.
PLACEMENT_LONGER_WORDS = "To wait longer for this GPU type, send it again with placement_wait_s (up to {top:g})."


def _placement_allowance_words(allowance_s: float) -> str:
    """What a submit_cubin_batch job's end says of the placement allowance it had and, below the
    most a call may ask for, how to ask for more. At or past that most (an operator's
    KBOX_MCP_ASYNC_PLACEMENT_S may be longer), no longer wait can be asked for."""
    had = f"It had {_secs(allowance_s)}s to be placed"
    top = ASYNC_PLACEMENT_MAX_S
    if allowance_s < top - 0.05:
        return f"{had}. " + PLACEMENT_LONGER_WORDS.format(top=top)
    most = "the most" if allowance_s < top + 0.05 else "more than"
    return f"{had}, {most} a call can ask for ({top:g} s)."


def _evaluation_timeout(timeout: float, stopped: bool, *, placement_s: float = 0.0,
                        gpu_type: str | None = None,
                        import_s: float = 0.0, queue_s: float = 0.0,
                        run_import_s: float = 0.0, run_queue_s: float = 0.0,
                        knob: str | None = "KBOX_MCP_PLACEMENT_S",
                        job_allowance_s: float | None = None) -> EvaluationTimeout:
    """The words of a dispatch cut at its deadline. ``timeout``/``placement_s``
    are the run time and start allowance its wait still had; ``import_s``/
    ``queue_s`` what the image import and GPU queue took of the allowance, and
    ``run_import_s``/``run_queue_s`` of the run time (``_deadline_shares``).
    The numbers the words give add up. ``knob`` names its start allowance's
    setting, or None when the call set it itself (a job's placement_wait_s). ``job_allowance_s``: a
    submit_cubin_batch job's whole placement allowance, which the words state with how to ask for
    more (``_placement_allowance_words``)."""
    tail = ("The running evaluation was asked to stop; GPU slot held until it exits."
            if stopped else "GPU slot held until evaluation completes.")
    ending = ("This request was stopped and is not queued."
              if stopped else
              "This request is not queued; its run could not be stopped and "
              "ends on its own, its result dropped.")
    advice = (f"The work may have partly run: check that the kernel ends (no hang), "
              f"or send fewer items per call. {_retry_advice(RETRY_AFTER_S)}")
    if job_allowance_s is not None:
        advice += " " + _placement_allowance_words(job_allowance_s)
    imp, que = import_s + run_import_s, queue_s + run_queue_s
    shared = imp >= 0.05 or que >= 0.05
    if shared:
        # Round every part first, so the sums the words give are sums of the parts they show.
        timeout, placement_s, import_s, queue_s, run_import_s, run_queue_s = (
            round(max(0.0, float(x)), 1) for x in (
                timeout, placement_s, import_s, queue_s, run_import_s, run_queue_s))
        imp, que = import_s + run_import_s, queue_s + run_queue_s
        gpu_wait = placement_s + timeout
        waits = [w for w in (
            f"{_secs(imp)}s for the GPU image's import after a deploy" if imp >= 0.05 else "",
            f"{_secs(que)}s in the GPU queue" if que >= 0.05 else "") if w]
        head = (f"Evaluation timed out after {_secs(imp + que + gpu_wait)}s: "
                f"{', '.join(waits)}, then {_secs(gpu_wait)}s waiting for the GPU")
        run0 = timeout + run_import_s + run_queue_s
        run_took = _took_of(run_import_s, run_queue_s)
        run_part = (f"{_secs(run0)}s to run"
                    + (f" ({run_took}, so {_secs(timeout)}s were left)" if run_took else ""))
    else:
        head = (f"Evaluation timed out after {timeout + placement_s:g}s" if placement_s > 0
                else f"Evaluation timed out after {timeout:g}s")
        run_part = f"{timeout:g}s to run"
    # unshared, each wait is under 0.05 s, which is no wait: only a real allowance takes these words
    allow0 = placement_s + (import_s + queue_s if shared else 0.0)
    if allow0 > 0:
        # Nothing says whether a machine ever started: a hardened worker cannot signal.
        gpu = gpu_type or "GPU"
        took = _took_of(import_s, queue_s)
        took = f"; {took}, so {_secs(placement_s)}s were left" if took else ""
        left = _secs(timeout) if shared else f"{timeout:g}"
        allowed = _secs(allow0) if shared else f"{placement_s:g}"
        return EvaluationTimeout(
            f"{head}. The GPU did not return in time: {allowed}s were allowed for a {gpu} "
            f"machine to start (a cold one can take several minutes{took}), then "
            f"{run_part}. Either no machine started, or the run took longer than {left}s. "
            f"{tail} {ending} {advice} "
            + (f"(operator: {knob} sets the start allowance, "
               f"KBOX_MCP_GPU_TASK_TIMEOUT_S the run deadline.)" if knob else
               "(operator: the call's placement_wait_s set the start allowance, "
               "KBOX_MCP_GPU_TASK_TIMEOUT_S sets the run deadline.)"))
    what = "The GPU was busy or still starting, or the kernel ran long. " + ending
    # Clients match "timed out after <N>s"; :g keeps 0.2s readable and 120s as it was.
    if shared:
        head += (f" ({_secs(run0)}s to run; {run_took}, so {_secs(timeout)}s were left)"
                 if run_took else f" ({_secs(run0)}s to run)")
    return EvaluationTimeout(
        f"{head}. {tail} {what} {advice} "
        f"(operator: KBOX_MCP_GPU_TASK_TIMEOUT_S sets this deadline.)")


def _placement_cut(waited_s: float, gpu_type: str | None, allowance_s: float) -> EvaluationTimeout:
    """The words of a submit_cubin_batch job cut at its placement allowance ``allowance_s``
    (``_wait_parked``); the exception carries ``unplaced``, so batch_result adds no words of its own."""
    exc = EvaluationTimeout(
        f"Evaluation timed out after {_secs(waited_s)}s waiting for placement: a read of Modal's "
        f"counters at the end showed no {gpu_type or 'GPU'} container up, so the job was stopped, "
        f"and it most likely never ran. Send it again later, or on another gpu_type (gpu_catalog "
        f"lists them). {_placement_allowance_words(allowance_s)} (operator: "
        f"KBOX_MCP_ASYNC_PLACEMENT_S sets how long a submit_cubin_batch job waits for a placement "
        f"when its call names no placement_wait_s.)")
    exc.unplaced = True
    return exc


#: How often a submit_cubin_batch job's dispatch looks at what Modal's counters showed, to park
#: it or cut it (``_wait_parked``).
_PARK_POLL_S = 1.0


async def _wait_parked(st, queue, agent: str, slot: dict, job, fut, wait_s: float,
                       placement_s: float):
    """Wait up to ``wait_s`` for the Modal call ``fut`` of the submit_cubin_batch ``job``.

    Only while a fresh probe shows no container of its GPU type up does the job move from its
    GPU slot to the queue's waiting pool, which holds at most the GPU concurrency of jobs, so
    other calls get its slot; with the pool full it keeps its slot. Any other read (a container
    up, a busy pool, a failed or stale probe) counts it on a slot again at once, in the step of
    that probe (``job.on_probe``, ``take_placed``), as does a wait that ends while its call may
    still run (a cancel, a cut): it then holds the slot until the call has ended. The running
    count may so sit above the concurrency, by at most the pool's size, and the queue admits
    nothing new until it is back under. It counts against its agent's per-agent and studio caps
    the whole time. ``slot`` holds ``held``, ``ticket`` and ``parked``, true whatever ends the
    wait.

    The job is cut at ``placement_s`` only on a probe taken after that moment that shows no
    container of its GPU type up; otherwise ``wait_s`` bounds it.
    -> (done set, the seconds it waited when cut unplaced, else None)."""
    t0 = time.monotonic()

    probe_evt = asyncio.Event()
    loop = asyncio.get_running_loop()

    def recount():
        if slot["parked"]:          # no suspension in here, so no cancel lands half way
            slot.update(ticket=queue.take_placed(agent), held=True, parked=False)
            queue.unpark(agent)
            st.gpu_lease.take()     # _release_gpu_slot drops it at the end

    def on_probe():
        if job.no_container_at() is None:
            recount()
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(probe_evt.set)
    job.on_probe = on_probe
    try:
        while True:
            left = t0 + wait_s - time.monotonic()
            if left <= 0:
                return set(), None
            probe_evt.clear()
            probe_task = asyncio.create_task(probe_evt.wait())
            try:
                done, _ = await asyncio.wait(
                    {fut, probe_task},
                    timeout=min(left, _PARK_POLL_S),
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                if not probe_task.done():
                    probe_task.cancel()
            if fut in done:
                return {fut}, None
            seen_at = job.no_container_at()
            if seen_at is None:
                recount()
            elif seen_at >= t0 + placement_s:
                return set(), time.monotonic() - t0
            elif slot["held"] and queue.park(agent):
                _release_gpu_slot(st, queue, agent, slot["ticket"])
                slot.update(held=False, ticket=None, parked=True)
                log.info("a batch job's GPU type has no Modal container up, so it gives its GPU "
                         "slot back while it waits for one (agent=%s)", agent)
    finally:
        job.on_probe = None
        if not fut.done():
            recount()               # its call may still run, so it holds a slot until it ends


def _stop_abandoned(fut, preempt_evt, cancel_scope) -> bool:
    """Stop a dispatch its caller no longer waits for: the local worker dies
    through its preempt event (~0.1 s), a Modal call through its cancel scope.
    A second stop of one dispatch sends no second cancel. -> whether a kill switch fired."""
    if fut is None or fut.done():
        return False
    if cancel_scope is not None and not cancel_scope.cancelled.is_set():
        cancel_scope.cancel()
    if preempt_evt is not None:
        preempt_evt.set()
    return cancel_scope is not None or preempt_evt is not None


def _ended_why(exc: BaseException, job_row) -> str:
    """Why the call of ``job_row`` ended, in gpu_queue's words, when ``exc`` ended its wait: a
    cancel through gpu_queue_cancel marks the row, a stop of its batch job (``BatchJob.stop``,
    batch_cancel), blocking or submit-style, marks the job the row names. A caller who left also
    ends its job as cancelled, so the job's ``abandoned`` (``BatchJob.settle("leave")``, which no
    stop sets) is read first."""
    job = job_row.get("_job") if job_row else None
    if job_row and job_row.get("cancelled"):
        return "cancelled"
    if getattr(job, "abandoned", False):
        return "its caller left"
    if getattr(job, "cancelled", False):
        return "cancelled"
    if isinstance(exc, asyncio.CancelledError):
        return "cancelled, or its caller left"
    if getattr(exc, "unplaced", False):
        return "cut at its placement allowance"
    if (isinstance(exc, EvaluationTimeout)
            or getattr(exc, "code", None) in ("profiler_busy", "gpu_recovering")):
        return "cut at its deadline"
    return "its wait failed"


async def _admit_gpu(st, queue, agent: str, *, lease_wait: bool,
                     requeue: bool = False, refund: bool = True,
                     admission: "spend.Charge | None" = None, on_wait=None,
                     gpu_type: str | None = None, clocks=None):
    """Take a GPU slot, then the co-tenant lease. -> the queue ticket. A full
    queue refunds the rate-limit token; the per-agent cap does not. Under a
    spend cap the ``admission`` looks at the day's count first, so a call that
    would be refused anyway does not wait; a ``requeue`` keeps its claim. With a
    ``gpu_type`` the slot also takes a place of that type (the queue's per_type),
    which the caller gives back with ``queue.release_type`` once its call has ended;
    a failure here gives back both. ``clocks`` (two gpu_broker.WaitClocks), for a dispatch
    that comes back for its slot mid-run: while it waits for the co-tenant lease, the time
    moves from the first (its slot lent away) to the second (its broker turn: queue time)."""
    first = admission is not None and not requeue
    if first:
        try:
            admission.enter()
        except spend.Busy:
            if refund:
                from kernelbox.mcp import limits
                limits._refund_rate_limit(st, agent)
            raise
    if first and on_wait is not None:
        what = (f"the {gpu_type} GPU, which another call holds (KBOX_MODAL_GPU_MAX_CONTAINERS)"
                if gpu_type is not None and queue.type_busy(gpu_type) else "a GPU")
        on_wait(what, position=queue._waiting + 1)
    try:
        if requeue:
            ticket = await queue.acquire(agent, requeue=True)
        elif gpu_type is not None:
            ticket = await queue.acquire(agent, gpu_type=gpu_type)
        else:
            ticket = await queue.acquire(agent)
    except _AgentGPULimitExceeded as exc:
        if refund and exc.all_people:
            # The GPU line for all people is full, which is no one person's doing, and
            # KernelScope sends such a call again until a place frees: the shared token's
            # charge comes back, so the waiting never drains the bucket everyone's first
            # submit draws on, and the person's own bucket keeps its charge.
            from kernelbox.mcp import limits
            limits._refund_token_rate_limit(st)
        raise
    except RuntimeError:
        if refund:
            from kernelbox.mcp import limits
            limits._refund_rate_limit(st, agent)
        raise
    try:
        if clocks is not None:
            clocks[0].stop()
            clocks[1].start()
        try:
            drained = await st.gpu_lease.hold(wait=lease_wait)
        finally:
            if clocks is not None:
                clocks[1].stop()
                clocks[0].start()
        watch = _lease_watch.get()
        if watch is not None:
            watch.held(True)        # from the grant: a wait for the co-tenant is not stalled work
    except BaseException:
        try:
            if gpu_type is not None and not requeue:
                queue.release_type(gpu_type)
        finally:
            _release_gpu_slot(st, queue, agent, ticket)
        raise
    if drained is False:
        _note_undrained()
    return ticket


def _note_undrained() -> None:
    """The dispatch ran some GPU work without the co-tenant drained, or without its broker turn:
    its result carries ``lease_undrained``, and its timings are suspect."""
    notes = _lease_notes_var.get()
    if notes is not None:
        notes["lease_undrained"] = notes.get("lease_undrained", 0) + 1


def refuse_while_line_full(st, agent: str) -> None:
    """Refuse a person's submission at once while the GPU line for all people is full, with the
    words its admission would give, before its job takes a slot in the job table
    (tools/batch.py): KernelScope sends such a call again every few seconds while it waits for a
    place, and each try would otherwise be a job that fails at once. It runs once the submission
    is valid, so a call that validation refuses never takes or keeps a place (else
    a person resending an empty batch would keep one for as long as they resent it), and before
    keep-warm and the rate charge. It charges the try as the submit does and gives the token's
    charge back, as at admission (:func:`_admit_gpu`): the person's own charge stays. A refused try
    keeps the person's place in that line, and a try let in here keeps it until its admission takes
    the place, or gives it up when it ends before that (:func:`give_up_place`), so a place a person
    waited for never goes to a fresh press between the two. Other callers are judged at admission
    alone, and so is a person who already holds their own share: admission judges that share
    first, and its refusal is their own, which KernelScope reports at once rather than waits on."""
    queue = st.gpu_queue
    if queue is None or auth._studio_cap_var.get() is not None or not auth._is_person():
        return
    if st.gpu_jobs.over_share(agent):
        return
    from kernelbox.mcp import gpu_queue
    try:
        gpu_queue._check_agent_cap(queue, agent, requeue=False)
    except _AgentGPULimitExceeded as exc:
        from kernelbox.mcp import limits
        try:
            limits._check_rate_limit(st)    # the submit's own charge, which this check now comes before
        except BaseException:
            give_up_place(st)               # the person's own rate refused it, so it waits for no place
            raise
        if exc.all_people:
            limits._refund_token_rate_limit(st)
        raise


def give_up_place(st) -> None:
    """This request's call ended before its admission to the GPU, so it gives up its place in line and its
    caller's next call waits at the back (gpu_queue._PlaceLine). Were a person's call that the GPU
    line for all people let in to keep its place until an admission took it, a call that failed after the line,
    at the job table, its own rate or a cap, would hold a free place for as long as it was sent again."""
    from kernelbox.mcp import gpu_queue
    caller = gpu_queue._line_caller(auth.agent_id_var.get())
    call = gpu_queue._line_call_var.get()
    # one line, which the GPU queue and the job table share (state.py), or the two a test gave them
    lines = [getattr(getattr(st, owner, None), name, None)
             for owner, name in (("batch_jobs", "_line"), ("gpu_queue", "_people_line"))]
    for line in {id(line): line for line in lines if line is not None}.values():
        line.done(caller, call)


def _release_gpu_slot(st, queue, agent: str, ticket) -> None:
    try:
        # A call waiting for this slot runs next, so a broker turn may pass on to it.
        st.gpu_lease.drop(successor=queue.has_waiters())
    finally:
        queue.release(agent, ticket)


def gpu_type_key(gpu_type) -> str:
    """A call's GPU type as the queue's per-type limit counts it: the router's default type when
    the call names none, in KernelBox's catalog spelling ("H100!" is "H100"), upper case
    ("rtx-pro-6000"), and without a GPU count ("B200:2" is a B200 call too)."""
    from kerneltools.gpu_arch import normalize_gpu_label
    from kernelbox.backends import get_config
    label = gpu_type or getattr(get_config(), "modal_gpu_type", None) or "default"
    return str(normalize_gpu_label(str(label).split(":", 1)[0])).upper()


def _end_gpu_dispatch(st, queue, agent: str, ticket, held: bool, fut,
                      job_row, admission: "spend.Charge | None" = None, *,
                      parked: bool = False, ran: bool = True, ended: str | None = None,
                      gpu_type: str | None = None) -> None:
    """Free the slot, or the waiting pool's place (``parked``), and the place of ``gpu_type``
    the admission took (the queue's per_type), and retire the
    ``gpu_queue`` row now, or, while an abandoned ``fut`` still runs, when it
    ends (the row says ``abandoned``, and ``ended`` says why its caller's call ended). The
    ``admission``'s claim goes back at the same moment, with nothing billed when the call never
    ran (``ran``). All three wait for ``fut`` because a stop may fail or hang and Modal may still
    place a cancelled input, so only the end of the call's own wait shows it holds no GPU."""
    deferred = fut is not None and not fut.done()
    # Asked now: the done callback below runs outside the request's context. A dispatch of a
    # request that keeps nothing (a person-tier guest's) can quote a user's kernel in its
    # exception text, so its log line names the type only.
    from rsi_core import serve_mode
    keep_nothing = serve_mode.keep_nothing()

    def release(done=None):
        # Also consumes a failure that raced the caller's cancellation.
        error = done.exception() if done is not None and not done.cancelled() else None
        try:
            try:
                # The type first: the slot's release then admits by policy with the type free,
                # so a person waiting for this type is not passed over for another type's call.
                if gpu_type is not None:
                    queue.release_type(gpu_type)
            finally:
                if parked:
                    queue.unpark(agent)
                if held:
                    _release_gpu_slot(st, queue, agent, ticket)
                    if deferred and keep_nothing:
                        log.warning("GPU released after caller stopped waiting (agent=%s)%s",
                                    agent, "" if error is None else f": {type(error).__name__}")
                    elif deferred:
                        log.warning("GPU released after caller stopped waiting (agent=%s)",
                                    agent, exc_info=error)
        finally:
            st.gpu_jobs.close(job_row)
            if admission is not None:
                admission.release(ran=ran)

    if deferred:
        st.gpu_jobs.abandoned(job_row, ended)
        fut.add_done_callback(release)
    else:
        release(fut)


def _waiting_note(st, job_row):
    """How a call under a spend cap says where it is: its place in line and what it waits for, on
    its ``gpu_queue`` row and to its progress watcher (a batch job)."""
    def on_wait(waiting_for: str, *, position: "int | None" = None) -> None:
        st.gpu_jobs.waiting_for(job_row, waiting_for)
        from kernelbox import _progress as _dispatch_progress
        _dispatch_progress.note("queued", waiting_for=waiting_for,
                                **({} if position is None else {"position": position}))
    return on_wait


def _note_dispatch_wait(jobs, job_row, event: str, info: dict) -> None:
    """A wait inside a local dispatch, on its ``gpu_queue`` row: for the GPU's profiler, or for a
    killed worker to leave the GPU (_undead_workers.wait_out_undead_workers), then running again.
    The row reads waiting only with what it waits for (one call), as its deadline reads it. Each
    item the dispatch completes counts in the row's ``_items_done`` (_recovery_refusal)."""
    if event in ("profiler_wait", "gpu_recovering"):
        jobs.waiting(job_row, info.get("waiting_for") or "the GPU's profiler")
    elif event in ("profiler_acquired", "gpu_recovering_end"):
        jobs.running(job_row, restart=job_row.get('state') == 'waiting')
    elif event == "item_done" and info.get("done"):
        watch = _lease_watch.get()
        if watch is not None:
            watch.completed()
        jobs.note(job_row, "_items_done")


def _offer_turn(lease, done, total) -> None:
    """After each item of a local dispatch, in its thread: finished work renews a broker turn, and
    between two items a co-tenant waiting for the GPU may take its turn, so it never cuts an item
    in half (gpu_broker.BrokerLease.item_done, which raises WorkerPreemptedError for a dispatch
    stopped while it waits). The progress deadline stops for the wait, as no item can run in it.
    When the next item has no turn, it runs beside the co-tenant and the result carries
    ``lease_undrained``."""
    if not (type(done) is int and type(total) is int and 0 < done <= total):
        return
    watch = _lease_watch.get() if lease.hands_over else None
    if watch is not None:
        watch.paused(True)
    try:
        granted = lease.item_done(more=done < total)
    finally:
        if watch is not None:
            watch.paused(False)
    if not granted:
        _note_undrained()


def _recovery_refusal(job_row, waiting_for):
    """The GPU-recovering refusal for a local dispatch cut at its deadline while its row (``waiting_for``, read
    before the stop that ends the wait) waits out a killed worker that still lives, else None. It says nothing
    ran, so only while no item of the dispatch has completed (``_items_done``)."""
    from kernelbox import _undead_workers
    if waiting_for != _undead_workers.UNDEAD_WAITING_FOR or job_row.get("_items_done"):
        return None
    ages = _undead_workers.undead_worker_ages_s()
    return _undead_workers.gpu_recovering_error(max(ages)) if ages else None


def _note_running(backend: str) -> None:
    # Modal's client says so itself; a local dispatch runs as soon as it starts.
    if backend != "modal":
        from kernelbox import _progress as _dispatch_progress
        _dispatch_progress.note("running", dispatch=backend)


def _placement_allowance_s(st, backend: str, timeout=None) -> float:
    """Seconds a call may wait for a Modal container to be placed, on top of
    its budget; 0 off Modal. A submit_cubin_batch job holds no request open,
    so it has its own allowance: its call's ``placement_wait_s``, else
    ``async_placement_s``. A blocking
    call's budget past the task timeout (a profile batch) gives up allowance
    first, to stay under ``blocking_budget_cap_s``."""
    if backend != "modal":
        return 0.0
    if _in_batch_job():
        asked = getattr(_batch_job_var.get(), "placement_wait_s", None)
        return float(st.settings.async_placement_s if asked is None else asked)
    allowance = float(st.settings.placement_s)
    if timeout and timeout > 0:
        allowance = min(allowance, max(0.0, blocking_budget_cap_s(st, backend) - float(timeout)))
    return allowance


def backend_wait_s(st, timeout: float) -> float:
    """The backend deadline for a task of ``timeout`` s: the task plus the Modal
    placement allowance. For a tool that passes the backend an explicit timeout."""
    from kernelbox.backends import get_config
    return float(timeout) + _placement_allowance_s(st, get_config().gpu, timeout)


def blocking_budget_cap_s(st, backend: str | None = None) -> float | None:
    """On Modal, the longest one call may wait: ``modal_call_timeout_s``, never
    past the HTTP request cap less its 30 s reply margin, so the router's own
    timeout (with words) comes before Modal cuts the request (with none). None
    off Modal."""
    if backend is None:
        from kernelbox.backends import get_config
        backend = get_config().gpu
    if backend != "modal":
        return None
    from kernelbox.mcp import settings as _ks
    return min(float(st.settings.modal_call_timeout_s),
               float(_ks.modal_request_timeout_s()) - 30.0)


def _request_deadline(st, backend: str, timeout, allowance: float, t0: float) -> float | None:
    """The one deadline of a blocking Modal call (one HTTP request, which Modal
    cuts with no words at its cap): ``t0`` + budget + allowance, inside the cap
    less 30 s. The import, the queue and the dispatch all spend from it. None
    for an async batch, another backend or no budget."""
    if backend != "modal" or not (timeout and timeout > 0) or _in_batch_job():
        return None
    from kernelbox.mcp import settings as _ks
    return t0 + min(float(_ks.modal_request_timeout_s()) - 30.0, float(timeout) + allowance)


#: A blocking Modal call whose waits left it less than this share of its run
#: time is refused before it runs. Most runs need far less than their budget,
#: so a short GPU queue does not refuse them.
_RUN_SHARE_LEFT = 0.9


def _run_need_s(timeout) -> float:
    """The budget, or the GPU class's own execution cap (KBOX_MODAL_GPU_TIMEOUT) when lower."""
    from kernelbox._gpu_client import _class_cap_s
    return min(float(timeout), _class_cap_s())


def _deadline_refusal(*, import_s: float, queue_s: float, total_s: float,
                      need_s: float, in_line: bool = False) -> GPURefusal:
    """A blocking Modal call refused before it ran: of its ``total_s``, the
    import and the GPU queue left less than ``_RUN_SHARE_LEFT`` of ``need_s``."""
    def secs(x):
        return f"{round(max(0.0, x), 1):g}"
    waits = []
    if import_s >= 0.05:
        waits.append(f"{secs(import_s)} s for the GPU image's import")
    if queue_s >= 0.05 or not waits:
        waits.append(f"{secs(queue_s)} s for the GPU queue"
                     + (" and was still in line" if in_line else ""))
    # KBOX_MCP_TIMEOUT_S is not named: the deadline is inside it by construction.
    return GPURefusal(
        f"Not run: this call waited {', then '.join(waits)}. A call that waits for its "
        f"answer may take {secs(total_s)} s in all, so "
        f"{secs(total_s - import_s - queue_s)} s were left, less than "
        f"the {secs(need_s)} s its run may take. The GPU did no work for it. "
        f"{_retry_advice(RETRY_AFTER_S)} "
        f"(operator: KBOX_MCP_PLACEMENT_S sets the start allowance, "
        f"KBOX_MCP_GPU_TASK_TIMEOUT_S the run deadline.)")


def _deadline_shares(budget: float, span: float, import_s: float, queue_s: float) -> dict:
    """The ``_evaluation_timeout`` keywords of a blocking Modal call cut at its
    deadline: the waits (import, then queue) spend the allowance first, then
    the run time. ``span`` is the call's whole time."""
    run = min(float(budget), span)
    allow = max(0.0, span - run)
    ia = min(import_s, allow)
    qa = min(queue_s, allow - ia)
    ir, qr = import_s - ia, queue_s - qa

    def r(x):
        return round(max(0.0, x), 1)
    # What is left is the total less the rounded waits, so a wait that drops
    # out of the words does not take 0.1 s off their totals.
    ia, qa, ir, qr = r(ia), r(qa), r(ir), r(qr)
    # the allowance keeps its exact total (so the words add up), but not a float residue: what is left
    # of a zero allowance came back as 2.9e-12 s and took the placement words
    return {"timeout": max(0.0, run - ir - qr), "placement_s": round(max(0.0, allow - ia - qa), 6),
            "import_s": ia, "queue_s": qa, "run_import_s": ir, "run_queue_s": qr}


#: a typical cold import of the full gpu image (81-123 s measured), for a refusal's "retry in"
_GPU_IMPORT_TYPICAL_S = 120.0
#: the least a blocking call gives its first GPU app state read (retries included)
_GPU_APP_READ_S = 10.0


def _gpu_app_import_refusal(importing_s, room_s) -> "Exception":
    from kernelbox import gpu_app_state
    n = float(importing_s or 0.0)
    retry = max(15, int(_GPU_IMPORT_TYPICAL_S - n + 0.999))
    return gpu_app_state.GpuAppNotReady(
        f"KernelBox's GPU image is still importing ({n:.0f} s in): each deploy imports it once. "
        f"Retry in {retry} s, or use submit_cubin_batch, which waits for it. A blocking call "
        f"waits at most {max(0.0, room_s):.0f} s for it, its placement allowance "
        "(KBOX_MCP_PLACEMENT_S)")


async def _await_gpu_app(st=None, timeout=None, allowance=None) -> float:
    """On Modal, wait until KernelBox's GPU app is ready for this router.
    -> the seconds the wait took out of the call's placement allowance.

    An async batch waits as long as the app may take (KBOX_GPU_APP_WAIT_S). A
    blocking call is one HTTP request under the router's cap and still needs
    its task budget after this wait. The import is a placement delay, so it
    spends the placement allowance the dispatch then loses (``allowance``):
    the request is never longer than task + placement. Past that it is refused
    with the import's words, before Modal's cap would cut it wordlessly."""
    from kernelbox.backends import get_config
    if get_config().gpu != "modal":
        return 0.0
    from kernelbox import gpu_app_state
    # A server with no deploy build has no GPU app of its own: the dispatch's own check covers it.
    if gpu_app_state.router_build() is None or gpu_app_state.ready_cached():
        return 0.0
    from kernelbox import _progress as _dispatch_progress
    blocking = not _in_batch_job()
    last: dict = {}

    def note(**info):
        last.update(info)
        _dispatch_progress.note("gpu_app", **info)
    t0 = time.monotonic()
    charged = 0.0
    if not blocking:
        await gpu_app_state.wait_ready_async(context="gpu dispatch", note=note)
    else:
        from kernelbox.mcp import settings as _ks
        has_budget = st is not None and timeout and timeout > 0
        if not has_budget:
            placement = 0.0
        elif allowance is not None:
            placement = float(allowance)
        else:
            placement = _placement_allowance_s(st, "modal", timeout)
        call_wait = (float(timeout) + placement if has_budget
                     else float(st.settings.modal_call_timeout_s) if st is not None else 0.0)
        cap = float(_ks.modal_request_timeout_s())
        if has_budget:
            # Only out of the placement allowance, so the request is never longer
            # than without an import, and never past the router's request cap.
            spare = 0.0
            room = min(placement, max(0.0, cap - 30.0 - float(timeout)))
        else:
            spare = max(0.0, cap - call_wait - 30.0)
            room = spare
        # One state read first (bounded and charged like the wait): a ready app goes at once.
        try:
            verdict, info = await asyncio.wait_for(
                gpu_app_state.check_async(), timeout=max(room, _GPU_APP_READ_S))
        except asyncio.TimeoutError:
            raise gpu_app_state.GpuAppNotReady(
                f"cannot read KernelBox's GPU app state (Modal Dict {gpu_app_state.STATE_DICT!r}) "
                f"within {max(room, _GPU_APP_READ_S):.0f} s: retry, or use submit_cubin_batch, "
                "which waits for it") from None
        if verdict == "refuse":
            raise gpu_app_state.GpuAppNotReady(info["message"])
        if verdict == "wait":
            left = room - (time.monotonic() - t0)
            if left <= 0:
                raise _gpu_app_import_refusal(info.get("importing_s"), room)
            try:
                await asyncio.wait_for(
                    gpu_app_state.wait_ready_async(context="gpu dispatch", note=note), timeout=left)
            except asyncio.TimeoutError:
                raise _gpu_app_import_refusal(
                    last.get("importing_s", (info.get("importing_s") or 0.0) + left),
                    room) from None
        charged = min(placement, max(0.0, time.monotonic() - t0 - spare))
    if last:
        # The job keeps the wait (gpu_app_wait_s) apart from the GPU queue's.
        note(state="ready", waited_s=round(time.monotonic() - t0, 3),
             message="GPU app ready")
    return charged


async def _wait_holding_slot(fut, wait_s: float, *away: "gpu_broker.WaitClock") -> set:
    """Wait for ``fut`` until it has held the GPU slot for ``wait_s`` s. Each of ``away`` clocks time
    the dispatch spent off the GPU: the slot it lent to the profiler's line, or its waits for a
    broker turn. That time, from here on, does not count. -> the done set, empty when the wait ran
    out."""
    def off_s() -> float:
        return sum(clock.seconds() for clock in away)
    t0, off0 = time.monotonic(), off_s()

    def left_s() -> float:
        return wait_s - (time.monotonic() - t0 - (off_s() - off0))
    left = left_s()
    while left > 0:
        before = off_s()
        gone = [clock.stopped() for clock in away if clock.running]
        if gone:
            # While the dispatch is away its budget stands still: wait for it to come back, then
            # for what is left.
            try:
                done, _ = await asyncio.wait({fut, *gone}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for back in gone:
                    back.cancel()
            if fut in done:
                return {fut}
        else:
            done, _ = await asyncio.wait({fut}, timeout=left)
            if done:
                return done
            if off_s() <= before:   # no time off the GPU in that wait: it has run out
                return set()
        left = left_s()
    return set()


@_watch_local_lease
async def _run_with_gpu(
        st, fn, *args, timeout=None,
        refund_on_queue_reject: bool = True,
        lease_wait: bool = True, **kwargs):
    """Run ``fn`` holding a GPU slot, under its timeout. -> (result, queue wait).

    A stopped or timed-out caller stops the dispatch where it can; the slot
    stays owned until the dispatch has really ended. A blocking Modal call is
    refused before it runs when its waits left too little of its deadline."""
    agent = auth.agent_id_var.get()
    call_t0 = queue_t0 = time.monotonic()
    job_row = st.gpu_jobs.open(agent)

    sched_ticket = None
    acquired_gpu_slot = False
    queue = st.gpu_queue
    thread_future = None
    cancel_scope = cancel_token = budget_token = give_up_token = None
    preempt_evt = None
    admission = on_wait = None
    parked = never_ran = False      # in the waiting pool; cut at its placement allowance
    held_type = None                # the GPU type whose per-type place this call holds
    ended = None                    # why the call ended while its work may still run (gpu_queue)
    # A person's call ceiling counts only time holding the GPU slot, so the time a profile lends
    # its slot away while it waits for the profiler (lend_slot .. resume_slot) does not count.
    lent = gpu_broker.WaitClock()
    # Its waits between items for a broker turn (gpu_broker.TURN_WAIT): queue time, not GPU work.
    turn_wait = gpu_broker.WaitClock()

    try:
        # The daily spend cap (spend.py), only where the GPU queue admits.
        if queue is not None:
            admission = spend.admission(st, kwargs.get("gpu_type"), kwargs.get("posture"))
        from kernelbox.backends import get_config
        _backend = get_config().gpu
        # The import and the dispatch share this budget's placement allowance.
        allowance0 = _placement_allowance_s(st, _backend, timeout) if timeout and timeout > 0 else 0.0
        deadline = _request_deadline(st, _backend, timeout, allowance0, call_t0)
        # Before admission: waiting for the GPU app's import holds no slot.
        try:
            import_charged = await _await_gpu_app(st, timeout, allowance0)
        except Exception as exc:
            from kernelbox import gpu_app_state
            if isinstance(exc, gpu_app_state.GpuAppNotReady) and refund_on_queue_reject:
                from kernelbox.mcp import limits
                limits._refund_rate_limit(st, agent)
            raise
        need = _run_need_s(timeout) if deadline is not None else 0.0

        def refused(in_line: bool, now: float) -> GPURefusal:
            # Before any GPU work, so the token comes back as on a full queue.
            if refund_on_queue_reject:
                from kernelbox.mcp import limits
                limits._refund_rate_limit(st, agent)
            return _deadline_refusal(import_s=queue_t0 - call_t0, queue_s=now - queue_t0,
                                     total_s=deadline - call_t0, need_s=need, in_line=in_line)

        queue_t0 = time.monotonic()
        if queue is not None:
            on_wait = _waiting_note(st, job_row) if admission is not None else None
            # On Modal the slot also takes a place of the call's GPU type (the queue's per_type,
            # KBOX_MODAL_GPU_MAX_CONTAINERS), held until the call has really ended.
            type_key = (gpu_type_key(kwargs.get("gpu_type"))
                        if getattr(queue, "per_type", None) else None)
            if type_key is not None and on_wait is None and queue.type_busy(type_key):
                st.gpu_jobs.waiting_for(job_row, f"the {type_key} GPU, which another call holds "
                                                 "(KBOX_MODAL_GPU_MAX_CONTAINERS)")
            admit = functools.partial(_admit_gpu, st, queue, agent, lease_wait=lease_wait,
                                      refund=refund_on_queue_reject, admission=admission,
                                      on_wait=on_wait, gpu_type=type_key)
            if deadline is None:
                sched_ticket = await admit()
            else:
                # A blocking Modal call stays in line only while its deadline
                # still leaves _RUN_SHARE_LEFT of its run time.
                room = deadline - _RUN_SHARE_LEFT * need - queue_t0
                if room <= 0:
                    raise refused(False, time.monotonic())
                try:
                    sched_ticket = await asyncio.wait_for(admit(), timeout=room)
                except asyncio.TimeoutError:
                    raise refused(True, time.monotonic()) from None
            acquired_gpu_slot = True
            held_type = type_key

        admitted_at = time.monotonic()
        queue_wait = admitted_at - queue_t0
        if deadline is not None and deadline - admitted_at < _RUN_SHARE_LEFT * need:
            raise refused(False, admitted_at)
        if admission is not None:
            # The worst case the dispatch can bill: its whole wait, then the pool's window.
            if deadline is not None:
                worst_s = deadline - admitted_at
            elif timeout and timeout > 0:
                # the whole wait, a submit_cubin_batch job's placement wait included, because
                # release settles the dispatch's whole wall time
                worst_s = float(timeout) + max(0.0, allowance0 - import_charged)
            else:
                worst_s = float(st.settings.modal_call_timeout_s)
            await admission.fresh()
            try:
                admission.start(worst_s)
            except spend.Busy:
                if refund_on_queue_reject:
                    from kernelbox.mcp import limits
                    limits._refund_rate_limit(st, agent)
                raise
        st.gpu_jobs.running(job_row)
        from kernelbox import _progress as _dispatch_progress
        _dispatch_progress.note("admitted", queue_wait_s=round(queue_wait, 3))
        wait_s = cut = None
        if timeout and timeout > 0:
            # Modal's own function timeout counts only execution, and placing a
            # cold B200 takes 170-300 s: only this wait charges it to the task.
            if deadline is None:
                allowance = max(0.0, allowance0 - import_charged)
                wait_s = float(timeout) + allowance
                cut = {"timeout": float(timeout), "placement_s": allowance,
                       "import_s": import_charged}
            else:
                wait_s = max(0.0, deadline - time.monotonic())
                cut = _deadline_shares(timeout, deadline - call_t0,
                                       queue_t0 - call_t0, queue_wait)
        if _backend == "modal":
            from kernelbox._gpu_client import (_AsyncCancelScope, _CANCEL_SCOPE, _GIVE_UP_AT,
                                               _TASK_BUDGET_S)
            cancel_scope = _AsyncCancelScope()
            cancel_token = _CANCEL_SCOPE.set(cancel_scope)
            if timeout and timeout > 0:
                budget_token = _TASK_BUDGET_S.set(float(timeout))
                # nothing reads a result after this wait, so a GPU call that starts later
                # refuses itself (kernelbox._gpu_cancel)
                give_up_token = _GIVE_UP_AT.set(time.time() + wait_s)
        _note_running(_backend)
        if inspect.iscoroutinefunction(fn):
            thread_future = asyncio.ensure_future(fn(*args, **kwargs))
        elif _backend == "local":
            # A caller that stops waiting sets this: the session kills the
            # worker and the slot frees in ~0.1 s, not when the kernel finishes.
            preempt_evt = threading.Event()
            outer_progress = _dispatch_progress.PROGRESS.get()

            def profiler_progress(event, **info):
                _note_dispatch_wait(st.gpu_jobs, job_row, event, info)
                if outer_progress is not None:
                    outer_progress(event, **info)
                if event == "item_done":
                    _offer_turn(st.gpu_lease, info.get("done"), info.get("total"))

            # A progress observer does not turn a blocking dispatch into an async batch.
            # Batch rules are carried by the outer hook, including when there is no hook.
            profiler_progress.blocking = not _in_batch_job()
            import contextlib
            import concurrent.futures
            from kernelbox import profiler_lock
            from kernelbox._worker_ipc import WorkerPreemptedError
            loop = asyncio.get_running_loop()

            async def lend_slot():
                nonlocal acquired_gpu_slot, sched_ticket
                if preempt_evt.is_set():
                    raise WorkerPreemptedError('Cancelled before profiler admission.')
                if acquired_gpu_slot:
                    watch = _lease_watch.get()
                    if watch is not None:
                        watch.held(False)
                    _release_gpu_slot(st, queue, agent, sched_ticket)
                    acquired_gpu_slot, sched_ticket = False, None
                    lent.start()

            async def resume_slot(state, deadline):
                nonlocal acquired_gpu_slot, sched_ticket
                if not preempt_evt.is_set() and queue is not None:
                    def queued():
                        state['waited'] = True
                        st.gpu_jobs.waiting(job_row, 'a GPU')
                    # A free slot is taken without yielding. Only a real wait changes the row.
                    note = loop.call_soon(queued)
                    # Its wait for the co-tenant's lease (a broker drain) is queue time for every
                    # caller (turn_wait), not time its slot was lent away.
                    turn_before = turn_wait.seconds()
                    try:
                        async with asyncio.timeout(max(0.0, deadline - time.monotonic())):
                            sched_ticket = await _admit_gpu(
                                st, queue, agent, lease_wait=lease_wait, requeue=True,
                                refund=False, admission=admission, clocks=(lent, turn_wait))
                        acquired_gpu_slot = True
                    except asyncio.TimeoutError:
                        from kernelbox._worker_ipc import WorkerStartError
                        if turn_wait.seconds() > turn_before:
                            raise WorkerStartError(
                                "Timed out waiting for the GPU's co-tenant to give KernelBox its "
                                "turn (KBOX_GPU_BROKER or KBOX_GPU_LEASE) before profiling. This "
                                "item did not run; retry profiling shortly.",
                                code='profiler_busy', retryable=True) from None
                        raise WorkerStartError(
                            'Timed out waiting for a local GPU slot before profiling. '
                            'Nothing ran; retry profiling shortly.',
                            code='profiler_busy', retryable=True) from None
                    finally:
                        note.cancel()
                        # Back, or given up on its slot: either way no longer lent away, so a
                        # person's ceiling counts again (a raise here leaves the dispatch running).
                        lent.stop()
                    if preempt_evt.is_set():
                        _release_gpu_slot(st, queue, agent, sched_ticket)
                        acquired_gpu_slot, sched_ticket = False, None
                if preempt_evt.is_set():
                    raise WorkerPreemptedError('Cancelled during profiler admission.')

            def on_loop(coro):
                pending = asyncio.run_coroutine_threadsafe(coro, loop)
                while True:
                    try:
                        return pending.result(timeout=0.02)
                    except concurrent.futures.TimeoutError:
                        if preempt_evt.is_set():
                            pending.cancel()
                            raise WorkerPreemptedError('Cancelled during profiler admission.')

            @contextlib.contextmanager
            def profiler_admission(deadline):
                on_loop(lend_slot())
                state = {'waited': False}
                yield state
                on_loop(resume_slot(state, deadline))

            progress_token = _dispatch_progress.PROGRESS.set(profiler_progress)
            wait_token = profiler_lock.WAIT_SCOPE.set(profiler_admission)
            turn_token = gpu_broker.TURN_WAIT.set(turn_wait)
            try:
                thread_future = asyncio.ensure_future(asyncio.to_thread(
                    call_with_preempt_event(fn, preempt_evt, args, kwargs)))
            finally:
                gpu_broker.TURN_WAIT.reset(turn_token)
                profiler_lock.WAIT_SCOPE.reset(wait_token)
                _dispatch_progress.PROGRESS.reset(progress_token)
        else:
            thread_future = asyncio.ensure_future(
                asyncio.to_thread(fn, *args, **kwargs))

        st.gpu_jobs.killable(job_row, cancel_scope is not None or preempt_evt is not None)
        if wait_s is not None:
            # Admission and execution share the advertised wall-clock bound. The worker's
            # kernel timeout still starts only after its profiler has actually launched.
            job = _batch_job_var.get() if _backend == "modal" and acquired_gpu_slot else None
            unplaced_s = None
            if job is None and auth._is_person():
                done = await _wait_holding_slot(thread_future, wait_s, lent, turn_wait)
            elif job is None:
                done = await _wait_holding_slot(thread_future, wait_s, turn_wait)
            else:
                slot = {"held": True, "ticket": sched_ticket, "parked": False}
                try:
                    done, unplaced_s = await _wait_parked(
                        st, queue, agent, slot, job, thread_future, wait_s, cut["placement_s"])
                finally:
                    acquired_gpu_slot, sched_ticket = slot["held"], slot["ticket"]
                    parked = slot["parked"]
            if not done:
                if unplaced_s is not None:
                    never_ran = True
                    _stop_abandoned(thread_future, preempt_evt, cancel_scope)
                    raise _placement_cut(unplaced_s, job.gpu_type or job.gpu_label, allowance0)
                waits, what = st.gpu_jobs.wait_state(job_row)
                if _backend == 'local' and waits:
                    from kernelbox._undead_workers import UNDEAD_WAITING_FOR
                    from kernelbox._worker_ipc import WorkerStartError
                    refusal = _recovery_refusal(job_row, what)
                    if refusal is not None:     # held back by a killed worker that still lives
                        _stop_abandoned(thread_future, preempt_evt, cancel_scope)
                        raise refusal
                    if what != UNDEAD_WAITING_FOR:
                        _stop_abandoned(thread_future, preempt_evt, cancel_scope)
                        raise WorkerStartError(
                            f"Profile admission timed out after {wait_s:g} s waiting for "
                            f"{what if what is not None else 'a GPU'}. Retry profiling shortly.",
                            code='profiler_busy', retryable=True)
                raise _evaluation_timeout(
                    stopped=_stop_abandoned(thread_future, preempt_evt, cancel_scope),
                    gpu_type=kwargs.get("gpu_type"),
                    **({} if job is None else {
                        "knob": (None if getattr(job, "placement_wait_s", None) is not None
                                 else "KBOX_MCP_ASYNC_PLACEMENT_S"),
                        "job_allowance_s": allowance0}), **cut)

        result = await asyncio.shield(thread_future)
        if not st.gpu_lease.turn_kept():
            _note_undrained()
        return result, queue_wait + turn_wait.seconds()
    except BaseException as exc:
        # whatever ends the wait while the dispatch may still run stops it, not only a cancel
        _stop_abandoned(thread_future, preempt_evt, cancel_scope)
        ended = _ended_why(exc, job_row)
        if not acquired_gpu_slot and auth._is_person() and not getattr(exc, "all_people", False):
            # it ended before its admission, other than refused for a place, which it keeps
            give_up_place(st)
        raise
    finally:
        if budget_token is not None:
            _TASK_BUDGET_S.reset(budget_token)
        if give_up_token is not None:
            _GIVE_UP_AT.reset(give_up_token)
        if cancel_token is not None:
            _CANCEL_SCOPE.reset(cancel_token)
        _end_gpu_dispatch(st, queue, agent, sched_ticket, acquired_gpu_slot,
                          thread_future, job_row, admission, parked=parked, ran=not never_ran,
                          ended=ended, gpu_type=held_type)
        auth._reset_request_gpu_prefs()


# Background batches yield the slot at item boundaries. The priority queue
# orders only the waiting line, so a human arriving after a 32-item campaign
# batch waited for all of it (26.5 s measured on the B300). A background batch
# therefore runs in chunks under one ticket and, between chunks, hands the slot
# to a parked human (or, if bulk, to a short whole-step run), re-acquiring with
# ``requeue``: it keeps its place and sees only latency. Cuts never separate an
# item from the earlier item it references (one_off_run resolves references
# inside one worker call); the index is rebased for the worker and restored in
# the echo. A human batch is never chunked.
def _batch_yield_active(st, n_items: int) -> bool:
    """Whether this ``run_cubin_batch`` runs chunked: priority scheduler,
    llm class, chunking on, and the local backend (a Modal batch is one
    container dispatch)."""
    if n_items < 1 or not isinstance(st.gpu_queue, _PriorityGPUQueue):
        return False
    if auth._effective_actor_class() != "llm":
        return False
    if st.settings.bg_chunk_items <= 0:
        return False
    from kernelbox.backends import get_config
    return get_config().gpu == "local"


def _reference_specs(pl) -> list:
    """``repeat.reference``, ``numscope.truth`` and ``outputs[].reference``: how ``pl`` reads
    an earlier item."""
    from kernelbox._run_repeat import output_references
    from kernelbox.one_off_run import numscope_truth, repeat_reference
    return [spec for spec in (repeat_reference(pl), numscope_truth(pl), *output_references(pl))
            if spec is not None]


def _batch_chunks(payloads, chunk_items: int) -> list:
    """``(start, end)`` slices of at least ``chunk_items`` items that no
    reference crosses. A malformed reference keeps the batch whole, so the
    worker raises its own error."""
    n = len(payloads)
    if n < 2 or chunk_items <= 0:
        return [(0, n)]
    reach = list(range(n))            # reach[j] = lowest item j depends on
    for j, pl in enumerate(payloads):
        for ref in _reference_specs(pl):
            k = ref.get("item") if isinstance(ref, dict) else None
            if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k < j:
                return [(0, n)]
            reach[j] = min(reach[j], k)
    # A cut before item k is legal iff no item at or after k reaches below k.
    suffix_min = [n] * (n + 1)
    for j in range(n - 1, -1, -1):
        suffix_min[j] = min(reach[j], suffix_min[j + 1])
    chunks, start = [], 0
    for k in range(1, n):
        if k - start >= chunk_items and suffix_min[k] >= k:
            chunks.append((start, k))
            start = k
    chunks.append((start, n))
    return chunks


def _rebase_chunk(payloads, start: int, end: int) -> list:
    """One chunk's items with their references made chunk-relative; copies
    only the dicts it changes."""
    part = payloads[start:end]
    if start == 0:
        return list(part)
    out = []
    for pl in part:
        rep = pl.get("repeat") if isinstance(pl, dict) else None
        ref = rep.get("reference") if isinstance(rep, dict) else None
        if isinstance(ref, dict) and isinstance(ref.get("item"), int):
            pl = dict(pl, repeat=dict(rep, reference=dict(ref, item=ref["item"] - start)))
        ns = pl.get("numscope") if isinstance(pl, dict) else None
        truth = ns.get("truth") if isinstance(ns, dict) else None
        if isinstance(truth, dict) and isinstance(truth.get("item"), int):
            pl = dict(pl, numscope=dict(ns, truth=dict(truth, item=truth["item"] - start)))
        outs = pl.get("outputs") if isinstance(pl, dict) else None
        if isinstance(outs, list) and any(
                isinstance(o, dict) and isinstance(o.get("reference"), dict)
                and isinstance(o["reference"].get("item"), int) for o in outs):
            pl = dict(pl, outputs=[
                dict(o, reference=dict(o["reference"], item=o["reference"]["item"] - start))
                if isinstance(o, dict) and isinstance(o.get("reference"), dict)
                and isinstance(o["reference"].get("item"), int) else o for o in outs])
        out.append(pl)
    return out


#: The worker's texts that name another item by its chunk-relative index. Only
#: these are shifted: an error may quote the user's own text (a compile log).
_ITEM_PHRASES = (
    re.compile(r"\bitem (\d+)(?= failed \(see its error\))"),
    re.compile(r"(?<=\.reference: )item (\d+)(?= recorded no outputs| has \d+ outputs?\b)"),
)


def _rebase_item_text(text, start: int):
    if not start or not isinstance(text, str):
        return text
    for pat in _ITEM_PHRASES:
        text = pat.sub(lambda m: f"item {int(m.group(1)) + start}", text)
    return text


def _restore_reference_echo(results: list, start: int) -> None:
    """Undo ``_rebase_chunk`` in the echo and the texts, so items are named as
    an unsplit call would name them."""
    if start == 0:
        return
    from kernelbox.one_off_run import (numscope_truth_label,
                                       numscope_truth_missing_text)
    for r in results:
        if not isinstance(r, dict):
            continue
        if "error" in r:
            r["error"] = _rebase_item_text(r["error"], start)
        rep = r.get("repeat")
        ref = rep.get("reference") if isinstance(rep, dict) else None
        if isinstance(ref, dict) and isinstance(ref.get("item"), int):
            ref["item"] += start
        rc = r.get("reference_compare")
        for ent in (rc.get("outputs") or () if isinstance(rc, dict) else ()):
            if isinstance(ent, dict) and isinstance(ent.get("item"), int):
                ent["item"] += start
        ns = r.get("numscope") if isinstance(r, dict) else None
        truth = ns.get("truth") if isinstance(ns, dict) else None
        if isinstance(truth, dict) and isinstance(truth.get("item"), int):
            # Regenerated from their one producer (an exact match, never a pattern rewrite).
            old, old_err = (numscope_truth_label(truth["item"]),
                            numscope_truth_missing_text(truth["item"]))
            truth["item"] += start
            if ns.get("error") == old_err:
                ns["error"] = numscope_truth_missing_text(truth["item"])
            for case in ns.get("cases") or []:
                if isinstance(case, dict) and case.get("truth") == old:
                    case["truth"] = numscope_truth_label(truth["item"])
                    for out in case.get("outputs") or []:
                        if isinstance(out, dict) and out.get("truth") == old:
                            out["truth"] = case["truth"]


#: The most chunks one merged background call holds: a whole-step run that
#: arrives during it waits for at most this many.
_BG_MERGE_MAX = 8


class _BgMergeSizer:
    """How many chunks the next backend call of a background batch merges,
    toward ``target_s`` (``KBOX_MCP_SCHED_BG_CHUNK_S``; 0 = one per call).

    A call of k chunks is predicted at ``one_s + (k - 1) * extra_s``: a
    per-item rule alone never merges when a fixed cost dominates. ``one_s``
    is the cheapest one-chunk call; ``extra_s`` the dearest call of any size
    less ``one_s``, since a call cannot say which chunk was dear. So one hang
    stops merging for the rest of the batch. Nothing decays (that costs speed
    only); growth is at most a doubling per call, from one after a hand-over."""

    def __init__(self, target_s: float):
        self.target_s = max(0.0, float(target_s or 0.0))
        self.one_s: float | None = None
        self.dearest_s = 0.0
        self.size = 1

    def restart(self) -> None:
        self.size = 1

    def killed(self, took: float) -> None:
        # A killed call cost at least ``took``: it must not merge again as if cheap.
        if self.target_s > 0:
            self.dearest_s = max(self.dearest_s, max(0.0, float(took)))

    @property
    def extra_s(self) -> float:
        return max(0.0, self.dearest_s - (self.one_s or 0.0))

    def observe(self, k: int, took: float) -> None:
        if self.target_s <= 0 or k < 1:
            return
        took = max(0.0, float(took))
        if k == 1:
            self.one_s = took if self.one_s is None else min(self.one_s, took)
        elif self.one_s is None:          # a whole step's first call: k chunks
            self.one_s = took / k         # under-reads the fixed cost: errs small
        self.dearest_s = max(self.dearest_s, took)
        extra = self.extra_s
        if self.one_s >= self.target_s:
            fit = 1
        elif extra <= 0:
            fit = _BG_MERGE_MAX
        else:
            fit = 1 + int((self.target_s - self.one_s) / extra)
        self.size = max(1, min(2 * k, fit, _BG_MERGE_MAX))


#: The protection window's ceiling: grown to 60 s, it made humans wait the
#: whole window (56 s measured). It only lets a sub-second item finish.
_BG_PROTECT_CAP_S = 2.0
#: Past twice the kill budget the window doubles past the cap; at this the chunk runs to the end.
_BG_PROTECT_UNCAPPED_MAX_S = 3600.0


def _bg_protect_window_s(attempt: int, preempt_max: int, protect_s: float) -> float | None:
    """How long attempt ``attempt`` of a chunk is protected from a human's
    kill: 0.0 while the kill budget lasts, then a doubling window capped at
    ``_BG_PROTECT_CAP_S`` for as many attempts again, then the same window
    doubling with no cap; None never preemptible. So every chunk finishes after
    a bounded number of kills, however long it is, and a person's wait grows
    only as the agent loses more work (with the eval cap off,
    a chunk longer than the cap would be killed by every
    arriving person and never finish)."""
    if preempt_max <= 0:
        return None
    if attempt < preempt_max:
        return 0.0
    if protect_s <= 0:
        return None
    if attempt < 2 * preempt_max:
        return min(_BG_PROTECT_CAP_S, protect_s * (2 ** min(attempt - preempt_max, 64)))
    # go on doubling from the last capped window, so the first uncapped one is twice it; once
    # it would pass the ceiling (or the exponent saturates) the chunk runs to the end, so a
    # chunk longer than the ceiling, or a tiny protect_s, still finishes
    k = attempt - 2 * preempt_max + 1
    last = min(_BG_PROTECT_CAP_S, protect_s * (2 ** min(preempt_max - 1, 64)))
    window = last * (2 ** min(k, 64))
    if k >= 64 or window >= _BG_PROTECT_UNCAPPED_MAX_S:
        return None
    return window


def call_with_preempt_event(fn, evt, args, kwargs):
    """``fn`` for ``asyncio.to_thread`` with PREEMPT_EVENT set in the thread's
    own context only, so the event never leaks into another request. For a
    person-tier caller it also stops the dispatch's jailed compiles
    (include_jail.STOP): a compile reads no worker IPC, so without it a
    kernel_source compile held the GPU slot up to its 900 s."""
    from kernelbox._worker_ipc import PREEMPT_EVENT
    from kerneltools import include_jail
    stop_compiles = auth._is_person()

    def run():
        tok = PREEMPT_EVENT.set(evt)
        stop = include_jail.STOP.set(evt) if stop_compiles else None
        try:
            return fn(*args, **kwargs)
        finally:
            if stop is not None:
                include_jail.STOP.reset(stop)
            PREEMPT_EVENT.reset(tok)
    return run


#: How often a running chunk looks for a parked human: 0.1 s cost every
#: interactive run ~50 ms of polling latency; 0.02 s costs nothing measurable.
_YIELD_POLL_S = 0.02


def _cap_eval_timeouts(st, payloads) -> dict | None:
    """Clamp a caller's ``eval_timeout_s`` down to the ceiling its tier or class has, in place.
    -> what the reply says about it, or None:

    - a person-tier caller: ``{"person_limits": [one per payload]}`` (:func:`_hold_person_launches`),
      which ``_dispatch_run_cubin`` puts on each item's result, clamped or not.
    - an llm-class caller on the priority scheduler, when ``KBOX_MCP_BG_EVAL_TIMEOUT_MAX_S`` is set:
      the envelope keys ``eval_timeout_cap_s`` and ``eval_timeout_capped_items`` when any item was
      clamped. A hung fuzz kernel at 20 s took a third of all B300 slot time; no kernel needs more
      than a couple of seconds per launch."""
    if auth._is_person():
        return {"person_limits": _hold_person_launches(st, payloads)}
    cap = _background_eval_cap(st)
    from kernelbox import run_sanitizer
    # the deploy-wide sanitizer gives every item the evaluator's sanitizer floor (see below)
    if cap is None or run_sanitizer.deploy_wide():
        return None
    n = 0
    for pl in payloads:
        if not isinstance(pl, dict):
            continue
        # A coredump or sanitizer item has its own higher watchdog floor in the
        # evaluator: a cap here would be overridden and misreported.
        if (pl.get("coredump") not in (None, False)
                or pl.get("sanitizer") not in (None, False)):
            continue
        t = pl.get("eval_timeout_s")
        if isinstance(t, (int, float)) and not isinstance(t, bool) and t > cap:
            pl["eval_timeout_s"] = cap
            n += 1
    if not n:
        return None
    return {"eval_timeout_cap_s": cap, "eval_timeout_capped_items": n}


def _background_eval_cap(st) -> float | None:
    """``KBOX_MCP_BG_EVAL_TIMEOUT_MAX_S`` when it holds for this caller: an llm-class caller on the
    priority scheduler, with the setting set. Else None."""
    if not isinstance(st.gpu_queue, _PriorityGPUQueue) or auth._effective_actor_class() != "llm":
        return None
    return st.settings.bg_eval_timeout_max_s


def _hold_person_launches(st, payloads) -> list:
    """Hold a person-tier caller's items to the GPU time one worker wait of theirs may take, in
    place. -> per payload ``{"limit_s", "kind", "call_s", "clamped"}`` (None for a non-dict), which
    the reply puts on the item's result so KernelScope can word a cut in the person's terms.

    A personal install's one GPU runs one job at a time for its owner and every person, so
    an item's watchdog is at most ``KBOX_MCP_PERSON_EVAL_TIMEOUT_MAX_S`` (kind "launch"), except:

    - an item that carries a benchmark waits for a whole chained sample under that one watchdog (a
      1024-launch sample of a 20 ms kernel takes 20 s), and nothing here can tell that wait from a
      single launch, so its limit is the call ceiling ``KBOX_MCP_PERSON_GPU_CALL_MAX_S`` (kind "call");
    - the evaluator never lets a sanitizer item's watchdog below 30 s, a coredump item's below 15 s,
      or any item's below 30 s under the deploy-wide sanitizer, so that floor is the limit when it is
      higher (kind "sanitizer" or "coredump").

    An llm-class caller's lower background cap lowers the limit too, never below the floor, so no
    item escapes both. An item that names no eval_timeout_s gets the worker's own default
    (``KBOX_KERNEL_TIMEOUT_S``, 0.75 s unless an operator raised it), which is written in as the
    limit when it is higher. The call ceiling itself is the dispatch's deadline (_dispatch_run_cubin).

    This runs on KernelBox's event loop, so nothing it imports may load torch: the worker spawner's
    import does, and froze every caller until torch had loaded."""
    from kernelbox import run_sanitizer
    from kernelbox._run_buffers import _COREDUMP_MIN_TIMEOUT_S, _SANITIZER_MIN_TIMEOUT_S
    from kernelbox.one_off_run import EVAL_TIMEOUT_MAX_S
    from kernelbox._worker_ipc import _default_kernel_timeout_s
    from kerneltools.include_jail import JAIL_ENV, jail_required
    launch_s = st.settings.person_eval_timeout_max_s
    call_s = st.settings.person_gpu_call_max_s
    background_s = _background_eval_cap(st)
    sanitized_everywhere = run_sanitizer.deploy_wide()
    # a person's source compiles only where the call ceiling can stop it: in the include jail's
    # child (call_with_preempt_event), never in NVRTC in this process
    unjailed = person_call_ceiling(st) is not None and not jail_required()
    limits = []
    for pl in payloads:
        if not isinstance(pl, dict):
            limits.append(None)
            continue
        if unjailed and pl.get("kernel_source") is not None:
            raise ValueError(
                "kernel_source is off for a person on this KernelBox: a person's source compiles "
                "only in the include jail, which can be stopped at the call's "
                f"{call_s:g} s limit, and the operator turned the jail off ({JAIL_ENV}=off). "
                "Send a built cubin instead (cubins).")
        kind, base = ("call", call_s) if pl.get("benchmark") is not None else ("launch", launch_s)
        if background_s is not None and background_s < base:
            kind, base = "launch", background_s
        if sanitized_everywhere or pl.get("sanitizer") not in (None, False):
            floor_kind, floor = "sanitizer", _SANITIZER_MIN_TIMEOUT_S
        elif pl.get("coredump") not in (None, False):
            floor_kind, floor = "coredump", _COREDUMP_MIN_TIMEOUT_S
        else:
            floor_kind, floor = None, 0.0
        if floor > base:
            kind, base = floor_kind, floor
        # the worker clamps an asked watchdog to its own most, so the limit never names more
        limit = min(base, EVAL_TIMEOUT_MAX_S)
        asked = pl.get("eval_timeout_s")
        would = max(float(_default_kernel_timeout_s() if asked is None else asked), floor)
        clamped = would > limit
        if clamped:
            pl["eval_timeout_s"] = limit
        limits.append({"limit_s": limit, "kind": kind, "call_s": call_s, "clamped": clamped})
    return limits


def person_call_ceiling(st) -> float | None:
    """``KBOX_MCP_PERSON_GPU_CALL_MAX_S`` when it holds this call: a person-tier caller on the local
    backend. Else None.

    The call's wait counts only time holding the GPU slot: it starts once the call is admitted,
    pauses while a profile lends its slot away (_wait_holding_slot), and on the yielding path counts
    killed attempts too. At its end the worker is killed through its preempt event (_run_with_gpu,
    _stop_abandoned). On Modal a blocking call's one deadline covers its import, queue and placement
    as well as the run, so a ceiling there would count time that holds no GPU: a person's call keeps
    the timeout it had before the reported case."""
    from kernelbox.backends import get_config
    if not auth._is_person() or get_config().gpu != "local":
        return None
    return st.settings.person_gpu_call_max_s


def _person_host_memory_reach() -> "tuple[str, str] | None":
    """Why a person's kernel on this machine is not known to reach device memory alone, as (code,
    words), or None. Every GPU's driver must say a kernel reaches device memory alone
    (locality_facts.host_memory_reach), read by the server itself in a process without the worker's
    switch. A GPU that reads 1 only because the driver's HMM is on passes when the worker binary
    carries the switch, which turns HMM off for the worker's own process and runs a kernel only once
    the driver confirms it on every UVM file (src/worker/worker_uvm.c, _worker_ipc._worker_marks),
    this server has started no worker from a binary without the switch since it started (a pool could
    still hold one), and the operator has not set KBOX_WORKER_PAGEABLE_ACCESS=allow, which lets the
    owner's kernels run where that switch fails. So allow, or a worker binary from before the switch
    (a release swap's other half), opens nothing for a person, and each such reason keeps the code
    pageable_host_memory, since the driver's HMM is what it does not answer. Off x86-64 the switch sets
    nothing (on Grace the GPU reaches host memory through ATS, which no per-process flag turns off), so
    the mark, which every build carries, counts there for nothing. On x86-64 with an nvidia_uvm version
    the switch does not know, the worker itself refuses at its start, after this check."""
    import os
    import platform
    from kernelbox import locality_facts
    from kernelbox._runtime_paths import _find_worker_daemon
    from kernelbox._worker_ipc import _pageable_access_allowed, _started_without_switch, _worker_marks
    beyond_hmm = locality_facts.host_memory_reach(hmm_ok=True)
    if beyond_hmm is not None:
        return beyond_hmm               # a reason the worker's switch does not answer
    reach = locality_facts.host_memory_reach()
    if reach is None or reach[0] != "pageable_host_memory":
        return reach                    # device memory alone, or a second read that no longer shows HMM alone
    # The driver's HMM is the only reason, which the worker's switch answers unless one of these holds
    code, why = reach
    if _pageable_access_allowed():
        return code, (f"{why}, and its operator has set KBOX_WORKER_PAGEABLE_ACCESS=allow, under which a worker "
                      "runs kernels even where it cannot turn that off for itself")
    if platform.machine() != "x86_64":
        return code, (f"{why}, and on this {platform.machine() or 'unnamed'} machine the worker has no switch that "
                      "turns that off for its own process (on Grace the GPU reaches host memory through ATS)")
    try:
        switch = _worker_marks(os.path.realpath(_find_worker_daemon()))[2]
    except OSError:                     # no worker binary found, so no worker starts either
        switch = None
    if switch is None:
        return code, (f"{why}, and this KernelBox could not read its worker binary, so it cannot tell whether the "
                      "worker turns that off for its own process")
    if not switch:
        return code, (f"{why}, and this KernelBox's worker binary is from before the switch that turns that off "
                      "for the worker's own process")
    if _started_without_switch():
        return code, (f"{why}, and this KernelBox has started, or begun to start, a worker from a binary without the "
                      "switch that turns that off for the worker's own process (or one it could not read), which a "
                      "pool may still hold, so it runs a person's kernel on such a GPU again only once it is "
                      "restarted")
    return None


async def person_kernels_stay_on_device() -> None:
    """Refuse a person-tier caller's GPU work on the local backend unless _person_host_memory_reach
    finds no reason, with the start error a worker's own refusal of such a GPU becomes (code
    pageable_host_memory where the driver says a kernel reaches host memory, pageable_access_unknown
    where nothing says it does not, no retry), so only the first names the operator's fix. Each
    dispatch of GPU work calls it first. The first call waits for the driver's read, in a thread;
    later ones take the kept answer.

    Like everything on KernelBox's event loop, it imports nothing that loads torch."""
    import platform
    from kernelbox._worker_ipc import _start_error
    from kernelbox.backends import get_config
    if not auth._is_person() or get_config().gpu != "local":
        return
    refusal = await asyncio.to_thread(_person_host_memory_reach)
    if refusal:
        code, why = refusal
        then = "It runs here once the driver says that a kernel does not reach host memory"
        if code == "pageable_host_memory":
            then = "The host's operator loads nvidia_uvm with uvm_disable_hmm=1"
            if platform.machine() != "x86_64":   # Grace's ATS is not the driver's HMM, and that does not turn it off
                then += " where the driver's HMM is the cause, which on Grace it is not (ATS)"
        raise _start_error(
            "this KernelBox runs a person's kernel only where a kernel reaches device memory alone, "
            f"and {why}. {then}", code, False)


def person_call_timeout(st, timeout: float) -> tuple[float, float | None]:
    """A dispatch's timeout held to :func:`person_call_ceiling`. -> (timeout, the ceiling when it is
    what holds the call, else None)."""
    ceiling = person_call_ceiling(st)
    if ceiling is None:
        return timeout, None
    if timeout is None or timeout >= ceiling:
        return ceiling, ceiling
    return timeout, None


#: What a person's call cut at the call ceiling leads with, so a client (KernelScope's
#: serve/boundary_words.py) can tell it from any other deadline and word it for the person.
PERSON_CALL_MARK = "person_gpu_call_limit"


def person_call_cut(exc: "EvaluationTimeout", ceiling: float, what: str = "call") -> "EvaluationTimeout":
    """The deadline refusal of a person's call that ran into the call ceiling: the same words, led by
    the ceiling, its setting and :data:`PERSON_CALL_MARK`. ``what`` ("call" or "profile") names the
    tool that was cut, so the person is told what to send less of."""
    return EvaluationTimeout(
        f"{PERSON_CALL_MARK}: this KernelBox lets one GPU call of a person hold the GPU for "
        f"{ceiling:g} s (KBOX_MCP_PERSON_GPU_CALL_MAX_S), and this {what} reached it. {exc}",
        queued_id=exc.queued_id, retry_after_s=exc.retry_after_s)


def _chunk_progress(jobs, job_row, start: int, n: int, lease):
    """The progress watcher of one backend call: its waits go on the dispatch's gpu_queue row
    (_note_dispatch_wait), and the outer watcher, when there is one, gets its events with the item
    counts shifted by ``start`` out of all ``n``. Between two items of the batch the co-tenant may
    take its turn (_offer_turn). It keeps the outer watcher's batch rules, none included
    (gpu_queue._in_batch_job)."""
    from kernelbox import _progress
    outer = _progress.PROGRESS.get()

    def note(event, **info):
        _note_dispatch_wait(jobs, job_row, event, info)
        done = info.get("done") if event == "item_done" else None
        if outer is not None:
            if type(done) is int:
                outer(event, **dict(info, done=start + done, total=n))
            else:
                outer(event, **info)
        if type(done) is int and done > 0:     # a chunk's start is its predecessor's end
            _offer_turn(lease, start + done, n)
    note.blocking = not _in_batch_job()
    return note


@_watch_local_lease
async def _run_batch_with_gpu_yielding(st, fn, payloads, chunks, *, timeout=None,
                                       label: str = "run_cubin_batch",
                                       lease_wait: bool = True,
                                       merge_s: float = 0.0, **kwargs):
    """``_run_with_gpu`` for a background batch that hands the slot to a human:
    between chunks it releases and re-acquires (``requeue``); mid-chunk it
    polls every ``_YIELD_POLL_S`` and kills the worker through its preempt
    event when a human waits, re-running the chunk after re-admission. After
    ``KBOX_MCP_SCHED_BG_PREEMPT_MAX`` kills a chunk is protected for a
    doubling window, so it still completes. Only a sync ``fn`` is preemptible.
    ``merge_s`` > 0 merges chunks into one call (``_BgMergeSizer``).

    -> ``(results, queue_wait, info)``: ``info`` counts yields, preempts,
    the completed ``backend_s`` and every call started. ``timeout`` bounds
    productive time only, never time yielded or killed attempts, except for a
    person-tier caller, whose call ceiling counts every attempt that held the
    GPU, killed ones included."""
    agent = auth.agent_id_var.get()
    queue = st.gpu_queue
    queue_t0 = time.monotonic()
    job_row = st.gpu_jobs.open(agent)
    admission = None
    jobs, yields = st.gpu_jobs, st.bg_batch_yields
    ticket = None
    held = False
    thread_future = None
    preempt_evt = None
    ended = None                    # why the call ended while its work may still run (gpu_queue)
    results: list = []
    info = {"yields": 0, "yield_wait_s": 0.0, "preempts": 0,
            "preempt_wasted_s": 0.0, "backend_s": 0.0, "calls": 0, "turn_wait_s": 0.0}
    # Its waits between items for a broker turn (gpu_broker.TURN_WAIT): queue time, not GPU work.
    turn_wait = gpu_broker.WaitClock()
    n = len(payloads)
    preempt_max = (st.settings.bg_preempt_max
                   if not inspect.iscoroutinefunction(fn) else 0)
    protect_s = st.settings.bg_protect_s
    from kernelbox._undead_workers import UNDEAD_WAITING_FOR
    from kernelbox._worker_ipc import WorkerPreemptedError
    charge_killed = auth._is_person()

    def held_s() -> float:
        """The GPU time charged to ``timeout`` before the running attempt."""
        return info["backend_s"] + (info["preempt_wasted_s"] if charge_killed else 0.0)

    async def _hand_over(reason: str, at_item: int,
                         to: str = "an interactive caller") -> None:
        nonlocal ticket, held
        # The next holder gets the device memory the seed copies held.
        seed_scope[0].release_device()
        watch = _lease_watch.get()
        if watch is not None:
            watch.held(False)
        held = False
        _release_gpu_slot(st, queue, agent, ticket)
        jobs.waiting(job_row)
        jobs.note(job_row, "yields")
        t_yield = time.monotonic()
        ticket = await _admit_gpu(st, queue, agent, lease_wait=lease_wait,
                                  requeue=True, refund=False)
        held = True
        jobs.running(job_row, restart=True)
        waited = time.monotonic() - t_yield
        info["yields"] += 1
        info["yield_wait_s"] += waited
        yields["yields"] += 1
        yields["wait_s"] += waited
        log.info("%s: background batch %s the GPU slot to %s at item %d/%d "
                 "(re-admitted after %.2fs)", label, reason, to, at_item, n,
                 waited)

    # One seed memo (device copies of seeded buffers) for every call of this dispatch.
    from kernelbox import gpu_session as _gpu_session
    seed_scope = _gpu_session.open_seed_scope(payloads)
    try:
        admission = spend.admission(st, kwargs.get("gpu_type"), kwargs.get("posture"))
        ticket = await _admit_gpu(st, queue, agent, lease_wait=lease_wait, admission=admission,
                                  on_wait=_waiting_note(st, job_row) if admission else None)
        held = True
        queue_wait = time.monotonic() - queue_t0
        if admission is not None:
            await admission.fresh()
            # A local batch has no placement wait: its budget, then no window.
            admission.start(float(timeout) if timeout and timeout > 0
                            else float(st.settings.modal_call_timeout_s))
        from kernelbox import _progress as _dispatch_progress
        _dispatch_progress.note("admitted", queue_wait_s=round(queue_wait, 3))
        jobs.running(job_row)
        from kernelbox.backends import get_config
        _note_running(get_config().gpu)
        yields["batches"] += 1
        # A merged call cannot be cut, so nothing merges when a human could not
        # kill it. Kills count per chunk: a chunk past its budget runs alone
        # (_cut), so every merged call stays killable. A bulk batch retries one
        # chunk after a kill.
        sizer = _BgMergeSizer(merge_s if preempt_max > 0 else 0.0)
        # A whole step yields only to a human, who can kill any call: it runs
        # as one call (a ktime capture's launches share one worker).
        whole = sizer.target_s > 0 and queue.is_short(ticket)
        if whole:
            sizer.size = _BG_MERGE_MAX
        kills = [0] * len(chunks)

        def _cut(ci: int, size: int) -> int:
            cj = min(len(chunks), ci + size)
            for c in range(ci + 1, cj):
                if kills[ci] >= preempt_max or kills[c] >= preempt_max:
                    return c if kills[ci] < preempt_max else ci + 1
            return cj

        ci = 0
        while ci < len(chunks):
            size = sizer.size
            start = chunks[ci][0]
            why = queue.yield_reason(ticket) if start > 0 else None
            if why is not None:
                await _hand_over("yielded", start,
                                 "an interactive caller" if why == "human"
                                 else "a short background run")
                sizer.restart()
                size = 1
            cj = _cut(ci, size)
            end = chunks[cj - 1][1]
            part = _rebase_chunk(payloads, start, end)
            while True:
                attempt = max(kills[ci:cj])
                protect_for = _bg_protect_window_s(attempt, preempt_max, protect_s)
                preemptible = protect_for is not None
                # always a kill switch for a sync worker, so its owner's cancel can stop it;
                # only a preemptible chunk is killed for a waiting human
                preempt_evt = (None if inspect.iscoroutinefunction(fn)
                               else threading.Event())
                t_chunk = time.monotonic()
                w_chunk = gpu_broker.waited_s(turn_wait)

                def run_s() -> float:
                    """This attempt's time on the GPU so far: its waits for a broker turn are not."""
                    return time.monotonic() - t_chunk - (gpu_broker.waited_s(turn_wait) - w_chunk)
                # The task copies the context now, so the resets below are safe.
                ptok = _dispatch_progress.PROGRESS.set(_chunk_progress(jobs, job_row, start, n, st.gpu_lease))
                wtok = gpu_broker.TURN_WAIT.set(turn_wait)
                try:
                    if inspect.iscoroutinefunction(fn):
                        thread_future = asyncio.ensure_future(fn(part, **kwargs))
                    elif preempt_evt is not None:
                        thread_future = asyncio.ensure_future(asyncio.to_thread(
                            call_with_preempt_event(fn, preempt_evt, (part,), kwargs)))
                    else:
                        thread_future = asyncio.ensure_future(
                            asyncio.to_thread(fn, part, **kwargs))
                finally:
                    gpu_broker.TURN_WAIT.reset(wtok)
                    _dispatch_progress.PROGRESS.reset(ptok)
                info["calls"] += 1
                jobs.killable(job_row, preempt_evt is not None)
                fired = recovering = False
                fired_run_s = None
                while True:
                    back = turn_wait.stopped() if turn_wait.running else None
                    human_fut = None
                    slice_s: float | None = None
                    wait_for = {thread_future}
                    if back is not None:
                        wait_for.add(back)
                        slice_s = _YIELD_POLL_S
                    else:
                        if timeout and timeout > 0:
                            slice_s = max(0.0, timeout - held_s() - run_s())
                        if preemptible and preempt_evt is not None and not fired:
                            prot_rem = protect_for - run_s()
                            if prot_rem > 0:
                                slice_s = prot_rem if slice_s is None else min(slice_s, prot_rem)
                            elif (hasattr(queue, "watch_human_waiting")
                                  and getattr(queue.human_waiting, "__func__", None)
                                  is _PriorityGPUQueue.human_waiting):
                                human_fut = queue.watch_human_waiting()
                                wait_for.add(human_fut)
                            else:
                                slice_s = _YIELD_POLL_S if slice_s is None else min(slice_s, _YIELD_POLL_S)
                    # A chunk waiting for its turn spends no budget: it watches at the usual pace,
                    # and once it is back, wakes immediately on human arrival or exact budget.
                    try:
                        done, _ = await asyncio.wait(wait_for,
                                                     timeout=slice_s,
                                                     return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        if back is not None:
                            back.cancel()
                        if human_fut is not None:
                            queue.unwatch_human_waiting(human_fut)
                    if thread_future in done:
                        break
                    if timeout and timeout > 0 and held_s() + run_s() >= timeout:
                        waits, what = jobs.wait_state(job_row)
                        # nor after an earlier chunk, even one whose items said nothing
                        refusal = _recovery_refusal(
                            job_row, what if waits and not results else None)
                        stopped = _stop_abandoned(thread_future, preempt_evt, None)
                        if refusal is not None:
                            raise refusal
                        raise _evaluation_timeout(timeout, stopped)
                    # protected for protect_for of its GPU time, which a wait for its turn is not
                    if preemptible and preempt_evt is not None and not fired \
                            and run_s() >= protect_for \
                            and queue.human_waiting():
                        fired_run_s = run_s()        # before the kill starts
                        # a chunk that waits out a killed worker of another run has none to kill
                        recovering = jobs.wait_state(job_row) == (True, UNDEAD_WAITING_FOR)
                        preempt_evt.set()
                        fired = True
                try:
                    out = await asyncio.shield(thread_future)
                except WorkerPreemptedError:
                    wasted = run_s()
                    info["turn_wait_s"] += gpu_broker.waited_s(turn_wait) - w_chunk
                    if not st.gpu_lease.turn_kept():    # before a yield readmits it
                        _note_undrained()
                    thread_future = None
                    preempt_evt = None
                    if not recovering:      # a stop in the recovery wait killed no worker
                        info["preempts"] += 1
                        info["preempt_wasted_s"] += wasted
                        yields["preempts"] += 1
                        yields["preempt_wasted_s"] += wasted
                        jobs.note(job_row, "preempts")
                        log.info("%s: background items %d..%d/%d (%d chunk%s) "
                                 "killed after %.2fs for an interactive caller "
                                 "(attempt %d/%d%s)",
                                 label, start, end - 1, n, cj - ci,
                                 "" if cj - ci == 1 else "s", wasted, attempt + 1,
                                 preempt_max,
                                 (f", protected {protect_for:.1f}s" if protect_for
                                  else ""))
                        for c in range(ci, cj):
                            kills[c] += 1
                        # Up to the kill request, not the teardown: a lower bound of its cost.
                        sizer.killed(fired_run_s if fired_run_s is not None
                                     else wasted)
                    await _hand_over("handed", start)
                    if whole:
                        cj = _cut(ci, _BG_MERGE_MAX)
                    else:
                        sizer.restart()
                        cj = ci + 1
                    end = chunks[cj - 1][1]
                    part = _rebase_chunk(payloads, start, end)
                    continue
                watch = _lease_watch.get()
                if watch is not None:
                    watch.completed()
                if not st.gpu_lease.turn_kept():        # before a yield readmits it
                    _note_undrained()
                took = run_s()
                info["turn_wait_s"] += gpu_broker.waited_s(turn_wait) - w_chunk
                info["backend_s"] += took
                thread_future = None
                preempt_evt = None
                break
            if not isinstance(out, list):
                out = [out]
            _restore_reference_echo(out, start)
            results.extend(out)
            sizer.observe(cj - ci, took)
            ci = cj
        return results, queue_wait, info
    except BaseException as exc:
        # whatever ends the wait while a chunk may still run stops it, not only a cancel
        _stop_abandoned(thread_future, preempt_evt, None)
        ended = _ended_why(exc, job_row)
        if not held and auth._is_person() and not getattr(exc, "all_people", False):
            give_up_place(st)
        raise
    finally:
        # The seed copies go before the slot does: the next holder gets the memory.
        try:
            _gpu_session.close_seed_scope(seed_scope)
        finally:
            _end_gpu_dispatch(st, queue, agent, ticket, held, thread_future,
                              job_row, admission, ended=ended)
            auth._reset_request_gpu_prefs()
