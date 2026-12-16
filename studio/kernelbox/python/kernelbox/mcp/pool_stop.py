"""Stop one trusted warm GPU pool at once: ``gpu_warm`` with action "stop" (mcp/tools/gpu.py) and the
page's ``stop_warm`` (mcp/page_gpu.py) share this work.

A warm TrustedGpu container bills every second it is up, and its graceful idle stop ends it only
about 13 s after its window. A stop writes the pool's stop time (modal_sandbox.gpu_warm_stop). Each
container of the pool reads it within about 2 s and ends itself at once unless it took work sent
after the stop, and a container that takes an input sent before the stop refuses it on its first
line (kernelbox._gpu_idle_stop, kernelbox._gpu_cancel). Modal's FunctionCall.cancel does not drop an
input that still waits for a container, so such an input may still boot a container later, which
refuses it and exits within seconds. Only TrustedGpu reads the stop time: the single-use classes
cannot read a Modal Dict, and a call sent to a GPU app of an older deploy carries no send time, so a
stop covers neither. Nor does it cover a warm-up that gpu_warm boot sent with no send time: a stop
cancels each one this process holds, as it cancels every call, but the container that took or takes
one stays up for its keep-warm window, so the reply counts them (``undated_boots``) and its note
says a GPU may stay up. A stop changes neither the pool's keep-warm window nor the spend cap's
records:
the cap counted the window's idle tail as billed, so a container that ends sooner was counted for
more than it cost, never less.

**Busy.** A pool is busy when this router has a GPU queue row on it (in any state, of any caller),
an unfinished trusted submit_cubin_batch job for its GPU type or a CompileIQ campaign on it, or when
Modal's counters show an input running on it or waiting for it (``backlog``). The rows here are not
the whole truth: the MCP app runs with max_containers=1, but Modal keeps an old router up beside a
new one while a deploy replaces it (spend.py counts each router's spend apart for that reason), and
any other client of the GPU app spawns on the same pool. So a backlog with no row here counts as
busy too, except the pool's own warm-up: the empty inputs gpu_warm boot sent from this process with
their send time that Modal still holds are nobody's work, so they are not counted, and every stop
takes them back (modal_sandbox.gpu_warm_stop), so a Stop pressed right after a Start is not refused
for the Start's own input. A boot with no send time counts as waiting, since no stop can end the
container it boots. A stop without force changes nothing on a busy pool, since it would refuse
calls of whoever sent them, and answers ``pool_busy``.

**Force.** A stop with force first cancels every call on the pool: each row through
gpu_queue_cancel's own work as its own owner would (``sweep``), every unfinished trusted batch of
that GPU type, and every CompileIQ campaign on it, each as its own owner too. Then it writes the stop time, sweeps once more for what
entered meanwhile, and waits up to gpu_queue_cancel's CANCEL_WAIT_S for what it cancelled to leave.
Only what left counts as cancelled: a row, batch or campaign still there, or whose cancel failed,
is named in not_stopped. Who may force is the
caller's to decide (tools/gpu.py ``may_force``; the page's person always may)."""
from __future__ import annotations

import asyncio
import contextvars
import logging
import time

log = logging.getLogger("kbox.mcp")

#: The refusal of a stop without force on a busy pool.
BUSY_CODE = "pool_busy"
#: What a call that a stop with force cancelled ends with, which its caller or its batch_result
#: reads. KernelScope matches its start (serve/boundary_words.py _POOL_STOPPED), so change both.
CANCELLED_WORDS = ("Cancelled before it finished: its GPU pool was stopped (gpu_warm stop with "
                   "force). Its GPU slot frees when the GPU work it started has stopped.")
#: A stop's note, which KernelScope's GPU menu shows under the warm row, so it stays one short
#: sentence. It promises no more than Modal allows: a warm container ends within a few seconds, but
#: an input still waiting in Modal's queue is not taken back and may boot a container later, which
#: refuses it on its first line and exits within seconds. The docstring above has the rest (the
#: single-use classes, and calls sent to a GPU app of an older deploy, which a stop cannot refuse).
STOPPED_NOTE = ("Stopped. A run that Modal still held may start a GPU later, but it runs nothing "
                "and stops within seconds.")


def note(not_stopped: int, undated_boots: int = 0) -> str:
    """A stop's note: STOPPED_NOTE when everything on the pool stopped, else one sentence as short
    that says how many runs had not, since a GPU running one may stay up until it ends (a call to
    a GPU app of an older deploy, which carries no send time, keeps its container up). A warm-up
    with no send time (``undated_boots``, modal_sandbox.gpu_warm_stop) cannot be refused, so the
    note then says that a GPU may stay up for its keep-warm window, never that it stops within
    seconds."""
    if not undated_boots:
        if not not_stopped:
            return STOPPED_NOTE
        if not_stopped == 1:
            return "Stopped, but 1 run had not ended, and a GPU may stay up until it finishes."
        return (f"Stopped, but {not_stopped} runs had not ended, and a GPU may stay up until they "
                f"finish.")
    if not not_stopped:
        return "Stopped, but an earlier warm-up may keep a GPU up for its keep-warm window."
    runs = "1 run" if not_stopped == 1 else f"{not_stopped} runs"
    return f"Stopped, but {runs} had not ended and an earlier warm-up may keep a GPU up."


def pool_label(gpu_type) -> str:
    """``gpu_type`` (None: the server's default, as a dispatch takes it) as Modal names its pool,
    so two spellings of one GPU are one pool (modal_sandbox._gpu_pool_label)."""
    from kernelbox import modal_sandbox as ms
    from kernelbox.backends import get_config
    return ms._gpu_pool_label(gpu_type or get_config().modal_gpu_type)


def _on_pool(label: str):
    """Whether a GPU queue row's call goes to the trusted pool ``label``."""
    def take(row) -> bool:
        return row.get("posture") == "trusted" and pool_label(row.get("gpu_type")) == label
    return take


def _jobs(st, label: str) -> list:
    """The unfinished trusted submit_cubin_batch jobs for the pool's GPU type, since one between two
    GPU calls, or not yet in the queue, has no row. A blocking call's job is reached through its
    row."""
    return [job for job in st.batch_jobs.unfinished("")
            if job.trusted and pool_label(job.gpu_type) == label]


def _campaigns(st, label: str) -> list:
    """(campaign id, owner, client) of each CompileIQ campaign, running or queued, whose trials go
    to the pool."""
    return [(cid, owner, client)
            for cid, (gpu_type, posture, owner, client) in list(st.compileiq_jobs.pools.items())
            if posture == "trusted" and pool_label(gpu_type) == label]


def _as_owner(owner: str, client) -> contextvars.Context:
    """A context whose caller is ``owner`` (and its sub-client ``client``), as the auth middleware
    sets one per request, so a campaign of any token is cancelled as its owner would cancel it, as
    a row is (``stop_row``): compileiq.Jobs.cancel refuses another token's campaign."""
    from kernelbox.mcp import auth
    ctx = contextvars.copy_context()

    def enter():
        auth.agent_id_var.set(owner)
        auth._agent_tier_var.set("standard")
        auth._agent_subclients_var.set(client is not None)
        auth._client_sub_var.set(client)
        auth._client_state_var.set("used" if client is not None else "none")
        auth._persons_token_itself_var.set(False)
    ctx.run(enter)
    return ctx


async def _cancel_campaign(jobs, cid: str) -> bool:
    """Cancel CompileIQ campaign ``cid`` -> whether it is off the pool (cancelled now, or ended
    already). A cancel that fails is logged and returns False, so the stop names the campaign in
    not_stopped and never counts it as cancelled."""
    try:
        reply = await jobs.cancel(cid)
    except Exception as exc:  # noqa: BLE001 - reported in not_stopped
        log.warning("gpu_warm stop: CompileIQ campaign %s was not cancelled (%s: %s)", cid,
                    type(exc).__name__, str(exc)[:200])
        return False
    return bool(reply.get("ok"))


def _settled_true(task) -> bool:
    return task.done() and not task.cancelled() and task.result() is True


def sweep(st, stopping: dict, left: list, *, rows, jobs, why: str) -> None:
    """Cancel each of ``rows`` ((row id, owner, state), from gpu_queue's ``owned_rows``) as its own
    owner would, through gpu_queue_cancel's own ``stop_row``, then each of ``jobs``, unfinished
    batch jobs (one between two GPU calls, or not yet in the queue), each ending with ``why``.
    ``stopping`` gets
    each one cancelled, by row id or submission id, with a check of whether it has left; ``left``
    gets the rows whose running work cannot be stopped part way."""
    from kernelbox.mcp.tools import gpu as gpu_tools
    for row_id, owner, _state in rows:
        if row_id in stopping:
            continue
        code, _state_was = gpu_tools.stop_row(st, row_id, owner, why)
        if code is None:
            stopping[row_id] = lambda i=row_id: i not in st.gpu_jobs.rows
            if row_id in left:
                left.remove(row_id)
        elif code in ("not_stoppable", "not_cancellable") and row_id not in left:
            left.append(row_id)
    for job in jobs:
        if job.submission_id not in stopping and job.stop(why):
            stopping[job.submission_id] = job.task.done


def _cancel_all(st, label: str, stopping: dict, left: list) -> None:
    """A stop with force: every row, trusted batch and CompileIQ campaign on the pool, of every
    caller."""
    sweep(st, stopping, left, rows=st.gpu_jobs.owned_rows(_on_pool(label)),
          jobs=_jobs(st, label), why=CANCELLED_WORDS)
    for cid, owner, client in _campaigns(st, label):
        if cid not in stopping:
            task = asyncio.get_running_loop().create_task(
                _cancel_campaign(st.compileiq_jobs, cid), context=_as_owner(owner, client))
            stopping[cid] = lambda t=task: _settled_true(t)


def _here(st, label: str) -> "tuple[int, int]":
    """(running, waiting): the calls this router has on the pool. A row counts by its state; a
    batch job with no row now and a campaign count as waiting."""
    rows = st.gpu_jobs.owned_rows(_on_pool(label))
    running = sum(1 for _id, _owner, state in rows if state == "running")
    rowless = [job for job in _jobs(st, label) if not st.gpu_jobs.held_by(job.submission_id)]
    return running, len(rows) - running + len(rowless) + len(_campaigns(st, label))


def _busy(out: dict, running: int, waiting: int) -> dict:
    return dict(out, ok=False, code=BUSY_CODE, running=running, waiting=waiting,
                error=(f"The {out['gpu_type']} pool is busy: {running} call(s) running on it and "
                       f"{waiting} waiting for it, so it was not stopped"),
                hint=("Wait for them to end, or stop it with force, which first cancels every "
                      "call on the pool, whoever sent it."))


async def wait_settled(st, stopping: dict, timeout_s: float) -> None:
    """Wait up to ``timeout_s`` until all cancelled rows, batch jobs, or campaigns settle."""
    if not stopping or all(gone() for gone in stopping.values()):
        return
    t_end = time.monotonic() + timeout_s
    while True:
        rem = t_end - time.monotonic()
        if rem <= 0 or all(gone() for gone in stopping.values()):
            return
        waiters: list[asyncio.Future] = []
        batch_jobs = getattr(st, "batch_jobs", None)
        jobs_map = getattr(batch_jobs, "_jobs", None) if batch_jobs is not None else None
        for key, gone in stopping.items():
            if gone():
                continue
            if key in st.gpu_jobs.rows:
                waiters.append(asyncio.ensure_future(st.gpu_jobs.wait_row_closed(key, rem)))
            elif isinstance(jobs_map, dict):
                job = jobs_map.get(key)
                task = getattr(job, "task", None) if job is not None else None
                if task is not None and not task.done():
                    waiters.append(asyncio.shield(task))
        if waiters:
            try:
                await asyncio.wait(waiters, timeout=rem, return_when=asyncio.ALL_COMPLETED)
            finally:
                for w in waiters:
                    if not w.done():
                        w.cancel()
        else:
            await asyncio.sleep(min(0.02, rem))


async def _settled(st, stopping: dict, left: list) -> "tuple[int, list]":
    """Wait up to CANCEL_WAIT_S for what was cancelled to leave -> (how many left, the row ids
    and submission or campaign ids of the rest, the rows whose work cannot be stopped first). A
    row in ``left`` that has ended since (during the stop time's write, say) is no longer named."""
    from kernelbox.mcp.tools import gpu as gpu_tools
    await wait_settled(st, stopping, gpu_tools.CANCEL_WAIT_S)
    stayed = [k for k, gone in stopping.items() if not gone()]
    return len(stopping) - len(stayed), [i for i in left if i in st.gpu_jobs.rows] + stayed


async def stop(st, gpu_type: str, *, force: bool) -> dict:
    """Stop the trusted pool of ``gpu_type`` now (module docstring). -> {ok: true, supported,
    action, gpu_type, pool, stop_at, was: {runners, running_inputs, backlog}, cancelled,
    not_stopped, note}, with undated_boots too when it was not 0, or {ok: false, code: pool_busy,
    error, hint, running, waiting} with nothing changed, or {ok: false, code: stop_failed, ...}
    when the stop time could not be written.

    A plain stop can still cut a run sent before it that neither this router's rows nor Modal's
    stats show yet, such as one that another router process sent during a deploy, while Modal had
    not counted it in the pool's backlog: such a run is refused as sent before the stop."""
    from kernelbox import modal_sandbox as ms
    out = {"action": "stop", "gpu_type": gpu_type}
    label = pool_label(gpu_type)
    stopping, left = {}, []
    stop_at = None                  # with force, the moment it is written
    if force:
        _cancel_all(st, label, stopping, left)
    else:
        # Taken before the check, so no call that enters after the check was sent before it.
        stop_at = time.time()
        running, waiting = _here(st, label)
        if running or waiting:
            return _busy(out, running, waiting)
    try:
        res = await asyncio.to_thread(ms.gpu_warm_stop, posture="trusted", gpu_type=gpu_type,
                                      stop_at=stop_at, only_if_idle=not force)
    except Exception as exc:  # noqa: BLE001 - said in the reply; nothing was written
        log.warning("gpu_warm stop gpu=%s: the stop time was not written: %s", gpu_type,
                    type(exc).__name__)
        res = dict(out, ok=False, code="stop_failed",
                   error=(f"The {gpu_type} pool's stop could not be written "
                          f"({type(exc).__name__}), so its containers were not stopped"),
                   hint="Try again in a moment.")
    if res.get("ok") and res.get("stop_at") is None:     # Modal shows work on it
        was = res["was"]
        return _busy(out, was["running_inputs"],
                     max(0, (was["backlog"] or 0) - res.get("own_boots", 0)))
    if force:
        _cancel_all(st, label, stopping, left)      # what entered while the stop was written
    cancelled, not_stopped = await _settled(st, stopping, left)
    log.info("gpu_warm stop gpu=%s force=%s: stop_at=%s, %d cancelled, %d not stopped", gpu_type,
             force, res.get("stop_at"), cancelled, len(not_stopped))
    if not res.get("ok"):
        return dict(res, cancelled=cancelled, not_stopped=not_stopped)
    undated = res.get("undated_boots", 0)
    reply = dict(out, ok=True, supported=True, pool=res["pool"], stop_at=res["stop_at"],
                 was=res["was"], cancelled=cancelled, not_stopped=not_stopped,
                 note=note(len(not_stopped), undated))
    if undated:
        reply["undated_boots"] = undated
    return reply
