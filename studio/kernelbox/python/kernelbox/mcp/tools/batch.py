"""Fire-and-poll batches: submit_cubin_batch, batch_status, batch_result, batch_cancel."""
import asyncio
import functools
import logging
import time
from typing import Annotated, Any

from pydantic import Field, StrictInt, WithJsonSchema

from kernelbox.mcp import auth
from kernelbox.mcp import batch_jobs as _batch_jobs_mod
from kernelbox.mcp.batch_jobs import _batch_error_is_timeout
from kernelbox.mcp import cpu_pool
from kernelbox.mcp import gpu_queue
from kernelbox.mcp import limits
from kernelbox.mcp import result_select
from kernelbox.mcp import run_summary
from kernelbox.mcp import sched
from kernelbox.mcp import validate
from kernelbox.mcp.tools import gpu as gpu_tools
from kernelbox.mcp.tools import run as run_tools
from kernelbox.mcp.tools.registry import tool

log = logging.getLogger("kbox.mcp")


def _batch_job_for(st, submission_id: str):
    """The caller's job; else, for the caller's own job the full table dropped or result the byte
    budget dropped, the sentence that says so (batch_jobs.TABLE_DROPPED_MSG, DROPPED_MSG,
    DROPPED_BIG_MSG or DROPPED_READ_MSG), and for any other id the one unknown-id error, so a foreign id's existence never leaks.
    A blocking call's job is unknown until its pending reply."""
    job = st.batch_jobs.get(submission_id)
    if job is not None and not job.detached:
        job = None
    if job is None or not auth._may_act_on(job.agent, getattr(job, "client", None)):
        if job is not None:
            log.warning("ownership: batch tool denied sid=%s caller=%s "
                        "owner=%s", submission_id, auth._client_key(),
                        job.agent + (f"/{job.client}" if job.client else ""))
        gone = st.batch_jobs.table_dropped(submission_id) if job is None else None
        if gone is not None and auth._may_act_on(gone["agent"], gone["client"]):
            raise ValueError(gone["words"])     # the full table dropped it: its caller is told so
        dropped = st.batch_jobs.dropped(submission_id) if job is None else None
        if dropped is not None and auth._may_act_on(dropped[0], dropped[1]):
            budget, size, collected = _size(st.batch_jobs.max_result_bytes), dropped[2], dropped[3]
            raise ValueError(
                _batch_jobs_mod.DROPPED_READ_MSG.format(sid=submission_id, budget=budget) if collected
                else _batch_jobs_mod.DROPPED_MSG.format(sid=submission_id, budget=budget) if size is None
                else _batch_jobs_mod.DROPPED_BIG_MSG.format(sid=submission_id, budget=budget,
                                                            size=_size(size, up=True)))
        raise ValueError(_batch_jobs_mod.UNKNOWN_SID_MSG.format(
            sid=submission_id))
    return job


def _size(n: int, up: bool = False) -> str:
    """Bytes as a person reads a budget: GiB with at most one decimal (1.5 GiB, 4 GiB), MiB under 1 GiB,
    bytes under 1 MiB. It rounds down, and with ``up`` it rounds up: a budget reads rounded down and a
    result's size rounded up, so a result over its budget never reads as the same figure."""
    if n < 2**20:
        return f"{n} B"
    if n < 2**30:
        mib = (n + 2**20 - 1) // 2**20 if up else n // 2**20
        return f"{mib} MiB"
    tenths = (n * 10 + 2**30 - 1) // 2**30 if up else n * 10 // 2**30
    return f"{tenths // 10}" + (f".{tenths % 10}" if tenths % 10 else "") + " GiB"


# Declared Any and checked by validate._coerce_placement_wait, as keep_warm_s is (run.py), so true and
# "600" meet the named refusal rather than the argument model's coercion.
_PLACEMENT_WAIT_SCHEMA = WithJsonSchema({"anyOf": [{"type": "number"}, {"type": "null"}]})


@tool(name="submit_cubin_batch", structured_output=True)
async def submit_cubin_batch_tool(st,
                                  items: Annotated[list[dict], run_tools._BATCH_ITEMS],
                                  numscope: Annotated[dict | bool | None, run_tools._BATCH_NUMSCOPE] = None,
                                  gpu_type: Annotated[str | None, run_tools._GPU_TYPE] = None,
                                  gpu_task_timeout_s: Annotated[float | None, run_tools._GPU_TASK_TIMEOUT] = None,
                                  posture: Annotated[str | None, run_tools._POSTURE] = None,
                                  session: Annotated[bool | None, run_tools._SESSION] = None,
                                  keep_warm_s: Annotated[Any, run_tools._KEEP_WARM_S,
                                                        run_tools.KEEP_WARM_SCHEMA] = None,
                                  priority: Annotated[str | None, run_tools._PRIORITY] = None,
                                  placement_wait_s: Annotated[Any, Field(
                                      description=validate.PLACEMENT_WAIT_DESCRIPTION),
                                                              _PLACEMENT_WAIT_SCHEMA] = None,
                                  whole_step: Annotated[bool | None, Field(
                                      description="As run_cubin_batch: true only if "
                                                  "this call's results are by "
                                                  "themselves enough for you to "
                                                  "resume your work.")] = None,
                                  compact: Annotated[bool, Field(
                                      description="batch_result's default (its own "
                                                  "compact wins): true answers one "
                                                  "line per item, false the whole "
                                                  "result.")] = False
                                  ) -> dict[str, object]:
    """Submit up to 64 run_cubin items as one background GPU job. It returns
    a submission_id for batch_status and batch_result (wait_s up to 30).
    On Modal a cold GPU's placement wait is not charged to the run timeout.
    Collect promptly. A restart loses jobs and results expire after at most
    600 s by default. See kbox_help('submit_cubin_batch').

    Asynchronous run_cubin_batch. Same arguments, validation and
    result as run_cubin_batch; returns {submission_id, status:
    'queued'} at once and runs the batch as a background job on
    this server. Then: batch_status(submission_id, wait_s=30) waits
    for the end (one or two calls cover a typical job),
    batch_result(submission_id) collects. Each batch costs one rate-limit
    token. Status polls are free. Each agent can have up to
    KBOX_MCP_BATCH_PER_AGENT_CAP (8) unfinished jobs. Result retention
    defaults to at most 600 s (KBOX_MCP_BATCH_RESULT_TTL_S) after a job
    ends. A full queue of stored jobs (KBOX_MCP_BATCH_MAX_JOBS, 64 by
    default) or a server restart can remove results sooner.

    A cold GPU: on Modal, a GPU type with no machine up first waits for
    one. batch_status shows the job 'starting' (runners 0) meanwhile, with
    a message "waiting for <a GPU>: Modal has no <GPU> container up ...
    N s so far": often seconds, but a cold B200 can take 3-5 minutes, and
    a type short of capacity much longer. A job may wait its timeout_s
    plus its placement allowance in all: placement_wait_s when the call
    names one (above 0, at most 1800 s; server_status
    capabilities.placement_wait_s says the server takes it), else
    config.async_placement_s (default 300 s). So one placed within the
    allowance has at least its timeout_s to run,
    and while Modal has no container of its GPU type up, it may wait
    without a GPU slot here, taking one again at any other read (it still
    counts against your per-agent cap). Modal bills the GPU
    only while the machine is up. To wait, poll batch_status or
    batch_result (wait_s 30), and batch_cancel the job when you have
    waited enough; at the allowance's end a job Modal shows on no container
    fails as timed out, "waiting for placement" (most likely it never
    ran); send it again with a longer placement_wait_s to wait longer for
    that GPU type. Sending it again while it waits only queues another
    request behind it. keep_warm_s keeps a
    trusted-posture machine up, and billed, after the run
    (kbox_orient's before_you_run has the numbers).

    A blocking run call still running after its wait_s answers {pending:
    true, submission_id} and becomes such a job: batch_status,
    batch_result and batch_cancel take its submission_id (kbox_help('errors')).
    It keeps the blocking route's config.placement_s (300 s).
    """
    # refused before anything is charged or queued
    placement_wait_s = validate._coerce_placement_wait(placement_wait_s, st.settings.gpu_backend)
    run_tools._admit_run(st, compact=compact, priority=priority,
                         whole_step=whole_step)
    timeout = validate._coerce_gpu_task_timeout_override(st, gpu_task_timeout_s)
    size_est = (cpu_pool.INLINE_THRESHOLD_BYTES
                if isinstance(items, list) and len(items) >= 3
                else cpu_pool.approx_payload_bytes(items))
    prep = await run_tools._offload_if_large(
        st, size_est, run_tools.validate_run_cubin_batch,
        st, items, numscope=numscope, gpu_type=gpu_type, posture=posture,
        keep_warm_s=keep_warm_s, tool="submit_cubin_batch")
    agent = auth.agent_id_var.get()
    # a person's valid try while the GPU line for all people is full: refused before its keep-warm, its charge
    # and a slot in the job table; a try validation refuses never takes or keeps a place (round 6)
    await gpu_queue.async_set_line_call(
        "submit_cubin_batch", prep["payloads"], prep["gpu_type"],
        cpu_pool=getattr(st, "cpu_pool", None))
    sched.refuse_while_line_full(st, agent)
    try:
        await run_tools.warm_run_cubin_batch(st, prep, keep_warm_s)
        # Charge once at submit; the driver does not charge again.
        limits._check_rate_limit(st)
        job = st.batch_jobs.create(
            agent, person=auth._is_person(), client=auth._client_sub_var.get(),
            n_items=len(prep["payloads"]), gpu_type=prep["gpu_type"],
            loop=asyncio.get_running_loop(), queue_snapshot=functools.partial(gpu_tools.gpu_queue_snapshot, st),
            timeout_s=timeout, gpu_label=_batch_jobs_mod.default_gpu_label(st),
            placement_wait_s=placement_wait_s, trusted=prep.get("posture") == "trusted")
    except _batch_jobs_mod.TableFull:
        # no one caller filled the table, and KernelScope sends the try again until a slot frees: the token's
        # charge comes back and the caller's own stays, as for the GPU line (round 6)
        limits._refund_token_rate_limit(st)
        raise
    except BaseException:
        sched.give_up_place(st)         # it ended before its admission, so its place goes to the next
        raise
    job.compact = compact             # batch_result's default
    job.start(functools.partial(
        run_tools._dispatch_prepared_run_cubin_batch, st, prep,
        gpu_task_timeout_s=gpu_task_timeout_s, session=session,
        charge_rate_limit=False, submission_id=job.submission_id),
        st.batch_driver_tasks)
    log.info("submit_cubin_batch agent=%s sid=%s n=%d gpu_type=%s%s", agent,
             job.submission_id, len(prep["payloads"]),
             prep["gpu_type"] or "<default>", auth._client_log_suffix())
    return {
        "submission_id": job.submission_id,
        "status": "queued",
        "agent": agent,
        "items": len(prep["payloads"]),
        "gpu_type": prep["gpu_type"],
        "timeout_s": timeout,
        **({} if placement_wait_s is None else {"placement_wait_s": placement_wait_s}),
        "mode": "run_cubin_batch_async",
        "hint": f"Call batch_status(submission_id, "
                f"wait_s={_batch_jobs_mod.MAX_WAIT_S:g}): it returns when "
                f"the job ends (terminal: true) or after wait_s; repeat "
                f"until terminal, then call batch_result(submission_id).",
    }


def _wait_s_arg(wait_s, tool: str) -> float:
    """batch_status's and batch_result's wait_s: a number, 0..MAX_WAIT_S."""
    try:
        wait_s = float(wait_s)
    except (TypeError, ValueError):
        raise ValueError(
            f"wait_s must be a number of seconds "
            f"(0..{_batch_jobs_mod.MAX_WAIT_S:g}), got {wait_s!r}")
    if wait_s > _batch_jobs_mod.MAX_WAIT_S:
        cap = _batch_jobs_mod.MAX_WAIT_S
        raise ValueError(
            f"wait_s must be <= {cap:g}, got {wait_s:g}: one {tool} call "
            f"waits at most {cap:g} s; call it again to keep waiting")
    return wait_s


@tool(name="batch_status", structured_output=True)
async def batch_status_tool(st,
                            submission_id: Annotated[str, Field(
                                description="The id submit_cubin_batch returned.")],
                            wait_s: Annotated[float, Field(
                                description="Wait up to this many seconds (0..30) "
                                            "for the job to end; returns early only "
                                            "when it ends.")] = 0.0,
                            until: Annotated[str, Field(
                                description="'end' (default): wait_s waits for the "
                                            "job to end. 'change': return at the next "
                                            "state change instead (a progress "
                                            "display).")] = "end") -> dict[str, object]:
    """Check a submission_id for progress, placement delays and outcome.
    Set wait_s (0..30) to wait for the end or add until='change' to
    return at the next state change. A finished job can have failed
    items. Read items_failed and all_failed before collecting batch_result.
    See kbox_help('batch_status').

    Where a submit_cubin_batch job is, from the server's clock:
      status     queued (server admission queue) | admitted |
                 queued_on_modal (Modal has containers, a backlog
                 is ahead of us) | starting (Modal has no container
                 for this GPU type yet) | running (placed on a
                 container, or a warm session lane) | collecting |
                 finished | failed | timed_out | cancelled
      elapsed_s, in_state_s, history [{state, t_s}], terminal
      message    while it waits for its GPU, one sentence naming the
                 GPU type, where it waits and for how long ("waiting
                 for an L4: Modal has no L4 container up and is
                 starting one ..."); gone once it runs
      gpu_wait   while Modal's counters say no GPU took it: {gpu_type,
                 since (epoch s), waited_s}; past 10 s also slow: true
                 and a hint (Modal may have none of that GPU free:
                 batch_cancel, or run again on another gpu_type)
      items_done how many items have finished: 0 before the run
                 starts; the count so far on this server's own GPU
                 (it can go down when the server stops an item so
                 another run can go first: that item runs again);
                 null while a Modal or remote run runs, with
                 items_done_note (one call returns all items); the
                 result's item count once finished
      finished only: the result is stored, and these say how its items
                 did (read from the stored result; nothing runs again):
                 items_ok, items_failed, items_total, all_failed (true
                 when every item failed) and outcome, one line such as
                 "finished: all 6 items failed (6 error: CudaError x6);
                 read batch_result for the errors". An item is ok only
                 when its ok is true. A job that is still running, was
                 cancelled, or failed or timed out before a result
                 carries no summary: none of these keys.
      modal      {call_id, task_id, input_status, backlog, runners,
                 running_inputs} from Modal's call graph + stats,
                 probed every ~1.5 s while the call is on Modal
      gpu_queue  the server's admission snapshot (waiting, ...)
      timeline   submit_to_placed_s, placed_to_finished_s,
                 collecting_s, total_s
    wait_s (0..30) long-polls: the call returns when the job ends
    (terminal: true), else after wait_s with the state it is in;
    the stages it passed meanwhile are in history.
    until='change' returns at the next state change or probe
    instead, for a caller that shows each stage live. Not
    rate-limited.
    """
    job = _batch_job_for(st, submission_id)
    wait_s = _wait_s_arg(wait_s, "batch_status")
    if until not in _batch_jobs_mod.WAIT_UNTIL:
        raise ValueError(
            f"until must be "
            f"{' or '.join(map(repr, _batch_jobs_mod.WAIT_UNTIL))}, "
            f"got {until!r}")
    await job.wait_change(wait_s, until=until)
    out = job.status()
    if out["terminal"] and job.state != "finished":
        # its caller now knows how it ended, from its status alone too, so the table may drop it first when it needs
        # room (BatchJob.read). A finished job is read only once its result is delivered (batch_result): its
        # caller's follow collects that next (KernelScope's _batch_follow, rsi_core's), and a full table could
        # drop the result between the two calls (round 4)
        job.read = True
    return out


@tool(name="batch_result", structured_output=True)
async def batch_result_tool(st,
                            submission_id: Annotated[str, Field(
                                description="The id submit_cubin_batch returned.")],
                            compact: Annotated[bool | None, Field(
                                description="true: one line per item, the notes the "
                                            "items share once, and the counts; "
                                            "false: the stored result whole. "
                                            "Default: the compact given to "
                                            "submit_cubin_batch.")] = None,
                            wait_s: Annotated[float, Field(
                                description="Wait up to this many seconds (0..30) "
                                            "for the job to end.")] = 0.0,
                            item: Annotated[StrictInt | list[StrictInt] | None, Field(
                                description="Only these items: an index (#n in the "
                                            "compact lines) or a list of them. "
                                            "Giving item, fields, max_bytes or a "
                                            "nonzero offset selects from the whole "
                                            "result, under max_bytes.")] = None,
                            fields: Annotated[list[str] | str | None, Field(
                                description="Only these fields of each item: key "
                                            "paths such as \"coredump\", "
                                            "\"sanitizer\" or "
                                            "\"compiled.cubins.0.sass\". Each item "
                                            "comes back as {item, ok, <path>: "
                                            "value}.")] = None,
                            max_bytes: Annotated[StrictInt | None, Field(
                                description="The selected reply's budget in JSON "
                                            "bytes (default 40000, at least "
                                            "8000). more_items.call returns the "
                                            "items that did not fit, too_big.calls "
                                            "the big fields of an item that alone "
                                            "did not fit, and page.next the rest "
                                            "of one value too big for one "
                                            "reply.")] = None,
                            offset: Annotated[StrictInt, Field(
                                description="Where a page starts: a character of "
                                            "one value (one item, one field), or "
                                            "a row of one item's field table (one "
                                            "item, no fields). Each page's next "
                                            "is the call for the page after "
                                            "it.")] = 0
                            ) -> dict[str, object]:
    """Collect by submission_id without another GPU run. If pending=true,
    repeat this call with wait_s up to 30. Collect before expiry or
    restart. compact=true summarizes items under 40 KB. For details
    set compact=false or select item and fields, paging with max_bytes
    and offset. See kbox_help('batch_result').

    Result retention defaults to at most 600 s (KBOX_MCP_BATCH_RESULT_TTL_S)
    after the job ends. A full queue of stored jobs (KBOX_MCP_BATCH_MAX_JOBS)
    or a server restart can remove results sooner. The default compact value
    comes from submit_cubin_batch. A compact result summarizes failures and
    warnings, including sanitizer findings. Check cut for omitted details.
    To inspect a particular item, try item=3 and fields=["coredump"] with
    compact omitted or false. A selected reply defaults to 40 KB.

    Collect a finished submit_cubin_batch job: the run_cubin_batch
    envelope plus 'batch' = {submission_id, history, modal,
    timeline}. Still running -> its status with pending=true.
    Failed / timed out -> raises the dispatch's own error text with
    '[state at the deadline: ...]' appended, so a 120 s deadline
    says whether the batch was never placed (pool busy: retry) or
    was running (a launch may hang).
    wait_s (0..30) waits for the job to end first, as batch_status's.
    It also collects a blocking call (run_cubin, run_cubin_batch,
    run_harness, profile_cubin, profile_cubin_batch) that answered
    {pending: true, submission_id}: the reply that call would have
    returned (no 'batch' block; compact=true gives a run_cubin_batch
    reply as the one-line-per-item summary), or the error it would have
    raised.
    Selected view (item, fields, max_bytes, offset): {ok, submission_id,
    count, results: [{item, ok, <path>: value}], selected} under max_bytes
    of JSON (each row the item whole, with its index, when fields is left
    out; a job with one result, such as run_cubin, is item 0). Each call
    below is the literal next call:
      more_items {count, call}  the items that did not fit
      too_big    {item, bytes, fields: {name: bytes}, calls: {name: call}}
                 an item that alone did not fit: its small fields stay in
                 its row, its big ones are listed, the biggest first. When
                 that does not fit either, the row keeps only item and ok
                 and too_big is a page of the item's whole field table
                 (first_row, rows, next)
      page       {item, field, encoding, offset, chars, total_chars, eof,
                 text, next?, big_ints?}  one item's one value too big for
                 one reply: a string as its own text, anything else as
                 compact JSON text (ints past 2**53 - 1 as strings, named
                 in big_ints); join the pages' text in order
      absent     {path: [items]}  the rows that lack a path
    """
    if compact is not None and not isinstance(compact, bool):
        raise ValueError(f"compact must be true or false, got {compact!r}")
    selecting = result_select.wanted(item, fields, max_bytes, offset)
    if selecting:
        if compact:
            raise ValueError("item, fields, max_bytes and offset select from "
                             "the whole result: leave compact out or set it "
                             "false")
        item, fields, max_bytes, offset = result_select.parse(
            item, fields, max_bytes, offset)
    job = _batch_job_for(st, submission_id)
    wait_s = _wait_s_arg(wait_s, "batch_result")
    if compact is None:
        compact = job.compact and not selecting
    if wait_s > 0:
        await job.wait_change(wait_s, until="end")
    if not job.terminal:
        jst = job.status()
        jst["pending"] = True
        return jst
    if job.state == "finished" and job.result is not None:
        if selecting:
            # many serializations of a big result: off the event loop
            out = await asyncio.to_thread(
                result_select.select, job.result, submission_id, item,
                fields, max_bytes, offset)
            # read once the caller has had every key of every item, over any number of calls (BatchJob.read): a
            # reply that leaves some to a next call, picks only some items, or leaves an item's big fields to calls
            # of their own leaves the job unread for the rest
            for i, keys in result_select.delivered(out, job.pages_read).items():
                job.items_read.setdefault(i, set()).update(keys)
            if result_select.whole(job.result, job.items_read):
                job.read = True
            return out
        # its caller has its result now (BatchJob.read)
        if not compact:
            job.read = True
            return job.result
        if job.tool in (None, "run_cubin_batch"):
            ttl = float(getattr(st.batch_jobs, "ttl_s", 0.0) or 0.0)
            full_hint = (
                f'batch_result {{submission_id: "{submission_id}", compact: '
                f'false, item: <n>, fields: ["coredump"]}} returns the named '
                f'fields of one item under max_bytes '
                f'({result_select.DEFAULT_MAX_BYTES} by default), in pages '
                f'when one is too big. batch_result {{submission_id: '
                f'"{submission_id}", compact: false}} returns every item '
                f'whole, which can pass what a client keeps of one reply. '
                f'{run_summary.SUMMARY_LEAVES_OUT}: those calls have them. '
                f'The result is kept up to {ttl:g} s after the job ends.')
            results_list = job.result.get("results") if isinstance(job.result, dict) else None
            size_est = (cpu_pool.INLINE_THRESHOLD_BYTES
                        if isinstance(results_list, list) and len(results_list) >= 3
                        else cpu_pool.approx_payload_bytes(job.result))
            try:
                out = await run_tools._offload_if_large(
                    st, size_est,
                    functools.partial(run_summary._summary_envelope, job.result, full=full_hint))
            except cpu_pool.CpuPoolBusy:
                out = run_summary._summary_envelope(job.result, full=full_hint)
            job.read = True
            return out
        fold = job.compactor
        out = fold(job.result) if fold is not None else job.result
        job.read = True
        return out
    error, sep, operator = str(job.error).partition(" (operator: ")
    retry = ""
    if job.retry_after_s is not None:
        # MCP drops exception attributes: the text carries them.
        retry = f" queued_id {job.submission_id}, retry_after_s {job.retry_after_s:g}."
    end = job.describe_end()
    failed = RuntimeError(f"{error}{' ' + end if end else ''}{retry}{sep}{operator}")
    if job.code is not None:
        failed.code = job.code
    if job.refusal is not None:
        failed.code, failed.error, failed.hint = job.refusal
    job.read = True                         # its caller has its failure now
    raise failed


@tool(name="batch_cancel", structured_output=True)
async def batch_cancel_tool(st,
                            submission_id: Annotated[str, Field(
                                description="The id submit_cubin_batch returned.")]) -> dict[str, object]:
    """Cancel a submit_cubin_batch job that has not finished: stops the driver
    and cancels the in-flight Modal call best-effort. Returns {cancelled,
    status, freed}, plus note while freed is false. A finished job is left
    as it is (cancelled=false).

    Cancel an unfinished submit_cubin_batch job: stops the driver
    and cancels the in-flight Modal call (or kills the local worker)
    so no GPU keeps running for nobody. Finished jobs are left alone.
    freed says whether the job's GPU work had ended when this answered,
    as gpu_queue_cancel's does: false means the stop was asked but the
    Modal call or worker has not ended yet (a cancel Modal has not
    accepted keeps the call running), and note says so.
    """
    t0 = time.monotonic()
    job = _batch_job_for(st, submission_id)
    if job.terminal:
        job.read = True                     # its canceller knows how it ended
        return _with_freed(st, {"submission_id": submission_id, "cancelled": False,
                                "status": job.status_label()})
    t = job.task
    if t is not None and not t.done():
        # the job's own stop: it is marked cancelled before its dispatch sees the cancel, so the
        # dispatch's gpu_queue row says "cancelled" (sched._ended_why)
        job.stop("cancelled by batch_cancel")
        try:
            await asyncio.wait_for(asyncio.shield(t), timeout=5.0)
        except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
            pass
    job.fail("cancelled by batch_cancel", cancelled=True)
    job.read = True                         # its canceller knows how it ended
    # The scheduler keeps the job's gpu_queue row until its Modal call or worker has really
    # ended, so the reply waits briefly for the row to go, but only within what the driver's stop
    # left of CANCEL_REPLY_S, so a slow stop adds no wait of its own.
    rem_s = max(0.0, t0 + CANCEL_REPLY_S - time.monotonic())
    await st.gpu_jobs.wait_submission_free(submission_id, rem_s)
    out = _with_freed(st, {"submission_id": submission_id, "cancelled": True,
                           "status": job.status_label()})
    log.info("batch_cancel sid=%s freed=%s", submission_id, out["freed"])
    return out


#: How long after it was asked batch_cancel stops waiting for the job's GPU work to end and
#: answers freed: false. The time the driver's stop took counts against it, so the wait for freed
#: adds nothing once the stop has used it up. Only that wait is bounded, though. The driver's stop
#: may itself wait up to 5 s, a wait older than Atlas 4 item 9.18, so a slow stop can still answer
#: past KernelScope's 3 s cancel timeout (op_worker.py:_BATCH_CANCEL_S).
CANCEL_REPLY_S = 1.0


def _with_freed(st, out: dict) -> dict:
    """``out`` with freed (whether no GPU work of the job is left) and, while some is, the note."""
    out["freed"] = not st.gpu_jobs.held_by(out["submission_id"])
    if not out["freed"]:
        out["note"] = gpu_tools.STOPPING_WORDS
    return out
