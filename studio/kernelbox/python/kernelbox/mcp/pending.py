"""Sync-then-pending GPU calls: one still
running at N seconds detaches into a batch job, keeping its deadline."""
from __future__ import annotations

import asyncio
import functools
import logging
import math
import time
import uuid
from typing import Awaitable, Callable, Optional

from kernelbox.mcp import auth
from kernelbox.mcp import batch_jobs as _jobs

log = logging.getLogger("kbox.mcp")

TOOLS = ("run_cubin", "run_cubin_batch", "run_harness", "profile_cubin",
         "profile_cubin_batch")
MIN_WAIT_S = 1.0
# A client timing out at 60 s cancels before it receives an id.
CLIENT_SAFE_WAIT_S = 50.0
WAIT_S_DOC = ("Seconds (>= 1) before a call still running answers {pending: true, "
              "submission_id}; 0 = never; default: KBOX_MCP_SYNC_PENDING_S (45). Values "
              "above 50 are cut to 50: an MCP client that times out first cancels the run.")

# Race seam after N, before the atomic detach/disconnect decision.
_AT_N: Optional[Callable[..., Awaitable[None]]] = None


def wait_cap_s() -> float:
    from kernelbox.mcp import settings as _ks
    return float(_ks.modal_request_timeout_s())


def check_wait_s(wait_s) -> None:
    if wait_s is None:
        return
    bad = isinstance(wait_s, bool) or not isinstance(wait_s, (int, float))
    if bad or not math.isfinite(wait_s):
        raise ValueError(f"wait_s must be a number of seconds, got {wait_s!r}")
    if wait_s == 0:
        return
    cap = wait_cap_s()
    if not MIN_WAIT_S <= float(wait_s) <= cap:
        raise ValueError(
            f"wait_s must be 0 (this call never answers pending) or between "
            f"{MIN_WAIT_S:g} and {cap:g} s (the server's request cap), got {wait_s:g}")


def pending_after_s(st, wait_s) -> float:
    check_wait_s(wait_s)
    n = float(getattr(st.settings, "sync_pending_s", 0.0) or 0.0)
    if n <= 0 or wait_s == 0:
        return 0.0
    return min(float(wait_s), CLIENT_SAFE_WAIT_S) if wait_s is not None else n


def _wait_s_note(wait_s, n: float) -> Optional[str]:
    if wait_s is None or not wait_s or float(wait_s) <= n:
        return None
    return (f"wait_s {float(wait_s):g} was cut to {n:g} s: many MCP clients give up at 60 s, and "
            f"a client that leaves before the pending reply cancels the run and never sees its "
            f"submission_id. Poll batch_result for longer waits.")


def admit(st, wait_s) -> None:
    """Refuse, before any work, a blocking call that may answer pending when its caller has no room for one more
    job: per person for a person, as run_blocking's job counts (batch_jobs.BatchJobStore.check_room)."""
    if pending_after_s(st, wait_s) > 0:
        st.batch_jobs.check_room(auth.agent_id_var.get(), client=auth._client_sub_var.get(),
                                 person=auth._is_person())


def _pending_reply(st, job, waited_s: float, note: Optional[str] = None) -> dict:
    sid = job.submission_id
    ttl = float(getattr(st.batch_jobs, "ttl_s", 0.0) or 0.0)
    out = {
        "pending": True,
        "submission_id": sid,
        "state": job.status_label(),
        "waited_s": round(waited_s, 1),
        "keeps_running": (
            "The run goes on after this reply: collect its result with "
            "batch_result, or stop it with batch_cancel. A finished result is "
            f"kept {ttl:g} s; a server restart or deploy loses the run."),
        "next": f'batch_result {{submission_id: "{sid}", wait_s: {_jobs.MAX_WAIT_S:g}}}',
        "cancel": f'batch_cancel {{submission_id: "{sid}"}}',
    }
    waiting = job.waiting_message()
    if waiting:
        out["message"] = waiting
    gpu_wait = job.gpu_wait()
    if gpu_wait is not None:
        out["gpu_wait"] = gpu_wait
    if note:
        out["wait_s_note"] = note
    return out


async def run_blocking(st, tool: str, body, *, wait_s=None, n_items: int,
                       gpu_type: Optional[str] = None, compact: bool = False,
                       compactor: Optional[Callable[[dict], dict]] = None) -> dict:
    n = pending_after_s(st, wait_s)

    def fold(reply):
        return compactor(reply) if (compact and compactor is not None) else reply
    from kernelbox.mcp.tools import gpu as gpu_tools
    agent = auth.agent_id_var.get()
    kw = dict(client=auth._client_sub_var.get(), n_items=n_items, gpu_type=gpu_type,
              loop=asyncio.get_running_loop(),
              queue_snapshot=functools.partial(gpu_tools.gpu_queue_snapshot, st),
              tool=tool, detached=False, gpu_label=_jobs.default_gpu_label(st))
    # A call that never answers pending (wait_s 0) is driven by a job too, so its Modal placement
    # is followed. That job is in no store: it counts against no cap, and no id of it
    # reaches anyone.
    job = (st.batch_jobs.create(agent, person=auth._is_person(), **kw) if n > 0
           else _jobs.BatchJob(uuid.uuid4().hex[:12], agent, **kw))
    job.compact = bool(compact)
    job.compactor = compactor
    t0 = time.monotonic()
    job.start(functools.partial(body, job.submission_id), st.batch_driver_tasks)
    try:
        await asyncio.wait({job.task}, timeout=n if n > 0 else None)
        if _AT_N is not None:
            await _AT_N(job)
    except asyncio.CancelledError:
        if job.settle("leave") == "cancel" and job.task is not None:
            job.task.cancel()
            log.info("%s sid=%s: the caller left before %gs; cancelled", tool,
                     job.submission_id, n)
        st.batch_jobs.discard(job.submission_id)
        raise
    if job.settle("detach") == "detached":
        auth._reset_request_gpu_prefs()
        log.info("%s sid=%s still running after %.1fs: pending reply, the job "
                 "runs on%s", tool, job.submission_id, time.monotonic() - t0,
                 auth._client_log_suffix())
        return _pending_reply(st, job, time.monotonic() - t0, _wait_s_note(wait_s, n))
    st.batch_jobs.discard(job.submission_id)
    task = job.task
    if task is not None and not task.done():
        await asyncio.wait({task})              # its last step, after its end
    task = None
    auth._reset_request_gpu_prefs()
    if job.state == "finished":
        return fold(job.result)
    raise job.exc if job.exc is not None else RuntimeError(job.error)
