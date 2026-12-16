"""The compileiq_* tools over the state's Jobs (docs/COMPILEIQ.md). FastMCP titles each schema after
its function, so the names stay."""
import asyncio
import time
from typing import Annotated

from pydantic import Field

from kernelbox import compileiq as ciq
from kernelbox.mcp import validate
from kernelbox.mcp.tools.registry import tool

_CAMPAIGN_ID = Field(description="The campaign id compileiq_start returned (ciq_...).")


@tool(name="compileiq_capabilities", structured_output=True)
def capabilities(st) -> dict[str, object]:
    """CompileIQ availability on THIS MCP server and supported objectives; no GPU work. available=false carries a reason and a setup hint (the engine is an optional operator install)."""
    # open_campaigns: a busy check's whole answer, where compileiq_list shows a standard token its own.
    if getattr(st.settings, "storeless", False):
        # A storeless server offers no campaign: its records and bundles would be stored.
        return {"ok": True, "available": False,
                "reason": "this server keeps no store (kbox mcp --storeless), so it runs no "
                          "CompileIQ campaign",
                "hint": "Tune ptxas controls on a KernelBox that offers CompileIQ",
                "objectives": ["gpu_latency"], "static_sass": False, "artifact_store": False,
                "open_campaigns": 0}
    return {"ok": True, **ciq.capabilities(), "artifact_store": st.artifact_dir is not None,
            "open_campaigns": st.compileiq_jobs.open_count()}


@tool(name="compileiq_start", structured_output=True)
async def start(st,
                request: Annotated[dict, Field(description=(
                    "The campaign: {ptx, arch, cases: [{item: a run_cubin@1 item, "
                    "compare_outputs: [output indices]}], budget?, search_space?, "
                    "bandwidth?, objective?, ptxas_flags?, label?, provenance?}; other "
                    "keys are refused. See kbox_help('compileiq')."))],
                gpu_type: Annotated[str | None, Field(description=(
                    "A GPU label from gpu_catalog (default: the server's)."))] = None,
                posture: Annotated[str | None, Field(
                    description=validate.POSTURE_DESCRIPTION_SILENT)] = None,
                session: Annotated[bool | None, Field(description=(
                    "Local backend: run each dispatch in one grouped worker "
                    "session (default: the server's setting)."))] = None,
                validate_campaign_id: Annotated[str | None, Field(description=(
                    "Re-validate the best candidate of this finished or "
                    "interrupted campaign instead of searching; request may then "
                    "hold only {budget: {...}} overrides, and gpu_type must be "
                    "absent or the original."))] = None) -> dict[str, object]:
    """Start a bounded CompileIQ PTXAS search with real GPU timing on the selected backend (including Modal); check compileiq_capabilities first. request: ptx, arch, cases[{item:run_cubin@1,compare_outputs:[indices]}], budget?, search_space?, bandwidth?. All selected output buffers must match the baseline byte-for-byte. GPU work queues at background priority. One campaign runs per client (the token, or its X-Kbox-Client session), 4 per server; a start past that returns status queued with queue_position and starts by itself. To validate a retained candidate after interruption, pass validate_campaign_id and request containing only optional budget overrides; inputs, candidate bytes, compiler and GPU type stay pinned. Poll compileiq_status; only fresh A/B validated winners are exported."""
    return await st.compileiq_jobs.start(request, gpu_type, posture, session, validate_campaign_id)


@tool(name="compileiq_status", structured_output=True, off_loop=True)
def status(st,
           campaign_id: Annotated[str, _CAMPAIGN_ID],
           after: Annotated[int, Field(description=(
               "Return trials from this zero-based index on, 64 at a time, "
               "0..512; pass the reply's next_cursor to read the next "
               "page."))] = 0) -> dict[str, object]:
    """Campaign progress and bounded trial history. after is a zero-based trial cursor. Poll about once per second."""
    ciq.number(after, "after", 0, 512, integer=True)
    record = st.compileiq_jobs.get(campaign_id)
    trials = record.get("trials") or []
    count = len(trials)
    record["trials"] = trials[after:after + 64]
    created = record.get("started_at") or record.get("created_at")
    record.update(ok=True, terminal=record["status"] in ciq.TERMINAL, trial_count=count,
                  next_cursor=min(count, after + 64),
                  elapsed_s=time.time() - created if isinstance(created, (int, float)) else None)
    return record


@tool(name="compileiq_result", structured_output=True)
async def result(st,
                 campaign_id: Annotated[str, _CAMPAIGN_ID],
                 include_request: Annotated[bool, Field(description=(
                     "Also return the campaign's stored request."))] = False,
                 trials: Annotated[str | None, Field(description=(
                     "Add these trials' ACF and cubin bytes: 'all', 'top:K' (the "
                     "K fastest valid trials, 1..512) or indices like '3,7'; "
                     "default: none."))] = None) -> dict[str, object]:
    """Full campaign evidence; includes ACF and cubin bytes only for a validated improvement. Owner/admin only. trials ('all', 'top:K' or '3,7'; capabilities.compileiq_result_trials) adds those trials' ACF and cubin bytes (trial_artifacts).

    trial_artifacts = {schema: kernelbox/compileiq-trials@1, selector,
    default: {cubin} (the untuned build), trials: [{index, status, speedup?,
    acf, cubin (null when ptxas refused the trial)}], bytes, delivery}. Each
    artifact is {sha256, bytes} plus b64 (delivery 'inline', up to
    inline_max_bytes in all) or offset (delivery 'bundle': one returns/ file,
    bundle {file, sha256, bytes}; fetch_blob it until eof, then slice
    [offset, offset+bytes)). Every SHA-256 is the record's own; the server
    refuses a file that does not match it. top:K ranks valid trials by search
    speedup. A selection over max_bytes is refused: select fewer.
    """
    # Reads of the campaign store, which may wait in the task-store gate, and up to
    # TRIALS_MAX_BYTES of hashing: off the event loop.
    return await asyncio.to_thread(st.compileiq_jobs.result, campaign_id, include_request, trials)


@tool(name="compileiq_cancel", structured_output=True)
async def cancel(st, campaign_id: Annotated[str, _CAMPAIGN_ID]) -> dict[str, object]:
    """Stop the campaign, drain compiler/search subprocesses and cancel in-flight GPU dispatch; a queued campaign leaves the queue."""
    return await st.compileiq_jobs.cancel(campaign_id)


@tool(name="compileiq_list", structured_output=True, off_loop=True)
def list_jobs(st, limit: Annotated[int, Field(description=(
        "Most recent campaigns to return, 1..100."))] = 20) -> dict[str, object]:
    """Recent campaigns visible to this owner (or admin), including campaigns from a previous server process; a queued one has its queue_position."""
    ciq.number(limit, "limit", 1, 100, integer=True)
    return {"ok": True, "campaigns": st.compileiq_jobs.listing(limit)}
