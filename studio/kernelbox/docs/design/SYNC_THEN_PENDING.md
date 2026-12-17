# Sync, then pending: a blocking GPU call that outlives its caller's wait

MCP clients often give a tool call about 60 s. A blocking GPU call that runs longer used to be
lost when the client gave up: the server cancelled it, and the agent sent the same work again and
paid for it twice. Since the sync-then-pending change, a blocking call that is still running
after N seconds answers with a submission id instead, and the run goes on as a batch job that the
caller can collect later. This page describes that contract. The code is
`python/kernelbox/mcp/pending.py`, with the job store in `python/kernelbox/mcp/batch_jobs.py`.

## What a blocking call does

The five blocking tools are `run_cubin`, `run_cubin_batch`, `run_harness`, `profile_cubin` and
`profile_cubin_batch`. Each runs as a batch job from its start, under the `submission_id` it
shows in `gpu_queue`. The tool waits for the job for at most N seconds, where N is
`KBOX_MCP_SYNC_PENDING_S` (default 45, and 0 turns the feature off for every client).

A call's own `wait_s` sets its N, from 1 s up to the router's request cap
(`settings.modal_request_timeout_s`). `wait_s: 0` makes that one call never answer pending: it
waits to its end, and a caller who leaves cancels it. Any other value is refused at the top of
the tool, before its preparation, its rate-limit token or any other side effect. A `wait_s` above
`CLIENT_SAFE_WAIT_S` (50 s) is accepted but cut to 50, and the pending reply says so in
`wait_s_note`, because a client that gives up before the pending reply cancels the run and never
sees its id. `server_status.capabilities.sync_pending_s` is the server's N (0 means off). A
client sends `wait_s` only when that key is present, since an older server rejects the argument.

| The job when the call has waited N s, or the caller leaves | Reply and effect |
|---|---|
| it ended before N (finished, failed or refused) | the normal reply, and the job record is dropped at once |
| it is still running at N | `{pending: true, submission_id, state, waited_s, keeps_running, next, cancel}`, and the job is now detached: the batch store owns it |
| the caller leaves before N (disconnect, client timeout, cancel) | the job is cancelled as before (`_stop_abandoned` in `mcp/sched.py`), never detached |
| the caller leaves after the pending reply | nothing: the job runs on under the detached rules |

**One outcome at N.** Detaching is one step under the job's lock, so the job is either ended (the
normal reply wins) or detached (the pending reply wins), never both and never neither. A
disconnect races for the same lock: if it gets there first the job is cancelled, and if the detach
got there first the disconnect has nothing to cancel.

**Visible only once detached.** The `submission_id` reaches `batch_status`, `batch_result` and
`batch_cancel` only after the pending reply is made. The batch tools authorise a detached job
exactly as a `submit_cubin_batch` job (`_batch_job_for` in `mcp/tools/batch.py`): the same token,
a sub-client's own jobs and the token's jobs without a sub-client header, and an admin sees all.
Anyone else gets the "Unknown or inaccessible submission_id" words.

**The job keeps a blocking call's rules**, before and after the detach: one deadline from its
start, the GPU app's bounded wait and a blocking call's retry wording.

## The pending reply

```json
{"pending": true, "submission_id": "<id>", "state": "running", "waited_s": 45.0,
 "keeps_running": "The run goes on after this reply: collect its result with batch_result, or stop it with batch_cancel. A finished result is kept 600 s; a server restart or deploy loses the run.",
 "next": "batch_result {submission_id: \"<id>\", wait_s: 30}",
 "cancel": "batch_cancel {submission_id: \"<id>\"}"}
```

The words say "the run goes on" rather than "keeps its GPU", because at N the job may still be
waiting in the GPU queue, and `state` says which. `batch_result` returns the same reply the
blocking tool would have returned, and a failed job raises the same refusal text. `batch_result`
takes `wait_s` (0 to 30 s) and returns as soon as the job ends, so a client collects with one call
per 30 s.

## Bounds on a detached job

- **Count.** While it holds or waits for a slot, a detached job counts against the caller's
  per-agent GPU cap (`KBOX_MCP_GPU_PER_AGENT_CAP`), as it did while its caller waited. From its
  start it also counts against `KBOX_MCP_BATCH_PER_AGENT_CAP` (default 8) as an unfinished batch
  job. A blocking call that would make one unfinished job too many is refused at the top of the
  tool. A `wait_s: 0` call is driven by a job in no store (`pending.run_blocking`), so it is not
  counted and its id reaches no one, but `gpu_queue_cancel` can still stop its row.
  `server_status.batch_jobs.open` counts detached jobs only.
- **Time.** The job keeps the deadline it had (the task budget, the placement allowance and the
  GPU class's own execution cap). Detaching never extends it.
- **Result.** A finished result nobody collected is dropped after `KBOX_MCP_BATCH_RESULT_TTL_S`
  (600 s), as for any batch job.
- **Restarts.** A router restart or a deploy loses a detached job like any batch job. The pending
  reply says so, and `kbox_orient`'s note on blocking calls says it too.

## Cancel on disconnect

A blocking call whose caller leaves before N must still be cancelled. Over stateless JSON HTTP
(the local server's `--stateless-json`) the MCP SDK never reads past the request body and uvicorn
never cancels an app, so `auth._CancelOnDisconnectApp` cancels a POST whose client leaves before
its reply starts. Both the local server and the Modal router wrap their app in it.

## Clients

`rsi_core.mcp.call` and `call_once` follow a pending reply by themselves: they poll
`batch_result {submission_id, wait_s}` until the job ends or the caller's own timeout runs out,
then return the normal envelope. On their own timeout they send `batch_cancel` (best effort) and
raise their usual timeout error, naming the `submission_id`. Only the five blocking tools are
followed. The follow runs outside the call's retry loop, so a poll that fails is never a resend
of the GPU call. A run lost after its pending reply raises an error naming its id and is never
sent again, because the client cannot prove that a lost run never started.

KernelScope's client runs GPU work through `submit_cubin_batch` and polls when the server offers
it. Its blocking calls (`run_harness`, `profile_cubin`, and the fallback `run_cubin_batch`) send
`wait_s: 0` to a server that lists `sync_pending_s` (`_never_pending`). KernelScope stops a
running lane by killing its worker, which sends nothing, so only a request that is still open
turns that kill into a cancel. Without `wait_s: 0`, a run that had answered pending would run on
to its own deadline and hold its slot while the replacement waited behind it.

## What does not change

- A call that ends within N s gets exactly the reply it got before.
- The local backends follow the same rule, and `KBOX_MCP_SYNC_PENDING_S=0` restores the old
  behaviour on any backend.
- `submit_cubin_batch` jobs behave as before, and `batch_result`'s `wait_s` defaults to 0.
