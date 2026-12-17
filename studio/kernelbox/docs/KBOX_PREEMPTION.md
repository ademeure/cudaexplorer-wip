# GPU preemption

This page explains how a person at the keyboard gets a shared GPU back from background work.
With the priority scheduler on (`KBOX_MCP_PRIORITY_SCHED`), `human` work is admitted before
`llm` work. What follows covers the case where the GPU is already busy with background work: on
the local backend a background batch yields its slot between items and can be killed mid-item.
The scheduler's mechanics are in [KBOX_SCHEDULER_INTERNALS.md](KBOX_SCHEDULER_INTERNALS.md), and
the queue order is in [MCP_QUEUE.md](MCP_QUEUE.md#queue-policy).

## Background-batch yield and kill

`_run_batch_with_gpu_yielding` in `mcp/sched.py` runs an `llm`-class `run_cubin_batch` (sent with
`priority="background"` or on an `llm` token) on the local backend in chunks of
`KBOX_MCP_SCHED_BG_CHUNK_ITEMS` items (default 1), one backend call per chunk unless the batch
merges chunks (below). It hands the slot to a waiting human in two ways:

- **Between calls.** It releases the slot, lets the gate admit the human, and acquires again
  with `requeue=True`, behind the human but ahead of fresh background work, so a yield never
  costs the batch its place. A bulk batch yields the same way, never by a kill, to a queued short
  background run (the short lane of [MCP_QUEUE.md](MCP_QUEUE.md#queue-policy)).
- **Mid-item.** While a call runs, the dispatch polls the gate every 0.02 s. When a human is
  parked it sets the call's preempt event (`kernelbox._worker_ipc.PREEMPT_EVENT`). The worker's
  socket wait raises `WorkerPreemptedError`, the session kills the worker (a hung fuzz kernel dies
  with it instead of holding the slot until its watchdog fires), the ticket is released, and the
  chunk runs again from scratch after re-admission.

### Merged chunks in a session batch

A batch that runs in a grouped worker session (`session: true`, or the server's
`KBOX_LOCAL_BATCH_SESSION`) runs neighbouring chunks as one backend call, sized toward
`KBOX_MCP_SCHED_BG_CHUNK_S` (0.25 s), because one call shares one worker and so pays the
worker's fixed cost once. Without a session every item gets its own fresh worker whatever the
call, so such a batch keeps one call per chunk.

- **Size.** A call of k chunks is predicted to cost the cheapest one-chunk call plus k - 1 times
  the most one chunk can have cost. That upper bound is the dearest call this batch has run, of
  any size and killed calls included, minus the cheapest one-chunk call, because a call cannot
  say which of its chunks was dear. The next call is the largest that fits the target at that
  cost, at most twice the last and at most 8 chunks. So one hang that the background watchdog
  ends stops merging for the rest of the batch. Jitter in the fixed cost, and a merged call's own
  chunks, count as the cost of one chunk, which costs speed only, never safety.
- **A session batch in the short lane runs as one call** of up to 8 chunks (`whole_step`, at
  most `KBOX_MCP_SCHED_SHORT_ITEMS` items, the lane on). It yields to nobody but a human, and a
  human can kill any merged call, so nobody waits on its size. After a kill it runs as one call
  again while its chunks' kill budgets last. A ktime capture (several launches, `session: true`,
  `whole_step`) therefore runs on one worker, as ktime needs, unless humans kill it past the
  budget.
- **After a hand-over** every batch starts again from one chunk, and so does every batch but a
  short-lane one **after a kill**. Kills count per chunk: a kill charges every chunk of the
  killed call, and a chunk past its kill budget always runs alone. A killed call counts for the
  size rule as a call as dear as its time up to the moment the kill was asked for. A killed
  call's work is lost, and a bulk batch retries its first chunk alone.
- **Nothing merges without a kill budget** (`KBOX_MCP_SCHED_BG_PREEMPT_MAX=0`), because a human
  would then wait for the whole call.
- **A yield cannot cut a merged call.** A whole-step run waits for all of it: about the target
  when its items cost what this batch's items cost before, and otherwise the items' own run
  time. That is not bounded by one watchdog per item, because `eval_timeout_s` bounds each
  launch and an item may launch many times.
- **What a merged call shares** is what one call of any session batch shares, over items the
  merge chose by timing: one clock sample (`clocks_mhz`) and one grouped session per run of
  state-equivalent items, so the `group` echo and `share_identical_cubins` sharing depend on the
  call's size. After a fault the rest of the group runs isolated, or is refused when the faulted
  session could not be confirmed destroyed.

### Bounds that keep this safe

- **Kill budget.** A chunk can be killed on demand `KBOX_MCP_SCHED_BG_PREEMPT_MAX` times (default
  3, and 0 means never kill an item in flight). After that each attempt is protected for
  `KBOX_MCP_SCHED_BG_PROTECT_S` (0.5 s), doubling per kill up to 2 s, and is killable again once
  the window passes, for as many attempts again as the budget. Then the window keeps doubling
  past 2 s, and once it would pass an hour the chunk runs to the end. So a chunk of any length
  still finishes after a few more kills, and a human then waits about as long as the agent has
  already lost. With `KBOX_MCP_SCHED_BG_PROTECT_S=0` the chunk runs to completion right after the
  budget.
- **Watchdog cap.** `KBOX_MCP_BG_EVAL_TIMEOUT_MAX_S`, off by default, lowers a background item's
  per-launch `eval_timeout_s` and never raises it. Set to 2, a hung campaign kernel dies in 2 s
  instead of the 20 s its client asked for, but every agent item longer than 2 s fails too, which
  is why it is off.
- **Chunk cuts never cross a `repeat.reference` edge**, so a repeat and its reference run in one
  chunk. A reference shared by every item makes the whole batch one chunk, which can still be
  killed mid-item but no longer yields between items. Lay campaign batches out as independent
  pairs or groups if you want them to yield.
- **The batch's timeout bounds productive time only**: completed calls plus the attempt in
  flight, never time spent yielded or in killed attempts. The campaign sees latency, not a
  timeout it did not cause.
- **A stopped caller** keeps the slot owned until the attempt in flight ends, and that attempt is
  killed at once through its preempt event, so no phantom slot is freed while the GPU is busy.
- Only a synchronous backend call on the local backend can be killed mid-item. On the Modal
  backend, and for `human`-class callers, a batch holds its slot whole.

The result envelope reports what happened: `yields`, `yield_wait_s`, `backend_calls` (with a
yield or a kill, every backend call the batch started, killed attempts included), `preempts`,
`preempt_wasted_s`, `backend_s`, and `eval_timeout_cap_s` and `eval_timeout_capped_items` when
the watchdog cap applied.

## Admission-time preemption was removed

The scheduler could once cancel a running evaluation to give a blocked human its slot. The only
driver that marked jobs preemptible left the product with the registered-task platform, so the
victim choice, its timer and its settings were deleted. The background-batch path above is the
only preemption.

## Settings

All are read once at start-up from `mcp/settings.py`. [ENV_VARS.md](../ENV_VARS.md) lists them
with the rest.

| Variable | Default | Effect |
|---|---|---|
| `KBOX_MCP_PRIORITY_SCHED` | off | the human-first queue; everything below needs it |
| `KBOX_MCP_SCHED_BG_CHUNK_ITEMS` | 1 | items per background chunk; 0 means a batch holds its slot whole |
| `KBOX_MCP_SCHED_BG_CHUNK_S` | 0.25 | target seconds of one background backend call of a session batch; 0 means one call per chunk |
| `KBOX_MCP_SCHED_BG_PREEMPT_MAX` | 3 | mid-item kills per chunk before protection; 0 means never |
| `KBOX_MCP_SCHED_BG_PROTECT_S` | 0.5 | protection window after the kill budget, doubling per kill as described above |
| `KBOX_MCP_BG_EVAL_TIMEOUT_MAX_S` | off | ceiling on a background item's watchdog |
| `KBOX_MCP_SCHED_SHORT_ITEMS` | 8 | a background run declared `whole_step` with at most this many items goes before bulk background work; 0 turns the short lane off |
| `KBOX_MCP_SCHED_SHORT_STARVE_S` | 5 | bulk background work waits at most this long behind the short lane |
