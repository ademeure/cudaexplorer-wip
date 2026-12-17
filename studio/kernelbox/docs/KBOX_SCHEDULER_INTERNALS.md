# KernelBox priority scheduler: internals

This page explains how the shared-GPU priority scheduler works end to end: the policy, the async
bridge and its cancellation handling, and the seams where the MCP server plugs it in. Read it
before you change `python/kernelbox/priority_scheduler.py` or the `_PriorityGPUQueue` class in
`python/kernelbox/mcp/gpu_queue.py`. How an operator turns it on is in
[KBOX_SHARED_GPU_UX_OPERATOR_GUIDE.md](KBOX_SHARED_GPU_UX_OPERATOR_GUIDE.md), the queue policy as
callers see it is in [MCP_QUEUE.md](MCP_QUEUE.md#queue-policy), and the background-batch yield and
kill are in [KBOX_PREEMPTION.md](KBOX_PREEMPTION.md).

## Design choices

- Every request carries an actor class, `human` or `llm`, taken from its token's `class` field.
  The class is a separate axis from the token's tier (`admin` or `standard`), because the tier is
  tied to the admin allowlist. An untagged token gets `KBOX_MCP_DEFAULT_CLASS` (default `human`,
  so nobody is starved by accident).
- A request may lower its own priority (`priority="background"`) but never raise it.
- Humans get absolute priority by default. The two LLM floors exist but default to 0, because
  LLM work should earn parallelism from more GPUs, not by reserving part of a contended one. A
  floor of one slot on a single-GPU pool would block the person at the keyboard.
- The scheduler lives in the one MCP server process. The server runs as a single container
  (`max_containers=1` on Modal), and that is load-bearing: the queue, its counters and the rate
  limiters are process-local. Several replicas would need a shared broker, which does not exist.

## Three layers

```
  GPU tool (run_cubin, run_cubin_batch, run_harness, profile_cubin, ...)
        |  mcp/sched.py _run_with_gpu, class from auth._effective_actor_class()
        v
  _PriorityGPUQueue       (mcp/gpu_queue.py)  per-agent cap, max_depth per class,
        |  acquire(agent) / release(agent)     admin bypass, LIFO tickets, short lane
        v
  AsyncFairShareGate      (priority_scheduler.py)  one future per waiter, one
        |  acquire() -> ticket / release(ticket)    policy-ordered pump, cancellation
        v
  FairShareScheduler      (priority_scheduler.py)  the synchronous policy:
                                                    queues, floors, accounting
```

The policy core is synchronous and deterministic, because the caller supplies `now`, so it is
easy to test and to simulate (`simulate()` in the same module, and
`studio/kernelbox/scripts/research/scheduler_demo.py`). The async machinery and the MCP concerns (identity, caps)
live in the thin layers above it.

## The policy (`FairShareScheduler`)

Each class has its own queue. Inside a class, groups (agent ids of the form `<group>/<member>`)
and then agents take round-robin turns, so one agent cannot starve another. When a slot is free,
`_choose(now)` picks the class in this order:

1. **LLM slot floor.** If fewer than `min_llm_slots` LLM jobs run and one is queued, it goes.
   This is unconditional.
2. **LLM share floor.** Otherwise, if the LLM class's projected share of recent GPU-seconds is
   below `min_llm_share` and an LLM job is queued, it goes, unless that would take a slot from
   `human_headroom` while a human waits.
3. **Human burst.** Otherwise a queued human job goes.
4. **Background fill.** Otherwise a queued LLM job goes. With `reserve_headroom_idle`, the
   scheduler may instead keep `human_headroom` slots idle while a human was active within
   `headroom_hold_sec`, so the next human waits close to zero.
5. Otherwise the slot stays idle.

`SchedulerConfig` clamps both floors so that neither class can be locked out: `min_llm_slots`
and `human_headroom` are each capped at `total_slots - 1`.

**Accounting.** The share is a time-decayed tally of GPU-seconds per class, with a half-life of
`window_sec`. On `release` the job's GPU-seconds (or `now - start`) are credited to its class,
and `_decay` ages both tallies on every read. The share floor therefore looks at recent work
only, and a class that idled for a while cannot bank credit and spend it later to starve the
other.

**Why this meets the contract.** Steps 1 to 4 dispatch something whenever a job is queued and a
slot is free, so the policy is work-conserving (the only idle slot is the deliberate reservation
in step 4). A human waits at most one job, because the scheduler admits work but never stops it.
KernelBox evaluations are short, so a job is a good quantum. The background-batch yield in
`mcp/sched.py` shortens that wait further on the local backend.

**Within a class.** A job that gave its slot up and came back (`resumed`, a batch that yielded
or was killed) keeps its place ahead of fresh work. With `short_first`, a short LLM job (the
short lane of [MCP_QUEUE.md](MCP_QUEUE.md#queue-policy)) goes before bulk LLM work until bulk
work has waited `short_starve_s`. A group whose jobs are marked `fair` (a token with
`"fair": true`, one server sending each of its users as a sub-client) still takes one turn
against other groups, but inside it the next job is chosen by `rsi_core.fairq.pick`: a job that
has waited `fairq.AGE_S` or more first, then the sub-client next by weighted stride
(`Job.weight`), and inside one sub-client its interactive jobs before its background ones.

**Per-type limit.** With `per_type` set, at most that many jobs of one GPU type (`Job.gpu_type`)
hold a place at once. The place is taken at admission and given back by `release_type`, not by
`release`, so a call that hands its slot over for a while keeps its type. On Modal this is
`KBOX_MODAL_GPU_MAX_CONTAINERS`. The short lane is turned off under a per-type limit, because its
starvation clock cannot tell bulk work held back by a busy type from bulk work passed over.

## The async bridge (`AsyncFairShareGate`)

The gate turns the synchronous policy into an asyncio admission gate. Each `acquire` creates a
future, wraps it in a `Job`, submits it, calls `_pump(now)` and awaits the future. `_pump` is
the only place that drains the policy: it calls `scheduler.acquire(now)` in a loop and resolves
each chosen job's future until the policy returns nothing. Futures therefore resolve in policy
order, not in arrival order.

**Cancellation** is the subtle part. A waiter can be cancelled (a timeout or a client abort) in
two states:

- **Still queued.** The `except CancelledError` branch calls `cancel_queued(job_id)` to remove
  it from its class queue.
- **Already admitted** (the future resolved, but the task was cancelled before it resumed).
  `is_running(job_id)` is true, so the branch forgets the admission, releases the slot and its
  GPU-type place, and pumps again.

`_pump` also skips a job whose future was cancelled between submit and admission, and gives its
slot straight back. Either way no slot leaks and the queue never wedges. `release(ticket)` frees
the slot and pumps, which may admit the next waiter. The caller owns release after acquire (in a
`try`/`finally`), and the gate owns cancellation during acquire. That split is the whole
contract.

`admit_now` counts a call that is already on a GPU as running at once, past the slots if they
are full, and nothing new is admitted until the running count is back under them.

## The MCP wrapper (`_PriorityGPUQueue`)

`_PriorityGPUQueue` is a drop-in for the plain FIFO `GPUQueue`, with the same
`acquire(agent)`, `release(agent)` and status surface, so `_run_with_gpu` does not change. It
adds:

- **Identity.** It reads `auth._effective_actor_class()`, which is the token's class unless the
  request sent a background hint, and passes it to the gate. A fair token's sub-clients are keyed
  by `auth._client_key()` and weighted by `auth._client_weight()`.
- **Per-agent cap, `max_depth` and the admin bypass**, kept from `GPUQueue`.
- **Depth per class.** `_check_queue_admission` asks the queue (`_admission_depth`) what counts
  against `max_depth`. The FIFO queue answers with the global waiting count. The priority queue
  answers with the caller's own class's `pending_counts()`, so a full background line cannot
  refuse interactive work and a burst of human waiters cannot refuse a campaign. The class read
  here is the class `acquire` records a moment later, with no suspension in between.
- **LIFO tickets per agent.** `release(agent)` without a ticket, as `_run_with_gpu` calls it,
  pops one of that agent's held tickets. Slots of the same agent and class are interchangeable,
  so LIFO is correct.
- **Human-waiting signal.** `watch_human_waiting()` returns a future that resolves when a human
  job is parked in the scheduler. The background-batch runner uses it to decide when to yield
  or kill.
- **Requeue.** `acquire(agent, requeue=True)` re-admits a batch that yielded, behind the human
  and ahead of fresh work of its class, and is exempt from the cap and depth checks it already
  passed.

`_priority_sched_config` in `mcp/gpu_queue.py` builds the config, and the queue is constructed
only when `KBOX_MCP_PRIORITY_SCHED` is set. Otherwise the plain `GPUQueue` is used and the
server behaves as before.

## Things to know when you extend it

- **The scheduler never preempts a running job.** It decides admission only. The background-batch
  yield and mid-item kill in `mcp/sched.py` are the only preemption, and they hand the slot back
  through the gate ([KBOX_PREEMPTION.md](KBOX_PREEMPTION.md)).
- **Total slots against the backend ceiling.** `KBOX_MCP_SCHED_SLOTS` defaults to the GPU
  concurrency and is clamped to the backend's real execution ceiling: the account-wide GPU cap
  (`_MAX_GPU_CONCURRENCY`, 10) on Modal, and `--gpu-concurrency` on the local backend. The
  scheduler governs admission to those slots and never raises the real limit. On a single local
  GPU it must not admit a second job, which would run beside the first instead of after it. The
  start-up line logs the config after its clamps.
- **Worst-case human wait on one slot.** One ticket covers a whole batch. Only on the local
  backend does a background batch yield between items or get killed mid-item. On Modal, or
  behind a human batch, a human waits for the rest of the batch that holds the slot (bounded only
  by the GPU task timeout), then goes ahead of every parked background job.
- **`cancel_queued` scans the queue.** That is fine for a handful of slots and short queues. Add
  a reverse index if queues ever grow large.
- **Reads mutate state.** `_decay` ages the credit on every `stats` or `acquire`, so always go
  through the methods and never read `_credit` directly.
- **Adding a class** means touching `ActorClass`, `_VALID_CLASSES`, `_normalize_class` and the
  policy branches. Keep the class orthogonal to the tier.
