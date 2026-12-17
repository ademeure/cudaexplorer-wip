# Shared GPU: operator and user guide

This page explains how to turn on and use the KernelBox MCP server's priority scheduler, which
lets people at the keyboard and LLM agents share GPUs: human work goes first, and agent work
fills the gaps. The design and mechanics are in
[KBOX_SCHEDULER_INTERNALS.md](KBOX_SCHEDULER_INTERNALS.md), the queue order is in
[MCP_QUEUE.md](MCP_QUEUE.md#queue-policy), and the background-batch yield and kill are in
[KBOX_PREEMPTION.md](KBOX_PREEMPTION.md).

Everything here is off by default. A server with none of these settings and untagged tokens runs
a plain FIFO queue.

## See it work without a GPU

`studio/kernelbox/scripts/research/scheduler_demo.py` is a discrete-event simulation of the real
`FairShareScheduler` policy with humans and LLM agents sharing one pool:

```bash
python studio/kernelbox/scripts/research/scheduler_demo.py                  # humans against LLMs on one pool
python studio/kernelbox/scripts/research/scheduler_demo.py --reserve-idle --llm-floor 0.3
python studio/kernelbox/scripts/research/scheduler_demo.py --gantt          # text timeline of a human jumping the queue
python studio/kernelbox/scripts/research/scheduler_demo.py --anim r.html    # interactive replay in a browser
python studio/kernelbox/scripts/research/scheduler_demo.py --anim-compare c.html   # FIFO and priority side by side
```

## Turn on the scheduler

Set these in the MCP server's environment and restart it (or redeploy it on Modal). All are
optional.

| Variable | Default | Meaning |
|---|---|---|
| `KBOX_MCP_PRIORITY_SCHED` | off | `1` turns on the priority queue; otherwise the plain FIFO `GPUQueue` is used |
| `KBOX_MCP_SCHED_SLOTS` | the GPU concurrency | GPU slots the scheduler governs, clamped to the backend's real ceiling: the account-wide cap of 10 on Modal, `--gpu-concurrency` on the local backend |
| `KBOX_MCP_LLM_MIN_SHARE` | 0.0 | optional guaranteed LLM fraction of recent GPU-seconds; 0 gives humans absolute priority |
| `KBOX_MCP_LLM_MIN_SLOTS` | 0 | optional unconditional LLM concurrency floor; a floor of 1 on a single-GPU pool would block humans |
| `KBOX_MCP_HUMAN_HEADROOM` | 1 | slots held back for humans |
| `KBOX_MCP_SCHED_RESERVE_IDLE` | off | keep the headroom idle for recently active humans: near-zero human wait for a little LLM throughput |
| `KBOX_MCP_SCHED_WINDOW_S` | 30 | half-life in seconds of the share accounting |
| `KBOX_MCP_DEFAULT_CLASS` | `human` | class of a token that names none |
| `KBOX_MCP_HUMAN_RATE_LIMIT_EXEMPT` | off | human-class callers skip the rate limiters |

Raise the LLM floors only on a pool that cannot add GPUs and must guarantee agents some
progress. The scheduler governs the admission of every GPU tool (`run_cubin`, `run_cubin_batch`,
`submit_cubin_batch`, `run_harness`, `profile_cubin` and `profile_cubin_batch`). The
background-batch settings (`KBOX_MCP_SCHED_BG_*`, `KBOX_MCP_SCHED_SHORT_*`) are listed in
[KBOX_PREEMPTION.md](KBOX_PREEMPTION.md#settings).

`max_depth` (the `--max-queue` flag or `KBOX_MCP_MAX_QUEUE`, default 20) applies to the human
line and the background line separately. Parked campaign batches never answer a human's run
with "GPU queue full", and a burst of human waiters cannot refuse a campaign whose own line is
empty.

## Tag tokens with a class

`class` is a separate axis from the tier (`admin` or `standard`). Add it to each entry of the
tokens file (`--tokens-file`) or of `KBOX_MCP_TOKENS_JSON`:

```json
{ "agents": {
  "alice":   {"token": "sk-kbox-...", "tier": "standard", "class": "human"},
  "agent-7": {"token": "sk-kbox-...", "tier": "admin",    "class": "llm"}
}}
```

- `"class": "human"` gets burst priority and fast turnaround.
- `"class": "llm"` runs in the background line.
- An untagged token gets `KBOX_MCP_DEFAULT_CLASS` (default `human`, so nobody is starved by
  accident). Tag your agents `"llm"`.

Tokens load once, at start, so a change needs a restart. Who holds which token matters more than
the settings, because the scheduler classes a request by its token and a request may only lower
its own priority. Give the human token only to the program a person drives (for example a
KernelScope UI server), and give agents and campaign scripts an `llm` token. If agents can read
the human token by default, they will ride the human line.

A request may lower itself to the background line with `priority="background"` on a GPU tool. A
client sends that hint only when `server_status.capabilities.priority_hint` is advertised. The
hint never raises priority: an `llm` token asking for more is ignored. Direct callers such as a
CLI or a campaign can export `KBOX_MCP_PRIORITY=background`. A KernelScope server decides per
request which line its runs join (`gpu_priority_for_request` in
`studio/kernelscope/src/lineinfo_split/serve/principal.py`): a signed-in human and a browser on
loopback are interactive, while agents, unknown callers and every `/mcp` request are background,
and so are loopback scripts when `KSCOPE_LOCAL_ACTOR_PRIORITY=background` is set.

## A dedicated single GPU

The same scheduler serves a box that runs `kbox-mcp --gpu-backend local --gpu-concurrency 1`.
There the slot count is 1: the scheduler follows `--gpu-concurrency`, and a larger
`KBOX_MCP_SCHED_SLOTS` is clamped down with a warning, because a second slot on one GPU would run
a background batch beside the human's run instead of after it. A systemd drop-in turns it on:

```ini
[Service]
Environment=KBOX_MCP_PRIORITY_SCHED=1
Environment=KBOX_MCP_SCHED_SLOTS=1
```

What keeps the human's wait short on one slot:

- A background `run_cubin_batch` runs in chunks and hands the slot to a parked human between
  chunks, then re-enters the line behind that human and ahead of fresh background work. It also
  yields to a queued background run declared `whole_step`.
- While a chunk runs, a parked human gets the item in flight killed, within its kill budget and
  protection window, and the chunk runs again later. A hung fuzz kernel dies with its worker
  instead of holding the slot until its watchdog fires.
- Human batches are never chunked, and batches on the Modal backend keep their shape.
- The campaign sees the same results in the same order. The envelope gains `yields` and
  `yield_wait_s` (folded into `queue_wait_s`, so the timing split still adds up), and the server
  log prints each hand-over. Counters are in the `gpu_queue` tool and in the admin
  `server_status` under `bg_batch_yields`.
- `KBOX_MCP_GPU_TASK_TIMEOUT_S` bounds a batch's execution time, not counting yields and killed
  attempts. When it expires, or the caller cancels, the item in flight is killed through the same
  preempt event and the slot frees as soon as the worker exits. Only an attempt with no preempt
  event runs to completion first (every attempt when `KBOX_MCP_SCHED_BG_PREEMPT_MAX=0`, or, once
  the kill budget is spent, when `KBOX_MCP_SCHED_BG_PROTECT_S=0`), and the error then says the
  slot is held until it does.
- `human_headroom` is clamped to 0 on one slot. That is silent, because headroom only acts
  through the LLM share floor and the idle reservation, which are both off here.

## Check that it works

After a restart with the scheduler on and two tokens of different classes:

- The server log prints `GPU queue: PRIORITY scheduler ENABLED (...)` at start-up with the
  effective slots and floors, and every `run_cubin_batch done ... (queue X.XXs)` line says how
  long that caller waited.
- `server_status` echoes `your_class` for each token, and with the scheduler on its `gpu_queue`
  shows `priority_scheduler: true` and a `scheduler` block with the running and pending counts
  per class, the realized GPU share and whether the floor is met.
- For a human-friendly view of the shared pool, run the status script:

```bash
python studio/kernelbox/scripts/kbox_status.py            # once
python studio/kernelbox/scripts/kbox_status.py --watch 2  # refresh every 2 seconds
```

These checks need no GPU, so run them first after every deploy.
