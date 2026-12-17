# Batch envelope timing: where the server's time went

`run_cubin`, `run_cubin_batch` and the async `submit_cubin_batch` reply with
one envelope per dispatch, and the envelope carries a time split.
Every value is seconds on the kernelbox server's clock, rounded to 0.1 ms.

## The call's split, and its warning

Every GPU tool's envelope (`run_cubin_batch`, `submit_cubin_batch`'s
`batch_result`, `profile_cubin_batch`) carries six fields that split the call, and the one-item tools
(`run_cubin`, `profile_cubin`, `run_harness`) carry them on their result. Four of them split the
whole call, on Modal and on the local backend alike:

```
total_s = gpu_active_s + modal_queue_s + kbox_queue_s + setup_s
```

| key | meaning |
|---|---|
| `total_s` | The whole call. On the run tools it is `handler_duration_s`: from the tool's entry (a submitted batch: from its dispatch's start) to the envelope. On `profile_cubin` and `run_harness` it runs from the tool's entry, before validation, to the stored reports or the recorded result. |
| `gpu_active_s` | Kernel execution plus launch latency: the GPU time the worker's events measured around the call's launches and timing windows, about 10 us a launch more than the kernels alone on an L4 (see how it is measured, below). The sum of the items' `timings.gpu_active_s`, rounded to 1 us. |
| `modal_queue_s` | Time spent waiting for Modal to place and start the call, which we do not control. 0 off Modal. |
| `kbox_queue_s` | Time spent in KernelBox's own GPU admission queue: `queue_wait_s`, which on the local backend includes the waits of a batch that yielded its slot (`yield_wait_s`). |
| `setup_s` | `total_s - gpu_active_s - modal_queue_s - kbox_queue_s`: compiling, staging, the worker's session and layout, the benchmark's own loop, readback, transport and the server's own glue. |
| `bench_overhead_s` | The part of `setup_s` spent inside the `benchmark` and `repeat` phases the call asked for, less their kernels: the timing loop's syncs, L2 flushes, restores and checks. The sum of the items' `timings.bench_overhead_s`. |

No part is larger than what the parts before it left of `total_s`, in this order: `kbox_queue_s`
(measured on `total_s`'s own clock), `gpu_active_s` (the GPU's events), then `modal_queue_s`
(two machines' clocks). Each part is rounded first and then held to what is left, rounded down,
so the rounded parts never add up to more than `total_s`, and `setup_s` is never negative.

`time_warning` is one line, present when the setup outside the asked-for benchmark and repeat
(`setup_s - bench_overhead_s`) is at least `SETUP_WARN_S` (0.25 s), or the two queues together
are at least `QUEUE_WARN_S` (1 s). Both are constants beside `_stamp_time_split` in
`kernelbox.mcp.tools.run`. A benchmark's own loop is what the caller asked for, so it does not
warn, while a cold worker, a first compile or a slow transfer does. For example:
`setup took 0.62 s (0.41 s outside the asked-for benchmark and repeat) of this call's 0.70 s; GPU active 9.8 ms`.

A field the server cannot measure is null, never a guess, and `setup_s` and `bench_overhead_s`
are then null too:

- `profile_cubin` and `run_harness` have no GPU-active time for the whole call (NCU replays the
  kernel under its instrumentation, and a harness's own Python launches its kernels), so their
  `gpu_active_s` and `setup_s` are always null. The queue warning still applies.
- `gpu_active_s` is null when an item that did not fail has no `timings.gpu_active_s`: a session
  on more than one GPU (the worker's events see only GPU 0's stream, so the helper GPUs' kernels
  would be missing), a launch or timing window the worker could not time, a new connection to
  the worker during the item, or an item that started while the worker might still hold an
  earlier item's time (see the marks below). A failed item adds what it measured, or nothing.
- `modal_queue_s` is null when a Modal dispatch lacks the worker's epochs it is computed from.

### Turning it off

`KBOX_TIME_SPLIT=0` turns the whole split off ([ENV_VARS.md](../ENV_VARS.md)); any other value, or unset, keeps it
on. Each process reads it once (`kernelbox._kernel_time.TIME_SPLIT_ON`), and the Modal deploy
passes it to the router and the GPU containers alike. At `0` no session sets
`WORKER_FLAG_KERNEL_TIME`, so the worker records no per-launch event pairs and sends no report
bytes, and no envelope, item or Modal result gets the split's fields (`total_s`,
`gpu_active_s`, `modal_queue_s`, `kbox_queue_s`, `setup_s`, `bench_overhead_s`, `time_warning`,
`modal_dispatch_id`). The worker protocol is the same either way: the switch only stops the
client from setting a flag the protocol already has.

### How the GPU-active time is measured

The worker counts GPU-active time, kernel execution plus launch latency, and reports it in
replies the session reads anyway, so the count
sends no request of its own (`WORKER_FLAG_KERNEL_TIME`). The session sets
the flag on every RUN, SYNC and synced END_TIMING. A synced RUN's reply float, and four more
bytes after a SYNC's or a synced END_TIMING's reply, carry the kernel ms the worker counted
since its last report, or a negative number when it could not time a launch or window in that
time. Each connection starts the worker's count at 0 with no timing window open, so a worker from
the pool holds nothing of an earlier session. What the session sent on the last connection and
was not reported yet is then lost, so a mark taken before it gives null, and a window opened there
is gone. Requests still queued go out on the new connection: a queued launch keeps the marks None
until a report, and a queued START_TIMING until its END_TIMING. The session adds the reports
up (`kernelbox._kernel_time`), and an item takes
the difference between a mark before its launches and one after
(`_launch_and_report` in `kernelbox/_run_launch.py`).

- **Every foreground launch** outside a timing window is timed by an event pair recorded right
  around the driver's launch call, after the launch's own host calls, so host work (the next
  RUN's message, its module load, output clears, globals copies, launch attributes) is not
  counted. The GPU completes the start event before it starts the kernel, so a pair measures the
  kernel's execution plus its launch latency. On an L4 that was about 10 us a launch: 50
  synced launches of a spin kernel reported 10.324 ms against 9.810 ms by the kernel's own
  `%globaltimer` reads. Any wait
  on the main stream sums the finished pairs, so queued plan steps, the
  benchmark's warmup launches and the launch before each sample under `l2_start: "warm"` all
  count, whatever ends them.
- **Timing windows** (the benchmark's samples, its launch-count pilots and its check launch) time
  their own RUNs, which record no pair, so a launch is counted once. A closed window's elapsed
  time, everything the stream ran between its two events (its launches with their latency and
  any gap between them), is added at the first wait that finishes it, whether its END_TIMING
  synced or not. A SYNC
  inside an open window ends that: the window's launches so far go untimed, and the later ones
  get their own pairs.
- **Phased runs** time their own kernels: the pilot's chains and the measured phase add their GPU
  time on the session.
- Background RUNs, L2 flushes and a grouped session's scrub kernels add nothing, so they count as
  setup. A TIME_LAUNCH RUN (`run(time_launch=True)`, not used by the MCP tools) has its own events
  and no pair, so it makes the time unknown.

A mark sends nothing, so it can neither fail nor wait. It is a number when the last reply
reported everything the worker held, which is the case after a synced RUN, a SYNC or a synced
END_TIMING, and None while the worker may still hold time: after a queued launch, an END_TIMING
without a sync, or inside an open window. A plain item ends with a synced RUN and a benchmark
with a synced END_TIMING, so both marks are numbers. When an earlier item left something behind
(it failed with launches queued, or inside its benchmark with the window open), the next item's
time is null and the item runs as it would without the count. A window left open keeps the marks
None until a window ends or the session connects again.

The pairs come from a ring of 4096 whose events are made once per CUDA context. When the ring is
full, the pairs already finished are summed without waiting. Untimed are only a launch that finds
4096 pairs still running, a pair or window whose events cannot be made or read, a window started
again or released before a wait finished it, a window read while open, a TIME_LAUNCH RUN and a
negative window time. Any of them makes the item's `gpu_active_s` null rather than too small.

Cost: two event records per foreground launch, the end one while the kernel runs, and one
elapsed-time query at the next wait. On an RTX 5070 (an empty kernel, medians of a synced
launch's round trip), one pair per launch cost about 1 us: 27.8-28.4 us against 26.8-27.0 us.
On an L4 (1,000 synced RUNs of an empty kernel each way, in alternating fresh processes) a bare
synced RUN with no outputs took
110.1 us with the pairs against 94.2 us without them (+16.0 us, +17 %), while the session's
public call, which copies its outputs back, showed no difference (212.7 us against 216.6 us).
`run_steps`' per-step `worker_ms` stays 0, as before: the reply float it used to copy is now the
report.

### How the Modal queue is split from our own boot

On Modal, each dispatch's results carry `timings.modal_queue_s` (`_gpu_client._modal_queue_s`).
For the send that answered, it runs from the moment its spawn returned (`spawned_epoch`, so the
spawn call itself, which also uploads the payload, is setup):

| container | Modal's part ends at |
|---|---|
| booted after the send, restored from a memory snapshot | the first step after the restore: `boot.enter_epoch` |
| booted after the send, without a snapshot or the one that took it | the container process's start: `boot.proc_start_epoch` |
| up before the send, or no boot epoch to tell (an older class) | the call's start in the container: `modal_sched_s` |

Booted after the send means that our code started loading after `spawned_epoch`:
`boot.load_start_epoch`, or `boot.enter_epoch` after a restore, both sub-second. Without them,
`boot.proc_start_epoch` decides, which is built from the kernel's boot time in whole seconds and
so can be less than a second early: a process start less than a second before the send counts as
after it. The send that answered decides, so a container that came up during an earlier send's
wait is up before a retry, and one that booted after the send is cold for this call even when an
earlier call used it since, because its boot overlapped our wait. After those points the
container's boot (imports, the CUDA driver, the worker) is ours and counts as setup. When no
epoch can tell, the time counts as Modal's queue. These epochs come from two machines' clocks, so
each send's part is held within `[0, modal_sched_s]`, and a cold split can be off by up to a
second. The sends
before the one that answered (a stall retry, a resend after a retired container or to an older
GPU app) add their whole wait. A call whose batch yielded its slot makes one Modal dispatch per
chunk. Every result of a dispatch carries its split and the dispatch's own
`modal_dispatch_id`, and the envelope counts each dispatch once by that id. A Modal result
without it makes `modal_queue_s` null.

## Fields

| key | meaning |
|---|---|
| `handler_duration_s` | Tool handler wall: from the tool's entry to the envelope being built. A client's transport cost is its own wall minus this. |
| `duration_s` | Backend dispatch wall (unchanged). It includes `queue_wait_s`. |
| `queue_wait_s` | GPU admission queue wait (unchanged). |
| `backend_s` | Wall inside the backend's `run_cubin_batch` call. |
| `handoff_s` | `duration_s - queue_wait_s - backend_s`: thread hand-off and glue between admission and the backend call. |
| `worker_s` | Sum of every item's `timings.container_total_s`: the worker windows (session, layout, run, readback, teardown). |
| `clock_sample_s` | The post-batch clock sample (`gpu.clocks_mhz.sampling_ms` of the first item). Absent when no item carries a sample. |
| `seed_memo_s` | The batch seed memo's own work outside the worker windows: building it (one parse of every payload), dropping a recipe's device copy when the last item that names it ends, and releasing it at the end of the call. Absent when no result carries it (an older worker, or a batch whose every item failed before it was timed). |
| `batch_glue_s` | `backend_s - worker_s - clock_sample_s - seed_memo_s`: payload parse, result encode and per-item Python outside the worker windows. |
| `server_s` | `handler_duration_s - worker_s`: everything on the server outside the worker windows. |

Identities (clamped at zero when clocks disagree by rounding):

```
handler_duration_s = worker_s + server_s
duration_s         = queue_wait_s + handoff_s + backend_s
backend_s          = worker_s + clock_sample_s + seed_memo_s + batch_glue_s
```

`backend_s`, `handoff_s` and `batch_glue_s` are present whenever the backend
call was timed (every backend). `clock_sample_s` needs a result with a clock
sample, `seed_memo_s` a result that carries it.

## Where seed time goes

A seed recipe is expanded on the CPU by the first item that needs it, inside
that item's window: its `timings.seed_s` (per buffer:
`timings.seed_profile.buffers[].resolve_s`). A later item of the same batch
with the same recipe gets the memo's bytes or a device copy (`path:
"device_cache"`) and pays little. So in a two-item compare the expansion sits
in the FIRST item's `seed_s`, not in the second's and not in
`batch_glue_s`.

`seed_memo_s` is only the memo's work between the windows. The worker
(`evaluate_run_payloads_json` in `kernelbox/one_off_run.py`) puts each backend call's value on
ONE result's `timings.seed_memo_s` (the shortest result, to keep the
re-encode cheap); the server sums it over the dispatch's results.

## Per-item copies

`server_s`, `handoff_s`, `clock_sample_s`, `seed_memo_s` and `batch_glue_s`
are also written into every item's `timings` dict, with the same value on each
item. Do not sum them across items. KernelScope folds the numeric `timings`
keys of the last item it ran for the user (in a compare, the patched side) into
`w:*` stages, so its stage table shows `w:server`, `w:handoff`,
`w:clock_sample`, `w:seed_memo` and `w:batch_glue` with no change on its side.
It also folds the envelope's `worker_s` and `backend_s` as `w:worker` and
`w:backend`, which account for `duration_s` when a dispatch holds more items
than the one whose timings it shows (a sweep's ten items, for example).

The single-item `run_cubin` result carries `handler_duration_s` at its top
level, like the other tools do.

## The clock sample

`gpu.clocks_mhz` is one advisory clock snapshot per batch, bound to the first
item's GPU UUID. It is read once the batch's launches are done (`scope:
post_batch`), with no launch running, so `current.sm` is the clock at that
moment, not a measure of the clock a kernel ran at. The compact `meta` line
says so ("after the batch, not under load; max N").

A full `nvidia-smi -q -x` XML dump after every batch would cost about 190 ms on
a B300, so the sample reads the cheapest source it has, in this order:

1. NVML in-process (`pynvml`, install extra `kernelbox[nvml]`): under 1 ms
   after the first call. `source: "nvml"`.
2. `nvidia-smi --query-gpu=... --format=csv,noheader,nounits -i GPU-<uuid>`:
   one short process. `source: "nvidia-smi"`. This path has no `max.video`
   key (not a query-gpu field); NVML reports it.

Both fill the same `current`, `max`, `applications` and `pstate` fields. A
field a board does not report is `"N/A"`, as before. `sampling_ms` is the cost
of the sample. A failed NVML init is remembered for the process; a restart
tries again.

On the local backend the sample runs AFTER the worker reserve refill has
started (`LocalGPU.run_cubin_batch` in `kernelbox/backends.py`), so a reserve spawn overlaps the sample
and the result decode instead of waiting behind them.
