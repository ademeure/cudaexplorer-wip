# The cost log: what each Modal GPU operation really cost

A KernelBox on Modal writes one line per GPU operation, and one line for its router every ten
minutes, so that you can see where the money goes: the kernels themselves, the time around them,
container starts, idle containers, or the router. Each deployment writes the log in its own Modal
workspace, so a person who installs their own KernelBox ([docs/modal.md](../../../docs/modal.md))
is the only one who can read theirs. Deleting the Modal environment KernelBox runs in removes the
log with it. In a default environment, `modal volume delete kbox-usage` removes it.

## Reading it

```
python -m kernelbox.usage --modal [--env main] [--day YYYY-MM-DD | --days 7] [--ops] [--bill modal]
python -m kernelbox.usage --dir DIR [...] [--bill report.json]   # files copied with: modal volume get kbox-usage / DIR
```

`--modal` reads the Volume `kbox-usage` of the workspace your Modal login points at. The command
prints four tables:

1. A summary: seconds and USD for the GPU working on operations (and, within that, the kernels'
   own time), the GPU starting containers, the GPU idle after operations, the GPU containers' CPU
   and memory, and the router's CPU and memory.
2. By hour (UTC).
3. By GPU type and kind of operation (`run`, `ncu`, `harness`), with USD per operation.
4. With `--ops`, one row per operation.

`--bill modal` adds Modal's own bill for the same days (`modal billing report -r h
--show-resources --json`), per app (`kernelbox` is the router, `kernelbox-gpu` the GPU containers)
and resource, beside the log's estimate and the difference in percent. Its line "billed to no
operation" is what Modal billed KernelBox that no operation and no router line explains. `--bill
FILE` reads a saved report instead.

## What a line holds

Lines are JSON, one per line, in one file per UTC day and router container:
`<day>.<router>.jsonl`. A line holds seconds and counts only. It names no kernel, source, label,
path, token, person or Modal container (a container is the first 8 hex of the sha256 of its id),
and it gives the operation's time rounded down to the minute. An absent field means unknown, never
0.

| field | meaning |
|---|---|
| `v`, `where`, `seq` | 1, `"modal"`, and the line's number in its router's files (a retried write can leave a line twice; the report keeps one) |
| `kind`, `tool` | `run`, `ncu`, `harness` (or `other`), and the MCP tool |
| `at` | when the operation was submitted, rounded down to the minute (in the form `YYYY-MM-DDTHH:MMZ`) |
| `outcome` | `ok`, `failed`, `timeout`, `refused` or `cancelled` |
| `gpu_type`, `pool`, `items` | the GPU asked for, when the GPU catalog names it (any other word is left out, so a typo or a kernel's name never lands here), `warm` (TrustedGpu) or `single` (a single-use container), and the item count |
| `end_s` | the whole call, from the tool's entry (`total_s`, [BATCH_ENVELOPE_TIMING.md](BATCH_ENVELOPE_TIMING.md)) |
| `start_s`, `kbox_queue_s` | when KernelBox's own queue let it start; the same wait |
| `modal_queue_s` | the wait for Modal to place and start the call |
| `setup_s`, `bench_s` | the call's setup (compile, staging, transfer, glue), and the benchmark's own loop within it |
| `kernel_s` | the kernels' own time: kernel execution plus launch latency, from the worker's GPU events (`gpu_active_s`) |
| `gpu_s` | the seconds the GPU containers worked on the call, from their own clocks |
| `cold`, `boot_s` | whether it paid a container's start, and that start's length (container start to the call's start) |
| `cpu_s` | the GPU containers' CPU-seconds for the call (their count less the one at the call seen before; at the first call seen on a container, everything since its boot) |
| `dispatches` | one entry per container call: `container`, `c_start_s` and `c_end_s` (the call's start and end in seconds since that container booted), `gpu_s`, `gpus` (when the container holds more than one GPU), `cold`, `boot_s`, `cpu_total_s`, `cpu_s`, `mem_gib`, `mem_src`, `call_index` |

A call whose result arrives after a later call on the same container gets no `cpu_s`, because the later count holds it, so a container's calls add up to its count in any order and no
CPU-second is counted twice. One limit: two routers that overlap during a deploy each see a warm
container's first call as their first, so for that container both files hold its count since boot.

The router's line has `kind: "router"`, `router`, `wall_s`, and what it used: `cpu_s`,
`mem_gib_s` (GiB-seconds) and `mem_gib_max`. It also has what Modal bills for that use,
`cpu_billed_s` and `mem_billed_gib_s`, which take the larger of the request and the use in each
30 s sample. A sample with no reading still bills the request, and its seconds go in `unread_s`.
It ends with what Modal bills the router on: `cpu_req`, `mem_req_gib`,
`nonpreemptible`, `region` and `gpu_region`. The router reads the deploy's
`KBOX_MCP_NONPREEMPTIBLE` and `KBOX_MCP_REGION`, which its image bakes in
(`settings.MODAL_IMAGE_ENV`). The lines end at each ten minutes of the UTC clock, also after a
stalled sample, which is shared out by time, so no line spans two hours, and `at` is the interval's
start. A line's `pool` comes from the results' own container labels. The first line after a router
starts counts from its container's start, because Modal bills the boot too.

## What is measured and what is estimated

Measured: every field above. The kernels' time comes from CUDA events around each launch. A
container's CPU and memory come from its cgroup (`kernelbox/_container_usage.py`), which counts a
page shared by several processes once, as Modal does. Where a container has no cgroup files, they
are summed over `/proc` instead, which counts a shared page once per process (`mem_src: "proc"`).

Estimated by the report, not the log:

- **The idle tail.** After a call, Modal keeps a warm container up, and bills it, until the next
  call or until its window plus a stop lag runs out. The report gives each call the gap to the
  next call on the same container, which it reads from `c_start_s` and `c_end_s`. After a warm
  container's last call it adds the window (5 s, `KBOX_TRUSTED_GPU_IDLE_S`) plus the time Modal
  takes to stop it, the 8.5 s the GPU catalog's idle-tail cost line counts too
  (`gpu_catalog.IDLE_STOP_DELAY_S`). Compared with Modal's bill over one working day, the stop
  took 6.8 s past the window on B200 and 9.7 s on RTX PRO 6000, so the report came to 6 % over the
  bill on B200 and 1 % under it on RTX PRO 6000. The spend cap uses a longer stop lag,
  `_gpu_warm.STOP_LAG_S` (35 s), as a safe upper bound, and the report does not use it because it
  would bill the GPUs almost twice what Modal does. A single-use container
  ends after its one call. Its stop is not measured, so the report adds a guess of 2 s, and the
  comparison with the bill checks it. A keep-warm window longer than 5 s shows up as billed to no
  operation.
- **The GPU containers' CPU and memory.** The report prices what their cgroup reads, and that is
  more than Modal bills: over one working day the bill implied 0.40 cores and 1.02 GiB per
  billed GPU second, where the cgroup read 0.90 cores and 3.48 GiB (its `memory.current` counts
  the page cache). The line is under 1 % of the bill, so the report overstates it and
  leaves it so until a reading that matches the bill is found.
- **Calls without container stamps.** A harness run's results carry no container block,
  so the report takes its GPU time as its wall less its two queues, and marks it with `*`. An
  operation that raised has no results (no `items`), so the report does not guess how much of its wall held a
  GPU, and its cost shows in the bill's "billed to no operation" line.
- **GPU-seconds.** A container's seconds times the GPUs it holds.
- **USD.** GPU seconds use the GPU catalog's price (`kerneltools/data/gpu_catalog.json`), times the
  GPU count. CPU and memory use Modal's published prices, at least the request: 0.0000131 USD per
  core-second and 0.00000222 USD per GiB-second. A non-preemptible container pays 3 times that. A
  region pin costs 1.15 times for a broad region (`us`) and 1.75 times for a narrow one
  (`us-east`). The 1.15 matched the router's bill when it was checked. The GPU classes request nothing,
  so Modal's defaults (0.125 cores, 128 MiB) are their floor. Each operation is priced at its own
  GPU type's rate.
- **The bill.** `modal billing report` covers the whole workspace, so `--env` also picks that
  environment's rows of the bill.

## What it costs

Recording an operation builds one small dict and appends it to a list: 14 to 29 us per operation
at the median and 34 to 43 us at the 99th percentile, measured on a Linux build machine over
20,000 records of an 8-item batch, in three runs beside other jobs. One thread writes the lines
every 30 s, at 7 to 15 us a line. Each day's lines go in one write. A write that fails is cut back
to where it began and its lines go again at the next flush. When the cut fails too, or the file's
close reports an error after the write, lines may then appear twice, and the report keeps one of
each by its `seq`, so no line is lost and none counts twice. The retry then starts on a line of
its own, so a line the failure cut short loses only itself. A commit of the Volume runs on a
thread of its own, because the SDK's commit has no deadline, and a failed one is retried at the
next flush. At the router's exit, its last line and the queued lines are written and committed.
The exit runs at interpreter shutdown (atexit), where Python 3.12 starts no thread, so that last
commit runs in the exit's own thread. The GPU container reads its cgroup, or `/proc`, once per
call, at its end. Reading `/proc` for 20 processes took 0.3 to 0.5 ms on the same machine. A line is about
460 bytes.

## Where it lives in the code

- `python/kernelbox/mcp/usage_log.py` builds the lines and writes them. `mcp/tools/run.py` and
  `mcp/tools/profile.py` call it once per operation, beside the time split.
- `python/kernelbox/_container_usage.py` reads a Modal container's CPU and memory. The GPU
  containers stamp it on each call's `timings.container` (`_modal_committer._stamp_fn_epochs`), and
  the router stamps whether the call paid the container's start (`_gpu_client._booted_after_send`).
- `python/kernelbox/mcp/modal.py` mounts the Volume `kbox-usage` on the router only and starts the
  log.
- `python/kernelbox/usage.py` is the report.
