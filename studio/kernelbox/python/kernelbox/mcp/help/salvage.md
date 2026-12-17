run_cubin / run_cubin_batch `salvage`: read outputs from a HANG or,
with on_error, a CRASH (2026-09-25). {"outputs": [i...] | "all"
(default), "snapshots": 0..8 (default 2), "interval_s": 0.01..2.0
(default 0.25), "on_error": false}.

When a launch of the item runs past its eval_timeout_s (a deadlock,
a livelock, or a kernel that needs more time), the item still fails
with the watchdog's error, and its error envelope carries
"salvage": {kind: "run_cubin_salvage@1", trigger: "watchdog",
timeout_s, outputs, snapshots: [{phase, t_s, outputs: [{index,
nbytes, sha256, encoding, data | file ...}]}]}.

- phase "live": `snapshots` reads, `interval_s` apart, taken while
  the kernel STILL RUNS. Bytes that differ between two live reads
  were written in between: those warps still make progress (a
  livelock, a slow kernel); bytes that stay put belong to warps that
  wait (a deadlock). Compare the entries' sha256 first.
- phase "after_kill": one read after the worker was killed: the
  final bytes.

With "on_error": true, a request of the item that FAILS (a launch
fault such as CUDA 700 illegal address or 715 illegal instruction, or
any other failed worker status) also reads the outputs once, after the
failure: phase "after_error", trigger "error", and "error" carries the
worker's message. The kernel has stopped by then, so that read is
final. Without on_error a failed request carries no salvage block.

Why the bytes survive: the server process owns every output arena
(cuMemCreate in its own CUDA context) and the worker only imports an
fd, so killing the worker leaves them mapped and intact. Each entry
is encoded like result.outputs[i] with that output's own return spec
(return mode none reads as {mode: volume, inline_up_to: 1 MiB}); a
volume entry pages with fetch_blob. t_s counts from the item's first
launch. A read that fails is listed under salvage.errors; it never
replaces the timeout or the error. An item that finishes or is
preempted carries no salvage block.

Write what you want to see from the kernel as it runs (progress
words, per-warp stamps): plain stores are enough, they reach L2 long
before the watchdog. KernelScope's ktime hang mode, the CUDA value
trace and sass_trace's crash mode use this.
server_status.capabilities: run_cubin_salvage, and
run_cubin_salvage_on_error for on_error.
