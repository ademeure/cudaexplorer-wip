run_cubin / run_cubin_batch: run cubins or CUDA source on a GPU under a
declarative launch plan, and get the outputs back (their bytes or their
sha256), with optional checks, timing and diagnostics. This is the short
form: what a first item needs. Every key in full is one kbox_help call
away (the sections at the end).

A first item. run_cubin takes these keys as its arguments; run_cubin_batch
takes {"items": [item, ...]}, one dispatch for all of them::

    {"kernel_source": "extern \"C\" __global__ void scale(const float* x, float* y, float a, unsigned n) { unsigned i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = a * x[i]; }",
     "func_names": ["scale"],
     "inputs": [{"dtype": "float32", "shape": [1048576],
                 "distribution": "randn"}],
     "seed": 1, "n": 1048576,
     "plan": {"constants": {"BLOCK": 256}, "steps": [
       {"kernel": 0, "grid": "(n + BLOCK - 1) // BLOCK", "block": "BLOCK",
        "params": [{"ptr": "input", "idx": 0}, {"ptr": "output", "idx": 0},
                   {"scalar": "float32", "value": 2.0},
                   {"scalar": "uint32", "expr": "n"}]}]},
     "outputs": [{"spec": "float32;n=1048576"}],
     "benchmark": {"benchtime": 0.5}}

The keys it uses:
- kernel_source (CUDA C++, compiled on the worker with --use_fast_math;
  "math": "ieee" turns it off, result "math" names it) or cubins (base64);
  func_names: the kernel each slot runs ('kernel': i in a plan step is
  func_names[i]). A template or a kernel in a namespace is named by its
  mangled symbol (_Z...); a refusal lists the build's entries.
- inputs: made on the GPU from {dtype, shape, distribution} (randn by
  default, seeded by seed), or exact bytes ("raw", or a staged "file").
  At most 2 GiB each: a larger buffer is an output with role "input" and a
  seed made on the worker (run_cubin.outputs).
- n: what the plan's n means (default 1: set it). plan: each step's
  kernel, grid, block and params (kbox_help('plan')).
- outputs: one per buffer, "<dtype>;n=<count>", passed as {"ptr":
  "output", "idx": j}. With no "return", one up to 64 KiB comes back
  inline (with "values", its numbers, up to 128 elements), a larger one as
  head + sha256 + nbytes. "expected" checks it within atol / rtol; "seed"
  fills it before the first launch. The worker checks every element even
  if you request no output bytes. It can check small buffers on the CPU
  while its GPU comparison kernels are cold. The result includes max_abs,
  max_rel and rms_err. Set "argmax_row" to the number of elements per row
  for argmax_match, which compares each row's argmax with the expected
  one. The element a storage type carries
  (bf16 as int16) is "compare_elem" in "expected" (whose "elem" is only
  its pattern's) and "elem" in "reference". A server with
  run_cubin_compare_summary in its capabilities takes these keys, and
  honours compare_elem only with run_cubin_compare_elem too.
- benchmark: time the plan; benchmark.headline says what median_ms is.

The result: ok; outputs[i] (nbytes, the whole buffer's sha256, data or
values); input_sha256 (the sha256 of each payload input's bytes as the
kernel got them; null = not hashed, so it proves nothing; a seeded output
is named by its seed); compare (with expected); benchmark (median_ms,
headline, and l2_note when the time is not a DRAM figure); gpu
(device_name is the board that ran, facts its catalog facts); warnings
when a run did not do what was asked.

Phased timing: benchmark.phased measures one item's time, power and
clocks over a sustained run, in phases. A server that offers it lists
run_cubin_phased_timing in server_status's capabilities, and that
value is the settings schema (kbox-phased@1) with the bounds and defaults
this server enforces: read them there. true takes the defaults, or give
any of its five keys, each in ms:
- pre_ms: no GPU work until the board settles (or this long);
- idle_ms: an idle kernel that holds the GPU busy before the first
  measured launch (0: none, the no-warm-up control);
- measure_ms: the measured phase, launches back to back;
- interval_ms: its intervals (0: one interval);
- post_ms: the cool-down after it.
The item refuses, with the reason, each benchmark key the schema's
"refuses" map names: benchtime, launches, launch_window_us, l2_mode,
l2_flush, l2_dirty, l2_read_only, wall_time, refresh_inputs,
poison_outputs, inputs_unchanged, samples and verify_sample, and any
l2_start but "warm". warmup, verify and power are honoured. The
result's benchmark.phased holds the settings, phases (power, energy,
clocks and temperature in each), intervals (one row each: launches, GPU
time, time per launch, resolution, sensors), measured (its totals and the
first-to-last change), starvation (gapped and possibly_gapped: whether
the GPU ran dry, and the start gap), alignment, conditions and data;
median_ms and cv describe the intervals' time per launch, and iters is 1.
benchmark.phased_dev is dev-only: its knobs and test hooks change what is
measured, so a server without phased_dev_caps refuses it. More:
kbox_help('run_cubin.benchmark').

Before a first run read kbox_help('traps') (the footguns) and
kbox_help('plan'). Two builds of a kernel checked against each other and
timed in one call: kbox_help('ab'). Determinism and tolerances:
kbox_help('repeat'). One die's SMs of a B200 or B300 (exec_side: 0, 1 or
"any", exec_sm_count): kbox_help('exec_side').
