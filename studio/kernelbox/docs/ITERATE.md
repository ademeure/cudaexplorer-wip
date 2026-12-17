# `kbox iterate`

`kbox iterate` is one CLI mode in this repo.

It loads a Python test file, keeps inputs on GPU when possible, hot-reloads code on save, and dispatches kernel launches through a private `kbox_worker_daemon` process.

## CLI

```bash
kbox iterate <test_file.py> [options]
kbox <test_file.py> [options]
```

Options:

```
--once                Run once and exit
--atol FLOAT          Absolute tolerance (default: 1e-5)
--rtol FLOAT          Relative tolerance (default: 1e-5)
--bench               Run benchmark after successful verification
--warmup INT          Benchmark warmup iterations (default: 10)
--iters INT           Benchmark iterations (default: 100)
--benchtime FLOAT     Benchmark for N seconds instead of fixed iterations
--timeout FLOAT       Worker dispatch timeout in seconds
--dump PATH           Write diff artifacts on failure
--dump_min            Dump only failed outputs
--dump_max            Dump all outputs + inputs + stats
--interval FLOAT      File poll interval when inotify is unavailable (default: 0.3s)
--l2-flush INT        L2 flush passes before benchmark
--l2-flush-per-iter INT  L2 flushes per benchmark iteration
--l2-dirty            Use dirty (read+write) L2 flush
--isolated-kernel-benchmark  Run kernel_mode() in isolated subprocess
```

Other modes: `kbox mcp` (start MCP server), `kbox version`, `kbox --help`.

Examples:

```bash
kbox iterate examples/dev/test_scale.py
kbox iterate examples/dev/test_scale.py --once --bench
kbox iterate examples/dev/test_mlp.py --dump debug.h5
kbox iterate examples/dev/test_mlp_suite.py --once
```

## Test File Contract

A test file must define one of:

```python
def init_once():
    ...
```

or

```python
def init():
    ...
```

and a `run()` function:

```python
def run(inputs):
    ...
```

If kernel-backed execution is used, `run()` may request extra injected arguments:

```python
def run(inputs, kernel):
    ...

def run(inputs, kernel, scratch_ptr):
    ...
```

## State Dictionary Keys

`init()` / `init_once()` return a dict. This is the canonical key reference —
QUICKSTART.md and GUIDE.md link here.

**Kernel source** (exactly one required):

| Key | Type | Description |
|-----|------|-------------|
| `kernel` | str | Path to `.cu`, `.cubin`, or `.ptx` file (`.ptx` is assembled host-side with the pinned `ptxas` when available, so it works even when the driver's JIT is older than the toolkit) |
| `kernel_source` | str/bytes/list | Inline CUDA source or raw cubin/PTX bytes; a list for multi-kernel `kernel_mode()` tests |
| `triton_kernel` | function | A `@triton.jit` decorated function |

**Data** (at least one required):

| Key | Type | Description |
|-----|------|-------------|
| `inputs` | list | Input tensors (or a `TensorDict`) |
| `expected` | list | Expected output tensors |
| `h5` | str | Path to a single `.h5` / `.pt` test case (auto-splits inputs/expected) |
| `h5_suite` | str | Path to a directory of `.h5` / `.pt` cases |
| `suite` | TestSuite | Preloaded `kbox.h5.TestSuite` |

**Launch configuration** (all optional):

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `grid` | int/tuple | auto | Grid dimensions |
| `block` | int/tuple | 256 | Block dimensions |
| `smem` | int | 0 | Shared memory bytes |
| `outputs` | int/str/list | 1 | Output count, one spec string (`"float32;n=16"`), or a list of per-output specs |
| `out_dtype` | dtype | same as input | Output dtype override |

**Parameters** (optional):

| Key | Type | Description |
|-----|------|-------------|
| `params` | list | Full custom kernel parameter list |
| `extra_params` | list | Extra scalars appended after the standard layout |
| `kernel_scratch_mib` | int | Scratch buffer allocation in MiB (for `scratch_ptr`) |

**Behavior** (optional):

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `atol` | float | 1e-5 | Absolute tolerance |
| `rtol` | float | 1e-5 | Relative tolerance |
| `benchmark` | bool | False | Auto-benchmark after pass (`warmup` / `iters` keys tune it) |
| `bench_replay` | bool | True | Benchmark by replaying the launches recorded during the verification run (see Benchmarking below); set `False` to force the GPU-wall fallback, e.g. when `run()` does data-dependent host work between launches that a replay would skip |
| `restore_inputs` | bool | True | Restore input snapshots after each run |
| `func_name` | str | auto-detected | Kernel entry point name |
| `triton_constexprs` | dict | {} | Triton constexpr overrides |

At least one of `inputs` + `expected`, `h5`, `h5_suite`, or `suite` must be supplied.

## Inline SASS (`__sass__` blocks)

A CUDA source can hold `__sass__(binders) { rows }` blocks. NVRTC cannot
compile that text. iterate builds such a source with the kernelscope CLI
`lineinfo-split inline-sass`, then loads the cubin the CLI produces. The
worker wire protocol does not change: the pre-step hands over the same
cubin bytes a compiler would have handed over.

**Auto-detect, with an opt-out.** iterate looks for a `__sass__(` token in
the kernel source. It calls the CLI only for a source that has one. Every
other source compiles through NVRTC, exactly as before.

Auto-detect is the deliberate choice. The marker is the request: a source
with a `__sass__` block has one correct build. An opt-in flag can be
forgotten, and a forgotten flag would build a different kernel that still
looks like it worked.

Turn the pre-step off in one of two ways:

- set `KBOX_INLINE_SASS=0` in the environment;
- pass `watch_file(..., inline_sass=False)` in Python.

With the pre-step off, the raw source goes to NVRTC and fails there.

**It fails closed.** Any refusal ends the build. iterate prints the CLI's
own words, the path of the JSON report, and the opt-out. It never quietly
compiles a source whose `__sass__` blocks were not processed.

iterate finds the CLI in this order:

1. `KSCOPE_INLINE_SASS_CLI` — an explicit command line.
2. `KSCOPE_SRC` — kernelscope's `src/` directory, run as
   `python -m lineinfo_split.cli`. A value that does not hold the CLI is
   refused.
3. `lineinfo-split` on `PATH`.
4. The kernelscope checkout beside this one, run as
   `python -m lineinfo_split.cli`.

Limits today:

- `defines` and `__sass__` cannot be combined. The CLI has no `--define`
  flag, so iterate refuses rather than build without the defines.
- A debug build is refused. `KBOX_DEBUG_COMPILE` adds `-G`, which reorders
  and duplicates the marker loops. The sanitizer and NCU diagnostics set
  that variable for their re-run, so an inline-SASS kernel refuses there
  instead of quietly running a different build.
- The target arch comes from `KBOX_NVRTC_TARGET_ARCH`, or from the live
  device.
- The CLI compiles with `nvcc`, not NVRTC. The NVRTC disk cache does not
  hold these cubins.
- The pre-step keeps the built source, the cubin and the JSON report in
  its work directory. Read the report after a refusal.

Env vars: `KBOX_INLINE_SASS`, `KBOX_INLINE_SASS_MODE` (the scheduling
preset, more specific than `KG_SCHED_DEFAULT`), `KBOX_INLINE_SASS_TIMEOUT_S`,
`KBOX_INLINE_SASS_WORKDIR` and `KSCOPE_INLINE_SASS_CLI`. See `ENV_VARS.md`.

The block syntax, the scheduling modes and the refusal codes belong to
kernelscope: see `studio/kernelscope/docs/INLINE_SASS_CONTRACT.md`.

## Benchmarking (`--bench` / `benchmark: True`)

Since 2026-07-12 the benchmark records the kernel launches `run()` performs
during the (already passing) verification run and replays exactly those
launch steps via `KernelSession.benchmark_steps` — worker-side CUDA events
around the launches only, with a per-iter clean L2 scrub by default. This
reports kernel GPU time, not host wall of the worker round-trip.

When replay is impossible (no launches recorded on the session, launches
with differing input tensor sets or `out_dtype`, `time_launch` use, or
`bench_replay: False`), it falls back to the old torch-event wall timing,
and the summary line is labeled `GPU-wall (fallback, includes IPC/staging):`
so the numbers are self-describing (they include IPC + per-launch input
staging and run with a warm L2 unless `--l2-flush*` is set). Both paths
print a `Benchmarking (...)` line naming the path used; the
`min=/max=/median=/mean= (N iters)` stat format is identical.

`kernel_mode()` tests already benchmark through `benchmark_steps` and are
unaffected. Suite benchmarks (`h5_suite`) currently always use the labeled
wall fallback.

## Auto-Watched Inputs

In watch mode, KernelBox reloads when any of these change:

- the test `.py` file
- imported helper Python files loaded by the test module, and the data files a helper lists in
  its `watch_files` (`kernelbox.ref_kernels` lists the `.cu` and plan `.json` assets it read, so
  editing a reference kernel's asset reloads a test that imports the registry)
- the kernel file referenced by `kernel`
- a single data file referenced by `h5`
- the suite directory referenced by `h5_suite`
- each current suite case file inside `h5_suite`

That means touching or replacing a `.pt` / `.h5` input file, or any file inside a suite directory, triggers a fresh runtime reload and rerun.

## Data Helpers

Single-case data:

```python
def init_once():
    return {"h5": "examples/data/mlp.pt"}
```

Suite data:

```python
def init_once():
    return {"h5_suite": "examples/data/mlp_cases/"}
```

Low-level loading:

```python
import kernelbox as kbox

case = kbox.h5.load("examples/data/mlp.pt")
inputs, expected = kbox.h5.load_test("examples/data/mlp.h5")
suite = kbox.h5.load_tests("examples/data/mlp_cases/")
```

## Examples

All examples use iterate mode (`test_*.py` files):

- `examples/dev/test_hello.py`
- `examples/dev/test_fused_add_mul.py`
- `examples/dev/test_weighted_blend.py`
- `examples/dev/test_softmax.py`
- `examples/dev/test_scale.py`
- `examples/dev/test_scale_inline.py`
- `examples/dev/test_mlp.py`
- `examples/dev/test_mlp_pt.py`
- `examples/dev/test_mlp_suite.py`
- `examples/dev/test_attention.py`
- `examples/dev/test_attention_dict.py`
- `examples/dev/test_blend.py`
- `examples/dev/test_conv1d.py`
- `examples/dev/test_layernorm.py`
- `examples/dev/test_custom_params.py`
- `examples/dev/test_custom_params_mixed.py`
- `examples/dev/test_extra_params.py`
- `examples/dev/test_scratch.py`
- `examples/dev/test_scratch_custom.py`
- `examples/dev/test_async_timing.py`
- `examples/dev/test_bench.py`
- `examples/dev/test_load_cubin.py`
- `examples/dev/test_load_ptx.py`
- `examples/dev/test_tma_copy.py`
- `examples/dev/test_triton_add.py`
- `examples/dev/test_triton_bare_scalars.py`
- `examples/dev/test_triton_coerce.py`
- `examples/dev/test_triton_softmax.py`

Debug/failure example:

- `examples/dev/test_mlp_debug.py` intentionally fails and is meant for `--dump*` debugging flows

## Multiple local GPUs

Set `gpu_count=2` on `KernelSession`, or return `"gpu_count": 2` from the
iterate test's initialization. All selected devices must be visible in the same
process and support CUDA VMM and peer access in both directions. The default is
one device. Devices are selected in CUDA ordinal order, starting at zero.

Every input, output and scratch buffer has a separate allocation on each GPU.
The copies start with identical bytes and their virtual addresses differ by
exactly `1 << 40` bytes per device. A kernel on GPU `i` receives that GPU's
pointer. Adding `(j - i) * (1ULL << 40)` reaches the corresponding buffer on GPU
`j`. All selected GPUs can read and write every copy.

Use `session.gpu_id()` in `params` to pass the device index as a `uint32` scalar.
Use `session.num_gpu()` for the actual number of participating devices.
It also accepts `"int32"`, `"int64"` and `"uint64"`. The declarative plan uses
`"gpu_count": 2` beside `"steps"` and `{"gpu_id": "uint32"}` or
`{"num_gpu": "uint32"}` as a parameter. On a fixed server, omitting the count
while binding either constant selects every available GPU, up to 8. An explicit
count must be available. `"multi_gpu": false` selects device 0 and refuses an
explicit count greater than one. A direct `KernelSession` can use
`gpu_count="auto"` to select all visible devices.

Modal uses one GPU unless the plan explicitly sets `"multi_gpu": true`.
With that toggle enabled, an omitted count or `"gpu_count": "auto"` requests
2 GPUs; an integer requests exactly that many, up to 8.
Use `session.in_ptr()`, `session.out_ptr()` and `session.scratch_ptr` for pointers
that the worker must rebase. An opaque raw pointer cannot be rebased.

Every launch queues the helpers and then GPU zero before waiting. Outputs,
correctness checks and CUDA event timings come from GPU zero. A synchronization
also waits for the helpers. This mode is intended for cooperative kernels under
the caller's control; it does not isolate a benchmark from helpers that change
its outputs. Per-buffer DRAM-side placement (`place`) and `exec_side` refuse this
mode by name, because both run on one GPU's locality domains.
NCU profiling currently refuses this mode because its kernel replay does not
relaunch the helpers. Timing, ktime and SASS trace still observe GPU zero.
Multi-GPU plans prepare all steps together so helper state survives between
steps. An explicit `per_step_dispatch=true` is refused.
