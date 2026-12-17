# SPEC_KERNELBOX: the kernelbox subsystem

The reference for `studio/kernelbox/`: its two surfaces, the local public
API, the two-process model and wire protocol, the Modal app and the caches.
Paths written `kernelbox/...` mean `studio/kernelbox/...`. Narrower docs own
their own contracts:

- [`AGENTS.md`](../AGENTS.md): the agent guide (commands and rules), and
  [`docs/AGENT_REFERENCE.md`](AGENT_REFERENCE.md) its reference (entry points, invariants).
- [`MCP_ARCHITECTURE.md`](../MCP_ARCHITECTURE.md): the MCP server, its
  deployments and trust model; [`MCP_TOOLS.md`](../MCP_TOOLS.md) lists every
  tool.
- [`MCP_AUTH.md`](../MCP_AUTH.md): tokens and tiers.
- [`ENV_VARS.md`](../ENV_VARS.md): every variable.
- [`INTERNALS.md`](INTERNALS.md): caches, error recovery, SASS-workflow
  mechanics.

When this spec and the code disagree, the code is right and this file is
the one to fix.

---

## 1. Purpose and the two surfaces

`kernelbox/` is the CUDA kernel-development component of the repo. It has
**two first-class surfaces** that share most of their implementation:

| Surface | Entry point | Audience | Key code |
|---|---|---|---|
| **KernelBox Local** | `kbox iterate <test.py>` | a human or agent editing one CUDA / Triton / PTX / cubin file in a hot-reload loop, with verify and benchmark on every save | `python/kernelbox/iterate.py` |
| **KernelBox Server / MCP** | `kbox mcp` (or the Modal ASGI app `kernelbox.mcp.modal.mcp_server`) | KernelScope, agents and scripts that need a stable execution boundary: raw-cubin and harness runs, NCU profiling, SASS tools, artifacts, staged blobs | `python/kernelbox/mcp/` |

The two share the C worker daemon (`tools/kbox_worker_daemon.c`, `src/worker/`), the NVRTC
and cubin pipeline (`python/kernelbox/nvrtc.py`, `_compile_helpers.py`),
the `KernelSession` orchestrator (`python/kernelbox/dev.py`) and the VMM
zero-copy plumbing (`python/kernelbox/vmm.py`).

---

## 2. Public surface — Local

### 2.1 `kbox` C dispatcher

`kernelbox/tools/kbox.c` is a small launcher. It finds a Python interpreter and runs each verb
as `python -m <module>`, with the source tree's `core`, `kerneltools` and `kernelbox` packages
put first on `PYTHONPATH` when it runs from a checkout. Its verbs:

| `argv[1]` | Module |
|---|---|
| `iterate` | `kernelbox.iterate_cli` |
| `batch` | `kernelbox.batch_cli` (the registry gates) |
| `run` | `kernelbox.remote_run` |
| `profile` | `kernelbox.profile_cli` |
| `sass` | `kernelbox.sassedit` |
| `mcp` | `kernelbox.mcp` |
| `compileiq` | `kernelbox.compileiq_cli` |
| `doctor` | `kernelbox.doctor` |
| `quickrun` | `kernelbox.quickrun_compat` (QuickRunCUDA-compatible runs) |
| `climb` | `kernelbox.climb` |
| `stress` | `kernelbox.stress` |
| `<file.py>` | shorthand for `iterate` |

Where `kbox` is not built (macOS, Mode C), the Python console scripts
`kbox-mcp` (`kernelbox.mcp.cli:main`) and `kbox-compileiq` reach the
same code.

The interpreter is resolved by `setup_python_cmd`:

1. The `KBOX_PYTHON` environment variable, if set.
2. Otherwise it walks up from the dispatcher's directory and picks the first
   `.venv/bin/python3` it finds, prepending that `bin/` to `PATH` so later
   helper calls (`pip` and others) hit the venv.
3. Otherwise a fixed list: `/usr/local/bin/python3`,
   `/opt/homebrew/bin/python3`, `/usr/bin/python3` and so on.

### 2.2 `kbox iterate` CLI

`kernelbox.iterate_cli` parses the arguments and hands off to
`kernelbox.iterate.watch_file()`. Argument shape:

- Positional: `test_file` (path to a `.py` test file).
- Tolerances: `--atol` (default 1e-5), `--rtol` (default 1e-5).
- Watch loop: `--interval` (poll, default 0.3 s), `--once` (run once,
  no watch).
- Diff dumping: `--dump PATH` / `--dump_min PATH` / `--dump_max PATH`
  (mutually exclusive HDF5/PT writers).
- Benchmark: `--bench`, `--warmup` (default 10), `--iters` (default
  100, or unbounded if `--benchtime` set), `--benchtime` (max wall
  seconds), `--timeout` (worker dispatch timeout, default
  `KBOX_KERNEL_TIMEOUT_S`, else 0.75 s).
- L2 flush: `--l2-flush N`, `--l2-flush-per-iter N`, `--l2-dirty`.
- Isolation: `--isolated-kernel-benchmark` (run kernel_mode in
  one-shot subprocess).
- Robustness: `--fuzz N` (N seeds with seed=0 = special values),
  `--probe` (adversarial sentinel injection: nan/inf/-inf/0/1),
  `--verify-precision` (RMS / max_rel after each pass).
- Math: CUDA sources compile with `--use_fast_math`; `--no-fast-math`
  compiles them IEEE (`KernelSession(math="ieee")`).

Count arguments go through a non-negative-int validator (`_nonneg_int`),
so `--warmup=-3` is refused at parse time.

### 2.3 The iterate test-file contract

The contract is documented in [`ITERATE.md`](ITERATE.md) and codified
in `kernelbox/python/kernelbox/iterate.py`. A test file must define
either `init()` or `init_once()` (mutually exclusive across reloads,
swap freely), plus `run(inputs)`. The state dict that `init*` returns
may carry these recognised keys:

| Key | Meaning |
|---|---|
| `kernel` | path to a CUDA/PTX/cubin file |
| `kernel_source` | inline CUDA/PTX source string |
| `triton_kernel` | Triton `@triton.jit` callable |
| `inputs` | iterable of input tensors |
| `expected` | iterable of reference tensors **or** a callable `expected(inputs)` |
| `grid` | launch grid (3-tuple or callable) |
| `block` | launch block (3-tuple or callable) |
| `smem` | shared memory bytes |
| `params` | extra kernel params (override auto-packing) |
| `scratch_ptr` | request scratch buffer |
| `benchmark` | bench config dict (warmup/iters/benchtime) |
| `atol`, `rtol` | per-test tolerances (override CLI) |

Optional hooks: `run(inputs, kernel)` receives the live
`KernelSession`; `post(outputs, state)` runs after run + verify;
`reference(inputs)` is consumed by `--fuzz` / `--probe` /
`--verify-precision`.

### 2.4 `KernelSession` public API

Source: the `KernelSession` class in `kernelbox/python/kernelbox/dev.py`.
The `KernelSession` class is the in-process façade for one compiled kernel
(or set of kernels) plus its worker daemon. Public methods:

| Method | Role |
|---|---|
| `__init__(kernel_path=, func_name=, outputs=1, defines=, …)` | Build a session. CUDA sources compile in `__init__`; the worker starts on first use. |
| `kernel_count` / `kernels` / `kernel_paths` / `func_name` / `num_outputs` | Read-only metadata properties. |
| `update_source(source)` / `update_sources(sources)` | Hot-replace the cubin (used by hot-reload). |
| `update_triton_fn(fn, constexprs=)` / `update_triton_fns(...)` | Triton equivalent. |
| `update_defaults(grid=, block=, smem=, out_dtype=)` | Default launch config. |
| `reconfigure(kernel_source, outputs=1, grid=, block=, smem=)` | Bigger atomic update used when test-file `init()` returns a fresh state. |
| `run(*inputs, n=, ref=, atol=, rtol=, …)` | One launch + verify. |
| `run_steps(steps, *inputs, n=, out_dtype=, sync=True, …)` | Multi-step plan launch. |
| `benchmark(*inputs, warmup=10, iters=100, …)` | One-kernel benchmark. `l2_start=` sets the L2 state each timed launch starts from: `full-clean` (default), `full-dirty`, `warm` (one untimed launch right before each timed one) or `none`; the result reports `l2_start` and `l2_mode` (`kbox_help('l2_start')`). |
| `benchmark_steps(steps, *inputs, …)` | Multi-step plan benchmark; takes `l2_start=` the same way (warm launches the whole plan). |
| `tma_desc(index, shape, box_shape, …, offset=0)` | Build a 128-byte CUtensorMap descriptor for the param buffer, encoded at the chunk's base + `offset` bytes (a multiple of 16). A launch plan's `tma_desc` param takes the same `offset` (capability `run_cubin_tma_offset`). |
| `close()` | Tear down worker + free VMM. |

`KernelSession` can take a `KernelWorkerPool` (the `KernelWorkerPool`
class in `dev.py`; optional, supplied by the caller, e.g.
`_worker_pool.default_worker_pool`) which
keeps a small number of pre-spawned worker daemons "ready" so that
reload-after-CUDA-crash pays only its NVRTC cost, not the worker
bring-up cost.

### 2.5 VMM helpers

`kernelbox/python/kernelbox/vmm.py` holds the parent-side CUDA VMM
helpers used for zero-copy buffer sharing with the worker. The C worker
(`src/vmm.c`) owns import, map and unmap on its side, and `_worker_spawn.py`
allocates the arenas through `_allocate_parent_arena_pair`. The parent side
has:

| Symbol | Purpose |
|---|---|
| `_check(err, msg)` | Raise `RuntimeError` on a non-zero CUDA return. |
| `_alloc_prop(device)` | The pinned, POSIX-fd `CUmemAllocationProp` for arena allocations. |
| `get_granularity(device)` | The VMM allocation granularity probe. |
| `round_up(size, gran)` | Granularity-aware rounding. |
| `_map_handle(device, handle, size, granularity, va_hint=, read_only=)` | Reserve VA, map and set access, rolling back on a partial failure. |
| `memcpy_dtod(dst, src, nbytes)` | A thin `cuMemcpyDtoD` wrapper (the input re-copy and output readback paths). |
| `wait_null_stream()` | Waits for the parent's copies before the next worker request ([INTERNALS.md](INTERNALS.md#two-processes) says why). |

### 2.6 Cubin / NVRTC compilation entry points

`kernelbox/python/kernelbox/nvrtc.py`:

| Symbol | Purpose |
|---|---|
| `_get_sm_arch()` | Resolve the current GPU's compute capability from torch or the driver. |
| `normalize_sm_arch(s)` | Canonicalise `"sm_90a"` and similar spellings. |
| `nvrtc_compile(source, func_name, defines, source_path=, target_arch=, math_flags=)` | The bare NVRTC call. `math_flags` are the effective math switches, None meaning `--use_fast_math` (the default). Returns `(bytes, is_cubin_bool)`, or `(bytes, is_cubin_bool, ptx_text)` with `_want_ptx=True`. |
| `_compile_to_cubin(source, func_name, defines=, source_path=, target_arch=, math_flags=)` | The memoized wrapper, keyed on `nvrtc._request_key` and served while the compile's read set holds (§5). |

The in-process cache lives in `_compile_helpers.py`: `_compile_cache`, an
OrderedDict capped at `_COMPILE_CACHE_MAX = 128` and LRU-evicted. The sibling
`_cubin_cache.py` owns the distributed Modal Dict cubin cache, whose versioned
key is `"{version}:{sm_arch}:{debug_tag}:{defines_hash}:{sha256(source)}"`, and
which is strictly server-side (§5).

---

## 3. Public surface — Server / MCP

The server's parts, request path, deployments and trust model are in
[`MCP_ARCHITECTURE.md`](../MCP_ARCHITECTURE.md). Its tools, in advertised
order with their descriptions, are listed in [`MCP_TOOLS.md`](../MCP_TOOLS.md),
and the registry they come from is `mcp/tools/registry.py`. The per-tool long form is `kbox_help(<tool>)` on the
server. The wire contracts the tools carry are `run_cubin@1`
(`kernelbox.one_off_run`, whose module docstring is the item schema),
`run_harness@1` (`kernelbox.harness_eval`) and `ncu_profile@1`
(`kernelbox.ncu_run`).

- **Byte-image parameters.** A kernel whose parameter buffer was captured
  whole (a KernelScope binary import) replays with no new param kind: `run_cubin@1` plan steps take
  `{"bytes": b64}` gap rows plus `{"ptr", "idx", "offset"}` address rows,
  and `ncu_profile@1` args take `{"bytes": b64}` plus `{"ptr": buffer name,
  "offset": n}` (capability `profile_cubin_param_bytes`). The packer copies
  `bytes` verbatim and puts a pointer at 8-byte alignment, so rows whose
  gaps end on those boundaries pack to the blob byte for byte;
  `ncu_run.check_param_rows` refuses a list that would need padding. A
  CUtensorMap parameter is a ptr row at the map's first byte: the map's
  global address is bytes 0..7, and the param-buffer ABI carries maps (85
  parameters with 40 maps were proven on sm_120), so no `tma_desc` row and
  no 64-parameter kernelParams cap apply.

- **Tensor-map parameters.** A compiled kernel's `CUtensorMap` parameter
  rides both wires as the same launch-plan row, `{"tma_desc": {"kind",
  "index", "dtype", "shape", "box_shape", ...}}`, and the worker encodes it
  with `_TMADescBuilder` at launch against that buffer's address (plus
  `offset`, capability `run_cubin_tma_offset`). In `ncu_profile@1` args
  (capability `profile_cubin_tma_desc`) `kind` is `"output"` and `index`
  the buffer's position in `buffers`; `ncu_run.check_tma_rows` checks the
  row on the server and the worker, a row never shares a list with a
  `{"bytes"}` image, and `report.tma_desc_maps` echoes each map's `{step,
  kind, index, offset}` off the plan the profiler gets (a success whose echo
  differs from the rows sent is `TmaDescNotConfirmed`). KernelScope binds the rows from its
  launch plans (`studio/kernelscope/docs/LAUNCH_PLAN.md`). `kbox run`,
  `kbox sass ab --remote` and `kbox climb` with `--plan-file` send the same
  rows: `lineinfo-split plan-args` gives them the bound maps, and
  `rsi_core.tensormap.wire` makes each row. `kbox profile` refuses a map by
  name; KernelScope's profile sends it.

- **Tiers.** `standard` and `admin`, from the request's token
  ([`MCP_AUTH.md`](../MCP_AUTH.md)). `_require_admin()` gates the admin-only
  tools; `_agent_tier_var` / `agent_id_var` are `ContextVar`s set per
  request by the auth middleware; `server_status` echoes `your_tier`.
- **Limits.** Two per-agent token buckets (GPU and storage), a global GPU
  concurrency, a queue depth and a per-agent in-flight cap, all rows of
  `mcp/settings.py`; their defaults are the generated table in
  [`ENV_VARS.md`](../ENV_VARS.md). Rate-limiter and tracker state persists
  through `mcp/persist.py` (SQLite locally, Modal Dicts on Modal).
- **Capabilities.** `server_status().capabilities` and `kbox_orient` say
  which tools and features a given deployment serves; clients branch on them.

---

## 4. Internal architecture

### 4.1 Two-process model

From [`INTERNALS.md`](INTERNALS.md#two-processes):

> 1. **Python side** (`python/kernelbox/`) — compiles kernels, manages
>    GPU memory via VMM, orchestrates test execution and hot-reload
> 2. **C worker daemon** (`tools/kbox_worker_daemon.c`, `src/worker/`) — private
>    per-session process that receives compiled cubins and launches
>    kernels on GPU
>
> They communicate over a Unix domain socket using a binary protocol
> defined in `tools/kbox_protocol.h`.

Flow for one launch:

```
            ┌── Python (KernelSession) ───────────────────┐
 user code  │  source string ─► NVRTC ─► cubin (LRU 128)  │
            │                                             │
            │  _allocate_parent_arena_pair ─► arena FDs    │
            │                                             │
            │  pack worker_config_t (104B, "<24IQ")        │
            │   + worker_setup_layout_t (560B) on first    │
            │     launch                                   │
            └──────────────────┬──────────────────────────┘
                               │ Unix domain socket
                               │  (SCM_RIGHTS for arena FDs)
            ┌──────────────────▼──────────────────────────┐
            │ kbox_worker_daemon (C, per session)         │
            │  - imports VMM handle from FD               │
            │  - cuModuleLoadData(cubin)                  │
            │  - FNV-1a cache (64 entries, LRU)           │
            │  - cuLaunchKernel + (optional) cuEventRecord│
            │  - sync stream OR pool events for DRAIN     │
            └─────────────────────────────────────────────┘
```

Key invariant: GPU buffers are shared **zero-copy** because the worker
imports the VMM handle from the FD passed via `SCM_RIGHTS`; both
Python and C see the same physical pages, mapped at potentially
different VAs.

### 4.2 Wire protocol

`tools/kbox_protocol.h` holds the structs, and `tools/kbox_protocol_gen.h`, generated from
`tools/kbox_protocol_spec.json` by `tools/gen_protocol.py`, holds the constants:
`WORKER_PROTOCOL_VERSION`, the request types, the flags and the capabilities. The request
struct is:

```c
typedef struct {
    uint32_t dtype;
    uint32_t n;
    uint32_t is_cubin;
    uint32_t func_name_len;
    uint32_t kernel_data_len;
    uint32_t num_inputs;
    uint32_t num_outputs;
    uint32_t timeout_ms;
    uint32_t grid[3];
    uint32_t block[3];
    uint32_t smem_bytes;
    uint32_t _reserved[3];
    uint32_t request_type;
    uint32_t flags;
    uint32_t param_buffer_len;
    uint32_t scratch_mib;
    uint32_t scratch_zero_offset;
    uint32_t scratch_zero_bytes;
    size_t   chunk_size;
} worker_config_t;
_Static_assert(sizeof(worker_config_t) == 104, ...);
```

Python packs the same struct with format string `"<24IQ"` —
`_WORKER_CONFIG_FMT` in `_worker_proto.py`. The version is sent on the wire
by a per-connection handshake, so mismatched peers fail at connect; the
static_assert and the
Python `assert struct.calcsize == 104` are layout-drift detectors that
**complement** (not replace) the version handshake — the handshake
catches build skew, the size checks catch field-layout drift within a
single version.

Request types:

```
WORKER_REQ_ARENA_SETUP   1   imports two VMM arena FDs + layout
WORKER_REQ_RUN           2   cuLaunchKernel
WORKER_REQ_RELEASE       3   release VMM mappings
WORKER_REQ_SYNC          4   cuStreamSynchronize
WORKER_REQ_START_TIMING  5   begin scoped timing region
WORKER_REQ_END_TIMING    6
WORKER_REQ_L2_FLUSH      7   L2 prep: the evicting read sweep and/or the scratch memsets
WORKER_REQ_NOOP          8   round-trip check
WORKER_REQ_DRAIN_EVENTS  9   bulk event-pool drain (TIME_LAUNCH)
WORKER_REQ_PROFILE_START 10  cuProfilerStart (NCU)
WORKER_REQ_PROFILE_STOP  11  cuProfilerStop
WORKER_REQ_BIND_LAYOUT   12  re-bind logical g_ptrs[] from offsets
(13 is reserved)
WORKER_REQ_LOAD          14  load a cubin into the module cache, force its functions' code to load
WORKER_REQ_PHASED        15  run a whole phased measurement in the worker; framed records reply
WORKER_REQ_STOP_BACKGROUND 16
WORKER_REQ_READ_REPLICA  17
WORKER_REQ_LAUNCH_ATTRS  18
```

`WORKER_REQ_LOAD` and `WORKER_REQ_PHASED` serve phased timing.
LOAD puts a cubin in the cache RUN uses and calls `cuFuncLoad` on each named
function, answering with each one's `cuFuncIsLoaded` state. PHASED carries the
plan's steps once, as a RUN carries one step, with N, M, the trailing-event
spacing K, the marker count R and the idle kernel. The worker runs the opening
markers, the idle kernel and M intervals of N launches with an event at each
boundary, checks for starvation as it goes, drains, runs the closing markers,
and answers with a stream of `{type, length}` records: PROGRESS records while
it runs, then one FINAL or ERROR. `kbox_protocol.h` lays out every struct, and
`kernelbox/_session_phased.py` reads the stream with a deadline that renews per
record.

The starvation check queries the stream before every launch, the first one
included. Before the first launch it counts only once the start event has
completed. With an idle kernel that event is still pending then, because it
waits behind the idle kernel, so nothing counts. With `idle_ms` 0 nothing is
queued between the start event and the first launch, so the GPU really is idle
inside the first interval, and such a run is marked gapped.

`WORKER_REQ_L2_FLUSH` reads its own flags: `L2_FLUSH_CLEAN` (bit 8,
memset then sweep: full-clean), `L2_FLUSH_CLEAN_ONLY` (bit 9, the sweep
alone), `L2_FLUSH_CLEAR_OUTPUTS` / `L2_FLUSH_POISON_OUTPUTS` (bits 14-15:
clear the bound outputs first) and `L2_FLUSH_EVICT` (bit 16:
full-dirty sweeps before its memsets). The sweep's loads are
evict_last and a second pass demotes their lines, and a benchmark
echoes that prep's version as `l2_prep` (`rsi_core.l2_policy.L2_PREP`).
A sweep that cannot run answers status 1, and the client raises: a prep
is never skipped silently.

The setup layout (`worker_setup_layout_t`, 560 bytes) carries the six arena
sizes (unplaced input and output, plus four optional side0/side1 input and
output sizes) and per-buffer (offset, size) pairs for up to `MAX_BUFS = 16`
inputs and outputs, all `uint64_t`. On `WORKER_REQ_ARENA_SETUP`, the worker
`recvmsg(SCM_RIGHTS)` receives one arena FD per non-zero arena size, then
calls `vmm_import_from_fd` and `vmm_map_aligned`; setting
`WORKER_FLAG_ARENA_APPEND` attaches missing side slots and
`WORKER_FLAG_ARENA_REPLACE` replaces outgrown side slots without unmapping
existing primary arenas or fitting side slots. Buffers placed on
`side0`, `side1`, or `any` pack into the side slab arenas via upper-bit
side tags in `offset`, whereas `stripe` buffers reach the worker as chunk
fds in `BIND_LAYOUT`'s fd table. Every placed name in the name table must
have an fd-table entry or the bind fails.

### 4.3 Modal app topology

The deployed Modal app is **`kernelbox`** (`APP_NAME` in `modal_shared.py`),
deployed only with `python -m kernelbox.deploy`. `deploy.py`
`_EXPECTED_FUNCTIONS` is the registry the preflight asserts before deploying,
so a worker module that is not imported cannot silently drop functions:

| Entry | Module | Posture | Caller |
|---|---|---|---|
| `OneOffGpuEvaluator.run_batch` / `.profile_batch` | `modal_sandbox.py` | GPU; single-use, `block_network`, `restrict_modal_access`, `retries=0`, the `kbox-task-store` volume | `run_cubin@1` and `ncu_profile@1` for untrusted posture |
| `TrustedGpu.run_batch` / `.profile_batch` | `modal_sandbox.py` | GPU; warm (`KBOX_TRUSTED_GPU_IDLE_S`), `block_network` (a reply past its call's inline budget spills to the volume), clean-worker reserve, the volume | the same payloads for agents in `KBOX_TRUSTED_POSTURE_AGENTS` and the page link's own agent (`mcp/tools/run.py` `trusted_posture_granted`) |
| `HarnessGpuEvaluator.run_batch` | `modal_sandbox.py` | GPU; single-use, `block_network`, `restrict_modal_access`; mounts only a per-call ephemeral spill volume, never the task store | `run_harness@1` (the one class that runs posted Python) |
| `CpuNvrtcCompiler` / `CpuNvrtcBatchCompiler` | `modal_sandbox.py` | CPU NVRTC | `precompile_kernels`, `disassemble_kernel` |
| `cubin_cache_sweep` | `modal_sandbox.py` | CPU cron (daily) | ages out `kbox-cubin-cache` (`KBOX_CUBIN_TTL_DAYS`) |
| `mcp_server` | `mcp/modal.py` | CPU ASGI, `max_containers=1`, the `kbox-mcp-tokens` Secret | agents over HTTPS |

The GPU classes take `DEFAULT_GPU`, `GPU_REGION` and `GPU_MAX_CONTAINERS`
from `modal_shared.py` (env: `KBOX_MODAL_GPU`, `KBOX_MODAL_GPU_REGION`,
`KBOX_MODAL_GPU_MAX_CONTAINERS`); the client side of every call is
`_gpu_client.py`.

### 4.4 Mode C (macOS, no local CUDA)

`make setup` on Darwin runs `make setup-mcp`, which installs the Python
and MCP side only (no torch CUDA wheel, no C build). `kbox-mcp --mode-c`
then runs the coordinator locally and sends GPU work to the Modal classes
above. Its defaults are in
[`MCP_OPERATOR_REFERENCE.md`](MCP_OPERATOR_REFERENCE.md).

### 4.5 Security model

- **Tokens** (`mcp/auth.py` `_load_tokens`), first source wins: `--tokens-file`
  (a private 0600 file), the admin token `--mode-c` mints when nothing else is set
  (the command line takes no token: `--token` is refused by name),
  `KBOX_MCP_TOKENS_JSON` (mixed tiers; what Modal uses),
  `KBOX_MCP_TOKENS` (all standard), `KBOX_MCP_TOKEN` (admin);
  `KBOX_MCP_EXTRA_TOKENS_JSON` is merged into env-loaded tokens. A source that
  is set but yields no valid token stops the server (fail closed).
- **Sandboxes.** The server never runs user code. Posted Python runs only in
  `HarnessGpuEvaluator` (single-use, no network, no Modal access); every
  other GPU class receives JSON and cubins only. Launch-plan expressions go
  through `safe_eval.py` (arithmetic, ternaries, `min`/`max`), never `eval`.
  Arithmetic takes numbers only, no tuple, and no int wider than 4096 bits,
  the width a power is capped at, so no expression or chain of plan variables
  builds a huge value.
- **Harness result spills.** A `run_harness` result past its call's inline
  budget (about 1.9 MiB for a SYNC call, 7,600 bytes for a spawned one) goes to a
  `modal.Volume.ephemeral()` the server creates for that one dispatch and
  mounts only on its container (`Cls.with_options(volumes=...)`); the
  container commits it, the server reads it through the volume API, and the
  volume is deleted when the dispatch ends. No harness state is shared
  between calls. Posted code can forge the references it returns, so the
  server accepts only `returns/<writer name>` in that volume, refuses an
  over-cap declared size before reading, requires the volume's metadata
  size to equal the declared size before downloading, stops a read that
  grows past it, and checks size and SHA-256. Harness results have their
  own small caps: 16 MiB per result, 32 MiB per dispatch
  (`KBOX_HARNESS_RESULT_MAX_BYTES`, `KBOX_HARNESS_RESULTS_MAX_BYTES`; a
  want_plan bundle is capped at 12 MiB to fit), ASCII only, and at most
  500,000 JSON values per dispatch, so parsing stays near the byte size.
  One reader per dispatch reads the files one after another, at most
  `KBOX_HARNESS_SPILL_READERS` (4) readers per router; when all are busy
  the call fails at once ("router busy, retry"). One deadline
  (`KBOX_RESULT_SPILL_WAIT_S`, 1 to 3600 s) bounds the whole read and a
  cancelled request stops it (a result that came back inline reads
  nothing and is never held to it); an abandoned reader starts no further reads and holds
  only its own read. **Residual:** the size check and the download are two
  calls, and Modal's `read_file` prefetches a window of 8 MiB blocks (one
  per CPU, ~64 MiB) before the size check can stop it. A container that
  commits a bigger file after it returned can make one read pull up to
  that window, so the router's worst case is about
  `KBOX_HARNESS_SPILL_READERS` × the prefetch window. Posted code can also
  write as much as it likes to its own per-call volume while it runs; the
  execution cap bounds that and the volume is freed when the dispatch ends,
  so it is a storage cost only.
- **GPU result parsing.** Every class's results are checked before the
  router parses them: 64 MiB per result and 128 MiB per dispatch, ASCII
  only (a spilled body is checked before it is decoded), and per dispatch
  at most 8,388,608 JSON values and 500,000 containers and dict keys,
  counted outside strings (run_harness: 500,000 values, and its byte caps
  above). Measured, a value costs at most ~54 B once parsed and a container
  or key ~139 B, so a dispatch parses into at most ~520 MB, not gigabytes,
  and a real 128 MiB batch of repeat digests takes ~430 MB. The
  widest real shapes and their counts are in `_gpu_client.py`. The router's result
  knobs (`KBOX_HARNESS_*`, `KBOX_RESULT_SPILL_WAIT_S`) are rows of
  `mcp/settings.py`, baked into the Modal MCP image; a bad value warns and
  keeps the default.
- **Posture** is decided by the server (`KBOX_TRUSTED_POSTURE_AGENTS`, and the
  page link's own agent, `mcp/tools/run.py` `trusted_posture_granted`), never
  by the request; a trusted agent's omitted posture means `trusted`. The trust diagram and the payload `env` allowlist are in
  [`MCP_ARCHITECTURE.md`](../MCP_ARCHITECTURE.md) §4.

---

## 5. Caching layers

| Cache | Where | Key | Capacity | Eviction |
|---|---|---|---|---|
| Python NVRTC LRU | `_compile_helpers.py` (`_compile_cache`) | `nvrtc._request_key` (NVRTC by content, options, place, jail, text), served while the compile's read set holds | `_COMPILE_CACHE_MAX = 128` | OrderedDict LRU |
| NVRTC disk cache | `nvrtc.py`, `~/.cache/kernelbox/nvrtc/store` (`rsi_core.identity.Store`) | the same key and read set | a few entries per key | none; `KBOX_NVRTC_DISK_CACHE=0` disables |
| Worker daemon cubin LRU | `src/worker/worker_cache.c` | `fnv1a(kernel_data, kernel_data_len)` | `CACHE_SIZE = 64` | per-entry `lru_tick`, evict min |
| Distributed cubin cache | `_cubin_cache.py` + Modal Dict `kbox-cubin-cache` | `"{version}:{sm_arch}:{debug_tag}:{defines_hash}:{sha256(source)}"` | unbounded, swept daily | `cubin_cache_sweep`, TTL `KBOX_CUBIN_TTL_DAYS=7` |
| SASS workflow provenance | `sassedit/provenance.py`, `~/.cache/kernelbox/provenance-v1.json` | tool, schema and repository state | one report per key | `KBOX_DEPCAPS_TTL` (600 s) |

The same cubin can live in three caches at once: the worker's FNV-1a entry
(fastest), the Python md5 LRU (per process) and the Modal Dict (across
containers); a fresh Modal container consults the Dict
(`_resolve_cubins_via_cache`) before falling through to NVRTC. The key
details and their history are in [`INTERNALS.md`](INTERNALS.md#caches) and
[`ENV_VARS.md`](../ENV_VARS.md). Add a row here whenever a cache is added:
several caches on one path are a frequent source of "why didn't this
invalidate".

---

## 6. Keeping this spec true

- The wire-protocol byte counts (`104`, `560`) are statically asserted in C
  and Python; if either assertion fails, treat it as an emergency.
- The tool list lives in the registry and `MCP_TOOLS.md`; do not restate it here.
- The Modal entries are `deploy.py` `_EXPECTED_FUNCTIONS`; re-check §4.3
  after any change there.
