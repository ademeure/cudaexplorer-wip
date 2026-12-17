# KernelBox agent reference

This page is the reference for agents and developers who change KernelBox, the code under
`studio/kernelbox/`. Read the section a task needs. The numbered invariants are cited by number in
code and docs, so they keep their numbers.

## What it is

- **Local loop**, on a box with a GPU: `kbox iterate` edits, compiles, verifies, benchmarks and
  hot-reloads `.cu`, inline, `.cubin`, `.ptx`, Triton and PyTorch tests (`KernelSession`).
  [ITERATE.md](ITERATE.md) has the test-file contract.
- **MCP server**, `kbox mcp`: the execution boundary. It takes a cubin or CUDA source plus a
  declarative launch plan (versioned JSON: `run_cubin@1`, `run_harness@1`, `ncu_profile@1`),
  queues it by priority, runs it on a local GPU or on Modal, and returns bytes.
- **SASS editing** (`kerneltools.sassedit`, with
  [its own guide](../../kerneltools/python/kerneltools/sassedit/AGENTS.md)): disassemble, edit by
  text or control field, reschedule and A/B, under the scheduler of record (invariant 6). A
  whole-kernel text edit (`kbox sass text-edit`, MCP `sass_textedit`) may name virtual registers
  (`V0`, `D0`, `.vreg acc V`), which get the physical ones KernelScope's editor would choose
  ([SASS_EDITING.md](SASS_EDITING.md)).
- **Climb** (`kernelbox.climb`, [CLIMB.md](CLIMB.md)): try a candidate, and keep it only if it is
  right on hidden inputs and faster in a paired A/B. **CompileIQ** tunes ptxas controls with GPU
  trials ([COMPILEIQ.md](COMPILEIQ.md)).

## How it works

```
 local:  kbox iterate / KernelSession ──────────────────────────────────┐
 remote: kbox run | sass ab --remote | profile | climb                  │
   remote_run.Remote ── rsi_core.mcp (HTTP + Bearer token) ──> MCP server (mcp/)
   auth → validate → rate limit → GPU queue → backends.get_gpu()        │
     ├─ LocalGPU: a KernelSession on the server's own GPU ──────────────┤
     └─ ModalGPU: OneOffGpuEvaluator | TrustedGpu | HarnessGpuEvaluator │
                                                                        ▼
 KernelSession: Python (NVRTC compile, CUDA VMM buffers) ── Unix socket + fd passing ──>
                C worker daemon (tools/kbox_worker_daemon.c and src/worker/)
```

- **Two processes.** Each session's C worker is private and launches the kernels under test (the
  page-side probe in `pageside.py` launches its calibration kernels itself). The two share buffers
  zero-copy by fd passing, buffers placed on a locality domain included (`locality.py`). A worker
  timeout respawns the worker, and a CUDA crash restarts the iterate process.
  `_local_worker_pool.py` keeps pre-spawned clean workers.
- **One remote run, end to end:** `remote_run.Remote` builds the items (invariant 9), then
  `mcp/tools/run.py:_dispatch_run_cubin`, `mcp/sched.py:_run_with_gpu` (queue admission and
  deadlines), `backends.get_gpu()`, `one_off_run.evaluate_run_payloads_json` (the same code locally
  and in Modal containers), `dev.KernelSession`, and finally the C worker's `src/worker/worker_run.c`.
- **Postures.** A run is `untrusted` (the single-use, network-blocked `OneOffGpuEvaluator`) or
  `trusted` (the warm `TrustedGpu`, still with a fresh worker per call). The server decides from
  `KBOX_TRUSTED_POSTURE_AGENTS`, never for an id that is also on `KBOX_MCP_STUDIO_AGENTS`
  (`mcp/tools/run.py:resolve_posture`). A request never grants itself trust.
- **Modal.** There are two apps: `kernelbox` (the torch-free MCP router, the CPU NVRTC compilers and
  the cache sweep) and `kernelbox-gpu` (the GPU classes). There are two release packages
  (`release_package.py`, `KBOX_PACKAGE`): **fast** (a slim base without Nsight Compute or
  `run_harness`) and **full**.
- **Priority queue.** Bearer tokens carry a tier (`admin`, `standard` or `person`,
  [MCP_AUTH.md](../MCP_AUTH.md)) and a class (`human` or `llm`). With `KBOX_MCP_PRIORITY_SCHED` on,
  human work dispatches first, and a background batch yields between items or is preempted
  ([KBOX_PREEMPTION.md](KBOX_PREEMPTION.md)). Agent work goes on the background line: `kbox run`
  puts it there by default, and a KernelScope serve puts every agent, unknown caller and `/mcp`
  call there itself (`lineinfo_split/serve/principal.py`). A KernelScope CLI gets there only with
  `KBOX_MCP_PRIORITY=background`, which `kbox doctor` checks.

Words the code uses: a **cubin** is a compiled GPU binary, a **verdict** is a cubin's
schedule-verification record keyed by sha256, the **hazard gate** refuses control words that break a
dependency, and a **plan** is a declarative launch description in TOML or `run_cubin@1` JSON.

## Entry points

`tools/kbox.c` dispatches each `kbox` verb to a Python module, so without the built binary
`python -m <module>` does the same.

| Command | Module | What |
|---|---|---|
| `kbox iterate <test.py>` (or `kbox <test.py>`; `--once`) | `kernelbox.iterate_cli` | the local loop |
| `kbox run` | `kernelbox.remote_run` | one cubin or plan file on a remote GPU, at background priority |
| `kbox sass <verb>` | `kernelbox.sassedit` (kerneltools' `sassedit/cli.py`) | disasm, analyze, lookup, cost, control, text, insert, delete, text-edit, reschedule, ab and more (`--help`) |
| `kbox climb <verb>` | `kernelbox.climb` | init, try, status, log, best, show, why, validate |
| `kbox profile` | `kernelbox.profile_cli` | one Nsight Compute profile across the boundary |
| `kbox compileiq <verb>` | `kernelbox.compileiq_cli` | ptxas-control tuning campaigns |
| `kbox doctor --agent` | `kernelbox.doctor` | checks the boundary, token class, priority, tools and bundle, and prints an `export` per gap |
| `kbox batch`, `kbox quickrun` | `kernelbox.batch_cli`, `kernelbox.quickrun_compat` | reference-registry fuzz batches, and QuickRunCUDA-compatible runs ([QUICKRUN_COMPAT.md](QUICKRUN_COMPAT.md)) |
| `kbox stress` | `kernelbox.stress` | the stress validator ([STRESS.md](STRESS.md)) |
| `kbox mcp` | `kernelbox.mcp` (`mcp/cli.py`, then `mcp/app.py:create_app`) | the server; `--selftest` checks a deployment |
| `python -m kernelbox.deploy deploy --env ENV` | `deploy.py:main` | the Modal deploy primitive, after `python -m kernelbox.release_bins fetch` |

- Setup is `make -C studio/kernelbox setup` ([QUICKSTART.md](../QUICKSTART.md)), which builds
  `studio/.venv` with the Python units installed editable. `make -C studio/kernelbox tools` builds
  only the CLI and worker.
- Each `kbox iterate --once` pays about 2 s of imports for milliseconds of GPU work, so for
  repeated runs keep watch mode or one `KernelSession` alive.
- On the server, `kbox_help(<tool>)` is each tool's long doc, and `kbox_orient` and
  `server_status().capabilities` say what is live. [MCP_TOOLS.md](../MCP_TOOLS.md) lists the tools.

## Common tasks

| Task | Start at |
|---|---|
| Add an MCP tool | a `@tool` `def f(st, ...)` in `mcp/tools/<family>.py`; append its name to `mcp/tools/registry.py:ORDER` (a new family also goes in `registry.MODULES`); a tool that can be unavailable gets a capability in `mcp/tools/meta.py` (`server_status`) |
| Add a server knob | a `Field(...)` row in `mcp/settings.py` |
| Change the run path or a `run_cubin@1` field | `one_off_run.py` and its `_run_*.py` owners; on the server side `mcp/tools/run.py` and `mcp/validate.py` |
| Change the client (`kbox run`, A/B verdicts) | `remote_run.py`, `_remote_launch.py`, `_remote_report.py`, and kerneltools' `ab_verdict.py` |
| Change the queue, priority or preemption | `mcp/gpu_queue.py`, `mcp/sched.py`, `priority_scheduler.py` |
| Change a SASS edit | its owner in kerneltools' `sassedit/` (see that guide), never a flat shim |
| Change the worker wire | `tools/kbox_protocol_spec.json`, `tools/kbox_protocol.h` and `_worker_proto.py` together (invariant 2) |
| Change NCU profiling (`kbox profile`, MCP `profile_cubin`, `ncu_profile@1`) | the client `profile_cli.py`; the server's `mcp/tools/profile.py` and `mcp/profile_items.py`; the GPU side's `ncu_run.py`, `ncu_capture.py` and `_ncu_profile.py` (the fast package refuses with `release_package.FAST_PROFILING_UNAVAILABLE`) |
| Add a GPU type or change a price | kerneltools' `data/gpu_catalog.json` (hand-kept, loaded by `gpu_catalog.py`); the fast package opens only the types whose arch it ships (`release_package.open_gpu_types`) |
| Change compile or the NVRTC cache | `nvrtc.py`, kerneltools' `cuda_toolchain.py` and `include_jail.py`, and `_session_compile.py`. Fast math is the default of every user-kernel build, one policy in `core/rsi_core/mathmode.py:with_default_math` (opt out with `--no-fast-math`; every build reply carries a `math` record, and an A/B of builds that differ leads with `math_mismatch_warning`). Invariants 1 and 8 apply. |
| Change climb | `climb/core.py`, `checks.py`, `timing.py`, `journal.py`; `climb/task.py` loads a task, which is a KernelScope launch plan ([CLIMB.md](CLIMB.md)) |
| Change the page-only KernelBox a user deploys for "Your Modal GPU" | `page_bundle.py` (what the reproducible bundle holds); KernelScope serves the bundle and the install script (`serve/kbox_link.py`); the protocol is [PAGE_LINK.md](PAGE_LINK.md) |
| Change a Modal image or app | `modal_shared.py`, `modal_sandbox.py`, `gpu_app_state.py`, `deploy.py` |
| Add a reference kernel | `ref_kernels/registry.py`; check with `kbox batch --registry kernelbox.ref_kernels.registry` ([ref_kernels/README.md](../python/kernelbox/ref_kernels/README.md)) |
| Numerics over the registry (numscope) | `scripts/aten_fp32_numscope.py`, the precision sweeps `scripts/sweep_*.py`, `scripts/error_budget.py`, `scripts/generate_report.py` ([guide and traps](../../numscope/docs/PRECISION_ANALYSIS.md)), and `registry_ref.py` (`python -m kernelbox.registry_ref OP`) |
| Change served help text | `mcp/help/<topic>.md`, a tool's docstring, or `one_off_run.py`'s module docstring (which is the `kbox_help('run_cubin')` text) |

KernelBox's Python tests live in `extra-tests/kernelbox/`, and the root `make extra-tests` runs
them; the C and CLI smoke tests (`make -C studio/kernelbox smoke` and `test-cli`) need a local CUDA
GPU. See [TESTS.md](../TESTS.md).

## Rules and invariants

1. **One compiler.** Compile only with the pinned CUDA 13.5 NVRTC. The NVRTC is the system
   toolkit's, or the pinned wheel with `KBOX_NVRTC_SOURCE=wheel`, and `ensure_nvrtc()` raises
   `NvrtcMismatch` rather than run another compiler ([CUDA_TOOLCHAIN.md](CUDA_TOOLCHAIN.md)).
   `KBOX_CUDA_STRICT=0` falls back best-effort on a standalone external install. `import kernelbox`
   before torch, because torch loaded first under `TORCH_USE_RTLD_GLOBAL=1` publishes its own NVRTC
   and strict compiles refuse.
2. **One wire.** The worker wire is `worker_config_t` (104 bytes, `<24IQ`). Change it in
   `tools/kbox_protocol_spec.json` (regenerate with `python3 tools/gen_protocol.py` into
   `tools/kbox_protocol_gen.h` and `_worker_proto_gen.py`), `tools/kbox_protocol.h` and
   `_worker_proto.py:_WORKER_CONFIG_FMT` together, and bump `WORKER_PROTOCOL_VERSION` (now 22) in the
   spec. Mismatched peers fail at the handshake, except that protocol 22 still speaks 21 for a
   release swap's mixed pair. Pack only with `_worker_proto.py:_pack_worker_cfg`, never a
   hand-rolled `struct.pack`.
3. **One settings object.** Knobs are read once at start-up, and every tool runs over the one
   `ServerState`. In `mcp/`, only `settings.py` and `auth.py` read `os.environ`, tokens never enter
   `Settings`, and modules bind no state (a tool is `def f(st, ...)`).
4. **Tool order and text.** `ORDER` is the advertised tool order. A tool's first docstring paragraph
   is its tools/list description, so keep it short, because every agent pays for it on each scan.
   The rest is its `kbox_help` text.
5. **No user code in the server.** Never import torch or run user code in the MCP server. Posted
   Python runs only in `HarnessGpuEvaluator` (`run_harness`), which is single-use, has no network
   and exists only in the full package. `OneOffGpuEvaluator` gets only JSON and cubins.
6. **The scheduler of record.** See the sassedit guide's rules. Without its data, an edit it must
   fill refuses even with `force`, `--allow-hazard` writes pinned words with a `NOT checked`
   warning, and `sass_reschedule` output passes `Scheduler.verify()`.
7. **Inline SASS.** A `__sass__(` kernel never falls back to NVRTC, because KernelScope's
   `lineinfo-split inline-sass` builds it. The build runs in a subprocess
   (`_inline_sass_prestep.py`), and `KBOX_INLINE_SASS=0` opts out.
8. **Cache keys.** The memory cache keys on the NVRTC library's identity and
   `nvrtc._request_parts` (the exact options, the file's place, the include jail and the text), and
   the disk store on `_request_key`, which serialises the same parts. Both hold each cubin to the
   files the compile read (`rsi_core.identity`), and a version constant never stands in for a key
   part.
9. **No unchosen bills.** `rsi_core.mcp` refuses every call to a billed boundary the caller did not
   select, except `server_status` and `gpu_catalog`, and `Remote.preflight` says so first in the
   same words. `kbox compileiq` keeps a session of its own, but `rsi_core.mcp` picks its server and
   it calls `refuse_unchosen_billed` before any CompileIQ tool.
10. **Scripts.** The CLI dispatcher and worker sources stay in `tools/`.
11. **One reference registry.** `ref_kernels/registry.py` is the one source of reference kernels.
    There is no per-op `aten_*.py`, a NaN or inf mismatch is never tolerated (only a
    `fuzz_atol >= 1e20` would), and the FP64 budget is never loosened: fix the arithmetic instead.

Further rules:

- Edit a SASS verb in its owner in `kerneltools.sassedit`, and the run path in `sass_ab.py`,
  `_run_*.py`, `_remote_*.py` or `mcp/modal.py`, never in a flat shim (`sass_workflow`, `ab_bench`,
  `modal_mcp_server`, and the `remote_run` and `one_off_run` re-export blocks).
- After a move or rename, run the module's tests, because some tests read source.
- In tests, change a knob with `st.settings.replace(...)`, never `os.environ`; reset
  `backends.get_gpu()` after switching backends; and point the verdict store, the NVRTC cache and
  `~/.config/kernelbox-mcp` at temp dirs (a Unix socket needs a short one).

## Pitfalls

- `mcp/help.py` reads `one_off_run.__doc__`, so an edit to that docstring changes served help.
- `backends.configure()` sets the process-wide `backends.get_gpu()` singleton.
- The Modal router is one container (`max_containers=1`) that holds rate limits, the tracker and
  `submit_cubin_batch` jobs in memory. A deploy overlap (about 60 s) splits that state, and a
  restart loses the jobs.
- Outside `mcp/`, many `KBOX_*` names are read ad hoc, some at import time, so a knob set in your
  shell can change what a test sees.
- A `tmp_path` under a long TMPDIR overflows `sun_path` for the worker socket.
- A Modal deploy needs the engine `sass` and its commit's release `cuda-edit`, from
  `python -m kernelbox.release_bins fetch`. `deploy.py:_preflight_modal_bins` refuses missing bytes
  or bytes that are not their manifest's. The image build itself is fail-soft
  (`modal_shared._add_sass_assembler`), and an image without `cuda-edit` refuses `sass_*` writes in
  words.

## Data and env overrides

- Every knob is in [ENV_VARS.md](../ENV_VARS.md). Common ones beyond `KBOX_MCP_*` are
  `KBOX_NVRTC_SOURCE`, `KBOX_NVRTC_DISK_CACHE` (default `~/.cache/kernelbox/nvrtc`, `0` turns it
  off), `KBOX_INLINE_SASS`, `KSCOPE_INLINE_SASS_CLI` (which `lineinfo-split` to run), `CUDA_EDIT`,
  `KBOX_PACKAGE`, `KBOX_VERBOSE=1` (the scheduler's operator lines on `kbox sass` stderr), and
  `KG_SCHED_DEFAULT` (the global scheduling preset of every SASS edit, which the MCP server reads
  into its `sched_default` setting; see [SASS_EDITING.md](SASS_EDITING.md)).
- Siblings (sass-isa, cuda-edit, kernelscope) resolve through `rsi_core.paths`.
- Boundaries and tokens live in `~/.config/kernelbox-mcp/` (`boundaries.json`, `tokens.json`), read
  by `rsi_core.mcp`; `KBOX_MCP_CONFIG_DIR` and `KBOX_MCP_BOUNDARIES` override them.
- Machine-local state: the verdict store (`$KBOX_VERDICT_STORE`, else
  `$XDG_CACHE_HOME/cudaexplorer/verdicts`, shared with KernelScope); the server's task store
  (`--task-store`, the Modal volume `kbox-task-store`, or `~/.cache/kernelbox/mcp` locally) with
  `staging/`, `returns/`, `artifacts/` and `ncu_reports/`; and a climb workdir ([CLIMB.md](CLIMB.md)).
- Generated, never hand-edited: each fatbin that `kernelbox._fatbins.NAMES` lists
  (`kernelbox/<name>.fatbin` and its record `<name>.json`), which `python -m kernelbox._fatbins`
  rebuilds from `<name>.cu` with the pinned toolkit. The producer refuses any nvcc that is not the
  pin's (`rsi_core.toolkit`), so when the pin moves, rebuild every fatbin and commit each with its
  record.
- Hand-kept: kerneltools' `data/gpu_catalog.json` and `data/published_gpu_peaks.json`
  ([data/README.md](../../kerneltools/python/kerneltools/data/README.md)), and
  `tools/mcp_boundary_ack.json` (why this tree's tool list may differ from a deployed one).
- Pinned: `modal_bins.PIN`, the sha256 of the `sass` the images ship.

## Directory map

The rows down to `mcp/` are in `python/kernelbox/`, and the rest are in `studio/kernelbox/`.

| Path | What |
|---|---|
| `dev.py`, `_session_*.py` | `KernelSession`: compile, VMM buffers, the worker, benchmarks |
| `iterate.py`, `iterate_cli.py`, `_iter_*.py`, `_file_watch.py` | the `kbox iterate` loop and hot reload |
| `nvrtc.py`, `_cubin_cache.py`, `_inline_sass_prestep.py` | compile, caches, the `__sass__` pre-step |
| `_worker_spawn.py`, `_worker_ipc.py`, `_worker_proto.py`, `_local_worker_pool.py` | the worker client |
| `one_off_run.py`, `_run_*.py`, `launch_plan.py`, `gpu_session.py` | the `run_cubin@1` evaluator |
| `remote_run.py`, `_remote_*.py`, `profile_cli.py`, `doctor.py` | the GPU-less client side |
| `backends.py`, `priority_scheduler.py` | `LocalGPU` and `ModalGPU`, and the priority policy |
| `harness_eval.py`, `harness_ext_*.py`, `ncu_run.py`, `ncu_capture.py`, `_ncu_profile.py` | `run_harness@1` and `ncu_profile@1` |
| `sass_ab.py` | `kbox sass ab`, the guarded A/B on a GPU |
| `climb/`, `compileiq*.py`, `stress/` | climb, CompileIQ and the stress validator |
| `ktime.py`, `sasstrace.py`, `_kscope_cli.py` | subprocess seams to KernelScope's CLI |
| `ref_kernels/` | the ATen reference-kernel registry |
| `modal_sandbox.py`, `_modal_*.py`, `gpu_app_state.py`, `_gpu_client.py`, `deploy.py`, `modal_bins.py`, `release_package.py` | Modal apps, images, deploy and the two release packages |
| `mcp/` | the server: `app`, `state`, `settings`, `auth`, `validate`, `limits`, `gpu_queue`, `sched`, `batch_jobs`, `persist`, `selftest`, `modal`; `tools/` has one module per family and `help/` the help topics |
| `tools/` | the `kbox.c` dispatcher, `kbox_worker_daemon.c`, `kbox_protocol.h` and the protocol generator |
| `src/` | C worker support (cuda_check, ipc, vmm) and `src/worker/`, the worker's request handlers and state |
| `examples/`, `bench/`, `scripts/`, `docs/`, `release/` | iterate and climb examples, benchmark tasks, operator scripts, docs, image records |

## Docs

- [README.md](../README.md) is the doc map, and [QUICKSTART.md](../QUICKSTART.md) covers setup and
  a first run.
- [AGENT_LOOP.md](AGENT_LOOP.md): the optimization loop, step by step.
- [ITERATE.md](ITERATE.md): `kbox iterate` and the test-file keys.
- [MCP_ARCHITECTURE.md](../MCP_ARCHITECTURE.md): the server's parts, a request's path, deployments
  and trust.
- [MCP_OPERATOR_REFERENCE.md](MCP_OPERATOR_REFERENCE.md): flags, tiers, limits and failure modes.
  [MCP_AUTH.md](../MCP_AUTH.md): tokens.
- [SASS_EDITING.md](SASS_EDITING.md): the SASS-edit verbs, gates and refusals.
- [CLIMB.md](CLIMB.md): the climb task format, gates and exit codes.
- [PAGE_LINK.md](PAGE_LINK.md): the page link, CORS, page-only mode and the daily GPU spend cap.
- [INTERNALS.md](INTERNALS.md): caches, error recovery, the workflow batch and register counts.
- [TESTS.md](../TESTS.md): test tiers and prerequisites.
