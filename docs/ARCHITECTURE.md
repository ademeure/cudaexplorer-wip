# Architecture

This page describes how CUDA Explorer is put together: what each unit owns, how the processes talk,
what runs where, and the main flows end to end. How to install and use it is in the root
[README.md](../README.md), how to develop it is in [development.md](development.md), what another unit
may depend on is in [PUBLIC_API.md](PUBLIC_API.md), and the owner of each concept is in
[CONCEPTS.md](CONCEPTS.md). When this page and the code disagree, the code wins, so fix the page.

Words used below. **SASS** is NVIDIA's GPU machine code, one 128-bit word per instruction. A
**cubin** is a compiled GPU binary, an ELF file. **nvdisasm** is NVIDIA's disassembler from CUDA
13.5, the ground truth ("the oracle") for what a word means. A **schema** is the machine-readable ISA
of one architecture, `sass-isa/schemas/<arch>/schema.json`. **Control bits** are bits 105 to 125 of a
word (stall count, yield, scoreboard barriers and reuse flags), which nvdisasm does not print, and
choosing them is **scheduling**. **MCP** is the Model Context Protocol, the HTTP tool API that agents
and scripts call. The **arch fleet** is the list of architectures the ISA covers,
`rsi_core.arches.ALL_ARCHS`, which no other file restates.

## The picture

Calls go down through declared surfaces, and data moves up as hash-pinned files.

```mermaid
flowchart TB
    subgraph L_entry["entry points"]
        DEPLOY["deploy.py · local.py · cx.py"]
    end
    subgraph L_hosting["hosting"]
        CLOUD["studio/cloud"]
    end
    subgraph L_client["client"]
        TG["torchgraph"]
    end
    subgraph L_app["app"]
        KBOX["studio/kernelbox"]
        KSCOPE["studio/kernelscope"]
    end
    subgraph L_library["library"]
        KTOOLS["studio/kerneltools (sassedit, compose, workflow)"]
        NUM["studio/numscope"]
    end
    subgraph L_engine["engine"]
        ISA["sass-isa (schemas, regen-rs, sass_sched, viewer)"]
        CP["cudaparsers (cuda-edit + ffi)"]
        OPD["torchgraph/tg_opdump"]
    end
    subgraph L_foundation["foundation"]
        CORE["core/rsi_core"]
    end

    DEPLOY --> CLOUD
    DEPLOY --> KSCOPE
    DEPLOY --> ISA
    CLOUD --> KBOX
    CLOUD --> KSCOPE
    TG --> KBOX
    TG --> OPD
    KBOX --> KTOOLS
    KBOX --> NUM
    KSCOPE --> KTOOLS
    KSCOPE --> NUM
    KTOOLS --> ISA
    KTOOLS --> CP
    KBOX -. "_kscope_cli" .-> KSCOPE
    L_engine --> CORE
```

```mermaid
flowchart LR
    SRC["CUDA / PyTorch source"] -->|nvcc / NVRTC| CUBIN["cubin"]
    CUBIN --> EDIT["kerneltools.sassedit / inline_sass"]
    EDIT -->|control bits| SCHED["sass_sched + scheduler bundle"]
    SCHED --> GATE["edit_gate + cuda-edit apply"]
    GATE --> VERDICT["verdict store"]
    VERDICT -->|run_cubin@1 via rsi_core.mcp| MCP["KernelBox MCP"]
    MCP -->|kbox_protocol.h| WORKER["kbox_worker_daemon.c"]
    WORKER --> GPU["Local or Modal GPU"]
    GPU --> OUT["numscope · ktime · sasstrace (libtracedec)"]
```

KernelScope reaches the ISA layer through Python imports, resident `sass` processes, `cuda-edit`
subprocesses and in-process `libcudaparsers_ffi` calls. KernelBox's C worker launches the kernels
under test, locally or on Modal.

## Units

<!-- units:begin -->
| Path | Kind | What it is | Guide |
|---|---|---|---|
| `./` | product | the launchers cx.py, local.py and deploy.py, the release records, the starting examples and the quick suite in tests/ | [README.md](../README.md) |
| `core/` | product | `rsi_core`: the stdlib-only foundation every unit may import |  |
| `sass-isa/` | product | schemas, decode, assemble and round trip, the scheduler, the ISA viewer | [sass-isa/viewer/README.md](../sass-isa/viewer/README.md) |
| `cudaparsers/` | product | the Rust cubin parser and `cuda-edit` | [cudaparsers/README.md](../cudaparsers/README.md) |
| `studio/kerneltools/` | product | the library under both apps: SASS editor, workflow pool, seeds, GPU catalog, A/B verdict | [studio/kerneltools/README.md](../studio/kerneltools/README.md) |
| `studio/numscope/` | product | numerical-accuracy analysis | [studio/numscope/README.md](../studio/numscope/README.md) |
| `studio/kernelbox/` | product | compile, run, profile, the SASS-edit workflow and the MCP server | [studio/kernelbox/README.md](../studio/kernelbox/README.md) |
| `studio/kernelscope/` | product | source and SASS mapping, tracing and the interactive editor | [studio/kernelscope/README.md](../studio/kernelscope/README.md) |
| `studio/cloud/` | product | the studio on Modal: deploy, front door, installer, images | [docs/modal.md](modal.md) |
| `torchgraph/` | product | `torch_graph`: PyTorch capture, export and install | [torchgraph/TESTS.md](../torchgraph/TESTS.md) |
| `torchgraph/tg_opdump/` | product | `tg_opdump`: the op-dump file format and its one reader (numpy-only) | [torchgraph/docs/OPDUMP_FORMAT.md](../torchgraph/docs/OPDUMP_FORMAT.md) |
| `measured/` | maintainer | the measured data the product reads, and the SM model tools |  |
| `scripts/` | maintainer | the repository lints, release and build tools, and the docs generator | [docs/development.md](development.md) |
| `testing/` | maintainer | the test runner: the pytest plugin, the tiers, make quick's selection and memory admission | [testing/README.md](../testing/README.md) |
<!-- units:end -->

Each unit's job, and its boundary:

- **core/rsi_core** holds `paths` (the one resolver of unit roots, the scheduler bundle and the tool
  binaries), `arches`, `env.tsv`, `mcp` (the KernelBox MCP client), `ctrl`, `edit_suspension`,
  `pristine_waiver`, `identity` (cache keys from what a computation read, accelerated by `libidwalk`),
  `nvdisasm` (the one door to nvdisasm) and `cudaparsers_native`. It imports only the standard
  library. `sass-isa/tools` and `scripts` reach it through tracked `rsi_core` symlinks.
- **sass-isa** is the ISA of record: the schemas and their evidence, the Rust engine in `regen-rs/`
  (binary `sass`), the timing law in `timing/` and the ISA viewer in `viewer/`. All decoding and
  assembly happen here, and consumers call `tools/schema_decode.py`, `tools/sass_assemble.py` or the
  viewer's HTTP API.
- **sass-isa/tools/stall** holds `sass_sched` (predict, verify and fill control bits), `sass_rw` (the
  register read and write model), the verifiers and `regflow`. A SASS edit's control bits are filled
  or checked by it, using the scheduler bundle in `scheduler/`. `sass-isa/sched_rs/` holds the Rust
  scheduler, which `sass_sched` loads unless `SASS_SCHED_RS=0`.
- **cudaparsers** is the Rust parser for cubins and fatbins and the `cuda-edit` command (`dump`,
  `apply`, `line-map`, `param-append`, `regcount`, `compose` and others; found by
  `rsi_core.paths.cuda_edit()` or `CUDA_EDIT`), plus the in-process `cudaparsers/ffi/` library
  (`libcudaparsers_ffi`, loaded by `rsi_core.cudaparsers_native`).
- **studio/kerneltools** is the library under both KernelBox and KernelScope. It owns `sassedit` (the
  SASS editor), `compose/` (the SASS megakernel composer), `sass_workflow` and its worker pool,
  `vsass*.py` (virtual registers), `phased.py`, `phased_stats.py` and `power.py` (phased timing),
  `ab_verdict.py`, `nvrtc_compile.py` and the GPU catalog. It imports neither studio app.
- **studio/kernelbox** compiles, runs, checks, times and profiles. It owns the C worker
  (`tools/kbox_worker_daemon.c` and `tools/kbox.c`), the MCP server (`python/kernelbox/mcp/`), the
  Modal GPU classes (`modal_sandbox.py`), the `kbox sass` commands that wrap `kerneltools.sassedit`,
  `climb`, CompileIQ and the ATen reference kernels. Other units reach it over MCP or through its
  declared modules, never through its `_`-private names.
- **studio/kernelscope** is the package `lineinfo_split`. It maps source to SASS, instruments cubins
  (ktime, the SASS trace decoded by `libtracedec`, the value trace), splices inline `__sass__` blocks
  and models banks and pipelines. `lineinfo-split serve` is its HTTP server and web UI. It compiles on
  its own host and runs GPUs only through KernelBox MCP.
- **studio/numscope** compares output arrays with references (ULP, error categories, HTML). KernelBox
  and KernelScope import it as a library.
- **studio/cloud** is the studio on Modal: `app.py` (the KernelScope and viewer container),
  `frontdoor.py` (sign-in and routing), `bootstrap.py` and `box_install.py` (the installer that
  `deploy.py` runs inside Modal) and the image release records in `release/`.
- **torchgraph** captures PyTorch ATen graphs and writes editable Python plus H5 op dumps
  (`torchgraph-opdump@2`, read only through `tg_opdump`), and hands ops to KernelBox.
- **measured** holds the per-arch census data in `measured/data/isa/` and the SM model in
  `measured/tools/smmodel/`. Product code reads its data, never its code.
- **scripts** holds the launchers' helpers (`serve.py`, `dedicated.py`, `build_runtime.py`), the
  browser editor in `scripts/editor/`, `native_libs.py`, `repin_assembler.py` and the lints that
  `make lint` runs.

The top level also holds the three entry points: `deploy.py` (install and manage a Modal
installation), `local.py` (the browser editor, the viewer or the whole Linux studio on your own
machine) and `cx.py` (use an installation from a shell or a local MCP client). `tests/` holds the
quick suites and browser checks, `extra-tests/<unit>/` each unit's tests, and `testing/` the tier
runner that runs them ([TEST_TIERS.md](dev/TEST_TIERS.md)). `agent-wiki/` and `uarch-wiki/` are documentation for kernel
authors, not code.

## Native Rust and C layer

These Rust crates and C components accelerate hot loops, cubin edits, linting and execution. The
Python-loaded shared libraries are the ones `scripts/native_libs.py` lists in `LIBS`, built by
`make native-libs`, and every Cargo workspace is tested by `make native-tests`.

| Component | Path | Built by | Role |
|---|---|---|---|
| `regen-rs` | `sass-isa/regen-rs/` | `make sass-native` | The Rust ISA decoder, assembler and JSONL `sass serve`; the deployed build is pinned in `sass-isa/tools/ruler.py` |
| `sass_engine` | `sass-isa/native/sass_engine/` | `make sass-engine-native` | `sass serve` inside the calling process, for `sass_client.py` |
| `cudaparsers` and `ffi` | `cudaparsers/`, `cudaparsers/ffi/` | `make cuda-edit`, `make cudaparsers-ffi` | The cubin and fatbin rewrite command and a read-only C ABI (`CUDAPARSERS_NATIVE`) |
| `kbox_worker_daemon` | `studio/kernelbox/tools/` | `make -C studio/kernelbox tools` | The C GPU worker, speaking `kbox_protocol.h` (versioned by `WORKER_PROTOCOL_VERSION`) over a Unix socket and VMM arena descriptors |
| `cfgwalk` | `sass-isa/native/cfgwalk/` | `make cfgwalk-native` | The barrier-CFG walk (`VB_NATIVE_WALK`) |
| `stallwalk` | `sass-isa/native/stallwalk/` | `make stallwalk-native` | The `verify_kernel` and `repair_schedule` walks (`SASS_NATIVE_WALK`) |
| `tracedec` | `studio/kernelscope/native/tracedec/` | `make tracedec-native` | The SASS-trace ring decoder and guard scan (`SASSTRACE_NATIVE`) |
| `idwalk` | `core/native/idwalk/` | `make idwalk-native` | Parallel tree walk and SHA-256 hashing for `rsi_core.identity` (`RSI_IDWALK_NATIVE`) |
| `regflow` | `sass-isa/native/regflow/` | `make regflow-native` | The register-liveness solver (`REGFLOW_NATIVE`) |
| `sassrw` | `sass-isa/native/sassrw/` | `make sassrw-native` | `sass_rw`'s compact store of the synthesized read and write tables and its operand classifier |
| `viewerstore` | `sass-isa/native/viewerstore/` | `make viewerstore-native` | The ISA viewer's schema store |
| `timing` | `sass-isa/native/timing/` | `make timing-native` | The timing-law resolver and operand role classifier behind `sass-isa/timing/` |
| `corpus_index` | `sass-isa/native/corpus_index/` | `make corpus-index` | The viewer's Corpus Search helper |
| `sched_rs` | `sass-isa/sched_rs/` | `make sched-rs-native` | The Rust decoder, CFG verifier and scheduler |
| `kg-check` | `scripts/kg-check/` | `make kg-check` | The secret lint's judge and the whole-tree lint prefilter |

Each Python-loaded library carries a build stamp, and its loader refuses one with no file, another
ABI or a stamp that no longer matches, naming the make target that rebuilds it.

## How the pieces talk

| Channel | Who calls whom | Contract and failure |
|---|---|---|
| Python import | any unit into another's declared surface | listed in [PUBLIC_API.md](PUBLIC_API.md); many tool imports still go through `sys.path` inserts resolved by `rsi_core.paths` |
| `sass serve` | `sass-isa/tools/sass_client.py` (decode, assemble) | one resident JSONL child per schema, after a `caps` handshake; it restarts once and never falls back to Python |
| nvdisasm | `rsi_core.nvdisasm` only: `disasm` (whole inputs), `words` (instruction words) | one store keyed on the binary's SHA-256 and banner (`NVDISASM_CACHE_DB`, capped by `NVDISASM_CACHE_MAX_GB`); word calls use the fork server in `core/native/nvdisasm_forkserver/` when it is built |
| `cuda-edit` | `kerneltools.sassedit`, `kerneltools.compose`, KernelScope's ktime, inline SASS and SASS trace, the sass-isa tools | a subprocess with versioned inputs (`cuda-edit/line-map@1`, `cuda-edit/compose@1`) and versioned stdout lines; the dump layout is in [cudaparsers/TOOLCHAIN.md](../cudaparsers/TOOLCHAIN.md) |
| `libcudaparsers_ffi` | `rsi_core.cudaparsers_native`, for KernelScope and the sass-isa tools | an in-process `ctypes` ABI that falls back to the Python originals when it refuses an input |
| KernelBox MCP | every GPU run: KernelScope always, `kbox run` and `kbox profile`, torchgraph | `rsi_core.mcp.call`, streamable HTTP with a Bearer token; the boundary comes from `KBOX_MCP_BOUNDARY`, `KBOX_MCP_URL` or the boundaries file under `KBOX_MCP_CONFIG_DIR`, and none configured is a refusal. The tools, in advertised order, are `mcp/tools/registry.py` `ORDER` ([MCP_CATALOG.md](mcp/MCP_CATALOG.md)) |
| worker protocol | KernelBox Python and the C worker `tools/kbox_worker_daemon.c` | C structs in `tools/kbox_protocol.h`, with constants that `tools/gen_protocol.py` generates into `kbox_protocol_gen.h` from `kbox_protocol_spec.json`; a version mismatch fails at the hello, so both sides change together |
| KernelScope HTTP | browser, scripts and agents to `lineinfo-split serve` | one op table, `serve/op_table.py:_OPERATIONS`, reached as `POST /api/<op>`, listed by `GET /api/ops` and exposed as a stateless MCP at `POST /mcp`; each op declares where it runs (`worker`, `serve`, `remote` or `named`) |
| viewer HTTP | browser and KernelScope's atlas pane to `sass-isa/viewer/serve.py` | `/api/decode`, `/api/assemble`, `/api/atlas_*` and `/api/measured*` |
| CLI subprocess | KernelBox to `lineinfo-split inline-sass`, `ktime`, `sass-trace` and `plan-args` (`kernelbox/_kscope_cli.py`); ktime to `python -m kerneltools.sass_workflow batch` | exit codes and JSON on stdout |
| versioned JSON | KernelScope `artifact@1`, `ktime@1`, `trace@1`, `tdiff@1`, `sassflow@1`, `latency@1`; `run_cubin@1`, `ncu_profile@1`, `run_harness@1`; `torchgraph-opdump@2` | an unknown version or a mismatch refuses |

## What runs where

- **Your own Modal workspace.** `uv run deploy.py` packages the last commit and runs the installer
  (`studio/cloud/bootstrap.py`) inside Modal. It deploys three apps: `kernelbox` (the MCP router and
  the CPU NVRTC compilers), `kernelbox-gpu` (the GPU classes `TrustedGpu`, `OneOffGpuEvaluator` and,
  in the full package, `HarnessGpuEvaluator`, defined in `kernelbox/modal_sandbox.py`) and
  `cudaexplorer-studio` (`studio/cloud/app.py`, which runs KernelScope and the ISA viewer in one CPU
  container behind `frontdoor.py`). The front door signs people in with a cookie and CSRF checks, or
  takes a Bearer token, and routes `/lineinfo/` to KernelScope, `/isa/` to the viewer and `/mcp` to
  KernelScope's MCP. Everything scales to zero when idle. [docs/modal.md](modal.md) is the user
  guide, and [perf/MODAL_BOOT.md](perf/MODAL_BOOT.md) explains where a GPU request's seconds go.
- **Your own machine.** `uv run local.py` serves the browser editor (port 8764) and
  `uv run local.py --viewer` the ISA viewer alone (port 8765), with no GPU or CUDA. On x86-64 Linux with
  the CUDA toolkit, `local.py --cpu` or `--gpu` builds the native set and starts the whole studio
  through `scripts/serve.py`, with a local KernelBox worker when there is a GPU.
  [docs/local.md](local.md) is the user guide.
- **A developer's clone.** Tests and tools run on CPU. `make test` runs the quick suite and
  `make extra-tests` the rest. Only a studio started with `--gpu`, or a Modal installation, reaches a
  GPU.

## Main flows

**Decode or assemble one word.** `sass-isa/tools/schema_decode.py:parse_hex_routed` and
`find_variant` call `sass_client`, which asks `sass serve`. Its resolver
(`regen-rs/crates/core/src/resolver.rs`) routes the word to a variant, and the decoder renders it
against that variant (`decoder.rs:decode_with_variant`). Routing prefers the fewest reserved-bit
violations, then the most specific opcode parts, then schema file order, so `variants` must never be
sorted. Assembly goes through `sass_assemble.py:SassAssembler.assemble`: the Rust assembler
proposes, and Python checks the control vocabulary (`_control_verdicts`), escalates never-varied bit
windows to an nvdisasm check (`_coverage_escalates`, `coverage_absent.json`) and refuses what
`silicon_legality.json` marks illegal (`_sm_legality`). The viewer's `/api/decode` and
`/api/assemble` run the same path.

**See source next to SASS.** The web UI posts `/api/recompile`. `serve/handler.py` looks the op up
in the op table, `serve/dispatch.py` admits it to the kernel's worker, and that worker runs
`serve/recompile.py:_op_recompile`, which calls `pipeline.build_artifact` (nvcc, then
`rsi_core.nvdisasm`). `serve/recompile_persist.py:persist_artifact` writes the artifact, a version
snapshot and a store event. A second phase runs `verify_tree.py:split_tree_verified`: the split
source must compile to byte-identical SASS, or the original is kept.

**Run a cubin on a remote GPU.** `kernelbox/remote_run.py` builds a `run_cubin@1` item, and its
preflight refuses an unselected billed backend before `rsi_core.mcp.call` sends it. On the server,
`mcp/tools/run.py:run_cubin_batch_tool` decides the caller's posture (trusted or untrusted),
`mcp/sched.py:_run_with_gpu` queues it, `backends.get_gpu()` picks the local or the Modal backend,
and on Modal the posture picks the class (`_gpu_client._posture_cls`): `OneOffGpuEvaluator` for an
untrusted posture or the warm `TrustedGpu` for a trusted one. The
container runs `one_off_run.evaluate_run_payloads_json`, which drives `KernelSession` and the C
worker's `handle_run`. KernelScope's runs and instrumented captures go through `kbox_client.py` and
`kbox_batch.py`, which submit each batch with `submit_cubin_batch` and collect it with
`batch_result`.

**Edit SASS under the hazard gate.** `kbox sass text-edit` or KernelScope's `/api/sass_textedit` calls
`sassedit/textedit.py:textedit_cubin`, which diffs against the dump and assembles each row. Then
`sassedit/sched.py:plan_kernel_schedule` loads `sass_sched` with the bundle and keeps or refills the
control bits, `edit_gate.py:hazard_gate` checks for hazards, `apply.py` applies the words with
`cuda-edit apply`, redumps and byte-checks them and fixes the line table with `line-map`, and
`verdict.py:write_cubin` records the result as verified or unverified. A hazard refuses unless
`--allow-hazard` (MCP `allow_hazard=true`) writes it anyway with a `HAZARD` line. A suspended arch
refuses any changed control field.

**Time a kernel per warp (ktime).** `lineinfo-split ktime`, the `ktime` op or `kernelbox.ktime()`
plan the probes (`ktime/driver/planner.py:plan_instrumentation`, which reads scheduler facts) and
build the instrumented cubins (`ktime/driver/builder.py:build_instrumented`: clock probes,
`cuda-edit param-append` and `regcount`, and a `kerneltools.sass_workflow` batch).
`ktime/runner.py:run_build` runs the base and every shard in one `run_cubin_batch`.
`ktime/output_gate.py:numeric_gate` refuses a shard whose output differs from the base beyond the
plan's tolerance (bit-exact when none is given), `ktime/merge.py:merge_shards` merges the shards, and
`ktime/report.py:assemble` writes `ktime@1`. A hang capture (`ktime/hang/`) runs one launch and no
base, so it has no output gate.

## Cross-cutting rules

- **One resolver.** `rsi_core.paths` finds every unit root, tool binary and the scheduler bundle: an
  explicit environment override that must prove itself by its layout, then a walk up for a sibling
  that proves itself, then an `Unresolved` error naming the override. Its `UNITS` table covers
  `sass-isa`, `kernelbox`, `kernelscope-src` and `cudaparsers`.
- **Refuse, never guess.** Unknown assembly, a schedule that cannot be checked, an unknown launch
  shape, artifact version or boundary returns a named refusal with a hint, never a fallback and
  never a pass.
- **Evidence is bound to bytes.** Each schema's sidecars are bound to it by the hashes in
  `schemas/<arch>/MANIFEST.json`, the deployed `sass` build by `sass-isa/tools/ruler.py`, the
  scheduler bundle by `sass-isa/tools/stall/bundle_pins.json`, and each native library by a hash of
  its sources. A change to a schema or to the engine has to earn its evidence again, which is why a
  changed assembler needs [a new pin](development.md#pin-a-changed-assembler).
- **Arch fleet.** `rsi_core.arches` defines it once. An arch needs a schema, a scheduler bundle
  slice, and timing-law and bank-law entries.
- **Edit suspension.** `rsi_core.edit_suspension` lists the arches whose schedule-changing edits
  refuse, and `cudaparsers/src/suspended.rs` is its Rust twin, so change both together.
- **Env registry.** Every environment variable the repository reads is a row in
  `core/rsi_core/env.tsv`, which `python3 -m rsi_core env` lists.
- **Scheduler bundle.** The tables the scheduler needs live in `scheduler/` (`SASS_SCHED_DATA`
  overrides it), with per-arch slim slices in `scheduler/slim/`. Without the bundle, edits whose
  control bits the scheduler must fill refuse.

## Seams that break the picture

These are real couplings that the layering above does not show. Expect them when you trace a call,
and do not copy them.

- KernelBox runs `lineinfo-split` as a subprocess for its inline-SASS, `--plan-file` and ktime
  commands (`kernelbox/_kscope_cli.py`), while KernelScope uses KernelBox's shared code through the
  kerneltools library.
- KernelBox's `sassedit`, KernelScope and the viewer reach `sass-isa/tools` and the flat
  `tools/stall` modules through `sys.path` inserts, and most of those modules are not declared
  surfaces.
- The scheduler is loaded one way per process, `sass_sched.loader.load` (one scheduler per arch,
  mode, bundle and settings, shared by KernelBox's edit commands and KernelScope's inline SASS),
  with one bundle check, `sass_sched.loader.bundle_problem`. KernelScope still imports the
  `tools/stall` modules through its own seam, `lineinfo_split/schedule.py:stall_modules`.
- `cuda-edit dump` runs `$NVDISASM` itself, outside `rsi_core.nvdisasm`.
- `studio/cloud` imports private and cross-layer `kernelbox` and `lineinfo_split` modules.
- `sass-isa/timing/law.json`, `studio/kernelscope/src/lineinfo_split/bank_law.json` and the GPU
  catalog have no replayable producer, so edit them together with their evidence.

## Where state lives

| State | Where (override) | Owner |
|---|---|---|
| scheduler bundle | `scheduler/` in the checkout (`SASS_SCHED_DATA`) | `rsi_core.paths`, `sass-isa/tools/stall` |
| nvdisasm answers, whole outputs and words | an SQLite store under the user cache folder (`NVDISASM_CACHE_DB`, capped by `NVDISASM_CACHE_MAX_GB`) | `rsi_core.nvdisasm` |
| SASS-edit verdicts, shared with KernelScope | under the user cache folder (`KBOX_VERDICT_STORE`) | `kerneltools/sassedit/verdict.py` |
| NVRTC cache | under the user cache folder (`KBOX_NVRTC_DISK_CACHE`) | `kernelbox/nvrtc.py` |
| MCP server state: staging, returns, artifacts, NCU reports | `--task-store`, else the user cache folder; Modal Volumes and Dicts on Modal | `kernelbox/mcp` |
| MCP client boundaries and tokens | the KernelBox MCP config folder (`KBOX_MCP_CONFIG_DIR`) | `rsi_core.mcp` |
| KernelScope artifacts, items and heads, and the derived indexes | the serve's data folder (`--data`) | `lineinfo_split/serve`, `lineinfo_split/items` |
| KernelScope per-target working copies and patch history | the serve's `--workdir` | `lineinfo_split/serve` |
| ktime build memo and pristine cache | under the workdir, and in a serve `<workdir>/.serve-memos/<kernel>/` | `ktime/memo.py`, `ktime/pristine_cache.py` |
| a Modal installation's tokens and addresses | a mode-600 record that `deploy.py` writes on your machine (`uv run deploy.py info` names it) | `deploy.py` |
