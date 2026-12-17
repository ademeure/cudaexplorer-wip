# KernelScope agent reference

The KernelScope guides ([AGENTS.md](../AGENTS.md), [serve](../src/lineinfo_split/serve/AGENTS.md) and
[ktime](../src/lineinfo_split/ktime/AGENTS.md)) keep the commands and rules that every session in their
directory needs. This file holds the rest: how each part works, where to start a task, the invariants and
pitfalls, the environment variables and the module maps. It has one `## ` section per guide, so read the
section your task needs. A bare path in the serve section is relative to `src/lineinfo_split/serve/`, a bare
path in the ktime section is relative to `src/lineinfo_split/ktime/`, and a path that starts with
`lineinfo_split/` is under `src/`.

## KernelScope guide

KernelScope maps CUDA source to SASS and back, instruments kernels (ktime timing, SASS trace and CUDA value
trace), edits SASS (whole-kernel text and inline `__sass__` blocks) and serves a live edit, recompile, run and
measure loop in a web UI and over MCP. To make a kernel faster, follow
[docs/optimization.md](../../../docs/optimization.md).

### What it is

- The directory is `studio/kernelscope/`, and the Python package is `lineinfo_split`
  (`src/lineinfo_split/`). The console scripts `lineinfo-split` and `kernelscope` both run
  `lineinfo_split.cli:main`.
- **Engines** are everything outside `serve/`: the split and its proof, artifacts, ktime, the SASS and CUDA
  traces, inline SASS, launch plans, and the bank, pipeline and latency models. Each has a CLI verb.
- **The serve** (`serve/`, [its guide](../src/lineinfo_split/serve/AGENTS.md)) is one loopback HTTP process
  (`lineinfo-split serve`, `127.0.0.1:8321`) that serves the static `webui/` and answers every op over
  `POST /api/<op>` and the MCP endpoint `POST /mcp`.
- **The capture client** (`capture/`, package `kscope_capture`, standard library only) hooks Triton, CuTe DSL
  and cuTile builds and pushes each cubin to a serve as an import bundle
  ([capture/README.md](../capture/README.md)).
- Compiling (host `nvcc` and `nvdisasm`) stays on the serve's host, and every GPU run goes to a KernelBox MCP
  server through `kbox_client.py`.

### How it works

```
 source.cu ─ splitter (libclang; untrusted) ─> split.cu + parts[] ─ verify (trusted):
   compile both with identical flags, require byte-identical SASS, else drop statements
   ─> artifact@1 JSON per kernel (pipeline.py): source, split, SASS rows, line<->part map,
      register map, dataflow, scoreboard edges, latency  ──>  webui/data (or --out)

 cubin ─ ktime / sasstrace / trace planner ─> instrumented cubins (kerneltools.sassedit +
   sass_sched, nvdisasm round trip) ─> kbox_client ─> KernelBox MCP ─> GPU ─> report JSON
```

- **The guarantee.** The splitter puts each operation of a compute statement on its own line, so that
  `-lineinfo` is precise. The splitter is untrusted: `verify.split_verified` accepts only byte-identical SASS,
  drops the statements that break identity and verifies again. The output is your kernel's exact SASS, or
  your kernel ([ARCHITECTURE.md](ARCHITECTURE.md)).
- **Artifacts.** `pipeline.run_pipeline` builds a `lineinfo-split/artifact@1` per kernel. The serve answers
  phase A first (`phased: true`) and commits phase B, the verified split, with `recompile_upgrade`. By
  default phase A's answer is the split's parts view, which phase B publishes early and badges as waiting
  for its identity proof. Phase A compiles the source as written (one nvcc and one nvdisasm run) only when
  that early view cannot serve, as in manual verify mode or with `KSCOPE_SPLIT_FIRST=0`.
- **ktime** (measured timing, `kernelscope/ktime@1`) rebuilds the kernel with clock stamps in shard cubins,
  runs the base and every shard in one GPU dispatch, and reports where each warp waited, for how long and on
  which producer. Its guide is [ktime/AGENTS.md](../src/lineinfo_split/ktime/AGENTS.md), and the code cites
  the design decisions of the ktime plan by D-number.
- **SASS trace** (`sasstrace/`, [SASS_TRACE.md](SASS_TRACE.md)) records every destination write of every
  row, and what each memory row reads before it runs, in all 32 lanes of a warp range (block 0's warps by
  default, up to 8). It can trace only the rows of the `__sass__` blocks (`serve/sasstrace_blocks.py`), and
  it reuses ktime's emit and refusal machinery.
- **CUDA trace** (`trace.py`) puts a probe on each sub-expression of the split source
  (`runtime/lis_probe.cuh`) and joins the records to their provenance as `trace@1`, for hung kernels too.
- **Inline SASS** (`inline_sass/`): `__sass__ { ... }` blocks compile as marker loops. The markers are found
  (match), virtual registers are bound (bind), and the cubin is patched through `kerneltools.sassedit` with
  the scheduler of record (patch). The contract and module map are in
  [INLINE_SASS_CONTRACT.md](INLINE_SASS_CONTRACT.md) §1.
- **Execution.** `mcp_exec.py` turns a cubin, a launch and its arguments into a `run_cubin@1` item.
  `kbox_client.py`, over `rsi_core.mcp`, probes the server, caches the GPU catalog, stages blobs, adds the
  priority hint and calls the KernelBox tools.
- **History.** Versions are immutable, content-addressed snapshots (`v_<24 hex>`). The item store (`items/`)
  owns versions, runs, captures and events, with mutable per-kernel heads and derived index views. A normal
  serve requires the item layout, and an old pair of data and work dirs is carried into a fresh one before it
  is served (`carryover/__init__.py:carry_over`).

Words the code uses: **artifact** (the per-kernel JSON the UI reads), **part** (a split sub-expression and its
source byte range), **point** (a place where ktime stamps the clock), **shard** (one instrumented cubin that
carries some points), **lane** (the serve's per-artifact op queue with its warm worker), **plan** (the
per-kernel launch description, in TOML or Python) and **refusal** (a structured "no", never a guess).

### Entry points

| Verb (`python -m lineinfo_split.cli <verb>`) | Code | What |
|---|---|---|
| `split`, `verify` | `splitter.py`, `verify.py` | split a source, and prove SASS identity |
| `pipeline` | `cli.cmd_pipeline` → `pipeline.run_pipeline` | artifact@1 JSONs and `index.json` into `webui/data` (or `--out`) |
| `ktime`, `ktime-report`, `ktime-get`, `ktime-db`, `ktime-sql` | `cli_capture.cmd_ktime` and the `ktime_*.py` readers | capture, then read a stored capture with no GPU |
| `sass-trace`, `sass-trace-get` | `cli_capture.cmd_sass_trace` → `sasstrace/` | capture, then read one warp, page or lane set |
| `trace`, `trace-get`, `trace-diff`, `explain` | `cli_capture.cmd_trace` → `trace.py`, `explain.py` | the CUDA value trace, its first divergence, and a debug bundle for an LLM |
| `inline-sass` | `cli.cmd_inline_sass` → `inline_sass/driver.py:compile_and_patch` | a `__sass__` source to a patched cubin and a JSON report (`kbox iterate` runs this) |
| `plan-new`, `plan-args` | `cli.cmd_plan_new`, `cli.cmd_plan_args` → `plan_file.py` | a default TOML launch plan, and a plan as `run_cubin@1` launches (`plan-args@1`, read by `kbox run --plan-file`) |
| `provenance`, `compare`, `correlate`, `match`, `variants`, `crossval`, `crossval-asm`, `disasm` | `provenance.py`, `comparison.py`, `correlation.py`, `match.py`, `variants.py`, `crossval*.py`, `nvtools.py` | views across builds and capture levels |
| `serve` | `cli.cmd_serve` → `serve/startup.py:serve` | the backend and the web UI |
| `store`, `stage-ledger` | `serve/store_ops.py`, `serve/stage_ledger.py` | operator verbs on a data dir or work dir without a running serve |

- Without `--arch`, a verb resolves an architecture and says which on stderr. `--plan-file k.toml` gives the
  capture verbs a launch plan ([HEADLESS.md](HEADLESS.md), "Capture verbs").
- The serve's `--webui`, `--data` and `--workdir` defaults are anchored at the package, so it starts from any
  directory. The other verbs still default `--data` or `--out` to `webui/data` under the current directory.
  Scripts and agents start at [HEADLESS.md](HEADLESS.md), "A headless session in three calls" and "Connect an
  MCP client".
- Demos take one command each: `make llmc-demo`, `make nanochat-demo` and `make deepseek-demo` in
  `studio/kernelscope/` (each runs `examples/*/demo.sh [PORT]`). The lessons are in `demos/lessons/`.
- Other units reach KernelScope through the `lineinfo-split` CLI as a subprocess (KernelBox's
  `_kscope_cli.py`, `ktime.py` and `_inline_sass_prestep.py`), not by import. The exception is the hosted
  studio's memory-snapshot pre-import, `studio/cloud/kszygote.py`.

### Where to start a task

KernelScope's tests live in `extra-tests/kernelscope/`, and only some of them ship in this release. Run one
file with `make extra-tests ARGS="extra-tests/kernelscope/test_<x>.py"` from the repository root, and grep
that folder for the module you change.

| Task | Start at |
|---|---|
| Add or change an op, or change dispatch, lanes, workers or cancel | "Where to start a task" in this file's serve section |
| Change ktime | the stage's module ("Where to start a task" in the ktime section) |
| Change inline SASS | `inline_sass/` (its contract's §1) |
| Change virtual registers in SASS text (vsass: `V0`, `D0`, `.vreg`, `.repeat`) | the library's `kerneltools/vsass_edit.py` and `vsass.py` ([VSASS.md](VSASS.md)); `serve/textedit_vsass.py` adds only the occupancy advice |
| Change SASS trace | `sasstrace/driver.py`, `sasstrace/runner.py`, `sasstrace/slots.py`, and the serve's `serve/sasstrace_ops.py` |
| Change the split or its proof | `split_xform.py`, `split_emit.py`, `verify.py`, `proof_link.py` (the linked pair of proof compiles) and `split_search.py`; its refine is `verify.py:refine_split` with `serve/split_refine.py` (op `split_refine`). Never weaken identity. |
| Change project trees, files or header search | `serve/project2*.py`, `serve/project_ops.py`, `serve/recompile*.py`; the search order is `proof_link.py:search_dirs`, read back by `serve/buildmemo.py:source_build` |
| Change preprocessing or defines | `serve/preprocess_ops.py`, `serve/defines_ops.py`; the recorded build context is `serve/buildmemo.py:source_build` |
| Change loop unrolling (the header's mode, or a `// kernelscope: unroll=` comment) | `unroll.py:force_unroll_files` (the transform) and `serve/unroll_view.py:apply_unroll1_files` (the build's hook); [LAUNCH_SETTINGS.md](LAUNCH_SETTINGS.md) |
| Change compile flags or the fast-math default | one policy for every surface, `core/rsi_core/mathmode.py:with_default_math`, applied in `serve/launch_spec.py:request_nvcc_flags`; [LAUNCH_SETTINGS.md](LAUNCH_SETTINGS.md) |
| Change the artifact | `pipeline.py`, `pipeline_rows.py`, `regmap.py`, `sassflow.py`. The product memo keys on the code that made an entry (`code_identity.py`), so a format change needs no version bump. |
| Change the KernelBox client | `kbox_client.py`, `mcp_exec.py`, `mcp_trace.py` |
| Change the web UI | the owning module in `webui/` ([WEBUI_MAP.md](WEBUI_MAP.md)) |
| Change history, versions or restore | `items/`, `versions.py`, `captures.py`, `catalog_heads.py`; hosted persistence is `studio/cloud/persist.py:classify` |
| Change the item store's schema | an index, trigger or derived table goes in `items/database.py:_SCHEMA`, which a serve's start reconciles (a CLI write only adds missing indexes); a change to a base table is a numbered step in `items/database.py:_STEPS` |
| Change a launch-plan field | `plan_file.py`, `plan_resolve.py` and the serve's `plan_*.py`. The arithmetic that the serve's runs and the plan reader share is `launch/` (`launch/entry.py:resolve_entry_args`, `launch/inputs.py:resolve_inputs`), and the limits are in [RUN_CAPS.md](RUN_CAPS.md). A scalar that the plan leaves unbound is refused (`plan_resolve.py:_require_scalars`, code `scalar_unbound`). |

### Invariants

1. **Never rename** the `lineinfo_split` package or any `import lineinfo_split` or `-m lineinfo_split.cli`
   spelling, because other units and saved commands use them.
2. **The split's SASS identity is byte for byte.** Verify every split (`cli verify`) and flag any case that
   is not identical. Never claim a split is safe without the diff. Parse formats exactly, never by a silent
   heuristic, and emit structured evidence where a result cannot be fully reliable.
3. **The one sanctioned best effort is the optimized register map**, labelled as such
   ([REGISTER_MAPPING.md](REGISTER_MAPPING.md)).
4. **Every kernel runs through the KernelBox MCP boundary** (`kbox_client.py`), with no fallback from a
   chosen boundary. Missing credentials, unsupported payloads and unavailable profiling fail closed, and with
   no boundary configured the execution ops refuse at stage `mcp-config`.
5. **A refusal has the shape `{ok: false, stage, code, error, hint?}`.** `dispatch.py:_with_refusal_code`
   fills a missing `code`, while the older GET routes (`handler_api.py:_GET_JSON_ROUTES`) and an unexpected
   exception's 500 (`stage: internal`) skip dispatch and can lack one. A key that the op does not read is
   refused with `code: unknown_key`, because the op's closed key set is its schema.
6. **Keep the serve on loopback**, with no CORS and JSON POSTs only, because its API compiles and runs posted
   code unsandboxed. `--host 0.0.0.0` belongs only on a trusted private network.
7. **A SASS edit goes through the scheduler of record** (`sass_sched`) and the nvdisasm round-trip gate, or
   it refuses. A missing or incomplete scheduler bundle refuses and never guesses. Inline SASS follows
   [INLINE_SASS_CONTRACT.md](INLINE_SASS_CONTRACT.md). Read `SASS_SCHED_DATA` only through
   `rsi_core.paths.sched_data_dir`.
8. **Each UI concern has one owner** ([WEBUI_MAP.md](WEBUI_MAP.md)). The concerns with a single owner are
   settings, the output pane, the launch plan, the compile settings, the subject and history. Never write a
   raw hex colour in CSS, because `studio/kernelscope/scripts/gen_theme.py` writes `webui/theme.css` and
   `webui/theme_tokens.js`.
9. **What changes a launch goes in the plan file**, not in a pane control. A run limit starts at
   [RUN_CAPS.md](RUN_CAPS.md).
10. **History is published through the item store and its heads.** Index views are derived, never a record.
11. **Never import `kernelbox`.** The kerneltools imports are CPU-only and go through its declared surfaces.
12. **Change Python and JavaScript twins together**: `ktime_activity.py` with `webui/ktmodel.js` and
    `webui/ktlayout.js`, `provenance.py` with `webui/srcstack.js`, and `trace_view.py` with
    `webui/waveform.js`.

### Pitfalls

- `serve/__init__.py` binds about 100 private names from `serve/_surface.py` on first read, and
  `cli.__getattr__` and `pipeline.__getattr__` forward to `cli_*`, `pipeline_rows` and `ptxjob`. Patch the
  module that reads a name, not a re-export. The transport's names (`call`, `resolve_boundary`, `using`, the
  journal's `journal_label` and `cancel_unfinished`, and others) live on `rsi_core.mcp` alone. `kbox_client`
  wraps none of them, so code calls them there and a test patches them there.
- `lineinfo_split` has three layers: the base (item store, toolchain, transport and file helpers), the
  engines, and the surfaces (serve, CLI and tutorial). A module imports only its own layer or a lower one,
  including imports inside function bodies. The CLI and the tutorial still import parts of `serve/`, so a
  serve refactor can break them. Such an import loads only that module's own imports, and the whole server
  loads only when code reads a package name such as `serve._OPS` or calls `serve.load_server()`
  (`serve/__init__.py`). `plan_file.py` and `launch/` import none of it.
- Module-level caches and locks are everywhere, and warm serve workers keep them between ops. On-disk memos
  survive code changes unless they are keyed on the code. Debug a stale result with `KSCOPE_KTIME_MEMO=0`,
  `KSCOPE_FN_PRODUCT_MEMO=0` and `NVDISASM_CACHE=0`.
- The `SASS_SCHED_DATA` readers are `schedule.py`, `inline_sass/resident.py` and `kerneltools.vsass_rw`,
  whose learned table `inline_sass/regflow_edge.py` uses. `vsass_rw` reads the table once, at import, and
  `SASS_RW_LEARNED` overrides it.
- One header search order serves a tree build's parse, both proof compiles and phase A
  (`proof_link.py:search_dirs`; `serve/buildmemo.py:tree_search_dirs` is its twin for a recorded build). The
  build records the order and its defines with the version, and a later reader of the source (the kernel
  signature parse in `serve/run/entry.py`, the ktime probe op, and `source_preprocessed` unless the request
  names its own defines) takes them back from `serve/buildmemo.py:source_build`. A reader that builds its own
  `-I` and `-D` list can resolve a different header.
- MCP and HTTP defaults differ on purpose, a run past its `wait_s` returns `pending`, and some ops cannot be
  cancelled, as the serve section's Pitfalls say.
- `pipeline.py` builds artifacts, while `pipe*.py` is the SM Pipeline view, and `sasspatch.py` no longer
  patches anything.
- About 150 `KSCOPE_*`, `KTIME_*` and `KBOX_*` knobs are read across the engines and the serve
  (`KTIME_PLAN_JOBS`, for example), so check the environment before you trust a reproduction.
- Tests read the web UI's JavaScript as text as well as Python source, so a web UI change can break a test
  that a grep for its new names misses. Grep `extra-tests/` for every id, class and label it changes, and for
  every function whose body changed, quoted the way a harness lifts it (`"onModelChange"`).
- A request that the page keeps open, such as a long poll, stops Playwright's `networkidle` from ever
  firing, for tests and for agents that drive the page. Poll with no wait and sleep after each reply. On a
  static copy every API call logs a 404, so gate live-only requests on `Panes.probeStatus`.
- Playwright's `wait_for_function` ends when a returned Promise settles, whatever its value, so a predicate
  must be synchronous. Wait for a smooth scroll with a `scrollend` listener registered before the action,
  then a few frames.
- A stopped test or screenshot serve leaves its warm `kerneltools.workflow_pool` workers and their
  `sass serve` children (2 to 3 GB) alive for `KBOX_WORKFLOW_WARM_IDLE_S` (7,200 s by default). Stop them by
  exact PID, or start a test serve with `KBOX_WORKFLOW_WARM_IDLE_S=60`.
- A CSS `:has()` rule whose subject is broad (`.kt-canvas:has(> .kt-bar-scrolls) *`, say) makes Chrome
  restyle nearly the whole page on every DOM change. One such rule made a single Monaco line insert restyle
  about 11,600 elements, which cost the CUDA edit loop 0.8 s. The time shows up in whichever code reads
  layout next, so CPU profiles blame innocent readers, and only a Chrome trace (UpdateLayoutTree element
  counts and "Schedule has" invalidations) shows that it is style recalculation. Toggle a class instead, and
  in review flag any new `:has()` whose subject is not a small, specific element.

### Data and environment overrides

- Sibling components are found by `rsi_core.paths` (through `src/lineinfo_split/_extern.py`), which walks up
  from the real location of the `rsi_core` package. The overrides are `SASS_ISA_ROOT`, `SASS_ISA_TOOLS`,
  `SASS_ISA_STALL`, `CUDA_EDIT`, `CUDA_BIN`, `SASS_SCHED_DATA` and `LINEINFO_SPLIT_RESOURCE_DIR`.
- **Endpoint digests.** Saved records name the KernelBox endpoint by `endpoint_id`, a keyed digest of its URL
  (`src/lineinfo_split/saved_endpoint.py`), not by the URL itself. That covers run and profile records'
  `execution`, ktime and SASS trace documents, sweep and pair records, a run held for its build's verify, the
  failed-run journal, the pending-run records, a run `.h5`'s `full_error` and the power artifact ledger.
  Anywhere in a record, a URL whose host is the host of a configured endpoint becomes "the KernelBox endpoint
  `<endpoint_id>`", and that host alone becomes "the endpoint's host". In a failure's words (an `error`,
  `hint`, `why`, `detail` and the like) any other URL becomes "a URL", with no digest. Elsewhere such a URL
  keeps its words without its user name, password, query or fragment, except in `defines` and `notes`, which
  a person writes and which stay byte for byte. Words are redacted before they are cut.
  - `KSCOPE_KEEP_ENDPOINT_URLS=1` (debug only) also keeps the URL as `endpoint`, without its user name,
    password, query or fragment. Any other value keeps the digest alone. The power ledger's entries and the
    GPU catalog cache's keys are digests whatever it says, and a tutorial bundle ships neither the digest nor
    its words.
  - `KSCOPE_ENDPOINT_KEY_FILE` names the file that holds the HMAC key (an absolute path, or `off`). The key is
    32 random bytes, made once, in a regular file of the serve's user with mode 600, read without following a
    link. Unset, it is `${XDG_CONFIG_HOME:-$HOME/.config}/kernelscope/endpoint-key` (a relative
    `XDG_CONFIG_HOME` is ignored), outside every store, so an `endpoint_id` in a work dir, data dir, hosted
    save, pack export or tutorial bundle confirms no guessed endpoint to its reader. A person's serve on a
    shared studio reads no key file: the front sends it an HMAC of the person's id under the install's key,
    and its processes keep that in memory. A process with no key stores `endpoint_id: null`.
  - A host that loses the key file makes a new key, and every `endpoint_id` stored before then matches no
    endpoint again. The power ledger refuses those entries by name and gives them up after an hour, so keep
    the file. The hosted studio's container keeps nothing in its home across a restart, so it writes the key
    from the Modal Secret `<app>-endpoint-key` into this file at each start
    (`studio/cloud/app.py:take_endpoint_key`), and without that Secret it makes a new key at each start.
  - Records stored before endpoint digests keep their URL until they are deleted. A release from before
    digests reads a digested ledger line as naming no endpoint, and it can neither collect nor cancel a run
    that a restart handed over (`src/lineinfo_split/serve/run_jobs.py:stored_runs`). So before you roll back
    past digests, drain the power ledger (`src/lineinfo_split/serve/power_store.py:drain`, which the serve
    runs in the background) and wait until no run is pending.
- The serve's knobs (`KSCOPE_MAX_PARALLEL_OPS` and the rest) are in the serve section below. The capture
  client's `KSCOPE_URL`, `KSCOPE_AUTH` and `KSCOPE_SINK` are in [capture/README.md](../capture/README.md).
- State lives in the data dir (`webui/data` by default) and the work dir, listed file by file in the serve
  section below. The caches are the ktime shard memo under the work dir,
  `$XDG_CACHE_HOME/kernelscope/prodmemo` (the product memo) and `$XDG_CACHE_HOME/kernelbox-mcp/` (the GPU
  catalog per boundary).
- Hand-kept data in `src/lineinfo_split/`: `bank_law.json` (the register-bank law: sm_103a's entry, which
  every SM architecture follows as the `shared` law, and sm_100a's record) and `mem_l1_hit.json` (the L1-hit
  load latency per architecture).
- Generated data: `src/lineinfo_split/plan_keys.json` (the launch plan keys that agents read through
  `serve/plan_keys.py`) is written by `studio/kernelscope/scripts/gen_plan_keys.py` from `webui/planhelp.js` and
  `webui/planref.html`. Run it again after you change either.

### Directory map

| Path (under `src/lineinfo_split/`) | What |
|---|---|
| `splitter.py`, `split_*.py`, `clang_setup.py`, `cuda_shim.py`, `verify.py`, `verify_modid.py`, `proof_link.py` | the split and its proof |
| `pipeline.py`, `pipeline_rows.py`, `nvtools.py`, `sassflow.py`, `sasstext.py`, `regmap.py`, `provenance.py` | artifacts, toolchain wrappers and SASS parsing |
| `trace.py`, `trace_*.py`, `explain.py`, `comparison.py`, `correlation.py`, `match.py`, `variants.py`, `crossval*.py` | the CUDA trace and the views across builds |
| `latency*.py`, `pipe*.py`, `bankmodel.py`, `bank_timing.py`, `hazards.py`, `schedule.py` | the latency, pipeline and bank models, and the `sass_sched` bridge |
| `ktime/`, `ktime_*.py` | the ktime engine (its module map is in the ktime section) and the readers of a stored capture |
| `regsite/` | where an inserted row may write: the dead-register query (`regsite.dead_at`) and the STL/LDL spill, shared by ktime's direct mode and SASS trace |
| `sasstrace/`, `inline_sass/`, `vsass*.py` | SASS trace, inline SASS, and virtual registers in SASS text (aliases of `kerneltools.vsass*`, which KernelBox's text edit shares) |
| `kbox_client.py`, `mcp_exec.py`, `mcp_trace.py`, `mcp_result.py`, `mcp_seeds.py`, `saved_endpoint.py` | the KernelBox boundary; a saved record names its endpoint by digest (`saved_endpoint.py`) |
| `plan_*.py`, `tutorial*.py`, `runtime/` | launch plans, tutorial bundles and probe headers |
| `serve/`, `items/`, `captures.py`, `versions.py`, `catalog_heads.py` | the HTTP and MCP backend (its module map is in the serve section), immutable items and mutable heads, capture attachments, versions, and the kernel catalog |
| `retention.py`, `patch_stack.py`, `inline_sass_bg.py`, `marks.py`, `names.py` | what the CLI and the tutorial installer share with the serve without importing it: version retention's engine, the SASS patch stack as stored, the inline-SASS tail's join events, shared bookmarks and artifact names |

At the unit's root are `webui/` (the static UI with no build step: `index.html` loads the scripts in order,
and `app.js` is the hub), `capture/` (`kscope_capture`, the DSL capture client), `examples/` and `demos/`,
`scripts/` (operator scripts and `gen_theme.py`) and `docs/` (the design docs).

### Docs

- [HEADLESS.md](HEADLESS.md): capture verbs, reading captures, a headless session and MCP clients.
- [ARCHITECTURE.md](ARCHITECTURE.md): the split guarantee and its data flow.
- [CONCURRENCY.md](CONCURRENCY.md): lanes, workers and cancel (read the model at the top).
- [KBOX_BOUNDARY.md](KBOX_BOUNDARY.md): the execution boundary and its wire.
- [INLINE_SASS.md](INLINE_SASS.md) and [INLINE_SASS_CONTRACT.md](INLINE_SASS_CONTRACT.md): inline SASS.
- [SASS_TRACE.md](SASS_TRACE.md): SASS trace.
- [WEBUI_MAP.md](WEBUI_MAP.md): the owners of the web UI's concerns.

## serve guide

The KernelScope backend (`lineinfo-split serve`) sits behind the edit, recompile, run and measure loop. It
holds the op table, dispatch, lanes and warm workers, builds, runs, plans, patches and the stateless `/mcp`
endpoint.

### What it is

- `startup.py:make_server` and `serve` build `server.LiveServer`, a `ThreadingHTTPServer` made of mixins
  (settings, the request register, the op log and the read/write gate). They prewarm the SASS-dump worker,
  the NVRTC compiler and the subject catalog, which `KERNELSCOPE_NO_PREWARM` skips.
  `startup.py:_prewarm_inline_sass` also warms the first inline-SASS patch ([SASS_EDIT.md](SASS_EDIT.md) says
  how). A start-up warmer holds no family lease, writes nothing to a kernel's storage and starts no worker
  past `worker_lifecycle.py:_warm_room`.
- Importing the package loads no server module. Its surface (about 130 names, imported by `_surface.py`)
  binds on the first read of one of them, and `__init__.py:load_server` binds it, which loads the whole
  server. `make_server`, `serve`, every op worker and the snapshot zygote (`studio/cloud/kszygote.py`) call
  it first. So a CLI verb that imports one serve helper loads only that helper's imports.
- `op_table.py:_OPERATIONS` is the one list of ops. For each op it holds the handler
  `fn(cfg, body) -> (code, payload)`, a `hermetic` flag (the op may run under `--no-allow-run`), its key set
  as `"module:NAME"`, where it runs (`process`), a `bulk` flag and its UI verbs. The `/api` routes, the `/mcp`
  tools and `GET /api/ops` all come from it.

### How it works

```
POST /api/<op> (handler.py:LiveHandler.do_POST) ─┐
POST /mcp (mcp_binding.py:handle_post) ──────────┼─> dispatch.py:DispatchMixin.dispatch
                                                 │    wait_s? -> run_pending (answer or pending id)
                                                 │    unknown-key gate -> version prefixes
                                                 │    -> agent copy -> admit (request register)
                                                 └─> _dispatch_in_serve | _dispatch_on_lanes
```

- **Where an op runs** (`_Operation.process`): `worker` (the default: the artifact's lane, a warm subprocess
  that receives `(fn, cfg, body)` over a pipe), `serve` (the main process, under the read gate), `remote`
  (the main process, with no gate) or `named` (`serve`, unless a listing is read by name). No op takes the
  write gate. Only the idle loop takes it, to keep the picker's listing warm. The deletes run as `serve` ops
  and hold their kernels' families exclusively instead (`items/family.py`), so an op of another kernel runs
  beside one.
  - A worker or named op's `serve_read` predicate names the requests that only read (the page's undo list, run
    lists, the History forest and reference reads, a scoped H5 listing, an H5 read of local `.h5` files, and the
    SASS pane's own `sass_pipe` ask of the base listing it shows, within the prime's row limit, which
    `op_reads.py:as_read` finds before routing). Those run like `serve` ops, and the op's other requests keep
    its lane (`op_table._in_serve_process`). An H5 read waits for the background fetch (`h5_fetch.py`)
    rather than fetching.
  - A serve op or serve read flagged `parses_artifact` (`ktime_marks`, `sass_pipes` and the pane's `sass_pipe`,
    by name) moves to its kernel's worker for a cold parse of a big artifact when that worker can take it at
    once (`dispatch.py:DispatchMixin._parse_on_warm_lane`), because the parse would stop every serve thread.
- **Lanes.** Ops serialize per artifact, not server-wide. Each lane owns one warm worker (2 to 3 GB), and
  `KSCOPE_MAX_PARALLEL_OPS` (default 3) caps the lanes running at once. A hard timeout kills the worker's
  whole process group. The timeout tiers are 60 s for hermetic ops (150 s for `ktime_check`), 300 s for bulk
  ops, KernelBox's own for execution, and at least 780 s for a SASS edit other than a dump (`--op-timeout`
  caps them). `POST /api/cancel` runs in the serve itself, so it never queues behind what it cancels
  ([CONCURRENCY.md](CONCURRENCY.md)).
- **Pending runs.** A run with `wait_s` answers within it or returns a pending id. Poll `run_status`, then
  `run_result` (`run_pending.py`, `WAIT_DEFAULT_S = 45`, inside an MCP client's tool timeout of about 60 s).
- **Recompile** (`recompile*.py`, `phased.py`, `buildmemo.py`) runs under a per-name build lock
  (`items/buildlock.py`): prepare, then a content-hash memo hit or a build, then a transactional publish.
  With `phased: true`, phase A answers first and `recompile_upgrade` commits phase B (see "Artifacts" in the
  KernelScope section). A newer recompile supersedes a running one for the same artifact.
- **Execution** (`run/`): `run/resolve.py` decides which layer (request, plan, record or default) supplies
  each launch field, `run/prepare.py` validates, `run/execute.py` dispatches through `mcp_exec` to KernelBox
  and publishes, `run/verdict.py` judges outputs, and `run/records.py` writes `rindex.json`. A phase-A run's
  record waits in `phase_a_runs.py` for its build's verify, and only a passing proof stores it
  ([COMPILE_LATENCY.md](COMPILE_LATENCY.md)). The arithmetic those layers apply (the entry resolver, the
  `args` and input models, the plan layers and the wire form) is `../launch/`, which the plan reader shares.
  `run/entry.py:SERVE_LOOKUPS` hands the resolver what only the serve knows (imported kernels and recorded
  builds).
- **Plans** (`plan_*.py`, `launch_spec.py`): the per-kernel TOML plan (data, read with `tomllib` in process)
  or Python plan (code, run by `plan_eval` in a subprocess), evaluated under an eval lock into
  `*.resolved.json` and `inputs.h5`. The plan file's contract is [LAUNCH_PLAN.md](LAUNCH_PLAN.md), and the
  tutorial for users is [docs/LAUNCH_PLAN.md](../../../docs/LAUNCH_PLAN.md).
- **Patches** (`patches.py`, `textedit.py`, `inline_sass_*.py`, `kbox_resched.py`) are a graph of immutable
  SASS-edited cubins in `<workdir>/<name>/patches.json`, whose atomic replace is the commit point. Every edit
  goes through `kerneltools.sassedit` (KernelScope invariant 7).
- **Who is calling** (`principal.py:resolve_actor`) comes from the transport, never from the body. It is a
  gateway-signed `X-KScope-Actor` header (an HMAC under `KSCOPE_ACTOR_KEY` with a 5-minute window), a Bearer
  agent token, or loopback.
  - Loopback names the local person only for a program of the serve's own Unix account. On Linux the caller's
    socket must carry the serve's uid in `/proc/self/net/tcp` or `tcp6`, beside the serve's own row for the
    same connection with its socket's inode, so that a port another connection took meanwhile answers for
    nobody (`principal.py:loopback_peer_is_ours`, which makes one more pass over the tables when a row is not
    found and fails closed). A found row's answer is kept for the rest of the connection, and a lookup that
    found nothing is kept for the rest of its request only.
  - The check covers every loopback address (all of 127.0.0.0/8, its IPv4-mapped form, and `::1`), but only
    `127.0.0.1`, `::1` and `::ffff:127.0.0.1` are ever named the local person.
  - A serve with no `KSCOPE_ACTOR_KEY` answers 401 `not_this_account`, before it reads a body, to every
    loopback caller that it cannot confirm as its own account's, unless the caller sends a listed token or
    asks for the KernelBox bundle or install script. A caller that dials the machine's LAN address of a serve
    bound to `0.0.0.0` is not looked up and is `unknown`, like any LAN caller. A serve with the key takes an
    unconfirmed caller for `unknown`, and looks the socket up only when it names a local person
    (`KSCOPE_LOCAL_ACTOR`). A person's own serve and a public serve skip the check.
  - On macOS the serve reads no socket's owner, so every loopback caller counts as its own account's. On
    Linux, a serve that runs as the kernel's overflow uid (65534 by default) or that cannot read the socket
    table takes every caller for another account's, and when the start-up check cannot find the serve's own
    listening socket in the table, callers may be refused. The serve warns at start in each case
    (`startup.py:account_check_warning`). Under heavy socket churn the kernel can skip a row in both passes,
    and the owner then gets a rare 401.
  - The check sees only the last hop. A forwarder that runs as the serve's own account (`ssh -L`, `socat`, an
    IDE's port forwarding) gives the owner's identity to whoever can reach the forwarded port, and so does a
    browser of that account started with `--remote-debugging-port`, which any account on the computer can
    drive. A serve run as root takes every root program for its own, including root's relays (WSL2's
    localhost relay and `docker-proxy`).
  - With `KSCOPE_KBOX_TOKEN_NAME` set, an op's KernelBox calls carry its person's own client id and weight
    (`principal.py:kbox_client_id`, set by `op_worker.py:_op_client`), so each person has their own rate
    bucket and turn.
- **An owner who reaches the serve through another account's program** (a serve that root or a service
  account runs, a client started with `sudo -u`, a proxy that another account runs, or WSL2's localhost relay
  for a Windows browser) gets that 401. Start the serve as your own account, the one your browser and agents
  run as, and never run a browser as root to match a serve that root started. Only this way keeps the local
  person's standing, so only it opens Python launch plans, plan trust grants and the `trust.local_python`
  setting ([SETTINGS.md](SETTINGS.md)). An agent or script of another account can send a token instead:
  start the serve with `KSCOPE_ACTOR_TOKENS_JSON='{"agents": {"<id>": {"token": "<secret>"}}}'` and send
  `Authorization: Bearer <secret>`, which makes it `agent:<id>` from any account, with an agent's standing. A
  browser cannot add that header to its page loads, so this is no way in for a browser.
- **Fair turns**: the capacity slot (`lanes.py:LaneRunsMixin._run_wait_capacity`) is an
  `rsi_core.fairq.FairGate` keyed by person (`principal.py:fair_key_of`), so a person's interactive ops go
  before their background ones.
- **MCP** (`mcp_binding.py`, `mcp_pages.py`, `mcp_brief.py`, `mcp_help.py`) is stateless JSON-RPC over the
  same op table plus named adapters (`list_projects`, `list_kernels`, `get_version`, `propose_version`, which
  is recompile, `run`, which is sassrun, `help`, `status`, `settings`, `cancel`, `artifact_slice`, `patches`,
  `get_page` and `page_settings`). A reply over 64 KiB becomes an outline with a `get_page` handle. `/mcp`
  lists the default menu (`DEFAULT_MENU`), and `?profile=all` lists every tool (`PROFILES`).

### Entry points

- `lineinfo-split serve [--host 127.0.0.1] [--port 8321] [--webui webui] [--data webui/data]
  [--workdir work/serve] [--no-allow-run] [--op-timeout S] [--watch-root DIR]
  [--retention personal [--people DIR] [--preview-builds]]`. With `--retention personal` each person has a
  workspace of their own, and the front persists each action's inactivity reset before it forwards the
  action. `--preview-builds` lets the door's visitors compile one file in a guest serve of the front's own
  (`serve/guests.py`).
- `GET /api/ops` (the catalog with schemas and policies), `GET /api/status`, the other GET routes in
  `handler_api.py` (`_GET_ROUTES` and `_GET_JSON_ROUTES`: lanes, gpu_queue, patches, versions, settings,
  subjects, watch, artifact_slice and more), the static `webui/` and `/data/*` (confined to the data dir).
  `GET /api/activity` (`activity.py`) is the agent work of the caller's person
  ([WEBUI_MAP.md](WEBUI_MAP.md)).
- Hosted: the cloud studio starts this serve on loopback (`studio/cloud/app.py`) behind its front door.

### Where to start a task

| Task | Start at |
|---|---|
| Add an op | a row in `op_table.py`, the handler in its `*_ops.py`, and its `*_KEYS` frozenset with its entry in `op_schemas_measure.py` or `op_schemas_manage.py` (merged by `op_schemas.py:OP_SCHEMAS`) |
| Add a request key | the op module's `*_KEYS` and its schema in `op_schemas*.py`, which must match |
| Change an MCP default or named tool | `mcp_binding.py` (`MCP_DEFAULTS`, `_NAMED`, `PROFILES`) |
| Change dispatch, lanes, workers or cancel | `dispatch.py`, `lanes.py`, `op_runner.py`, `op_worker.py`, `worker_pool.py`, `cancel.py`, `op_stop.py`; read [CONCURRENCY.md](CONCURRENCY.md) first |
| Change a run or its verdict | `run/` (`resolve`, `prepare`, `execute`, `verdict`) |
| Change recompile | `recompile*.py`, `phased.py`, `buildmemo.py` |
| Change history or checkout | `exptree.py`, `checkout_ops.py`, `history_ops.py`, `../items/` ([EXPERIMENT_TREE.md](EXPERIMENT_TREE.md)) |
| Change who is calling, or the status | `principal.py`, `status.py` |

To ask what a running serve would do with its current state, without copying its data or writing to it, run
that serve's own code under bwrap. Take the environment from `/proc/<serve pid>/environ` and the working
directory from `/proc/<pid>/cwd`, because the release's `PYTHONPATH` is set only there (the environment holds
`KSCOPE_ACTOR_KEY`, so never print it). For read-only commands use
`bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --unshare-net`. To try real writes, add
`--overlay-src D --tmp-overlay D` for the data and work dirs, so that writes land in a tmpfs that vanishes on
exit, then check the serve's file mtimes to confirm that nothing changed.

### Invariants

1. Identity comes from the transport (`principal.py`), never from the request body.
2. Use `KSCOPE_OPEN_KEYS=1`, which opens the closed key sets of KernelScope invariant 5, only to debug, never
   as a default.
3. Never read a filename inside an immutable item as an old-style work file, and treat index files as views
   (KernelScope invariant 10).
4. Put start-up code in `startup.py`, and patch start-up names there.
5. A write of the working copy checks the `expect` it names with `checkout_ops.py:expect_guard` under the
   kernel's write lock, so a state that moved is refused with 409 and nothing is written. Each write's reply
   names the state it left as `working` (`checkout_ops.py:note_working`).

### Pitfalls

- What warm workers keep from one op to the next includes the process-wide `kbox_client` defaults, as well as
  module-level caches.
- When a lane worker's stdout and stderr are a pipe, a socket or a terminal (the journal under systemd, or a
  tmux pane), each fill that may be kept points them at a capture while it runs, so that it can tell whether
  it printed (kerneltools' `sassedit/fd_window.py`). A fill that cannot set up, hold or end that window
  cleanly is simply not kept. The SIGUSR1 and SIGUSR2 stack dumps and faulthandler's dump of a fatal signal do
  not wait for a fill, because they write to a copy of fd 2 that no window swaps (`op_worker._dump_fd`). The
  window's accepted limits are these:
  - **Late output.** What any thread of the worker writes meanwhile reaches the log only when the last open
    fill ends, so a hung fill holds it back. `cat /proc/<pid>/fd/1` and `/proc/<pid>/fd/2` show it.
  - **A kill.** A worker killed inside a fill (by its op's deadline or the OOM killer) or ended there by a
    native abort loses what the capture holds.
  - **No terminal.** Inside a fill, fds 1 and 2 are not a terminal, so `isatty()` answers False there.
  - **Bursts and backpressure.** The capture takes every write at once, so a slow reader is met only when
    the fill ends, and the journal's rate limit can drop more of a burst than of the same lines spread out.
  - **Memory.** The capture is shared memory charged to the worker's cgroup. It holds everything written
    while the window is open, nothing caps its bytes, and it is freed when the window closes unless a
    subprocess still holds it.
  - **A late subprocess.** A subprocess started inside a fill with the worker's own stdout or stderr writes
    into the capture, and loses what it writes after the fill ends.
  - **SIGINT.** A KeyboardInterrupt that lands inside the window's own steps can leave the window open for
    good. A process outside a serve, such as the CLI, opens no window.
  - **Other streams.** Output that escapes fds 1 and 2 (a saved copy, another stream, a native buffer, or a
    reopen with `O_TRUNC`) is missed whatever the fds are.
- `op_table._unstoppable` is why a cancel cannot stop a main-process op, and long work there blocks a server
  thread too. A `serve_read` reads only the rows it needs, never a whole catalog.
- In `MCP_DEFAULTS`, MCP `sassrun` waits 45 s and captures outputs only, and `sass_trace` pages 64 rows.
- The history modules (`history_ops`, `checkout_ops`, `drafts`, `undo_list`, `runs_ops`, `buildmemo` and
  `look_measure`) cite a history state contract document that does not ship. Their docstrings are the
  contract.
- A loopback serve runs with the tool sandbox off, while a hosted or public serve turns it on
  (`toolbox.enable_local` sets `NVDISASM_WARM=off`, patches Popen and confines every tool), so reproduce a
  bug seen only on a hosted serve with `KSCOPE_TOOL_SANDBOX=1`. Under the sandbox, toolchain binaries must sit
  under the release root, the venv or the toolkit, so leave them at their defaults in a fake release. When a
  refusal reproduces only on a deployed serve, first ship a change that makes the refusal name exactly what
  moved, and read the deployed serve's reason before you fix anything, because a guessed fix tends to miss.
- A hard op timeout kills the op wherever it is, so a write-type op that answers with a timeout may already
  have written its state (a plan save can write its TOML and `resolved.json` and then reply with the 60 s
  timeout). After a failed write-type reply, read the target state back, from disk or with the serve's read
  op, before you roll anything back, and keep the old copy until the new pairing is proven.
- A development serve started beside a live one shares the machine. A warm op worker holds about 2.5 GB once
  it has served a real artifact, and several development serves at the default `KSCOPE_MAX_WORKERS=8` can
  push a machine deep into swap, so start a development serve with `KSCOPE_MAX_WORKERS=3` and
  `KSCOPE_WORKER_MEM_BUDGET_GB=6`. When you copy data for one with `cp -al`, leave out the store's SQLite files
  (`*.sqlite*`, `-wal` and `-shm`), because several serves writing one hardlinked set of inodes through
  different paths can corrupt it. Copy them with `sqlite3.connect(src).backup(dst)` instead, and check with
  `find D -name '*.sqlite*' -links +1`.

### Data and environment overrides

- The data dir (`--data`, default `webui/data`) holds the artifacts `<name>.json`; the item store's
  `store.sqlite` (every item row and head), `items/<kind>/` (payload files only), `heads/` (writer locks only)
  and the `format.json` stamp; the views it derives, `index.json`, `tindex`, `vindex`, `rindex`, `mindex`,
  `sindex` and `xindex`; `projects/`; and `settings.json`.
- The work dir (`--workdir`, default `work/serve`) holds `<name>/` (sources, `launch_spec.json`, plan files,
  `*.resolved.json`, `inputs.h5`, `patches.json` and cubins, `.checkout/` and `agent_copy.json`); `.stages/`
  (the stage ledger: where each op's wall time went); `.calllog/` (the call log, never a payload;
  `KSCOPE_CALLLOG` in [SETTINGS.md](SETTINGS.md)); and `.pipememo/` (kept `sass_pipe` answers by content, the
  most recently used 256 MB, `pipe_ops.py`).
- Knobs: `KSCOPE_MAX_PARALLEL_OPS`, `KSCOPE_MAX_WORKERS`, `KSCOPE_WORKER_MEM_BUDGET_GB`, `KSCOPE_OPEN_KEYS`,
  `KSCOPE_ACTOR_KEY` and `KERNELSCOPE_NO_PREWARM`.
- Serve switches, each described in [SETTINGS.md](SETTINGS.md): `KSCOPE_CALLLOG`, `KSCOPE_SHARE_DIR`,
  `KSCOPE_MCP`, `KSCOPE_PUBLIC`, `KSCOPE_TRUST_XFF`, `KSCOPE_SHELL_PACK`, `KSCOPE_IMPORT_INBOX`,
  `KSCOPE_RETENTION` and `KSCOPE_RUN_PREBOOT`. A public serve (`KSCOPE_PUBLIC=1`) answers only what the page
  sends.

### Directory map

| Module | What |
|---|---|
| `__init__.py`, `_surface.py`, `server.py`, `handler.py`, `handler_api.py` | start-up and the package surface, `LiveServer`, and the HTTP routes |
| `op_table.py`, `op_schemas*.py`, `op_schema_keys.py`, `validate.py` | the op table, key sets and schemas, `_OpConfig` (the launch package's `PlanContext`), and shared validators |
| `dispatch.py`, `lanes.py`, `op_runner.py`, `op_worker.py`, `worker_pool.py`, `workflow_workers.py`, `cancel.py`, `op_stop.py` | dispatch, lanes, warm workers and their workflow helpers, cancel, and an op's cooperative stop |
| `run_pending.py`, `run_jobs.py`, `patch_wait.py` | pending runs |
| `recompile*.py`, `phased.py`, `buildmemo.py` | builds |
| `run/`, `phase_a_runs.py` | `sassrun` and `trace` execution, and a phase-A run's record, held until its build's verify lands |
| `plan_*.py`, `launch_spec.py`, `launch_preview.py`, `readback_preview.py` | launch plans, and what the next run saves in its `.h5` |
| `run/launch_args.py` | the arguments, inputs and plan layers of a launch, shared by run, SASS trace, ktime, profile and trace; a check meant for every launch goes here, and `_RULES` says where a verb differs |
| `patches.py`, `textedit.py`, `textedit_vsass.py`, `inline_sass_*.py`, `kbox_resched.py` | SASS edits and the patch graph |
| `ktime_*.py`, `sasstrace_ops.py`, `profile_ops.py`, `profile_read_ops.py`, `bank_ops.py`, `pipe_ops.py` | capture and analysis ops over the engines |
| `exptree.py`, `checkout_ops.py`, `history_ops.py`, `store_ops.py`, `drafts.py`, `undo_list.py`, `bookmarks.py`, `reset_ops.py`, `retention.py`, `agent_copy.py` | history, checkout, bookmarks (shared ones too) and reset to one, version retention (the op; its engine is `lineinfo_split/retention.py`), and an agent's private copy |
| `project_ops.py`, `project2*.py`, `catalog_ops.py`, `subjects.py` | projects (`project@1` and `project@2`) and the catalog ([CATALOG.md](CATALOG.md)) |
| `principal.py`, `status.py`, `stage_ledger.py`, `calllog.py`, `activity.py` | who is calling, `/api/status`, the stage ledger, the call log, and what agents run for their person's page |
| `people.py`, `personal_backend.py`, `usage.py`, `personal_upkeep.py`, `people_ops.py` | personal retention: fixed-root backend processes, their lifetime and data limit, the upkeep that deletes results past `results_hours` (24), and the admin's `workspaces` op |
| `tool_roots.py` | what a confined tool (the tool sandbox or a personal backend) may read |
| `mcp_binding.py`, `mcp_pages.py`, `mcp_brief.py`, `mcp_help.py`, `mcp_versions.py` | the `/mcp` endpoint |
| `sass_pane_ops.py`, `sbqueue_ops.py` | the SASS pane's analyses (B in flight, the range readout's row shares and the scoreboard focus) and the scheduler's in-order queues behind the focus; the serve owns them and the page keeps no copy ([WEBUI_MAP.md](WEBUI_MAP.md)), and `pipe_ops.py` sends the bank cells as `bcy` |
| `page_surface.py` | what a public serve's page may ask (`PAGE_OPS`, `PAGE_KEYS`, `CONFINED`); everything else is refused before any lane |

## ktime guide

ktime times where each warp waits, for how long and on which producer. It takes clock stamps at points
(scoreboard and mbarrier waits, barriers, marks, `__sass__` blocks and loops) in rebuilt shard cubins. The code
cites the design decisions of the ktime plan by D-number.

### What it is

- `ktime/` is the engine. `driver/` turns a cubin into instrumented shards with no GPU, and `runner.py` runs
  them. The top-level `lineinfo_split/ktime_*.py` modules read a stored capture (the `ktime-*` verbs and the
  UI's activity view).
- `model.py` is the one vocabulary every stage shares (`KTIME_ARCHES`, `CAPTURE_MODES` and `KtimeError`).
- The capture modes (`capture_mode`) are these:
  - `detailed` (the default): stamps live in registers until an exit epilogue stores them (D3, D5).
  - `lifetime`: one 16-byte record per warp.
  - `hang`: every stamp is stored at once, so a hung kernel leaves a timeline (D15, `hang/`).
  - `probe`: `__mark__("name")` source events (D16).
  - `direct`: each stamp is stored when it is taken (D17), on `sm_100a`, `sm_103a` and `sm_120a`.
  - `counters`: the lifetime record plus, per warp, a sum and a count of (post minus pre) cycles at each
    bracket, SASS block and mbarrier wait, kept in shared memory (D22, `counters.py`).

  There is also the dual-copy direct capture (D18, `dual*.py`). Direct capture's dead-register query
  (`regsite.dead_at`, `regsite.site_busy`) and the STL/LDL spill (D19, `regsite/spill.py`) live in
  `../regsite/`, because SASS trace shares them.

### How it works

```
cubin + function
  plan.function_facts (rows, CFG of record, loops; D2) -> points.discover_points (ranked; D2)
  -> select (which points, which warps; D5/D6/D12/D13) -> preflight + blockers (refuse early)
  driver/planner.plan_instrumentation: register trials (regplan, reghome, trial; D3/D7),
     shard plan (shard, driver/shardplan; D6)                      -> a plan, no binaries
  driver/builder.build_instrumented: emit (emit*.py, epilogue; D4/D5) -> cuda-edit param
     append -> kernelbox workflow batch (dump, edit, sass_sched fill, apply, oracle gate;
     driver/workflow.workflow_batch) -> identity gate (driver/gates.identity_gate; D7)
     -> degrade loop when the scheduler refuses a shard (degrade.py: drop stamps, D7.1;
        a NOP for a fast wait between two kernel rows, D7.3)
  runner.run_build: base + every shard in ONE KernelBox dispatch (kbox_client), output gate
     (output_gate.py: instrumented outputs == base outputs)
  merge.merge_shards (D6/D11) -> report.assemble -> ktime@1 (summary = the agent's answer)
```

- The callers are `cli_capture.cmd_ktime` (the CLI), `serve/ktime_ops.py:_ktime_impl` (`/api/ktime` and MCP
  `ktime`) and `check.py:_run_check` (`ktime_check`: every blocker at once, with no GPU). `sasstrace/` reuses
  the driver's planner, emit and refusal machinery.
- Trust (D7) rests on the identity gate (invariant 1) and the output gate (invariant 3). `waits.py` strips
  the waits that the scheduler's fill added to the kernel's own rows, and moves a wait that a kernel row still
  needs onto ktime's row in front of it. Anything else is a named refusal (D13), never a guess.
- Builds are memoized on disk as plain data (`memo.py`, `<workdir>/.ktime_memo`: a JSON manifest and a raw
  cubin blob, `plaindata.py`), keyed on the cubin, the symbol, the planning inputs and KernelBox's
  `workflow_pool.identity_key`. A serve operation keeps the memo and its attempt records under its kernel's
  local memo owner instead, so deleting that kernel erases those derived cubins too.

### Entry points

- `lineinfo-split ktime <src.cu|cubin> ...` (`--plan-file`; `--plan-only` plans with no GPU), then
  `ktime-report`, `ktime-get`, `ktime-db` or `ktime-sql` on the stored `<kernel>.ktime.json` or a run id
  ([HEADLESS.md](HEADLESS.md), "Reading a ktime capture").
- The serve ops are `ktime`, `ktime_check`, `ktime_get`, `ktime_report`, `ktime_query`, `ktime_marks` and
  `ktime_diff` (`serve/ktime_*.py`).
- In process: `ktime.driver.plan_instrumentation`, `build_instrumented` and `ktime.runner.run_build`. Other
  units use the CLI (KernelBox's `kernelbox.ktime(...)`).

### Where to start a task

| Task | Start at |
|---|---|
| Change which points exist or how they rank | `points.py`, `classes.py`, `select.py` (D2, D5, D12) |
| Change register planning | `regplan.py`, `reghome.py`, `driver/trial.py`, `driver/regsearch.py`, `liveness.py` (D3, D7) |
| Change emitted rows | `emit.py`, `emit_exit.py`, `emit_law.py`, `emit_loops.py`, `epilogue.py`, `spell.py` (D4, D5, D8, D14) |
| Change a refusal or its words | `blockers.py`, `preflight.py`, `refusal_text.py`, `warning_codes.py` (D13, D11) |
| Change the report or the document | `report*.py`, `merge.py`, `timebase.py`, `wire.py` (D10, D11), and the UI's twin `webui/ktimeline.js` |
| Change a capture mode | `direct*.py`, `dual*.py`, `hang/`, `probe*.py`, `lifetime.py`, `counters.py` (D15 to D18, D22), and `../regsite/` (direct mode's dead registers and the D19 spill) |
| Change the shard build or the memo | `driver/builder.py`, `driver/workflow.py`, `memo.py` |
| Change a reader | `lineinfo_split/ktime_digest.py`, `lineinfo_split/ktime_db.py` (with `lineinfo_split/ktime_sqlguard.py`) and `lineinfo_split/ktime_activity.py` |

### Invariants

1. **Keep the user's instructions.** The identity gate (D7 gate 2, `verify.py:_check_ctrl`) proves that the
   function equals the original apart from the declared insertions. Inserted rows take their control words
   from `sass_sched`, plus any wait that `waits.py` moves onto them. A user row's control word may change
   only by a declared stall change, wait bits removed (or gained within the scheduler's own baseline drift),
   yield going from 0 to 1 on a bracket waiter, or a read barrier on one of the last stores. The one other
   change is a reuse clear: where a row of ours must sit inside a reuse window, `emit.py:_clear_reuse` clears
   the flags of the rows that open it, and `verify.py:_check_reuse_clear` checks that each such word lost
   only those bits.
2. **The default capture touches no memory until the exit epilogue.** `loops: "immediate"` (D8, a ring in
   ktime's buffer) and `"ring"` (D14, a shared-memory ring) store loop firings mid-kernel, and `direct`,
   `hang` and `probe` store every stamp mid-kernel, into their own buffer.
3. **Never loosen the output gate.** With no `tol` the gate (D7 gate 4) is bit-exact, and `ktime_compare`
   indices narrow it. What the gate could not compare is a warning, and a hang capture runs no base, so it
   has no gate.
4. **Name and code every refusal** (D13), and give every warning a stable code in `warning_codes.py`
   (`warning_codes.code_warning` assigns it).
5. **Keep every driver class's `__module__` as `lineinfo_split.ktime.driver`**, because the memo's records
   name classes by module. `driver/__init__.py` sets it.
6. **A selection field may only narrow or pin the default ranking**, so the default selection changes
   nothing. The ranking and its narrowing live in `select.py`.

### Pitfalls

- Moving or renaming a driver class silently invalidates or breaks the memo's records (invariant 5), and
  `KSCOPE_KTIME_MEMO=0` debugs a stale result.
- `memo.py:BUILD_ENV`, `memo.py:NOT_BUILD_ENV` and `memo.py:_module_switches` are the one list of the knobs
  outside the request that a build reads, so check them before you trust a reproduction.
- For a whole-run latency distribution of chosen memory ops on an inline-SASS kernel, use
  `capture_mode: "direct"`, `loops: "immediate"`, `log_k: 4096`, a `log_overflow` cap or ring, and
  `points: {kinds: ["sb_wait"], force: [<PCs of the rows that wait>], opcodes: ["NOMATCH"]}`. An opcode
  filter over-selects, and too many points fall back to `last` for lack of free uniform registers or hit the
  eight-row identity gate. Known limits: a reader right after a branch label keeps no wait (put a NOP after
  the label), `immediate` in detailed mode keeps only the last 16 firings, and `latency: total` counts only
  in `ring`. Compute statistics with one aggregate `ktime_query` per point (avg, avg(w*w), pctl) rather than
  paging raw stamps.

### Data and environment overrides

- The KernelScope section's overrides apply, and the scheduler bundle (`SASS_SCHED_DATA`) loads lazily.
- Caches: the shard-build memo (see "How it works"); the pristine cache
  `$XDG_CACHE_HOME/kernelscope/ktime-pristine` (the scheduler's facts about the unmodified cubin), which a
  serve keeps with the attempt memo in `<workdir>/.serve-memos/<kernel>/`, outside the kernel's own directory
  (`product_cache.py:pickle_memo_dir`); and the `ktime-db` SQLite files.
- Outputs: `<out>/<kernel>.ktime.json` (and `.ktime-plan.json` for a plan-only run). Serve runs keep theirs
  under the data dir.

### Directory map

| Module | What |
|---|---|
| `model.py`, `facts.py`, `plan.py`, `points.py`, `classes.py`, `select.py`, `shard.py` | the vocabulary, function facts, point discovery and selection, and sharding |
| `liveness.py`, `regplan.py`, `reghome.py`, `regcount.py`, `maxnreg.py`, `reuse.py` | registers |
| `emit.py`, `emit_exit.py`, `emit_law.py`, `emit_loops.py`, `epilogue.py`, `spell.py`, `waits.py` | emitted rows |
| `preflight.py`, `blockers.py`, `check.py`, `degrade.py`, `pristine*.py`, `verify.py`, `output_gate.py` | early checks, refusals and gates |
| `driver/` | `planner`, `builder`, `trial`, `regsearch`, `shardplan`, `workflow`, `gates`, `cubin_io`, `records`, `sizelaw`, `smemring`, `loopmodes` |
| `runner.py`, `merge.py`, `timebase.py`, `report*.py`, `wire.py`, `attribute.py`, `where.py` | run, merge and report |
| `direct*.py`, `dual*.py`, `dualcopy.py`, `hang/`, `probe*.py`, `lifetime.py`, `counters.py` | capture modes |
| `memo.py`, `plaindata.py`, `membound.py`, `gpu_state.py`, `boundary.py`, `warning_codes.py`, `refusal_text.py` | the memo and its plain-data format, cost bounds, GPU state, phases and words |
