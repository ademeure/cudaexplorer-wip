# KernelBox internals

The detail behind [AGENTS.md](../AGENTS.md): how the two processes talk, what
each cache keys on, and a few SASS-workflow mechanics. Paths are relative to
`studio/kernelbox/` unless they start with `studio/` or `core/`. The CUDA toolchain pin
(which NVRTC compiles your kernels, and why load order matters) has its own
doc, [CUDA_TOOLCHAIN.md](CUDA_TOOLCHAIN.md).

## Building the C side

KernelBox needs the CUDA toolkit (`nvcc` on `PATH` or `CUDA_HOME` set). The C
code compiles with GCC against `-lcuda -lnvrtc`. `make check-c` is a local
convenience gate: on Linux with real CUDA headers it runs `gcc -fsyntax-only`
over the C sources; without them it skips with a clear message and never uses
fake headers. On macOS `make setup` installs only the Python/MCP side (Mode C),
and `sudo make install` fails fast with a pointer to it.

## Two processes

1. **Python** (`python/kernelbox/`) compiles kernels, manages GPU memory
   through VMM, and runs tests and hot reload.
2. **The C worker** (`tools/kbox_worker_daemon.c` and `src/worker/`) is a private per-session
   process. It receives compiled cubins and launches kernels.

They talk over a Unix domain socket with the binary protocol in
`tools/kbox_protocol.h`. `worker_config_t` (104 bytes, packed as `<24IQ` in
Python) is the wire format. A layout change updates both `kbox_protocol.h`
and `_worker_proto.py:_WORKER_CONFIG_FMT` and bumps `WORKER_PROTOCOL_VERSION`,
which is checked per connection. All Python-side packing goes through
`_worker_proto.py:_pack_worker_cfg`; never hand-roll a positional `struct.pack`
blob.

GPU buffers are shared zero-copy through CUDA VMM: Python exports file
descriptors for its memory chunks, and the worker imports and maps them by
`SCM_RIGHTS` fd passing over the socket.

Python fills the input arena with `vmm.memcpy_dtod` (`cuMemcpyDtoD`). A
device-to-device copy returns before its bytes land, and the worker's
kernel runs in another process and context, so no stream orders the two.
Every batch of copies, and the arena zero-fill at allocation, therefore
ends with `vmm.wait_null_stream()` before the next worker request. On a
B300 the copy ran at about 3 TB/s in the parent's context and
time-shared the GPU with the worker's context. Without the wait, once the
input copies outlasted a time slice, the worker's kernel ran first and read
the previous launch's bytes: 24 of 24 launches at 8 GiB (about 2.7 ms of
copying), 0 of 45 at 6 GiB and below. A busier GPU could reorder them at
any size.

Freeing an arena is the same race the other way round. `_worker_spawn._free_arenas`
first drains the parent's context (`cuCtxSynchronize` on the caller's
context, bound if the thread had none, with a 60 s deadline). If the drain
fails, it unmaps nothing: the arenas stay mapped, the reason is logged, and
the session that owned them refuses any further request. A later teardown
whose drain succeeds frees them (`_worker_spawn._LEAKED`). On an RTX PRO 6000 a teardown once unmapped arenas under a refused item's queued copies; CUDA error
700 then failed every later item in the shared context until a restart. A
leak is bounded; a fault is not. Worker-side mappings follow the same rule.
The worker answers RELEASE with success only when both its streams are idle
(a 5 s bounded poll, the background stream included) and every mapping was
detached. Otherwise the parent kills it and waits at most 10 s for it to
exit before freeing anything. A worker that outlives the kill, like a pooled
one that refuses to die, keeps its memory until it exits.

A buffer placed on `side0`, `side1`, or `any` packs linearly with 256-byte alignment into
dedicated per-side input and output slab arenas (only the needed subset of the four optional side
slots alongside unplaced input and output, for six total slots in `BIND_LAYOUT`). Clean, zeroed
VMM handles return to a parent-owned handle pool (`python/kernelbox/_arena_pool.py`) across
single-use workers. Reserve workers boot with unplaced arenas only and activate sticky high-water side
pre-warming after a placed checkout (or a batch `expect` hint) on two-die GPUs, while a 2-arena
session incrementally attaches missing side slots with `WORKER_FLAG_ARENA_APPEND` or replaces only
outgrown side slots with `WORKER_FLAG_ARENA_REPLACE` without remapping its unplaced arenas or
fitting side slots.
A slab enters that pool only when a worker pool's reaper has confirmed that the daemon that
mapped it, not a sanitizer or profiler wrapping it, is dead (`_discard_ready_handle`), because
the next worker gets it without another zeroing; every other free returns it to the driver.
A pooled session's `close()` hands its arenas to that reaper on the retired worker's handle,
unless the session kept them across a worker switch: an earlier worker may map them too, so
they go back to the driver then.
Only `stripe` placement keeps per-buffer `LocalBuffer` allocations outside the arenas: the
parent makes the chunks with `cuMemCreate` on each CUDA locality domain (`python/kernelbox/locality.py`),
reads each chunk's domain back from the driver, and sends the chunks' fds with BIND_LAYOUT
(the fd table). The worker maps them back to back. On several GPUs a striped
buffer holds one copy per GPU on that GPU's own domain, and the worker maps
GPU i's copy one 2^40-byte stride per GPU past GPU 0's, readable and writable by every GPU,
as it maps the arenas (`mgpu_place` in `src/multigpu.c`). Placement needs the CUDA driver's
locality API and refuses by name where the driver lacks it (`kbox_help('place')`).

## Key source files

- `python/kernelbox/dev.py`: `KernelSession`, the NVRTC pipeline, IPC
  marshalling, the cubin cache, Triton support, TMA descriptors. Its mixins
  live in `_session_*.py` (bench, layout, io, requests, compile, worker);
  the worker protocol, process and pool in `_worker_proto.py`,
  `_worker_spawn.py` and `_worker_pool.py`.
- `python/kernelbox/iterate.py`: watch mode (inotify on Linux), verification,
  benchmarking and CUDA crash recovery; `_iter_runtime.py` loads a test file
  and resolves its contract (`IterRuntime`); `_inline_sass_prestep.py` is the
  inline-SASS pre-step. A source holding a `__sass__(` token is built by the KernelScope
  CLI `lineinfo-split inline-sass` as a subprocess, not by NVRTC. Opt out with
  `KBOX_INLINE_SASS=0` or `watch_file(inline_sass=False)`. The CLI resolves
  as `KSCOPE_INLINE_SASS_CLI`, then `KSCOPE_SRC`, then `PATH`, then the monorepo sibling; it
  fails closed and never falls back to NVRTC.
- `python/kernelbox/h5.py` (`TensorDict`, HDF5 and PyTorch files, suites) and
  `data_spec.py` (`randn`, `zeros`, `seq`, `const:V`, `rand:A:B`, ...).
- `python/kernelbox/vmm.py`: parent-side arena allocation and mapping
  (`_map_handle` with rollback, dtod copy); the worker side is `src/vmm.c`.
- `python/kernelbox/backends.py`: `LocalGPU` and `ModalGPU`, and
  `run_cubin_batch` on both (the boundary dispatch).
- `python/kernelbox/one_off_run.py`: the `run_cubin@1` evaluator. Raw-cubin
  and plan execution with spec or raw (zlib) inputs, seedable outputs,
  expected-plus-tolerance compare (integer-exact and non-finite-aware),
  `count_prefixed` append-buffer read-back, decompression-bomb and
  output-byte caps, and a cubin-arch precheck. Served by
  `OneOffGpuEvaluator.run_batch` in `python/kernelbox/modal_sandbox.py`. It keeps the entry points and the grouped
  executor; the parts live in `_run_*.py` (buffers, returns, gpu, repeat,
  bench_spec, bench, launch).
- `studio/kerneltools/python/kerneltools/gpu_catalog.py` with `data/gpu_catalog.json`: the GPU,
  arch and price catalog (L4/sm_89 default). The standard-tier `gpu_type`
  policy is `KBOX_MCP_OPEN_GPU_TYPES` (fail-closed; the deploy sets it).
- `studio/kerneltools/python/kerneltools/sassedit/`: the SASS-edit project workflow over cubins,
  fatbins and host binaries (guarded JSONL and recipe edits,
  assemble/apply/redump byte-verify).
- `python/kernelbox/mcp/`: the MCP server package; see
  [MCP_ARCHITECTURE.md](../MCP_ARCHITECTURE.md).
- `tools/kbox.c` dispatches `kbox <verb>`: it runs each verb as
  `python -m <module>` with the source tree's `core`, `kerneltools` and
  `kernelbox` packages first on the path, and a bare `kbox FILE` runs
  `kernelbox.iterate_cli`.

## Caches

- **Python side:** an LRU of compiled cubins by MD5 (128 entries).
- **Worker side:** cubins by FNV-1a hash (64 entries), so a repeated run does
  not reload. The driver reads an image by the offsets inside it, so the
  worker first checks that they lie inside the bytes it received
  (`image_fits` in `src/worker/worker_cache.c`). An ELF must be 64-bit
  little-endian and have a section table. Its section table, program header
  table, section-name table and every segment must lie inside the image, as
  must every section except a NOBITS one, whose size is memory and not file
  bytes, and every section's name offset must lie inside the section-name
  table. The ELF extended forms (an `e_phnum` or `e_shstrndx` of 0xffff, or
  an `e_shnum` of 0 with a section table) are refused. In a fatbin, every
  entry's header and payload must lie inside it, the size at entry offset
  0x10 must fit its slot, and an uncompressed ELF entry gets the ELF check
  inside its slot, while a compressed entry's content is not checked. A
  fatbin wrapper and an old-style fat binary, which name their parts by
  address, never load. Indices and offsets inside sections other than the
  section names (symbols, relocations, `.nv.info` records) are not checked.
  Anything else is PTX text. A refused image is logged as
  `[worker] refused an image of N bytes: <reason>` and answered as a load
  failure.
- **NVRTC disk cache, on by default** at `~/.cache/kernelbox/nvrtc` (read per
  call in `python/kernelbox/nvrtc.py`). `KBOX_NVRTC_DISK_CACHE=<dir>` moves
  it, for example to a validation volume for batch runs; `0` or `off`
  disables it. The math switches are part of the option list in the key, so a fast and
  an IEEE build never share an entry; the Modal cubin cache key adds their hash. An entry is the `_compile_to_cubin` 2-tuple
  `(binary, is_cubin)` as an `rsi_core.identity.Store` entry, keyed on
  `nvrtc._request_key` and held to the compile's read set. Test caches warm,
  not only cold: a wrong payload shape breaks consumers on the first warm hit.
- **SASS workflow provenance, on by default** at
  `~/.cache/kernelbox/provenance-v1.json` (`KBOX_DEPCAPS_CACHE=<path>` moves
  it, `0` disables it, `KBOX_DEPCAPS_TTL=<seconds>` changes the 600 s TTL).
  Each workflow process writes a dependency-capability report into the
  workflow lock, which costs two `git` calls per repository and the tool
  files' hashes. The report records each repository's root and HEAD, the git
  facts the lock's checks compare. `kbox sass locate` asks git for the
  branch, upstream, ahead and behind counts, `origin/main` and dirty state
  when it prints them, so a new `qrc_workflow.json` and `session-info --json`
  no longer show them. The report does not run the RET.REL/RET.ABS probe:
  `kbox sass locate` and `session-info` add its answer and print its
  `ret_rel_abs_selector` and `ret_rel_abs_reason` as before, but a new
  `qrc_workflow.json` no longer holds those two fields. The answer is kept
  as the report used to keep it: a process keeps it, a failure too, in the
  report's slot while the session's stamp holds. A passing answer goes into
  the report's own disk entry, so it expires and is evicted with the report,
  and under the probe's own key for an hour into
  `provenance-v1.ret-probe.json` beside the reports. Only `locate` and
  `session-info` add it; a dump never probes.
  The cache serves the same bytes back while its key is unchanged. The key
  holds the cuda-edit and schema files (path, size, mtime, content sha256),
  the solver code sha256, every binary the RET.REL/RET.ABS probe can run
  (path, device, inode, size, mtime, ctime; a missing one keys as
  missing): each nvdisasm it can reach (`$NVDISASM`, `PATH`, `$CUDA_HOME/bin`,
  `/usr/local/cuda/bin`, `$NVFS_REAL_NVDISASM`), `sass serve`, and the
  assembler oracle's `sass` and `seed-gen` (`$SYNTH_SASS_BIN`,
  `$SYNTH_RUST_PROBE_BIN`, else under `$SYNTH_ROOT` or the sass-isa root),
  and, per repository, the worktree's HEAD text, the values of the ref
  it names, that branch's upstream and `origin/main`. That covers a commit, a
  checkout, a fetch and a rebuilt tool. The report holds no working-tree
  state, so the TTL only bounds an entry's age. A report is stored only when the walk-up and `git`
  agree on which repositories exist, and a `GIT_DIR`, `GIT_WORK_TREE` or
  `GIT_COMMON_DIR` in the environment switches the cache off, so it is never
  keyed wrong. Within one process the session keeps one report per SM
  nvdisasm runs at, because the verbs read it at two: a dump with no
  material SM, apply-project's redump lock at the cubin's. It reuses each only while everything the key holds still
  holds: the git refs its stamp records (the report itself records only
  each repository's root and HEAD), and the other inputs by stat
  (the files' device, inode, size, mtime and ctime, and the probe's env,
  SM and binaries). A report goes into its SM's slot together with the
  stamp it was read under, so no reader, not even a concurrent one, pairs
  a report with another SM's stamp. Under
  `GIT_DIR`, `GIT_WORK_TREE` or `GIT_COMMON_DIR` the session reads both
  reports again on every call, as it keeps them off the disk.

## How the oracle gate skips a run

The SASS editor's writes go through `cuda-edit` and then the oracle gate. Module names here are files
in `studio/kerneltools/python/kerneltools/sassedit/`, and the test path is relative to `studio/kerneltools/`.
Bytes this session's gate accepted pass at once, and so do bytes that differ from them only inside
.text words, unless a changed word is relocated, named by its kernel's .nv.info or PC-relative
(`ctrl_delta.py:_named`), since the whole pass reads that context and word mode cannot
(`ctrl_delta.py:accepts`). Such an instruction variant is judged by word mode's readings of its
changed words, from the door's store or from a word-mode call on a fork-server decoder already up
(`rsi_core.nvdisasm.words_once`, which takes a free nvdisasm slot or none), none after a call that
gave no answer, and not when the door holds the variant's listing. Other gates ask the door for the
whole-cubin pass, which answers without a run when it holds that listing. On a miss, bytes that
differ from accepted ones only in scheduling bits, in at most `ctrl_delta.py:_PAIRS_MAX` words, with
word-mode readings in the door's store that show each changed word alike, have the listing rendered
from the accepted bytes' listing instead of run (`ctrl_delta.py:judge`, the door's producer), and
the door stores it as main's gate stored its run. The gate's answer stands only under the nvdisasm
binary in use before and after it, as the door reads it (`rsi_core.nvdisasm.identity_key`). Anything
else, a refused, unread or stall-0 word included, runs the pass. Bytes accepted either way stay with
the gate for their own variants, except with `NVDISASM_CACHE=0`.

## Running several workflow commands in one process

`sass_workflow batch <plan.json>` runs a list of the same commands in one
process. Each step goes through the same parser, so no step behaves
differently; only the fixed per-process costs are shared (the schema load,
the resident assembler server, the scheduler engine, the provenance report
and the dump replay). The plan is
`{"format": "kbox-sass-workflow-batch-v1", "steps": [{"args": [...], "what": "..."}]}`.
`--report PATH` writes each step's return code, stdout and stderr as JSON, so
a caller can still name the failing phase. A failing step stops the batch
unless the plan sets `"stop_on_error": false`.

## Declared register count

Two places set a kernel's declared register count (`EIATTR_REGCOUNT`, what
the driver allocates at launch). `cuda-edit regcount <in> <kernel> <N> <out>`
(cudaparsers) edits the metadata before a dump, so the dump, the assembler's
register ceiling, the oracle gate and the re-dump all judge the final count;
ktime uses it when its plan grows a kernel to the next multiple of 8.
`apply-project --set-regcount KERNEL=N` stamps the same fields after
`cuda-edit apply`, for a rewrite that learns its count only while it
assembles (`kerneltools.sassedit.reschedule.set_regcount_bytes`). Neither touches the code.
Usable registers are `R0..R(N-3)`; the allocation is `ceil(N / 8) * 8` per
thread, so growing to the next multiple of 8 changes no occupancy (measured
on B200).

## Error recovery

A worker timeout (0.75 s by default, `KBOX_KERNEL_TIMEOUT_S`) kills and
respawns the daemon. A CUDA crash (device-side assert, illegal address)
restarts the process. Input tensors are snapshotted and restored by default
(`restore_inputs=True`) so one iteration cannot corrupt the next.

## Submit-time checks

A run_cubin item can wait minutes in the GPU queue. A refusal that depends
only on the request must come before that wait, so `mcp/validate.py`
(`validate_run_cubin_item`, used by run_cubin, run_cubin_batch and
submit_cubin_batch) calls the worker's own request-only checks, torch-free,
with the item's label (`items[0]...`):

- `launch_plan.validate_plan` (the plan);
- `one_off_run._normalize_outputs` (output cap, `return` mode, layout and
  sizes, `place`, an `expected` that is not an object, a recipe's `elem`);
- `one_off_eval.check_input_spec` (input dtype, shape per dimension, the
  2 GiB per-input cap, distribution, and the finite `low` < `high` of
  `rand`/`uniform`/`randint`, with `lo`/`hi` refused) and the 32-input cap;
- `one_off_run.check_kernel_source_func_names` (one name per source of a
  list, 1..16 distinct names for one source);
- `check_elem` (in `kerneltools.run_echoes`, re-exported by `seed_patterns`), through
  `_normalize_outputs`;
- `one_off_run._refuse_bench_with_globals` (a benchmark over a step with
  `globals` ops or `background`).

The worker keeps every check (defence in depth), so both sides say the same
words. A recipe's `elem` takes the short name (`f32`) or the output-spec
spelling of the same element (`float32`, `bfloat16`, `int32`, ...); both
expand to the same bytes. `bool` is an output-spec type but not a recipe
elem (a bool output is seeded as `u8`). The router forwards the short name
(`one_off_run.short_elem_outputs`), because the GPU workers are redeployed
apart from the router and one built before the long spellings refuses them.

Two kinds of checks still run on the worker only:

- Checks that need the GPU host or the resolved run: staged files on the
  volume (existence, realpath), cubin arch and compile errors, func_names
  missing from the compiled entries, sizes that depend on spec expressions
  or plan variables (the volume-return blob cap, and the aggregate output
  bytes of outputs whose count is an expression), and decoded inline blob
  sizes. The router checks the aggregate output bytes of literal counts and
  each literal count's rail at submit (`mcp/validate.py`, `_spec_bytes.py`).
- Request-only checks not moved yet: the rest of the output spec string
  parse (`_spec_parse` imports torch), a recipe's keys, pattern name, count and
  per-pattern params, raw or file inputs with stray synthesis keys,
  non-numeric `mean`/`std`/`atol`/`rtol`, file path
  syntax, the repeat preflight, and page-side clearing steps. Several of
  these refuse only after the plan ran (an `expected` recipe's pattern or
  keys, `float(atol)`), so the outputs are lost. Moving the recipe key and
  pattern check into `_check_output_recipes` is the cheap next step.

## What an iteration costs

Each `kbox iterate --once` spawn repays about 1.8 s of Python and torch
imports for about 58 ms of GPU work (measured on a warm NVRTC disk cache;
without it, add about 290 ms of compile). For repeated iterations, agents
included, drive a long-lived loop instead: watch mode (a steady-state reload
re-runs in under 1 ms) or a persistent `KernelSession`. Keep `--once` for real
one-shots.
