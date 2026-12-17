# Multi-file CUDA projects

CUDA Explorer works on real multi-file CUDA C++ projects, not only on single
kernels in single files. A project holds several `.cu` files and their
headers, and each compilation target builds to its own cubin. The proof
workload is llm.c, imported whole under `studio/kernelscope/examples/llmc/`:

- `studio/kernelscope/examples/llmc/train/` is one target, `train_gpt2.cu` with its 21-header
  include closure: 25 `__global__` kernels across 9 headers, mostly bf16 C++
  templates.
- `studio/kernelscope/examples/llmc/dev_cuda/` is 22 independent `dev/cuda` translation units
  that share `common.h`, so kernel spellings collide across targets by design.

`studio/kernelscope/examples/llmc/demo.sh` installs both projects into a serve, with six kernels
already bound to recorded GPT-2 activations (`studio/kernelscope/examples/llmc/data/`).
`studio/kernelscope/examples/nanochat/` is a second project of the same kind: weightless RMSNorm,
half-split rotary and relu² on captured activations. The
[llm.c README](../examples/llmc/README.md) gives the details.

## The project document (`lineinfo-split/project@2`)

The authored project document is the only writable truth. It holds the files,
the targets, a shared vocabulary of dimensions, defaults, and overrides per
entry, and it can be edited raw or visually in the Project pane. A UI override
never changes the defaults, and promote and reload are one click each.
`serve/project2.py` and `serve/project2_store.py` hold the server side, and
`webui/project.js` the pane.

Three kinds of state are kept apart:

- the authored `project.json`, which only a save or a write-back changes
  ([PROJECT_WRITE_BACK.md](PROJECT_WRITE_BACK.md) says how a Source-pane edit
  reaches it);
- the derived `project-index@1`, a catalog of entries and builds per revision
  that is regenerated, never edited;
- the state of each browser tab.

A durable configuration is keyed by `target_id` plus a source selector (the
qualified name). After a build it binds to the exact mangled symbol. A
selector that stops matching is reported as orphaned and is never silently
bound to another kernel. The id `target::symbol` is derived and lives only at
runtime.

Each target builds as an ordinary live artifact named `<project>__<target>`,
through the same machinery as `/api/recompile`, so every other surface (the
SASS panes, patches, `sassrun`, versions) works on it unchanged.

The project operations are `project_save`, `project_load`, `project_meta`,
`project_delete`, `project_build` (and `project_build_upgrade`, the second
phase of a phased build), `project_entries`, `project_run` and
`project_trace`.

## Finding and binding kernels

- `entries.py` enumerates only `__global__` functions from the AST (the CUDA
  shim marks them with its own `__lis_global__` annotation), reads the cubin's
  entry catalog, parses demangled signatures, and resolves a source name to a
  symbol, refusing when the name is ambiguous.
- `abi.py` is the one general binding. It derives each argument's type and
  direction from the demangled or canonical signature (bf16, half, every
  integer width, vector types, and `const T*` as an input), and sizes and
  named scalars from the shared dimension vocabulary. Dimension expressions
  are evaluated by a closed evaluator (`ceil_div`, `min`, `max`), never by
  `eval`. A JSON override per kernel is only for the hard cases that are
  left. With no dimensions, the result is byte-identical to the older
  heuristic.
- The element model covers f16 and bf16 (bf16 rides bit-identical int16
  specs and is widened to exact f32 on readback) and narrow integers at their
  native width, because widening a short scalar would misalign the launch
  parameter buffer.
- `/api/sassrun` takes a function as an exact symbol or an unambiguous
  source name, derives parameters from the demangled signature (templates)
  or the canonical AST types (`extern "C"`), takes optional `dims`, and its
  replies carry `symbol` and `demangled`.

Every entry must run and trace through this general binding, with no
hand-written spec per kernel.

## Real data

Each entry can bind each buffer to an H5 dataset, zeros, random normals or a
constant (`input.per_buffer`), and both run and trace honour it.
`studio/kernelscope/examples/llmc/capture_kqv.py` captures GPT-2 124M activations (the attention
`c_attn` and the pre-GELU `c_fc` outputs of layers 2 and 10, plus a random
baseline). H5 seeds resolve through the H5 reader's self-containment gates (no
external links, external storage or virtual datasets, and a size check before
anything is read), and each buffer's `seed_sha256` and the dynamic shared
memory size enter the trace's `deterministic-input@2` comparison identity.

## Tracing a project target

A project trace runs on a copy of the target's tree. Argument derivation goes
through the same `finalize_args` hook that `/api/sassrun` uses, so there is
one place that derives arguments. Dynamic shared memory is passed through, and
the device cap records only the first K firings of each probe per warp and
says in the trace that it cut. A
symbol-pinned derivation is validated before the compile. The trace compile
drops `-lineinfo`, because probe ids map on the host and the debug sections
tripled the llm.c cubin past the transport limit.

The splitter never hoists the result of a `__builtin_*` call into a value
temp and never wraps it in a probe, because cicc keeps the argument's pointer
type for `__builtin_assume_aligned`, and hoisting or wrapping it made
ill-typed NVVM IR.

## The Project pane

The Project pane is the front door for a project:

- A row click opens the kernel in every pane, building it first when it is
  unbuilt or stale, guarded so that a project switch during the build does
  not open the wrong kernel. Each row also has Open, Run and CUDA trace
  buttons, and the server resolves qualified names.
- The pane shows the kernel list, the settings editor, or both side by side,
  and the saved split ratio applies only to both. Files and targets are
  managed in their own dialog ("Manage files & targets"). Sticky target
  headers carry the build status, so compiled entry rows show their run
  verdict.
- With no project selected, the pane says "No projects yet" with a New
  project button, or "No project selected" when projects exist, and the
  project actions stay disabled (`NEEDS_PROJECT`).
- A workflow strip (`webui/project_flow.js`) walks pick, build, run, trace,
  waveform, edit SASS, reschedule and A/B. Reschedule waits for an applied
  patch, and A/B opens its kernel first and maps the artifact's arch to a GPU
  type.
- "Run shown" runs every listed kernel on the GPU one after another and
  prints a sweep log, for a whole-layer or whole-model demo. The filter sets
  its scope, and a deployment without a GPU hides it.
- A target that was never built does not report itself stale, and built or
  stale requires the artifact on disk, so a missing artifact rebuilds rather
  than answering 404.

The illustrated manual is `webui/guide.html`.

## Project targets with inline SASS

A project target is one translation unit, and every inline-SASS surface treats
it that way:

- The build's inline-SASS pre-pass reads only the target's unit: its main
  `.cu` and the files the preprocessor includes (asked with `nvcc -M` when a
  posted file other than the main one carries a CUDA Explorer token).
  Another target's `__sass__` blocks are not counted, numbered or staged, and
  a syntax error in them does not fail this build. A target without blocks
  has no marker twin, so its parts trace runs. Two targets with blocks in one
  project both patch. An unknown include closure refuses
  `include_closure_unknown`, and a token in an included header still refuses.
- `trace {name, scope: "block"}` works on a target whose blocks are in its
  main `.cu` (also `__trace_diff__` blocks and `__trace__` points). Both twins
  compile in a copy of the target's tree with its include directories. A
  block in an included `.cu` refuses `block_outside_main`.
- A target's reference twin builds with the tree's include directories and
  defines, and a version's build block records them. The twin is part of its
  target, so no list shows it.
- `ktime {capture_mode: "probe"}` compiles with the tree root and include
  directories, so a main file that includes a project header builds its
  probe.
- `project_build` starts a new patch history, even for unchanged sources. Its
  reply says `patch_dropped`, naming the apply it dropped and the
  `inline_sass {name, expect}` call that patches the blocks again.

The Project pane's trace (`project_trace`) is the parts trace, so the block
scope is reached through `trace` on the target's artifact name.

## Known gaps

- "Run shown" issues one `project_run` per kernel. A server-side sweep that
  sends one batch per target would be much faster.
- A target that needs NCCL headers does not build.
