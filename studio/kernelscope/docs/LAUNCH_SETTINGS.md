# The build and launch record

Each kernel has one stored record of how it is built and, per function, how it was last launched:
`<workdir>/<name>/launch_spec.json`. This page describes that record, where it is edited, the compile
settings it holds (fast math, extra nvcc flags, the compiler and CUDA release, forced unrolling) and the
rule by which an op chooses between a request, the launch plan, the record and the defaults.

The launch plan is a separate file about running, not compiling: arguments, grid, block, shared memory
and expected outputs. It never carries nvcc flags. Its contract is [LAUNCH_PLAN.md](LAUNCH_PLAN.md), and
the user tutorial is [Launch a kernel with a plan](../../../docs/LAUNCH_PLAN.md).

## Where do I change compile settings?

There is one place: the Execution pane's `compiler` tab (`webui/compilepane.js`). Settings › Source
pane's `Compiler and CompileIQ` row, the Plan tab's `NVCC:` chip and the Project pane's signpost all open
it. It edits the kernel's build record, the `build` half of `launch_spec.json`. The same pane serves a
scratch kernel and a project target, with one record per target (one translation unit), and
`apply to all N targets` copies the record across a project.

The tab is one card with four parts:

- **Code generation.** The `Fast math --use_fast_math` switch, on by default, and `Max registers`. The
  switch is the record's policy: on is `nvcc_policy: "fast_math"`, and off is `"normal"`.
- **Extra nvcc flags.** The complete ordered argument list, in a monospace field. Quote an argument that
  contains spaces, for example `-I 'directory with spaces'`. Quotes group arguments without shell
  expansion, and repeated arguments stay repeated. `Max registers` edits the last `-maxrregcount=N` in
  this list, and clearing it removes them all.
- **Resolved.** The flags the next build receives, which can be copied: the record's own, or the product
  default when the record has none. The serve adds `-arch` for the header's GPU, `-lineinfo`, the include
  paths and the input and output. Those are named, not spelled out.
- **Build-scope actions:** `apply to all N targets`, `Analyze compile time` and `Verify all functions`.

There is no ftz, div, sqrt or fma select. Such settings are plain nvcc tokens in the extra flags
(`--ftz=true`, `--prec-div=false`, `--prec-sqrt=false`, `--fmad=false`), which the serve sends unchanged.

The pane waits for its record before it enables edits. Saves go one at a time, but the fields stay live
while one is out, and an edit committed meanwhile saves right after it. When a save lands, every field
that still holds what it sent refills from the record, the focused one too (tabbing out of
`Max registers` shows the cap in the flags field), and a field typed in since keeps the typing. A failed
save keeps the edit for correction or retry, and reopening the compiler tab retries a failed record load.

### The compiler and the CUDA release

The `Compiler` select stores `build.compiler` (`auto`, `nvcc` or `nvrtc`) and `build.cuda`, the CUDA
release of the first compile. Its first three options build on the pinned release, as a record without
`cuda` does, and read `CUDA 13.5` (the default, auto), `NVCC 13.5` and `NVRTC 13.5`. The status reply's
`cuda_releases` adds NVCC and NVRTC of every other installed release, newest first (values such as
`nvcc@13.0` and `nvrtc@13.0`). A release the server lacks is listed disabled, with its reason on hover.

Only the first compile uses the picked release. Disassembly, parsing and scheduling stay on the pinned
toolkit, so the build's status line says, for example, `Built with NVCC 13.0, tools 13.5`, and its hover
names both exact builds. Because the default exists on the pinned release only, the serve refuses `cuda`
together with compiler `auto`. The card sends `compiler` and `cuda` together, and only when the choice
changes or the record already holds one. The options come from `KCudaPick` in `compilepane.js`, which the
compiler picker beside Build in a compile-only preview shares ([VISITOR_PREVIEW.md](VISITOR_PREVIEW.md)).
How NVRTC builds work is in [NVRTC_PATH.md](NVRTC_PATH.md).

### CompileIQ

CompileIQ is the tab's second card (`webui/compileiq.js`, `serve/compileiq_ops.py`). It tunes ptxas's
advanced controls for the selected kernel with real GPU timing, on a KernelBox server that offers the
`compileiq_*` tools; [KernelBox's COMPILEIQ.md](../../kernelbox/docs/COMPILEIQ.md) is its guide. It is not
a second settings editor. A campaign freezes the selected version's PTX, its build's ptxas flags and the
kernel's saved launch plan, and a validated winner comes back as a new patch and version of the kernel.
A campaign belongs to the user who started it. The serve records it for them
(`compileiq_campaigns.json` in its workdir), and nobody else can follow, stop, validate or apply it.

### What the compiler tab does not hold

- **The target arch.** The header's default GPU picks it, and only it: a dispatch sends `gpu_type` and
  the server derives `arch` ([KBOX_BOUNDARY.md](KBOX_BOUNDARY.md)). A second picker could only disagree
  with the header.
- **A "writes as" name.** Renaming the artifact a build produces is a dispatch decision, not a compile
  setting. To fork a project variant, clone a target in the Project pane's `files & targets` dialog.
- **The forced-unroll mode.** It is a source rewrite, so it is edited beside the editor it rewrites, in
  the source strip's `#edUnrollSrc` select. The record still carries it, the compiler pane hydrates it,
  and `apply to all N targets` copies it.

The artifact's `unroll1` stamp says what the artifact on screen was built with, while the build record
says what the next build will use. They differ whenever a mode is stored but not yet built, such as after
a sibling's `apply to all N targets` or a save whose recompile failed. The control shows the next build,
so the record wins wherever the compiler pane holds one for that artifact (`app_source.js`
`syncUnroll1`).

## Fast math

Fast math is on unless a kernel opts out. A record that names no policy compiles with the product
default, `--use_fast_math` (`launch_spec.DEFAULT_NVCC_FLAGS`, published as `nvcc_default` by
`/api/launch_spec`), and extra flags alone keep it. The opt-out is the pane's `Fast math` switch turned
off, which stores `nvcc_policy: "normal"` (the older spelling `"default"` also reads as off).
`/api/recompile` reports `launch_from.nvcc_flags: "default"` for such a build.

The switch decides the policy, and extra flags alone never opt a kernel out. If the switch is off but
the extra flags still pass `--use_fast_math`, the flags win: the build gets fast math, and the card says
so under the switch. An explicit precision flag in the extra flags (`--prec-div=true`, say) overrides
the one setting that fast math implies for it, in either order.

Every surface builds with fast math: the serve, the `lineinfo-split` CLI (opt out with `--no-fast-math`)
and KernelBox. Turning it off always takes an explicit action. A request's own `nvcc_flags` get
`--use_fast_math` in front unless they already hold it, spell out all of `--ftz`, `--prec-div` and
`--prec-sqrt`, or carry the opt-out `--no-fast-math`. The opt-out becomes nvcc's defaults spelled out
(`--ftz=false --prec-div=true --prec-sqrt=true`, which give byte-identical cubins), so the stored flags
name their math, and a record turns those spelled-out defaults back into `nvcc_policy: "normal"`. One
precision switch (`--prec-div=true`, `--fmad=false`) is kept and overrides only its own setting. So
`nvcc_flags: []` does not mean IEEE math. The default applies once, where a user's flags enter
(`/api/recompile`, `kernel_new`, `project_build`), and internal rebuilds from stored flags (checkout, the
inline-SASS reference twin) pass them literally. `rsi_core.mathmode` owns the rule (`with_default_math`).

Every build reply names its math as `math: {mode: "fast"|"ieee"|"mixed", flags, opt_out?}`, read from the
flags nvcc got (`launch_spec.math_record`, where explicit switches win over `--use_fast_math` in either
order). A reply whose flags hold `--use_fast_math` also carries `nvcc_note`, one sentence naming where the
flag came from and the way out (`nvcc_flags: ["--no-fast-math"]` on the request, or
`nvcc_policy: "normal"` on the record). An A/B of two builds with different math (compare, sass_diff,
trace_diff, ktime_diff, profile_diff, ref_compare, or a run's compare against a pinned reference) leads its
reply with a `warning` that starts `math mode differs:` (`serve/math_ab.py`). It warns and never refuses.

### Projects

There is no project-level compile layer. A project document's `nvcc_flags` is an install seed: a save
writes it into each target's build record that does not yet speak, and drops it from the stored document.
A stored document that still carries the key is migrated the same way on its first load. A save reply's
`build_seed_kept` names the targets whose record already spoke and kept its value.
`project_build {nvcc_flags}` is the one call that sets a whole tree's flags, the way a Makefile compiles
every `.cu` with one line: it writes them into every target's build record, then builds the target asked
for, and the reply's `build_saved` names the records.

Flags are not part of the project revision, so the project index stamps the flags each build compiled
with, and `_needs_build` (`serve/project2.py`) rebuilds a target whose record resolves to other flags
than its stamp. Without that check, a flags change would leave every target looking fresh while it kept
executing the old binary.

## Forced unrolling

The forced-unroll option (`lineinfo_split/unroll.py`) has five states, stored as `build.unroll`:

| Value | Select label | Effect |
|---|---|---|
| absent or `default` | `auto` | The program's own pragmas decide. |
| `none_all` | `none (all loops)` | Force `#pragma unroll 1` on every loop, rewriting a loop's own pragma in place and keeping the original as a `// was:` comment. |
| `none_soft` | `none (respect pragmas)` | Force `#pragma unroll 1` on loops that carry no pragma of their own. |
| `full_all` | `force (all loops)` | Force a bare `#pragma unroll` on every loop, overriding its own pragma. |
| `full_soft` | `force (respect pragmas)` | Force a bare `#pragma unroll` on loops without a pragma. |

The loops covered are `for`, range-`for`, `while` and `do`. The legacy `unroll1: true` still reads and
writes as `none_all`. The one control is `#edUnrollSrc` on the source strip, always visible.

### Unroll per function, in the source

A function can carry its own unroll mode in a comment:

```cuda
// kernelscope: unroll=none_all
__global__ void rolled(float* x) { ... }

template <int N>
__global__ void hot(float* x)  // kernelscope: unroll=full_soft (the inner loop)
{ ... }
```

- **What it says.** `unroll=` takes the select's modes by their record names (`none_all`, `none_soft`,
  `full_all`, `full_soft`), plus `auto`, which leaves the function's loops to the compiler and keeps the
  comment switched off. Settings are `name=value` words, and free text may follow them. A comment that
  opens with `kernelscope:` but sets nothing and names no option is prose, and does nothing.
- **Where it goes.** On the lines just above a function definition, with only blank lines, comments or
  `[[attribute]]` lines between (a `template <...>` line and an `extern "C"` line belong to the
  definition), or opening anywhere on the definition's head, from its first line to the end of the line
  its body opens on. When several definitions share a line, a comment there sets the last one that starts
  before it, or the next one when the comment opens the line. A comment that opens after code anywhere
  else belongs to that code, so it binds to nothing and is an error. `//`, `///` and `/* */` comments all
  count, a backslash-newline joins lines before the comments are read, as in C++, and a constructor,
  destructor or conversion operator is a function like any other.
- **What it covers.** The loops written in that function's body, a lambda's included, but not a local
  class's methods, which are functions of their own. A `__device__` helper's loops follow the helper's
  own comment, not its callers', because a helper can be shared by kernels with different settings and a
  rewrite of its text gives it only one. So a kernel whose loops sit in helpers puts the comment on them.
  When a function with a setting calls a helper that has loops and no comment, a build note names the
  helper (while the select is on auto). A call the parse cannot resolve, such as a dependent call in a
  template or a function pointer, finds nothing, so a note can be missing, but nothing is ever changed
  through a call. A comment above a macro call sets every `__device__` and `__global__` function the call
  makes. A loop written inside a macro is not in the text the rewrite changes, so the comment leaves it
  alone and a build note counts such loops. Any number of functions may carry a comment, in one file or
  in every file of a tree that the build reads.
- **When it applies.** Only while the select is on auto, which leaves the record's `build.unroll` unset.
  A mode chosen in the select, or sent as `build.unroll`, applies to every device loop and overrides
  every comment. The comments are still checked then, and listed as overridden.
- **Errors.** An unknown option, an unknown mode, a known option with no value, a comment by no function
  definition, one on a host function, and a second setting for one function each stop the build. The build
  answers as a compile failure in nvcc's spelling (`k.cu(12): error: unknown unroll mode 'none-all': ...`,
  code `unroll_directive`), so the editor marks the line. A comment inside an `#if` branch that the
  preprocessor skips is not compiled, so it is ignored, even a malformed one, though one on the `#if`,
  `#else` or `#endif` line itself is read. In a header included more than once, a comment counts when the
  reading that compiles its function compiles it too. A file of the tree that this build does not read is
  not checked. The parse that reads the comments takes the build's defines and the tree's `include_dirs`,
  so it sees the branches and headers the build compiles, but not yet a header the tree includes through
  `..` (which holds for the select's modes too). A frozen replay (checkout's undo, redo and rollback)
  writes the saved text as it is and reads no comment.
- **What shows it.** The build reply's `unroll_source` lists each comment (`function`, `file`, `line`,
  `mode`, `applied`), and the artifact keeps it in `unroll1.source`, with `unroll1.functions` mapping each
  function symbol to its entry. In auto, the source header's control reads `source: none (all loops)` for
  the shown function, and its tip names the comment's line. With a mode chosen, the tip says that the mode
  overrides the comment.
- **Who reads it.** The serve's builds (the page, `propose_version`, `recompile` and project builds),
  through `unroll.py:scan_directives` and `unroll.py:force_unroll_files`. Every compiler reads it as a
  comment, so the file builds unchanged with nvcc, NVRTC and clang. The CLI verbs have no unroll option
  and ignore it too.

A comment is how a tool that reads source, but is not the compiler, is usually told things
(`// clang-format off`, `// NOLINT`), and it is the one form that nvcc, NVRTC and clang all take silently.
When the form was chosen, the alternatives were tried with the CUDA 13.4 compilers and the serve's
libclang:

| Form | nvcc | NVRTC | clang (`-Wall`) |
|---|---|---|---|
| `#pragma kernelscope unroll(none)` | passes it to the host compiler, so `-Xcompiler -Wall,-Werror` fails (`-Werror=unknown-pragmas`) | warning #161-D, unrecognized #pragma | "unknown pragma ignored" |
| `[[kernelscope::unroll("none")]]` | warning #2803-D, attribute namespace unrecognized | warning #2803-D | silent |
| `__attribute__((annotate("...")))` | silent | warning #1097-D, unknown attribute "annotate" | silent |
| `// kernelscope: unroll=none_all` | silent | silent | silent |

A macro from a CUDA Explorer header would make the file depend on that header. The comment's one cost is
that its place binds it, where an attribute would be bound by the grammar, so the placement rule above is
strict and every miss is a build error.

## The record

The record lives in `<workdir>/<name>/launch_spec.json`:

```json
{"schema": "lineinfo-split/launch_spec@2",
 "build": {"nvcc_policy": "fast_math", "extra_flags": [], "unroll": "none_all"},
 "functions": {"<kernel>": {"grid": [4, 4, 1], "block": [16, 16, 1], "smem": 0, "dims": {}, "gpu_type": null}}}
```

`build` is per artifact, because nvcc compiles the translation unit. The launch half is per kernel,
because the shared-memory inheritance it feeds is fail-closed per kernel. The build record is keyed by the
artifact name the build writes: `/api/recompile` resolves its nvcc flags from the record of the name in
its own body, so a build of a renamed or forked artifact reads and writes that artifact's record, not the
one it was forked from. `grid` and `block` are always stored as 3-lists. The wire accepts three spellings
(`4`, `"4,4"`, `[4,4,1]`), and every writer canonicalizes through `validate._dim` before storing.

Reading never requires migration: the bare per-function map and the flat crossval and harness spec both
keep working, and only an explicit edit through the op migrates the file.

### The `/api/launch_spec` op

The op is hermetic. Its wire shape is a flat `{launch, build}` pair for the selected function.

- `{name}` (and `function`) reads.
- `{name, launch: {...}}` and `{name, build: {...}}` merge and store. They are validated exactly like the
  run and recompile request fields they mirror, with the same bounds and the same nvcc flag policy, and
  refusals are passed on verbatim. `extra_flags` go through the nvcc flag policy validator, and the reply
  always carries the resolved final flag list. A write names only the keys it means: `launch` merges
  server-side under the store's own lock, where an absent key leaves a value alone and an explicit `null`
  clears it, so a narrow write cannot lose a concurrent writer's change.
- `{name, clear: true}` resets the whole record. It never parses the file, because it is a locked unlink,
  so it still works on a store that other reads refuse as unreadable. A per-function clear does parse,
  since removing one entry means rewriting the document.
- `{seed: true}` is the migration form of an edit: nulls never clear, and a half that the record already
  speaks for is left alone, decided under the same lock as the write. A seed with nothing left to do
  writes nothing.
- A write validates the merged entry, so a legacy value no reader could use (`grid: "8x8"`) is dropped
  and named in `dropped[]` rather than refused, which would leave the record impossible to fix. The
  caller's own bad value is still refused.

A successful `/api/sassrun` remembers its launch in the record unless the request sends
`remember: false` (the default is `true`). `stored_launch: false` on a request bypasses the record
entirely.

Reading one kernel's entry goes through `launch_spec.entry_for`, never a bare
`functions_view(...).get(fn)`. The flat harness spec keeps its launch at the top level and names its
kernel in `kernel`, so a raw view could hand a kernel that happens to be called `args` the harness's
argument model as its geometry. A store that names the kernel with something that is not an object is
refused rather than read as absent, because a silent fallback to derived defaults under what looks like a
stored launch is the failure this store exists to prevent.

## Which layer wins

Every op resolves each field in the same order:

```
explicit request field  >  launch plan  >  per-target override (projects)  >  launch_spec record  >  derived default
```

Every response names the source of each field in `launch_from`, for example
`{"smem": "launch_spec", "grid": "request"}`. An explicit `null` in the request inherits, and an explicit
`0` wins. How the plan layer resolves is in [LAUNCH_PLAN.md](LAUNCH_PLAN.md) ("The plan layer in the
resolver").

| Op | Layers | Notes |
|---|---|---|
| `/api/sassrun` | request > plan > launch_spec > default | `stored_launch: false` skips the record. |
| `/api/trace` | request > plan > launch_spec > default, per kernel, for grid, block, smem, args and dims | `gpu_type` comes from the request or the default only. The record's remembered `input` fill is not inherited, and the reply says so. |
| `/api/project_run`, `/api/project_trace` | request > plan > entry override > project defaults | A project trace resolves its `gpu_type` on the project's own layering, before the entry row, for the arch gate. |
| `/api/recompile` | request `nvcc_flags` > build record > product default (fast math) | Resolved before the build memo key is built. A request's flags keep fast math unless a math switch or `--no-fast-math` says otherwise. The page never sends `nvcc_flags`, because they would outrank the record. |
| `/api/project_build` | build record > product default | `project_build {nvcc_flags}` writes every target's record first. |

Two `launch_from` values are not layer names. `mixed` means the one value in the response is not one
answer: a trace's smem is per kernel, so an inherited whole-file trace can bind the record's bytes to the
kernels that need them and the derived 0 to the rest, and project `dims` merge across layers rather than
picking a winner. `default` is also what a layer that names a key with an explicit `null` resolves to,
because it overrides the layer below with nothing.

### The `extern __shared__` hint

Whether a kernel needs dynamic shared memory is resolved server-side (`function_source`,
`function_needs_smem`), because libclang reports source names while every surface keys by the cubin's
mangled symbol. The need is read in the kernel's definition as its build preprocesses it (`nvcc -E` with
the build's flags, defines and include directories, for the arch the launch runs), so a define's rename,
an `#if` and a body's own `#include` are resolved. The text is kept while every project file it read is
unchanged. A failure, a file written in the last second and a unit that asks `__has_include` are read
again next time. When the need cannot be read it is `null`, and the trace refuses its zero-byte launch
unless the request, the plan or the stored launch names the bytes.

### Derived answers on disk

A cold lane worker spends 0.4 to 1.2 s on the kernel list and the preprocessed text (a libclang parse, its
walk and an `nvcc -E`), and every other read of the kernel queues behind it. So
`lineinfo_split/disk_memo.py` keeps the in-process memos' entries in `<workdir>/.launchmemo/` with the
stamps those memos check, and an entry is used only while they still hold. That lets a worker forked after
a reap or a restart answer from disk.

The stamps are conservative. The kernel list of an include-free source is named by the hash the entry
catalog's memo is keyed by, and checks its closure's bytes. One with includes holds `gdb_validate`'s stamp
(every included file's stat and the names in each search directory). The preprocessed text holds each
project file's signature, the names an include could find and where each search directory resolved, so a
header that appears and shadows another, or a retargeted directory link, turns it stale. Each entry's
name also covers the code (`serve/pipe_memo.code_digest`), the libclang or nvcc file, nvcc's environment
(`NVCC_APPEND_FLAGS` and the rest of the toolchain's allowlist) and the host compiler nvcc runs (PATH's
gcc by its file, while `-ccbin` keeps nothing). Every entry also holds each system header it read and, by
digest, the directory tree of each system root it searched, so a header replaced, installed where a probe
looks, or reached through a retargeted link misses. An answer is served for at most an hour after it was
computed (`disk_memo.MAX_AGE_S`), which bounds any change no stamp sees. A kernel list is written only by
a worker whose loaded libclang is still that file. A request that keeps nothing neither reads nor writes
the memo, and the directory keeps the newest 32 MB of disk blocks.

`KSCOPE_LAUNCH_MEMO=0` keeps no derived launch answers on disk. It is on by default.
