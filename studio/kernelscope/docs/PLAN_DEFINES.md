# Plan defines, in-file plans and define sweeps

A launch plan can set preprocessor defines, inline SASS reads a plan's SASS
defines as `#symbol`, a plan can live in the `.cu` file itself as a `#plan`
block, and a sweep over a value runs from the page and compares against a
reference row, with no compile per sweep point. This page is the contract for
all four. Read with [LAUNCH_PLAN.md](LAUNCH_PLAN.md)
(the plan), [PLAN_SWEEPS.md](PLAN_SWEEPS.md) (shapes and the `sweep` op) and
[INLINE_SASS.md](INLINE_SASS.md) (the `__sass__` block).

## 1. One complete single-file example

The motivating case: one shared `__device__` function, two kernels that call it with
different values, each under its own `#plan` block, and one sweep that compares
them. One value is a C++ template argument (`VEC`), the other a SASS define
(`STRIDE`). One nvcc run builds the file.

```cuda
// two_variants.cu
#include <cuda_runtime.h>

// The shared code. VEC is a template argument, so each kernel picks its own
// with no define. STRIDE is read only by the __sass__ block, as #STRIDE, so
// nvcc never sees it and each kernel's plan gives it its own value.
template <int VEC>
__device__ __forceinline__ float load_sum(const float* x, int i) {
    float s = 0.f;
    #pragma unroll
    for (int v = 0; v < VEC; ++v) s += x[i * VEC + v];
    int j;
    __sass__(out(j), in(i)) {
        IADD3 $j, $i, #STRIDE, RZ
    }
    return s + (float)j;
}

/*
#plan
# The file's own block: every kernel's block below sits on it.
[sass_defines]
STRIDE = 1
*/

/*
#plan
grid = "n / 256"
block = 256

[dims]
n = 1048576

[args]
x = { fill = "randn", n = "n * 8" }
y = { fill = "zeros", n = "n" }
n = "n"
*/
__global__ void sum_v4(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = load_sum<4>(x, i);
}

/*
#plan
grid = "n / 256"
block = 256

[dims]
n = 1048576

[args]
x = { fill = "randn", n = "n * 8" }
y = { fill = "zeros", n = "n" }
n = "n"

[sass_defines]
STRIDE = 2

[sweep]
product = { STRIDE = [1, 2, 4, 8] }
*/
__global__ void sum_v8(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = load_sum<8>(x, i);
}
```

Each `#plan` block applies to the kernels below it, up to the next block, and
sits on the blocks above it in the file (§3). A kernel takes only these keys
from the blocks above its own, the stacking keys
(`plan_infile.STACKING_KEYS`): `[defines]`, `[sass_defines]`, `description`,
`notes`, `trace`, `capture` and `save_h5`. None of them can change a launch's
shape or its verdict. Every other key, the launch (`grid`, `block`, `smem`,
`[dims]`, `[args]`, `[shapes]`, `[sweep]` and the rest) and the verdict
(`[expected]`, `rtol`, `atol` and the other checks), is the own kernels' of the
block that sets it. So each kernel's block holds its own launch tables, and a
file-level block holds what the kernels share. An empty `/* #plan */` block
ends the stack, and the next block starts afresh.

- The first block sits above both kernels and applies to neither directly, so
  it holds only stacking keys: `STRIDE = 1`, the value of each kernel whose
  own block sets none.
- `sum_v4` runs under its own block, its launch, sizes and fills, on the first:
  `STRIDE = 1`. Its build reply's `infile_plan_inherited` note says it takes
  `sass_defines.STRIDE` from the block at `two_variants.cu` line 19.
- `sum_v8` runs under its own block, the same launch, sizes and fills, and its
  `STRIDE = 2` replaces the first block's 1. Its `[sweep]` is its own. Its `VEC`
  is 8 because its own body says `load_sum<8>`.
- Had `sum_v8`'s block left out its launch tables, it would not take
  `sum_v4`'s, because a launch key is its own block's alone. The build reply's
  note names each key a kernel takes from a block above (`inherited`) and each
  one of a block above that it leaves out (`left_out`), with that block's file
  and line (§3), so a launch that did not stack is never silent.
- The binder patches each kernel's own inlined copy of the `__sass__` block, so
  `sum_v4` gets `IADD3 ..., 1, RZ` and `sum_v8` gets `IADD3 ..., 2, RZ` from one
  nvcc run.
- The sweep that compares them, from the page or a tool:
  `sweep {name: "two_variants", functions: ["sum_v4", "sum_v8"], reference: {function: "sum_v4"}}`.
  Each kernel runs at its own plan's points: `sum_v4` at its one point and
  `sum_v8` at `STRIDE` 1, 2, 4 and 8. Each `sum_v8` point is a body-only patch of
  the same build (§5.2), all points run in one dispatch, and every row carries
  its time and outputs against `sum_v4` (§6).
- Had `VEC` been a C++ `[defines]` entry with 4 in one block and 8 in the other,
  the build would refuse with `plan_defines_conflict`: nvcc compiles the file
  once, so a C++ define has one value. The template argument is the supported
  route, and `[sass_defines]` is the other.

## 2. The two define tables

| table | who reads it | reaches nvcc | values | scope | a sweep may vary it |
|---|---|---|---|---|---|
| `[defines]` | C++, and inline SASS as `#NAME` when its value is a shared number | yes, one `-DNAME=value` each | any `defines` value | the whole file | no (refused, §5.3) |
| `[sass_defines]` | inline SASS only, as `#NAME` | never | a shared number only | each kernel, by its plan | yes, with no compile |

A shared number is one that C++ and the SASS assembler read as the same value
(`clang_setup.define_value_is_number`): a decimal integer with no leading zero
(`-?(0|[1-9][0-9]*)`, since C++ reads `010` as octal 8), a hex integer
(`-?0x[0-9a-fA-F]+`), or a plain decimal float
(`-?[0-9]+\.[0-9]+([eE][+-]?[0-9]+)?`), with no suffix and no `+` sign. A
TOML hex integer such as `0x10` reaches the check as its decimal value, and a
TOML float as plain decimal text with no exponent that is the same double
(`plan_defines.float_text`): `0.00001` stays `0.00001`, and `1e20` becomes
`100000000000000000000.0`.

Decisions, each with its reason:

- **Two tables, not one table and a guess.** A define reaches nvcc or it does
  not, and a sweep can vary it for free only when it does not. Telling the two
  apart by scanning the source for the name would miss a header that tests it
  (`NDEBUG`, a library macro), and the result would be a build that claims a
  define it did not compile with. So the person says which, and the tool checks
  the claim: a `[sass_defines]` name that appears as an identifier anywhere in
  the posted tree outside comments and `__sass__` blocks refuses with
  `sass_define_used_in_cpp`, naming the file and line.
- **Every value goes through the existing check.** Both tables are read as the
  public `defines` sugar is read, by `clang_setup.validate_defines`: the same
  name rules (no `__` or `_X` names, no `CUDA` or `NV` prefix, no keyword), the
  same value forms and the same 64-entry cap. A `[defines]` token reaches nvcc
  only through `defines_to_flags`. A `[sass_defines]` value must also be a
  shared number (the table above), because it becomes an immediate, and the
  plan check refuses any other value with `sass_define_not_number`. A
  `[sass_defines]` name may not be a key the launch reads (a shape table's own
  key such as `block`, `grid` or `args`, any other plan key but `n`, or
  `num_sms`), because a shape table or a `[sweep]` key of that name sets the
  launch's value and never the define; the plan check refuses it with
  `sass_define_reserved` (`plan_defines.sass_name_reserved`). A Python
  plan can set neither table (`plan_defines_python`), because a build and an
  inline SASS apply read them without running the plan's code.
- **`[defines]` is file-wide.** nvcc takes one `-D` set per run, so every plan
  that applies to a kernel of the file must agree on each `[defines]` name. Two
  values refuse with `plan_defines_conflict`, naming both kernels, both values
  and the two supported routes (§5.3). C++ defines are not scoped by
  position, as `#undef` and `#define` lines written over the `#plan` comment,
  for three reasons: two directive lines per define do not fit
  in a comment that holds one key per line, so a block with more than a few
  defines would have to shift lines; the compiled text would differ from the
  person's file, which the parse, the split, its verification and the build memo
  would all have to learn; and a shared `__device__` function above the block
  does not see a positional define anyway, so the documented pattern passes the
  value as a template argument, which needs no per-kernel define at all.
- **`[sass_defines]` is per kernel.** The binder patches each kernel's own copy
  of an inlined `__sass__` block, so two kernels that call one `__device__`
  function get their own `#STRIDE` with no second compile.

## 3. The in-file plan

A block comment whose first non-blank line is exactly `#plan` holds a TOML plan:

```cuda
/*
#plan
grid = 64
*/
```

- **Where it applies.** A block applies to every `__global__` function defined
  below it in the same file, up to the next `#plan` block: one whose
  `__global__` starts after the block's `*/`, on the same line too. Only a
  definition (a body follows its parameters) decides; a declaration never
  does. A kernel above the first block has no in-file plan. An empty `#plan`
  block (no TOML key, only blank lines and TOML comments) ends the one before
  and gives no plan: no layer, and the kernel's plan is found as if it had no
  block. A build scans its main source and the files it includes with quoted
  includes, followed transitively and resolved as the compiler does (the
  including file's directory, then the request's `include_dirs`) inside the
  posted tree, so a block in a project header applies to the kernels in that
  header, and an `#include "kernels.cu"` is scanned too. An angle-bracket
  include, an include that resolves to no posted file, and a file nothing
  includes are never scanned, whatever their extension. A template kernel's instantiations all share its definition's block.
- **A block sits on the blocks before it.** A block is the top of a stack: the
  blocks before it in the same file, back to the file's start or to the last
  empty block. A kernel takes from them only the stacking keys (§1,
  `plan_infile.STACKING_KEYS`): `[defines]`, `[sass_defines]`, `description`,
  `notes`, `trace`, `capture` and `save_h5`, merged under its own block lowest
  first, as the explicit plan merges on top (the merge rule below). The rule is
  an allow-list, because none of these keys can change a launch's shape or its
  verdict (`plan_infile.stacks` is the one test). Any other key, such as `grid`,
  `block`, `[dims]`, `[args]`, `[shapes]`, `[sweep]`, `[expected]`, `rtol` or
  `atol`, belongs to the kernels of the block that sets it, and a kernel below
  never takes it. Such a key is left out of the kernel's plan with no refusal,
  and the build's note says so (below). The stack never crosses files, and an
  empty block (`/* #plan */` on one line is one) ends it, so the next block
  starts afresh. When a key a kernel took from a block above refuses (a
  `[defines]` value that clashes with another kernel's, or a `[sass_defines]`
  value that is no number), the refusal names the key, the block it came from
  by file and line, and the empty block that ends the stack:
  `[sass_defines] STRIDE = 'x' ...; sass_defines.STRIDE came from the #plan
  block at pin.cu line 1, which this kernel's #plan block (line 11) sits on:
  ...`.
- **An inherited SASS define is only a value.** A `[sass_defines]` entry that a
  kernel takes from a block above gives its `#NAME` rows their value and never
  changes how the kernel's own keys are read. A shape or `[sweep]` key is a SASS
  point (§5.2) only when the kernel's own block or its plan file declares that
  name under `[sass_defines]`, so with `[sass_defines] m = 1` in a block above,
  a kernel's own `[shapes.small] m = 64` or `[sweep] product = { m = [...] }`
  stays a dim, and the kernel resolves as its block alone does
  (`plan_eval.stacked_plan` marks the merged state with the inherited names,
  `INHERITED_SASS_KEY`, which `plan_task.sass_point_key` reads; a plan that
  writes that key refuses).
- **Nothing is hidden.** The build's reply carries `infile_plan_inherited`, one
  entry for each kernel that takes a key from the blocks above its own or
  leaves out a key of theirs: `{kernel, file, line, inherited, left_out}`, with
  the kernel's block and two lists of `{key, file, line}`, each a key path
  (`sass_defines.STRIDE`, `shapes.large`) and the block that holds it. Each list
  names at most 16 keys (`plan_eval.NOTE_KEYS_MAX`), and `more: true` says one
  was cut. When an inherited `[sass_defines]` name is also a dim, a shape key
  or a `[sweep]` key of the kernel's own block or plan file, the entry has
  `name_clash`, a list of `{key, own, file, line, words}`: the name, the
  kernel's own key path (`shapes.small.m`), the block above that gave the
  define, and in words that the kernel's own key stays a dim and the inherited
  value only feeds `#NAME` rows (`plan_eval.clash_rows`). With no clash there is
  no `name_clash`. The note names at most 64 kernels
  (`plan_infile_layer.NOTE_KERNELS_MAX`), and `infile_plan_inherited_more`
  counts the rest. A build where no kernel's block sits on another carries no
  note, as before, and neither does a kernel whose lists are both empty. The
  phase-A reply of a phased build carries it too, with `infile_plan_warning`.
  A build's note reads the blocks alone. The CLI prints the same note to
  stderr, once (`plan_eval.note_words`), and `plan-args` keeps it, both with the
  `--plan-file` merged on top, so a key the plan file sets is not inherited
  there. The plan read (`plan {name, function}`, the page's and the MCP tool's)
  shows the kernel's block, the blocks it sits on (`infile.under`), the plan
  they give it together (`infile.state`), and `infile.inherited` and
  `infile.left_out` as the note gives them, less the keys its plan file sets,
  with `infile.left_out` always present beside `infile.inherited`, `[]` for
  none, and `infile.name_clash` when there is one. The read also lists the keys
  of `infile.state` that the TOML plan file sets over the blocks
  (`infile.overridden`), and gives each key's value as the plan's TOML spells it
  (`infile.value_text`, by `plan_render.toml_value`, so an integer above 2^53,
  a float `1.0` and a TOML date show exactly as the run reads them, and a hex
  value shows in decimal). Every key of the read is named by its path as TOML
  writes it, joined by dots (`plan_infile_layer.key_name`): `args.o` is the key
  `o` of `[args]`, and a top-level key quoted with a dot in it keeps its quotes
  (`"args.o"`), so the two never share a name. The read is strict JSON, so a
  `nan`, `inf` or `-inf` in `infile.state` is its TOML spelling as a string,
  the same text `value_text` gives. A Python plan file also runs on top of the
  blocks, and the read never runs it to see which keys it sets, so the read
  says only that it is there (`infile.python_plan`).
- **The Plan tab.** The page's Plan tab draws that read above the editor
  (`webui/launchinfile.js`): one row per key of `infile.state`, marked "own
  block", "inherited · <file> line <n>" or "plan file" (the value the block
  gave is struck through, because the plan file in the editor below wins it).
  Each key of `infile.left_out` shows as a muted row below the kernel's own,
  marked "not taken · <file> line <n>", with no value. Below the table it says
  in one sentence each that a Python plan file may change any of these keys,
  when there is one; that the build's own defines override the `[defines]`
  keys, when the blocks set any (the merge rule below); that the keys marked
  not taken come only from a kernel's own block or its plan file, when there
  are any; and, when the read has `infile.name_clash`, the words of each clash
  (`plan_eval.clash_rows`), in one line. The panel is always the newest read's:
  a build of the kernel on screen reads the plan again, and a save,
  evaluation, conversion or regeneration replaces it with its reply's. A load
  of the artifact counts as read only once a read under it has landed
  (`launchpane.js` `S.PLAN_ARTIFACT`), so a reply that left before the build
  and lands after it never stands in for that read: the read waits for a save
  on its way, and one that any other reply overtakes is asked again. A kernel
  with no block shows no panel. The tab does not edit a block.
- **What it costs.** (`plan_infile.PlanBlock.parent`,
  `plan_infile.block_layer`, `plan_eval.read_stack`, `plan_infile.stack_paths`):
  a block points at the one block it sits on, a layer carries that block's
  layer as `parent`, shared by every layer above it, and every reader merges
  the stack through `plan_eval.read_stack`. Each block's TOML is parsed once
  (`plan_eval.block_state`, cached up to 1 MiB of TOML text), and a merge reads
  only the stacking keys of the blocks below, so each block costs its own keys.
  256 blocks of 100 keys each scan and note in about 0.2 s, with a 4 MiB
  peak. A build counts its blocks' sizes and
  number before it parses any, so a file past either cap refuses at once.
- **A build from before blocks stacked.** Its sidecar has schema `@1` and keeps
  each kernel's nearest block alone, the plan the kernel had then (§7.1), under
  which the build ran. A run reads the build's recorded source again, as text,
  to find the blocks the kernel's block sits on now
  (`plan_infile_layer._pre_stack_layer`), but only when the file's bytes are
  the ones the build recorded: their sha256 in the build's record
  (`serve/tree_record.py`, `<name>.cu` or a file read beside it for one source,
  `tree/<file>` for a tree), and every block the sidecar keeps at its lines with
  its text. Where the source cannot be verified (no record, the file gone, or
  edited and not rebuilt), the kernel runs its old plan exactly as before, with
  no refusal. A kernel whose verified stack gives it no key runs as before, and
  its evaluation stays fresh. A kernel whose effective plan, its plan file
  merged on top, the verified stack would change refuses with the cause
  `infile_rebuild` before anything runs (`plan_infile_layer.pre_stack_stale`),
  naming the keys and the blocks that give them, with two ways on: a rebuild
  (the page's Build button, or `POST /api/recompile`), which gives the kernel
  the stacked plan, or an empty `/* #plan */` block just above its own block,
  then a rebuild, which keeps the plan it had. A plan file that already sets
  every key the stack would give leaves the plan as it was, so it does not
  refuse. A phase-A pending marker written before blocks stacked
  (`{kernel: layer}`) is read the same way (`plan_infile_layer.marker_layers`).
  No reader rewrites the sidecar, because a reader holds no build lock and could
  race a build's swap.
- **Not a block.** A comment whose first line is `#plan` followed by more text
  (`/* #plan B: tile by 4 */`) is an ordinary comment. The build stands and its
  reply says so in `infile_plan_warning`, naming the file and line.
- **One name, one block.** A plan is found by the kernel's name, so one
  written name defined under two different blocks (overloads, or kernels of
  two namespaces), or under a block and under none, refuses with
  `infile_plan_ambiguous`, naming both places. This holds across the scanned
  files too: a header kernel defined again in the main source under another
  block refuses the same way. Kernels of one name under one block share it.
- **What it never sees.** A kernel a macro defines gets no in-file plan: the
  scan sees no `__global__` at the macro's use, and a `__global__` inside a
  preprocessor directive (`#define KERNEL(n) __global__ void n`) is no kernel.
- **What it may hold.** Exactly what a posted TOML plan may hold, read by the
  same `plan_eval.load_toml_state` and checked by the same contract. The blocks
  a build's kernels' plans are built from, each kernel's block and every block
  it sits on, each counted once however many kernels sit on it, hold at most a
  posted plan's size together (`plan_names.MAX_SOURCE_BYTES`) and number at
  most 256 (`plan_infile_layer.MAX_BLOCKS`). Past either the build refuses
  before nvcc, with `infile_plan_too_big` or `infile_plan_too_many`, at the
  line of the block that crossed it. A block no kernel's plan is built from (a
  sketch above an empty block, or below the file's last kernel) is never read,
  so it neither counts nor refuses, even when it does not parse; a block under
  a kernel's own is part of that kernel's plan and refuses at its own line. A
  python plan cannot be in-file. Paths in it (an `h5` binding) resolve against the
  plan directory a posted plan would use, never the source file's directory.
- **The scan is lexical.** It follows C++'s first phases: a backslash-newline
  joins two lines everywhere, so a `//` comment ending in `\` runs on and a
  spliced `__glo\`/`bal__` is `__global__`, while every line number stays the
  person's physical line. It skips string, raw string (`R"d(...)d"` with its
  `u8`, `u`, `U` and `L` prefixes) and character literals and comments, and
  finds kernels only in code with literal contents blanked (`plan_infile.Lexed`).
  A quote is a digit separator only inside a number token (`1'000`); anywhere
  else it opens a character literal (`return'/';`). A kernel's name is the
  identifier right before its parameter list, past `[[...]]` attributes, a
  `decltype(...)` return type, and any template argument list of a SFINAE
  return type; braces inside the parameters (`int n = int{3}`) balance. A
  block's `open_line` is the line of its `/*`, even when a splice follows it. `defines_list` reads the same
  lexer (`plan_infile.strip_comments`, which keeps literals). The scan is linear
  in the file: a 1 MB adversarial file scans in well under a second. A `#plan`
  block inside an `#if 0` region still counts: the scan runs before the
  preprocessor, so its answer never depends on a define.
- **Errors point at the person's line.** A block that does not parse refuses
  the build before nvcc, 400 `infile_plan_syntax` with `file` and `line`: a
  TOML error at the block's line n is the file's line `body_line + n - 1`, and
  one at the end of the TOML is the block's last line of TOML
  (`plan_eval.load_infile_state`). The evaluation of a merged plan reads the
  block the same way, so its parse errors carry the same line.
- **Nothing in the person's file changes.** The block is a comment, so nvcc,
  the parse and the split see the file exactly as written. Line numbers never
  move.

### The merge rule

Lowest first: the in-file blocks (the kernel's block on the stacking keys of
the blocks it sits on), then the explicit plan (the plan file, or the plan the page or a tool posts),
then a request's own keys (a verb's `defines`, `shape` and so on).

- A top-level table (`[dims]`, `[args]`, `[defines]`, `[sass_defines]`,
  `[shapes]`, `[sweep]`, ...) merges key by key, one level deep. Any other value,
  including one argument's binding table and one shape's table, is replaced
  whole. So an explicit `args.x = { h5 = "x.h5" }` replaces the in-file
  `args.x = { fill = "randn" }` instead of mixing a fill with an h5 binding.
- For defines the order continues past the plan: the launch and build record's
  stored `defines` (what the page set before), then a request's `defines`, each
  name by name on top. `defines_list` reports a `source` per define,
  which can be `infile` or `plan`. `defines_from` is `plan` for a set that
  only plans gave.
- The plan's identity (`resolved["hash"]`) is `plan_eval.plan_text_hash(explicit,
  infile)`: with no in-file layer, the sha256 of the plan text exactly as
  before, so every existing evaluation stays fresh; with one, the sha256 of
  the plan text and of what the stack gives the kernel
  (`plan_eval.infile_identity`): the kernel's block alone, the same text as
  before blocks stacked, when it takes no key from a block above, and else that
  block with each key it takes and its value. So editing the kernel's block, or
  a key it takes from a block above, makes the evaluation stale exactly as
  editing the plan file does, and an edit of a block above that gives it nothing
  leaves the evaluation fresh. A missing plan file under an in-file layer is an
  empty explicit plan (`""`).

### Where it must work

A file with an in-file plan and no plan file works everywhere a plan file works:
the Plan tab (which shows the in-file layer read-only, with its file and lines,
under the editable explicit plan), the CLI (`--source` alone finds the in-file
plan; `--plan-file` adds on top), the MCP tools, saved versions, rebuilds,
packs, shares, project plans and the `sweep` op. There is no offline viewer
that reads plans: the page reads them only through `POST /api/plan`, and the
static viewer artifact reads none. §7 says how.

## 4. `#symbol` in inline SASS

- **Syntax.** `#NAME` in an operand of a `__sass__` line, where `NAME` is a
  `[defines]` or `[sass_defines]` name of the kernel's plan:
  `IADD3 $j, $i, #STRIDE, RZ`, `FMUL $x, $x, #SCALE`, `LDG.E $v, desc[AUTO][$p.64+#OFF]`.
  The value is substituted as the immediate's text before the line is
  assembled, so a value the encoding cannot hold refuses as any written
  immediate does.
- **Refusals.**
  - `sass_define_unknown`: `#NAME is not a define of kernel K's plan (its
    defines are A, B; its SASS defines are C)`. Names the symbol, the kernel
    and the line.
  - `sass_define_not_number`: a `[defines]` value such as `float` or `010`
    reaches C++ but is not a shared number, so `#NAME` refuses naming it.
  - `sass_define_position`: `#NAME` stands where one immediate token does
    not. It may stand only after the row's start, a space, a comma, `[` or `+`
    and before its end, a space, a comma, `]` or `+`; never inside a control
    span `{...}` or a quoted string, never in a directive row (`.word`,
    `.mark`, predicated or not), and never as an operand of an opcode family
    the scheduler analyses outside its read and write sets (sass-isa's
    `sass_rw.SCHED_NEUTRAL_DENY_RE`, with BAR, DEPBAR, CCTL and VOTE as
    prefixes, and UP2UR, UR2UP, WARPGROUP, SYNCS, B2R, R2B and a BMOV onto or
    from a barrier register B0-B15). After substitution the
    row is parsed again, and its opcode, guard, control span and operand
    count must be unchanged, with the value parsing as an immediate. In an
    address the value must be an integer.
- **A bare symbol is never substituted.** `IADD3 $j, $i, STRIDE, RZ` is read
  as written, so it refuses as an unknown operand. Only `#NAME` reads a
  define.

How it is built (`inline_sass/sass_defines.py`, `serve/plan_build_defines.py`):

- The binder substitutes each kernel's copy of a block before it binds
  (`driver._bind_all`), with that kernel's values: its main plan's
  `[sass_defines]` over the build's C++ defines
  (`plan_build_defines.kernel_sass_values`). The kernel's plan is the one a run
  of the kernel by its source name launches with (`run/kernel_source.source_base_name`,
  so `ns::k` and `k<4>` are runs of `k`): one call of `plan_lookup.locate`, in
  the run's own precedence, so the artifact's `plans/k.toml` wins over an
  inherited project plan, even one stored under the mangled symbol. The
  kernel's in-file `#plan` block (§3) sits under that plan, so its
  `[sass_defines]` reach the rows as a plan file's do, the plan file winning
  name by name, and a block with no plan file is the kernel's plan alone.
  Comments are never touched, and a row that reads no define is the same
  object. Proof: through the real engine,
  `#SCALE = 2` patches the `basic` fixture byte for byte as the row with `2`
  written in it.
- An apply, build or run with no `#NAME` does none of this. The serve
  first checks the code of the stored rows for a `#NAME`
  (`sass_defines.reads_defines`; a `#` in a row comment never counts), and
  only when one holds it does it read the build record, demangle or read a
  plan. The engine is then called with `sass_values=None`. A failure while
  finding the values refuses the apply with its own words.
- The bind reports the names each kernel's rows read (`result.sass_defines`).
  The `[sass_defines]` ones among them are kept in that patch's own history
  entry (`sass_defines`, `{symbol: {NAME: value}}`), written only when the
  apply commits. A run whose plan has a `[sass_defines]` table, an empty one
  included (the evaluation keeps `defines.sass = {}`), is held to the values
  bound into the cubin it launches (`plan_build_defines.Launching`, which
  `run/prepare._launching` picks): the patch `patch_id` names, else the patch
  in force, read through that patch's own history entry and ancestry; a
  pending inline SASS apply's bytes with the values that apply bound, another
  pending edit's with its parent's; a phase-A build or a saved state's frozen
  cubin, which bound nothing. Each side of a pair is a run of its own, and a
  compare's side 0 is the base or a saved state, so only the run side is
  held. A run whose plan sets another value, or no longer sets a name the
  patch read, refuses with `plan_defines_mismatch`, naming the name and the
  bound value, with a hint to apply the inline SASS again. A name no row read
  is never held, so editing it never refuses. A plan with no `[sass_defines]`
  table at all is not checked, so such a run reads no patch history.
- A checkout brings the plans back before it re-applies the inline SASS, so the
  checked-out cubin binds with that state's values: a fresh agent copy's plans
  are carried from its target first, then the state's own come back. A plan
  whose `defines` differ counts as a launch change for this (`plan_versions`),
  compared only when the ledger row and the current plan both hold `defines`. A
  checkout that fails after that puts every plan file and the plan ledger back
  as they were (`checkout_ops._plan_files`).
- The block trace binds the SASS twin with the values an apply would
  (`serve/blocktrace_ops.run_kernel`). The CLI's block trace takes the
  `--plan-file`'s `[sass_defines]` over its `[defines]`, for every kernel the
  twin patches, since the plan is one kernel's and only that kernel runs.
  It compiles with neither table, and with none of the kernel's `#plan` block's
  defines, so with a `--plan-file` a preprocessor condition in a block that holds one
  of their names refuses.
- The refusal codes join the inline SASS reference page
  (`inline_sass/reference.py`): `sass_define_unknown`,
  `sass_define_not_number` and `sass_define_position`.
- A `[sass_defines]` name that the posted C++ reads bare refuses the build with
  `sass_define_used_in_cpp`, naming the file and line. The names are read in
  the build's one define pass (`plan_build_defines.resolve_defines`) from
  every main plan, the inherited project plans, the artifact's named plans and
  the `#plan` blocks, each block's names counting for the kernels it governs,
  through the build's bounded plan reader. The scan reads the code of
  `plan_infile.Lexed` (§3): line splices are joined first, so a name or a
  comment's end split by one, a CRLF splice included, reads as one, and
  comments and the contents of string, character and raw string literals are
  blanked; the name is reported at its physical line. It skips a literal's
  prefix (`L'X'`, `R"(x)"`), the rows of `__sass__` blocks (their binders are
  C++ and count, and so do the preprocessor conditions among their rows, read
  from the directives the marked source holds, literals included), member accesses and scoped names (`a.NAME`, `p->NAME`,
  `Cfg::NAME`, across a line break too) and a function-like macro's
  parameters. It reads the source as it is written: a name that a macro pastes
  together (`##`), that the value of a `[defines]` entry spells, or that a `#define` in a
  header outside the posted source spells is not seen, in C++ or in a block's condition.

## 5. The three sweep axes, none of which compiles per point

### 5.1 A launch value

Grid, block, smem, dims and arguments, which the plan's `[sweep]` and
`[shapes]` vary. Nothing new: every point ships the same cubin.

### 5.2 A SASS define

`[sweep] product = { STRIDE = [2, 4, 8] }` where `STRIDE` is a `[sass_defines]`
name. The rows of a `__sass__` body never reach nvcc: `inline_sass/rewrite.py` replaces them
with marker code before the compile, and a change to the body alone already
replays the memoized nvcc cubin and runs only the match, bind and patch
(INLINE_SASS.md, "A body-only edit does not recompile"). So each point is a
body-only patch of the one build, with the point's value substituted and its
own checks. nvcc never runs per point. §5.4 has the cost and the checks.

How it is built (`plan_task.py`, `serve/sweep_sass.py`):

- **The plan.** A `[sweep] product` key (or a draw key) that names a
  `[sass_defines]` entry of the same plan and no dim makes points that set that
  SASS define instead of a dim: the shape overlay puts the value in
  `sass_defines`, so the point's resolved plan holds it in `defines.sass`, and
  the names it set in `defines.sass_point`. A shape key that names one does the
  same. A key that names a dim stays a dim, whatever define has its name
  (`plan_task.sass_point_key`). Each value passes the
  `[sass_defines]` number check (§2). A key that names a C++ `[defines]` entry
  and no dim refuses with `sweep_cpp_define` (§5.3). Point names follow the
  product's naming: `STRIDE4`, `n512-STRIDE4`.
- **A sweep with no SASS point is unchanged.** A SASS point is one whose sweep
  key or shape table sets a SASS value. A sweep with none reads no patch history
  and patches nothing, and a plan's fixed value that the patch it runs did not
  bind refuses its rows `plan_defines_mismatch`, as before.
- **The patch, read once.** With SASS points the sweep reads the patch it runs
  once (`sweep_sass.swept_patch`): the requested `patch_id`, else the patch in
  force, and the values the newest inline SASS patch it was made from bound.
  A cubin no inline SASS apply made (the build's own, as `patch_id: 0` names it
  or before any apply, or a SASS text edit of it) refuses
  `sweep_sass_needs_apply` and asks for the apply, because its rows were never
  bound and a body-only patch has no apply to vary. A swept define that no
  inline SASS row of the kernel reads in the apply's cubin refuses
  `sweep_sass_unread`, naming the define and the kernel, because every point
  would run the same bytes.
- **Dims.** A generated point's `dims` are its values less the SASS defines it
  sets, as the evaluation read its sweep keys: a plan with a `[sass_defines]`
  table keeps them in `sweep.sass_keys` (`plan_task.expand_sweep`), and an
  evaluation from before that is read by the plan's own rule
  (`plan_task.sass_point_key`). So a product key that names a dim keeps its
  `dims` field whatever define has its name, and so does one that names only an
  inherited define (§3).
- **Which points get a variant.** A SASS point that sets a value the patch did
  not bind for its kernel runs on a variant of the apply; a point whose values it
  bound runs on the patch exactly as a plain run does. Only the values the
  point sets are varied: a fixed value of the plan is never.
- **The variant.** The engine's body-only patch of the same marker build, the
  path an apply takes, with the apply's own settings from its history entry
  (`inline_sass_ops.EngineSettings`: its mode, `function` scope, `sb_scope`,
  `on_pressure` and `pred_live_out`; an entry keeps the last two only when they
  are not the engine's defaults, which an entry without them had), `verify:
  inline`, every kernel's values as the apply bound them over the build's C++
  defines, and the swept kernel's set values replaced by the point's. It reads
  its inputs through the apply's own `inline_sass_ops.engine_inputs` (the
  stamped store, the line translation, a private work dir), works on a private
  copy of the base cubin, removes both once the variants are made, and starts no
  version-snapshot warm, since nothing freezes it. One variant serves every
  point of a kernel with the same values. Nothing is recorded: no patch history
  entry, no change to the active patch, no stored version.
- **The run.** A variant rides its points' exports as a pending cubin
  (`LaunchContext.pending`), and the values its bind read are the pending facts'
  `sass_defines`, so `run/prepare._launching` holds each point to its own
  variant, as a plain run is held to its patch, and the pending gate checks that
  the variant was made from the base in force.
- **One build.** `sweep_mixed_builds` counts a variant row as the apply it
  varies, so points that differ only by SASS values are one build. Each row
  keeps its own `cubin_sha256` and the apply's `patch_id`; the reply's
  `cubin_sha256` is the apply's.
- **Refusals, all before any GPU work.** In order: `sweep_sass_needs_apply`
  for a cubin no inline SASS apply made; `sweep_sass_unread`;
  `sweep_sass_needs_apply` for a variant in a sweep with `patch_id` or
  `compare`, over a patch in force that is not an inline SASS apply (a SASS text
  edit on it, which a patch of the blocks would drop), and over an apply made on
  another build; more than 16 variants refuse `sweep_sass_variants`. The points
  that run on the patch export first, so `sweep_mixed_builds` and
  `sweep_mixed_gpus` refuse before any variant is patched. A variant whose
  private work dir cannot be made refuses 500 `sweep_sass_workdir` (at the
  `persist` step), where an apply answers the same failure with no code. A variant
  that does not patch (an immediate its encoding cannot hold) refuses `sweep_sass_patch`,
  naming the kernel, the point and the engine's code. Once the variants are
  made, the patch in force is read again, and one that is no longer the apply
  they vary (another id, kind or cubin sha256) refuses `sweep_apply_changed`
  before anything is dispatched.
- **Proof.** The §1 file built through the serve and applied by the real
  engine: sum_v8's variants at `STRIDE` 1, 2, 4 and 8 differ from each other in
  one `IADD3` immediate, the one at the plan's own 2 is the apply's bytes, and
  the base cubin, the history and the active apply are unchanged. The four
  variants took 3.3 s to make on a heavily loaded host.

### 5.3 A C++ define, which is refused

A `[sweep]` axis that names a `[defines]` entry refuses before anything runs:

> `sweep_cpp_define`: STRIDE is a C++ define ([defines]), and a sweep never
> compiles once per point. Either move it to [sass_defines] if only inline SASS
> reads it, or write one kernel per value that calls the shared code with the
> value as a template argument, each under its own #plan block, and sweep over
> the kernels (`functions = [...]`).

That advice is for a define that the kernel's own block or its plan file sets.
When the define came from a `#plan` block above the kernel's own (§3), the
refusal keeps its code and first sentence, names that block by file and line,
and gives the two fixes that fit an inherited define instead:

> `sweep_cpp_define`: [sweep] product: TILE is a C++ define ([defines]), and a
> sweep never compiles once per point. defines.TILE came from the #plan block at
> k.cu line 1, which this kernel's #plan block (line 11) sits on: a block takes
> the [defines], ... of the blocks above it in its file unless it sets them
> itself. Either put an empty /* #plan */ block above this kernel's own, which
> ends the stack, or give the dim or the define another name

`plan_eval._say_inherited` writes it, as it writes every refusal of an
inherited key, for the evaluation and for the plan file's read before a run
(`plan_file._state`).

The kernel axis is the second route: two or more kernels of one artifact, built
by one nvcc run, as points of one sweep.

### 5.4 Cost and checks of a SASS-define point

Facts, read in the code:

- **The cost of a body-only patch** is about 0.5 s warm on the `basic`
  fixture (1.4 s for a spelling the assembler has not met), most of it the
  `apply-project` step (INLINE_SASS.md §"body-only edit"). nvcc on a small
  kernel is 0.14 s (COMPILE_LATENCY.md). So the patch, not nvcc, is the cost,
  and 8 points cost about 4 s of host time before the one dispatch.
- **Every check stays.** Each point's cubin passes the same gates as any
  inline-SASS patch: the assembler (which refuses a value the encoding cannot
  hold), the scheduler with `--sched-max-tier minimal-pin` and the oracle gate,
  all inside the engine (`verify: inline`). A variant is never recorded, so it
  runs as an apply's own pending bytes do: the run gate refuses bytes whose
  check failed and bytes made from another base. Nothing is spliced around them.
- **The build memo keys on `defines`** (`serve/buildmemo.py`), which is why a
  `[sass_defines]` value must never be passed to nvcc: it would force a rebuild
  per value.
- **KernelBox takes a different cubin per item** (the worker loads one
  module per cubin, as a compare already does). Only `serve/sweep_ops.py`
  refuses mixed builds (`sweep_mixed_builds`, grouped by `cubin_sha256`), and it
  groups a SASS-define variant by the apply it varies, so each row keeps its own
  sha and each cubin counts against the request budget.
- **A faster path is possible.** An immediate-only change is
  schedule-neutral (`sass_rw.schedule_neutral`) and passes the oracle gate's
  changed-word path, so a point could reassemble one word and splice it in
  tens of milliseconds. It is not built, because 0.5 s per point has been
  fast enough, and it would add no capability.

Where `#NAME` may not stand, because the value would reach nvcc or the
scheduler's analysis, is listed under `sass_define_position` in §4: a barrier
ID is part of the marker code nvcc compiles, and a branch, wait or vote operand
shapes the scheduler's own analysis. The CUDA
`else` and trace clauses of a `__sass__` block are C++, so they read
`[defines]` names as ordinary macros, never `#NAME`.

## 6. The sweep and its reference

The sweep op has two request keys and one reply block for this. The UI draws the
reply; it computes nothing the reply does not carry.

- `functions: [k1, k2, ...]` beside `function`: the kernel axis. Every kernel
  must come from the same artifact build. Each kernel's points come from its own
  effective plan.
- `reference: {function?, point?}`: the point every other point is compared
  with. The reference row goes out first, in one dispatch with every row that fits.
  Each point's outputs are judged against the reference point's outputs by run's
  own `same_as` rule ([LAUNCH_PLAN.md](LAUNCH_PLAN.md) §1.8): the worker's whole-buffer digests,
  compared only when the two rows' inputs print the same.

Reply, with the fields this section adds marked:

```
{ ok, sweep_id, name, plan, gpu_type, dispatches, aggregate, rows_total, rows_cut, next,
  axes: [{key: "function" | "dims.<d>" | "sass.<NAME>", values: [...]}],        NEW
  reference: {function, point, time_us, state},                                  NEW
  gpus: [<uuid8>, ...],                                                          NEW in the reply
  rows: [{ point, function, at: {<axis key>: value, ...},                        NEW (function, at)
           state, code, error, why, time_us, cubin_sha256, launch,
           dithered, bytes, gbps, roof_pct,
           gpu: <uuid8>,                                                         NEW
           vs_ref: {speedup, outputs: "same" | "differ" | "not_compared",
                    same_board, why} }] }                                        NEW
```

The existing compare-against-a-build fields (`compare`, `ref`, `ref_time_us`,
`speedup`, `judged_by`) stay as they are.

What each new field means (`serve/sweep_reference.py`):

- **Which rows run.** Each kernel runs at its own plan's points (its `[sweep]`,
  else its `[shapes]`). Beside other kernels, a plan with neither runs its one
  point, named `base`. Beside other kernels, the request's `points` keeps, for
  each kernel, the names its own sweep names (its `[sweep]` points, else its
  `[shapes]`, else `base`), so a kernel never gains a row its sweep does not
  name: in the §1 file, `points: ["base", "STRIDE1", "STRIDE2", "STRIDE4"]`
  runs sum_v4's `base` and sum_v8's three, never sum_v8's `base` shape. A name
  no kernel's sweep names refuses `shape_not_found`, even when it is a shape of
  some plan. A sweep of one kernel takes any shape of its plan, as before. The reference
  row runs even when its kernel's sweep does not name its point, first among
  that kernel's rows, with `reference_only: true`: such a row is no point of
  the sweep, so it stays out of `aggregate` (its counts, `worst`, compare's
  geomean and its untimed list) and out of the record's `points`, though it is
  GPU work, and its board does not count against compare's one-board score.
  When adding it would pass that kernel's `max_points`, the sweep
  refuses `sweep_too_large` before anything runs. A reference kernel or point
  the plans lack refuses `sweep_reference_unknown`, and a `functions` entry the
  build's kernel names lack refuses `unknown_function` (even when an old plan
  file for it remains), both before anything runs.
- **`function` and `plan`** at the top name the first kernel; each row's
  `function` names its own. With two or more kernels, `aggregate.worst`,
  `aggregate.score.worst` and the untimed entries of `score_why` also name the
  function.
- **`axes`** lists `function` when two or more kernels have rows (its values
  are those kernels, in the request's order), then
  `dims.<d>` for each dim whose value differs between rows. An axis holds each
  value once as the rows hold it (`true` is never `1`): numbers ascending, then
  booleans, words, and null last for a row that lacks the dim. Every row has
  `at` with a value for each axis, and an empty `at` when there is no axis; a
  row refused at export takes its dims from its plan's evaluation. `sass.<NAME>` is
  an axis for each SASS define whose value differs between rows, only when some point ran on a
  variant (§5.2), so a sweep with none answers as before. Its values are the define's text, one
  canonical text for each value: the text the plan's `[sass_defines]` check wrote, which is the
  text the immediate is substituted with (a TOML integer in decimal, a TOML float in plain
  decimal, a string as written). They are ordered by the number they stand for, and a row whose
  plan has no `[sass_defines]` table is null.
- **`reference`** is present only when the request has `reference`. `time_us`
  is the reference row's time, null when it has none or did not run cleanly.
- **`gpus`** lists the boards that answered, as the first 8 hex digits of each
  GPU uuid past its `GPU-` or `MIG-` prefix; a row's `gpu` is its board the
  same way (a uuid with no hex digit shows its own text), null when it did not
  run or reported no uuid. These short ids are
  for display only: two rows ran on one board when their full uuids, which the
  record keeps, are equal.
- **`vs_ref`** is present on every row when the request has `reference`, and is
  null on the reference row itself. `speedup` is the reference row's time over
  this row's, rounded to 4 places, only when both rows ran (pass, fail or
  unverified), both were timed, both ran on one board, both had the same inputs
  and both were timed the same way. The input prints decide the inputs: the same
  print names, and every print equal. When either row has no prints, the whole
  inputs keys decide, and only when neither row recorded prints or a key do the
  dims. Dims that only shape the launch (a tuning sweep over `block = "tile"`)
  never matter once the prints agree. Timed the same way means the same
  benchmark settings and the same method the worker reported (`dithered`, or
  the timer tick it stayed on). Otherwise `speedup` is null and `why` says
  which, for example "other inputs: n = 128 here, 64 in the reference; ..." (a
  ratio across sizes is a scaling study, not a speedup) or "timed another way:
  on the timer tick (limits) here, dithered below the timer tick in the
  reference". `same_board` is true when both rows' full GPU uuids are equal.
  A row in another dispatch than the reference (a sweep too big for one) keeps
  its speedup when the board is the same, and `why` says it ran in another
  dispatch. `outputs` follows the same inputs decision: with other inputs it is
  `not_compared`, and the inputs why is the only one. With the same inputs, every
  buffer is compared by name under the `same_as` rule's named form: `same`
  (identical: bit equality), `differ` (some buffer's bytes differ, named in
  `why`; a reordered reduction differs too) or `not_compared` (other buffers, a
  buffer with no digest, or a row that did not run), with the rule's why.
  `why` is null when there is nothing to say.
- **`sweep_get {sweep_id, reference: {function?, point?}}`** costs no GPU
  run: it judges every stored row against another stored row from the record
  alone, and its `next` keeps the reference. Each row's `basis` in the record
  (never in a reply) holds what that needs: the full GPU uuid, the dispatch, the
  dims, the benchmark settings, the input prints and the worker's whole-buffer
  sha256 of each buffer (64 hex), taken before any readback cap, judged under
  `serve/run_digests.py`'s `same_as` rule. That is tens of bytes a buffer, so a
  64-point sweep's record grows by a few KiB. A record stored before rows kept
  a basis gives `speedup: null` and `outputs: "not_compared"` with a why, and
  with `reference: {}` it takes its first row's kernel and that kernel's first
  row as the reference. A row that cannot be read, or whose basis holds a value
  of the wrong kind (a `bench` that is no table, `probes` or `position_salted`
  that are no list of names, a digest that is no 64-hex sha256 under a buffer
  name), is judged `not_compared` with a why, never `same`, and a record whose `functions` or `default_points` has the wrong
  type refuses `sweep_record_malformed`.
- **Another sweep's row as the reference, and the list of past sweeps.**
  `sweep_get {reference: {sweep_id, function?, point?}}` judges the rows against
  a row of another stored sweep of the artifact, and adds
  `vs_ref.same_dispatch: false` and, for another build, both builds in `why`.
  `sweep_list` lists the stored sweeps, of which each artifact keeps 200.
  PLAN_SWEEPS.md §1 ("Past sweeps, and a reference from another sweep") has
  both, field by field.
- **Why bit equality.** Judging two rows within a tolerance after the fact
  would need their whole output buffers (megabytes a row), which the record
  does not keep. A tolerance verdict against one reference build is run's pair
  verdict at run time, through the existing `compare`.

## 7. Where the code changes

### 7.1 The in-file layer is a sidecar the build writes

The code is `serve/plan_infile_layer.py`. The build reads the blocks of
its main source and headers first (`recompile_prepare._read_infile_plans`),
before the defines, because the defines read the blocks' `[defines]`, and
refuses a block that does not parse, is too big or is ambiguous. A file with no
`#plan` text is skipped by one substring test, so a build without blocks adds
no timing row and no reply key. A build that is persisted keeps one sidecar,
`plans/infile_plans.json`, beside the kernels' plan files:
`{schema: "lineinfo-split/infile-plans@2", blocks: [{file, open_line, close_line, body_line, text, sha256, parent?}], kernels: {stem: index}}`.
Each block is held once, a block that sits on another (§3) names that block's
index in `parent`, always a lower one, and a stack with a block that is not
whole is no layer (`plan_infile_layer.pack_layers`, which the phase-A pending
marker's `infile_plans` uses too). A sidecar of schema `@1`, written before
blocks stacked, kept each block alone, so a kernel's plan from it may lack keys
its block now takes from the blocks above. Only those kernels' plans are stale,
and only when the build's recorded source verifies and their effective plans
change: the plan read says why (`infile.stale`, `stale_why`), and their runs
refuse with the cause `infile_rebuild` until a build records the blocks again
(§3, "A build from before blocks stacked"). Every other kernel of the build
runs as it did.
`kernels` maps every stem a plan lookup tries
(`plan_names.plan_stem(symbol)` and the stem of the kernel's source name) to
its block. A built symbol pairs with a block through
`plan_infile.kernel_base_name` of its demangled spelling, the one rule the
plan readers, the defines and the CLI share for pairing blocks. It counts depth
over `<>`, `()` and `[]`, so `std::enable_if<((4)>(0)), void>::type k<4>(float*)`
is `k`. The run paths' launch-spec keys (`serve/run/kernel_source.source_base_name`)
keep their own older rule, so a run with no block keys every symbol as before.

The sidecar is put in place before the build's commit point
(`recompile_persist._swap_infile_plans`, which memo hits and checkouts also go
through; `plan_infile_layer.swap_sidecar`). A sidecar that cannot be written
refuses the build with 500 `infile_plan_unrecorded` before anything commits, so
the kernel keeps its previous build, no evaluation of the old block stays fresh
against new source, and no staged file is left. A build that fails after the
swap, or whose version is not saved, puts the previous sidecar back
(`restore_sidecar`). A build with no governed kernel removes the sidecar. A reference twin's build writes
none, because the twin launches with its kernel's plans. The name does not end in `.toml` or `.py`, so the share,
tutorial and space scans that glob `*.toml` never read it as a person's plan,
and the hosted persist keeps it with the rest of `plans/`.

The build is the in-file plan's save, so once the catalog knows its source it
evaluates the plans of the kernels whose block changed, was removed or was
emptied, and whose evaluation is stale, at most 64, as a plan save does
(`plan_infile_layer.evaluate_layers`). It evaluates the plan the run uses
(`plan_infile_layer.run_subject`): the artifact's own plan file, else the
project plan it inherits, else the block alone. A project build evaluates after
its project index is stamped (`project2._evaluate_infile_after_stamp`), because
the project subject reads the kernel's signature through the index, so a first
build and a rebuild are both fresh. A kernel left with no plan at all, its block
gone and no plan file, loses the evaluation its block gave, which would refuse
its runs. The reply's `infile_plans_deferred` counts the kernels past the 64,
which are evaluated on first use, as any stale plan is. An evaluation with a
block records `infile_sha256` in its resolved plan, so a stale reason says
whether the in-file block or the plan file changed. A dry run is hermetic and
never evaluates, so without this a kernel with only an in-file plan would show
its plan as pending until its first real run. A failure is reported in the
build reply's `infile_plan_errors` and the build stands; a run refuses in the
same words. A python plan file over a block waits for its run, behind its
trust gate.

Why a sidecar rather than reading the source at each plan read (every plan reader was
read for this):

- The text the plan must follow is the text the cubin in force was built from.
  The live work tree may hold unbuilt edits and `posted_tree.json` holds the last
  attempt, failed ones included. Only the artifact or `tree.json` holds the built
  text, and loading either is too heavy for the plan read in the serve process,
  which has a 1 MiB budget.
- Readers already key off the plan directory with no-follow reads, so the change
  is one more file in a few central functions instead of a source read in each.
- Packs copy `plans/` whole, hosted persist keeps `plans/`, and a checkout
  rebuilds and so writes the sidecar again. The layer travels with the cubin.

The CLI has no build step, so `plan_file.py` reads the in-file layer from the
`--source` text (or a `.cu` target) with the same pure scanner (`plan_infile.py`,
`plan_file.infile_layer`). One scanner, two callers. With no `--plan-file` the
layer is the plan; a `--plan-file` merges on top of it, in the CUDA trace and
explain too; `--args` outranks both. A `--kernel` may be a source name, a
qualified name (`ns::k`) or a mangled symbol. The capture verbs
(`cli_capture._has_plan`, kept on `args.infile_plan`), the CUDA trace and
explain, `plan-args` (whose `plan` argument is optional, and which looks
the block up again once a task's `entry` names the kernel) and the arch
resolution read it. Only a launching verb (one that takes `--plan-file`) reads
a block for its arch, and the stderr arch line then credits the plan's gpu. With no plan file, h5 bindings resolve
against the source's directory, the only directory such a plan has on the CLI.

### 7.2 The readers that change

- **"Is there a plan"**: `serve/plan_files.py:plan_format_of` (None means
  "no plan", which makes the page generate a default) counts a main plan's
  layer as a TOML plan, and `serve/plan_lookup.py:locate` returns the layer
  as `loc["infile"]` beside the plan file's `src` (None with no file).
  `plan_names._eval_blocker` lets an in-file layer stand for a missing plan
  file. A named plan (`<stem>@<name>`) reads its kernel's layer under it, but
  needs its own file to exist.
- **Which plan file it sits under**: the one the run uses. A block is not a
  plan file, so it never stops an artifact from inheriting its project
  target's plan: `locate` tries the artifact's own plan file, then the
  inherited project plan (main or named), and only then the layer alone. A
  project plan subject carries `infile_dir` and `infile_stem`, the plans
  directory of the target's build (read only when no symlink is on its path and
  it resolves inside the work tree, as every plan reader checks), and every
  reader takes the layer through `plan_infile_layer.subject_layer`. The build's define layers follow the same
  rule: a block's `[defines]` go under the effective plan file, the artifact's
  or the project's.
- **A phase-A run** reads the blocks of the build it launches, which the
  pending marker carries (`infile_plans`), through
  `plan_infile_layer.pending_layers` around its plan lookup; so an evaluation
  of the committed block is stale for it, and a dry run says the run evaluates
  first.
- **The evaluation**: the evaluator job carries the in-file text next to
  `plan_path` (`plan_files._eval_job`, `plan_file.py`), and `plan_eval._evaluate`
  merges it under the explicit state by `plan_infile.merge_plan_states`. A python
  plan's state merges the same way, inside its sandbox, so the in-file text rides
  in the job.
- **The identity**: `plan_eval.plan_text_hash`. `plan_wire.stale_reasons`
  (and `plan_lookup.on_run`), `plan_ops._plan_row` and the python-to-TOML
  conversion note, `plan_versions.evaluated_launch` (used by the ledger and
  `checkout_ops._plans_back`), `project2._toml_text_gpu` and `plan_file`'s
  plan-args call it. `plan_wire.bench_table_of` keeps its sha256 check, which
  with a layer only falls back to the resolved plan's bench, as it should.
  The python-to-TOML conversion refuses while a
  block governs the kernel (`plan_convert_infile`), because the python plan's
  evaluation holds the block's keys merged in, and rendering it would copy
  them into the plan file.
- **The page op** (`plan_ops._plan_read`) returns the in-file layer as its own
  read-only field `infile: {file, open_line, close_line, text, under?, state,
  inherited}` (§3), and the explicit plan as before (`source` null and `exists` false with no plan file).
  It never generates a default for a kernel with a layer. A save writes only
  the explicit file, and an `update` with no file starts from an empty one.
- **Project plans** inherit the target's plan when the artifact has none of its
  own. An in-file layer belongs to the artifact's source, so it is the
  artifact's own plan for that rule (`plan_names._inherited_ref`,
  `plan_files.inherited_subject`), and a build reads no project plan's
  `[defines]` for a kernel with a layer.
- **Program plans** are keyed per step, not per kernel, and take no in-file
  layer.

### 7.3 Where defines enter the build

A build's defines are "the plan layers, then the launch and build record's,
then the request's", name by name. The recorded build keeps the resolved
tokens, so rebuilds, captures and probes (`rebuild_ops.recorded_defines`,
`launch/records.recorded_defines`) read the plan's defines with no change. The
memo key covers `defines`, so a plan edit that changes a define rebuilds and one
that does not change a define does not. The code is
`serve/plan_build_defines.py` and `plan_defines.py`:

- One resolver, `plan_build_defines.resolve_defines`, serves recompile and the
  preprocessed views (`source_preprocessed`, `defines_list`). It reads
  `[defines]` from every main TOML plan in `plans/`, and for a project target's
  build, the target's main plans of the kernels the artifact has none of, its
  first build included. A plan left from a deleted kernel still counts until it
  is deleted, because matching plans to the source's kernel names would drop
  the live plans of template, namespaced and header kernels. A conflict names the plan file, so the person
  can delete it. A named plan
  (`@`) and a shape point (`+`) are runs, never the compile. A plan over a posted plan's size, a plan past the 256th (the artifact's and
  the project's together), and a plan that does not parse give nothing; a
  broken plan's own runs refuse at evaluation, and a build's reply does not
  change.
- A name the top set gives (the request's, else the record's) is never a
  conflict between plans. The request's `defines: {}` still means "no set of
  the request's own", so the plans' defines stay under it. The whole set holds
  at most 64 names, as a request's does (`plan_defines_too_many`).
- A kernel's in-file block gives its `[defines]` under the kernel's plan file,
  name by name, inside the same `plan_define_layers`: a build passes the blocks
  it read from the posted text (`infile`), and a preprocessed view reads the
  sidecars of the build in force. The posted text is read only for the blocks,
  never to leave out a plan file. A name only blocks gave has the source
  `infile`; a conflict names each block as `the #plan block at <file> line <n>`,
  and a block whose `[defines]` the contract refuses refuses the build naming
  the block, as a 409 with stage `plan` and the contract's code. The block's
  defines go under each built instance's own plan file (its symbol's, else its
  source name's). A define every instance's plan sets drops the block's value; one
  instance's plan that gives it another value while another instance takes the
  block's refuses with `plan_defines_conflict`, naming both, because a C++
  define is file-wide.
- The same pass reads each layer's `[sass_defines]` names, a block's
  included, and with a posted source also the artifact's named plans, for the
  check that no C++ reads a SASS define (§4, `sass_define_used_in_cpp`). They
  never reach nvcc.
- Each name's layer (`define_sources`) is recorded in the build's index row
  (`build_request`) only when a plan or a block gave a name, so every build without plan
  defines keeps its old shape. It is not in the version's build block, because
  a version is deduplicated by its bytes: two builds of the same bytes from a
  request and from a plan share one version.
- A rebuild resends only the names that did not come from a plan or a block
  (`plan` and `infile`), so it reads the plans and the source again: a plan
  edited since wins, as a changed launch spec does. A
  propose_version edit and a source-less files build resend a version's set as
  a request, leaving out the names a plan or a block gave when that set is the latest
  build's (`plan_build_defines.latest_layers`, read from the index row on the
  serve, never from a request), so those names come from the plans again. A
  reference twin compiles with its pinned kernel version's whole set as a
  request, so a later plan edit does not refuse a run of the twin: the twin is
  the reference as it was pinned.
- Known gap: a pending-window run reads the phase-A marker
  for the check, and its launch snapshots the cubin afterwards, so a new phase-A
  build that lands between the two runs the earlier cubin under the check of
  the later one.
- A checkout's put-back of a frozen state compiles exactly the state's recorded
  set, with no plan layer and no in-file block (`checkout_ops._frozen_body`
  sends the internal `_frozen_defines`), so a state built before a plan gained
  defines puts back exactly.
- A run refuses with `plan_defines_mismatch` when its plan sets a define that
  the build about to launch compiled with another value or without, unless the
  build took that name from its request or its record. That build is the
  kernel's latest (its index row) or, for a pending-window run (`phase_a`), the
  outstanding phase-A build (its marker's record). The check runs in
  `serve/run/resolve.py:plan_layer`, which every launching verb shares, and in
  the project run's own plan layer (`serve/project2.py:_plan_layer`). A run of a
  saved state (`version_id`) is held to the working build's defines, as its plan
  and launch already are.
