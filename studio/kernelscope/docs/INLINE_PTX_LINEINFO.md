# Inline PTX lineinfo: each instruction and each operand of an `asm` statement owns its SASS

KernelScope gives every instruction of an inline PTX `asm` statement, and every operand of it, the
SASS rows that come from it. It does this by rewriting the PTX's `.loc` lines between the front end
and ptxas, in every compile with `-lineinfo`, both of the split build and of the source as written.
The behaviour below was measured with CUDA 13.5 on sm_80, sm_89, sm_90, sm_103a and sm_120a, over a
set of inline PTX shapes and a probe kernel with asm in a helper inlined at three call sites, in a
template instantiated twice, and in a macro.

## What NVVM's own lines give

NVVM writes one `.loc` before each inline asm block, and ptxas gives every SASS row of the block
that line. On sm_80, sm_89 and sm_90 that is all: every instruction of an `asm` sits on the
statement's line. On sm_103a and sm_120a NVVM also writes a `.loc` inside the block, numbering
template line k as the statement's line plus k. That is right only for a template written one
instruction per source line starting on the `asm` line, and wrong otherwise. A one-line brace
block reports its `setp` and `selp` on the next two lines, which may be a comment and the next
statement. Three instructions on one line land on the two statements after it. A template that
starts on the line after `asm volatile(` is one line early.

## The route: rewrite the PTX's `.loc` lines between the front end and ptxas

1. The splitter lays out every `asm` statement it handles so that each template line and each
   operand has a split line of its own. A one-line template is cut into adjacent string literals
   right after each `\n` escape, and also before a statement that starts on a later source line
   than the one before it (two pieces with no `\n` between them). The concatenated string is the
   same bytes, so the PTX is the same.
   Each template line and each operand (`"=r"(sel)`) gets its own Part, of op `asm_line` or
   `asm_operand`, and the statement's Part (op `asm`) keeps the keyword line. The existing hoist
   of a non-trivial input expression stays, and its Parts nest inside that operand's Part
   (`asm_lines.asm_layout`, called from `split_xform.Splitter._make_asm`). These statements stay
   as written:
   - A statement with one template line and no operand, which has nothing to tell apart.
   - Inline SASS's generated asm. It sits on the rewriter's glue lines, which name the block's
     `__isN_` helpers, and the glue lines are the rewriter's layout.
   - The asm of an inline helper that the splitter keeps whole, because nothing in it has a
     sub-expression to split. Its rows go to the statement's Part.
   - Every asm of a line-sensitive file, one that holds `__LINE__`, an `assert(` or a `#line`
     (`split_emit.is_line_sensitive`). There the emitter wraps a statement it lays out in `#line`
     directives, which would give an `"n"(__LINE__)` operand the keyword's line, and the PTX
     edit leaves such a file alone anyway.
   - Every asm of a block-trace twin (`keep_lines`), whose emitter joins a statement's emits on
     its first line.
   - A statement holding a line splice (a backslash before a newline, with or without white space
     between them), since a cut beside one would move a template line off the line its `.loc`
     names.

   `Splitter.lay_out_asm` carries the two file-wide cases, line-sensitive files and twins. The
   transform bank's configuration key holds the tree's line-sensitive files, so an edit that
   makes a file line-sensitive cannot reuse a laid-out transform.
2. A compile with `-lineinfo` of a source that may hold an `asm` statement takes two steps
   (`nvtools.compile_cubin`; the exceptions are in the last bullet of "Proof and cost"): the front
   end to PTX, then ptxas. nvcc runs `nvcc -ptx` and then ptxas with the options that nvcc's own
   `-dryrun` names (memoized per flags), and NVRTC asks for `compute_XX` PTX and runs the CLI
   ptxas on it. Between the two steps, `asm_lines.py` finds each `// begin inline asm` block and
   its asm statement, from the `.file` and `.loc` that NVVM put before it. It then checks that the
   block's lines match the template line by line: each PTX line must be its template line with
   every `%n` filled in (a repeated `%n` with the same text), and must end its instruction, so no
   `.loc` can land inside one. Where they match, it puts a `.loc` before each instruction that
   names the line its template line is written on, keeping NVVM's file index and `inlined_at`
   suffix.

   Pieces with no `\n` between them make one PTX line, so where its statements start on
   different source lines the edit cuts that line after the `;` before each later one, and each
   part gets the `.loc` of its own line (`Site.splits`). A statement is on the line its first
   character is on, so one that starts in one piece and ends in the next is on the first. In the
   split build that is the template line's split line. In a compile of the source as written
   (verify `"off"`, phase A, the SASS of `"quick"`, and a `"full"` build that fell back to the
   original) it is the line in the posted file, so a one-line template keeps every instruction on
   its one line, which is where they were written.

   The edit drops NVVM's own inner `.loc` lines and writes the statement's own `.loc` back after
   the block, so an instruction after it with no `.loc` of its own keeps the statement's line, not
   NVVM's last guess. The PTX the page shows gets the same edit (`nvtools.compile_ptx` and
   `ptxjob`) when the cubin compile of the same source and flags takes the two steps, so a PTX row
   and the SASS built from it name one line.
3. Operand glue goes by PTX dataflow. An instruction with the block's own `.loc` that writes an
   input operand's register just before the block (a `mov`, `ld`, `cvt` or `ld.param`) gets that
   operand's line. One that reads an output register just after the block (a `mov`, `cvt` or
   `st`) gets the output's line. The edit also records the PTX that NVVM really emitted for each
   template line in each copy (`setp.ne.b32 p, %r16, 0;`), and the hover shows it.

**Routes compared.** The test is what stays true when ptxas reorders, merges or deletes
instructions.

- **`.loc` rewrite (chosen).** ptxas carries a line on every instruction through its own
  scheduling, so reordering keeps each row's line. It adds no compile.
- **Markers in the asm string** (labels, or comments to align on). Labels split basic blocks and
  can change SASS. Comments only make alignment easier, and alignment already works without them.
- **Differential compiles** (perturb one PTX line, see which SASS moves). This costs one compile
  per instruction. It is ambiguous when ptxas reschedules, and it is blind to merged or deleted
  instructions.
- **NVVM's own inner lines.** They exist only on sm_100 and later, and they are wrong in the cases
  above.

**Invariant.** In each file the Parts nest or are disjoint by source range. An asm statement's
Part holds its instruction Parts, which lie inside the string literals, and its operand Parts,
which lie after the first `:`, and those two sets are disjoint. Every SASS row has exactly one
owner: one Part, or the line anchor alone for a row on a line that no Part claims, such as a
function's opening line or its `}`.

## What cannot be attributed, and what the page shows

| Case | The page |
|---|---|
| ptxas merges two PTX lines into one SASS row | ptxas keeps one of the two lines. The row lights on that line, and the other line lights no SASS row. |
| A PTX line that emits nothing (`.reg`, `{`, `}`, a `mov` ptxas coalesced) | It lights no SASS row. A brace or a label written in a string piece of its own claims none of the statement after it, which keeps the line its own first character is on (`asm_lines._starts`). |
| Asm in a helper inlined at N call sites, or in a template instantiated N times | Each copy is its own PTX block with the same template lines and its own `inlined_at`. All copies' rows light on the instruction's line. The all-levels view tells the call sites apart through `inlined_at`, which the rewrite keeps. |
| Asm written through a macro | The template is in the `#define`, and NVVM's `.loc` names the line where the macro is used. When the macro is defined in the same file and its body is one asm statement with a plain string template, each instruction goes to the line of the macro's piece it is written in, as an inlined function's rows go to its body, and the operand glue stays on the line of the use, where the arguments are written. Every row stays on the line of the use for a macro used on a line that also starts an asm statement or uses another such macro, a macro defined twice, one whose body uses another macro that expands to asm (alone or beside its own asm), one defined in another file, or one whose template is not plain literals. NVVM's sm_100+ guesses, which would name the lines after it, are replaced by that line. A use counts only between the `#define` and its first `#undef`, and a function-like macro's name counts only with a call (`asm_lines._asm_macros`). |
| A block whose PTX does not match its template, or a template that is not string literals | The rows stay on the statement's line, with the guesses replaced as above. Only the stage counter `asm_lines_blocks`, which each compile of the build notes, records the edit. The page does not yet say which block kept its statement's line or why. |
| An operand list with a macro constraint or an `#if` inside it | The instructions get their lines, and the operand glue stays on the statement's line, since no operand number can be trusted. |
| Two asm statements starting on one line | Both blocks stay on that line, because NVVM names both by it, so neither can be told which template is its own. |
| A file with `#line` or a `# 42 "file"` line marker | Left as NVVM wrote it, because such a directive renumbers what a `.loc` means. One inside a `//` comment or a string literal does not count (`asm_lines._renumbers`). |
| Verify mode `"off"`, phase A, `"quick"` | The source as written compiles in the two steps, so each instruction has the line its template line is written on in the posted file. A one-line template keeps all its instructions on its one line, since no split cuts it. |
| An `"auto"` compile of a source with an asm statement under a math or vectorisation switch (the public page's `--use_fast_math` among them) | It takes nvcc's two steps rather than NVRTC's one (`nvtools._keeps_nvvm_asm_lines`), because NVRTC's own two steps refuse such a switch, so both panes get the edited lines. A source with no asm statement keeps the NVRTC route. |
| A compile that takes the one step: NVRTC under a math or vectorisation switch when the kernel's build record names NVRTC (`"nvrtc"`), `-G`, a `--keep` or `--verbose` compile such as a trace's scan, or an options file | The PTX pane and the SASS both keep NVVM's own lines (`nvtools.line_ptx_file` asks the cubin compile's question). |
| nvcc's dry run names no single ptxas step, or ptxas refuses the edited PTX | The SASS keeps NVVM's lines, but the PTX pane, compiled apart, may still show the edited lines. Both are rare (a ptxas bug, or an nvcc whose dry run changed shape). |
| NVRTC and the CLI ptxas come from different releases | Once a compile sees it, an `"auto"` compile of a source with asm goes to nvcc's two steps for 600 s (`_NVRTC_RELEASE_TTL`). A PTX pane compiled before that first sighting may keep NVVM's lines. |
| An `"auto"` compile that NVRTC fails on, or whose warm NVRTC does not start | It goes to nvcc's two steps, while the PTX pane's own compile (`ptxjob`), which cannot know that, may keep NVVM's lines. A server with NVRTC turned off (`KSCOPE_NVRTC=off`) is known, so both panes agree there. |

## Proof and cost

These numbers are medians of five repeats with CUDA 13.5 on a busy Linux host.

- The two-step build with no edit gives the same cubin bytes as the single nvcc call on all five
  arches. With the edit, every `.text` section is identical. On the NVRTC path (NVRTC 13.5 and
  the CLI ptxas V13.5.37), every section is byte-identical, with and without the edit, except
  `.note.nv.tkinfo`. That is ptxas's tool-information note, which records the build string
  ("Build system must define TOOLS_VERSION_EXTENDED" inside NVRTC, "Build
  cuda_13.5.r13.5/compiler.39125733_0" for the CLI) and its option line (`-lineinfo -arch
  sm_120a`, plus ` -m 64` from the CLI). It is a note: the driver loads the code, constant and
  `.nv.info` sections, which are identical, and runs nothing from it. Because of that note, an
  NVRTC compile that takes the two steps is not a one-step compile's twin
  (`twin_listing.check_twins` compares every non-debug section).
- So every NVRTC compile of a source with an `asm` token whose options the CLI ptxas can be told
  the same (`nvtools._nvrtc_ptxas_options`, which means no math or vectorisation switch, so not
  under the serve's default `--use_fast_math`) takes the CLI ptxas, whether a line moves or not.
  An original and its split then take the same path and stay twins, and a source whose lines do
  not move pays no second NVRTC front end. Whether the CLI ptxas builds the same code as NVRTC's
  own under `--use_fast_math` is not yet measured, so an `"auto"` build under it takes nvcc's two
  steps, and one whose record names NVRTC keeps NVVM's lines. A compile whose ptxas refuses the
  edit takes NVRTC's one step, and one stopped by a cancel or a limit answers with that stop.
- With nvcc on the inline PTX shapes, the single call's median was 0.448 to 0.679 s wall and 0.406
  to 0.475 s CPU. The two-step's was 0.412 to 0.643 s wall and 0.384 to 0.496 s CPU, which is
  within noise. The PTX edit takes 0.4 to 0.9 ms.
- With NVRTC on the probe kernel, the two steps add 4 to 14 ms wall and 4 to 15 ms CPU, which is
  one ptxas process.
- The edit runs for every compile with `-lineinfo` of a translation unit whose source, or a
  project file it includes, holds an `asm` token, both the split and the source as written, so
  verify `"off"`, phase A, `"quick"` and a build whose split tree equals its original
  (`same_tree`) get the lines too. It does not run with `-G` (as a flag or as `opt`), with a flag
  of nvcc's own that keeps or prints its steps (`--keep`, `--keep-dir` and `--verbose`, which a
  trace's scanned compile passes and reads back, and `--save-temps` and `--dryrun`; ptxas's
  `-Xptxas -v` is not one), or with an options file, which may hold any of them. A quoted include
  is looked up beside its includer and then in the `-I` directories, an angled one in those
  directories only. The flags are read as nvcc applies them, `NVCC_PREPEND_FLAGS` and
  `NVCC_APPEND_FLAGS` included, so a `-G` there counts. A forced include (`-include`,
  `--pre-include`) or an `#include` of a macro name may bring in a file the scan cannot name, so
  either takes the two steps, and so does a `-D` or `--define-macro` whose value holds the keyword
  (`-DPTX_ASM=asm`). The dry run's answer is remembered per command shape, and the release check
  runs before every lookup. Every other compile takes the one step unchanged.

The Inline SASS attribution work that builds on this is covered in
[INLINE_SASS_CONTRACT.md](INLINE_SASS_CONTRACT.md).
