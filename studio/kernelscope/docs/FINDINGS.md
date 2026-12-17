# Findings

This page records what the split's experiments established and why the splitter and its verifier work the
way they do. The counts below were measured with libclang 18 and a CUDA toolkit older than the current
CUDA 13.5, on the kernels in `studio/kernelscope/tests/kernels/` and on public real-world kernels. Treat
them as the evidence behind the rules, not as a current benchmark. To check a kernel of your own, run `python -m lineinfo_split.cli verify <kernel>.cu`.
`studio/kernelscope/scripts/validate_real_kernels.sh` and `validate_corpus2.sh` fetch the public corpora
and verify them again.

## 1. Splitting is codegen-preserving

Compiling the original and the split source with identical flags and comparing the result gave
byte-identical SASS on every sample kernel, at every architecture and every `-Xptxas -O0` to `-O3` level
that was tried (60 of 60 configurations). This confirms the hypothesis in [DESIGN.md](DESIGN.md):
introducing scalar `auto` temporaries in evaluation order does not change `ptxas` output. The optimizer's
SSA form rebuilds the same value DAG, so FMA contraction, common-subexpression elimination (the two `a[i]`
loads in `complex_math` collapse to one `LDG`) and scheduling are unaffected. Only the line table changes.

## 1b. What "identical" proves

Instruction text from `nvdisasm -g` is not enough. It does not print the scheduling control bits (stall,
yield, barriers, wait mask and reuse, bits 105 to 125 of each 128-bit word), branch target addresses (only
renumbered `.L_x_N` labels) or any data that the cubin carries. A device `assert` shows the gap: changing
only whitespace inside its expression leaves the instruction text and encodings identical, but the
stringified expression in `.nv.global.init`, which the failure message prints at run time, differs.

So `verify_equivalence` proves machine-code identity in three tiers, and the fallback ladder
(`split_verified`, `split_tree_verified`) accepts nothing less:

1. per-function instruction **text** (which gives a readable `first_diff`);
2. per-function **128-bit encodings** (`nvdisasm -g -hex`, in the same pass), which also catches a branch to
   a different place whose label text happens to match;
3. **every ELF section byte for byte**, which also closes every parser corner (a silently dropped row,
   duplicate section names, a change of layout only), because the raw `.text.*` bytes are compared, not a
   parse of them.

When every non-debug section of the two cubins is byte-identical (a build's "twins",
`nvtools.declare_twins`), tiers 1 and 2 follow from tier 3, because identical code bytes are identical
instructions and encodings. The proof then reads only the two section maps and runs no nvdisasm, counting
one instruction per 16 bytes of each `.text.*` section (`verify._text_rows`). One twin's listing is rendered
from the other's `-gi -hex` listing (`twin_listing.render_listing`), byte-identical to nvdisasm's own. When
an inline SASS edit changes only the scheduling bits of a cubin that the oracle gate accepted, the new
cubin's listings are rendered the same way from the accepted cubin's, with the changed words' high halves put
in (`nvtools._ctrl_rendered`). When nothing can be rendered, nvdisasm runs as usual.

**Sections allowed to differ.** The list is derived from evidence, not guessed. Across every verified pair
in the test corpus and the real-kernel corpora, the only sections that ever differ are `.debug_line`,
`.debug_str`, `.nv_debug_line_sass`, `.nv_debug_ptx_txt`, their `.rel` and `.rela` relocation sections and
their `.nv.merc.*` mirrors (on sm_103a). These are the line and debug metadata that the split exists to
change. Two other classes of difference are not on the list and need a proof each time:

- **Path-derived metadata**: `.nv.global.init` (assert and `__FILE__` path strings) and `.symtab` or
  `.strtab` (nvcc's module-id embeds the file name). Both compiles of a proof go through one symlink
  (`proof_link.py`), so the original and the split tree see byte-identical command lines, and these
  sections do not differ for that reason.
- **Toolchain nondeterminism**: for some translation units, recompiling the byte-identical original changes
  `.strtab`, `.debug_str` or `.nv_debug_ptx_txt`, because nvcc's module-id gains a per-invocation suffix.
  So nvcc is not byte-deterministic at the symbol-name level for such files. Such a difference is accepted
  only under a length-validated module-id mask, with a proof that the mask covers the toolchain's own noise
  on that very file (`EquivReport.nondet_proof` is `modid-hash` or `self-witness`). `.symtab` entries are
  compared structurally, never by raw offset bytes.

Accepted differences are reported in the `EquivReport` (`nondet_metadata_diffs`) and in the verified note,
never silently. Anything else makes `identical=False`, with per-section evidence in `section_diffs` (sizes
and the first differing byte offset).

## 2. The granularity win

`complex_math`'s compute line `c[i] = a[i]*b[i] + d[i]*a[i] - b[i]/d[i];` shows what the split buys. In
the original build, the expression's 27 instructions are one indistinguishable blob on a single line. In
the split build they spread across 9 lines, each tagged with its sub-expression, so a profiler can point at
the divide (13 inline instructions) rather than the cheap adds and multiplies (1 each) or the loads (2 to 4
each). The function's attribution points rose from 5 to 13 source lines.

**A limitation.** The floating-point divide's slow path (`FCHK`, Newton-Raphson and scaling, about 119
instructions here) is attributed by `ptxas` to the function's closing brace in both builds. Splitting does
not move it onto the divide's line, because it is compiler-generated helper code emitted outside the
statement's line range. So for divides and transcendentals the inline fast path is attributed precisely,
but the slow-path tail is not.

## 3. Practical notes

- Use `nvdisasm -g` for the mapping between SASS and lines, because `cuobjdump -sass` does not emit inline
  line markers. Parse the `//## File "...", line N` markers while tracking the current `.text.<func>`
  section (`.sectioninfo` and `.sectionflags` share the `.section` prefix).
- With `-lineinfo -O3`, scheduling interleaves instructions from different source lines, but each
  instruction still carries its own originating line, so sub-expression attribution survives reordering.

## 4. Why the rules are what they are

**Front-end (PTX) identity is the real criterion.** A split preserves codegen exactly when the front end
(cicc/NVVM) can trivially optimize it back into identical PTX, and PTX identity then gives SASS identity
downstream. Comparing PTX found a bug that SASS-only testing had hidden: a 2-D subscript `As[y][k]` hoisted
the intermediate `As[y]`, a C array, into a by-value temporary, which is not valid C++. The fix is the rule
that a non-scalar or array intermediate is never value-temped, so multi-dimensional indexing collapses to
one scalar load. The shipped guarantee still gates on SASS identity, the property the profiler consumes,
with PTX identity as the design target.

**`#line` directives keep line numbers.** `assert()` and `__LINE__` embed the source line as a constant in
SASS, so inserting split lines naively would shift every later line and change the machine code. The
splitter gives split temporaries unique logical lines in a high range and resets with `#line` after each
block, so the original code keeps its exact line numbers.

**Real kernels.** Splitting the device kernels of Karpathy's llm.c and of public samples (flash-attention,
cooperative groups, CUB) found these classes of bug, each since fixed:

- The parse shim must stub the whole CUDA ecosystem (`cublas_v2.h`, `cuda_bf16.h`, `cooperative_groups.h`
  and others), not just the runtime, because one real ecosystem include pulls in the real
  `host_defines.h`, which redefines `__global__` and silently disables device-function detection.
- Stub types must be real declarations (`__nv_bfloat16` as a struct), or clang's error recovery guesses
  template arguments and the emitted declaration type is wrong. An overloaded `operator[]` needs its own
  handling: reads split like subscripts, and a store target's index splits while the object stays as
  written.
- Only device functions are split, never host code.
- A temporary's declared type must not trust clang's CUDA compatibility headers where they disagree with
  NVIDIA's. clang declares `clock()` as returning `int` while nvcc's headers return a 64-bit `clock_t`, so an
  `int` temporary truncated the clock. An `auto` temporary, deduced by nvcc, is byte-identical.

**Store-index splitting is on.** The index of a store target (`out[i*stride + off] = v`) is split, with its
sub-expressions hoisted just before the store, while the base pointer stays as written and the
`base[idx_t] = value` shape is kept. An early version kept the whole store address verbatim, because
splitting it reordered register assignment. That divergence turned out to come from the order in which
hoisted temporaries were emitted, and after the emission order was fixed, store-index splitting added no
divergence anywhere in the corpus. It is gated by `split_store_index` (default `True`). The remaining
arch-specific scheduling ties seen in the corpus (one for-init hoist on sm_103a, one `if` hoist on sm_120)
are absorbed by `split_verified`'s per-statement fallback.

**Builtin reads are not split by default.** Giving each builtin special-register read (`threadIdx.x`,
`blockIdx.x` and the rest) its own line was tried behind `split_builtin_reads=True`. It was identical on
the test kernels and on the public samples, but changed the code of five llm.c `layernorm_backward`
kernels: naming the read let NVVM reuse a value that the original recomputed, which changed instruction
counts and register allocation. Because a default transform must be identical outright, not identical after
fallback, the flag stays `False`. Run `cli verify` on your kernel before you turn it on.

**Register mapping.** Optimized code carries no compiler map from registers to variables, because
`ptxas` refuses to combine optimization with `-G`, and `-lineinfo` has no column information. So splitting
is required for sub-line attribution, and the optimized register map (`regmap.py`) is a labelled best
effort ([REGISTER_MAPPING.md](REGISTER_MAPPING.md)).

## 5. SASS attribution coverage

Not every SASS instruction links to a source sub-expression (`part`), and a null `part` must be explained,
never hidden. A sweep over the test kernels classifies every instruction with no part into exactly three
categories:

- **(a) Library or toolkit header.** The instruction's file is not a project file: inlined library code that
  the split never touches (cooperative groups, CUTLASS, libcu++ and CUDA intrinsics). Its source is shown
  through `library_files` (embedded) and `library_files_index` (ranked, with reasons for any skipped file).
- **(b) A project line with no sub-expression.** In the sweep every such instruction fell on a line that
  cannot carry a part: a closing brace (the epilogue, store-address arithmetic and any slow path that
  ptxas parks there), a function signature (one prologue instruction per kernel) or a loop header's
  back-edge branch. None was a part that existed but failed to map.
- **(c) Bare.** The instruction has no `-lineinfo` source line at all.

Category (b) has an anchor. The splitter emits an exact `line_map` (split physical line to original line),
and the pipeline stamps every project row with `src_line`, so the UI anchors a row without a part to its
original statement. `crosscheck_line_map` compares those rows with the original compile's line info, and the
artifact's note says whether all agree. A statement with a parse error inside it is tracked verbatim, as a
statement-level part with a note naming the diagnostic, rather than dropped from the map.

Each `functions[fn]` in the artifact carries an `attribution` block with the exact partition
`{insns, part_mapped, line_only_library, line_only_project, none}`, and the artifact has a note for any
function below 100% part coverage that points at the embedded `library_files` when the library share is
large. Library headers are embedded on the normal pipeline path, not only in the CUTLASS mode.
