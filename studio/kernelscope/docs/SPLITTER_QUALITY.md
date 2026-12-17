# Splitter quality: is a split line worth its line?

The splitter rewrites each statement of a kernel into one line per sub-expression, so that the
SASS pane can point at the part of a statement an instruction computes. This page says how the
quality of that split is measured, which kinds of split line used to own nothing, and the rules
the splitter now follows because of them. The parse modes it runs in are in
[PARSE_MODES.md](PARSE_MODES.md).

## The bar

A split line must correspond to something you would point at in the SASS. Fewer split lines is
not the goal: a change that deletes split lines which did own instructions is a regression, and
the meter is built so that it shows up as a fall in `sass_attributed_pct`.

The number that decides it is how many split lines own zero SASS instructions. Those lines
mislead the reader, because the splitter put a name and a comment on screen claiming "this is a
step of the computation" and there is nothing in the machine code to point at.

SASS identity stays the gate. A splitter change that improves the meter and perturbs identity is
worthless, so every change must also pass the llm.c SASS-identity gate
(`extra-tests/kernelscope/test_ci_verify_llmc.py`, whose judgement lives in
`studio/kernelscope/scripts/ci_verify.py`) and the second corpus (`studio/kernelscope/scripts/validate_corpus2.sh`). The meter itself
deliberately does not check identity.

## The identity gate and how it avoids passing vacuously

`studio/kernelscope/scripts/ci_verify.py` splits the eleven llm.c `dev/cuda` files that `studio/kernelscope/examples/llmc/dev_cuda`
carries, compiles each split and its original, and requires the 55 device kernels pinned in
`studio/kernelscope/scripts/ci_expect_llmc.txt` to be SASS-identical. It runs two stages over the same corpus: the
single-file stage (`split_source`), which leaves headers untouched by construction, and the
whole-tree stage (`split_tree`), which is what the product runs and which also rewrites
`common.h`. Each way the gate once could pass without proving anything is now a tested function
(`extra-tests/kernelscope/test_ci_verify.py`):

- The expectation is the set of `(file, mangled symbol)` pairs, not a count, because swapping
  one kernel for an unrelated identical one keeps the total at 55. A pinned kernel that stops
  being compiled is reported as missing, and `EXPECT_KERNELS=0` is refused.
- An allowed divergence (`KNOWN_DIVERGENT`) is keyed by arch, parse mode, stage, file and symbol,
  and fingerprinted by its instruction counts, the first differing row and that row's opcodes, so
  that a different divergence in the same kernel fails. The fingerprint pins only the shape at the
  first difference, not the whole divergence. The table is empty today: every pinned kernel is
  identical in both parse modes.
- ELF section differences that the metadata proof cannot attribute are accounted for separately,
  and each allowed divergence declares the sections it drags in. This is needed because
  `_prove_metadata_diffs` is all-or-nothing per file, so when one kernel genuinely differs, the
  path-derived sections such as `.strtab` arrive unproven with it.
- `SKIP_TREE=1` prints `INCOMPLETE` and exits with status 2 rather than passing.
- The tree stage requires every verified file to rewrite a project header, not just one of them.

## Running the meter

`studio/kernelscope/scripts/splitq.py` splits each file with the repository's splitter, compiles the split with
`nvcc -lineinfo -cubin`, disassembles it with `nvdisasm -gi` and joins each instruction to a
split line. It needs nvcc but no GPU.

```bash
studio/kernelscope/scripts/splitq.py --arch sm_89 --json before.json studio/kernelscope/examples/llmc/dev_cuda/*.cu
# make the change, then
studio/kernelscope/scripts/splitq.py --arch sm_89 --json after.json studio/kernelscope/examples/llmc/dev_cuda/*.cu
studio/kernelscope/scripts/splitq.py --compare before.json after.json
```

`--parse-mode` picks `shim` (the default, as the gate), `cuda` or `auto`; `--arch-for
NAME=ARCH` overrides the arch of one file; `--split-builtin-reads` measures with builtin reads
split, which is what a serve build does by default (see "Bare builtin reads" below). Its tests
are in `extra-tests/kernelscope/test_splitq.py`.

### What it measures

- **owns** means that the instruction's deepest inline frame is this line. That is the join the
  SASS pane uses, so it is the headline number.
- **touches** means that the line appears anywhere in the instruction's `nvdisasm -gi` inline
  chain. `zero_sass_chain` counts lines that are unpointable even through the whole chain.
- **Dead code is excluded.** A `__device__` helper that no kernel in the file calls is never
  emitted, so every split line in it owns zero and no splitter change could fix that. splitq finds
  those by parsing the split source for device-function extents, following its `#line`
  directives so SASS lines and physical lines share one numbering, and marking a function dead
  when nothing in its extent is touched. They are reported separately and not scored.

Each zero-owning line is classified, in this order: `inlined_call` and `inlined_other` (the
work exists but attributes to a deeper frame), `builtin_read` (a bare `threadIdx.x` given its own
line), `bare_read_hoist` (an evaluation-order hoist of a plain variable) and `folded` (CSE'd,
constant-folded or rematerialized code).

## The four kinds of empty line, and what the splitter does about each

When the meter was first run on the llm.c corpus, about half of all live split lines owned no
SASS. Most of those were `folded`, which is what an optimizer does: a split line for a value the
compiler removed can never own an instruction, so the realistic target is not zero. The rest came
from four splitter behaviours.

### Evaluation-order hoists where there is nothing to order

```c
u64 z = t4;
u64 t5 = z;  // z (read kept before (z >> 30): preserves evaluation order)
u64 t6 = z >> 30;
u64 t7 = t5 ^ t6;
```

The hoist exists for a real reason: reading a special register such as `threadIdx.x` after a
right-hand side that hoisted something changed register assignment in one sm_103a kernel. It is
not needed for a plain automatic local whose right-hand side cannot write it, because after
mem2reg that read is not an instruction. The splitter now skips the hoist only when a fail-closed
predicate (`_reorder_safe_local`, with per-function escape sets from `_collect_escaped_locals`)
positively recognises such a local. Builtins, member references, `volatile` and `__shared__`
variables, address-taken locals and right-hand sides that write anything keep the hoist, and so
does anything the analysis cannot recognise.

That last rule matters. In several cases an analysis that could not read what it was looking at
answered "harmless" and dropped an ordering temp, which changes the program. The rule the code
follows is that an unrecognised spelling poisons the analysis, and only positive recognition may license skipping
a hoist:

1. **Operators hidden in macros.** `_unary_spelling` returns `None` for anything that is not a
   recognised C++ unary operator on exactly one side, and a binary operator counts as
   non-writing only on a positive match in `_NONWRITING_BINOPS`. `#define INC(v) (++(v))` or
   `#define SET(v,n) ((v) = (n))` therefore keep the hoist.
2. **Aggregates holding references.** Passing a struct by value does not make it harmless when
   the struct holds a reference member. `_type_may_hold_reference` walks fields and bases from
   the type, answers yes for anything it cannot enumerate (libclang exposes neither fields nor
   bases on a template specialization's synthesized declaration), and is memoised by the
   definition's location and cursor hash.
3. **Shared storage in shim mode.** `_plain_decl_prefix` lexes the declaration from the enclosing
   `;`, `{` or `}` to the end of its own declarator, in a copy of the source with comments and
   literals blanked, and every identifier must be a word of the declared type or the declared
   name. Any other identifier, such as a `#define SMEM __shared__` macro in either position,
   poisons it.
4. **Trace replay.** A trace of a project target replays the split flags of the artifact it
   traces (`trace_split_flags`) and its `split_reverted` record, the statements that verify's
   salvage kept whole, keyed by `splitter.statement_keys`. An artifact without that record
   traces the plain split and says so in `split_replay.note`.
5. **`inline` is not a promise.** Only `__forceinline__` and `always_inline` count as a forced
   inline. Plain `inline` and `__inline__` do not.
6. **The marker cannot hide in a comment.** The declaration specifiers are lexed, so a comment,
   a string or a parameter named `always_inline` does not count as the marker.

### Bare builtin reads split into their own lines

```c
unsigned int t37 = threadIdx.x;  // threadIdx.x
...
unsigned int t38 = threadIdx.x;  // threadIdx.x
```

CSE collapses such reads to one `S2R`, so at most one of the lines owns anything. The splitter's
own default is `split_builtin_reads=False`, because splitting them is not byte-identical
corpus-wide (some `layernorm_backward.cu` kernels change instruction count). A serve build,
however, splits builtin reads unless the request says otherwise: `split.builtin_reads` defaults
to true in `serve/recompile_prepare.py` and `pipeline.build_artifact` defaults
`split_builtins=True`. The verify step's salvage catches a file where that breaks identity. The
artifact records the choice as `split_builtin_reads`, and a trace replays it.

### Loop headers on three lines

```c
for (u32 r0 = t53;
    r0 < N;
    r0 += nwarp * 4) {
```

The splitter keeps the three clauses on separate physical lines on purpose. Most of those clause
lines own real, distinct instructions (the IMAD, ISETP and IADD of the loop), and the three lines
are the only line-granular way to attribute them, so deleting the split would throw away real
attribution.

### `__forceinline__` helpers split internally

```c
float t23 = fhfma((__high2half(w3)), __high2half(ap[3]), acc);  // fhfma(...)
acc = t23;
```

A temp inside a helper often owns nothing at the deepest frame, while its instructions are
reachable through the `nvdisasm -gi` inline chain. Whether to split a forced-inline helper is
decided per helper, without compiling (`split_collect._enter_inline_helper`).
`split_inline_helpers=True` still forces every helper to be split. The splitter enters a helper
unless one of these holds:

- Nothing in the project's device code names it, so the compiler never emits it and every split
  line inside would own zero. The scan lexes the source, so a comment that mentions the name is not
  a call site. In `split_tree` the question is answered across the whole tree after the AST walk,
  because a header helper's only call site is normally in a `.cu` file the header knows nothing
  about.
- Every sub-expression it would emit is a whole call or a no-op hoist, whose SASS attributes to
  the callee's own lines.
- It has nothing to split, or its statements could not be transformed even speculatively.

A helper that computes real arithmetic at its own level is entered. In llm.c's
`softmax_forward.cu`, `reduce_sum_max_op` is such a helper, and entering it moved 141 instructions
of `softmax_forward_online_kernel2` from one whole-statement line onto named sub-expressions.
Helper statements are only parsed fully in `cuda` mode, so a splitter change that touches helpers
should be gated in both parse modes. `studio/kernelscope/scripts/helper_split_probe.py` measures one helper before
and after a change: for one opcode in one kernel, how many split lines its instructions land on,
at what depth, and whether the split still verifies.

## Brace-less bodies

A single statement used directly as the body of a `for`, `if`, `while`, `do` or range-`for` is
collected through `_collect_body`, and when it is split the emission wraps it in braces
(`_StmtXform.wrap`: `{ temps...; stmt; }`). That is semantically neutral and gives the temps a
legal scope. A body that stays verbatim (nothing to split, a parse error, a disabled statement)
gets no braces, so the fallback is byte-identical. A header clause is never mistaken for the body
(`_body_min_offset`, which finds the closing parenthesis by lexing), and a wrapped body is exempt
from the goto and switch jump guard because its temps are scoped by the braces. Before this,
`for (int o = 16; o; o >>= 1) v += __shfl_down_sync(~0u, v, o);` could not be split at all.

## Records and templates

A kernel whose arithmetic is on `__nv_bfloat16` or `__half` values, or that is a template, used
to get almost no split lines. Three rules changed, each without relaxing the identity bar
([MAPPING_GAPS.md](MAPPING_GAPS.md) tells the whole story of the kernel that prompted them):

1. **A trivially copyable record may be named.** `_record_value_copyable()` requires no
   user-written copy or move constructor, assignment or destructor, nothing virtual, no reference
   member, and the same for every base and member. Anything unresolvable answers no.
2. **A template-dependent expression may be split.** libclang exposes only the template's
   pattern, so inside a template every expression touching a parameter has a dependent type.
   Three exact rules replace the old refusal: an array's element type is not dependent just
   because its bound is (`_array_element_type`), an unresolved-overload operator is still an
   operator whose token is in the source (`_unresolved_op`), and a dependent result may be named
   by `auto` where the composition is exact (`_is_dependent` at the temp sites).
3. **A `constexpr` initializer is never split, and a temp never inherits `__restrict`.**

Record temps were a clean gain on the meter. Dependent splitting costs some zero-owning lines,
mostly pointer arithmetic inside `template <typename T>` kernels that folds into an `LDG`
address. That cost is accepted, because the same lines were already emitted for the non-template
variants of those kernels, and the alternative is a tool whose attribution works only when a
kernel is not a template.

The salvage cache keys on `splitter.transform_fingerprint()` as well as on arch, flags, parse
mode, shim fingerprint, verify scope and focus set. A salvage verdict ("splitting statement 17
diverges") is a fact about the transform, so without the fingerprint in the key a warm work
directory keeps serving the old verdicts after a splitter change. Any future splitter change
relies on this.

## A statement that a macro argument supplies

In `#define LOOP(CALL) for (...) { CALL; }` used as `LOOP(p[i] += 1)`, the `CALL;` statement in
the expansion is the argument's text, and libclang gives it an empty extent at the start of the
use. That empty range once looked disjoint from the use's own transform, so the splice emitted
the whole macro use twice: a compile error when the body declares variables, and a loop that runs
twice when it does not. A target with an empty extent is now skipped, and `_splice_file` raises
when a transform starts before the previous one ends, so no other shape can rewind silently.
Every kept transform, on the split path and on the tracked-verbatim path (`_track_unparsed`),
passes one test (`clashes` in `_apply_xforms`): no overlap with a kept range, and no empty range
at or inside one. That second path matters because a parse error inside a multi-statement macro
use reaches every statement of the use, which share its range.
