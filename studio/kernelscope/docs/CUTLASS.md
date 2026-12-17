# CUTLASS attribution and splitting

`lineinfo-split` handles CUTLASS in two very different regimes. The first is
shipping and tested; the second is an experiment whose result is **NO-GO** for
naive productization.

## 1. Attribution mode (works, tested)

`tests/cutlass/gemm_sgemm.cu` instantiates `cutlass::gemm::device::Gemm`
(SIMT SGEMM) and launches it. The `.cu` contains **no device code of its own**;
the emitted `__global__` kernel lives entirely in CUTLASS headers. The pipeline
compiles it (~1.3 s, `-I work/cutlass/include`), gets one kernel of ~2.3 k SASS
instructions, and every instruction is attributed via `-lineinfo` to a
`cutlass/*` header line. Nothing is split; the artifact just surfaces *which
library-header lines each SASS instruction came from*. This is the intended
library-attribution use and it is solid. `extra-tests/kernelscope/test_cutlass_attribution.py`
tests how `pipeline._collect_library_files` ranks and embeds the headers. The
whole build needs a CUTLASS checkout under `work/cutlass`, which the test
suites do not fetch, so no automatic test runs it.

## 2. Experiment: splitting device code INSIDE CUTLASS

**Question.** If we treat the CUTLASS include tree *itself* as the project
(`--project-root work/cutlass/include`) and run the whole-tree splitter over it,
how much splits, does the SASS-identity guarantee hold end-to-end, and what
breaks?

**Harness.** `scripts/cutlass_split_experiment.py` (one command, reproducible).
It copies the SGEMM TU to `<include_root>/_lis_driver.cu` (the splitter requires
the main TU under the project root), runs `splitter.split_tree` in **cuda parse
mode** over the project-file closure, then compiles ORIGINAL vs SHADOW(all-split)
and diffs per-function SASS.

### Findings table

| Metric | Value |
|---|---|
| Parse mode | `cuda` (real CUDA headers) |
| Parse + split wall | ~5 s |
| Files in project closure | 227 |
| Files with device candidates | 180 |
| **Candidate statements (tree-wide)** | **20,483** |
| — actually split | 2,743 |
| — tracked-verbatim (couldn't split) | 17,584 |
| — skipped | 0 |
| Parse notes | 3 (see below) |
| Original compile | 1.4 s, ok |
| **Shadow (all-split) compile** | **FAILS — 51 errors (nvcc-capped)** |
| Distinct broken sites (within the cap) | 38, across **9 files** |

**Parsing is remarkably clean.** cuda mode parses the entire CUTLASS closure
with only **3 notes** — a generic "1 parse error in project sources" and two
macro-expansion extent escapes in `cute/algorithm/functional.hpp` (correctly
degraded to tracked-verbatim, not mis-split). No unknown cursor kinds, no extent
blow-ups. The front end is not the problem.

### The SASS-identity guarantee never gets a chance

The all-split shadow tree **does not even compile** (51 errors, nvcc's default
cap — the true count is higher). SASS-identity is therefore moot: you can't diff
machine code that doesn't build. In principle `split_tree_verified`'s
per-statement fallback would disable each offending statement (degrading it to
tracked-verbatim) and re-verify. But that fallback is **one isolated compile per
candidate = ~20,483 compiles ≈ 7.8 h** at ~1.4 s each — and each iteration also
re-parses the whole closure. It is computationally infeasible here. Per the
experiment's stop rule (fallback > ~20 compiles), we report the projection
rather than run it. The guarantee's *design* is sound (worst case degrades to
the original tree); its *cost model* assumes tens of candidates, not 20 k.

### Failure taxonomy (what breaks, and why)

The 9 broken files are all template-heavy headers. Only ~2,743 of 20,483
candidates were transformed at all, and a handful of transformed statements
poison their whole header. Root causes, in order of frequency:

1. **Dependent/nested type name as a temp declaration type** (`identifier "X"
   undefined` + cascading `expected ";"` + `_tN undefined` — ~34 of 51 errors).
   The splitter types a value temp with libclang's deduced type *spelling*,
   which is a nested/dependent name not usable as a standalone identifier in the
   template pattern's scope. Two-phase lookup rejects these **at parse time even
   for uninstantiated templates**, so you cannot dodge them by only splitting the
   instantiated path.

   `cutlass/gemm/threadblock/threadblock_swizzle.h` — before / after:
   ```cpp
   auto n = tiled_shape.n();            // original
   Index _t2 = tiled_shape.n();  auto n = _t2;   // split: `Index` not in scope
   ```
   `cutlass/arch/mma_sm50.h` (SIMT MMA), `d[0] = a[0]*b[0]+c[0];` becomes five
   temps typed `value_type _t0 = a[0]; ...` — `value_type` undefined here.

2. **Inline-asm operands must be scalar** (12 errors, `cutlass/numeric_conversion.h`
   FP8 pack/unpack). Splitting hoists operands feeding `asm(... : "r"(x))` into
   packed `Array<>` temps; the asm constraint then binds a non-scalar. Inline
   asm blocks are hostile to operand hoisting.

3. **`?:` lowered to `if/else` breaks `constexpr` functions** (3 errors,
   `cutlass/array.h`, `cutlass/fast_math.h`). The splitter rewrites a ternary
   into an uninitialized temp plus branch assignments; inside a `constexpr`
   function nvcc rejects the uninitialized declaration
   (`floor_pow_2`: `unsigned int _t7; if (...) _t7 = ...`).

4. **Constant-expression contexts** (8 errors, `numeric_conversion.h`). Hoisting
   a sub-expression into a non-`constexpr` temp breaks a use that needs a
   constant value (template arg / array bound).

5. **Precedence / reconstruction bug** (2 errors, `conv2d/3d_problem_size.h`).
   `return !(*this == rhs);` was rewritten as `bool _t15 = !*this == rhs;`
   i.e. `(!*this) == rhs` — a **semantic change** from dropped parentheses. Here
   it happens to fail to compile (caught); in a permissive context it would be a
   silent miscompile that only the SASS diff would catch. Worth a bug ticket
   against the unary-operator splice regardless of the CUTLASS verdict.

### Verdict — NO-GO for naive vendored-library splitting

Three facts drive it:

1. **Scale breaks the safety net.** One TU pulls in 20,483 device-statement
   candidates across 180 headers. The per-statement verified fallback that makes
   splitting *safe* costs ~1 compile each (~7.8 h) and is infeasible at this
   scale — so you'd be forced to ship an *unverified* split, violating the core
   "never claim safe without the diff" invariant.

2. **A few bad statements poison whole headers, at parse time.** The dominant
   failure (dependent-type temp declarations) is a two-phase-lookup parse error
   that fires even for uninstantiated templates. You cannot cheaply scope the
   split to "only the instantiated kernel path" to sidestep it — the rewritten
   header must parse as a whole.

3. **Splitting is inherently unsafe in the exact constructs CUTLASS is built
   from**: dependent types, inline PTX asm, `constexpr` metaprogramming,
   constant-expression contexts. These are not edge cases in CUTLASS; they are
   its substance.

**What would make it PARTIAL/GO later** (not attempted here): (a) type value
temps with `auto`/`decltype(auto)` instead of a deduced type spelling — likely
removes the single largest failure class; (b) never split statements inside
`constexpr` functions, inline-asm statements, or constant-expression contexts
(detectable from the AST); (c) fix the unary-operator precedence bug (finding 5);
(d) make verification tractable by splitting only per-header and caching parses,
not one whole-tree compile per candidate. Until at least (a)–(c) land and the
verification cost model is redesigned, whole-library splitting stays NO-GO.
Library **attribution** (§1) remains fully supported and is the right tool for
"which CUTLASS lines produced this SASS."

### Reproduce

```bash
PYTHONPATH=src .venv/bin/python scripts/cutlass_split_experiment.py
```
