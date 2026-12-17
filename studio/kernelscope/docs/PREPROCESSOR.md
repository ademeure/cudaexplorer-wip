# Macros, `constexpr`, and the trace

This document says what the splitter does with preprocessor macros and with
`constexpr`. Read it before you change `tr()`, `_walk_collect`, or any
instrument probe.

## Why the trace path found these first

The split path has a safety net. `split_verified` compiles the split file,
compares SASS, and puts a bad statement back verbatim. A macro that breaks
one statement therefore costs attribution, not a build.

The INSTRUMENT path has no such net. `trace` splits once, adds `__lis_probe`
calls, and compiles the result. One broken statement fails the whole capture
with "could not build driver".

A real kernel found six defects at once on 2026-08-27: a PTX-inline bandwidth
benchmark with `#define`, `#if`, `if constexpr`, and a `constexpr` function.
`extra-tests/kernelscope/test_preprocessor_constexpr.py` pins all six.

## Rule 1 — a macro USE is one leaf

Inside an expansion there is no source to cut. Every node either carries the
`#define`'s own byte offsets, or collapses to a zero-width range at the point
of use. Both map back to the same use.

So the splitter stops at the use and keeps its text whole:

```cuda
#define VEC_IDX(idx) (idx)
C + VEC_IDX(i + u * stride) * PTX_DWORDS
```

becomes one leaf, `VEC_IDX(i + u * stride)`, inside the normal split of the
rest of the statement.

Two failures made this rule necessary:

- The old code kept the macro NAME only, so `VEC_IDX(i) * PTX_DWORDS` came
  out as `VEC_IDX * PTX_DWORDS`. `VEC_IDX` alone is an undefined identifier.
- Descending into the expansion emitted the same use once per sub-node, with
  no operator between them: `IDX(i, 0)  IDX(i, 0)`.

The rule also keeps evaluation right. `#define TWICE(x) ((x) + (x))`
evaluates its argument twice, and the whole use keeps doing that.

`_macro_leaf_text` decides. It reads the transparent wrapper the walk
descended through, and asks the preprocessing record
(`MACRO_INSTANTIATION`, `_macro_use_ranges`) when there is no wrapper. The
record is exact: a raw byte scan cannot tell a macro argument's parenthesis
from one inside a string literal. The map is built on first need and cached
on the translation unit, because the walk behind it reads about 10k cursors.

One use is one leaf ONCE per statement. Clang gives every argument a macro
expanded to the SAME invocation extent, so `#define TWO_ARGS(x) (x), ((x)+1)`
used as `add3(TWO_ARGS(x++), x*3)` re-emitted the invocation per argument —
a five-argument call that incremented `x` four times. A second claim on one
expansion refuses the statement (`tr`), and two call arguments that share a
source range refuse it too (`_split_args`).

**Cost:** the splitter no longer splits sub-expressions of a macro ARGUMENT.
That text stays verbatim and still maps through the statement's own Part.

## Rule 2 — `if constexpr` carries no probe

`if constexpr (C)` needs `C` to be a constant expression. `__lis_probe` is an
ordinary device function, so a probe inside `C` makes nvcc answer
"expression must have a constant value".

The hoist is just as wrong. `bool t = C; if (t)` drops the `constexpr` and
turns a compile-time branch into a run-time one.

`_walk_collect` marks such a condition and
`make_xform` returns it verbatim with no probe and no operand probes. The
test reads the source between the `if` and the condition. It is deliberately
loose: a false positive keeps one condition verbatim, a false negative emits
code nvcc rejects.

### Accepted limitation: the discarded branch is still instrumented

The branch an `if constexpr` throws away keeps its split and its probes. Its
sub-expressions can never fire, so a trace shows them with no values. In the
`ptx_bandwidth.cu` reproducer that is 96 of 119 sub-expressions: the kernel
has three `mode` branches and only one is live.

This is safe. A discarded branch in a non-template function is fully checked
by nvcc either way, so the probes compile; and no code is generated for it,
so they cost nothing at run time. What it costs is READING: a viewer cannot
tell "this branch is dead" from "this run did not reach it".

It stays this way on purpose (a design decision of 2026-08-27). Naming the taken
branch needs a constant evaluator, and the python libclang bindings expose
none — `clang_Cursor_Evaluate` is absent from `clang.cindex`. Guessing the
value from the source is exactly the kind of heuristic this splitter refuses.
Reaching the C API through ctypes, or reading the compiled cubin's line
table, would work; neither is worth doing before the reading problem is
actually in someone's way.

`test_the_discarded_if_constexpr_branch_is_still_instrumented` pins it, so
the day it changes, it changes on purpose.

## Rule 3 — a `constexpr` function body stays whole

```cuda
__device__ constexpr int square(int v) { return v * v; }
constexpr int s = square(3);          // needs square to stay constexpr
```

A split body holds a declaration and a probe call, so the function stops
being usable in a constant expression. One split of `square` breaks every
`constexpr` use of it in the program, not only the call that was split.

`_is_constexpr_fn` matches `constexpr` or `consteval` in the source between
the declaration and its body. Such a function is skipped whole, with a note.
Tokens are not used here: a declaration that starts in a macro (`__device__`,
`__global__` in shim parse mode) tokenizes to nothing.

The specifier itself may BE a macro (`#define DEVICE_CX __device__
constexpr`), which no scan of the source can see. Every macro used in that gap
is therefore resolved back to its `#define` and read there
(`_macro_constexpr_probe`, `_macro_def_constexpr`). The same probe answers for
`else if IF_CX (B)`.

## Rule 4 — a statement that spans a directive stays verbatim

```cuda
float acc = a
#if FAST
    + b * 2.0f
#else
    - b * 3.0f
#endif
    ;
```

Two things go wrong if the splitter rewrites this statement. The operator
scan reads the `#` of `#if` as the binary operator and emits `a # t8`. And
the rewrite replaces the statement's whole byte range, which DELETES the
`#else` half — so the emitted file is correct only for the `-D` set it was
parsed with.

`_crosses_directive` finds any line whose first non-blank character is `#`,
reading the source with comments and string literals BLANKED. Both spellings
matter: a comment before a directive is legal, because comments become
whitespace before the preprocessor runs, so `/* branch */ #if X` IS a
directive line — judged on raw bytes it was not, and the rewrite swallowed the
`#else` half. A line starting with `#` inside a raw string literal is NOT a
directive, and on raw bytes that refused a splittable statement and dropped
every value on it. The lex is taken only when the range holds a `#` at all.

It reads the range the transform would REPLACE (`xf.start:xf.end`), not the
target cursor's own extent: an `ifhoist` target is the whole `if` statement
while only its condition is rewritten, so testing the cursor would refuse
every `if` with a directive anywhere in its branches. `make_xform` then
returns the statement verbatim, with no probe, or drops the target when the
verbatim form is not guaranteed. A `#` after anything else on the line (a
string literal, a `##` paste inside a macro body) does not match.

Directives BETWEEN statements are untouched. `#ifdef SYNC ... #endif` around
a whole statement inside a loop body, and `#define` / `#undef` inside a
function, all keep working.

## Rule 5 — an unreadable operator is not an operator

`_op_between` now accepts only a real binary-operator spelling
(`_BINOP_SPELLINGS`) from the token between two operands. Anything else there
returns the empty string, and `_tr_binary` and the compound-assignment path
keep the node verbatim. Without this a `#` was read as the operator, and a
missing token emitted two operands with nothing between them (`acc  t0;`).

An operator BEHIND a macro (`#define ADDEQ +=`) puts no punctuation token in
that gap at all. There the raw text is kept when it is a single identifier:
the macro name re-expands to the same operator, so `acc ADDEQ t0;` is right.

## What still holds

`verify` reports SASS IDENTICAL at sm_90a for all four reproducer kernels
(`tests/kernels/ptx_bandwidth.cu`, `pp_macros.cu`, `pp_directives.cu`,
`pp_constexpr.cu`), and `trace` captures records for each one on a real GPU. The rules above only ever move a statement toward verbatim, so
they cannot change machine code that the verifier already accepted.
