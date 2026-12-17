# How a real kernel maps: the attribution and splitter rules behind it

A real project kernel, an FP8/BF16 DeepSeek V4 decode kernel written as a
C++ template, once linked 0 of its 920 SASS instructions to a source
sub-expression. Seven separate rules were missing or wrong. With them in
place, 919 of 920 instructions link to a sub-expression, and every row has a
source-line anchor. The one row left unlinked is the function-signature line,
a prologue row with no sub-expression, which is correct.

This page states each rule, why it is needed, and where the code is. The
splitter's general design is in [DESIGN.md](DESIGN.md), its quality bar and
meter in [SPLITTER_QUALITY.md](SPLITTER_QUALITY.md), and the inline-frame half
of attribution in [LINEINFO_ATTRIBUTION.md](LINEINFO_ATTRIBUTION.md).

## 1. A project file is known by every spelling under every root

Both sides of the identity proof compile through one symlink per build,
`<kdir>/proofroot-<sha8>` (`proof_link.mint_proof_link`), because the proof
needs byte-identical argv as given. nvcc embeds a path as given, so the
cubin's line table names the link. The link is removed when the build ends
(`release_proof_link`), and `realpath` of a path whose directory is gone
returns the path unchanged. A check of "project or library?" by
`os.path.realpath(p) in project_paths` therefore failed once the link was
gone, every project row looked like a same-named library file, the basename
was declared ambiguous, and the rule that refuses an ambiguous basename then
linked nothing at all. It also turned off the project-first inline resolution,
so instructions inlined from `cuda_bf16.hpp` were not given back to the
project frames they were inlined into either.

The rule: `pipeline_rows.project_path_index()` registers every spelling of
every project file under every root a compile could have used (the shadow
tree, the real tree and this build's proof link), and `project_file_label()`
tests a line-table path both resolved and plainly normalised. The answer does
not depend on whether the link still exists. A library path with the same
basename still counts as a collision, so the refusal to guess stays.

## 2. A statement that spans lines claims its continuation lines

A part is keyed by one `#line` number, but a statement the splitter emits
verbatim keeps its original line breaks, so the SASS line table can report any
of the lines it covers:

    223:  tap[idx] = __float2bfloat16_rn(          <- the part's key
    224:          __bfloat162float(wv_prev[idx]) * inv_sh[t]);

`pipeline_rows.extend_multiline_parts()` claims a continuation line for a part
only when that line really is the part's own emitted text. The physical line
after the part's `out_line` must carry the next logical line number and be
byte-equal to the original line it claims, so a line the emitter synthesized
inside the span (a ternary lowering's `} else {`, a hoisted temp) is never
taken. A hoisted temp is always one emitted line, so it is excluded outright.
Exact single-line claims always win, so nothing already mapped is
overwritten.

A multi-line verbatim part whose physical line was shifted by earlier
splitting is skipped, which leaves an avoidable null. That cannot happen in
the tree path the product uses, where every emitted region carries a `#line`.

## 3. Records with a trivial copy get value temps

Value temps used to be minted for scalars only, so nothing that produced a
`__nv_bfloat16`, `__half`, `__half2` or `cg::grid_group` could be named. The
two reasons were real: a temp of class type adds a copy, which is observable
for a non-trivial copy constructor, and a class type's spelling is not
reliably namespace-qualified under the real-CUDA parse.

`_record_value_copyable()` answers the first exactly. A record whose copy is
compiler-generated (no user-written copy or move constructor, copy or move
assignment or destructor, nothing virtual, no reference member, no volatile
member, and every base and member the same) copies with no observable effect.
Anything it cannot resolve answers no, never a guess. The second reason is
answered by declaring every non-scalar temp `auto`, which deduces the prvalue
type exactly.

## 4. Template bodies split by exact rules

libclang exposes only a function template's pattern, never an instantiation.
Inside `template <int D, int T>`, every expression that touches a template
parameter types as `<dependent type>`, and an unresolved operator arrives as a
`CALL_EXPR` with an `OVERLOADED_DECL_REF` child rather than as an operator.
Three exact rules let template bodies split:

- `_array_element_type()`: a dependent bound does not make the element type
  dependent. `float[T]` is an array of `float` for every `T`, so `acc[t]` is
  a `float`.
- `_unresolved_op()` reads the `CALL_EXPR` shape for what it is: the operator
  comes from the source text of the `OVERLOADED_DECL_REF` child, and the
  operands are the other expression children in source order.
  `_tr_unresolved_op()` splits both operands and composes `lhs OP rhs`. Only
  composable operators take this path. Assignment, comma, `&&` and `||` have
  sequencing the composition would not keep, so they stay verbatim.
- `_is_dependent()` at the temp sites: a dependent result may be named by an
  `auto` temp where the composition is exact (a call with a valid
  `_call_layout`, or a composed binary operator).

`_classify()` reads the same shape at statement level, so `acc[t] += v * xv`
is a compound assignment, not an opaque call. On the decode kernel, the bf16
store above now splits into the load, the conversion, the dependent subscript,
the unresolved multiply and the store, each with its own instructions.

### The order barrier

C++17 sequences the left operand of `<<`, `>>`, `.*` and `->*` before the
right one, and a subscript's base before its index. Where it does,
`Splitter._keeps_order` reads what the left operand leaves inline beside its
own temps. A write, a call that runs code (not a construction, a reading
operator or an unevaluated `sizeof` or `typeid` operand), or
`new`/`delete`/`throw` keeps the right operand whole, and so does a volatile
read when the right operand writes or calls. Clang's own operator kind
decides, so an operator spelled by a macro reads exactly. Anything else moves
as before. A right operand kept whole has its lowering undone, so its text is
what it would be had nothing been hoistable. Without the barrier,
`(x = 2) << (x + x)` split to `t = x + x; (x = 2) << t`, which computes
`2 << 2` instead of `2 << 4`.

## 5. `constexpr` initializers are never split

A `constexpr` initializer must stay a constant expression, so hoisting part of
it into a runtime temp is ill-formed, and the salvage loop would pay a
bisection only to put the statement back. `Splitter._is_constexpr_decl()`
refuses up front, reading `constexpr`, `constinit` and `consteval` from
clang's own tokens, so the word inside a comment cannot match.

## 6. A temp never inherits `__restrict`

A temp is a fresh object. Copying `__restrict` onto it makes an aliasing
promise the source never made about that object, and the compiler may act on
it. `Splitter._decl_type()` returns `auto` for any type whose spelling carries
the qualifier.

## 7. The salvage cache key includes the splitter

A remembered salvage verdict ("splitting statement 17 diverges") is a fact
about the transform, not about the source. The cache key
(`verify_salvage._salvage_keys`) covers the arch, the optimisation level, the
include folders and flags in their order, the parse mode, the shim
fingerprint, the kernel scope, the focus files and the compiler, and also
`splitter.transform_fingerprint()`, a content hash of
`splitter.py` and every `split_*.py`. A splitter change therefore invalidates
stale verdicts everywhere, including warm serve workdirs, which is the only
way a splitter fix reaches a live UI.

## What the identity gate still catches

Some shapes are real but are left to the identity proof rather than to a rule.
Each changes the machine code, so the proof rejects the statement and the
per-statement salvage puts exactly that statement back verbatim, and the
returned tree is still byte-identical:

- Naming a record prvalue makes it an lvalue, so an overload set that tells
  them apart picks differently.
- A dependent call whose real return type is `T&` is copied by `auto`, so a
  later write hits the copy.
- A left operand that only reads, against a right operand that writes what it
  reads (`T y = (x * 2) << bump(&x);`), still lets the right operand move.
- Two volatile reads (`T y = vf1 << p[vf2 + 1];`) can be reordered.

So `split --no-verify` output is not trustworthy for these shapes. Only the
verified path is.

## The cost

Template splitting adds lines whose instructions mostly fold into an address.
On llm.c, the added lines are mostly pointer arithmetic such as
`inp + b * T * C + t * C` inside `template <typename T>` kernels, folded into
the address of an `LDG`. That cost is accepted, because the same lines were
already emitted for the non-template variants of the same kernels and folded
at the same rate. The alternative is a tool whose lineinfo is good only when a
kernel is not a template. Record temps, on the other hand, are a clear win:
more lines, a smaller share that cannot be pointed at, and higher attribution.
`studio/kernelscope/scripts/splitq.py` is the meter for both (see
[SPLITTER_QUALITY.md](SPLITTER_QUALITY.md)).

## Where the code is

| Rule | File | Symbol |
|---|---|---|
| 1 | `pipeline_rows.py` | `project_path_index`, `project_file_label`, `_path_keys` |
| 2 | `pipeline_rows.py` | `extend_multiline_parts` |
| 3 | `split_nodes.py`, `split_xform.py` | `_record_value_copyable`, `Splitter._value_temp_ok` |
| 4 | `split_nodes.py`, `split_xform.py`, `split_collect.py` | `_is_dependent`, `_array_element_type`, `_unresolved_op`, `_tr_unresolved_op`, `_classify`, `Splitter._keeps_order` |
| 5 | `split_xform.py` | `Splitter._is_constexpr_decl` |
| 6 | `split_xform.py` | `Splitter._decl_type` |
| 7 | `splitter.py`, `verify_salvage.py` | `transform_fingerprint`, the salvage cache key |

All paths are under `studio/kernelscope/src/lineinfo_split/`.
