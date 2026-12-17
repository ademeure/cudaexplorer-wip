# Design

## Problem

`nvcc -lineinfo` records, for each SASS instruction, the source line it came
from (a line *table*, like DWARF `.debug_line`). It does **not** record sub-line
columns in a way profilers use, and even if it did, an entire expression is one
statement on one line. So a multi-operation line aggregates all of its SASS:
loads, arithmetic, divides, the store — all attributed identically. Profiler
output ("line 42 = 80% of stalls") cannot distinguish the expensive divide from
the cheap add sitting next to it.

## Core idea

Source-to-source rewrite: decompose each compute statement so **one primitive
operation == one source line == one temporary**. Then `-lineinfo` naturally
attributes SASS at operation granularity. We keep a precise map from each
generated line back to the **character range** of the original expression, so a
tool can show "these 3 SASS instructions are the `b[i] / d[i]` part of line 42".

The transform must be **semantics- and codegen-preserving**: same result, and
ideally byte-identical optimized SASS. The hypothesis (verified empirically in
[FINDINGS.md](FINDINGS.md)) is that introducing *scalar* `auto` temporaries in
evaluation order does not change `ptxas` output, because the optimizer's SSA form
reconstructs the identical value DAG and folds the temporaries away. FMA
contraction, common-subexpression elimination, and scheduling all operate on
that DAG, not on the textual statements.

## What "preserving" means, concretely

The splitter follows these rules. They are the heart of correctness.

1. **Association is sacred (floating point).** We decompose strictly along the
   parse tree. `a + b + c` parses `((a + b) + c)`, so we emit `t0 = a + b;
   t1 = t0 + c;` — never `a + (b + c)`. Reassociation would change FP results and
   is *not* something the optimizer is allowed to undo (without `--use_fast_math`
   / `-ffast-math`), so we must not introduce it.

2. **Left-to-right operand evaluation.** For `L OP R` with `OP` a normal
   operator, C++ leaves operand order unspecified; we always emit `L`'s
   computation before `R`'s. Pure numeric code is order-insensitive, so this is
   safe; for code that *relies* on operand order with side effects (already
   fragile), L-to-R is the least surprising and matches typical codegen.

3. **Conditional evaluation is never broken.** For `&&`, `||`, and `?:`, the
   right/branch operands are evaluated *conditionally*. We never hoist them
   unconditionally. A **provably pure** RHS (exact structural whitelist —
   literals, non-volatile reads, arithmetic/comparisons; anything unrecognized
   is impure) *is* split, but inside a guard block that reproduces the exact
   short-circuit order: `bool t = <lhs_t>; if (t) { <split rhs>; t = <rhs_t>; }`
   (`if (!t)` for `||`). This mirrors the ternary if/else lowering, and it was
   proven SASS-identical on every test kernel, while plain hoisting diverged on
   one of them, so plain hoisting is not used. An impure RHS (calls, volatile, `++`)
   stays inline within a single emitted statement.

4. **Lvalue contexts are respected.** A subexpression used as an lvalue —
   assignment target, operand of `&`, operand of `++`/`--`, base of a
   member/subscript that must stay addressable — is *not* replaced by a by-value
   temporary. We still decompose its *rvalue* children (e.g. the index
   expression of `c[i*stride+off]`, or a pointer-valued base, both of which can
   be copied into a temp without changing which storage is named).

5. **Types are preserved via `auto`.** `auto t = EXPR;` deduces exactly the
   prvalue type of `EXPR`, so substituting `t` for `EXPR` in the parent is
   type-identical (including integer promotions and usual arithmetic
   conversions). Exceptions handled conservatively: `volatile`-qualified loads
   have an observable access count and are left inline, and a temp never
   inherits `__restrict` (a fresh object must not carry an aliasing promise the
   source never made about it). We mint value-temporaries for **scalar**
   results (arithmetic, pointer, enum, bool), and also for a
   **trivially-copyable record** — one whose copy is compiler-generated, so
   copying it has no observable effect (`__nv_bfloat16`, `__half2`) — and for a
   **template-dependent** result where the composition is exact. Both of those
   are always declared `auto`: a class type's spelling is not reliably
   namespace-qualified under the real-CUDA parse, and a dependent one has no
   spelling at all. A record with a user-written copy/move constructor,
   assignment or destructor, anything virtual, a reference member, or any
   unresolvable part stays inline, never a guess. See
   [MAPPING_GAPS.md](MAPPING_GAPS.md), sections 3 and 4.

6. **Loads become their own lines on purpose.** `a[i]` read in an rvalue context
   becomes `auto t = a[i];`, isolating the `LDG`/`LD` to one line — this is a
   feature: memory latency is usually what you want to attribute precisely.

### Constructs and how they are handled

| Construct | Action |
|---|---|
| binary arithmetic / bitwise / shift / comparison | recurse L then R, emit `auto t = L_t OP R_t;` |
| `&&`, `\|\|` | split LHS; a provably-pure RHS is split under a guard block (`bool t = lhs_t; if (t) {...; t = rhs_t;}`) preserving short-circuit order; impure RHS stays inline |
| `for`/`while` headers | emitted across physical lines (newlines are whitespace) so init/cond/incr each get their own `-lineinfo` line; in instrument mode non-hoisted conditions are probed in place — result **and scalar operands**: `while (__lis_probe(c, (__lis_probe(a, (go[0])) == 0)))` (see "Instrument-mode probes") |
| `?:` | split condition; keep both branches inline (conditional-eval safe) |
| assignment `=`, `+=`, … (statement-level) | split RHS fully; keep LHS as lvalue (split its store-index sub-expressions; base pointer kept verbatim); emit `LHS OP= R_t;` |
| nested assignment (inside a larger expr) | left inline (v1) to avoid value/sequencing subtleties |
| unary `-`, `!`, `~`, `+` | recurse operand (rvalue), emit `auto t = OP opnd_t;` |
| deref `*p` | rvalue ctx → `auto t = *p_t;`; lvalue ctx → keep `*p_t` addressable |
| address-of `&x` | operand stays lvalue; `auto t = &x_lvalue;` |
| `++`/`--` | kept inline in v1 (side effects / sequencing) |
| array subscript `B[I]`, rvalue | scalar load → `T t = B[I];`; an array-typed intermediate (`As[y]` of `As[y][x]`) is never value-temp'd, so multi-dim indexing collapses to one scalar load |
| array subscript `B[I]`, **lvalue (store target)** | the **index** `I` IS split (its sub-expressions hoisted before the store, left-to-right incl. the leaf-read rule); the **base** pointer `B` is kept **verbatim** (never hoisted) and the `B[I_t] = value` shape is preserved. The stored *value* is split too. This was verified SASS-identical across the whole test corpus ([FINDINGS.md](FINDINGS.md), section 4e). It is gated by `split_store_index` (default `True`), so it can be turned off if a divergence ever appears. |
| member `a.b` / `p->b` | split base where it stays valid; value-temp in rvalue ctx |
| call `f(args…)` | all args always evaluated → hoist each arg; emit `auto t = f(t0,…);` (or void stmt) |
| cast `(T)x`, `static_cast<T>(x)` | recurse operand, emit `auto t = (T)opnd_t;` |
| paren | transparent (recurse) |
| literal / bare variable | leaf — no temp (pointless) |

Statements transformed: variable declarations with initializer (`T v = EXPR;`),
expression statements that are assignments / compound assignments, calls, and
`return EXPR;`. In addition, EVERY other statement that reaches SASS gets a
**tracking-only Part** (verbatim re-emit, byte-identical output) so the UI can
map its SASS instead of greying it: simple initializing decls (`float x = 0.f;`),
`__syncthreads();`-style calls (op = the callee spelling), bare `return`,
`break`/`continue` (op = the keyword), and untransformed expression statements.

Control-flow conditions:

* `if (C)` is **hoisted**: `bool t = C; if (t)`, with C's sub-expressions split
  as usual. This was verified SASS-identical on every test kernel and fixture. The `if (t)` line carries a condition Part (`cond: true`), so
  the branch is mapped.
* Exception: an `if` that heads an **`else if` chain** is never hoisted, because
  hoisting it was measured to change the SASS (ptxas schedules it differently).
  Its condition stays inline with a tracking `cond` Part.
* `while`/`do`/`for` conditions are re-evaluated every iteration, so hoisting
  would change semantics; they stay inline with a tracking `cond` Part (the
  `for` increment likewise gets an `incr` Part).
* A `for` **init**'s initializer is evaluated once, so its sub-expressions are
  hoisted before the loop while the declaration stays in the header (same
  scope); an atomic init (`int k = 0`) is tracked verbatim.
* **Loop-increment attribution limit.** Putting the increment clause on its own
  physical line is only a hint. When NVVM strength-reduces the induction variable
  (the counter feeds address arithmetic directly, as `x[i * 8 + k]` with `k++` does
  in `studio/kernelscope/tests/kernels/loopy.cu`), the rebuilt increment add inherits the debug
  location of the consumer line (`t3 = t2 + k`), and the increment's own line
  vanishes from the PTX line table entirely (`nvcc -lineinfo -ptx`, before
  ptxas). Whether the rewrite fires depends on the kernel's shape: a loop with
  few trips can lose the line while a similar one keeps it. Moving the increment
  to a standalone body statement produces byte-identical SASS and the same
  consumer-line `.loc`, so no source-level anchoring survives, and changing the
  compiled code would break the SASS-preserving invariant. `gemm`'s `++t` (the
  counter is only ever multiplied, so loop strength reduction keeps the original
  add) retains its own line. A test that checks loop-header attribution must
  therefore accept a missing increment line only with the PTX-level proof that
  the line was erased, and that proof must require the condition's line to be
  present in the PTX line table, so that a parse that found no `.loc` at all
  cannot make the check pass vacuously.

The per-statement fallback in `split_verified` degrades any statement whose
split perturbs the machine code to its tracking-only form (verbatim code, Part
kept), so the identity guarantee never costs statement coverage. "Identical"
is the machine-code claim of [FINDINGS.md](FINDINGS.md) section 1b: the instruction
text, the 128-bit encodings and all non-debug ELF sections are byte-identical,
with path-derived metadata proven by a control compile and listed. It is not
merely the disassembly text.

## Instrument-mode probes (value trace)

The INSTRUMENT build (`split_source(..., instrument=True)`, used only by
`trace.run_trace`) is a separate output that is **never SASS-verified** —
richer probing is allowed there as long as C++ semantics are preserved. The
verified split is untouched by construction: probes are carried as
instrument-only specs on the emit and materialize only when splicing with
`instrument=True`.

What fires, per evaluation:

* **Value temps** — every `T tN = RHS;` becomes `T tN = __lis_probe(id, RHS);`,
  except a floating-point product and a value that may be one. nvcc fuses a
  product into the add that consumes it only while the product has no other
  use, and a probe is one (`split_xform.Splitter._probe_product`). So a float
  or double product keeps its declaration, and its probe takes a correctly
  rounded copy, but only when neither operand may hold a product itself
  (`_may_be_product`) and both are float, double or integer values
  (`_copy_may_read`). In step_soa that is `vz += (GZ - k * vz) * DT` alone:
  `float t7 = t6 * DT; __lis_probe(11, __lis_rn_mul(t6, DT));`, t6 holding
  the sum (`runtime/lis_probe.cuh`). `__lis_rn_mul` takes its operands by
  value (no reference may bind to `threadIdx.x`) and multiplies in
  `decltype(a * b)`, so `pa[i] * pd[i]` with a float and a double load copies
  in double. An operand that reading again could change (`in[0]++`) is first
  bound to `__lis_tN_0` or `_1`, so nothing is evaluated twice. An integer
  product is exact, so its probe takes the product itself. These are not
  probed, because no copy is both exact and safe or because the value may
  itself be a product: a floating product with an operand that may be one
  (`vx * DT`, vx being a variable; `w[0] * 1.0f`, which nvcc folds into w[0]'s
  own a * b); a product of long double or `_Float16`; a dependent product
  (the traced split keeps its statement whole, below); a sign or same-type
  cast of a possible product; a float result of a project helper (the call says
  why it has no record in `Part.not_recorded`),
  `operator*`, `operator[]`, `__hmul`, `__hmul2` or `__fdividef`; a ternary
  with a product arm beside a literal one; a division by a literal; and a
  read of anything that may live in registers (`_register_like`: a local or
  parameter, a reference, an element or member of a local, and what a
  pointer that may point at a local reaches, a kernel's pointer parameter
  that the kernel assigns included), since after scalar replacement `w[0]`
  of `float w[2]; w[0] = a * b;` is the product's register. A load through a
  kernel's pointer parameter that the kernel never assigns
  (`_param_written`), or of a variable in memory, is probed. A value computed
  from the address of something that may live in registers is not probed
  either (`_exposes_register_address`: `&w[1]`,
  `reinterpret_cast<uintptr_t>(&w[0])`), because the probe would capture the
  address and force the local into memory in the traced build alone. Nor is
  a struct or vector value with a floating-point or pointer field anywhere
  in it (`_record_held`: `float4 r = regs[k]`, `make_float2(a * b,
  c)`), whose copy may carry a product or such an address. For a product the
  plain build fuses, the trace therefore records the product rounded on its
  own, when it records it at all, which neither build holds, while both
  builds compute the same outputs.
* **Statements kept whole** — a statement whose split would change what the
  traced kernel does is emitted as written in instrument mode, while the
  verified split still splits it (`Splitter._with_traced_form` puts the
  unsplit form in `_StmtXform.instrumented`, and `split_emit._splice_file`
  emits it when `instrument=True`): a statement that creates a class
  temporary that is not plain old data (`out[0] = D(&y).v * y + y`, whose
  split would run ~D before the add reads the y it writes), and one in which
  any expression has a dependent type (most of a template's code: a temp
  `auto t = a * b;` would copy what an `operator*` that returns a reference
  binds).
  Only the statement's own store, if it has one, is probed, under the rule
  of **Stores** below.
* **Verbatim condition results** — a condition kept inline (`while`/`do`/`for`
  conditions, `else if` heads, `switch`) is wrapped in place, so it records on
  EVERY evaluation.
* **Condition operands**: inside those verbatim conditions, every scalar
  rvalue **leaf read** (decl-ref / member read), **load** (subscript / deref)
  and `++`/`--` result is additionally wrapped in place, nested at its own
  extent: `__lis_probe(c, (__lis_probe(a, (go[0])) == 0))`. Because the wrap is
  in place, evaluation order — including `&&`/`||` short-circuit and `?:`
  branch selection — is exactly the underlying read's: an unevaluated operand
  does not fire. Exact whitelist, never a heuristic: lvalue positions
  (assignment targets, `&`/`++` operands, written member bases) are never
  wrapped; pointer-typed reads carry addresses, not data — skipped; `CALL_EXPR`
  subtrees are skipped whole (an argument could bind to a non-const reference
  parameter); an unrecognized node kind ends the descent; a macro-broken extent
  drops the emit's probes entirely (never garbage code). A leaf that is an
  operand of a sum and may be a product (`r` and `c` in `r + c > lim`) is not
  wrapped, for the fusion reason under value temps.
* **For-increment clauses**: the single-update forms `v++`/`--v`,
  `v OP= x`, `v = x` are rewritten `(E, __lis_probe(id, v))`, logging the
  UPDATED variable each iteration (`k++` logs the new `k`). Only when `v` is a
  pure scalar lvalue (`_is_pure`: re-reading it is invisible; volatile is
  impure); comma increments and anything else get no probe. DROPPED when the
  same loop's condition operand-probes `v` on EVERY check (`k < trips` probes
  `k` per check, including the failing exit check the increment never
  reaches — strictly more information than the incr probe); an operand probe
  short-circuited behind `&&`/`||`/`?:` does not qualify, so the incr probe
  survives there. An update that may leave a product in its variable
  (`w *= 0.5f`, also when a macro spells the operator: the product rules read
  clang's operator kind) gets no probe.
* **Stores** — a store statement is wrapped whole, except a plain `=` whose
  RHS is one of the temps the split introduced for that same statement:
  `__lis_probe(id, (out[i] = acc))` — the assignment expression's result IS
  the stored value, and the id is the store part's own index (no extra part;
  records simply flow to the existing clean subexpr). The discriminator is
  a plain `=` of an own temp, uniformly for memory and variable
  stores: `out[i] = t21` stays unprobed (t21's probe + alias fusion already
  shows the value), `out[i] = acc` and `out[t0] = acc` are probed, and so is a
  compound store of an own temp, `__lis_probe(id, (s += t28))`: the temp holds
  only the term, and the store's row shows the value `s` takes. One exception:
  that compound store stays unprobed when it adds a possible product to a
  float (`acc += a[k] * b[k]`, `_term_may_be_product`), in registers or in
  memory: where the compiler knows the target is zero, the sum is the product
  itself, and only the term's row shows. Gate
  (`_store_probe_ok`): non-volatile arithmetic scalar only — the probe
  re-reads the stored lvalue once; overloaded `operator=` stores are never
  probed (only builtin assignment guarantees result == the stored object).
  `def` parts (`float near = t15;`) are never probed: the fused temp row
  covers them. A deliberate consequence of the exact discriminator: a
  converting store (`bool_out[0] = t0` with an int temp) records the temp —
  the pre-conversion value — not the stored result. A store of a possible
  product into an object that may live in registers
  (`_store_may_hold_product`: a local, an element or member of one, what a
  helper's pointer parameter reaches) is not probed, `x *= y` on a local
  included.

`if` conditions that are HOISTED (`bool t = C; if (t)`) already have every
*computed* sub-expression split into probed temps in both builds; their bare
leaf reads are not probed — same rule as leaves everywhere else. Operand
probes exist precisely for the verbatim conditions whose values are otherwise
invisible (no temps).

**Correspondence rule (instrument ↔ verified).** The instrument split emits
the SAME parts, in the SAME order, as the verified split — probe-only parts
(`Part.probe` = `"operand"` / `"incr"`) are interleaved extras. Consequences,
enforced in code and tests:

* `sub_id == index in the parts/subexprs list` (probe ids are assigned in
  emission order, which is evaluation order; the parts list is NEVER re-sorted
  by source offset — operand evaluation order is not text order).
* Trace subexprs carry `probe` so consumers can strip them:
  `pipeline._trace_part_map` strips probe subexprs and then demands a 1:1
  positional field-by-field match against the artifact's parts (else content
  join, else the trace is REJECTED — misalignment is caught, never silent);
  a `synthetic` part (glue an inline-SASS pre-pass wrote, which the build
  places on its block's own lines) matches without its line, since the trace
  compiles the marked text, where the glue sits on the line the rewrite gave
  it (`webui/waveform.js` joinMismatch reads it the same way);
  `match.join_trace_parts` excludes probe subexprs up front so they can't skew
  occurrence-order collision groups.

**Trace bounding (pathological loops).** A spinning warp fires per-iteration
probes forever; capture is bounded by `LIS_TRACE_CAPACITY` (+ optional
device-side first-K cap), and post-processing collapses only groups with more
than `collapse_threshold` iterations. Collapse policy: the first/last
`collapse_keep` ITERATIONS are always materialized per-iteration (`head`/
`tail`) — a re-evaluated spin condition must never look loop-invariant, which
is exactly what merging constant records into one iter-0 entry used to do —
and only the middle compresses: to `×N` `run` entries when RLE reduces it to
at most `collapse_keep` entries (constant loops → one entry), else to an
explicit `elided` marker. Every evaluation is accounted for: materialized
singles + run counts + elided count == trip count.

## Value-category inference

libclang does not expose an expression's value category directly, so we infer it
structurally (sound for C/C++): `DeclRefExpr`, `ArraySubscriptExpr`, deref
`UnaryOperator`, `MemberRefExpr` with lvalue base, paren-of-lvalue, and string
literals are lvalues; everything else (arithmetic results, calls returning
non-reference, casts to non-reference, literals) is an rvalue. The transform only
needs this to decide whether a node may be replaced by a by-value temporary.

## Pipeline & artifacts

```
source.cu
   │  splitter.py (libclang); `lineinfo-split split` writes these
   ▼
split .cu (-o) + JSON map (-m)         # split-line -> {orig range, op token, text}
                                        # + additive per-part fields (omitted when
                                        #   empty, never guessed):
                                        #   dtype — clang-spelled type of the temp/
                                        #           sub-expression ("float", ...)
                                        #   alias — original variable this temp IS:
                                        #           the temp stored UNMODIFIED into a
                                        #           declared var / assignment target
                                        #           on the SAME statement (`float
                                        #           denom = t3;` -> t3.alias="denom";
                                        #           compound assigns never alias);
                                        #           UIs can show `denom = (float)(3-k)`
                                        #   probe — instrument-only role ("operand"/
                                        #           "incr"); never present in the
                                        #           verified split's map
                                        #   structural signal booleans (present
                                        #   only when true; exact facts from the
                                        #   clang node, replacing the retired
                                        #   operation-kind taxonomy):
                                        #   arith  — arithmetic/bitwise combination
                                        #            (binary + - * / % << >> & | ^,
                                        #            unary - ~)
                                        #   load   — memory read (subscript/deref)
                                        #   cast   — explicit conversion
                                        #   cond   — branch condition
                                        #   assign — assignment to an existing lvalue
                                        #   decl   — variable declaration
   │  nvcc -lineinfo -O3 -arch=<arch> ; nvdisasm -g
   ▼
SASS of each build                       # per-instruction line + text
   │  verify.py: diff SASS(orig) vs SASS(split)        -> equivalence report
   │  join: SASS(split).line -> map.json -> orig range -> SASS instrs
   ▼
webui/data/<kernel>.json                 # everything the UI needs
```

The register map (which register holds which variable or sub-expression) is built
statically from the optimized build by `regmap.py`. It is the one part of the
artifact labelled best effort, because optimized code carries no register debug
info. [REGISTER_MAPPING.md](REGISTER_MAPPING.md) says what it can and cannot
recover.
