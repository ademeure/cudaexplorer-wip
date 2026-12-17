# `lineinfo-split explain` — the self-contained debug bundle

`explain` turns a CUDA kernel (optionally versus a reference kernel) into a
**single markdown document that a human or an LLM can diagnose from with no other
context**. It is the flagship product surface: it stitches together the three
lower layers — the SASS-preserving split, the exact per-sub-expression value
trace, and the bitwise trace diff — into one narrative that says *what went
wrong, where, and which input carried the fault in*.

```
lineinfo-split explain <kernel.cu> [--against <reference.cu>]
                       [--kernel NAME] [--against-kernel NAME]
                       [--grid X[,Y,Z]] [--block X[,Y,Z]]
                       [--arch sm_NN] [--timeout S]
                       [-o bundle.md] [--json bundle.json]
```

- **No `--against`** → *single-trace mode*: value trace of every sub-expression,
  focused on anomalies (NaN/Inf) and hangs (deadlock/livelock frontier).
- **With `--against`** → *reference-comparison mode*: your reference is just
  another CUDA kernel (e.g. the naive/correct version). The bundle reports the
  first place a value diverges and the dependency chain that produced it.
  **Direction:** the positional `<kernel.cu>` is the kernel **under test (B)**;
  `--against <reference.cu>` is the **reference (A)**. Bundle labels, verdict
  lines and the embedded waveform all follow this convention.

`--kernel` / `--against-kernel` default to the sole `__global__` kernel in each
file. Exit codes are `trace-diff`'s: `0` for IDENTICAL (or single-trace), `1`
when the two kernels diverge, `2` on an error (compile failure, no kernel,
ambiguous kernel), `4` for an identity over the captured records only (a
capture dropped firings, which the device cap often does in a loop), and `5`
when the two kernels' traces ran on different inputs. Two kernels whose
parameter types differ seed different inputs, since the input fingerprint
covers the types, so no verdict compares them. Qualifiers (`const`,
`volatile`, `restrict`) do not count: they never change the seeded bytes, so
a qualifier edit compares, with a note naming the parameter.

Without `-o`/`--json` the markdown is printed to stdout. `--json` also emits a
structured mirror (`lineinfo-split/explain@1`) for programmatic use.

**Over a serve (and `/mcp`):** `trace_explain {id, against?}` builds the same
bundle from traces the serve already stored (`trace_list` names them), with
no new capture and no compile: `id` is the kernel under test (B), `against`
the reference (A). It leaves out the SASS layers (the match, the flow and
the latency sections say so: they compile the kernel); the verdict, the
stuck frontier, the NaN/Inf section, the changed sub-expressions and the
dependency chain are all there. The chain is walked over the split of the
trace's own source text, so an edit of the main file made since the capture
cannot misalign it (headers are read from the artifact's current directory).
A watchdog reading of `deadlock` (the probe buffer did not move) decides
the hang verdict over the frontier heuristic; its `livelock` does not,
since a spin on a bare condition moves the buffer too. `sources: false` (the `/mcp` default) leaves out the source listings.

## What the bundle contains

1. **Header + one-line VERDICT** — kernel names, arch, grid/block, run status
   (ran ok / deadlock / cap-hit), and the verdict:
   `IDENTICAL` · `FIRST DIVERGENCE at line L \`expr\`` · `INPUTS DIFFER — why`
   (the two captures ran on different inputs, so neither equal nor unequal
   values are a verdict) · `ANOMALY — NaN/Inf first
   at line L` · `LIVELOCK — active spin … the loop condition at line L \`expr\`
   never became false` · `DEADLOCK — no forward progress; blocked at line L
   \`expr\``. A **livelock** (a loop *body* that iterated to the device cap — active
   computation that never exits) is distinguished from a **deadlock** (parked with no
   forward progress), and both point at the loop **condition** that never became
   false, not the last body probe before the cap.
2. **Changed sub-expressions** (diff mode) — the sub-expressions whose *text*
   differs between A and B, paired `A -> B`. These are the prime suspects: an
   edit enters the dataflow exactly here.
3. **First divergence, explained** (diff mode) — the CORE. The globally-first
   sub-expression whose value differs, then the **dependency chain feeding it**,
   walked over the kernel **UNDER TEST (B)'s** dataflow (the bug lives in B, so B's
   `parts[].reads` is the structure to follow — an edit that ADDS a dependency in B
   is invisible if you walk the reference's structure): walked transitively
   backwards (bounded depth 6), each input shown with B's traced value and the
   reference (A) value beside it. This lets a reader see whether an input already
   differed (fault entered upstream), had NO reference counterpart (added/changed
   in B — a prime suspect), or matched while the operation's result differed (the
   op itself is where it breaks).
4. **Per-thread first divergence table** — compact `tid | line | expr | A | B`,
   capped at 16 rows with an honest `+N more`.
5. **Anomalies / stuck-frontier** (single mode) — first NaN/Inf per
   sub-expression with a dependency chain into it; or, for a hang, where each
   warp is stuck (the frontier).
6. **Original source** (line-numbered) and the **split source** (one
   sub-expression per line, each with its original-expression `//` comment —
   self-describing; trace `sub_id` == the Nth split part, in order).
7. **Caveats** — always present. Bitwise-comparison semantics, changed/unmatched
   sub-expressions, collapse/cap/deadlock notes, the loop-iteration device cap,
   and any alignment failure. Honesty is a feature: nothing summarized is hidden.

### Folded-in data layers (this-sprint additions)

The bundle also carries the lower SASS layers so an LLM gets them without a
browser. Each is built from the SAME artifacts/traces the web UI uses
(`match.match_artifacts`, `pipeline.build_artifact`'s per-function `flow` +
`latency`); nothing is re-derived heuristically, and any layer that is ABSENT
prints a one-line reason (same honesty discipline as the caveats) — never
fabricated. New sections are size-budgeted: they must not bloat a small bundle
past ~2× its current size, and long lists (>40 rows) truncate with an explicit
`+N more (see the match artifact)`.

- **SASS match** (diff mode) — instruction-level alignment of A's and B's
  compiled SASS (`match_artifacts`). Per function: tier counts + % of matched
  pairs that are tier `exact`; the non-exact pairs (tier + A/B text + operand
  token delta); the unmatched instructions per side; and the value verdicts over
  the matched source sub-expressions — with **domain-mismatch** (values agree
  where both ran but a lane went silent on one side) called out explicitly (it
  is often THE signal). Zero verdicts is reported as "not checked", never as "no
  divergence", and a pair that agrees over a partial capture's kept records
  counts as `partial`, never as confirmed. Traces of different inputs compare
  no pair at all: the section says so and names the reason. The first-divergence narrative is
  additionally **anchored** to its matched SASS pair (`the diverging t18 c1 *
  near is B@0x0120 FMUL, matched to A@0x0130 FMUL, tier exact, value
  diverged`).
- **SASS control flow & dataflow** (single mode) — from the function's `flow`
  layer: block-structure one-liner (N blocks, **kernel** loop headers with their
  traced trip counts, def-use `dataflow_mode`, flow flags verbatim), and — for each
  dependency-chain sub-expression that has SASS rows — its rows with control bits
  (`S05 Y wb2 rb1 w{013}` form), block, and exact register producers (flow
  def-use). Blocks **detached from kernel entry** (reached only via `CALL` — a
  compiler runtime subroutine such as the FP-division slowpath `__cuda_sm*_div_rn`)
  are called out separately and their loop headers are listed as *runtime-subroutine*
  loops, NOT kernel control flow (a division slowpath's inner loop is the
  toolchain's, not the source's). The chain→SASS mapping is emitted only when the
  artifact parts are id-aligned with the trace sub-expressions; otherwise it is
  omitted with a note.
- **Single-warp latency** (single mode) — from the function's `latency.path`
  executed-path replay (when a validated trace grounded it): issue span, the
  "what your time is made of" per-class breakdown (exact stalls vs per-class
  scoreboard-wait estimates, cycles + %), the top-5 critical-chain constraints
  with their SASS rows, and the honesty lines (class-table provenance, the
  isolated-sum comparison, model boundaries). Unresolved/absent path → the reason
  (the producer's own note), never a guessed timeline.

A typical bundle is well under 800 lines; long loops/spins are capped and the
omission is stated, never silent.

## Alignment & caveat semantics (why you can trust it)

- **Value comparison is bitwise.** `NaN == NaN`, but `-0.0 != 0.0` and float
  rounding noise counts as a divergence. A tiny last-bit difference is float
  noise; a large or structured one is a real bug — the bundle says so.
- **Sub-expression alignment across an edited kernel** is by `(temp, text,
  line, col)` (from `diff_traces`). A sub-expression whose text changed cannot be
  value-aligned, so it is reported as **CHANGED** and listed as a suspect rather
  than compared. In the chain (which walks B), a B node's reference (A) value is
  looked up either through the exact `matched` map or, for a text-changed node,
  through the diff's `(line, op)` **edited pairing** — both explicitly labelled.
  A B node with no A twin at all is shown with its B value only and flagged
  "no reference counterpart" — never guessed.
- **Two kernels of one file** (`kA` vs `kB`) share one sub-expression table, so
  `diff_traces` pairs them by **function position** instead: what both kernels
  reach pairs with itself, and what only one reaches pairs in source order on
  `(text, operator, probe role, condition)`. The bundle's `aligned by` line,
  caveat and changed section name that mode; a sub-expression left without a
  counterpart is CHANGED there too.
- **The reads/read_by graph** is rebuilt from a *clean* (non-instrument) split of
  the kernel **under test (B)** via `regmap.compute_part_deps` (B's dataflow is
  what the chain walks). Its parts are id-aligned 1:1 with B's trace `subexprs`;
  this is **validated** before use. If it ever fails to align, the dependency
  chain is dropped and the caveats say so — the first-divergence line and values
  remain exact regardless.
- **`def`/`store` parts** (e.g. `float near = t15;`) alias a temp and are not
  separately captured; the chain walks *through* them to the temp that holds the
  value, so `near`'s divergence surfaces as its defining sum.
- **Loops/livelocks/deadlocks are bounded**: in a trace that explain runs itself, each
  sub-expression records at most its first 256 loop iterations per warp, because explain
  builds it with a device-side cap. So a spin-loop kernel produces a clean `DEADLOCK` (the
  buffer never floods), and every bundle stays small. A stored trace keeps the cap it was
  captured with, which is none for a plain trace, and the caveats and the verdict name
  that cap. Pathological loops that do get captured are further RLE/head-tail
  collapsed; omitted iterations are flagged and never diffed.

## Worked example — the stencil off-by-one

`stencil_ref.cu` and `stencil_bug.cu` are byte-identical except one tap on the
`near` sum: `in[i + 1]` (ref) became `in[i + 2]` (bug). The positional file is the
kernel **under test (B)**; `--against` is the **reference (A)** — so you point
`explain` at the buggy kernel and diff it against the known-good reference:

```
lineinfo-split explain tests/kernels/stencil_bug.cu \
  --against tests/kernels/stencil_ref.cu -o stencil.md
```

produces (trimmed to the core):

```
# explain: stencil_ref  vs  stencil_bug   (reference-comparison mode)
- aligned by: content (temp,text,line,col)   (matched 27, changed A 3 / B 3)

## VERDICT: FIRST DIVERGENCE at line 11 `c1 * near` (thread 2: A=10.0 B=10.5); 28/32 threads diverge

## Changed sub-expressions (kernel edited — the prime suspects)
- line 9 (add):  `i + 1`                    (A)  ->  `i + 2`                    (B)   [positional pairing]
- line 9 (load): `in[i + 1]`                (A)  ->  `in[i + 2]`               (B)
- line 9 (add):  `in[i - 1] + in[i + 1]`    (A)  ->  `in[i - 1] + in[i + 2]`   (B)   [positional pairing]

## First divergence, explained
> **line 11  `c1 * near`**  (t18)   A = 10.0   B = 10.5

### Dependency chain feeding it — walked over the kernel UNDER TEST (B)'s dataflow
- DIFFERS          t18  = `c1 * near`  (line 11, float)   A=10.0  B=10.5
    · reads kernel param(s): c1  (launch constant, identical in both runs)
  - def = `near`  (line 9, alias — value lives in its inputs below)
    - CHANGED (edited) t15  = `in[i - 1] + in[i + 2]`  (line 9, float)   A=-  B=10.5   [no reference counterpart — added/changed in the kernel under test; prime suspect]
      - match            t12  = `in[i - 1]`  (line 9, float)   A=4.5  B=4.5
      - DIFFERS          t14  = `in[i + 2]`  (line 9, float)   A=5.5  B=6.0   [text changed in the kernel under test; reference counterpart aligned by (line, operator); prime suspect]
        - CHANGED (edited) t13  = `i + 2`  (line 9, int)   A=-  B=4   [no reference counterpart — added/changed in the kernel under test; prime suspect]
```

The outline is a **proper tree** — every input is indented under the sub-expression
that actually reads it (siblings never interleave), each value carries its
sub-expression's **dtype** (so `4` is unambiguously an `int`), non-finites print as
`inf`/`-inf`/`nan`, and a value last captured at an earlier loop iteration is labelled
`[value from iter N, last captured]` rather than dropped as valueless.

Where a call would read as an alias and has no record because the trace cannot rule out that nvcc fuses
what it returns into a later add, the chain says so instead, for example "`sq(a)`  (line 5) is not
recorded: the trace cannot rule out that it returns a product that nvcc fuses into a later add"
(HEADLESS.md, "Reading a CUDA trace").

Reading it top-down: the divergence *surfaces* at `c1 * near`, but `c1` is a
launch constant (identical in both runs), so the fault came in through `near`.
In the kernel under test `near` = `in[i-1] + in[i+2]` — a sub-expression with no
counterpart in the reference (its text changed), flagged as a **prime suspect**.
Its `in[i-1]` input **matches** (4.5 == 4.5) while the edited tap `in[i+2]`
**differs** from the reference load (5.5 vs 6.0). Because the chain is walked over
B's own dataflow, the added/changed nodes surface directly on the path to the
divergence — enough to name the bug (the `near` tap index moved to `i+2`) from the
bundle alone, with nothing else to consult.

## See also

- `docs/DESIGN.md`, `docs/FINDINGS.md` — the split + line-info foundation.
- `docs/REGISTER_MAPPING.md` — the reads/read_by graph and its "lexical" method.
- memory `value-trace-design` — the capture layer `explain` sits on.
- `lineinfo-split trace` / `trace-diff` — the raw trace + diff this composes.
