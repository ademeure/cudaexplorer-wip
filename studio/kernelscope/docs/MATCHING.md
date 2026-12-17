# MATCHING — cross-version SASS alignment (pillar-3 groundwork)

`src/lineinfo_split/match.py` aligns two artifacts of the SAME kernel — before
vs after a source edit, or two compiler configurations — at the **block** level
and the **instruction** level, robust to reordering, register renaming and
loop unrolling (an unrolled loop matches 1-to-N with iteration tags). It is
the groundwork for the unified diff view and for cross-version latency/timing
comparison.

```
match_artifacts(a, b, trace_a=None, trace_b=None)  ->  lineinfo-split/match@1
    {part_map, functions[{cfg_a, cfg_b, block_pairs, insn_pairs, unmatched,
     stats}], block_pairs, insn_pairs, unmatched, notes}
```

Inputs are `lineinfo-split/artifact@1` dicts (from `pipeline.build_artifact`)
plus, optionally, a `lineinfo-split/trace@1` per side. Tests:
`extra-tests/kernelscope/test_match.py`.

## Why this is not generic binary diffing

Two anchors exist here that a generic SASS differ does not have:

1. **Parts survive edits.** The splitter's provenance (`parts[]`, and `part`
   on every attributed instruction) names the *source sub-expression* each
   instruction computes. Whatever the scheduler and register allocator do,
   `in[i - 2]`'s load in version A and version B carry the same content
   identity. Matching keys off provenance first, opcode shape second.
2. **Traced values are bitwise ground truth.** The value tracer replays both
   versions on identical seeded inputs; per-`(tid, iter, occurrence)` bit
   patterns per sub-expression let the matcher *verify* order-based matches, *refute*
   wrong ones, and annotate every matched pair as semantically `confirmed`
   or `diverged` — independent of structure.

## Honesty contract

Per the repo-wide no-silent-heuristics rule, nothing in the result is an
unlabeled guess:

- every part pair, block pair and instruction pair carries a `tier` /
  `confidence` label naming the evidence that produced it (stable strings —
  consumers may filter to the tiers they trust);
- order-based ties are labeled `occurrence`; iteration tags are explicitly
  occurrence (address) order — the scheduler may interleave unrolled
  iterations, and the schema says so (`method.iter_tags`);
- the ONLY promotion of an ambiguous match is value-verification: an
  `occurrence` group becomes tier `value` iff exactly one bijection of its
  candidates is bit-consistent under both traces (values must actually
  discriminate — equal values on all candidates promote nothing);
- a value verdict of `confirmed` requires that the two sides traced the SAME
  record domain (identical set of `(tid, iter, occurrence)` cells) AND agree
  bitwise on all of them. The `occurrence` ordinal is the cumcount of a record
  within its `(tid, sub, iter)` key, in seq order — the same ordinal
  `diff_traces` aligns on (`trace._occ_index`). It makes a sub-expression
  evaluated MORE than once for a given `(tid, iter)` contribute DISTINCT cells
  rather than a last-write-wins overwrite, so A firing twice vs B once is caught
  as a record-domain asymmetry, not sold as `confirmed`. If the domains differ —
  a control-flow change that silences lanes on one side, OR a firing-count
  (multiplicity) difference — the verdict is the labeled `domain-mismatch`
  (never `confirmed`), carrying `value_domain: {a_only, b_only}`; `diverged`
  still wins whenever any shared cell differs. Agreement over a strict subset is
  never sold as confirmation;
- that includes a PARTIAL capture (`trace.partial_reasons`: a probe-buffer
  overflow, a saturated counter, the device cap, a hang): it holds fewer
  firings than the kernel made, so a pair whose kept cells all agree is
  `partial`, never `confirmed`, and the match notes name what each side
  dropped. A cell only one side holds is a `domain-mismatch` only when the
  other capture is complete (it never made that cell); when the other side
  dropped firings the cell may be one of those and says nothing. A partial
  capture promotes no ambiguous group either (`value_check: "partial"`): the
  firings it dropped may be the ones that discriminate;
- two traces must also have run on ONE input. `trace.input_identity` is the
  rule, and the value wave (`comparison._same_capture_domain`) and the trace
  diff (`diff_traces`) ask the same function: the captures' `input_model`
  fingerprints must be equal, a capture without one never pairs with a
  capture that has one, and two captures without one (from before
  fingerprints) are taken to share the legacy input model, which the notes
  say. A present but empty identity is incomplete, never legacy, and
  fingerprints that differ only in parameter-type qualifiers (`const`,
  `volatile`, `restrict`) are the same inputs, with a note naming the
  parameter (docs/COMPARISON.md). When the inputs differ, every pair with
  data is `inputs-differ`, whatever its values, no ambiguous group is
  promoted (`value_check: "inputs-differ"`), and the match's top-level
  `inputs: {same, note}` says why. A v1 capture of an `unsigned long long *` kernel read zeros where a
  v2 capture reads the ramp; equal values of the two confirm nothing;
- `unmatched` is a first-class outcome; the matcher never forces totality.
  Contradictory part evidence (both sides attributed, to different parts)
  BLOCKS a match rather than being overridden by textual similarity.

## The layers

### 0. Part correspondence (`align_parts`)

Cross-version identity of `parts[]` by a unique-key cascade (each tier only
accepts keys unique on both sides; leftovers fall through):

| tier | key | reading |
|---|---|---|
| `content` | file, op, role bits (cond/assign/decl), text, logical_line, temp | unchanged part |
| `content-line` | … minus temp | temps renumbered by an edit elsewhere |
| `content-text` | … minus line | statement moved |
| `edited-slot` | file, temp, line (temp≠"") | **same slot, text edited — the edit candidates** |
| `occurrence` | content-text collisions, equal counts, table order | duplicated sub-expressions; value-verifiable |

`file` is corresponded across versions by the artifact `files[]` order when
the path lists differ but have equal length (a renamed kernel file is still
the same file: `stencil_ref.cu` ↔ `stencil_bug.cu`); always noted in
`notes`, never silent. `edited-slot` pairs flow into instruction pairs as
`part_edited: true` — "structurally the same computation, semantically
changed", which is exactly the shape of an edit's blast radius.

### 1. Local CFG (`_build_cfg`)

Basic blocks per function from `split_insns` (labels + control-transfer
opcodes; taken edges label-resolved; guarded transfers fall through;
BRX/JMX → `term_indirect` with no fabricated edges; back edges marked).
Method string is embedded in the output (`cfg_*.method`). This is a
matching-granularity CFG, deliberately minimal; when the sassflow layer
(`flow@1`, SASS_VIEWER cluster A) lands in artifacts, its exact blocks/edges
can replace this local computation — seam: `_build_cfg` is the only
producer of block structure here.

### 2. Block matching (`_match_blocks`)

1. **Exact pass** — identical normalized signatures (`(norm, common-part)`
   per instruction), unique per side → `exact`; equal-count repeats pair in
   address order → `exact-occurrence`.
2. **Similarity pass** — greedy descending over
   `0.45·Jaccard(mapped part sets) + 0.35·opcode-sequence ratio +
   0.1·same-terminator + 0.1·relative-position` (parts-free blocks, e.g.
   NOP padding: `0.8·opcode ratio`), threshold 0.5; `strong` ≥ 0.75 else
   `weak`.
3. **Attachment pass** — leftover blocks attach to their best partner above
   threshold, producing `1-N` / `N-1` / `N-M` groups: a rolled loop body vs
   its unrolled main-block + remainder-block expansion lands here.

### 3. Instruction matching within block groups (`_match_insns_in_group`)

Occurrence-ordered key tiers over the concatenated (address-ordered) group:

| tier | key | typical catch |
|---|---|---|
| `exact` | normalized SASS + mapped part | reordered/renamed instructions; `occ` tags for repeats (16 unrolled FFMAs) |
| `sass` | normalized SASS, part evidence absent/one-sided | lineinfo attribution drift (-O3 attributes an epilogue to the closing brace, -O1 to its parts) |
| `anchored` | opcode + mapped part | operand drift under the same source anchor; 1-vs-k expands to 1-N with `iter` tags |
| `part` | sole leftover carriers of one part | same sub-expression compiled to a different opcode (LEA ↔ IMAD index math) |
| `opcode` | opcode only, non-contradicting parts | weak best-effort row pairing for the diff view — labeled, filterable |
| *(absorb)* | leftover attaches to the UNIQUE `(opcode, part)` host | unroll copies with per-iteration immediates whose exact-text sibling was already taken (`LDG [R+0x4/0x8/0xc]`) |
| `moved` | global pass, (norm + part) unique both sides | instructions hoisted/sunk across blocks |

Normalization (`norm_sass`): register NUMBERS → class (`R`, `UR`, `P`, `B`),
`.reuse` dropped, predicate keeps polarity only, label names dropped;
immediates, `c[bank][ofs]`, `SR_*`, `RZ/URZ/PT` and opcode modifiers kept
verbatim (they are semantic — a changed load offset is a changed tap).

After all passes `_retag_iters` makes fan-out consistent: any instruction
with k partners becomes an explicit `1-N`/`N-1` with `iter` 0…k-1 in
address order.

### 4. Value anchoring (optional)

`join_trace_parts` joins artifact parts ↔ trace subexprs by content
`(op, role bits, text, start_line)` — the literal operator token plus the
cond/assign/decl structural booleans — index-joining would be WRONG: the trace's
instrumentation split probes more sub-expressions (conditions, defs) and
renumbers temps. Unique-only, with occurrence-order for equal-count
collisions (noted).

Then:

- every part pair gets
  `value: confirmed|diverged|domain-mismatch|partial|inputs-differ` +
  `value_compared` (count of common `(tid, iter, occurrence)` cells compared
  as the trace diff compares two records, `trace.same_value`: bitwise via
  `trace._val_bits` — NaN-canonical, `-0.0 ≠ 0.0`, and a negative int, a
  bool and a float never equal another kind — and of one recorded `type`
  where both records carry one, so an `i32` 1 and a `u32` 1 are two
  values); a
  `domain-mismatch` pair also carries `value_domain: {a_only, b_only}` — the
  count of cells traced on only one side. `confirmed` demands identical domains,
  so a silenced-lane divergence OR a firing-count difference can never be
  mistaken for a clean confirmation;
- instruction pairs inherit the verdict of their part pair — a matched pair
  that is `diverged` is the precise blast radius of the edit (stencil:
  the three edited slots + `c1 * near` + both downstream sums; every other
  part bitwise-confirmed);
- ambiguous `occurrence` groups (≤4 candidates) are re-derived by exhaustive
  bijection: exactly one bit-consistent bijection ⇒ pairs re-pointed and
  promoted to tier `value` (e.g. two content-identical stores swapped by an
  edit); zero or several ⇒ no promotion, `value_check` reports the count
  (`"partial"` when a capture dropped firings, `"inputs-differ"` when the
  traces ran on different inputs, `"no_data"` when a candidate has no traced
  value).

## Feeding the unified diff view

The output is designed as the diff view's data contract:

- `block_pairs` order the two SASS panes into aligned lanes; `1-N` groups
  render as a fold ("×4 unrolled + remainder") with per-iteration expansion
  driven by `iter` tags;
- `insn_pairs.tier` is the row-color channel: `exact` renders quiet,
  `anchored`/`part`/`sass` highlight operand/attribution drift, `opcode`
  dims to hint-only, `moved` draws cross-block motion links, unmatched rows
  are inserts/deletes;
- `part_edited` + `value: diverged` is the semantic channel, independent of
  structure: rows can be structurally identical yet semantically red —
  that combination (matched shape, diverged bits) is precisely "the edit's
  consequence", and its complement (unmatched shape, confirmed bits) is
  "pure scheduling churn";
- `part_map.pairs[tier=edited-slot]` names the edit itself in source terms —
  the diff header ("`in[i + 1]` → `in[i + 2]` on line 9").

Cross-version latency comparison (LATENCY_MODEL pillar) consumes the same
pairs: per-instruction stall/issue deltas are only meaningful over matched
pairs, and `1-N` groups sum their N side before comparing.

## Validated results (sm_89, an earlier CUDA toolkit)

| case | matched A | matched B | tiers | unmatched |
|---|---|---|---|---|
| gemm `sgemm_tiled` -O3 vs recompiled -O3 | **112/112 (100%)** | 112/112 | all `exact` | none |
| gemm -O3 vs -O2 | **112/112 (100%)** | 112/112 | all `exact` | none — ptxas emits **bitwise-identical SASS** at -O2/-O3 for this kernel, so the case is degenerate (reported honestly; the -O1 row below is the real optimization delta) |
| gemm -O3 vs -O1 | 99/112 (88.4%) | 100/112 (89.3%) | 96 exact + 3 part + 1 moved | 13/12 insns of genuinely restructured address math (scalar↔uniform datapath, different index formulas) — correctly left unmatched |
| stencil_ref vs stencil_bug (1-tap edit) | 39/40 (97.5%) | 39/40 | 39 exact | A: exactly the edited tap's load (B CSE'd `in[i+2]` into the far tap's load); B: one surplus padding NOP |
| rolled vs `#pragma unroll 4` | 35/40 | 57/80 | exact + anchored 1-N | body LDG/FADD/FFMA each fan out **1-to-5 (4 unrolled + remainder), iters 0–4**; leftover loop-control plumbing honestly unmatched |
| CUTLASS `gemm_sgemm` self (2352 insns, 0 parts) | 100% | 100% | all `exact` | none; &lt;0.1 s |

Live value anchoring (GPU, seeded identical inputs): stencil diverged set ==
{edited slots, `c1 * near`, both downstream sums}; all other traced parts
bitwise-confirmed; the near-sum FADD pair carries `part_edited` +
`diverged`.

## What is hard / known limits

- **Part-attribution drift across configurations.** -O3 attributes gemm's
  epilogue to the closing-brace line (part `None`), -O1 to real parts; the
  `sass` tier absorbs the one-sided cases, but when BOTH sides carry
  *different* parts for the "same" instruction (one hoisted `ISETP` in
  gemm O3/O1), the contradiction rule leaves it unmatched. That is the
  honest choice, and the residue is visible in `unmatched`.
- **Iteration tags are occurrence order, not provenance.** ptxas interleaves
  unrolled iterations; without per-iteration provenance (no such thing in
  lineinfo) tags follow address order and are labeled as such. SASS-level
  proof would need value tracing at instruction granularity or unroll-aware
  DWARF, such as decoding `.nv_debug_info_reg_sass`.
- **N-to-M count mismatches** (e.g. 2 rolled copies vs 5 unrolled+remainder
  copies of *different* A instructions) pair the common prefix and label
  `count_mismatch`; full assignment would need a cost model over dataflow.
- **Dataflow-shape matching is not used yet.** Two instructions are never
  matched because their def-use webs are isomorphic; when sassflow's exact
  reaching-defs land (`flow@1`), def-use fingerprints become the natural
  next block/instruction feature — and the right fix for the O3/O1
  address-math residue.
- **Function pairing** is by name (+ sole-remainder fallback for renamed
  kernels). Renamed functions among several are not guessed.
- **Artifact ids are not stable across splitter evolution** — `webui/data`
  is a regenerated corpus. Consumers (and tests) must key on part TEXT /
  content, not on part indices; `extra-tests/kernelscope/test_match.py` does exactly that
  after this bit us mid-build (parallel pipeline regeneration shifted every
  part id).
