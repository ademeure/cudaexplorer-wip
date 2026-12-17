# Inline SASS: raw instruction words

A `__sass__` block row may hold the exact 128 bits of an instruction. It ships exactly as written,
and a gate after apply proves it (R7). This page is the raw-word companion to
[INLINE_SASS.md](INLINE_SASS.md) (the user guide) and
[INLINE_SASS_CONTRACT.md](INLINE_SASS_CONTRACT.md) (the contract). The code cites the rule ids
**R1** to **R16** used here. The parsing, decode and control checks live in
`studio/kernelscope/src/lineinfo_split/inline_sass/rawword.py`, and the footprint checks in
`inline_sass/bind_raw.py`.

A raw-word build sets the result's `unverified_schedule` field with `kind: "raw_words"`, the same
marker and banner that other builds with an unchecked schedule use
([design/UNVERIFIED_SCHEDULE.md](design/UNVERIFIED_SCHEDULE.md)).

## 0. What is built, and what is not

Raw words work end to end: syntax, decode, the refusals, the footprint reservation, the pinned
schedule, the byte lock and its gate, the read-only audit and the report fields. Where the build
differs from the rest of this page:

- **`clobber(...)` only adds units.** A word that `sass_rw` cannot classify refuses
  `raw_footprint_unknown`. A declared footprint for such a word (R3a) is not built. `clobber` adds
  units to a classified word's footprint, and it must cover the whole bank for the predicate-bank
  movers.
- **The decode agreement check lives in kernelbox.** kernelbox compares its schema decode with the
  recipe text that nvdisasm gave (`raw_decode_disagrees`). KernelScope decodes only through
  nvdisasm, because only `patch.py` may import kernelbox (contract D8).
- **The audit is kernelbox's pinned-row audit.** kernelbox's `sched.audit_pinned_rows` (fact
  `sched_audit`) runs on every raw-word kernel, and also after a fill. Its findings
  (`sched_explain.audit_unverified`) become the `raw_words` marker's deps.
- **No `REWRITER_VERSION` bump.** The marker shape is unchanged, and `arch` and `clobber` appear in
  the manifest only on raw blocks, so every existing manifest stays byte-identical and valid.
- **The UI is minimal.** The report rows carry `word`, `decoded`, `footprint` and
  `footprint_source`, and the banner is the shared unverified-schedule banner. Not built: editor
  decorations showing a word's decode, `.word` colouring in the source view, the Atlas's `.word`
  branch, and a table of raw rows in the report.
- **The unwritten-read warning (R3e) is not built.**
- **Seam-wait optimization is off in raw regions.** So a raw build keeps more inherited wait bits
  on the block's first row than its text twin does (in the GPU proof below, `MOV R40, R2` waits
  on B0, B1 and B2 instead of B0).
- **The byte lock ends at the build (R6a).** A later SASS text edit, sass-trace, `kbox_resched` or
  `raise_reference` on the shipped cubin treats raw words as ordinary rows.

**GPU proof (R13).** It ran on an RTX PRO 6000 (sm_120a) through the KernelBox MCP `run_cubin`
batch path. The kernel is a 4096-iteration FADD loop, written three ways:

- `is_text`, as text;
- `is_raw`, as a raw word with bit 44 set. nvdisasm reads the same `FADD R40, R40, R41` for it, but
  the assembler emits that text without the bit, so `assemble(decode(w), control(w)) != w`;
- `is_raw_slow`, as a raw word with stall 12 instead of 5.

The results:

- **Bytes.** The final cubin holds each word exactly once. The text and raw twins differ only at
  the FADD row and at the block's first row, whose seam wait mask the raw region keeps
  unoptimized.
- **Numerics.** All 24,064 outputs of the three twins and the pure-CUDA `ref_loop` agree bit for
  bit.
- **Timing.** By event timing, median of 6 interleaved rounds, text took 0.06027 ms (range
  0.06022 to 0.06102 ms) and raw 0.06026 ms (range 0.06026 to 0.06029 ms), so raw over text is
  0.9997. raw_slow took 0.07258 ms, so raw_slow over text is 1.204. The predicted ratio is 35/28 =
  1.25 for the loop body alone, diluted by the fixed launch overhead.
- **A finding in text rows too, not only raw words.** With `{S5} ISETP.NE.AND VP0` directly before
  `@VP0 BRA loop`, the loop ran once on silicon, because the branch read a stale predicate, in
  both the text and the raw twin. The nvidia_mimicry floor audit reported no dependency for that
  pair, and `{S13 Y}` on the ISETP fixed it. That is a predicate-to-branch floor gap in the
  scheduler's tables.

## 0a. Rulings that shape the build

- Every block holding a `.word` row gets the D21 fence, the same as a text EXIT. The word is
  undecoded at rewrite time and may be an EXIT, and ptxas must not move the author's own CUDA
  loads and stores across the block.
- The stall-0 word shown to the scheduler as stall 1 gets its stall 0 back only if the fill left it
  at 1. Any other change reaches the byte gate.

1. **A word nvdisasm rejects is an error.** It refuses `raw_word_undecodable`, the message starts
   `error:` and quotes nvdisasm, and nothing ships. There is no warn-and-ship mode.
2. **A raw EXIT is allowed and opaque.** EXIT is out of the refused set
   (`rawword.RAW_OPAQUE_ROOTS`), and apart from its table entry the tool models nothing about a raw
   EXIT. It is not a control-flow terminator, so rows after it stay reachable and the block still
   falls through, and it gets no exit drain and no EXIT warnings. Its offset is listed in
   `EIATTR_EXIT_INSTR_OFFSETS` like any other EXIT, and nothing else changes. A never-taken
   `@!PT EXIT` word is listed too, since every reader of the table counts it as an EXIT. Neither
   the build nor kernelbox's table checks exempt a raw row, so `verify-workspace` accepts a fresh
   dump of such a build and later SASS edits apply.

   It ships byte for byte like any raw word. **What it does on silicon is the author's problem.**
   For example, threads that leave early skip the block's out write-backs and every later store,
   and a CTA that exits before a barrier can hang. The rest of the control-flow, barrier and fence
   set still refuses.

   A raw BMOV is opaque the same way, and the build carries the warp-state warning a text BMOV
   gets (B0 to B15 are warp state).
3. **Stall 0 is allowed on any opcode,** and it is also the author's problem. The scheduler's
   encoding rule refuses stall 0 off NOP even on a pinned row, so kernelbox shows the scheduler
   and its audits such a word with stall 1 (`plan._raw_sched_view`) and ships the word's own stall
   0.

   Two control-field checks remain, both encoding rules that the assembler and nvdisasm enforce on
   the word itself: scoreboard index 6 in W or R, and stall 0 or 12 to 15 without yield.

## 1. Why

Some experiments need an encoding the text assembler will not spell, or a schedule the scheduler
will not allow: a `.reuse` or don't-care bit, a control word ptxas never emits, or a stall chosen
by hand for a microbenchmark. For these the author writes the word. The tool then has three jobs:
place those exact bytes at that row, keep everything around them correct, and never claim it
verified a schedule it did not verify.

## 2. Syntax (R1)

A raw row starts with `.word`. The spelling collides with nothing else in the grammar. It is not a
`.mark`, `.begin` or `.end` directive, it is not a label because it has no trailing `:`, and it is
not an opcode because opcodes start with an upper-case letter.

The value is exactly 128 bits of digits. The digit count decides, not the numeric value, so leading
zeros are required.

| Form | Digits | Order |
|---|---|---|
| `.word 0x<32 hex>` | 32 | the whole instruction, high 64 bits first (how the ISA Atlas prints one) |
| `.word 0x<16 hex>, 0x<16 hex>` | 16 + 16 | lo, then hi: the order `cuobjdump -sass` and `nvdisasm -hex` print |
| `.word 0b<128 binary>` | 128 | MSB first |
| dump paste (below) | 16 + 16 | lo, then hi |

- The `0x` or `0b` prefix is required. `_` and `'` digit separators are allowed in the hex and
  binary forms.
- kernelbox reads the high word from bytes 8 to 15, little-endian. So "high 64 bits first" (one
  value) and "lo, hi" (two values) name the same 16 bytes.
- **Dump paste.** The dumps print a word on two physical lines:

  ```
  /*0060*/  IADD R5, R0, 0x1 ;  /* 0x0000000100057835 */
                                /* 0x004fca00078e0000 */
  ```

  The author puts `.word` in front of the first line and leaves the second line as it is:

  ```
  .word /*0060*/  IADD R5, R0, 0x1 ;  /* 0x0000000100057835 */
                                      /* 0x004fca00078e0000 */
  ```

  The scan runs inside `syntax.strip_comments`' loop, so it sees the same multi-row `/* */` state,
  and a `.word` inside an open comment stays a comment.
  - On a paste row, the only tokens read are comments that are exactly `/* 0x<16 hex> */`. The
    instruction text between them (`c[0x0][0x28]` included) is ignored, and `//` tails are
    stripped first.
  - The first line must hold exactly one such comment, the lo word.
  - The next row must be exactly one such comment and nothing else, the hi word. It is consumed as
    the row's continuation and emits nothing.
  - Anything else is a `syntax` refusal naming both lines.
  - When the pasted text differs from the word's decode, the build warns ("the word ships; the
    pasted text is ignored").
  - The paste form is triggered by a `.word` row whose value is not one of the other three forms
    and which holds exactly one `/* 0x<16 hex> */`.
  - Pasted text may not hold `{` or `}`, because the rewriter's body scanner counts braces. A brace
    refuses `syntax` and names the line. nvdisasm instruction text has none in practice.
- A `.word` row takes no `{...}` span, because its control bits are in the word. A span is a `span`
  refusal ("a raw word carries its own control bits; drop the span").
- A `.word` row takes no guard, because a guard is in the word's bits. `@P0 .word` is a `syntax`
  refusal.
- There is one word per row, and the row owns its source line (section 9).
- **Arch binding (R1a).** A raw block must name its arch: `__sass__(arch(sm_120a), ...)`. A build
  for another arch refuses `raw_arch_mismatch`, because the same bits decode differently on each
  arch. `arch(...)` is legal only on a block that holds a raw row. The comparison uses canonical
  arch names (`rawword.canonical_arch`). `arch` and `clobber` go into `BlockOptions.to_json` and
  the manifest's validation (`manifest.py`).

## 3. Decode, and what the word may be (R2)

Every raw word is decoded twice, and the two readings must agree:

1. **nvdisasm**, through the one door `rsi_core.nvdisasm`.
   - `words()` gives each word's text at offset 0 (stored per word), and one `disasm()` of the
     block at a shifted base gives its text there. A text that changes between the two is
     position-dependent (section 3.3).
   - A word that `words()` calls illegal is decoded alone once more, to quote nvdisasm's error.
   - When no nvdisasm resolves, the build refuses `unavailable`.
2. **kernelbox's schema decode**, which is the reading the workspace, the scheduler and the audit
   use. kernelbox makes this comparison at apply, and a disagreement refuses
   `raw_decode_disagrees`.

The agreed decode feeds the SASS text shown for the word, the register footprint (section 4), the
refusals below, and line attribution and the Atlas match.

### 3.1 Undecodable words refuse (R2a)

When nvdisasm cannot decode a word, the build refuses `raw_word_undecodable`. The refusal names the
row and quotes nvdisasm's error (for example, "Unrecognized operation for functional unit 'uC' at
address 0x10; Illegal instruction found").

The reason is structural. One word that nvdisasm rejects makes it reject the whole kernel. The
kernelbox workspace, the scheduler, the redump byte check, the oracle gate, the SASS pane, traces
and ktime all decode the whole kernel. So the refusal comes at bind, with the row named, rather
than later as a generic patch error. It is an **error**, not a warning: the refusal starts
`error:`, and nothing ships. A word the schema cannot route refuses the same way, quoting
kernelbox's words.

### 3.2 Control flow and barriers refuse (R2b)

The build refuses `raw_control_flow` when the decoded word's root is in one set,
`rawword.RAW_REFUSED_ROOTS`, which unions:

- `syntax.CONTROL_FLOW_OPCODES`;
- the transfer families the matcher and the scheduler recognize, which that set lacks (`BRXU`,
  `JMXU`, `CALLU`, `CALLA`, `RETU` and the rest);
- MEMBAR, any `BAR*`, WARPSYNC, DEPBAR, ERRBAR, FENCE, SYNCS and NANOSLEEP.

The refusal says "write control flow, barriers and fences as text rows so their targets, attrs and
markers are tracked." Some of these are legal as text rows (BRA to a block label, WARPSYNC, a
constant BAR.SYNC), and that stays so. The matcher's barrier check and kernelbox's region-edge
check read text rows only, so a raw BAR, CALL or RET would otherwise pass them.

EXIT and BMOV are the exceptions (section 0a). A raw EXIT ships opaque, with no terminator and no
drain, but with its `EIATTR_EXIT_INSTR_OFFSETS` entry. A raw BMOV ships opaque too, with the
warp-state warning.

### 3.3 Position-dependent words refuse (R2c)

The build refuses `raw_pc_relative` when the word's nvdisasm text changes between the two base
addresses (section 3, item 1), or when the word matches kernelbox's `PCREL_RE`, `LEPC_RE` or
`RET_REL_RE`. `replace_region` moves rows, and kernelbox auto-anchors inserted PC-relative rows
and re-encodes them, which would change the bytes.

### 3.4 The word's own control bits (R2d)

`rawword.py` checks the control field the way the span parser does: stall 0 and stalls 12 to 15
need yield (raw yield 0), the W and R fields are 0 to 5 or 7, and the wait mask is 6 bits. A word
that breaks these refuses `raw_word_control`. nvdisasm would reject it anyway, and this names the
field.

Stall 0 on any opcode is allowed (section 0a). The scheduler sees such a word with stall 1, and the
word ships with its own 0.

## 4. Register footprint and avoidance (R3)

The **footprint** of a raw word is the set of R, UR, P and UP units it reads or writes, wide halves
included, plus every unit listed in the block's `clobber(...)` option. It comes from
`sass_rw.classify` on the decoded text, plus every explicit register operand.

- **Unclassifiable and partial words (R3a).** A word that `classify` returns as unknown refuses
  `raw_footprint_unknown`. A predicate-bank mover (`P2R`, `R2P`, `UP2UR`, `UR2UP`), where the
  classifier leaves out the mask-selected predicates (D23), needs `clobber` to cover the whole
  bank it can select, for example `clobber(P0-P6)`, or it refuses `raw_footprint_unbounded`.
- **Reserve, don't just check (R3b).** The footprint reaches every place bind reads a row's
  registers. A raw row gets a parse override that returns its footprint, used by the allocator's
  `foot` parser (`bind_core._pool_parsers`), by the row classifier and by every lifetime pass.
  `ParsedRow.raw_regs` is filled from the footprint, so the descriptor-pair choice avoids it. The
  allocator never hands out a row's own registers, so the override needs no new pool code. The
  reservation covers the whole region, not only the word's row, because an async result lands
  after issue and `hold_until` is only a preference. No `V*`, `UV*` or `VP*` token ever lands on a
  footprint unit.
- **Existing gates stay in force.** `_check_raw` refuses a footprint unit that is bound, live into
  the region, live after it, in the reserve, or above the ceiling without growth. A unit above the
  declared count grows the count on the existing path (R10).
- **No binder registers in raw words (R3c).** A raw word cannot know a binder's register before
  bind, so its footprint must not touch any binder unit (`in`, `out`, `inout`, or `entry_regs`).
  Otherwise the build refuses `raw_word_touches_binder` and gives the fix: move data through text
  rows, for example `MOV R40, $x`, then the raw word on R40, then `MOV $y, R42`. With this rule the
  role checks and the out-binder definite-assignment checks stay as they are, because only text
  rows touch binders.
- **Write attribution (R3d).** The write-attribution probe (contract section 7, step 7)
  re-renders a row with fresh registers, which cannot be done for a raw word. Raw rows skip the
  probe, and their footprint is checked directly against the region: every unit must be in the
  region's free set or be grown (R10).
- **Assembly (R3f).** Raw rows skip bind's assembly check and canonical-spelling adoption. Their
  text is the decode, and they are never re-assembled.
- **Reads of unwritten units (R3e).** A raw word that reads a footprint unit which no earlier row
  of the block writes on every path reads whatever the register held. That would be a warning, not
  a refusal, because it may be deliberate, but the warning is not built yet.

## 5. Scheduling mode and the pinned block (R4)

- **The mode is explicit (R4a).** A build that holds a raw word refuses `raw_needs_exact` unless
  its effective mode is `exact`, spelled `sched(exact)` on the blocks or `--mode exact`. The
  refusal names that fix, and the mode never changes implicitly. The effective mode is one mode
  per build (`modes._effective_mode`), and blocks that name different modes already refuse
  `sched_mode`, so `exact` covers the build's other blocks too.
- **Every authored row is pinned (R4b).** Once a block holds a raw word, every text row of that
  block needs an explicit span. A missing span refuses `raw_block_row_unpinned`, naming the row.
- **Tool glue rows stay scheduler-filled (R4c).** Binder copies, constant loads and descriptor
  loads are the tool's own rows, so the scheduler fills them, and a fill does run. The fill may try
  to add a wait to a pinned raw row (the scheduler engine allows pinned rows to gain wait bits),
  and section 6 locks that out. When the fill finds no schedule that respects the pins, apply
  refuses. This includes a scoreboard gap that only a wait on a raw row would close. The refusal
  names the raw row and the fix: add the wait to the word, or put a text row before it.
- **What the scheduler sees.** The scheduler decodes every word of the kernel, raw words included,
  so it is not blind to them, but it cannot refuse or change them.
- **Mixed builds.** In a build with raw words, blocks with free rows are filled in `exact` like
  everything else in that build, and the reply states the shipped mode.

## 6. The byte lock (R5)

A raw row carries its word end to end.

1. **KernelScope to kernelbox.** A `replace_region` recipe row has a `word` field (32 hex digits)
   beside `sass`, `control`, `attrs`, `line` and `file`, emitted by `patch.py`.
2. **Insert.** kernelbox's `sassedit/edits.py` accepts the field (`_recipe_region_rows`), and
   `_replace_region_rows` inserts the word as given, with no assembly, no prefetch and no control
   validation, since `rawword.py` already did that. It stamps a reserved row attr `RAW=<32 hex>`.
   Recipe `attrs` may not carry `RAW=`, so the row field is the only way in.
   - A row with `word` has `control: null` on the wire, and kernelbox reads its control from the
     word.
   - The row is stamped `PIN`, never `SCHED`, and counts as pinned everywhere. It is excluded from
     pending-row counts and from the assembly prefetch, it is in `explicit_rows` so barrier
     reallocation and full refill keep it pinned too, and KernelScope's `_seam_waits_for` and
     pending count treat it as pinned.
   - Its `sass` must equal the word's decode, which kernelbox checks, or it refuses.
3. **The mutation paths skip RAW rows.** If a path would need to change a raw word to stay correct,
   it refuses and names the row. It never edits the word.

| Path | Rule |
|---|---|
| seam wait OR into the first row | if the first inserted row is RAW and the seam union has bits outside the word's wait mask, refuse `raw_seam_waits`, naming the missing bits and the fix: add them to the word's B field, or start the block with a text row, which then carries the seam |
| `optimize_seam_waits` | KernelScope sends `optimize_seam_waits: false` on every region that holds a RAW row, so the optimizer never runs there |
| the fill adding waits to pinned rows | after the fill, kernelbox compares each RAW row's word with its `RAW=` attr, and a difference refuses `raw_word_needs_wait`, naming the row and the added bits (the fix: add them to the word, or put a text row before it) |
| dead-producer delete | `patch._sweep_dead_producers` keeps a producer whose predecessor or successor after the edit is a RAW row |
| branch anchor and re-encode | cannot fire, because PC-relative raw words refuse at bind (R2c); the retarget pass also skips RAW rows as defence in depth |

4. **The gate (R7).** After apply, and after fill, seam, retarget and regcount, apply-project
   checks that every RAW row's final 16 bytes equal its attr. It then emits the final positions in
   its facts, as `raw_rows: [{kernel, index, word}]`, and strips the attr. KernelScope checks again
   on the applied binary (the redump binary when verification ran), at those final indices. An
   operation report's `at_index` is taken when each op runs, and later ops shift it, so it cannot
   be used. Any difference refuses `raw_word_changed`, naming the row, the written word and the
   shipped word. This check is the gate, and the table's rules are there so that it never has to
   fire.

## 7. The read-only audit, and `unverified_schedule` (R6)

A pinned row is never checked by the fill, so a raw-word build runs an explicit read-only audit
after apply on every kernel that holds a raw row. It is kernelbox's pinned-row audit, which runs
the floor check of the words as written and the engine's pin audit (encoding, scoreboard, floor).
It never changes a word.

- **Attribution.** Findings are attributed with `pinned_edit_hazards(edited=<raw rows>)`. This
  counts a raw row whose stall sits inside a text-to-text window, and it drops the baseline
  findings of NVIDIA's own rows.
- **Incomplete or failed audit.** An audit that records an error, or whose findings cannot be
  read, refuses `raw_audit_incomplete`, naming the error. A shipped raw build never goes without
  its audit.

What happens to each finding:

| Finding | Touches a raw row? | Outcome |
|---|---|---|
| floor (`raw`, `war`, `waw`, `raw_or_dep`) | yes | a dep in `unverified_schedule.deps` |
| scoreboard or pin plan | yes | a dep in `unverified_schedule.deps`, because the scheduler cannot refuse these words |
| encoding | yes | cannot happen, because R2d refused it at bind |
| any finding | no | not a dep, and not refused |

A finding touches a raw row when its producer or its consumer row is one. The field has this shape:

```json
"unverified_schedule": {
  "kind": "raw_words",
  "reason": "raw words: schedule pinned as written",
  "deps": [ /* one entry per dependency; rule "scoreboard" for board findings */ ]
}
```

- There is no `shipped_mode` for raw words. The mode is in `sched.mode`.
- Each dep has `sentence`, `rule`, `reg`, `need` and `pinned` for floors, and `producer` and
  `consumer` rows with `line`, `file` and `text`. A scoreboard dep uses `rule: "scoreboard"` and
  names the board and the two rows.
- The field is `InlineSassResult.unverified_schedule`. It is carried verbatim to the
  `/api/inline_sass` reply and the history node (`serve/inline_sass_ops.py`), and the banner
  renders from the field alone (`outputpane_insass.js` `insassUnverifiedHtml`).
- `verification.schedule` reads `unchecked` whenever `unverified_schedule` is present, and
  `result.verification_scope` keys on the marker, not on the mode alone.

**The lock ends at the build (R6a).** Later edits of the shipped cubin see the raw words as
ordinary compiler rows: a SASS text edit, sass-trace, `kbox_resched`, and `raise_reference` (which
may raise a stall). No R7 gate runs there.

## 8. The report (R8)

`driver._instance_report` rows carry `word` (32 hex digits), `decoded` (the SASS text) and
`footprint_source`. `BlockRow.text` holds the decoded text, so `rows[].sass` keeps matching the
listing. `serve/inline_sass_ops.py` passes `instances` through verbatim to the reply and to the
reload's `bind_report`. The editor decorations and report table that would show this data are not
built (section 0).

## 9. Line attribution, regcount and attrs (R9, R10)

- **Lines (R9).** A `.word` row is a body row. Its patched row carries its `SRC=` tag through the
  contract's line-map path (section 13 of [INLINE_SASS_CONTRACT.md](INLINE_SASS_CONTRACT.md)), as
  `line` and `file` on the recipe row. A dump-paste continuation line emits nothing.
- **Regcount (R10).** A footprint unit above the declared count grows the count through
  `grown_regcounts` and `apply-project --set-regcount`, which patches the `.text` header and
  `EIATTR_REGCOUNT` together. Growth obeys `on_pressure`. The UR and predicate files never grow.
- **Attrs.** A new row's EXIT offset comes from the `EXIT` attr its recipe row carries, and
  kernelbox checks every EXIT offset against the decoded words. For a raw EXIT the build sets that
  attr from the word's decode, whatever its guard (section 0a, item 2). The other attrs that follow
  from an opcode (S2RCTAID, LD_CACHEMOD and the rest) work as for text rows. Control flow and
  barriers cannot occur (R2b).

## 10. Not built yet

- **A per-row floor exemption** in the scheduler (rows reported but never refused), so that a raw
  block no longer forces the whole build into `exact`. It comes with a frozen-row set that would
  stop the fill from asking for waits on raw rows.
- **The byte lock after the build** (R6a): later edits would keep raw words or refuse.
- **A declared footprint** for a word `sass_rw` cannot classify (R3a).
- **The unwritten-read warning** (R3e).
- **The UI beyond the report fields**: editor decorations, `.word` colouring and a table of raw
  rows in the report.
