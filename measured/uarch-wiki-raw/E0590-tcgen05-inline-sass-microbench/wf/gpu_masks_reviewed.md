## Masks topic (E0580, B200): findings, reviewed

`results_log.json` indexes every experiment, its script, its raw output and its result file. All paths are relative to `$SP/tc5/x_masks/`. Verdicts below were re-derived from the raw pickles and JSONs.

### Method

**Artifacts.** Four artifacts were built, all on B200:
- `tc5x_masks_1`: semantics, step blocks.
- `tc5x_masks_2`: timing ladders.
- `tc5x_masks_3`: several MMAs in one block.
- `tc5x_masks_4`: 2-CTA lane mask.

**Binary edits.** Each block is written as a plain base form with:
- a tag (`UMOV UVx, 0x7a0NN`);
- an 8-aligned uniform octet loaded from the cfg;
- keep-alive reads of the octet after the wait.

The operand, the modifier bits (84/86/81/82) and BUFFER [79:81) are then binary-edited. The inline_sass refusal that motivated this (REFUSED_BIND) was not preserved: `tc5x_masks_0_dry.json` was overwritten by a successful dry run. The "group_too_narrow" refusal for a TS `tmem[UV2]` operand is likewise not in any saved output.

**Disassembly checks.**
- Every edited MMA was re-disassembled for `tc5x_masks_1`, `tc5x_masks_3` and `tc5x_masks_4`, and for exp9/exp10b.
- For `tc5x_masks_2` (timing), only the first MMA of blocks 0 and 1 was re-disassembled. The other ladder MMAs and the single-MMA block were not checked.

**Data encoding.** D = (m+1) + 512(n+1) + v·2^18 + w·2^20. Every cell identifies its row, column, A variant and B variant. The sentinel is 2^23 (decodes as w=8, never produced by data).

**Repetitions and traps.** All collector tests (exp3, 5, 6, 6b, 6c, 7, 8) ran twice and were bit-identical. Every trap is 715. Nothing hung.

### R0. ptxas lowering (CONFIRMED)

| PTX | SASS |
|---|---|
| cg1 `{dl0..dl3}` | `UR20..23`, operand UR20 |
| cg2 8 words | `UR8..15`, operand UR8 |
| `.ws` zero-col-mask | `UR34` pair |
| `collector::a::fill/lastuse/use/discard` | `.A_KEEP/.A_REUSE/.A_REUSE.A_KEEP/none` |
| `.ws collector::bN::fill/use/lastuse/discard` | `.B_KEEP/.B_REUSE.B_KEEP/.B_REUSE/none` + `.BUFFERn` |

### R1. disable-output-lane (non-.ws)

**URs read, cg1: 4. CONFIRMED.**
- Words 4-7 set to all ones disable nothing.
- Words 1<<k disable lanes 0, 33, 66 and 99.

**Base alignment, cg1: 4-aligned. CONFIRMED.**
- UR0 works. UR4 works and reads UR4..7.
- UR1, UR2 and UR6 trap (715).
- Only these three misaligned bases were tested.

**Mapping: bit i of UR[base+j] is TMEM lane 32j+i. CONFIRMED.**
- Holds on all single-bit, full-word and random cells.
- Holds for TS, i8 and e4m3.

**Disabled lanes keep their old D. CONFIRMED.**
- In `!acc` cells the disabled lanes still hold the sentinel, not 0. These are the decisive cells; accumulate cells cannot separate "keep" from "+0".
- Columns ≥ N are untouched. This is shown by the N=64 cells; the N=256 version of the check is vacuous.

**M=64 uses the same physical-lane mapping. CONFIRMED.**
- M=64 rows sit in lanes (m//16)·32 + m%16.
- The row-index hypothesis fails on all 3 M64 cells.
- The `match_H_row_index` key in `exp1_result.json` comes from no archived script. It was recomputed in review.

**cta_group::2: 8 URs. CONFIRMED.**
- Words 0-3 map to rank 0 (the issuing CTA in every test), lanes 32j+i.
- Words 4-7 map to rank 1.
- Holds at M=256 and M=128.
- A UR4 base traps. 8-alignment rests on this single case.
- `M256_rand_acc` has the same disabled set as `M256_rand`; its "mixed" lanes are only a baseline artifact.

**Throughput: unchanged. CONFIRMED.**
- cy/MMA is unchanged for SS M=64/128 × N=64/128/256 and for TS N=16..256.
- Single-MMA completion is +0 to +1 cy (SS M128N64: 136 → 137).
- Caveat: the value gate was off for masked timing cells. For `h_ss_m`, the run itself does not show the mask was active.

### R2. .ws zero-column mask descriptor

**It is the PTX descriptor, not a raw bitmask. CONFIRMED.**
- Bit 39 gates the whole mask.
- Each sub-mask alternates, starting with fs_i.
- Runs of 1 (B column zeroed) last skip+1 columns; runs of 0 last use+1 columns. This agrees with the PTX examples; the PTX field text has the two swapped.
- Model2 matches 55/55 cells (independently recomputed).

**Start count. CONFIRMED.**
- sc_i shortens the first run to max(L_first − sc_i, 1). It is not a plain skip.
- Tested only for (skip, use) = (2,3) and (1,2).

**Sub-masks by M. CONFIRMED.**
- M=128: one sub-mask; sc1-3 and fs1-3 are ignored.
- M=64: two halves.
- M=32: four quarters.

**Effect of a zeroed column. CONFIRMED.** The column contributes 0: D=0 with `!acc`, D unchanged with acc.

**Mask bits index the output column, after any shift. CONFIRMED.**

**Column shift (bits 56-61): output column n reads B column n+s at every M. CONFIRMED.**

**URs read and alignment. CONFIRMED.**
- 2 URs. Junk in words 2-3 has no effect.
- The base must be even: UR1 and UR3 trap; UR0, UR2 and UR6 work.

**Reserved bits 36-38: NOT EVALUATED.** Only bit 36 was set, and with Non-Zero=0 and no shift. That bit neither trapped nor changed D in that case.

**Other forms. CONFIRMED.**
- Works on TS .ws.
- On a B_REUSE MMA the mask applies at the reusing MMA.
- The collector stores the unmasked B.

**Throughput. CONFIRMED.**
- Descriptors zero, ex2 and all-columns-zero leave cy/MMA unchanged; single completion +1 cy.
- A shift costs cy/MMA (`res_exp4.json`, slot `hws_z`; base → shift 8 with max_shift 1 / shift 32 with max_shift 3):

| | N=64 | N=128 | N=256 |
|---|---|---|---|
| M=128 | 48 → 50 / 56 | 74 → 76 / 82 | 138 → 140 / 146 |
| M=64 | 32 → 34 / 42 | 48 → 50 / 60 | 80 → 82 / 92 |
| M=32 (shift 8 only) | 28 → 32 | 44 → 48 | 76 → 80 |

Per-rung example: M128 N64 shift 8 gives 1689 / 3289 / 6489 / 12889 cy for 32 / 64 / 128 / 256 MMAs.

### R3. idesc max_shift [30:32) on .ws

**Upper bound that legalises the shift. CONFIRMED.**
- A shift s is allowed only if s ≤ {0, 8, 16, 32}[max_shift]; otherwise 715.
- Every s ≥ 1 traps with max_shift=0.
- Boundaries s8/9, s16/17 and s32/33 behave as stated.

**M=32 with max_shift=3 traps even without a shift. CONFIRMED.**

**On its own it has no observable effect. CONFIRMED.**
- Values, throughput and single-MMA completion are unchanged.
- On non-.ws forms it is ignored (one value cell, no timing).

**It does not change how many B columns a B_KEEP fill captures. CONFIRMED.** The fill captures exactly N columns (N=64 with max_shift 0-3; N=128 with max_shift 0 only).

### R4. Collector value semantics

**A collector (non-.ws)**
- In the reuse window (back-to-back, or a commit without a wait), `.A_REUSE` ignores its own descriptor and uses the filled A: `ak|ar`, `ak|bar3|ar` and `mak|mar` all give v=1. CONFIRMED.
- That it skips the smem read is **not shown by value tests**. No smem rewrite was done inside the window, so a re-read at the fill's address is not excluded. Throughput supports a skip only indirectly (mm2 akeep 8 cy vs 39 cy plain at M128N8).
- After commit + wait, separate blocks, or an idle spin, REUSE silently re-reads smem through its own descriptor, with no trap. CONFIRMED.
- The drop threshold, measured from before MMA1 to after MMA2 issue: M128N64 reuses at 64 cy and drops at ≥ 96; M128N256 reuses at 160 and drops at ≥ 192. The granularity is 32 cy.
  - The N256 cells cannot separate "reused" from "MMA2 not written", because both MMAs write the same columns with the same B.
  - The pipe-drain cause is an inference.
- Any intervening MMA without A_KEEP/A_REUSE drops the collector: plain SS, plain .ws, .ws B_KEEP. CONFIRMED.
- `use` keeps the collector and `lastuse` invalidates it. SS and TS share one A collector. REUSE without a prior KEEP reads memory. All CONFIRMED.

**B collector (.ws)**
- **BUFFERn selects distinct storage** for the pairs tested: b1/b2, b0/b3, and b0 vs b1. At least two buffers can be valid at once.
  - "Four independent buffers" is NOT EVALUATED: no 3- or 4-way fills were done, and b0/b2, b1/b3 and b2/b3 were not tested.
- A never-filled buffer reads smem. CONFIRMED.
- Buffers survive commit + wait and a 1056-cy gap. CONFIRMED.
- B_REUSE skips smem and ignores its own descriptor (rewrite test plus rewrite control). CONFIRMED.
- What invalidates a buffer (CONFIRMED):
  - lastuse;
  - a .ws discard on buffer n invalidates n (checked for n = 0 and 3), and d0 and d2 spare b1;
  - a non-.ws MMA invalidates b0 (with A_KEEP) and b1 (plain);
  - a TS .ws discard invalidates b0;
  - b2 and b3 were not tested.
- Reuse with a different N or M re-reads smem. CONFIRMED.
- **Column-shifted reuse. CONFIRMED.**
  - Columns whose source is below N come from the buffer.
  - The extra s columns are fetched at the **fill's** smem address, never the reuse descriptor.
  - A `use` with a shift appears to extend the buffer. This rests on a second smem rewrite that has no positive control.
- **Non-.ws:** `.BUFFER1` alone traps (715). A B_KEEP-then-B_REUSE pair traps, but which modifier causes it is not isolated.

**Throughput** (`res_exp4.json`)
- B_REUSE.B_KEEP costs the same on BUFFER0-3, and reproduces mm2 bkeep exactly:

| M | N=64 | N=128 | N=256 |
|---|---|---|---|
| 128 | 39 | 64 | 128 |
| 64 | 23 | 32 | 64 |
| 32 | 15 | 18 | 32 |

- Repeated same-shift reuse (shift 8) costs the same as unshifted reuse. This is the steady state, with the buffer already extended; a first shifted reuse after an unshifted fill was not measured.
- A_REUSE.A_KEEP with a lane mask runs at 32 / 64 cy for N = 64 / 128, the same as mm2 akeep.
- mm2 "alast" runs at plain speed, consistent with the smem fallback.

### Open items (NOT EVALUATED)
- A-collector smem skip by value: needs an in-window smem rewrite.
- B: 3- or 4-buffer capacity and all aliasing pairs; non-.ws and TS-discard effects on b2 and b3.
- Zero-col reserved bits 36-38 with Non-Zero=1.
- Non-.ws B_KEEP vs B_REUSE trap, isolated.
- The first shifted reuse after an unshifted fill.
- A positive control for the second rewrite slot.
- Lane and zero-col masks on .sp forms; cg2 lane-mask throughput; block-scaled collectors; B300.