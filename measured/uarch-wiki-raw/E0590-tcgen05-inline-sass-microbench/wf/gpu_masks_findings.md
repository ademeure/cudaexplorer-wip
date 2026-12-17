The harness refused to write `FINDINGS.md` because subagents may not create report `.md` files. The findings are in this text instead. `results_log.json` indexes every experiment, its script, its raw output and its result file. All paths are relative to `$SP/tc5/x_masks/`. Wall clock was about 08:59–10:15 UTC.

## Method

**Artifacts.** I built four artifacts, all on B200:
- `tc5x_masks_1`: semantics, step blocks (`gen_msk.py`).
- `tc5x_masks_2`: timing ladders (`gen_mskt.py`).
- `tc5x_masks_3`: semantics, several MMAs in one block (`gen_msk3.py`).
- `tc5x_masks_4`: 2-CTA lane mask (`gen_cg2m.py`, built from a copy of x_scaled's `gen_cg2sem.py`).

**Why binary edits.** The inline_sass read/write model refuses the extra UR operand. The exact error is `REFUSED_BIND ... sass_rw does not know 'UTCHMMA' (no rule: its R/W footprint would be a guess)` (`tc5x_masks_0` dry run). So every block is written as a plain base form, with:
- a tag (`UMOV UVx, 0x7a0NN`);
- an 8-aligned uniform octet `UXV0` loaded from the cfg;
- keep-alive reads of the octet after the wait.

The operand, the modifier bits (84/86/81/82) and the BUFFER field [79:81) are then binary-edited by `msk_edit.py`, `mskt_edit.py`, `msk3_edit.py` and `exp10.py`. Every edited MMA was re-disassembled to check it; the results are in the `*_edit_report.json` files. The octet R2URs come at least 13 instructions before the MMA.

**Harness gotcha.** A TS A operand written as `tmem[UV2]` is now refused with `group_too_narrow`; it needs a UR pair (`tmem[UDVk]` with `.y = URZ`).

**Data encoding.** bf16, K=16, with D = (m+1) + 512(n+1) + v·2^18 + w·2^20. A variants are v = 1..3 and B variants are w = 1..4 (`mlib.py`), so every D cell says which row, column, A and B produced it.

**Repetitions and traps.** All collector tests ran twice and the two runs were identical. Every trap is `CUDA_ERROR_ILLEGAL_INSTRUCTION (715)`. No test hung.

## R0. What ptxas emits

This comes from disassembling the existing donor cubins; no GPU run was needed.

| PTX | SASS | source |
|---|---|---|
| cg1 `{dl0..dl3}` | `UR20..UR23`, operand `UR20` (4-aligned) | `$SP/tc5/donor2.cubin` donor2b rows 67-74 |
| cg2 8 words | `UR8..UR15`, operand `UR8` | donor2a rows 126-134 |
| `.ws` zero-col-mask (u64) | `UR34` pair | donor2b rows 64, 93 |
| `collector::a::fill / lastuse / use / discard` | `.A_KEEP / .A_REUSE / .A_REUSE.A_KEEP / none` | donor1 rows 109-114 |
| `.ws collector::bN::fill / use / lastuse / discard` | `.B_KEEP / .B_REUSE.B_KEEP / .B_REUSE / none`, plus `.BUFFERn` | donor1 rows 117-118, donor2b rows 90-91 |

## R1. disable-output-lane on non-.ws forms

Sources: `exp1_result.json` (raw `raw/exp1_0.json`), `exp9_result.json`, `exp10_result.json`, `exp10b_result.json`.

| question | verdict | evidence |
|---|---|---|
| How many URs are read (cg1)? | **4**, CONFIRMED. Setting words 4-7 to all ones disables nothing. Words of the form 1<<k disable lanes 0, 33, 66 and 99. | cells `m0_hi4_only`, `m0_distinct` |
| Base alignment (cg1) | **Must be 4-aligned**, CONFIRMED. UR0 works. UR4 works and reads UR4..7. UR1, UR2 and UR6 trap with 715. | `h_ss_m4_distinct`, `h_ss_m1/m2_distinct`, exp9 `lm_UR6` |
| Bit to lane mapping | **Bit i of UR[base+j] is TMEM lane 32j+i**, CONFIRMED. All 10 single-bit cells, 4 full-word cells and 4 random cells match exactly, with no partial lanes. | `m0_bit_*`, `m0_full_*`, `m0_rand*` |
| Do disabled lanes keep their old D? | **Yes, across all N columns**, for both accumulate (`acc`) and non-accumulate (`!acc`) MMAs. Columns at or beyond N are untouched. CONFIRMED. | `m0_rand0_acc1`, `m0_rand2_acc1`, `N256_*` (`cols_beyond_N_untouched`) |
| Does M=64 use a different mapping? | **No.** The bit still means the physical TMEM lane; M=64 rows simply sit in lanes (m//16)·32+m%16. The row-index hypothesis is REFUTED. | `M64_*` (`match_H_off0` true, `match_H_row_index` false) |
| Kinds and forms | TS, kind::i8 and e4m3 behave identically. | `ts_rand1`, `i8_rand1`, `e4_rand1` |
| cta_group::2 | **8 URs, 8-aligned** (a UR4 base traps with 715). Words 0-3 map to the issuing CTA (rank 0), lanes 32j+i. Words 4-7 map to the peer CTA (rank 1). This holds at M=256 and M=128. | exp10 cells `M256_full_w0..w7`, `M256_distinct`, `M128_rand` |
| Throughput | **Unchanged** cy/MMA for SS M=64/128 × N=64/128/256 with masks zero, all-lanes, w0+w2 and random. TS N=16..256 is also unchanged. Completion of a single MMA takes +0 to +1 cy (SS M128N64: 136 → 137). | `res_exp4.json`, slots `h_ss_m` and `h_ts_m`, with `rung_done_med` |

The cg2 `M256_rand_acc` cell shows "mixed" lanes only because it is compared with a non-accumulating baseline. Its disabled-lane set is identical to `M256_rand`.

## R2. .ws zero-column mask

Sources: `exp2_result.json`, `exp2c_result.json`, `zc_model_check.json` (55/55 cells match), `exp8_result.json`.

| question | verdict |
|---|---|
| Is it a raw 64-bit column bitmask? | **REFUTED.** It is the PTX zero-column-mask *descriptor*. For example, lo=3 with Non-Zero bit 39 = 0 zeroes nothing (`nz0_fields`). |
| How the mask is generated | CONFIRMED on 55 cells (`an2m.py` model2). Bit 39 gates the whole mask. Each sub-mask is an alternating sequence starting with fs_i. Runs of **1 (B column zeroed) last skip+1 columns** (bits 40-47) and runs of **0 last use+1 columns** (bits 48-55). This agrees with the PTX examples; the PTX field descriptions have the two swapped. |
| Start count sc_i | It shortens the **first run** to max(L_first − sc_i, 1), not a plain skip of sc_i bits. Cells `sc5_M128` and `sc5fs1_M128` differ from the naive skip model; `sc2..sc200_fs0/1` in exp2c and `m64_sc` agree with the clamp. |
| Sub-masks by M | M=128 has one (sc1-3 and fs1-3 are ignored, `sc_other_M128`). M=64 has two halves (`ex3_*`, `m64_sc`). M=32 has four quarters (`ex4_M32_noshift`, `ex4_M32_N128`). |
| Effect of a zeroed column | It contributes 0. With `!acc`, D=0; with `acc`, D keeps D_old (`ex2_M128_acc1`). |
| Which column does a mask bit index? | The output column, after any shift (`ms3_s8_ex2_M128`, `ms1_ex4_M32`). |
| Column shift (bits 56-61) | Output column n reads B column n+s at every M (`ms*_s*` cells: S+1, S+8, S+9, S+16, S+17, S+32, S+5). |
| URs read and alignment | 2 URs. Junk words 2-3 have no effect. The base must be even: UR1 and UR3 trap with 715; UR0, UR2 and UR6 work (`z1_ex2_M128`, exp9). |
| Reserved bits 36-38 | Ignored (`resv36_M128`). |
| Other forms | Works on TS .ws (`ts_ws_zero`). On a B_REUSE MMA the mask applies at the reusing MMA. The collector stores the unmasked B (`reuse_with_ex2`, `fill_with_ex2_reuse_plain`). |
| Throughput | No change for descriptors zero, ex2 or all-columns-zero at any M or N; single-MMA completion +1 cy. A shift costs cy/MMA (table below). |

Shift cost from `res_exp4.json`, slot `hws_z`. Each cell is cy/MMA as base → shift 8 (max_shift 1) / shift 32 (max_shift 3).

| | N=64 | N=128 | N=256 |
|---|---|---|---|
| M=128 | 48 → 50 / 56 | 74 → 76 / 82 | 138 → 140 / 146 |
| M=64 | 32 → 34 / 42 | 48 → 50 / 60 | 80 → 82 / 92 |
| M=32 (shift 8 only) | 28 → 32 | 44 → 48 | 76 → 80 |

Example per-rung data: M=128 N=64 shift 8 has `rung_done_med` = 1689 / 3289 / 6489 / 12889 for 32, 64, 128 and 256 MMAs.

## R3. idesc max_shift, bits [30:32), on .ws

- **It is an upper bound that legalises column shift**, CONFIRMED. A shift s is allowed only if s ≤ {0, 8, 16, 32}[max_shift]; otherwise the MMA traps with 715.
  - Every s ≥ 1 with max_shift=0 traps (exp2 `shift*` cells after the isolated rerun).
  - ms1 s9, ms2 s17 and ms3 s33 trap; ms1 s8, ms2 s16 and ms3 s32 run (exp2c).
- **M=32 with max_shift=3 traps** (715) even without a shift (`maxshift3_M32N64`, exp4 `hws_rk0_z` M=32 buf0+ms3 ×3). This matches PTX's "max 16 for M=32".
- **On its own it has no observable effect**:
  - values equal the baseline (`maxshift1..3_*`);
  - throughput and single-MMA completion are identical (`res_exp4.json`, `hws_ss` ms1..3);
  - on non-.ws forms it is ignored (`maxshift3_nonws_M128N64`, `equals_plain_AB`).
- **It does not change how many B columns a B_KEEP fill captures**, which is always exactly N. Filling with ms1/2/3, rewriting smem, then reusing with a shift gives columns ≥ N from the rewritten smem (`exp6c.log`).

## R4. Collector modifiers: value semantics

Sources:
- `exp3_result.json` / `an3_exp3.txt`: one MMA per block, with commit and wait between blocks.
- `exp5_result.json` / `an3_exp5.txt`: several MMAs in one block.
- `exp7_result.json`: idle-gap sweep.
- `exp6*`, `exp8*`.

**A collector (non-.ws)**
- A_REUSE truly skips reading smem and ignores its own descriptor, but only while the previous MMA has not finished draining:
  - CONFIRMED back-to-back: `ak|ar` gives D2 v=1 with the descriptor pointing at A2.
  - A commit without a wait in between still reuses (`ak|bar3|ar` v=1).
  - With a lane-mask operand present it still reuses (`mak|mar`).
- After a commit plus wait (`ak|wait2|ar` v=2), separate blocks (`A_k_r` v=2), or an idle spin, REUSE silently re-reads smem through its own descriptor. A rewrite between the steps shows the new data (`A_k_rw_r` v=2). There is no trap.
- The idle threshold, measured as gap from before MMA1 to after MMA2 issue (`exp7_result.json`):
  - M128 N64: still reused at 64 cy, dropped at 96 cy or more.
  - M128 N256: still reused at 160 cy, dropped at 192 cy or more.
  - So the threshold grows with the duration of MMA1. The 32-cy granularity and the "pipe drain" explanation are an inference.
- Any intervening MMA without A_KEEP/A_REUSE drops the A collector: a plain SS MMA, a plain .ws MMA, or a .ws B_KEEP MMA (`ak|p|ar`, `ak|wp|ar`, `ak|wk0|ar` all give v=2).
- Lifecycle and SS/TS sharing:
  - `.A_REUSE.A_KEEP` (use) keeps the collector valid (`ak|ark|ar` 1,1,1).
  - `.A_REUSE` alone (lastuse) invalidates it (`ak|ar|ar` 1,1,3).
  - SS and TS share one A collector: `tak|tar` 1,1; SS fill then TS reuse gives `ak|tar` v=1; TS fill then SS reuse gives `tak|ar` v=3.
- **REUSE without a prior KEEP reads memory.** Values are correct and nothing traps (`p|ar`, `A_plain_r`, `A_pair_n_r` v=2).

**B collector (.ws)**
- **BUFFER0-3 are four independent buffers.**
  - Filling b1 and b2, then reusing b1, gives the b1 data (`B_k1_k2_r1` w=1); reusing b2 gives the b2 data (`B_k1_k2_r2` w=3).
  - Same on b3 (`B_k3_k0_r3` w=4).
  - Reusing a buffer that was never filled reads smem (`B_k0_r1`, `B_pair_k0_r1` w=2).
- B buffers survive commit plus wait (`B_k0_r0`) and a 1056-cy idle gap (exp7 `B_spin*` all w=1).
- **B_REUSE skips smem**: after a rewrite, the old data is still used (`B_k0_rw_r0` w=1). The reuse MMA's own descriptor is ignored.
- What invalidates a buffer:
  - lastuse invalidates it (`B_k0_r0_r0` 1,1,3);
  - a .ws discard on buffer n invalidates buffer n only (`B_k0_d0_r0`, `B_k3_d3_r3` w=2; `B_k1_d0_r1`, `k1_d2_r1` survive);
  - a non-.ws MMA invalidates b0 and b1 (`B_k0_A_k_r`, `wk0|ak|wr0`, `k1_nonws_r1`; b2 and b3 were not tested);
  - a TS .ws MMA without collector bits (discard on b0) invalidates b0 (`k0_ts_ws_r0`).
- A reuse with a different N or M re-reads smem (`B_k0_r0_N128`, `B_k0N128_r0N64`, `fill_M128_reuse_M64`).
- **Column-shifted reuse**:
  - columns whose source is below N come from the buffer;
  - the extra s columns are fetched from smem at the **fill's** address, not the reuse descriptor (`exp6b_percol.txt`: shift 8 gives columns 0-55 w=1 and 56-63 w=2; w=3 is never seen);
  - a `use` (REUSE.KEEP) with a shift extends the buffer with those columns (`exp6c.log`, last cell).
- **Non-.ws forms**: B_KEEP/B_REUSE and BUFFER1 trap with 715 (`nonws_bk_br`, `nonws_b1_alone`).

**Throughput** (`res_exp4.json`)
- B_REUSE.B_KEEP costs the same on BUFFER1, 2 and 3 as on BUFFER0:

  | M | N=64 | N=128 | N=256 |
  |---|---|---|---|
  | 128 | 39 | 64 | 128 |
  | 64 | 23 | 32 | 64 |
  | 32 | 15 | 18 | 32 |

  These reproduce `gen/res_mm2_coll.json` bkeep exactly.
- A shifted reuse is free (`hws_rk0_z` shift 8: 39/23/15, the same as above).
- A_REUSE.A_KEEP with a lane mask runs at 32 / 64 cy for N = 64 / 128, the same as mm2_coll akeep.
- `res_mm2_coll` "alast" (A_REUSE with no valid fill) running at plain speed is consistent with the smem fallback shown above.