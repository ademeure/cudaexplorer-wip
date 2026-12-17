All six items are done, plus two follow-ups: LD/ST sharing inside a sub-partition, and UTCSHIFT.2CTA. Wall time was about 29 minutes (18:55 to 19:24 UTC). The verdict tally is 36 CONFIRMED, 1 REFUTED and 2 NOT-EVALUATED, all in `verdicts.json`. Each entry gives the claim, verdict, file and cell.

Every path below is under `$SP/tc5/x_tmcp2/`, where `SP=<scratch>`.

**Builds** (artifact, generator, source file actually built):
- `tc5x_tmcp2_1`: timing ladders, `gen_t2.py tl` → `t2_tl.cu`.
- `_2`: value and edit kernels, `gen_t2.py sv` → `t2_sv.cu`.
- `_3`: UTCCP and UTCSHIFT, `gen_c2.py` → `c2.cu`.
- `_4`: the same ladders with 16 NOP padding, `t2_tlpad.cu`.
- `_5`: LD and ST warps running side by side, `t2_mix.cu`.
- `_6`: UTCSHIFT.2CTA, `sh2c.cu`.

`gen_c2.py` was edited after `_3` was built. Its cp2c fill code is now written differently (same behaviour), so treat `c2.cu` as the source of record for `_3`. `gen_t2.py tl` output is unchanged; I checked the md5.

Binary edits were checked by re-disassembly: `t2edit_report.json`, `c2edit_{sh,cpi,sh2c}.json`. Every `raw_*.json` holds the full `run_batch` return with outputs inlined.

## (1) Is the TMEM streaming rate per sub-partition or SM-wide? (`res_tl.json`, `laws_tl.json`)
Setup: 16 CTAs; active-warp masks nw1, 2diffSP, 2sameSP, 3sameSP, 4 (one per SP), 4sameSP, 8, 16; ladders of 1/2/4/8/16/32 ops. Every rung stores raw t0/t1. Slopes are taken from the SM window (max t1 − min t0).

- **The rate is per sub-partition (SP = warp % 4). CONFIRMED.**
  - 32x32b.x32 LD, cy/op per warp: 16.000 at nw1, 16 for 2 warps in different SPs, 32/48/64 for 2/3/4 warps in the same SP, 16 for 4 warps one per SP.
  - ST gives the same numbers.
  - So one warp gets 256 B/cy, one SP is capped at 2 cols/cy, and the SM reaches 1024 B/cy only when all 4 SPs are busy.
  - x8, x16, 16x64b.x8 and 16x256b.x2 follow the same pattern.
- **The law, tested on every cell: 178 hits, 6 misses.**
  - U is the op size in 32x32b-column units, k the number of register sets, m the warps sharing an SP.
  - LD cy/op per warp = max(L/k, U/2, m·max(1, U/2)), with L = max(11, 10+U/2) and k ≤ 4.
  - ST cy/op per warp = m·max(1, U/2).
  - The fit uses the window slope between the 16- and 32-op rungs, tolerance 5% + 0.3 cy.
  - The 6 misses are all small-op STs: x1/x2 with 3 warps in one SP (3.56–4.06 vs 3), x1 with k=4/8 at 4 warps one per SP (1.375 vs 1), and x4 at nw16 (9.06 vs 8).
  - The 8 cells with k=8 are excluded. k=8 runs at 5.5 cy/op because the SASS has only 6 scoreboards and sets 4–7 share SB0 (`dis_tl.json`, s32_x1_k8 rows 281–296).
- **Small ops cost at least 1 cy per op per SP.** Four warps in one SP doing x1 loads (k=3/4) run at 3.8–3.9 cy/op each.
- **Register sets (nw1, x1).** cy/op is 11.000 / 5.500 / 3.438 / 2.750 for k = 1/2/3/4, i.e. L/k.
- **LDTM and STTM share the SP's bandwidth** (`res_mix.json`).
  - x32 with one LD warp and one ST warp in the same SP: 1056 cy for 32+32 ops, against 533 cy (LD alone) and 544 cy (ST alone). That is about 1.94 cols/cy, close to the 2-col cap.
  - In different SPs the same pair takes 549 cy, so there is no interaction.
  - While both stream, ST gets most of the bandwidth: about 1.6 cols/cy for ST, about 0.4 for LD (inferred from the rung totals).

## Breaking down the 18-cy LD constant (`lat_decomp.json`, `dis_tl.json`, `dis_tlpad.json`, `res_tl_pad.json`)
- **Empty window = 2 cy.** A consume-only window costs 4 cy per chained IADD3.
- **8–10 cy of the old constant are R2UR forwarding inside the window.**
  - The scheduler puts S10 (k=1) or S8 on the CS2R that opens every LD/ST window; empty windows get S2.
  - With 16 NOPs the CS2R gets S1, and ld1 drops from 23 to 14 cy (k=1) and from 25 to 18 cy (k=2).
- **LDTM latency (issue → dependent issue) is L = max(11, 10+U/2).** Values: x1 11, x2 11, x4 12, x8 14, x16 18, x32 26, and 26 for 16x256b.x2. This holds in 13/13 cells, padded and unpadded.
- **FENCE.VIEW.ASYNC.T after an STTM releases after L(U) cy**, the same as a load of that size. This holds in 8/8 unpadded cells. The padded cells have 2 misses: 13 vs 11 for x1_k1, and 15 vs 14 for x8.

## (6) Do STs really exceed 1024 B/cy? REFUTED.
- 32x32b.x2 at nw8, window rungs for 1..32 ops: 40, 42, 44, 51, 67, 99. The 16→32 slope is 2.000 cy/op, which is exactly 1024 B/cy.
- The old 2-point (4, 8) per-warp slope gives 1.375 cy/op, i.e. 1489 B/cy. That is an artifact: the first STTMs of a burst are absorbed, so the rungs are concave.
- x32 at nw16 reaches 8.12 cols/cy on the 16→32 slope and 7.97 on the least-squares fit, within ±1.5% of 1024 B/cy.

## (2) Value-checked LDTM/STTM (`res_sv_val.json`, `chk_sv_val.json`)
19 variants, each loaded and stored. All 38 cells have 0 mismatches and 0 unexpected writes against one model (lane offsets are relative to the warp's quadrant; thread j is the lane within the warp):

| shape | register r of thread j → (lane, column) |
|---|---|
| 32x32b | (j, r) |
| 16x64b | write j = 16h + 4q + 2b + a; then (8a + 4h + q, 2r + b) |
| 16x128b | write r = 2p + s; then (j/4 + 8s, 4p + j%4) |
| 16x256b | write r = 4p + 2s + e; then (j/4 + 8s, 8p + 2(j%4) + e) |

- 16x256b.x1 writes exactly 4 registers (the next 4 keep the sentinel); .x2 writes 8.
- **_t0_t15:** only threads 0–15 receive data (lane j); threads 16–31 are untouched.
- **_t16_t31 at the same address:** threads 16–31 read and write lanes 0–15 (lane j−16). So the second half of a PTX 16x32bx2 differs only by the column immediate.
- **PACK16BIT:** the register holds the low 16 bits of two adjacent columns (low half from column 2c, high half from 2c+1).
- **EXPAND16BIT:** each 16-bit half goes to its own column, zero-extended.

## (3) Alignment (`res_sv_align*.json`, `chk_sv_align*.json`)
- **Plain 32-bit forms run at any column** (32x32b .x1 and .x2, t0_t15, t16_t31), offsets 1/2/3/4/8 tested.
- **Everything else needs an even column**: 16x64b, 16x128b, 16x256b, and every PACK/EXPAND form including 32x32b.x2.PACK and the half-warp PACK forms. Odd columns trap with **CUDA_ERROR_MISALIGNED_ADDRESS (716)**.
  - 16x128b and 16x256b run at column 2, so they need only even alignment, not 4- or 8-column alignment.
- **Lane offsets:**
  - The 16-lane forms accept +16, which selects lanes 16–31 of the quadrant.
  - +8 traps 716.
  - 32x32b traps at +1 and +16.
  - Multiples of 32 are ignored.
- 32x32b.x2 at column 510 runs.

## (4) Shape enum 6/7, ignored bits and immediates (`res_sv_edit.json`, `chk_sv_edit.json`, `t2edit_report.json`)
- **INVALID6 and INVALID7 trap** with **CUDA_ERROR_ILLEGAL_INSTRUCTION (715)**, on both LD and ST.
- **Bits that nvdisasm ignores are also ignored by the hardware**: [24:32), 86, [88:91), [92:105), LD [64:72) and the ST Rd field [16:24). Values are unchanged.
- **LDTM/STTM immediate:** added to the address with 32-bit wraparound (+1 → column 17, −1 → column 15, +0x100 → column 272).
  - Lane ±1 traps 716.
  - Lane ±32 and 0x80000000 are ignored.
- **UTCCP immediate (128x128b, base column 8)** (`res_cpi.json`):
  - +4 lands at columns 12–15, −4 at columns 4–7.
  - Lane +1 traps 716.
  - Lane ±32, +64 and 0x80000000 are ignored.

## (5) UTCCP and UTCSHIFT
- **UTCCP.4x256b pipe rate is 4.000 cy/copy** (`res_cpl.json`).
  - At 8/16/32 copies per loop iteration it measures 6.625 / 5.3125 / 4.65625 cy/copy, which is exactly 4 + 21/U, i.e. 21 cy of loop overhead per iteration.
  - All 148 CTAs agree (min = max). The gate (changed cells equal the shape's footprint) passes.
  - 32x128b_x4 (8 cy) and 128x128b (32 cy) are pipe-bound and do not change with U.
- **UTCCP.T.S.2CTA in a cluster** (`res_cp2.json`):
  - Each CTA's TMEM receives the full shape footprint from its own shared memory (checked with a per-rank tag), at the same TMEM address and smem offset.
  - Issuing from rank 1 behaves the same as from rank 0.
  - Cost per copy matches 1-CTA: 64 / 32 / 8 / 6.375 cy for 128x256b / 128x128b / 32x128b_x4 / 4x256b, so the pair moves twice the bytes.
  - A single copy completes in 141 / 109 / 97 / 100 cy.
- **UTCSHIFT runs at 12.000 cy/shift even for 2/4/8 independent targets** (`res_sh.json`; rungs 152/248/440/824, 0 mismatches vs the model). The 12 cy is the pipe interval, not a dependency latency.
- **UTCSHIFT.2CTA.DOWN shifts both CTAs, each on its own data** (`res_sh2c.json`).
  - 0 mismatches against the model, from either rank; 992 cells differ from the unshifted fill, so the check can fail.
  - It also runs at 12.000 cy/shift; a single shift takes 97 cy.
  - Issue is not throttled until more than 16 shifts are queued (1-CTA issue is throttled from the first rung).

## Still open (NOT-EVALUATED)
- Value maps for 16x* shapes at .x4 and wider. The model predicts the column stride, but only x1/x2 were value-checked.
- Whether the ST-over-LD split inside one SP is a fixed ratio or depends on op size.