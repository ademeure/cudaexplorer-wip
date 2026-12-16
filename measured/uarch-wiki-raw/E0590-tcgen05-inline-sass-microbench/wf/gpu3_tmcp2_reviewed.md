Findings, corrected after re-deriving every number from the raw outputs. All six items are done, plus two follow-ups: LD/ST sharing inside a sub-partition, and UTCSHIFT.2CTA.

**Verdicts after review** (`verdicts.json` lists 39 entries: 36 CONFIRMED, 1 REFUTED, 2 NOT-EVALUATED):
- Three claims drop to UNSUPPORTED:
  - the attribution of the *old* harness's 18-cy constant;
  - the FENCE-release split;
  - UTCCP.4x256b as a "pipe rate".
- Two statements are corrected:
  - the "concave / +5 cy" example;
  - the UTCSHIFT.2CTA issue-throttle threshold.

Every path below is under `$SP/tc5/x_tmcp2/`, where `SP=<scratch>`.

**Builds** (artifact, generator, source file actually built):
- `tc5x_tmcp2_1`: timing ladders, `gen_t2.py tl` → `t2_tl.cu`.
- `_2`: value and edit kernels, `gen_t2.py sv` → `t2_sv.cu`.
- `_3`: UTCCP and UTCSHIFT, `gen_c2.py` → `c2.cu`.
- `_4`: the same ladders with 16 NOP padding, `t2_tlpad.cu`.
- `_5`: LD and ST warps running side by side, `t2_mix.cu`.
- `_6`: UTCSHIFT.2CTA, `sh2c.cu`.

Provenance checks:
- Regenerating with gen_t2 and gen_c2 gives files md5-identical to `t2_tl.cu`, `t2_sv.cu`, `t2_mix.cu`, `t2_tlpad.cu` and `sh2c.cu`.
- `c2.cu` differs from the current gen_c2 output only in the formatting of the cp2c fill loop (same behaviour).
- Every inlined output in `raw_*.json` matches its sha256.
- Binary edits flipped exactly the intended bits (`t2edit_report.json`, `c2edit_*.json`).

## (1) Is the TMEM streaming rate per sub-partition or SM-wide? (`res_tl.json`, `laws_tl.json`)
Setup:
- 16 CTAs.
- Active-warp masks: nw1, 2diffSP, 2sameSP, 3sameSP, 4 (one per SP), 4sameSP, 8, 16.
- Ladders of 1/2/4/8/16/32 ops; every rung stores raw t0/t1.
- Slopes come from the SM window (max t1 − min t0).

- **The rate is limited per sub-partition (SP = warp % 4). CONFIRMED.**
  - 32x32b.x32 LD, window cy/op per warp:
    - 16.000 at nw1;
    - 16 for 2 warps in different SPs;
    - 32/48/64 for 2/3/4 warps in the same SP;
    - 16 for 4 warps, one per SP.
  - Per-warp marginals agree for LD, so warps in one SP really interleave.
  - ST window gives 16/16/32.06/48.13/63.0/16.
  - One warp gets 256 B/cy. One SP is capped at 2 cols/cy (32x32b column units). The SM reaches 1024 B/cy only when all 4 SPs are busy.
  - x8, x16, 16x64b.x8 and 16x256b.x2 follow the same pattern in cost units. In bytes, 16x256b.x2 gives a warp only 64 B/cy.
  - Caveat: warp w can only address lane quadrant w%4. An SP limit therefore cannot be distinguished from a per-lane-quadrant datapath limit.
  - Identical medians across configurations that differ only in idle SPs support per-SP independence: nw1, 2diffSP and 4/1perSP match, as do 2sameSP and 8, and 4sameSP and 16.
- **The law, retrodicted on the same cells: 178 hits, 6 misses.**
  - U is the op size in 32x32b-column units, k the number of register sets, m the warps sharing an SP.
  - LD cy/op per warp = max(L/k, U/2, m·max(1, U/2)), with L = max(11, 10+U/2) and k ≤ 4.
  - ST cy/op per warp = m·max(1, U/2).
  - The fit uses the window marginal between the 16- and 32-op rungs, tolerance 5% + 0.3 cy.
  - Caveats:
    - About half the cells duplicate others.
    - The tolerance is 35% at 1 cy.
    - It is a 2-point marginal.
  - The 6 misses are all small-op STs:
    - x1/x2 with 3 warps in one SP (3.56–4.06 vs 3);
    - x1 with k=4/8 at 4 warps one per SP (1.375 vs 1);
    - x4 at nw16 (9.06 vs 8).
  - There is also a small cross-SP ST interaction that passes the tolerance: nw2_diffSP at x1 k3/k4/k8 runs 1.125 vs 1.
  - The 8 cells with k=8 are excluded.
- **k=8 runs at 5.5 cy/op.**
  - In the SASS, sets 0–3 use scoreboards SB2..SB5, but sets 4–7 all share SB0 (`dis_tl.json`, s32_x1_k8 rows 281–296).
  - From round 2 on, each set-4..7 LDTM waits on SB0, which also counts the set-4..6 loads just issued in the same round.
  - These four loads therefore form a serial chain: 4 × 11 cy per 8 ops = 5.5 cy/op.
- **Small ops cost at least about 1 cy per op per SP.**
  - Four warps in one SP doing x1 loads (k=3/4) run at 3.81/3.94 cy/op each.
  - ST x1/x2 with 2 warps per SP: 2.000.
  - This floor equals the SP's 1 instruction/cy issue limit, so the TMEM pipe is not shown to be the cause.
- **Register sets (nw1, x1).** cy/op is 11.000 / 5.500 / 3.438 / 2.750 for k = 1/2/3/4, i.e. L/k with L = 11.
  - The k=3 value is exactly ceil(n/3)·11: rungs 38/49/82/137 step by 1, 3 and 5 rounds of 11 cy.
- **LDTM and STTM share the SP's bandwidth** (`res_mix.json`).
  - x32 with one LD warp and one ST warp in the same SP: 1056 cy (window) for 32+32 ops, against 533 cy (LD alone) and 544 cy (ST alone). That is about 1.94 cols/cy.
  - In different SPs the pair takes 549 cy, and each warp runs at its alone-rate.
  - While both stream, the ST warp runs at 20 cy/op (1.6 cols/cy, measured).
  - The LD warp gets about 0.4 cols/cy. This is inferred from the rung totals, assuming the 2-col/cy cap.
  - The x8 ST warp also gets about 1.6 cols/cy (5.0 cy/op).
  - Whether this is arbitration priority, or just the LD warp's limit of k=2 outstanding loads versus freely queued STs, is not established.

## Breaking down the in-window LD constant (`lat_decomp.json`, `res_tl_pad.json`, cubin `cub/tc5x_tmcp2_1.cubin`, `dis_tl.json`, `dis_tlpad.json`)
- **Empty window = 2 cy.** A consume-only window costs 4 cy per chained IADD3 (static stalls: S2 + S4 chain + S2).
- **In this harness, 8–10 cy of the ld1 window are the R2UR forwarding stall.**
  - The scheduler puts S10 (k=1) or S8 (k=2 kernels) on the CS2R that opens each LD/ST window; empty and consume windows get S2.
  - In both cases the R2UR→LDTM distance is 13 cy.
  - The k=1 control words come from decoding the cubin; `dis_tl.json` does not include s32_x1_k1.
  - For k=3/4/8 the stall lands before the window, and the CS2R gets S1/S4/S6.
  - With 16 NOPs every CS2R gets S1, and ld1 drops by exactly the stall difference: 23 → 14 (k=1), 25 → 18 (k=2), 28 → 21 (x8), 40 → 33 (x32, d256).
- **LDTM latency (issue → dependent issue) is L = max(11, 10+U/2).**
  - Values: x1 11, x2 11, x4 12, x8 14, x16 18, x32 26, and 26 for 16x256b.x2.
  - This holds in 13/13 cells (8 unpadded, 5 padded).
  - Unpadded k=3 and k=4 windows (CS2R S1) independently give L = 11.
- **Old tc5_tm3 constant (18 + U/2): UNSUPPORTED attribution.**
  - Its binary was not disassembled.
  - Its data (32x32b nw4 ld_lat 19/19/20/22/26/34/50/82) equal 8 + L(U). So its in-window static stalls total 8 cy, including its one consumer IADD3. With a 2-cy consumer that leaves about 6 cy of forwarding stall, not 8–10.
- **ST + FENCE.VIEW.ASYNC.T + dependent LDTM x1.**
  - The window is the LD window + 8 cy for all U at k=2, and + 12 at k=1. The old harness also measured "ST = LD + 12".
  - Splitting this into a fence release of L(U) and an 11-cy dependent load is not identifiable: the load's latency right after a large STTM is assumed, not measured.
  - The padded build misses that split in 2 of 5 cells: 13 vs 11 for x1_k1, and 15 vs 14 for x8. **UNSUPPORTED** as a fence-release law.

## (6) Do STs really exceed 1024 B/cy? REFUTED (verdict confirmed).
- 32x32b.x2 at nw8, window rungs for 1..32 ops: 40, 42, 44, 51, 67, 99. The 16→32 slope is 2.000 cy/op, which is exactly 1024 B/cy.
- The 2-point (4, 8) per-warp slope gives 1.375 cy/op (1489 B/cy). Even the (4, 8) window slope (1.75 cy/op, about 1170 B/cy) exceeds 1024.
- The cause is the first STTMs of a burst being absorbed. The marginal cost per op rises with n: window 2, 1, 1.75, 2, 2 cy/op. The curve is convex.
  - 2 → 4 ops costs only +2 cy.
  - 4 → 8 ops costs +7 (window) and +5.5 (per warp).
- The old tc5_tm3 cells show the same artifact: x2 nw8 1.5 cy/op → 1365 B/cy.
- The old 16x32bx2 ">1024" cells were mainly the 2× register-byte overstatement already corrected in x_main NOTES.
- x32 at nw16 reaches 8.12 cols/cy on the 16→32 slope and 7.97 on the least-squares fit, within ±1.5% of 1024 B/cy.

## (2) Value-checked LDTM/STTM (`res_sv_val.json`, `chk_sv_val.json`)
19 variants, each loaded and stored. All 38 cells have 0 mismatches and 0 unexpected writes against one model:
- The TMEM fill is unique per (lane, col), and ST data is unique per (thread, reg).
- LD cells leave TMEM unchanged.
- Lane offsets are relative to the warp's quadrant; thread j is the lane within the warp.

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
- **Plain 32-bit forms run at any column**, at the exact offset: 32x32b .x1 and .x2, and t0_t15/t16_t31 at .x1. Offsets 1/2/3/4/8 were tested.
- **Everything else needs an even column**: 16x64b, 16x128b, 16x256b, and every PACK/EXPAND form tested, including 32x32b.x2.PACK and the half-warp PACK forms.
  - Odd columns trap with **CUDA_ERROR_MISALIGNED_ADDRESS (716)**: 16 of the 80 offset cells.
  - 16x128b and 16x256b run at column 2 with exact values, so they need only even alignment, not 4- or 8-column alignment.
- **Lane offsets:**
  - The 16-lane forms accept +16, which selects lanes 16–31 of the quadrant.
  - +8 traps 716. This was tested on 16x64b and 16x128b only.
  - 32x32b traps at +1 and +16.
  - Multiples of 32 (+32, +64) are ignored. This was tested on 32x32b and 16x64b.
- 32x32b.x2 at column 510 runs. LD values were checked; the ST writes cols 510/511, outside the dumped columns 0..127, so they were not value-checked.

## (4) Shape enum 6/7, ignored bits and immediates (`res_sv_edit.json`, `chk_sv_edit.json`, `t2edit_report.json`)
- **INVALID6 and INVALID7 trap** with **CUDA_ERROR_ILLEGAL_INSTRUCTION (715)**, on both LD and ST.
- **Bits that nvdisasm ignores are also ignored by the hardware**: [24:32), 86, [88:91), [92:105), LD [64:72) and the ST Rd field [16:24).
  - Values are unchanged.
  - Only one all-ones pattern per field was tested, on 32x32b.x1.
- **LDTM/STTM immediate:** added to the address with 32-bit wraparound.
  - +1 → column 17 and −1 → column 15, for LD and ST.
  - +0x100 → column 272 for LD; the ST target lies outside the dump and was not value-checked.
  - Lane ±1 traps 716.
  - Lane ±32 and 0x80000000 are ignored. Data stays in the warp's own quadrant; a rotation would have been detected.
- **UTCCP immediate (128x128b, base column 8)** (`res_cpi.json`):
  - +4 lands at columns 12–15, −4 at columns 4–7.
  - Lane +1 traps 716.
  - Lane ±32, +64 and 0x80000000 are ignored, with values bit-identical to imm 0.

## (5) UTCCP and UTCSHIFT
- **UTCCP.4x256b runs at 4.000 cy/copy, loop-free, issue-bound** (`res_cpl.json`).
  - At 8/16/32 copies per loop iteration it measures 6.625 / 5.3125 / 4.65625 cy/copy. That is exactly 4 + 21/U: 21 cy of loop overhead per iteration.
  - All 148 CTAs agree (min = max). The gate (changed-cell count equals the footprint) passes; it is count-only.
  - The ladder is issue-bound at every U: issue slope = done slope, done − issue = 46 cy at all rungs, and the loop overhead is not absorbed.
  - So 4.000 cy is the single-warp issue interval for UTCCP.4x256b, an upper bound on the copy unit's time per copy. The copy unit's own rate is **not measured** ("pipe rate" is UNSUPPORTED).
  - 32x128b_x4 (8 cy) and 128x128b (32 cy) are back-pressured (pipe-bound) and do not change with U.
- **UTCCP.T.S.2CTA in a cluster** (`res_cp2.json`):
  - Each CTA's TMEM receives the full shape footprint from its own shared memory, at the same TMEM address and smem offset. A per-rank source tag shows this: the ranks differ only in bit 27, at identical cells.
  - Issuing from rank 1 behaves the same as from rank 0.
  - Cost per copy is 64 / 32 / 8 / 6.375 cy for 128x256b / 128x128b / 32x128b_x4 / 4x256b.
  - The first three match 1-CTA, so each SM moves 64 B/cy and the pair 128 B/cy.
  - 4x256b is loop/issue-bound in both cases (6.375 here vs 6.625 for 1-CTA, different loop bodies), at about 20 B/cy per SM.
  - From t0 to the issuer's own barrier, a single copy completes in 141 / 109 / 97 / 100 cy. The peer CTA's completion time is not measured.
- **UTCSHIFT runs at 12.000 cy/shift even for 2/4/8 independent targets** (`res_sh.json`).
  - Rungs 152/248/440/824, 0 mismatches against the per-target model. Each T fails the other T's models, so the gate discriminates.
  - The 12 cy is not a per-target data dependency. Whether it is a pipe interval or unit-wide serialization of all shifts is not distinguished.
- **UTCSHIFT.2CTA.DOWN shifts both CTAs, each on its own data** (`res_sh2c.json`).
  - 0 mismatches against the model, from either rank.
  - The gate can fail: 992 cells differ from the unshifted fill, and 4096 differ from a peer-data model.
  - It also runs at 12.000 cy/shift; a single shift takes 97 cy.
  - Issue is unthrottled through 32 shifts (rungs 54/105/207, 6.375 cy/shift) and throttled only by 64 shifts (483).
  - 1-CTA issue already follows 12 cy/shift from the 8-shift rung on (45/141/333/717).

## Still open (NOT-EVALUATED)
- Value maps for 16x* shapes at .x4 and wider. The model predicts the column stride, but only x1/x2 were value-checked.
- What sets the LD/ST bandwidth split inside one SP: priority, or outstanding-request asymmetry (LD k=2 vs queued STs). ST gets about 1.6 cols/cy at both x8 and x32.
- The copy unit's own rate for UTCCP.4x256b. It needs more than one issuing warp, or an issue path faster than 4 cy/copy.
- Six small-op STTM contention cells miss the per-SP law (listed in `laws_tl.json`). Small cross-SP ST interaction (1.125–1.375 vs 1) appears at x1 with k ≥ 3.
- The old tc5_tm3 in-window stall breakdown: disassemble that binary to confirm about 6 cy of forwarding stall.

Reviewer scripts: /tmp/review2_tmcp2/{dec,tl,mix,sv,svval,svalign,svedit,cp2,sh,ctl}.py; regenerated sources in /tmp/review2_tmcp2/gen.