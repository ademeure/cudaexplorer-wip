All paths are relative to `$SP/tc5/x_utccp/` (SP = <scratch>). The full write-up is `FINDINGS.md`.

Silicon: B200 through KernelBox.

- **Session 1** (10:13-10:41) left raw data. Its sh1 analysis crashed with an OverflowError in decode() and was redone by `an_sh1.py`. cp1 items 0-5 and the whole first cp_t run were lost to traps that were not planned (several geometries shared one item); they were re-run as cp1b and cp_t2.
- **Session 2** re-ran the analyses from the saved raw data. Re-running `an_cp1.py` and `an_cp1b.py` reproduces the current `res_cp1.json` and `res_cp1b.json` byte-identically. It built tc5x_utccp_2 to _11 and produced 13 raw result files (cp2, poll1, ord2, shord1, ord3, ord4, mi1, ord5, sh2, ord6, ord7, ord8, ord11). The only items lost in session 2 were deliberate trap probes: 14 in cp2 and 3 in sh2.
- **Reps:** ordering reps at the same issue time were identical. The first (cold-icache) rep of ord8 (k>=32) and ord11 (k>=4) issued later and gave different results, so the warm reps are reported.
- **Scope of Q5:** all ordering results are for hand-scheduled back-to-back SASS: S1 stalls and no scoreboard waits.

## Summary
| # | question | verdict | evidence |
|---|---|---|---|
| 1 | U4x16P64 / U6x16P32 value map | **CONFIRMED.** Per 16-B source chunk, output byte e = nibble e (LSB-first, low 64 bits) << 2 for u4, or 6-bit field e (LSB-first, low 96 bits) at bits [0:6) for u6. The padding bytes are ignored. The footprint is the plain shape's footprint, on all 6 shapes. UTCQMMA TS kind::f8f6f4 reads the result as e2m1/e2m3 in K order. Full K order is shown by the u6 cell; the u4 cell only shows order within each 16-element half (see Q1). | `res_cp1.json` items 6-15 (40 cells), `res_dec2.json` (80 cells), `res_cp2.json` items 0-11, `res_ord7.json`: 0 mismatches |
| 2 | lane/column map of every shape | **CONFIRMED**, one law for 6 shapes x 13 legal geometries | `res_cp1b.json`, `res_baseoff.json`, `res_cp1c.json`, `res_lane.json`, `res_cp2.json` |
| 3 | UTCSHIFT.DOWN | **CONFIRMED.** Lane l <- l+1 inside each 32-lane sub-partition; lanes 31/63/95/127 keep their value; 8 columns from taddr.col. Back-to-back dependent shifts on the same columns run at 12.000 cy/shift; independent-shift throughput was not measured. | `res_sh1.json`, `res_sh2.json`, `res_shord1.json`, `res_ord4.json` |
| 4 | UTCCP rate vs LBO/SBO/swizzle | Flat. No geometry-dependent slowdown, so there is no bank-conflict-like effect at the tested rates (idle SM). | `res_cp_t2.json`, `res_mi1.json` |
| 5 | Does an MMA issued right after UTCCP (back-to-back SASS) see the data? | **Operand (TS-A, SFA): yes**, 45/45 cells. **Accumulator of a TS-form MMA: no**, a deterministic lane-ordered race in 32/36 cells. SS-form MMAs saw the copy in every cell. Compiled-PTX (ptxas) behaviour was not evaluated. | `res_ord1_cls.json`, `sum_ord2.txt`, `sum_ord3.txt`, `res_ord5.json`, `res_ord6.json`, `res_ord8.json`, `res_ord11.json` |

## Q1 Decompression
| form | source field for TMEM byte e | bits in the byte | ignored | all-ones source gives |
|---|---|---|---|---|
| U4x16P64 | nibble e of the low 8 bytes (byte e//2, low nibble first) | [2:6) | bytes 8-15 | 0x3C |
| U6x16P32 | 6-bit field e of the low 12 bytes | [0:6) | bytes 12-15 | 0x3F |

- **Images used:** unique-word, two random (data and padding both random), PAD and ONES. PAD (data 0, padding 0xFF) gives all-zero output. ONES gives 0x3c3c3c3c / 0x3f3f3f3f.
- **Position-coded readout** (`res_cp2.json` items 0 and 6): `1032547698badcfe a5..` gives bytes 0,4,...,60; the reversed chunk gives 60,...,0. For u6, `40200c44...5a5a5a5a` gives 0,...,15, and lane 1 gives 16,...,31.
- **Other shapes:** each 16-B chunk becomes 16 B of TMEM, written == cells (`res_dec2.json`).
- **Cost:** decompression adds nothing. 128x256b_u4 runs at 64.000 cy/copy (`res_cp_t2.json`). u4/u6 on the other 5 shapes equal the plain rates (`res_dec2.json`). 128x256b_u6 was not timed.
- **MMA consumption** (`res_ord7.json`): U4/U6 into TS-A, then UTCQMMA TS with a 32x32 identity B. D equals the decoded codes, with 0/4096 mismatches x 4 cells x 2 reps. Lane 0 reads 0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, ...; the -0 code reads back as +0.0. Caveats:
  - The u6 cell (codes mod 64) shows TMEM byte e = K element e across the whole 32-element row.
  - The u4 cell uses codes mod 16, so swapping the two 16-byte K halves would give the same D. For u4, only the order within each half is shown.

## Q2 Lane/column law
**Source address, no swizzle:** `start + (r%8)*16 + (r//8)*SBO + j*LBO + 4w`. j is the 16-B chunk; only 256-bit shapes have j=1.
- Holds for (LBO,SBO) = (128,256), (2048,128), (272,528)@+16, (0,0), (16,16) and (128,0), with 0 mismatches and no extra writes in the dumped window (TMEM cols 0-255).
- LBO/SBO = 0 aliases rows legally.

**Swizzle 128B/64B/32B (layouts 2/4/6):** address = `start + (r%8)*T + (r//8)*SBO + 4c`, XOR `((((addr>>7) - base_offset) & m) << 4)`.
- The law fits all 36 swizzled cp1b cells and all 10 cp1c rows.
- Only base_offset != 0 cells discriminate between the laws. "Plus" and "none" fail all 6 cp1b cells with base_offset = 2 and the SW128/SW64 cp1c rows with base_offset 1/3/7. With base_offset = 0 the three laws coincide.
- For SW32 (mask 1) with base_offset = 1, minus and plus cannot be told apart.
- LBO is ignored by 256-bit shapes under SW128 (lbo 16 and 4096 give the same map). Under SW64/SW32 this was not testable: lbo = 16 equals the contiguous offset.

**Layout 1 (SWIZZLE_128B_BASE32B):** traps with CUDA_ERROR_ILLEGAL_INSTRUCTION (715) on all shapes.

**Destination map** (row r of the source; word w of chunk j lands in column col0 + 4j + w):

| shape | lanes for row r | cols |
|---|---|---|
| 128x256b | r | 8 |
| 4x256b | 32r + (taddr.lane % 32) | 8 |
| 128x128b | r | 4 |
| 64x128b warpx2::02_13 | r, r+64 | 4 |
| 64x128b warpx2::01_23 | r<32: r, r+32; r>=32: r+32, r+64 | 4 |
| 32x128b warpx4 | r, r+32, r+64, r+96 | 4 |

**taddr rules** (shapes as tested):
- Lane bits that are multiples of 32 are ignored. Not tested on 64x128b_01_23.
- A lane that is not a multiple of 32 traps with 716 (MISALIGNED_ADDRESS), except on 4x256b, which uses lane % 32. Not tested on 64x128b_02_13.
- A column of 1 or 2 traps with 716 on all shapes; col 3 was tested on 128x256b only.
- A footprint past column 511 traps with 700. This rests on 2 cells, both with a full 512-column allocation.

## Q3 UTCSHIFT.DOWN
inline_sass refuses UTCSHIFT (REFUSED_BIND). The shift was therefore made by binary-patching placeholders. The compiled-PTX `so_s` control gives the same semantics.

**Semantics** (independent model, 0 mismatches in all non-trapping cells):
- Lane l <- l+1 within each quadrant. Lanes 31/63/95/127 keep their value, and nothing crosses a sub-partition. After n=127 shifts every lane holds its quadrant's lane 31.
- 8 columns from taddr.col move. Col 12 and col 500 are accepted.
- Traps:

| condition | error |
|---|---|
| col 1 or 2, lane 1 or 16 | 716 |
| col 508 | 700 |

- The lane bits 32/64/96 are ignored.

**Timing** (148 SMs; every shift in the ladder targets the same 8 columns, so this is a dependent back-to-back chain):

| shifts | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| done (cy) | 152 | 248 | 440 | 824 |
| issued (cy) | 45 | 141 | 333 | 717 |

- 12.000 cy/shift, icpt 56, resid 0.
- The issue slope also equals 12. That alone does not separate an issue limit from back-pressure. The same loop shape issues 4x256b copies at 6.625 cy, which makes back-pressure from the shift unit plausible.
- A single shift is observed 77 cy after t0. This includes about 31 cy of loop/issue plus commit and mbarrier observe.

**Ordering, back-to-back SASS** (`res_ord4.json`):
- Ordered: shift(A)->MMA, MMA->shift(A), shift(D)->MMA, cp->shift and shift->cp (128/128 lanes).
- **Not ordered: MMA (N=8) -> shift(D).** All lanes end with the unshifted MMA result. At N=64, cols 2,3,6,7 hold the shifted *old* D, so the MMA's write is lost. Ordered at N=256.
- With ptxas' ~50-cy ELECT spacing and its scoreboard waits, every pair was ordered (`res_shord1.json`).

## Q4 Rate vs descriptor
The table holds for all 12 legal geometries, bit-identical, with per-CTA min = max. The slopes include one loop branch per 8 copies.

| shape | cy/copy | single t0->done (incl. loop + commit) | rung_done (8/16/32/64 copies) |
|---|---|---|---|
| 128x256b (and _u4) | 64.000 | 112 | 560/1072/2096/4144 |
| 128x128b | 32.000 | 77 | 304/560/1072/2096 |
| 64x128b_02_13 | 16.000 | 77 | 176/304/560/1072 |
| 32x128b_x4 | 8.000 | 77 | 108/172/300/556 |
| 4x256b | 6.625 (loop-inclusive issue rate, 19 B/cy) | 77 | 100/153/259/471 |

- This is 64 B/cy of smem source data for every shape except 4x256b.
- No slowdown appears for same-bank strides, odd strides, aliasing or swizzle. The copy uses only 64 B/cy, so conflicts up to 2-way could be absorbed. Contention with other smem traffic was NOT-EVALUATED.
- The copy engine is shared per SM. With 2 or 4 issuing warps, 128x256b stays at 63.9/64.0 cy and 128x128b at 32.06/32.01 cy (`res_mi1.json`).
- Compiled PTX costs about 49.6 cy per tcgen05.cp per warp, because of ptxas' ELECT wrapper (`dis_mi.json`).

## Q5 UTCCP -> MMA ordering (back-to-back SASS)
- **Operand RAW is ordered** in all 45 cells. This covers TS-A of UTCHMMA/UTCQMMA/UTCIMMA and SFA of block-scaled UTCQMMA, including behind 4-8 queued copies. The MMA waits: hts 128x256b N=8 finishes at 149 cy when the copy feeds A (issued 4 cy later), against 112 cy when it feeds D. With 4 queued copies (AQ) it finishes at 341 cy.
- **Accumulator of a TS-form MMA is not ordered.** This holds for UTCHMMA, UTCQMMA f8f6f4 and UTCIMMA s8, at M=128 and M=64.
  - hts with 128x256b copies, N=8: lanes 0-7 are ok, lanes 8-23 read a stale D, and lanes 24-127 lose the MMA result.
  - It fails in 15/18 ord2, 5/6 ord3, 9/9 ord5 and 3/3 ord6 cells.
  - FENCE.VIEW.ASYNC.T does not help (Df). Commit + mbarrier wait does (Dw, all forms and N).
- **The copy appears to write rows in ascending order.** This is inferred from the race and supported by the LDTM poll within warp 1.
  - At sampled MMA issue times t = 8, 16, 24, 32, 40, 56 (NOP counts 0-48 in steps of 8-16), rows seen = 2t - 8 for 128x256b at N=8. At N=256, cols 4-7 lag by 8 rows.
  - 16-B rows advance at about 3-4 rows/cy (128x128b).
  - The first race-free sampled issue times are 72 / 40 / 24 / 16 cy. The thresholds lie in (56,72], (32,40], (16,24] and (8,16] for 128x256b / 128x128b / 64x128b / 32x128b_x4; the fit gives about 68 cy for 128x256b.
- **SS-form MMAs** (UTCHMMA SS at M=128/64, UTCQMMA SS block-scaled) saw the copy in every cell, even behind 4 queued 128x256b copies. They wait: hss DQ N=8 finishes at 357 cy against 165 cy. The mechanism was NOT-EVALUATED.
- **MMA then copy onto the same D (WAW)** is not ordered for short MMAs (hts/hss/qts/its N=8, q N=16). On a coarse grid (`res_ord11.json`, 128x256b and 32x128b_x4), the copy must trail an N=8 MMA by between 12 and 19 cy for TS, and between 36 and 49 cy for SS. Longer N was ordered.
- **PTX comparison:** whether this contradicts the PTX "implicitly pipelined" cp->mma pair is UNSUPPORTED. The PTX text was not re-read. These are hand-scheduled SASS results, and the compiled-PTX cp -> mma(D) case was not run. In the shift case, compiled PTX was ordered where raw SASS was not.

Traps and the full trap table are in FINDINGS.md. No hang was observed: a commit after copies only, or shifts only, completes.