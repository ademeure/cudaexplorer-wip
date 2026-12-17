All paths are relative to `$SP/tc5/x_utccp/` (SP = <scratch>). The full write-up is `FINDINGS.md` (500 lines, with file and item citations for every number).

Silicon: B200 through KernelBox. Session 1 (10:13-10:41) left raw data, but one of its analyses had crashed (sh1). Session 2 re-ran every analysis from the saved raw data; cp1 and cp1b reproduce byte-identically. It then built artifacts tc5x_utccp_2 to _11 and ran 12 new GPU batches. No item was lost except the trap probes, which were deliberate. Every ordering rep was identical.

## Summary
| # | question | verdict | evidence |
|---|---|---|---|
| 1 | U4x16P64 / U6x16P32 value map | **CONFIRMED.** Per 16-B source chunk, output byte e = nibble e (LSB-first, low 64 bits) << 2 for u4, or 6-bit field e (LSB-first, low 96 bits) at bits [0:6) for u6. The padding bytes are ignored. The footprint is the plain shape's footprint, on all 6 shapes. UTCQMMA TS kind::f8f6f4 reads the result as e2m1/e2m3, with TMEM byte order = K order. | `res_cp1.json` items 6-15: 40 cells, 0 mismatches. `res_dec2.json`: 80 cells, 0. `res_cp2.json` items 0-11 (position-coded): 0. `res_ord7.json`: 0/4096 cells x 8. |
| 2 | lane/column map of every shape | **CONFIRMED**, one law covers all 6 shapes x 13 legal geometries | `res_cp1b.json`, `res_baseoff.json`, `res_cp1c.json`, `res_lane.json`, `res_cp2.json` |
| 3 | UTCSHIFT.DOWN | **CONFIRMED.** Lane l <- l+1 inside each 32-lane sub-partition; lanes 31/63/95/127 keep their value; 8 columns from taddr.col. Rate 12.000 cy/shift. | `res_sh1.json`, `res_sh2.json`, `res_shord1.json`, `res_ord4.json` |
| 4 | UTCCP rate vs LBO/SBO/swizzle | Flat. **Bank-conflict slowdown REFUTED.** | `res_cp_t2.json`, `res_mi1.json` |
| 5 | Does an MMA issued right after UTCCP see the data? | **Operand (TS-A, SFA): yes**, 45/45 cells. **Accumulator of a TS-form MMA: no**, a deterministic lane-ordered race in 32/36 cells. SS-form MMAs saw the copy in every cell. | `res_ord1_cls.json`, `sum_ord2.txt`, `sum_ord3.txt`, `res_ord5.json`, `res_ord6.json`, `res_ord8.json`, `res_ord11.json` |

## Q1 Decompression
| form | source field for TMEM byte e | bits in the byte | ignored | all-ones source gives |
|---|---|---|---|---|
| U4x16P64 | nibble e of the low 8 bytes (byte e//2, low nibble first) | [2:6) | bytes 8-15 | 0x3C |
| U6x16P32 | 6-bit field e of the low 12 bytes | [0:6) | bytes 12-15 | 0x3F |

- **Images used** (`res_cp1.json`): unique-word, two random, PAD and ONES. PAD (data 0, padding 0xFF) gives all-zero output (items 9 and 14). All-ones gives 0x3c3c3c3c / 0x3f3f3f3f (items 10 and 15).
- **Position-coded readout** (`res_cp2.json` item 0): source `1032547698badcfe a5..` gives bytes 0,4,...,60. The reversed chunk gives 60,...,0. For u6 (item 6), `40200c44...5a5a5a5a` gives 0,1,...,15.
- **Other shapes:** on the other 5 shapes each 16-B chunk also becomes 16 B of TMEM (`res_dec2.json`, written == cells).
- **Cost:** decompression adds nothing. 128x256b_u4 runs at 64.000 cy/copy, the same as plain (`res_cp_t2.json`).
- **MMA consumption** (`res_ord7.json`): U4/U6 into TS-A, then UTCQMMA TS with a 32x32 identity B in the smem chunk16 format. The result is D = the decoded e2m1/e2m3 codes in order (lane 0: 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, ...). It is identical to a plain copy of the container bytes.

## Q2 Lane/column law
**Source address, no swizzle:** `start + (r%8)*16 + (r//8)*SBO + j*LBO + 4w`. j is the 16-B chunk; 256-bit shapes have two chunks.
- Holds for (LBO,SBO) = (128,256), (2048,128), (272,528)@+16, (0,0), (16,16) and (128,0), with 0 mismatches and 0 extra writes (`res_cp1b.json` items 0-3, 12-17, 26-31, 40-45, 54-59, 68-73, 82, 83).
- LBO/SBO = 0 aliases rows legally.

**Swizzle 128B/64B/32B (layouts 2/4/6):** address = `start + (r%8)*T + (r//8)*SBO + 4c`, XOR `((((addr>>7) - base_offset) & m) << 4)`. LBO is ignored.
- The "minus" form fits all 36 swizzled cells (`res_baseoff.json`).
- For base_offset = 1/3/7 it fits 10/10 rows (`res_cp1c.json`).
- The "plus" and "none" forms get every cell wrong.

**Layout 1 (SWIZZLE_128B_BASE32B):** traps with CUDA_ERROR_ILLEGAL_INSTRUCTION (715) on all shapes (`res_cp1b.json` items 7, 21, 35, 49, 63, 77).

**Destination map** (row r of the source; word w of chunk j lands in column col0 + 4j + w):

| shape | lanes for row r | cols |
|---|---|---|
| 128x256b | r | 8 |
| 4x256b | 32r + (taddr.lane % 32): one row per sub-partition, not lanes 0-3 | 8 |
| 128x128b | r | 4 |
| 64x128b warpx2::02_13 | r, r+64 | 4 |
| 64x128b warpx2::01_23 | r<32: r, r+32; r>=32: r+32, r+64 | 4 |
| 32x128b warpx4 | r, r+32, r+64, r+96 | 4 |

The multicast lanes match the PTX qualifier names.

**taddr rules:**
- Lane bits that are multiples of 32 are ignored (`res_lane.json`; `res_cp2.json` items 40-42).
- A lane that is not a multiple of 32 traps with 716 (MISALIGNED_ADDRESS), except on 4x256b, which uses lane % 32 (`res_cp2.json` items 36-39).
- A column that is not a multiple of 4 traps with 716 on all shapes (`res_cp2.json` items 12-33).
- A footprint past column 511 traps with 700 (ILLEGAL_ADDRESS) (`res_cp2.json` items 44 and 46).

## Q3 UTCSHIFT.DOWN
inline_sass refuses UTCSHIFT (REFUSED_BIND, `build1d.log`). The shift kernels were therefore built with a placeholder UTCCP and binary-patched (`shpatch.json`, `shpatch2.json`).

**Semantics** (`res_sh1.json` item 0):
- 992 changed cells (124 lanes x 8 columns), all with a lane displacement of +1.
- Lane 30 <- 31 and lane 31 is unchanged; nothing crosses a sub-partition. After n=127 shifts every lane of a quadrant holds that quadrant's lane 31 (item 11).
- Columns col..col+7 move; col 12 and col 500 are accepted (`res_sh2.json`).
- Traps:

| condition | error |
|---|---|
| col 1 or 2, lane 1 or 16 | 716 |
| col 508 | 700 |

- The lane bits 32/64/96 are ignored.

**Timing** (148 SMs, `res_sh1.json` items 13 and 14):

| shifts | 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| done (cy) | 152 | 248 | 440 | 824 |
| issued (cy) | 45 | 141 | 333 | 717 |

- 12.000 cy/shift, icpt 56, resid 0. Issue is back-pressured: the issue slope also equals 12.
- A single shift is observed at 77 cy (46 cy after issue).

**Ordering, back-to-back SASS** (`res_ord4.json`):
- Ordered: shift(A)->MMA, MMA->shift(A), shift(D)->MMA, cp->shift and shift->cp (128/128 lanes).
- **Not ordered: MMA (N=8) -> shift(D).** The shift runs on the old D. At N=64 the result is mixed per column pair: cols 2,3,6,7 keep the shifted *old* D, so the MMA's write is lost. Ordered at N=256.
- With ptxas' ~50-cy ELECT spacing every pair was ordered (`res_shord1.json`).

## Q4 Rate vs descriptor
The table below holds for all 12 legal geometries (alias, same-bank strides 4096/4096, odd strides, SW128/64/32), bit-identical, with per-CTA min = max (`res_cp_t2.json`):

| shape | cy/copy | single t0->done | rung_done (8/16/32/64 copies) |
|---|---|---|---|
| 128x256b (and _u4) | 64.000 | 112 | 560/1072/2096/4144 |
| 128x128b | 32.000 | 77 | 304/560/1072/2096 |
| 64x128b | 16.000 | 77 | 176/304/560/1072 |
| 32x128b_x4 | 8.000 | 77 | 108/172/300/556 |
| 4x256b | 6.625 | 77 | 100/153/259/471 |

- This is 64 B/cy of smem source data for every shape except 4x256b.
- The copy engine is shared per SM. With 2 or 4 issuing warps, 128x256b stays at 63.9/64.0 cy and 128x128b at 32.06/32.01 cy (`res_mi1.json`).
- Compiled PTX costs about 49.6 cy per tcgen05.cp per warp, because ptxas wraps each copy in ELECT code (`dis_mi.json`).

## Q5 UTCCP -> MMA ordering
- **Operand RAW is ordered** in every cell. This covers TS-A of UTCHMMA/UTCQMMA/UTCIMMA and SFA of block-scaled UTCQMMA, including behind 4-8 queued copies (`sum_ord2.txt`, `res_ord5.json`, `sum_ord3.txt`). The MMA waits: hts 128x256b N=8 finishes at 149 cy when the copy feeds A, against 112 cy when it feeds D.
- **Accumulator of a TS-form MMA is not ordered.** This holds for UTCHMMA, UTCQMMA f8f6f4 and UTCIMMA s8, at M=128 and M=64.
  - hts with 128x256b copies: lanes 0-7 see the copy. At N=8, lanes 8-23 read a stale D and lanes 24-127 lose the MMA result to the later copy (`sum_ord2.txt`, `res_ord1_cls.json`).
  - It fails in 15/18 ord2 cells, 5/6 ord3 cells, 9/9 ord5 cells and 3/3 ord6 cells.
  - FENCE.VIEW.ASYNC.T does not help (Df row). Commit + mbarrier wait does (Dw row; ord1 v7).
- **The copy writes rows in ascending order** (`res_ord8.json`):
  - The 1-cy NOP sweep gives rows seen = 2t - 8 at MMA issue time t = 8..56 for 128x256b, and about 4 rows/cy for 16-B rows.
  - Race-free MMA issue times: 72 / 40 / 24 / 16 cy for 128x256b / 128x128b / 64x128b / 32x128b_x4. That is the copy duration + 8 cy.
- **SS-form MMAs** (UTCHMMA SS at M=128/64, UTCQMMA SS block-scaled) saw the copy in every cell, even behind 4 queued 128x256b copies. They wait: hss DQ N=8 finishes at 357 cy against 165 cy (`sum_ord3.txt`, `res_ord6.json`).
- **MMA then copy onto the same D (WAW)** is not ordered for short MMAs (hts/hss/qts/its N=8, q N=16). A copy must trail an N=8 MMA by about 19 cy for TS and more than 35 cy for SS (`res_ord11.json`). Longer N was ordered.
- This contradicts the PTX "implicitly pipelined cp->mma" pair for the accumulator. That PTX wording is quoted from memory [D].

Traps and the full trap table are in FINDINGS.md. No hang was observed: a commit after copies only, or shifts only, completes.