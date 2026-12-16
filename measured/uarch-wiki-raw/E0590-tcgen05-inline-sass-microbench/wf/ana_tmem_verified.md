## TMEM load/store (LDTM/STTM): `gen/tm_a.log` + `gen/res_tm_32x32b.json`, `gen/tm_b.log` + `gen/res_tm_16x64b_16x128b_16x256b_16x32bx2.json`

**Provenance.** tm_a and tm_b were built by the pre-fix generator: `gen_tm.py` at git 3dab2855, emitted as `gen/tm_a.cu` and `gen/tm_b.cu`. The `gen_tm.py` and `run_tm.py` now on disk are the fixed versions from commit 6452bd15 (2026-10-12 08:47 UTC). Those produced `gen/res_tm_32x32b_16x64b_16x128b_16x256b_16x32bx2_v2.json` and `gen/tm_c.log`, with laws in `x_main/NOTES.md` and `x_main/tm_laws_out.txt`. v2 is used below only as an out-of-sample check.

### What the harness measures (pre-fix `gen_tm.py`/`run_tm.py`)
- **Launch.** 148 CTAs, one per SM, with nw ∈ {4, 8, 16} warps. Warp w uses lane quadrant w%4 and column group w/4, and each group gets 512/(nw/4) columns. The nw=4 rows therefore have one warp per SP.
- **Timed region.** `R2UR UV0; NOP; NOP; CS2R t0; <body>; CS2R t1`, placed after `__syncthreads`. The v2 generator adds `R2UR UV1`. There are 8 reps and rep 0 is dropped, so each median covers 148·nw·7 samples (4144 / 8288 / 16576).
- **LD lat.** `LDTM.xN`, then an `IADD3` consuming the first and last destination registers, measured CS2R→CS2R.
- **ST lat.** `STTM.xN; FENCE.VIEW.ASYNC.T; LDTM V3` (a 32x32b.x1 at UV0), then an `IADD3` on V3.
- **cy/op.** (median of the 8-op block − median of the 4-op block)/4. This is a 2-point slope with no icpt/resid, and there is no `raw_tm*.json`.
  - With regs/op ≤ 64, the multi-op blocks alternate two register sets and TMEM offsets 0/`cols`.
  - With regs/op = 128 they use one set and one address.
- **B/op.** `SHAPES[sh][2]·num` is the register bytes per warp per instruction:
  - 128N for 32x32b, 16x64b and 16x32bx2;
  - 256N for 16x128b;
  - 512N for 16x256b;
  - 128N for PACK.
  - For unpacked 32x32b/16x64b/16x128b/16x256b this equals the TMEM-cell bytes. PACK touches 2× as many cells. 16x32bx2 is overcounted 2× (see the end of this section).
- **B/cy/SM.** nw·B/op/cy_per_op. This assumes all warps' timed windows overlap.
- **`(a, b)` after LD lat.** These are (p10, p90) over all samples, not (min, max).
- **No value gate.** O[63] is never checked.

### Cost-unit law
U is cost in 32x32b-column units:

| SASS op | U/op |
|---|---|
| 32x32b.xN | N |
| 16dp32bit_t0_t15.xN | N |
| 16dp64bit.xN | 2N |
| 16dp128bit.xN | 4N |
| 16dp256bit.xN | 16N (2 units per column) |
| .xN.PACK16BIT / .EXPAND16BIT | 2N |

**Exact identities.** There are 11 exact-identity classes, comparing all fields including p10/p90 on common nw:
- 16x32bx2.xN ≡ 32x32b.xN in 21 of 22 cell pairs. The exception is x1 nw16: ld8 63.0 vs 63.5, ld_cy 5.375 vs 5.5.
- 32x32b.xN.PACK ≡ 16x64b.xN in 8/8 pairs, across the two batches.
- 16x128b.xN ≡ 16x64b.x(2N) only for N = 1, 2.

**Equal U is law-equal, not bit-identical.**
- At N ≥ 4, 16x128b.xN and 16x64b.x(2N) have equal U and equal regs but differ by 1 cy in ld4/ld8 even at nw=4. At nw=8/16 they also differ in lat, p90 and ST slope.
- 16x256b.xN vs 32x32b.x(16N) is bit-identical only for x1↔x16.
- When one side uses a single register set, the LD slope differs:
  - 16x64b.x64, 16x256b.x8 and PACK.x64 give 64 cy/op;
  - 32x32b.x128 gives 74.

**Laws at nw=4.** These hold in all 39 OK nw=4 cells, with residual 0 except +0.5 at U=1. Out of sample, they also hold in all 53 nw=4 cells of v2, including the 16x* PACK forms and the formerly faulting x1 cells.
- LD lat = max(19, 18 + U/2).
- ST lat = LD lat + 12, exactly.
- LD cy/op = max((LDlat − 8)/k, U/2), with k = 2 register sets, or k = 1 when regs/op = 128. This gives 74 / 138 / 266 for the single-set cells.
- ST cy/op = max(1, U/2).

**Multi-warp.** cy/op(nw) = max(cy/op at nw=4, (nw/4)·U/2).
- LD residuals are within ±0.25 cy.
- ST residuals for U ≥ 4 run from −1.375 to +3.0 cy. Faster than the model: 16x64b x2 and 16x128b x1 at nw16, 6.625 vs 8. Slower than the model:
  - 32x32b and 16x32bx2 x32 nw16: 67.0 vs 64;
  - x16 nw16: 33.25 vs 32;
  - 16x64b x16 and PACK x16 nw16: 65 vs 64.
- The ceiling is 2 U/cy per SP, or 8 U/cy/SM. Whether it is per SP or shared across the SM is NOT-DETERMINED: it needs an unbalanced-quadrant run, e.g. nw=1 or 2 warps in the same quadrant.

**Loaded latency.**
- nw=8: p10 equals the unloaded L in 39/39 cells, and p90−p10 = U/2 (−3 … +4).
- nw=16: p10 is L+1 in 8 cells and L+2 in 20. p90−p10 − 3U/2 runs from −10 to +16.5.
  - For U ≤ 8 the spread is a constant 18 cy, not 3U/2.
  - The "U/2 per queued warp" reading only fits U ≥ 16.

### Per-shape latency vs num (nw=4, cycles)
| shape | LD lat | ST lat | nums measured |
|---|---|---|---|
| 32x32b | max(19, 18+N/2): 19, 19, 20, 22, 26, 34, 50, 82 | 31, 31, 32, 34, 38, 46, 62, 94 | x1–x128 |
| 16x32bx2 (t0_t15) | identical to 32x32b | identical | x1–x128 |
| 16x64b | 18+N: 20, 22, 26, 34, 50, 82, 146 | 30+N | x2–x128 (x1 faulted; v2 x1 = 19 / 31) |
| 16x128b | 18+2N: 20, 22, 26, 34, 50, 82, 146 | 30+2N | x1–x64 |
| 16x256b | 18+8N: 26, 34, 50, 82, 146, 274 | 30+8N | x1–x32 |
| PACK / EXPAND | 18+N: 22, 34, 82 | 34, 46, 94 | x4, x16, x64 (v2 x1 = 19 / 31) |

The constant 18 includes the CS2R/IADD3 overhead. A "pure" LDTM completion of about 10+U/2 is inferred, not measured.

### Throughput ceilings
| shape | register B/cy/SM | TMEM-cell B/cy/SM | TB/s (register side, 1965 MHz from `raw_bf16_ss.json`) |
|---|---|---|---|
| 32x32b | 1024 | 1024 | 297.8 |
| 16x32bx2 (one half-op) | 1024 printed; 512 real | 512 | 148.9 (real) |
| 16x64b | 512 | 512 | 148.9 |
| 16x128b | 512 | 512 | 148.9 |
| 16x256b | 256 | 256 | 74.4 |
| PACK / EXPAND | 512 | 1024 | 148.9 |

At the nw=4 plateau, the register-side rate per warp is:
- 256 B/cy for 32x32b/16x32bx2 x32–x64;
- 128 B/cy for 16x64b, 16x128b and PACK;
- 64 B/cy for 16x256b.
- The single-register-set cells are lower: 221.4 / 118.7 / 61.6.

The first num reaching ≥97% of the ceiling (unchanged from the analyst's table, all entries verified):

| shape | LD nw=4 | LD nw=8 | LD nw=16 | ST nw=4 |
|---|---|---|---|---|
| 32x32b / 16x32bx2 | x32 | x8 | x4* | x2 |
| 16x64b | x16 | x4 | x2* | x2 |
| 16x128b | x8 | x2 | x1* | x1 |
| 16x256b | x2 | x1 | x1 | x1 |
| PACK | x16 | x4 | x4 | x4 |

**When LD saturates.** LD saturates when (nw/4)·U ≥ 10 + U/2, which gives U ≥ 20 / 6.7 / 2.9. ST saturates from U=2 with one warp per SP.

**Comparison with prior records.**
- wiki103's "~53 B/cy/warp" was B300 and is flagged UNRELIABLE (`prior/digest.md`). These B200 numbers contradict it for B200 only.
- E0549 (not E0391) measured STTM at 879.68 / 919.80 / 944.66 B/cy with 4 warps at x8/x16/x32, with 8 IMAD.MOV per STTM. That is below the 1024 here.

### PACK16BIT / EXPAND16BIT
- 32x32b.xN.PACK is bit-identical to 16x64b.xN at all nw.
- It is law-equal to 32x32b.x(2N) at nw=4; bit-identical except x64, where the slope is 64 vs 74 for register-set reasons.
- So a packed op costs the TMEM time of 2N columns:
  - the register-side ceiling is 512;
  - the TMEM-cell rate stays at 1024;
  - latency is 18+N.
- v2 shows the same doubling for 16x* PACK forms: 16x64b.x1.PK 20, 16x128b.x1.PK 22, 16x256b.x1.PK 34.
- The donor reading "N registers ↔ 2N columns" is consistent: PTX `32x32b.x2.pack::16b {%0,%1}` at `donor1.cu:74` → `LDTM.x2.PACK16BIT R4, tmem[UR14+0x30]`. Not value-checked.

### Error cells (17 of 123; 106 OK)
| shape | num | pk | nw | error | class |
|---|---|---|---|---|---|
| 32x32b | 1 | Y | 4, 8, 16 | 716 | MISALIGNED |
| 16x64b | 1 | N | 4, 8, 16 | 716 | MISALIGNED |
| 32x32b | 64, 128 | N | 16 | 701 | OUT_OF_RESOURCES |
| 32x32b | 64 | Y | 16 | 701 | OUT_OF_RESOURCES |
| 16x64b | 64, 128 | N | 16 | 701 | OUT_OF_RESOURCES |
| 16x128b | 32, 64 | N | 16 | 701 | OUT_OF_RESOURCES |
| 16x256b | 16, 32 | N | 16 | 701 | OUT_OF_RESOURCES |
| 16x32bx2 | 64, 128 | N | 16 | 701 | OUT_OF_RESOURCES |

**OUT_OF_RESOURCES.** The 11 OOR cells are exactly the nw=16 configs with regs/op ≥ 64.
- They use R32–R159: 160 × 512 = 81,920 > 65,536.
- This cause is inferred; the cubin register count is not stored.
- v2 still has 8 OOR cells (the 6 regs/op=64 ones plus 32x32b.x128 and 16x32bx2.x128).

**Task premise.** Only 16x64b.x1 faults among the 16x* shapes.

### MISALIGNED cause
- **Cause.** In the pre-fix generator (git 3dab2855), `cols` was the register count, and the PACK line `if pk: cols = max(1, cols // 2) if False else cols` was dead code. The odd ops therefore addressed `tmem[UV0+0x1]` at x1:
  - `tm_b.cu:47` `LDTM.16dp64bit R33, tmem[UV0+0x1]`
  - `tm_a.cu:1467` `LDTM.PACK16BIT R33, tmem[UV0+0x1]`
- **Which configs get an odd offset.** Four:
  - The 1-column ones (32x32b.x1, 16x32bx2.x1) ran.
  - The 2-column ones (16x64b.x1, 32x32b.x1.PACK) faulted.
- **Which misaligned offsets ran.** 16x128b.x1 at offset 2 and 16x256b.x1 at offset 4 ran.
- **Suspected rule.** A 2-column (64-bit per lane) op must start at an even column. 4- and 8-column ops need at most 2- and 4-column alignment, respectively. Odd offsets for those were never tested.
- **Not determined.** Whether the LD block or the ST block faulted. Settle it with LD-only and ST-only kernels at an odd offset.
- **Overlap side effect.** In 22 of 41 configs the second register set's TMEM region overlapped half of the first. That is every two-set 16x64b/16x128b/16x256b config and all 4 PACK configs. No nw=4 timing effect is visible: v2, without overlap, reproduces every nw=4 lat and cy/op.

**Fix (already applied in commit 6452bd15).**
- `cols` = footprint: N / 2N / 4N / 8N / N, ×2 for PACK.
- The second op uses a separate `R2UR UV1, $tb`, with `tb = ta + cols` when 2·cols ≤ budget, and `tb = ta` otherwise.
- `run_tm.py` skips cells wider than the budget.

**Result in v2.** 147/155 OK and 0 MISALIGNED. The 6 formerly faulting cells run at nw4 with LD 19, ST 31, 5.5 and 1.0 cy/op, matching the U-law for U=2.

**About the analyst's `max(...,2)`.**
- It is unnecessary: 32x32b.x1 runs with its second op at column 1.
- On the current 53-combo generator, without aliasing it would overflow the budget for 16x128b.x16.PK at nw16 and 16x256b.x16.PK at nw8.

**Still open.**
- Use a single register set when regs/op = 64, so the nw=16 cells fit.
- Emit the t16_t31 half, or count B/op as 64N, for 16x32bx2.

### Anomalies
- **Above-ceiling B/cy/SM.** The 2-point slope assumes the warps' windows fully overlap. Old run:
  - ST 32x32b / 16x32bx2: x2 nw8 1260.3 (+23.1%), x4 nw8 1057.0, x8 nw16 1040.3.
  - LD x4 nw16: 1057.0.
  - 16x64b x2 and 16x128b x1: nw8 ST 528.5, nw16 LD 528.5, nw16 ST 618.3 (+20.8%).
  - nw16 ST 520.1 for 16x64b x4, 16x128b x2 and PACK x4.
  - 16x128b x8 nw16 ST 514.0.
  - 16x256b x8 nw16 ST 256.3.
  - In v2 the nw8 ST x2 overshoot grows to 1365.3 (+33.3%).
- **ST slower than the model at small U.** x1 nw16 4.5 (model 2); x2 nw16 4.75 (model 4); x1 nw8 1.625 (model 1). v2 gives 4.0 / 4.0 / 1.5, so these are not stable.
- **Single-register-set LD at nw=4.** 885.6 / 474.9 / 474.9 / 246.4 B/cy/SM, with cy/op = lat − 8. This is a harness artifact (WAW on one register set).
- **Reproducibility.** v1 vs v2: at nw=4, 35/39 cells are identical and the other 4 differ only in st4/st8 by +1. 49/106 common cells differ overall, with nw≥8 medians varying by several cy (e.g. 16x64b x2 nw16 ST 6.625 → 9.375). The harness also changed, so this is not purely run-to-run noise.
- **Missing records.** No value gate, no per-sample raw file, and no clock record for the TMEM batches.
- **R2UR→LDTM forwarding.** Whether the forwarding wait falls inside [t0, t1] is NOT-DETERMINED. There is weak evidence against it: v2 adds an R2UR before the window and nw=4 LD lat is unchanged.