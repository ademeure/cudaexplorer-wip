## 2-CTA cluster sweep (UTC*MMA.2CTA, `__cluster_dims__(2,1,1)`, 148 CTAs = 74 clusters)

Sources: `gen/gen_cg2.py` (kernel), `gen/sw_cg2.py` (runner), `gen/res_cg2.json` (138 cells), `gen/cg2.log`, `gen/raw_cg2_0.json` (30 items). 1-CTA comparisons come from `gen/res_bf16_ss.json`, `gen/res_fmt_ss.json` and `gen/res_fmt_ts.json`. Scratch scripts are in `<scratch>/cg2_{vals,rungs,tab,cmp}.py`.

### What `cy` means (from the code)
- Only **rank 0**, warp 0, issues MMAs: 16× unrolled `UTC*MMA.2CTA` followed by `UTCBAR.2CTA.MULTICAST [bar], URZ, mask=3`. Rank 0 times this with its own `SR_CLOCKLO` and waits on its own mbarrier. Rank 1 only waits, and its t2 is not stored (`gen_cg2.py`).
- Results are written to `R = res + 64*((blockIdx.x/2)*ncfg + c)` only when `rank==0 && lane==0`. `nctas=74` in `res_cg2.json` is therefore **74 clusters**, not CTAs.
- So **`cy` = SM cycles per 2-CTA MMA instruction, per cluster (per SM pair)**. It is the median over 74 clusters of the done-slope over 32/64/128/256 MMAs. Both SMs execute their half (M/2 rows) at the same time, so `cy` is also the time each SM spends on M/2·N·K MACs. Per-SM rate = (M/2)·N·K/cy.
- In every cell `issue_cy` ≈ `cy`, so the measurement is issue/back-pressure limited, as in the 1-CTA sweep.

### Throughput (cy per 2-CTA MMA). All kinds identical except where marked (`res_cg2.json`)
SS kinds tested: bf16 (h), e4m3 (q), s8 (i), mxf8 (qs), mxf4 (o2), nvf4 (o4). TS kinds: bf16 (h_ts), nvf4 (o4_ts).

| N | SS M=128 | SS M=256 | TS M=128 | TS M=256 | icpt SS M128/M256 (bf16) |
|---|---|---|---|---|---|
| 16 | 19 | 39 | 13 [max 14] | 12 [max 13] | 103 / 109 |
| 32 | 21 | 39 | 14 [max 15] | 16 | 107 / 113 |
| 48 | 23 | 41 | 16 [max 17] | 24 | 111 / 119 |
| 64 | 25 | 43.000 (bf16, e4m3, s8); **43.337** (mxf8, mxf4, nvf4) | 18 [max 19] | 32 | 115 / 124 |
| 96 | 29 | **49.332** (all 6 kinds) | 24 | 48 | 123 / 133.2 |
| 128 | 32 | 64 | 32 | 64 | 131 / 136 |
| 192 | 48 | 96 | 48 | 96 | 131 / 136 |
| 256 | 64 | 128 | 64 | 128 | 131 / 136 |

- In all SS cells cy_min = cy_max, so the 74 clusters agree. The `[max]` entries are TS cells where some clusters ran 1 cy/MMA slower; how many clusters did so is NOT-DETERMINED.
- The intercepts depend on the kind: e4m3 is 3 below bf16, s8 is 3 above, and mxf8/mxf4/nvf4 equal bf16. TS nvf4 is 2–6 above TS bf16.
- **Per-rung reconstruction** of the non-integer cells, from slope, icpt, resid and the integrality of the medians. Each solution is unique (`cg2_rungs.py`).
  - M256 N96 bf16, done times at 32/64/128/256 MMAs: 1712 / 3290 / 6448 / 12762. Increments are 49.3125 / 49.34375 / 49.328 cy/MMA, which is about 148/3.
  - M256 N64, block-scaled kinds: 1510 / 2898 / 5670 / 11218. Increments are 43.375 / 43.3125 / 43.344, which is about 130/3.
  - Both suggest a period of 3 MMAs.

### Laws (hits/misses over all tested kinds)
| form | law (cy per 2-CTA MMA) | hits | misses |
|---|---|---|---|
| SS M=256 | max(39, 35+N/8, N/2) | 39/48 | N=96, all 6 kinds (49.332 vs 48); N=64 for mxf8/mxf4/nvf4 (43.337 vs 43) |
| SS M=128 | max(17+N/8, N/4) | 42/48 | N=128, all 6 kinds (32 vs 33) |
| TS M=256 | max(12, N/2) | 16/16 | — (10+N/8 also equals 12 at N=16, so a smem term cannot be excluded) |
| TS M=128 | max(13, 10+N/8, N/4) | 16/16 | — |

How to read the terms (an interpretation, not a measurement):
- Every kind moves 32 B per row per MMA (bf16 K=16, 8-bit K=32, fp4 K=64). The 1-CTA smem term 32+N/4 at M=128 equals (A+B bytes)/128 B/cy.
- In 2-CTA, each SM reads only its A half and its B half: (M/2 + N/2)·32/128 = M/8 + N/8. The fitted constants exceed this by +1 cy (M=128) and +3 cy (M=256).
- The math term equals (D columns per CTA)/2:
  - N/2 for 2CTA M=256, 1CTA M=128 and 1CTA M=64 (half the lanes idle);
  - N/4 for 2CTA M=128, which stores N/2 columns per CTA (see the value check below).

### Is a 2-CTA MMA the same per-SM cost as the 1-CTA MMA with the same per-SM rows?
bf16 numbers below. The other kinds match except the cells marked above (`res_cg2.json` vs `res_bf16_ss.json`/`res_fmt_ss.json`). Rate = MAC/cy/SM for bf16.

| N | 2C M256 | 1C M128 (meas = law) | 1C/2C | rate 2C / 1C | 2C M128 | 1C M64 (meas = law) | 1C/2C | rate 2C / 1C |
|---|---|---|---|---|---|---|---|---|
| 16 | 39 | 39 | 1.000 | 840 / 840 | 19 | 23 | 1.211 | 862 / 712 |
| 32 | 39 | 40 | 1.026 | 1680 / 1638 | 21 | 24 | 1.143 | 1560 / 1365 |
| 48 | 41 | 44 | 1.073 | 2398 / 2234 | 23 | 28 | 1.217 | 2137 / 1755 |
| 64 | 43 | 48 | 1.116 | 3048 / 2731 | 25 | 32 | 1.280 | 2621 / 2048 |
| 96 | 49.33 | 56 | 1.135 | 3985 / 3511 | 29 | 48 | 1.655 | 3390 / 2048 |
| 128 | 64 | 64 | 1.000 | 4096 / 4096 | 32 | 64 | 2.000 | 4096 / 2048 |
| 192 | 96 | 96 | 1.000 | 4096 / 4096 | 48 | 96 | 2.000 | 4096 / 2048 |
| 256 | 128 | 128 | 1.000 | 4096 / 4096 | 64 | 128 | 2.000 | 4096 / 2048 |

- **M=256 2-CTA against the 1-CTA M=128 law max(39, 32+N/4, N/2): 24/48 hits.**
  - Hits: N = 16, 128, 192, 256 in all kinds (floor- or math-bound).
  - Misses: N = 32, 48, 64, 96 in all kinds, where 2-CTA is faster by 1 / 3 / 5 / 6.67 cy. The B-from-smem term halves from N/4 to about N/8.
  - The answer is therefore **yes only when floor- or math-bound, no at N=32–96**.
- **M=128 2-CTA against the 1-CTA M=64 law max(23, 16+N/4, N/2): 0/48 hits.** 2-CTA is 1.14–2.00× faster, and at N≥128 it runs at full rate (4096 MAC/cy/SM) where 1-CTA M=64 runs at half rate (2048).
- **TS** (`res_fmt_ts.json`):
  - 2C M256 equals 1C M128 for N≥32 (N/2).
  - At N=16, 2C M256 is 12 cy against 9 for bf16 (2-CTA slower) and 12 against 12 for nvf4.
  - 2C M128 compared with 1C M64 bf16 is 13 vs 9 at N=16 (slower), 14 vs 16 at N=32, and 2× faster from N=96.
- **GPU aggregate (derived):** 148 × 4096 MAC × 2 FLOP × 1965 MHz (NVML clock in `raw_cg2_0.json`) = 2.38 PFLOP/s dense bf16. 2CTA M256 N≥128 and 1CTA M128 N≥128 give the same figure. Per-SM MAC/cy is 2× for 8-bit and 4× for fp4, because `cy` does not depend on the kind while K does.

### `bad` is not a value gate
- Every one of the 128 completed cells has `bad = 107818 = 74 × 1457`. The cause:
  - `decode_res` maps R[60] to `bad`.
  - The cg2 kernel writes **R[60] = nmma**, not a mismatch count (`gen_cg2.py`; `sw_cg2.py` says so: "R[60] = nmma in this kernel").
  - `summarise` then sums R[60] over the 74 clusters.
- **The cg2 kernel has no value gate at all.** C[12] (expect) is never compared.
- `nmma` is off by one. It starts at 1, copied from gen_mma's "clear MMA", but cg2 issues no clear MMA. Each cell actually issues 16 + 3·16·(2+4+8+16) = 1456 MMAs, while 1457 is reported. A gate built on nmma would fail every cell.
- No MMA uses `!UPT` and d_rel is 0, so **D accumulates across all cells of a launch**. Items hold up to 8 cells in increasing N.
- **Model check against `rank_vals`** (cluster 0, lane 0, columns 0 and N−1, both ranks). The model:
  - TMEM starts at 0;
  - each cell adds 1456 × inc to lane-0 columns [0, W), with W = N for M=256 and W = **N/2** for M=128;
  - inc = 16 for bf16, 32 for e4m3/s8/mxf8, 64 for mxf4/nvf4.

  It reproduces **256/256 rank-values exactly**. With W=N for M=128 it gets only 124/256, and with W=N/4 only 252/256.
- The deciding cell is h_ts/o4_ts M256 N32: column 31 holds 6×, which means it was written by the earlier M=128 N≥64 cells but not by N=32 or N=48.
- Conclusions:
  - The results are correct where they were observed.
  - Rank 1 holds the same values as rank 0.
  - `v1 = 0` at M=128 is a layout effect: lane 0 does not hold column N−1. It is not an error.
- Clusters 1–73 and lanes 1–127 were never dumped, so their correctness is NOT-DETERMINED.

### Error cells (all 10 are `CUDA_ERROR_ILLEGAL_INSTRUCTION (715)`; each ran alone as a single-cell item; `cg2.log`, `raw_cg2_0.json` items 20–29)
| kind/form | M=128 N=8 | M=256 N=8 | M=64 N=64 | M=128 N=24 | M=256 N=24 |
|---|---|---|---|---|---|
| bf16 h_ss | ILLEGAL | ILLEGAL | ILLEGAL | ILLEGAL | ILLEGAL |
| nvf4 o4_ss | ILLEGAL | ILLEGAL | ILLEGAL | ILLEGAL | ILLEGAL |

- Legal on silicon: M ∈ {128, 256} with N ∈ {16, 32, 48, 64, 96, 128, 192, 256}, for all 6 SS kinds and both TS kinds. That is 128/128 cells; TS N=16 was one of the "risky" cells and ran.
- 2-CTA therefore requires N%16 == 0 and M ≠ 64. In 1-CTA, N = 8/24/40 are legal at M=128 (README).
- Untested: N ∈ {40, 56, 80, 112, 160, 176, 208, 224, 240}, TS with N = 8/24, M=64 TS, .WS.2CTA, f16/tf32/e5m2/fp6/fp4-dense/u8, and sparse.

### Prior cross-check (`prior/digest.md` §E0542)
- E0542 measured at the PTX level (c4). Against E0580:

| cell | E0542 | E0580 |
|---|---|---|
| M128 N16 / N32 / N64 | 19 / 21 / 25 | same |
| M128 N128 | 32.242 | 32 |
| M256 N16 / N32 | 39 / 39 | same |
| M256 N64 | 42.695 | 43.000 |
| M256 N128 | 64 | 64 |

- The E0542 erratum gain ratios were 1.00 / 1.02 / 1.11 / 1.00 and 1.21 / 1.14 / 1.28 / 1.98. E0580 gets 1.000 / 1.026 / 1.116 / 1.000 and 1.211 / 1.143 / 1.280 / 2.000. **Validated.**
- E0542's "driver refuses M=64 / N%16≠0" now holds at SASS level: the hardware traps.