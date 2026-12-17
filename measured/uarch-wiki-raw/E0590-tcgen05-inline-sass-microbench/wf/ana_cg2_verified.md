## 2-CTA cluster sweep (UTC*MMA.2CTA, `__cluster_dims__(2,1,1)`, 148 CTAs = 74 clusters)

Sources:
- Kernel `gen/gen_cg2.py`; runner `gen/sw_cg2.py`.
- `gen/res_cg2.json`: 138 cells. Per-cell `rung_done_med`, `rung_issue_med` and `rung_done_cta0_reps` are stored here.
- `gen/cg2.log`.
- `gen/raw_cg2_0.json`: 30 items. Items 0–19 carry the full per-cluster res words and the dump, inlined as zlib+b64. Re-deriving from these reproduces cy, cy_min, cy_max, icpt, resid, issue_cy, bad and rank_vals of all 128 cells with 0 mismatches.
- 1-CTA baselines: `gen/res_bf16_ss.json`, `gen/res_fmt_ss.json`, `gen/res_fmt_ts.json`.

### What `cy` means (from the code)
- Only rank 0 issues MMAs, from warp 0. Each burst is 16× `UTC*MMA.2CTA` followed by `UTCBAR.2CTA.MULTICAST [bar], URZ, mask=3`.
  - Rank 0 times the burst with its own `SR_CLOCKLO` and waits on its own mbarrier.
  - Rank 1 only waits. Its t2 is not stored.
- Results go to `R = res + 64*((blockIdx.x/2)*ncfg + c)`, written only when `rank==0 && lane==0`. So `nctas=74` means 74 clusters, not CTAs.
- **`cy` = SM cycles per 2-CTA MMA instruction, per cluster (SM pair).** It is the median over 74 clusters of the done-slope over 32/64/128/256 MMAs.
  - Per-SM rate = (M/2)·N·K/cy. Each CTA holds M/2 rows of D. Rank 1's completion time is not measured.
- `issue_cy` ≈ `cy` in every cell (max |Δ| 0.06), so the measurement is issue/back-pressure limited.

### Throughput (cy per 2-CTA MMA, cluster median). All kinds are identical except where marked (`res_cg2.json`)
SS kinds: bf16 (h), e4m3 (q), s8 (i), mxf8 (qs), mxf4 (o2), nvf4 (o4). TS kinds: bf16 (h_ts), nvf4 (o4_ts).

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

- **Cluster spread** (per-cluster lsq on `raw_cg2_0.json`):
  - 66/74 clusters are identical in every cell.
  - The same 8 clusters, indices 11–18 (rank-0 CTAs on smid 16,18,…,30), are slower in all 128 cells:
    - +1 cy/MMA slope in the 10 `[max]` TS cells, with an intercept that is also +1;
    - otherwise only a higher intercept: +1 cy in 96 cells, +3 cy in 22 cells.
  - In SS cells the slope is therefore identical across clusters (cy_min = cy_max), but the intercepts are not.
  - The cause is NOT-DETERMINED. Settling it needs rank-1 smid/t2 recording and a 1-CTA run pinned to SMs 16–31.
- **Intercepts depend on kind:**
  - e4m3 is 3 below bf16 and s8 is 3 above.
  - mxf8/mxf4/nvf4 equal bf16, except SS M256 N64 (123.565 vs 124).
  - TS nvf4 is 2–6 above TS bf16.
- **Non-integer cells.** These rung values are stored in `res_cg2.json` `rung_done_med`; they are not reconstructed. The 8 slow clusters are +1 cy on every rung with the same slope.
  - M256 N96, all kinds (bf16 shown): done times at 32/64/128/256 MMAs are 1712 / 3290 / 6448 / 12762. Increments are 49.3125 / 49.34375 / 49.328, about 148/3. The issue-side increments are the same: 49.34 / 49.33 / 49.34.
  - M256 N64, block-scaled kinds: done times 1510 / 2898 / 5670 / 11218. Increments are 43.375 / 43.3125 / 43.344, about 130/3.
  - A 3-MMA period is a hypothesis consistent with these numbers, not demonstrated. Testing it needs per-MMA timestamps or ladder lengths that are not multiples of 16.

### Laws (cluster medians; hits/misses over all tested kinds)
| form | law (cy per 2-CTA MMA) | hits | misses |
|---|---|---|---|
| SS M=256 | max(39, 35+N/8, N/2) | 39/48 | N=96 in all 6 kinds (49.332 vs 48); N=64 for mxf8/mxf4/nvf4 (43.337 vs 43). Only N=48 and N=64 constrain the 35+N/8 term. |
| SS M=128 | max(17+N/8, N/4) | 42/48 | N=128 in all 6 kinds (32 vs 33) |
| TS M=256 | max(12, N/2) | 16/16 | none. 10+N/8 also equals 12 at N=16, so a smem term cannot be excluded. Clusters 11–18 are 13 at N=16. |
| TS M=128 | max(13, 10+N/8, N/4) | 16/16 | none. Clusters 11–18 are +1 at N=16–64. |

How to read the terms (an interpretation, not a measurement):
- Every kind moves 32 B per row per MMA. The 1-CTA smem term 32+N/4 at M=128 equals (A+B bytes)/128 B/cy.
- In 2-CTA, each SM reads half of A and half of B: (M/2+N/2)·32/128 = M/8+N/8. The fitted constants exceed this by +1 cy (M=128) and +3 cy (M=256).
- The math term equals (D columns per CTA)/2:
  - N/2 for 2CTA M=256, 1CTA M=128 and 1CTA M=64;
  - N/4 for 2CTA M=128, which stores N/2 columns per CTA at lane 0 (see the value check below).

### Is a 2-CTA MMA the same per-SM cost as the 1-CTA MMA with the same per-SM rows?
bf16 numbers; rate = MAC/cy/SM. The 1C M64 columns exist only for bf16, e4m3 and s8, because 1-CTA M=64 traps for block-scaled kinds (`res_fmt_ss.json` ERR).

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
  - Hits: N = 16, 128, 192, 256 in all kinds.
  - Misses: N = 32/48/64/96 in all kinds, where 2-CTA is faster by 1 / 3 / 5 (4.663 for block-scaled) / 6.67 cy.
  - **Answer: yes when floor- or math-bound; no at N=32–96, where 2-CTA is cheaper per SM.**
- **M=128 2-CTA against the 1-CTA M=64 law max(23, 16+N/4, N/2): 0/24 hits over the measured kinds** (bf16, e4m3, s8).
  - 2-CTA is 1.14–2.00× faster.
  - At N≥128 it runs at 4096 MAC/cy/SM, against 2048 for 1-CTA M=64.
  - For mxf8/mxf4/nvf4, 2-CTA M=128 is the only 64-rows-per-SM option.
- **Best per-SM configuration:**
  - SS: 2C M256 is the best at N=32–96. 2C M128 at N=16 is also marginally above 1C M128 (862 vs 840).
  - TS: 2-CTA never exceeds 1C M128 per SM. At N=16 it is 2731 (2C M256) vs 3641; it is equal from N≥32.
- **TS details** (`res_fmt_ts.json`):
  - 2C M256 equals 1C M128 for N≥32.
  - At N=16: 12 vs 9 for bf16, and 12 vs 12 for nvf4.
  - 2C M128 vs 1C M64 bf16: 13 vs 9 at N=16, 14 vs 16 at N=32, and 2× faster from N=96.
- **GPU aggregate (derived):** 148 × 4096 × 2 × 1965 MHz (NVML post-batch sample in `raw_cg2_0.json`) = 2.38 PFLOP/s dense bf16. Per-SM MAC/cy is 2× for 8-bit and 4× for fp4, because K scales with the kind while cy does not.

### `bad` is not a value gate
- Every one of the 128 completed cells has `bad = 107818 = 74 × 1457`:
  - `decode_res` maps R[60] to `bad`;
  - the cg2 kernel writes R[60] = nmma (1457 in every cluster);
  - `summarise` sums R[60] over the 74 clusters.
- **The cg2 kernel has no value gate.** C[12] is never read.
- `nmma` is off by one. Each cell issues 16 + 3·16·(2+4+8+16) = 1456 MMAs, but `nmma` starts at 1 because the counter is copied from gen_mma's "clear MMA", which cg2 does not issue.
- All MMAs are UPT, d_rel = 0, and D (TMEM cols 0–255) is never initialised. **D therefore accumulates across all cells of a launch.**
  - SS items: 8 cells in increasing N.
  - TS items 12 and 14: M128 N32…256 followed by M256 N32.
  - TS N=16 cells ran alone.
- **Model check against `rank_vals`** (cluster 0, lane 0, cols 0 and N−1, both ranks):
  - Model: TMEM starts at 0, and each cell adds 1456×inc to lane-0 columns [0, W), with W = N for M=256 and W = **N/2** for M=128.
  - It reproduces **256/256 (rank, cell) pairs exactly** (512/512 values). W=N gives 124/256; W=N/4 gives 252/256.
  - The deciding cell is h_ts/o4_ts M256 N32: column 31 holds 6×.
- Rank 1 equals rank 0 at the dumped positions. `v1 = 0` at M=128 is a layout effect.
- Rank 0 of **all 74 clusters** has R[61]/R[62] equal to the cluster-0 values in every cell (`raw_cg2_0.json`). Rank 1 of clusters 1–73, and lanes 1–127 everywhere, are NOT-DETERMINED.
- The zero start of TMEM is verified only at the dumped lane-0 positions.

### Error cells
All 10 are `CUDA_ERROR_ILLEGAL_INSTRUCTION (715)` and each ran alone as a single-cell item (`cg2.log`, `raw_cg2_0.json` items 20–29).

| kind/form | M=128 N=8 | M=256 N=8 | M=64 N=64 | M=128 N=24 | M=256 N=24 |
|---|---|---|---|---|---|
| bf16 h_ss | ILLEGAL | ILLEGAL | ILLEGAL | ILLEGAL | ILLEGAL |
| nvf4 o4_ss | ILLEGAL | ILLEGAL | ILLEGAL | ILLEGAL | ILLEGAL |

- **Legal on silicon:** M ∈ {128, 256} × N ∈ {16, 32, 48, 64, 96, 128, 192, 256}, for all 6 SS kinds and both TS kinds (128/128). This includes TS N=16 and N=48, and SS M=128 N=16/48/96.
- **Traps:** N=8 and N=24 at both M; M=64 at N=64. nvf4 M=64 traps in 1-CTA too, so that cell is not 2-CTA-specific.
- N%16 == 0 and M ≠ 64 is the simplest rule consistent with these cells, but only N ∈ {8, 24} were tested as non-multiples of 16. In 1-CTA, N = 8/24/40 are legal at M=128 (README).
- **Untested:** N ∈ {40, 56, 80, 112, 160, 176, 208, 224, 240}; TS with N = 8/24; M=64 TS; .WS.2CTA; f16/tf32/e5m2/fp6/fp4-dense/u8; other TS kinds; sparse.

### Prior cross-check (`prior/digest.md`)
**E0542 (PTX level, c4) against E0580:**

| cell | E0542 | E0580 |
|---|---|---|
| M128 N16 / N32 / N64 | 19 / 21 / 25 | same |
| M128 N128 | 32.242 | 32 |
| M256 N16 / N32 | 39 / 39 | same |
| M256 N64 | 42.695 | 43.000 |
| M256 N128 | 64 | 64 |

- Max deviation is 0.305.
- E0542's matched c4/e4 erratum ratios are 1.00 / 1.03 / 1.12 / 1.00 and 1.21 / 1.14 / 1.28 / 1.98. E0580 gets 1.000 / 1.026 / 1.116 / 1.000 and 1.211 / 1.143 / 1.280 / 2.000. **Validated.** The 1.98 vs 2.000 difference comes from 32.242 vs 32.000.
- E0542's "driver refuses M=64 / N%16≠0" corresponds at SASS level to a hardware trap, for the cells tested.

**E0548 (TS cg2) against E0580:**
- bf16 M128 N32/64/128/256: 14.10 / 18.12 / 32.42 / 64.11 vs 14 / 18 / 32 / 64.
- bf16 M256: 15.88 / 32.10 / 64.06 / 127.97 vs 16 / 32 / 64 / 128.
- nvf4 M128: 14.00 / 17.81 / 32.18 / 63.89; nvf4 M256: 16 / 32 / 64.68 / 127.99.
- Max deviation is 0.68 cy.
- E0548 marks "cg2 N=16 INAPPLICABLE (CUTLASS asserts N%32)". At SASS level, TS 2-CTA N=16 and N=48 run without trapping, and their lane-0 values match the accumulation model.