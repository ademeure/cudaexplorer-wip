## Multi-issuer and collector-reuse MMA throughput (`gen/res_mm2_multi.json`, `gen/res_mm2_coll.json`)

### What the kernels do
Sources: `gen/gen_mma2.py` and `gen/sw_mm2.py`. `gen/mm2.cu` regenerates byte-identically from `gen_mma2.py` (verified with `cmp`).

**Common to both sweeps**
- Kind is bf16 → f32 with K=16. The idesc comes from `idesc_dense(M,N)` in `cfglib.py` (cfmt=1, afmt=bfmt=1).
- A and B are uniform 1.0 (fill 0x3f803f80).
- The ladder is 2/4/8/16 × 16 MMAs with 3 reps. Each rung takes the median done time over its reps, where done time = t2−t0 (commit plus mbarrier wait). Throughput is the LSQ slope from `sweep.lsq`.
- The grid is 148 CTAs × 128 threads (`kbrun.item` defaults: block=128, smem=98304).

**multi**
- Warps `w < nissue` each run the same ladder concurrently after `__syncthreads`.
- Each warp has its own D (`dt + w·N` columns) and its own mbarrier. All warps share the same A/B smem descriptors.
- `cy_per_mma_SM` = per CTA, the slope over ladder rungs of (max over warps of each warp's own t2−t0) ÷ nissue, then the median over CTAs. The warps have no common start clock, so the slope cancels only a constant start skew.
- `cy_per_mma_warp` = the median over all 148·ni warp slopes.
- Constraint: nissue·N ≤ 256.

**coll**
- nissue = 1. The SASS for each mod (from `mm2.cu`; bit positions from `encoding/utchmma_ws.txt`, `utchmma_ts.txt` and `utchmma_ws_b.txt`):

| mod | 16× loop body | untimed clear MMA (!UPT), once per cell |
|---|---|---|
| plain | `UTCHMMA gdesc[UDV0], gdesc[UDV1], …, UPT` | `UTCHMMA gdesc[UDV0], …, !UPT` |
| akeep | `gdesc[UDV0].A_REUSE.A_KEEP` (bits 86 and 84) | `gdesc[UDV0].A_KEEP` |
| alast | `gdesc[UDV0].A_REUSE` (bit 86 only; "A_LAST" is not a SASS modifier) | `gdesc[UDV0].A_KEEP` |
| bkeep (WS only) | `UTCHMMA.WS …, gdesc[UDV1].B_REUSE.B_KEEP` (bits 82 and 81, BUFFER index 0) | `gdesc[UDV1].B_KEEP` |

Variants that were defined or compiled but never run:
- `afill` (.A_KEEP alone) is defined in MODS but never compiled. It is exercised only as the untimed clear MMA of akeep and alast.
- `mm2_o4_ss_plain` and `mm2_q_ss_plain` are compiled but never run.
- **The coll sweep has no TS cell.** It covers h_ss and hws_ss only.

### Integrity checks
| check | result | source |
|---|---|---|
| cell count | multi **47** (not 48), coll **45** (not 46). The README's 48/46 are the log line counts including the `items … cells …` header. | headers of `mm2_multi.log` / `mm2_coll.log`, JSON lengths |
| JSON vs log | every line identical | both files |
| error/timeout lines now | 0 / 47 and 0 / 45 | current logs and JSONs |
| pre-fix run (commit 3dab2855) | **47/47 and 45/45 WorkerTimeoutError (20 s)**: multi 24 h_ss + 23 h_ts, coll 9 in each of 5 (form,mod) groups. Not only h_ts; the checkpoint README said "most h_ts cells". | `git show 3dab2855:…/mm2_multi.log`, `mm2_coll.log`, `res_mm2_*.json` |
| fix auditable? | **No.** `gen_mma2.py`, `gen_mma.py`, `sw_mm2.py`, `mm2.cu`, `sweep.py`, `cfglib.py` and `tc5_mm2.patches.json` (patch_id 6, sha c8fea136…) have identical blobs in 3dab2855 and a316e096, and nothing under `tools/` changed. No differing (pre-fix) code version is committed. Whether the timeouts came from code at all is NOT-DETERMINED. | `git rev-parse <commit>:<path>`, `git diff --stat` |
| v0 | all 92 cells give 1186209792 = 23056.0f = (1 clear + 3·30·16) × 16. Exact, but it checks only the MMA count (see the caveats below). | both JSONs |
| per-SM spread | `cy_per_mma_SM_rng` min = max = median in all 92 cells, so the 148 CTAs are identical. smid is not recorded. | both JSONs |

### Q1: Does throughput change with the number of issuing warps?
**No.** In all 18 (form, M, N) groups, `cy_per_mma_SM` is identical for ni = 1/2/4, and `cy_per_mma_warp` = ni × `cy_per_mma_SM` exactly in 47/47 cells. Source: `res_mm2_multi.json`.

| form | M | N | law | ni=1 SM/warp | ni=2 SM/warp | ni=4 SM/warp | MAC/cy (% of 4096) |
|---|---|---|---|---|---|---|---|
| h_ss | 128 | 16 | 39 | 39/39 | 39/78 | 39/156 | 840 (20.5) |
| h_ss | 128 | 32 | 40 | 40/40 | 40/80 | 40/160 | 1638 (40.0) |
| h_ss | 128 | 64 | 48 | 48/48 | 48/96 | 48/192 | 2731 (66.7) |
| h_ss | 128 | 128 | 64 | 64/64 | 64/128 | — | 4096 (100) |
| h_ss | 128 | 256 | 128 | 128/128 | — | — | 4096 (100) |
| h_ss | 64 | 16 | 23 | 23/23 | 23/46 | 23/92 | 712 (17.4) |
| h_ss | 64 | 32 | 24 | 24/24 | 24/48 | 24/96 | 1365 (33.3) |
| h_ss | 64 | 64 | 32 | 32/32 | 32/64 | 32/128 | 2048 (50) |
| h_ss | 64 | 128 | 64 | 64/64 | 64/128 | — | 2048 (50) |
| h_ss | 64 | 256 | 128 | 128/128 | — | — | 2048 (50) |
| h_ts | 128 | 8 | 8 | 8/8 | 8/16 | 8/32 | 2048 (50) |
| h_ts | 128 | 16 | 9 | 9/9 | 9/18 | 9/36 | 3641 (88.9) |
| h_ts | 128 | 32 | 16 | 16/16 | 16/32 | 16/64 | 4096 (100) |
| h_ts | 128 | 64 | 32 | 32/32 | 32/64 | 32/128 | 4096 (100) |
| h_ts | 128 | 128 | 64 | 64/64 | 64/128 | — | 4096 (100) |
| h_ts | 64 | 8 | 8 | 8/8 | 8/16 | 8/32 | 1024 (25) |
| h_ts | 64 | 16 | 9 | 9/9 | 9/18 | 9/36 | 1820 (44.4) |
| h_ts | 64 | 64 | 32 | 32/32 | 32/64 | 32/128 | 2048 (50) |

The 4096 MAC/cy peak is 128·256·16/128, taken from h_ss M128 N256 in the same file.

**Reading:** the tensor pipe behaves as one shared per-SM resource.
- The SS floors (23/39) and the TS floors (8/9) do not shrink with 2 or 4 issuers, so they are per-SM limits, not per-issuing-warp limits.
- All warps used byte-identical A/B descriptors. So the data also show that there is no implicit cross-warp operand reuse without the REUSE flags.
- The median warp slope is exactly ni × the SM rate, so more than half of the warps finish at the end of the run. This is consistent with interleaved issue. It is equally consistent with each commit arriving only after every earlier MMA in the shared pipe, whichever warp issued it.
- Per-warp fairness and queue structure are NOT-DETERMINED. Only medians are stored, there is no raw_mm2 file, and the per-warp issue times (t1−t0) are written on the device but never saved.

Coverage gaps:
- ni=4 was never run at N ≥ 128, and N=256 was run only at ni=1, because of the 256-column D budget.
- No WS form and no scaled kinds were run multi-issuer.

### Q2: Do the collector modifiers change throughput?
Source: `res_mm2_coll.json`.

**SS (h_ss)**
| M | N | SS law | TS law | plain | akeep | alast | akeep speed-up (plain−akeep cy) |
|---|---|---|---|---|---|---|---|
| 128 | 8 | 39 | 8 | 39 | **8** | 39 | 4.875× (31) |
| 128 | 16 | 39 | 9 | 39 | **9** | 39 | 4.333× (30) |
| 128 | 32 | 40 | 16 | 40 | **16** | 40 | 2.5× (24) |
| 128 | 64 | 48 | 32 | 48 | **32** | 48 | 1.5× (16) |
| 128 | 128 | 64 | 64 | 64 | 64 | 64 | 1.0× (0) |
| 64 | 8 | 23 | 8 | 23 | **8** | 23 | 2.875× (15) |
| 64 | 16 | 23 | 9 | 23 | **9** | 23 | 2.556× (14) |
| 64 | 32 | 24 | 16 | 24 | **16** | 24 | 1.5× (8) |
| 64 | 64 | 32 | 32 | 32 | 32 | 32 | 1.0× (0) |

- **akeep matches the TS law 8/9/N/2 in 9/9 cells.** It also equals the measured bf16 TS cy in `res_fmt_ts.json` for every shape. With A served from the collector, SS costs exactly what TS costs.
- **alast = plain in 9/9 cells.** A_REUSE gives no slope gain when the preceding MMA did not set A_KEEP. The first ladder MMA follows the .A_KEEP clear, but any effect there would show only in the intercept, which is discarded.
- The README SS law can be written as max(7+M/4, M/4+N/4, N/2), which is an exact identity for M ∈ {64,128}. M/4 and N/4 would be the A and B tile bytes at 128 B/cy; that is an inference. Simply deleting the M/4 terms does **not** reproduce the akeep data: it gives max(7, N/4, N/2) = 7/8 at N=8/16, but the measurements are 8/9. A_KEEP replaces the SS law by the TS law, floors 8/9 included.

**WS (hws_ss)**
| M | N | WS law | plain | bkeep | Δ cy | speed-up | candidate max(7+M/4, M·N/256) | bkeep MAC/cy % |
|---|---|---|---|---|---|---|---|---|
| 32 | 64 | 28 | 28 | **15** | 13 | 1.867× | 15 hit | 53 |
| 32 | 128 | 44 | 44 | **18** | 26 | 2.444× | 16 **MISS (+2)** | 89 |
| 32 | 256 | 76 | 76 | **32** | 44 | 2.375× | 32 hit | 100 |
| 64 | 64 | 32 | 32 | **23** | 9 | 1.391× | 23 hit | 70 |
| 64 | 128 | 48 | 48 | **32** | 16 | 1.5× | 32 hit | 100 |
| 64 | 256 | 80 | 80 | **64** | 16 | 1.25× | 64 hit | 100 |
| 128 | 64 | 48 | 48 | **39** | 9 | 1.231× | 39 hit | 82 |
| 128 | 128 | 74 | 74 | **64** | 10 | 1.156× | 64 hit | 100 |
| 128 | 256 | 138 | 138 | **128** | 10 | 1.078× | 128 hit | 100 |

- B_KEEP speeds up all 9 WS cells, by 1.08× to 2.44×.
- With B_KEEP, WS reaches the full 4096 MAC/cy at M32 N256, M64 N128/256 and M128 N128/256. Plain SS and TS at M=64 are capped at 2048.
- The candidate law fits 8/9 cells. It is my fit, not a README law. Its 7+M/4 term equals the SS plain floors (23 at M64, 39 at M128): WS+B_KEEP at N64 lands exactly on those floors.

### Law hits and misses by name
**README-law HITS (76/92)**
- multi, all 47:
  - h_ss: M128 N16/32/64 at ni 1/2/4; M128 N128 at ni 1/2; M128 N256 at ni 1; M64 N16/32/64 at ni 1/2/4; M64 N128 at ni 1/2; M64 N256 at ni 1.
  - h_ts: M128 N8/16/32/64 at ni 1/2/4; M128 N128 at ni 1/2; M64 N8/16/64 at ni 1/2/4.
- coll, 29:
  - h_ss plain: all 9.
  - h_ss alast: all 9.
  - hws_ss plain: all 9.
  - h_ss akeep: M128N128 and M64N64, where the SS and TS laws coincide on the N/2 term.

**MISSES (16/92), all faster than the law and none slower**
- coll:h_ss:akeep (law → measured): M128N8 (39 → 8), M128N16 (39 → 9), M128N32 (40 → 16), M128N64 (48 → 32), M64N8 (23 → 8), M64N16 (23 → 9), M64N32 (24 → 16). All 7 hit the TS law.
- coll:hws_ss:bkeep (law → measured): M32N64 (28 → 15), M32N128 (44 → 18), M32N256 (76 → 32), M64N64 (32 → 23), M64N128 (48 → 32), M64N256 (80 → 64), M128N64 (48 → 39), M128N128 (74 → 64), M128N256 (138 → 128).

**Cross-harness check:** multi ni=1 and coll plain agree on the 7 shared shapes. Both also equal the single-issuer bf16 `cy` in `res_bf16_ss.json` and `res_fmt_{ss,ts,ws}.json` for all 29 distinct shapes.

Caveat on those reference cells: some carry value-gate bad=18944 = 148·128:
- `res_bf16_ss.json`: all 32 M=64 cells.
- `res_fmt_ws.json`: hws_ss M32 N64/128/256 and M64 N128/256, and hws_ts M32 N64/128 and M64 N64/128. hws_ts M128 has bad=0.

This is probably an artifact of an unmasked gate, not a wrong result:
- `sw_bf16.py` builds cfg without `half_lanes`, whereas `kinds.cell` sets `half_lanes=(M==64 and not ws)`. The WS cells never mask.
- 18944 = 148 CTAs × 64 threads (lanes 16–31 of 4 warps) × 2 checks. That is the count expected if lanes holding no D rows fail both checks.
- The v0 of those cells is correct: 23120 = 1445·16.
- The per-lane dumps are only blob references in `raw_bf16_ss.json`, so this cannot be confirmed here. Rerunning `sw_bf16` with half_lanes for M=64 would settle it.

### Not determined from this data
- **What alast actually reads (stale collector or a refetch).** A=B=1.0 makes v0 blind to it.
- **Whether the A_KEEP collector survives commit, mbarrier wait and `__syncthreads` between blocks.** That would show only in the intercept, and the intercept is not stored.
- **Per-warp fairness, issue backpressure and queue ordering.** Only medians of done slopes are stored, and the issue times are not saved.
- **Correctness of warps 1–3's D in multi.** v0 is warp 0 only. The discarded device dumps for warps 1–3 read lane 32w at column 0, which is warp 0's D, not their own columns w·N.
- **Collector modifiers on TS, on non-WS B_KEEP, on WS A_KEEP, with BUFFER1/2, and on q/i/o kinds.** None of these were run.
- **The M32 bkeep law.** Only 3 points exist, and one of them misses the candidate law.
- **Root cause of the pre-fix timeouts.** No differing code version is committed.