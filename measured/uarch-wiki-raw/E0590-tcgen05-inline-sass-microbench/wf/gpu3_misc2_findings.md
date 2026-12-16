## x_misc2 (B200, sm_100a): what was measured

Directory: `$SP/tc5/x_misc2/` (`$SP=<scratch>`). All paths below are relative to it.

- **Verdicts:** `verdicts.json` holds 48 entries: 41 CONFIRMED, 2 REFUTED, 5 NOT-EVALUATED. Each entry has claim, file and cell.
- **Index:** `results_log.json` maps every experiment to its script, generator, artifact, raw batch, result and log.
- **Raw batches:** every `run_batch` return is saved under `raw/raw_*.json`, with outputs inlined. All 12 files have `results`.
- **Per-rung data:** throughput results store `ladder_mma` with `rung_done_med` (or `rung_ymax_med` / `rung_done_med_per_warp`).
- **Timing and scope:** wall clock was 18:55–19:31 UTC. Every cell ran on 148 SMs, except lat4, which used 74 CTAs × 64 dithers × 3 quadrants. Every trap below is `CUDA_ERROR_ILLEGAL_INSTRUCTION (715)` in a one-cell item with a 4–6 s timeout. Nothing hung.

### (2) WS law, legality and TS N-step-8 sweep (cfg-only on the existing `tc5_mma_all` patch 3)
Sources: `res_item2.json` (raw `raw/raw_item2_{0,35,70,105}.json`) and `res_item2b.json`.

- **Legal .ws N is only 64, 128 and 256.**
  - hws_ss bf16 with N ∈ {72, 80, 112, 144, 192, 224} traps at M=32, 64 and 128 (18/18 cells, grp `ws_N`).
  - hws_ts M128 N=80 and N=192 trap (grp `hws_ts_N`).
  - So the WS M=128 table 48/74/138 (grp `ws_ref`, rung_done_med e.g. N64 [1624, 3160, 6232, 12376]) is the complete law.
- **A dense M=32 bkeep N sweep is impossible.** M=32 has only the three legal points, so the 15/18/32 values are the whole domain.
- **qws_ss e4m3 and iws_ss s8 at N ∈ {16, 32, 96} trap** at M=32/64/128 (18/18, grp `ws_kind_N`).
- **hws_ts N=256 runs** at 76 / 76 / 138 cy for M32 / M64 / M128, with single_done 136 / 136 / 198 (grp `hws_ts_256`).
  - This is an out-of-sample hit for the ana_revalidate WS law max(12+N/4, (M+N)/4 [A in smem only], N/2+10 [M=128 only]).
  - The README row "WS M64 = 16+N/4" mispredicts it (80 vs 76).
- **qws_ts and iws_ts exist** (artifact tc5x_misc2_3, `res_b3.json`).
  - cy/MMA equals hws_ts: 28/44/76 at M32 and M64, 42/74/138 at M128 (18/18, bad 0, resid 0).
  - M128 N32 traps for both.
  - single_done: qws_ts 70+N/4 (M32/M64) and 68+N/2 (M128); iws_ts 77+N/4 and 75+N/2.
- **Block-scaled TS at M=64 traps** for mxf8, mxf4 and nvf4 at N=16/64/256 (9/9, grp `bs_ts_M64`).
- **TS throughput, N = 8..256 in steps of 8:** 8 cy at N=8, 9 at N=16, N/2 otherwise, including N%16==8 (N=24 → 12, N=40 → 20).
  - This holds for bf16 M128 (32/32 cells), bf16 M64 (32/32), e4m3 M128 (32/32) and s8 M128 (all 18 legal).
  - nvf4 follows max(12, N/2) (32/32).
- **TS single_done:**

| kind | law |
|---|---|
| bf16 (M64 = M128) | 78 for N ≤ 24, else 70 + N/2 |
| e4m3 | 77 for N ≤ 24, else 69 + N/2 |
| s8 | 84 for N ≤ 24, else 75 + N/2 |
| nvf4 | 77 for N ≤ 16; 72 + N/2 for 24 ≤ N ≤ 128; 74 + N/2 for N ≥ 136 |

  - **REFUTED:** ana_latency's rule "N rounded down to a multiple of 16". It misses 28/28 cells; for example bf16 N=40 gives 90, not 86.
- **New trap: kind::i8 with N%16==8 and N ≥ 40.**
  - s8 and u8 trap in every form tested: i_ts M128 at N = 40..248 (14/14), i_ss M128 at N = 40/56/72/248, i_ss M64, i_ts M64 and u8 SS/TS.
  - N=8 and N=24 are legal.
  - Every other kind is legal at N=56/72/248 and passes the gate: bf16, e4m3, nvf4 and mxf8 SS, and mxf8 and tf32 TS.
  - SS M128 at those N fits max(39, 32+N/4, N/2) in 9/9 cells (N56 → 46, N72 → 50).

### (1) MMA completion latency
**Explaining the i_ss +6.** This is CONFIRMED as a scheduling artifact.
- In the patched `tc5_mm2` cubin (`dis/tc5_mm2_lat_dis.json`, rows 541–547), the CS2R t0 right before the MMA has stall S15 in lat_i_ss and S9 in lat_h_ss.
- The cause is that KernelScope keeps 32 cy between the idesc R2UR and UTCIMMA, but only 16 cy before UTCHMMA. So t0 is read 6 cy earlier.
- The summed stalls (CS2R + MMA) of 11 / 17 / 9 / 9 / 9 explain every old offset: i_ss +6, and q/qs/o4/h_ts −2.
- In the new probes, the measured t0→tm equals the summed stall bits for all 14 forms (`res_lat2.json` tm against `an_lat2.json`).
- With equal stalls (lat4, S1/S1 for every form), i_ss gives the same column times as h_ss, and its commit completion is 1 cy earlier (221 vs 222).

**Probe v1 (gen_lat2) is REFUTED.** Its dither block cost at least 170 cy, so polls == 1 in 117/119 cells. It gives only upper bounds: everything is visible by 177–200 cy after t0 (`res_lat2.json`).

**Probe v3 (gen_lat3) never ran.** Every build was refused with `live_out_def_in_region UMOV UR12,URZ` (`build_5_try*`).

**Probe v4 (gen_lat4, artifact tc5x_misc2_7) is the result.**
- Method:
  - Warps 1–3 each poll their own lane quadrant from before the MMA, with a clock read per LDTM.
  - Warp 0 issues the MMA after a 0–63-NOP dither sled.
- Analysis (`an_lat4b.py`): t0 frame, where t0 is the CS2R immediately before the MMA and the MMA issues 1 cy later; only samples with tm−t0 == 2 are kept.
- All 119 intervals are consistent (`an_lat4b.json`). V is the issue time of the first LDTM that saw the new value.
- Column law V(c) = a + c/2, i.e. two columns per cycle:
  - **SS M128, bf16/s8/e4m3:** a ∈ (41, 42]. The slope is in [0.496, 0.509] over 10 columns of h_ss N256. Measured intervals: c0 (32,44], c16 (49,50], c32 (57,58], c64 (73,74], c96 (89,90], c160 (121,123], c192 (137,139], c224 (153,155], c255 (160,172].
  - **SS M128, block-scaled:** a ∈ (42, 43].
  - **SS M64:** a ∈ (25, 26].
  - **TS bf16/e4m3, M64 = M128:** a ∈ (9.5, 10]; i_ts (9, 9.5].
  - **TS block-scaled:** a ∈ (12.5, 13] at N64 and (14, 15] at N256.
  - **.ws M64:** SS a ∈ (27, 28] and TS (11, 12], slope 0.5 over the N/2 TMEM columns.
  - **.ws M128:** the same as dense M128.
  - **.ws M32:** about 1 TMEM column per cycle, and not one line. hws_ss N256: c0 (23,24], c32 (55,56], c63 (82,84].
- Writeback is progressive: column 0 is visible about N/2 cy before the last column.
- The commit-observed completion t2−t0 trails the last column's visibility by about 50 cy:

| cell | t2−t0 | V(last col) |
|---|---|---|
| SS M128 N256 | 222 | 171.5 |
| SS M64 N256 | 206 | 153.5 |
| TS N256 | 190 | 137.5 |
| .ws M64 SS N256 | 144 | 91 |

- NOT-EVALUATED: the LDTM issue→sample offset, i.e. the true TMEM-write time.

### (3) Collector sharing
- **TS with A_KEEP / A_REUSE / A_REUSE.A_KEEP** (tc5x_misc2_4, `res_b4.json`; bits checked in `dis/tc5x_misc2_4_dis.json`):
  - The assembler accepts it and it runs.
  - cy is identical to plain TS at all 8 shapes (8/9/16/32/64; M64 8/9/32). The A collector gives TS nothing.
  - With 2 or 4 issuers, per-SM cy is unchanged.
- **The A collector is per SM, across warps** (tc5x_misc2_2, `res_cs.json`, kernel cs_kk).
  - With 2 or 4 warps issuing A_KEEP fill + .A_REUSE.A_KEEP at the same time, per-SM cy falls back to the PLAIN SS law: 39 / 48 / 64 at N = 16 / 64 / 128 (10/10 cells).
  - This happens for identical A as well as for distinct A.
  - A single issuer keeps the A_KEEP rate: 9 and 32. Example rungs at N16: 1 issuer [390, 678, 1254, 2406]; 2 issuers [2571, 5067, 10059, 20043].
  - With a distinct A per warp (values 1–4), every warp's D is exact. Another warp's collector contents are never consumed.
- **The B collector (.ws BUFFER0) behaves the same way:** 2 or 4 issuers give plain WS cy (48 / 74 at M128 N64/128; 28 / 76 at M32 N64/256; 12/12 cells), and values are exact.
- **The collector is also per SM across CTAs** (tc5x_misc2_8, `res_two_ak.json`).
  - Two co-resident CTAs both using A_KEEP give 42.25 / 40.08 / 48.17 per SM at M128 N16/32/64, and 23.13 at M64 N16.
  - One CTA per SM gives 9 / 16 / 32 / 9.
  - On the last rung (M128 N16), 512 MMAs per SM take 20038 cy, i.e. 39.1 cy.
- **Predication substitute for mixed roles** (tc5x_misc2_6, `res_pred.json`, `res_pred2.json`):
  - A guard-false `@!UP` MMA does not execute: D counts are exact in 41/41 cells.
  - It does cost time. An active+off pair costs 43+N/2 at M128 (51 / 75 / 107) and 21+N/4 for WS M32 (37 / 85). That is the same whether the active MMA is plain or KEEP.
  - Per-warp values are exact in all mixed-role cells, but their throughput is confounded.
- **NOT-EVALUATED:** whether a *plain* MMA from another warp is what evicts the collector. The per-warp if/else kernels were refused with `multi_entry_region` (`build_2_try3_bp_refused.log`, `build_2_try4_bbw_refused.log`).

### (4) Two CTAs per SM (tc5x_misc2_2, `res_two.json`)
- 296 CTAs ran with 256-column allocs (relinquished): 2 on each of the 148 SMs, TMEM bases 0 and 256, windows overlapping on 148/148 SMs, and 0 rendezvous timeouts.
- The tensor pipe is shared. Per-CTA slope doubles and the per-SM rate is unchanged:

| form | 1 CTA/SM | 2 CTAs/SM, per SM |
|---|---|---|
| SS M128 N16 / 64 / 128 / 256 | 39 / 48 / 64 / 128 | 39.007 / 47.998 / 64.003 / 128.001 |
| SS M64 N64 / 256 | 32 / 128 | 32.049 / 127.995 |
| TS N16 / 64 / 128 | 9 / 32 / 64 | 9.196 / 32.168 / 64.004 |

- The TS N16 excess comes from the 32-MMA rung, which did not overlap: 355 cy in both configurations. On the 256-MMA rung, 4573 vs 2371 cy.

### (5) UTCBAR
Not re-run; it is settled by x_alloc (`wf/gpu_alloc_reviewed.md` §5 and §7):
- issue cost 2 cy;
- arrival at t0 + T1 + (k−1)·MMA_cy for k = 1..64;
- .MULTICAST in a cluster: local arrival 122 cy.

These are marked NOT-EVALUATED (skipped) in `verdicts.json`.

### Harness notes for others
- inline_sass refuses per-warp if/else SASS blocks with `multi_entry_region`, and refuses a predicated STS after ISETP in the scaffold with REFUSED_SCHED.
- `UMOV URx, URZ` in the binder-spill code was flagged live when the code after the block had predicated R2UR/STG stores. Making the stores unpredicated fixed it (`build_7_try2` → patched).
- A constant `meta` binder triggered it too.
- Use `#pragma unroll 1` with a literal stride in arena fill loops. Otherwise ptxas emits a runtime divide `CALL.REL.NOINC`, which is refused.