# E0580 checked against prior tcgen05 knowledge (B200, sm_100a)

**Sources.**
- The digest and the wiki page: `prior/digest.md` and `wiki/tcgen05-and-hmma-b200.md`.
- Every README under `wiki/experiments/*/` that matches UTC*/LDTM/STTM/tcgen05. There are 22 prior records:
  - E0035, E0038, E0089, E0289, E0389, E0390, E0391, E0523, E0534, E0536, E0538;
  - E0539, E0542, E0544, E0548, E0549, E0551, E0552, E0553, E0554, E0572, E0576.
- Spot checks:
  - E0544 `outputs/cmt.json`, `outputs/disasm/tcg_cmt_1.head.txt` and `inputs/patch_lat5.py`;
  - E0572 `outputs/pairs_report.md`;
  - E0576 `outputs/tables.md`.

E0580 paths are relative to the record. **The record state is commit 6452bd15 (README "Checkpoint 2").**

| verdict | meaning |
|---|---|
| CONFIRMED | Within the prior's tolerance, or within 0.2 cy on a slope. |
| REFINED | Same law or sign, but a different number or scope. |
| REFUTED | E0580 contradicts the claim. |
| NOT-EVALUATED | No E0580 cell bears on it. |

**Measurement scope.** Every MMA cell runs on 148 SMs (cg2: 74 clusters). `cy_min = cy_max` everywhere except the cg2 cells listed in §9.

**The headline caveat.** Several cells did not pass a value gate. Each row says when its cell was not gated.

## 1. MMA throughput, cta_group::1, SS

| # | prior claim | source | E0580 evidence | verdict |
|---|---|---|---|---|
| 1 | `cy = max(F_M, (M+N)/4, N/2)` with F64 = 23 and F128 = 39 ("a fit to eight points, not a law") | [A:E0539]; wiki §1 rule 6 | 190/190 non-error SS cells in `gen/res_bf16_ss.json` and `gen/res_fmt_ss.json` match to 0.0 cy. The middle term binds at M64 N32–56 and M128 **N32–112**. | CONFIRMED (190 cells, 13 kinds) |
| 2 | bf16 M64 N16/32/64/128 = 23/24/32/64; M128 = 39/40/48/64 | [A:E0539]; wiki §3 | Same values in `gen/res_bf16_ss.json`. Its M64 rows are ungated (bad = 18944). The same M64 timings are gated through f16/tf32/e4m3/s8/u8 in `gen/res_fmt_ss.json` (bad = 0). | CONFIRMED |
| 3 | Cost does not depend on kind (spread ≤ 0.38) | [A:E0544]; wiki §1 rule 4, §5 | Spread is 0.000 at all **21 (M,N) points that have 2 or more kinds**. There are 51 points in all; 30 are bf16-only. The kinds are f16, bf16, tf32, e4m3, e5m2, e2m3, e3m2, e2m1, s8, u8, mxf8, mxf4 and nvf4; the fp6/fp4 f8f6f4 cells are ungated. | CONFIRMED, tighter |
| 4 | E0544 table values | [A:E0544] | Integers; every cell within 0.1875 of the law. The `fmt_rate.json` bf16 mismatch (digest #3) is bounded to ≤ 0.18 but not resolved. | CONFIRMED |
| 5 | Block scale factors are free in SS | [A:E0544] | qs/o2/o4 = q/h at every shared N | CONFIRMED |
| 6 | Floors of 46.08 / 47.31 / 55.75 and "~46 cy" | [A:E0391], [A:E0536], [A:E0538], [C:R5] | Address-free floors are 23 and 39 | REFUTED as a hardware cost |
| 7 | 2 accumulator columns/cy | [A:E0391] | N/2 binds from N ≥ 64 (M64) and N ≥ 128 (M128) | CONFIRMED |
| 8 | 4096 MAC/SM/cy at M128 N ≥ 128 | [A:E0539] | M128 N128 = 64 cy | CONFIRMED |
| 9 | bf16 N16 goes to HMMA; tcgen05 from N32 | [A:E0539] | SS M128 N16/N24 = 840/1260; M64 N16/N24 = 712/1069. TS or A_KEEP at N16 = 9 cy, i.e. 3641. | REFINED (crossover between N16 and N24) |
| 10 | Crossover N ≈ 24 (M128), N ≈ 47 (M64) | [A:E0534] | M64: 712 at N16, 1069 at N24 | M64 REFUTED; M128 REFINED |
| 11 | R5 M128 f16 and mxf4nvf4 cells | [C:R5] | R5 sits +0.50–0.72 above at N ≥ 64 and +7.31–8.49 above at N ≤ 32 | REFINED |
| 12 | mxf4nvf4 M128 N8 is legal | [C:R5] | o4_ss = 39 cy, o4_ts = 12 cy, v0 = 92480 exact | CONFIRMED |
| 13 | A second CTA gives +22%; floor = SM or issuing thread | [C:R5]; digest #10 | 1/2/4 issuers: per-SM rate is 40.0 / 23.0 / 8.0, unchanged (`gen/res_mm2_multi.json`). R5's 2-CTA per-SM 38.9 is 1.1 below 40.0; why is NOT-DETERMINED. | REFINED |
| 14 | A dependent chain costs the same as independent streams | [A:E0544] | One D vs 2–4 separate D regions (dstride = N): same rate | CONFIRMED |
| 15 | D→D bound ≤ 55.75 / 46.08 / 23 / 19 | [A:E0538], [A:E0539], [A:E0542] | h_ts N8 chain into one D at 8.0 cy (an issue interval, not a latency) | REFINED (≤ 8) |

## 2. TS, WS and collector modifiers

| # | prior claim | source | E0580 evidence | verdict |
|---|---|---|---|---|
| 16 | TS = `max(floor, N/2)`, floor 8.93 / 9.07 | [A:E0548] | 95/100 hits. The 5 misses are bf16/e4m3/s8/tf32 M64 N8 and bf16 M128 N8, all at 8.0. The piecewise law (N8 → 8, N16 → 9, else N/2) misses 0/100. | REFINED |
| 17 | TS table | [A:E0548] | 9/16/32/64; 9/16; 12/16; 12/16 (Δ ≤ 0.19) | CONFIRMED |
| 18 | Scaled TS costs a flat ~3 cy | [A:E0548] | Floor is 12 for N ≤ 24 (+4/+3/0 over unscaled); 0 for N ≥ 32 | REFINED |
| 19 | TS = 4.37× SS at bf16 M128 N16 | [A:E0548] | 39/9 = 4.33× | CONFIRMED |
| 20 | NVFP4 reaches 16384 at N32 | [A:E0548] | o4_ts N32 = 16 cy | CONFIRMED |
| 21 | The narrow-N SS floor is the A fetch | [A:E0548] | A_KEEP SS = 8/9/16 = TS; A_LAST = plain (`gen/res_mm2_coll.json`) | CONFIRMED |
| 22 | TS N must be a multiple of 16 at M128 | wiki §3b | h_ts/o4_ts M128 N8/N24 bad = 0; SS M128 N8/24/40 bad = 0 | REFUTED on silicon |
| 23 | `.ws` N ≥ 64 | [A:E0549] | N16/32/96 give 715; N64/128/256 run. Sparse `.ws` N256 also traps (`gen/res_sp_wsiso.json`). | CONFIRMED + REFINED |
| 24 | `.ws` TS 27.72 / 44.47 / 42.0 / 73.28; sign flips with M | [A:E0549] | `hws_ts` 28/44/42/74 (Δ ≤ 0.72); ratios 0.875 / 0.69 / 1.31 / 1.16. **The M64 cells (28/44) are ungated (bad = 18944).** | CONFIRMED (M64 ungated) |

## 3. cta_group::2

| # | prior claim | source | E0580 evidence (`gen/res_cg2.json`; no value gate) | verdict |
|---|---|---|---|---|
| 25 | c1/c4 cells | [A:E0542] | 19/21/25/32 and 39/39/43/64; Δ ≤ 0.23 (c1), ≤ 0.31 (c4) | CONFIRMED |
| 26 | "rows = rows one CTA holds"; erratum: not general | [A:E0542] | Holds at M256 N16/32. Misses at M256 N48/64/96 (41/43/49.33 measured against 44/48/56). Misses at M128 (19/21/25/32 measured against **23/24/32/64**). | CONFIRMED (erratum) |
| 27 | Gain at 64 rows/CTA is 1.13–1.99× | [A:E0542] erratum | 1.21 / 1.14 / 1.28 / 2.00 | CONFIRMED |
| 28 | M ∈ {128, 256}; N a multiple of 16 | [A:E0542] | N8, N24 and M64 give 715; N48/N96 run | CONFIRMED (SS) |
| 29 | cg2 TS table | [A:E0548] | 14/18/32/64 and 16/32/64/128 (Δ ≤ 0.68) | CONFIRMED |
| 30 | cg2 TS never beats cg1 per SM | [A:E0548] | True against the best cg1 at the same N (16384 = 16384; 2731 < 3641). At matched 64 rows/CTA, cg2 M128 TS beats cg1 M64 TS by 1.14–2.0× (N32–128). | CONFIRMED (scope: best cg1) |
| 31 | cg2 TS N ≥ 32, a multiple of 32 | [A:E0548] | N16 runs (M128 13, M256 12); N48/96 run. Accumulation rebuilt as (index+1)·1456·K for 128/128 cells, with an N/2-column layout at cg2 M128. | REFUTED |

## 4. Latency and commit

| # | prior claim | source | E0580 evidence | verdict |
|---|---|---|---|---|
| 32 | SS ≈ 113 + N/2 (M128) | [A:E0544] | `single_done` = **104 + N/2** (M128) and **88 + N/2** (M64) in current `gen/res_bf16_ss.json` and in `gen/res_fmt_ss.json` h_ss. `gen/run1/res_bf16_ss.json` reads 105/89: a 1-cy run-to-run shift in all 48 cells. Kind offsets at M128: e4m3 101, mx* 102, s8 107. | REFINED (slope confirmed; intercept 9 lower) |
| 33 | SS latency is flat in M | [A:E0544], [A:E0549] | 16 cy apart (88 vs 104) | REFUTED |
| 34 | TS 81 + N/2; NVFP4 +3; TS 32 shorter than SS | [A:E0549] | bf16 TS = 70 + N/2 (N ≥ 32), flat 78 (N ≤ 24). nvf4 − bf16 = −1/+6/+2/+4. **SS − TS = 34 (M128), 18 (M64).** | REFINED |
| 35 | Column 0 visible in (109, 150] | [A:E0544] | First visible 157–160 at 3 polls (s8 165–166). Quantum ~52 cy (106/158/210/262 at 2/3/4/5 polls). Bracket ≈ (106, 159]. | CONFIRMED (not sharper) |
| 36 | `tcgen05.ld` does not wait for an MMA | [A:E0038], [A:E0544] | polls ≥ 2 in every cell | CONFIRMED |
| 37 | A commit arrives 32 times per warp | [A:E0038] law 3 | Whole-warp UTCBAR completes a count-1 barrier: mode 0 → 57 cy | REFUTED |
| 38 | An elected commit is free (11-cy window) | [A:E0544] | Only arrival time was measured | NOT-EVALUATED |
| 39 | Back-to-back UTCBARs both arrive (`cmt.json`) | [A:E0544] | See below. | NOT-DETERMINED (instrument confounded; data leans toward CONFIRMED) |
| 40 | Cold MMA + commit + wait ≈ 1612 cy | [A:E0038], [A:E0391] | Single MMA: 92–232 cy (`gen/res_bf16_ss.json`). Mode 4 = 139. | REFUTED (envelope) |
| 41 | MMA issue costs 21 cy | [A:E0544] | Not in the summaries; recoverable from the inlined `raw_*.json` (R[48..55]) | NOT-EVALUATED |

**Row 39 detail.**
- The README dedup rule is contradicted by modes 8/9/14 (185/184/104) and by E0544, where cnt = 32 means 33 commits after one MMA complete a count-33 barrier.
- Modes 5/11 (the second wait returns 47 cy after a new MMA + commit) rule out parity in bit 0.
- Read with parity in bit 31, every cbt hang is explained by an extra arrival.
- Mode 1 and mode 2 come only from `gen/cbt_result.json`, whose mode mapping is unknown.

## 5. TMEM traffic

| # | prior claim | source | E0580 evidence | verdict |
|---|---|---|---|---|
| 42 | `tcgen05.ld` round trip ~142–150 | [A:E0038], [A:E0390] | LDTM x1 + dependent IADD3 = 19 cy (nw 4, p10/p90 19/19); 18 + num/2 up to x128 = 82 (`gen/res_tm_32x32b.json`, v2) | REFUTED |
| 43 | ld + wait::ld = 2 cy | [A:E0544] | 19 cy | REFUTED |
| 44 | STTM x8/16/32: 880/920/945 B/cy | [A:E0549] | 4/8/16 cy/op = 1024 B/cy/SM (86/90/92%) | REFINED |
| 45 | A tile into TMEM in < 5 cy | [A:E0549] | 4.0 cy | CONFIRMED |
| 46 | ld 1.75 / st 4.9 cy (single warp) | [A:E0390] | nw = 4: LD x8 7.0 cy/op per warp (585 B/cy/SM), ST 4.0. nw = 1 was not run. | NOT-EVALUATED (both, warp count differs) |
| 47 | 53 B/cy/warp | [D:wiki103] | ≥ 146 (x8 nw4), 256 (x32 nw4) | REFUTED on B200 |
| 48 | cp 128x256b ≈ 64 cy | [A:E0548] | 64.0, single 112, LBO/SBO-independent | CONFIRMED |
| 49 | A tile = 8 TMEM columns | [A:E0548] | lanes 0–127, cols 0–7 | CONFIRMED |
| 50 | 32x128b.warpx4: 512 B into 4 columns | [A:E0544] | replicated ×4, lanes 0–127, cols 0–3, 8 cy | CONFIRMED |
| 51 | M64 D in lanes 0–15 | [A:E0038], [A:E0391] | bad = 18944 = 148·4·16·2; sem2 agrees | CONFIRMED |

## 6. Legality, faults and descriptors

| # | prior claim | source | E0580 evidence | verdict |
|---|---|---|---|---|
| 52 | Invalid descriptor hangs forever | [A:E0038] law 2; wiki rule 10 | 715 for: block-scaled M64 (6); WS N16/32/96 (9); cg2 N8/24/M64 (10); idesc M ∈ {32,48,96,112,256}; N = 0; c_format 0/2/3 on bf16; saturate on bf16; i8 negate; i8 cfmt = 1; swizzle 3/5/7. Swizzle 1 gives 716. | REFUTED on B200 |
| 53 | f16 M64 N8 is invalid | [A:E0038] | 0x04020010 runs at 23 cy, bad = 0. sem2 shows version = 0 also works (M128 N64), so the version difference is an unlikely cause. | REFUTED; E0038 cause NOT-DETERMINED |
| 54 | E0038 i8 idesc 0x04020020 decodes to N8 | digest | u8 M64 N8 runs, bad = 0 | Legal shape; which of label or value was the typo is NOT-DETERMINED |
| 55 | Block-scaled needs M128 | [A:E0544] | M64 traps (715) | CONFIRMED |
| 56 | E2M1 = 1 (mxf4/nvf4) / 5 (f8f6f4) | [A:E0544] | v0 = 92480; sem3 chunk16 match | CONFIRMED |
| 57 | bit 23 = scale format | [A:E0544] | exact v0 for both settings | CONFIRMED (sf_id untested) |
| 58 | f8f6f4 enums | [D:wiki103] | chunk16 matches; e4m3/e5m2 byte 681/19 rounding mismatches | CONFIRMED |
| 59 | desc bits "must be 0b001 / 0xB0" | [C:R1] | version 0–3 and bits 48/53/56/60 all match | REFUTED as a requirement |
| 60 | bit 31 (K = 96) no-op on f8f6f4 | [D:wiki103] | ignored on bf16 only | NOT-EVALUATED for f8f6f4/fp4 |
| 61 | SS does not need K-major A | wiki §3b | MN-major correct with LBO = K-stride, SBO = MN-stride; swz128 LBO = MN-atom | CONFIRMED |
| 62 | No TS UTCOMMA | digest #7 | o2_ts/o4_ts run (already shown by E0548) | REFUTED |

## 7. Encoding

| # | prior claim | source | E0580 evidence | verdict |
|---|---|---|---|---|
| 63 | Inferred 128-bit map | digest §3 | Agrees. 7/7 sm_100a witnesses decode correctly. Bit 79 = BUFFER1 shows on UTCQMMA/UTCIMMA/UTCHMMA-TS flips; UTCOMMA bits 79–83 flip without effect. | CONFIRMED |
| 64 | bit 62: .4X vs .BLOCK16 is open | digest; K4 | bit 62 = 1 → UTCOMMA, 0 → .4X; sm_103a .BLOCK16 witnesses have bit 62 = 0 | RESOLVED on sm_100a |
| 65 | Control word layout | digest | stall 105–108, yield 109, wbar 110–112 illegal, rbar 113–115, wait 116–121 | CONFIRMED |
| 66 | Everything lowers to UTCQMMA | [D:wiki103] | kind bits are distinct | REFUTED |
| 67 | UTCBAR has MULTICAST / 2CTA forms | [A:E0542] | combo over bits {75,76,77,85}; MULTICAST outside a cluster traps (mode 15) | CONFIRMED |

## 8. UR forwarding (`gen/rl_*.json`)

| # | prior claim | source | E0580 evidence | verdict |
|---|---|---|---|---|
| 68 | UIADD3 → STTM ≥ 8–9 | K1 [sm_103a] | 8 | CONFIRMED (cross-arch) |
| 69 | uniform ALU → tensor = 9 | K1 [sm_103a] | UIADD3 → MMA 2; → STTM/UTCCP/LDTM 8 | REFINED |
| 70 | ptxas R2UR → UTC*/LDTM/STTM/UTCCP/UTCBAR ≥ 13 | [A:E0572] | silicon R2UR → MMA 6, → LDTM/STTM/UTCCP 12 | NOT-EVALUATED (different arch and quantity) |
| 71 | ≥ 32 cy R2UR → UTCIMMA | E0580 README only | 6 | REFUTED |
| 72 | Law Y | K1 | only RAW measured | NOT-EVALUATED |

## 9. Anomalies in E0580's own data

**Value gates**
- The "every cell passes a value gate" claim is false.
  - `gen/res_bf16_ss.json`: all 32 M64 rows have bad = 18944. `sw_bf16.py` omits `half_lanes`.
  - `gen/res_fmt_ss.json`: e2m3/e3m2/e2m1 have bad = 18944 (M64) / 37888 (M128). v0 = 12282.5 / 58206.4 / 23120 against 46240. The byte fills do not match sem3's chunk16 packing.
  - `gen/res_fmt_ws.json`: SS-WS M32 (all N) and M64 N128/256 are bad. TS-WS M32 **and M64 at both N64 and N128** are bad (18944). sem4 found 0/32 and 0/64 WS rows.
  - `gen/res_cg2.json` has no gate. Its `bad` = 107818 = 74 × 1457, the sum of R[60] (= nmma) over clusters. `nmma` = 1457 is off by one (1 + 16 + 1440; 1456 issued, no clear MMA), so D accumulates across the cells of an item. The rebuilt values fit all 128 successful cells.
  - Sparse: tf32 cells have bad = 9472 (M64) / 18944 (M128); e2m1 sparse is bad (`gen/res_sp_*.json`).

**Run-to-run reproducibility**
- Checkpoint 2's "every published value reproduced exactly (0 differences in … single_done …)" is false. `gen/res_bf16_ss.json` single_done, single_min and icpt are all 1 lower than in `gen/run1/res_bf16_ss.json` (48/48 cells).
- The README's 89/105 + N/2 comes from run1. Current files say 88/104.
- In run1, `res_fmt_ss` h_ss bf16 M128 already read 104 against `res_bf16_ss`'s 105.

**Per-rung data**
- Per-rung data is now committed. All MMA `res_*.json` carry `ladder_mma` [32,64,128,256], `rung_done_med`, `rung_issue_med` and `rung_done_cta0_reps`. `raw_*.json` inline zlib+b64 outputs.
- Slopes rebuilt from `rung_done_med` match `cy` in 685/685 cells.
- TMEM has no raw file. Its rates are 2-rung (4→8 ops) slopes, with the rungs stored in `res_tm_*` (`ld4`/`ld8`/`st4`/`st8`).

**Commit-rule instrument**
- `cbt.cu` passes a literal 1 as the TRYWAIT parity register. `tcmma_all.cu` and ptxas (`SHF.L.U32 R2, RZ, 0x1f, RZ`) put parity in bit 31.
- Modes 5/11 second waits = 47 cy, below the 139-cy completion.
- The dedup rule is contradicted by modes 8/9/14 and by E0544 `cmt.json`.
- The mode mapping of `gen/cbt_result.json` is unknown. It is the only source of mode 1/2 timeouts and of the mode-3 STTM value (60 cy).

**Other anomalies**
- **Latency line:** the README's "≈107 + 0.53·col" is not in `gen/res_mm2_lat.json` (158/262). The ~52-cy poll quantum cannot resolve it.
- **Cell counts:** README counts are inflated by log headers. lat 73 → 72, multi 48 → 47, coll 46 → 45 (one each); cg2 141 → 138 (three header lines; 10 deliberate traps).
- **tm_b failures:** the x1 MISALIGNED failures are 16x64b only (3 cells). The other 8 failures are 701 (registers). All x1 cells run in the v2 rerun.
- **TMEM above the 1024 B/cy ceiling:** current v2 (`gen/res_tm_32x32b_16x64b_16x128b_16x256b_16x32bx2_v2.json`) has ST 32x32b x2 nw8 1365.3 and x4 nw8 1092.3. The superseded files had 1260.3 / 1057.0 / 1040.3, plus LD 1057.0 at x4 nw16. v2 16x32bx2 B/op is overstated 2× (one half-op timed; `x_main/NOTES.md`).
- **cg2 non-integer cells:** M256 N96 = 49.33 (all 6 SS kinds) and scaled M256 N64 = 43.34. Rung-to-rung slopes are stable (49.31/49.34/49.33), so this is a 148-cy/3-MMA period, not noise. cg2 TS cells have `cy_max = cy_min + 1`.
- **LDTM ← UMOV:** NOT-DETERMINED (0x7fc0dead for d ≥ 2).
- **Accumulation model:** "exact 25-bit grid, RZ" has no committed result. sem4: RN 4609/8192, RZ 6565/8192, max 717 ulps.
- **Wording:**
  - "Issue-limited" should be tensor-unit-limited.
  - The README WS law omits TS-WS (M64 = 12 + N/4, ungated).
  - The LD latency is labelled "1 warp, unloaded" but was measured at nw = 4.

## 10. Prior claims E0580 did not test

**Pipeline and loop structure**
- `elect.sync` costs: 21 cy/MMA [A:E0539]; per-MMA election 18.17 vs 9.56 [A:E0552].
- Rotating accumulators [A:E0538].
- FFMA side-stream [A:E0536].
- Refill and pipeline laws [A:E0549]–[A:E0554]:
  - T ≈ 28/20;
  - S = 2;
  - no fence needed for STTM-staged A;
  - every thread probes;
  - commit costs 61.75 in a loop;
  - ~200-cy drain;
  - probe 15–19 cy.
- E0554 bursts fit 9.0 + 30/n, matching E0580's 9.0 TS N16 floor.

**Synchronization**
- No interlock between an MMA and a `tcgen05.cp` into A [A:E0548].
- MMA issue 21 cy; the race counts [A:E0544].

**Allocation and TMEM**
- alloc#1 / dealloc / alloc#2 / relinquish = 283/205/216/73 [A:E0390].
- SFB alignment [A:E0544].
- Cross-quadrant access [A:E0549].
- Single-warp LD/ST [A:E0390].

**Formats and modifiers**
- K = 96, `.scale_d`, `disable_output_lane`, sf_id, ASHIFT/max_shift, decompression values.
- Sparse is **measured** (`gen/res_sp_*.json`) but not yet analysed.

**Clusters and layout**
- cg2 latency; clusters wider than 2.
- TS M-major A; orientation.

**Mapping and contention**
- relinquish mapping (digest #11).
- tcgen05/HMMA tensor-port contention (E0576 G6).

## 11. Prior sm_103a (B300) numbers to re-check

| prior B300 number | source | E0580 B200 counterpart |
|---|---|---|
| Dense 46.08/45.98/63.73/127.90/128.00; f8 46.18/128.04/128.10 | [A:E0391] | bf16/e4m3 SS M64 N16 23, M128 N16 39, M128 N256 128 |
| n1/n8 1589/2135 (envelope) | [A:E0038] r2 | `single_done` 104 + N/2 (M128) / 88 + N/2 (M64) |
| alloc 295/205/216/73; ld 236→302; st 311→411 | [A:E0390] | LD x1 19 cy; x32 nw4 1024 B/cy; ST x8 nw4 4.0 |
| kind::i8 / UTCIMMA absent | [A:E0038], [A:E0576] | UTCIMMA transplant (kind bits 01); B200 s8 = h rates |
| `UTCOMMA.BLOCK16` → 715 even guarded; TS UTCOMMA refused | [A:E0576] | B200 .4X (bit 62 = 0) SS 39 / TS 12 at N16 |
| UTCQMMA_1FEA decodes kind = 00 | digest witnesses | sm_103a bit-flip of that word |
| NCU peaks 0.5 / 1 / 4 | [A:E0576] | measured MMA/TMEM rates |
| ptxas R2UR ≥ 13; LDTM → R2UR 8 | [A:E0572] | silicon 6 / 12 |
| UIADD3 → STTM ≥ 8–9; 9; Law Y; Law M | K1 | 8 / 2 / 8 |
| f8f6f4 M64 N8 64.4–65.3; M128 N256 128.12/128.20; **sparse M128 N64/128/256 66.9/96.2/160.2**; 53 B/cy/warp; bit 31; traps | [D:wiki103] | e4m3 M64 N8 23; M128 N256 128; **sparse e4m3 M128 N64/128/256 = 64/96/160 (`gen/res_sp_ss.json`; Δ 2.9/0.2/0.2)**; LD ≥ 146; 715 traps |
| E0580's own B300 items (K = 96, FP4 K = 64 latency; donor103 build failed) | E0580 README | none |

**Minimum B300 sample:**
- SS bf16 M64 N8/16/64 and M128 N16/64/256;
- TS bf16 M128 N8/16/32, plus nvf4 `.BLOCK16` TS N16;
- sparse e4m3 M128 N64/256;
- WS M32 N64, M128 N128, and N16 (expect a trap);
- cg2 M128 N16 SS and TS;
- single-MMA SS/TS N32;
- LDTM x1 latency; x32 nw4 bandwidth;
- STTM x8 nw4;
- UTCCP 128x256b;
- R2UR → UTCHMMA / STTM and UIADD3 → STTM;
- E0390 alloc costs;
- a UTCIMMA transplant;
- K = 96 fp4.
