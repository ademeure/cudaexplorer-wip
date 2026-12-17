# E0580 checked against prior tcgen05 knowledge (B200, sm_100a)

**What was read.**
- The digest and wiki page: `prior/digest.md` and `wiki/tcgen05-and-hmma-b200.md`.
- Every README under `wiki/experiments/*/` that matches UTC*/LDTM/STTM/tcgen05: E0035, E0038, E0089, E0289, E0389, E0390, E0391, E0523, E0534, E0536, E0538, E0539, E0542, E0544, E0548, E0549, E0551, E0552, E0553, E0554, E0572, E0576.
- Spot checks:
  - E0544: `outputs/cmt.json` and `outputs/disasm/tcg_cmt_1.head.txt`.
  - E0544: `inputs/patch_lat5.py`.
  - E0572: `outputs/pairs_report.md`.
  - E0576: `outputs/tables.md`.

E0580 paths are relative to the record (`gen/…`, `encoding/…`).

**Verdicts.**

| verdict | meaning |
|---|---|
| CONFIRMED | Within the prior's tolerance, or within 0.2 cy on a slope. |
| REFINED | Same law or sign, but a different number or scope. |
| REFUTED | E0580 contradicts the claim. |
| NOT-EVALUATED | No E0580 cell bears on it. |

**Measurement scope.** Every E0580 MMA cell runs on 148 SMs (cg2: 74 clusters), with `cy_min = cy_max` unless the row says otherwise.

**The headline caveat.** Several E0580 cells did not actually pass a value gate, and the per-rung data is not in the repo (§9). Each row below says when its E0580 cell was not gated.

## 1. MMA throughput, cta_group::1, SS

| # | prior claim | source | E0580 evidence | verdict |
|---|---|---|---|---|
| 1 | `cy = max(F_M, (M+N)/4, N/2)` with F64 = 23 and F128 = 39. The page calls it "a fit to eight points, not a law". | [A:E0539]; wiki §1 rule 6 | **190/190** non-error SS cells in `gen/res_bf16_ss.json` + `gen/res_fmt_ss.json` match it to 0.0 cy. The middle term binds at M64 N32–56 and M128 N40–112. | CONFIRMED (now 190 cells, 13 kinds) |
| 2 | bf16 M64 N16/32/64/128 = 23/24/32/64; M128 = 39/40/48/64 | [A:E0539]; wiki §3 | `gen/res_bf16_ss.json` gives the same values. Its M64 rows are ungated (bad = 18944, §9). | CONFIRMED |
| 3 | Cost does not depend on the kind: spread ≤ 0.38 cy | [A:E0544]; wiki §1 rule 4, §5 | Spread is **0.000** at all 51 (M,N) points, across f16, bf16, tf32, e4m3, e5m2, e2m3, e3m2, e2m1, s8, u8, mxf8, mxf4 and nvf4 (`gen/res_fmt_ss.json`) | CONFIRMED, tighter, and extended to tf32/i8/fp6 |
| 4 | E0544 table, e.g. bf16 M64 N256 127.820, fp8 M64 N32 24.180, MXFP8 M128 N64 48.188, NVFP4 47.812 | [A:E0544] | All cells are integers (128 / 24 / 48 / 48) and differ by ≤ 0.19. E0544's README-vs-`fmt_rate.json` bf16 mismatch (digest contradiction #3) is not resolved, only bounded to ≤ 0.18. | CONFIRMED |
| 5 | Block scale factors are free in SS | [A:E0544] | qs/o2/o4 equal q/h at every N (`gen/res_fmt_ss.json`) | CONFIRMED |
| 6 | Floors of 46.08 / 47.31 / 55.75 cy and "~46 cy" | [A:E0391], [A:E0536], [A:E0538], [C:R5]; rec #72/#77 | The address-free floors are 23 (M64) and 39 (M128) (`gen/res_bf16_ss.json`) | REFUTED as a hardware cost (agrees with the rec #77 retirement) |
| 7 | "2 accumulator columns/cy", i.e. N/2 | [A:E0391] | N/2 binds from N ≥ 64 (M64) and N ≥ 128 (M128) | CONFIRMED |
| 8 | 4096 MAC/SM/cy at M128 N ≥ 128, which is 4.0× HMMA | [A:E0539]; wiki §3 | M128 N128 runs at 64 cy, so 4096 | CONFIRMED (tcgen05 side only) |
| 9 | Decode rule: bf16 N = 16 goes to HMMA (840 < 1024); tcgen05 from N = 32 | [A:E0539]; wiki §3 | SS: M128 N16 → 840; N24 (legal) → 1260; M64 N24 → 1069. The SS crossover is between N16 and N24 at both M. TS or A_KEEP at N16 runs at 9 cy, giving 3641 (`gen/res_fmt_ts.json`, `gen/res_mm2_coll.json`). | REFINED |
| 10 | Extrapolated crossovers: N ≈ 24 at M128, N ≈ 47 at M64 | [A:E0534] §11 on [C:R5] | M64: 712 at N16, 1069 at N24 | M64: REFUTED (crossover is between N16 and N24). M128: REFINED. |
| 11 | R5 M128 kind::f16 N32/64/128/256 = 47.31/48.72/64.56/128.50; mxf4nvf4 N8…256 = 47.49…128.68 | [C:R5] | 40/48/64/128 and nvf4 39/39/40/48/56/64/96/128. R5 sits +0.5–0.7 above at N ≥ 64 and +7.3–8.5 above at N ≤ 32 (issue envelope). | REFINED |
| 12 | mxf4nvf4 M128 N = 8 is legal (47.49) | [C:R5] | `o4_ss nvf4 128 8` = 39 cy and `o4_ts` = 12 cy, both with v0 exact (`gen/res_fmt_ss.json`, `gen/res_fmt_ts.json`) | CONFIRMED |
| 13 | A second CTA gives +22% SM rate (77.83 cy each at N32). Digest #10: the floor is either the SM unit (R5) or the issuing thread (E0539). | [C:R5]; digest #10 | 1, 2 or 4 issuing warps leave the per-SM cy/MMA unchanged: h_ss M128 N32 40.0, M64 N16 23.0, h_ts M128 N8 8.0 (`gen/res_mm2_multi.json`). So the floors are tensor-unit limits and depend on M. R5's 2-CTA per-SM 38.9 cy is within 1.1 cy of E0580's 40.0. | REFINED (R5's +22% is recovered envelope). Why 38.9 < 40.0: NOT-DETERMINED |
| 14 | A dependent chain costs the same as independent streams | [A:E0544] | One warp on a single D gives the same per-SM rate as 2–4 warps on separate D regions (`gen/res_mm2_multi.json`) | CONFIRMED |
| 15 | D→D dependent-accumulate bound ≤ 55.75 / 46.08 / 23 / 19 cy | [A:E0538], [A:E0539], [A:E0542] | A dependent chain into one D at **8.0 cy** (`gen/res_fmt_ts.json` h_ts M128 N8) | REFINED (bound tightened to ≤ 8) |

## 2. TS, WS and collector modifiers

| # | prior claim | source | E0580 evidence | verdict |
|---|---|---|---|---|
| 16 | TS cost is `max(floor, N/2)`, floor 8.93 (bf16) / 9.07 (fp8), the same at M64 and M128 | [A:E0548]; wiki §3b | Retrodiction: **95/100 hits**. All 5 misses are N = 8 (8.0 measured against 8.93/9.07). Exact law: N8 → 8, N16 → 9, else N/2; non-scaled kind spread 0.0 (`gen/res_fmt_ts.json`). | REFINED |
| 17 | TS table: bf16 M128 8.93/15.82/31.92/63.89; fp8 9.07/16.00; MXFP8 12.11/16.06; NVFP4 11.89/15.94 | [A:E0548] | 9/16/32/64; 9/16; 12/16; 12/16. All within ≤ 0.19. | CONFIRMED |
| 18 | Block-scaled TS costs a "flat ~3 cy" extra | [A:E0548]; wiki §3b | The scaled TS floor is **12** for N ≤ 24: +4 at N8, +3 at N16, 0 at N24, 0 for N ≥ 32 | REFINED (a 12-cy floor, not a constant adder) |
| 19 | TS is 4.37× SS at bf16 M128 N16 | [A:E0548] | 39/9 = 4.33× | CONFIRMED |
| 20 | NVFP4 reaches 16384 MAC/SM/cy at N = 32 | [A:E0548] | `o4_ts` N32 = 16 cy, so 16384 | CONFIRMED |
| 21 | The narrow-N SS floor **is** the A shared-memory fetch (H1) | [A:E0548] | SS with A_KEEP: M128 N8/16/32 = 8/9/16, identical to TS. A_LAST equals plain (`gen/res_mm2_coll.json`). | CONFIRMED (independent evidence) |
| 22 | TS shape law (CUTLASS): N a multiple of 16 at M = 128 | wiki §3b | `h_ts`/`o4_ts` M128 N8 and N24 ran with bad = 0. SS M128 N8/24/40 ran for bf16, e4m3, mxf8 and nvf4 with bad = 0. | REFUTED on silicon |
| 23 | `.ws` N must be ≥ 64 (FlashMLA) | [A:E0549]; wiki §3b | N = 16, 32 and 96 give `CUDA_ERROR_ILLEGAL_INSTRUCTION` (715) at M32/64/128. N = 64/128/256 run (`gen/res_fmt_ws.json`). | CONFIRMED + REFINED (N ∈ {64, 128, 256}; 96 is illegal too) |
| 24 | `.ws` (TS) M64N64 27.72, M64N128 44.47, M128N64 42.0, M128N128 73.28. The sign of the gain flips with M. | [A:E0549]; wiki §3b | `hws_ts` gives 28/44/42/74 (Δ ≤ 0.72). Against plain TS 32/64/32/64: ratios 0.875 / 0.69 / 1.31 / 1.16. | CONFIRMED |

## 3. cta_group::2

| # | prior claim | source | E0580 evidence (`gen/res_cg2.json`) | verdict |
|---|---|---|---|---|
| 25 | c1 M128 N16/32/64/128 = 18.883/21.227/24.953/32.148; M256 = 39.000/39.156/43.070/64.000 | [A:E0542]; wiki §3 | bf16 19/21/25/32 and 39/39/43/64 (Δ ≤ 0.23; ≤ 0.31 against c4) | CONFIRMED |
| 26 | "rows = rows one CTA holds"; erratum: `(M/nCTA+N)/4` is not general | [A:E0542] + ERRATUM | M256 N16/32 = 39/39 holds. The formula misses at M256 N48/64/96 (41/43/49.33 measured, 44/48/56 predicted) and at M128 (19/21/25/32 measured, 23/24/32/48 predicted). | CONFIRMED (the erratum) |
| 27 | cg2 gain at 64 rows/CTA is 1.13–1.99× (the wiki says 1.2–2.0×) | [A:E0542] ERRATUM; wiki rule 8 | Per SM, cg2 M128 over cg1 M64 at N16/32/64/128: 1.21 / 1.14 / 1.28 / 2.00 | CONFIRMED (erratum range) |
| 28 | cg2 needs M ∈ {128, 256} and N a multiple of 16; M64 and N8 are invalid | [A:E0542]; wiki rule 9 | SS N8, N24 and M64 trap with 715. N48 and N96 run. | CONFIRMED (SS) |
| 29 | cg2 TS bf16 M128 N32/64/128/256 = 14.10/18.12/32.42/64.11; M256 15.88/32.10/64.06/127.97; nvf4 similar | [A:E0548] | 14/18/32/64 and 16/32/64/128 (Δ ≤ 0.68) | CONFIRMED |
| 30 | cg2 TS never beats cg1 per SM | [A:E0548]; wiki §3b | nvf4 M256 N32 gives 16384, equal to cg1 M128 N32. bf16 M256 N16 gives 2731, below cg1 TS's 3641. | CONFIRMED |
| 31 | cg2 TS has a hard N ≥ 32 floor, N a multiple of 32 | [A:E0548]; wiki §3b | `cg2_h_ts`/`cg2_o4_ts` N16 run: M128 13, M256 12. N48 and N96 run too. Dumped values are consistent with exact accumulation (my reconstruction, §9). | REFUTED |

## 4. Latency and commit

| # | prior claim | source | E0580 evidence | verdict |
|---|---|---|---|---|
| 32 | SS single MMA, issue to observed: ≈ 113 + N/2 at bf16 M128 (129 / 177). The erratum says this is not an exact law. | [A:E0544]; wiki §4 | `single_done` = **105 + N/2** (M128, 16 N values) and **89 + N/2** (M64, 32 N values) (`gen/res_bf16_ss.json`). Kind offsets at M128: e4m3 101, mxf8/mxf4/nvf4 102, s8 107 (`gen/res_fmt_ss.json`). | REFINED (N/2 slope confirmed; intercept 8 cy lower) |
| 33 | SS latency is flat in M (E0544 `tcg_bar1` M64N32 = M128N32; E0549's reasoning) | [A:E0544], [A:E0549] | M64 vs M128 intercepts are 89 vs 105: **16 cy** apart | REFUTED |
| 34 | TS latency 81 + N/2; NVFP4 adds ~3 at every N; TS is 32 cy shorter than SS | [A:E0549]; wiki §4 | bf16 TS = **70 + N/2** for N ≥ 32 and flat 78 for N ≤ 24. nvf4 − bf16 = −1 (N8/16), +6 (N24), +2 (N32–128), +4 (N192/256). SS − TS = 35 at M128, 19 at M64 (`gen/res_fmt_ts.json`). | REFINED |
| 35 | Column 0 becomes visible in (109, 150] at M128 | [A:E0544] `fresh2.json` | LDTM-poll first visible at M128 SS: 157–160 cy at 3 polls. The poll quantum is about 52 cy (106/158/210/262 at 2/3/4/5 polls), so the bracket is about (106, 159] (`gen/res_mm2_lat.json`). | CONFIRMED (consistent, not sharper) |
| 36 | `tcgen05.ld` does not wait for an in-flight MMA | [A:E0038] law 4; [A:E0544] | The LDTM poll reads the sentinel for ≥ 1 poll before D appears (polls 2–5) | CONFIRMED |
| 37 | A commit arrives once per lane (32 per warp) | [A:E0038] law 3 | A whole-warp hand-SASS `UTCBAR` completes an mbarrier of count 1: mode 0 → 57 cy (`gen/cbt_result_4_0_5_6_7_8_9_10_11.json`) | REFUTED (agrees with rec #77) |
| 38 | An elected commit is free (11-cy window; 0 marginal for 1–2 commits) | [A:E0544] | E0580 measures arrival time (an empty commit lands at 57 cy), not the issue window | NOT-EVALUATED |
| 39 | Two back-to-back UTCBARs to one barrier of count 2 after one MMA both arrive (window 11, flip at 130, 40 points completed) | [A:E0544] `cmt.json` + `disasm/tcg_cmt_1.head.txt` | Contradicted by E0580's README rule ("a commit with no MMA since the previous commit is deduplicated; waiting hangs"; cbt modes 1/2/6/7/10/12/13 time out). That rule is itself falsified by modes 8/9/14: a no-MMA commit to a *different* barrier arrives at 185/184/104. | **NOT-DETERMINED** (confounded instrument, §9) |
| 40 | Cold MMA+commit+wait ≈ 1612 cy, ≈ 75 cy/MMA (i8 ≈ 87); drains of 1209/1525/1541 | [A:E0038], [A:E0391] | Single MMA+commit+wait takes 93–233 cy (`gen/res_bf16_ss.json`). Mode 4 (MMA M128N64 + commit) = 139 cy. | REFUTED (envelope artifacts, already retired) |
| 41 | MMA issue costs 21 cy (elected) | [A:E0544] | Single-issue `t1−t0` is not kept in the summaries | NOT-EVALUATED |

## 5. TMEM traffic (LDTM, STTM, UTCCP)

| # | prior claim | source | E0580 evidence | verdict |
|---|---|---|---|---|
| 42 | `tcgen05.ld` round trip ~142–150 cy ("E0038's ~145 stands") | [A:E0038] law 4; [A:E0390] | LDTM 32x32b x1 followed by a dependent IADD3 = **19 cy** (nw = 4, p10/p90 19/19). 18 + num/2 up to x128 = 82 (`gen/res_tm_32x32b.json`). | REFUTED |
| 43 | `ld` + `wait::ld` = 2 cy | [A:E0544]; wiki §4 | 19 cy, as above. Resolves digest contradiction #4. | REFUTED |
| 44 | STTM 32x32b x8/x16/x32 on 4 warps: 4.656/8.906/17.344 cy, i.e. 880/920/945 B/cy | [A:E0549]; wiki §3b | 4.0/8.0/16.0 cy/op, i.e. **1024 B/cy/SM**. The prior reached 86/90/92% of that. | REFINED |
| 45 | An A tile crosses into TMEM in < 5 cy | [A:E0549] | x8 on 4 warps takes 4.0 cy | CONFIRMED |
| 46 | ld 1.75 cy per 1 KB x8 op and st 4.9 cy (single warp) | [A:E0390] | At nw = 4, x8 LD takes 7.0 cy/op per warp (585 B/cy/SM) and ST 4.0. nw = 1 was not run. | ST: REFINED. LD: NOT-EVALUATED (warp count differs) |
| 47 | TMEM ld ceiling ~53 B/cy/warp | [D:wiki103, B300, UNRELIABLE] | ≥ 146 B/cy/warp (x8, nw 4) and 256 (x32, nw 4) on B200 | REFUTED on B200; B300 NOT-EVALUATED |
| 48 | `tcgen05.cp` 128x256b ≈ 64 cy | [A:E0548]; wiki §3b | 64.0 cy/copy, single completion 112, independent of LBO/SBO (`gen/res_cp.json`) | CONFIRMED |
| 49 | An A tile is 8 TMEM columns for every kind | [A:E0548] | cp 128x256b writes lanes 0–127, cols 0–7 | CONFIRMED |
| 50 | Scales: `32x128b.warpx4` stages 512 B of unswizzled smem into 4 columns | [A:E0544] trap 3 | `32x128b_x4`: 512-B source replicated ×4 into lanes 0–127, cols 0–3, 8 cy | CONFIRMED |
| 51 | M64 D sits in lanes 0–15 of each quadrant | [A:E0038], [A:E0391] | The ungated M64 cells show bad = 18944 = 148 × 4 × 16 × 2 exactly; `sem2` "D lane+16 M64" agrees | CONFIRMED |

## 6. Legality, faults and descriptors

| # | prior claim | source | E0580 evidence | verdict |
|---|---|---|---|---|
| 52 | An invalid descriptor **hangs forever, no fault** | [A:E0038] law 2; wiki rule 10; E0544 "n/a" rationale | All of these give `CUDA_ERROR_ILLEGAL_INSTRUCTION` (715), not a hang: block-scaled M64 (6 cells, `gen/res_fmt_ss.json`); WS N16/32/96 (9, `gen/res_fmt_ws.json`); cg2 N8/24/M64 (10, `gen/res_cg2.json`); idesc M ∈ {32,48,96,112,256}, N = 0, c_format 0/2/3 on bf16, saturate on bf16 (`gen/sem2_result.json`); i8 negate and i8 cfmt = 1 (`gen/sem3_result.json`); swizzle 3/5/7. Swizzle 1 gives `MISALIGNED_ADDRESS` (716). | REFUTED on B200. Agrees with [D:wiki103]'s trap claim. |
| 53 | kind::f16 M64 **N = 8 is invalid** (idesc 0x04020010 hung) | [A:E0038] law 2 | The same idesc value (`idesc_dense(64,8,1,0,0)` = 0x04020010) runs at 23 cy on 148 SMs with bad = 0. bf16, tf32, e4m3, s8 and u8 N8 also run. | REFUTED. E0038's hang cause is NOT-DETERMINED (E0580 sets smem-desc version = 1, E0038 used 0) |
| 54 | E0038's i8 idesc 0x04020020 decodes to N = 8 (digest discrepancy) | digest §1 E0038 | u8 M64 N8 (the same value) runs at 23 cy, bad = 0 | Resolved: legal shape, the README label was a typo |
| 55 | Block-scaled kinds need M = 128 at cg1 | [A:E0544] trap 4 | M64 traps with 715 | CONFIRMED (traps rather than hangs) |
| 56 | E2M1 is code 1 under mxf4/nvf4 and 5 under mxf8f6f4 | [A:E0544] trap 2 | mxf4/nvf4 v0 = 92480 exact. f8f6f4 e2m1 code 5 matches under chunk16 packing (`gen/sem3_result.json`). | CONFIRMED |
| 57 | Block-scaled idesc bit 23 is the scale format (0 = UE4M3, 1 = UE8M0) | [A:E0544] trap 1 | mxf8/mxf4 (bit 23 = 1, scale 0x7F) and nvf4 (bit 23 = 0, scale 0x38) give exact K × count. sf_id is untested. | CONFIRMED (bit 23) |
| 58 | Format enums E4M3 = 0, E5M2 = 1, E2M3 = 3, E3M2 = 4, E2M1 = 5 | [D:wiki103] | chunk16 matches for e2m3/e3m2/e2m1. e4m3/e5m2 "byte" near-match with 681/19 rounding mismatches (`gen/sem3_result.json`). | CONFIRMED (enum) |
| 59 | Smem desc bits [46,49) "must be 0b001" and [53,61) "must be 0xB0" | [C:R1] | Version 0–3 and bits 48/53/56/60 set all match (`gen/sem2_result.json`) | REFUTED as a requirement (ignored here) |
| 60 | idesc bit 31 (K = 96) changes no MACs on f8f6f4 | [D:wiki103] | Bit 31 on bf16 is ignored (`sem2`). fp4 K = 96 is untested. | NOT-EVALUATED for f8f6f4/fp4 |
| 61 | SS does not require K-major A | wiki §3b | A/B MN-major are correct with LBO = K-stride and SBO = MN-stride (no swizzle), and with LBO = MN-atom (swz128) (`gen/sem2_result.json`) | CONFIRMED |
| 62 | No TS form of UTCOMMA exists; the assembler refuses TS `UTCOMMA.4X` | digest contradiction #7 (R3/K4) | `o2_ts`/`o4_ts` run on silicon (`gen/res_fmt_ts.json`) | REFUTED (it exists on sm_100a) |

## 7. Encoding

| # | prior claim | source | E0580 evidence | verdict |
|---|---|---|---|---|
| 63 | Inferred 128-bit map. Operand fields: [0,9) = 0x1ea; form [9,12) = 0x5ea/0x9ea/0xdea/0xfea; guard [12,16); A [24,32); B [32,40); idesc pair [40,48); SF [48,56) with 0xff = none; D [64,72); kind [72,74) H0/I1/Q3. Modifier bits: 79 BUFFER1, 84 A_KEEP, 85 2CTA, 86 A_REUSE, [87,90) UP, 90 negate, 91 always 1. | digest §3 (inference) | The E0580 map agrees, and so do the bit flips in `encoding/utcomma.txt` bits 84–91. My decode of all **7/7** sm_100a assembler witness encodings (offline-http-bindings) with the E0580 map reproduces their SASS. | CONFIRMED |
| 64 | Bit 63 is set on all UTCOMMA; whether bit 62 separates .4X from .BLOCK16 is open | digest; K4 | Bit 62 toggles UTCOMMA (bit 62 = 1) ↔ UTCOMMA.4X (bit 62 = 0) (`encoding/utcomma*.txt`). sm_103a `.BLOCK16` witnesses decode with bit 62 = 0. | CONFIRMED / RESOLVED on sm_100a |
| 65 | Control word: MMA read barrier SB0, standard layout | digest (inference) | Stall 105–108, yield 109, write barrier 110–112 (illegal on MMA), read barrier 113–115, wait mask 116–121, reuse 122–125 | CONFIRMED |
| 66 | All tcgen05.mma variants lower to UTCQMMA | [D:wiki103] | The kind bits are distinct | REFUTED |
| 67 | UTCBAR has MULTICAST and 2CTA forms | [A:E0542] SASS | The combo over bits {75,76,77,85} gives MULTICAST, WAKEUP, A0TX and 2CTA (`encoding/combo_utcbar.txt`). MULTICAST outside a cluster traps (cbt mode 15). | CONFIRMED |

## 8. UR forwarding and stall rules (E0580: `gen/rl_*.json`, B200 silicon)

| # | prior claim | source | E0580 evidence | verdict |
|---|---|---|---|---|
| 68 | UIADD3 → STTM `tmem[UR]` needs stall ≥ 8–9 (crashes at 6–7) | digest K1/stall_fuzz [sm_103a] | UIADD3 → STTM minimum is 8 (`gen/rl_sttm.json`) | CONFIRMED (cross-arch) |
| 69 | Uniform ALU → tensor unit needs 9 | digest K1 [sm_103a] | UIADD3 → UTC*MMA 2; → STTM/UTCCP/LDTM 8 | REFINED (depends on the consumer) |
| 70 | ptxas minimum distance R2UR → UTCHMMA/LDTM/STTM/UTCCP/UTCBAR = 13 | [A:E0572] `pairs_report.md` [sm_103a, compiler policy] | Silicon: R2UR → MMA 6, → LDTM/STTM/UTCCP 12 (B200) | NOT-EVALUATED (different arch and quantity; agrees that ptxas ≥ silicon) |
| 71 | "≥ 32 cy R2UR → UTCIMMA" from the scheduler table | E0580 README only; no repo record found | R2UR → UTCIMMA minimum is 6 (`gen/rl_imma.json`) | REFUTED |
| 72 | Law Y: UR operands are read late, so a read barrier is needed before overwriting them | digest K1 [sm_103a] | Only producer→consumer RAW was measured | NOT-EVALUATED |

## 9. Anomalies in E0580's own data

**Value gates**
- **The "every cell passes a value gate" claim is false as recorded.**
  - `gen/res_bf16_ss.json`: all 32 M64 rows have bad = 18944 (= 148 × 4 × 16 × 2). `sw_bf16.py` omits `half_lanes`, so lanes 16–31 are counted.
  - `gen/res_fmt_ss.json`: e2m3/e3m2/e2m1 have bad = 18944 (M64) / 37888 (M128), meaning every checked value is wrong. v0 is 12282.5 / 58206.4 / 23120 against 46240. The byte fills do not match the chunk16 packing `sem3` found.
  - `gen/res_fmt_ws.json`: WS M32 (all N) and M64 N128/256 have bad = 18944 in both SS and TS. `sem4` found 0/32 and 0/64 WS rows, so the WS M32/M64 layout and value correctness are NOT-DETERMINED.
  - `gen/res_cg2.json`: there is no gate at all. Its `bad` field holds `nmma` = 1457, which is also off by one: the kernel issues 1456 per cell and has no clear MMA, so D accumulates across the cells of an item.
  - My reconstruction for cg2 fits all 128 successful cells: v0 = (index+1) × 1456 × K_eff, and v1 matches when cg2 M128 holds columns 0..N/2−1 in lane 0. Nothing was gated, though.

**Per-rung data and §4a**
- **Per-rung data is not in the repo.** Every `gen/raw_*.json` output is a volume reference (sha256 + remote path) with no values. §4a re-derivation is therefore impossible from the record.
- `mm2_*`, `cp` and `tm` have no raw file at all.
- TMEM rates are 2-rung (4→8 ops) slopes (`run_tm.py`), not the 4-rung ladder the README describes.

**Commit rule**
- **The cbt commit-rule instrument is confounded.**
  - `cbt.cu` passes literal `1` as the TRYWAIT parity register. Both `tcmma_all.cu` (`ph31 = phase<<31`) and ptxas (`SHF.L.U32 R2, RZ, 0x1f, RZ` in E0544 `tcg_cmt_1`) put parity in bit 31.
  - Supporting this, the "parity-1" waits in mode 5 and mode 11 returned 47 cy after a fresh MMA+commit, which is below the 139-cy single-MMA completion. So they were not real phase-1 waits.
  - The README's dedup rule is falsified as worded by modes 8/9/14, and conflicts with E0544 `cmt.json`.
  - The mapping of `gen/cbt_result.json` (no suffix) to modes is unknown. It is the only source of the mode-3 STTM value (60 cy).

**Latency probe**
- **The README latency line does not match its file.** "≈107 + 0.53·col (nvf4 M128 N256 col 0 at 107, col 255 at 242)" is not in `gen/res_mm2_lat.json`, which has 158 and 262. The poll quantum of about 52 cy cannot resolve a 0.53 cy/col slope.

**Cell counts**
- README counts are inflated by log header lines:

  | file | README says | actual |
  |---|---|---|
  | lat | 73/73 | 72 cells |
  | multi | 48/48 | 47 |
  | coll | 46/46 | 45 |
  | cg2 | 141/141 | 138, including 10 deliberate traps |

- tm_b: the x1 MISALIGNED failures are 16x64b only (16x128b, 16x256b and 16x32bx2 x1 ran). The README says "x1 at every warp count".

**Outliers and uncertain cells**
- **ST above the stated 1024 B/cy ceiling:** 1260.3 (32x32b and 16x32bx2 x2, nw 8), 1057.0 (x4, nw 8), 1040.3 (x8, nw 16) in `gen/res_tm_*.json`. This is a 2-rung artifact at small x.
- **cg2 non-integer and residual cells:**
  - M256 N96 = 49.332 (resid 0.435) for all kinds.
  - Scaled kinds at M256 N64 = 43.337 (resid 0.87) against 43.0 for bf16/e4m3/s8.
  - cg2 TS cells have `cy_max = cy_min + 1` (e.g. M128 N32 [14, 15]).
- **LDTM ← UMOV forwarding is not determined.** For d ≥ 2, `gen/rl_ldtm.json` reads 0x7fc0dead (neither OLD nor NEW). The README's LDTM UMOV = 2 is inferred.
- **Accumulation-model claim not re-derivable.** The README's "exact 25-bit aligned grid, RZ" has no committed `sem5`/`sem6` result. `sem4` reports bf16 ==RN 4609/8192, ==RZ 6565/8192, max error 717 ulps.

**Wording**
- The README calls MMA throughput "issue-limited". `gen/res_mm2_multi.json` shows the rate is unchanged with 2 or 4 issuers, so it is tensor-unit-limited.
- The README WS law omits TS-WS, which at M64 follows 12 + N/4 (28/44), the same as M32.

## 10. Prior claims E0580 did not test (gaps worth measuring)

**Pipeline and loop structure**
- `elect.sync` envelope costs: 21 cy/MMA, and per-MMA election 18.17 vs 9.56 [A:E0539], [A:E0552].
- Rotating accumulators have no effect [A:E0538].
- tcgen05 is free to FFMA on other warps; the LDS part was withdrawn [A:E0536].
- Refill and pipeline laws [A:E0549], [A:E0551], [A:E0552], [A:E0553], [A:E0554]:
  - group T ≈ 28 / 20;
  - S = 2, never 3;
  - fence not needed for STTM-staged A;
  - every thread probes;
  - commit costs 61.75 in a loop;
  - ~200-cy drain;
  - probe 15–19 cy.
- A fresh A tile per MMA is free (56 tiles) [A:E0552], [A:E0554]. One derived reconciliation: E0554 bursts fit 9.0 + 30/n (9.54 at 56, 9.27 at 112) against E0580's 9.0 floor.

**Synchronization and races**
- No MMA interlock against a `tcgen05.cp` into A [A:E0548].
- MMA issue 21 cy; the positive-control race counts (2/4, 13/16, 61/64) [A:E0544].

**Allocation and TMEM**
- alloc/dealloc/relinquish 283/205/216/73 cy, and independence from ncols [A:E0390].
- SFB 2-column alignment [A:E0544].
- Cross-quadrant TMEM access [A:E0549].
- Single-warp LD/ST bandwidth [A:E0390].

**Formats and modifiers**
- K = 96, sparse (wiki103 sparse 66.9/96.2/160.2 on B300), `.scale_d`, `disable_output_lane`, sf_id, ASHIFT/max_shift, decompression values.

**Clusters and layout**
- cg2 latency (`single_done` is None in `gen/res_cg2.json`); clusters wider than 2.
- TS with M-major A refused [wiki §3b]; orientation [A:E0549].

**Mapping and contention**
- relinquish = UVIRTCOUNT vs UTCATOMSWS.AND (digest #11).
- tcgen05 vs HMMA tensor-port contention (E0576 G6).
- The HMMA path claims [A:E0534], [A:E0536] are out of scope.

## 11. Prior sm_103a (B300) numbers for a small validation sample to re-check

| prior B300 number | source | E0580 B200 counterpart to compare |
|---|---|---|
| Dense f16/f8 cy/MMA 46.08/45.98/63.73/127.90/128.00 and f8 46.18/128.04/128.10; "B300 ≡ B200 to ≤ 0.2%" (envelope-bound) | [A:E0391] | Re-run the address-free cells: bf16/e4m3 SS M64 N16 = 23, M128 N16 = 39, M128 N256 = 128 |
| f16 n1/n8 = 1589/2135 cy, "≈ 75 cy/MMA" (envelope) | [A:E0038] r2 | Single-MMA `single_done` 105 + N/2 (M128) and 89 + N/2 (M64) |
| alloc 295 / dealloc 205 / alloc#2 216 / relinquish 73; ld 236→302, st 311→411 | [A:E0390] | TMEM LD x1 19 cy; 32x32b x32 nw 4 1024 B/cy; ST x8 nw 4 4.0 cy |
| `kind::i8` absent (ptxas) and UTCIMMA absent from the schema | [A:E0038], [A:E0576] | Transplant the UTCIMMA encoding (kind bits 72–73 = 01); B200 s8 = h rates |
| `UTCOMMA.BLOCK16` → 715 even when predicated off; the sm_103a assembler refuses TS UTCOMMA and TS scaled UTCQMMA | [A:E0576]; digest §6 | B200 `UTCOMMA.4X` (bit 62 = 0) runs SS and TS: nvf4 SS M128 N16 39, TS 12 |
| Witness `UTCQMMA_1FEA` (.2CTA, TS + scale) decodes with kind bits = 00 under the E0580 map (my decode) | digest §2 witnesses | Run the sm_103a bit-flip on that word |
| NCU-declared peaks: tensor 0.5/SM/cy (II 8 per SMSP), tc 1 (II 4), tmem 4 (II 1) | [A:E0576] | E0580 measured MMA/TMEM rates |
| ptxas R2UR → UTC*/LDTM/STTM ≥ 13; LDTM → R2UR 8 | [A:E0572] | B200 silicon 6 / 12 (`gen/rl_*.json`) |
| UIADD3 → STTM ≥ 8–9; uniform → tensor 9; Law Y (5–264/1000 wrong); Law M | digest K1 [sm_103a] | B200 8 / 2 / 8 |
| f8f6f4 M64 N8 64.4–65.3 cy/iter; M128 N256 128.12 (1 SM) / 128.20 (148 SMs); sparse M128 N64/128/256 66.9/96.2/160.2; TMEM ld 53 B/cy/warp; bit 31 (K = 96) a no-op; bad idesc traps | [D:wiki103, UNRELIABLE] | B200 e4m3 M64 N8 = 23, M128 N256 = 128; LD ≥ 146 B/cy/warp; traps (715) |
| E0580's own open B300 items: K = 96 and FP4 K = 64 latency; `donors/donor103.cu` build failed on KernelScope capacity | E0580 README | none yet |

**A minimal B300 sample.** One kernel each:
- SS bf16 M64 N8/16/64 and M128 N16/64/256;
- TS bf16 M128 N8/16/32, plus nvf4 `.BLOCK16` TS N16;
- WS M32 N64, M128 N128, and N16 (expect a trap);
- cg2 M128 N16 and TS N16;
- single-MMA SS/TS N32;
- LDTM x1 latency and x32 nw 4 bandwidth;
- STTM x8 nw 4;
- UTCCP 128x256b;
- R2UR → UTCHMMA / STTM and UIADD3 → STTM;
- E0390 alloc costs;
- a UTCIMMA transplant;
- K = 96 fp4.
