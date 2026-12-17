## x_misc2 (B200, sm_100a): what was measured (reviewed)

Directory: `$SP/tc5/x_misc2/` (`$SP=<scratch>`). Paths below are relative to it. Reviewer re-derivations are in `/tmp/review2_misc2/` (`an_item2.py`, `an_item2b.py`, `an_lat2_mine.py`, `an_lat4_mine.py`, `an_cs.py`, `an_b34.py`, `an_two.py`, `an_pred.py`). Every number below was recomputed from `raw/*.json`.

**Bookkeeping**
- `verdicts.json` has 48 entries: 41 CONFIRMED, 2 REFUTED, 5 NOT-EVALUATED.
- `raw/` holds **14** batch files (not 12), and all have `results`.
- Every throughput cell stores ladder and per-rung data.
- GPU runs span 18:57–19:29 UTC, all on NVIDIA B200 with 148 SMs. lat4 used G=74; the two-CTA runs used 296 CTAs.
- There are 77 traps, all 715, each in a one-cell item with a 4–6 s timeout. Nothing hung.
- Traps do not poison later items: OK items follow trapped ones in the same batch.

### (2) WS legality, TS N-step-8 (tc5_mma_all patch 3, cfg-only)

**.ws legality**
- hws_ss bf16 with N ∈ {72, 80, 112, 144, 192, 224} traps at M32/64/128 (18/18).
- hws_ts M128 N80 and N192 trap.
- qws_ss e4m3 and iws_ss s8 at N ∈ {16, 32, 96} trap (18/18).
- Together with the prior bf16 16/32/96 traps, every tested N outside {64, 128, 256} traps.
- **UNSUPPORTED as a universal law.** Twenty other multiples of 8 were never tried (e.g. 48, 160, 240). "Only 64/128/256" and "a dense M=32 bkeep sweep is impossible" are extrapolations. They are consistent with the data, not established by it.
- WS M128 measured (ws_ref): 48 / 74 / 138 cy. The N64 rungs are [1624, 3160, 6232, 12376].

**hws_ts N=256**
- 76 / 76 / 138 cy at M32 / M64 / M128; single_done 136 / 136 / 198.
- This is an out-of-sample hit for the WS law max(12+N/4, (M+N)/4 [A in smem], N/2+10 [M128]).
- The README row "WS M=64 16+N/4" (line 80) mispredicts it: 80 vs 76.

**qws_ts / iws_ts**
- Both forms exist and run (tc5x_misc2_3).
- cy: 28 / 44 / 76 at M32 and M64; 42 / 74 / 138 at M128 (18/18, bad 0).
- M128 N32 traps for both.

| form | single_done M32/M64 | single_done M128 |
|---|---|---|
| qws_ts | 70+N/4 | 68+N/2 |
| iws_ts | 77+N/4 | 75+N/2 |

All 18 cells are exact.

**Block-scaled TS at M=64** traps for mxf8, mxf4 and nvf4 at N = 16/64/256 (9/9). Block-scaled SS at M64 also traps (ana_latency), so this is a block-scaled M=64 restriction, not a TS one.

**TS throughput, N = 8..256 in steps of 8**
- 8 cy at N8, 9 at N16, N/2 otherwise.
- Holds for bf16 M128 (32/32), bf16 M64 (32/32), e4m3 M128 (32/32) and s8 M128 (18/18 legal).
- nvf4 follows max(12, N/2) (32/32).

**TS single_done** (exact in 146/146 cells):

| kind | law |
|---|---|
| bf16 (M64 = M128) | 78 for N ≤ 24, else 70+N/2 |
| e4m3 | 77 for N ≤ 24, else 69+N/2 |
| s8 | 84 for N ≤ 24, else 75+N/2 |
| nvf4 | 77 for N ≤ 16; 72+N/2 for 24..128; 74+N/2 for N ≥ 136 |

- **REFUTED:** ana_latency's "N rounded down to a multiple of 16" rule. It misses 28/28 bf16/e4m3 M128 cells with N%16==8, N ≥ 40 (bf16 N40: 90 vs 86). It also misses bf16 M64 14/14.

**kind::i8 at N%16==8, N ≥ 40**
- Traps in every tested form: i_ts M128 N40..248 (14/14), i_ss M128 40/56/72/248, i_ss/i_ts M64, and u8 SS/TS (14/14).
- N8 and N24 run (i_ts M128: 8 and 12 cy).
- bf16, e4m3, nvf4 and mxf8 SS, and mxf8 and tf32 TS are legal at 56/72/248 with bad 0 (13/13).
- SS M128 fits max(39, 32+N/4, N/2) in 9/9 cells.
- The gate checks cols 0 and N−1 only.

### (1) MMA completion latency

**i_ss +6 is a scheduling artifact (CONFIRMED).**
- In `dis/tc5_mm2_lat_dis.json` the CS2R t0 is S15 in lat_i_ss vs S9 in lat_h_ss.
- R2UR(idesc)→MMA is 32 cy for UTCIMMA vs 16 cy for UTCHMMA.
- With equal S1/S1 stalls (lat4), i_ss intervals equal h_ss in 6/6 cells, and i_ss commits 1 cy earlier (221 vs 222; 125 vs 126).
- The stall sums 11/17/9/9/9 explain i_ss +6 (14/14) and qs/o4 −2 (16/16) exactly.
- They do **not** explain q_ss −1 (col 0) / −3 (col N−1), or h_ts −3 at M128 N64 c63, in `gen/res_mm2_lat.json`.

**Probe v1 (gen_lat2) gives upper bounds only (CONFIRMED).**
- The dither block costs ≥ **156** cy (td ≥ 162 after t0).
- polls==1 in **116/119** cells; qs/o2/o4_ss N256 c255 had {1, 2}.
- Per-form bounds run **176** (q_ts) to 200 cy after t0.
- tm−t0 equals the CS2R+MMA stall bits for all 14 forms. This is near-tautological.

**Probe v3 (gen_lat3) never ran.** All builds were refused with live_out_def_in_region `UMOV UR12, URZ`.

**Probe v4 (gen_lat4, tc5x_misc2_7)**
- Method:
  - Warps 1–3 poll their own quadrant, starting 259–356 cy before t0, with no first-poll hits and no limit hits.
  - Warp 0 issues after a 0–63 NOP sled.
  - Only samples with tm−t0 == 2 are kept. For TS and block-scaled SS that is ~49% of samples.
  - All 119 combined and per-quadrant intervals are consistent.
- **Frame correction:** the recorded poll timestamp is a `%clock` read **14 cy before the LDTM issues** (static stalls CS2R → R2UR → VIADD → ISETP → LDTM in every lat4 kernel). The values below are in that poll-timestamp frame (t0 = CS2R 1 cy before the MMA). **Add 14 for the LDTM-issue frame.** The LDTM issue→sample offset is still NOT-EVALUATED.

Column law V(c) = a + c/2:

| form | a (poll frame) | a (LDTM-issue frame) | notes |
|---|---|---|---|
| SS M128 bf16 | (41, 42] | (55, 56] | slope [0.496, 0.509] over 10 cols of h_ss N256 |
| SS M128 s8/e4m3 | (41, 42] at N64 | (55, 56] | intervals identical to h_ss |
| SS M128 block-scaled | (42, 43] | (56, 57] | |
| SS M64 | (25, 26] | (39, 40] | |
| TS bf16/e4m3 (M64 = M128) | (9.5, 10] | (23.5, 24] | pinned by N64; N256 cells are wide |
| i_ts | (9, 9.5] | (23, 23.5] | |
| TS block-scaled | (12.5, 13] N64; (14, 15] N256 | +14 | |
| .ws M64 SS | (27, 28] | (41, 42] | slope [0.489, 0.511] |
| .ws M64 TS | (11, 12] | (25, 26] | slope **not measured** (0.36–0.71 feasible); assumes 0.5 |
| .ws M128 | — | — | consistent with dense; SS a ∈ (37.5, 42.5] |

- h_ss M128 N256 intervals: c0 (32,44], c16 (49,50], c32 (57,58], c64 (73,74], c96 (89,90], c128 (97,109], c160 (121,123], c192 (137,139], c224 (153,155], c255 (160,172].
- **.ws M32:** hws_ss is ~1 TMEM column per cycle and not one line (N256: c0 (23,24], c32 (55,56], c63 (82,84]; N64 slope 1.0–1.4).
  - **Not general.** hws_ts M32 N64 gives c8 (24,26], c15 (27,28], i.e. ≤ 0.57 cy/col.
- Writeback is progressive: col 0 is visible ~N/2 cy before the last column.

Commit completion t2−t0 against the last column, 222 / 206 / 190 / 144 for SS M128 N256 / SS M64 N256 / TS N256 / .ws M64 SS N256:

| cell | t2−t0 | V(last), poll frame | gap, poll frame | gap, LDTM-issue frame |
|---|---|---|---|---|
| SS M128 N256 | 222 | ≈169.5 (not 171.5) | ≈52.5 | ≈38.5 |
| SS M64 N256 | 206 | ≈153.5 | ≈52.5 | ≈38.5 |
| TS N256 | 190 | ≈137.5 | ≈52.5 | ≈38.5 |
| .ws M64 SS N256 | 144 | ≈91.5 | ≈52.5 | ≈38.5 |

### (3) Collector sharing
- **TS with .A_KEEP / .A_REUSE / .A_REUSE.A_KEEP** (dis confirmed):
  - It runs, and cy equals plain TS at all 8 shapes.
  - 2 or 4 issuers leave per-SM cy at 9 / 32.
  - Only warp 0's D is checked in these cells.
- **A_KEEP benefit vs concurrent warps** (cs_kk):
  - 2 or 4 concurrent A_KEEP issuers give the plain SS law per SM: 39 / 48 / 64 (10/10 cells), for identical and for distinct A.
  - A single issuer gets 9 / 32.
  - Rungs at N16: 1 issuer [390, 678, 1254, 2406]; 2 issuers [2571, 5067, 10059, 20043].
  - With distinct A (values 1–4), every issuer's D is exact.
  - "Per SM" is an interpretation: the data cannot tell one shared collector from a fast path that needs consecutive same-warp MMAs.
- **B collector (.ws BUFFER0):**
  - Multi-issuer gives plain WS 48 / 74 (M128) and 28 / 76 (M32) in **14/14** cells, with exact values.
  - A single issuer gets 39 (M128 N64) and 15 (M32 N64).
- **Across CTAs** (tc5x_misc2_8):
  - Two co-resident A_KEEP CTAs give 42.25 / 40.08 / 48.17 per SM (M128 N16/32/64) and 23.13 (M64 N16). One CTA gives 9 / 16 / 32 / 9.
  - The 32-MMA rung did not overlap (398 vs 390). The last rung is 512 MMAs in 20038 cy = 39.1.
- **Guard-false @!UP MMA** does not modify D (41/41) but costs pipe time.
  - Pair cost is 43+N/2 at M128 (51 / 75 / 107) and 21+N/4 for WS M32 (37 / 85), the same with plain or KEEP active.
  - Mixed-role throughput is confounded.
- **NOT-EVALUATED:** a plain other-warp MMA as the evictor (multi_entry_region refusals).

### (4) Two CTAs per SM (tc5x_misc2_2)
- 296 CTAs, 2 per SM, TMEM bases 0 and 256, whole-cfg windows overlapping on 148/148 SMs, 0 timeouts.
- Per-CTA slope doubles and per-SM cy is unchanged:
  - SS M128: 39.007 / 47.998 / 64.003 / 128.001
  - SS M64: 32.049 / 127.995
  - TS: 9.196 / 32.168 / 64.004
- The TS N16 excess comes from the non-overlapping 32-MMA rung (355 in both configurations); the 256-MMA rung is 4573 vs 2371.
- Per-rung overlap and rendezvous skew were not measured.

### (5) UTCBAR
Not re-run. It is settled by x_alloc (`wf/gpu_alloc_reviewed.md` §5, §7), for bf16 SS only:
- issue cost 2 cy;
- arrival at t0 + T1 + (k−1)·MMA_cy;
- MULTICAST local arrival 122 cy.

TS commit arrival vs k is open.

### Harness notes
- Confirmed by the logs:
  - multi_entry_region refusal for per-warp if/else;
  - REFUSED_SCHED for a predicated STS;
  - UMOV UR12, URZ live-out with predicated stores, fixed by unpredicated stores (build_7 patched);
  - the constant meta binder triggering the same refusal.
- No artifact in x_misc2 mentions the CALL.REL.NOINC note.
- lat4's CUDA-C poll loop puts the clock read 14 cy ahead of the LDTM. Use an inline-SASS CS2R immediately before the LDTM, or subtract the static offset.

Open:
- Plain-MMA evictor.
- LDTM issue→sample offset.
- .ws M32 column law (SS vs TS differ).
- .ws M64 TS slope.
- Guard-false MMA: collector vs pipe occupancy.
- Two-CTA per-rung skew.
- i8 N%16==8 at other M and sparse.
- .ws N legality at the 20 untested multiples of 8.
- TS commit arrival vs outstanding MMAs.
- README corrections:
  - WS M64 16+N/4 fails for TS;
  - the TS rounding law is refuted;
  - i_ss +6 is a scheduler artifact;
  - i8 N%16==8 with N ≥ 40 traps.