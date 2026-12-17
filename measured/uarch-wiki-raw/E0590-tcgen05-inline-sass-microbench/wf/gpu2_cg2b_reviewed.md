## x_cg2b: 2-CTA (cta_group::2) MMAs on B200, re-measured with a value gate on both ranks (reviewed)

All numbers below were re-derived from `raw/*.json` with an independent decoder (`/tmp/review2_cg2b/rv.py` plus `chk_*.py`). Files are relative to `$SP/tc5/x_cg2b/`. `verdicts.json` holds 49 verdicts: 43 CONFIRMED, 5 REFUTED, 1 NOT-EVALUATED. This review corrects several of them (see "Corrections").

### Instrument (unchanged; verified)
- `gen_cg2b.py` builds `tc5x_cg2b_1..4`. Each cell runs, in order:
  1. A sentinel fill (`0xdeadbeef`) of D columns 0–255 on both ranks.
  2. 8 rounds of DSMEM ping-pong.
  3. A `!UPT` 2-CTA clear MMA.
  4. A ladder of 32/64/128/256 MMAs × 3 reps.
  5. The "short" single-MMA loop.
  6. 32 stamped MMAs.
- nmma is exact and matches the host count in every cluster.
- **Value gate:** both ranks, 128 lanes × 256 columns. Columns [0,W) must equal nmma×inc and every other column must keep the sentinel. Sparse M128 uses only lanes with lane%32<16.
- **The gate can fail by the predicted counts** (`res_ctl.json`): 74·128·W, 303104 and 151552. The positive control gives 0/0. These controls change only host-side expectations. No device-side negative control was run.
- **What uniform fills cannot show:** operand routing between the CTAs, whether a swizzled layout was actually used, sparse semantics at M=256, and u8 versus s8 decoding.

### Part 1: corrected grid and laws
- **Gate on the grid:** 128/128 cells pass on both ranks in all 74 clusters (`res_grid.json`, board b6192b85). Every old slope reproduces exactly (max |Δ| = 0 against `gen/res_cg2.json`).
- **M=128 footprint:** N/2 columns × 128 lanes per CTA on both ranks.
- **TS laws hold.** TS M256 = max(12, N/2) and TS M128 = max(13, 10+N/8, N/4) cover:
  - 64/64 bf16/nvf4 cells at all multiples of 16 (32 in `res_grid.json`, 32 in `res_grid2.json`);
  - 48/48 e4m3/s8/mxf8/mxf4 TS cells (`res_ts4.json`, legal and gated).
- **SS M128 = max(17+N/8, N/4) is REFUTED** (74/86 hits).
  - The only misses are N=112 (30 vs 31) and N=128 (32 vs 33), in all 6 kinds.
  - bf16/nvf4 sequence for N=16..256: 19, 21, 23, 25, 27, 29, 30, 32, 36, 40, 44, 48, 52, 56, 60, 64.
  - A fitted, not predicted, law max(N/4, 16+N/8+[N≤96]) matches 86/86. Those cells are 2 kinds × 16 N, 4 kinds × 10 N and 7 kinds × 2 N.
- **SS M256 = max(39, 35+N/8, N/2) is REFUTED** (71/86):

| N | measured cy/MMA | law |
|---|---|---|
| 16, 32 | 39 | 39 |
| 48 | 41 | 41 |
| 64 | 43; block-scaled 43.337 | 43 |
| 80 | 45.337 (bf16/e4m3/s8); 46.000 (block-scaled) | 45 |
| 96 | 49.332, all kinds | 48 |
| 112–256 | N/2 | N/2 |

- **Smem layout:** the law-missing rates are identical with no swizzle (SBO 256/512) and with 32B/64B/128B swizzle (`res_layout.json`, 40 cells, gate 0). This assumes the descriptors were honoured, which uniform fills cannot show.
- **Legal shapes and kinds:**
  - All multiples of 16 from 16 to 256 are legal for SS bf16/nvf4 and TS bf16/nvf4. Other kinds were tested at subsets.
  - f16/tf32/e5m2/e2m3/e3m2/e2m1/u8 are legal, gated, and run at bf16 rates (`res_legal_kind.json`).
- **Peer (rank 1) completion slope** equals the issuer's: within 0.01 in grid/grid2/ts4, within 0.09 in legal_n.
- **Peer arrival lag:**
  - The role-swap average is 9.0–10.9 cy (single MMA) and 10.75–11.5 cy (ladder rungs) (`swap_lag.json`). It is the mean of the two directions.
  - Raw ping-based medians are 1.5–5 cy (rank 0 → rank 1) and 16–19 cy (rank 1 → rank 0). Symmetric ~10 cy plus a ping bias and asymmetric lags of about 3 and 17 cy fit equally well.
  - The ping RTT is ~572 cy. Individual-cluster common-clock estimates scatter by tens to hundreds of cycles (range −51..+486). The median bias is 5–9 cy and kernel-dependent.
- **The odd CTA can issue 2-CTA MMAs** (`res_swap.json`). Verified from raw: rank 1 carries t0/t1/tc and the stamps. Slopes, stamps, issuer latency (123/165/170/186/266/171/116/116/131) and the gate are identical to rank-0 issue.
- **Single-MMA commit→arrival (t2 − tc), cluster medians:**

| form | commit→arrival (cy) |
|---|---|
| SS M256 | 102+N/2 (N=16: 114) |
| SS M128 | 81+3N/8 for N≤128; 97+N/4 for N≥128 |
| TS M256 | 70+N/2 (N=16: 82) |
| TS M128 | 78+N/4 |

  - Kind offsets: e4m3 0, SS block-scaled +3, s8 −3, TS nvf4/mxf8/mxf4 +3.
  - TS M256 block-scaled is +5 at N≥144 for nvf4 and at N=256 for mxf8/mxf4.
  - t0→arrival adds 34–36 cy, or 51 for s8, where the extra time lies between t0 and t1.
  - The s8 offset is −3 in both the loop and the clear block despite different code-gen delays, so it appears robust.
- **Old intercept kind offsets are build-dependent.** New minus old shifts are +2 (bf16), +3 (e4m3, block-scaled, TS nvf4) and +11 (s8) (`icpt_check.txt`).

### Part 2: non-integer rates and slow pairs
- **Exact 3-MMA issue periods** in every cluster (`stamps_grid.txt`, legal_n/grid2 stamps):

| cell | issue pattern | cycle |
|---|---|---|
| M256 N96, all 6 kinds | {50, 49, 49} | 148/3 |
| M256 N64, block-scaled | {44, 43, 43} | 130/3 |
| M256 N80, bf16/e4m3/s8 | {45, 45, 46} | 136/3 |

  - Block-scaled N80 is flat 46.
  - **Completions** (`res_odd.json`, board 926ba22a): for n = 96..103, done(n+3) − done(n) = 148 (N96) and 130 (block-scaled N64).
  - Non-multiple-of-3 ladders give 49.32–49.36 and 43.33–43.35.
- **Completion alternation is not general.** M256 N64 bf16 completes 44/42. M256 N128 is flat 64. M128 N96 shows 28/30, but at 29 cy/MMA it sits inside the single-MMA loop-overhead regime, and its unrolled issue stamps are a flat 29.
- **Narrow TS** issues in strict 2-MMA alternation (bf16 M128 N16 8/18, nvf4 10/16, …), with pair sums equal to 2× slope. The stamps do not perturb the rate (208/208 cells).
- **Slow pairs:**
  - They are SM pairs (16,17)…(30,31). Rank 1 = smid0+1 in all 31672 cluster-cells.
  - Narrow TS: the long interval of the alternation is +2 cy (+1 cy/MMA).
  - Dense SS: unchanged intervals, intercept and latency +1 or +3.
  - **Sparse SS M128 N64 is also +1 cy/MMA** (flat 40 vs 39) on slow pairs (board abdbfa30, `res_legal_sp.json`).
  - Membership by board: 11–18 on b6192b85 and 966d06e8 (and 2a00e67f in the old run); 11 and 13–18 on b22c5753 and 926ba22a; 12–18 on 091fcff5 and f70ddf7c; 11 and 14–18 on abdbfa30.
  - It is always inside SM 16–31 and is the same whichever rank issues.
  - In 1-CTA TS on board b80fe5f0, SMs 16–31 are normal. That board never ran a 2-CTA cell, so "2-CTA-specific" is a cross-board inference, not a same-board result.

### Part 3: legality

| case | result | file |
|---|---|---|
| N%16 == 8: N=40/56 SS bf16/nvf4 and N=8/24 TS bf16/nvf4, M=128/256 | 715 | `res_legal_n.json`, `res_legal_ts.json` |
| SS N=8/24 | 715 (old run only) | `gen/res_cg2.json` |
| N=72..248 with N%16 == 8 | not tested | — |
| N=80…240 in steps of 16 | legal, gated | `res_legal_n.json` |
| M=64 2-CTA | 715 | `res_legal_m64.json` |
| `UTCHMMA.2CTA.WS`, M=32/64/128/256, SS/TS | 715 | `res_legal_ws.json`, `res_wsctl.json` |
| Control: bit 83 cleared (132 words) | runs, gate 0 at M=128/256 only | `ws_edit_report.json`, `res_wsctl.json` |
| Sparse bf16/e4m3/s8/tf32 SS and bf16 TS, M=128/256 | legal, gated | `res_legal_sp.json` |
| Sparse block-scaled, M=128 | 715 | `res_legal_sp.json` |
| Sparse block-scaled, M=256 | legal (52 / 128 cy) | `res_legal_sp.json` |

- The .WS control does not separate .WS from the M-illegality at M=32/64.
- Sparse footprints: M128 is lanes with lane%32<16 × N. At M256, sparsity is visible only in the rate.
- Sparse rates: SS 39 / 51 / 128 cy; TS 32 / 128 cy.

### Part 4: a 2-CTA stream and the peer SM's tensor pipe
Mixing cta_group::1 and ::2 tcgen05 instructions in one kernel is, as I recall the PTX ISA, not permitted. Everything below is therefore outside the documented model.
- **Mode 2** (rank 1 alone issues cta_group::1 into a cta_group::2 allocation) runs at the 1-CTA law max(39, 32+N/4, N/2) with gate 0 (`res_conc.json`).
- **One overlapping 16+16 burst** (`concdiag3`, 5 shapes, 67/74 overlap, gate 0):
  - When the 2-CTA burst starts first, it finishes at its solo time.
  - The peer 1-CTA burst queues behind it. For M256 N128 the peer finishes at 2090 vs 1130 solo, and its issue takes 1600 vs 661.
  - The pair saves only 97–123 cy against serial.
  - When rank 1's 1-CTA MMAs start first (2–6 bursts per shape), the 2-CTA burst is delayed 45–145 cy. The peer pipe drains queued 1-CTA work, then the 2-CTA stream runs uninterrupted.
- **Longer concurrent streams hang** (WorkerTimeoutError at 4–5 s, no CUDA error) in every shape.
  - For 32+32, rank 1's first burst completes in only 2, 43 and 3 of 74 clusters.
  - In 12 × (16+16), 28–49 of 74 clusters completed all 12 bursts in 3 of 5 shapes.
  - Whether the hang is a hardware deadlock or a programming-model/instrument artefact is not established.
- **The mode-1 multi-burst loop is not lock-stepped**, and the data show this without any clock offset:
  - Each rank restarts ~1000 cy after its own previous burst end, the same as in mode 0 (964–1019).
  - Rank 1's per-burst period exceeds rank 0's by a median 13–85 cy in every completed cluster (mode 0: 0.1–0.4).
  - In incomplete clusters rank 0 is always exactly 2 bursts ahead. The after_kill snapshot, taken 0.26–0.31 s later, shows the same counts. This rules out store visibility and means rank 0 passed a cluster barrier that rank 1 had not reached.
  - The "restart lag" (median start skew 688–1081 cy by shape) follows from this broken synchronization.
- **Not evaluated:** steady-state throughput of long concurrent streams.

### Corrections to the original write-up
- TS law coverage is 64/64 (not "32/32 in res_grid and res_grid2").
- "Without the swap the ping offset is good to ±10 cy" is wrong per cluster. Only the median bias is 5–9 cy, and individual clusters err by tens to hundreds of cycles.
- "SS intervals are unchanged on slow pairs" holds for dense SS only.
- The slow-board list misses 966d06e8 and abdbfa30.
- "Integer-rate cells complete in a 2-MMA alternation" is wrong as a generalisation.
- "The short loop costs 30 cy/iteration" was measured only for TS. SS reaches 29.
- The ±1-burst store-visibility explanation is contradicted by the after_kill snapshot.
- The restart lag is 688–1081 cy, not ~1000.
- The 2-CTA burst keeps its solo time only when it starts first.

### Not done / open
- Mechanisms for the 3-MMA period and the M128 N=112/128 shortfall.
- Why mode-1 cluster-barrier synchronization fails and whether the hangs follow from it; a same-board 1-CTA vs 2-CTA slow-pair test; device-side gate negative controls; and the peer lag without the symmetry assumption.
