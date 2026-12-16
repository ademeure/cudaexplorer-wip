## x_cg2b: 2-CTA (cta_group::2) MMAs on B200, re-measured with a value gate on both ranks

All four parts have answers from real B200 runs. There are 49 verdicts in `verdicts.json`: 43 CONFIRMED, 5 REFUTED, 1 NOT-EVALUATED. Each one names its file and cell.

Wall clock was 15:21 to 16:40 UTC. Files are relative to `$SP/tc5/x_cg2b/`; the index is `results_index.json`. I did not write any `.md` file, so this is the write-up.

### Instrument
- **New generator.** `gen_cg2b.py` builds artifacts `tc5x_cg2b_1..4`; patch ids and shas are in `*.patches.json`.
- **Per cell, in order:**
  1. All 4 warps of both ranks fill D columns 0–255 with the sentinel `0xdeadbeef`.
  2. 8 rounds of DSMEM ping-pong between the ranks to estimate the clock offset.
  3. A `!UPT` 2-CTA clear MMA.
  4. A ladder of 32/64/128/256 MMAs × 3 reps.
  5. A "short" section: 4 reps of n single MMAs, with n set per rep.
  6. A stamped section: an optional prefill, then 32 MMAs each followed by a `CS2R.32` timestamp.
- **nmma** is exact and checked against the host count.
- **Value gate, on both ranks:** all 128 lanes × 256 columns.
  - Columns [0,W) must equal nmma×inc, with W = N at M=256 and N/2 at M=128.
  - Every other column must still hold the sentinel.
  - For sparse M=128 only lanes with lane%32 < 16 are live; the other lanes must keep the sentinel.
- **Recorded per rank:** smid, raw clocks at block entry, completion time, and commit→arrival time.
- **Modes:**
  - 1 = rank 1 issues its own cta_group::1 MMAs at the same time as rank 0's 2-CTA stream.
  - 2 = rank 1's 1-CTA stream runs alone.
  - 4 = roles swapped (rank 1 issues the 2-CTA MMAs; `tc5x_cg2b_3`).
- **Library and runner:** `cg2blib.py` (cfg rows, items, decode, summaries), `sw_run.py <set>`.
- **Per-rung data** is stored in every `res_*.json`: `ladder_mma`, `rung_done_med`, `rung_issue_med`, `rung_done_r1_med`, `rung_done_cl0_reps`, and per-cluster `done`. Raw batch returns are in `raw/*.json` with the outputs inlined.
- **The gate can fail, by exactly the predicted counts** (`res_ctl.json`):

| control | bad words per rank |
|---|---|
| expect ×2 | 74·128·W |
| W = N at M=128 | 303104 = 74·128·32 (`bad_val`) |
| W = N/4 at M=128 | 151552 (`bad_sent`) |
| positive control | 0 / 0 |

### Part 1: corrected grid and the laws
- **Grid with the gate** (`res_grid.json`, `ana_grid.json`): 128/128 cells pass on both ranks in all 74 clusters, with nmma and tags OK.
  - Kinds: SS bf16/e4m3/s8/mxf8/mxf4/nvf4 and TS bf16/nvf4, at M=128/256 × N=16..256.
  - Every old slope reproduces exactly (`d_old = 0`). So the old numbers were right even though the old kernel had no gate.
- **Footprint at M=128:** exactly N/2 columns × 128 lanes per CTA on both ranks (`ctl_W_eq_N`, `ctl_W_eq_N4`).
- **TS laws hold everywhere tested:**
  - TS M256 = max(12, N/2) and TS M128 = max(13, 10+N/8, N/4) are CONFIRMED.
  - That covers 32/32 cells in `res_grid.json` and `res_grid2.json` (bf16/nvf4 at all multiples of 16 from 16 to 256).
  - It also covers 48/48 cells for e4m3/s8/mxf8/mxf4 TS (`res_ts4.json`). These four TS kinds had never been tested in 2-CTA; all run and pass the gate.
- **SS M128 = max(17+N/8, N/4) is REFUTED.**
  - N=112 gives 30 and N=128 gives 32 in all 6 kinds, against 31 and 33 from the law (`res_legal_n.json`, `res_grid2.json`).
  - Full sequence for N = 16..256 in steps of 16: 19, 21, 23, 25, 27, 29, 30, 32, 36, 40, 44, 48, 52, 56, 60, 64.
  - A descriptive fit, max(N/4, 16+N/8+[N≤96]), matches all 86 dense SS M128 cells. It was fitted to these data, not predicted.
- **SS M256 = max(39, 35+N/8, N/2) is REFUTED** (71/86 hits):

| N | measured cy/MMA | law |
|---|---|---|
| 16, 32 | 39 | 39 |
| 48 | 41 | 41 |
| 64 | 43; block-scaled 43.337 | 43 |
| 80 | 45.337 (bf16/e4m3/s8); 46.000 (block-scaled) | 45 |
| 96 | 49.332, all kinds | 48 |
| 112–256 | N/2 | N/2 |

- **Not a shared-memory layout effect.** Every law-missing rate is identical with no swizzle (SBO 256 or 512) and with 32B, 64B and 128B swizzle, all gated (`res_layout.json`, 40 cells).
- **Legal shapes and kinds:**
  - Every N that is a multiple of 16 is legal.
  - f16, tf32, e5m2, e2m3, e3m2, e2m1 and u8 are legal in 2-CTA, pass the gate, and run at the bf16 rates (`res_legal_kind.json`).
- **Peer (rank 1) completion:**
  - Its completion slope equals rank 0's in every cell.
  - The peer's mbarrier sees the arrival about 10 cy after the issuer's. The median over 74 clusters is 9.0–10.9 cy for one MMA and 10.75–11.5 cy for ladder rungs (`swap_lag.json`).
  - That figure comes from averaging the normal and swapped-role runs, which cancels a −5..−9 cy bias in the ping-pong clock offset. It assumes the hardware lag is the same in both directions.
  - Without the swap, the ping offset alone is only good to about ±10 cy, and the error depends on the kernel.
- **The odd CTA can issue 2-CTA MMAs** (rank 1, `res_swap.json`): slopes, timestamps, issuer latency and the gate are identical to rank-0 issue.
- **Single-MMA latency, measured as commit→arrival (t2 − tc)** (`latency_fit_ca.json`):

| form | commit→arrival (cy) |
|---|---|
| SS M256 | 102+N/2 (N=16: 114) |
| SS M128 | 81+3N/8 for N≤128; 97+N/4 for N≥128 |
| TS M256 | 70+N/2 (N=16: 82) |
| TS M128 | 78+N/4 |

  - Kind offsets: e4m3 0, block-scaled +3, s8 −3, TS nvf4 +3.
  - The time from t0 to the observed arrival adds the instrument's own issue+commit time: 34–36 cy, or 51 cy for s8 in this build.
- **Old per-kind intercept offsets are REFUTED as a hardware property.** The old run gave e4m3 −3 and s8 +3. This build gives e4m3 −2, s8 +12 and block-scaled +1 (`icpt_check.txt`). The difference comes from the generated code, so commit→arrival is the quantity to compare across kinds.

### Part 2: non-integer rates and the slow clusters
- **The non-integer rates are exact 3-MMA cycles** (`stamps_grid.txt`, `res_odd.json`). Per-MMA issue stamps show this in all 74 clusters and all kinds:

| cell | issue pattern | cycle |
|---|---|---|
| M256 N96 | (50, 49, 49) | 148 cy per 3 MMAs = 49.333 |
| M256 N64, block-scaled | (44, 43, 43) | 130 cy per 3 MMAs = 43.333 |
| M256 N80 | 20×45 + 10×46 | 136 cy per 3 MMAs = 45.333 |

  - Completion times show the same cycle. Single-MMA loops with n = 96..103 give done(n+3) − done(n) = 148 for N96 (increments 48, 50, 50) and 130 for block-scaled N64.
  - Ladders whose lengths are not multiples of 3 (25/50/100/200, 31/62/124/248, and 32/48/80/112) all give 49.32–49.36 and 43.28–43.36.
  - Integer-rate cells complete in a 2-MMA alternation instead: M256 N64 bf16 goes 44/42 and M128 N96 goes 28/30.
- **Narrow TS issues in a strict 2-MMA alternation.** For example, bf16 M128 N16 alternates 8/18 and nvf4 alternates 10/16. Each pair sums to exactly 2× the slope.
- **The timestamps do not disturb the rate.** On cluster 0, the mean steady stamp interval equals the ladder slope in all 208 cells.
- **The slow clusters are whole TPC pairs, and the effect is 2-CTA-specific:**
  - They are SM pairs (16,17)…(30,31): rank 1 is always smid0+1 in every cluster.
  - In those pairs, the long interval of the narrow-TS alternation is +2 cy (8/20 instead of 8/18), which makes +1 cy/MMA. SS intervals are unchanged; only the intercept and latency rise, by +1 or +3.
  - In 1-CTA runs, SMs 16–31 behave exactly like every other SM (`sm1631_1cta_check.txt`).
  - Membership varies by board but always stays within SM ids 16–31: clusters 11–18 on boards b6192b85 and 2a00e67f; 11 and 13–18 on b22c5753 and 926ba22a; 12–18 on 091fcff5 and f70ddf7c. It is the same set whichever rank issues (`slow_cluster_boards.txt`).

### Part 3: legality (risky cells one per item, error codes exact)

| case | result | file |
|---|---|---|
| N%16 == 8 (N = 8, 24, 40, 56), SS and TS, M=128/256 | CUDA_ERROR_ILLEGAL_INSTRUCTION (715) | `res_legal_n.json`, `res_legal_ts.json` |
| N = 80…240 in steps of 16 | legal, gated | `res_legal_n.json` |
| M=64 2-CTA (SS bf16/e4m3/nvf4, TS bf16, sparse) | 715 | `res_legal_m64.json` |
| `UTCHMMA.2CTA.WS` (assembles), SS/TS, M = 32/64/128/256 | 715 | `res_legal_ws.json`, `res_wsctl.json` |
| Control: same cubin with only bit 83 cleared (132 MMA words, re-disassembled) | runs and passes the gate | `ws_edit_report.json`, `res_wsctl.json` |
| Sparse bf16/e4m3/s8/tf32 SS and bf16 TS, M=128/256 | legal, gated | `res_legal_sp.json` |
| Sparse block-scaled (mxf8, nvf4), M=128 | 715 | `res_legal_sp.json` |
| Sparse block-scaled (mxf8, nvf4), M=256 | legal (52 cy at N=64) | `res_legal_sp.json` |

- Sparse footprints: M=256 is all lanes × N columns; M=128 is lanes with lane%32<16 × N columns.
- Sparse rates, SS: M128 N64 = 39 cy, M256 N64 = 51 cy, N256 = 128 cy.
- Sparse rates, TS: N64 = 32 cy and N256 = 128 cy, at both M.

### Part 4: does a 2-CTA stream occupy the peer SM's tensor pipe?
**Yes. Rank 1's own MMAs wait behind it, and long concurrent streams deadlock.**
- **Rank 1 alone (mode 2) is fine.** Rank 1 can issue cta_group::1 MMAs into its half of a cta_group::2 allocation. They run at the 1-CTA law rates and pass the gate (`res_conc.json`).
- **One overlapping 16+16 burst completes** (`ana_concdiag3.json`; 5 shapes, 67/74 clusters overlap):
  - The 2-CTA burst finishes at its solo time.
  - Rank 1's 1-CTA burst queues behind it, and its issue is back-pressured. For M256 N128: the peer burst finishes at 2090 cy against 1130 solo, and its issue takes 1600 cy against 661.
  - The pair finishes only about 100–125 cy sooner than running the two bursts back to back.
- **Longer concurrent streams hang.** Bursts of 32 or more MMAs, or 12 back-to-back 16+16 bursts with commit+wait between them, end in WorkerTimeoutError at 4–5 s with no CUDA error code. This happened in every shape (`res_conc.json`, `res_concdiag.json`, `ana_concdiag3.json`).
  - The salvage snapshots show each cluster completed a variable number of bursts before hanging.
  - The counts are uncertain by ±1 burst: rank 0 always shows exactly 2 more bursts written than rank 1, which most likely means the hung SM's last stores had not reached memory yet.
- **Restart lag in mixed mode.** After the first burst, rank 1 starts each new burst about 1000 cy after rank 0, against about 40 cy in mode 0. The cause is not determined.
- **Not evaluated:** steady-state throughput of long concurrent streams, because they hang.

### Things to watch
- `concdiag2_salvage.txt` and `concdiag2_bursts.txt` were computed from salvage data that expired after 300 s and was never saved into the raw file, so they cannot be re-derived. `concdiag3` replaces them with the salvage stored inline. `cg2blib.run_items` now does that automatically.
- The single-MMA "short" loop costs 30 cy per iteration. Odd-length n-sweeps are therefore only meaningful where the MMA takes more than 30 cy; narrow TS falls below that.

### Not done
- Why the 3-MMA cycle and the M128 N=112/128 shortfall happen. They are characterised and shown not to depend on the smem layout, but not explained.
- Why mixed concurrent streams deadlock (commit or MMA queue) and what causes the ~1000 cy restart lag.
- Mixing cta_group::1 and ::2 MMAs from the issuing SM itself.
- An exact peer-arrival lag without assuming the two directions are symmetric.