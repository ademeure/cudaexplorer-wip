## Revalidation (CPU-only, 2026-10-12): throughput laws, value gate, §4a ladder, UTCCP, UR forwarding

Record state: checked against HEAD **6452bd15** (2026-10-12 08:47, "Checkpoint 2"). That commit replaced every `res_*`/`raw_*` file, persisted per-rung data, and moved the first-run outputs to `gen/run1/`. The scripts that check this are in `scratchpad/ver/`: `laws_v.py`, `bind_v.py`, `rungs_v.py`, `dump_v.py`, `fp6.py`, `cp_v.py` and `spread.py`. All of them only read `gen/`.

### 1. Throughput laws applied to every row
The four stores hold 338 rows: 323 numeric and 15 errors.

| file | rows | numeric | errors |
|---|---|---|---|
| `res_bf16_ss.json` | 48 | 48 | 0 |
| `res_fmt_ss.json` | 148 | 142 | 6 |
| `res_fmt_ts.json` | 100 | 100 | 0 |
| `res_fmt_ws.json` | 42 | 33 | 9 |

| README law | cells | hit | miss |
|---|---|---|---|
| SS M=64 `max(23,16+N/4,N/2)` | 32 bf16_ss + 54 fmt_ss | 86 | 0 |
| SS M=128 `max(39,32+N/4,N/2)` | 16 + 88 | 104 | 0 |
| TS dense: N=8→8, N=16→9, else N/2 | 74 fmt_ts | 74 | 0 |
| TS block-scaled, floor 12 | 26 fmt_ts | 26 | 0 |
| WS M=32 `12+N/4` | 9 SS + 2 TS | 11 | 0 |
| WS M=64 `16+N/4` | 9 SS + 2 TS | 9 | **2** |
| WS M=128 48/74/138 | 9 SS + 2 TS | 10 | **1** |
| **total** | 323 | **320** | **3** |

**Misses**, as (form, kind, M, N, measured, predicted), all from `res_fmt_ws.json`:
- (hws_ts, bf16, 64, 64, 28, 32)
- (hws_ts, bf16, 64, 128, 44, 48)
- (hws_ts, bf16, 128, 64, 42, 48)

All three are WS with A in TMEM. The README WS rows do not separate SS from TS.

**Binding terms:**
- SS64: floor 22, M+N 14, tie 6, N/2 44.
- SS128: floor 21, M+N 46, tie 9, N/2 28.
- TS dense: N8 5, N16 8, N/2 61.
- TS block-scaled: floor 4 (3 at N=16, 1 at N=8), tie at N=24 1, N/2 21.

**Other per-row checks:**
- `resid` is 0.0 in 323/323.
- `cy_min == cy_max` in 323/323.
- `cy` is an integer in 323/323.
- `nctas` = 148 everywhere.
- `issue_cy` ≠ `cy` in one cell only: i_ts s8 M64 N8, 7.985 vs 8.0. The cause is a first-rung offset: `rung_issue_med` = 256/507/1019/2043, so rungs 2 to 4 step exactly 8/MMA.
- Boards: four distinct B200s for the MMA stores (`raw_*.json` `gpu.uuid`):

| store | uuid prefix |
|---|---|
| bf16 | 339db024 |
| fmt_ss | b9bf953b |
| fmt_ts | b80fe5f0 |
| fmt_ws | ae326f7f |
| cp | 85654701 |

  All ran at 1965 MHz post-batch. The first-run boards bfb76fd2, f54e7d09, 8330cdbb and 8fced409 exist only in commit a316e096.

**Errors (15), all `CUDA_ERROR_ILLEGAL_INSTRUCTION`:**
- Block-scaled at M=64: SS mxf8, mxf4 and nvf4 at N=16 and 64. 6 of 6 trapped. TS was not tested.
- WS N∈{16,32,96}: bf16 SS at M=32, 64 and 128. 9 of 9 trapped. Only bf16 SS was tested.

N=8/24/40 at M=128 is legal with bad=0:

| cells | N | cy |
|---|---|---|
| h_ss bf16, q_ss e4m3, qs_ss mxf8, o4_ss nvf4 | 8 / 24 / 40 | 39 / 39 / 42 |
| h_ts bf16 | 8 / 24 | 8 / 12 |
| o4_ts nvf4 | 8 / 24 | 12 / 12 |

### 2. Value gate: 63 of 323 cells have nonzero `bad` (the README says every cell passes)

| group | cells | bad per CTA | cause |
|---|---|---|---|
| h_ss bf16 M=64 (`res_bf16_ss.json`) | 32 | 128 (64 threads × 2 checks) | The HEAD run used `tc5_mma_all` (sha 4058496f…, `tcmma_all.cu`, which has the live mask at :205). `sw_bf16.py` never passes `half_lanes=True`. The first run (`run1/`, sha 6e09fa52… = `tcmma_h.cu`) had no mask at all. In the CTA0 dump, failures are exactly lanes 16–31 of each warp (they read 0x0), and lanes 0–15 = 23120 = 16·1445. Harness artifact; the timings are valid. |
| q_ss e2m3 / e3m2 / e2m1 (`res_fmt_ss.json`) | 12 | 128 (M=64, live lanes) / 256 (M=128) | v0/1445 = **8.5 / 40.28125 / 16.0** per MMA, against 32 wanted. This equals the packed fp6/fp4 decode of the `kinds.py` fills (0x08/0x0c/0x02). An 8-bit container would give 32. The record's own `sem3_result.json` fixes the layout as "chunk16": 16 elements LSB-first in the first 12/8 B of each 16-B chunk. That is numerically identical here. The fills are wrong; the arithmetic is right. |
| WS: {h,q,i}ws_ss M=32 ×3 N and M=64 N=128/256; hws_ts M=32/64 (`res_fmt_ws.json`) | 19 | 128 | In the CTA0 dump, col 0 is correct in all 128 lanes and col N−1 is 0x0 in all 128 lanes. `sem4_result.json` shows that .ws D occupies N/4 columns (M=32), N/2 (M=64) and N (M=128). So `check_col=N−1` is wrong for WS M=32/64. WS M=64 N=64 passes for SS (3/3) but fails for TS (single-cell item). The SS pass is plausibly stale TMEM: M32 N256 wrote cols 0..63 with the same k·1445 one cell earlier in the same item, at the same `d_rel`. So `bad=0` does not prove a cell wrote the location it checks. |

The E0038 refutation (M64 N8 runs at 23 cy) holds on fmt_ss f16, tf32, e4m3, s8 and u8 (bad=0). It also holds on bf16, whose lanes 0–15 are correct.

### 3. Rule 4a: per-rung data is present at HEAD, and every slope re-derives exactly

| store | slopes | per-rung data | re-derived exactly from raw | `experiment_ladder.classify` |
|---|---|---|---|---|
| bf16_ss | 48 | `raw_bf16_ss.json`: 4 inline zlib+b64 outputs, 1,818,624 B; `res` has `ladder_mma`, `rung_done_med`, `rung_issue_med`, `rung_done_cta0_reps` | 48/48 | NO-ARRAY 48 |
| fmt_ss | 142 | 28 outputs, 5,380,096 B | 142/142 | NO-ARRAY 142 |
| fmt_ts | 100 | 15 outputs, 3,788,800 B | 100/100 | NO-ARRAY 100 |
| fmt_ws | 33 | 9 outputs, 1,250,304 B | 33/33 | NO-ARRAY 33 |
| cp | 16 | `raw_cp.json`: 16 outputs, 37,888 B each | 16/16 (cy_per_copy, single_done) | NOT-A-RATE |

- **Ladder:** 2/4/8/16 × 16 = 32/64/128/256 MMAs, 3 reps. For cp, 8/16/32/64 copies.
- **What re-derives** (`rungs_v.py`, from the per-CTA words): cy, cy_min, cy_max, icpt, resid, issue_cy, bad, single_done and rung_done_med, all exact in 323/323.
- **Examples:**

| cell | rung_done_med (cy) | slope | icpt |
|---|---|---|---|
| h_ss bf16 M64 N8 | 805 / 1541 / 3013 / 5957 | 23 | 69 |
| hws_ts M128 N64 | 1404 / 2748 / 5436 / 10812 | 42 | 60 |
| o4_ts nvf4 N24 | 456 / 840 / 1608 / 3144 | 12 | — |

- **No jitter:** all 191,216 (cell, CTA, rung) rep triplets are bit-identical, and the cross-CTA spread of the rep-median is 0 cy in every cell.
- **One CTA per SM:** smid takes 148 distinct values (0..147) in every cell.
- **README sentence:** "the per-rung data is in `gen/raw_*.json`" is true at HEAD. It was false at a316e096, which held only volume-blob references.
- **cp:** `res_cp.json` still stores no icpt or resid. From raw, icpt is 48 (47 for 4x256b, 44 for 32x128b_x4) and resid is 0.
- **Lint blind spot (still open):**
  - `survey()` globs only `<record>/*.json` and the `records` key, so E0580 scores 0 debt and is absent from `ladder_debt.json`.
  - `classify()` only recognises `per_warp[].elapsed` plus a list-valued `reps`/`M`, so it reports NO-ARRAY for rows that do carry rung arrays.
  - `cy_per_copy`, `cy_per_mma_SM` and `ld_cy_per_op` are not in `RATE_KEYS`.

### 4. Better laws
- **SS (non-WS):** `cy = max((M+max(N,28))/4, N/2)` fits 190/190 and matches the README law.
  - D-tier reading: a 32-B K-slice per row, so (M+N)·32 B per MMA at 128 B/cy.
  - Support: `res_mm2_coll.json` A_KEEP h_ss equals the TS law at 9/9 points (8, 9, 16, 32, 64). A_LAST equals plain.
- **WS:** `cy = max(12+N/4, (M+N)/4 [A in smem only], N/2+10 [M=128 only])`.
  - It fits 33/33 in `res_fmt_ws.json` and 9/9 `res_mm2_coll.json` plain hws_ss rows, and removes all 3 misses.
  - This is an in-sample fit only.
  - `max(48,10+N/2)` also fits M=128 SS. The two separate only at N=72 (50 vs 48) and N=80 (52 vs 50); .ws legality there is untested.
- **"Issue-limited" is contradicted:** in `res_mm2_multi.json` (47 cells), per-SM cy does not change with 1, 2 or 4 issuers (e.g. 39 SM-cy with 39/78/156 per warp). All 47 cells match the SS/TS laws.

### 5. UTCCP (`res_cp.json`; recomputed from `raw_cp.json`)

| shape | cy/copy (both LBO/SBO) | single | source B / copy | TMEM B / copy | source B/cy | TMEM B/cy |
|---|---|---|---|---|---|---|
| 128x256b | 64 | 112 | 4096 | 4096 | 64 | 64 |
| 128x128b | 32 | 77 | 2048 | 2048 | 64 | 64 |
| 64x128b _0213 / _0123 | 16 | 77 | 1024 | 2048 (×2) | 64 | 128 |
| 32x128b_x4 | 8 | 77 | 512 | 2048 (×4) | 64 | 256 |
| 4x256b | 6.625 | 77 | 128 | 128 | 19.3 | 19.3 |
| 128x256b_u4 / _u6 | 64 | 112 | not decoded (src_words 0) | — | — | — |

- Every README number is confirmed. Fill the empty rate cells: every shape except 4x256b moves 64 B/cy of source data, so replication is free.
- The issue slope equals the done slope in 16/16 cells, so the issuer is back-pressured.
- 4x256b runs at 53 cy per 8-copy loop iteration. Whether that is the loop or the UTCCP pipe is NOT-DETERMINED. A 32-copy unrolled body, or a body with NOP padding, would settle it.

### 6. UR forwarding (`rl_*.json`)

| consumer | R2UR | UIADD3 | UMOV | file |
|---|---|---|---|---|
| UTCHMMA / UTCIMMA / UTCQMMA | 6 | 2 | 1 (smallest stall tested) | rl_hmma, rl_imma, rl_qmma |
| STTM | 12 | 8 | 2 | rl_sttm |
| UTCCP | 12 | 8 | 2 | rl_utccp |
| LDTM (binary-patched, stall 1–15) | 12 | 8 | 2* | rl_ldtm |

- Confirmed. Every transition is monotone. tbase = 0 in the 5 non-LDTM files.
- \*LDTM UMOV: from stall 2 up it reads the sentinel 0x7fc0dead (col 128). "NEW" is inferred.
- Each point is a single run on one CTA (grid=1), with no device id. There is no UTCOMMA consumer.
- The script that produced `rl_ldtm.json` is not committed.
  - edit2 differs from edit in exactly 45 words, each the LDTM right after a producer, with the SB3 wait cleared (bit 119, mask 8→0).
  - The record does not say which cubin ran.
- Only LDTM was binary-edited. The other consumers used assembler-pinned stalls with 22 distances up to 40, so the README's "Stall bits were binary-edited" overstates.

### 7. Background-run counts in the README are wrong

| store | README says | actual rows | errors |
|---|---|---|---|
| mm2_multi | 48/48 | 47 | 0 |
| mm2_coll | 46/46 | 45 | 0 |
| mm2_lat | 73/73 | 72 | 0 |
| cg2 | 141/141 | 138 | **10 ILLEGAL_INSTRUCTION** |

The README figures are log line counts. tm_b (87 rows: 76 ran, 11 failed) is correct.
