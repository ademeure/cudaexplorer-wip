## Revalidation (CPU-only, 2026-10-12): throughput laws, value gate, §4a ladder, UTCCP, UR forwarding

Scripts: `<scratch>/{laws,bind,rl}.py`. They read only `gen/` and change nothing in the record.

### 1. Throughput laws applied to every row
The four stores hold 338 rows: 323 numeric and 15 errors (`gen/res_bf16_ss.json` 48, `res_fmt_ss.json` 148, `res_fmt_ts.json` 100, `res_fmt_ws.json` 42).

| README law | cells (file) | hit | miss |
|---|---|---|---|
| SS M=64 `max(23,16+N/4,N/2)` | 32 bf16_ss + 54 fmt_ss | 86 | 0 |
| SS M=128 `max(39,32+N/4,N/2)` | 16 bf16_ss + 88 fmt_ss | 104 | 0 |
| TS dense: N=8→8, N=16→9, else N/2 | 74 fmt_ts | 74 | 0 |
| TS block-scaled, floor 12 | 26 fmt_ts (qs/o2/o4) | 26 | 0 |
| WS M=32 `12+N/4` | 9 SS + 2 TS (fmt_ws) | 11 | 0 |
| WS M=64 `16+N/4` | 9 SS + 2 TS | 9 | **2** |
| WS M=128 48/74/138 | 9 SS + 2 TS | 10 | **1** |
| **total** | 323 | **320** | **3** |

**Misses**, as (form, kind, M, N, measured, predicted), all from `res_fmt_ws.json`:
- (hws_ts, bf16, 64, 64, 28, 32)
- (hws_ts, bf16, 64, 128, 44, 48)
- (hws_ts, bf16, 128, 64, 42, 48)

All three are WS cells with A in TMEM. The README WS row does not separate SS from TS.

**Every term of each law is exercised** (`bind.py`), counted as cells where only that term binds, or where two terms tie:
- SS M=64: floor 22, M/4+N/4 14, tie 6, N/2 44.
- SS M=128: floor 21, M/4+N/4 46, tie 9, N/2 28.
- TS dense: N8 5, N16 8, N/2 61.
- TS block-scaled: floor 4, tie 1, N/2 21.

**Other per-row checks:**
- `resid` is exactly 0.0 in 323/323 cells.
- `cy_min == cy_max` in 323/323.
- `cy` is an integer in 323/323.
- `issue_cy` differs from `cy` in one cell only: i_ts s8 M64 N8, issue 7.985 vs 8.0 (`res_fmt_ts.json`).
- `nctas` = 148 everywhere.
- The four runs used four different B200 boards (uuid prefixes bfb76fd2, f54e7d09, 8330cdbb, 8fced409, in the `raw_*.json` `gpu.uuid` fields), all at 1965 MHz post-batch.

**Errors (15), all `CUDA_ERROR_ILLEGAL_INSTRUCTION`.** These confirm two README legality claims:
- "Block-scaled kinds at M=64 trap": mxf8, mxf4 and nvf4 at N=16 and 64, SS form. 6 of 6 trapped. TS was not tested.
- "WS N∈{16,32,96} traps": bf16 SS at M=32, 64 and 128. 9 of 9 trapped. Only bf16 was tested.

"N=8/24/40 legal at M=128" holds with bad=0 for h_ss/bf16, q_ss/e4m3, qs_ss/mxf8 and o4_ss/nvf4 (N=8/24/40), and for h_ts/bf16 and o4_ts/nvf4 (N=8/24).

### 2. Value gate: 63 of 323 cells have nonzero `bad` (README says every cell passes)

| group | cells | bad per CTA | cause |
|---|---|---|---|
| h_ss bf16 M=64 (`res_bf16_ss.json`) | 32 | 128 (64 threads × 2 checks) | `tcmma_h.cu:198` has no half-lane live mask. `tcmma_all.cu:205` has `live=!(flags&4)\|\|lane<16`, and `sw_bf16.py` sets no half_lanes. Harness artifact. |
| q_ss e2m3 / e3m2 / e2m1 (`res_fmt_ss.json`) | 12 | 128 (M=64, every live lane) / 256 (M=128) | v0/1445 MMAs = **8.5 / 40.28125 / 16.0** per MMA, against 32 wanted. These equal the values you get by decoding the `kinds.py` fills (0x08, 0x0c, 0x02 per byte) as **packed** fp6 (4 values per 3 bytes, LSB-first) and **packed** fp4 (2 per byte). An 8-bit-container decode would give 32.0. The fills are wrong; the arithmetic is right. |
| WS: {h,q,i}ws_ss M=32 (×3 N), M=64 N=128/256; hws_ts M=32/64 (`res_fmt_ws.json`) | 19 | 128 | The gate reads col 0 and col N−1 in all 128 lanes. That fits WS M=32 / M=64 D occupying only N/4 / N/2 columns. WS **M=64 N=64 passes for SS (3/3) but fails for TS**. The TS cells ran as single-cell items. The SS pass is plausibly stale TMEM left by the M=32 N=256 cell earlier in the same item, which wrote the same value (k·1445). So `bad=0` does not prove a cell wrote the location it checks. |

### 3. Rule 4a: the ladder is in the code, the per-rung data was never committed

| store | slopes | per-rung arrays in record? | ladder | `experiment_ladder.classify` | re-derivable |
|---|---|---|---|---|---|
| bf16_ss | 48 | no: `raw_bf16_ss.json` outputs[1] is a Modal-volume blob reference only (4 blobs, 1,818,624 B) | code only (`cfglib.cfg` ladder=(2,4,8,16), nreps=3; x = 32/64/128/256) | NO-ARRAY 48 | 0 |
| fmt_ss | 142 | no (28 blobs, 5,380,096 B) | same | NO-ARRAY 142 | 0 |
| fmt_ts | 100 | no (15 blobs, 3,788,800 B) | same | NO-ARRAY 100 | 0 |
| fmt_ws | 33 | no (9 blobs, 1,250,304 B) | same | NO-ARRAY 33 | 0 |
| cp | 16 | no raw file at all (`sw_cp.py` never dumps raw); no icpt or resid kept | code only: (1,2,4,8)×8 copies, 3 reps | NOT-A-RATE (`cy_per_copy` is not a lint rate key) | 0 |

- **No slope can be recomputed: 0 of 339.**
- The README sentence "the per-rung data is in `gen/raw_*.json`" is false. The blob sizes match exactly: 64 words × 12 cells × 148 CTAs × 4 B = 454,656 B.
- **Mitigation, not a pass:** resid is 0.0 at 4 rungs in every CTA. A single-rung deficit would leave a nonzero residual, so the median rungs carry no rung-1 bias. For example, h_ss bf16 M64 N8 implies median rungs 806 / 1542 / 3014 / 5958 cy. Those are derived from the scalars, not measured.
- **Lint blind spot:** `experiment_ladder.survey()` globs only `<record>/*.json` and the `records` key. E0580 keeps everything in `gen/` under `summ`, so the lint scores it 0 debt, and it is absent from `ladder_debt.json`.

### 4. Better laws

- **SS (non-WS), compact form:** `cy = max((M+max(N,28))/4, N/2)`. It fits 190/190 and predicts the same values as the README law.
  - D-tier reading: every kind has a 32-B K-slice per row, so (M+N)·32 B per MMA is fetched at 128 B/cy.
  - Evidence for that reading: `res_mm2_coll.json` A_KEEP h_ss matches the TS law at 9/9 points (8, 9, 16, 32, 64).
- **WS general law:** `cy = max(12+N/4, (M+N)/4 [A in smem only], N/2+10 [M=128 only])`.
  - It fits 33/33 in `res_fmt_ws.json` and 9/9 `res_mm2_coll.json` "plain" rows, and removes all 3 misses (TS-WS M=64 gives 28/44; TS-WS M=128 N=64 gives 42).
  - This is an in-sample fit only.
  - For M=128 SS, `max(48, 10+N/2)` fits too. The two separate at N=72 (50 vs 48) and N=80 (52 vs 50), but only if those N are legal. If .ws allows only N∈{64,128,256} (tier D, and consistent with the 16/32/96 traps), the 3-point table is the whole law.
- **The "issue-limited" label is contradicted.** In `res_mm2_multi.json` (47 cells), `cy_per_mma_SM` does not change with 1, 2 or 4 issuing warps; for example h_ss M128 N16 gives 39 SM-cy with 39/78/156 per warp. All 47 match the README SS/TS laws.

### 5. UTCCP (`res_cp.json`, `cp.log`, identical)

| shape | cy/copy (both LBO/SBO pairs) | single | source B / copy | TMEM B / copy | source B/cy | TMEM B/cy |
|---|---|---|---|---|---|---|
| 128x256b | 64 | 112 | 4096 | 4096 | 64 | 64 |
| 128x128b | 32 | 77 | 2048 | 2048 | 64 | 64 |
| 64x128b _0213 / _0123 | 16 | 77 | 1024 | 2048 (×2) | 64 | 128 |
| 32x128b_x4 | 8 | 77 | 512 | 2048 (×4) | 64 | 256 |
| 4x256b | 6.625 | 77 | 128 | 128 | 19.3 | 19.3 |
| 128x256b_u4 / _u6 | 64 | 112 | not decoded | not decoded | — | — |

- Every README number is confirmed.
- Correction: fill the empty rate cells. Every shape except 4x256b runs at 64 B/cy of **source** data, so multicast replication costs nothing extra.
- 6.625 cy = 53 cy per 8-copy loop iteration. It may be bound by the loop or by issue; that is not determined.
- For u4/u6 the observer found 0 tagged source words; the decompression value mapping is still open.

### 6. UR forwarding (`rl_*.json`)

| consumer | R2UR | UIADD3 | UMOV | file |
|---|---|---|---|---|
| UTCHMMA / UTCIMMA / UTCQMMA | 6 / 6 / 6 | 2 / 2 / 2 | 1 / 1 / 1 (smallest stall tested) | rl_hmma, rl_imma, rl_qmma |
| STTM | 12 | 8 | 2 | rl_sttm |
| UTCCP | 12 | 8 | 2 | rl_utccp |
| LDTM (binary-patched, stall 1–15) | 12 | 8 | 2* | rl_ldtm |

- The README table is confirmed. Every transition is monotone: OLD below the threshold, NEW from the threshold up to stall 40 (15 for LDTM).
- tbase = 0 in all 5 non-LDTM files, which the "UMOV 0x80 = dnew" trick relies on.
- \*LDTM UMOV: from stall 2 up it reads the sentinel 0x7fc0dead (column 128), not the NEW marker, because UMOV writes an absolute 0x80. "NEW" is inferred from no longer reading OLD.
- Each point is a single run on one CTA, with no device id recorded.
- No UTCOMMA consumer was measured.
- The script that produced `rl_ldtm.json` is not committed. Of the two patched cubins, edit2 clears the LDTM consumer's SB3 wait (mask 8→0 at 45 instruction words); the record does not say which one ran.

### 7. Background-run counts in the README are wrong

The README's "x/x cells ran" figures are log line counts, not cells:

| store | README says | actual rows | errors |
|---|---|---|---|
| mm2_multi | 48/48 | 47 | 0 |
| mm2_coll | 46/46 | 45 | 0 |
| mm2_lat | 73/73 | 72 | 0 |
| cg2 | 141/141 | 138 | **10 ILLEGAL_INSTRUCTION** |

The tm_b figure (76 ran, 11 failed) is correct.