### Single-MMA latency: LDTM-poll probe and commit-observed completion

Sources:
- `gen/res_mm2_lat.json` and `gen/mm2_lat.log`. The content was last changed in commit a316e096.
  - HEAD 6452bd15 re-ran the sweep and reproduced it exactly: `gen/run1/res_mm2_lat.json`, `gen/rep_sw_mm2_py_lat.log` and the per-sample `gen/raw_mm2_lat_0.json` all have 0 diffs.
  - The superseded checkpoint version is `git show 3dab2855:…/gen/res_mm2_lat.json`, called **old** below.
- `gen/res_fmt_{ss,ts,ws}.json` and `gen/res_bf16_ss.json`.
  - These are the current HEAD versions. The current `res_bf16_ss.json` was built from cubin tc5_mma_all (patch 3), the same cubin as `res_fmt_ss`.
  - The first-run version built from tc5_mma_h (patch 5) is `gen/run1/res_bf16_ss.json`.
- Code:
  - `gen/gen_mma2.py` (`latency_kernel`);
  - `gen/sw_mm2.py` (the `lat` branch);
  - `gen/gen_mma.py` (the "short" block);
  - `gen/sweep.py` (`summarise`).

**What the probe measures.** The probe runs in warp 0:
1. `CS2R t0`.
2. One MMA with `!UPT` into D. D was pre-filled with the sentinel 0x7fc0dead.
3. A poll loop: `LDTM` at col `probe` for lanes 0–31, `IADD3 polls`, `ISETP`, `VOTE.ANY`, `ISETP`, `@VP2 BRA`. It repeats until any lane differs from the sentinel.
4. `CS2R t1`, then `UTCBAR`, a `TRYWAIT` spin, and `CS2R t2`.

The recorded fields are first_visible = t1−t0, commit_wait = t2−t0, and polls = the loop count.

Sampling and spread:
- Per cell there are 148 CTAs × 8 reps. Reps 0–1 are dropped and each field is the median of the remaining 888 samples.
- `raw_mm2_lat_0.json` shows min = max over all 1184 samples, including the dropped reps, for fv, cw and polls in all 72 cells. There is zero spread.
- D's value is not checked; the only test is "differs from the sentinel".

The sweep has 72 cells (the log prints `items 10 cells 72`) and 0 errors. Grid:
- forms h_ss, h_ts, q_ss, i_ss, qs_ss, o4_ss;
- M128 with N ∈ {16, 64, 128, 256}, plus M64 with N ∈ {16, 128, 256} for the non-scaled forms;
- probe ∈ {0, N−1}.

**Not covered:** o2, q/i/qs/o4 in TS form, any .WS form, M64 N64, N < 16, interior columns, and lanes beyond 0–31.

#### 1. first_visible is a poll-grid value, not a latency

Fit per form: first_visible = c + P·polls (`gen/res_mm2_lat.json`).

| form | fit | max resid | c (median of fv−52·polls) |
|---|---|---|---|
| h_ss | 3.82 + 52.01·polls | 0.86 | 4 |
| h_ts | 2.10 + 51.93·polls | 0.90 | 2 |
| q_ss | 3.49 + 51.47·polls | 1.10 | 2 |
| i_ss | 9.82 + 52.01·polls | 0.86 | 10 |
| qs_ss, o4_ss | 1.10 + 52.19·polls | 0.68 | 2 |
| all forms pooled | 3.82 + 51.99·polls | **6.23** (i_ss M128 N256 c255) | — |
| old run (qs/o4, 16 cells) | 5.06 + 33.82·polls | 0.53 | 4 |

- **Resolution.** A column is only resolved to within one poll period (P = 52 cy now, 34 cy in the old run). It became visible somewhere in (fv−P, fv], measured in the loop-exit frame.
- **Kind offsets move the exit timeline, not the poll count.** Per cell, at equal poll count against h_ss:

  | form | offset vs h_ss |
  |---|---|
  | i_ss | +6 in all 14 cells |
  | qs_ss, o4_ss | −2 in all 8 cells |
  | h_ts | −2 or −3 |
  | q_ss | −1 at col 0, −3 at col N−1, −2 at M64 N16 |

  A visibility delay alone could only change the poll count. The constant offset (i_ss +6 at polls 2–5) points to an issue-side shift of the loop timeline. The cause is NOT-DETERMINED.

#### 2. Cells: fv (polls)

From `gen/res_mm2_lat.json`; the old rows are from the old file. cw is commit_wait.

| form | M | N16 c0 | N16 c15 | N64 c0 | N64 c63 | N128 c0 | N128 c127 | N256 c0 | N256 c255 | cw N256 c0 | cw N128 c0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| h_ss bf16 | 128 | 159 (3) | 160 (3) | 159 (3) | 160 (3) | 160 (3) | 212 (4) | 160 (3) | 264 (5) | **230** | 206 |
| h_ss bf16 | 64 | 108 (2) | 108 (2) | — | — | 108 (2) | 160 (3) | 108 (2) | 264 (5) | **214** | 154 |
| h_ts bf16 | 128 | 106 (2) | 106 (2) | 106 (2) | 157 (3) | 106 (2) | 158 (3) | 106 (2) | 210 (4) | **196** | 152 |
| h_ts bf16 | 64 | 106 (2) | 106 (2) | — | — | 106 (2) | 158 (3) | 106 (2) | 210 (4) | **196** | 152 |
| q_ss e4m3 | 128 | 158 (3) | 157 (3) | 158 (3) | 157 (3) | 159 (3) | 209 (4) | 159 (3) | 261 (5) | **227** | 205 |
| q_ss e4m3 | 64 | 106 (2) | 106 (2) | — | — | 107 (2) | 157 (3) | 107 (2) | 261 (5) | **211** | 153 |
| i_ss s8 | 128 | 165 (3) | 166 (3) | 165 (3) | 166 (3) | 166 (3) | 218 (4) | 166 (3) | 270 (5) | **235** | 212 |
| i_ss s8 | 64 | 114 (2) | 114 (2) | — | — | 114 (2) | 166 (3) | 114 (2) | 270 (5) | **219** | 160 |
| qs_ss mxf8 / o4_ss nvf4 | 128 | 157 (3) | 158 (3) | 157 (3) | 158 (3) | 158 (3) | 210 (4) | 158 (3) | 262 (5) | **228** | 204 |
| old qs/o4 | 128 | 106 (3) | 106 (3) | 107 (3) | 140 (4) | 107 (3) | 174 (5) | 107 (3) | 242 (7) | **228** | **164** |

How the cells behave:
- **Same poll count across SS kinds.** For a given (M, N, col), every SS kind takes the same number of polls; kind only shifts fv by c.
- **Column 0 does not depend on N.** Col 0 takes 2 polls for M64 SS and for TS at both M, and 3 polls for M128 SS, at every N from 16 to 256.
- **The M jump is one poll period.**
  - The M64→M128 jump in fv (+51/+52) is exactly one poll period.
  - The underlying M offset in visibility time is only bounded. With b = 0.5 fixed, the poll counts allow an M128 visibility offset of about 13–35.5 cy.
  - The 16 cy seen in commit_wait (§3) lies inside that range but is not separately measured for visibility.

#### 3. commit_wait law

commit_wait = max(fv + 46, a_lat + N/2). It holds in **72/72** current cells and **16/16** old cells.

Caveats:
- The 10 a_lat values are cw(N256, c0) − 128, taken from the only 10 completion-limited cells, so that branch fits by construction.
- In the current run the N/2 slope is not tested. Any slope ≥ 0.5 anchored at N256 also gives 72/72.

What the cells show:
- In 62/72 cells (old: 12/16), t2−t1 is exactly 46: the wait is commit-latency-limited.
  - Whether the MMA had already finished at t1 is NOT-DETERMINED.
  - In the 10 N128 c0 cells, a_lat + N/2 exceeds fv by 4–42 cy.
- In 10 cells (N256 c0) the wait is completion-limited.
- The old run adds N128 c0 = 164 as a completion-limited cell: 228−164 = 64 = 128/2. This is the only lat-probe evidence for the N/2 slope. The fmt sweeps (§5) confirm N/2 for SS.

Intercepts a_lat, taken from the bold cells and compared with the single_done intercepts (§5):

| form/kind | a_lat M64 / M128 | fmt single_done a | lat − fmt |
|---|---|---|---|
| h_ss bf16 | 86 / 102 | 88 / 104 (f16, tf32 in `res_fmt_ss`; bf16 in current `res_bf16_ss`) | −2 |
| q_ss e4m3 | 83 / 99 | 85 / 101 | −2 |
| i_ss s8 | 91 / 107 | 91 / 107 | **0** |
| qs_ss mxf8, o4_ss nvf4 | — / 100 | — / 102 | −2 |
| h_ts bf16 | 68 / 68 | 70 / 70 | −2 |

M128 − M64 = 16 for SS of every kind that has M64 cells. TS does not depend on M.

#### 4. Column law

- **Feasible slope.**
  - Fit V'(c) = A_g + b·c, with one intercept per (form, M) held constant across N, to the poll intervals (fv−P−1, fv+1].
  - A common b is feasible for b ∈ [0.426, 0.557] in the current run and [0.417, 0.670] in the old run.
  - With one intercept per (form, M, N) the ranges widen to [0.401, 0.611] and [0.389, 0.670].
  - b = 0.5 is feasible in every group.
- **Unified model.** polls = ⌈(a_lat + δ + c/2 − c_form)/52⌉ and fv ≈ c_form + 52·polls (±1).
  - Current run: it reproduces **72/72** poll counts for δ ∈ [7.5, 10.5] (fine grid (7.0, 10.5]).
  - Old run (P = 34, c = 4): 16/16 for δ ∈ [−19, −1.5].
  - At δ = 7 there are 8 misses, at δ = 12 there are 3, and at δ = 0 there are 21.
- **Writeback is progressive.**
  - Col 0 exits at the same poll for N16 and N256, while commit_wait grows from 154 to 214 (h_ss M64).
  - Assuming κ (completion → observed) ≤ 46, the N256 MMA finished at or after 168, so col 0 was readable ≥ 60 cy before the MMA finished.
  - The old qs/o4 N256 cell gives ≥ 75 cy (107 vs 228).
- **Absolute visibility time: NOT-DETERMINED.** The LDTM-sample→exit delay e and κ are not separately measured.

#### 5. single_done (fmt / bf16 harness: t0 → one MMA with UPT → loop tail → UTCBAR → wait)

single_done equals single_min in all 323 cells that ran.

| group (file) | law (cy) | cells | misses |
|---|---|---|---|
| SS f16/tf32/bf16 (`res_fmt_ss`) | 88 + 16·[M128] + N/2 | 39 | 0 |
| SS e4m3/e5m2/e2m3/e3m2/e2m1 (`res_fmt_ss`) | 85 + 16·[M128] + N/2 | 37 | 0 |
| SS s8/u8 (`res_fmt_ss`) | 91 + 16·[M128] + N/2 | 36 | 0 |
| SS mxf8/mxf4/nvf4, M128 (`res_fmt_ss`) | 102 + N/2 | 30 | 0 |
| SS bf16 (`res_bf16_ss`, current, cubin tc5_mma_all) | 88 + 16·[M128] + N/2 | 48 | 0 |
| (first run `run1/res_bf16_ss`, cubin tc5_mma_h) | 89 + 16·[M128] + N/2 | 48 | 0 |
| TS bf16/tf32, M64 = M128 (`res_fmt_ts`) | max(78, 70 + N/2) | 38 | 3: N24 (78 vs 82) for bf16 M64, bf16 M128, tf32 M64 |
| TS e4m3 | max(77, 69 + N/2) | 18 | 1: M64 N24 (77 vs 81) |
| TS s8 | max(84, 75 + N/2) | 18 | 1: M64 N24 (84 vs 87) |
| TS mxf8/mxf4/nvf4, M128 | max(77, 72 + N/2) | 26 | 9: N16 (77 vs 80) ×3; N192 (170 vs 168) and N256 (202 vs 200) ×3 kinds each |
| WS h/q/i SS, M32 (`res_fmt_ws`) | 82 / 79 / 85 + N/4 | 9 | 0 |
| WS h/q/i SS, M64 | 90 / 87 / 93 + N/4 | 9 | 0 |
| WS h/q/i SS, M128 | 104 / 101 / 107 + N/2 (same as SS) | 9 | 0 |
| WS TS bf16, M32 and M64 | 72 + N/4 | 4 | 0 |
| WS TS bf16, M128 | 70 + N/2 (same as TS) | 2 | 0 |

Totals: 223/223 SS and WS cells fit exactly; 86/100 TS cells fit, with |resid| ≤ 4.

Two notes on these laws:
- **Non-scaled TS has a zero-miss law.** For h/q/i TS, max(F, a + 8·⌊N/16⌋) fits 74/74 cells: N24 behaves like N16.
- **The current and first-run bf16 tables differ.** Current `res_bf16_ss` differs from `run1/res_bf16_ss` by −1 cy in single_done and icpt in all 48 cells (cy identical), because the cubin changed.

The 15 errors are all CUDA_ERROR_ILLEGAL_INSTRUCTION, and they are the expected traps:
- block-scaled M64 at N16/N64 (6 cells);
- hws_ss at N ∈ {16, 32, 96} (9 cells).

#### 6. Against the README

| README claim | verdict |
|---|---|
| single MMA 89+N/2 (M64), 105+N/2 (M128) | **Not reproduced by any current file.** It is exact only on the first-run `run1/res_bf16_ss.json` (tc5_mma_h cubin, now lost). Current files give f16/tf32/bf16 88/104 in both `res_fmt_ss` and `res_bf16_ss` (−1, all 48 bf16 cells). This contradicts README checkpoint 2's "0 differences in single_done". Other kinds: all f8f6f4 −4, s8/u8 +2, block-scaled (M128) −3. WS M32/M64 do not follow it: they scale as N/4. The lat harness is a further −2 (s8: 0). |
| TS ≈ 70+N/2 | Exact for bf16/tf32 at N=16 and N ≥ 32. At N ≤ 24 it is floored at 78. e4m3 is −1, s8 +5, block-scaled +2 (+4 at N ≥ 192). |
| LDTM-poll ≈107 + 0.53·col (nvf4 M128 N256: col 0 at 107, col 255 at 242) | **Stale.** It matches the *old* file: residuals 0/−1 in 14 cells and −9 in the two N16 c15 cells. Against the current `gen/res_mm2_lat.json` the residuals are +17.6 to +51 in all 16 scaled cells; the current values are col 0 = 158 (3 polls) and col 255 = 262 (5 polls). In the old run, 107 and 242 are poll-grid points F(3) and F(7) (P = 34, c = 4), and 0.53 is a two-point slope between them. The feasible slope range is 0.417–0.670, and 0.5 is consistent with the commit slope. |
| latency probe "73/73" | The file and log hold **72** cells. The log has 73 lines including the header. |

**Best model (commit frame, t0 = CS2R just before the MMA):**
- T_done = a(form, kind, M) + N/2 for SS and M128 WS.
- T_done = a(form, kind, M) + N/4 for WS at M ≤ 64.
- TS adds a floor to a + N/2. For h/q/i TS, N is rounded down to a multiple of 16.
- The intercepts are in §5 (current files).
- D column c becomes LDTM-visible at about T_done(N) − (N−1−c)/2 + δ, so the first columns land about N/2 cy before completion.
- In the current loop's exit frame δ ∈ [7.5, 10.5]; the absolute value of δ is NOT-DETERMINED.