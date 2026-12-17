## ERRATUM 2026-10-12 — record maintenance: stale cross-references, the 14 two-CTA rates, reviewer-only (‡) numbers, unsaved producers, sha256-only raws

This record is SEALED and nothing above is edited. The entries below come from the "Record-maintenance items" of the
follow-up's triage (`triage_final.json`, not_measurable list; follow-up = **E0591**, `../E0591-tcgen05-gap-closure/`).
No GPU was used: every number here is recomputed on CPU from files of this record, from the scratch files its
`LARGE_ARTIFACTS.sha256` pins, or from git history. Scripts and outputs are in E0591 `maint_e0590/`, `review_num2/`
and `e0590_producers/` (the list is in E0591 `files_to_add.json`).

**Line numbers.** This record was sealed as E0589 and renumbered to E0590 (commit 1a3c8a37). The renumber added one
line to the Identity paragraph, so every line after line 6 is one below its pre-renumber position. Line numbers below
are those of the current README.

Verdicts: **WRONG** (the sealed text contradicts the evidence), **IMPRECISE** (true, but narrower or broader than
stated, or the count is incomplete), **FINE** (checked, no change).

---

### 1. `.ws` M=64 row "16 + N/4" — FINE

- Sealed (line 64): "SS: 12 + N/4 (M=32), 16 + N/4 (M=64), max(48, 10 + N/2) (M=128). TS: 12 + N/4 (M ≤ 64), max(42, 10 + N/2) (M=128) | 33/0 in-sample; TS branch 21/0 out of sample (round 3)".
- Also line 377 (H-04 REFUTED, 30/33) and line 1813 ("'WS, M=64: 16+N/4' (round 3): it also mispredicts .ws TS M64 at N256 (80 vs 76) … REFUTED for TS").
- The check reproduces all of it:
  - On the 21 round-3 .ws TS cells, the undivided law (M64 16+N/4, M128 48/74/138) scores 12/21. The 9 misses are the 7 M64 cells (hws_ts N256 76 vs 80; qws_ts and iws_ts N64/128/256 28/44/76 vs 32/48/80) and qws_ts/iws_ts M128 N64 (42 vs 48).
  - The SS/TS-split law of line 64 scores 21/21. On `gen/res_fmt_ws.json` the old law scores 30/33 and the split law 33/33.
  - SS M64 = 16 + N/4 holds 9/9 (hws/qws/iws_ss at N64/128/256: 32/48/80) [A:E0591 sm_100a@B200] (`maint_e0590/item1_checks.json` `1a_ws`).
- The still_open note ("README row not yet corrected") predates the final assembly; no change is needed.

### 2. "N = 8/24/40 are legal at M=128" and its kind::i8 exception — IMPRECISE (line 1819)

- Sealed (line 1819): "Legality "N = 8/24/40 are legal at M=128" does not hold for kind::i8. s8/u8 N40, and every N%16 == 8 with N ≥ 40, trap 715 in SS and TS at M64 and M128 (§3.3)."
- What was run [A:E0591 sm_100a@B200] (`x_misc2/res_item2.json`, `x_misc2/res_item2b.json`; `item1_checks.json` `1b_i8`):
  - All 28 i8 cells tried at N%16 == 8 with N ≥ 40 trap 715, and none ran.
  - "Every N%16 == 8 with N ≥ 40" was tried in one form only, i_ts s8 M128 (N40…248, 14 values).
  - The other forms were tried at subsets: i_ss s8 M128 at N40/56/72/248; i_ss and i_ts s8 M64 at N40/56/248; u8 i_ss/i_ts M128 at N40/248.
  - **u8 was never tried at M64** with N%16 == 8.
- Correction: "kind::i8 traps 715 at every N%16 == 8, N ≥ 40 cell tried (28/28): s8 SS and TS at M64 and M128, u8 SS and TS at M128 only. The rule is extrapolated to the untried (form, kind, M, N)." Lines 1053, 1360–1362 and 4233 already say this correctly; line 1819 and the headline (line 71, "New traps: i8 at N%16 == 8 with N ≥ 40") generalise it.
- Related scope note (line 1363, "i8 N8 and N24 run: i_ts M128 at 8 and 12 cy, and s8/u8 M64 N8/24 in `gen/res_fmt_ss.json`"):
  - s8 TS M64 N8/N24 also run (8/12 cy, bad 0, `gen/res_fmt_ts.json`).
  - i8 **SS at M128, N8/N24 was never run** (`gen/res_fmt_ss.json` has s8/u8 M128 only at N%16 == 0; round 3 ran only i_ts at M128). It is NOT-EVALUATED.
- Line 1358 ("SS bf16/e4m3/mxf8/nvf4 run at 39/39/42, TS bf16 at 8/12, TS nvf4 at 12/12") is FINE for the kinds it names.

### 3. `.ws` N-trap list — IMPRECISE (lines 64, 1070–1071, 1820)

- Sealed:
  - line 64: "legal N found: 64, 128, 256; every other N tried (16, 32, 72, 80, 96, 112, 144, 192, 224) traps 715";
  - line 1071: "20 multiples of 8 were never tried with `.ws`: 8, 24, 40, …, 248";
  - line 1820: "N72/80/112/144/192/224 also trap, as do e4m3/s8 at 16/32/96".
- These hold for the union over form, kind and M, and the union is correctly computed: 9 trap N, 3 legal N, 20 untried. Per (form, kind, M) the coverage is much thinner [A:E0591 sm_100a@B200] (`gen/res_fmt_ws.json`, `x_misc2/res_item2.json`, `x_misc2/res_b3.json`; `item1_checks.json` `1c_ws_tried`):

| .ws form / kind | M | N that trap (715) | N that run | untried multiples of 8 (of 32) |
|---|---|---|---|---|
| hws_ss bf16 | 32, 64, 128 | 16 32 72 80 96 112 144 192 224 | 64 128 256 | 20 |
| qws_ss e4m3, iws_ss s8 | 32, 64, 128 | 16 32 96 | 64 128 256 | 26 |
| hws_ts bf16 | 128 | 80 192 | 64 128 256 | 27 |
| qws_ts e4m3, iws_ts s8 | 128 | 32 | 64 128 256 | 28 |
| hws_ts, qws_ts, iws_ts | 32, 64 | **none tried** | 64 128 256 | 29 |

- Correction: "Among the N tried, .ws runs only at N ∈ {64, 128, 256}. The full trap list (9 values) was tried only for hws_ss bf16. For .ws TS at M = 32 and 64, no N outside {64, 128, 256} was tried at all, so legality there is NOT-EVALUATED except for the three legal N." E0591 package p03_ws covers these cells.

### 4. TS single-MMA latency law — FINE (step laws); IMPRECISE (miss count of the refuted rule)

- The step laws of §3.11a (lines 1657–1660) are FINE. They fit 150/150 round-3 cells and 100/100 `gen/res_fmt_ts.json` cells [A:E0591 sm_100a@B200] (`item1_checks.json` `1d_ts_single`).
- Sealed:
  - line 405 (H-32): "Old rule misses 28/28 cells";
  - line 1677: "At N%16 == 8 with N ≥ 40 it misses 28/28 bf16/e4m3 M128 cells and 14/14 bf16 M64 cells";
  - line 4231: same as line 1677.
- The rule max(F, a + 8·⌊N/16⌋) was stated for h/q/i TS cells, and it still fits 74/74 of them in `gen/res_fmt_ts.json`. On the round-3 h/q/i TS cells it scores **72/116**. All **44** misses are the cells with N%16 == 8 and N ≥ 40 (44/44):
  - bf16 M128: 14;
  - e4m3 M128: 14;
  - bf16 M64: 14;
  - **tf32 M128 N56/N248: 2** (`x_misc2/res_item2b.json`: 98/194 measured vs 94/190).
  - No s8 cell exists there, because those shapes trap.
- Correction for lines 405, 1677 and 4231: "misses 44/44 h/q/i cells at N%16 == 8, N ≥ 40 (28 bf16/e4m3 M128, 14 bf16 M64, 2 tf32 M128); 72/116 on all round-3 h/q/i TS cells". The verdict (REFUTED) is unchanged.
- Wording note, line 4287 ("SS − TS = 34/18 at N16 and N ≥ 32"): read 34/18 as M128/M64. For bf16, SS − TS is:
  - M128: 34 at all 16 shared N (N16…256, step 16);
  - M64: 18 at N16 and N ≥ 32, but 14 at N8 and 22 at N24.
  - Sources: `gen/res_bf16_ss.json` against `x_misc2/res_item2.json` (`item1_checks.json` `1d_ss_minus_ts_bf16`).

### 5. LDTM-poll "≈ 107 + 0.53·col" — FINE

- Sealed: line 383 (H-10 REFUTED), lines 1816–1818, line 4219.
- Re-checked [A:E0591 sm_100a@B200] (`item1_checks.json` `1e_ldtm`):
  - **Pre-replication data.** At commit 3dab2855, `gen/res_mm2_lat.json` nvf4 M128 N256 gives col 0 = 107 (3 polls) and col 255 = 242 (7 polls). That is a poll period of 33.75 cy and a two-point slope of 0.529.
  - **Current data.** 158 (3 polls) / 262 (5 polls).
  - **Timestamped probe.** In `x_misc2/an_lat4b.json`, nvf4 gives c0 ∈ (42, 43] and c255 ∈ (169, 171], b ∈ [0.495, 0.505]; bf16 over 10 columns gives b ∈ [0.496, 0.509].
- Wording note: line 1818 and line 4219 call [0.495, 0.505] a "fitted slope range". It is the feasible range of three interval constraints (columns 0, 128 and 255), not a fit; line 383's "pins it to" is the accurate phrasing.

### 6. `HARNESS.md` — stale path: WRONG; commit gotcha: IMPRECISE; the README's claims about HARNESS: WRONG

- **Stale path.** HARNESS.md line 1 reads "for agents extending E0580". HARNESS.md line 4 reads "Committed copy of the record (read-only for you): `<records>/wiki/experiments/E0580-tcgen05-inline-sass-microbench/`".
  - No `E0580-tcgen05-*` directory exists. The record is `wiki/experiments/E0590-tcgen05-inline-sass-microbench/`; the E0589 path is only a local symlink.
  - README line 4 says only that the file "still say[s] E0580", so the link is dead.
  - Correction: read "E0590 (working number E0580; sealed on its branch as E0589)" and the path above.
- **Commit gotcha.** HARNESS.md lines 42–45 read: "an empty commit arrives in ~46-57 cy … Two commits to the same count-1 mbarrier before a wait complete TWO phases, so a parity wait on the first phase then hangs".
  - **Arrival time.** The empty-commit arrival is 49–59 cy from t0 with no prior tcgen05 op (modes 0/6/11/14: 57/49/50/59), and 60/49 cy after a lone STTM (modes 3/10) (`gen/cbt_result_0_1_2_3_4_5_6_7_8_9_10_11_12_13_14_15_p31.json`, re-read; README line 3304). The first commit's spin ends at 63–67 cy on 148 SMs (`x_alloc`, line 3318).
  - **Where 46 comes from.** 46 is not an empty-commit time. It is the second-commit gap (45–47 cy, line 3307) and the commit→arrival time after a completed MMA (mode 1: 139 → 185).
  - **Hang mechanism.** The hang itself is measured: modes 2 and 13, and `x_alloc` `M128N256_samebar`. The "completes TWO phases" mechanism is an inference: line 3310 says "The mechanism is inferred", and line 3324 says "consistent with parity aliasing". E0591 package p06_commit measures it. The gotcha should say "hangs (inferred: parity aliasing)".
- **README claims about HARNESS (WRONG):**
  - line 319: "`HARNESS.md` still states the dedup rule … to be removed";
  - line 3516: "HARNESS.md l.42–43 (record copy) | "a commit with nothing outstanding is deduplicated and the mbarrier wait then hangs"";
  - line 4216: "[README before bf1aeff7; `HARNESS.md:42`, still present] … (`HARNESS.md:42` needs the same correction)".
- Commit 2084ede9 (2026-10-12 21:07, ten minutes before the seal commit 403ba624 at 21:17) already replaced the dedup note. The sealed HARNESS.md contains no dedup rule: lines 42–45 state "every UTCBAR arrives exactly once", and the only "dedup" is in "the old 'dedup' note came from passing parity in bit 0". The README section was assembled at 20:48 and not updated.

### 7. H-M3: the 14 two-CTA-per-SM rates — published value uses the wrong estimator

- Sealed:
  - line 373 (H-M3): "… which publish a median of per-CTA slopes (|Δ| ≤ 0.700 cy)";
  - line 185: "They publish cy = (median over 296 CTAs of the per-CTA slope) ÷ 2 (`slope_hist`), not the slope of the rung medians ÷ 2 that their `note` in `rates.json` states".
- The record's rule (`rates.json` note; line 183) is: per-SM cy = OLS slope of (ladder_mma, CTA-median `rung_done_med`) ÷ `divisor`.
- Recomputed by that rule [A:E0591 sm_100a@B200] (`maint_e0590/recompute_hm3.py` → `hm3_recomputed.json`) in two independent ways:
  1. from `rates.json`;
  2. from `x_misc2/raw/raw_two_0.json` and `raw_two_ak_0.json`, decoded with the producers' layout (`x_misc2/sw_coll2.py`, `sw_two_ak.py`).
- Checks, all 14/14:
  - the stored rung medians equal the raw-derived ones;
  - the published value re-derives from raw as median(per-CTA slope)/2;
  - the other 2,205 records are exact (|Δ| < 1e-9).
- Old vs new, 2 CTAs per SM (296 CTAs), cy/MMA per SM. Per-CTA = 2 × per-SM.

| cell (`x_misc2/…`) | 1-CTA law | published (median of slopes ÷ 2) | **rule: OLS of rung medians ÷ 2** | Δ | per-CTA, published → rule |
|---|---|---|---|---|---|
| res_two cells/9 h_ss M128 N16 | 39 | 39.0073 | **39.0388** | +0.031 | 78.01 → 78.08 |
| res_two cells/10 h_ss M128 N64 | 48 | 47.9980 | **47.8740** | −0.124 | 96.00 → 95.75 |
| res_two cells/11 h_ss M128 N128 | 64 | 64.0030 | **64.0728** | +0.070 | 128.01 → 128.15 |
| res_two cells/12 h_ss M128 N256 | 128 | 128.0006 | **128.0853** | +0.085 | 256.00 → 256.17 |
| res_two cells/13 h_ss M64 N64 | 32 | 32.0491 | **32.1363** | +0.087 | 64.10 → 64.27 |
| res_two cells/14 h_ss M64 N256 | 128 | 127.9953 | **127.9134** | −0.082 | 255.99 → 255.83 |
| res_two cells/15 h_ts M128 N16 | 9 | 9.1957 | **9.3175** | +0.122 | 18.39 → 18.64 |
| res_two cells/16 h_ts M128 N64 | 32 | 32.1680 | **32.1999** | +0.032 | 64.34 → 64.40 |
| res_two cells/17 h_ts M128 N128 | 64 | 64.0036 | **64.1382** | +0.135 | 128.01 → 128.28 |
| res_two_ak cells/5 A_KEEP M128 N16 | 39 (plain) | 42.2475 | **42.9478** | +0.700 | 84.50 → 85.90 |
| res_two_ak cells/6 A_KEEP M128 N32 | 40 (plain) | 40.0834 | **40.0882** | +0.005 | 80.17 → 80.18 |
| res_two_ak cells/7 A_KEEP M128 N64 | 48 (plain) | 48.1723 | **48.2573** | +0.085 | 96.34 → 96.51 |
| res_two_ak cells/8 A_KEEP M64 N16 | 23 (plain) | 23.1262 | **23.2694** | +0.143 | 46.25 → 46.54 |
| res_two_ak cells/9 A_KEEP M64 N64 | 32 (plain) | 32.0560 | **32.2373** | +0.181 | 64.11 → 64.47 |

- Text that changes with the rule:
  - Lines 1441–1443 and 4067: replace the per-SM and per-CTA values with the rule column above.
  - Line 1445: "per-SM cy is unchanged: within 0.05 cy for SS, and +2.2% for TS N16" → "within 0.14 cy for SS (largest: SS M64 N64 32.136), +3.5% for TS N16 (9.318 vs 9)". TS N64/N128 become +0.6%/+0.2%.
  - Line 3443: "within 2.2% (worst TS M128 N16 9.196 vs 9…)" → "within 3.6% (worst TS M128 N16 9.318 vs 9)".
  - Line 1423 (2 CTAs/SM A_KEEP row "42.25 | 40.08 | 48.17 | 23.13 | 32.06") → 42.95 | 40.09 | 48.26 | 23.27 | 32.24.
  - Line 3444: "M128 N16 42.25 cy per SM" → 42.95.
  - The README carries no other copy of these values; `wf/gpu3_misc2_reviewed.md` §3–4 carries the published ones.
- Verdicts are unchanged: two CTAs share one tensor pipe (CONFIRMED), and the A_KEEP speed-up is lost across CTAs (CONFIRMED). H-M3 stays REFUTED for 14/2,219.
- Diagnostic only, not a replacement. Two cells have a non-overlapping first rung (A_KEEP M128 N16 398 cy; TS N16 355 cy), which biases a 4-point fit. Their 3-rung OLS (64…256 MMAs) ÷ 2 is 40.716 and 9.145; the OLS max |residual| is 727 cy and 59 cy.
- Line 185 is IMPRECISE about the notes. 13 of the 14 `rates.json` notes correctly say "published cy = median over CTAs of the per-CTA slope / 2; the OLS slope of the stored median rungs / 2 differs by ±x". **One note is WRONG**: the note of `x_misc2/res_two_ak.json:cells/6` says "per-SM cy = OLS slope of (M, elapsed) / 2 concurrent issuers; slope 80.176", although its published 40.0834 is the median of slopes ÷ 2 (OLS ÷ 2 = 40.0882). `gen/build_rates.py` picks the wording with a 0.02-cy threshold, and this Δ is 0.0048.

### 8. Reviewer-only numbers (‡) — the scripts exist and every ‡ number reproduces

- Sealed (line 1893): "Numbers marked ‡ come only from the x_num2 reviewer's independent model, as reported in `wf/gpu3_num2_reviewed.md`. The reviewer's scripts are not in the record."
- The scripts are in `/tmp/review2_num2/`: `mylaw.py`, `load.py`, `score.py`, `run_law.py`, `run_alt.py`, `extra_checks.py`, `census.py`, `fmtalt.py` and `more.py`. Of their outputs, only `my_retro.json`, `my_alts.json` and `extra_checks.json` were saved. `census.py`, `fmtalt.py` and `more.py` print to stdout only.
- Those three were re-run unchanged on CPU (2026-10-12, `python3 -B`; output in E0591 `review_num2/out/`). Every ‡ number reproduces [A:E0591 sm_100a@B200]:

| README line(s) | ‡ number(s) | source |
|---|---|---|
| 1903 | code 2 read as e4m3 / e5m2 scores 0 | `fmtalt.py` (out/fmtalt.out: 0, 0) |
| 1928 | e4m3 0x7f 1326, 0xff 1751 cells; 0x7f as finite 480 scores 4170 | `census.py` (out/census.out); `my_alts.json` e1:special_e4m3 fp8_no_nan 4170 |
| 1929 | e5m2 0x7d/0x7e/0x7f/0xfe 561/438/510/220 | `census.py` |
| 1963 | tf32 0x7f800001: A-only 288, B-only 236 (567 disc.) | `extra_checks.json` tf32nan |
| 1978, 2054–2058, 2142, 2620 | C-RNE / C-floor scores (6563/6564; 4475/4507; 4461/4503; 4518/4484; 5254/5137; 5378/5314) | `my_alts.json` c_rne / c_floor |
| 1979 | gridF_f16acc_e5m2 does not test the rounding mode | `my_alts.json` (rz, away, rz32_rne: 0 discriminating cells) |
| 1981 | 4 rows accidentally NaN | `my_alts.json` e3:f16acc_ties_e4m3 nan7e00: 256 disc. cells = 4 × 64 |
| 1989 | C from the high half scores 18 | `extra_checks.json` f16acc_C |
| 2044 | reviewer model reproduces 737,280/737,280 | `my_retro.json` (90 dumps × 8192; TOTAL) |
| 2047 | A also in smem in the TS==SS cases | `extra_checks.json` ts (smem_A_also_present, 11 cases) |
| 2059 | products RNE 5598; products floor 1531 | `my_alts.json` term_rne; `more.py` (out/more.out) |
| 2062 | zero C at −126 scores 3869/6144 | `extra_checks.json` subnormal_out |
| 2065 | subnormal C at −127 7936; C not in anchor 6400 | `more.py`; `my_alts.json` c_not_in_anchor |
| 2152–2157 | IEEE −0 cells 1024/2048/32/2 all read +0; no −0 in 90 dumps | `extra_checks.json` ieee_neg0_cells, neg0_outputs_anywhere |
| 2177 | intermediate overflow 14/14 (exact rational recount) | `more.py` ("intermediate-overflow cells 14 finite hw 14") |
| 2178 | subnormal-output RNE 4380 (3809 disc. subnormal cells) | `extra_checks.json` subnormal_out |
| 2207 | wrong-signedness models ≤ 79 | `extra_checks.json` i8 (max off-diagonal 79: s8×s8 sat1 as u8×u8) |
| 2019, 2037 | no number (case-design observations) | `x_num2/cases2.py` (negate without C); `my_alts.json` clamp variants |

- To make these re-derivable from the record, E0591 must commit:
  - the 9 scripts (they hard-code `X` = the scratch `x_num2` path, `load.py` line 4, and `sys.path` `/tmp/review2_num2`);
  - the 3 saved outputs and the 3 captured stdout files;
  - **the inputs they read that this record pins only by sha256**: `x_num2/raw/e1_0.json` (1,003,499 B) and `x_num2/e1–e7_cases.pkl`.
- The case pickles are not byte-regenerable: `x_num2/patch_models.py` rewrote the e1/e3 model lists after the runs; the data are unchanged.
- The same inputs are needed to re-derive this record's own `x_num2/retro_result.json`.

### 9. Uncommitted producers — all three recovered verbatim from the session transcript

- **`gen/rl_ldtm.json`.** Sealed text:
  - line 149: "The script that produced `gen/rl_ldtm.json` is not committed, and which cubin ran is not recorded";
  - lines 3495–3496: same.
- The producer is a heredoc run at 2026-10-11T12:54:13Z (main session transcript, line 851), recovered as E0591 `e0590_producers/gen/run_rl_ldtm_edit2.py`.
  - It ran **`rl_ldtm_edit2.cubin`**, the variant with the LDTM's SB3 wait cleared in 45 words.
  - It ran 45 items, mode = p·15 + d − 1 (p ∈ {r2ur, umov, uiadd3}, d = stall 1…15), and wrote exactly the committed `gen/rl_ldtm.json`: r2ur NEW from 12, uiadd3 NEW from 8, umov sentinel at d ≥ 2.
  - The two earlier attempts (12:53:32Z, 12:53:45Z) failed before writing: KeyError 'results', then the GPU cap.
  - So the 12-cy R2UR→LDTM threshold (lines 3489, 3503) is from the edit2 cubin [A:E0591 sm_100a@B200].
  - Re-running needs GPU; the triage's g6 overflow holds it.
- **`x_b300/coll103_model.json`.** Line 3757: "No script that produced `coll103_model.json` is saved."
  - Recovered from the B300 agent's transcript (2026-10-12T14:23:54Z; file mtime 14:23:55).
  - Re-run on CPU against this record's `x_b300/res_mm2_coll103.json`, it rewrites `coll103_model.json` ({hits 32, misses []}) and `coll103_table.md` byte-identically [A:E0591 sm_103a@B300].
  - The code makes the unstated assumption of line 3755 explicit: the A_KEEP floor is **F′ = 0**. The plain floors are F = 39 (K=64) and 59 / 55 (nvf4 / mxf4, K=96), so A_KEEP predicts N/2 in all 16 A_KEEP cells. None of the 32 cells is floor-bound.
- **`x_b300/cg2_vs_b200.json`.** Lines 3807–3809: "K=64 cta_group::2 on B300 = B200 in 15/15 cells … No script that wrote `cg2_vs_b200.json` is saved".
  - Recovered (2026-10-12T14:36:58Z). The CPU re-run reproduces the JSON ({hits 15, misses []}). Its `cg2_table.md` differs from the committed table, which a later command rewrote.
  - The script compares cells with K ∈ {16, 64}, so the 15 cells are **13 FP4 K=64** cells (nvf4 8, mxf4 5) **plus 2 bf16** cells (M256 N64/N256).
  - Correction for line 3807: "K=64 FP4 13/13 plus bf16 2/2" [A:E0591 sm_103a@B300].

### 10. Raws pinned only by sha256 — the pins point at scratch paths; some README claims about them are stale

- Sealed:
  - line 344: "sha256 + bytes + scratch path of every file not committed";
  - line 363: "Some deciding evidence exists only as these sha256-pinned scratch files …";
  - line 890: "Large files not committed …".
- Audit (`maint_e0590/pinned_audit.py` → `pinned_audit.json`, 2026-10-12):
  - **310 pins** in 13 `LARGE_ARTIFACTS.sha256` files. All 310 files still exist in the scratchpad with matching sha256 and size: 1,167,929,181 B, or 51,417,148 B with xz -9e.
  - The pins name `/tmp/…/scratchpad` paths, which are not durable. Once the scratchpad is gone, every number that rests only on them becomes unverifiable. Section 4a's "re-derivable from the record" fails for those numbers.
  - 12 files are > 1,000,000 B even after xz. Largest: `x_misc2/raw/raw_lat4_0.json`, 14,354,872 B xz, the only raw behind §3.11 (c2) and `an_lat4b.json`.
- **Stale (WRONG) statements about x_cg2b.**
  - The sealed text:
    - line 186: "their ids are list indices (`summ/i`), so each record's (kind, form, M, N) is only in the uncommitted source";
    - line 363: "without cell labels";
    - line 387: "`res_grid2.json`, `res_ts4.json` uncommitted";
    - line 388: "uncommitted `res_grid`/… (ids `x_cg2b/res_*.json:summ/i` …)";
    - line 891.
  - Commit 2084ede9 (before the seal) added `x_cg2b/res_{grid,grid2,layout,legal_kind,legal_n,legal_sp,odd,ts4}.compact.json` to this record, and gave all 434 `x_cg2b` `rates.json` ids (form, kind, …, M, N) tags (e.g. `x_cg2b/res_grid.compact.json:summ/0[…]`).
  - The compact files equal the full ones cell for cell, except that `ping_off`/`ping_rtt` are cut to 16 of 74 entries and `stamp_iv_cl0`/`stamp_iv_med` to 16 of 32.
  - So H-14/H-15 re-derive in-record; only the per-SM ping/stamp arrays need the pinned full files.
- E0591 `files_to_add.json` (item 6) lists the pinned files that carry cited numbers, to be committed as xz (sha256 of the decompressed file = the pin):
  - sem3–6 dumps (H-16);
  - full x_cg2b `res_*.json`;
  - `x_misc2/dis/*.json`;
  - `x_tmcp2/raw_tl.json` and `raw_tl_pad.json` (H-11; both > 1 MB after xz, so they need sign-off or a compact extract);
  - x_sparse `exp2C/expWS/expX1/expSF2.json` and the two m257 dumps;
  - `x_blockscale/exp16.pkl`, `exp9_arith.pkl`;
  - `x_scaled/raw/p2_dinit_outs.pkl.z`;
  - `x_alloc/tc5x_alloc_0.cubin`.
  - With the x_num2 inputs of entry 8, these 35 pinned files are 7,316,292 B xz, or 4,257,968 B without the two over-1-MB TMEM raws.
- `raw_lat4_0.json` and the 1–4 MB raw batch files (`x_cg2b/raw/*`, `x_blockscale/raw/exp5_0.json`, `x_tmcp2/raw_sv_*`) stay sha256-only. They need a durable store or a compact per-sample extract, and until then the numbers that rest only on them are UNKNOWN in the §4a sense.

**What still stands.** No measured cycle count, trap or value in this record changes:
- entry 7 changes 14 derived per-SM rates by ≤ 0.70 cy, with no verdict change;
- entries 2–4 narrow or complete counts;
- entries 6, 9 and 10 fix cross-references and provenance.
