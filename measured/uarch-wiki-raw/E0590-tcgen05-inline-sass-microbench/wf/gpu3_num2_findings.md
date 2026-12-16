## x_num2: dense tcgen05 numerics on B200, measured with an initial D (C) loaded from an image

**Bottom line.** All eight requested items were measured on real B200s and every one is closed.
- One accumulation law, stated below, reproduces **737,280/737,280 cells over 90 float dumps** from 7 GPU rounds (`retro_result.json`, cell `TOTAL`).
- Every law was scored against named alternatives that fail on discriminating cells, so the value gates are shown to be able to fail.
- `verdicts.json` holds 81 entries: 72 CONFIRMED, 7 REFUTED (the rejected alternatives), 2 NOT-EVALUATED (one first design that could not discriminate, and one e2-only cell that e7 superseded).
- Wall time was about 30 minutes (18:55 to 19:23 UTC).

**Where things are.** Directory `X = $SP/tc5/x_num2/`.
- The `.md` write-up was not written as a file; this text is the write-up.
- Each claim below names its result file and case (cell).
- Every batch is saved: the raw run_batch return with outputs inlined is in `raw/eN_*.json`, the parsed dumps in `eN_hw.pkl`, the inputs in `eN_cases.pkl`, and the scores in `eN_result.json`.

**Instrument.**
- New artifact `tc5x_num2_1`, patch 2, sha f0537434…e087, cubin in `cub/`.
- Built from `gen_num2.py`, a copy of `x_scaled/gen_sem2.py` with plain `sem2_{h,q,i}_{ss,ts}` kernels.
- Mode 1 runs MMA(UPT) on a D-init image, so C is arbitrary per cell. Mode 3 runs MMA(!UPT).
- Shape: M=128, N=64. Layout: K-major, no swizzle, LBO 128, SBO 256.
- Silicon: B200 sm_100a, uuid GPU-e7c0616f-<redacted>, 148 SMs, 1965 MHz (from `raw/e1_0.json`).
- Models: `n2lib.py` (exact Python-int arithmetic, with options for each convention). Case definitions: `cases*.py`. Runners: `run_e*.py`. Scoring: `an_*.py`, `retro.py`, `verd.py`.

### The dense float law (all kinds, SS and TS)
1. Each product is computed exactly.
2. The anchor X is the max of Ea+Eb over the **nonzero** products, together with C's exponent. Subnormal or zero operands, and a subnormal C, count as exponent 1−bias.
3. **New:** X is then raised to at least −133, i.e. X := max(X, −133).
4. Every product **and C** is truncated toward zero onto the grid 2^(X−25).
5. The terms are summed exactly.
6. Output rounding:
   - f32 accumulator: RZ, and overflow gives ±inf.
   - f16 accumulator (c_format 0): **RNE ties-to-even**, overflow gives ±inf.
7. Special results:
   - Every zero result is **+0**.
   - Any NaN gives 0x7fffffff (f32) or 0x00007fff (f16).
8. Inputs:
   - tf32 operands, **A and B**, are truncated to 10 mantissa bits before NaN detection.
   - The negate bits flip the operand signs.

### Verdicts by item

| # | claim | verdict | evidence (file : case) |
|---|---|---|---|
| 1 | C far below the anchor is truncated onto the grid | CONFIRMED | `e1_result.json`: `c_small_bf16` 8192 vs C-exact 1019 (7173 disc; F24 3872, F26 4001); `c_small_tf32` 8192 vs 1032; `c_small_f16` 8192 vs 995. `e4_result.json`: `c_small_e4m3` 8192 vs 3097; `c_small_e2m1` 8192 vs 4705; `c_small_f16acc` 8192 vs 5110 (F24 4807, F26 5343) |
| 1 | A dominating C sets the anchor | CONFIRMED | `e1`: `c_dom_bf16` 8192 vs C-not-in-anchor 5385 |
| 2 | Zero products are **excluded** from the anchor | CONFIRMED | `e1`: `zero_anchor_bf16` 8192 vs zero=1−bias 7154 and zero=−bias 7307; `anchor_e5m2` 8192 vs 5812 and 6154 |
| 2 | A subnormal operand anchors at **1−bias**, not its actual exponent | CONFIRMED | `e3`: `sub_anchor_bf16_v2` 8192 vs 1940. `e6_result.json`: f16 8192 vs 1723; tf32 8192 vs 1323; e4m3×e5m2 8192 vs 2715; e2m3×e5m2 8192 vs 1777; e3m2×e5m2 8192 vs 3774; e2m1×e5m2 8192 vs 2942. A subnormal C anchors at −126: `e3`: `sub_floor_Canchor_bf16`, alternative 6610 |
| 2 | First bf16 subnormal-anchor design | NOT-EVALUATED (0 disc cells; a B-exponent bug), superseded by v2 | `e1`: `sub_anchor_bf16` |
| new | **Anchor clamp X ≥ −133 (grid ≥ 2^−158)** | CONFIRMED | Fitted on `sub_subnormal_out_bf16_result.json` (base 8189 → 8192). Then a designed a-priori test, `e3`: `sub_floor_bf16` 8192 vs no-clamp 7606, X≥−132 8094, X≥−134 8102; `sub_floor_tf32` 8192 vs 7588, 8092, 8100. The clamp is inactive on all prior sem3–5 dumps (min X = −1, `prior_xrange.json`), so the prior 229,376-cell fit is unchanged |
| 3 | tf32 **B** truncated to 10 bits (trunc, not RNE) | CONFIRMED | `e1`: `tf32_B_low_bits` 8192 vs RNE 1, keep23 0, keep11 1; `tf32_AB_low_bits` 8192 vs 0 |
| 3/5 | tf32 0x7f800001 (payload only in the dropped bits) acts as **+inf** | CONFIRMED | `tf32nan_result.json` (`e1` `special_tf32`): 567/567 discriminating cells; the NaN model scores 0 |
| 4 | f16 accumulator: F=25 grid, a single RNE ties-to-even | CONFIRMED | `e1`: `f16acc_f16in` 8192 vs RZ 4123. `e3`: `f16acc_ties_f16in` 8192 vs RZ32-then-RNE 7940, exact-RNE 6932, ties-away 6476. `e4`: `gridF_f16acc_f16in` F=25 unique (F24 4695, F26 5238, exact 3831). `e4`: `gridF_f16acc_e5m2` F=25 unique (F24 2740, F26 2667) |
| 4 | f16 accumulator with f8f6f4 inputs is legal and rounds RNE | CONFIRMED | `e2`: `cfmt0_e4m3/e5m2/e2m3/_C`. `e3`: `f16acc_ties_e4m3` 8192 vs ties-away 7968. `e7_result.json`: e2m1 8192 vs RZ 6183 and away 6194; e3m2 8192 vs 4738 and 7601; e3m4 8192 vs 4194 and 8158 |
| 4 | f16 accumulator overflow → ±inf | CONFIRMED | `e1`: `f16acc_ovf` RNE/inf 8192 vs RZ/max 331 |
| 4 | f16 accumulator NaN → 0x00007fff | CONFIRMED | `e3`: `special_f16acc` 8192 vs 0x7e00 2324 |
| 4 | f16 accumulator reads C from the low half only and writes 0 to the high half | CONFIRMED | `extra_result.json` (`e1` `f16acc_f16in_C`): odd rows with high half 0xabcd score 4096/4096 |
| 4 | c_format 0 on kind::tf32 | **traps 715** | `e2`: `cfmt0_tf32` |
| 5 | NaN rules (quiet, signalling, payload, negative NaN, C NaN, inf·0, inf−inf) all → 0x7fffffff; finite overflow → **±inf, not FLT_MAX** | CONFIRMED | `e1`: `special_bf16` 8192 vs FLT_MAX-model 7716 and payload-model 2498; `special_tf32` 8192 vs 7687 and 3065; `special_f16` 8192. Census in `special_result.json` |
| 5 | fp8 special codes: e4m3 0x7f/0xff are NaN; e5m2 0x7c/0xfc are ±inf and 0x7d–0x7f/0xfd–0xff are NaN; e3m4 0x7f/0xff are NaN | CONFIRMED | `e1`: `special_e4m3` 8192 vs 3770; `special_e5m2` 8192 vs 805. `extra_result.json`: e3m4 2432/2432 NaN cells |
| 5 | fp8 subnormals decode exactly | CONFIRMED | `e1`: `e4m3_subnormal_negzero` 8192 vs FTZ 512 |
| 5 | Every zero result is +0, including all-(−0) products with C=−0 | CONFIRMED | `zero_result.json`: 1024 cells (no C), 1024 cells (C=−0), 32 cells (e4m3); every one +0 although IEEE gives −0 |
| 5 | fp32 subnormal outputs are gradual (RZ, with the clamp) | CONFIRMED | `e1`: `subnormal_out_bf16` 8192 vs FTZ 12 |
| 5 | No intermediate overflow: a product sum above FLT_MAX that C brings back into range stays finite | CONFIRMED | `extra_result.json`: 14/14 cells |
| 6 | fp6 element order in a chunk16 is LSB-first | CONFIRMED | `e1`: `mixed_e4m3xe2m3`, `e4m3xe3m2`, `e2m3xe4m3`, `e5m2xe2m3` all 8192, MSB-first 0 |
| 6 | Other mixed pairs follow the same model | CONFIRMED | `e1`: e3m2×e2m1, e2m1×e5m2, e4m3×e5m2, e2m1×e2m3, e3m4×e2m1 all 8192 |
| 6 | Format code 2 is E3M4 in dense | CONFIRMED | `e1`: `mixed_e3m4xe3m4` 8192 |
| 6 | F=25 pinned for every f8f6f4 type | CONFIRMED | `e4`: `gridF_Cdom_{e4m3,e5m2,e3m4,e2m3,e3m2}` F=25 unique. `e5`: `gridF_Cdom_hi_{e2m1,e2m3,e3m2}` (e2m1: F24 5147, F26 6960) |
| 7 | Saturate bit 0 wraps; saturate bit 1 clamps to INT32_MAX/MIN | CONFIRMED | `i8_result.json`: s8×s8 (161 disc cells, +79/−82 overflow); u8×u8 (977); s8×u8 (108); u8×s8 (79); all 8192/8192 |
| 7 | i8 with c_format 0 or 3, and i8 with negate B | **trap 715** | `e2`: `i8_cfmt0`, `i8_cfmt3`, `i8_negB` |
| 8 | Negate A/B honoured on tf32, e4m3 and e2m1 | CONFIRMED | `e2`: `neg10/neg01_*` 8192 vs ignored 128/128/140; both bits set gives plain |
| 8 | Saturate bit on float kinds | **trap 715** | `e2`: `sat_bf16`, `sat_tf32`, `sat_e4m3`, `sat_f16_f16acc`; `e5`: `sat_e2m1`, `sat_e2m3` |
| 8 | Major (transpose) bits are legal and read the MN-major no-swizzle layout from gpu2_desc2 | CONFIRMED | `major_result.json`: bf16, e4m3, e2m1 and s8 8192 vs K-major 0–32; tf32 MN-major gives D=0, as desc2 found |
| — | TS forms are bit-identical to SS | CONFIRMED | `extra_result.json`: 11 replayed cases |

**Traps and errors.** Every trap was CUDA_ERROR_ILLEGAL_INSTRUCTION (715), one cell per item with a 3 s timeout. No hangs were seen.
- c_format 0 on tf32.
- i8 with c_format 0 or 3.
- i8 with negate B.
- The saturate bit on bf16, tf32, e4m3, f16→f16, e2m1 and e2m3.

**Corrections to `semur_numerics_verified.md`.**
- These open items are now closed:
  - whether C's low bits are truncated (they are);
  - the zero-product anchor (zeros are excluded);
  - the subnormal anchor (1−bias);
  - the sign of an all-(−0) sum (+0);
  - f16-accumulator rounding (RNE; RZ is refuted);
  - fp6 order (LSB-first);
  - tf32 B truncation;
  - fp8 NaN/Inf/subnormal inputs;
  - int8 saturation.
- The "RZ" law is incomplete in two places: it holds only for f32 output, and it lacks the subnormal-range anchor clamp.