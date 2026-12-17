## x_num2: dense tcgen05 numerics on B200, measured with an initial D (C) loaded from an image (reviewed)

**Review status.** I re-derived every number in this write-up on CPU only, with a reviewer-written model that does not import n2lib.
- Model and scripts: `/tmp/review2_num2/mylaw.py`, `load.py`, `run_law.py`, `run_alt.py`, `extra_checks.py`, `census.py`, `major.py`, `more.py`.
- Hw dumps were decoded straight from `raw/e1..e7_*.json`. They equal `eN_hw.pkl`.
- Every input image was rebuilt with an independent packer. Its sha256 matches the input sha recorded by KernelBox for every item.

**Bottom line.** All eight requested items were measured. One accumulation law reproduces **737,280/737,280 cells over 90 float dumps** from 7 GPU rounds.
- The agent's own score is in `retro_result.json`; my independent re-implementation is in `/tmp/review2_num2/my_retro.json`.
- `verdicts.json` holds 81 entries: 72 CONFIRMED, 7 REFUTED, 2 NOT-EVALUATED.
- Corrections from review:
  1. The zero-sign census labels in `zero_result.json` are wrong; the conclusion holds.
  2. "tf32 MN-major gives D=0" is not interpretable, because the readback equals the all-zero D-init.
  3. e5m2 0xfd and 0xff were never tested.
  4. TS==SS cannot show that A was read from TMEM.
  5. Negate was tested only without C.
  6. The dumps come from 8 different B200 boards.

**Instrument.**
- Artifact `tc5x_num2_1`, patch 2, sha f0537434…e087, in `cub/`. The sha matches every raw result.
- Kernels: `sem2_{h,q,i}_{ss,ts}`.
  - Mode 1 runs MMA(UPT) on a D-init image.
  - Mode 3 runs MMA(!UPT). Its D-init image is all zeros whenever C is None, so +0 results in mode 3 are indistinguishable from an unwritten D.
- Shape and layout: M=128, N=64, K-major, no swizzle, LBO 128, SBO 256.
- Silicon: B200 sm_100a, 1965 MHz, on 8 boards:
  - e1: e7c0616f
  - e2: cd51b308 and e46c0703
  - e3: 63703f8e
  - e4: 49860e0e
  - e5: 3718f6d1
  - e6: 2483a72a
  - e7: 35fa8594
- Wall time: 18:57 (build) to 19:22 (verdicts).

### The dense float law (all kinds, SS and TS)
1. Each product is computed exactly.
2. The anchor X is the max of Ea+Eb over the **nonzero** products, together with C's exponent.
   - Subnormal operands count as exponent 1−bias.
   - A subnormal f32 C counts as −126.
   - Zero products and a zero C are excluded.
3. X := max(X, −133), i.e. the grid is ≥ 2^−158.
   - It is only reachable with bf16/tf32 products and C zero or absent.
   - The mechanism is open. A grid floor, an implicit accumulator anchor at −133, or flushing products below 2^−158 are all equivalent on the tested data.
4. Every product **and C** is truncated **toward zero** onto 2^(X−25).
   - Rejected alternatives: RNE and floor for C, and RNE and floor for the products.
5. The terms are summed exactly. Intermediate overflow does not occur.
6. Output rounding:
   - f32: RZ, including subnormal outputs; overflow gives ±inf.
   - f16 accumulator (c_format 0): one RNE ties-to-even; overflow gives ±inf.
7. Special results:
   - Every zero result read back is +0. Tested for f32 output only.
   - NaN gives 0x7fffffff (f32) or 0x00007fff (f16).
8. Inputs:
   - tf32 A and B are truncated to 10 mantissa bits before NaN/Inf detection.
   - Negate bits flip the sign of the product. Tested without C only, so this cannot be told apart from negating the result.

### Verdicts by item (all numbers reproduced unless noted)

| # | claim | verdict | evidence |
|---|---|---|---|
| 1 | C below the anchor is truncated toward zero onto the grid | CONFIRMED | e1 `c_small_bf16` 8192 vs C-exact 1019, C-RNE 4475, C-floor 4507, F24 3872, F26 4001. `c_small_tf32` vs 1032/4461/4503. `c_small_f16` vs 995/4518/4484. e4 `c_small_e4m3` vs 3097/5254/5137. `c_small_e2m1` vs 4705/5378/5314. `c_small_f16acc` vs 5110/6563/6564 (F24 4807, F26 5343) |
| 1 | A dominating C sets the anchor; products are truncated toward zero | CONFIRMED | e1 `c_dom_bf16` 8192 vs C-not-in-anchor 5385, products-RNE 5598, products-floor 1531 |
| 2 | Zero products are excluded from the anchor | CONFIRMED | e1 `zero_anchor_bf16` vs 7154/7307. `anchor_e5m2` vs 5812/6154. A zero C at −126 scores 3869/6144 on the C=0 cells of `subnormal_out_bf16` |
| 2 | A subnormal operand anchors at 1−bias | CONFIRMED | e3 `sub_anchor_bf16_v2` vs 1940. e6: f16 1723, tf32 1323, e4m3×e5m2 2715, e2m3×e5m2 1777, e3m2×e5m2 3774, e2m1×e5m2 2942 |
| 2 | A subnormal C anchors at −126 | CONFIRMED | e3 `sub_floor_Canchor_bf16`: actual exponent 6610, −127 7936, not in anchor 6400. This case does not test the clamp: every clamp variant has 0 discriminating cells |
| 2 | First bf16 subnormal design | NOT-EVALUATED (0 discriminating cells) | e1 `sub_anchor_bf16` |
| new | Anchor clamp X ≥ −133 | CONFIRMED as a law (fitted, then tested a priori) | Fit on `sub_subnormal_out_bf16_result.json`: base 8189, then 8192. e3 `sub_floor_bf16` vs no-clamp 7606, −132 8094, −134 8102, −126 7309. `sub_floor_tf32` vs 7588/8092/8100. Inactive on all 28 prior dumps (229,376 cells, min X = −1; re-run) |
| 3 | tf32 B truncated to 10 bits | CONFIRMED | e1 `tf32_B_low_bits` vs RNE 1, keep23 0. `tf32_AB_low_bits` vs 0 |
| 3/5 | tf32 0x7f800001 acts as ±inf | CONFIRMED | `special_tf32`: 567/567 discriminating cells (A-only 288, B-only 236) |
| 4 | f16 accumulator: F=25 grid, one RNE ties-to-even | CONFIRMED | e1 `f16acc_f16in` vs RZ 4123. e3 ties: RZ32→RNE 7940, exact-RNE 6932, away 6476. e4 `gridF_f16acc_f16in` F24 4695, F26 5238, exact 3831. `gridF_f16acc_e5m2` F24 2740, F26 2667 (this case does not test the rounding mode) |
| 4 | f16 accumulator with f8f6f4 inputs is legal and RNE | CONFIRMED | e2 `cfmt0_e4m3/e5m2/e2m3/_C` (RZ 4070/4135/6397/4105). e3 `f16acc_ties_e4m3` vs away 7968 (4 rows accidentally NaN: 480 was encoded as 0x7f). e7: e2m1 6183/6194, e3m2 4738/7601, e3m4 4194/8158. e2 `cfmt0_e2m1` NOT-EVALUATED |
| 4 | f16 overflow → ±inf; NaN → 0x7fff | CONFIRMED | `f16acc_ovf` vs RZ/max 331. `special_f16acc` vs 0x7e00 2324 |
| 4 | f16 accumulator reads the C low half and writes 0 to the high half | CONFIRMED (sentinel-safe) | `f16acc_f16in_C`: odd rows with initial high half 0xabcd, 4096/4096. High-C or ignored-C scores 18 |
| 4 | c_format 0 on kind::tf32 | trap 715 | e2 `cfmt0_tf32` |
| 5 | NaN → 0x7fffffff; finite overflow → ±inf | CONFIRMED | `special_bf16` vs FLT_MAX 7716, payload 2498. `special_tf32` vs 7687/3065 |
| 5 | e4m3 0x7f/0xff NaN; e5m2 0x7c/0xfc ±inf, 0x7d/0x7e/0x7f/0xfe NaN; e3m4 0x7f/0xff NaN | CONFIRMED | Census (only special, C finite): e4m3 0x7f 1326 and 0xff 1751 → NaN. e5m2 0x7d 561, 0x7e 438, 0x7f 510, 0xfe 220 → NaN. e3m4 1216+1216 → NaN. e4m3 0x7f decoded as finite 480 scores 4170 |
| 5 | e5m2 0xfd, 0xff are NaN | UNSUPPORTED (never in any input) | — |
| 5 | fp8 subnormals decode exactly | CONFIRMED | `e4m3_subnormal_negzero` vs FTZ 512 |
| 5 | Every zero result is +0 | CONFIRMED (f32 output only) | True IEEE −0 cells, all read +0: 1024 with C=−0 (mode 1, sentinel-safe), 2048 without C, 32 e4m3, 2 neg11_tf32. No −0 in any of the 90 dumps. **`zero_result.json` category counts are mislabelled**: `n2lib.value(-0)` returns +0.0 |
| 5 | fp32 subnormal outputs are gradual and RZ | CONFIRMED | `subnormal_out_bf16` vs FTZ 12, RNE 4380 (3809 discriminating subnormal cells) |
| 5 | No intermediate overflow | CONFIRMED | 14/14 cells (exact rational recount) |
| 6 | fp6/fp4 order in a chunk16 is LSB-first | CONFIRMED | Mixed with a byte-format operand: MSB-first scores 0. Reversal is invisible when both operands are sub-byte |
| 6 | Other mixed pairs; format code 2 = E3M4 | CONFIRMED | All 8192. Code 2 decoded as e4m3/e5m2 scores 0 |
| 6 | F=25 for every f8f6f4 type | CONFIRMED | e4 `gridF_Cdom_*`. e5 `gridF_Cdom_hi_{e2m1,e2m3,e3m2}` (e2m1 F24 5147, F26 6960) |
| 7 | Saturate bit 0 wraps, bit 1 clamps | CONFIRMED | s8×s8 161 discriminating cells (+79/−82). u8×u8 977. s8×u8 108. u8×s8 79. Wrong signedness ≤ 79 |
| 7 | i8 c_format 0/3, i8 negate B | trap 715 | e2 |
| 8 | Negate honoured (tf32, e4m3, e2m1) | CONFIRMED, no C tested | e2 `neg10/neg01_*` vs ignored 128/128/140 |
| 8 | Saturate bit on float kinds | trap 715 | e2 bf16, tf32, e4m3, f16→f16. e5 e2m1, e2m3 |
| 8 | Major bits read the MN-major no-swizzle layout (LBO = K-group, SBO = MN-group) | CONFIRMED | bf16, e4m3, e2m1, s8: 8192. Swapped strides 0–39. K-major 0–32 |
| 8 | tf32 MN-major result | legal (no trap); value UNSUPPORTED | D reads 0, but the D-init was all zeros (mode 3), so "wrote 0" cannot be told from "did not write". Rerun with a sentinel or C≠0 |
| — | TS == SS | CONFIRMED (bitwise, 11 cases) | A was also present in smem; the TMEM source rests on the SASS form |

**Traps.** All 10 trap items were CUDA_ERROR_ILLEGAL_INSTRUCTION (715), one cfg per item, 3 s timeout, no hangs:
- c_format 0 on tf32
- i8 with c_format 0 or 3
- i8 with negate B
- the saturate bit on bf16, tf32, e4m3, f16→f16, e2m1 and e2m3

**Corrections to `semur_numerics_verified.md`.**
- Closed:
  - C truncation (toward zero)
  - zero-product anchor (excluded)
  - subnormal anchor (1−bias; subnormal C → −126)
  - all-(−0) sum → +0, f32 only; cite the corrected census
  - f16-accumulator rounding (RNE)
  - fp6 order (LSB-first)
  - tf32 B truncation
  - fp8 NaN/Inf/subnormal inputs (except e5m2 0xfd/0xff)
  - int8 saturation
- The RZ law holds for f32 output only and needs the X ≥ −133 clamp.

**Open.**
- Clamp mechanism; the clamp under block-scaled kinds.
- 2-CTA, sparse, M=64, N>64, swizzled layouts, .WS.
- f16-accumulator zero sign; subnormal f16 C; e5m2 0xfd/0xff.
- Negate with C present; u8 negate.
- tf32 MN-major value, which needs a non-zero D-init.
- A TS test with poisoned smem A.
