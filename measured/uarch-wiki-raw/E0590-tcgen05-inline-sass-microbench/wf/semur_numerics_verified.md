# E0580 numerics: re-derived offline from the sem3–sem6 dumps (B200, sm_100a)

## How this was done (CPU only, no GPU work)
- **Working copies.**
  - Original analysis: `/tmp/sem_numerics/`, with scripts and logs in `an/`.
  - Independent adversarial re-derivation: `/tmp/sem_numerics_v/`, with scripts and logs in `v/`.
  - In both copies the `sys.path` inserts are absolute.
- **Pickles.** The sha256 of every `sem3–6_outs.pkl` matches `wiki/experiments/E0580-.../gen/LARGE_ARTIFACTS.sha256`. They were unchanged after both analyses.
- **How the scripts were run.** `semN.py` ran only through stub loaders (`an/stubrun.py`, `v/loader.py`):
  - `sem_item` never builds a cubin and never contacts KernelScope.
  - `run_items` raises an error.
  - A script whose `_outs.pkl` is missing is refused.
  - `sem1.py` and `sem2.py` were not run. I read their code and `sem2_result.json` instead.
- **The images are reproducible.** Re-running sem3 and sem4 offline gives verdict JSONs byte-identical to `sem3_result.json` and `sem4_result.json` (`an/repro.log`, `v/re_sem3_result.json`, `v/re_sem4_result.json`).
- **What the models read.** Every model reads the operands back from the actual uploaded smem/TMEM images (K-major, no swizzle). LBO=128 and SBO=256 are decoded from the cfg descriptor words. The scripts' own reference matrices are never reused.
- **Comparisons are bit-exact.** Each comparison is on the uint32 value in every D cell.
- **Dump inventory.** There are 28 float dumps:
  - sem3: 15. That is 11 single-format f8f6f4, 'A=e4m3 B=e2m1', 'f16 in f32 acc', 'tf32' and 'tf32 (A has bits below tf32 mantissa)'.
  - sem4: 10. That is the 9 'tf32 A=v+2^-p' and 'bf16 wide-range rounding'.
  - sem5: 3. That is 'e4m3 wide-range 1 MMA', 'e4m3 wide-range 2 MMAs' and 'bf16 wide-range 2 MMAs (C=first)'.
  - 26 of the 28 are single-MMA.

## 1. Accumulation model: CONFIRMED, 229,376/229,376 cells (100%) over 28 dumps
Two independent implementations reach 100%:
- `an/final_model_check.py` (log and json beside it);
- `v/acc_check.py`, a vectorised int64 implementation (`v/acc_check.log`, `v/acc_check.json`).

For each D[m,n]:
1. **Decode exactly.** Each element is converted to an integer form M·2^e. tf32 is first truncated to 10 mantissa bits (see §6).
2. **Compute products exactly.** Each p_k = a_k·b_k exactly. Its *exponent sum* is s_k = ea_k + eb_k, using unbiased exponents.
3. **Find the anchor.** X = max(s_k over the products, and the unbiased exponent of the fp32 accumulator C when accumulating).
4. **Truncate each product.** Every product is truncated **toward zero** (sign-magnitude) to a multiple of **2^(X−25)**. Normal products lie in [2^s, 2^(s+2)), so the window spans 2^(X+1) down to 2^(X−25).
5. **Add exactly.** The truncated terms (plus C) are summed exactly as integers.
6. **Round once.** The sum is rounded **toward zero** to fp32. Exact cancellation gives **+0**.
   - That happens in 2709 cells across the 26 single-MMA dumps (269 of them in the 15 non-tf32 dumps).
   - −0 never occurs (`v/misc_check.log`).

Two parts of step 2–3 are conventions that the data cannot discriminate (see NOT-EVALUATED below):
- whether zero products are excluded from the max;
- whether a subnormal counts as exponent 1−bias.

### Which dumps pin the model
- **Search space.** F 18..33 × anchor {exponent sum, normalised product exponent} × per-term {rz, floor, rne} × output {rz, rne}.
- **Result.** Over all 26 single-MMA float dumps, exactly one variant is 100%: (F=25, exponent-sum anchor, rz, rz) (`v/acc_alt.log`).
- **Runner-up.** (F=26, normalised anchor) scores 211,859/212,992. Over the 15 non-tf32 dumps used in `an/acc_search.log` that is 121,747/122,880, the same 1133-cell deficit. The 11 tf32 dumps are 100% under both.

Only the wide-range dumps fix F=25. Scores are out of 8192 cells (`v/acc_alt.log`, `v/c_and_wide.log`; the original's `an/acc_search.log` and `an/acc_alt.log` agree).

| alternative | sem4 'bf16 wide-range rounding' | sem5 'e4m3 wide-range 1 MMA' |
|---|---|---|
| F=24 | 6175 | 6258 |
| F=26 | 7119 | 7259 |
| anchor = normalised product exponent, F=25 (best F=26) | 7196 (7630) | 7412 (7621) |
| floor (two's-complement) truncation | 4933 | 6086 |
| per-term RNE | 6455 | 6823 |
| RNE output | 5086 | 5271 |
| RN(exact sum) | 4609 | 4832 |
| RZ(exact sum) | 6565 | 6858 |
| exact sum → truncate to 2^(X−25) → RZ | 6606 | 6909 |
| K split into groups with their own alignment | 6625–7215 (groups of 2/4/8; 16 = full K) | 6884–7496 (groups of 2/4/8/16) |

**Direct evidence for per-term truncation.** |D| > |exact| in 1038/8192 cells (e4m3) and 1172/8192 cells (bf16) (`v/wide_check2.log`). No toward-zero rounding of the exact sum can produce that, but truncating opposite-sign terms toward zero can.

So the alignment is a single one across the full K of the instruction: 16 for bf16, 32 for e4m3.

### What is pinned and what is only consistent
- **Pinned to F=25:**
  - the kind::f16 pipe (bf16);
  - the f8f6f4 pipe (e4m3).
- **Consistent only:**
  - sem3 e4m3 moderate range: consistent for F ≥ 25. The hardware equals RZ(exact) in all 8192 cells there.
  - e5m2: consistent for F ≥ 24.
  - f16→f32, all tf32, fp6/fp4 and mixed: consistent for F 18–33, because their data sums are exact.

## 2. Does the accumulator C join the same alignment?
Two-MMA dumps: the first MMA runs with !UPT and the second with UPT, so D2 = f(C=D1, A·B) (`gen_sem.py` docstring). Scores below are out of 8192 (`v/c_and_wide.log`, `an/c_search.log`, `an/c_detail.log`).

| dump | C used | model | D2 == 2·D1 | C excluded from the max |
|---|---|---|---|---|
| sem5 'e4m3 wide-range 2 MMAs' | the hardware D1 (1-MMA dump of the same image; the model reproduces it 8192/8192) | 8192 | 8063 | 8063 |
| sem5 'bf16 wide-range 2 MMAs (C=first)' | model D1 (there is no hardware 1-MMA dump of this image, so this is a joint test) | 8192 | 7955 | 7955 |

- **Which cells discriminate.** C's exponent exceeds every product exponent sum in 4110 cells (e4m3) and 4826 cells (bf16). Of these, 129 and 237 cells change the result.
- **Comparing C's exponent with an offset fails.** Offsets −2/−1/+1/+2 score 8063/8062/7629/5794 (e4m3) and 7955/7956/7487/5373 (bf16).
- **A separate fp32 add also fails:**
  - RZ-rounded dot product, then add C with RZ: 8063 / 7955.
  - RNE in both roundings: 6152 / 6003.
  - RNE on the final add only: identical to RZ, because C + RZ(dot) = 2C is exact.
- **Verdict:**
  - C's unbiased exponent enters the anchor max directly against the products' exponent sums: **CONFIRMED**.
  - Whether C's own low bits are truncated to the grid: **NOT-EVALUATED**. Zero cells have C bits below the grid. This is structural: D1 is a multiple of 2^(X1−25), and when C raises the anchor, C's ulp 2^(Ec−23) is coarser than the new grid.
  - So the README's "C is aligned onto the same grid" is confirmed only for the exponent.

## 3. f8f6f4 element encodings and packing (sem3, kind::f8f6f4, UTCQMMA q_ss, K=32 per MMA)
- **Format codes.** The idesc a/b fmt codes are e4m3=0, e5m2=1, e2m3=3, e3m2=4, e2m1=5. Each scores 8192/8192 under the model (`v/acc_check.log`).
- **e4m3 and e5m2: one byte per element, IEEE-style.**
  - e4m3: bias 7. 0x7e = 448 is exercised only in sem5 wide-range. e5m2: bias 15.
  - `sem3_result.json` reports "match=False" for 'e4m3 byte' and 'e5m2 byte' (681 and 19 cells). That is accumulation rounding, not encoding: exactly those cells are not representable in fp32, and the hardware equals RZ(exact) in all 8192 cells of both dumps.
- **e2m3, e3m2 and e2m1 use the "chunk16" smem layout:**
  - Each 16-byte chunk of a K-major row holds 16 consecutive K elements.
  - The elements are bit-packed LSB-first into the first 16·nb/8 bytes of the chunk, read as one little-endian integer. Element i of the chunk sits at bits [i·nb, (i+1)·nb).
  - fp4 uses bytes 0–7 (element 2j in the low nibble of byte j, element 2j+1 in the high nibble). fp6 uses bytes 0–11.
  - Bytes 8–15 (fp4) and 12–15 (fp6) are padding and are **ignored**.
  - So a K=32 row takes 32 B for every f8f6f4 type, the same smem footprint as fp8.
- **Evidence for chunk16** (`v/layout_check.log`, `an/layout_alt.log`):
  - Reading every sub-byte image as chunk16 reproduces all 9 tests at 8192/8192. That includes the *wrong* D values of the 'byte' and 'byte_hi' images.
  - Those images had nonzero padding: 3028/3072 (e2m3), 3004/3072 (e3m2) and 5773/6144 (e2m1) image padding bytes. Of the bytes the MMA actually reads (A plus B rows 0–63), 1514/1536, 1510/1536 and 2885/3072 are nonzero.
  - Reading the same images as byte, byte_hi, or dense 32-element packing scores 0–35/8192.
  - The hardware D for 'e2m1 byte' and 'e2m1 byte_hi' is bitwise identical.
- **K order inside a chunk:**
  - With the same format on A and B, the dot product cannot see the order: reading each chunk MSB-first also scores 8192.
  - The mixed test 'f8f6f4 A=e4m3 B=e2m1' breaks the symmetry. LSB-first chunk16 scores 8192, and MSB-first, byte, byte_hi and dense all score 0. So fp4 order is **CONFIRMED** (byte k of e4m3 pairs with fp4 element k).
  - fp6 order inside a chunk is **NOT-EVALUATED**. Only the 6-bit field boundaries are confirmed.
- **Code coverage** (hardware view, `v/layout_check.log`):
  - e2m3: all 64/64 codes, including subnormals.
  - e3m2: 58/64 codes; ±20/24/28 were not drawn.
  - e2m1: all 16/16 codes.
  - e4m3 (sem3): 164 codes, zero and normals only.
  - e5m2: 84 codes, zero and normals only, with |v| ≤ 16.
  - sem5 e4m3 wide-range: 238 codes.
  - **fp6/fp4 subnormal decoding is CONFIRMED.** A flush-to-zero decode scores 5–732/8192.
  - fp8 subnormals, large e5m2 exponents and NaN/Inf inputs were never fed.

## 4. Mixed A/B formats
- 'f8f6f4 A=e4m3 B=e2m1' (idesc 0x08101410, afmt=0, bfmt=5) scores 8192/8192, with A in byte layout and B in chunk16. **CONFIRMED**.
- No other combination was tested.

## 5. f16 accumulator (cfmt=0)
Test: 'f16 in f16 acc (cfmt0)', idesc 0x08100000, f16 inputs (`v/misc_check.log`, `an/f16acc.log`).
- **Not packed in pairs.** Each D element takes one 32-bit TMEM column, with N columns for N=64. The f16 result is in the **low 16 bits**, and the high 16 bits are written as 0 in all 8192 cells (the sentinel is overwritten).
- **Values.** The low half equals f16(exact) in 8192/8192 cells. Columns 64–255 still hold the sentinel. The pair-packed hypothesis scores 199/4096.
- **Correction to sem3.** sem3's "f16 pairs packed ... match=False" was a wrong hypothesis on its part, not a hardware failure.
- **Rounding.** The f16 output rounding and accumulation precision are NOT-EVALUATED, because every sum is an exact integer with |sum| ≤ 65.
- **cfmt=0 with bf16 inputs traps.** `sem2_result.json` 'c_format=0 (F16 accum)' gives ILLEGAL_INSTRUCTION; 'c_format=2 (S32) on bf16' and 'c_format=3' also trap.

## 6. tf32 input conversion
Across all 11 tf32 dumps, the only (kept mantissa bits ∈ 8..23) × {trunc, rne} variant that is 100% is **10 bits, truncation** (the low 13 bits of the fp32 pattern are masked). The accumulation model is unchanged (`v/misc_check.log`, `an/tf32_an.log`).
- **Rounding mode.** sem3 'tf32 (A has bits below tf32 mantissa)' separates truncation from RNE: RNE-10 scores 766/8192 (7426 discriminating cells), and keep-11 also scores 766.
- **Truncation is toward zero, not floor.** Round-down (floor) to 10 bits fails: 766 on that test, 1316 on 'A=v+2^-10', 583 on the others.
- **Width, from both sides.** sem4 'tf32 A=v+2^-10' rules out keeping 11 bits (keep-11 scores 720) and 9 bits (keep-9 scores 1261). 'A=v+2^-11' gives keep-11 1261.
- **Operand coverage.** Only A carried sub-tf32 bits; B's low 13 bits are 0 in every tf32 dump. So B-operand truncation is NOT-EVALUATED.

## 7. int8 (sem3, cfmt=2 / S32)
Source: `v/misc_check.log`, `an/int8_an.log`.
- **Signedness bits.** a_fmt and b_fmt bit 0 is signed=1, unsigned=0, independently for each operand. 's8 x s8', 'u8 x u8', 's8 x u8' and 'u8 x s8' each give an exact int32 dot product in 8192/8192 cells. The opposite-signedness model scores 0, 0, 3 and 17.
- **Saturate.** 'i8 saturate s8xs8' (bit 3) is legal and gives identical exact results (max |sum| 120,387). Actual saturation is **NOT-EVALUATED**, and structurally cannot be tested by one K=32 MMA without C: the largest possible |sum| is 32·255·255 = 2,080,800, far below 2^31. A test needs C close to INT32_MAX.
- **Illegal settings.** 'i8 negate A (bit13)' and 'i8 cfmt=1 (F32)' both give CUDA_ERROR_ILLEGAL_INSTRUCTION (`sem3_result.json`).

## 8. e4m3 wide-range behaviour (sem5 'e4m3 wide-range 1 MMA')
Statistics are over all 8192 cells (`v/c_and_wide.log`, `v/wide_check2.log`).
- **Data.** 238 finite normal codes, including ±448, with no zeros or subnormals. The exponent-sum spread within one cell is up to 28 binades.
- **Products lost to the grid.** Out of 262,144 products:
  - 1114 fall wholly below the grid and contribute nothing;
  - 29,061 straddle the grid, and 17,659 of those actually lose nonzero bits.
- **Gap from IEEE rounding.** The hardware equals RN(exact) in only 4832/8192 cells and RZ(exact) in 6858/8192.
- **Error direction.** The signed split is below 3744, above 3822, equal 626; on the every-4th sample of 512 cells it is 231/246/35. That signed balance would also arise under pure RZ, because about half the results are negative. The decisive statistic is |D| > |exact| in 1038 cells, which only per-term truncation of opposite-sign terms can produce.
- **Error size.** |D−exact| is at most 26.625 grid LSBs (2^(X−25)), and up to 512 ulp of exact under cancellation. The 512-cell sample gave 18.44 LSB and 352 ulp, which understates the maximum.
- **Same law for bf16.** sem4 bf16 shows the same behaviour:
  - spread 37;
  - 4275 products dropped, 69,964 straddling;
  - |D| > |exact| in 1172 cells;
  - at most 29.09 LSBs and 717.06 ulp (the sample gave 15.39 LSB).
- The two-MMA e4m3 result follows the same law (§2).

## 9. Block-scale factors (sem5 and sem6; M=128, data all 1.0, SFA at TMEM col 384, SFB at col 448)
Method: each hypothesis predicts every D cell from the uploaded TMEM image (`v/sf_check.py` → `v/sf_check.log`, `v/sf_nvalt.log`; `an/sf_an.py`). H1 is 100% on all 18 sem6 dumps (3 kinds × A/B × 3 phases), 368,640 cells.

| kind (form, idesc N=64) | K/MMA | block | SFs per row per MMA | codec |
|---|---|---|---|---|
| mxf8 (qs_ss, 0x08900000) | 32 | 32 | 1 | ue8m0 = 2^(c−127) |
| mxf4 (o2_ss, 0x08900480) | 64 | 32 | 2 | ue8m0 |
| nvf4 (o4_ss, 0x08100480) | 64 | 16 | 4 | ue4m3 (e4m3 value; only powers of two 2^-6..2^6 were tested) |

**Where each scale factor lives (the same for all three kinds):**
- **SFA for A row m** (= D lane m): TMEM lane **m**, column **sfa+m//32**.
  - Reading lane m%32 instead scores 4096 (phase 2) and 2048 (phase 3) out of 8192.
  - Using no column step scores 2048 (phase 1) out of 8192.
- **SFB for B row n, read for D row m:** TMEM lane **32·(m//32)+n%32**, column **sfb+n//32**. The scale factors must therefore be present in every lane quadrant that D uses.
  - Reading quadrant 0 (lane n%32) only scores 24576 (phase 2) and 20480 (phase 3) out of 32768.
  - sem5's SFB images repeat per quadrant (lane&15), so they cannot test this.
- **Which byte:**
  - **mxf8:** byte = a_sf_id (idesc bits 29–30) for A and b_sf_id (bits 4–5) for B. sem5 'mxf8 SFA/SFB sf_id=0..3' each score 8192/8192 at byte = sf_id, with NaN cells taken as 0x7fffffff, and only 128 (SFA) or 0 (SFB) at any other byte.
  - **mxf4:** bytes {0,1} of that column. Only sf_id=0 was tested.
  - **nvf4:** bytes {0,1,2,3}. For rows/cols 96–127 the alternative "bytes 0–2 plus byte 0 of the next column" scores 0/2048 (SFA, phases 1 and 3) and 0/4096 (SFB, phase 1). For quadrants 0–2 the sem6 encoding x=3c+b cannot separate the two (the alternative scores 6144/6144 and 12288/12288 there).

**Arithmetic:**
- **Formula.** D = Σ_blocks blk·SA·SB is exact for power-of-two scales. Only power-of-two scales and unit data were used, so the rounding of block-scaled sums and the block-scaled accumulation grid are untested.
- **ue8m0 extremes** (`v/sf_check.log`, `an/sf_over.log`):
  - Code 0 means 2^-127; it is not flushed (D = 0x02800000, 128 cells).
  - Code 255 gives NaN 0x7fffffff (128 cells).
  - Codes 250–254, where 32·2^(c−127) ≥ 2^128, give **+inf 0x7f800000** (640 cells), not FLT_MAX, even though the output rounding is RZ. Codes 240–249 are exact.

**Two corrections to the existing record:**
- sem6's own printout shows lanes 25/26 for mxf4/nvf4. That is an artifact of its `decode_set`, which merges equal-exponent blocks: two blocks of 2^x read as 2^(x+1). The true lane is m.
- B rows n ≥ 128 (N=256): every D[:,128:] equals blk·nblk·1.0.
  - A wrap onto sfb+(n%128)//32 is refuted (for example 20480/32768 for mxf8 phase 1).
  - The cells actually read hold 1.0 in all three phases. These are the default cells sfb+4..7, or the only in-region alias: lane 0/col sfb+0/byte 0 for mxf8/mxf4, and lane 78/col sfb+2/byte 0 for nvf4.
  - So the location is consistent with sfb + n//32 but NOT-EVALUATED.

## Verdict summary
**CONFIRMED:**
- the accumulation model of §1 (100% in two independent implementations);
- F=25 on the bf16 and e4m3 pipes;
- C's exponent in the anchor max;
- tf32 truncation toward zero to 10 bits (A operand);
- chunk16 layout with padding ignored, and fp4 order LSB-first;
- fp6/fp4 subnormal decoding;
- e4m3/e5m2 byte encodings;
- mixed e4m3×e2m1;
- f16-accumulator packing;
- int8 signedness and exactness;
- the SF lane/column/byte map for mxf8, mxf4 and nvf4 (B rows < 128; nvf4 bytes separated only in quadrant 3), and mxf8 sf_id;
- ue8m0 code 0 and code 255;
- block-scaled overflow → +inf.

**REFUTED:**
- RN or RZ of the exact sum, and exact-sum-then-grid-truncate;
- F≠25;
- anchoring on the normalised product exponent;
- floor truncation;
- per-term RNE;
- RNE output;
- grouped-K alignment;
- C excluded from the max, or added as a separate fp32 add;
- tf32 RNE, floor, or keeping 9 or ≥11 bits;
- FTZ of fp6/fp4 subnormals;
- f16 results packed in pairs;
- byte/byte_hi/dense fp6 and fp4 layouts, and MSB-first fp4;
- SFB read from quadrant 0 only;
- SFA read from lane m%32;
- SFA with no column step;
- n ≥ 128 wrapping onto sfb+0..3.

**NOT-EVALUATED:**
- whether zero products enter the anchor max;
- the anchor exponent of subnormal operands;
- the sign of an all-(−0) sum;
- whether C's low bits are truncated to the grid;
- C behaviour for f16/tf32/fp6/fp4 and for cfmt=0;
- f16-accumulator rounding;
- fp6 order inside a chunk;
- mixed combinations other than e4m3×e2m1;
- tf32 B-operand truncation;
- fp8 subnormal/NaN/Inf inputs and large e5m2 exponents;
- int8 saturation;
- the SFB location for n ≥ 128;
- nvf4 byte 3 vs next-column byte 0 in quadrants 0–2;
- mxf4 sf_id;
- non-power-of-two ue4m3 scales;
- mxf4/nvf4 data-element packing (the data was uniform 0x22);
- the accumulation grid of the block-scaled kinds.