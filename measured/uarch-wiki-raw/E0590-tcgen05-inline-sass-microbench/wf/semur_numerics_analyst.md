# E0580 numerics: re-derived offline from the sem3–sem6 dumps (B200, sm_100a)

## How this was done (CPU only, no GPU work)
- **Working copy.** Everything was copied to `/tmp/sem_numerics/`, and the `sys.path` inserts were changed to absolute paths. My analysis scripts and logs are in `/tmp/sem_numerics/an/`.
- **Pickles.** The pickle sha256 values match `wiki/experiments/E0580-.../gen/LARGE_ARTIFACTS.sha256`. They were unchanged after the analysis.
- **How the scripts were run.** `semN.py` ran only through `an/stubrun.py`:
  - It puts a stub `semrun` module in `sys.modules`. In the stub, `sem_item` returns a placeholder and never builds a cubin or contacts KernelScope, and `run_items` raises an error.
  - It refuses to run a script whose `_outs.pkl` is missing.
  - `sem1.py` and `sem2.py` were not run. I read their code and `sem2_result.json` instead.
- **The images are reproducible.** Re-running sem3 and sem4 offline gives verdict JSONs identical to `sem3_result.json` and `sem4_result.json` (`an/repro.log`).
- **What the models read.** Every model reads the operands back from the actual uploaded smem/TMEM images (`numlib.read_rows`, K-major, no swizzle, LBO=128, SBO=256). It never reuses the scripts' own reference matrices.
- **Comparisons are bit-exact.** Each comparison is on the uint32 value in every D cell.

## 1. Accumulation model: CONFIRMED, 229,376/229,376 cells (100%) over 28 dumps
Script: `an/final_model_check.py` (log and json beside it). For each D[m,n]:
1. **Decode exactly.** Each element is converted to an integer form M·2^e. tf32 is first truncated to 10 mantissa bits (see §6).
2. **Compute products exactly.** Each p_k = a_k·b_k exactly. Its *exponent sum* is s_k = ea_k + eb_k, using unbiased exponents (a subnormal counts as 1−bias).
3. **Find the anchor.** X = max(s_k over nonzero products, and the unbiased exponent of the fp32 accumulator C when accumulating).
4. **Truncate each product.** Every product is truncated **toward zero** (sign-magnitude) to a multiple of **2^(X−25)**. Products lie in [2^s, 2^(s+2)), so the aligned window spans 2^(X+1) down to 2^(X−25).
5. **Add exactly.** The truncated terms (plus C) are summed exactly as integers.
6. **Round once.** The sum is rounded **toward zero** to fp32. Exact cancellation gives **+0**: 269 cells, and −0 never occurs (`an/zeros.log`).

### Which dumps pin the model
The model is the *only* variant that is 100% on all 15 single-MMA dumps. The search space was F 18..33 × anchor {exponent sum, normalised product exponent} × per-term {rz, floor, rne} × output {rz, rne} (`an/acc_search.log`). The runner-up, (F=26, normalised anchor), scores 121,747/122,880.

Only the wide-range dumps fix F=25. On those, each alternative scores as follows (out of 8192 cells; `an/acc_search.json`, `an/acc_alt.log`, `an/xcheck.log`):

| alternative | sem4 'bf16 wide-range rounding' | sem5 'e4m3 wide-range 1 MMA' |
|---|---|---|
| F=24 | 6175 | 6258 |
| F=26 | 7119 | 7259 |
| anchor = normalised product exponent | 7196 | 7412 |
| floor (two's-complement) truncation | 4933 | 6086 |
| per-term RNE | 6455 | 6823 |
| RNE output | 5086 | 5271 |
| RN(exact sum) | 4609 | 4832 |
| RZ(exact sum) | 6565 | 6858 |
| K split into groups of 4/8/16 with their own alignment | 6747–7215 | 6925–7496 |

So the alignment is a single one across the full K of the instruction: 16 for bf16, 32 for e4m3.

### What is pinned and what is only consistent
- **Pinned to F=25:** the kind::f16 pipe (bf16) and the f8f6f4 pipe (e4m3).
- **Consistent only:**
  - sem3 e4m3 moderate range: consistent for F ≥ 25.
  - e5m2: consistent for F ≥ 24.
  - f16→f32, all tf32, fp6/fp4 and mixed: consistent for F 18–33, because their data sums are exact.
- **Independent implementation.** A separate Python-int implementation gives the same 8192/8192 on both wide-range dumps (`an/xcheck.log`).

## 2. Does the accumulator C join the same alignment?
Two-MMA dumps: the first MMA runs with !UPT and the second with UPT, so D2 = f(C=D1, A·B) (`gen_sem.py` docstring). Scores below are out of 8192 (`an/c_search.log`, `an/c_detail.log`).

| dump | C used | model | D2 == 2·D1 | C excluded from the max |
|---|---|---|---|---|
| sem5 'e4m3 wide-range 2 MMAs' | the hardware D1 (the 1-MMA dump of the same image) | 8192 | 8063 | 8063 |
| sem5 'bf16 wide-range 2 MMAs (C=first)' | model D1 | 8192 | 7955 | 7955 |

- **Comparing C's exponent with an offset fails.** Offsets −2/−1/+1/+2 score 8063/8062/7629/5794 (e4m3) and 7955/7956/7487/5373 (bf16).
- **A separate fp32 add also fails.** Adding C after rounding the dot product (rz or rne) scores 8063 (e4m3) and 7955 (bf16).
- **Verdict:**
  - C's unbiased exponent enters the anchor max directly against the products' exponent sums: **CONFIRMED**.
  - Whether C's own low bits are truncated to the grid: **NOT-EVALUATED**. Zero cells have C bits below the grid. This is unavoidable when C = D1 of the same products.
  - So the README's "C is aligned onto the same grid" is confirmed only for the exponent.

## 3. f8f6f4 element encodings and packing (sem3, kind::f8f6f4, UTCQMMA q_ss, K=32 per MMA)
- **Format codes.** The idesc a/b fmt codes are e4m3=0, e5m2=1, e2m3=3, e3m2=4, e2m1=5. Each scores 8192/8192 under the model.
- **e4m3 and e5m2: one byte per element, IEEE-style.**
  - e4m3: bias 7, 0x7e = 448. e5m2: bias 15.
  - Tests 'f8f6f4 e4m3 byte' and 'f8f6f4 e5m2 byte' score 8192/8192 each.
  - `sem3_result.json` reports "match=False" for these (681 and 19 cells). That is accumulation rounding, not encoding: those cells are not exact in fp32, and the RZ-grid model explains every one.
- **e2m3, e3m2 and e2m1 use the "chunk16" smem layout:**
  - Each 16-byte chunk of a K-major row holds 16 consecutive K elements.
  - The elements are bit-packed LSB-first into the first 16·nb/8 bytes of the chunk, read as one little-endian integer. Element i of the chunk sits at bits [i·nb, (i+1)·nb).
  - fp4 uses bytes 0–7 (element 2j in the low nibble of byte j, element 2j+1 in the high nibble). fp6 uses bytes 0–11.
  - Bytes 8–15 (fp4) and 12–15 (fp6) are padding and are **ignored**.
  - So a K=32 row takes 32 B for every f8f6f4 type, the same smem footprint as fp8.
- **Evidence for chunk16** (`an/layout_alt.log`):
  - Reading every sub-byte image as chunk16 reproduces all 9 tests at 8192/8192. That includes the *wrong* D values of the 'byte' and 'byte_hi' images.
  - Those images had nonzero padding: 3028/3072 (e2m3), 3004/3072 (e3m2) and 5773/6144 (e2m1) padding bytes (`an/wide_stats.log`).
  - Reading the same images as byte, byte_hi, or dense 32-element packing scores 0–35/8192.
  - The hardware D for 'e2m1 byte' and 'e2m1 byte_hi' is bitwise identical.
- **K order inside a chunk:**
  - With the same format on A and B, the dot product cannot see the order: reading each chunk MSB-first also scores 8192.
  - The mixed test 'f8f6f4 A=e4m3 B=e2m1' breaks the symmetry. LSB-first chunk16 scores 8192 and MSB-first scores 0. So fp4 order is **CONFIRMED** (byte k of e4m3 pairs with fp4 element k).
  - fp6 order inside a chunk is **NOT-EVALUATED**. Only the 6-bit field boundaries are confirmed.
- **Code coverage** (hardware view, `an/wide_stats.log`):
  - e2m3: all 64/64 codes, including subnormals.
  - e3m2: 58/64 codes; values 20/24/28 were not drawn.
  - e2m1: all 16/16 codes.
  - e4m3 (sem3): 164 codes, normals only.
  - e5m2: 84 codes, normals only.
  - fp6/fp4 subnormal decoding is confirmed. fp8 subnormals and NaN/Inf inputs were never fed.

## 4. Mixed A/B formats
- 'f8f6f4 A=e4m3 B=e2m1' (idesc 0x08101410, afmt=0, bfmt=5) scores 8192/8192, with A in byte layout and B in chunk16. **CONFIRMED**.
- No other combination was tested.

## 5. f16 accumulator (cfmt=0)
Test: 'f16 in f16 acc (cfmt0)', idesc 0x08100000, f16 inputs (`an/f16acc.log`).
- **Not packed in pairs.** Each D element takes one 32-bit TMEM column, with N columns for N=64. The f16 result is in the **low 16 bits**, and the high 16 bits are written as 0 in all 8192 cells (the sentinel is overwritten).
- **Values.** The low half equals f16(exact) in 8192/8192 cells. Columns 64–255 still hold the sentinel.
- **Correction to sem3.** sem3's "f16 pairs packed ... match=False" was a wrong hypothesis on its part, not a hardware failure.
- **Rounding.** The f16 output rounding and accumulation precision are NOT-EVALUATED, because every sum is an exact integer ≤ 65.
- **cfmt=0 with bf16 inputs traps.** `sem2_result.json` 'c_format=0 (F16 accum)' gives ILLEGAL_INSTRUCTION; cfmt=2/3 on bf16 also trap.

## 6. tf32 input conversion
Across all 11 tf32 dumps, the only (kept mantissa bits ∈ 8..23) × {trunc, rne} variant that is 100% is **10 bits, truncation** (the low 13 bits of the fp32 pattern are masked, which rounds toward zero). The accumulation model is unchanged (`an/tf32_an.log`).
- **Rounding mode.** sem3 'tf32 (A has bits below tf32 mantissa)' separates truncation from RNE: RNE-10 scores 766/8192 (7426 discriminating cells), and keep-11 also scores 766.
- **Width.** In sem4: 'tf32 A=v+2^-10' rules out keeping ≥11 bits (keep-11 scores 720), and 'A=v+2^-11' gives keep-11 1261.
- **Operand coverage.** Only A carried the sub-tf32 bits, so B-operand truncation is NOT-EVALUATED.

## 7. int8 (sem3, cfmt=2 / S32)
Source: `an/int8_an.log`.
- **Signedness bits.** a_fmt and b_fmt bit 0 is signed=1, unsigned=0, independently for each operand. 's8 x s8', 'u8 x u8', 's8 x u8' and 'u8 x s8' each give an exact int32 dot product in 8192/8192 cells. The opposite-signedness model scores 0, 0, 3 and 17.
- **Saturate.** 'i8 saturate s8xs8' (bit 3) is legal and gives identical exact results. Actual saturation is **NOT-EVALUATED**: the largest |sum| is 120,387, so no overflow is possible.
- **Illegal settings.** 'i8 negate A (bit13)' and 'i8 cfmt=1 (F32)' both give CUDA_ERROR_ILLEGAL_INSTRUCTION.

## 8. e4m3 wide-range behaviour (sem5)
- **Data.** 238 finite normal codes, including ±448, with no zeros or subnormals. The exponent-sum spread within one cell is up to 28 binades (`an/wide_stats.log`).
- **Products lost to the grid.** 1114 of 262,144 products fall wholly below the grid and contribute nothing; 29,061 are partially truncated.
- **Gap from IEEE rounding.** The hardware equals RN(exact) in only 4832/8192 cells and RZ(exact) in 6858/8192.
- **The error is not directed.** In 512 sampled cells, D is below exact in 231, above in 246 and equal in 35. That happens because truncation toward zero moves positive and negative terms in opposite directions.
- **Error size.** |D−exact| is at most 18.44 grid LSBs (2^(X−25)), up to 352 ulp of exact under cancellation.
- **Same law for bf16.** sem4 bf16 shows the same behaviour: spread 37, 4275 products dropped, at most 15.39 LSBs. The two-MMA e4m3 result follows the same law (§2).

## 9. Block-scale factors (sem5 and sem6; M=128, A=B=1.0, SFA at TMEM col 384, SFB at col 448)
Method: each hypothesis predicts every D cell from the uploaded TMEM image (`an/sf_an.py`). H1 is 100% on all 18 sem6 dumps (3 kinds × A/B × 3 phases), 368,640 cells.

| kind (form, idesc N=64) | K/MMA | block | SFs per row per MMA | codec |
|---|---|---|---|---|
| mxf8 (qs_ss, 0x08900000) | 32 | 32 | 1 | ue8m0 = 2^(c−127) |
| mxf4 (o2_ss, 0x08900480) | 64 | 32 | 2 | ue8m0 |
| nvf4 (o4_ss, 0x08100480) | 64 | 16 | 4 | ue4m3 (e4m3 value, tested 2^-6..2^6) |

**Where each scale factor lives (the same for all three kinds):**
- **SFA for A row m** (= D lane m): TMEM lane **m**, column **sfa+m//32**.
  - Reading lane m%32 instead scores 4096 (phase 2) and 2048 (phase 3) out of 8192.
  - Using no column step scores 2048 (phase 1) out of 8192.
- **SFB for B row n, read for D row m:** TMEM lane **32·(m//32)+n%32**, column **sfb+n//32**. The scale factors must therefore be present in every lane quadrant that D uses.
  - Reading lane n%32 only scores 24576 (phase 2) and 20480 (phase 3) out of 32768.
- **Which byte:**
  - **mxf8:** byte = a_sf_id (idesc bits 29–30) for A and b_sf_id (bits 4–5) for B. sem5 'mxf8 SFA/SFB sf_id=0..3' each score 8192/8192 at byte = sf_id and only 128 or 0 at any other byte.
  - **mxf4:** bytes {0,1} of that column (sf_id=0).
  - **nvf4:** bytes {0,1,2,3}. For rows/cols 96–127 the alternative "bytes 0–2 plus byte 0 of the next column" scores 0/2048 and 0/4096. For quadrants 0–2 the sem6 encoding x=3c+b cannot separate the two.

**Arithmetic:**
- **Formula.** D = Σ_blocks blk·SA·SB is exact for power-of-two scales.
- **ue8m0 extremes** (`an/sf_over.log`):
  - Code 0 means 2^-127; it is not flushed (D = 0x02800000, 128 cells).
  - Code 255 gives NaN 0x7fffffff (128 cells).
  - Results ≥ 2^128 give **+inf 0x7f800000** (640 cells), not FLT_MAX, even though the output rounding is RZ.

**Two corrections to the existing record:**
- sem6's own printout shows lanes 25/26 for mxf4/nvf4. That is an artifact of its `decode_set` (equal exponents across blocks merge); the true lane is m.
- B rows n ≥ 128 (N=256) never read sfb+0..3. They read cells holding the default 1.0 (or lane 0/col 0/byte 0, whose encoded value is the same 1.0). So their location is consistent with sfb + n//32 but NOT-EVALUATED.

## Verdict summary
**CONFIRMED:**
- the accumulation model of §1;
- C's exponent in the anchor max;
- tf32 truncation to 10 bits (A operand);
- chunk16 layout with padding ignored and fp4 order LSB-first;
- e4m3/e5m2 byte encodings;
- mixed e4m3×e2m1;
- f16-accumulator packing;
- int8 signedness and exactness;
- the SF lane/column/byte map for mxf8, mxf4 and nvf4 (rows < 128), and mxf8 sf_id;
- ue8m0 code 0 and code 255;
- block-scaled overflow → +inf.

**REFUTED:**
- RN or RZ of the exact sum;
- F≠25;
- anchoring on the normalised product exponent;
- floor truncation;
- grouped-K alignment;
- C excluded from the max, or added as a separate fp32 add;
- f16 results packed in pairs;
- byte/byte_hi/dense fp6 and fp4 layouts;
- SFB read from quadrant 0 only;
- SFA read from lane m%32.

**NOT-EVALUATED:** see `open`.