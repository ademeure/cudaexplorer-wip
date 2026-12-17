## x_blockscale: block-scaled tcgen05 on B200 (E0580 extension)

**Run.** 2026-10-12, 09:20–10:26 UTC, on an NVIDIA B200 (sm_100a, uuid GPU-0c1c2e08-<redacted>, 148 SMs, 1965 MHz). These are recorded per item in `raw/*.json`.

**Where things are.** Directory `X = $SP/tc5/x_blockscale/`. All file names below are relative to X.
- The sub-agent policy blocked writing `FINDINGS.md`. This text is the findings.
- `verdicts.json` holds the machine-readable verdicts.

**Instruments.**
- Semantics cubin `tc5_sem`, patch 2, sha 9cd7cc73…90e7, run unchanged.
  - idesc, the descriptors, and `tmem[UDV3.x/.y]` (sfa/sfb) are runtime cfg words.
  - Kernels: `sem_qs_ss`/`qs_ts` (UTCQMMA+SF), `sem_o2_ss` (UTCOMMA, 2X), `sem_o4_ss`/`o4_ts` (UTCOMMA.4X).
- New artifact `tc5x_blockscale_1`, patch 2, sha 8700cf80…69ed. Built from `gen_bs1.py`/`bs1.cu`. Kernels:
  - `sem_o2_ts` (mxf4 TS);
  - `sem_qs_ss_a256` and `sem_o4_ss_a256` (256-column TMEM allocation).
- Binary-edited `tc5_sem` for EXP17: the first UTCOMMA of `sem_o2_ss`/`sem_o4_ss` (word 458) was set to UPT. The edit is logged in `exp17_cubin_edits.json`.
- Timing: `tc5_mma_all` ladders (`tm1_timing.py`).
- Library: `bslib.py` (idesc builder with 3-bit formats, K-major no-swizzle LBO=128/SBO=512, SF patterns and decoders).

**Kind labels used below.**

| label | instruction | data | scale | K per MMA |
|---|---|---|---|---|
| mxf8 | UTCQMMA+SF | e4m3 | ue8m0 | 32, one block of 32 |
| mxf4 | UTCOMMA 2X | e2m1 (fmt 1) | ue8m0 | 64, two blocks of 32 |
| nvf4 | UTCOMMA.4X | e2m1 | ue4m3 | 64, four blocks of 16 |
| mx4x8 | UTCOMMA.4X | e2m1 | ue8m0 (bit 23 = 1) | 64, four blocks of 16 |

**SF decode method.**
- Data is 1.0 everywhere. A is one-hot in one K-block, and the other operand's SF is 1.0. So D[m,n]/blk is exactly one scale value.
- The tested SF words carry one of two codes: a (column, byte) code (`cb`) or a lane code (`ln`, plus `lnhi` for ue4m3).
- Base layout for sf_id=0, from `x_sparse/check_sf.json`:
  - SFA(m, j) = TMEM[lane m][sfa + m/32], byte j.
  - SFB(n, j) as read by D row m = TMEM[lane 32·(m/32) + n%32][sfb + n/32], byte j.

### Verdicts

| # | question | verdict | evidence |
|---|---|---|---|
| 1 | 1X (UTCQMMA+SF) sf_id | CONFIRMED: sf_id 0–3 are all legal and select **byte sf_id**. Column and lane are unchanged. Same for SS, TS, and fp6/fp4 data. | `an1_exp1.log`; `exp7.log` (TS); `exp5.log` (rows `sf_id=1..3`, 16384/16384) |
| 1 | 2X (UTCOMMA) sf_id | CONFIRMED: sf_id 0 → bytes {0,1}; sf_id 2 → bytes {2,3}, i.e. block j uses byte sf_id+j. **sf_id 1 and 3 trap with CUDA_ERROR_ILLEGAL_INSTRUCTION (715)**, on A and on B, SS and TS. | `an1_exp1.log`; `exp18.log` (TS) |
| 1 | 4X (UTCOMMA.4X), ue4m3 and ue8m0 | CONFIRMED: sf_id 0 only (bytes 0–3). **sf_id 1–3 trap with 715**, SS and TS. | `an1_exp1.log`; `exp7.log` |
| 2 | SF column alignment | CONFIRMED: the column must be **even**. An odd column (+1/+3/+5) gives **CUDA_ERROR_MISALIGNED_ADDRESS (716)**. Even offsets (+2/+4/+8/+16/+32) are used as given, with no rounding. Holds for all 3 kinds, SFA and SFB. | `an2_addr.json` |
| 2 | SF lane field (addr = lane<<16 \| col) | CONFIRMED: lane 1/16/31 → **716**. Lane 32/64/96 is **ignored** (cb and ln laws hold 128/128 and 1024/1024). | `an2_addr.json` |
| 2 | SF footprint near the end of TMEM | CONFIRMED: SFA (M=128, 4 columns) at col 508 and SFB (N=256, 8 columns) at col 504 are legal. SFA at 510/512/600 and SFB at 508/512 give **CUDA_ERROR_ILLEGAL_ADDRESS (700)**. | `an2_addr.json` |
| 2 | SF footprint vs. a 256-column allocation | CONFIRMED: **no trap** when the SF footprint lies at or past the allocation end (cols 254–257, 256, 300, 384). Those bytes read as 0x00 in this run (D = 0x02800000 = 32·2^-127). Crossing column 512 still gives 700. | `exp18.log`, `an18_unalloc.json` |
| 3 | bit 23 legality | CONFIRMED: bit23 = 0 (ue4m3) **traps 715** on UTCQMMA+SF (e4m3, e2m3, e3m2 and e2m1 data) and on UTCOMMA 2X. UTCOMMA.4X accepts both ue4m3 and ue8m0. | `exp3.log`, `exp8.log`, `an1_exp1.log` |
| 3 | ue8m0 arithmetic | CONFIRMED (details in A1) | `exp3.log`, `an3_special.json`, `exp15.log` |
| 3 | ue4m3 arithmetic | CONFIRMED (details in A1) | same files |
| 4 | idesc bit 31 (k_size) on B200 | **Ignored.** D is bit-identical to k_size=0 for all 4 kinds and K is unchanged (data beyond K stays unused). No trap. cy/MMA and single-MMA completion are identical. | `an4_ksize.json`; `tm1.log` |
| 5 | mxf8f6f4 with fp6/fp4 data | CONFIRMED: all 25 A×B format pairs {e4m3, e5m2, e2m3, e3m2, e2m1} match exactly (16384/16384 each). Model: fp6/fp4 in `chunk16` packing, D = sfa·sfb·Σab with ue8m0 per row/column. | `exp5.log`, `exp5_f6f4_result.json` |
| 5 | format code 2 under f8f6f4 (block-scaled **and dense**) | CONFIRMED **E3M4**: sign, 3-bit exponent with bias 3, 4-bit mantissa, subnormals. Only 0x7f/0xff are NaN. Format codes 6 and 7 trap 715. | `an5c_e3m4.json` (16384/16384 A and B); `exp7.log` (exhaustive: 254/256, the misses are 0x7f/0xff = NaN) |
| 6 | M=64 block-scaled | CONFIRMED trap 715 (N=64 and 128, all 4 kinds). M=32, M=256 without 2-CTA, and N=0 also trap 715. | `exp4.log` |
| 6 | M=128, N=8..256 | CONFIRMED legal for all 4 kinds (details in R6). | `exp4.log`, `tm1.log` |

For row 3, bit 23 = 1 with 4X decodes as ue8m0 in every cell: `an1_exp1.log`, rows `mx4x8 ... 128/128, 1024/1024`.

### R1. sf_id hit counts (`an1.py` → `an1_exp1.log`, `exp1_sfid_..._an.json`; raw `raw/exp1_mxf8_mxf4_nvf4_mx4x8_0.json`)

Each cell is hits/total against "byte = sf_id + j, column = base + row/32, base lane law".
- The A operand has 128 rows. The B operand has 4 sub-partitions × 256 columns = 1024.
- Every legal (kind, sf_id, block, pattern) cell is 100%.
- Every illegal sf_id gives 715 in every cell.

| kind | legal sf_id (A, B) | 715 |
|---|---|---|
| mxf8 | 0, 1, 2, 3 | none |
| mxf4 | 0, 2 | 1, 3 |
| nvf4 | 0 | 1, 2, 3 |
| mx4x8 | 0 | 1, 2, 3 |

### R3. Scale arithmetic (`exp3_fmt.py` → `exp3.log`, `exp3_fmt_result.json`, `an3.py` → `an3_special.json`, grids `exp3_fmt_*_h{0,1}.npy`)

**Setup.** Full 256×256 code grid: SFA code = row, SFB code = column. Data = 1.0. Prediction: D = K·f(a)·f(b).

**Fit by hypothesis.**

| kind | ue8m0 | ue4m3 signed | ue4m3 sign ignored |
|---|---|---|---|
| mxf8, mxf4, mx4x8 | **65536/65536** | 710 (mxf8) / 708 (mxf4, mx4x8) | 740 (mxf8) / 738 (mxf4, mx4x8) |
| nvf4 | 738 | 33784 | **65536/65536** |

**ue8m0 specifics (all three ue8m0 kinds).**
- Code 0x00 is 2^-127, not zero: 0x00×0xfe gives K.
- Code 0xff gives NaN = 0x7fffffff whatever the partner code, including 0x00.
- A result is 0 iff its exponent is < -149, denormal iff it is in [-149, -127), and +inf iff the exponent is > 127. All three rules are True in `an3_special.json`.
- mxf8 counts: 8778 inf, 2576 denormal, 5050 zero.

**ue4m3 specifics.**
- The sign bit is ignored: 0x80 = 0 and 0xb8 = 1.0.
- 0x7f and 0xff give NaN, even when the partner scale is 0.
- Subnormal codes are exact: 0x01×0x01 gives 64·2^-18.
- Maximum is 0x7e×0x7e = 12845056. No inf is possible.

**NaN with zero data.** A NaN scale on a block whose data is all zero still gives NaN 0x7fffffff, on SFA or SFB, for mxf4, mx4x8 and nvf4 (`exp15.log`).

### A1. Accumulation law (new; fitted, then tested a priori)

**LAW-O (UTCOMMA 2X/4X).**
1. Split K into 16-element chunks. A 2X block counts as 2 chunks.
2. For each chunk, P_c = s_c·Σab is exact.
3. es_c is the sum of the two scales' exponent fields. Take E = max es_c over chunks that have **at least one nonzero product**.
4. Truncate each P_c toward zero to a multiple of 2^(E−35).
5. Sum exactly, then round toward zero (RZ) to fp32. Overflow gives +inf.

**LAW-Q (UTCQMMA+SF).**
- Each product is truncated toward zero to 2^(max(e_a+e_b) + es − 25), then the sum is RZ'd to fp32. This is the dense 25-bit model; the exponent is the nominal one, not including the mantissa carry.
- With accumulation, C joins the reference: the grid is 2^(max(E, ⌊log2|C|⌋) − 25).

**Accumulator in LAW-O.** C joins the reference with the same width: the grid is 2^(max(E, ⌊log2|C|⌋) − 35).

**How the laws were fitted and tested.**

| test | result | file |
|---|---|---|
| Random data, wide random scales; exact-sum-then-RZ32 | fails: mx4x8 14991/16384, mxf4 15012/16384, mxf8 13309/16384 | `exp9.log` |
| Same data, LAW-O / LAW-Q | 16384/16384 on 2 seeds for each kind | `an9_final.json` |
| Width sensitivity, mx4x8 seed 0 (F2 = 34 / 35 / 36) | 16212 / **16384** / 16220 | `an9_final.json` |
| Width sensitivity, mxf8 (F = 24 / 25 / 26) | 12201 / **16384** / 14263 | `an9_final.json` |
| a priori: "every chunk's scale sets the grid, regardless of data" | **REFUTED**: a zero-data block with scale 2^51 truncates nothing | `exp11.log` |
| Which chunks count: "≥1 nonzero product" vs "nonzero chunk sum" vs "all chunks" vs exact | 128/128 for both kinds vs 111 / 111 / 94; on the 51 discriminating rows: **51** / 34 / 34 / 17 | `exp13.log` |
| nvf4 | 32768/32768 cells; 4096 discriminating cells, all hit; es 15 vs 16 brackets F = 35 | `exp14.log` |
| fp4 accumulator, C = ±1179648 / ±589824 | F = 35 gives 128/128 on all 4 configurations; C-exact gives 118–119/128; control 100 + 64 = 164 | `an17.json`, `exp17.log` |
| mxf8 accumulator | C reference k=0 gives 4096/4096; C-exact 4005 and 4019 | `exp16.log` |

**Retrodiction** (`retro_law.py` → `retro_law.json`) over every stored arithmetic cell:
- **819200/819200** cells hit.
- On cells where the law differs from exact-then-RZ32, it hits **19746/19746**: exp9 11298, exp13 4352, exp14 4096.
- exp11, exp7, exp3-align, exp5 and exp12 give the same answer under both models (0 discriminating cells), and all hit.

### R5. Other format fields and idesc bits
- **UTCOMMA 2X:** any A or B format code other than 1 traps 715 (codes 0, 2–7; `exp8.log`).
- **UTCOMMA.4X:** format codes 1–7 read as E2M1. **Code 0 reads a sign-magnitude int4** (0..7 and −0..−7) on A and on B, with both scale formats (`exp10.log`).
- **Negate bits 13 and 14:** honoured on all four kinds. One set gives −K; both set gives +K (`exp8.log`).

### R6. Timing (`tm1_timing.py` → `tm1.log`, `tm1_result.json`, raw `raw/tm1_*.json`)

148 CTAs; slope over a ladder of [32, 64, 128, 256] MMAs.

| case | cy/MMA | single-MMA completion (cy) | per-rung done, median |
|---|---|---|---|
| M=128, N=64, every kind and variant | 48 | 134 | 1622 / 3158 / 6230 / 12374 |
| M=128, N=256, every kind and variant | 128 | 230 | 4198 / 8294 / 16486 / 32870 |
| mxf4 / mx4x8, N=8 | 39 | 106 | — |
| mxf4 / mx4x8, N=16 | 39 | 110 | — |
| mxf4 / mx4x8, N=24 | 39 | 114 | — |
| mxf4 / mx4x8, N=40 | 42 | 122 | — |

- The variants covered are base, k_size=1, sf_id=3 for mxf8, and sf_id=2 for mxf4.
- The small-N mxf4/mx4x8 figures equal the existing mxf8/nvf4 cells in `gen/res_fmt_ss.json`.

**M=128 N-sweep legality** (`exp4.log`). For N ∈ {8, 16, 24, 32, 40, 48, 56, 72, 104, 120, 136, 200, 248, 256}:
- D == K in every lane and every column < N;
- columns ≥ N keep the sentinel;
- this holds for all 4 kinds.

### Traps and errors seen (exact codes)

| error | triggers |
|---|---|
| **715 ILLEGAL_INSTRUCTION** | Illegal sf_id (2X: 1, 3; 4X: 1–3); bit23 = 0 on 1X and 2X; format 6/7 under f8f6f4 (dense too); 2X format ≠ 1; M ∈ {32, 64, 256 without 2-CTA}; N = 0 |
| **716 MISALIGNED_ADDRESS** | Odd SF column; SF lane field not a multiple of 32 |
| **700 ILLEGAL_ADDRESS** | SF footprint crossing TMEM column 512 |

No hangs were seen.

**Harness gotcha.** `kbrun` exports `HERE` (= the mcp directory), and `from semrun import *` overwrote bslib's `HERE`. Because of this, the first run wrote its outputs into `$SP/mcp`. Those files were moved to X and the stray directory was removed; bslib now re-sets `HERE` after the import.