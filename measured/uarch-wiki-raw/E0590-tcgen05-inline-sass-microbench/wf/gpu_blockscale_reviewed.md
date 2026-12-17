## x_blockscale: block-scaled tcgen05 on B200 (E0580 extension) — reviewed

**Run.** 2026-10-12. Raw NVML timestamps run from 09:27 to 10:23 UTC.
- Hardware: NVIDIA B200 (sm_100a, 148 SMs, SM clock 1965 MHz).
- **Each KernelBox batch ran on a different B200 node: 25 distinct uuids in `raw/*.json`.** GPU-0c1c2e08… ran only exp1. Per-batch uuids are in `raw/*.json` → `results[].gpu`.

**Where things are.** `X = $SP/tc5/x_blockscale/`; file names below are relative to X. `verdicts.json` holds the machine-readable verdicts.

**Instruments.**
- Semantics cubin `tc5_sem`, sha 9cd7cc73…90e7.
  - idesc, the descriptors, and `tmem[UDV3.x/.y]` (sfa/sfb) are runtime cfg words.
  - Kernels: `sem_qs_ss`/`qs_ts`, `sem_o2_ss`, `sem_o4_ss`/`o4_ts`.
- `tc5x_blockscale_1`, patch 2, sha 8700cf80…69ed: `sem_o2_ts`, `sem_qs_ss_a256`, `sem_o4_ss_a256`.
- EXP17 binary edit: the first UTCOMMA (word 458) of `sem_o2_ss`/`sem_o4_ss` was set to UPT. The edited sha is eaa4284f…; the edit is logged in `exp17_cubin_edits.json`.
- Timing: `tc5_mma_all` (`tm1_timing.py`).
- Library: `bslib.py`.

**Kind labels.**

| label | instruction | data | scale | K per MMA |
|---|---|---|---|---|
| mxf8 | UTCQMMA+SF | e4m3 | ue8m0 | 32, one block of 32 |
| mxf4 | UTCOMMA 2X | e2m1 (fmt 1) | ue8m0 | 64, two blocks of 32 |
| nvf4 | UTCOMMA.4X | e2m1 | ue4m3 | 64, four blocks of 16 |
| mx4x8 | UTCOMMA.4X | e2m1 | ue8m0 (bit 23 = 1) | 64, four blocks of 16 |

**SF decode.** Data is 1.0, A is one-hot per K-block, and the other operand's SF is 1.0, so D[m,n]/blk = one scale value.
- SF words carry a (column, byte) code `cb` or a lane code `ln`/`lnhi`.
- Base layout (re-verified bit-exactly in exp1):
  - SFA(m, j) = TMEM[lane m][sfa + m/32] byte j.
  - SFB(n, j) as read by D row m = TMEM[lane 32·(m/32) + n%32][sfb + n/32] byte j.

### Verdicts

| # | question | verdict | evidence |
|---|---|---|---|
| 1 | 1X sf_id | CONFIRMED: sf_id 0–3 legal, select **byte sf_id**; column and lane unchanged (SS). fp6/fp4 data: same (exp5). TS: column and byte verified; **TS lane law not tested** (cb pattern only). | `an1_exp1.log`, `exp5.log`, `exp7.log` |
| 1 | 2X sf_id | CONFIRMED: sf_id 0 → bytes {0,1}, sf_id 2 → {2,3} (SS: block j uses byte sf_id+j). sf_id 1/3 → 715, on A and B, SS and TS. TS verifies only the byte set (all-ones A). | `an1_exp1.log`, `exp18.log` |
| 1 | 4X sf_id (ue4m3, ue8m0) | CONFIRMED: sf_id 0 only (bytes 0–3); 1–3 → 715, SS and TS. TS verifies only the sum of the 4 bytes. | `an1_exp1.log`, `exp7.log` |
| 2 | SF column alignment | CONFIRMED: odd column (+1/+3/+5) → 716. +2/+4/+8 (and +16 for ue8m0) are used as given, with no rounding. **+32 (all kinds) and +16 (nvf4) cannot be distinguished from 'offset ignored'** because the code pattern repeats. | `an2_addr.json` |
| 2 | SF lane field | CONFIRMED: lane 1/16 (SFA and SFB) and lane 31 (SFA only) → 716. Lane 32/64/96 is ignored (ln law exact). | `an2_addr.json` |
| 2 | SF footprint near TMEM end | CONFIRMED: SFA@508 (4 columns) and SFB@504 (N=256, 8 columns) are legal. SFA@510/512/600 and SFB@508/512 → 700. | `an2_addr.json` |
| 2 | SF vs 256-column allocation | CONFIRMED: no trap with the footprint at or past the allocation end (SFA 254/256/384, SFB 256/300). The bytes read as 0x00 in this single run: D = 0x02800000 (mxf8) and 0x03000000 (mx4x8). Forced zero versus stale zero is unresolved. Crossing column 512 → 700. | `exp18.log`, `an18_unalloc.json` |
| 3 | bit 23 legality | CONFIRMED: bit23 = 0 → 715 on UTCQMMA+SF (e4m3, e2m3, e3m2, e2m1 data) and on UTCOMMA 2X. 4X accepts both formats; bit23 = 1 on 4X decodes as ue8m0. | `exp3.log`, `exp8.log`, `an1_exp1.log` |
| 3 | ue8m0 / ue4m3 arithmetic | CONFIRMED (R3) | `exp3.log`, `an3_special.json`, `exp15.log` |
| 4 | idesc bit 31 on B200 | **Ignored.** D is bit-identical for all 4 kinds and K is unchanged (no K=96). No trap. cy/MMA and single-MMA completion are identical. | `an4_ksize.json`, `tm1.log` |
| 5 | mxf8f6f4 with fp6/fp4 | CONFIRMED: all 25 pairs are exact (16384/16384) under chunk16 packing with D = sfa·sfb·Σab. The data were chosen so every sum is exact, so this says nothing about rounding. | `exp5.log` |
| 5 | format code 2 under f8f6f4 | CONFIRMED **E3M4** (bias 3, subnormals), for both block-scaled and dense. Only 0x7f/0xff are NaN (exhaustive). Codes 6/7 → 715: block-scaled on A and B, dense on A only. | `exp7.log`, `an5c_e3m4.json` |
| 6 | M=64 block-scaled | CONFIRMED 715 (N=64/128, all 4 kinds). M=32, M=256 without 2-CTA, and N=0 also → 715. | `exp4.log` |
| 6 | M=128, N=8..256 | CONFIRMED legal: D==K for columns < N, and the sentinel is kept for columns ≥ N. Uniform fills mean legality and footprint only; the mapping at odd N is not verified. | `exp4.log`, `tm1.log` |

### R1. sf_id hit counts
Every legal cell matches bit-exactly: 128/128 per A test and 1024/1024 per B test in the agent's decode, i.e. 8192 and 32768 cells. Illegal sf_id values trap 715 for each (kind, operand, sf_id) item.

| kind | legal sf_id | 715 |
|---|---|---|
| mxf8 | 0–3 | none |
| mxf4 | 0, 2 | 1, 3 |
| nvf4 | 0 | 1–3 |
| mx4x8 | 0 | 1–3 |

### R3. Scale arithmetic (full 256×256 code grid, data 1.0, D = K·f(a)·f(b))

| kind | ue8m0 | ue4m3 signed | ue4m3 sign ignored |
|---|---|---|---|
| mxf8, mxf4, mx4x8 | **65536/65536** | 710 (mxf8) / 708 | 740 / 738 |
| nvf4 | 738 | 33784 (float equality; 33278 bit-exact) | **65536/65536** |

**ue8m0.**
- 0x00 = 2^-127: 0x00×0xfe gives K.
- 0xff gives NaN 0x7fffffff with any partner, including 0x00.
- With result exponent e: zero iff e < -149; **denormal iff -149 ≤ e ≤ -127 (i.e. [-149, -126))**; +inf iff e > 127. Inf was seen only for positive power-of-two results.
- mxf8 counts: 8778 inf, 2576 denormal, 5050 zero.

**ue4m3.**
- The sign bit is ignored: 0x80 = 0 and 0xb8 = 1.0.
- 0x7f and 0xff give NaN even with a zero partner.
- Subnormal codes are exact: 0x01×0x01 = 64·2^-18.
- The maximum is 12845056; no inf is possible.

**NaN with zero data.** A NaN scale on an all-zero A block still gives 0x7fffffff, on SFA or SFB, for mxf4, mx4x8 and nvf4.

### A1. Accumulation laws (fitted on exp9/exp13; a priori tests exp14 and exp17)

**LAW-O (UTCOMMA 2X/4X).**
1. Use 16-element K chunks; a 2X block is 2 chunks. The per-32-element alternative is rejected (16326/16315 vs 16384).
2. P_c = s_c·Σab, exact.
3. Take E = max es_c over chunks that hold a nonzero product, i.e. a nonzero A element. B was nonzero everywhere in the discriminating tests, so these two readings are not separated.
   - ue8m0: es_c = sum of the two scales' exponents.
   - **ue4m3 (nvf4): not unique.** 'Sum of floor(log2) of each scale, F=35' and 'floor(log2(sfa·sfb)), F=36' predict every measured nvf4 cell identically.
4. Truncate each P_c toward zero to 2^(E−35).
5. Sum exactly and round toward zero to fp32. Positive overflow gives +inf.

**LAW-Q (UTCQMMA+SF, e4m3 data only).**
- Each product is truncated toward zero to 2^(max(e_a+e_b) + es − 25), using nominal exponents. The sum is then RZ'd to fp32.
- The actual-exponent variant is rejected: 14602/14659 vs 16384.

**Accumulators (narrow scope).**
- LAW-Q, tested only with C = the result of an identical preceding MMA (C≈S): grid 2^(max(E, ⌊log2|C|⌋) − 25). This gives 16384/16384 on both seeds over all cells; k = −1 gives 16093/16111 and k = +1 gives 15152/15166.
- LAW-O, tested only with uniform C exactly cancelling S, eC ∈ {19, 20} > E = 10: grid 2^(max(E, ⌊log2|C|⌋) − 35). F=35 gives 128/128 ×4, F=34/36 give 127, and C-exact gives 118–119.
- Untested: independent C, eC < E, and per-cell random C.

| test | result | file |
|---|---|---|
| exact-sum-then-RZ32 on random data | fails: mx4x8 14991, mxf4 15012, mxf8 13309 /16384 (nvf4 16384: not discriminating) | `exp9.log` |
| LAW-O / LAW-Q on the same data | 16384/16384, 2 seeds, every kind | `an9_final.json` |
| width sensitivity | mx4x8 F=34/35/36: 16212/**16384**/16220; mxf8 F=24/25/26: 12201/**16384**/14263 | `an9_final.json` |
| all chunks set the grid | REFUTED (a zero-data block at scale 2^51 truncates nothing) | `exp11.log` |
| chunk-selection rule | L1 128/128 vs 111/111/94; on 51 discriminating rows 51/34/34/17 | `exp13.log` |
| nvf4 (a priori) | 32768/32768; 4096 discriminating cells all hit (equally fit by the F=36 scale-product variant) | `exp14.log` |
| fp4 accumulator | as above | `an17.json` |
| mxf8 accumulator | as above | `exp16.log` (reviewer extended to all cells) |

**Retrodiction.**
- 819200/819200 cells hit; 19746/19746 where the law differs from exact-then-RZ.
- 15650 of those 19746 (exp9 + exp13) are the fitting data. Only exp14 (4096 cells) is an independent a priori hit.

### R5. Other fields
- **UTCOMMA 2X:** any format other than 1 → 715.
- **UTCOMMA.4X:** format codes 1–7 read as E2M1; codes 2–7 were tested only with ue4m3. **Code 0 = sign-magnitude int4** (0..7, −0..−7) on A and on B, with both scale formats.
- **Negate bits 13/14:** honoured on all four kinds.

### R6. Timing (148 CTAs, ladder 32/64/128/256 MMAs; re-derived from `raw/tm1_*.json`)

| case | cy/MMA | single (cy) | per-rung done median |
|---|---|---|---|
| N=64, all kinds/variants | 48 | 134 | 1622/3158/6230/12374 |
| N=256, all kinds/variants | 128 | 230 | 4198/8294/16486/32870 |
| mxf4/mx4x8 N=8/16/24/40 | 39/39/39/42 | 106/110/114/122 | — |

- Variants covered: base, k_size=1, sf_id=3 (mxf8), sf_id=2 (mxf4).
- The small-N figures equal the mxf8/nvf4 cells in `gen/res_fmt_ss.json`.

### Traps
- **715:** illegal sf_id; bit23 = 0 on 1X/2X; formats 6/7 under f8f6f4; 2X format ≠ 1; M ∈ {32, 64, 256 without 2-CTA}; N = 0.
- **716:** odd SF column; SF lane field 1/16/31.
- **700:** SF footprint crossing column 512.
- No hangs (raw tally: 715 ×77, 716 ×30, 700 ×17).

### Added open items (reviewer)
- The nvf4 exponent definition in LAW-O (sum of floor(log2) of each scale vs exponent of the product) needs a test with mantissa-carrying ue4m3 scales where the two differ.
- 'Nonzero product' vs 'nonzero A element' needs a chunk with nonzero A but zero B.
- SF column offsets that are not multiples of the pattern period (e.g. +34, +48) need testing with a non-periodic code.
- TS lane law and TS block-to-byte order are untested.
- Accumulators need testing with an independent per-cell C and with eC < E.
