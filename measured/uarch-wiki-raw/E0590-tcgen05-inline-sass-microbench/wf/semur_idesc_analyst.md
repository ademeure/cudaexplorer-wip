# E0580: tcgen05 instruction descriptor (idesc), TMEM address format and D/TS-A/.ws layouts on B200, measured

## How this was checked (CPU only, no GPU work)
- **Working copy.** Everything ran in `/tmp/sem_idesc`, a copy of `G = <scratch>/tc5/gen`. The `sys.path` inserts are absolute paths. A stub `/tmp/sem_idesc/kbrun.py` shadows the real `mcp/kbrun.py`: `run_batch`, `fetch` and every other remote entry point raise `GPUForbidden`, and `get_patched_cubin` returns a dummy.
- **sem1/sem2 were not run.** sem2 is read from its code plus `sem2_result.json`. sem1 has no result file, so nothing here rests on it.
- **sem3–6 were re-run from their pickles.** The pickle sha256 values equal `wiki/.../E0580.../gen/LARGE_ARTIFACTS.sha256`. The `sem3_result.rerun.json` and `sem4_result.rerun.json` outputs are identical to the committed `sem3_result.json` and `sem4_result.json`.
- **New analysis scripts** (they read the pickles only; outputs in `*.out` beside them):
  - `/tmp/sem_idesc/ana/common.py`: rebuilds each test list exactly as `semN.py` does, then loads the pickle.
  - `ana_layout.py`, `ana_sem3.py`, `ana_sfid.py`.
  - `ana_sem2_lane.py`: recomputes sem2's reference from seed 2.
- **Citation format.** `testname @ file`. `res_*` files are from the timing instrument, whose value gate reads col 0 and col N−1 per lane. Caveat: that gate can pass on stale D from an earlier cfg with the same MMA count (see the caveats section), so a res cell proves "ran without trap" and only weakly proves "correct value".

## 1. idesc bit table, dense kinds (`cfglib.idesc_dense`)

All semantic tests are cta_group::1, M=128 and N=64 unless noted. TRAP means `CUDA_ERROR_ILLEGAL_INSTRUCTION (715)`; it is a fault, not a hang.

### Bits [0:2) — sparse id2
NOT-EVALUATED for every kind: only 0 was ever used (`sw_sp.py`).

### Bit 2 — sparse enable
Accepted for every dense kind, and it changes the MMA cost:
- bf16: SS M128N64 costs 48 cy dense (`res_bf16_ss.json`) and 64 cy sparse (`res_sp_probe.json`, `res_sp_ss.json`). SS M64N64 costs 32 cy dense and 48 cy sparse.
- e4m3, e5m2 and s8: the gate passes (`res_sp_ss.json`).
- tf32: accepted, but the gate fails. Col 0 is right and col N−1 is wrong on every live lane (`res_sp_ss.json`, `res_sp_ts.json` tf32 rows). This is open.
- The sparse metadata semantics were NOT-EVALUATED.

### Bit 3 — saturate
- bf16: **TRAP** (`saturate bit3 (bf16)` @ sem2_result.json).
- f16, tf32, f8f6f4: NOT-EVALUATED.
- i8: accepted with no trap, and the result is exact (`i8 saturate s8xs8` @ sem3_result.json). The clamping itself is NOT-EVALUATED: the reference range is only [−114244, 120387] (`ana_sem3.out`), so nothing overflowed.

### Bits [4:6) — c_format
- **1 = F32** works for bf16 (sem2 base), f16 (`f16 in f32 acc` @ sem3), tf32 (`tf32` @ sem3) and all f8f6f4 tests.
- **0 = F16**:
  - legal with f16 inputs (`f16 in f16 acc (cfmt0)` @ sem3_outs.pkl);
  - **TRAP** with bf16 inputs (`c_format=0 (F16 accum)` @ sem2_result.json).
- **2 = S32**: required for i8 (all `i8 *` tests @ sem3). **TRAP** on bf16 (`c_format=2 (S32) on bf16` @ sem2).
- **3**: **TRAP** on bf16 (`c_format=3` @ sem2).
- i8 with c_format 1: **TRAP** (`i8 cfmt=1 (F32)` @ sem3_result.json).

### Bit 6
- Ignored on bf16 (`idesc bit6=1` match @ sem2). So c_format is exactly 2 bits.
- Other kinds: NOT-EVALUATED.

### Bits [7:10) a_fmt and [10:13) b_fmt
- **kind::f16:** 0 = f16, 1 = bf16. Evidence: `f16 in f32 acc` @ sem3 and the sem2 base (`version=1` etc.).
- **kind::tf32:** 2 = tf32, exact (`tf32` @ sem3).
- **kind::f8f6f4:** 0 = e4m3, 1 = e5m2, 3 = e2m3, 4 = e3m2, 5 = e2m1 (`f8f6f4 <fmt> ...` @ sem3).
  - The e4m3 and e5m2 "byte" mismatches are sub-ulp accumulation rounding only: max relative error 1.07e-7 and 7.9e-8, both below 1 f32 ulp (`ana_sem3.out`).
  - fp6 and fp4 operands are read only in the **chunk16** container: 16 elements bit-packed LSB-first into the first 16·nbits/8 bytes of each 16-byte chunk. The `byte` and `byte_hi` containers fail on more than 8160 of 8192 cells (sem3_result.json).
  - A and B formats may differ (`f8f6f4 A=e4m3 B=e2m1` exact).
  - Codes 2, 6 and 7: NOT-EVALUATED.
- **kind::i8:** 0 = u8, 1 = s8. All four combinations are exact (`i8 s8 x s8`, `u8 x u8`, `s8 x u8`, `u8 x s8` @ sem3). As a control, the s8 data read as u8 would differ in 8192/8192 cells (`ana_sem3.out`).

### Bit 13 — negate A
- bf16: CONFIRMED, D = −AB (`negate A (bit13)` @ sem2).
- i8: **TRAP** (`i8 negate A (bit13)` @ sem3).
- tf32, f8f6f4: NOT-EVALUATED.

### Bit 14 — negate B
- bf16: CONFIRMED (`negate B (bit14)` @ sem2). Negating both A and B gives +AB (`negate A+B` @ sem2).
- tf32, f8f6f4, i8: NOT-EVALUATED.

### Bit 15 — A MN-major (transpose A)
- bf16: CONFIRMED (`A MN-major: LBO=K stride,SBO=MN stride`, `A MN-major swz128: LBO=MN atom,SBO=K` @ sem2).
- Descriptor roles under MN-major, as measured:
  - no swizzle: LBO = stride between 8-element K groups, SBO = stride between 8-element MN groups;
  - 128B swizzle: LBO = MN-atom stride, SBO = stride between 8-row K groups.
  - Note: the numbers in the sem2 test names `...LBO=K 2048,SBO=MN 128` are swapped. The code passes lbo=128 and sbo=2048.
- Other kinds: NOT-EVALUATED.

### Bit 16 — B MN-major (transpose B)
- bf16: CONFIRMED (`B MN-major: LBO=K,SBO=MN` @ sem2).
- Other kinds: NOT-EVALUATED.

### Bits [17:23) — N>>3
- The field sets the written column count:
  - exactly 64 columns for N=64 in every M128 dump (`ana_layout.out`);
  - the `.ws` dumps have exactly M·N cells (sem5).
- N=0 **TRAPs** (`N=0 field` @ sem2).
- The legal N values are in section 3.

### Bit 23
- Ignored on bf16 (`idesc bit23=1` @ sem2). So the M field does not start at bit 23.
- Other kinds: NOT-EVALUATED.

### Bits [24:29) — M>>4
- 4 (M=64) and 8 (M=128) are legal.
- 2 (M=32) **TRAPs** without `.ws` but is legal with `.ws`.
- 3, 6, 7 and 16 **TRAP**: M=48, 96, 112, 256 (`M=32/48/96/112/256 (field n)` @ sem2_result.json).

### Bits 29, 30, 31
- Each is ignored on bf16 non-ws (`idesc bit29=1`, `bit30=1`, `bit31=1` @ sem2). So the M field does not extend to bit 29.
- Bits 30–31 as `.ws` max_shift: NOT-EVALUATED.
- Other kinds: NOT-EVALUATED.

## 2. idesc bit table, block-scaled kinds (`cfglib.idesc_bs`)

Kinds: mxf8 is the qs form, mxf4 the o2 form, nvf4 the o4 form.

### Bits [0:2) — sparse id2
NOT-EVALUATED.

### Bit 2 — sparse enable
Accepted for mxf8, mxf4 and nvf4, SS and TS, at M128 with N=16..256. The gate passes and the cost changes: mxf8 M128N64 SS costs 48 cy dense and 64 cy sparse (`res_fmt_ss.json`, `res_sp_ss.json`, `res_sp_ts.json`).

### Bit 3
NOT-EVALUATED.

### Bits [4:6) — b_sf_id
**CONFIRMED.** It selects byte `b_sf_id` of the 32-bit SFB word, for 64/64 columns at each sf_id = 0..3 (`mxf8 SFB sf_id=k` @ sem5_outs.pkl, `ana_sfid.out`).

### Bit 6
NOT-EVALUATED.

### Bits [7:10) a_fmt and [10:12) b_fmt
- mxf8: 0 = e4m3 (`res_fmt_ss.json` gate, sem6).
- mxf4 (o2) and nvf4 (o4): 1 = e2m1. The fill 0x22 decodes to 1.0 and the gate gives D = 64 per MMA, bad 0 (`res_fmt_ss.json`, `res_fmt_ts.json`).
- Other codes: NOT-EVALUATED.

### Bits 13, 14, 15, 16 — negate and major
NOT-EVALUATED.

### Bits [17:23) — N>>3
See section 3.

### Bit 23 — sf_fmt
- Only these pairings were run:
  - 1 with UE8M0 scales (mxf8 qs, mxf4 o2);
  - 0 with UE4M3 scales (nvf4 o4).
- Both pairings pass the gate, and those combinations are CONFIRMED (`res_fmt_ss.json`).
- Whether bit 23 acts independently of the SASS O-2X/4X bit is NOT-EVALUATED: no cross test was run.

### Bits [24:29) — M>>4
- M=128 is legal.
- **M=64 TRAPs** for mxf8, mxf4 and nvf4 at N=16 and N=64 (risky cells @ `res_fmt_ss.json`).

### Bits [29:31) — a_sf_id
**CONFIRMED.** It selects byte `a_sf_id` of the SFA word for every finite row (124–126/128 rows; the rest are test-induced inf from code wrap) at sf_id = 0..3 (`mxf8 SFA sf_id=k` @ sem5_outs.pkl, `ana_sfid.out`).

### Bit 31 — k_size
NOT-EVALUATED (it was always 0).

## 3. Legal M/N values found (cta_group::1; "ran" means no trap)

### SS (`res_bf16_ss.json`, `res_fmt_ss.json`)
- **bf16:**
  - M=64: every N from 8 to 256 in steps of 8 (32 values).
  - M=128: N=16..256 in steps of 16, plus **N=8, 24 and 40**. Those three were single-cfg items with gate bad 0, which also holds for e4m3, mxf8 and nvf4. This refutes an "N%16 at M=128" rule.
- **f16, tf32, e4m3, s8, u8:**
  - M=64: N ∈ {8,16,24,32,48,64,96,128,192,256}.
  - M=128: N ∈ {16,32,48,64,96,128,192,256}.
- **e5m2, e2m3, e3m2, e2m1:** (M,N) ∈ {(64,16), (128,16), (128,64), (128,256)}.
- **mxf8, mxf4, nvf4:** M=128 with the same eight N values (16..256). M=64 traps.

### TS (`res_fmt_ts.json`)
- bf16, e4m3, s8, tf32: the same M=64 and M=128 N sets as SS.
- bf16 and nvf4 at M128: also N=8 and N=24.
- mxf8, mxf4, nvf4: M=128 only.

### `.ws` (`res_fmt_ws.json`)
- bf16, e4m3, s8: M ∈ {32,64,128} × N ∈ {64,128,256} ran.
- bf16: **N ∈ {16,32,96} TRAP at all three M**.
- hws_ts bf16: M ∈ {32,64,128} × N ∈ {64,128} ran.

### Sparse `.ws` (`G/res_sp_wsiso.json`, `G/sp_wsiso.log`)
- N=64 and N=128 ran at M=32/64/128.
- **N=256 TRAPs** for bf16, e4m3 and s8.
- `res_sp_ws.json` shows every cell failing only because the cells were grouped 12 to an item, so one trap killed the whole item.

### Invalid fields and prior claims
- Invalid M values, N=0 and illegal c_format/sat/negate combinations **fault** with error 715 (sem2/sem3).
- **E0038 law 2 is REFUTED** for the cited case: "idesc 0x04020010 (f16 M64 N8) hangs; invalid idesc hangs with no fault". 0x04020010 runs at 23 cy with gate bad 0 (`h_ss f16 64 8` @ `res_fmt_ss.json`). The invalid fields tested here trap; they do not hang.

### Outside this task (cta_group::2, `res_cg2.json`)
- M=128 and M=256 ran at N=16..256.
- M=64 and N=8/24 trap.
- The gate there reads bad=107818 on every cell, so it is uninterpretable and layout there is NOT-EVALUATED.

## 4. TMEM address operand format

| part | verdict | evidence |
|---|---|---|
| Column field = bits [0:16) | **CONFIRMED** | `D col+100 M128` @ sem2_result.json: D lands exactly at cols 100..163 and matches. 100 ≡ 4 mod 32, so no 32-column alignment is needed for D. Operand columns 256 (TS A), 384 (SFA), 448 (SFB) work in sem4/5/6. |
| Lane field = bits [16:32), lane offset +32 (bit 21) | **No effect** on the MMA D address at M=64 and M=128 | Row 0 stays at lane 0 and the lane span is unchanged. The observed lane-0 values [15,−4,4,−16] match only row 0 of the recomputed reference: not row 48 (the M64 rotation hypothesis) and not row 96 (M128). Tests `D lane+32 M64` and `D lane+32 M128` @ sem2_result.json; `ana_sem2_lane.out`. |
| Lane offset +16 (bit 20) at M=64 | **Honoured** | Written lanes move from span 0..111 to span **16..127** (64 lanes) and lane 0 keeps the sentinel (`D lane+16 M64` @ sem2_result.json). This fits rows going to lanes 32·(m//16)+16+m%16, but the exact row map is NOT-EVALUATED: there is no sem2 dump. |
| Lane offsets 1–15, bits ≥22, lane offsets at M=128 or with `.ws`/TS-A | NOT-EVALUATED | — |

## 5. Layouts in TMEM (row m → lane, column n → column; D base column d)

### Dense M=128, SS and TS
- **Rule:** D[m][n] → lane m, column d+n, one 32-bit element (f32 or s32) per column.
- **Evidence:** in every sem3 and sem4 M128 dump, the written region is exactly lanes 0..127 × cols 0..63 (`ana_layout.out`). Values match the reference for bf16, f16, tf32, f8f6f4, i8 and TS (`TS A lane=m,col=k/2,lo=even` @ sem4).

### Dense M=128 with c_format=0 (F16 accumulate)
- **Rule:** D[m][n] → lane m, column n. The f16 value is in bits [0:16) and bits [16:32) are 0. Values are **not** packed two per column.
- **Evidence:** `f16 in f16 acc (cfmt0)` @ sem3_outs.pkl (`ana_sem3.out`).
- This **corrects** sem3's printed "f16 pairs packed ... match=False", which tested the wrong hypothesis.

### Dense M=64
- **Rule:** D[m][n] → lane 32·(m//16) + m%16, column n. Lanes with lane%32 ≥ 16 are untouched.
- **TS, CONFIRMED with full map:**
  - The written region is exactly those 64 lanes × 64 columns.
  - The values match; the hypothesis "lane = m" is false.
  - The 64 rows are distinct.
  - Test `TS A M=64 rows in lanes (m//16)*32+m%16` @ sem4_outs.pkl (`ana_layout.out`).
- **SS, consistent but not dumped:**
  - Lane span is 0..111 (64 lanes) with row 0 at lane 0 (`D lane+32 M64` @ sem2).
  - The bf16 M64 gate fails on exactly 148 CTAs × 64 lanes × 2 = 18944 checks when all lanes are checked (`res_bf16_ss.json`), and passes with the half-lane gate (`res_fmt_ss.json`).

### TS-A (bf16, K=16), base column a
- **Rule:** A[m][k] → lane m at M=128, or lane 32·(m//16)+m%16 at M=64. Column a + k//2, with even k in bits [0:16) and odd k in bits [16:32).
- **Evidence:**
  - `TS A lane=m,col=k/2,lo=even` PASS and `...lo=odd` fail @ sem4.
  - At M=64, lanes with lane%32 ≥ 16 are not read: they were filled with +inf and D was still exact (`TS A M=64...` @ sem4).
- TS-A for tf32, f8f6f4, i8 and the block-scaled kinds: NOT-EVALUATED. Their timing runs used uniform fills, which cannot reveal a layout.

### `.ws` D, M=32/64/128
- **General rule:** with C = N·M/128 columns, D[m][n] → lane m + M·⌊n/C⌋, column n mod C. Concretely:

| M | lane of D[m][n] | column of D[m][n] |
|---|---|---|
| 128 | m | n |
| 64 | m + 64·⌊n/(N/2)⌋ | n mod (N/2) |
| 32 | m + 32·⌊n/(N/4)⌋ | n mod (N/4) |

- **Evidence, CONFIRMED on every word** of the 128×256 dump, including the sentinel-only words:
  - unique-value tests `.ws layout M=32/64 N=64/128/256` and `.ws layout M=128 N=128/256` @ sem5_outs.pkl;
  - random-data tests `.ws D layout M=32/64/128 N=64` @ sem4_outs.pkl;
  - analysis in `ana_layout.out`.

### Block-scaled D
Assumed to be lane m, column n. It was not independently tested, because the sem5 and sem6 scale analyses presuppose it.

## 6. Caveats found while checking
- **Stale values in the timing gate.** `.ws` M64N64 shows bad 0 in `res_fmt_ws.json` even though column 63 is not written by that cfg (its columns are 0..31). The previous cfg in the same item, M32N256, wrote columns 0..63 with the same MMA count, so the stale value passes. Grouped res cells therefore prove only "no trap".
- **Fill errors, not idesc errors.** The e2m3, e3m2 and e2m1 gate failures in `res_fmt_ss.json` and `res_sp_ss.json` come from byte-container fills in `kinds.py`. sem3 shows the chunk16 container is required.
- **Scale-factor lane/column layout (sem5/sem6)** is outside this task. sem6's phase-1 decode is ambiguous for nvf4: x=3·c+b collides when b=3.