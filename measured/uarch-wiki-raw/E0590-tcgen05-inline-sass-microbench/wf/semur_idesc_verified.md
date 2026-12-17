# E0580: tcgen05 instruction descriptor (idesc), TMEM address format and D/TS-A/.ws layouts on B200, measured

## How this was checked (CPU only, no GPU work)

- **Working copy.** All work ran in `V = /tmp/sem_idesc_v`, a copy of the `*.py`, `*.pkl` and `*.json` files from `G = <scratch>/tc5/gen`.
  - The `sys.path` inserts are absolute: `$SP/mcp`, then `V` first.
  - A stub `V/kbrun.py` shadows `mcp/kbrun.py`. `run_batch`, `fetch`, `call`, `item` and `simple_item` raise `GPUForbidden`, and `get_patched_cubin` returns a dummy.
- **sem1 and sem2 were not run.**
  - sem2 is read from its code and `sem2_result.json`. That file is byte-identical to the wiki copy.
  - Its reference is recomputed from seed 2 in `V/ana/v_sem2.py`.
  - sem1 has no result file and no pickle, so nothing here rests on it.
- **sem3–6 were re-run from their pickles.** Each script loads `semN_outs.pkl` when it exists, and this was confirmed before running.
  - The pickle sha256 values equal `wiki/.../E0580.../gen/LARGE_ARTIFACTS.sha256`.
  - The regenerated `sem3_result.json` and `sem4_result.json` are byte-identical to G's, and G's are identical to the wiki's.
- **New analysis scripts.** They read only pickles and JSON. Outputs are in `V/ana/*.out`.
  - `common.py` rebuilds each test list by executing `semN.py` up to its run section, loads the pickle and asserts the lengths match.
  - `v_sem3.py`, `v_layout.py` (sem4, sem5), `v_sfid.py` (sem5), `v_fill.py`, `tim.py` (res tables).
  - `v_rawgate.py` reads the per-lane CTA-0 gate dump. It is output 2 of each timing item and is still inline in `raw_fmt_{ss,ts,ws}_0.json` and `raw_sp_{ss,ts}_0.json`. In `raw_bf16_ss.json`, `raw_sp_probe_0.json`, `raw_sp_wsiso_0.json` and `raw_cg2_0.json` the volumes have expired.
- **Citation format.** `test @ file`.
- **The timing gate.** `res_*` files come from the timing instrument.
  - Its gate compares col 0 and col N−1 with nmma·expect on every lane, or only on lanes with lane%32<16 when `half_lanes` is set (M=64, non-ws), summed over 148 CTAs.
  - nmma is 1445 in every cell; for example v0 = 23120 = 16·1445 for bf16.
  - A res cell proves "ran without trap". Its value gate can pass on stale D (section 6).
  - `res_sp_*.json` and `raw_*` exist only in G and are not in the wiki copy.

## 1. idesc bit table, dense kinds (`cfglib.idesc_dense`)

All semantic tests are cta_group::1, M=128 and N=64 unless noted. TRAP means `CUDA_ERROR_ILLEGAL_INSTRUCTION (715)`; it is a fault, not a hang or timeout.

### Bits [0:2) — sparse id2

NOT-EVALUATED for every kind. `sw_sp.py` always passes `sp_id2=0`, and every `res_sp_*` row has sp_id2=0.

### Bit 2 — sparse enable

Accepted, with no trap, for bf16 and tf32 (kind::f16, kind::tf32), e4m3, e5m2 and e2m1 (kind::f8f6f4) and s8. It changes the MMA cost.

- **bf16:**
  - SS M128N64 costs 48 cy dense (`res_bf16_ss.json`) and 64 cy sparse (`res_sp_probe.json`, `res_sp_ss.json`).
  - SS M64N64 costs 32 cy dense and 48 cy sparse.
- **e4m3, e5m2 and s8:** the gate passes (`res_sp_ss.json`).
- **e2m1:** the gate fails, consistent with the byte-container fill (section 6).
- **tf32:** accepted, but the values are wrong in a lane pattern (`raw_sp_ss_0.json`, `raw_sp_ts_0.json` CTA-0 dumps; `v_rawgate.out`).
  - Lanes with lane%16<8 are correct (11560 = 8·1445) at both col 0 and col N−1.
  - Lanes with lane%16≥8 read 8670 (6·1445, three quarters of expected) at both columns.
  - This gives bad = 18944 at M128 and 9472 at M64 (`res_sp_ss.json`, `res_sp_ts.json`, `res_sp_probe.json`). The lane-0 v0/v1 in the res files are correct.
  - The cause is open. The metadata column 448 holds the uniform fill_a (`gen_mma.py` prologue; `sw_sp.py` META=448).
- **Not run sparse:** f16-input, u8, e2m3 and e3m2.
- **Sparse metadata semantics:** NOT-EVALUATED.

### Bit 3 — saturate

- **bf16:** **TRAP** (`saturate bit3 (bf16)` @ `sem2_result.json`).
- **f16, tf32, f8f6f4:** NOT-EVALUATED.
- **i8:** accepted with no trap, and the result is exact (`i8 saturate s8xs8` @ `sem3_outs.pkl`). The clamping itself is NOT-EVALUATED: the reference range is [−114244, 120387] (`v_sem3.out`), so nothing overflowed.

### Bits [4:6) — c_format

- **1 = F32** works for:
  - bf16 (sem2 base);
  - f16 (`f16 in f32 acc` @ sem3);
  - tf32 (`tf32` @ sem3);
  - all f8f6f4 tests (sem3).
- **0 = F16**:
  - legal with f16 inputs (`f16 in f16 acc (cfmt0)` @ `sem3_outs.pkl`);
  - **TRAP** with bf16 inputs (`c_format=0 (F16 accum)` @ `sem2_result.json`).
- **2 = S32**:
  - works for all `i8 *` tests @ sem3;
  - **TRAP** on bf16 (`c_format=2 (S32) on bf16` @ sem2).
- **3:** **TRAP** on bf16 (`c_format=3` @ sem2).
- **i8 with c_format 1:** **TRAP** (`i8 cfmt=1 (F32)` @ `sem3_result.json`). c_format 0 and 3 on i8 were never tried, so "S32 is required" is shown only against F32.

### Bit 6

- Ignored on bf16 (`idesc bit6=1` match @ sem2). This is consistent with a 2-bit c_format at [4:6).
- A 3-bit field in which code 5 aliases F32 is not excluded.
- Other kinds: NOT-EVALUATED.

### Bits [7:10) a_fmt and [10:13) b_fmt

- **kind::f16:** 0 = f16 (`f16 in f32 acc` exact @ sem3), 1 = bf16 (the sem2 base, e.g. `version=1`).
- **kind::tf32:** 2 = tf32, exact (`tf32` @ sem3).
- **kind::f8f6f4:** 0 = e4m3, 1 = e5m2, 3 = e2m3, 4 = e3m2, 5 = e2m1 (`f8f6f4 <fmt> ...` @ `sem3_outs.pkl`).
  - The e4m3 and e5m2 `byte` mismatches (681 and 19 cells) are accumulation rounding only. Every cell is one of the two f32 neighbours of the exact sum: max 0.938 and 0.750 ulp, max relative error 1.07e-7 and 7.95e-8 (`v_sem3.out`).
  - Controls: reading the same codes as the other 8-bit format, or e2m3 and e3m2 as each other, matches 0–1 of 8192 cells.
  - fp6 and fp4 are read only in the **chunk16** container: 16 elements bit-packed LSB-first into the first 16·nbits/8 bytes of each 16-byte chunk.
  - The `byte` and `byte_hi` containers have 8163–8192 bad cells (`sem3_result.json`).
  - The timing gate values for e2m3, e3m2 and e2m1 are reproduced exactly by chunk16 decoding of the byte fills (`v_fill.out`, section 6).
  - A and B formats may differ (`f8f6f4 A=e4m3 B=e2m1` exact).
  - Codes 2, 6 and 7: NOT-EVALUATED.
- **kind::i8:** 0 = u8, 1 = s8. Each of `i8 s8 x s8`, `u8 x u8`, `s8 x u8` and `u8 x s8` @ sem3 matches its own sign interpretation on 8192/8192 cells. The s8×s8 data read as u8×u8 would match 0/8192 (`v_sem3.out`).

### Bit 13 — negate A

- **bf16:** CONFIRMED, D = −AB (`negate A (bit13)` @ sem2).
- **i8:** **TRAP** (`i8 negate A (bit13)` @ sem3).
- **f16-input, tf32, f8f6f4:** NOT-EVALUATED.

### Bit 14 — negate B

- **bf16:** CONFIRMED (`negate B (bit14)` @ sem2). Negating both A and B gives +AB (`negate A+B` @ sem2).
- **Other kinds:** NOT-EVALUATED.

### Bit 15 — A MN-major (transpose A)

- **Selection, bf16:** CONFIRMED. MN-major data passes with a_major=1 (`A MN-major: LBO=K stride,SBO=MN stride`, `A MN-major swz128: LBO=MN atom,SBO=K` @ sem2).
- **No swizzle:**
  - SBO = stride between 8-element MN groups is CONFIRMED: MN strides 256 and 2048 both pass, and every SBO=128 variant fails.
  - LBO = stride between 8-element K groups is UNSUPPORTED as a field role. Every passing test has LBO = 128, the packed core-matrix stride, so "LBO ignored, K stride 128" fits equally well.
- **128B swizzle:**
  - The joint assignment LBO = MN-atom stride (2048) and SBO = K-group stride (1024) passes, and the swapped one fails (7965 bad).
  - The fields were not varied separately, and both values are the packed defaults, so neither role is individually established.
- The numbers in the sem2 test name `A MN-major: LBO=K 2048,SBO=MN 128` are swapped. The code passes lbo=128 and sbo=2048.
- **Other kinds:** NOT-EVALUATED.

### Bit 16 — B MN-major (transpose B)

- **bf16:** CONFIRMED (`B MN-major: LBO=K,SBO=MN` @ sem2, with LBO=128). The LBO caveat above applies.
- **Other kinds:** NOT-EVALUATED.

### Bits [17:23) — N>>3

- The field sets the written column count:
  - exactly 64 columns for N=64 in every M128 dump (`v_sem3.out`, `v_layout.out`);
  - exactly M·N cells in the `.ws` dumps (sem5);
  - N=256 uses bit 22 and writes 256 columns (`.ws layout M=128 N=256` @ sem5).
- N=0 **TRAPs** (`N=0 field` @ sem2).
- The legal N values are in section 3.

### Bit 23

- Ignored on bf16 (`idesc bit23=1` @ sem2). This refutes an M>>3 field starting at bit 23, which would also encode M=128 in the base word.
- Other kinds: NOT-EVALUATED.

### Bits [24:29) — M>>4

- 4 (M=64) and 8 (M=128) are legal.
- 2 (M=32) **TRAPs** without `.ws` (`M=32 (field 2)` @ sem2) and is legal with `.ws` (sem4, sem5, `res_fmt_ws.json`).
- 3 (M=48), 6 (M=96), 7 (M=112) and 16 (M=256, bit 28) **TRAP** at cta_group::1 (`M=48/96/112/256 (field n)` @ `sem2_result.json`).

### Bits 29, 30, 31

- Each is ignored on bf16 non-ws (`idesc bit29=1`, `bit30=1`, `bit31=1` @ sem2). So the M field does not extend to bit 29.
- Bits 30–31 as `.ws` max_shift: NOT-EVALUATED. All `.ws` tests used max_shift=0.
- Other kinds: NOT-EVALUATED.

## 2. idesc bit table, block-scaled kinds (`cfglib.idesc_bs`)

Kinds: mxf8 is the qs form, mxf4 the o2 form, nvf4 the o4 form (`kinds.py`).

### Bits [0:2) — sparse id2

NOT-EVALUATED.

### Bit 2 — sparse enable

- Accepted for mxf8, mxf4 and nvf4, SS and TS, at M128 with N ∈ {16, 32, 64, 128, 256}.
- The gate passes and the cost changes. mxf8 M128N64 SS costs 48 cy dense (`res_fmt_ss.json`) and 64 cy sparse (`res_sp_ss.json`). The TS rows are in `res_sp_ts.json`.

### Bit 3

NOT-EVALUATED.

### Bits [4:6) — b_sf_id

**CONFIRMED for mxf8.** It selects byte `b_sf_id` of the 32-bit SFB word on 64/64 columns at each sf_id = 0..3 (`mxf8 SFB sf_id=k` @ `sem5_outs.pkl`, `v_sfid.out`). mxf4 and nvf4: NOT-EVALUATED.

### Bit 6

NOT-EVALUATED.

### Bits [7:10) a_fmt and [10:12) b_fmt

Only one code was tried per kind.

- **mxf8:** 0 reads e4m3. The fill 0x38 is 1.0 in e4m3 (0.5 in e5m2), and the gate gives 32 per MMA with bad 0 (`res_fmt_ss.json`). sem5 and sem6 decode consistently.
- **mxf4 (o2) and nvf4 (o4):** 1 is consistent with e2m1. The fill 0x22 is 1.0 per nibble, and the gate gives D = 64 per MMA with bad 0 (`res_fmt_ss.json`, `res_fmt_ts.json`). Whether the field is read at all is not shown for o2 and o4.
- **Other codes:** NOT-EVALUATED.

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
- **M=64 TRAPs for SS** mxf8, mxf4 and nvf4 at N=16 and N=64 (single-cell risky items @ `res_fmt_ss.json`).
- Block-scaled TS at M=64 was never run.

### Bits [29:31) — a_sf_id

**CONFIRMED for mxf8.** It selects byte `a_sf_id` of the SFA word.

- For each sf_id = 0..3, `D[m,0] = 32·2^(code−127)` reproduces all 128 rows (`mxf8 SFA sf_id=k` @ `sem5_outs.pkl`, `v_sfid.out`). Here code is byte sf_id of the image word at lane m, column 384+m//32 (the sem6 SFA map).
- 2–4 rows per sf_id are non-finite. These are test-induced:
  - codes 250–254 overflow to inf;
  - code 0xFF is the UE8M0 NaN.
- Codes that wrap past 255 give tiny finite values and are included in the match.

### Bit 31 — k_size

NOT-EVALUATED (it was always 0).

## 3. Legal M/N values found (cta_group::1; "ran" means no trap)

### SS (`res_bf16_ss.json`, `res_fmt_ss.json`)

- **bf16:**
  - M=64: every N from 8 to 256 in steps of 8 (32 values). The full-lane gate fails with bad 18944 = 148·64·2, which is the layout.
  - M=128: N=16..256 in steps of 16, plus **N=8, 24 and 40**.
  - N=8, 24 and 40 were single-cfg items with gate bad 0, which also holds for e4m3, mxf8 and nvf4. mxf4 was not run at those N. This refutes an "N%16 at M=128" rule.
- **f16, tf32, e4m3, s8, u8:**
  - M=64: N ∈ {8,16,24,32,48,64,96,128,192,256}.
  - M=128: N ∈ {16,32,48,64,96,128,192,256}.
  - All have bad 0 with the half-lane gate at M=64.
- **e5m2, e2m3, e3m2, e2m1:** (M,N) ∈ {(64,16), (128,16), (128,64), (128,256)} ran. The e2m3, e3m2 and e2m1 gates fail because of the fill (section 6).
- **mxf8, mxf4, nvf4:** M=128 with the same eight N values. M=64 traps.

### TS (`res_fmt_ts.json`)

- bf16, e4m3, s8 and tf32: the same M=64 and M=128 N sets as SS, all bad 0. bf16 M64 TS passes the half-lane gate.
- bf16 and nvf4 at M128: also N=8 and N=24.
- mxf8, mxf4, nvf4: only M=128 was run. M=64 TS is untested.

### `.ws` (`res_fmt_ws.json`)

- bf16, e4m3 and s8: M ∈ {32,64,128} × N ∈ {64,128,256} ran.
  - The gate fails wherever col N−1 lies outside the written columns 0..N·M/128−1.
  - M64N64 passes only on stale data (section 6).
- bf16: **N ∈ {16,32,96} TRAP at all three M**.
- hws_ts bf16: M ∈ {32,64,128} × N ∈ {64,128} ran.

### Sparse `.ws` (`G/res_sp_wsiso.json`, `G/sp_wsiso.log`; 27 single-cell items)

- N=64 and N=128 ran at M=32/64/128.
- **N=256 TRAPs** for bf16, e4m3 and s8.
- `res_sp_ws.json` is all-error only because of grouping. `sp_ws.log` reads "items 3 cells 27": 9 cells per item, each item containing an N=256 cell.

### Invalid fields and prior claims

- Invalid M values, N=0 and illegal c_format/sat/negate combinations **fault** with error 715 (`sem2_result.json`, `sem3_outs.pkl`).
- **E0038 law 2 is REFUTED** for the cited case. The law reads: "idesc 0x04020010 (f16 M64 N8) hangs; invalid idesc hangs with no fault" (`prior/digest.md`).
  - 0x04020010 (= `idesc_dense(64,8,1,0,0)`) runs at 23 cy with gate bad 0 (`h_ss f16 64 8` @ `res_fmt_ss.json`).
  - Its CTA-0 lane dump shows fresh values exactly on lanes with lane%32<16 (`raw_fmt_ss_0.json`).
  - The invalid fields tested here trap; they do not hang.

### Outside this task (cta_group::2, `res_cg2.json`)

- M=128 and M=256 ran at N ∈ {16,32,48,64,96,128,192,256}.
- M=64 (N=64) and N=8/24 trap. These were tested for bf16 and nvf4 SS only.
- The gate reads bad=107818 on all 128 non-error cells, so it is uninterpretable, and the layout there is NOT-EVALUATED.

## 4. TMEM address operand format

| part | verdict | evidence |
|---|---|---|
| Column = low bits ([0:16) by convention) | **CONFIRMED** for the bits exercised | `D col+100 M128` @ `sem2_result.json`: D lands exactly at cols 100..163 and matches. 100 ≡ 4 mod 32, so no 32-column alignment is needed for D. Operand columns 256 (TS A), 384 (SFA) and 448 (SFB) work in sem4/5/6. Only column bits 2 and 5–8 were exercised; the [0:16) boundary is untested. |
| Lane offset +32 (bit 21) | **No effect** on the MMA D address at M=64 and M=128, for row 0 and the lane span | The lane-0 values [15,−4,4,−16] match only row 0 of the recomputed seed-2 reference (all 128 rows distinct in cols 0..3). They do not match row 48 (M64 rotation) or row 96 (M128). The spans are 0..111 (64 lanes) and 0..127, unchanged. Tests `D lane+32 M64` and `D lane+32 M128` @ `sem2_result.json`; `v_sem2.out`. Only lane 0 cols 0..3 and the span were recorded. |
| Lane offset +16 (bit 20) at M=64 | **Honoured** | The written lanes become span **16..127** (64 lanes), and lane 0 keeps the sentinel (`D lane+16 M64` @ `sem2_result.json`). This fits lanes 32·q+16+r (q = 0..3 quadrant, r = 0..15). The exact row map is NOT-EVALUATED: there is no sem2 dump. |
| Other lane offsets | NOT-EVALUATED | Offsets 1–15, offsets other than +32 at M=128 or other than +16/+32 at M=64, bits ≥22, and any lane offset with `.ws` or on the TS-A/SF operands. |

## 5. Layouts in TMEM (row m → lane, column n → column; D base column d)

### Dense M=128, SS and TS

- **Rule:** D[m][n] → lane m, column d+n, one 32-bit element (f32 or s32) per column.
- **Evidence:**
  - In every sem3 and sem4 M128 dump, the written region is exactly lanes 0..127 × cols 0..63 (`v_sem3.out`, `v_layout.out`).
  - Values match for bf16, f16, tf32, f8f6f4 and i8 SS (`sem3_result.json`, `sem4_result.json`).
  - d comes from `D col+100 M128` @ sem2.
- **TS M=128:** lane-local (see TS-A below).

### Dense M=128 with c_format=0 (F16 accumulate)

- **Rule:** D[m][n] → lane m, column n. The f16 value is in bits [0:16) and bits [16:32) are 0. Values are **not** packed two per column.
- **Evidence:** `f16 in f16 acc (cfmt0)` @ `sem3_outs.pkl` (`v_sem3.out`). The low halves equal the reference on 128×64 cells, every high half is 0, and the packed-pairs hypothesis fails.
- This **corrects** sem3's printed "f16 pairs packed ... match=False", which tested the packed-pairs hypothesis.

### Dense M=64

**Lane set (CONFIRMED).** D occupies exactly the lanes L with L%32 < 16 (lanes 0–15, 32–47, 64–79 and 96–111) × columns d..d+N−1. Lanes with L%32 ≥ 16 are untouched.

- **TS:** the written mask is exact in `TS A M=64 rows in lanes (m//16)*32+m%16` @ `sem4_outs.pkl` (`v_layout.out`).
- **SS:** in the CTA-0 per-lane gate dumps in `raw_fmt_ss_0.json`, exactly those 64 lanes hold D for every M64 SS cell (f16, tf32, e4m3, s8, e5m2, e2m3, e3m2, e2m1, u8 N≥96) (`v_rawgate.out`).
  - u8 N8–N64 is the exception: the other lanes there hold stale s8 M128 values from the same item.
  - `D lane+32 M64` @ sem2 shows a span of 0..111 (64 lanes).
- bf16 M64 SS gives bad = 18944 = 148·64·2 with the full-lane gate on every N (`res_bf16_ss.json`). bf16 M64 SS was never run with the half-lane gate; bf16 M64 TS passes it (`res_fmt_ts.json`).

**Row order (UNSUPPORTED beyond row 0).** The rule "lane = 32·(m//16) + m%16" is consistent with everything measured, but it is not an independently measured map.

- **TS:** the check is lane-local. D at lane L equals (A stored at lane L)·Bᵀ for all 64 lanes, so any row permutation applied to both the TS-A placement and D also passes.
- **SS:** only row 0 → lane 0 is measured (`D lane+32 M64` @ sem2). The sem1 `base M64` tests would settle the full map, but they have no recorded output.

### TS-A (bf16, K=16), base column a (tested only with a = rel col 256)

- **Placement rule (CONFIRMED):**
  - At M=128, place A row m at lane m, and D row m appears at lane m.
  - At M=64, place it at lane 32·(m//16)+m%16, and D row m appears at the same lane. The rule is lane-local; see "Dense M=64" for the logical-order caveat.
  - Column a + k//2, with even k in bits [0:16) and odd k in bits [16:32).
- **Evidence:**
  - `TS A lane=m,col=k/2,lo=even` is exact (0 bad), and `...lo=odd` has 8024 bad @ `sem4_outs.pkl`.
  - At M=64, lanes with lane%32 ≥ 16 were filled with +inf and are not read. No D is written there, and every written value is finite and exact (`TS A M=64...` @ sem4).
- **Other kinds:** TS-A for tf32, f8f6f4, i8 and the block-scaled kinds is NOT-EVALUATED. Their timing runs used uniform fills, which cannot reveal a layout.

### `.ws` D, M=32/64/128

**General rule:** with C = N·M/128 columns, D[m][n] → lane m + M·⌊n/C⌋, column n mod C. Concretely:

| M | lane of D[m][n] | column of D[m][n] |
|---|---|---|
| 128 | m | n |
| 64 | m + 64·⌊n/(N/2)⌋ | n mod (N/2) |
| 32 | m + 32·⌊n/(N/4)⌋ | n mod (N/4) |

**Evidence, CONFIRMED on every word of the 128×256 dump**, including the sentinel-only words (`v_layout.out`):

- the unique-value tests `.ws layout M=32/64 N=64/128/256` and `.ws layout M=128 N=128/256` @ `sem5_outs.pkl`;
- the random-data tests `.ws D layout M=32/64/128 N=64` @ `sem4_outs.pkl`.

In each, the written mask equals the predicted mask, every value matches, there are exactly M·N cells, and the sentinel appears everywhere else.

### Block-scaled D

Assumed to be lane m, column n. It was not independently tested, because the sem5 and sem6 scale analyses presuppose it. sem5 shows that the written region is exactly 128×64 and that D is constant along the unscaled dimension.

## 6. Caveats found while checking

- **Stale values in the timing gate.** A grouped res cell can pass on D left by an earlier cfg with the same nmma.
  - `.ws` M64N64 (hws_ss, qws_ss, iws_ss) shows bad 0 in `res_fmt_ws.json`, yet the CTA-0 dump has col 63 = nmma·expect on all 128 lanes (`raw_fmt_ws_0.json`, `v_rawgate.out`).
  - That cfg writes only cols 0..31. The previous cfg in the same item, M32N256, wrote cols 0..63.
  - The isolated hws_ts bf16 M64N64 cell shows col 63 = 0 and bad 18944.
  - The same effect fills lanes%32≥16 of u8 M64 N8–N64 in `res_fmt_ss.json`. Grouped res cells therefore prove only "no trap", unless both checked columns lie inside the cfg's written region.
- **Fill errors, not idesc errors.** The e2m3, e3m2 and e2m1 gate failures in `res_fmt_ss.json` come from the byte-container fills in `kinds.py` (0x08, 0x0c, 0x02).
  - Chunk16 decoding of those fills predicts 8.5, 40.28125 and 16 per MMA. The observed v0 values are 12282.5, 58206.40625 and 23120 = those × 1445 (`v_fill.out`).
  - The `res_sp_ss.json` e2m1 failure (v0 23120) is consistent with this, but the sparse metadata semantics are unknown.
- **tf32 sparse lane pattern.** Lanes with lane%16≥8 read 3/4 of the expected value at both checked columns (section 1, bit 2). The cause is open.
- **Scale-factor lane/column layout (sem5/sem6)** is outside this task. sem6's phase-1 decode is ambiguous for nvf4: x=3·c+b collides when b=3, since (c, 3) and (c+1, 0) give the same x (`sem6.py`).
