# x_scaled — UTC*MMA scale_input_d immediate (bits [75:79)) and .ASHIFT (bit 74) on B200

Status: DONE for the planned scope (2026-10-12 08:04-09:05 UTC); open items at the end. Every claim names its output file / cell.
Dir: `$SP/tc5/x_scaled/` (SP = <scratch>).

## Method
- Phase 1 (no rebuild): the existing inline-SASS cubins `tc5_sem` (patch 2, sha 9cd7cc73...) and `tc5_mma_all` are fetched patched
  (`getcub.py` -> `cub/*.cubin`) and their UTC*MMA words are binary-edited (`mpatch.py`: bits 75..78 = scale imm, bit 74 = .ASHIFT,
  bits 87..90 = accumulate predicate). Every edited cubin is re-disassembled with KernelBox `sass_analyze` to confirm the SASS text.
- Phase 2: new artifacts `tc5x_scaled_<n>` with the modifiers written in SASS (assembler acceptance + D-init-from-image semantics kernel).


## Summary (verdicts; details and file/cell references in R1..R18 below)

**scale_input_d imm (bits [75:79), SASS `..., UPT, 0xN`)**
| question | verdict | evidence |
|---|---|---|
| arithmetic, kind::f16 (f16/bf16) and kind::tf32, SS and TS, M=64/128, .2CTA M=256 | CONFIRMED **D = A*B + D_old * 2^-s**, s = 1..15 | R2, R6, R11, R18 |
| how D_old*2^-s is formed | exact exponent shift; denormals produced (no FTZ); underflow truncates toward zero (RN refuted); inf kept; any NaN -> 0x7fffffff; -0 -> +0 | R2, R14 |
| how it is accumulated | bit-identical to a plain accumulate MMA whose D input was pre-scaled (8192/8192 cells x3); aligned with the SCALED exponent, then the usual RZ accumulation | R6, R11 |
| imm on a non-accumulating (`!UPT`) MMA | no effect (bit-identical to plain) | R2, R11 |
| f16 accumulator (c_format=0) | applied | R2 |
| .WS (SS and TS) | **TRAP: CUDA_ERROR_ILLEGAL_INSTRUCTION (715)** for every M/N, s, acc mode — although the assembler accepts it | R3, R12 |
| kind::i8 (s8, u8) | silently IGNORED (no trap) | R1, R13, R15, R17 |
| kind::f8f6f4 dense (e4m3, e5m2, e2m3, e3m2, e2m1): 1-CTA SS and TS; 2-CTA SS (e4m3 M=256) | **APPLIED** (beyond PTX, which documents f16/tf32 only); assembler refuses the spelling | R1, R4, R13, R15 |
| block-scaled (mxf8 via UTCQMMA+SF, mxf4/nvf4 via UTCOMMA) | silently IGNORED | R1, R15, R17 |
| sparse (idesc bit 2) | follows the dense rules | R17 |
| assembler | accepts imm 0x1..0xf only on UTCHMMA (SS/TS/.WS); refuses `0x0`, `0x10`, and any imm on UTCIMMA/UTCQMMA/UTCOMMA | R4 |
| throughput / latency | unchanged: identical cy/MMA, issue slope and single-MMA completion for every form tested (incl. .2CTA, sparse) | R5, R15, R17 |

**.ASHIFT (bit 74)**
| question | verdict | evidence |
|---|---|---|
| what it does (TS, M=128) | the ASHIFT MMA itself reads A **unshifted**; afterwards the A tile in TMEM (exactly the MMA's K-columns at the A address) is rewritten: **lane i <- lane i+1 for i%32 = 0..30, lane i%32 = 31 keeps its value** (each 32-lane sub-partition independently; no wrap; row 31/63/95/127 duplicated). Later MMAs (ASHIFT or plain, or A_REUSE) see the shifted tile; k ASHIFT MMAs shift by k | R7, R8, R16 |
| "reads A shifted" hypothesis | REFUTED | R7, R8 |
| .2CTA (M=256 and M=128) | same per-CTA rewrite in both CTAs; no row crosses CTAs | R18 |
| kinds | applied: f16/bf16, tf32, dense f8f6f4, i8 (UTCIMMA.ASHIFT), mxf4 and nvf4 (UTCOMMA, binary-only); **ignored** (no trap): mxf8 UTCQMMA+SF | R7, R8, R9 |
| legality | TS only: SS traps (715), .WS (SS and TS) traps, 1-CTA M=64 traps, ASHIFT + A_KEEP traps; .2CTA SS traps | R7, R10, R15, R16 |
| assembler | accepts `.ASHIFT` on TS UTCHMMA/UTCIMMA/dense UTCQMMA and `UTCHMMA.WS.ASHIFT` (which then traps); refuses SS, `.ASHIFT.WS` order, and both block-scaled spellings | R4 |
| throughput / latency | N>=32: unchanged (N/2 cy/MMA); small N: N=8 8->12, N=16 9->12, N=24 12->14 cy/MMA (fits max(12, 8+N/4, N/2)); single-MMA completion +4 cy at N>=32 (f16/tf32/f8f6f4/i8), +8 at N=24, +0 at N<=16, +2 (nvf4 N=128), +0 (mxf8, bit ignored); .2CTA cy/MMA unchanged. The timing ladders chain every MMA through the previous MMA's A rewrite, so the A read-after-rewrite hazard is resolved in the MMA pipeline at no throughput cost for N>=32 | R10, R15 |

## Results (incremental log)

### R1. scale imm on non-f16/tf32 kinds (silicon, binary-edited tc5_sem) — `p1a_r.log`, `p1a_r_result.json`, raw `raw/p1a_r_*.json`, `raw/p1a_r_outs.pkl.z`
Setup (`p1a.py r`): uniform A=B=1.0 (M=128 N=64), D pre-filled with v=3072 (sentinel path) then ONE `UPT` MMA with imm s ("ones1"),
or `!UPT` MMA then `UPT`+imm s MMA ("ones2"). s in {0,1,4,15}. 32/32 items ran, no trap, no hang (status `ok` for every item in `p1a_r.log`).

| kernel (SASS) | kind | s=0 | s=1,4,15 | verdict |
|---|---|---|---|---|
| sem_i_ss (UTCIMMA) | s8 | D=32+3072=3104 | 3104 (int `0xc20`) for every s; ones2 = 64 | imm IGNORED (no trap) |
| sem_q_ss / sem_q_ts (UTCQMMA, dense f8f6f4) | e4m3 | 3104 | ones1 = 32+3072*2^-s, ones2 = 32+32*2^-s (exact, all 8192 cells) | imm APPLIED: D = A*B + D*2^-s |
| sem_qs_ss / sem_qs_ts (UTCQMMA + SF, mxf8) | mxf8 | 3104 | 3104 / 64 for every s | imm IGNORED (no trap) |
| sem_o2_ss (UTCOMMA, mxf4), sem_o4_ss/ts (UTCOMMA.4X, nvf4) | mxf4/nvf4 | 3136 | 3136 / 128 for every s | imm IGNORED (no trap) |

Note: nvdisasm prints the imm only for UTCHMMA (SS/TS/WS); for UTCIMMA/UTCQMMA/UTCOMMA it prints nothing for bits 75..78
(`p1_dis.json`, e.g. `s5/sem_q_ss`), yet dense UTCQMMA honours them on silicon. PTX documents scale-input-d only for kind::f16/tf32.

### R2. scale imm arithmetic, kind::f16 / kind::tf32, SS and TS — `p1a_h.log`, `p1a_h_an.log`, `p1a_h_result.json`, raw `raw/p1a_h_{0,40}.json`, `raw/p1a_h_outs.pkl.z`
Setup (`p1a.py h`): s = 0..15 (16 binary-edited cubins), kernels sem_h_ss / sem_h_ts / sem_hws_ss. Cells per s: uniform ones (bf16, f16, tf32;
bf16 M=64), random-integer bf16 A/B (`p1a_rand.npz`, M=128 N=64 K=16), D pre-filled with v=3072 ("*1": one `UPT`+imm MMA) or
`!UPT` then `UPT`+imm ("*2"). Hypotheses H1 D=AB+v*2^-s, H0 D=AB+v, H2 (AB+v)*2^-s, H3 AB*2^-s+v (checked on every written cell).

- **CONFIRMED: D = A*B + D_old * 2^-s** for sem_h_ss and sem_h_ts, s = 1..15, bf16/f16/tf32, M=128 and M=64 (lanes (m//16)*32+m%16),
  random and uniform data: every cell matches H1 and no other hypothesis (`p1a_h_an.log`, all `sN sem_h_ss|sem_h_ts ...` rows
  `PASS ['H1 ...']`; s=0 rows match H0=H1 as expected). 2-MMA form: D = AB + AB*2^-s exactly (rand2/ones2 rows).
- **imm on a non-accumulating MMA (`!UPT`) has no effect**: variant na1/na15 (single `!UPT` MMA with imm 1/15) gives D = AB exactly in every
  cell, SS and TS (check printed in this session from `p1a_h_meta.json` + `raw/p1a_h_outs.pkl.z`; the assembler also accepts
  `UTCHMMA ..., !UPT, 0x1`, `probe_accept.json` `h_ss_nacc_s1`).
- **Scaling of D_old is exact** (special D_old values, A=B=0 so AB=+0; `p1a_h_result.json` rows t=spec0, sem_h_ss bf16, d00 per s):
  1+2^-23 -> 2^-s(1+2^-23) bit-exact for s=0..15 (0x3f800001 -> 0x38000001 at s=15); FLT_MAX -> 0x77ffffff at s=15;
  2^-126 -> 2^-126-s as a DENORMAL (0x00400000 at s=1 ... 0x00000100 at s=15): **no flush-to-zero** of the scaled operand;
  denormal input 2^-127 is kept (0x00400000 at s=0) and scaled to 0x80 at s=15; 2^-149 -> 0 for s>=1 (underflow; RZ vs RN not
  separable here); +-inf stay +-inf; qNaN and sNaN inputs -> 0x7fffffff (canonical NaN) for every s; -0 -> +0 (AB=+0 plus -0).
- **Then normal accumulation rounding (RZ)** applies to AB + D_old*2^-s (t=spec16, AB=16): v=2^24-1: s=0 -> 0x4b800007 (16777230,
  RZ; RN-even would give 0x4b800008), s=1 -> 0x4b00000f (8388623 = RZ of 8388623.5); v=-3.75: exact for every s (0x417fff88 at s=15);
  v=2^-126, -0, denormals: D = 16 exactly.
- **f16 accumulator (idesc c_format=0)** also honours the imm: D(f16, low 16 bits of the 32-bit column, upper 16 bits written 0) =
  16 + 3072*2^-s, e.g. s=0 0x6a08, s=1 0x6610, s=15 0x4c06 (16.09375); ones2 s=10 0x4c01 (`p1a_h_result.json`, kind f16acc16).

### R3. TRAP: scale imm on .WS — `p1a_h.log` (items `sN sem_hws_ss`)
Every sem_hws_ss item with imm != 0 failed with **CUDA_ERROR_ILLEGAL_INSTRUCTION (715)** (s=1..15, and na1/na15 where the only edited
MMA is a `!UPT` one), while s=0 passes all 9 WS cells. Per-shape isolation (`p1d.py ws` -> `p1d_ws.log`, `p1d_ws_result.json`, one cell per item): **every** WS shape traps with 715 —
M in {32,64,128} x N in {64,128,256}, imm 1 and 15, on a `UPT` single MMA (ws1), on the `UPT` second MMA after a plain `!UPT` one (ws2),
and on a `!UPT` single MMA (na1); the s=0 control passes all 9 shapes (written-cell counts = M*N of value 3088 = 16+3072).
WS with A from TMEM (`mma_hws_ts` of tc5_mma_all, imm 1 on all its MMAs, `ms1` row) also traps 715; its unedited control (`mbase`) runs.
Verdict: scale_input_d is ILLEGAL on .WS (silicon trap), CONFIRMED for SS and TS, all tested M/N.
The assembler ACCEPTS `UTCHMMA.WS ..., UPT, 0x1` (SS and TS, `probe_accept.json` hws_ss_s1/hws_ts_s1) and encodes exactly bit 75
(`probe_bits.json`), so this is a silicon trap of a legal-assembling instruction.

### R4. Assembler (KernelScope inline_sass, artifact `tc5x_scaled_2`, `probe.cu`) acceptance — `probe_accept.json`, `probe_build.log`, `probe_bits.json`
| spelling | accepted? |
|---|---|
| `UTCHMMA gdesc,.., UPT, 0x1` / `0xf` / `!UPT, 0x1`; TS `UTCHMMA tmem[..],.., UPT, 0x1`; `UTCHMMA.WS` SS and TS `, 0x1` | yes |
| `UTCHMMA ..., UPT, 0x0` (explicit zero) and `0x10` | REFUSED_BIND "could not assemble" |
| `UTCIMMA ..., 0x1`, `UTCQMMA ..., 0x1` (dense and with SF), `UTCOMMA ..., 0x1` | REFUSED_BIND |
| `UTCHMMA.ASHIFT tmem`, `UTCHMMA.ASHIFT tmem ... UPT, 0x1`, `... !UPT`, `UTCHMMA.WS.ASHIFT tmem`, `UTCIMMA.ASHIFT tmem`, `UTCQMMA.ASHIFT tmem` | yes |
| `UTCHMMA.ASHIFT gdesc` (SS), `UTCHMMA.ASHIFT.WS` (order), `UTCQMMA.ASHIFT tmem[UDV4] ... tmem[SF]` (block-scaled TS), `UTCOMMA.4X.ASHIFT` | REFUSED_BIND |

The assembled words (`probe_bits.json`) set exactly bit 74 (.ASHIFT) and bits 75..78 (imm), matching the binary edits used in phase 1.
So the assembler allows the imm only on UTCHMMA (kind f16/tf32), although silicon also applies it on dense UTCQMMA (R1).

### R5. scale imm: throughput and latency unchanged — `p1c.py scale` -> `p1c_scale.log`, `p1c_scale_result.json` (per-cell `rungs_cta0` = per-rung (n_mma, [(issue, done) x3 reps]) of CTA 0; all 148 SMs in cy_min/cy_max), raw `raw/p1c_scale_{0}.json`
All MMAs of the kernel (clear, 16-deep ladder body, single) carry imm s; 148 CTAs; ladders 32/64/128/256 MMAs x 3 reps.
| form kind M N | cy/MMA base / s=1 / s=15 | single-MMA done (cy) base / s1 / s15 |
|---|---|---|
| h_ss bf16 128x64 / 128x128 / 128x256 | 48 / 48 / 48; 64 / 64 / 64; 128 / 128 / 128 | 136/136/136; 168/168/168; 232/232/232 |
| h_ss bf16 64x64 / 64x256 | 32; 128 (all three) | 120; 216 (all three) |
| h_ss tf32 128x128, f16 128x128 | 64 (all) | 168 (all) |
| h_ts bf16 128 x 16/64/128/256 | 9 / 32 / 64 / 128 (all three) | 78 / 102 / 134 / 198 (all three) |
| q_ss e4m3 128x64 / 128x256; q_ts e4m3 128x64 | 48 / 128; 32 (all three) | 133 / 229; 101 (all three) |
| i_ss s8, qs_ss mxf8, o4_ss nvf4 128x128 (imm ignored) | 64 (all three) | 171 / 166 / 166 (all three) |
| hws_ss bf16 (128x64/128/256, 32x64) | base 48 / 74 / 138 / 28 | s1, s15: CUDA_ERROR_ILLEGAL_INSTRUCTION (715) |
cy_min == cy_max (148 SMs) and resid 0.0 in every cell. Value gate: the scaled cells' D converges to the fixed point of D = AB + D*2^-s
(e.g. bf16 s=1 v0 = 31.999998 = 32 - 2^-19, s=15 v0 = 16.000488 = 16(1+2^-15)), so `bad` != 0 there is expected (gate assumes plain accumulation).
**Verdict: CONFIRMED no throughput or latency cost** of the scale imm (bit-identical slopes and single-MMA latencies).

### R6. Alignment: D_old*2^-s enters the accumulator with its SCALED exponent — `p1d.py grid` -> `p1d_grid.log`, `p1d_grid_an.py` -> `p1d_grid_result.json`
Uniform A,B with low-order product bits (tf32 A=1+2^-10,B=1 -> AB=8+2^-7; bf16 A=1+2^-7,B=1 -> AB=16+2^-3), D_old = +-2^(e+s) so that
D_old*2^-s = +-2^e (e in 15,5,0,-5), s in {0,5,10,15}, sem_h_ss and sem_h_ts (64 cells x 128x64 elements, all uniform).
Every cell equals the exact sum AB + D_old*2^-s (e.g. s=15, D_old=2^30: 32768+8.0078125 = 32776.0078125; D_old=-2^30:
-32759.9921875), i.e. the model "scale first (exact), then the usual 25-bit-grid RZ accumulation with the scaled exponent" matches
64/64; the alternative "grid set by the UNSCALED D_old exponent" predicts truncated results and is REFUTED in 18 cells
(`unscaledgrid=False` rows in `p1d_grid.log`/`p1d_grid_result.json`, e.g. s=15 tf32 C=+2^15).

### R7. .ASHIFT legality and observed effect (binary-edited tc5_sem) — `p1b.log`, `p1e.log`, `p1f.log`; analysis `p1b_an.py` -> `p1b_result.json`, `p1e_result.json`; raw `raw/p1{b,e,f}_*`
Images (`p1b.py`): unique A rows (bf16/tf32: A[m]=[m+1,1,0..], B[n]=[1,512(n+1),0..] so D[m][n] = (src_row+1) + 512(n+1) identifies the A row;
e4m3/mxf8: row m = distinct code; nvf4: 14-periodic codes). One cfg per item in `p1e`/`p1f`.
- **Traps (CUDA_ERROR_ILLEGAL_INSTRUCTION, 715)**: bit 74 on SS (sem_h_ss M=128 N=64, M=64, and on only the 2nd MMA; sem_q_ss M=128),
  on .WS SS (sem_hws_ss M=128/64/32), and on TS with M=64 (sem_h_ts bf16 M=64, sem_q_ts e4m3 M=64) (`p1e.log`, `p1b.log`).
- **Runs**: TS M=128: sem_h_ts bf16 N=16/64/128/256, tf32 N=64; sem_q_ts e4m3 N=64 (UTCQMMA.ASHIFT); block-scaled TS sem_qs_ts (mxf8) and
  sem_o4_ts (nvf4) also run although the assembler refuses `.ASHIFT` there and nvdisasm does not print it (R4, `p1_dis.json`).
- **The ASHIFT MMA itself reads A unshifted**: single ASHIFT MMA -> D row i <- A row i for all 128 rows (bf16 N=16/64/128/256, tf32,
  e4m3, mxf8, nvf4; `p1e.log`/`p1b_an` output "rows with src != i: 0"); also when only the 2nd of two MMAs has ASHIFT (`ash2`, sem_h_ts).
- **A following MMA sees A shifted by one lane within each 32-lane group**: two MMAs (`!UPT` then `UPT`) with ASHIFT on the first only
  (`ashk1`) or on both (`ash`): 2nd-MMA source row of D row i = i+1 for i%32 != 31 (124/124 rows), = i for i%32 == 31 (4/4: lanes
  31, 63, 95, 127 keep their own row) — identical for bf16 N=64, N=256 and tf32 (`p1f.log`). Hypothesis (tested in R8 with a TMEM dump):
  the ASHIFT MMA rewrites the A tile in TMEM after reading it: A[lane i] <- A[lane i+1] inside each 32-lane sub-partition, the last lane
  of each sub-partition unchanged.

### R8. .ASHIFT = in-place TMEM rewrite of the A tile AFTER the MMA reads it (assembled SASS, artifact `tc5x_scaled_1` patch 2, sha ba501adf...) — `p2.py ash` -> `p2_ash.log`; `p2_ash_an.py` -> `p2_ash_result.json`; raw `raw/p2_ash_*`
Kernel `gen_sem2.py` (cfg modes: 1 MOD(UPT); 2 PLAIN(!UPT),MOD(UPT); 3 MOD(!UPT); 4 MOD(!UPT),MOD(UPT); TMEM dump window c0/ncols).
TMEM A image (rel col 256 = image col 0): bf16 unique rows in the 8 A columns, every other column tagged (lane<<16|col).
- After ONE ASHIFT MMA (modes 1,2,3; sem2_h_ts_ash bf16 and tf32, sem2_h_ts_ash_s1, sem2_q_ts_ash e4m3, sem2_i_ts_ash s8 — all M=128 N=64,
  plus bf16 N=256): TMEM A columns read by the MMA: lane i <- old lane i+1 for i%32 != 31 (124 lanes), lanes 31/63/95/127 keep their
  value (`p2_ash.log`: "A-region CHANGED ... 'c0-7': (124, 4, 0) same: [31, 63, 95, 127]").
  Columns outside the A tile (cols 8..63) are untouched (`'c8-15'...'c40-63': (0, 128, 0)`).
- With A placed at rel col 288 (`arel=288`): only cols 32..39 (the A tile) are rewritten; cols 0..7 untouched -> the rewrite follows the A
  address and covers exactly the K extent of one MMA (8 x 32-bit columns for bf16 K=16, tf32 K=8, e4m3/s8 K=32).
- After TWO ASHIFT MMAs (mode 4): lane i <- old lane i+2 for i%32 <= 29, lanes i%32 in {30,31} hold old lane (i|31): e.g. lanes 28..35
  -> rows 30,31,31,31,34,35,36,37 (decoded from A col 0; printed in this session from `raw/p2_ash_outs.pkl.z` item 0 cfg 6).
- D of the ASHIFT MMA itself uses the UNSHIFTED A (mode 2/3: lane i sums A row i; mode 4: lane i = row i + row i+1, lane 31 = 2*row 31).
- Control: sem2_h_ts_s1 (imm only, no ASHIFT) leaves A unchanged in all 4 modes.
- Combination ASHIFT + imm (`UTCHMMA.ASHIFT ..., UPT, 0x1`) runs and does both (A rewritten; D scaled — see `p2_ash.log` rows sem2_h_ts_ash_s1).
- `UTCHMMA.WS.ASHIFT tmem` (assembler-accepted) traps 715 on silicon (`p2_ash.log`, sem2_hws_ts_ash, modes 1 and 3).
So the PTX wording "shifts the rows of A down by one row, except the last row" is realised on B200 as a post-read, per-32-lane-subpartition
shift of the TMEM A tile toward lower lane index (row r+1 moves into row r), the last row of each 32-lane subpartition being kept (so a
row is duplicated there). Hypothesis "the ASHIFT MMA reads A shifted" is REFUTED (D of the ASHIFT MMA = unshifted A in every cell).

### R9. .ASHIFT on block-scaled TS: honoured by UTCOMMA.4X (nvf4), ignored by UTCQMMA+SF (mxf8) — `p1h.py` -> `p1h.log`; `p1h_an.py` -> `p1h_result.json`
Two MMAs (`!UPT` then `UPT`), bit 74 on the first only (`ashk1`), row-unique A in TMEM, M=128 N=64:
| kernel | 2nd MMA matches shifted-A model | matches unshifted-A model |
|---|---|---|
| sem_q_ts (UTCQMMA dense, e4m3) base / ashk1 | 4 / 128 | 128 / 4 |
| sem_qs_ts (UTCQMMA + SF, mxf8) base / ashk1 | 4 / 4 | 128 / 128 -> bit 74 IGNORED (no trap, no shift) |
| sem_o4_ts (UTCOMMA.4X, nvf4) base / ashk1 | 4 / 128 | 128 / 4 -> ASHIFT APPLIED |
| sem_o4_ts converted to UTCOMMA (2X) by setting bit 62 (mxf4, idesc_bs(128,64,1,1,1), SF ue8m0 1.0) base / ashk1 | 4 / 128 | 128 / 4 -> ASHIFT APPLIED |
(4/128 for the "wrong" model = lanes 31/63/95/127 where both models coincide.) The assembler refuses `.ASHIFT` on both block-scaled
spellings (R4). mxf4 row: `p3.py o2ts` -> `p3_o2ts.log` (nvdisasm of the converted words in `p3_o2ts_dis.json`: `UTCOMMA tmem[UR6], ...`),
analysis `p3_o2ts_an.py` -> `p3_o2ts_result.json`; nmma=1 control D = 64*value(row) (d00 = 32 = 64*0.5).

### R10. .ASHIFT timing — `p1c.py ash` / `p1c.py ash_b` -> `p1c_ash.log`, `p1c_ash_b.log`, `p1c_ash_result.json`, `p1c_ash_b_result.json` (per-rung data in `rungs_cta0`), raw `raw/p1c_ash*_0.json`
bit 74 on every MMA of the timing kernel (ladder 32..256 back-to-back MMAs x 3 reps, 148 SMs, cy_min=cy_max, resid 0):
| form kind M N | cy/MMA base -> ash | single-MMA done base -> ash |
|---|---|---|
| h_ts bf16 128x16 | 9 -> **12** | 78 -> 78 |
| h_ts bf16 128x64 / 128x128 / 128x256 | 32 / 64 / 128 unchanged | 102->106, 134->138, 198->202 (+4) |
| h_ts f16 128x128, tf32 128x128 | 64 unchanged | 134 -> 138 (+4) |
| q_ts e4m3 128x64 / 128x256 | 32 / 128 unchanged | 101->105, 197->201 (+4) |
| i_ts s8 128x64 (UTCIMMA.ASHIFT) | 32 unchanged | 107 -> 111 (+4) |
| qs_ts mxf8 128x128 (bit ignored, R9) | 64 unchanged | 136 -> 136 |
| o4_ts nvf4 128x128 | 64 unchanged | 136 -> 138 (+2) |
| h_ts bf16 M=64, h_ss bf16 128x128, hws_ss 128x128 | — | CUDA_ERROR_ILLEGAL_INSTRUCTION (715) |
Small-N follow-up (`p1c.py ash_n` -> `p1c_ash_n.log`, `p1c_ash_n_result.json`, raw `raw/p1c_ash_n_0.json`), TS M=128, cy/MMA base -> ash
(single-MMA done base -> ash): bf16 N=8: 8 -> **12** (78 -> 78); N=16: 9 -> **12** (78 -> 78); N=24: 12 -> **14** (78 -> 86); N=32: 16 -> 16
(86 -> 90); N=48: 24 -> 24 (94 -> 98); N=64: 32 -> 32 (102 -> 106); e4m3 N=16: 9 -> 12 (77 -> 77), N=32: 16 -> 16 (85 -> 89).
Candidate law for ASHIFT TS M=128 throughput: **max(12, 8 + N/4, N/2) cy/MMA** — fits all 8 cells (6 bf16 + 2 e4m3; 2 fitted constants,
so treat as a description of these points, not a validated law). Plain TS for comparison: N=8 -> 8, N=16 -> 9, N>=24 -> N/2.
ash_s1 (ASHIFT + imm 1) = identical numbers to ash (`p1c_ash_b.log`). Verdict: ASHIFT adds ~4 cy to single-MMA completion latency
(icpt 70 -> 74) and raises the N=16 TS issue floor from 9 to 12 cy/MMA; at N >= 64 the throughput is unchanged (still N/2).
Per-rung (CTA 0, `p1c_ash_b_result.json` rungs_cta0, n_mma: [issue, done] identical over 3 reps): h_ts bf16 N=16 base 32:[268,356] 64:[556,644]
128:[1132,1220] 256:[2284,2372] (slope 9.0); ash 32:[341,454] 64:[725,838] 128:[1493,1606] 256:[3029,3142] (slope 12.0, issue slope also 12.0);
N=64 base 256:[7978,8262] vs ash 256:[7982,8266] (slope 32.0 both).
Note the traps in `p1c_ash.log` for bf16 h_ts M=128 cells come from sharing one item with the M=64 cell; the isolated rerun (`p1c_ash_b`) runs.

### R11. Assembled-SASS confirmation with arbitrary D_old (D-init image), model-free — `p2.py dinit` -> `p2_dinit.log`; `p2_dinit_an.py` -> `p2_dinit_result.json`; data `p2_dinit_data.npz`; raw `raw/p2_dinit_*`
Wide-range bf16 A,B (ints 1..127 x 2^[-8,8], random sign, K=16, M=128 N=64) and D_old = X: random full-mantissa f32 around |AB|*2^[-12,12]
plus specials (2^+-100, denormals 1e-38/3e-39, +-0, 1.5). Kernels built from SASS text `UTCHMMA ..., UPT, 0x1` / `0xf` (tc5x_scaled_1).
- `sem2_h_ss_s1`(D_old=X) == `sem2_h_ss` plain (D_old=X/2): **8192/8192 cells bit-identical**; `sem2_h_ts_s1`(X) == plain SS (X/2):
  8192/8192; `sem2_h_ts_s15`(X) == plain SS (X*2^-15): 8192/8192 (8190 cells where X*2^-15 is exact in f32 + the 2 denormal-X cells).
  => CONFIRMED: an MMA with imm s behaves exactly like a plain accumulate MMA whose D input was pre-multiplied by 2^-s (no extra rounding).
- Mode 3 (imm on a `!UPT` MMA) is bit-identical to a plain `!UPT` MMA for s=1 and s=15, SS and TS (`p2_dinit_an.py` output
  "mode3 == plain h_ss mode3 (bitwise): True"): the imm is a no-op without accumulate.
- (Informative) only 4542/8192 s=1 cells equal RN(exact sum), consistent with the known RZ/grid accumulator, not with RN.

### R12. Assembled-SASS WS + imm traps — `p2.py ws` -> `p2_ws.log`
`sem2_hws_ss_s1` and `sem2_hws_ts_s1` (SASS text `UTCHMMA.WS ..., UPT|!UPT, 0x1`), M=32 and 128, N=64, modes 1/2/3: all 12 items
CUDA_ERROR_ILLEGAL_INSTRUCTION (715). Same verdict as the binary-edited cubins (R3): the assembler accepts what silicon rejects.

### R13. scale imm on every dense kind::f8f6f4 format, SS and TS; u8 ignores it — `p1g.py` -> `p1g.log`, `p1g_result.json`; self-consistent re-analysis `p1g_an.py` -> `p1g_result2.json`
s in {1,7,15}; uniform fills with the harness "ONE" codes; AB solved from the 2-MMA cell (ones2 = AB(1+2^-s)), then ones1 tested against
AB + 3072*2^-s. e4m3, e5m2, e2m3, e3m2, e2m1 via sem_q_ss and sem_q_ts: **APPLIED** in 29/30 cells; the remaining cell (q_ss e3m2 s=15)
is an artefact of solving AB from an RZ-rounded ones2 — with AB = 40.28125 from s=1/7, ones1 = 40.375 = AB + 3072*2^-15 exactly.
u8 (sem_i_ss): IGNORED for s=1,7,15 (3104 / 64), like s8 (R1).
Incidental: the harness "ONE" codes for e2m3/e3m2/e2m1 do not give 1.0 products under kind::f8f6f4 SS (AB per MMA = 8.5 / 40.28125 / 16
instead of 32; TS: 10 / -6.5 / 4) — matches the previously committed `gen/res_fmt_ss.json` (those cells have bad != 0, v0 = 1445*AB:
12282.5, 58206.40625, 23120). Not a scale-imm issue; it means those fp6/fp4 timing cells were never value-gated.

### R14. Underflow of D_old*2^-s rounds toward zero (denormals kept, no FTZ) — `p3.py den` -> `p3_den.log`, `p3_den_meta.json`, raw `raw/p3_den_*`
A=B=0 (AB=+0), D_old = special bit patterns, s=1/2/3, sem_h_ss bf16 (all 8192 cells uniform, `nuniq 1`):
| D_old bits | s=1 | s=2 | s=3 | RZ prediction | RN-even prediction |
|---|---|---|---|---|---|
| 0x3 (3*2^-149) | 0x1 | 0x0 | 0x0 | 1 / 0 / 0 | 2 / 1 / 0 |
| 0x7 | 0x3 | 0x1 | 0x0 | 3 / 1 / 0 | 4 / 2 / 1 |
| 0xb | 0x5 | 0x2 | 0x1 | 5 / 2 / 1 | 6 / 3 / 1 |
| 0x80000003 (-3*2^-149) | 0x80000001 | **0x0 (+0)** | 0x0 | -1 / -0 / -0 | -2 / -1 / -0 |
| 0x00800003 | 0x400001 | 0x200000 | 0x100000 | match | 0x400002 / 0x200001 / 0x100000 |
| 0x00c00001 | 0x600000 | 0x300000 | 0x180000 | match | match |
| 0x01000003 | 0x800003 (normal, exact) | 0x400001 | 0x200000 | match | 0x400001 / 0x200000 |
Every cell matches round-toward-zero; RN-even is REFUTED (0x3, 0x7, 0xb, 0x00800003 rows). A negative value that truncates to zero
comes out +0 (AB=+0 plus -0 -> +0), consistent with R2 (-0 -> +0).

### R15. .2CTA (cta_group::2, 2-CTA cluster harness tc5_cg2, binary-edited) — `p3.py cg2` -> `p3_cg2.log`, `p3_cg2_result.json` (rungs_cta0), raw `raw/p3_cg2_0.json`
74 clusters x 2 CTAs, ladder of back-to-back UPT MMAs (no single-MMA rung in this harness), all MMAs edited.
| cell | base cy/MMA, v0 | imm=1 cy/MMA, v0 | ASHIFT cy/MMA, v0 |
|---|---|---|---|
| h_ss bf16 M=128 N=64 | 25, 23296 (=1456*16) | 25, 31.999998 (fixed point 32-2^-19 of D=16+D/2) | — |
| h_ss bf16 M=256 N=64 / N=256 | 43 / 128, 23296 | 43 / 128, 31.999998 | N=64: CUDA_ERROR_ILLEGAL_INSTRUCTION (715) |
| h_ts bf16 M=256 N=64 / N=256 | 32 / 128, 23296 | 32 / 128, 31.999998 | 32 / 128, 23296 (runs) |
| h_ts bf16 M=128 N=64 | 18 [18,19], 23296 | — | 18 [18,19], 23296 (runs) |
| q_ss e4m3 M=256 N=128 | 64, 46592 | 64, 63.999996 (imm APPLIED) | — |
| i_ss s8 M=256 N=128 | 64, 0xb600 (=1456*32) | 64, 0xb600 (imm IGNORED) | — |
| o4_ss nvf4 M=256 N=128 / o4_ts M=256 N=128 | 64, 93184 | 64, 93184 (imm IGNORED) | o4_ts: 64, 93184 (runs) |
Verdicts: scale imm with .2CTA follows the 1-CTA rules (applied f16/tf32/f8f6f4; ignored i8/block-scaled) at no throughput cost;
.ASHIFT is legal (no trap, no throughput change) on .2CTA TS at M=256 and also at M=128 (2-CTA), traps on .2CTA SS.
The A-row semantics of ASHIFT under .2CTA is NOT-EVALUATED (the 2-CTA harness only has uniform operands and a scalar value gate).

### R16. .ASHIFT with the A collector bits (TS, binary edits: 84 = A_KEEP, 86 = A_REUSE) — `p4.py` -> `p4.log`, `p4_result.json`, `p4_dis.json`, raw `raw/p4_*`
Two MMAs (`!UPT` k1, `UPT` k2), row-unique bf16 A, M=128 N=64:
| k1 | k2 | result |
|---|---|---|
| A_KEEP | A_REUSE | runs; k2 sees unshifted A (128/128) |
| — | A_REUSE | runs; unshifted (128/128) |
| ASHIFT | A_REUSE | runs; k2 sees the SHIFTED A (128/128) |
| A_KEEP | ASHIFT + A_REUSE | runs; k2 (the ASHIFT MMA) reads unshifted A (128/128) |
| ASHIFT + A_KEEP | A_REUSE or plain | **CUDA_ERROR_ILLEGAL_INSTRUCTION (715)** |
So ASHIFT cannot be combined with A_KEEP (trap); an A_REUSE consumer after an ASHIFT producer gets the shifted tile.

### R17. scale imm with sparsity (idesc bit 2, metadata at TMEM col 448; binary-edited tc5_mma_all) — `p5.py` -> `p5.log`, `p5_result.json` (rungs_cta0), raw `raw/p5_0.json`
| sparse cell | base cy, single, v0 | imm=1 cy, single, v0 |
|---|---|---|
| h_ss bf16 128x64 / 128x256 / 64x64 | 64 / 160 / 48; 138 / 234 / 122; 23120 | identical cy and single; v0 31.999998 (fixed point, APPLIED) |
| h_ts bf16 128x64 | 32, 104, 23120 | 32, 104, 31.999998 (APPLIED) |
| h_ss tf32 128x64 | 64, 138, 11560 (bad 18944: tf32 sparse gate quirk, pre-existing) | 64, 138, 15.999999 (APPLIED) |
| q_ss / q_ts e4m3 128x64 | 64 / 32; 135 / 103; 46240 | same cy/single; 63.999996 (APPLIED) |
| i_ss s8 128x64, o4_ss nvf4 128x64 | 64; 141 / 136 | identical incl. v0 (IGNORED) |
Verdict: with sparsity the imm follows the dense rules (applied f16/tf32/f8f6f4, ignored i8 / block-scaled), no throughput/latency change.

### R18. .ASHIFT and scale imm under cta_group::2 (semantics) — new 2-CTA instrument `gen_cg2sem.py` -> `cg2sem.cu`, artifact `tc5x_scaled_3` (patch 1, sha 8e1bb220...); run `p6.py` -> `p6.log`, `p6_result.json`, `p6_dis.json`, raw `raw/p6_0.json`, `raw/p6_outs.pkl.z`
Rank 0 issues `UTCHMMA.2CTA` (TS and SS) sequences (modes as R8); .ASHIFT / imm applied by binary edit (variant `ash` = bit 74 on every
MMA of cg2s_h_ts, `s1` = imm 1 on every MMA); commit `UTCBAR.2CTA.MULTICAST` mask 3; both CTAs dump their TMEM.
A (TMEM, both CTAs): A[lane l of CTA r][k=0] = r*128 + l + 1, B = [1,0,...] so D = global row id of the A row used.
- base M=256: CTA0 lane l holds D row l, CTA1 lane l holds row 128+l (D col0 1..128 / 129..256 in mode 3).
- `ash` M=256, one ASHIFT MMA (mode 3): D unshifted in both CTAs; afterwards **each CTA's** A tile is rewritten with the same pattern as
  1-CTA: lane i <- lane i+1 for i%32 != 31 (124/128), lanes 31/63/95/127 keep (4/128), in CTA0 (rows 0..127) and CTA1 (rows 128..255)
  independently — no row crosses from CTA1 into CTA0 (CTA0 lane 127 keeps row 127, not 128). Tag columns unchanged.
- `ash` with 2 ASHIFT MMAs (modes 2 and 4, every MMA edited): second MMA reads rows i+1 (D lane 0 = 1+2 = 3, lane 31 = 32+32 = 64,
  lane 32 = 33+34 = 67; CTA1 lane 0 = 129+130 = 259); A then shifted by 2.
- M=128 with .2CTA: same per-CTA rewrite (124/4 in both CTAs), D of the ASHIFT MMA unshifted at col 0.
- `s1` M=256, SS and TS: mode 1 D = row + 3072/2 (CTA0 lane 0 = 1537, CTA1 lane 0 = 1665); mode 2 D = 1.5*row (CONFIRMED D=AB+D*2^-s).


## Open / NOT-EVALUATED
- B300 (sm_103a): nothing run here.
- .ASHIFT with N < 16 or odd N multiples (N=8/24/40) and with M=128 TS at other A lane bases: NOT-EVALUATED.
- scale imm combined with the disable-output-lane UR (bits 48..55) or the idesc max_shift field: NOT-EVALUATED.
- Whether the .WS + imm trap depends on any idesc field (only default WS idescs M=32/64/128, N=64/128/256 were tried): NOT-EVALUATED.
- Why the harness "ONE" codes for e2m3/e3m2/e2m1 do not multiply to 1.0 under kind::f8f6f4 (R13 incidental): outside this topic.
- ASHIFT TMEM-rewrite cost under concurrent LDTM/STTM traffic: NOT-EVALUATED.

## File index (all in this directory)
- Generators / instruments: `gen_probe.py` -> `probe.cu` (artifact tc5x_scaled_2, acceptance probes); `gen_sem2.py` -> `sem2.cu`
  (tc5x_scaled_1, `tc5x_scaled_1.patches.json`); `gen_cg2sem.py` -> `cg2sem.cu` (tc5x_scaled_3, `tc5x_scaled_3.patches.json`);
  copies of the harness (`gen_mma.py`, `gen_sem.py`, `cfglib.py`, `kinds.py`, `semlib.py`, `sweep.py`, `ksb.py`, ...).
- Binary-edit tools: `mpatch.py` (field get/set on UTC*MMA words), `variants.py` (whole-cubin variants + sass_analyze check),
  `lsmma.py`, `getcub.py` (patched cubins in `cub/`), `p1lib.py` (images/cfgs/items).
- Experiments: `p1a.py` (scale arithmetic; logs `p1a_r.log`, `p1a_h.log`, `p1a_h_an.log`), `p1a_an.py`; `p1b.py`/`p1e.py`/`p1f.py`
  (ASHIFT, `p1b_an.py`); `p1c.py` (timing: scale / ash / ash_b); `p1d.py` (ws isolation, grid; `p1d_grid_an.py`); `p1g.py`
  (+`p1g_an.py`); `p1h.py` (+`p1h_an.py`); `p2.py` (ash / dinit / ws; `p2_ash_an.py`, `p2_dinit_an.py`); `p3.py` (den / o2ts / cg2;
  `p3_o2ts_an.py`); `p4.py` (collector); `p5.py` (sparse); `p6.py` (2-CTA semantics); `p1_dis.py` (disassembly of edits).
- Results: `*_result.json`, `*_meta.json`, `*.log`; disassembly evidence `p1_dis.json`, `probe_bits.json`, `p3_o2ts_dis.json`,
  `p4_dis.json`, `p6_dis.json`; raw batch replies `raw/*.json` (outputs stripped) and TMEM dumps `raw/*_outs.pkl.z` (zlib pickle of
  (status, D[ncfg,128,256 or 64], timers) per item).
