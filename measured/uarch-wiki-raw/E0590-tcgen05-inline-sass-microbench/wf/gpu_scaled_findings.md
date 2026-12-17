## E0580 extension x_scaled: what the scale_input_d immediate and .ASHIFT do on B200

All work was on real B200s through the tc5 harness. All files are in `$SP/tc5/x_scaled/`, where SP = `<scratch>`. The full log is in FINDINGS.md, sections R1–R18.

**Method.**
- **Binary-edited cubins.** I fetched the patched cubins for `tc5_sem`, `tc5_mma_all` and `tc5_cg2` and binary-edited their UTC*MMA words (`mpatch.py`, `variants.py`): bits 75..78 hold the immediate, bit 74 is .ASHIFT, bits 87..90 are the accumulate predicate. Every edit was re-disassembled to check it (`p1_dis.json`, `p4_dis.json`, `p6_dis.json`).
- **New artifacts.** I built three:
  - `tc5x_scaled_2`: assembler-acceptance probes (`gen_probe.py`).
  - `tc5x_scaled_1`: a semantics kernel with the modifiers written in SASS, initial D loaded from an image, a selectable TMEM dump window, and 4 MMA sequences (`gen_sem2.py`).
  - `tc5x_scaled_3`: a 2-CTA (cta_group::2) semantics kernel (`gen_cg2sem.py`).
- **Edits match the assembler.** For the same spellings, the assembler sets exactly bit 74 and bits 75..78, identical to my edits (`probe_bits.json`).

### Scale immediate (`UTCHMMA ..., UPT, 0xN`)

| question | verdict | source |
|---|---|---|
| arithmetic for f16/bf16/tf32, SS and TS, M=64/128, 2-CTA M=256 | **CONFIRMED: D = A·B + D_old·2^-s** for s=1..15. Every written cell matches this and no alternative model (H0, H2, H3), for random and uniform data. | `p1a_h_an.log` (rows `sN sem_h_ss/sem_h_ts`), `p6.log` (s1 rows, e.g. CTA0 lane0 = 1+1536) |
| model-free check | An MMA with imm s on D_old=X is bit-identical to a plain MMA on D_old=X·2^-s: 8192/8192 cells in each of 3 comparisons (SS s1, TS s1, TS s15). | `p2_dinit_result.json` |
| exponent used for alignment | The scaled exponent. All 64/64 cells equal the exact sum; the "unscaled exponent" model is refuted in 18 cells (e.g. s=15, D_old=2^30 → 32776.0078125). | `p1d_grid_result.json` |
| how D_old·2^-s is formed | Exact exponent shift. Denormals are produced, not flushed (2^-126 → 0x100 at s=15). Underflow rounds toward zero (0x3, s=1 → 0x1; 0x00800003, s=1 → 0x400001; round-to-nearest refuted). ±inf stays. Any NaN → 0x7fffffff. -0 → +0. Rounding of the sum stays RZ (2^24-1 plus 16 → 0x4b800007). | `p1a_h_result.json` (t=spec0/spec16), `p3_den.log` |
| immediate on a `!UPT` MMA | No effect: bit-identical to the plain MMA. | `p2_dinit_an.py` output, `p1a_h` na1/na15 |
| f16 accumulator (c_format=0) | Applied (s=15 → 0x4c06). The value sits in the low 16 bits of the column. | `p1a_h_result.json` f16acc16 |
| **.WS (SS and TS)** | **TRAP, CUDA_ERROR_ILLEGAL_INSTRUCTION (715)**, at every M∈{32,64,128}, N∈{64,128,256}, s∈{1,15}, with UPT or !UPT, binary-edited or assembled. The assembler accepts the spelling. | `p1d_ws.log`, `p2_ws.log` |
| i8 (s8/u8) | Silently ignored; no trap. | `p1a_r.log`, `p1g_result2.json` |
| dense f8f6f4 (e4m3, e5m2, e2m3, e3m2, e2m1) | **Applied** (SS and TS; 2-CTA SS tested with e4m3 M=256 only). PTX does not document this, and the assembler refuses the spelling. | `p1a_r.log`, `p1g_result2.json`, `p3_cg2.log` |
| block-scaled (mxf8 UTCQMMA+SF; mxf4/nvf4 UTCOMMA) | Silently ignored. | `p1a_r.log`, `p3_cg2.log`, `p5.log` |
| sparse (idesc bit 2) | Follows the dense rules. | `p5.log` |
| assembler | Accepts 0x1..0xf only on UTCHMMA (SS, TS, .WS). Refuses `0x0`, `0x10`, and the immediate on UTCIMMA, UTCQMMA and UTCOMMA (REFUSED_BIND). | `probe_accept.json` |
| throughput / latency | **No change.** cy/MMA, issue slope and single-MMA completion are identical for base, s=1 and s=15 (e.g. h_ss 128x256: 128 cy/MMA, 232 cy completion), including 2-CTA and sparse. | `p1c_scale_result.json` (per-rung data in `rungs_cta0`), `p3_cg2_result.json`, `p5_result.json` |

### .ASHIFT (bit 74)

| question | verdict | source |
|---|---|---|
| semantics (TS, M=128) | The ASHIFT MMA reads A **unshifted**; the expected "MMA reads A shifted" behaviour is **REFUTED**. After the read it **rewrites the A tile in TMEM**: lane i takes old lane i+1 for i%32 = 0..30 (124 of 128 lanes), and lanes 31, 63, 95 and 127 keep their value. Each 32-lane sub-partition shifts independently, with no wrap. Only the MMA's own A columns at the A address are rewritten; columns outside the tile are untouched. | `p2_ash.log` ('c0-7': (124, 4, 0); arel=288 rows), `p1e.log` |
| later MMAs | A following plain, ASHIFT or A_REUSE MMA sees the shifted tile. Two ASHIFT MMAs shift by 2 (lanes 28..35 then hold rows 30,31,31,31,34,35,36,37). | `p1f.log`, `p4.log`, `p2_ash.log` mode 4 |
| 2-CTA (M=256 and M=128) | Each CTA's tile is rewritten with the same pattern. No row crosses between CTAs (CTA0 lane 127 keeps row 127). | `p6.log` |
| kinds | **Applied:** f16/bf16, tf32, dense f8f6f4, i8 (UTCIMMA.ASHIFT), mxf4 and nvf4 (UTCOMMA, only by binary edit). **Ignored, no trap:** mxf8 via UTCQMMA+SF. | `p1h.log`/`p1h_result.json`, `p3_o2ts_result.json`, `p2_ash.log` |
| traps (715) | SS (M=128 and M=64), .WS SS and TS, 1-CTA TS at M=64, ASHIFT together with A_KEEP, and 2-CTA SS. | `p1e.log`, `p2_ash.log`, `p4.log`, `p3_cg2.log` |
| assembler | Accepts: TS UTCHMMA, UTCIMMA and dense UTCQMMA, and `UTCHMMA.WS.ASHIFT` (which then traps). Refuses: SS, the `.ASHIFT.WS` order, and both block-scaled spellings. | `probe_accept.json` |
| throughput | Unchanged from N=32 up (N/2). At small N (TS, M=128): 8→12 cy/MMA at N=8, 9→12 at N=16, 12→14 at N=24. The 8 cells fit max(12, 8+N/4, N/2), but this is a 2-constant fit, not a validated law. | `p1c_ash_n.log`, `p1c_ash_b_result.json` (per-rung data, e.g. N=16 ash: 256 MMAs done at 3142 cy, slope 12.0) |
| latency | Single-MMA completion rises by 4 cy from N=32 up (e.g. 102→106 at N=64), by 8 at N=24, by 0 at N≤16, and by 2 for nvf4. mxf8 is unchanged because the bit is ignored. | `p1c_ash_b.log`, `p1c_ash_n.log`, `p1c_ash.log` |

**Incidental finding.** The harness "ONE" codes for e2m3, e3m2 and e2m1 do not give 1.0 products under kind::f8f6f4: the per-MMA product is 8.5 / 40.28125 / 16 instead of 32. This matches the committed `gen/res_fmt_ss.json`, where those cells show bad≠0. So those fp6/fp4 timing cells were never actually checked against an expected value (`p1g_result2.json`).