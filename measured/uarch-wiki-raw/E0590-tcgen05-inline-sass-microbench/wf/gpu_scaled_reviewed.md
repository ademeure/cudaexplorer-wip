## E0580 extension x_scaled: what the scale_input_d immediate and .ASHIFT do on B200 (reviewed)

All work was on real B200s through the tc5 harness. All files are in `$SP/tc5/x_scaled/`, where SP = `<scratch>`. The full log is in FINDINGS.md, sections R1–R18. A CPU review re-derived every claim below from `raw/*_outs.pkl.z` and the `*_result.json` files.

**Method.**
- **Binary-edited cubins.** The patched cubins for `tc5_sem`, `tc5_mma_all` and `tc5_cg2` were fetched, and their UTC*MMA words were binary-edited (`mpatch.py`, `variants.py`): bits 75..78 hold the immediate, bit 74 is .ASHIFT, bits 87..90 are the accumulate predicate.
  - Representative variants were re-disassembled: `p1_dis.json` (tc5_sem s5 and ash), `p4_dis.json`, `p6_dis.json` and `p3_o2ts_dis.json`.
  - nvdisasm prints the immediate only on UTCHMMA, and .ASHIFT only on TS UTCHMMA, UTCIMMA and dense UTCQMMA. So for the other opcodes the disassembly does not show the edited field.
  - The timing-kernel variants (tc5_mma_all, tc5_cg2, sparse) were not disassembled.
- **New artifacts.**
  - `tc5x_scaled_2`: assembler-acceptance probes.
  - `tc5x_scaled_1`: a semantics kernel with the modifiers written in SASS, D initialised from an image, a TMEM dump window, and 4 MMA sequences.
  - `tc5x_scaled_3`: a 2-CTA semantics kernel.
- **Edits match the assembler.** Assembled words differ only in bit 74 (.ASHIFT), bit 75 (imm 1 vs 0) and bits 76..78 (imm 15 vs 1), matching the edits (`probe_bits.json`).

### Scale immediate (`UTCHMMA ..., UPT, 0xN`)

| question | verdict | source |
|---|---|---|
| arithmetic | **CONFIRMED: D = A·B + D_old·2^-s** for s=1..15. All 272 cell groups (17 configs × 16 s) match, and for s≥1 no full cell matches H0, H2 or H3. Coverage: random data only bf16 SS/TS M=128; f16, tf32 and M=64 only uniform data; 2-CTA M=256 only bf16 s=1 (CTA0 lane0 = 1+1536; mode 2 = 1.5·row). | `p1a_h_an.log`, `raw/p1a_h_outs.pkl.z`, `p6.log` |
| model-free check | An MMA with imm s on D_old=X is bit-identical to a plain MMA on D_old=X·2^-s: 8192/8192 cells in each of 3 comparisons (SS s1, TS s1, TS s15). The test discriminates: s1(X) equals plain(X) in only 5/8192 cells. | `p2_dinit_result.json` |
| exponent used for alignment | The scaled exponent. All **128/128** cells (SS and TS) equal the exact sum. The "unscaled exponent" model is refuted in **24** cells (12 SS + 12 TS), e.g. s=15, D_old=2^30 → 32776.0078125. | `p1d_grid_result.json` |
| how D_old·2^-s is formed | Exact exponent shift. Denormals are produced, not flushed (2^-126 → 0x100 at s=15). Underflow rounds toward zero: 33/33 cells match RZ and 15/33 match RN-even. Examples: 0x3, s=1 → 0x1; 0x00800003, s=1 → 0x400001; negative cells exclude round-down. ±inf stays. The sum is rounded RZ at every s, e.g. s=1: 2^24-1 scaled plus 16 → 0x4b00000f, where RN would give 0x4b000010 (positive sums only). Not attributable to the scaling (same at s=0, AB=+0): the two NaN inputs tested (0x7fc00000, 0x7f800001) give 0x7fffffff, and -0 + (+0) gives +0. | `p1a_h_result.json` (spec0/spec16), `p3_den.log` |
| immediate on a `!UPT` MMA | No effect: bit-identical to the plain MMA. | `p2_dinit_result.json` (mode3==plain_mode3), `p1a_h` na1/na15 |
| f16 accumulator (c_format=0) | Applied (s=15 → 0x4c06). The value sits in the low 16 bits of the column and the upper 16 bits are written 0. Tested on SS only. | `p1a_h_result.json` f16acc16 |
| **.WS** | **TRAP, CUDA_ERROR_ILLEGAL_INSTRUCTION (715)**. The s=0 control with the same edit runs on all 9 shapes. The assembler accepts the spelling. See the coverage list below the table. | `p1d_ws.log`, `p1a_h.log`, `p2_ws.log` |
| i8 (s8/u8) | D_old is not scaled and there is no trap. Tested on SS only, with uniform fills. | `p1a_r.log`, `p1g_result2.json`, `p3_cg2.log`, `p5.log` |
| dense f8f6f4 (e4m3, e5m2, e2m3, e3m2, e2m1) | **Applied** on SS and TS (all 30 cells consistent with AB + 3072·2^-s). 2-CTA SS was tested with e4m3 M=256 only. PTX documents the immediate only for f16 and tf32, and the assembler refuses the spelling. | `p1g_result2.json`, `p3_cg2.log` |
| block-scaled (mxf8 UTCQMMA+SF; mxf4/nvf4 UTCOMMA) | D_old is not scaled and there is no trap. A/B and every scale-factor byte were uniform and the SF region was not dumped, so any other effect of these bits is untested. | `p1a_r.log`, `p3_cg2.log`, `p5.log` |
| sparse (idesc bit 2) | Follows the dense rules: applied for f16, tf32 and f8f6f4; not applied for i8 and nvf4. Tested with s=1 and uniform fills only. | `p5.log` |
| assembler | Accepts 0x1 and 0xf (only these were probed) only on UTCHMMA (SS, TS, .WS). Refuses `0x0`, `0x10`, and the immediate on UTCIMMA, UTCQMMA and UTCOMMA (REFUSED_BIND). | `probe_build.log`, `probe_accept.json` |
| throughput / latency | **No change** in cy/MMA, issue slope or single-MMA completion for base, s=1 and s=15 (e.g. h_ss 128x256: 128 cy/MMA, 232 cy completion), including sparse. For 2-CTA only cy/MMA and issue slope were measured (unchanged); that harness has no single-MMA rung. | `p1c_scale_result.json` (`rungs_cta0`), `p3_cg2_result.json`, `p5_result.json` |

.WS trap coverage:
- Binary-edited SS:
  - all M∈{32,64,128} × N∈{64,128,256} with s=1 (UPT single MMA, UPT second MMA, and !UPT);
  - all 9 shapes with s=15 UPT;
  - s=15 !UPT only at M=32 N=64.
- Binary-edited TS: mma_hws_ts M=128 N=64 s=1 only.
- Assembled: s=1 only, SS and TS, M=32/128, N=64.

### .ASHIFT (bit 74)

| question | verdict | source |
|---|---|---|
| semantics (TS, M=128) | The ASHIFT MMA reads A **unshifted**; "the MMA reads A shifted" is **REFUTED**. After the read it **rewrites the A tile in TMEM**: lane i takes old lane i+1 for i%32 = 0..30 (124 of 128 lanes), and lanes 31, 63, 95 and 127 keep their value. Each 32-lane sub-partition shifts independently, with no wrap. The rewrite follows the A address (A at rel col 288 → only those 8 columns change). Columns outside the tile are untouched within the dumped window (rel cols 256..319). All 8 tile columns were seen to shift with e4m3/s8 data; for bf16/tf32 only column 0 is distinguishable. Control: the imm-only kernel leaves A unchanged. | `p2_ash_result.json`, `raw/p2_ash_outs.pkl.z`, `p1e_result.json` |
| later MMAs | A following plain, ASHIFT or A_REUSE MMA sees the shifted tile (in the A_REUSE case the producer had no A_KEEP). Two ASHIFT MMAs shift by 2: lanes 28..35 then hold rows 30,31,31,31,34,35,36,37. | `p1f.log`, `p4.log`, `p2_ash_result.json` mode 4 |
| 2-CTA (M=256 and M=128) | Each CTA's tile is rewritten with the same pattern. No row crosses between CTAs (CTA0 lane 127 keeps row 127). Tested with bf16 only. | `p6.log`, `raw/p6_outs.pkl.z` |
| kinds | **Applied:** bf16 (kind::f16), tf32, e4m3 (dense UTCQMMA), s8 (UTCIMMA.ASHIFT), mxf4 and nvf4 (UTCOMMA, binary edit only; rows are 14-periodic, so the lane map is fixed only modulo 14). **Not semantically tested:** f16-format A (timed only), other f8f6f4 formats, u8. **No observed effect, no trap:** mxf8 via UTCQMMA+SF — the A tile is not shifted; the effect on scale factors is untested because SF was uniform. | `p2_ash_result.json`, `p1h_result.json`, `p3_o2ts_result.json` |
| traps (715) | All with running controls: SS (M=128 and M=64), .WS SS, 1-CTA TS at M=64 (bf16 and e4m3), ASHIFT together with A_KEEP, and 2-CTA SS (M=256 N=64). .WS TS also traps, but only the assembled `UTCHMMA.WS.ASHIFT` was run and there is no unmodified WS-TS kernel in that artifact, so the control is weaker. | `p1e.log`, `p1b.log`, `p2_ash.log`, `p4.log`, `p3_cg2.log` |
| assembler | Accepts: TS UTCHMMA, UTCIMMA and dense UTCQMMA, and `UTCHMMA.WS.ASHIFT` (which then traps). Refuses: SS `UTCHMMA.ASHIFT`, the `.ASHIFT.WS` order, `UTCQMMA.ASHIFT` with SF, and `UTCOMMA.4X.ASHIFT`. Only one modifier order was tried for the block-scaled forms, and `UTCOMMA.ASHIFT` / `UTCOMMA.ASHIFT.4X` were not probed. | `probe_build.log`, `probe_accept.json` |
| throughput | Unchanged from N=32 up (N/2). At small N (TS, M=128): 8→12 cy/MMA at N=8, 9→12 at N=16, 12→14 at N=24. The 8 cells fit max(12, 8+N/4, N/2), but this is a 2-constant fit with the 8+N/4 term set essentially by the N=24 point; it is not a validated law. The timing kernels use uniform A, so they do not show whether the A rewrite hazard is ordered correctly at ladder rates. | `p1c_ash_n_result.json`, `p1c_ash_b_result.json` (e.g. N=16 ash: 256 MMAs done at 3142 cy, slope 12.0) |
| latency | Single-MMA completion rises by 4 cy from N=32 up (e.g. 102→106 at N=64; also tf32, f16, e4m3, s8), by 8 at N=24, by 0 at N≤16, and by 2 for nvf4. mxf8 is unchanged (no observed effect). | `p1c_ash_b_result.json`, `p1c_ash_n_result.json`, `p1c_ash_result.json` |

**Incidental finding (now resolved in the record).** Under kind::f8f6f4 SS, the harness "ONE" codes for e2m3, e3m2 and e2m1 give per-MMA products of 8.5 / 40.28125 / 16 instead of 32 (TS: 10 / -6.5 / 4; `p1g_result2.json`). Commit 6452bd15 still had bad≠0 for those cells in `gen/res_fmt_ss.json`. The current record (commit 6cff87ce) adopts exactly these expects (chunk16 container) in `gen/kinds.py`, and the cells now pass with bad 0 (`gen/gate_sw_fmt_py_ss.log`).

**Open items.**
- B300 (sm_103a): no scale or .ASHIFT cell was run.
- .ASHIFT:
  - At TS M=128 with N=8/24/40, it was timed but not checked for semantics.
  - A tiles at a non-zero lane base: NOT-EVALUATED.
  - f16-format A, f8f6f4 formats other than e4m3, and u8: semantics NOT-EVALUATED.
  - .WS TS trap: needs a same-kernel control (bit 74 binary-edited into the known-good mma_hws_ts).
- Block-scaled imm / .ASHIFT with non-uniform scale factors and an SF-region dump: NOT-EVALUATED. Whether these bits touch scale-factor selection is unknown.
- Assembler spellings `UTCOMMA.ASHIFT` (mxf4) and `UTCOMMA.ASHIFT.4X`: NOT-EVALUATED.
- Scale immediate:
  - Sign of a scaled -0, and negative NaN payloads, with AB≠0: NOT-EVALUATED.
  - 2-CTA with tf32 or s≠1, and 2-CTA single-MMA latency: NOT-EVALUATED.
  - Combined with the disable-output-lane UR (bits 48..55) or the idesc max_shift field: NOT-EVALUATED.
  - Whether the .WS trap depends on any idesc field: NOT-EVALUATED. Only the default WS idescs were tried (M=32/64/128, N=64/128/256).
- Cost of the .ASHIFT TMEM rewrite under concurrent LDTM/STTM traffic: NOT-EVALUATED.
