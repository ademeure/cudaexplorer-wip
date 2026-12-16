# tcgen05 shared-memory matrix descriptor (gdesc UR pair): bit table as measured. E0580, B200 sm_100a, CPU re-analysis only

**What was run.** No GPU work was submitted. I copied everything to `/tmp/sem_sdesc/` and pointed `semrun.py` at absolute paths. In that copy, `run_items`, `run_batch`, `cubin` and `get_patched_cubin` are replaced by a stub that raises, and sem3–6 assert their pickle exists before loading it. sem1 and sem2 were never executed: I only read their code and `sem2_result.json`, and rebuilt the sem2 images by exec-ing its test-construction prefix. Running `sem3.py` and `sem4.py` from their pickles reproduces `sem3_result.json` and `sem4_result.json` byte for byte (`sem3_result_rerun.json`, `sem4_result_rerun.json`). The pickles' sha256 values match `gen/LARGE_ARTIFACTS.sha256`.

**Scope of every MMA cell.** All cells are `sem_h_ss` (UTCHMMA kind::f16, bf16, SS), cta_group::1, one MMA, M=128, N=64, K=16, so 32 B of K per row. A is at image offset `a_off`, B at 48 KiB. The descriptor is `gdesc[UDVn]` with `.x` holding bits [0:32) and `.y` holding bits [32:64) (`gen_mma.py` setup_lines). The start field is `((abase+off)>>4)&0x3fff`, from `gen_sem.py`. The swizzle models use image offsets as absolute addresses. That assumes the arena is 1024-B aligned (it is declared `__align__(1024)`), and the base_off=0 absolute-address cells pass, which is consistent with it.

**Law check (sdsim.py).** I wrote a byte-exact CPU model of the descriptor law, `sdsim.fetch`/`predict_bf16`. It recomputes D from the image and the descriptor. It reproduces **64 of 64** descriptor cells (`sd_retro.py` → `sd_retro.json`/`.log`):
- **sem2:** 25 value cells, matching the recorded match flag, bad-element count, and the first 3 values of row 0. sem2 has 4 more cells that trapped. The model contains the trap map as data and does not predict it, so those 4 are not counted as predictions.
- **sem3:** 14 cells, every one 8192/8192 against the full dump.
- **sem4:** 21 cells, every one 8192/8192 against the full dump.

These include every cell whose verdict was "match=False". So all the recorded failures are explained by the law (wrong test data or a deliberately wrong hypothesis), and none of them is a hardware anomaly.

## Bit table (64-bit descriptor, bit 0 = LSB of the low UR)

| bits | field | measured semantics | verdict | evidence |
|---|---|---|---|---|
| [0:14) | start address | Byte address >>4 in the shared window. Starts at +0, +32, +64, +96, +128, +256, +384 and +896 and at 48K+32j all work. | CONFIRMED | all sem2/3/4 cells; sem3 `swz128 K-block 0..3`; sem4 `base_off=* start=+*` |
| [14:16) | (gap) | never set | NOT-EVALUATED | — |
| [16:30) | LBO >>4 | Meaning depends on major-ness and swizzle (see the next table). MMA values tested: 16, 128, 256, 1024, 2048. | CONFIRMED (scoped) | sem2 MN-major cells; sd_retro/sd_rivals |
| [30:32) | (gap) | never set | NOT-EVALUATED | — |
| [32:46) | SBO >>4 | Values tested: 128, 256, 512, 1024, 2048. | CONFIRMED (scoped) | as above |
| [46:48) | "version" | Values 0, 1, 2 and 3 give identical correct D (no swizzle, K-major, LBO 128, SBO 256), so the field is ignored there. | CONFIRMED ignored (that config only) | sem2 `version=0..3`, sem2_result.json |
| 48 | | Setting it to 1 has no effect, giving [46:49)=0b101. | CONFIRMED ignored (no-swizzle config) | sem2 `desc bit48=1` |
| [49:52) | base_offset | Swizzle phase = (addr[9:7] − base_off) mod 8 (the 'sub' law). Tested with 128B swizzle only, values 1, 2, 3, 4 and 7. | CONFIRMED | sem4 `base_off=*` 21/21 dumps; sem3 base_off cells 10/10; sem2 3/3 |
| 52 | lbo_mode | Setting it to 1 has no effect with no swizzle (LBO=128 still a relative stride for both A and B, B at 48K). | CONFIRMED no effect (no-swizzle only) | sem2 `lbo_mode=1` |
| 53, 56, 60 | | Setting any one has no effect. | CONFIRMED ignored (no-swizzle config) | sem2 `desc bit53/56/60=1` |
| 54, 55, 57, 58, 59 | | never set; no multi-bit patterns (e.g. 0xB0) tried | NOT-EVALUATED | — |
| [61:64) | swizzle | 0 = none; 2 = 128B; 4 = 64B; 6 = 32B; 1 → trap `CUDA_ERROR_MISALIGNED_ADDRESS` (716); 3, 5, 7 → trap `CUDA_ERROR_ILLEGAL_INSTRUCTION` (715) | CONFIRMED for each of the 8 values in the tested config | sem2 `swz=0(baseline)/1/2/3/4/5/6/7`, sem2_result.json |

The swz=1 trap (128B with 32B atom) happened with a K-major bf16 layout, LBO=16, SBO=1024, and starts at 0 and 48K (both 1024-aligned). What mode 1 actually requires is unknown. The 3/5/7 traps are clean traps, not hangs (eval_timeout 3 s). On B200 this is evidence for the "trap" side of the prior contradiction #6 (E0038 hang vs wiki103 trap).

## LBO/SBO meaning (core matrix = 8 rows × 16 B; swizzle atom row = S bytes, 8 rows)

| layout | LBO | SBO | verdict / scope | evidence |
|---|---|---|---|---|
| K-major, no swizzle | Stride between 16-B K-chunks (core matrices along K) | Stride between 8-row groups along M/N | CONFIRMED against the swapped-role model, but only at the dense point (128, 256) on MMA. A "fixed dense" model also fits, so non-dense values are NOT-EVALUATED for MMA. sem1 ran (2048,128) and (4096,128) but no output was recorded. On UTCCP the same law is CONFIRMED with non-dense (2048,128): byte 128 lands in lane 8 and byte 2048 in lane 0 col 4. | sem2 `version=*` (Kmaj-swap rival fails 17 cells); `res_cp.json` from `sw_cp.py` |
| K-major, swizzled S∈{128,64,32} | Not used within the tested range: LBO is always 16 and K (32 B) never exceeds an atom row | Stride between 8-row atoms. Only tested at SBO = 8·S, which a dense model also fits. | Layout CONFIRMED; SBO≠8S and LBO role NOT-EVALUATED | sem2 `swz=2/4/6`; sd_rivals.log |
| MN-major, no swizzle | Stride along K between groups of 8 k-rows | Stride along MN between groups of 8 elements (16 B) | CONFIRMED. SBO=2048 is non-dense. Both failing cells are reproduced, which REFUTES "LBO fixed at 128" and the role swap. | sem2 `A MN-major: LBO=K stride,SBO=MN stride` (128,256), `A MN-major: LBO=K 2048,SBO=MN 128` (actually LBO=128, SBO=2048, so the label is misleading), `B MN-major: LBO=K,SBO=MN`; the failing `(256,128)`, `(2048,128)` and B `(256,128)` reproduced with bad counts 8017, 7959 and 8041 |
| MN-major, swizzled 128B (bf16, A only) | Stride between MN atoms (64 elements = 128 B wide) | Stride along K between 8-k-row atoms | CONFIRMED for LBO 2048 / SBO 1024. The swapped (1024, 2048) failure is reproduced (bad 7965); the dense-SBO and LBO-fixed rivals fail. | sem2 `A MN-major swz128: LBO=MN atom,SBO=K`; sd_rivals.log |

The no-swizzle K-major layout is byte-based, independent of element width. With (128,256) the result is exact for tf32, f16, i8 (all 8192/8192), for fp6/fp4 under f8f6f4 using the chunk16 container (16 elements in the first 8 or 12 B of each 16-B chunk, so K=32 still spans 32 B/row), and for mixed A=e4m3, B=e2m1. The e4m3 and e5m2 cells differ only by ≤1.07e-7 relative (rounding, not layout). Evidence: sem3 format cells, sem3_outs.pkl.

## Swizzle function, base_offset, K-advance

- **Swizzle XOR.** physical = a ^ (((a>>7) − base_off) & (S/16−1)) << 4, where a = start + (r//8)·SBO + (r%8)·S + kb is the un-swizzled logical address. The XOR source is address bits [7:10), [7:9) or [7] (CUTLASS Swizzle<3|2|1,4,3>), not the S-byte row index. The row-index rival fails swz=4 (6975 bad) and swz=6 (4022 bad), while the law gives 0. CONFIRMED (sem2 `swz=4/6`, `sd_swzfn.json`).
- **Absolute, not start-relative.** With base_off=0 the phase comes from absolute address bits. At start=+128, the absolute-address-swizzled data match, and the start-relative data fail; the law reproduces that failing dump 8192/8192. CONFIRMED (sem3 `swz128 start=+128 base_off=0 (abs-addr|start-relative swizzle)`).
- **base_offset 'sub'.** The phase is (addr[9:7] − bo) mod 8, regardless of where the start sits:
  - sem4: 'sub' passes 7/7 placements: (start 0, bo 1), (0, 2), (128, 1), (256, 2), (384, 3), (128, 7) and (0, 4).
  - Rivals: 'add' and 'xor' fail 6/7 and 'ignore' fails 7/7. bo=4 cannot tell sub, add and xor apart.
  - Status: CONFIRMED; 'add' and 'xor' are REFUTED.
  - Consequence: base_off = (start>>7)&7 anchors pattern row 0 at the start address. sem4 `base_off=1 start=+128 hyp=sub` is the same placement as sem3's start-relative cell.
  - The B side follows the same law. The sem2/sem3 base_off cells also gave B base_off=bo, and the law reproduces their B-side misreads exactly. This confound is why those cells "failed", not a law violation.
- **K-block advance inside a 128B atom.** Add the un-swizzled K byte offset to the start address (start += 32·j for bf16 K=16, applied to both A and B), keep base_off=0, and the hardware applies the XOR afterwards. CONFIRMED for j=0..3 (sem3 `swz128 K-block 0..3: start +0/32/64/96 B`, each 8192/8192). The failing sem2 `swz128 start+32B (K block 2)` was a test-construction bug: the data was placed at +32 after swizzling. The law reproduces its 7968 bad elements and its [0,0,0] row-0 values.

## Prior claims reconciled

- The R1 table in prior/digest.md says [46:49) "must be 0b001" and [53:61) "must be 0xB0". Both are **REFUTED as requirements** on B200 in the tested config: version=0 works, bit48 is ignored, and bits 53–60 can be 0 or have single bits set.
- Every earlier record used the descriptor (LBO 128, SBO 256, bits 46–48 = 0). That descriptor is now validated with random data (digest gap §5, "descriptor field semantics").
