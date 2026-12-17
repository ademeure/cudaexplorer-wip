# tcgen05 shared-memory matrix descriptor (gdesc UR pair): bit table as measured. E0580, B200 sm_100a, CPU re-analysis only

**What was run.** No GPU work was submitted. Everything was copied to `/tmp/sem_sdesc/`, with `semrun.py` pointed at absolute paths. In that copy:
- `run_items`, `run_batch`, `cubin` and `get_patched_cubin` raise.
- `sem_item` uses a placeholder cubin.
- sem3–6 assert that their pickle exists before loading it.

sem1 and sem2 were never executed. Their code and `sem2_result.json` were read, and the sem2 images were rebuilt by exec-ing sem2.py's test-construction prefix.

Running `sem3.py` and `sem4.py` from their pickles reproduces `sem3_result.json` and `sem4_result.json` byte for byte. The pickles' sha256 values match `gen/LARGE_ARTIFACTS.sha256`.

An independent verifier copy re-derives every number below with its own model: `/tmp/sem_sdesc_v/`, files `v_model.py`, `v_retro.py` → `v_retro.log`/`.json`, and `v_extra.py` → `v_extra.log`.

**Scope of every descriptor cell.** All descriptor cells have the same configuration:
- `sem_h_ss` (UTCHMMA kind::f16, bf16, SS), cta_group::1, one MMA.
- M=128, N=64, K=16, so 32 B of K per row.
- A at image offset `a_off`; B at 48 KiB, or 48K+32j in the sem3 K-block cells.

The descriptor is `gdesc[UDVn]`, with `.x` holding bits [0:32) and `.y` holding bits [32:64) (`gen_mma.py` setup_lines). The start field is `((abase+off)>>4)&0x3fff`, from `gen_sem.py`.

The swizzle models use image offsets as absolute addresses. That assumes the arena is 1024-B aligned. It is declared `__align__(1024)`, and the absolute-address cells with base_off=0 pass. abase itself is not recorded, so "absolute" cannot be told apart from "relative to a 1024-aligned arena base".

The element-width cells (sem3) are different: they use q_ss (f8f6f4), i_ss (i8) and h_ss (f16/tf32), all with the default descriptor (LBO 128, SBO 256, version=1, no swizzle).

**Law check.** A byte-exact CPU model of the descriptor law recomputes D from the image and the descriptor (`sdsim.py`; independently `v_model.py`). It reproduces **all 60 value cells**. The 4 sem2 trap cells are encoded in the model as data, not predicted.
- **sem2:** 25 value cells. Each matches the recorded match flag, the bad-element count, and the first 3 values of row 0. sem2 has no dump, so its failing cells are checked only on those numbers.
- **sem3:** 14 cells, each 8192/8192 against the full dump.
- **sem4:** 21 cells, each 8192/8192 against the full dump.

These include every descriptor cell whose verdict was match=False: 8 in sem2, 9 in sem3 and 12 in sem4. Every recorded failure is explained by the law, either as wrong test data or as a deliberately wrong hypothesis. None is a hardware anomaly.

## Bit table (64-bit descriptor, bit 0 = LSB of the low UR)

| bits | field | measured semantics | verdict | evidence |
|---|---|---|---|---|
| [0:14) | start address | Byte address >>4 in the shared window. Cells matching the reference exist at +0, +32, +64, +96, +128, +256, +384 and 48K+32j. +896 is honored only by retrodiction: the sem3 +896 dumps are 8192/8192 under the law, but every +896 cell failed because B carried base_off=7. Image offsets exercise field bits 1–5 and 10–11 only. Bit 0 (16-B granularity) is never exercised. | CONFIRMED (field bits 1–5, 10–11) | sem2/3/4 cells; sem3 `swz128 K-block 0..3`; sem4 `base_off=* start=+*`; v_extra.log §4 |
| [14:16) | (gap) | never set | NOT-EVALUATED | — |
| [16:30) | LBO >>4 | Meaning depends on major-ness and swizzle (next table). Values with an observable effect: 128, 256, 1024 and 2048 (field bits 3, 4, 6, 7). LBO=16 appears only in swizzled K-major cells, where LBO is unused. | CONFIRMED (scoped) | sem2 MN-major cells; v_retro.log |
| [30:32) | (gap) | never set | NOT-EVALUATED | — |
| [32:46) | SBO >>4 | Values tested: 128, 256, 512, 1024 and 2048 (field bits 3–7). | CONFIRMED (scoped) | as above |
| [46:48) | "version" | Values 0, 1, 2 and 3 give identical correct D (no swizzle, K-major, LBO 128, SBO 256). | CONFIRMED: no effect on D in that config only | sem2 `version=0..3`, sem2_result.json |
| 48 | | Setting it to 1 (on top of version=1, giving [46:49)=0b101) has no effect. | CONFIRMED: no effect on D (no-swizzle config) | sem2 `desc bit48=1` |
| [49:52) | base_offset | Swizzle phase = (addr[9:7] − base_off) mod 8 (the 'sub' law). Tested only with 128B swizzle and values 1, 2, 3, 4 and 7. | CONFIRMED (128B only) | sem4 `base_off=*` 21/21 dumps; sem3 base_off cells 10/10; sem2 3/3 (bad count + row 0) |
| 52 | lbo_mode | Setting it to 1 leaves D unchanged with no swizzle at LBO 128 / SBO 256 (A at 0, B at 48K). This rules out reading LBO=128 as an absolute address for B. It cannot tell "relative stride" from "LBO ignored", because (128,256) is the dense point. | CONFIRMED: no effect on D (no-swizzle, dense point only) | sem2 `lbo_mode=1` |
| 53, 56, 60 | | Setting any one (on top of version=1) has no effect. | CONFIRMED: no effect on D (no-swizzle config) | sem2 `desc bit53/56/60=1` |
| 54, 55, 57, 58, 59 | | Never set. No multi-bit pattern (e.g. 0xB0) was tried. | NOT-EVALUATED | — |
| [61:64) | swizzle | 0 = none; 2 = 128B; 4 = 64B; 6 = 32B. 1 traps with `CUDA_ERROR_MISALIGNED_ADDRESS` (716). 3, 5 and 7 trap with `CUDA_ERROR_ILLEGAL_INSTRUCTION` (715). | CONFIRMED for each of the 8 values in the tested config | sem2 `swz=0(baseline)/1/2/3/4/5/6/7`, sem2_result.json |

**What "no effect" means for the version/reserved/lbo_mode rows.** In those cells A and B carried the same modified descriptor. A field effect that permuted K-chunks identically on both operands would leave D unchanged. (For the same reason, the base_off 'xor' rival predicts that sem2 `base_off=1` passes.) So these rows establish "no effect on D", not "ignored by hardware".

**Traps.** The swz=1 trap (128B with 32B atom) was hit with a K-major bf16 layout, LBO=16, SBO=1024, bit 52=0, and starts at 0 and 48K (both 1024-aligned). What mode 1 actually requires is unknown.

The 3/5/7 traps are clean: error 715 was returned within the 3-s eval_timeout, so they are not hangs. The MMA is hand-written SASS, so no compiler guardrail produced the trap. This is evidence for the "trap" side of digest contradiction #6, but only for invalid smem-descriptor swizzle values. E0038's hang concerned an idesc (M64 N8), which the E0580 README separately reports as legal.

## LBO/SBO meaning (core matrix = 8 rows × 16 B; swizzle atom row = S bytes, 8 rows)

| layout | LBO | SBO | verdict / scope | evidence |
|---|---|---|---|---|
| K-major, no swizzle | Stride between 16-B K-chunks (core matrices along K) | Stride between 8-row groups along M/N | CONFIRMED on MMA against the swapped-role model, but only at the dense point (128, 256). A model with LBO/SBO hard-wired to 128/256 also fits all 29 sem2 cells, so the use of other values is NOT-EVALUATED on MMA. sem1.py defines (2048,128)/(4096,128) cells, but no sem1 output exists. On UTCCP 128x256b the same roles are CONFIRMED with the non-default ordering (2048,128): byte 128 lands in lane 8 col 0, and byte 2048 in lane 0 col 4. | sem2 baseline cells (swapped rival misses 17); v_retro.log; `res_cp.json` from `sw_cp.py` |
| K-major, swizzled S∈{128,64,32} | Not used in the tested range: LBO is always 16 and K (32 B) never exceeds an atom row | Stride between 8-row atoms. Only tested at SBO = 8·S, which a dense model also fits. | Layout CONFIRMED; SBO≠8S and the LBO role NOT-EVALUATED | sem2 `swz=2/4/6`; sem3/4 (SBO 1024); sd_rivals.log |
| MN-major, no swizzle | Stride along K between groups of 8 k-rows | Stride along MN between groups of 8 elements (16 B) | CONFIRMED. SBO is used at the non-dense value 2048: that cell passes, while an SBO-dense rival predicts 7484 bad. Every passing cell has LBO=128, so the evidence that LBO is used comes from the three failing cells. The law reproduces their bad counts and row-0 values. "LBO fixed 128" predicts 7551/7480/7032 bad with correct row-0 values, and the role swap predicts that they pass; both are REFUTED. This rests on sem2's bad-count/row-0 record (no dump). | sem2 `A MN-major: LBO=K stride,SBO=MN stride` (128,256); `A MN-major: LBO=K 2048,SBO=MN 128` (actually LBO=128, SBO=2048: the label is misleading); `B MN-major: LBO=K,SBO=MN`. Failing (256,128), (2048,128) and B (256,128) reproduced with bad 8017/7959/8041 and row-0 [17,-2,-3]/[17,-2,-3]/[8,-5,9] |
| MN-major, swizzled 128B (bf16, A only) | Stride between MN atoms (64 elements = 128 B wide) | Stride along K between 8-k-row atoms | CONFIRMED at the dense point (2048, 1024). The swapped (1024, 2048) failure is reproduced: 7965 bad, row-0 [-11,22,9]. The SBO-dense rival (4027 bad) and an LBO-dense rival (7919 bad) both fail, so both strides are used. | sem2 `A MN-major swz128: LBO=MN atom,SBO=K`; sd_rivals.log; v_retro.log |

**Element width.** The no-swizzle K-major byte layout at (128,256) gives the same result regardless of element width (descriptor version=1).
- **Exact (8192/8192):** tf32; f16 with f32 accumulate; the five i8 cells (s8/u8 combinations and saturate); fp6/fp4 under f8f6f4 in the chunk16 container (16 elements in the first 8 or 12 B of each 16-B chunk, so K=32 still spans 32 B per row); and mixed A=e4m3, B=e2m1.
- **e4m3 and e5m2 'byte' cells:** 7511/8192 and 8173/8192 exact. Their maximum relative error is 1.07e-7 and 7.95e-8 (≤0.94 f32 ulp), so the differences are rounding, not layout.
- **Failing containers:** fp6/fp4 in 'byte' and 'byte_hi' fail (≥8163 bad).
- **f16 accumulate:** the f16-accumulate (cfmt0) cell fails its packed-pair check. It uses the same operand images as the passing f32-accumulate cell, so this is a D-format question.

Evidence: sem3 format cells, sem3_outs.pkl, v_extra.log §3.

## Swizzle function, base_offset, K-advance

- **Swizzle XOR (K-major).** physical = a ^ ((((a>>7) − base_off) & (S/16−1)) << 4), where a = start + (r//8)·SBO + (r%8)·S + kb is the un-swizzled logical address.
  - The XOR source is address bits [7:10), [7:9) or [7] (CUTLASS Swizzle<3|2|1,4,3>), not the S-byte row index. The row-index rival fails swz=4 (6975 bad) and swz=6 (4022 bad), while the law gives 0. CONFIRMED (sem2 `swz=4/6`, `sd_swzfn.json`, v_retro.log).
  - The base_off term is tested only at S=128. For 64B and 32B only 1024-aligned starts were tested.
- **Absolute, not start-relative (128B).** With base_off=0 the phase comes from absolute address bits. At start=+128, the data swizzled on absolute addresses match and the start-relative data fail (8018 bad). The law reproduces both dumps 8192/8192, and a start-relative rival gets 174/8192 on the absolute cell. CONFIRMED (sem3 `swz128 start=+128 base_off=0 (abs-addr|start-relative swizzle)`). Not tested for 64B or 32B.
- **base_offset 'sub'.** The phase is (addr[9:7] − bo) mod 8, regardless of where the start sits.
  - sem4: 'sub' passes 7/7 placements: (start 0, bo 1), (0, 2), (128, 1), (256, 2), (384, 3), (128, 7) and (0, 4).
  - Rivals by placement: 'add' and 'xor' fail 6/7, and 'ignore' fails 7/7. bo=4 cannot tell sub, add and xor apart.
  - Rivals by full-dump retrodiction: add, xor and ignore each miss 18 of the 21 sem4 cells. 'ignore' reproduces three all-zero 'hyp=add' dumps, which carry no information.
  - Status: CONFIRMED; 'add', 'xor' and 'ignore' are REFUTED. Only 128B swizzle and bo ∈ {1,2,3,4,7} were tested.
  - Consequence: base_off = (start>>7)&7 anchors pattern row 0 at the start address. sem4's 'sub' placement at (+128·k, bo=k) is identical to sem3's start-relative placement, checked for k = 1, 2, 3, 7.
- **B operand.** B follows the same law. In the four sem3 start-relative cells with base_off=k, A is read correctly and the whole failure comes from B (B data swizzled on absolute bits, B descriptor carrying base_off=k). With B's base_off forced to 0, the law predicts 0 bad for all four.
  - The other base_off failures, sem2 bo=1/2/7 and sem3 absolute-address bo=1/2/3/7, would fail even without the B confound. Their A data were swizzled on absolute bits while A carried base_off≠0 (7968–8022 bad with B.bo=0).
  - The law reproduces all 11 failures: the sem3 dumps 8192/8192, and sem2's bad counts 5978/7968/5975 with their row-0 values. Evidence: v_extra.log §1.
- **K-block advance inside a 128B atom.** Add the un-swizzled K byte offset to the start address of both A and B (start += 32·j for bf16 K=16) and keep base_off=0; the hardware applies the XOR afterwards.
  - CONFIRMED for j=0..3: sem3 `swz128 K-block 0..3: start +0/32/64/96 B`, each 8192/8192.
  - The rival "swizzle the atom base, then add the offset" gets 2162/2171/658 of 8192 for j=1/2/3.
  - The failing sem2 `swz128 start+32B (K block 2)` was a test-construction bug: its data were placed at +32 after swizzling. The law reproduces its 7968 bad elements and its [0,0,0] row-0 values.
  - Tested with 128B only.

## Prior claims reconciled

- The R1 table in prior/digest.md (line 975) says [46:49) "must be 0b001" and [53:61) "must be 0xB0". Both are **REFUTED as requirements** on B200 in the tested config:
  - version=0 works;
  - bit48 has no effect;
  - bits 53–60 work when all 0 or with single bits set.
- Every earlier record used the same descriptor: LBO 128, SBO 256, bits 46–48 = 0 (digest line 976). That descriptor is now validated with random data for **bf16 kind::f16 M128 N64 SS** (sem2 `version=0`). This partly closes digest gap §5, "descriptor field semantics". The other kinds were checked only with version=1.

## NOT-EVALUATED

- **Start field:** bit 0 (16-B granularity; no start at an odd multiple of 16 B). Field bits 6–9 and 12–13 are exercised only through the unrecorded abase.
- **LBO/SBO values:**
  - LBO/SBO above 2048 B on MMA.
  - Non-default K-major no-swizzle LBO/SBO on MMA (sem1 has no output).
  - SBO≠8·S for swizzled K-major.
  - LBO in swizzled K-major when K exceeds an atom row.
- **base_off:**
  - Values 5 and 6.
  - base_off with 64B or 32B swizzle, or with no swizzle.
- **Fixed/reserved bits:**
  - version, bit 48, bits 53–60 and lbo_mode under any swizzle or with MN-major.
  - Bits 54/55/57/58/59.
  - The combined 0b001 + 0xB0 pattern.
- **swz=1 (128B, 32B atom):** what makes it legal, and its interaction with lbo_mode.
- **64B/32B swizzle:**
  - Absolute vs start-relative phase.
  - K-block advance.
  - MN-major layouts.
- **MN-major swizzled B operand.**
- **Other configurations:** every descriptor variant was tested only for bf16 kind::f16 SS cta_group::1 M128 N64 with a single MMA. Not tested: other kinds, M=64/256, cta_group::2, and the B operand of TS or .ws forms.
