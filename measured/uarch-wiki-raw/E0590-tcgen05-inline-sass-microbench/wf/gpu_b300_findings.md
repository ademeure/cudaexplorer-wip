## x_b300: tcgen05 on B300 (sm_103a). K=96 FP4 MMAs, plus a B300 vs B200 validation sample

**Silicon.** "NVIDIA B300 SXM6 AC" (cc 10.3, sm_103a, 148 SMs, NVML SM clock 2032 MHz) and B200 controls ("NVIDIA B200", sm_100a, 1965 MHz). Both come from the `gpu` field of `raw_val_{B300,B200}_0.json`.

**Run.** 2026-10-12, 13:56–14:55 UTC.

**Paths.** All files are relative to `$SP/tc5/x_b300/`. The full write-up, with every table, is `FINDINGS.md`. All cycle counts are SM cycles (CS2R SR_CLOCKLO). Each MMA cell runs on 148 SMs, and `cy_min` equals `cy_max` in every cell. Per-rung ladder data is stored in every `res_*.json`.

**KernelScope artifacts created:**
- `tc5x_b300_1`: ptxas donor
- `tc5x_b300_2`: timing harness
- `tc5x_b300_3`: R2UR forwarding
- `tc5x_b300_4`: TMEM
- `tc5x_b300_5`: tcgen05.cp donor
- `tc5x_b300_6`: UTCCP
- `tc5x_b300_7` and `tc5x_b300_10`: semantics
- `tc5x_b300_8`: collector and multi-issuer
- `tc5x_b300_9`: TS-scaled UTCQMMA
- `tc5x_b300_11`: cta_group::2
- `tc5x_b300_12`: LDTM-poll latency

### 0. SASS for sm_103a: no dedicated K=96 form

These results come from donor `donor/d103.cu` (`tc5x_b300_1`, 19 kernels). The earlier donor103 build had failed only on KernelScope capacity; this retry built the first time.

| PTX | sm_103a SASS (`donor/d103_dis.txt`) | word (`donor/mma_words.json`) |
|---|---|---|
| mxf4.block_scale, mxf4nvf4.block32, scale_vec::2X | `UTCOMMA` (b63=1, b62=1) | `0041e20008000006c010040e0c0075ea` |
| mxf4nvf4.block16, scale_vec::4X | `UTCOMMA.BLOCK16` (b62=0; this is sm_100a `.4X`) | `0041e200080000068010040e0c0075ea` |
| same PTX with constant idesc 0x88100480 (k_size bit 31 = K=96) | `UMOV UR11, 0x88100480` followed by the same `UTCOMMA.BLOCK16` | `…0480100a0e0c0075ea`: only the UR numbers differ |

- **K=96 is selected only by runtime idesc bit 31.** The instruction word itself is unchanged.
- The TS block-scaled A operand is printed as one UR (`UTCOMMA tmem[UR9], …`) with form code 4.

**Field map.** All 19 sm_103a MMA words decode with the E0580 sm_100a field map (`donor/fieldcheck.json`). That covers:
- opcode, form 2/4/6/7, guard;
- A, B, idesc, scale and D UR fields;
- kind [72:74), b62/b63, and .WS (bit 83).

**Bit flips on the sm_103a cubin** (`donor/flips/omma_blk16.txt`, `donor/flips/hmma.txt`, compared against E0580 `encoding/utcomma4x.txt` and `flip_utchmma.json`). Results are identical to sm_100a except:
- Bit 72 on UTCHMMA decodes as ILLEGAL. On sm_100a it decodes as UTCIMMA, so the I kind is gone on sm_103a.
- Bit 11 (form 6) decodes as `UTCQMMA … tmem[…]`. On sm_100a it is ILLEGAL.

**`crossval_asm` (sm_103a assembler)** (`donor/crossval_asm.json`): 2117 of 2118 instructions match bit-exactly.
- The only mismatch is the TS block-scaled `UTCQMMA` (mxf8 TS): kind bits [72:74) are emitted as 00 instead of 11.
- tcgen05.cp: 976 of 976 match bit-exactly (`donor/crossval_asm_cp.json`). The prior note about a "UTCCP.T.S mis-assembly" is not reproduced.

### 1. K=96 on B300 vs B200: legality and value

| cell | B300 | B200 |
|---|---|---|
| nvf4 / mxf4 SS M128 N64 with bit 31 | 72 cy, D = **96**/MMA, bad 0 (`res_k96probe_B300.json`) | 48 cy, D = 64/MMA: the bit is ignored (`res_k96probe_B200.json`) |
| bit 31 on mxf8f6f4, dense f8f6f4 e2m1, bf16 | no-op, 32 / 16 / 16 per MMA (`res_extra_B300.json`) | — |
| block-scaled M=64, K=64 or K=96 | CUDA_ERROR_ILLEGAL_INSTRUCTION (715) (`res_extra_B300.json`) | — |
| sparse (idesc bit 2) + bit 31, SS/TS | **715** (`res_sp103_B300.json`) | runs as sparse K=64 (`res_sp103_B200.json`) |
| sparse FP4 K=64 SS / TS | 64 / 32 cy, single 136 / 104 | identical |

### 2. K=96 throughput, M=128

Sources: `res_k96_B300.json`, `res_k64_B300.json`, `k96_table.md`, `k96_analysis.json`.

| N | SS nvf4 K96 | SS mxf4 K96 | SS K64 (B300 = B200) | TS nvf4 K96 | TS mxf4 K96 | TS K64 |
|---|---|---|---|---|---|---|
| 8 | 59 | 55 | 39 | 18 | 14 | 12 |
| 16 | 59 | 55 | 39 | 18 | 14 | 12 |
| 32 | 60 | 60 | 40 | 18 | 16 | 16 |
| 64 | 72 | 72 | 48 | 32 | 32 | 32 |
| 128 | 96 | 96 | 64 | 64 | 64 | 64 |
| 192 | 120 | 120 | 96 | 96 | 96 | 96 |
| 256 | 144 | 144 | 128 | 128 | 128 | 128 |

**Law: `cy = max(F, smem_bytes/128, N/2)`.** Here smem_bytes = (SS ? M·K/2 : 0) + N·K/2.
- It holds in **117/117 cells** (40 K=96 B300 + 40 K=64 B300 + 37 K=64 B200), with no misses (`k96_analysis.json`).
- The floors F are fitted: K=96 SS 59/55, TS 18/14; K=64 SS 39, TS 12.

**Falsification test.** With `.A_REUSE.A_KEEP` the A term should drop out. The prediction of N/2 (16/32/64/128) was confirmed in **32/32 cells** (`res_mm2_coll103.json`, `coll103_model.json`).

**MAC rate:**
- TS at N ≥ 48, SS with A reuse, and cta_group::2 M=256 (TS at N ≥ 64, SS at N ≥ 192) reach **24576 MAC/cy/SM, which is 1.5× K=64**.
- Plain 1-CTA SS gets only 1.0× (N ≤ 128), 1.2× (N=192) and 1.33× (N=256).
- K=96 cta_group::2 at M=128 traps with **715** at every N tested (`res_cg2_103_iso.json`).
- cta_group::2 M=256 SS K=96 costs 59/65/71/78/96/128 (nvf4) at N=32…256. The 1-CTA law predicts an intercept of 48, but the measured intercept is 53, so the law is REFUTED as exact for cg2 (`cg2_table.md`).
- With 1, 2 or 4 issuing warps the per-SM cost is identical. A_KEEP's benefit is lost with ≥ 2 issuers (32 → 72 cy at K=96 N=64) (`res_mm2_multi103_vals.json`).

### 3. K=96 latency and semantics

**Single-MMA latency** (issue → commit → mbarrier):
- SS: K=96 is **120 + N/2**, vs 102 + N/2 at K=64 (+18 cy, constant in N). nvf4 is 124 + N/2 at N ≥ 192.
- TS: +2 (mxf4) or +6 (nvf4) over K=64 (`k96_analysis.json` `single_minus_halfN`).

**Value probes** (`res_k96v_B300.json`):
- Setting B = 2.0 gives 192 per MMA; scales = 2.0 gives 384.
- SF byte-lane histograms: mxf4 K=96 uses bytes 0, 1 and 2; nvf4 K=96 uses (2, 2, 1, 1).
- An SF address at an odd column fails with **CUDA_ERROR_MISALIGNED_ADDRESS (716)**.

**Non-uniform semantics** (`sem103/exp_k96sem*_result.json`):
- K=96 consumes the first 48 B of each K-major row. TS A occupies 12 contiguous TMEM columns (K=64: 8).
- mxf4: block 2 uses byte 2 of the same scale word.
- nvf4: blocks 4–5 use bytes 0–1 of column O+g, where O = 4·⌈G/4⌉. O was measured as 4 for SFA (M=128) and as 4/4/8/8 for SFB at N = 64/128/192/256.

### 4. B300 vs B200 validation sample (same harness; `compare_b300_b200.json`)

| category | fields equal |
|---|---|
| MMA SS bf16 N16/64/256, e4m3 N64/256, nvf4 and mxf4 K=64 N64/256, TS bf16 N64, WS bf16 M64 N128: cy, single, icpt, rungs (`res_val_*.json`) | 99/99 |
| FP4 K=64 ladder vs E0580 `gen/res_fmt_{ss,ts}.json` | 180/180 |
| UTCCP 128x256b (64 cy, single 112) and 128x128b (32 / 77), including placement (`res_cp_*.json`) | 12/12 |
| R2UR→UTCHMMA 6, UIADD3 2, UMOV 1 (`rl_hmma_*.json`; pinned distances verified in both cubins, `chk_rl_dist.py`) | 66/66 |
| TMEM 32x32b x1/x32, 4/8/16 warps (`res_tm_*.json`; x32 LD latency 34, 1024 B/cy/SM) | 19/24 (5 misses, all 16-warp cells, ≤ 2 cy) |
| cta_group::2 K=64 vs E0580 `gen/res_cg2.json` | 15/15 |
| LDTM-poll first_visible / commit_wait (`res_mm2_lat103.json`) | 12/12 |

FP4 K=64 single-MMA latency is **not** lower on B300: 134 cy at N=64 and 230 cy at N=256 on both GPUs.

### 5. Toolchain hazard

Inline-SASS TS block-scaled `UTCQMMA` (mxf8 TS) on sm_103a is assembled with kind bits 00. On silicon it gives **CUDA_ERROR_ILLEGAL_INSTRUCTION (715)**. After patching bits 72–73 to 11 it runs correctly: 32 / 128 cy at N=64 / 256, single 104 / 202, equal to B200 (`res_qsts_asis.json`, `res_qsts_fixed.json`, `qsts_edits.json`).

Two other harness notes:
- The binder refuses `tmem[UV2]` for that operand and needs a UDV pair.
- The KernelScope scheduler refuses R2UR→UTCHMMA stalls shorter than 13 cy. Silicon needs only 6, so `force` is required.