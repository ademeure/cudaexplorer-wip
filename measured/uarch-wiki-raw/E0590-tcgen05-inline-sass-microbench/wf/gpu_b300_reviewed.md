## x_b300: tcgen05 on B300 (sm_103a). K=96 FP4 MMAs, plus a B300 vs B200 validation sample

**Silicon.** "NVIDIA B300 SXM6 AC" (cc 10.3, sm_103a, 148 SMs, NVML SM clock 2032 MHz, sampled after each batch), with B200 controls ("NVIDIA B200", sm_100a, 1965 MHz).

**Run.** 2026-10-12, 13:56–14:44 UTC. GPU batches ran 14:03–14:43.

**Paths.** All files are under `$SP/tc5/x_b300/`. Cycle counts are SM cycles (CS2R SR_CLOCKLO). Every MMA cell ran on 148 SMs (74 clusters for cta_group::2), with cy_min == cy_max in every cell.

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

### 0. SASS on sm_103a: K=96 uses the ordinary UTCOMMA forms (donor `donor/d103.cu`, 19 kernels)

| PTX | sm_103a SASS | word |
|---|---|---|
| mxf4.block_scale, mxf4nvf4.block32, scale_vec::2X | `UTCOMMA` (b63=1, b62=1) | `0041e20008000006c010040e0c0075ea` |
| mxf4nvf4.block16, scale_vec::4X | `UTCOMMA.BLOCK16` (b62=0) | `0041e200080000068010040e0c0075ea` |
| same PTX with constant idesc 0x88100480 (bit 31) | `UMOV URx, 0x88100480` followed by the same UTCOMMA(.BLOCK16) | only the D and idesc UR fields differ |

- K=96 is selected by runtime idesc bit 31 on the ordinary instruction. Only the plain block_scale PTX spelling with a constant idesc was compiled, so a separate K=96 PTX/SASS form is ruled out only for that spelling.
- TS block-scaled A is printed as one UR, with form code 4.

**Field map.** All 19 sm_103a MMA words decode consistently with the sm_100a field map (`donor/fieldcheck.json`). The guard (always PT) and the accumulate predicate are not varied in these words.

**Bit flips (decoder only).** 27 bits were flipped on 2 base words (`donor/flips/*`). Results match sm_100a except:
- Bit 72 on UTCHMMA decodes as ILLEGAL; sm_100a decodes it as UTCIMMA. So the sm_103a disassembler has no UTCIMMA; silicon was not tested.
- Bit 11 (form 6) decodes as `UTCQMMA …`; on sm_100a it is ILLEGAL.

**crossval_asm (KernelScope sass-isa assembler, sm_103a schema).**
- MMA donor: 2117/2118 bit-exact. The only mismatch is the TS block-scaled UTCQMMA (mxf8 TS), where kind bits [72:74) come out 00 instead of 11.
- cp donor: 976/976 bit-exact. That set contains 8 UTCCP instructions, one per shape. The earlier "UTCCP.T.S mis-assembly" note is not reproduced.

### 1. K=96 legality and value

| cell | B300 | B200 |
|---|---|---|
| nvf4/mxf4 SS M128 N64 with bit 31 | 72 cy, D = 96/MMA, bad 0. With expect 64: bad 37888, so the gate can fail | 48 cy, D = 64/MMA (bit ignored) |
| bit 31 on mxf8f6f4 / dense f8f6f4 e2m1 / bf16 | no-op: 32/16/16 per MMA, 48 cy | — |
| block-scaled M=64 (SS N=64), K=64 or K=96 | 715 | — |
| sparse (idesc bit 2) + bit 31, SS/TS, M128 N64 | 715 | runs as sparse K=64 |
| sparse FP4 K=64 SS / TS | 64 / 32 cy, single 136 / 104 | identical |

The sparse probes used one config, with metadata on the same TMEM columns as SFA (col 256). "K=96 and sparsity are exclusive" is inferred from that one config.

### 2. K=96 throughput, M=128

Sources: `res_k96_B300.json`, `res_k64_B300.json`. Every cell was re-derived from the raw words.

| N | SS nvf4 K96 | SS mxf4 K96 | SS K64 | TS nvf4 K96 | TS mxf4 K96 | TS K64 |
|---|---|---|---|---|---|---|
| 8 | 59 | 55 | 39 | 18 | 14 | 12 |
| 16 | 59 | 55 | 39 | 18 | 14 | 12 |
| 32 | 60 | 60 | 40 | 18 | 16 | 16 |
| 64 | 72 | 72 | 48 | 32 | 32 | 32 |
| 128 | 96 | 96 | 64 | 64 | 64 | 64 |
| 192 | 120 | 120 | 96 | 96 | 96 | 96 |
| 256 | 144 | 144 | 128 | 128 | 128 | 128 |

**Law: `cy = max(F, smem_bytes/128, N/2)`**, with smem_bytes = (SS ? M·K/2 : 0) + N·K/2. It fits 117/117 cells (40 K=96 B300, 40 K=64 B300, 37 K=64 B200 from E0580).
- 29 of those cells sit on floors. The K=96 floors (SS 59/55, TS 18/14) were fitted from 12 of the K=96 cells.
- With no free parameter, the law predicts 28/28 K=96 cells exactly.

**A_KEEP test (`res_mm2_coll103.json`).**
- With `.A_REUSE.A_KEEP`, SS K=64 and K=96 both cost N/2 (16/32/64/128). Plain SS costs 40/48/64/128 (K=64) and 60/72/96/144 (K=96). All 32 cells are exact, with values 1441·K.
- This confirms that the A-operand read causes the SS K=96 penalty. It assumes an A_KEEP floor of 16 or less, and it does not test the B-term coefficient.
- Caveat for all K=96 timings: the descriptors use LBO=128 / SBO=256, so at K=96 (3 K-chunks) adjacent 8-row core matrices alias. A non-aliased K=96 layout was not timed.

**MAC rate.**
- These reach 24576 MAC/cy/SM, 1.5× K=64: TS at N ≥ 48 (mxf4 also at N=32), SS with A_KEEP at N ≥ 32, and cta_group::2 M=256 (TS at N ≥ 64, SS at N ≥ 192).
- Plain 1-CTA SS gets 1.0× at N=32–128, 0.99–1.06× at N ≤ 24, 1.2× at N=192 and 1.33× at N=256.

**cta_group::2.**
- K=96 SS at M=128 traps with 715 at N=64/128/256 for both kinds. TS at M=128 was not tested.
- M=256 SS K=96 costs 59/65/71/78/96/128 (nvf4) and 57/63/69/76/96/128 (mxf4) at N=32/64/96/128/192/256.
- The intercept is 53 (nvf4) or 51 (mxf4), against 48 predicted by the per-CTA smem law. So the law is REFUTED as exact for cta_group::2.
- The value check covers TMEM lane 0, columns 0 and N−1, of cluster 0 only.

**Multiple issuers.**
- With 1, 2 or 4 issuing warps the per-SM cost is identical. A_KEEP's benefit is lost with ≥ 2 issuers (32 → 72 cy at K=96 N=64).
- The value dump reads only issuer 0's D, at its 4 lane quadrants. The D of issuers 1–3 was never checked.

### 3. K=96 latency and semantics

**Single-MMA latency** (issue → commit → mbarrier, including loop and poll overhead; relative measure):
- SS: K=96 is 120 + N/2, vs 102 + N/2 at K=64. That is +18 at every N for mxf4. For nvf4 it is +18 at N ≤ 128 and +22 at N = 192/256.
- TS nvf4 minus K=64: +1 (N=8), +9 (N=16), +6 (N=24–128), +8 (N=192/256).
- TS mxf4 minus K=64: 0 (N=8), +1 (N=16), +2 (N ≥ 24).

**Value probes (`res_k96v_B300.json`):**
- B = 2.0 gives 192 per MMA; scales = 2.0 gives 384.
- SF byte-lane histograms: mxf4 K=96 uses bytes 0, 1, 2; nvf4 K=96 uses (2, 2, 1, 1).
- An SF TMEM address at column 383 fails with 716, for both kinds and both K. No other unaligned column was tried, so the alignment rule is unknown.

**Non-uniform semantics (`sem103/exp_k96sem*_result.json`, re-decoded from raw):**
- K=96 consumes the first 48 B of each K-major row of A and B. TS A occupies 12 contiguous TMEM columns (K=64: 8).
- mxf4: block 2 uses byte 2 of the same scale word.
- nvf4: blocks 4–5 use bytes 0–1 of column O + g. O = 4 for SFA (M=128) and 4/4/8/8 for SFB at N = 64/128/192/256. This is consistent with O = 4·⌈G/4⌉.
- O is determined exactly for SFA (O=4) and for SFB at N=256 (O=8), because the 1.0-only SF regions bound it. At N=192 it is known only mod 16 (8, 24, ...).

### 4. B300 vs B200 validation sample

| category | result |
|---|---|
| MMA SS bf16 N16/64/256, e4m3 N64/256, nvf4/mxf4 K=64 N64/256, TS bf16 N64, WS bf16 M64 N128, same day | all 11 cells identical in cy, single, icpt and rungs (99/99 fields, including redundant ones) |
| FP4 K=64 ladder vs E0580 B200 (`gen/res_fmt_{ss,ts}.json`, earlier run) | 180/180 |
| UTCCP 128x256b (64 cy, single 112) and 128x128b (32 / 77), including placement, same day | 12/12 (all 15 stored fields identical) |
| R2UR→UTCHMMA 6, UIADD3 2, UMOV 1, same day | 66/66. Pinned stall sums verified; the forced build also changed wait masks on ≥ 8 consumers, which was not audited |
| TMEM 32x32b x1/x32 at 4/8/16 warps, same day (x32 LD latency 34, 1024 B/cy/SM) | 19/24. All 5 misses are 16-warp cells, ≤ 2 cy, one run each |
| cta_group::2 K=64 vs E0580 `gen/res_cg2.json` (cy only) | 15/15 |
| LDTM-poll first_visible / commit_wait vs E0580 | 12/12 cells, but quantized to about 51 cy by the poll loop |

FP4 K=64 single-MMA latency is **not** lower on B300: 134 cy at N=64 and 230 cy at N=256 on both GPUs (same day).

### 5. Toolchain hazards

- **TS block-scaled UTCQMMA (mxf8 TS).** The KernelScope sm_103a assembler emits it with kind bits 00, and on silicon it gives 715. After patching bits 72–73 to 11 (18 words, nothing else changed) it runs correctly: 32 / 128 cy at N=64 / 256, single 104 / 202, matching the E0580 B200 values.
- **Scheduler stall model.** The KernelScope scheduler models R2UR→UTCHMMA as 13 cy, but silicon needs 6. So the forwarding kernel had to be built with `force`. The reply is saved in `tc5x_b300_3.inline_sass.json`.
- **Binder refusal of `tmem[UV2]`.** The binder reportedly refuses `tmem[UV2]` for the TS-scaled A operand. The log was overwritten, so this is not checkable.

**Open items:**
- K=96 with .ws, scale_input_d and disable-output-lane.
- K=96 single-MMA latency at cta_group::2, K=96 cg2 TS at N < 64, and cg2 K=96 TS at M=128.
- Why the cg2 SS intercept sits +3..+6 cy above the law.
- The +18 cy SS K=96 single-latency penalty.
- TMEM 16-warp differences.
- nvf4 O at N=192 (known only mod 16).
- SF alignment granularity.
- Per-issuer D values for issuers ≥ 1.
- K=96 timing with a non-aliased smem layout (SBO ≥ 384).
- Sub-poll LDTM visibility.

Clocks were not controlled. Per-op wall-time differences come only from the 2032 vs 1965 MHz NVML clocks, since the cycle counts are identical.