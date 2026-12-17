---
updated: 2026-12-17
---
# Tensor cores: the warp path and the tcgen05 cost model

Two paths reach the tensor cores. The per-warp path, where mma.sync compiles to HMMA, IMMA, QMMA or OMMA, runs on all three chips; the asynchronous tcgen05 path runs only on B200 (sm_100a) and B300 (sm_103a), and ptxas rejects every tcgen05 instruction on the RTX PRO 6000 (sm_120a, GB202), which has no TMEM [chips](chips.md).

Cycles are SM cycles; a rate in cycles per op is the issue interval of one warp alone on its SMSP unless the line says per SM; MAC/SM/cy is multiply-accumulates per SM per cycle. SS reads A from shared memory and TS reads it from TMEM, .ws is the tcgen05.mma.ws form, cg1 and cg2 mean cta_group::1 and ::2, and idesc is the instruction descriptor. The default chip is B200; a line measured on B300 or GB202 carries that chip, and everything tcgen05 is B200-measured unless tagged B300.

## Which tensor path exists on which chip

tcgen05 and TMEM exist on B200 and B300 only, and [chips](chips.md) gives the per-chip identity table, the warp-path opcodes and the dense tensor peaks. B200 and B300 emulate fp8 with two HMMA.16816 [E0035][E0388] and reject fp4 and fp6 in ptxas 13.4 [E0389], GB202 has native QMMA.16832 for fp8, fp4 and fp6 and block-scaled OMMA.SF.16864 at 16 cycles and 2048 MAC/SM/cy [chips](chips.md)[E0605].

A per-warp fp4 or fp6 datacenter kernel pays the F2FP decode before every MMA, which fp4 weights fed to tcgen05 avoid, because kind::f8f6f4 and kind::mxf8f6f4 take A and B formats independently, so e4m3 activations times e2m1 weights is legal and exact [E0590]. F2FP is the SASS float-conversion instruction, and the fp4 decode is F2FP.BF16.E2M1.UNPACK_B. ptxas 13.4 has no x4 form of it, so a m16n8k16 whose A fragment holds 8 bf16 per lane needs at least 4 converts, the block scale adds nothing because the scaled and unscaled converts compile to the same instruction, and in the measured FP4 expert kernel the decode was about 49 % of the instructions issued on the tensor path [E0522]. The decode rates are on [pipes-and-rates](pipes-and-rates.md). Only kind::mxf4 and kind::mxf4nvf4 force e2m1 on both operands, and no kind pairs bf16 with fp4, so bf16 activations still need a conversion [E0590].

## The warp path: issue interval and accumulator hazard

**The same-accumulator floor is 15 cycles.** An HMMA that reads the previous HMMA's D as its C must issue at least 15 cycles later; at 1 to 14 cycles it silently reads the value one generation old, so a chain of 8 gives 64.0 rather than 128.0, with no interlock and no fault [E0534][E0392]. On GB202 a same-accumulator HMMA was fresh at every encoded stall tried (1, 4 and 8) [E0392], by a mechanism that was not measured [E0653]. On B200 and B300 the same spacing below 15 cycles reads the value one generation old, so SASS that spaces same-accumulator HMMAs by fewer than 15 cycles runs correctly on GB202 and is silently wrong on B200 and B300 [E0392].

**Two accumulators hide the floor.** With one accumulator chain an HMMA costs at least 15.000 cycles per op for a correct result, which needs encoded stall 15. With 2, 4 or 8 independent accumulator chains per warp, the chain runs at the full 8.000 cycles per op, because the pipe's own cadence spaces two steps of one chain 16 cycles apart [E0534]. ptxas interleaves tiles and pads same-accumulator pairs to 20 cycles [E0388], which is 5 cycles more than the silicon needs, and a single chain at that pacing costs 2.5 times the 8.000 cycles per op of two accumulators, computed here from the two rates [E0534].

**No scoreboard protects an HMMA result on any chip.** The write scoreboard is a no-op, and only elapsed cycles count [E0033]. ptxas sets none either.

**Stall 0 is exact only because it is slow.** The encoded stall 0 makes the accumulator result fresh, but it costs 33.000 cycles per instruction for HMMA on B300 [R0008], and for NOP, MOV and IADD3 on B200 and B300, with no load outstanding [R0010][E0597]. B200's HMMA stall-0 cost was not measured by ladder. It clears the 15-cycle floor that stalls 1 to 14 miss, so a small gap is more dangerous than none. Never emit stall 0 for an HMMA.

**Cost is per instruction, not per MAC.** HMMA.1688 costs the same 8.000 cycles as HMMA.16816 for half the work, so emitting m16n8k8 throws away half the warp path [E0534]. The hardware enforces the 8-cycle spacing, so cy/op = max(S, 8) for an encoded stall S [E0534].

The spelling HMMA.16816.F32 Rd(4), Ra(4×half2), Rb(2×half2), Rc is the same on sm_89, sm_90a, sm_100a, sm_103a and sm_120a in nvcc output [E0033]. A B200 run of the BF16 form, with D, A and C in 4 registers each and B in 2, passed its check of exactly K more per instruction, and the archive keeps a summary of only one accumulator register from lane 0 of each warp. That confirms K but not the element layout, because all-ones inputs give the same result under any layout [E0534].

**Hazardous encodings.** HMMA.1684.F32.BF16, HMMA.16816.F16.BF16 and a 4-register A or C not on a multiple of 4 all raise 715 on B200; bf16 accumulates in f32 only, and .reuse on A or B and B's register parity change nothing [E0534]. PTX has no m16n8k4 for bf16 or f16, only tf32, and none of 22,084 real sm_100a HMMA rows uses either form [E0534].

### Warp path across chips

| | B200, sm_100a | B300, sm_103a | GB202, sm_120a | source |
|---|---|---|---|---|
| HMMA.16816 interval, f16 or bf16 to f32 | 8.000 cy | 8.000 cy | 16.000 cy | [E0604] |
| HMMA per SM per cycle, one warp per SMSP, hand-timed | 0.500 | 0.500 | 0.250 | [E0604] |
| HMMA per SM per cycle, 2 to 8 warps per SMSP | 0.500 | 0.500 | 0.250 (0.249 at 12) | [E0605] |
| f16 or bf16 MAC/SM/cy | 1024 | 1024 | 512 | [E0534][E0604] |
| same-accumulator D to C | stale at 1 to 14 cy, fresh from 15 | same | fresh at every stall tried (1, 4, 8) | [E0534][E0392] |
| D to a non-tensor consumer (MOV on B200 and GB202, FADD on B300) | (12, 15] cy | fresh at encoded stall 14, stale at 13 or less (good to ±1) | (19, 23] cy; on the Workstation Edition an FADD saw the first result register from 20 cy, and a LOP3, timed by stall counts, the second from 19 and the fourth only from 28 | [E0033][R0023] [E0653] |
| write scoreboard on HMMA | no-op | no-op | no-op | [E0033] |
| int8 IMMA | 2× the fp16 MAC rate | 65.0 cy per IMMA [R0023]; IMMA.16832 at 8 warps per SMSP gives 251.8 MAC/SM/cy [E0638]; tcgen05 int8 is under B300 differences below | IMMA.16832 at 0.2490 MMA/SM/cy (1020 MAC/SM/cy) from 2 warps per SMSP (edition not recorded) | [E0034][E0388][R0023][E0638][E0639] |
| fp6 (e3m2 or e2m3) QMMA.16832 | — | — | native at the fp8 rate, 0.2500 MMA/SM/cy (1024 MAC/SM/cy) from 2 warps per SMSP, 128 of 128 exact (edition not recorded) | [E0639] |
| int4 (s4) and b1 | int4 k64: per-op software subroutine, 499 cy/op | int4 k64: 651 cy/op; tcgen05 int4 is under B300 differences below | emulated; MAC/SM/cy at 8 warps per SMSP: int4 m16n8k32 101.1, int4 m16n8k64 108.0 to 108.1, b1 m16n8k256 and.popc 679.0 to 679.3 and xor.popc 339.0 (edition not recorded) | [E0388][E0389][E0639] |
| 2:4 sparse | native HMMA.SP.16832, 0.4386 to 0.4389 per SM per cycle at 2 to 3 warps per SMSP | HMMA.SP.16832, rate not measured | HMMA.SP.16832, rate not measured | [E0389][E0634] |

- bf16 and f16 cost the same everywhere, and a b1 k256 and.popc operand lowers to 8× IMMA.16832.U8 [E0034][E0389][E0604]. Only E0639 timed the b1 forms, on GB202, where the xor.popc form lowers to 16 of them (table above) [E0639].
- **On GB202, one warp's dependent MMA chain stays exact at stall 1.** With ptxas's spacers patched to stall 1 and the no-yield bit set, it runs at 16.188 cycles per MMA for bf16, e4m3, e3m2 and e2m3 and at 16.125 for s8, with 128 of 128 results exact, against 29.00 and 27.00 cycles at ptxas's pacing, a 1.79-times gain for the float kinds [E0639]. E0639's MMA runs recorded no clock or device, so their RTX PRO 6000 edition is not known [E0639], though cycle counts inside an SM should not depend on it [U: inference]. On the Workstation Edition, bf16 HMMA.16816 and HMMA.1688 chains at stall 1 ran exact at 16.000 cycles per MMA, each shape's independent issue interval per SMSP, so the dependency adds no time [E0653]. An FADD there saw the result only from 20 cycles (table above), so how the next MMA gets its accumulator in time is not known, and an interlock is not shown [E0653].
- **On B200, SS tcgen05 MMAs slow concurrent bank-disjoint LDS.** Beside M128 N128 SS MMAs, which slowed by only 0.03 to 0.11 cycles per MMA, LDS took 47.0 % longer for BF16, 22.607 against 15.375 cycles per LDS, and 50.9 % longer for FP8, 23.199 cycles [E0637]. Those are averages over an LDS loop that overlapped the MMAs for 57 % of its time, so inside the overlap an LDS takes about 2.3 times as long as alone [U: inference from E0637's end times].
- On B300, TS MMAs keep their rate beside such LDS. Plain SS MMAs run 4.0 to 4.6 % slower than alone and the LDS 18.7 to 49.4 % slower, while SS with A kept in the collector (A_KEEP) runs 0.0 to 1.1 % slower and the LDS still 7.1 to 32.8 % slower, at bf16 N64 and fp4 K=96 N64 and N192 [E0638].
- Span estimates give linear scaling up to one warp per SMSP and a flat SM total beyond it [E0039]. Two warps per SMSP grow the time per warp by 1.9 to 1.96 [E0388], and a sweep over 2 to 8 warps per SMSP on B200 and B300 and 2 to 12 on GB202 kept the SM total at 0.5 and 0.25 HMMA per SM per cycle, so the limit is per SMSP [E0605]. On B200 and B300 a ptxas-compiled loop with 4 independent accumulator chains per warp encodes 8.75 cycles per HMMA, so one warp per SMSP reaches only 0.4570-0.4572 and two warps are needed for the 0.500 SM limit [E0605]. On GB202 one warp per SMSP with 4 chains reached about 95 % of that, and two warps saturate each of the seven forms measured [E0605].

### Co-issue on B200: the charge is the HMMA's register read count

An HMMA that reads 10 registers takes one 2-cycle slot of the shared math issue path, in series with its 8 tensor cycles. With 7 or fewer reads it takes none [E0536].

| HMMA | register reads | plus one FFMA2 per HMMA |
|---|---:|---:|
| 16816, C = register quad (bf16 or f16 inputs) | 10 | 10.000 cy |
| 1688, C = register quad | 7 | 8.000 cy |
| 16816, C = RZ | 6 | 8.000 cy |
| 1688, C = RZ | 3 | 8.000 cy |

At 10 reads, T = max(n_HMMA·(8 + c_x), n_total·c_x) fits all 24 two-cycle cells [E0534][E0536]. One HMMA plus one LOP3, IMAD, FFMA2, HFMA2, MOV or F2FP costs 10 cycles, and the second to fourth such instruction rides free until the math pipe binds at k = 4 [E0534]. At 7 reads or fewer, T = max(n_HMMA·8, n_X·c_x) [E0536].

LDS rides free, since one HMMA plus one LDS takes exactly 8.00 cycles [E0534]; zeroing with RZ rather than a register quad saves a full 2-cycle slot per HMMA in a mixed loop at the same cadence [E0536]; and the 1-cycle FMA class (FFMA, FADD, FHFMA) fits neither form [E0536].

### What ptxas emits, and what compiled streams measure

The stall counts that ptxas 13.4 encodes set a compiler floor that nvcc-built streams never beat, decoded from the control words of the cubins in [E0388].

| stream | sm_100a and sm_103a | sm_120a |
|---|---|---|
| independent HMMA-class streams (QMMA too on sm_120a) | 8 cy apart | 11 cy apart |
| the datacenter fp8 to HMMA emulation | 20 cy | none, native QMMA |
| same-accumulator pairs | 20 cy | 29 cy |

On sm_103a every IMMA stream (s8, s4 and b1), independent or dependent, is paced at 64 cycles, so ptxas's tables encode the B300 int8 cut [E0388].

The measured streams below use a sum-slope estimator, and every value was bit-exact [E0388]:

- B200 and B300 agree to the hundredth. f16, bf16 and f16-accumulate streams all take 8.39 cy/op when independent and 20.01 cy/op when dependent. The hardware interval equals the encoded 8 cycles, so compiled streams sit about 0.4 cycles above it.
- s8k32 takes 8.39 cy/op on B200. On B300 it takes 65.00 independent, at the 64-cycle pacing, and 74.00 dependent.
- Two warps per SMSP multiply the time per warp by about 1.9 on every native independent arm and by 1.00 on f16 and bf16 same-accumulator chains, because at a 20-cycle spacing the unit is less than half loaded.
- On GB202, f16, bf16, f16-accumulate and native QMMA e4m3 take 16.41 cy/op, s8k32 16.34, a dependent stream 29.00 (the pacing), and two warps multiply the time by 1.96, so the encoded 11 cycles sit below the 16-cycle hardware interval and compiled GB202 streams are bound by the hardware.

### Decode GEMV on mma.sync: three laws

A GEMV with a batch of 8 or fewer fits m16n8k16 with the token batch on N. Three rules decide it before any code is written [E0523], measured on B200.

1. **Permute K, and never gather the fragment.** With g = lane>>2 and t = lane&3, the A fragment wants k at {2t, 2t+1, 2t+8, 2t+9} per tile, a 2-byte scatter in an fp8 row. Instead place physical k = KGRP·grp + (KGRP/4)·t + 4·j + s, where j is the tile in the group and s = 0..3, a bijection on A and B that leaves the dot product unchanged and makes a lane's window one contiguous run per row. The permutation is implicit in practice, because reading the weight row contiguously, reinterpreting the bytes as tile slots and reading B the same way cancels it. Where the layout is under the kernel's control the rule inverts to the identity and B is indexed plainly, so a hand-built permutation for a scalar reader must be deleted, not ported.
2. **KGRP is the bandwidth knob.** The run per weight row per load is KGRP bytes for fp8. On wq_b [32768][1024] in fp8 with TB = 8, KGRP=64 (pipeline depth 2) took 18.4 µs and KGRP=128 (depth 1) took 16.4 µs at the same 896 threads, and the best KGRP=128 setting (depth 2, 448 threads) reached 14.3 µs; these are cold-L2 medians that include a 5.12 to 5.15 µs empty-launch floor and quantise to 1.024 µs [E0523]; the record credits the 128-B L2 line, but the change also doubles the bytes per load, so the mechanism is not isolated. The layout requires KGRP <= SCALE_BLOCK, SCALE_BLOCK % KGRP == 0 and SCALE_BLOCK % MMA_M == 0, and on a chip with a different line size this law is tier U [U].
3. **The work unit is (tile, k-slice).** 16-row tiles often leave fewer units than warps: 4160 rows make 260 tiles against 2368 warps (148 SMs × 512 threads), 11 % occupancy. Split K with KSPLIT = WPB / TPB, where WPB is the warps per block and TPB the tiles per block, KPW = K / KSPLIT and units = tiles × KSPLIT, and keep KPW / KGRP >= 2, because KPW == KGRP is a k-group loop of depth one with nothing to overlap. When an elementwise op couples two rows, such as the swiglu gate row j with the up row SHD+j, the unit is a slot-tile of two tiles, halving the count.

A wider tile buys reuse, not arithmetic: the scalar down-projection re-read the activation vector once per output column from L1, and the tensor retile cut that re-read 9× [E0523]. The old log quotes 155 MiB of L1 re-reads against 16.8 MiB at batch 8, in a phase that was never math-bound, but the sealed record has neither figure [U].


## The tcgen05 path: cost model

tcgen05 is per-CTA asynchronous: an MMA queues work and returns immediately, its result lands in TMEM, and a commit plus an mbarrier wait reports completion. The cost is per SM, because 1 to 4 issuing warps and two CTAs on one SM give the same per-SM cycle count [E0590]. An FFMA stream on another warp of the same SM ran unchanged beside a PTX-built stream of 256 MMAs, 3.0903 and 3.0913 cycles per op at N32 and N256 against 3.0916 alone, but the LDS arm of that run was hoisted out of its loop, so LDS contention was not measured [E0536].

**The dense peak is 256·K MAC/SM/cy** for every kind that follows the cycle law, which M128 N256 reaches in 128 cycles [E0590]:

| kind | dense peak, MAC/SM/cy |
|---|---|
| bf16, f16 | 4096 |
| tf32 | 2048 |
| f8f6f4, i8, mxf8 | 8192 |
| mxf4, nvf4 | 16384 |
| B300 nvf4 and mxf4 at K=96, reached by TS and by SS with A_KEEP, not by plain cg1 SS (21845 at N256) | 24576 [E0591 B300] |

The peak is independent of kind wherever the cycle count is, and sparse rows count the logical K and can exceed 100 % of the dense peak. Computed here, at 1.8436 GHz, the B200 clock under sustained HMMA load with uniform 1.0 fills [E0599], and 148 SMs, the warp path's 1024 MAC/SM/cy [E0534][E0604] is 559 TFLOP/s at that uniform-fill clock, and [clocks](clocks.md) gives the tcgen05 conversion.

**The clock under tensor load is below the NVML number, and a real GEMM can run far lower.** With uniform 1.0 fills (E0591's 1-CTA M128 N256 SS load at about 600 W, and HMMA at about 410 W), B200 holds 1.843 to 1.844 GHz, 6.2 to 6.3 % below the 1965 MHz NVML, so TFLOP/s at NVML overstates by 6.6 %, while a bf16 load reads 1.810 GHz over the first 2 ms and averages 1.8192 GHz over a 2-ms ramp window [E0599][E0591]. B300 loads at 1.9047 GHz against 2032 MHz NVML, 6.26 % below and 6.7 % overstated, and the idle in-kernel clock equals NVML at 1.9648 to 1.9649 GHz on B200 and 2.0297 to 2.0325 GHz on B300 [E0599][E0591 B300]. Uniform fills toggle the datapath little. A dense random-data bf16 8192x8192 `torch.matmul` holds the board at its 1000 W software power cap, and probe kernels in that capped state read 1016 to 1368 MHz on B200 and 1085 to 1380 MHz on B300 [E0588][E0589]. The clock of a production GEMM therefore depends on its data and power draw and was not measured directly; cycles are measured, TFLOP/s is a conversion, and [clocks](clocks.md) gives the domains and the capped states.

### The laws for cta_group::1

| family | law, cy/MMA |
|---|---|
| dense SS | max(F_M, (M+N)/4, N/2), with F64 = 23 and F128 = 39; at M128 with N%16 = 8, max(39, 32+N/4, N/2) |
| dense TS | N8 gives 8, N16 gives 9, otherwise N/2; M64 equals M128; block-scaled max(12, N/2) |
| dense .ws | SS: M32 12+N/4, M64 16+N/4, M128 max(48, 10+N/2). TS: M at most 64 12+N/4, M128 max(42, 10+N/2) |
| sparse | SS max(F_M, M/4+N/2); TS N8 gives 9, N16 gives 10, otherwise N/2; .ws adds {M32 12, M64 16, M128 32} to N/2; block-scaled SS N8 gives 40 and TS N24 gives 14, otherwise SS 32+N/2 and TS max(12, N/2) |

The dense SS law is exact on 190 of 190 SS cells over 13 kinds and 51 (M, N) points, the TS law fits 100 of 100 cells plus 900 new cells at every multiple of 8 for 7 more kinds, the .ws laws fit 33 of 33 plus 54 of 54 on a second board, and the sparse laws fit 142 of 142 cells plus 706 of 706 new unscaled cells; the block-scaled sparse exceptions are SS N8 = 40 and TS N24 = 14 [E0590][E0591].

**Reading the SS law.** This reading is an inference [U]: every kind moves a 32-B K-slice per operand row, so at 128 B/cy the (M+N)·32 B per MMA cost (M+N)/4 cycles, N/2 is the D write at 2 accumulator columns per cycle, and in sparse SS M/4 + N/2 is a 32-B compressed A row plus a 64-B B row of logical K. A_KEEP (the A operand kept in the tensor core's operand collector, see Collectors below) turns the SS law into the TS law, floors of 8 and 9 cycles included.

**Cycles per instruction do not depend on the kind.** Over 13 kinds the spread is 0.000 cycles at all 21 (M, N) points measured with several kinds [E0590]. A narrow format buys exactly its K ratio, 2× or 4×, and it does not lower the floor. The exceptions are the block-scaled TS floor of 12 cycles at N at most 24, cg2 block-scaled SS at M256 (+0.337 cycles at N64 and +0.663 at N80 [E0590]), cg2 block-scaled sparse SS at M256 (+1 cycle at N32 to 80 [E0590][E0591]), and 1-CTA block-scaled sparse at M128 (SS N8 costs 40 where the unscaled law gives 39, and TS N24 costs 14 where it gives 12 [E0591]).

### Dense cta_group::1 at every N

The table gives cy/MMA for bf16; every other kind is identical at every (form, M, N) that both ran except the block-scaled TS floor. The .ws cells at N8, N24, N40 and N48 are from later cells [E0591], and in the .ws rows a cell such as 28 / 32 / 48 gives M32, M64 and M128.

| form | N=8 | 16 | 24 | 32 | 40 | 48 | 64 | 96 | 128 | 192 | 256 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SS M64 | 23 | 23 | 23 | 24 | 26 | 28 | 32 | 48 | 64 | 96 | 128 |
| SS M128 | 39 | 39 | 39 | 40 | 42 | 44 | 48 | 56 | 64 | 96 | 128 |
| TS M64 = M128 | 8 | 9 | 12 | 16 | 20 (s8: 715) | 24 | 32 | 48 | 64 | 96 | 128 |
| TS block-scaled (M128) | 12 | 12 | 12 | 16 | 20 (nvf4) | 24 | 32 | 48 | 64 | 96 | 128 |
| .ws SS M32 / M64 / M128 | 715 (bf16) | 715 | 715 (bf16) | 715 | 715 (bf16) | 715 (bf16; e4m3 M32) | 28 / 32 / 48 | 715 | 44 / 48 / 74 | 715 | 76 / 80 / 138 |
| .ws TS M32 / M64 / M128 | 715 at M64 (bf16, e4m3) | — | — | 715 at M128 (e4m3, s8) | — | — | 28 / 28 / 42 | — | 44 / 44 / 74 | 715 at M128 | 76 / 76 / 138 |

- **Binding terms.** The floor binds at N at most 24 in SS and at N8 and N16 in TS. (M+N)/4 binds at M64 N32 to 56 and at M128 N32 to 112. N/2 binds from N64 at M64 and from N128 at M128.
- **Multiples of 8** run for every kind except i8, in dense SS and TS [E0591]. A full-footprint gate found no writes beyond N (496 of 496 cells), though it did not cover e2m3, e3m2, sparse or .ws [E0591].
- **Block-scaled** is M128 only at cg1, and .ws runs only at N in {64, 128, 256} for bf16 SS at M32, M64 and M128, and likewise for the other .ws forms among the N tried [E0590][E0591]. Cells marked 715 are illegal shapes, tabulated on [tcgen05-isa](tcgen05-isa.md).

### Sparse, cta_group::1

Sparse SS is the dense law with the B term doubled. The compressed operand is A, the M side [E0590]. Every multiple of 8 runs for bf16, tf32, e4m3, e5m2 and e2m1 at M64 and M128, for s8 at N at most 24 or N%16 = 0, and for mxf8, mxf4 and nvf4 at M128. The off-grid values, over 892 cells, are timings only, because the fills were uniform and the sparse results at those N were not value-checked [E0591]:

| N | 24 | 40 | 72 | 136 | 248 |
|---|---|---|---|---|---|
| SS M128, cy | 44 | 52 | 68 | 100 | 156 |
| SS M64, cy | 28 | 36 | 52 | 84 | 140 |
| TS, cy | 12 | 20 | 36 | 68 | 124 |

| form | N=8 | 16 | 32 | 64 | 128 | 256 | dense at N128 / N256 | logical gain at N256 |
|---|---|---|---|---|---|---|---|---|
| SS M64 | 23 | 24 | 32 | 48 | 80 | 144 | 64 / 128 | 1.78× |
| SS M128 | 39 (block-scaled 40) | 40 | 48 | 64 | 96 | 160 | 64 / 128 | 1.60× |
| TS M64 = M128 | 9 | 10 | 16 | 32 | 64 | 128 | 64 / 128 | 2.00× |
| TS block-scaled M128 | 12 | 12 | 16 | 32 | 64 | 128 | same | 2.00× |
| .ws SS M32 / M64 / M128 | — | — | — | 44 / 48 / 64 | 76 / 80 / 96 | 715 | (dense .ws 44 / 48 / 74 at N128) | — |

Block-scaled sparse costs 40, 40, 44, 48 and 52 cycles in SS at N8, N16, N24, N32 and N40, and 12, 12, 14, 16 and 20 in TS, and above that SS costs 32 + N/2 and TS costs N/2 [E0591]. The SS N8 value of 40 is also what rounding N up to 16 would cost, and no full-footprint gate has run on sparse forms, so a round-up is not excluded [E0591].

### cta_group::2

A cta_group::2 MMA runs on an SM pair and reaches the same 4096 bf16 MAC/SM/cy peak as one CTA, with M256 holding 128 rows per SM and M128 holding 64. The table is cycles per instruction per SM pair, bf16 except where noted [E0590][E0591].

| N | 16 | 32 | 48 | 64 | 80 | 96 | 112 | 128 | 144 to 256 |
|---|---|---|---|---|---|---|---|---|---|
| SS M128 | 19 | 21 | 23 | 25 | 27 | 29 | 30 | 32 | N/4 |
| SS M256 | 39 | 39 | 41 | 43 (block-scaled 43.337) | 45.337 (block-scaled 46.000) | 49.332 (7 more kinds 49.3315) | 56 | 64 | N/2 |
| TS M128 | 13 | 14 | 16 | 18 | 20 | 24 | 28 | 32 | N/4 |
| TS M256 | 12 | 16 | 24 | 32 | 40 | 48 | 56 | 64 | N/2 |

- cg2 M256 is not cg1 M128 twice. Per SM it equals cg1 M128 only at N16 and N at least 128. At N32 to 112 it is cheaper by 1.026× to 1.147× [E0590].
- At 64 rows per CTA, cg2 M128 against cg1 M64 is 1.211× at N16, 1.143× at N32, 1.280× at N64 and 2.000× at N128. From N128 on, one CTA saturates at 2048 MAC/SM/cy and the pair reaches 4096 [E0590].
- **The 2-CTA TS floor of 12 cycles** at M256 applies to every kind, while the 1-CTA floor applies to block-scaled kinds only. The smem layout does not matter, since 32-B, 64-B and 128-B swizzle and two SBO (stride byte offset) values give the same rates [E0590].
- **Non-integer rates are exact issue cycles of 3 MMAs** in every cluster. M256 N96 repeats {50, 49, 49}, M256 N64 block-scaled repeats {44, 43, 43}, and M256 N80 for bf16, e4m3 and s8 repeats {45, 45, 46} [E0590]. Ladders whose length is not a multiple of 3 give 49.32 to 49.36 and 43.33 to 43.35.
- **Slow SM pairs.** Some clusters on the SM pairs (16,17) to (30,31) run narrow TS at +1 cy/MMA, with the long interval growing by 2, for example e4m3 TS M128 N16 at a cy_max of 14 against 13. Rank 1 is smid0 + 1 in all 31,672 cluster cells. The same clusters run sparse SS M128 N64 at +1, and dense SS keeps its intervals while its intercept and latency rise by 1 or 3. Which clusters are slow varies by board, and they are always inside SM16 to SM31 [E0590][E0591].
- **Legality.** cg2 rejects M64 and N%16 = 8, and [tcgen05-isa](tcgen05-isa.md) has the sparse and block-scaled traps [E0590][E0591].
- **Sparse cg2**, in cycles per instruction per pair [E0590][E0591]:

| sparse cg2 | N=16 | 32 | 48 | 64 | 80 | 96 | 112 | 128 | 160 | 192 | 224 | 256 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SS M128 (bf16, e4m3, s8) | 23 | 28 | 34 | 39 | 44 | 50 | 56 | 64 | 80 | 96 | 112 | 128 |
| SS M256 (bf16, e4m3, s8) | 39 | 43 | 47 | 51 | 55 | 60 | 66 | 71 | 82 | 96 | 112 | 128 |
| SS M256 block-scaled (mxf8, nvf4) | — | 44 | 48 | 52 | 56 | 60 | 66 | 71 | 82 | 96 | 112 | 128 |
| TS M128 = TS M256 (bf16) | — | 18 | 24 | 32 | 40 | 48 | 56 | 64 | 80 | 96 | 112 | 128 |

  No law fits. Within the sample, SS M256 is described by 35+N/4 (36+N/4 for block-scaled) at N at most 80, SS by N/2 from N112 at M128 and from N192 at M256, and TS by N/2 from N48 [E0591]. At M256 N16 the sparse rate equals the dense rate of 39 cycles, so that cell does not show that sparse executed.
- **Operand staging**, checked by value. Each CTA reads its own A and B rows. cg2 TS M128 needs every A row written twice, and block-scaled cg2 mxf8 N64 needs SFB (the scale factors for B) for all N in each CTA at M256 and SFA and SFB in lanes 64 to 127 at M128 [E0591]. The required TMEM layouts are on [tcgen05-isa](tcgen05-isa.md).
- **Peer.** Rank 1's completion slope equals the issuer's within 0.09, and the peer's arrival lag is 9.0 to 10.9 cycles for a single MMA and 10.75 to 11.5 on ladder rungs. A symmetric lag of about 10 cycles fits as well as an asymmetric one of about 3 and 17, so the direction is unknown [E0590].
- **Mixing cg1 and cg2 in one kernel** is outside the PTX model. A 1-CTA burst queues behind a running 2-CTA burst, so a peer's M256 N128 finishes at 2090 cycles against 1130 solo, and a 2-CTA burst started second is delayed by 45 to 145 cycles. Longer concurrent streams hang in every shape tried, with a WorkerTimeout and no CUDA error [E0590][E0591]. For a ragged tail, a cg2 MMA that pads N to N + 8 with zero B rows where N%16 = 8 and disables the output lanes from the tail's M upward takes 2,496 to 2,528 ns and overwrites no disabled lane [E0637]. That beats a drained switch from cg2 to cg1 in SASS, which clears UTCHMMA bit 85 and UTCBAR bits 85 and 75 and takes 4,224 to 4,256 ns, and a separate cg1 launch, whose two kernels take 3,232 to 3,296 ns plus a launch gap that E0637 did not measure [E0637].
- **Peak.** M256 N256 costs 128 cycles per pair, which is 4096 bf16 MAC/SM/cy, the same as one CTA [E0590].

### Collectors: A_KEEP and B_KEEP

Keeping A in the tensor-core operand collector turns SS into exactly the TS law, and keeping B in a .ws buffer reaches up to 100 % of peak. This is not the register-file .reuse cache of [pipes-and-rates](pipes-and-rates.md). Both tables are bf16 with one issuer, cells in the order of the N values [E0590].

| SS M; N | plain | A_REUSE.A_KEEP | speed-up |
|---|---|---|---|
| 128; 8 / 16 / 32 / 64 / 128 | 39 / 39 / 40 / 48 / 64 | 8 / 9 / 16 / 32 / 64 | 4.88× / 4.33× / 2.5× / 1.5× / 1.0× |
| 64; 8 / 16 / 32 / 64 | 23 / 23 / 24 / 32 | 8 / 9 / 16 / 32 | 2.88× / 2.56× / 1.5× / 1.0× |

| .ws SS M; N | plain | B_REUSE.B_KEEP | max(7+M/4, M·N/256) | % of peak with B_KEEP |
|---|---|---|---|---|
| 32; 64 / 128 / 256 | 28 / 44 / 76 | 15 / 18 / 32 | 15 / 16 (miss) / 32 | 53 / 89 / 100 |
| 64; 64 / 128 / 256 | 32 / 48 / 80 | 23 / 32 / 64 | hit 3 times | 70 / 100 / 100 |
| 128; 64 / 128 / 256 | 48 / 74 / 138 | 39 / 64 / 128 | hit 3 times | 82 / 100 / 100 |

- **A_KEEP turns SS into exactly the TS law**, floors of 8 and 9 cycles included, in 9 of 9 cells of dense kinds [E0590]. Block-scaled A_KEEP costs 8.07, 9, 16, 32, 64 and 128 cycles at N8 to N256, against plain block-scaled SS at 39, 39, 40, 48, 64 and 128 [E0591]. A_KEEP on TS is legal and gains nothing (8 of 8 shapes) [E0591].
- BUFFER0 to BUFFER3 are four independent B buffers with identical B_KEEP cost, and all four hold distinct data at once [E0591]. Shifted reuse costs the same as unshifted reuse in steady state [E0590][E0591]. A_REUSE.A_KEEP plus a lane mask runs at 32 cycles at M128 N64 and 64 at M128 N128, as A_KEEP alone does [E0590].
- **The keep rates need one issuer per SM.** For A they also need the reuse window. M128 N64 keeps at 64 cycles and drops at 96 or more, and the window for M128 N256 is (184, 186] cycles. The window grows with plain MMAs queued ahead of the fill, to (269, 288] with 1 and further with more, as tabulated on [tcgen05-isa](tcgen05-isa.md) [E0591]. Only an executed .A_REUSE.A_KEEP of the owning warp may sit between the fill and the reuse, and a guard-false MMA drops the collector too [tcgen05-isa](tcgen05-isa.md)[E0591]. After a commit and wait, A_REUSE silently re-reads smem [E0590]. B buffers survive a commit and wait and a 1056-cycle gap [E0590] but not a kernel launch [E0591]. Only .ws B_KEEP was timed, and B modifiers without .ws trap with 715 [E0590][E0591].
- Collectors under concurrent issue lose the speed-up completely. With 2 or 4 issuing warps the keep rates fall back to the plain law in every A and B cell, and across two CTAs they come within 0.334 cycles of it [E0590][E0591]. There is one A collector, its last filler owns it, a foreign plain MMA evicts it at matched timing (6 of 6 dropped against 6 of 6 kept with the other warp idle), and concurrent .ws issuers lose their B buffers while one warp on each BUFFERn keeps its buffer [tcgen05-isa](tcgen05-isa.md)[E0591].
- **In-window smem rewrite.** Rewriting smem between two MMAs (4× STS.U16 plus FENCE.VIEW.ASYNC.S, M128 SS) costs +31, +93 and +161 cycles at N256 with 0, 1 and 2 MMAs queued, and +57 at N64 with 4 queued. That is consistent with waiting on the queued MMAs, but whether the STS or the fence waits is untested [E0591].

### Modifier costs

Costs are on B200 for each modifier, in cycles per MMA and as single completion, where the single completion column is the change against the same MMA without the modifier. The rows are from [E0590].

| modifier | cy/MMA | single completion |
|---|---|---|
| scale_d immediate (s = 1, 15) | unchanged, sparse and cg2 included; .ws traps 715 | unchanged |
| .ASHIFT (TS M128; legal only on TS at cg1 M128 and cg2) | 12 instead of 8 at N8, 12 instead of 9 at N16, 14 instead of 12 at N24, and unchanged from N32 | +0 at N at most 16, +8 at N24, +4 at N at least 32 for bf16, tf32, f16, e4m3 and s8; +2 for nvf4 and 0 for mxf8 |
| disable-output-lane mask (cg1, 4 URs) | unchanged | +0 to +1 |
| .ws zero-column mask | unchanged | +1 |
| .ws column shift s | M128 exactly s/4; M64 +2 at s = 8 and at s = 32 +10 at N64, +12 at N128 and +12 at N256; M32 +4 at s = 8 | rises with s, for example +2 and then +8 at M128 N64, where the completion goes from 137 to 139 and then 145 cycles |
| guard-false MMA (@!UP) | does not execute but costs pipe time: one active plus one guard-false MMA costs 43 + N/2 at M128 (SS and .ws) and 21 + N/4 for .ws M32 [E0590] | — |

How 43 + N/2 splits between eviction and pipe occupancy was not measured.

### Block-scaled kinds and narrow formats

Block-scaled kinds cost what the dense laws give, apart from the TS floor of 12 cycles, a few cg2 cells and two 1-CTA sparse cells [E0590][E0591]. SS M128 follows the dense SS law at every N tried from 8 to 256, and its single completion is 102 + N/2 cycles [E0590]. TS is max(12, N/2) at every multiple of 8 (32 of 32 cells for nvf4) [E0590]. idesc bit 31 gives no K=96 on B200 and the descriptor fields change nothing there [E0590]; the illegal shapes are on [tcgen05-isa](tcgen05-isa.md). The cg2 exceptions are SS M256 N64 at 43.337 cycles and N80 at 46.000 [E0590].

Because cycles do not depend on the kind, any kind's MAC rate is the bf16 rate times K/16, with K = 32 for fp8 and MXFP8 and K = 64 for mxf4 and NVFP4. The block scale factors are free in SS: kind::f8f6f4 and kind::mxf8f6f4 agree to 0.19 cycles, and the mxf8, mxf4 and nvf4 kinds cost the same as the f8f6f4 and the bf16, f16 and tf32 kinds at every (M, N) that both ran [E0544][E0590]. In TS the scale factors set the floor of 12 cycles at N at most 24. The table is E0544's measured values, which come from fractional cycle counts within 0.19 cycles of the law, so fp8 at N128 reads 8202 MAC/SM/cy against the 8192 peak [E0544].

| M128, MAC/SM/cy | bf16 | fp8 | NVFP4 | NVFP4 vs warp HMMA |
|---|---:|---:|---:|---:|
| N16 | 840 | 1680 | 3361 | 3.28× |
| N32 | 1638 | 3271 | 6554 | 6.40× |
| N64 | 2731 | 5461 | 10966 | 10.71× |
| N128 | 4096 | 8202 | 16384 | 16.00× |

The decode rule is per kind: a narrow format should use tcgen05 from N16, where fp8 and NVFP4 both exceed HMMA's 1024 MAC/SM/cy [E0544]. In bf16 with A from smem, HMMA wins at N16 and tcgen05 from N24 [E0590], and with A resident tcgen05 wins at N16. These are per-SM instruction rates with the stated operands, so layout, setup, data movement and memory bandwidth can change a real kernel's choice, as the refill-loop section below shows [E0553].


### When tcgen05 beats the warp path

For bf16 with A and B in shared memory, tcgen05 overtakes HMMA between N16 and N24. The numbers below are B200, cta_group::1, bf16 at K=16, from an address-free stream into one accumulator [E0539][E0590].

| M | N | cy/MMA | MAC/SM/cy | vs warp |
|---:|---:|---:|---:|---:|
| 64 | 16 | 23 | 712 | 0.70× |
| 64 | 32 | 24 | 1365 | 1.33× |
| 64 | 64 | 32 | 2048 | 2.00× |
| 64 | 128 | 64 | 2048 | 2.00× |
| 128 | 16 | 39 | 840 | 0.82× |
| 128 | 32 | 40 | 1638 | 1.60× |
| 128 | 64 | 48 | 2731 | 2.67× |
| 128 | 128 | 64 | 4096 | 4.00× |

At N16 SS M128 gives 840 MAC/SM/cy and M64 gives 712 against HMMA's 1024, and at N24 they give 1260 and 1069, so the crossover is between N16 and N24 at both M [E0590]. With A not re-fetched (TS or SS with A_KEEP) tcgen05 wins at N16, where 9 cycles give 3641 MAC/SM/cy, at N32 the way the MMAs are emitted still decides, since an MMA wrapped in a per-thread ELECT envelope takes M64 N32 below HMMA (see Producer and consumer pipelines), and sparse TS reaches 200 % of the dense peak at N32 on the small-batch table below since sparse counts the logical K [E0590].

### Best configuration per SM for a small batch

Cycles per MMA with the percentage of the dense per-SM peak in parentheses. The percentage does not depend on the kind, sparse counts the logical K, a dash means not measured, 715 means illegal, and the batch is on N with the weights on A at 128 rows per SM unless noted [E0590].

| configuration | N=8 | 16 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|
| cg1 SS M128, A and B from smem every MMA | 39 (10.3) | 39 (20.5) | 39 (30.8) | 40 (40.0) | 44 (54.5) | 48 (66.7) |
| cg2 SS M256, each SM fetches its own 128 A rows | 715 | 39 (20.5) | 715 | 39 (41.0) | 41 (58.5) | 43 (74.4) |
| cg2 SS M128, 64 rows per SM | 715 | 19 (21.1) | 715 | 21 (38.1) | 23 (52.2) | 25 (64.0) |
| .ws SS M128, plain | 715 | 715 | 715 | 715 | 715 | 48 (66.7) |
| .ws SS M128 with B_KEEP, all-reuse steady state | — | 715 | — | 715 | — | 39 (82.1) |
| cg1 SS M128 with A_KEEP, same A on consecutive MMAs | 8 (50.0) | 9 (88.9) | — | 16 (100) | — | 32 (100) |
| cg1 TS M128, A resident in TMEM | 8 (50.0) | 9 (88.9) | 12 (100) | 16 (100) | 24 (100) | 32 (100) |
| cg1 TS M128 with a fresh UTCCP 128x256b A tile per MMA | 66 (6.1) | 68 (11.8) | — | 72 (22.2) | — | 80 (40.0) |
| cg1 TS M128, block-scaled kinds | 12 (33.3) | 12 (66.7) | 12 (100) | 16 (100) | 24 (100) | 32 (100) |
| cg2 TS M256, all kinds | 715 | 12 (66.7) | 715 | 16 (100) | 24 (100) | 32 (100) |
| cg2 TS M128, 64 rows per SM | 715 | 13 (30.8) | 715 | 14 (57.1) | 16 (75.0) | 18 (88.9) |
| sparse 2:4 A, cg1 SS M128 | 39 (20.5) | 40 (40.0) | 44 (54.5) | 48 (66.7) | 56 (85.7) | 64 (100) |
| sparse, cg1 TS M128 | 9 (88.9) | 10 (160) | 12 (200) | 16 (200) | 24 (200) | 32 (200) |
| sparse, cg2 SS M256 | — | 39 (41.0) | — | 43 (74.4) | 47 (102.1) | 51 (125.5) |

- **A from smem every MMA.** cg2 SS M256 is best at N32 and N48, at 41.0 % and 58.5 %; at N64 .ws M128 plus B_KEEP gives 82.1 % if every MMA reuses one activation tile, and otherwise cg2 SS M256 gives 74.4 %. At N16 every dense SS option gives 20.5 to 21.1 %, and no bf16 SS .ws option exists below N64, since B_KEEP never ran there and is inferred illegal from plain .ws [E0591].
- **A not re-fetched.** cg1 M128 gives 50 % at N8, 88.9 % at N16 and 100 % at N at least 24, the only dense option above 66.7 % at N at most 24, and cg2 TS M256 ties it from N32. For block-scaled kinds, A_KEEP in SS beats block-scaled TS at N16, at 9 cycles against 12 [E0591].
- **Operand supply is not free.** A fresh M128 A tile is 4096 B at 32 B per row for every kind; supplied by UTCCP 128x256b before every TS MMA it costs 66, 68, 72, 80, 96 and 128 cycles per MMA at N8 to N256, slower than SS M128 at every N at most 128 [E0591].

The second table has the batch on M with 32 or 64 rows per SM and the weights on B [E0590].

| configuration | rows/SM | N=64 | 128 | 256 |
|---|---|---|---|---|
| cg1 SS M64 | 64 | 32 (50.0) | 64 (50.0) | 128 (50.0) |
| cg1 TS M64, or SS M64 with A_KEEP | 64 | 32 (50.0) | 64 (50.0) | 128 (50.0) |
| .ws SS M64 | 64 | 32 (50.0) | 48 (66.7) | 80 (80.0) |
| .ws TS M64 | 64 | 28 (57.1) | 44 (72.7) | 76 (84.2) |
| .ws SS M64 with B_KEEP, weights reused across at least 2 activation tiles | 64 | 23 (69.6) | 32 (100) | 64 (100) |
| .ws SS M32 | 32 | 28 (28.6) | 44 (36.4) | 76 (42.1) |
| .ws SS M32 with B_KEEP, same reuse | 32 | 15 (53.3) | 18 (88.9) | 32 (100) |
| cg2 SS M128, 64 distinct rows per SM | 64 | 25 (64.0) | 32 (100) | 64 (100) |
| cg2 TS M128 | 64 | 18 (88.9) | 32 (100) | 64 (100) |
| reference: cg1 SS M128 | 128 | 48 (66.7) | 64 (100) | 128 (100) |

cg1 M64 is capped at 50 % by the N/2 term, and A_KEEP does not lift it at N at least 64. At 64 rows per SM the 100 % options are cg2 M128 and .ws M64 plus B_KEEP at N at least 128, with cg2 M128 there in SS at N at least 128 and in TS at N at least 80, where it needs 128 distinct rows per SM pair, and at 32 rows only .ws M32 plus B_KEEP exceeds 50 %. Without operand reuse the best single-CTA options at 64 rows are .ws SS M64 at N256 (80 %) and, with A held in TMEM, .ws TS M64 at N256 (84.2 %). Sparse is left out, because its compressed operand is A, the batch side here.

Further B200 checks:

- **Mixed W4A8 runs at the K=32 peak.** W4A8, e2m1 weights times e4m3 activations, is bit-exact at M128 N16 with 0 of 2,048 mismatches, and TS M128 N256 runs at 128.0 cycles per MMA, 8,192.0 MAC/SM/cy [E0625].
- **Block-scaled int4 runs at the K=64 peak.** UTCOMMA.4X with ue4m3 or ue8m0 scales, for int4 times int4 and int4 times e2m1, is value-exact at N16 with 0 mismatches and runs at 128.0 cycles per MMA, 16,384.0 MAC/SM/cy, at N256 [E0625].
- **Live refill of A is exact for W4A8 and sign-magnitude int4 (UTCOMMA.4X format 0).** All 40 configurations at N8 to N128 had 0 mismatches: TS with A resident in TMEM, TS with A refilled into a double buffer by four warps' STTM or by one warp's UTCCP, and SS rotating through four A and B tiles [E0637].
- **The refill loop's rates are issue-bound, not pipe rates.** The loop reloads its descriptors from local memory before every MMA, so TS with resident A issues one MMA every 170 to 188 cycles at every N, which gives 2,929 MAC/SM/cy for W4A8 and 5,824.4 to 5,828.5 for int4 at N128 [E0637]. SS takes 153 to 192 cycles per MMA, which gives 2,878.2 to 3,193.2 and 5,705.6 to 6,257.8 MAC/SM/cy at N128 over the two repeats [E0637]. The TS pipe rate of these kinds below N256 was not measured.
- **In that loop, STTM refill beats UTCCP refill.** TS refilled by STTM takes 316.53 to 409.53 cycles per MMA against 451.47 to 486.84 by UTCCP, in all 20 pairs of format, N and repeat, while refill timed alone is unreliable, with repeats up to 48 % apart [E0637]. The same harness's R2UR result is in section 2.12 of [tcgen05-isa](tcgen05-isa.md).
- **Folding a narrow bf16 matrix into an M128 N8 SS MMA costs the same 8 ways or 4 ways.** A 16-row K1024 matrix folded 8 ways and a 32-row K512 matrix folded 4 ways, with the same weight bytes and 8 MMAs per repetition, take 312.0 cycles per repetition, 39.0 per MMA, in all four B layouts tried, packed or zero-padded [E0637].
- **LDTM, STTM and SS N128 MMAs slow each other.** LDTM goes from 33.53 to 34.81 cycles per op and the MMA from 114.0 to 115.91, and STTM from 90.0 to 97.47 and the MMA from 114.0 to 125.66 [E0625]. Two independent CTAs on one SM each pass 128 of 128 checks, taking 6,263 and 6,340 cycles with 92.2 % execution overlap [E0625].

### Supplying A: UTCCP and STTM

An A tile is 8 TMEM columns for every kind, at 32 B per row: bf16 at K=16, E4M3 at K=32 and E2M1 at K=64 [E0548][E0590]. B300 at K=96 takes 12 columns [E0590 B300]. One UTCCP 128x256b stages the tile in 64.000 cycles per copy, and a single copy completes in 112 cycles [E0590]. The MMA's A read waits for the copy, so TS N8 completes at 149 cycles when the copy feeds A and at 112 when it feeds D [E0590]. Copy and MMA alternate 1:1 in steady state, and the pair of TS N8 and a 128x256b copy costs 66 cycles against 72 serial and 64 parallel [E0591].

**Refill every k MMAs** for bf16 M128 N32, PTX-built [E0548]:

| MMAs per refill | 1 | 2 | 4 | 8 | stationary |
|---|---|---|---|---|---|
| cy/MMA | 83.92 | 45.88 | 31.82 | 23.83 | 15.82 |
| MAC/SM/cy | 781 | 1428 | 2060 | 2750 | 4143 |

A loop that pays a UTCCP copy and a synchronisation per MMA loses in TS, at 781 against 1638 for SS and 1024 for HMMA. TS beats SS from about four MMAs per refill at N32, and at N128 the copy cost vanishes by four. One resident A tile serving several MMAs is what makes TS worthwhile: with the tile staged by STTM at 4.34 to 4.66 cycles and the synchronisation paid once per group, a TS loop wins at every cell, including bf16 N16 at 896 against 840 for SS (the T = 32 table below, whose A operand was effectively already on chip) [E0548][E0549][E0551].

**From registers by STTM.** An A tile crosses into TMEM in 4.34 to 4.66 cycles [E0549]. All four warps store in parallel, each into its own 32 lanes at offset (warpid*32) << 16 [E0549][E0590]. With 4 warps the stores peak at 1024 B/cy per SM, and a PTX loop reached 86 to 92 % of that peak: 4096 B takes 4.34 to 4.66 cycles (x8), 8192 B takes 8.7 to 9.3 (x16) and 16384 B takes 17.3 to 18.6 (x32) [E0549]. Put a whole STTM burst in one asm block, because one block per store makes ptxas re-materialise the operand tuple and adds eight IMAD.MOVs per STTM [E0549]. A TS MMA issued right after 3 or more queued STTM.x8 read the old A in 15 of 16 cells, because the stores land late; a fence that the MMA waits on, a commit and wait, or an 8-cycle NOP gap ordered them, the gap tested at 4 queued STTMs only [E0591]. With one STTM.x8 from warp 0, or 0 to 2 queued ahead, the MMA read the new A in every cell, but only warp 0 wrote, nothing else used TMEM, no MMA was in flight and each cell ran twice at N8 and N256, so this is a timing margin and not a guarantee. Always put tcgen05.wait::st and a fence (or a commit and wait) between staging and the MMA [E0591]. Whether ptxas makes the MMA wait on wait::st in compiled code is not known.

**cta_group::2 TS never beats the best cta_group::1 per SM.** M256 N16 costs 12 cycles against 9 for cg1 TS M128, and they are equal from N32 [E0590][E0591]. At a matched 64 rows per CTA, cg2 M128 TS beats cg1 M64 TS by 1.14× to 2.0× at N32 to 128 and loses at N16 (13 against 9) [E0548][E0590]. cg2 TS N16 runs at 13 cycles at M128 and 12 at M256, so there is no "N at least 32" shape floor, and PTX and CUTLASS may assert narrower shapes than silicon accepts; the observed shape law and SASS-level traps are on [tcgen05-isa](tcgen05-isa.md).

### Producer and consumer pipelines

**Emit the stream address-free, under one elect.sync per burst.** Under a threadIdx.x == 0 guard, ptxas wraps each MMA in a five-instruction ELECT-and-branch envelope, worth up to 21 cycles per MMA at M64 and nothing at N128 where the datapath binds, so M64 N32 gives 745 MAC/SM/cy and loses to HMMA [E0539]. The CUTLASS idiom has no C-level guard: one elect.sync at the top of one asm block, every MMA predicated on it, which gives back-to-back UTCHMMA. One election per MMA in its own asm block runs at 18.17 cy/MMA and emits 64 UTCHMMA for 32 MMAs, and one election per burst of 32 runs at 9.56 cy/MMA and emits 32 [E0539][E0552]. These are PTX-level results that were not re-timed at the SASS level. Put a burst and its commit in one asm block.

**Elect one lane for the commit.** mbarrier arrivals equal UTCBARs executed, so initialize the barrier with a count of 1 per committing thread: an elected commit gives 1, a whole warp gives 32, and an elected commit on a count-32 barrier never completes [tcgen05-isa](tcgen05-isa.md)[E0598]. Issue costs 2 cycles and stalls 10 to 106 cycles only when the tcgen05 queue is backed up, and the arrival comes about 46 cycles after the last queued MMA completes [E0590][E0591]. It is cheap to issue but not to wait on: in a refill loop with work in flight it costs 61.75 cycles [E0551]. Two commits to a count-1 barrier before its wait complete two phases, and the first phase's parity wait hangs [E0591][E0598].

**Commit and wait once per stream, not once per MMA.** One SS MMA completes 88 + N/2 cycles after t0 at M64 and 104 + N/2 at M128 for f16, bf16 and tf32 through commit and wait, likewise on B300 [E0590][E0591]. TS bf16 and tf32 cost 78 cycles for N at most 24 and then 70 + N/2, e4m3 costs 77 and then 69 + N/2, and s8 costs 84 and then 75 + N/2, while block-scaled TS at M128 costs 77 for N at most 16, 72 + N/2 for N24 to N128 and 74 + N/2 from N136 [E0590][E0591]. A dependent chain into one accumulator costs the same as a stream, slope 24.00 cycles at bf16 M64 N32 [E0544], and the D-to-D interval is at most 8 cycles [E0590]. tcgen05.ld does not wait for MMAs in flight and races them [E0038][E0590].

**The refill loop pays for synchronisation, not for data movement.** A loop that loads a tile, stores it to TMEM, fences, runs the MMAs and waits on an mbarrier before reuse costs about 490 cycles per tile at M128 N16 with the tile in registers: 490.9, 489.0, 492.0 and 533.9 cycles per tile for 1, 2, 4 and 8 MMAs per tile, about 100× the 4.34 to 4.66-cycle data movement, and about 100 of the 490 cycles are the per-tile mbarrier re-init [E0549][E0551]. Loading the tile in the loop adds about 55 to 70 cycles per tile (546.4 against 490.9 at bf16 with one MMA per tile), but the loop cycles over a 16 KiB set with default-cached ld.global, so these loads are L1 hits, not L2 hits [E0549]. Double buffering is worse, with NVFP4 at 512.1, 529.3, 584.0 and 713.0 cycles per tile, because tcgen05.commit retires all the warp's prior tcgen05 work, so the second buffer's barrier cannot complete before the first buffer's MMAs [E0549]. Let every thread probe the mbarrier: restricting the probe to warp 0 costs 35.1 cycles per tile and to one thread 38.4, against 33.9 for all threads, because the fan-out barrier then waits on one thread [E0551].

**Amortise over T distinct tiles per sync group.** An A tile is 8 of TMEM's 512 columns, so stage T tiles and pay the sync once per group. The cost per tile falls from 385 to 62 to 34 cycles as T goes from 1 to 8 to 32, and an added tile costs about 22.9 cycles [E0551]. T of about 28 for bf16 and 20 for NVFP4 were the best measured. A warp-specialised producer and consumer loop beats a serialised one by 1.6× to 1.7× with fewer tiles per group when the A operand is effectively already on chip, as the paragraph after the table explains [E0552][E0553]:

| kind | N | T = 32, election per MMA | T = 32, election per burst | warp-specialised, S = 2 | SS | warp HMMA |
|---|---:|---:|---:|---:|---:|---:|
| bf16 | 16 | 896 | 1154 | 1884 (T = 28) | 840 | 1024 |
| bf16 | 32 | 1729 | 1849 | 3099 (T = 28) | 1638 | 1024 |
| NVFP4 | 16 | 3468 | 4153 | 6080 (T = 20) | 3361 | — |
| NVFP4 | 32 | 6747 | 7183 | 11287 (T = 20) | 6554 | — |

These are useful MAC/SM/cy for loops whose source code reloads each tile from a 16 KiB, L1-resident set, but the loaded cells cannot have executed one 4 KiB load per tile. One SM's LDG path delivers at most about 126 B/cy even on L1 hits ([memory-hierarchy](memory-hierarchy.md), per-SM table) [E0480][E0585], so a loop that really loads a 4 KiB A tile per MMA is capped at about 32 cycles per tile: 1024 MAC/SM/cy for bf16 N16, 2048 for bf16 N32, 4096 for NVFP4 N16 and 8192 for NVFP4 N32 [U: re-analysis of E0553]. The warp-specialised column implies 176 to 236 B/cy, 1.4× to 1.9× that cap, and the serialised bf16 N16 and NVFP4 N16 cells imply 144 and 130 B/cy [U: re-analysis of E0552, E0553]. ptxas very likely removed most loads: in E0553 every LDG of a group writes the same registers before one STTM block reads them, in E0551 and E0552 tiles t and t+4 load the same address with no store between them, and no SASS was archived to count the LDGs. Read the table as a TMEM-staging and MMA ceiling with the operand already on chip, not as a rate with the weights loaded [E0551][E0552][E0553]. Reading a distinct resident A tile per MMA is free: 32 distinct tiles cost 9.56 cycles per MMA against 9.52 for one reused tile, a scrambled order costs nothing, and 56 distinct tiles (224 KB) cost 9.54 [E0552][E0554]. A third buffer is slower by 28 to 32 % at the same T, for example 30.41 against 23.79 cycles per tile for bf16 N16 T18, because the consumer's burst grows, so use two buffers and the largest T TMEM allows [E0554]. Whether an LDG, cp.async or TMA producer can feed a TS loop from L1, L2 or DRAM at these rates was not measured.

**These loops measure per-SM compute ceilings, not decode speeds.** They are PTX-built and ran one CTA on one SM with uniform data and a 16 KiB weight footprint resident in L1, and most of their in-loop loads were probably removed by ptxas. At 148 SMs, bf16 N16 at 1884 MAC/SM/cy would need about 68.5 TB/s of weights, about 9× B200's HBM, so the numbers do not predict a decode GEMV, which is bound by memory [E0553].

**Folding a narrow matrix into an M=128, N=8 cg1 MMA trades row replication against MMA iteration count.** Mapping 32 real rows across 4 K-stripes or 16 rows across 8 K-stripes lets a narrow matrix fill M128 [U]. On B200, zero-padded and packed B lanes cost the same (small-batch section) [E0637].

### Reading the accumulator out of TMEM

Reading TMEM takes max(11, 10 + U/2) cycles from issue to dependent issue, where U counts 32x32b column units. Each sub-partition moves at most 2 U per cycle, so the SM's 1024 B/cy needs all four sub-partitions busy [E0590]. In the harness frame, where the window opens with a CS2R clock read and closes with an IADD3 that depends on the LDTM, the law reads max(19, 18 + U/2) [E0591]. One warp gets 256 B/cy and one sub-partition is capped there. A 32x32b.x32 LDTM runs at 16.000 cycles per warp with one warp, 32.000 with two warps on one sub-partition and 16.000 with one warp in each of four sub-partitions [E0590]. 16x256b moves 256 B/cy per SM, a quarter of the 32x32b rate, while 16x64b and 16x128b move 512 B/cy per SM [E0590].

The issue costs are: STTM issue 9 cycles, FENCE.VIEW.ASYNC.T 2, LDTM issue 2, the wait to consume 12 for a total of 14, and wait::ld with nothing outstanding 2 [E0590]. Do not read per MMA, because tcgen05.ld races an MMA that is still in flight. The columns of an SS M128 N256 MMA become visible at 2 columns per cycle, and column 0 is visible to an LDTM within 44 cycles of t0 in the poll frame, but the commit completes at 222 cycles, so an early read is a race and not a result [E0038][E0590]. Wait for the commit, then read in one burst.

### TMEM allocation and occupancy

alloc, dealloc and relinquish_alloc_permit are warp-collective (.sync.aligned), so issue them from a whole converged warp [E0598]. E0038 reports that a single-thread guard deadlocks, which was not re-tested [E0038]. Alloc cta_group::1 for 32 to 512 columns costs 216 cycles, a second alloc in the same CTA 203 to 204, dealloc 180 to 181, and relinquish about 15 cycles of issue; a cta_group::2 alloc costs 363 cycles on rank 0 and 597 on rank 1 including the hand-off, and a cta_group::2 dealloc 266 [E0590]. An alloc time that includes a cold parameter load takes about 2.4k cycles even with no alloc, and FIND_AND_SET.ALIGN costs 39 cy/op back to back [E0590].

**The allocation permit gates CTA admission.** A kernel that can allocate gets a new CTA on an SM only while no resident CTA holds its alloc permit: without relinquish, 0 of 148 SMs had overlapping CTAs even with no alloc executed, and the next CTA's first clock read came 1118 to 1420 cycles after the previous CTA's dealloc [E0590]. With relinquish all 148 overlap, two 256-column allocations per SM run at TMEM bases 0 and 256, the most CTAs alive at once were 7 to 9 at 32 columns (limited by smem), 5 at 128 and 2 at 512, and with 512 columns the second CTA's alloc spins for about 199,000 cycles and returns 58, 183 and 269 cycles after the holder's dealloc; an alloc that cannot fit spins forever in the NANOSLEEP retry loop, which is a hang [E0590].

## B300 differences and K=96

**B300 equals B200 cycle for cycle on every MMA cell tested**: 303 1-CTA cells, 25 of 25 cta_group::2 K=64 cells and 180 of 180 fields on the FP4 K=64 ladder, apart from K=96 FP4, and the ratio of the loaded SM clocks is 1.033 to 1.034 (B300 at 1.9047 GHz, B200 at 1.8427 to 1.8441 GHz, both with uniform 1.0 fills) [E0599], but a B300 to B200 wall-time ratio for the same build under sustained load was not measured. The other cells were measured on B200 only and are unverified on sm_103a [E0590 B300][E0591 B300][E0599].

**K=96 raises the FP4 peak by 1.5×.** It is selected by idesc bit 31 on the ordinary UTCOMMA word, whose legality and descriptor semantics are on [tcgen05-isa](tcgen05-isa.md) [E0590 B300]. The cost follows cy = max(F, smem_bytes/128, N/2), with smem_bytes = (SS ? M·K/2 : 0) + N·K/2. At M128 this gives SS K64 max(39, 32+N/4, N/2), SS K96 max(F, 48+3N/8), TS K64 max(12, N/2) and TS K96 max(F, N/2). The fitted floors F are 59 cycles for SS nvf4, 55 for SS mxf4, 18 for TS nvf4 and 14 for TS mxf4 [E0590 B300]. The law scores 117 of 117 cells [E0590 B300], and at SS N192 and N256 it gives 120 and 144 cycles where a simple 1.5× of K=64 would give 144 and 192. The smem reading is an inference [U], the same 128 B/cy operand read as the dense SS law.

| N | 8 | 16 | 24 | 32 | 48 | 64 | 96 | 128 | 192 | 256 |
|---|---|---|---|---|---|---|---|---|---|---|
| SS nvf4 K96 | 59 | 59 | 59 | 60 | 66 | 72 | 84 | 96 | 120 | 144 |
| SS K64 | 39 | 39 | 39 | 40 | 44 | 48 | 56 | 64 | 96 | 128 |
| TS nvf4 K96 | 18 | 18 | 18 | 18 | 24 | 32 | 48 | 64 | 96 | 128 |
| TS K64 | 12 | 12 | 12 | 16 | 24 | 32 | 48 | 64 | 96 | 128 |

- The peak is 24576 MAC/SM/cy, 1.5× the K=64 peak, reached by cg1 TS at N at least 48 (mxf4 also at N32), by SS with A_REUSE.A_KEEP at N at least 24, by cg2 M256 TS at N at least 48 (mxf4 also at N32) and by cg2 M256 SS at N at least 192, while plain cg1 SS peaks at 21845 at N256. That is about 13.9 PFLOP/s of dense FP4 against 9.2 for K=64 at the 1.905 GHz uniform-fill clock, and a random-data GEMM at the power cap runs lower [E0591 B300][E0599][E0588][E0589].
- **Holding A in the collector** makes K=96 cost N/2 where a datapath scaled by K would give more: at N64, K=96 with A kept costs 32 cycles against 72 plain. Its A_KEEP floor is 10, 10 and 12 cycles at N8, N16 and N24 for nvf4 and 9, 9 and 12 for mxf4, while the K=64 floors are 8.07, 9 and 12 for both kinds, so SS with A kept does not cost exactly what TS costs on B300 FP4 [E0591 B300].
- The per-SM cost is the same for 1, 2 or 4 issuers, and the A_KEEP benefit is lost with 2 or more issuers: K96 N64 goes from 32 to 72 cycles and K64 from 32 to 48 [E0590 B300].
- **K=96 with cta_group::2** needs M256. SS K96 runs 3 to 6 cycles over the per-CTA law max(48+3N/16, N/2), while TS runs at N/2 from N48 (mxf4 also at N32). The mechanism of the SS excess is unknown [E0590 B300][E0591 B300].
- **Latency.** SS K96 costs 120 + N/2 in 18 of 20 cells and 124 + N/2 for nvf4 at N192 and N256. SS K64 costs 102 + N/2 in 20 of 20, as on B200. The mxf4 SS penalty is a constant +18 cycles from N8 to N256, which is not the B bytes and is inferred not to be the A fetch. On cg2 M256 rank 0, SS K96 minus K64 is +20 cycles at N64, N128 and N256 for both kinds, and the TS difference is +2 to +8 cycles [E0591 B300].
- FP4 K=64 single-MMA latency is not lower on B300 than B200: 134 cycles at N64 and 230 at N256, with LDTM polling in agreement [E0590 B300].
- **At K=96 N192, TS and SS with A kept reach 1.50 times the K=64 rate.** TS reaches 23,567 MAC/SM/cy and SS with A_KEEP 23,439, and the mxf4 and nvf4 checks at N8 to N192 had 0 mismatches against an exact reference [E0638]. Every value in these data is exact in FP32, so that check cannot test the LAW-O accumulation law [E0638]. Data whose large chunks cancel show B300 following LAW-O at F=35 at K=64 and K=96, as section 4 of [tcgen05-isa](tcgen05-isa.md) gives [E0650].
- **Compute each STTM and LDTM warp's lane base as 32(w%4).** Warp w reaches only the 32 lanes from there, so any four warps with distinct w%4, such as warps 0 to 3, cover all 128 lanes [U: PTX ISA]. E0638's passing B300 refill ran its STTM producers on warps 0 to 3 and the MMA on warp 4, and one STTM refill per 4 MMAs reached 11,353 MAC/SM/cy at K=96 N192, while a refill alone took 242 to 244 cycles [E0638].
- **On B300, run int8 GEMMs as kind::f16 on operands widened to bf16 (trick 22).** ptxas rejects kind::i8 [E0038], and whether B300 has int8 tcgen05 hardware is not known (Not known below). The widened MMAs match int32 exactly, 0 of 2,048 mismatches at M128 N16, up to K=1024, and at K=2048 worst-case inputs need K=1024 chunks summed in int32 [E0638]. The rate is 3,902.6 MAC/SM/cy at M128 N256, 15.50 times the 251.8 MAC/SM/cy of IMMA.16832 at 8 warps per SMSP [E0638].
- **Format code 0 in UTCOMMA.4X reads sign-magnitude int4 on B300 too (trick 23).** It is bit-exact at K=64 and K=96 and reaches 15,846 MAC/SM/cy at K=64 and 23,746.9 at K=96, both TS N256 [E0638].

## Not known

- The emulated per-warp fp8 rate on B200 and B300, because ptxas hoists the emulation out of a timing loop [E0388].
- The HMMA.SP rate for sparse warp MMA on B300 and GB202; only B200 was timed [E0634].
- Where between 7 and 10 register reads the HMMA co-issue charge starts, and the co-issue cost of the 1-cycle FMA class [E0536].
- The per-warp block-scaled fp4 rate on B200 and B300, which was not measured [E0590].
- The exact D-to-D interval, known only to be at most 8 cycles [E0590].
- Whether B300 has tcgen05 int8 hardware. A UTCHMMA word binary-edited to the int8 kind (bit 72) traps with 715 while the bf16 control runs, but no control separates the opcode from the idesc [E0591 B300]. E0638's probes, which kept no error code, do not settle it either (section 4 of [tcgen05-isa](tcgen05-isa.md)) [E0638].
- The refill-loop probes of about 161 cycles, what grows with T in a warp-specialised loop, and the steady state of a TS refill that waits [E0551][E0553][E0554]. E0637's issue-bound refill loops in the small-batch section answer the last only in part [E0637].
- Whether one tensor unit per SMSP is the real topology. That reading is an inference from the flat per-SM total above one warp per SMSP [E0039][E0605].
- DMMA on GB202 is unverified: the source is not in the repository, and the figures in circulation (175 cycles latency, 146 cycles throughput for a bare DMMA.8x8x4) are tier U [U].
- Whether a chip-scale decode kernel fed from DRAM behaves like these per-SM ceilings. The refill loops were one CTA on one SM with the weights resident in L1 and most in-loop loads probably removed by ptxas [E0553].
- The B300 to B200 wall-time ratio for one build under sustained tensor load, where the candidates were 1.047, 1.033 and 1.034 [E0599].

