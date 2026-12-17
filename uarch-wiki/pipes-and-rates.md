---
updated: 2026-12-17
---
# Pipes and rates

A Blackwell SM has four scheduler partitions, called SMSPs, and each issues at most one warp instruction per cycle to one execution pipe, so an SM issues at most four. A warp is a group of threads that execute an instruction together, and a pipe is one execution unit that accepts work at a fixed rate. Rates are warp instructions per SM per cycle, or cycles per warp instruction (cycles per op), on the B200 (sm_100a), B300 (sm_103a) and RTX PRO 6000 Server Edition (sm_120a, GB202). A rate is for a solo warp at the chip's SM clock unless a cell or sentence says otherwise. Uncited rate-table cells are a 32-warp body-patch count in NVIDIA Nsight Compute (NCU) on one SM from a source not in this repository, so they are untrusted [U].

## Pipe classes and issue rates

All arithmetic runs on one of thirteen pipe classes: fma, fmaheavy, alu, xu, fp64, lsu, adu, cbu, uniform, tensor, tex, misc and no-pipe. The opcode-to-pipe map is the pipe catalog [U: pipes.json]. The XU runs transcendentals and bit operations, the ALU integer logic and compares, the FMA port FP32 and packed FP, the uniform pipe operations on uniform registers (UR), and the LSU shared and global memory and, on sm_103a, SHFL.

| pipe class | B200 | B300 | GB202 |
|---|---|---|---|
| fma light: FFMA, FADD, FMUL, FHFMA | 4.0 | 4.0 | 4.0 |
| fma packed: HFMA2, HADD2, HMUL2, HFMA2.BF16, FFMA2 | 2.0 | 2.0 | 2.0 |
| fmaheavy only: IMAD, IMAD.SHL | 2.0 | 2.0 | 2.0 |
| IMAD.WIDE, IMAD.HI | 1.0 | 1.0 | 1.0 |
| alu light: FSEL, FSET, ISETP, FMNMX and similar | 1.97 | 1.97 | 3.87 |
| alu heavy | 2.0 | 2.0 | 2.0 |
| xu: MUFU, POPC, FLO, BREV | 0.5, measured for MUFU.RCP [E0634] | 0.5 for MUFU.RCP [R0045] [E0652]; MUFU.EX2 0.847 at one warp per SMSP and 0.992 at two [E0638] | 0.5 [U] |
| fp64 | about 1.97 [U] | about 0.06 for DFMA with register sources [R0047], about 0.05 for DADD, DMUL and DFMA with an immediate, one warp [R0004] | 2 to 32 warps, board not recorded: 0.0625 for DFMA with register sources, 0.0526 for DADD, DMUL and DFMA with an immediate [E0639] |
| lsu: LDS, STS | 128 bytes per SM per cycle for conflict-free accesses, which is 1.0 for 32-bit and 0.25 for 128-bit, reached by LDS from two warps and by STS from about eight [E0365] | the same [E0365] | 0.2 to 0.5 at one shared address [U] |
| uniform: UIADD3, ULOP3 (UMOV with an immediate and the no-yield bit set reaches 4.0 on B300 [R0040], see below) | 2.0 [E0384] | 2.0 [E0384] | 4.0 [E0384] |
| tensor: warp HMMA.16816 | 0.5 dense [E0604]; sparse HMMA.SP.16832 0.4389 at 3 warps per SMSP [E0634] | 0.5 dense [E0604]; at 2 to 8 warps per SMSP, 0.4999 to 0.5001 in E0605's loop [E0605], and 0.4923 to 0.5006 by slope when it was re-run on all 148 SMs [E0652]; E0638's one-CTA loop reached 0.466 to 0.475 by its slowest warp's loop time [E0638], which does not bound the pipe [E0652] | 0.25 [E0604] |

A solo warp issues one XU op every 8.00 cycles [E0421, R0003], and the XU is one unit per SMSP. On B300 one MUFU.RCP warp per SMSP kept that interval in per-warp medians, 0.500 warp instructions per SM per cycle in sum [R0045]. On one B300 SM, a loop of 8 independent chains per warp, with an FMUL after each MUFU.RCP, reached 0.4295 MUFU.RCP per SM per cycle by slope at one warp per SMSP, 0.4964 at two and 0.4996 to 0.4999 at 4 to 8 [E0652]. Two warps on one SMSP split that SMSP's acceptance fairly, at 15.98 and 15.82 cycles per op with aligned probe windows [R0047]. The skewed-window pair figures that look faster are in [known-wrong](known-wrong.md). On B200, MUFU.RCP in hand-written SASS reached 0.4987 to 0.4991 warp instructions per SM per cycle at 4 and 8 warps per SMSP [E0634]. That one warp per SMSP suffices there is inferred from the 8.00-cycle solo interval [U: inference]. A PTX loop with an FADD beside each MUFU.RCP reached 0.4867 MUFU.RCP per SM per cycle with one warp per SMSP, 0.4987 with two and 0.4998 with four on one B200 [E0647]. Its stall fields alone cap one warp at 0.4990, so it does not decide whether one warp per SMSP reaches the peak [E0647]. ptxas wraps a non-ftz rcp.approx.f32 in FSEL range checks, and that PTX peaked at 0.4704, while the .ftz form compiles without FSEL, though ptxas folds a chain of .ftz calls [E0634] [E0647]. On B300, MUFU.EX2, which issues every 4 cycles [E0338], scaled 4.00 times from one SMSP to four with one warp on each [E0638]. GB202's 0.5 XU figure is unverified [U].

Per SMSP, B200 and B300 accept fma at 1.0 per cycle, alu at 0.5, fmaheavy at 0.5 and uniform ALU ops such as UIADD3 and ULOP3 at 0.5, measured with CS2R ladders, the table divided by four [E0381, E0384]. On GB202 the uniform pipe accepts 1.0 per SMSP, and its 1-cycle ALU subclass also accepts 1.0. [issue-and-stalls](issue-and-stalls.md) covers the issue cadence and the stall and scoreboard fields.

- **Uniform.** UIADD3 and ULOP3 run at 2.000 cycles per op for one warp on B200 and B300, and at 3.882 each at two warps per SMSP, which is 0.515 per cycle, so the acceptance is 0.5 per SMSP. GB202 runs them at 1.000 solo and at 2.000 with two warps, so it accepts 1.0 per SMSP [E0384]. Mixed into an FFMA stream, a uniform op costs only its issue slot on all three while uniform ops are at most half of the stream [E0384]. Beyond half the stream on B200 and B300, the 0.5 per SMSP acceptance binds, so one FADD plus U UIADD3 takes max(1 + U, 2U) cycles, which is 1, 2, 4 and 8 for U = 0, 1, 2 and 4 with the no-yield bit set. GB202 takes 1 + U [E0103, E0099].
- **ALU light** is about twice as fast on GB202 as on B200 and B300, and the reason is not measured [U].
- **IMAD.HI** on B300 takes 5 cycles per warp instruction for one warp with all-register operands, and about 4 with an immediate or uniform addend [E0566]. One such warp per SMSP would give 0.8 per SM, so the table's 1.0 is not confirmed. What limits IMAD.WIDE and IMAD.HI is not measured.
- **VIADD** goes to the FMA port, where the fma and fmaheavy counters count it. NCU showed this on B300 [E0572], and it is unverified on B200. A 2.000-cycle-per-op rate does not decide routing, because HFMA2 sits on fma at 2.0 [R0031].
- **Rate usually follows the pair (mnemonic, data width).** In 141 of 141 modifier probes the modifier changed neither the pipe nor the rate [U: source not in this repository], while 64-bit data halves the rate and conversions move between xu and fp64. This is not a law. HADD2.F32 is fmaheavy-only while HADD2 takes both FMA sub-pipes [E0524]. On B300 MUFU.EX2 issues every 4 cycles and the other MUFU functions every 8 [E0338].

## The no-yield bit sets the single-warp rate

Control-word bit 109 is the no-yield bit. With it set, a warp may keep issuing. With it clear, the warp is throttled.

- **With the bit clear, one warp issues at most once every 2 cycles, whatever the op, on all five measured architectures** [E0006, E0036, E0380, which gives 2.000 for NOP, MOV immediate, IADD3 and FFMA on B200 and B300].
- **With the bit set, the target pipe sets the rate** [E0050, E0381]. On B200 and B300 one warp runs FFMA, FADD and FMUL at 1.000 cycles per op when their source registers are bank-clean (each surplus same-bank source read costs one cycle, see Register-file banks below), IADD3, LOP3, SHF, SEL, ISETP, PRMT, MOV and IMAD at 2.000, and POPC at 8.000. NOP is 1 cycle per op everywhere. The 1-cycle rate holds for the fma-pipe FP32 ops only, because ALU-pipe IADD3 stays at 2.000 [R0001, R0007].
- **GB202's 1-cycle class includes MOV.** MOV immediate, MOV register, FFMA and FMNMX read 2.000 cycles per op with the bit clear and 1.000 with it set, while LOP3 is 2.000 either way [E0468]. Measure a 1-cycle op with the bit set.
- **An immediate move to a uniform register is a 1-cycle op on B300.** `UMOV URd,imm` runs at 1.000 cycles per op with the no-yield bit set, against 2.000 cycles per op with it clear [R0031, R0013]. An alternating IADD3 and UMOV stream runs at 1 op per cycle in total, because uniform ops fill the ALU pipe's dead slots and no stream exceeds one instruction per cycle per SMSP [R0031].

## The FMA port has two sub-pipes on B200

On B200 the FMA port is two 2-cycle sub-pipes, fmaheavy (A) and fmalite (B). One in-order occupancy rule fits all of E0524's single-warp mixed cells to within 1 percent. It is a re-fit of E0524's cycle counts, because E0524's own summed-demand formula fits them only if every scalar FP op is pinned to fmalite [U: re-analysis of E0524]. The cells ran straight-line SASS with one warp per SMSP, the no-yield bit set, stall 1 and 480 independent instructions [E0524]. The rule is:

- **Each sub-pipe is busy for 2 cycles after it accepts an instruction, and so is the ALU port. The SMSP issues at most one instruction per cycle, in program order, and an instruction waits until the units it needs are free.**
- HFMA2, HFMA2.BF16, HADD2, HMUL2 and FFMA2 need A and B both free in the same cycle, which gives 0.5 per cycle solo. IMAD, IMAD.SHL, IMAD.SHL.U32 and HADD2.F32 need A, which gives 0.5 and leaves B free. FFMA, FADD, FMUL and FHFMA take whichever sub-pipe is free, which gives 1.0. LOP3, IADD3, PRMT, SHF and F2FP take the ALU port, which gives 0.5. F2F.F32.F16 and F2F.F32.BF16 use the XU at one per 8 cycles [E0524].
- **Do not use max(A demand, B demand, ALU demand, issue slots) with free steering.** It predicts 720 cycles for HFMA2:FFMA against 961 measured, and 480 for HFMA2:LOP3:FFMA against 641. The in-order rule predicts about 800 cycles for an untested HFMA2:FFMA:FFMA mix where summed demand predicts 640, so treat other mixes as predictions until measured [U: re-analysis of E0524].

| mix, 1:1 with 480 instructions | cycles | why |
|---|---|---|
| FFMA2:LOP3, HFMA2:LOP3 | 483 | a 2-cycle op's gap slot takes another port's work |
| HFMA2:FFMA, HFMA2:FADD, FFMA2:FFMA, HADD2:FFMA, HFMA2.BF16:FFMA, HFMA2:FHFMA, HFMA2:IMAD, IMAD:FFMA2, HFMA2:FFMA2 | 961 | the packed op holds both sub-pipes for 2 cycles and the other op holds one, so each waits for the other and a pair takes 4 cycles |
| IMAD:FFMA, IMAD:FADD, and HADD2.F32 with FFMA, FADD or FHFMA | 482 | the scalar op takes the free fmalite |
| HADD2.F32 with IMAD, FFMA2, HFMA2 or HADD2 | 961 | both need fmaheavy |
| HFMA2:LOP3:FFMA, FFMA2:LOP3:FFMA at 1:1:1 | 641 | the packed op waits 2 cycles for the FFMA's sub-pipe, so each group of three takes 4 cycles |

- **The limit is pipe occupancy, not the issue port.** With one warp per SMSP, an op that takes both FMA sub-pipes occupies them for 2 cycles, so it issues at most once every 2 cycles. An op on another port fills the gap slot, which gives 483 cycles for a 1:1 mix with LOP3, but a second FMA-side op cannot, and an FFMA2:FFMA mix serialises at 961 cycles. Solo, every packed op and IMAD measures 2.00 cycles per op, so only a mix tells them apart [E0524]. The 2-warp and 4-warp arms of E0524 are not evaluated, because the warps did not overlap for the whole window, so the model is not shown to hold at higher occupancy [E0524].
- **FFMA and IMAD do not serialize on the one fma issue port on B200.** GB202's 32-warp mixes cannot decide the question, because pure FFMA already fills 3.87 of its 4 issue slots [U: review reading].
- **The model covers B200 only, with ops interleaved 1:1 or 1:1:1.** Long blocks of a single op were not tested, and B300 has NCU labels only.

Packed ops use fewer issue slots, not less time:

| op | warp-inst/SM/cy | MAC/lane/inst | MAC/SM/cy | issue slots of 4 |
|---|---|---|---|---|
| HFMA2 (f16x2), HFMA2.BF16, FFMA2 (f32x2) | 2.0 | 2 | 128 | 2 |
| FFMA (f32), FHFMA (f16) | 4.0 | 1 | 128 | 4 |

- **Mixing ALU work with packed MACs pays up to a point.** 240 LOP3 beside 240 MAC instructions add 2 cycles to HFMA2, from 481 to 483, and 242 cycles to FFMA, from 241 to 483. With r ALU instructions per 2 MACs, HFMA2 costs 2 cycles at r at most 1 and FFMA costs 2 + r, so HFMA2 wins by 1.5x at r = 1 and they tie at r = 0 and at r at least 2 [E0524]. Computed here from the cycle counts above.
- **Decode beside the FMA.** F2FP:HFMA2.BF16_V2 takes 482 cycles, which gives 128 MAC/SM/cy with the converts free, and F2FP:FHFMA takes 482 cycles for 64 MAC/SM/cy. The fp4 decode F2FP.BF16.E2M1.UNPACK_B is plain ALU at 2.004 cycles per op solo. It takes 482 cycles beside HFMA2.BF16_V2, HFMA2, FHFMA, FFMA or IMAD, and 962 beside LOP3. Spend a packed FMA's free slot on decode, not on integer address math [E0524].
- **From packed to f32, use ALU bit routes, not F2F.** For the halves of a bf16x2, use LOP3.LUT Rd,Rs,0xffff0000,RZ,0xc0 for the high half, SHF.L.U32 Rd,Rs,0x10,RZ for the low half, or PRMT Rd,Rs,0x5410,RZ. All three are ALU, run at 2.004 cycles per op solo and are free beside FFMA2 at 482 cycles. HADD2.F32 Rd,-RZ,Rs.H0_H0, which converts f16 to f32, is fmaheavy-only at 2.002 solo. F2F.F32.F16 and F2F.F32.BF16 are XU at 8.000 cycles per op, and mixed with FFMA or FFMA2 the stream still takes 1,920 cycles [E0524].

## Pipe parity and the 4/5 rule

A result on the same pipe side needs 4 cycles of issue distance, and a result that crosses between the ALU and FMA sides needs 5. At 4 cycles across the sides the consumer usually reads neither the old nor the new value: a hard zero on B300 [R0033], or the producer's first source or zero [E0592]. IMAD.WIDE breaks the rule both ways. As a consumer it read fresh at 4 even across the sides, from LOP3 and IMAD producers in a solo warp with the no-yield bit clear on B300. As a producer on B200 and B300, its low word reaches a MOV at 3 cycles and its high word needs the usual 5 for IADD3 and MOV but 4 for STG data, and on B300 a solo warp's low word reaches an address operand at 1. [issue-and-stalls](issue-and-stalls.md) has the exceptions table [R0033, E0592, E0595].

| producer and consumer | route | dependency spacing |
|---|---|---|
| FFMA, FMUL, FADD among themselves | FMA-lite and FMA-heavy | 4 cycles within or between them [E0558] |
| IADD3 on GB202 | ALU-heavy and ALU-lite, which runs on FMA-heavy | 4 cycles within one route, 5 between routes [U: unpublished GB202 measurement] |

On B200 and B300, MOV and IADD3 share the ALU side, so all four pairings of MOV and IADD3 take 4 cycles [E0558, R0033]. On GB202 MOV sits on the FMA side, so MOV against IADD3 crosses and needs 5 [E0558]. The GB202 IADD routing model explains why preceding IMAD or LOP3 work changes whether an otherwise identical dependency passes at encoded gap 4 [U: unpublished GB202 measurement]. Individual routes were not observed, so their assignment is an interpretation, and NVIDIA documents ALU-lite as part of physical FMA-heavy [U: Nsight pipeline definitions]. A compiler that cannot guarantee the route reserves 5 cycles.

## XU: MUFU, POPC and bit operations

**Wait on the write scoreboard for every XU consumer.** [issue-and-stalls](issue-and-stalls.md) covers the safe spacing and its conditions. On B300, for one warp with an empty XU queue, the no-scoreboard edge for RCP and POPC is 16 cycles, stale at 15, from one run, and 17 is not excluded, because the producer's stall caps at 15 and the first fresh cell adds a NOP [R0003]. The scoreboard resolves the RCP and POPC result at 18.0 cycles [R0003]. MUFU.EX2 reads fresh already at 14 cycles, the lowest elapsed value probed, so its no-scoreboard edge is at most 14 [R0003]. With XU work queued ahead or more warps per SMSP the safe edge is later, so 16 is not a safe spacing, as [issue-and-stalls](issue-and-stalls.md) gives. B200's figures of 15 cycles raw and 17 resolved [E0421] are unverified, because they come from one not-the-sentinel detector with no committed result file, so whether the difference comes from the chip or the detector is open. On B300 the latency of MUFU.EX2 is in the range 10 to 12 cycles [E0338].

- **There is no interlock within the pipe.** A dependent XU chain at minimum stall runs as fast as an independent one and applies only about half of its n generations, with the other links reading a stale operand, on sm_89, sm_90a, sm_100a, sm_103a and sm_120a, and at odd n the records disagree on the rounding [E0441, E0338, E0421].
- **The solo interval is per chip.**

  | chip | solo interval, cy/op, functions measured | source |
  |---|---|---|
  | B200 | 8.000, byte-identical ladders, all twelve encodable MUFU functions: RCP, RSQ, SQRT, EX2, LG2, SIN, COS, TANH, RCP64H, RSQ64H, EX2.F16, TANH.BF16 | [E0421] |
  | B300 | 8.00, elapsed 8n - 16, RCP, SQRT, RSQ, LG2, SIN and POPC; 4.00 EX2, dependent or not | [E0337, E0338] |
  | L4 | 8.00 | [E0070] |

  On B300, switching between XU ops cost nothing in the one mix measured, a solo-warp rotation of RCP, EX2 and POPC that ran at (8 + 8 + 4)/3 = 6.67 cycles per op without scoreboard waits, and other MUFU pairs are unmeasured [E0338, R0003].
  On GB202 only MUFU.COS was measured [E0421].
- **POPC, FLO and BREV run at 8.000 cycles per op on B200 and B300,** so a popcount costs as much as four integer adds [E0425].
- **MUFU.SQRT results are bit-identical on all five chips at all 16 probed generations** [E0441].
- **On B300, first use costs nothing extra.** A one-warp MUFU chain runs at 8.00 cycles per op from its first op, with no wake-up term and a ladder intercept of -16 cycles [R0003].

The XU is one unit per SMSP, so XU work on different SMSPs scales linearly. On B300 four RCP warps on four SMSPs each keep the solo 8.00 cycles per op in per-warp medians, and the SM aggregate is 0.500 MUFU per cycle, four times the 0.125 MUFU per cycle that one SMSP accepts [R0045]. The solo interval of 8 cycles is the whole acceptance of one SMSP, so two warps on the same SMSP split it fairly at 15.98 and 15.82 cycles per op with 93 % window overlap, and 2 or 4 warps per SMSP add nothing to the SM peak of about 0.5 MUFU per cycle [R0045, R0047].

B300 has a double-rate EX2 path, and B200 does not. Rates are in cycles per op:

| form | B200 | B300 |
|---|---|---|
| MUFU.EX2 (f32) | 8.000 | 4.000 [E0338] |
| MUFU.EX2.F16 | 8.000 [E0421] | 4.016 [E0422] |
| MUFU.EX2.F16x2 | not encodable | 8.000, which is 4 per element [E0422] |
| MUFU.COS, MUFU.TANH, MUFU.TANH.BF16 | 8.000 | 8.000 |

MUFU.EX2.F16x2 saves issue slots, not time, because it replaces two MUFU.EX2.F16 and a PRMT. nvcc 13.4 emits it for ex2.approx.f16x2 on sm_103a only, and the in-repo assembler has no sm_100a encoding [E0421, E0422].

## Conversions and integer divide

**Quantise and dequantise through F2FP, because it is the cheap conversion class.** Rates for 116 conversion forms are sealed [E0281]. The edges were measured with a solo warp [E0422, E0592, E0595]:

| class | forms | rate (cy/op) | result edge in cycles, B200 / B300 |
|---|---|---|---|
| ALU | F2FP.*, I2FP.* (fp8, fp4, tf32, packed half) | 2.0 | 4 to an ALU consumer, 5 to an FMA-side one, GB202 too |
| XU | F2F, F2I, I2F, FRND on 32 bits or less | 8.0 | 16 / 16, and wait the scoreboard |
| FP64 | the 64-bit forms | 8 to 10 on B200, 16 on B300 | 20 / 40. On B300 wait the scoreboard, and on B200 the fp64 scoreboard does not protect values, so space by elapsed cycles [issue-and-stalls](issue-and-stalls.md) |

- F2FP and I2FP are ALU-side producers, with an edge of 4 cycles to IADD3 and 5 to FFMA, HADD2 and HFMA2, on B200, B300 and GB202. This was measured for F16 and BF16 PACK_AB, SATFINITE.E4M3 with MERGE_C (not on B300), F16.E4M3.UNPACK_B and I2FP.F32.U32 [E0592, E0595]. The assembler of record rejects the BF16.E4M3 and BF16.E2M1 UNPACK_B spellings, so their edges are unmeasured, although E0524 timed the E2M1 form's rate. HMMA consumers are untested.
- The XU and fp64 edges come from one detector with one or two forms per class [E0422].
- Rates do not predict edges. A consumer placed by the rate table reads stale in every class.

### Stochastic rounding

- **.RS is genuinely stochastic on B200 for fp16 and bf16.** A midpoint rounds down for some entropy words and up for others, one entropy word gives bit-reproducible results, round-to-nearest on the same input is fixed, and an exactly representable input never moves [E0426]. The fourth register operand is the entropy, not a merge or a mask. Which bits count depends on the target width, so 0x5555 and 0xAAAA split in opposite directions for fp16 and for bf16, which discard 13 and 16 bits [E0426].
- **It costs nothing,** because .RS forms issue at the rate of their non-.RS twins [E0422].
- **It does not exist on sm_120a** according to two toolchains, ptxas with "Feature '.rs' not supported on .target 'sm_120a'" and the in-repo assembler, and it was never run on GB202 [E0422].
- **On sm_103a the store holds a measured F2FP .RS cell and nvcc compiles cvt.rs, but the in-repo assembler refuses the encoding,** a schema gap [E0422, E0426]. Whether it is stochastic on B300 is open.

### Integer divide

No SM has an integer divide instruction. The table gives slopes in cycles per op against a control of the same shape, over rungs of 8, 16 and 32 [E0427]:

| operation | B200 | B300 | net of the 10 cy/op control (an XOR plus an add, of which the divide path holds only the XOR, so the 32-bit net values are about 5 cycles low) |
|---|---|---|---|
| u32 divide | 62.000 | 62.000 | about 52 cycles |
| u32 modulo | 63.000 | 63.000 | about 53 cycles |
| s32 divide, s32 modulo | 66.000 | 66.000 | about 56 cycles |
| u64 divide, u64 modulo | 310.4 | 359.4 | about 300 and 350 cycles |
| f32 divide (IEEE) | 58.4 | 59.4 | not applicable, no XOR on its path |

- 32-bit divide is identical on B200 and B300 to three decimals, the control that lets the 3.79x fp64 divide gap be read [E0424]. Signed divide costs 4 cycles more, for IABS and the sign fixup, and modulo costs within 1 cycle of divide. A dependent IEEE fp32 divide costs 58.4 cycles on B200 and 59.4 on B300 with nothing else on its path, and a u32 divide costs about 57 once its one XOR hop is removed, so the two cost about the same [E0424, E0427] [U: re-analysis of E0427].
- 64-bit divide is a CALL.REL.NOINC to a shared subroutine and costs about five 32-bit divides.
- The 62 cycles for about 10 emitted instructions are latency. The sequence is an I2F seed, then MUFU.RCP, a Newton refinement, an IMAD.WIDE back-multiply and a fix, with every step dependent on the one before [E0425]. That is one XU result plus several fixed hops of 4 cycles on the same side or 5 across sides [E0592].

### Operand values do not change the timing of single instructions

Denormal, zero, infinity and NaN inputs and a denormal result cost nothing at a resolution of 1 cycles per op, on B200 and B300 with 9 to 10 op families each, and B300 read a change of +0.000 in all 33 cells [E0423]. The ops covered were FADD, FFMA, FMUL, FADD.FTZ, FFMA.FTZ, MUFU.RCP, F2I.TRUNC, F2F.F16.F32, F2FP.F16.F32, HADD2 and HFMA2, and for these single instructions FTZ is a numerics choice, not a speed one [E0423]. Sub-cycle effects are not excluded, and fp64 was not run because of a pair-destination fault [E0423].

Compiled code can still depend on values. IEEE fp32 division, which is what `/` on floats compiles to by default, emits an FCHK test and a CALL.REL.NOINC to a slow subroutine for every divide. A dependent chain of divides by 4 cost 58.4 cycles per divide on B200 over runs of 8 and 16 divides, which took the dividend from 4 down to 2^-14 and 2^-30, but a run of 32 divides, down to 2^-62, cost 4,665 cycles on B200 and 4,687 on B300, about 146 cycles per divide on average [E0424, E0427]. The code was the same, so the slow path may have been taken because of the operand values, but 2^-62 is far from the denormal range and no run varied the values alone [U: inference]. Non-ftz rcp.approx also compiles to extra FSEL range checks that cost throughput, as the MUFU.RCP paragraph under Pipe classes and issue rates gives [E0634, E0647].

Packed fp16 buys no math rate: HADD2, HMUL2 and HFMA2 run at 2.0 cycles per op, unmoved by .reuse, while bank-clean FFMA runs at 1.0 with the no-yield bit set, with or without .reuse [E0425, E0281, E0381]. Its value is register and bandwidth density.

## Register-file banks

The register file has two banks chosen by register parity, so register n sits in bank n mod 2 [E0383, R0007]. The same law holds on L4 [E0084 L4]. Modulo 4, 8 and 16 do not matter. FADD R28,R30, FADD R28,R32 and FADD R28,R36 all run at 2.002 cycles per op while FADD R28,R29 runs at 1.004 [E0521]. FADD Rd, R32, R32+k runs at 2.000 cycles per op for even k and 1.000 for odd k [E0383]. H100 shows the same parity law [E0177].

- **Each distinct source in the same bank beyond the first costs one issue cycle, even for a solo warp.** FFMA with three distinct even sources runs at 3.000 cycles per op, two cycles over a bank-clean FFMA at 1.0 with the no-yield bit set. LOP3 and IMAD with three distinct same-bank sources run at 3.000, one cycle over their 2.000 [E0383]. It is a register-read cost, not an FMA-pipe cost, and a register repeated across slots is read once.
- **The extra read costs a cycle only when the reads bind.** On B200, cycles per op = max(pipe floor, stall count, reads in the busiest bank), and the formula is exact at stall counts 1 to 5 and 8 [E0529, E0531]. From a stall count of 3 up, a 3-way bank conflict and the .reuse that fixes it both cost nothing [E0531].
- **Losing a flag costs 0 to 2 cycles per instruction,** depending on the banks and the stall count, on the FMA, ALU and IMAD pipes alike [E0383, E0531]. On an FFMA with three same-bank sources the whole 2 cycles is lost, from 1.000 to 3.000 cycles per op.
- **On B200 an SMSP's warps share the read ports.** Two warps on one SMSP each take exactly twice their solo time, from 2.031 to 4.035 cycles per op flagged and from 3.025 to 6.027 unflagged, and the reuse gain is unchanged, with ratios of 0.671 and 0.669 [E0526]. A stream with three same-bank sources costs 3W cycles per instruction per warp for W = 1 to 8 warps, which pins the SMSP at 1/3 instruction per cycle, while a conflict-free stream holds about 1.0 [E0529].
- **There is no operand bypass.** A dependent operand still pays its register read at a dependent distance of 4 to 8 cycles in all three slots, so an accumulator in the same bank as its co-sources costs the full 3.000 cycles per op [E0526]. Both bank ports serve dependent operands in parallel, and the destination register does not matter [E0529].

So an FFMA with three distinct register sources needs .reuse, an accumulator or a duplicate source to reach its peak [E0383, E0521]. Peak FP32 needs this bank work, not a quiet mode, and the 1-cycle rate comes from the no-yield bit [R0007]. Two .reuse flags on the all-even FFMA, one per surplus read, bring it back to 1.000 cycles per op [R0007].

## The reuse cache

.reuse on a source operand caches its value, so the next read of that slot skips the register file. It saves a cycle only when that read would collide in a register bank, and nothing when the pipe floor binds. The control fields that carry the flags are in [issue-and-stalls](issue-and-stalls.md).

- **Bits 122, 123 and 124 of the instruction word flag slots A, B and C** [E0521].
- **There are 6 entries, one per pair of slot and bank, in one set per SMSP.** An SMSP's warps share the set, so not 6 entries per warp, and each entry is owned by the warp that last set it. Any instruction resolves its pairs of slot and bank. A flagged read sets the entry and an unflagged read clears it [E0526, E0529, E0531].
- **The producer carries the flag.** The flag means "keep this operand for the next reader", not "read mine from the cache" [E0109, E0521]. Hits cross opcodes and pipes, between LOP3 and FFMA in either direction and between IMAD and FFMA in either direction [E0521].
- **A slot is a datapath read port.** FMUL's second source uses slot B, while FADD's second source, in the same field of the instruction word, uses slot C. Slot A is private. FFMA's second source reads only B. The second operand of a two-source op comes from B or C, and the mechanism behind that is open [E0521, E0529].
- **The depth is 1 per bank.** One register through a flagged slot hits on every row, from 3.000 to 2.002 cycles per op. Two of the same bank miss on every row at 3.000, and 3, 4, 5 or 6 registers are no worse. Two of opposite parity both hit, at 1.004, not the 1.500 one entry per slot would give. An instruction in between kills the entry only if it reads that slot in the same bank, at 3.000 against 1.667 for the other [E0526].
- **Entries are keyed by slot.** R28 flagged in slot A and read in slot B on the next row misses, at 3.000 where a slot-blind cache would give 2.5. A hit works between IMAD and FFMA either way, from 3.000 to 2.002 with both rows flagged and to 2.500 with half flagged. Flagging only the producer rows of a slot-A match gives 2.500 cycles per op, and flagging only the consumer rows gives 3.000 [E0521]. GB202 shows the same producer-side behaviour [E0109].
- **A hit saves one register read and nothing else.** It saves 0 cycles when the pipe floor binds, as FADD R28,R29 runs at 1.004 before and after, and a full cycle when reads bind, on the ALU too, where LOP3 with 3 even sources goes 3.002 to 2.004. A miss costs nothing [E0521].
- **Warps that read the same keys destroy each other's entries.** Two warps running the same body with matched stall counts (stall equal to the warp count) make flagged code run as unflagged from 2 warps per SMSP up [E0526, E0529]. At the default stall the scheduler issues each warp in bursts and the gain survives, as in the 4.035 against 6.027 cycles per op at 2 warps above. Warps whose bodies read disjoint slot-and-bank keys keep their hits, so warps in opposite banks run at 2.008 cycles per op against 3.004 unflagged [E0531]. A read of the key kills an entry, but a warp switch or elapsed time does not, since one warp at stall 2 still hits [E0526, E0529, E0531].
- **Writes do not invalidate an entry.** An ALU write 1 to 8 rows after the flag, the write-back of a global load and the flagging instruction's own write all leave the entry in place, so the next read with the same key gets the value from before the write. Shared-memory and surface writes are untested [E0521, E0532].
- **A hit can be stale.** If the flagging instruction writes the register it flags, as in FFMA R28, R28.reuse, R40, R42, the next slot-A read of R28 gets the value from before the write, even 8 cycles later. Never flag a slot whose register the same instruction writes [E0521, E0532]. In 21 sm_100a cubins, 0 of 77,734 flags would read stale data, none sits on the instruction's own destination, and 94.2 percent are live, 75.8 percent on the next instruction and 18.4 percent across a gap whose reads of the same slot are in the other bank [E0526, E0532].

The structure rules above are for B200 only. The recovery from .reuse holds on B200, B300 and GB202 [E0383], and the producer carries the flag on GB202 too [E0109]. B300 has not been tested for the structure.

ptxas flag rates in the same 21 sm_100a cubins are FMUL 30.5 percent, PRMT 20.2, FFMA 16.0, LEA 8.2, IADD3 7.5, LOP3.LUT 6.4, FADD 5.2, IMAD 2.5, SHF 0.9 and MOV 0.4, and it flags SEL, F2FP and HFMA2 at exactly 0 [E0529]. LOP3 looks bare because only 154 of its 27,138 rows read three registers. A separate corpus of 206 million rows over seven arches gives 68 percent for FFMA [U: stall corpus].

## The uniform register file

A uniform register (UR) holds one value per warp. On Blackwell the UR field is 8 bits and URZ is field value 255 [E0339].

| arch | field | registers in the encoding | URZ |
|---|---|---|---|
| sm_75, sm_80, sm_89, sm_90a | 6 bits | UR0 to UR62 | 63 |
| sm_100a, sm_103a, sm_107a, sm_120a | 8 bits | UR0 to UR254 | 255 |

The field width is the same at every UR position checked: the UMOV destination, the MOV source, all four UIADD3 slots, ULOP3, IMAD's UR source and the LDCU and ULDC destinations [E0339 B300]. URZ is the all-ones value, (1 shifted left by the width) minus 1, not a fixed index, so UR63 is a real register on Blackwell and was the zero register before [E0339 B200, B300, RTX PRO 6000]. R is 8 bits in the schema set, so RZ is always 255 [U: schema priors]. nvdisasm from CUDA 13.4 on the 6-bit arches ignores the top two bits, so a value v prints as UR(v mod 64) and URZ shows at 63, 127, 191 and 255 [E0339]. On the 8-bit arches it prints UR0 to UR254 and URZ at 255, with no gaps or errors [E0339].

**Each Blackwell chip measured allows 80 URs, UR0 to UR79.** One kernel per index writes a distinct sentinel into the UR and stores it, and above the limit values fault with error 715 [E0339 B200, B300, RTX PRO 6000].

- **There are no holes and no aliasing.** Every value from 64 to 254 was tested on its own. Values 64 to 79 return their own sentinel and 80 to 254 all fault, so 175 indices are illegal per arch. All 80 usable registers held distinct sentinels at once and read them back [E0339].
- **The fault is at decode.** Probes that only write and probes that only read fault at the same boundary, and an unwritten register in UR64 to UR79 reads 0. UMOV writers, LDCU.64 writers and UIADD3 writers all run at UR76 and fault at UR96. Nothing in the cubin sets the limit, and forcing EIATTR_REGCOUNT to 255 changes nothing [E0339].
- **ptxas uses fewer.** It never emits above UR63 and pins UR4:UR5 as the global-memory descriptor, so compiled code leaves 78 URs free on Blackwell, and 61 on sm_90a, unless the descriptor moves, which is compiler policy, not a hardware limit [E0339 B300].
- **H100 wraps an out-of-range index instead of faulting.** It runs UR0 to UR62, which is 63 registers, and a value of 64+i lands on UR i with the later write winning [E0339 H100]. A tool must never mask an index into range, because UR200 masked to 6 bits is UR8.

On B300 a dependent UIADD3 at stall 1 reads one generation stale, and a UISETP to BRA.U edge is 8 cycles, stale at 7, in both flip directions over two runs [R0013]. On B200, UTCHMMA, UTCIMMA and UTCQMMA read a new D TMEM address 6 cycles after a plain R2UR wrote it [E0590 B200] [E0640], and LDTM, STTM and UTCCP read a new UR 12 cycles after it, in single-CTA runs [E0590 B200]. B300 reproduced the 6 cycles for UTCHMMA [E0590 B300]. The B descriptor's high word needs 7 cycles after a plain R2UR or an R2UR.BROADCAST before a UTCQMMA or UTCOMMA.4X, on B200 and B300, on an idle pipe or right after 6 MMAs issued back to back, and at 4 to 6 cycles the MMA reads the old value [E0640]. The UR operands of tcgen05 are described in [tcgen05-isa](tcgen05-isa.md).

**Using UR64 to UR79.** Either move the descriptor or drop it. To move it, load it with ULDC.64 or LDCU.64 into any usable pair and rewrite each desc[UR4], a field that is 8 bits wide too. To drop it, use a form such as STG.E [R2.64+URZ], which needs no UR and works on all four measured arches [E0339 H100, B200, B300, RTX PRO 6000].

### Uniform stores and UREDGR

USTGR.E.NA.STRONG.GPU [URa+imm], URd and UREDGR.E.ADD.NA.STRONG.GPU run on sm_100a. The numbers in this section are from B200 unless a line says otherwise. USTGR reads a data UR at the producer's latency and an address UR 4 cycles later. The table gives the first stall count at which the consumer reads the fresh value, from one warp and 45 trials per arm, with deterministic results [E0461-ustgr-feeds B200].

| producer | UIADD3 consumer | USTGR data | USTGR address |
|---|---|---|---|
| UIMAD.WIDE.U32 | 4 | not measured | 8 |
| UIADD3 | not measured | not measured | 8 |
| R2UR | 8 | 8 | 12 |
| UMOV immediate | not measured | 1 | not measured |

A vector STG.E [R.U32+UR] reads its UR address at the same 8 or 12 cycles on B300 [E0573], while IADD3 R,..,UR and MOV R,UR read the UR at 6 cycles, which is the scheduler's floor from a uniform producer to a vector consumer. So 6 cycles is 2 short for an address [E0573 B300, one local box].

- **Source hold.** Like STG, USTGR reads its URs late, so a UR rewritten right after the store is read after the rewrite. Arm a read barrier on the store and wait on it before rewriting the address pair or the data UR [E0461-ustgr-feeds B200].
- **Immediates.** The sm_100a schema variant assembles an immediate only with bit 5 set, at +0x20 to +0x3c and -0x20 to -0x4, so one base reaches 8 consecutive words. Two ways past this: step the base by 0x20 every 8 words, as ktime does with a UIADD3.64 step and its pinned barrier and wait, which costs about 30 cycles per 16 words with one warp, or use two bases, A and A+0x20, where byte b goes through A when bit 5 of b is set and otherwise through A+0x20 at b minus 0x20, so no step is needed [E0557 B200].
- **Throughput has a knee near 64 uniform stores issued per SM.** Past it each store costs the issuing warps about 20 cycles, for .32 and .64 alike, measured at 16 warps issuing 64 stores at 18,765 cycles per warp and 4 warps issuing 16 at 41 cycles. Whether there is one queue per SM or four per SMSP is not established. The release does not stall other warps' loads on other SMSPs, and an observer on the same SMSP was not measured. At 16 warps a one-lane STG.E.128 costs 5.5 cycles per 16 B against about 20 per 8 B for USTGR.64, so gather UR words into registers and store wide. The exception is paired USTGR.64 while warps times pairs stay under about 64 per SM, at 86 against 257 cycles at 2 warps and 28 pairs, if the UR words sit in even-aligned pairs at consecutive words. USTGR.32 loses from 2 warps up [E0557 B200].
- **UREDGR names only ADD.** Its op field is bits 87 to 89, and the values 1 to 7 print as .INVALIDn. ptxas 13.4 compiles red.async.release with gpu or sys scope and every min, max, inc, dec, and, or and xor operation to that .ADD word without a warning, so on B200 all of them add. For all 8 u32 ops, 100 operated with 200 gives 300 [E0582 B200]. That is a ptxas lowering, not a hardware rule. USTGR, UREDGR and UMEMSETS reject any write scoreboard, according to nvdisasm [E0582 B200, B300].

## Warp primitives

B200 and B300 give the same cycle count for every intra-warp collective measured, but POPC differs [E0428]. The timings here are B200, B300 and RTX PRO 6000, each a slope over body sizes, so loop overhead cancels.

- **For an integer min on B200 and B300, use redux.sync.min.** It compiles to CREDUX.MIN, which has 2.5x shorter latency and 4.6x the rate of redux.sync.add or .or, and at least 3.5x REDUX.OR's rate per SM, 1.74 against 0.50 [E0428, E0433]. Only min was timed. GB202 has no CREDUX, so ptxas emits REDUX.MIN and add, or and min cost the same [E0428, E0435].
- **redux.sync is for integers.** It supports 32-bit add, min, max, and, or and xor, plus f32 min and max on sm_100a and sm_103a [U: PTX ISA]. A float sum still needs a shuffle tree.
- **Budget match.any.sync by the number of distinct values in the warp.** It spans 17x on one instruction and grows faster than linearly with the number of groups [E0435, E0428, E0433].
- **Hand-write a hot elect.sync.** The bare ELECT takes one issue slot, but with a runtime member mask ptxas emits the sequence LOP3 + REDUX.OR UR + R2UR + @!P BRA.DIV + ELECT + MOV R,UR, plus an out-of-line BSSY and WARPSYNC.COLLECTIVE block. That costs about 34 cycles more latency than a matched control [E0428, E0435].
- **A full-mask __syncwarp() is never worth avoiding.** It costs one issue slot. ptxas deletes bar.warp.sync in a converged single-warp block on all three arches, and merges consecutive ones in divergent code, where 448 became 228 [E0428, E0435]. A partial mask over a divergent warp costs 19x as much.

| op | SASS | B200, B300 latency / rate, cycles | GB202 latency / rate, cycles |
|---|---|---|---|
| shfl.sync.up, .down, .bfly | SHFL.UP, DOWN, BFLY | 24.0 / 3.79 | 29.0 / 4.46 |
| shfl.sync.idx, register lane | SHFL.IDX | 26.0 / 4.12 | 31.0 / 4.66 |
| match.all.sync | MATCH.ALL | 28.0 / 8.28 | 29.0 / 8.36 |
| match.any.sync, 32 distinct | MATCH.ANY | 369 / 69.1 | 370 / 69.1 |
| redux.sync.add, .or | REDUX.SUM, REDUX.OR + MOV UR to R | 44.0 / 11.4 | 45.0 / 11.5 |
| redux.sync.min | CREDUX.MIN, GB202 REDUX.MIN | 17.8 / 2.46 | 45.0 / 11.5 |
| vote.sync.ballot over a matched control | VOTE.ANY | +8.9 | +8.0 |
| elect.sync, runtime mask, over a matched control | sequence above | +34, B300 +33 | +33.5 |
| @!P guarded-off IMAD, plain IMAD 2.11 | @P IMAD | 4.11 / 2.00 | 4.21 / 2.01 |
| popc | POPC | 17.0 / 7.96, B300 18.0 / 8.00 | 18.0 / 7.86 |

The table is from [E0428]. The elect control holds a POPC, so B300's increment is 1 cycle smaller. Latency is the issue spacing of a dependent chain under ptxas's own control words, not the shortest safe spacing. Rate is cycles per op for one warp running 8 independent chains, from slopes over three uneven rungs. MATCH.ALL's segment slopes are 7.75 and then 8.50, and MATCH.ANY's are 64.6 and then 70.9 [E0428].

The per-SM saturation table gives warp instructions per SM per cycle with W warps per SM, each running 4 independent chains [E0433]. The numbers are B200's and B300 has the same ceilings. The W = 1 column is latency-bound for SHFL, because 24 cycles of latency are spread over 4 chains, so it does not match the 3.79 cycles per op rate above.

| op | W=1 | 2 | 4 | 8 | B200 ceiling | GB202 ceiling |
|---|---|---|---|---|---|---|
| IMAD | 0.49 | 0.95 | 1.80 | 1.95 | about 2, or 0.5 per SMSP | about 2.1 |
| SHFL.BFLY | 0.16 | 0.33 | 0.65 | 1.00 | 1.0 | 0.5 |
| CREDUX.MIN | 0.22 | 0.44 | 0.86 | 1.74 | at least 1.74, still rising | none |
| REDUX.OR | 0.089 | 0.18 | 0.36 | 0.50 | 0.5 | 0.5 |
| MATCH.ALL | 0.12 | 0.25 | 0.50 | 0.50 | 0.5 | 0.5 |
| POPC | 0.12 | 0.25 | 0.50 | 0.50 | 0.5 | 0.5 |
| VOTE link, 3 instructions, links/cy | 0.14 | 0.28 | 0.55 | 0.67 | 0.67 | 1.03 |

One warp cannot saturate REDUX. It reaches about 0.09 per cycle with 4 or 8 chains, and the 0.5 ceiling needs 8 warps, two per SMSP [E0428, E0433]. Nobody has measured, on B200 or B300, whether B200's SHFL ceiling is SM-wide or 0.25 per SMSP. One warp alone sustains 1/3.79 per cycle, a little over 0.25. NCU counts SHFL on the LSU pipe on sm_103a [E0572], and GB202's shuffle unit is shared by the whole SM [E0087].

The match.any.sync cost by group count is measured per link on B200 and B300, where a link is an and, a match.any, a popc and an xor, one step of a single dependent chain. GB202 is about 1 cycle more in every column [E0433]. The mask bounds the group count, but the realised count was not read back. A control with POPC in place of MATCH.ANY is flat at 44.0 cycles, and at 46.0 on B300 and GB202, so at two groups or fewer the link is cheaper than the control [E0433].

| groups at most | 1 | 2 | 4 | 8 | 16 | 32, mask 0x1f | 32, full value |
|---|---|---|---|---|---|---|---|
| cycles per link | 36.5 | 36.5 | 58.5 | 91.5 | 135.5 | 289.5 | 377.5 |

The single-instruction costs below were timed with dense independent copies at bit 109 clear, one run per arch, and match on all three arches unless noted [E0435]. At bit 109 clear a warp issues at most once every 2 cycles, so 2.000 means one issue slot, which is an upper bound on the unit's own rate and why those rows match across chips. With the bit set, GB202's MOV R to UR issues once every 1.000 cycles [E0464].

| SASS | cycles per instruction | note |
|---|---|---|
| NOP, WARPSYNC.ALL, ELECT PT,URd,PT, VOTEU.ANY, R2UR, MOV Rd,URs, CREDUX.MIN | 2.000 | no CREDUX on GB202 |
| MATCH.ANY Rd,Rs, all lanes equal | 4.156 | |
| @P0 WARPSYNC Rmask, 16 of 32 lanes | 38.000, GB202 39.000 | includes divergence. A partial mask without divergence was not measured |

A 32-lane integer butterfly reduction is 5 rounds of SHFL.BFLY plus an ALU op. Computed here from the per-op numbers, on B200 it costs 5 times (24 + 4) = 140 cycles of latency and 5 times 3.79 plus 5 times 2.11 = 29.5 cycles of issue, and it was never timed. redux.sync.add or .or beats the tree by 3.2x in latency and 2.6x in issue, at 44 and 11.4 cycles, and CREDUX.MIN beats it by 7.9x and 12x, at 17.8 and 2.46 cycles [E0428].

## fp64

fp64 is where the chips differ most, in rate, in dependent-read protection and in fp64 MMA. The split follows the fp64 unit, not the generation: B200 is fast, B300 and GB202 are slow, and L4 behaves the same way [E0004, E0009, E0010, E0011, E0012]. The two families need opposite protection, so fp64 control words ported from one to the other compute wrong values in both directions.

### B200: space by elapsed cycles

On B200, space fp64 consumers by elapsed cycles. A register DADD result is safe for DADD, IADD3, MOV, FSEL and ISETP consumers at 8 cycles, while F2F and F2I need 5 and STG.E.64 data 6 [E0595]. One cycle short, F2F, F2I and STG.E.64 see a fresh high word and a stale low word [E0595]. Every cell ran one warp per SM with an empty fp64 queue, and the non-fp64 consumers were measured after a register DADD only [E0595]. A closer consumer silently reads a stale value, and only instruction-level parallelism hides it.

**On B200 the fp64 write scoreboard protects nothing for a close waiter.** A consumer that waits 2 to 7 cycles after a register DADD is as stale as one that does not [E0594]. A chain that waits at every link runs at the unprotected 2.0 cycles per op and applies 4 of 15 generations [E0420], and a stall-2 version applies 3.0 of 12 [E0440]. The same words serialise on GB202 at 49 cycles per op with every generation applied, so the cause is B200's pipe, not the encoding [E0420]. Whether a B200 non-fp64 consumer that waits on the scoreboard is protected is not known.

### B300 and GB202: wait the write scoreboard

On the slow parts, always wait on the producer's write scoreboard. No stall field from 1 to 15 is enough, because the maximum encodable stall is 15 and the raw edge is at least 36 cycles [E0004, E0440]. A stall-1 chain without the wait runs at the independent issue rate and applies 3 of 15 generations on B300 and GB202 [E0420]. The edges below hold for one warp with an empty fp64 queue.

Elapsed padding is not a substitute. One earlier fp64 op moves the B300 edge past about 50 cycles, and GB202 at 8 warps is stale past 96 [R0048, E0091]. Stall field 0 is value-exact on all five chips but costs 75.0 cycles per op for fp64 on B300 with no load outstanding, so never emit it [R0004].

### Issue interval, in cycles per op

| | B200 | B300 | GB202 | source |
|---|---|---|---|---|
| DADD, DMUL | 2 | 19 | 19 | [E0281, E0420, E0126] |
| DFMA with an immediate operand | 2 | 19 | 19 | [E0281, E0126, R0004] |
| DFMA, three register sources | 2 | 16 | 16 | [E0281, E0420] |

On B300 the interval follows the kind of the c operand: a register c gives 16 cycles and an immediate c gives 19, even when the DFMA has only two distinct register sources. Rounding modifiers and .reuse change neither interval [R0004]. The 64-bit conversions issue at exactly 16.00 cycles per op, the DFMA-class interval, and so does FRND.F64 [R0036]. An independent stream of 24 fp64 ops, with stall 1 and the no-yield bit clear, costs exactly 16 + k/8 cycles per op when k of them are DADD and the other 24 minus k are DFMA with a register c operand. That gives 16.000, 16.750, 17.500, 18.250 and 19.000 cycles per op for k = 0, 6, 12, 18 and 24 [R0037]. Dependent mixes were not probed.

A 2-cycle interval is a rate, not a lane count, because the 19-cycle issue and the 16/19 DFMA split do not separate a lane count from pipe occupancy [R0004].

For independent DFMA streams with a register c operand, B300's fp64 throughput is shared by the whole SM. One warp per SMSP gives each warp a DFMA about every 64 cycles [R0044]. Four warps, one per SMSP, run at 63.95 cycles per op each, and 4, 8 and 16 warps deliver 0.0625, 0.0628 and 0.0631 warp-DFMA per SM per cycle with aligned windows [R0047]. That is about 4 FLOP per SM per cycle, or about 1.2 TFLOP/s at the 2.03 GHz that R0044 used, computed here. The rate for DADD and immediate-c DFMA streams, whose solo interval is 19 cycles, was not measured on B300. A GB202 whose board was not recorded also shares one fp64 pipe per SM. With 2 to 32 warps, its SM completes a DFMA with a register c every 16.00 cycles and a DADD, a DMUL or a DFMA with an immediate c every 19.00 cycles [E0639]. One warp's dependent chain takes 54.82 to 54.86 cycles per op for the register-c DFMA and 48.90 to 49.90 for the other three [E0639].

### Latency on the slow parts

The producer's operand form sets both the edge and the round trip, and the consumer's form does not set the edge. The table was measured with one warp per SM, an empty fp64 queue, a DADD consumer and one board per GPU [E0594].

| producer | B300 edge | B300 round trip | GB202 edge | GB202 round trip |
|---|---|---|---|---|
| DADD, immediate | 36 | 44 | (36, 38] | 45 |
| DADD, registers | 40 | 48 | 41 | 49 |
| DMUL, registers | 40 | 48 [E0420] | 41 | 49 [E0420] |
| DFMA, immediate c | 40 | 48 | 41 | 49 |
| DFMA, register c | 46, stale at 45 [R0037] | 54 | (46, 48] | 55 |

- GB202's round trips are exactly one cycle longer than B300's. The cause is not resolved.
- Edges compare the result's high word. Register DADD was re-checked on both words and gave 40 [E0595].

### fp64 results into other consumers

The producer is a register DADD and the consumers do not wait on its scoreboard. This was measured with one warp per SM, an empty queue and one board per series [E0595]. Edges are in cycles.

| consumer | B200 | B300 |
|---|---|---|
| DADD, both result words | 8 | 40 |
| IADD3, MOV, FSEL, ISETP on the high word | 8 | 45 |
| MOV, IADD3 on the low word | 8 | 43 |
| F2F.F32.F64, F2I.F64.TRUNC | 5 | 40 |
| STG.E.64 data | 6 | 41 |

On B200, every producer form tested, DADD, DMUL and DFMA with an immediate or a register, reaches a DADD at 8 cycles [E0420, E0594].

### A later fp64 op's scoreboard covers earlier results

On B300 a consumer that waits on the write scoreboard of any fp64-pipe op receives every fp64 result issued at or before that op, so a rolling scoreboard idiom is legal at tiny elapsed gaps [R0020, R0048]. The fp64-pipe ops tested were DADD, DFMA and I2F.F64.U32, and I2F.F64.U32 is the only conversion shown to be on the fp64 pipe. F2F.F64.F32, F2F.F32.F64, F2I.S64.F64 and FRND.F64 issue at the DFMA interval, which does not prove their pipe, so their place in the idiom is untested [R0036]. On a GB202 whose board was not recorded, a wait in one warp on a later fp64 op's scoreboard delivered an earlier DFMA or DADD result in 32 of 32 lanes for all four pairs [E0639]. With the armed op issued first, 29 to 30 of 32 lanes read stale [E0639].

Freshness edges count from pipe entry: 36 cycles for a DADD with an immediate operand [R0004] and 46 for a DFMA with a register c operand [R0037]. A second fp64 op's entry is deferred by the producer's issue interval, 16 or 19 cycles, so a later armer always completes past every earlier edge, at least 42 cycles after its entry. The scoreboard round trip is 42.00 cycles for I2F.F64.U32 [R0048], 44 for a DADD with an immediate operand [R0004] and 48 for a DFMA with an immediate c operand [R0015]. The table above gives the register forms.

The arithmetic runs backward too. An op issued just after another fp64 op has its own edge deferred, so a wait that releases 50 cycles after a deferred producer still reads stale, a wait on an earlier op's scoreboard covers nothing, and on a loop backedge a textually later instruction was not necessarily issued later [R0048].

### Padding fails under load on the slow parts

An fp64 op that issues behind another enters the unit late, and its edge moves with it. On B300, with one fp64 op 2 cycles before the producer, the result is still stale 50 cycles after it, against fresh from 36 cycles for the producer alone [R0048]. On a GB202 whose board was not recorded, with a DADD issued 2 cycles before the producer, a consumer that did not wait first read a fresh DADD or register-c DFMA result at 56 cycles, stale at 52 for DADD and at 50 for DFMA [E0639]. Alone, a DADD result was fresh from 38 cycles and a DFMA result at 44, the shortest gap tested [E0639]. On GB202 with 8 warps and no scoreboard, 0 of 256 threads are fresh at nominal gaps up to 40 cycles, 32 at 48 and 160 at 96 [E0091].

Scoreboard chains stay exact under load, and only the time grows. On B300, measured by slope with every warp running a scoreboard-serialised DADD chain, a link costs 44 cycles alone, 152 at 2 warps per SMSP, which is 3.45x, and 543 to 610 at 8 warps per SMSP, about 13x [R0026].

**WAW hazard.** An fp64 op without a write scoreboard can land after, and overwrite, a younger write to the same register. That happens after 12 unprotected ops on GB202 and about 36 on B300 [E0440]. A scoreboard drain cures it. A gap of about 60 cycles before the younger write did not, on GB202, and no longer gap was tried [E0440]. Only hand-written SASS meets it.

### DSETP

- **B200.** The guard from DSETP to @P0 IADD3 is 14 cycles, stale at 13, taken and not taken [E0595], and ptxas 13.4 uses 14 too [U: review verification]. H100's guard is in (12, 15] [E0020].
- **Slow parts.** The predicate becomes visible at exactly 51 cycles, stale at 50, from one run [R0015]. Use DSETP with a write scoreboard and a guard waiting on it, and put a scoreboard on the guarded op's output too. Setting a scoreboard only on the data op overshoots by one pair [E0063]. A waited DSETP write scoreboard reads exact [R0015].
- On GB202, a DSETP compare feeding a select takes 114 cycles [U].

### Divide, sqrt and reciprocal

No Blackwell part has hardware fp64 divide, sqrt or reciprocal. nvcc emits a MUFU.*.64H seed plus DFMA and DMUL Newton-Raphson steps, so the cost follows the fp64 rate. The table gives the slopes of dependent chains of compiled CUDA, with nvcc 13.4 and one warp, in cycles per op [E0424]:

| op | B200 | B300 | GB202 |
|---|---|---|---|
| a / b | 125.25 | 474.25 | 551 [U] |
| 1 / x | about 130, estimate [E0424] | 548.9 | 329 [U] |
| sqrt | about 192, estimate [E0424] | 759.9 | 657 [U] |
| rsqrt | about 116, estimate [E0424] | 490.4 | 411 [U] |
| dependent DFMA, immediate c | 8.000 | 48.000 | 49, hand-written SASS round trip [E0594] |

The three B200 estimates (about 130, 192 and 116) are E0424 top-rung slopes from ladders that are not proportional, so treat them as estimates, not rates [E0424]. The four GB202 entries are authored latencies from one external source that is not in this repository, not chain slopes [U].

- **B300 pays 3.79x B200 for an fp64 divide,** computed from the table. Fp32 IEEE divide costs about the same on both, about 58 cycles on B200 and 59 on B300 [E0427], so the gap is the fp64 pipe.
- The DFMA row is dd * de + 1.0, and hand-written SASS agrees, with 8 on B200 and 48 on B300 [E0420, E0594].
- For GB202 the DFMA-equivalent throughput weights are about 7, 7 and 11 [U].

### fp64 MMA

No Blackwell record measures a DMMA rate [U]. B200 runs 0.25 warp-MMA per SM per cycle on the tensor pipe, about the scalar-DFMA FLOP rate, so it is not a faster fp64 matmul [U]. B300 runs about 0.01 on the fp64 pipe [U]. GB202 runs DMMA on the fp64 pipe, and [tensor-cores](tensor-cores.md) lists the circulating DMMA.8x8x4 figures [U].

### Compiler behavior

- ptxas 13.3 sets fp64 write scoreboards on 0 percent of sm_90a fp64 ops and on 82 to 100 percent of the fp64 ops on every Blackwell target. Its mean emitted DFMA stall is about 11.4 on B300 and GB202, against 5.3 on B200 [U: stall corpus].
- On B200, renaming and rescheduling an fp64 tree beat ptxas by 1.246x with bit-exact results, because WAR and WAW serialisation was the bottleneck, not the pipe [U].
- B300 runs FRND.F64 and 64-bit conversions on the fp64 pipe. On B200, 64-bit conversions are labelled XU by NCU [U].

## GB202 differences in pipes and math ceilings

This section covers GB202 only. Its statements come from one external source unless a line cites a record, so uncited lines are unverified [U].

GB202's two ALU rate classes follow the opcode, not the operand kind, so a uniform register read costs nothing extra; solo, no-yield bit set:

| class, cy/op | ops | ops per SM per clock | source |
|---|---|---:|---|
| 1.000 | FFMA, FMNMX, VIADD, MOV with an immediate, register or UR source; FSEL and IMNMX [U] | 128 | [E0464] |
| 2.000 | LOP3, IADD3, LEA in its register and UR-source forms, PLOP3, I2FP, F2IP, HMNMX2, HSET2, HSETP2, P2R, R2P; IABS, SGXT, BMSK, PRMT and IMAD [U] | 64 | [E0464] |

- **Uniform ALU ops** (UMOV, UIADD3, UISETP, ULOP3, UPOPC) run at 1.00 cycles per op with the no-yield bit set and 2.00 with it clear [E0099]. Each costs the warp one issue slot, so an FADD plus U uniform ops takes 1 + U cycles [E0099].
- **SHFL is one unit per SM,** with a latency of 29 cycles and an issue interval of 2 cycles [U], and the per-SM sharing is confirmed [E0087]. ALU, FMA and MUFU are per SMSP.
- **XU is one unit per SMSP** for transcendentals and bit ops, with a latency of 18 cycles and an interval of 8 [U].
- **MOV.32 is at most one per SMSP per cycle,** 3.97 per SM [E0087, E0094].
- **W times instruction-level parallelism (ILP) of about 16 saturates FP32,** so 16 warps at ILP 1 do about as well as 4 warps at ILP 4. fp64 is pipe-bound at about 4 warps. L2 needs about 16 warps and DRAM at least 32. FP32, integer and LDG work run unhindered under fp64 load [U].
- **Some GB202 records report rates 65/64 too high,** because their harness timed 65 loop laps where it counted 64. [known-wrong](known-wrong.md) lists the affected readings [E0383, E0384, E0461-warpclock-lap-control].

## sm_103a pipe labels

These are NCU pipe-counter labels measured on B300 [E0572, E0576], for sm_103a only. sm_100a has not been evaluated for these ports, so do not copy them to sm_100a [U: E0580].

| pipe | sm_103a opcodes [E0572, E0576] |
|---|---|
| fmaheavy | VIADD, FSWZADD, IMAD |
| fma | the Q*4 fp8x4 ops, on one sub-pipe steered heavy or lite at about 0.5 each |
| xu | F2F f16 or bf16 to and from f32 |
| fp64 | CLMAD, every 64-bit convert with an encoding (F2I.U64, F2I.S64, I2F.S64, I2F.F64.S64, F2I.U32.F64), DMMA |
| alu | R2UR, ELECT, CS2R, LEPC |
| adu | S2UR, plus one adu op from the EXIT that retires the warp's last lanes |
| lsu | S2R, MOVM at 1.00 per copy, UMEMSETS (st.bulk), ARRIVES, QSPC, STAS and REDAS, LDL and STL, USTGR and UREDGR |
| cbu | NANOSLEEP, YIELD, BRX, JMX, CALL, RET, and a guarded or partial-mask EXIT |
| no pipe | BRA, JMP, BRXU, JMXU, and a measured zero (BRA to the next row, NOP, UMOV, LDCU, DEPBAR, PMTRIG) |
| pipe_tensor ports | tc (UTCHMMA, UTCQMMA and UTCOMMA count on both tc and tensor, while UTCBAR, UTCCP, UTCSHIFT and UTCATOMSWS count on tc only), tmem (LDTM and STTM, not lsu), tma (UTMALDG, UTMASTG, UTMAREDG, UTMAPF, UTMACCTL and the bulk forms) |
| pipe_misc | workid (UGETNEXTWORKID) |

The tested sm_103a forms kept their catalog pipe under different feeds. Behind shared loads and their scoreboard, at 1/4, 1 and 2 warps per SMSP, IADD3, IADD3.X, LOP3, SHF, ISETP, VIMNMX, SEL, PRMT, LEA, FSEL and FMNMX issue on alu, and IMAD and VIADD on fmaheavy, 48 of 48 times each [E0576]. A saturated alu port, with 480 independent IADD3 or LOP3 from 2 warps per SMSP issuing one every 2.05 to 2.09 cycles, sends none to fma [E0576]. No hardware re-steering was observed for these forms. ptxas emits VIADD for IADD3 and IMAD.MOV.U32 or IMAD.U32 for MOV as the alu load grows. Read the pipe from each opcode, never from "it is an add".

The pipe catalog's latency column is not a measurement. It puts MOVM on the tensor pipe, yet dependent and independent MOVM.16.MT88 streams run at 2.00 cycles per op on B200, B300 and GB202, which is the single-warp cadence, and MOVM's result latency is unknown [E0366]. The same column gives LDS a latency of 6 cycles on all three chips and LDSM 21, 7 and 9 cycles on B200, B300 and GB202, while the measured LDS and LDSM x1 round trips are 23, 23 and 28 cycles [E0364, E0366], so use the records and see [memory-hierarchy](memory-hierarchy.md).

## Traps

- **On B200, do not interleave a 2-cycle packed FP op 1:1 with a 1-cycle scalar FP op.** The 480-instruction mix takes 961 cycles, which is slower per MAC than either op alone, while a packed op beside LOP3 takes 483 cycles [E0524]. Long blocks of one op were not tested, and the model is for B200 only.
- **An accumulator in the same bank as its co-sources costs 3.000 cycles per op** unless one source is duplicated or an immediate [E0383, E0521].
- **Every XU consumer must wait the write scoreboard, and on B300 and GB202 every fp64 consumer must too.** A fixed spacing holds only for a solo warp with an empty queue, and padding fails under load [E0592, R0048].
- **Do not read a rate from the old ISA census throughput store (now CUDA Explorer's `measured/data/isa/*/throughput.json`) without its bit-109 state.** The store's cyop column is cycles per operation for one warp, and the store authors bit 109 clear, so a row without .reuse reads max(pipe floor, 2) cycles and is wrong wherever the true rate is 1.0 cycles per op. Every one of its 256 rows at 1.0 cycles per op on the three Blackwell targets carries .reuse, with no exception in 1,729 solo rows. On sm_120a that is because .reuse forces the bit on, and whether B200 and B300 escape by the same encoding is untested [E0468].

## Not known

- On B300, the FMA sub-pipe timing, reuse and read-port sharing, the saturated LDG and SHFL rates, and uniform acceptance at 4 to 8 warps per SMSP are open.
- On B200 and B300, whether SHFL is per SM or per SMSP, what limits IMAD.WIDE and IMAD.HI, and whether L4's predicated-off partner-warp costs hold are unknown.
- Whether the B200 XU raw edge is 15 or 16 cycles is open.
- On GB202, the rates of the MUFU family beyond COS and of FSEL and IMNMX, whether 1-cycle ALU ops hold an FMA sub-pipe, and the reuse rules are open.
- Whether .reuse is honoured with bit 109 clear is open.
- The usable UR count on sm_107a is unknown, because the schema declares 8 bits and no silicon has run it.
- On B300, the queued fp64 scoreboard edge with more warps needs a direct measurement, and fp64 value dependence has not been evaluated anywhere because the kernels faulted on odd register-pair destinations.
