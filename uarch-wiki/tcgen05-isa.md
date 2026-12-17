---
updated: 2026-12-17
---
# tcgen05 at the SASS level: encodings, runtime inputs and semantics

This is the reference for hand-writing or decoding tcgen05 SASS: the bit map of every instruction tcgen05.* lowers to (UTC*MMA, LDTM, STTM, UTCCP, UTCSHIFT, UTCBAR, UTCATOMSWS, UVIRTCOUNT, FENCE.VIEW.ASYNC), every runtime operand in a uniform register (UR) (shared-memory descriptor, instruction descriptor or idesc, addresses in TMEM (the per-SM tensor memory that holds the accumulators), sparse metadata, scale factors, masks), and what the hardware computes. Rates, cost laws and guidance are on [tensor-cores](tensor-cores.md).

The encodings are nvdisasm verdicts on single-bit flips and enum combinations of ptxas-emitted words. The runtime and semantic laws are bit-exact B200 results checked against a model. Unless a line is tagged B300, results are B200 measurements, unverified on sm_103a; B300 cells carry that tag. Records: [E0590], [E0591] and [E0598].

Conventions. A SASS instruction is a 128-bit word with bit 0 least significant, bit ranges are written [lo:hi), and hex words lead with the most significant digit. In UR runtime inputs, bit 0 is the least significant bit of the low 32-bit UR. "Illegal" means nvdisasm refused the word, and "<missing>" means it returned nothing attributable, so legality is unknown. Decoder acceptance is not silicon legality: UTCHMMA.2CTA.WS decodes but traps. The error codes are 715 for CUDA_ERROR_ILLEGAL_INSTRUCTION, 716 for CUDA_ERROR_MISALIGNED_ADDRESS and 700 for CUDA_ERROR_ILLEGAL_ADDRESS. A trap is a clean fault unless marked a hang. cy/MMA and "single" are defined on [tensor-cores](tensor-cores.md).

H, I, Q and O stand for UTCHMMA, UTCIMMA, UTCQMMA and UTCOMMA. SS means A comes from a shared-memory descriptor and TS means A comes from TMEM. cg1 and cg2 are cta_group::1 and cta_group::2, .ws is the tcgen05.mma.ws form (UTCHMMA.WS), SFA and SFB are the block-scale factors of A and B, LBO and SBO are the shared-memory descriptor's leading-byte and stride-byte offsets, and UP is a uniform predicate. 1X, 2X and 4X are the scale vectors of mxf8, mxf4, and nvf4 and mx4x8. The E0590 harness names configurations by kind letter and form, so hts is UTCHMMA TS and hws_ss is UTCHMMA .ws SS.

## Traps

| code | trigger | section |
|---|---|---|
| 715 | .ASHIFT outside TS at cg1 M=128 or cg2, in every cell tried: SS at M64 or M128, .WS SS, TS M64, with .A_KEEP, cg2 SS | 3.7 |
| 715 | scale_d immediate (bits 75-78 not 0) with .WS, on every shape tried | 3.6 |
| 715 | Non-.ws MMA with any B-collector modifier tried: .BUFFER1 alone, .B_KEEP or .B_REUSE alone, and .B_REUSE.B_KEEP alone at BUFFER0. Only UTCHMMA kind::f16 SS M128 N64 was tried; TS, the I, Q and O kinds, BUFFER2 and BUFFER3 were not | 3.9 |
| 715 | .2CTA.WS at M32, M64, M128 or M256 | 2.4 |
| 715 | Lane-mask base not 4-aligned at cg1 (UR1, UR2, UR6), or base UR4 at cg2. Zero-column-mask base odd (UR1, UR3) | 2.10-2.11 |
| 715 | Shared-memory descriptor layout 3, 5 or 7 (MMA), and layout 1 on UTCCP (all shapes) | 2.1, 1.4 |
| 715 | idesc N=0. M outside the legal set: cg1 M 48, 96, 112 or 256, or M=32 without .ws (bf16, tf32 and f16 SS, bf16 and tf32 TS, e4m3 and e2m1 SS and TS, s8 SS and TS at N64), block-scaled M not 128 at cg1 (SS M32, M64, M256 and TS M64, also TS M32 and sparse SS M32), and cg2 M=64 or N%16 = 8 (N8 to N56, and N72 to N248 sampled in 16 of 16 cells over 8 kinds). Sparse .ws N=256 on bf16, e4m3 and s8, and at M128 on tf32 SS, bf16 TS and bf16 selector 1. Dense .ws N256 and sparse .ws N128 run, so the trap needs sparse, .ws and N256 together, and N256 cannot be separated from the 16 KiB of B per .ws MMA | 2.4 |
| 715 | kind::i8 (s8, u8) with N%16 = 8 and N at least 40, in every cell tried (24 of 56 dense s8, 6 of 56 dense u8 and 4 of 56 sparse s8 cells, and u8 sparse at N%16 = 8 never ran): 28 dense cells, plus u8 SS M64 N40, u8 TS M64 N248, sparse s8 SS and TS M128 N40, SS M128 N72 and SS M64 N40. N8 and N24 run. Every kind other than i8 runs dense at cg1 N%16 = 8 (11 kinds), and the 8 non-i8 kinds tried sparse (bf16, tf32, e4m3, e5m2, e2m1, mxf8, mxf4 and nvf4) all run sparse, while f16, e2m3 and e3m2 sparse were not run, so among the kinds tried the sparse trap is i8-specific too | 2.4, 3.3 |
| 715 | .ws N outside {64, 128, 256}. SS bf16 traps at every other multiple of 8 from 8 to 256 at M32, M64 and M128 (29 N). SS e4m3 and s8 trap at N16, N32 and N96 at every M, plus e4m3 M32 N48 and s8 M128 N24. TS bf16 traps at N80 and N192, and TS e4m3 and s8 at N32 at M128. TS bf16 and e4m3 also trap at M64 N8. N greater than 256 was not tried | 2.4 |
| 715 | Sparse selector 2 or 3 on 16-bit kinds, also at cg2 (bf16 M256). Selector 1 to 3 on 8-bit (e4m3, u8) and block-scaled (mxf8, mxf4, nvf4) kinds, and selector 1 on e5m2, s8, e2m1 and e3m2. cg2 e4m3 selector 1 at M256 | 2.2, 3.5 |
| 715 | c_format 0, 2 or 3 on bf16, 0, 2 or 3 on tf32, 2 or 3 on f16 and on f8f6f4 e4m3, and 0, 1 or 3 on i8. Saturate (bit 3) on every float kind tested: bf16, tf32, e4m3, e5m2, e3m2, e3m4, e2m1, e2m3 and f16 with c_format 0 or 1. Negate A on i8 (u8 times u8 included), and negate B on s8 times s8 and u8 times u8 | 2.2, 3.3 |
| 715 | LDTM or STTM shape enum v 6 or 7 (.INVALID6, .INVALID7) | 1.3 |
| 715 | a_fmt or b_fmt 6 or 7 (f8f6f4 A and B, mxf8f6f4 A and B). UTCOMMA 2X fmt not 1. Scale-format bit 23 = 0 on 1X or 2X. sf_id 1 or 3 on 2X, and 1 to 3 on 4X. Block-scaled idesc bit 3 on nvf4 (0x8400488) and mxf8 (0x8900008). A grouped item with bits 3 and 6 also traps on mxf4, where the individual bit is not isolated | 2.3 |
| 715 | .ws column shift s greater than {0, 8, 16, 32}[max_shift], and M=32 with max_shift=3 even without a shift | 2.2 |
| 715 | MN-major A on mxf4 and nvf4 (none, 128B). MN-major B on mxf4 and nvf4 at item level, with the layout not attributed. Block-scaled sparse at cg1 M=64 or cg2 M=128 | 2.1, 2.4 |
| 715 | UTCATOMSWS.FIND_AND_SET.ALIGN with n=0 | 1.7 |
| 715 | UTCBAR.MULTICAST mask=1 in a 1-CTA launch with no cluster | 1.6 |
| no completion | UTCBAR.MULTICAST with mask 0x80000000, the CTA's own bit absent, in a 1-CTA launch with no cluster. It does not trap and issues in 11 cycles, but never arrives within 8 TRYWAITs (62,373 cycles, one CTA) [E0591] | 1.6 |
| no completion | UTCBAR.2CTA [bar], URZ, a cta_group::2 commit without .MULTICAST, arrives only on the issuing CTA's barrier. The peer's barrier at the same offset never completes (0 of 12 within 4 TRYWAITs, about 31,300 cycles, over 74 clusters) [E0591] | 1.6 |
| hang | Two UTCBARs to one count-1 mbarrier before its wait. Each UTCBAR is one arrival, so two phases complete and a wait on the first phase's parity never passes. The measured mbarrier state token after MMA, UTCBAR, UTCBAR equals a fresh barrier's [E0591]. A PTX commit executed by all 32 lanes is 32 UTCBARs and the same trap: the barrier ends at its starting parity, and a wait started after the commit loop never passed (0 of 2,368 records, bound 100,000 cycles, on B200 and B300) [E0598] | 1.6 |
| hang | A PTX tcgen05.alloc that cannot fit, such as a second alloc in the same CTA of 256 and then 512 columns. The NANOSLEEP retry loop that ptxas emits never exits, a software hang, not a fault | 1.9 |
| no completion | cg1 UTCBAR.MULTICAST with mask 2 inside a 2-CTA cluster. The local barrier never completes, while the arrival reaches the peer | 1.6 |
| 716 | Shared-memory descriptor mode 1 with start, LBO or SBO an odd multiple of 16 B. SBO 16, 48 and 80 trap, and SBO 64 runs | 2.1 |
| 716 | D at an odd column (+1, +3). +1 also traps for c_format 0, sparse bf16, mxf8 and cg2 bf16 M256. Lane field 1 to 15. Lane +16 at M=128 for non-.ws and at every M under .ws | 2.5 |
| 716 | TS-A column not a multiple of 4 (bf16 +1, +2, +3, +6; tf32, e4m3 and nvf4 +2; u8 and mxf8 +2, and cg2 bf16 M256 +2). Lane +1. Lane +16 on tf32, e4m3 and mxf8 at M128. At M=64 the A-lane bit 4 must equal the D-lane bit 4. At M=128, A lane +16 alone or with D lane +16. Under .ws, +16 on A or D | 2.5 |
| 716 | SFA or SFB at an odd column, SS and TS (TS SFA +1). Lane 1 or 16 on both, and lane 31 on SFA | 2.5 |
| 716 | Sparse-metadata odd base column: 257, and 259 for bf16 and e4m3. An odd column reached through selector 1 (base 258 plus 1) is legal | 2.5 |
| 716 | UTCCP TMEM column not a multiple of 4 (1 and 2 on all shapes, 3 tested on 128x256b), or lane not a multiple of 32 (4x256b instead uses lane%32, and a lane immediate of +1 also traps). UTCSHIFT column 1 or 2, lane 1 or 16 | 1.4-1.5 |
| 716 | LDTM or STTM odd column on 16x64b, 16x128b and 16x256b .x1 and on every PACK16BIT or EXPAND16BIT form tested, and lane +1 (immediate plus or minus 1 too). Lane +16 on 32x32b, and lane +8 on 16x64b and 16x128b. Column 1 on 16x64b, 16x128b and 16x256b .x2 (LDTM, and STTM of 16x64b.x2 and 16x256b.x2) and on the x1 PACK form (LDTM); lane +8 on t0_t15, t16_t31 and 16x256b x1 | 1.3 |
| 700 | Shared-memory start field bit 13 (+131072 B, past the 96 KiB arena), so the bit is not masked. LBO field 0x3fff (0x3fff0 B) with start 1024, so there is no silent mod-2^18 wrap. UTCCP source past the CTA's 96 KiB shared memory, attribution inferred from a multi-config item | 2.1, 1.4 |
| 700 | D footprint crossing column 512: columns 480 to 543 and 496 to 527 trap, while 480 to 511 runs. D column bit 9 (0x240) or bit 15 (0x8040) set. SF footprint crossing column 512 (SFA at 510, 512 or 600, SFB at 508 or 512). UTCCP footprint past column 511. UTCSHIFT at column 508 | 2.5, 1.4-1.5 |
| 715 | sm_103a: a TS block-scaled UTCQMMA assembled by KernelScope (the in-repo assembler) with kind bits [72:74) = 00 (patched to 11 it runs) [E0590 B300]. Sparse with idesc bit 31 (K=96) on nvf4 and mxf4 SS and TS [E0590 B300]. cg2 K=96 at M=128: SS at N64, N128 and N256 [E0590 B300] and TS at N64 and N256 [E0591 B300]. UTCHMMA with bit 72 (kind I), and both bit-11 UTCQMMA words [E0591 B300]. qs_ss mxf8 M64 N64, hws_ss bf16 M64 N32 and sparse hws_ss bf16 M64 N256 trap as on B200 [E0591 B300] | 1.10, 4 |
| 716 | sm_103a: an SF at an odd TMEM column. SFA or SFB at 383 for K=64 and K=96 [E0590 B300]; SFB at 381 and 385 for nvf4 K=96 M128 N64 SS [E0591 B300] | 4 |

Every invalid idesc tested faults 715, and none hangs.

## Silent hazards

These do not fault, so only a value check finds them.

- TS e2m1 in f8f6f4 and mxf8f6f4 is decoded as E2M3 from the low 6 bits of each byte, so the fp4 code must sit in bits [2:6).
- Invalid sparse-metadata nibbles are clamped and never trap. An SF footprint past the allocation but inside 512 columns once read 0x00.
- Some operands the caller must replicate and nothing checks: .ws TS-A and .ws sparse metadata, SFB in each 32-lane quadrant, at cg2 M=128 TS-A (bf16) and SFA and SFB (mxf8, N64) in lanes 64 to 127, and at cg2 M=256 SFB for all N in each CTA [E0591].
- A NaN scale gives NaN even when all the data is zero (3.4).
- A warp only reaches its own lane quadrant. LDTM and STTM ignore a lane offset of +32 or +64 in the UR and of plus or minus 32 or 0x80000000 in the immediate, while lane +1 faults 716 (1.1, 1.3) [E0590].
- The shared-memory descriptor fields [46:48), bit 48, lbo_mode (bit 52), [53:61), [14:16) and [30:32) have no effect in the configurations tested [E0591]. They were set jointly on A under 64B K bf16, 32B K bf16, none MN bf16, 128B K tf32 and 64B MN bf16, with lbo_mode at 1. Setting them one at a time and the 8-bit kinds were not tested, and lbo_mode does not prevent the mode-1 LBO=16 trap.
- MN-major input in some layouts (tf32 in none, 128B, 64B and 32B; every other tested kind in swizzle mode 1) runs with no trap and drops A·B: an accumulating MMA returned C bit-exact and a !UPT MMA wrote zeros. The test images were 62.5% zero, so a read from wrong addresses that landed in zeros is not excluded (a CPU sweep judged it implausible, needing an offset of 2 KiB or more), and with other data around the operands the result might not be C. Tested only at M128 N64, cg1, one LBO/SBO geometry per layout and one operand MN-major at a time (2.1) [E0591].
- A guard-false MMA, or a plain, .A_KEEP or .A_KEEP-plus-reuse MMA from another warp, silently drops the A collector, and .A_REUSE outside the reuse window re-reads shared memory through its own descriptor (3.9) [E0590][E0591].
- Overwriting a UR 6 cycles or less after a UTCHMMA issues (D address, idesc), or 4 cycles or less after (B descriptor, UTCCP source descriptor), changes what the op does on an idle pipe (2.12) [E0591].
- Disabled output lanes keep their old D even under !UPT (2.10), i8 with saturate 0 wraps on int32 overflow (3.3), and the scale_d immediate is ignored on i8 and block-scaled kinds but applied on dense f8f6f4 (3.6) [E0590].

## 1. Instruction encodings

### 1.1 Opcodes and shared fields

| instruction | [0:9) | sub-op v = [9:12) | low 12 bits | guard | bit 91 |
|---|---|---|---|---|---|
| UTCHMMA, UTCIMMA, UTCQMMA, UTCOMMA | 0x1ea | form: 2 SS, 4 TS, 6 SS+SF, 7 TS+SF | 0x5ea, 0x9ea, 0xdea, 0xfea | UP | 1 |
| LDTM | 0x1ee | 4 (sm_103a LDTM.STAT: 2 [E0590 B300]) | 0x9ee | UP | 1 |
| STTM | 0x1ed | 4 | 0x9ed | UP | 1 |
| UTCCP | 0x1e7 | 4 | 0x9e7 | UP | 1 |
| UTCSHIFT | 0x1e6 | 4 | 0x9e6 | UP | 1 |
| UTCBAR | 0x1e9 | 1 (sm_103a .FLUSH: 4, inferred from the variant name only [E0590 B300]) | 0x3e9 | UP | 1 |
| UTCATOMSWS | 0x1e3 | 2 FIND_AND_SET, 4 AND or OR (CAS: 1, inferred from the variant name only) | 0x5e3, 0x9e3 | UP | 1 |
| UVIRTCOUNT | 0x04c | 4 | 0x84c | UP | 0 |
| FENCE.VIEW.ASYNC | 0x1c6 | 1 | 0x3c6 | regular P | 0 |

- **Guard.** [12:15) is the predicate index (7 is PT or UPT), and bit 15 negates it.
- **Bit 91.** Clearing is illegal on the UTC* instructions, LDTM and STTM, and setting on FENCE and UVIRTCOUNT.
- **Sub-op.** Flips of [9:12) are illegal except the legal MMA-form changes.
- **UR fields** are 8 bits wide and nvdisasm does not check their range, so UR127 to UR254 and odd pair bases print. 0xff is URZ. Which indices run on silicon is on [pipes-and-rates](pipes-and-rates.md).
- **TMEM-address immediate** (LDTM, STTM, UTCCP, UTCSHIFT). It is a signed 32-bit value: bits 0 to 23 in [40:64), bits 24 to 31 in [72:80), and bit 79 prints as +-0x80000000. ptxas folds a constant offset into it. On silicon, tested by binary edits of LDTM, STTM and UTCCP only (the UTCSHIFT immediate was not edited), it is added to the UR address with 32-bit wraparound: for LDTM and STTM 32x32b.x1 at column 16, +1 reaches column 17, -1 column 15 and +0x100 column 272 [E0590], and STTM +0x100 writes exactly column 272 in 128 of 128 cells [E0591]. For UTCCP 128x128b at column 8, +4 reaches columns 12 to 15 and -4 columns 4 to 7 [E0590]. On those three instructions its lane bits act like the UR lane field: lane +1 faults 716 on LDTM, STTM and UTCCP, lane plus or minus 32 and 0x80000000 are ignored, and +64 on UTCCP too [E0590].

### 1.2 UTC*MMA

nvdisasm prints the operands in this order: A, B, tmem[D], tmem[URn], idesc[URn+1][, tmem[URsf] | URmask], [!]UPacc[, imm].

| base | word | nvdisasm | PTX |
|---|---|---|---|
| H SS | 0011e2000800000e00ff040a080075ea | UTCHMMA gdesc[UR8], gdesc[UR10], tmem[UR14], tmem[UR4], idesc[UR5], UP0 | kind::f16 (same word for tf32) |
| H TS | 0045e2000800000e00ff040c100079ea | UTCHMMA tmem[UR16], gdesc[UR12], ... | A = [tmem] |
| H .WS | 0009e2000808000e00ff040a080075ea | UTCHMMA.WS ... | .ws |
| H .WS b1 | 0007e200080e800e00ff040a080075ea | UTCHMMA.WS gdesc[UR8], gdesc[UR10].B_REUSE.B_KEEP.BUFFER1, ... | .ws collector::b1::use |
| I | 0001e2000800010e00ff040a080075ea | UTCIMMA ... | kind::i8 |
| Q | 0009e2000800030e00ff040a080075ea | UTCQMMA ... | kind::f8f6f4 |
| Q+SF | 0007e2000800030e0010040a08007dea | UTCQMMA ..., tmem[UR16], UP0 | mxf8f6f4.block_scale |
| O | 0009e2000800000ec014040a080075ea | UTCOMMA ..., tmem[UR20], UP0 | mxf4.block_scale |
| O.4X | 0001e2000800000e8016040a080075ea | UTCOMMA.4X ..., tmem[UR22], UP0 | mxf4nvf4.block_scale.block16 |

| bits | field | notes |
|---|---|---|
| [0:9) | opcode 0x1ea | — |
| [9:12) | form v | 2 SS, 4 TS, 6 SS+SF, 7 TS+SF. v 6 and 7 are legal only with kind Q and b63 = 0. v 0, 1, 3 and 5 are illegal for every kind |
| [12:16) | guard | 1.1 |
| [16:24) | ignored | — |
| [24:32) | A | SS: shared-memory descriptor UR pair (gdesc). TS: TMEM-address UR. Whether TS+SF uses a pair index here is untested |
| [32:40) | B | shared-memory descriptor UR pair |
| [40:48) | n | URn is the sparse-metadata TMEM address and URn+1 the idesc. Odd n decodes. There is no .SP bit: dense and sparse ptxas pairs differ in this index (UR4 to UR6), otherwise only in operand fields the forms set differently |
| [48:56) | SF or mask UR, 0xff = none | Scaled forms (v 6 and 7, and all O): tmem[URn] with URn the SFA address and URn+1 the SFB address. Unscaled: a trailing URn holding the lane-mask base (non-.ws) or the zero-column-mask pair (.ws) |
| [56:62) | ignored | — |
| 62 | O scale vector | 1 = bare UTCOMMA (2X: mxf4, mxf4nvf4.block32). 0 = UTCOMMA.4X on sm_100a, printed UTCOMMA.BLOCK16 on sm_103a. Ignored when b63 = 0, so mxf8f6f4 has no scale-vector bit |
| 63 | O family | Needs kind 0 and v 2 or 4. Setting b63 on H gives UTCOMMA.4X with tmem[URZ]. I and Q with b63 = 1 are illegal |
| [64:72) | D | TMEM-address UR |
| [72:74) | kind = b72 + 2·b73 | 0 H (f16, bf16, tf32), 1 I (i8), 3 Q (f8f6f4, mxf8f6f4). 2 is illegal |
| 74 | .ASHIFT | Printed on TS H, TS I and dense TS Q. Not printed on SS, TS Q+SF or TS O |
| [75:79) | scale_input_d immediate s, printed as a trailing 0xs | Printed on H only. Silicon applies it on H and dense Q |
| [79:81) | B buffer .BUFFERn (0 to 3) | Printed on H, I and Q unscaled, SS and TS. Not printed on scaled Q or O, with b63 = 1, or with .2CTA |
| 81 / 82 | .B_KEEP / .B_REUSE | Same scope as [79:81) |
| 83 | .WS | H, I and Q unscaled, SS and TS |
| 84 | .A_KEEP | All forms. TS UTCHMMA tmem[A] with .A_KEEP, .A_REUSE or .A_REUSE.A_KEEP assembles and runs at plain TS cycles (8 of 8 shapes) |
| 85 | .2CTA | All forms. UTCHMMA.2CTA.WS decodes but traps 715 |
| 86 | .A_REUSE | All forms |
| [87:90) | accumulate (enable_input_d) UP index | 7 = UPT |
| 90 | accumulate negate | !UP0 |
| 91 | must be 1 | — |
| [92:105) | ignored | — |
| [105:128) | control word | The write scoreboard must be 7 (1.8) |

**Form times O times kind legality.** Bits {9, 10, 11, 62, 63, 72, 73} give 128 words: 20 legal, 104 illegal, 4 <missing>.

| kind (b72, b73) | b63, b62 | v 2 SS | v 4 TS | v 6 SS+SF | v 7 TS+SF | v 0, 1, 3, 5 |
|---|---|---|---|---|---|---|
| H (0,0) | 0,x | UTCHMMA | UTCHMMA | illegal | illegal | illegal |
| H (0,0) | 1,0 | UTCOMMA.4X with tmem[URZ] | UTCOMMA.4X TS | illegal | illegal | illegal |
| H (0,0) | 1,1 | UTCOMMA with tmem[URZ] | UTCOMMA TS | illegal | illegal | illegal |
| I (1,0) | 0,x | UTCIMMA | UTCIMMA | illegal | illegal | illegal |
| I (1,0) | 1,x | illegal | illegal | <missing> | <missing> | illegal |
| (0,1) | any | illegal | illegal | illegal | illegal | illegal |
| Q (1,1) | 0,x | UTCQMMA | UTCQMMA | UTCQMMA with tmem[URZ] | UTCQMMA TS with tmem[URZ] | illegal |
| Q (1,1) | 1,x | illegal | illegal | illegal | illegal | illegal |

The four <missing> words are untested. Not in the word: the kind sub-type (f16, bf16, tf32, f8f6f4 formats) is in the idesc; mxf4 and mxf4nvf4.block32 differ only in the [48:56) UR index, and block16 also clears b62; sf_id is in the idesc; sparsity has no .SP bit but is idesc bit 2 with the metadata address in URn of [40:48); K=96 (sm_103a only) is idesc bit 31 on the ordinary UTCOMMA or UTCOMMA.BLOCK16 word.

### 1.3 LDTM and STTM (tcgen05.ld and tcgen05.st)

| bits | LDTM | STTM |
|---|---|---|
| [0:12) | 0x9ee | 0x9ed |
| [16:24) | Rd | ignored |
| [24:32) | ignored (sm_103a LDTM.STAT: a second register) | ignored |
| [32:40) | TMEM-address UR | Rs |
| [40:64) plus [72:80) | TMEM immediate (1.1) | same |
| [64:72) | ignored | TMEM-address UR |
| 80 | .PACK16BIT | .EXPAND16BIT |
| 81, 82, 87 | shape v = b81 + 2·b82 + 4·b87 | same |
| [83:86) | .xN, N = 2^value (x1 to x128) | same |
| 86, [88:91), [92:105) | ignored | ignored |
| 91 | 1 | 1 |

| v | suffix | PTX shape |
|---|---|---|
| 0 | .16dp128bit | 16x128b |
| 1 | .16dp256bit | 16x256b |
| 2 | none | 32x32b |
| 3 | .16dp64bit | 16x64b |
| 4 | .16dp32bit_t0_t15 | 16x32bx2, first half |
| 5 | .16dp32bit_t16_t31 | 16x32bx2, second half |
| 6 / 7 | .INVALID6 / .INVALID7 | decode, but on silicon a 715 |

The SASS .xN equals the PTX .num. 16x32bx2 lowers to two half-ops on the same register base, the first at the address, the second at address plus immHalfSplitoff. The LDTM read scoreboard and the STTM write scoreboard must be 7 (1.8).

**Register-to-TMEM value map.** Lanes are relative to the warp's quadrant, so warp w starts at lane 32(w%4), and any four warps with distinct w%4 cover all 128 lanes [U: PTX ISA], as warps 0 to 3 did in E0638's passing B300 refill [E0638]. In the table j is the thread's lane, r the register index, and columns relative to the address.

| shape | register r of thread j maps to (lane, column) |
|---|---|
| 32x32b | (j, r) |
| 16x64b, with j = 16h + 4q + 2b + a | (8a + 4h + q, 2r + b) |
| 16x128b, with r = 2p + s | (j/4 + 8s, 4p + j%4) |
| 16x256b, with r = 4p + 2s + e | (j/4 + 8s, 8p + 2(j%4) + e) |
| 16dp32bit_t0_t15 | threads 0-15: (j, r); threads 16-31 untouched |
| 16dp32bit_t16_t31 | threads 16-31: (j-16, r); threads 0-15 untouched |

With .PACK16BIT a register holds lo16(column 2c) | lo16(column 2c+1) << 16, the high halves dropped. With .EXPAND16BIT, bits [0:16) go to column 2c and bits [16:32) to column 2c+1, each zero-extended. A register block p of an .xN op lands at column p times the x1 column width, mapped as in the x1 table. This was checked on 33 of 33 unpacked variants for LDTM and STTM (32x32b and 16x64b at .x4 to .x128, 16x128b at .x4 to .x64, 16x256b at .x4 to .x32, and 16dp32bit_t0_t15 and t16_t31 at .x4 to .x128) with 0 mismatches [E0591]. 16x128b.x128, 16x256b.x64 and .x128, and PACK16BIT or EXPAND16BIT at .x4 and wider were never run.

**Addressing.** The address is the UR plus the immediate, the same for LDTM and STTM.

| form | odd column | even column |
|---|---|---|
| 32x32b .x1 and .x2; 16dp32bit t0_t15 and t16_t31 .x1 | runs at 1 and 3, values at the exact offset | runs at 2, 4, 8 |
| 16x64b, 16x128b, 16x256b .x1; 32x32b .x1 PACK and EXPAND | 716 at 1 and 3 | runs at 2, 4, 8; 16x128b and 16x256b need only even alignment |
| 32x32b .x2 PACK, t0_t15 PACK, t16_t31 PACK | 716 at column 1 | 32x32b .x2 PACK runs at 2 |
| 16x64b, 16x128b and 16x256b .x2, and x1 PACK or EXPAND of those shapes | 716 at column 1 (LDTM of all six; STTM of 16x64b.x2 and 16x256b.x2; STTM of 16x128b.x2 and the EXPAND forms not run) | the .x2 forms run at 2 with exact values, and 16x256b.PACK at 2; 16x256b.x2 also runs at 4 |

32x32b.x2 at column 510 writes exactly columns 510 and 511, and 32x32b.x1 at column 511 writes column 511, with nothing wrapping into the low columns. The 16-lane forms accept +16, selecting lanes 16 to 31 of the quadrant with exact values; lane +32 and +64 are ignored.

### 1.4 UTCCP (tcgen05.cp)

The base word 0023e200080000000000001a0e0079e7 disassembles as UTCCP.T.S tmem[UR14], gdesc[UR26].

| bits | field |
|---|---|
| [24:32) | TMEM destination UR |
| [32:40) | shared-memory-descriptor UR pair (odd values are not rejected) |
| [40:64) plus [72:80) | TMEM immediate |
| [80:82) | decompression d: 0 none, 1 .U4x16P64, 2 .U6x16P32, 3 .INVALID3 |
| {83, 84, 88} | shape s = b83 + 2·b84 + 4·b88 |
| 85 | .2CTA |
| 86 / 87 | destination / source space: 0 = .T / .S, 1 = .???1 |
| 91 | 1 |
| [16:24), [64:72), 82, [89:91), [92:105) | ignored |

All 64 combinations over bits {80 to 84, 88} decode [E0590]. The table gives measured cycles per copy and the completion time of a single copy [E0590].

| s | SASS | PTX | cy/copy | single, cy | TMEM lane L maps to source row r |
|---|---|---|---|---|---|
| 0 | none | .128x256b | 64 | 112 | r = L |
| 1 | .INVALID1 | — | — | — | — |
| 2 | .4dp256bit | .4x256b | 6.625, loop-bound | 77 | row r to lane 32r + (taddr.lane % 32) |
| 3 | .128dp128bit | .128x128b | 32 | 77 | r = L |
| 4 | .2x64dp128bit_lw02_lw13 | .64x128b.warpx2::02_13 | 16 | 77 | r = L % 64 |
| 5 | .2x64dp128bit_lw01_lw23 | .64x128b.warpx2::01_23 | 16 | 77 | r = 32·(L//64) + L%32 |
| 6 | .4x32dp128bit | .32x128b.warpx4 | 8 | 77 | r = L % 32 |
| 7 | .INVALID7 | — | — | — | — |

- **Source layout.** Without swizzle the byte offset is (r//8)·SBO + (r%8)·16 + (c//4)·LBO + (c%4)·4, where c indexes the 4-byte word in the row at TMEM column col0, the no-swizzle K-major core law of 2.1. LBO matters only for the 256-bit shapes, and an LBO or SBO of 0 makes rows alias, which is legal. Layouts 2, 4 and 6 (128B, 64B and 32B) are honoured on every shape; layout 1 is in the trap table.
- **TMEM address.** 4x256b uses lane%32, lane bits 32, 64 and 96 are ignored, and a footprint past column 511 faults 700; column and lane alignment faults are in the trap table.
- **Decompression.** d1 makes output byte e from nibble e of the chunk's low 64 bits into bits [2:6), so an all-ones source gives 0x3C. d2 makes output byte e from 6-bit field e of the low 96 bits, placed in bits [0:6), so an all-ones source gives 0x3F. The padding is ignored. TS UTCQMMA kind::f8f6f4 reads the d1 and d2 bytes as e2m1 and e2m3. With d1 or d2, 128x256b copies at 64 cycles per copy; other shapes run at their plain rates [E0590].
- **4x256b** runs at 6.625, 5.3125 and 4.65625 cycles per copy for U = 8, 16 and 32 copies per loop, that is 4 + 21/U, issue-bound; 4.000 cycles is the loop-free issue interval of one warp, an upper bound on the copy time [E0590].
- **.2CTA.** Each CTA's TMEM receives the full footprint from its own shared memory at the same TMEM address and shared-memory offset, whichever rank issues. The per-copy cost equals 1-CTA: 64 cycles for 128x256b, 32 for 128x128b, 8 for 32x128b_x4 and 6.375 for 4x256b [E0590]. A single copy to the issuer's barrier takes 141 cycles for 128x256b, 109 for 128x128b, 97 for 32x128b_x4 and 100 for 4x256b [E0590]. The peer's completion was not tested.

**Ordering of back-to-back SASS**, with stall 1 and no scoreboard waits:

| producer to consumer | ordered? |
|---|---|
| UTCCP to MMA operand (TS-A; SFA of block-scaled Q), also behind 4 to 8 queued copies | yes, because the MMA waits [E0590]. In a pipelined hand-off within one warp (UTCCP 128x256b into 4 rotating A buffers, TS UTCHMMA bf16) the order also held, but only 1 of that test's 90 rows can tell ordered from unordered [E0591] |
| UTCCP to D of a TS-form MMA (H, Q f8f6f4 and I s8 at M=128 and M=64 [E0590]; block-scaled Q mxf8 and O mxf4 at M=128 [E0591]) | no, a race ordered by lane, in 32 of 36 E0590 cells. At hts N8, lanes 0-7 are correct, lanes 8-23 are stale and lanes 24-127 lose the MMA result, while at N64 and N256 there is no stale class. FENCE.VIEW.ASYNC.T does not fix it, and neither does a fence followed by a dependent LDTM, tested at one distance only. A commit plus an mbarrier wait does fix it [E0591] |
| UTCCP to D of a TS UTCHMMA.WS at M128 N64 and N128 | yes in 16 of 16 cells with no sync, for an unknown reason. The .WS MMA completes about 35 cycles later than the plain TS form, so a timing window is not excluded, and no N8 or N16 cell and no distance ladder were run; use a commit plus an mbarrier wait [E0591] |
| UTCCP to D of an SS-form MMA | no race seen, but ordering is not shown [E0590][E0591]. Behind 4 queued 128x256b copies the SS MMA waits (done at 357 cycles against 165 alone at N8) [E0590], and it waits the same way for copies to a disjoint TMEM region (serial time minus 16 cycles, 4 of 4), so the wait does not depend on the address and its mechanism is unknown [E0591]. Behind 4 queued 32x128b_x4 copies the SS MMA does not wait (parallel time, 4 of 4) [E0591], and those cells passed because the short copies finished first: the TS N8 MMA, which does not wait for copies into D, passed there too [E0590]. Use a commit plus an mbarrier wait |
| MMA to UTCCP onto the same D | no for short MMAs (N=8, and N=16 for Q). On the 128x256b and 32x128b_x4 copies the copy must trail an N=8 MMA by 12 to 19 cycles (TS) or 36 to 49 cycles (SS), and a longer N was ordered [E0590] |
| UTCSHIFT(A) and MMA in either order, UTCSHIFT(D) to MMA, UTCCP and UTCSHIFT in either order | yes |
| MMA to UTCSHIFT(D) | no at N=8, where all lanes end unshifted, and no at N=64, where columns 2, 3, 6 and 7 hold the shifted old D. Ordered at N=256 |
| STTM 32x32b.x8 (warp 0) to TS-A of UTCHMMA M128 bf16, same warp | with one STTM, yes with no fence at STTM-to-MMA distances of 1 to 64 cycles (28 of 28 cells). With 3 or more STTM.x8 queued, no, and the MMA reads the old A in 15 of 16 cells. With 4 queued, each of a FENCE.VIEW.ASYNC.T whose scoreboard the MMA waits on, a fence followed by a dependent LDTM, a commit plus a wait, a NOP gap of 8, 16, 32 or 64 cycles, or issuing the target STTM first, orders it. Deeper queues with a fix were not run [E0591] |
| STTM 32x32b.x8 (warp 0) to D (UPT accumulate) of a TS or SS UTCHMMA M128 | yes in 88 of 88 cells (N8 and N256), with no fence at distances of 1 to 64 cycles, with a fence, with an LDTM, with a commit and a wait, and with 4 queued STTMs. This is shown for these cells only: 8 or more queued STTMs, other STTM shapes and warps 1 to 3 were not tested [E0591] |

Whether a UTCCP races with the D of a 2CTA-form MMA was not tested.

### 1.5 UTCSHIFT (tcgen05.shift)

The base word is 000fe20008010000000000000e0079e6, and the .2CTA witness is 000fd80008210000.

| bits | field |
|---|---|
| [24:32) | TMEM-address UR |
| [40:64) plus [72:80) | TMEM immediate |
| 80 | 1 = .DOWN (0 = .???0) |
| 85 | .2CTA |
| [16:24), [32:40), [64:72), [81:85), [86:91), [92:105) | ignored (no descriptor, no shape) |

On silicon, lane l takes the value of lane l+1 inside each 32-lane sub-partition, and lanes 31, 63, 95 and 127 keep theirs. A shift covers 8 columns from taddr.col. A dependent chain runs at 12.000 cycles per shift, and so do 2, 4 or 8 independent 8-column targets, so the cost is not per target [E0590]. Column and lane faults are in the trap table; column 508 faults 700 [E0590]. .2CTA.DOWN shifts both CTAs on their own data at the same lane and column semantics at 12.000 cycles per shift. A single shift takes 97 cycles to the issuer's barrier, and issue is not throttled through 32 shifts (6.375 cycles per shift) [E0590].

### 1.6 UTCBAR (tcgen05.commit)

The base word 0003e200080000ff000000ff120073e9 disassembles as UTCBAR [UR18], URZ.

| bits | field |
|---|---|
| [24:32) | mbarrier-address UR |
| [32:40) | second UR. ptxas always emits URZ, and its meaning is untested |
| [64:72) | multicast CTA-mask UR, printed only when not URZ |
| 75 | .MULTICAST (ptxas .multicast::cluster) |
| 76 | .WAKEUP (not printed when bit 85 = 1) |
| 77 | .A0TX |
| 85 | .2CTA |
| [110:113) | write scoreboard must be 7 |
| [16:24), [40:64), [72:75), [78:85), [86:91), [92:105) | ignored |

All 16 combinations of bits {75, 76, 77, 85} decode. The decoder does not tie MULTICAST to the mask.

- **Every UTCBAR is exactly one arrival** on its mbarrier, with or without outstanding MMAs. After n commits the pending count is count minus n: count 3 with 1 empty commit leaves 2, 3 with 2 commits leaves 1, 5 with 2 leaves 3, and 5 with 3 leaves 2. On a count-1 barrier the phase parity after n commits is n mod 2, so a count-2 barrier needs two UTCBARs [E0591].
- **PTX tcgen05.commit** gives one arrival per UTCBAR it executes, on B200 and B300. An elected commit gives 1 arrival, a lane-guarded commit one per active lane (1, 5 and 32 lanes give 1, 5 and 32), and an unguarded whole warp 32. ptxas 13.4 lowers an elected commit to one ELECT and one unpredicated UTCBAR, and a one-warp build to a lone UTCBAR with no ELECT. A commit executed by k lanes becomes an ELECT loop of k UTCBARs, with median issue time about 54 + 36·k cycles. Each executing lane arrives once, so initialize the barrier with a count of 1 per committing thread. tcgen05.commit is not warp-collective; ptxas rejects .sync on it [E0598].
- **The mbarrier state token.** Bit 63 is the parity of the current phase, bits [43:63) hold (2^20 minus pending) mod 2^20, and the low word is 0. A fresh count-1 barrier gives 0x7ffff800_00000000, a fresh count-3 barrier gives 0x7fffe800_00000000, and a count-1 barrier after one completed phase gives 0xfffff800_00000000 [E0591].
- **A plain load of the mbarrier word is not a state readout.** The SYNCS unit keeps barrier state in a fully associative, write-back cache of 16 lines of 16 bytes (two adjacent barriers per line), and shared memory receives the word only when the line is evicted, when mbarrier.inval hits a resident line, or at CTA exit [E0584]. So an ld.volatile.shared of a barrier whose line is among the 16 most recently touched returns a stale word that does not change on UTCBAR or PTX arrivals. With a few barriers, after mbarrier.inval and mbarrier.init, it read lo = ((2^20 minus count) mod 2^20) << 1 and hi = the same value << 11 for counts 1, 2, 3, 5, 42 and 1048575, and 0 after a plain init with no write-back [E0591]. A barrier whose line was evicted reads its state as of that write-back; the cache is described on [tma](tma.md). Use the token from mbarrier.arrive or test_wait instead.
- **TRYWAIT on a completed phase returns at once.** SYNCS.PHASECHK.TRANS64.TRYWAIT with the parity of the preceding, completed phase passes at the first try; on a fresh barrier a parity-1 test passes at once. A per-warp parity variable must flip only after a wait that followed that warp's own commit [E0591].
- **Multicast.** UTCBAR.2CTA.MULTICAST with mask 3 runs, and both CTAs' barriers complete (12 of 12 per cluster, over 74 clusters). For a cg1 MULTICAST inside a 2-CTA cluster, the local arrival lands 122 cycles after the commit for mask 1 and mask 3 [E0591]. Mask and cluster faults are in the trap table; WAKEUP and A0TX were never executed.

### 1.7 UTCATOMSWS, UVIRTCOUNT, FENCE.VIEW.ASYNC

**UTCATOMSWS.** One base word disassembles as FIND_AND_SET.ALIGN UP0, UR4, UR6 and another as AND URZ, UR4.

| bits | field |
|---|---|
| [9:12) | 2 = FIND_AND_SET, 4 = AND or OR |
| [16:24) | UR operand 1 (destination, 0xff = URZ) |
| [32:40) | UR operand 2. FIND_AND_SET: column count in 32-column units (N>>5). AND or OR: bitmap (dealloc passes the complement of the mask) |
| 75 | .ALIGN (FIND_AND_SET only) |
| [81:84) | FIND_AND_SET result UP index |
| 85 | .2CTA |
| 87 | AND = 0, OR = 1 (no donor emits OR) |
| [24:32), [40:75), [76:81), 84, 86, [88:91), [92:105) | ignored |

The FIND_AND_SET result latency is 39 cycles for 32 to 512 columns whether it succeeds or fails, and a failed call returns UP = 0 without blocking [E0590]. .ALIGN allocates at the lowest free aligned position, and freed space is reused. FIND_AND_SET without .ALIGN packs allocations unaligned. AND and OR return the old bitmap, which is stale 27 cycles after issue and visible by 30 cycles at most [E0590]. With relinquish_alloc_permit, two CTAs allocating 256 columns each co-reside on every SM at TMEM bases 0 and 256 [E0590].

**UVIRTCOUNT.DEALLOC.SMPOOL 0x80.** [12:16) is the guard UP and [32:64) is an imm32. [16:32) and [64:91) are ignored, there is no .2CTA bit, and bit 91 must be 0.

**FENCE.VIEW.ASYNC.T or .S.** The guard is a regular P predicate, [72:74) is the scope (b73 = 1 gives .T, 00 gives .S, 11 is illegal), [16:72), [74:91) and [92:105) are ignored, bit 91 must be 0, and a read scoreboard makes the word illegal. ptxas lowers fence.proxy.async.shared::cta to MEMBAR.ALL.CTA plus FENCE.VIEW.ASYNC.S. In E0591's collector tests a hand-written FENCE.VIEW.ASYNC.S without the MEMBAR was followed by a correct MMA read of the rewritten shared memory, but every rewrite paired the STS with the fence, no arm left the fence out, and the next MMA issued only after a stall of 31 to 161 cycles on queued MMAs, so the test shows neither that the bare fence orders anything nor that any fence is needed there [E0591]. For a different async-proxy consumer, a TMA store after bar.sync, E0584 saw no stale data even with no fence [E0584]. Keep the full lowering between generic shared-memory writes and an MMA that reads them. .T after an STTM issues without blocking (2 cycles), and an STTM.x1 then .T then an LDTM.x1 at the same address about 3 cycles apart reads the stored value. .T waited on by the MMA orders an STTM before the TS-A read behind 4 queued STTMs, but not a UTCCP before the D of a TS MMA [E0591].

### 1.8 Control word [105:128)

| bits | field | tcgen05 legality |
|---|---|---|
| [105:109) | stall | stall 0 is illegal on all 25 bases |
| 109 | no-yield bit (set keeps issuing, clear marks a switch point) | — |
| [110:113) | write scoreboard, 7 = none | must be 7 on UTC*MMA, STTM and UTCBAR (6, 5 and 3 are illegal). Legal on LDTM, UTCCP, UTCSHIFT, UTCATOMSWS, UVIRTCOUNT and FENCE |
| [113:116) | read scoreboard, 7 = none | illegal (not 7) on LDTM and FENCE.VIEW.ASYNC; legal elsewhere (MMA bases carry read scoreboards 0 to 4) |
| [116:122) | wait mask | legal everywhere |
| [122:126) | reuse | no change in text or control on 25 of 25 bases |
| [126:128) | — | no change |

"Must be 7" rests on the single-flip values 6, 5 and 3. The values 0, 1, 2 and 4 were never decoded.

### 1.9 PTX to SASS (ptxas, sm_100a)

| PTX | SASS |
|---|---|
| alloc.cta_group::1 [s], N | ELECT, UTCATOMSWS.FIND_AND_SET.ALIGN UP0, URd, URn with URn = N>>5 in a NANOSLEEP 0x64 retry loop, STS idx<<5, guardrail ATOMS |
| alloc.cta_group::2 | UTCATOMSWS.2CTA.FIND_AND_SET.ALIGN on the even CTA only, handed over via STAS |
| dealloc ::1 and ::2 | UTCATOMSWS.AND URZ, complement of mask, bit 85 = 0 in both |
| relinquish_alloc_permit ::1 and ::2 | UVIRTCOUNT.DEALLOC.SMPOOL 0x80 plus STS.U8 [0x5c], 1 (identical for both) |
| fence::before_thread_sync and after_thread_sync | no instruction |
| fence.proxy.async.shared::cta | MEMBAR.ALL.CTA plus FENCE.VIEW.ASYNC.S [E0591] |
| wait::st and wait::ld | wait::st becomes FENCE.VIEW.ASYNC.T. wait::ld becomes no fence, only the consumer's scoreboard wait |
| ELF | EIATTR 0x4f = 6 for ::1 and 7 for ::2, on kernels with alloc, dealloc or relinquish |
| mma kind::f16, kind::tf32, kind::i8, kind::f8f6f4 | f16 and tf32 become UTCHMMA kind 0 (identical words), i8 UTCIMMA kind 1, f8f6f4 UTCQMMA kind 3 |
| kind::mxf8f6f4.block_scale | UTCQMMA v 6 (SS) with tmem[URsf] at [48:56); TS is v 7, from the sm_103a ptxas word and absent from sm_100a output [E0590 B300] |
| kind::mxf4.block_scale, mxf4nvf4 block32, scale_vec::2X | UTCOMMA with b63 = b62 = 1, v 2 or 4 |
| kind::mxf4nvf4.block16, scale_vec::4X | UTCOMMA.4X, b62 = 0 |
| A = [tmem] | v 4 |
| scale_input_d immediate, predicate q | the immediate goes to [75:79); the predicate q becomes the accumulate UP at [87:91) |
| collector::a::fill, use, lastuse, discard | fill becomes .A_KEEP, use .A_REUSE.A_KEEP, lastuse .A_REUSE, discard no flag |
| .ws collector::b0::fill, b1::use, b2::lastuse, b3::discard | b0::fill .B_KEEP, b1::use .B_REUSE.B_KEEP.BUFFER1, b2::lastuse .B_REUSE.BUFFER2, b3::discard .BUFFER3 (buffer 0 is not printed) |
| .ws, .sp, .ashift | .ws is bit 83, sparsity has no bit (metadata at URn of [40:48)), .ashift is bit 74 |
| disable_output_lane cg1 (4 words), cg2 (8 words) | cg1 uses [48:56) = UR20 to UR23 with base UR20 (4-aligned), cg2 uses UR8 to UR15 with base UR8 |
| .ws zero-column mask | [48:56) = UR34 (a pair) |
| cta_group::2 | bit 85 on MMA, UTCCP, UTCSHIFT, UTCBAR and the alloc FIND_AND_SET; not on dealloc AND or UVIRTCOUNT |
| tcgen05.cp shapes | s = 0 for 128x256b, 3 for 128x128b, 2 for 4x256b, 6 for 32x128b.warpx4, 4 for 64x128b::02_13 and 5 for ::01_23 |
| .b8x16.b4x16_p64, .b8x16.b6x16_p32 | d = 1 for b4x16_p64 and 2 for b6x16_p32 |
| shift down ::1, ::2 | ::1 becomes UTCSHIFT.DOWN and ::2 becomes UTCSHIFT.2CTA.DOWN |
| commit b64 [bar] | UTCBAR [URbar], URZ. Elected: one ELECT and one unpredicated UTCBAR in a multi-warp build. Executed by k lanes: an ELECT loop that runs UTCBAR k times [E0598] |
| commit multicast::cluster | ::1 becomes UTCBAR.MULTICAST, ::2 becomes UTCBAR.2CTA.MULTICAST |
| ld and st shapes, .num, [t+k], pack::16b and unpack::16b | the shape becomes the v enum, .xN equals .num, k is folded into the immediate, and pack and unpack are bit 80 |

### 1.10 KernelScope assembler quirks

These are behaviour of the in-repo assembler, not the hardware.

- The scale_d immediate accepts 0x1 and 0xf, the only values probed, on UTCHMMA only, refusing 0x0, 0x10 and any immediate on UTCIMMA, UTCQMMA or UTCOMMA. A dense UTCQMMA with scale_d needs a binary edit of bits 75 to 78.
- .ASHIFT is accepted on TS UTCHMMA, UTCIMMA, dense UTCQMMA and UTCHMMA.WS.ASHIFT, although the last traps on silicon. SS UTCHMMA.ASHIFT, UTCQMMA.ASHIFT with SF and UTCOMMA.4X.ASHIFT are refused, so bit 74 needs a binary edit.
- UTCQMMA .A_KEEP and .A_REUSE.A_KEEP are absent from the schema, so bits 84 and 86 need a binary edit. The edited word runs and is legal on SS UTCQMMA mxf8, UTCOMMA mxf4 and UTCOMMA.4X nvf4 at M128 [E0591].
- UTCSHIFT is refused by inline_sass. Patch a UTCCP placeholder by clearing bit 0, setting bit 80 and zeroing [32:40). For UTCSHIFT.2CTA.DOWN, start from a UTCCP.T.S.2CTA.4dp256bit placeholder and make the same three edits.
- TS UTCOMMA.4X with A written as one UR is reportedly refused; write A as a UDV pair, which ran in 10 of 10 cells with no bad values.
- The scheduler models R2UR as 16 cycles before UTCHMMA and 32 before UTCIMMA on sm_100a [E0590] and 13 on sm_103a [E0590 B300], against 6 on silicon for the D TMEM address [E0590] [E0640], and R2UR to LDTM as 13 against 12 [E0590]. Build with force to get the 6-cycle silicon distance only where an R2UR writes D's TMEM address, as E0590 did [E0590]. The B descriptor's high word, which UTCQMMA and UTCOMMA.4X read stale at 6 cycles on B200 and B300, needs 7, an edge measured with patched control words rather than force [E0640]. The scheduler's exact_safe mode models the UR write-after-read law of 2.12. Its fixed latency reads a UTCATOMSWS AND or OR result at 16 cycles, before the result is visible (1.7). No workaround was recorded, and the result is visible by 30 cycles at most [E0590]. The exact_safe mode gives the consumer a read barrier (R4 or R5 on UTCHMMA, R4 or R0 on UTCCP, R0 on UTCBAR) that releases about 14 cycles after an idle UTCHMMA issues and about 9 cycles after a UTCBAR, and it inserts no wait for the LDTM and STTM address URs, which are read at issue [E0591]. A pinned tcgen05 row is refused (REFUSED_SCHED), so leave tcgen05 rows unpinned and set distances with pinned NOPs [E0591].
- A dense if-chain for per-warp roles becomes a BRX jump table and is refused; dispatch by bit test.
- On sm_103a the assembler emits TS block-scaled UTCQMMA with kind [72:74) = 00, which traps 715. Patch bits 72 and 73 to 11.

## 2. Runtime UR inputs

The runtime inputs are the uniform registers the MMA, UTCCP, UTCSHIFT, LDTM and STTM consumers read. Everything is cta_group::1 on B200 (sm_100a) unless a line says otherwise, with [E0590] unless marked [E0591], and B300 cells are tagged. The traps table lists the faults, the Silent hazards section the silent ones.

### 2.1 Shared-memory matrix descriptor (gdesc[URn], 64-bit; A and B; UTCCP uses the same roles and swizzle XOR)

An SS MMA takes A and B as one 64-bit descriptor each, addressed independently; UTCCP shares the field roles and XOR.

| bits | field | behaviour |
|---|---|---|
| [0:14) | start>>4 | odd 16-B multiples honoured, mode 1 excepted; bit 12 honoured; bit 13 traps 700 [E0591] |
| [16:30) | LBO>>4 | used as given, including (0,0), (16,32) and (48,80), to 81920 B; 0x3fff with start 1024 traps 700 (no wrap mod 2^18) [E0591] |
| [32:46) | SBO>>4 | used as given to 65536 B |
| [49:52) | bo | swizzle phase; ignored unswizzled |
| [61:64) | layout | 0 none, 1 mode 1 (128-B rows, 32-B atoms), 2 128 B, 4 64 B, 6 32 B; 3, 5 and 7 trap |
| [14:16), [30:32), [46:48), 48, 52, [53:61) | — | version is 0 to 3; no effect in the configurations tested (Silent hazards) |

The no-swizzle K-major address is start + (r//8)·SBO + (r%8)·16 + (kb//16)·LBO + kb%16, and MN-major is start + (mb//16)·SBO + (k//8)·LBO + (k%8)·16 + mb%16, where r is the row and kb and mb are byte offsets. Swizzle S of 128, 64 or 32 B makes the row S wide, leaves LBO unused while K fits in one row, gives a ^ ((((a>>7) − bo) & (S/16−1)) << 4), and moves the next atom row to plus LBO when K overflows it. In full, K-major with swizzle S is start + (r//8)·SBO + (r%8)·S + kb for kb below S, and an SBO other than 8S is honoured. MN-major with swizzle S is start + (mb//S)·LBO + (k//8)·SBO + (k%8)·S + mb%S, so LBO is the MN-atom stride and SBO is the stride of 8 k rows, and the same XOR applies [E0590][E0591]. Mode 1 uses 128-B rows of four 32-B atoms: K-major is start + (r//4)·SBO + (r%4)·128 + kb, tf32 MN-major is start + (mb//128)·LBO + (k//4)·SBO + (k%4)·128 + mb%128, and the XOR is a ^ ((((a>>7) − bo) & 3) << 5).

Mode 1 accepts 32-B alignment only; its SBO trap and run cells are in the trap table [E0591], and the 32-B rule rests on the MN-major (2048,32) run [E0590].

The phase uses absolute address bits relative to the align(1024) arena: ((addr>>7) − bo) & 7 for 128 B with bo 0 to 7; ((addr>>7) − bo) & 3 with bo mod 4 for 64 B; bit 4 ^= bit 7 ^ (bo&1) for 32 B; ((addr>>7) − bo) & 3 shifted left 5 for mode 1. Setting bo to (start>>7)&7 anchors row 0, and B obeys the same law under TS, .ws and M=64.

For bf16 (K=16 per block) the start advances 32 B per K-block at 128 B with bo 0, at 64 B and at 32 B, and mode-1 tf32 starts blocks 1 to 3 at +32, +64 and +96 B. Sparse at 128 B advances A by 32 B and B by 64 B per block, sparse at 64 B advances A by 32 B, and sparse bf16 and e4m3 at 32 B put B's second 32-B atom row at plus LBO [E0591]. Without swizzle block j starts at start + 2·LBO·j, and MN-major advances by 2·SBO per block, and programmed starts +4096/+8192/+12288 B and +2048/+4096/+6144 B match the base law, so this is untested as a law.

Containers. 16-bit, tf32 at 4 B and 8-bit data use element bytes along K or MN. fp6 and fp4 under f8f6f4 and mxf8f6f4 use chunk16, which puts 16 elements LSB first in each 16-B chunk's first 8 bytes for fp4 and first 12 for fp6, padding the rest, so K=32 is 32 B per row. mxf4 and nvf4 pack two fp4 per byte with element 2j low and 64 elements in 32 B per row, and the absolute nibble order is untested.

MN-major support (idesc bits 15, 16). D=0 marks cells where the MMA ran with no trap and the result showed no A·B contribution: the accumulating form returned C and a !UPT MMA wrote zeros. Whether the operand reads as zero, the product is dropped, or the read lands in zero-filled shared memory is untested, because 62.5% of each test image was zero [E0591].

| kind | none | 128 B | 64 B | 32 B | mode 1 |
|---|---|---|---|---|---|
| bf16 | ok | ok | ok | ok | D=0 |
| f16 [E0591] | ok | ok | ok | ok | D=0 |
| tf32 | D=0 | D=0 | D=0 | D=0 | ok |
| u8, e4m3, s8 [E0591] | ok | ok | ok | ok | D=0 |
| mxf8 [E0591] | ok | ok | ok | ok | D=0 |
| mxf4, nvf4 A | 715 | 715 | untested | untested | untested |
| mxf4, nvf4 B [E0591] | item 715 | item 715 | item 715 | item 715 | item 715 |

A and B were made MN-major separately and never both, and the mxf4 and nvf4 B trap is item-level with its layout unattributed [E0591].

### 2.2 Instruction descriptor, dense kinds (idesc[URn+1], 32-bit)

Illegal values are in the traps table above. One 32-bit word serves every dense kind and both forms; only these fields change what the MMA computes.

| bits | field | behaviour |
|---|---|---|
| [0:2) | sparse selector | sparse only; 16-bit 0 and 1 read column meta+sel, 8-bit 0 only; cg2 16-bit selector 1 reads meta+1 [E0591] |
| 2 | sparse enable | bf16, f16, tf32, e4m3, e5m2, fp6, fp4, u8 and s8 |
| 3 | saturate | i8: 1 clamps to INT32_MAX and INT32_MIN, 0 wraps |
| [4:6) | c_format | 1 F32 (bf16, f16, tf32, f8f6f4), 0 F16 one RNE (f16, six f8f6f4), 2 S32 (i8) |
| [7:10) | a_fmt | f16: 0 f16, 1 bf16; tf32: 2; f8f6f4: 0 e4m3, 1 e5m2, 2 E3M4, 3 e2m3, 4 e3m2, 5 e2m1; i8: 0 u8, 1 s8 |
| [10:13) | b_fmt | the same codes, and A and B may differ |
| 13, 14 | negate A, B | operand sign flip; with C one bit gives D = C − A·B and both give C + A·B |
| 15, 16 | A, B MN-major | 2.1 |
| [17:23) | N>>3 | the written column count exactly; N=0 traps |
| [24:29) | M>>4 | 4 M=64, 8 M=128, and 2 (M=32) only with .ws |
| [30:32) | max_shift (.ws) | bounds the shift s to {0, 8, 16, 32}[max_shift]; alone it changes no value or timing; non-.ws ignores it |
| 6, 23, 29 | — | ignored on bf16 non-.ws and at M128 N64 SS [E0591] |

### 2.3 Instruction descriptor, block-scaled kinds

| kind | SASS | data | scale | K/MMA |
|---|---|---|---|---|
| mxf8 (1X) | UTCQMMA+SF | f8f6f4 formats | ue8m0 | 32 |
| mxf4 (2X) | UTCOMMA | e2m1 | ue8m0 | 64 |
| nvf4 (4X) | UTCOMMA.4X | e2m1 | ue4m3 | 64 |
| mx4x8 (4X) | UTCOMMA.4X, bit 23 = 1 | e2m1 | ue8m0 | 64 |

| bits | field | behaviour |
|---|---|---|
| [0:2) | sparse selector | 0 only; 1 to 3 trap |
| 2 | sparse enable | SS and TS run at M128 at 8 to 256 step 8 for mxf8, mxf4 and nvf4 [E0591] |
| [4:6), [29:31) | sf_id B, sf_id A | byte select: 1X 0 to 3, 2X 0 or 2, 4X 0, SS and TS alike |
| [7:10), [10:13) | a_fmt, b_fmt | UTCQMMA+SF: 0 e4m3, 1 e5m2, 2 E3M4, 3 e2m3, 4 e3m2, 5 e2m1, all 25 pairs of {0,1,3,4,5} exact; UTCOMMA 2X: 1 (e2m1) only; UTCOMMA.4X: 0 is sign-magnitude int4 (0 to 7 and -0 to -7) under both scales, and 1 to 7 read as E2M1, with 2 to 7 tested under ue4m3 only |
| 13, 14 | negate A, B | honoured on all four kinds |
| 15, 16 | A, B MN-major | mxf8 A and B work in none, 128, 64 and 32 B and mode 1 gives 0; mxf4 and nvf4 A and B trap [E0591] |
| 23 | scale format | 1 ue8m0, 0 ue4m3; 4X takes both |
| [24:29) | M>>4 | M=128 only at cg1; the field width for mxf4nvf4 is untested [E0591] |
| 3, 6 | — | bit 3 traps on nvf4 and mxf8 when set alone, bit 6 is ignored on nvf4, and on mxf8 bit 6 left D unchanged under uniform data only, which does not show that bit 6 is ignored [E0591] |
| 31 | k_size | ignored on B200; K=96 is sm_103a only and section 4 owns it [E0590 B300] |

### 2.4 Legal shapes ("legal" = runs without trap)

A trap is 715. Legality is a property of the whole shape, so a kind may run at one M and N and trap at another; the rows give the N sets that ran at cg1 in SS unless marked.

| form | M | N that ran |
|---|---|---|
| dense SS bf16 | 64 | 8 to 256 step 8 |
| dense SS bf16 | 128 | 16 to 256 step 16 plus N%16 = 8 |
| dense SS and TS f16, tf32 | 64, 128 | 8 to 256 step 8 [E0591] |
| dense SS e4m3, s8, u8 | 64 | {8, 16, 24, 32, 48, 64, 96, 128, 192, 256}, e4m3 also every N%16 = 8 and u8 every N%16 = 0 plus 8 and 24 [E0591] |
| the same kinds | 128 | {16, 32, 48, 64, 96, 128, 192, 256}, e4m3, mxf8 and nvf4 also every N%16 = 8 and u8 every N%16 = 0 plus 8 and 24 [E0591] |
| dense N%16 = 8, all 16 values 8 to 248 | 128 for all 11 non-i8 kinds, 64 for the 8 non-block-scaled | SS and TS run [E0591] |
| dense i8 (s8, u8), SS and TS | 64, 128 | the sets above (u8 also every N%16 = 0) plus 8 and 24; N%16 = 8 with N at least 40 trapped 715 in every cell tried (24 of 56 dense s8 cells and 6 of 56 dense u8 cells), and the other 32 s8 and 50 u8 cells are untested [E0591] |
| dense e5m2, e2m3, e3m2, e2m1 | 64, 128 | 8 to 256 step 8 [E0591] |
| dense TS bf16, e4m3, s8, tf32 | 64, 128 | the SS sets; mxf8 and tf32 TS also 56 and 248, and block-scaled TS M=64 traps at 16, 64 and 256 |
| block-scaled SS (mxf8, mxf4, nvf4, mx4x8) | 128 | {8, 16, 24, 32, 40, 48, 56, 72, 104, 120, 136, 200, 248, 256} and {64, 96, 128, 192} |
| .ws SS bf16, e4m3, s8 | 32, 64, 128 | {64, 128, 256}; bf16 traps at the other 29 N, e4m3 and s8 at 16, 32 and 96, plus e4m3 M32 N48 and s8 M128 N24 [E0591] |
| .ws TS bf16, e4m3, s8 | 32, 64, 128 | {64, 128, 256}; M128 bf16 traps at 80 and 192 and e4m3 and s8 at 32; M64 bf16 and e4m3 trap at 8 [E0591] |
| sparse .ws | 32, 64, 128 | 64 and 128, and at M128 N128 also tf32, selector 1 and TS [E0591] |
| sparse SS and TS bf16, tf32, e4m3, e5m2, e2m1 | 64, 128 | 8 to 256 step 8 [E0591] |
| sparse s8 | 64, 128 | M64 {8, 16, 32, 64, 128, 256} and M128 {16, 32, 64, 128, 256}, plus every N at most 24 or N%16 = 0 [E0591] |
| sparse block-scaled SS and TS | 128 | 8 to 256 step 8 [E0591] |
| cg2 dense SS and TS | 128, 256 | 16 to 256 step 16 (bf16 and nvf4, other kinds subsets) [E0590]; N%16 = 8 traps [E0591] |
| cg2 sparse | 128, 256 | bf16, e4m3, s8 and tf32 SS and bf16 TS [E0590], also run, gated: bf16 SS at N16, bf16, e4m3 and s8 SS and bf16 TS at N32, 48, 80, 96, 112, 128, 160, 192 and 224 (all at M128 and M256), and mxf8 and nvf4 SS at M256 at the same N; block-scaled sparse runs at M256 only [E0591] |

For bf16 SS .ws the 60 cells at the other 20 N are each pinned by an N64 control, and the field encodes to 504 while N above 256 was not tried [E0591].

### 2.5 TMEM addresses (32-bit: column = addr & 0xffff, lane = addr >> 16)

The immediate is added with 32-bit wraparound (1.1); an address naming an odd column or bad lane faults instead of rounding down.

| operand | column | lane |
|---|---|---|
| D, non-.ws | even; +2, +4, +6, +8, +16, +34 and +100 run, so there is no 32-column alignment | 1 to 15 trap; +16 moves rows to lane 32·(m//16)+16+m%16 at M64 and traps at M128; +32 ignored |
| D footprint | 240 to 271 and 448 to 511 run, while 480 to 543 and 496 to 527 trap 700, so a footprint that crosses column 512 traps; 480 to 511 runs without wrap, and D column bits 9 and 15 trap 700 | — |
| D, .ws | +2 runs at M32 | +16 traps at M32, M64 and M128; +32 and +64 ignored |
| TS-A, non-.ws | multiple of 4; +4 runs on bf16, tf32, e4m3, nvf4, u8 and mxf8, +8 runs on tf32, e4m3 and nvf4 only (it was not run on bf16, u8 or mxf8), and +2 traps on tf32, e4m3, nvf4, u8 and mxf8 (bf16 traps at +1, +2, +3 and +6) [E0590][E0591] | read at the D lane; +1 traps; +32 ignored; +16 traps for tf32, e4m3 and mxf8 at M128; at M64 the A-lane bit 4 must equal the D-lane bit 4 |
| TS-A, .ws | — | +16 on A or D traps; +32 ignored (hws_ts M128 N64 only) |
| SFA, SFB | odd traps; +2, +4, +8 and +16 for ue8m0 are used as given, not rounded | 1 and 16 trap on both and 31 on SFA |
| SF footprint | SFA 508 (4 columns) and SFB 504 (N=256, 8 columns) run, while SFA 510, 512 and 600 and SFB 508 and 512 trap 700, so column bit 9 is not ignored | — |
| sparse metadata | an odd base column traps, 257 and 259 for bf16 and e4m3; base 258 with selector 1 reads the odd 259 exactly | +32 ignored |
| cg2 | D +2 and +100 exact on both CTAs at M256 and M128, +1 traps; TS-A +4 at M256 and +8 at M128 as given, +2 traps; metadata and SF use +2 | +32 ignored |

At cg2 the offsets were measured only on bf16 and mxf8, the lane offsets only at M256 for +32 [E0591].

### 2.6 D layout in TMEM (D[m][n] -> lane, column; d = D base column)

The mapping is the physical lane and column of each element, and the footprint is what the MMA writes, so a shape overrunning the allocation can fault.

| form | mapping | footprint per CTA |
|---|---|---|
| cg1 M128 (F32, S32) | lane m, column d+n | 128 lanes × N |
| cg1 M128, c_format 0 (F16) | lane m, column d+n with f16 in bits [0:16) and bits [16:32) written 0, not two per column; the same for f8f6f4 and on TS, and C is read from the low half | 128 × N |
| cg1 M64 (SS, TS, sparse) | lane 32·(m//16) + m%16, column d+n | lanes L%32 below 16, × N |
| cg1 .ws M128, M64, M32 | C = N·M/128: lane m + M·⌊n/C⌋, column n mod C | 128 × C |
| cg1 block-scaled M128 | lane m, column n, value-exact for mxf8 | 128 × N |
| cg2 M256, dense and sparse | CTA ⌊m/128⌋, lane m%128, column n | 128 × N on both ranks |
| cg2 M128 dense | CTA ⌊m/64⌋, lane 64·⌊n/(N/2)⌋ + m%64, column n mod N/2; an N96 device check gives 48 = N/2 columns per CTA | 128 × N/2 on both ranks |
| cg2 M128 sparse | CTA ⌊m/64⌋, lane 32·((m%64)//16) + m%16, column n | lanes L%32 below 16, × N |

At cg2 CTA r holds A rows [rM/2, (r+1)M/2) and B rows [rN/2, (r+1)N/2), read with the 1-CTA laws of 2.1 on the local row [E0591]. A non-.ws M64 MMA writes lanes 0 to 15 of each 32-lane quadrant for every issuer, so with rank-dependent counts the CTAs whose rank changed since the last M128 configuration carry exactly 128 bad values (64 stale lanes × 2 columns) [E0591].

### 2.7 TS-A layout (row m sits in the D lane of row m; a = A base column)

A in TMEM is read at the lane of the D row it feeds, so the caller places A in D's lanes.

| kind | A[m,k] location |
|---|---|
| 16-bit (bf16, f16) | column a + k//2, even k in bits [0:16) and odd k in [16:32) |
| tf32 | column a + k |
| e4m3, u8, mxf8, s8 | column a + k//4, byte k%4, little-endian; e5m2 is exact under the same rule (consistency) [E0591] |
| e3m2, e2m3 | one element per byte at column a + k//4, byte k%4, value in the low 6 bits and bits 6 and 7 ignored; at M64 read at the D lane 32·(m//16) + m%16 |
| e2m1 | one element per byte, decoded as E2M3 from the low 6 bits (Silent hazards), at M64 and M128 for every N, dense and sparse [E0591] |
| mxf4, nvf4 | 8 nibbles per column: column a + k//8, nibble k%8; the absolute nibble order is untested |
| sparse TS | compressed A of 32 B per row in 8 consecutive columns at the D lane, little-endian, with mxf4 at column a + j//8 and nibble j%8 |
| .ws TS, dense and sparse | lane block b reads its own copy at lane M·b + m, so A is replicated in every lane block; 8-bit .ws TS is exact with A and metadata replicated at N64 [E0591] |
| cg2 TS (bf16) | M256: A row m at CTA m//128, lane m%128, column a + k//2. M128: A for D(m,n) at CTA m//64, lane 64·(n//(N/2)) + m%64, the D lane, so A is replicated in lanes 64 to 127, and the rivals lane m%64 and lane 64+m%64 score 4096 of 8192 each [E0591] |

At M=64 (bf16) the lanes with L%32 at least 16 are not read (2.6). TS reads A from TMEM, not from the shared-memory A location: at M=128 and N=64, with A at TMEM column 256 and a different random matrix at the shared-memory location, D equals the TMEM-A reference in 8192 of 8192 values for the nine kinds, against 9 to 68 for smem-A [E0591].

### 2.8 Sparse metadata (tmem[URn], [40:48))

A nibble decides which K elements survive. There is one 4-bit nibble per K group, idx0 = min(bits[1:0], 2) and idx1 = max(bits[3:2], 1). Codes 1, 5, a and b repeat an index, so one B element is gathered twice in the order given; the rule is exact for 16 codes and 8 kinds.

| kind | group | index unit | sparsity | K/MMA (A holds K/2) | compressed j for group g |
|---|---|---|---|---|---|
| f16, bf16 | 4 | element | 2:4 | 32 | 2g, 2g+1 |
| tf32 | 2 elements (4 halves) | 16-bit half | 1:2 | 16 | g |
| e4m3, e5m2, fp6, fp4, u8, s8, mxf8 | 4 | element (not pairs) | 2:4 | 64 | 2g, 2g+1 |
| mxf4, nvf4 | 8 | pair of fp4 | 4:8 pair-wise | 128 | 4g to 4g+3 |

For tf32 the value is tf32trunc((H[idx1]<<16) | H[idx0]), with H = [lo(el0), hi(el0), lo(el1), hi(el1)]; codes 0x0 and 0x4 for el0 and 0xE and 0xF for el1 are exactly safe, the other codes splice halves, and code 8 gives lo(el0) | lo(el1)<<16.

| kinds, shape | column | lane | nibble |
|---|---|---|---|
| 16-bit, M128 | meta+sel | (m&~15) &#124; (m&7) &#124; ((g/4)<<3) | 4·((m>>3)&1) + g%4 |
| 8-bit and fp4, M128 | meta + g/8 | m | g%8 (2 columns) |
| M64 (16-bit, 8-bit) | the same laws on the D lane dl = 32·(m/16) + m%16 | lanes 16 to 31 of each quadrant unused | — |
| .ws M32, M64, M128 (nb = 4, 2, 1) | lane block b computes D columns [b·N/nb, (b+1)·N/nb) | reads its own copy at lane M·b + m | the 16-bit law on m, or m for 8-bit |
| cg2 M256, M128 | each CTA applies the M128 law to m%128 or the M64 law to m%64 | in its own TMEM | value-exact for tf32, f16 and u8 at M256 and M128, and s8, e5m2, mxf8 and mxf4 at M256 [E0591] |

For 16-bit kinds at M128, word(L) = (W[L&~8] >> 16h & 0xffff) | (W[L|8] >> 16h & 0xffff) << 16, with h = (L>>3)&1 and W[m] the natural 8-nibble word of row m; at M64 apply it on the D lane.

### 2.9 Block-scale factors (SF pair at MMA [48:56): URn = SFA, URn+1 = SFB)

One byte covers 32 columns of a row; the scale bytes come from a TMEM address pair, so a wrong sf_id silently reads another byte.

| item | law |
|---|---|
| SFA | scale j of A row m: lane m, column sfa + m/32, byte j; 4 columns at M128 |
| SFB | scale j of B row n as read by D row m: lane 32·(m/32) + n%32, column sfb + n/32, byte j; each 32-lane quadrant reads its own copy, over ceil(N/32) columns; for nvf4 n 128 to 223 the column is sfb + n/32 and a wrap to n%128 is ruled out, while n 224 to 255 and the lane law for n at least 128 are untested [E0591] |
| cg2 M256 | each CTA applies the 1-CTA law to its local row m%128; SFB is read from the D row's CTA at column sfb + n//32, so each CTA needs SFB for all N, and the B-half-owner rival scores 8192 of 16384 (mxf8 N64) [E0591] |
| cg2 M128 | SFA at the D lane L = 64·(n//32) + m%64, column sfa + (m%64)//32; SFB at lane 32·(L//32) + n%32, column sfb + (n%(N/2))//32, both 8192 of 8192, measured on mxf8 at N64 with scale codes and data of 1.0, where n//32 equals n//(N/2) and the SFB column is constant, so the form for N above 64 is untested [E0591] |
| byte select | 1X: byte sf_id (0 to 3), column and lane unchanged; 2X: block j uses byte sf_id + j with sf_id 0 or 2; 4X: bytes 0 to 3, sf_id 0 |
| TS forms | 1X column and byte verified; 2X byte set only; 4X byte sum only; the TS lane law and block-to-byte order untested |
| sparse | the same layout and scales per MMA as dense, each covering 2x logical K; SFA byte j/B with j the compressed position and B 32 (mx) or 16 (nv), and SFB byte k/(2B) |
| codes | ue8m0 with idesc bit 23 = 1, and ue4m3 with bit 23 = 0 on 4X only |

tcgen05.cp 32x128b.warpx4 should produce the 4x SFB replication (1.4). That is an inference from section 1.4, not a measurement [U].

### 2.10 Disable-output-lane mask (non-.ws; MMA [48:56) = base UR)

- cg1: 4 URs from a 4-aligned base; UR0 and UR4 work, UR1, UR2 and UR6 trap (traps table).
- Bit i of UR[base+j] is physical TMEM lane 32j+i; at M64 it is still the physical lane (rows at 32·(m//16)+m%16), not the row index, and holds on TS, i8 and e4m3.
- Disabled lanes keep their old D even under !acc; columns at or above N are untouched.
- cg2: 8 URs, words 0 to 3 for rank 0 (the issuer) and 4 to 7 for rank 1, at M256 and M128; a UR4 base traps, the only evidence for 8-alignment.
- .sp and the block-scaled forms were not tested.

### 2.11 .ws zero-column-mask descriptor (64-bit, MMA [48:56) = even base UR)

The descriptor decides which B columns contribute and which are forced to zero per output column, so the shift moves the pattern without moving the B tile.

| bits | field | behaviour |
|---|---|---|
| [0:32) | sc0 to sc3, 8 bits each | start count of sub-mask i: the first run is shortened to max(L_first − sc_i, 1), not a plain skip; tested only for (skip,use) = (2,3) and (1,2) |
| [32:36) | fs0 to fs3 | first value of sub-mask i (0 uses B, 1 zeroes), and runs alternate from it |
| [36:39) | reserved | bit 36 alone with Non-Zero 0 and no shift has no effect; the rest is untested |
| 39 | Non-Zero Mask | 0 gives an all-zero mask whatever the other fields say |
| [40:48) | Skip Span | runs of 1 (B column zeroed), last field+1 columns |
| [48:56) | Use Span | runs of 0 (B column used), last field+1 columns |
| [56:62) | column shift | output column n reads B column n+s, and s must be at most {0, 8, 16, 32}[idesc max_shift] |

- The PTX field text has Skip and Use swapped, and the PTX examples agree with silicon.
- M=128 uses one sub-mask and ignores sc1 to sc3 and fs1 to fs3, M=64 two halves and M=32 four quarters; mask bits index the output column after the shift, and a zeroed column contributes 0.
- The descriptor is 2 URs from an even base; UR1 and UR3 trap 715, UR0, UR2 and UR6 work, junk in words 2 and 3 has no effect.
- It works on TS .ws; on a B_REUSE MMA the mask applies at the reusing MMA, and the collector stores the unmasked B.

### 2.12 UR producer -> tcgen05 consumer (RAW: first distance in cy that reads the new UR value; WAR: Law Y below)

The table gives the first distance in cycles at which a consumer reads the new UR value; a closer write is read as the old value, so the op silently uses the previous descriptor [E0590]. The R2UR distance depends on the operand, not on the R2UR form. After a plain R2UR or an R2UR.BROADCAST, UTCQMMA and UTCOMMA.4X read the B descriptor's high word stale at 4 to 6 cycles and fresh from 7, on B200 and B300 [E0640]. That held on an idle pipe and right after 6 MMAs issued back to back, and on B200 also for a launch's first MMA [E0640]. The D accumulator's TMEM address, the operand E0590 timed, read stale at 4 and 5 cycles and fresh from 6 on B200, on an idle pipe [E0640]. E0637's 1,009 and 1,020 of 2,048 wrong outputs at 6 cycles were this B-descriptor hazard on an idle pipe, and its 19-cycle arm passed by distance alone [E0637] [E0640]. A deeper backlog of queued MMAs was not tested [E0640]. The write-after-read case is Law Y below.

| consumer | R2UR | UIADD3 | UMOV |
|---|---|---|---|
| UTCHMMA, UTCIMMA, UTCQMMA | 6 for the D TMEM address [E0590] [E0640]; 7 for the B descriptor's high word, measured before UTCQMMA and UTCOMMA.4X on B200 and B300 [E0640] | 2 (D TMEM address only) | at most 1 (smallest tested; D TMEM address only) |
| STTM | 12 | 8 | 2 |
| UTCCP (4dp256bit) | 12 | 8 | 2 |
| LDTM | 12 | 8 | 2 (inferred) |
| UTCBAR [E0591] | at most 13 (only 13 run) | — | — |

- Every UIADD3 and UMOV distance, and every distance in the STTM, UTCCP and LDTM rows, was timed with the producer writing the consumer's TMEM address, while the descriptors and the idesc were written long before [E0590]. The only descriptor operand ever timed is the B descriptor's high word, and only with an R2UR producer, where it needs one cycle more than the D address [E0640]. The A descriptor, the B descriptor's low word, the idesc, the scale-factor addresses and the UTCCP source descriptor have no measured RAW distance from any producer, so a UIADD3 or UMOV that writes one of them is untested at 2 or 1 cycles. Leaving at least one cycle more than the table value is a margin, not a measurement.
- B300 reproduces the distances from a plain R2UR, UIADD3 and UMOV to UTCHMMA, 6, 2 and 1 cycles [E0590 B300].
- UTCBAR: the scheduler places R2UR 13 cycles before it, with the stall on the R2UR, on padding NOPs or on the t0 CS2R; R2UR sets no write scoreboard and UTCBAR waits on none, so the silicon threshold is at most 13 cycles and shorter distances were never executed [E0591]. UTCOMMA and UTCSHIFT consumers were not tested apart from the R2UR runs before UTCOMMA.4X above, and how URs feed consumers outside tcgen05 is on [pipes-and-rates](pipes-and-rates.md).

UR write-after-read (Law Y) [E0591]. The conditions were an idle tensor pipe with one SS bf16 M128 N8 MMA, nothing outstanding, an empty commit, 1 CTA and 2 repetitions per distance; the writer is a UMOV (a vector MOV for the STTM data registers) placed d cycles after the consumer issues, with any read-barrier wait cleared by binary edit.
- Read late: the UTCHMMA D TMEM address and idesc change the op if overwritten 6 cycles or less after issue, not from 8 (d=7 was not run); the UTCHMMA B descriptor and the UTCCP source descriptor change at 4 cycles or less and not at 5 or more [E0591].
- Read at issue, so the op sees the old value at every d of 1 or more: the UTCHMMA A descriptor, the UTCCP destination TMEM address, the UTCBAR mbarrier address, the LDTM and STTM address URs, and the STTM data registers.
- Not tested: queued MMAs, larger N, a commit with an outstanding MMA, UTCQMMA and UTCOMMA, the SF and sparse-metadata URs, UTCSHIFT and B300.

## 3. Semantics

The laws below are bit-exact value checks against a per-cell model; B200 sm_100a results unless tagged B300 [E0590].

### 3.1 Element formats and conversions

The f8f6f4 code selects the format [E0590].

| f8f6f4 code | format | law |
|---|---|---|
| 0 | e4m3 | bias 7, 0x7e is 448, subnormals exact, NaN 0x7f and 0xff |
| 1 | e5m2 | bias 15, max 57344, ±inf 0x7c and 0xfc, NaN 0x7d to 0x7f and 0xfe, with 0xfd and 0xff never fed |
| 2 | e3m4 | bias 3 with subnormals, NaN 0x7f and 0xff give 0x7fffffff |
| 3, 4, 5 | e2m3, e3m2, e2m1 | chunk16 in smem, subnormals decoded |

fp4 and fp6 pack LSB-first inside the 16-element chunk, which is the first 8 bytes (fp4) or 12 bytes (fp6) of each 16-B chunk in shared memory, so element i occupies bits [i·w, (i+1)·w) little-endian, invisible when both operands are narrower than a byte [E0590]. In the dense F32 form, 12 of the 30 ordered pairs of different codes 0 to 5 are exact under the law of 3.2, written A times B: e4m3 times e2m1, e4m3 times e2m3, e4m3 times e3m2, e2m3 times e4m3, e5m2 times e2m3, e3m2 times e2m1, e2m1 times e5m2, e4m3 times e5m2, e2m1 times e2m3, e3m4 times e2m1, e2m3 times e5m2 and e3m2 times e5m2; the other 18 were not tested [E0590]. For the block-scaled kinds all 25 pairs of e4m3, e5m2, e2m3, e3m2 and e2m1 are exact, but the data had exact sums, so this says nothing about rounding [E0590].

tf32 truncates toward zero to 10 mantissa bits before NaN and Inf detection, so an fp32 NaN whose payload sits only in the low 13 bits acts as an infinity; rounding to 10 bits or full fp32 are ruled out [E0590]. With c_format 0 the low half of each 32-bit column holds one f16 and the high half is written 0; random high halves do not propagate and 0xabcd is ignored [E0590][E0591]. Products and C sit on the F=25 grid and the grid sum rounds once to f16 with RNE ties-to-even; overflow gives ±inf, any NaN gives 0x00007fff, and RZ, RZ-then-RNE, exact RNE and ties-away all fail [E0590].

### 3.2 Dense float accumulation law (kind::f16, kind::tf32, kind::f8f6f4)

For bf16, tf32 and the f8f6f4 kinds the MMA forms every product exactly, truncates the products and C toward zero onto one grid, sums exactly and rounds once [E0590]. For each D[m,n] the steps are:

1. Decode every element exactly; tf32 is truncated first and subnormals are exact [E0590].
2. Form each product exactly, anchored on s_k = ea_k + eb_k, where a subnormal operand contributes its format's 1−bias, not its actual exponent [E0590].
3. Take X as the largest of the nonzero products' s_k and e_C, the exponent of a nonzero fp32 C; a subnormal C counts as −126, and zero products and a zero C do not enter [E0590].
4. Clamp X to at least −133, so the grid is never finer than 2^−158 [E0590].
5. Truncate every product and C toward zero to a multiple of 2^(X−25), so a C far below the products contributes nothing [E0590].
6. Sum exactly; the intermediate sum does not overflow [E0590].
7. For F32, round once toward zero, with gradual subnormal results, ±inf on finite overflow and +0 for exact cancellation or sums of only −0; for F16, round once with RNE ties-to-even [E0590].

Only −133 fits over −136 to −121 and floors 2^−162 to 2^−149, and it can act only with bf16 or tf32 products and a zero or absent C [E0590]. F=25 beats F=24 and F=26 in at least one case for each input type tested [E0590][E0591]; F=24 or 26, a normalised anchor, floor truncation, RNE per term, RNE output, RN or RZ of the exact sum, and K split into groups of 2 to 16 are rejected [E0590].

Outside the fitting scope of cg1 at M=128 N=64 with K-major A and no swizzle, the law predicts 536,576 of 536,576 F32 cells a priori at M=64 and 128, N=64 to 256, 128 B, 64 B and 32 B K-major with A and B in the same mode, MN-major and mixed layouts, for bf16, f16, tf32, e4m3, e5m2, e2m1, e2m3 and e3m4 [E0591]; cg2, sparse and .ws were not tested [E0590].

C follows steps 3 and 5 for bf16, f16, tf32, e4m3 and e2m1 inputs, and also with c_format 0 [E0590]. For e5m2, e3m4 and e2m3 into F32 an untruncated C is ruled out but rounding variants were not scored [E0591], and C below the anchor with e3m2 was not tested. Any NaN gives 0x7fffffff with no payload propagation [E0590]. A ±inf C stays ±inf, and an opposite-signed inf product gives 0x7fffffff; FLT_MAX and a subnormal C pass through unchanged, so C is not flushed, and finite bf16 and tf32 overflow gives ±inf over FLT_MAX [E0590].

### 3.3 int8 (kind::i8, c_format 2 = S32)

Bit 0 of a_fmt and b_fmt selects signed or unsigned independently per operand, and the result is an exact int32 dot product [E0590]. Saturate, bit 3 of the idesc, is tested with C near INT32_MAX or INT32_MIN because one K=32 MMA without C cannot overflow: 1 clamps to INT32_MAX or INT32_MIN, and 0 wraps two's complement [E0590]. The tested idesc words at M=128 N=64 in bit-3 order are 0x081004a0 and 0x081004a8 for s8 times s8, 0x08100020 and 0x08100028 for u8 times u8, 0x081000a0 and 0x081000a8 for s8 times u8, and 0x08100420 and 0x08100428 for u8 times s8 [E0590]. On sm_103a ptxas 13.3 rejects kind::i8 [E0038 r3] and a hand-edited UTCIMMA word traps 715 on B300 [E0591 B300].

### 3.4 Block-scaled arithmetic

LAW-O covers UTCOMMA 2X and 4X, that is mxf4, nvf4 and mx4x8, and LAW-Q covers UTCQMMA+SF, mxf8 with e4m3 data [E0590]. The scale decode with data 1.0 fits the ue8m0 model for mxf8, mxf4 and mx4x8, and the ue4m3 model with the sign ignored for nvf4 [E0590]. Under ue8m0 f = 2^(c−127), 0x00 is 2^−127, not flushed, 0xff gives 0x7fffffff with any partner, results are zero below −149, denormal from −149 to −127, and +inf above 127 despite RZ [E0590]. Under ue4m3 the sign is ignored, 0x7f and 0xff are NaN even with a zero partner, subnormals are exact, and the largest value 12,845,056 cannot reach inf [E0590].

LAW-O uses 16-element chunks, so a 2X block is 2 chunks, forms P_c = s_c times the chunk sum exactly, and takes E as the maximum es_c over chunks with a nonzero product, so all-zero chunks do not set the grid [E0590]. For ue8m0 es_c is the sum of the two scale exponents; for nvf4 it is the sum of floor(log2) of each scale with F=35, which rules out floor(log2(sfa·sfb)) with F=36 although the E0590 data do not tell them apart [E0591]. Each P_c truncates toward zero to a multiple of 2^(E−35), the sum is exact, and the output rounds toward zero to fp32 with +inf on positive overflow [E0590]. LAW-Q truncates each product toward zero to a multiple of 2^(max(e_a+e_b) + es − 25) from the nominal element exponents and rounds the sum toward zero, and the actual-exponent variant is ruled out [E0590].

The widths are F=35 for mx4x8 and mxf4, F=25 for mxf8, and F=35 with the sum of floors for nvf4, against F=34 or 36, product exponents at F=35 or 36, and exact-then-RZ [E0590][E0591]. For accumulate, a C equal to D1 of an identical preceding MMA gives the LAW-Q grid 2^(max(E, floor(log2 |C|)) − 25), and a uniform LAW-O C that cancels S with e_C above E gives 2^(max(E, floor(log2 |C|)) − 35) [E0590]. These are the only accumulate cases tested. An independent C, a C of opposite sign, e_C below E and the truncation of C were not tested [E0590][E0591].

### 3.5 Sparse MMA (idesc bit 2)

The metadata layout is in §2.8 [E0590]. SS sparse A takes 32 B per row per MMA for every kind, the dense K-major law [E0590]. MN-major applies the dense law with K halved, and 128 B swizzle advances A by 32 B and B by 64 B per K-block [E0590]. Sparse matches dense on all 36 configurations tested [E0590]. Selector 1 for 16-bit kinds reads column meta+1 with the same law at M=128, M=64, .ws and cg2; sparse M=64 and sparse .ws equal dense, cg2 M=128 sparse differs from dense (§2.6), and cg2 M=256 matches for both [E0590]. The scale-factor law under sparsity at cg2 with non-uniform scale factors, the values of block-scaled sparse with the metadata away from the SFA column, selector 1 on e2m3, and tf32 with unclean metadata codes were not tested [E0591].

### 3.6 scale_input_d immediate (MMA bits [75:79))

With s from 1 to 15 on f16, bf16 and tf32 the result is D = A·B + D_old·2^−s, anchored on the scaled exponent, and equals a plain MMA on D_old·2^−s [E0590]. Forming D_old·2^−s is an exact shift that produces denormals rather than flushing them, so 2^−126 becomes 0x100 at s=15; underflow and the sum both round toward zero, so at s=1 (2^24−1)·2^−1 + 16 gives 0x4b00000f [E0590]. The immediate has no effect on a !UPT MMA [E0590]. It applies with an f16 accumulator, where s=15 gives 0x4c06 in the low half (SS only), and on dense f8f6f4 for SS and TS although PTX documents only f16 and tf32 and nvdisasm does not print it [E0590]. It also applies on sparse for f16, tf32 and f8f6f4, and at cg2 for bf16 at s=1 M=256 and e4m3 SS at M=256 [E0590]. D_old is not scaled and nothing traps on i8 or mxf8, mxf4 and nvf4 [E0590]. A scaled −0, cg2 with tf32 or s other than 1, the lane mask and max_shift were not tested [E0590].

### 3.7 .ASHIFT (MMA bit 74)

The MMA reads A unshifted; reading A shifted is ruled out [E0590]. It then rewrites the A tile in TMEM: lane i takes the old lane i+1 value for i mod 32 from 0 to 30, lanes 31, 63, 95 and 127 keep theirs, and each sub-partition shifts alone with no wrap [E0590]. The rewrite follows the A address, so A at column 288 changes only those 8 columns, later MMAs see the shifted tile, and two .ASHIFTs shift by 2 [E0590]. At cg2 each CTA shifts the same pattern [E0590]. It applies on bf16, tf32, e4m3, s8, mxf4 and nvf4, and on mxf4 and nvf4 the lane map is fixed only modulo 14 [E0590]. It has no effect on mxf8, and f16-format A, the other f8f6f4 formats and u8 were not tested [E0590]. Completion time rises by 4 cycles at N of 32 and above for tf32, f16, e4m3 and s8, by 2 for nvf4 and by none for mxf8 [E0590]. A non-zero lane base, concurrent LDTM or STTM, and TS M=128 at N=8, 24 and 40 were not tested [E0590].

### 3.8 Mask and shift costs (.ws)

A zero-column descriptor without a shift leaves cycles per MMA unchanged and adds 1 cycle to a single completion; a column shift costs throughput [E0590]. Each cell gives cycles per MMA, with the single completion in parentheses, at base, shift 8 (max_shift 1) and shift 32 (max_shift 3) [E0590]:

| M | N=64 | N=128 | N=256 |
|---|---|---|---|
| 128 | 48, 50, 56 (136, 139, 145) | 74, 76, 82 (168, 171, 177) | 138, 140, 146 (232, 235, 241) |
| 64 | 32, 34, 42 (106, 111, 121) | 48, 50, 60 (122, 127, 139) | 80, 82, 92 (154, 159, 171) |
| 32, shift 8 only | 28, 32 (98, 103) | 44, 48 (114, 119) | 76, 80 (146, 151) |

max_shift alone does not change the B_KEEP fill width, so exactly N columns are captured [E0590].

### 3.9 Collectors

For non-.ws MMAs, SS and TS share one A collector [E0590]. Inside the reuse window of back-to-back MMAs or a commit without a wait, .A_REUSE ignores its own descriptor and uses the filled A, and at M=128 N=256 also ignores the smem content [E0590][E0591]; after a commit and a wait, or in separate blocks, it silently re-reads smem through its own descriptor [E0590]. The drop threshold runs from before the first MMA issues to after the second. The base windows are on [tensor-cores](tensor-cores.md); in the W block (a delay sweep in 32-cycle steps) the last keep and first drop are 177 and 209 at M=128 N=256 with none queued and at M=128 N=64 with 4 queued, and 273 and 305, 369 and 401, and 593 and 625 at M=128 N=256 with 1, 2 and 4 queued MMAs [E0591]. In the WF block (a counted loop with NOP pads) the first queued N256 MMA adds 83 to 104 cycles, and the two blocks are not comparable [E0591]. Every MMA tested between fill and reuse drops the collector, except an executed .A_REUSE.A_KEEP from the owning warp. The tested MMAs were plain SS, plain .ws and .ws B_KEEP [E0590], and guard-false MMAs and plain, .A_KEEP and .A_KEEP-plus-reuse MMAs from another warp of the CTA [E0591]; .ws and TS MMAs from another warp were not tested. use keeps it, lastuse invalidates it, and .A_REUSE without .A_KEEP reads memory [E0590].

TS UTCHMMA tmem[A] with the collector bits runs with correct D [E0590], and block-scaled .A_KEEP is legal on SS mxf8, mxf4 and nvf4 at M=128 [E0591]. Concurrent issuers each get their own exact D, and the rate falls to the plain law [E0590][E0591]. A plain, .A_KEEP or .A_KEEP-plus-reuse MMA from another warp evicts the A collector, so collectors are not private to each warp, and a shared collector with no owner tag is ruled out too. The model that fits is one A collector owned by the warp that filled it last. Whether it is one per SM or one per CTA was not tested because every launch had 1 CTA, and .ws and TS MMAs from another warp were not tested [E0591]. Concurrent .ws issuers lose their B buffers, and every reuse re-reads smem, while a single warp on any buffer keeps it [E0590]. A guard-false MMA does not execute but still drops the A collector even under the collector bits [E0590][E0591]. On .ws it invalidates the buffer it names [E0591].

BUFFER0 to BUFFER3 are four independent buffers [E0590][E0591]. Buffers survive a commit, a wait and a reload boundary but not a kernel launch: a lastuse without a fill in a later launch reads smem on all 148 SMs tried [E0590][E0591]. A buffer that was never filled reads smem [E0590]. B_REUSE skips smem and ignores its own descriptor, but a reuse with a different N or M re-reads smem [E0590]. lastuse invalidates, a .ws discard on buffer n invalidates buffer n and spares the others, and a non-.ws MMA invalidates every buffer [E0590][E0591]. An op from another warp issued 15 to 39 cycles after a warp's own op invalidates that warp's buffer, while a fill 9 cycles later does not [E0591]. A shifted use extends the buffer and an unshifted use does not, so after a shift-8 use a shift-8 lastuse returns the use-time smem for columns 56 to 63, and the extra shifted columns come from the fill's smem address [E0590][E0591]. TS .WS on BUFFER1 to BUFFER3 without collector bits, tested on kind::f16 M128 N64 only, discards only its own buffer [E0591].

## 4. sm_103a (B300) deltas

Apart from the items below, the laws of sections 2 and 3 rest on B200 unless a line is tagged B300; a same-day B300 sample reproduced the R2UR, UIADD3 and UMOV forwarding distances to UTCHMMA (66 of 66 cells), sparse FP4 K=64 M128 N64 (4 of 4), 303 one-CTA cells of legality and cost (dense and sparse, SS, TS and .ws, 11 kinds, M32, M64 and M128, N8 to 256, with 3 traps; the value gate covers columns 0 and N-1 only), the cg2 M128 D footprint, the SF column granularity, the kind I and bit 11 traps, the K=96 extensions below, and the PTX commit arrival counts [E0590 B300][E0591 B300][E0598 B300]. The sampled cost cells and traps reproduce on B300, with three exceptions in the table below: kind I (UTCIMMA) and sparse block-scaled MMAs with idesc bit 31 set run on B200 but trap 715 on B300, and three TMEM 32x32b store timings differ by up to 2.5 cycles. Forms outside the sample were not run on B300, among them .ws TS (hws_ts) and the Q and I .ws forms (qws_ss, iws_ss), so their B300 cost and legality are untested [E0591 B300]. Block-scaled mxf8 TS (qs_ts) was outside that sample but does run on B300, at 32 cycles per MMA at N64 and 128 at N256 [E0590 B300]. A value law tested on B200 stays unverified on B300 unless this section names it.

| item | sm_100a | sm_103a |
|---|---|---|
| MMA field positions | section 1.2 | identical in all 19 words |
| b63 = 1, b62 = 0 | UTCOMMA.4X | UTCOMMA.BLOCK16, the same bits, spelling only [E0590 B300] |
| kind I (bit 72 on UTCHMMA) | UTCIMMA | illegal in the decoder. Silicon: bit 72 set on all 18 UTCHMMA words of an SS kernel with the s8 idesc 0x081004a0 traps 715, while the unedited bf16 control in the same batch runs at 48 cycles. No cross-control separates the opcode from the idesc [E0591 B300]. E0638's probes, bit 72 with a bf16, s8 or u8 idesc and an s8 idesc without it, in SS and in TS except TS with u8, failed with an unrecorded CUDA error while their bf16 controls ran, and no control shows that the patched word is a valid UTCIMMA encoding [E0638] |
| bit 11 (v 2 to 6) on UTCHMMA or UTCOMMA.BLOCK16 | illegal | decodes as UTCQMMA with tmem[URZ] or tmem[URn] (kind 0, b63 0 or 1), and both words trap 715 on silicon. Other kinds were not flipped [E0591 B300] |
| other flipped bits 9, 10 and 73 illegal, 48, 62, 63, 74, 75 and 79 to 87 | — | same as sm_100a |
| O-family TS | v 4 | v 4, with A printed as one UR |
| K=96 FP4 block-scaled | idesc bit 31 ignored, K stays 64, no trap | idesc bit 31 on the same UTCOMMA or UTCOMMA.BLOCK16 word gives K = 96 per MMA. An nvf4 M128 N16 K=96 cell costs 59 cycles per MMA [E0590 B300] |
| UTCCP spellings | 6 shapes plus U4x16P64 and U6x16P32 | the same 8 tokens |
| sm_103a-only witness | — | LDTM.STAT.16dp32bit_t0_t15.x2.MAX.S32.NAN R3, R124, tmem[UR12] has v[9:12) = 2, the extra register in [24:32) printed first, R124 in [16:24), shape and xN at the sm_100a positions, and [64:72) = 0x11 holding .MAX.S32.NAN by inference. Also @UP0 UTCBAR.FLUSH, v = 4, variant name only [E0590 B300] |
| KernelScope | — | 2117 of 2118 MMA-donor and 976 of 976 cp-donor instructions are bit-exact. The miss is a TS block-scaled UTCQMMA emitted with kind 00 that traps 715; with bits 72 to 73 set to 11 it runs at 32 and 128 cycles per MMA at N64 and N256 [E0590 B300] |
| same words on silicon | — | B300 equals B200 on the same-day sample, 11 MMA cells at 99 of 99 fields and UTCCP 12 of 12 [E0590 B300], and 303 one-CTA cells (286 compared the same day) and 25 of 25 cg2 K=64 cells [E0591 B300]. TMEM 32x32b matches 19 of 24 fields with 5 nw16 misses of at most 2 cycles, and the two load misses do not reproduce. The three store misses (x1 st_lat 36.0 to 36.5 against 34, x32 st_lat 89.5 against 88.5, x32 st cy/op 64.0 to 64.5 against 66.5) reproduce, but the cubins differ in control fields of every timed window, so silicon versus build is untested [E0591 B300] |
| cg2 M128 dense D footprint | 128 lanes x N/2 per CTA | 128 lanes x N/2 columns per CTA on both ranks, with columns [N/2, 256) untouched, shown for block-scaled K=64 over 74 clusters; the W = N control fails by exactly 128 x 32 x 74 words per rank. The element map is not re-tested on B300 [E0591 B300] |

**K=96 runtime inputs and semantics.** These rows are B300 at M128 N64 unless the row says otherwise.

| item | K=96 behaviour |
|---|---|
| bit 31 elsewhere | a no-op on mxf8f6f4, dense f8f6f4 (where bit 31 is max_shift) and bf16, with no trap and no change to K or cost [E0590 B300] |
| traps | sparse plus bit 31 traps 715 for nvf4 and mxf4 in SS and TS, where B200 runs the same idesc as sparse K=64 [E0590 B300]. cg2 K=96 needs M=256: M=128 traps 715 for SS at N64, N128 and N256 [E0590 B300] and for TS at N64 and N256 [E0591 B300], while cg2 TS M=256 at N16, N32 and N48 is legal with D = 96 per MMA [E0591 B300]. Block-scaled M=64 traps 715 at K=64 and K=96, SS at N64 [E0590 B300] |
| A and B smem bytes per K-major row | the first 48 B are read (nvf4 8-B segments 0 to 5, mxf4 16-B segments 0 to 2), and later segments contribute 0 [E0590 B300] |
| TS-A | 12 contiguous columns j = 0 to 11, all 128 lanes [E0590 B300]. A random A in smem matches at most 41 words per cell, so A is read from TMEM [E0591 B300] |
| mxf4 scales | 3 per row, and block 2 sits at byte 2 of the same word as blocks 0 and 1 [E0590 B300] |
| nvf4 scales | blocks 0 to 3 as K=64, blocks 4 and 5 at column O + q/g and byte s - 4, where q is the SFA lane quadrant, g the SFB n-group and O = 4 x ceil(G/4) with G = M/32 or N/32. SFB was measured at every G from 1 to 8 (N32 to N256 in steps of 32), giving O = 4, 4, 4, 4, 8, 8, 8, 8, with N=192 giving O = 8; 32 of 32 cells decode and 12 of them rule out O = G [E0591 B300]. The O law was measured for SFB only, at M128 SS with lane-uniform windows, so the SFA form and TS are extrapolated and blocks 1 and 2 are inferred [E0591 B300] |
| values | with random e2m1 A and B, scales 1.0 and non-aliased SBO 512, D[m][n] = sum over k < 96 of a(m,k) b(n,k) exactly for 217,088 of 217,088 words (nvf4 and mxf4, SS and TS, N8, N32, N128 and N256). The K=64 model matches at most 76 words per cell, the K=64 controls on the same images are 16 of 16 exact, columns [N, 256) keep the sentinel, and the scaled probes are also exact [E0590 B300][E0591 B300] |
| accumulation law | UTCOMMA (mxf4) and UTCOMMA.BLOCK16 (nvf4) at K=64 and K=96, SS and TS, follow LAW-O at F=35, as on B200. On data whose large chunks cancel exactly, 17 single-MMA launches at M128 N64 matched F=35 to the bit in all 8,192 outputs each, while F=34, F=36 and exact-then-RZ each missed 3,688 to 8,072. For nvf4 the data cannot separate F=36 from exact, or the sum of floors from floor(log2(sfa·sfb)), and the truncation of C was not tested [E0650] |
| SF address | column granularity is 2, as on B200, and an SFA or SFB at 383 traps 716 in 8 of 8 cells at K=64 and K=96 [E0590 B300]. SFB 381 and 385 trap 716, while SFB 382 (2 mod 4), 386, 388, 392 and 400, and SFA 386, run and are read at exactly sfb + n/32 or sfa + m/32 with no rounding, and the 384 controls are exact, so alignment of 4 columns or more is ruled out [E0591 B300]. Those cells were nvf4 K=96 M128 N64 SS block 0, so mxf4, TS, K=64 and the SF lane map are untested [E0591 B300] |
| smem descriptor | at LBO 128 and SBO 256 with 48-B rows, chunk 2 of 8-row group g is read from [256, 384) B past the group start, that is group g+1 (7669 to 7677 of 8192 outputs wrong with random A [E0638]). Both SBO 384 and SBO 512 give 0 of 8192 mismatches on random A (mxf4 and nvf4, K=96 N=64) [E0638]. With uniform A, SBO 384 and 512 cost the same as SBO 256 per MMA and for a single MMA [E0591 B300], while E0638's random-data cells compared only single-MMA latency, the same in every SBO cell [E0638] |
| cg2 M=256 | D = 96 per MMA over the whole two-rank footprint with the sentinel kept beyond it, 18 of 18 cells (SS N64, N128 and N256, TS N16 to N256, nvf4 and mxf4) with uniform fills and an aliased SS descriptor; the cg2 element map is untested [E0591 B300] |

Whether the sm_103a assembler accepts the .4X text was not tested.

## Not known

- The opcodes 0x1e4 and 0x1e5, and how .ASHIFT and scale_d render when assembled into TS I and TS Q [E0590].
- The meaning of UTCBAR [32:40), .FLUSH on sm_100a, the WAKEUP and A0TX encodings on silicon, and UTCBAR.MULTICAST masks other than 1 and 0x80000000 [E0590][E0591].
- The UTCCP tokens INVALID1, INVALID7, INVALID3 and ??? on silicon, and the UTCSHIFT immediate [E0590].
- FENCE with b72 = 1 and b73 = 0, whether its MEMBAR or the bare FENCE.VIEW.ASYNC.S is needed between an STS and an MMA that reads it, and a positive control that shows a stale LDTM [E0591].
- Other UVIRTCOUNT ops and UTCATOMSWS.CAS [E0590].
- Which fields LDTM and STTM ignore beyond all-ones patterns and the 32x32b.x1 template [E0590].
- idesc: c_format 2 or 3 on the other f8f6f4 formats, bits 6, 23 and 29 beyond M128 N64 SS, the second negate bit on f16 and the 8-bit kinds, and selectors 1 to 3 on e5m2, s8, e2m3 and the sub-byte kinds [E0590][E0591].
- .ws legality at the 20 N that bf16 SS settled for the other forms (4 of 300 cells run, all traps), and N greater than 256 for every form [E0591].
- Scale-factor alignment beyond the tested cells and the SF lane map [E0591].
- The cause of the 700 at LBO field 0x3fff and of the SBO wrap, and whether the D = 0 MN-major cases drop the product or read wrong addresses [E0591].
- On sm_103a: every law outside the validation sample, flips of LDTM, STTM, UTCCP and UTCBAR, K = 96 with .ws, scale_d, the lane mask or the collectors, cg2 K = 96 semantics on random data, and sparse with K = 96 beyond one configuration [E0590 B300][E0591 B300].

