---
updated: 2026-12-17
sources: uarch-wiki/tcgen05-isa.md, uarch-wiki/ninja-tricks.md
---
# tcgen05 ISA: SASS encodings, UR inputs and semantics (B200, B300)

Bit maps of the tcgen05 SASS ops, their runtime UR operands, op-to-op ordering and arithmetic. Rates and cost laws are on [tensor-cores](tensor-cores.md).

- Untagged = B200 (sm_100a), unverified on sm_103a. Encodings = nvdisasm verdicts; decoder acceptance ≠ silicon legality. Bit 0 = LSB, ranges [lo:hi).
- Faults: 715 ILLEGAL_INSTRUCTION, 716 MISALIGNED_ADDRESS, 700 ILLEGAL_ADDRESS, clean unless marked hang. Every invalid idesc tested faults 715.
- H/I/Q/O = UTCHMMA/UTCIMMA/UTCQMMA/UTCOMMA. SS = A from smem descriptor, TS = A from TMEM. cg1/cg2 = cta_group::1/::2. SFA/SFB = block-scale factors. UP = uniform predicate. 1X/2X/4X = scale vectors of mxf8 / mxf4 / nvf4.

## Hazards

Hangs and missing completions:
- !! Two UTCBARs to one count-1 mbarrier before its wait → the barrier is back at its starting parity, the wait never passes. A PTX tcgen05.commit run by all 32 lanes = 32 UTCBARs, same hang, B200 and B300 [E0591][E0598]. Do: commit from one elected lane, or init count = 1 per committing thread.
- !! tcgen05.alloc that cannot fit (e.g. a second alloc in one CTA, 256 then 512 columns) → ptxas's NANOSLEEP retry loop never exits.
- !! UTCBAR.2CTA [bar], URZ (cg2 commit without .MULTICAST) arrives only on the issuer's barrier [E0591]. Do: UTCBAR.2CTA.MULTICAST mask 3.
- !! cg1 UTCBAR.MULTICAST mask 2 in a 2-CTA cluster → local barrier never completes. Mask 0x80000000 (own bit absent) in a 1-CTA launch → never arrives, no trap [E0591].
- !! TRYWAIT on the parity of an already completed phase passes at once (a fresh barrier passes parity 1) → flip a per-warp parity only after a wait that followed that warp's own commit [E0591].

Silent wrong results:
- !! UR overwritten too soon after issue (Law Y, idle pipe) → op uses the new value: UTCHMMA D address and idesc at ≤6 cycles (safe from 8; 7 not run), B descriptor and UTCCP source descriptor at ≤4 (safe ≥5) [E0591]. Under queued MMAs untested (T17).
- !! UR written closer than the RAW distance (UR forwarding table) → old value read [E0590].
- !! UTCCP into D of a following TS MMA races by lane in 32 of 36 cells [E0590]: at N8 lanes 0-7 correct, 8-23 stale, 24-127 lose the MMA result. FENCE.VIEW.ASYNC.T does not fix it; commit + mbarrier wait does [E0591] (T18).
- !! MMA then UTCCP onto the same D is unordered for N=8 (N=16 for Q): the copy must trail by 12 to 19 cycles (TS) or 36 to 49 cycles (SS) [E0590]. MMA then UTCSHIFT(D) is unordered at N=8 and N=64.
- !! ≥3 queued STTM 32x32b.x8 then TS-A read by UTCHMMA M128 bf16, same warp → old A in 15 of 16 cells. With 4 queued any one fixes it: FENCE.VIEW.ASYNC.T that the MMA waits on, commit + wait, NOP gap of 8 to 64 cycles, or issuing the target STTM first [E0591].
- !! TS e2m1 under f8f6f4 and mxf8f6f4 is decoded as E2M3 from the low 6 bits of each byte → put the fp4 code in bits [2:6).
- !! Unchecked replication: .ws TS-A and .ws sparse metadata in every lane block; SFB in each 32-lane quadrant; cg2 M128 TS-A, SFA, SFB in lanes 64 to 127; cg2 M256 SFB for all N in each CTA [E0591].
- !! A warp reaches only its own lane quadrant (warp w → lanes from 32(w%4)); LDTM/STTM ignore lane +32 or +64 [E0590] → lane base from w%4 itself; any 4 warps with distinct w%4 cover the 128 lanes [U: PTX ISA], as warps 0-3 did in E0638's passing B300 refill [E0638].
- !! Some MN-major inputs run with no trap and show no A·B (C returned, zeros under !UPT): tf32 except mode 1; bf16, f16, 8-bit, mxf8 in mode 1. Test images were 62.5% zero, so a wrong-address read is not excluded; M128 N64 cg1 only [E0591].
- !! A guard-false MMA, or a plain, .A_KEEP or .A_KEEP-plus-reuse MMA from another warp, drops the A collector; .A_REUSE outside the reuse window re-reads smem via its own descriptor [E0590][E0591].
- !! M64 (non-.ws) writes only lanes 0-15 of each 32-lane quadrant for every issuer, and lanes 16-31 keep old D. In two-CTA launches with rank-dependent counts, the CTAs whose rank changed since the last M128 config carry exactly 128 bad values (64 stale lanes × 2 columns) [E0591].
- !! Disabled output lanes keep old D even under !UPT. i8 saturate 0 wraps. scale_d is ignored on i8 and block-scaled kinds, applied on dense f8f6f4. A NaN scale gives NaN even with zero data. A wrong sf_id reads another scale byte. Bad sparse-metadata nibbles clamp [E0590].
- !! KernelScope's fixed latency reads a UTCATOMSWS AND/OR result at 16 cycles, before it is visible (by 30 at most) [E0590].

Faults:
- !! 716: D at an odd column or D lane field 1 to 15 (+16 traps at M128 non-.ws and under .ws); TS-A column not a multiple of 4, or lane +1; SFA/SFB odd column; sparse-metadata odd base; UTCCP column not a multiple of 4 or lane not a multiple of 32; LDTM/STTM lane +1, +16 on 32x32b, odd column on 16-lane and PACK forms; descriptor mode 1 with start, LBO or SBO an odd multiple of 16 B.
- !! 700: D or SF footprint crossing column 512 (no wrap); D column bit 9 or 15; UTCCP footprint past column 511; smem start bit 13 or UTCCP source past the 96 KiB smem.
- !! 715 shape: N=0; cg1 M 48, 96, 112 or 256; M=32 without .ws; block-scaled M ≠ 128 at cg1; cg2 M=64 or N%16 = 8; kind::i8 with N%16 = 8 and N ≥ 40 (every cell tried, most untested); .ws N outside {64, 128, 256}; sparse + .ws + N256; descriptor layout 3, 5 or 7 (1 on UTCCP).
- !! 715 modifiers (every cell tried): .ASHIFT outside TS at cg1 M=128 or cg2; scale_d with .WS; any B-collector modifier on a non-.ws MMA; .2CTA.WS; lane-mask base not 4-aligned at cg1; zero-column-mask base odd.
- !! 715 idesc value family: bad c_format, saturate on float kinds, negate on i8, a_fmt/b_fmt 6 or 7, sf_id, sparse selector, scale-format bit, MN-major on mxf4 and nvf4, LDTM/STTM shape v 6 or 7.
- !! B300 715: sparse + idesc bit 31 (K=96) on nvf4 and mxf4; cg2 K=96 at M=128 (use M=256); kind::i8 unusable (ptxas 13.3 rejects it [E0038]; a hand-edited SS word with bit 72 and an s8 idesc traps 715 [E0591 B300]; E0638's patched SS and TS probes fail with no error code recorded [E0638]); block-scaled M=64; KernelScope's TS block-scaled UTCQMMA has kind [72:74) = 00 → patch to 11 [E0590 B300][E0591 B300]. B300 716: SF at 383; SFB 381 and 385 for nvf4 K=96 [E0590 B300][E0591 B300].

More: per-cell trap lists, exact idesc trap values, B-collector and .ws N cells, 700 edge cells → [uarch-wiki](../../uarch-wiki/tcgen05-isa.md#traps)

## Opcodes and shared fields

- Low 12 bits: UTC*MMA 0x5ea, 0x9ea, 0xdea, 0xfea (v [9:12) = 2 SS, 4 TS, 6 SS+SF, 7 TS+SF); LDTM 0x9ee; STTM 0x9ed; UTCCP 0x9e7; UTCSHIFT 0x9e6; UTCBAR 0x3e9; UTCATOMSWS 0x5e3 FIND_AND_SET, 0x9e3 AND/OR; FENCE.VIEW.ASYNC 0x3c6.
- Guard [12:15) = UP index (7 = UPT; FENCE takes a regular P), bit 15 negates. Bit 91 = 1 except FENCE and UVIRTCOUNT. UR fields 8 bits, unchecked; 0xff = URZ.
- TMEM immediate (LDTM, STTM, UTCCP, UTCSHIFT): signed 32-bit, bits 0-23 in [40:64), 24-31 in [72:80); ptxas folds constant offsets into it. On LDTM, STTM and UTCCP only (UTCSHIFT immediate untested), it is added to the UR address with 32-bit wrap and its lane bits act like the UR lane field [E0590].

## UTC*MMA word

| base | word |
|---|---|
| H SS (kind::f16, tf32) | 0011e2000800000e00ff040a080075ea |
| H TS | 0045e2000800000e00ff040c100079ea |
| Q (kind::f8f6f4) | 0009e2000800030e00ff040a080075ea |
| Q+SF (mxf8f6f4) | 0007e2000800030e0010040a08007dea |
| O (mxf4) | 0009e2000800000ec014040a080075ea |
| O.4X (mxf4nvf4 block16) | 0001e2000800000e8016040a080075ea |

| bits | field |
|---|---|
| [24:32) | A: SS descriptor UR pair; TS TMEM-address UR |
| [32:40) | B descriptor UR pair |
| [40:48) | n: URn = sparse-metadata address, URn+1 = idesc |
| [48:56) | scaled: URn = SFA, URn+1 = SFB; unscaled: lane-mask base or .ws zero-column-mask pair; 0xff none |
| 62, 63 | O scale vector (1 = 2X, 0 = 4X, printed BLOCK16 on sm_103a), O family (kind 0, v 2 or 4) |
| [64:72) | D TMEM-address UR |
| [72:74) | kind = b72 + 2·b73: 0 H (f16, bf16, tf32), 1 I, 3 Q |
| 74 / [75:79) | .ASHIFT / scale_input_d |
| [79:81), 81, 82, 83 | .BUFFERn, .B_KEEP, .B_REUSE, .WS |
| 84, 85, 86 | .A_KEEP, .2CTA, .A_REUSE |
| [87:90), 90 | accumulate UP (7 = UPT), negate |

- v 6, 7 only with kind Q and b63 = 0. Write scoreboard must be 7. K=96 (sm_103a) is idesc bit 31.

More: print order, ignored bits, form×kind legality table, I, .WS and .WS b1 base words → [uarch-wiki](../../uarch-wiki/tcgen05-isa.md#12-utcmma)

## LDTM and STTM (tcgen05.ld, tcgen05.st)

- LDTM: Rd [16:24), TMEM UR [32:40). STTM: Rs [32:40), TMEM UR [64:72). Bit 80 = .PACK16BIT / .EXPAND16BIT. Shape v = b81 + 2·b82 + 4·b87: 0 16x128b, 1 16x256b, 2 32x32b, 3 16x64b, 4 / 5 = t0_t15 / t16_t31 halves of 16x32bx2. [83:86) = log2 of .xN. LDTM read SB and STTM write SB must be 7.

| shape | register r of thread j → (lane, column) |
|---|---|
| 32x32b | (j, r) |
| 16x64b, j = 16h + 4q + 2b + a | (8a + 4h + q, 2r + b) |
| 16x128b, r = 2p + s | (j/4 + 8s, 4p + j%4) |
| 16x256b, r = 4p + 2s + e | (j/4 + 8s, 8p + 2(j%4) + e) |
| t0_t15 / t16_t31 | threads 0-15: (j, r) / threads 16-31: (j-16, r) |

- .xN block p lands at column p × x1 width [E0591]. PACK16BIT: register = lo16(col 2c) | lo16(col 2c+1) << 16.
- 32x32b .x1, .x2 run at odd columns; 16-lane shapes and PACK/EXPAND need even columns, except 16dp32bit t0_t15 and t16_t31 .x1, which run at 1 and 3; the 16-lane shapes accept lane +16 (lanes 16 to 31 of the quadrant), while lane +16 on 32x32b faults 716. No wrap at column 511.

More: per-form addressing table, .xN variants never run, B300 LDTM.STAT → [uarch-wiki](../../uarch-wiki/tcgen05-isa.md#13-ldtm-and-sttm-tcgen05ld-and-tcgen05st)

## UTCCP (tcgen05.cp)

Base 0023e200080000000000001a0e0079e7 = UTCCP.T.S tmem[UR14], gdesc[UR26]. [24:32) TMEM UR, [32:40) descriptor pair, [80:82) decompression d (1 .U4x16P64, 2 .U6x16P32), shape s = b83 + 2·b84 + 4·b88, 85 .2CTA.

| s | PTX | cy/copy | single, cy | TMEM lane L ← source row r |
|---|---|---|---|---|
| 0 | .128x256b | 64 | 112 | r = L |
| 2 | .4x256b | 6.625, loop-bound | 77 | row r → lane 32r + (taddr.lane % 32) |
| 3 | .128x128b | 32 | 77 | r = L |
| 4 | .64x128b.warpx2::02_13 | 16 | 77 | r = L % 64 |
| 5 | .64x128b.warpx2::01_23 | 16 | 77 | r = 32·(L//64) + L%32 |
| 6 | .32x128b.warpx4 | 8 | 77 | r = L % 32 |

- Source, no swizzle: byte = (r//8)·SBO + (r%8)·16 + (c//4)·LBO + (c%4)·4 (c = 4-byte word). Layouts 2, 4, 6 honoured.
- d1: output byte e = nibble e of the chunk's low 64 bits, in bits [2:6); d2: 6-bit field e of the low 96 bits in bits [0:6) [E0590].
- .2CTA: each CTA's TMEM gets the full footprint from its own smem, whichever rank issues [E0590].

More: 4x256b rate per loop length, .2CTA single-copy times → [uarch-wiki](../../uarch-wiki/tcgen05-isa.md#14-utccp-tcgen05cp)

## UTCSHIFT, UTCBAR, alloc, fences

- UTCSHIFT: [24:32) TMEM UR, bit 80 .DOWN, 85 .2CTA. Lane l ← lane l+1 within each 32-lane sub-partition, 8 columns; 12.000 cy/shift [E0590].
- UTCBAR base 0003e200080000ff000000ff120073e9 = UTCBAR [UR18], URZ: [24:32) mbarrier UR, [64:72) multicast mask UR, 75 .MULTICAST, 85 .2CTA, write SB 7.
- Each UTCBAR = one arrival, with or without outstanding MMAs; count-1 parity after n commits = n mod 2 [E0591]. PTX commit = one arrival per executing lane; ptxas 13.4 lowers an elected commit to ELECT + one UTCBAR, k lanes to a loop of k UTCBARs (~54 + 36·k cycles); .sync rejected [E0598].
- State token (mbarrier.arrive or test_wait): bit 63 = phase parity, [43:63) = (2^20 − pending) mod 2^20. An ld.volatile.shared of the mbarrier is stale while its 16-byte line sits in the SYNCS unit's 16-line write-back cache, and shows state only as of an eviction, inval or CTA exit [E0584][E0591]. cg1 MULTICAST in a 2-CTA cluster lands locally 122 cycles after commit [E0591].
- alloc = ELECT + UTCATOMSWS.FIND_AND_SET.ALIGN in a NANOSLEEP retry loop: result in 39 cycles for 32 to 512 columns, failure returns UP = 0 without blocking. relinquish_alloc_permit lets two 256-column CTAs co-reside on every SM [E0590].
- wait::st → FENCE.VIEW.ASYNC.T (2 cycles after an STTM); wait::ld → only the scoreboard wait; fence::before/after_thread_sync → nothing; fence.proxy.async.shared::cta → MEMBAR.ALL.CTA + .S. Bare .S before an MMA's smem read was never tested against no fence, so keep both [E0591].
- Control word: stall 0 illegal; read SB must be 7 on LDTM and FENCE.

More: UTCATOMSWS, UVIRTCOUNT, FENCE fields → [uarch-wiki](../../uarch-wiki/tcgen05-isa.md#17-utcatomsws-uvirtcount-fenceviewasync); PTX→SASS table → [uarch-wiki](../../uarch-wiki/tcgen05-isa.md#19-ptx-to-sass-ptxas-sm_100a)

## KernelScope assembler quirks

- Binary edits needed for dense UTCQMMA scale_d (bits 75-78), SS .ASHIFT (bit 74), UTCQMMA .A_KEEP / .A_REUSE.A_KEEP (bits 84, 86). It accepts UTCHMMA.WS.ASHIFT, which traps.
- Pinned tcgen05 row → REFUSED_SCHED: set distances with pinned NOPs [E0591]. Per-warp-role if-chain → refused BRX; dispatch by bit test. UTCSHIFT: patch a UTCCP placeholder (clear bit 0, set bit 80, zero [32:40)).

More: exact_safe model, TS UTCOMMA.4X UDV pair → [uarch-wiki](../../uarch-wiki/tcgen05-isa.md#110-kernelscope-assembler-quirks)

## Smem matrix descriptor (gdesc, 64-bit)

| bits | field |
|---|---|
| [0:14) | start>>4 |
| [16:30) | LBO>>4, used as given, to 81920 B |
| [32:46) | SBO>>4, used as given, to 65536 B |
| [49:52) | bo, swizzle phase |
| [61:64) | layout: 0 none, 1 mode 1, 2 128 B, 4 64 B, 6 32 B |

- No swizzle K-major: start + (r//8)·SBO + (r%8)·16 + (kb//16)·LBO + kb%16; MN-major: start + (mb//16)·SBO + (k//8)·LBO + (k%8)·16 + mb%16 (kb, mb byte offsets).
- Swizzle S, K-major: start + (r//8)·SBO + (r%8)·S + kb for kb < S (next atom row at +LBO); MN-major: start + (mb//S)·LBO + (k//8)·SBO + (k%8)·S + mb%S. XOR a ^ ((((a>>7) − bo) & (S/16−1)) << 4) on absolute address bits relative to the align(1024) arena; set bo = (start>>7)&7 [E0590][E0591].
- K-block advance (bf16): +32 B per block at 128 B (bo 0), 64 B, 32 B; sparse 128 B: A +32 B, B +64 B. No swizzle: block j at start + 2·LBO·j (K-major), 2·SBO per block (MN-major); consistent with programmed starts but untested as a law [E0591].
- fp6/fp4 under f8f6f4 and mxf8f6f4 = chunk16: 16 elements LSB-first in the first 8 B (fp4) or 12 B (fp6) of each 16-B chunk. mxf4, nvf4: two fp4 per byte, element 2j low.

More: mode-1 laws, 64 B and 32 B phase rules, MN-major support table, no-effect fields → [uarch-wiki](../../uarch-wiki/tcgen05-isa.md#21-shared-memory-matrix-descriptor-gdescurn-64-bit-a-and-b-utccp-uses-the-same-roles-and-swizzle-xor)

## idesc (32-bit, URn+1)

| bits | dense kinds | block-scaled kinds |
|---|---|---|
| [0:2), 2 | sparse selector, sparse enable | selector 0 only, enable |
| 3 | saturate (i8: 1 clamps, 0 wraps) | — |
| [4:6) | c_format: 1 F32, 0 F16, 2 S32 (i8) | sf_id B |
| [7:10), [10:13) | a_fmt, b_fmt (may differ): f16 0 f16, 1 bf16; tf32 2; f8f6f4 0 e4m3, 1 e5m2, 2 E3M4, 3 e2m3, 4 e3m2, 5 e2m1; i8 0 u8, 1 s8 | Q+SF: dense codes; 2X: 1; 4X: 0 = sign-magnitude int4, 1 = E2M1 |
| 13, 14 / 15, 16 | negate A, B / A, B MN-major | same |
| [17:23) | N>>3 | same |
| 23 | — | scale format: 1 ue8m0, 0 ue4m3 (4X only) |
| [24:29) | M>>4: 4 M=64, 8 M=128, 2 M=32 (.ws only) | M=128 only at cg1 |
| [29:31) | — | sf_id A |
| [30:32), 31 | max_shift (.ws) | 31 = K=96 on sm_103a [E0590 B300] |

- mxf8 (1X) = UTCQMMA+SF, ue8m0, K 32 per MMA; mxf4 (2X) = UTCOMMA, ue8m0, K 64; nvf4 (4X) = UTCOMMA.4X, ue4m3, K 64. sf_id byte: 1X 0-3, 2X 0 or 2, 4X 0.

More: ignored bits → [uarch-wiki](../../uarch-wiki/tcgen05-isa.md#22-instruction-descriptor-dense-kinds-idescurn1-32-bit); MN-major per kind → [2.1](../../uarch-wiki/tcgen05-isa.md#21-shared-memory-matrix-descriptor-gdescurn-64-bit-a-and-b-utccp-uses-the-same-roles-and-swizzle-xor); tested i8 idesc words → [3.3](../../uarch-wiki/tcgen05-isa.md#33-int8-kindi8-c_format-2--s32)

## Legal shapes (cg1 SS unless marked)

- Dense M 64 or 128: N 8 to 256 step 8 ran for bf16, f16, tf32, e5m2, e2m3, e3m2, e2m1; every N%16 = 8 for non-i8 kinds [E0591]; e4m3, i8 and dense block-scaled (M=128 only) on listed N sets. .ws: M 32, 64, 128, N ∈ {64, 128, 256}. cg2: M 128 or 256, N 16 to 256 step 16 (bf16, nvf4; others subsets) [E0590].

More: per-kind N sets, sparse cells → [uarch-wiki](../../uarch-wiki/tcgen05-isa.md#24-legal-shapes-legal--runs-without-trap)

## TMEM addresses and layouts (column = addr & 0xffff, lane = addr >> 16)

- D: any even column, footprint below column 512. TS-A: column a multiple of 4, read at the D lane. SFA, SFB: even columns. Sparse metadata: even base. Lane +32 ignored on D, TS-A, metadata.

| form | D[m][n] → lane, column (d = D base column) | footprint per CTA |
|---|---|---|
| cg1 M128 | lane m, column d+n (F16: bits [0:16), [16:32) written 0) | 128 × N |
| cg1 M64 | lane 32·(m//16) + m%16, column d+n | lanes L%32 < 16, × N |
| cg1 .ws | C = N·M/128: lane m + M·⌊n/C⌋, column n mod C | 128 × C |
| cg2 M256 | CTA ⌊m/128⌋, lane m%128, column n | 128 × N both ranks |
| cg2 M128 dense | CTA ⌊m/64⌋, lane 64·⌊n/(N/2)⌋ + m%64, column n mod N/2 | 128 × N/2 both ranks |

| kind | TS-A element A[m,k] (a = A base column) |
|---|---|
| bf16, f16 | column a + k//2; even k bits [0:16), odd k [16:32) |
| tf32 | column a + k |
| 8-bit | column a + k//4, byte k%4 (fp6/fp4: low 6 bits) |
| mxf4, nvf4 | column a + k//8, nibble k%8 |

- cg2: CTA r holds A rows [rM/2, (r+1)M/2) and B rows [rN/2, (r+1)N/2) [E0591].

More: lane-offset trap cells → [2.5](../../uarch-wiki/tcgen05-isa.md#25-tmem-addresses-32-bit-column--addr--0xffff-lane--addr--16); cg2 M128 sparse D, .ws and cg2 TS-A → [2.6](../../uarch-wiki/tcgen05-isa.md#26-d-layout-in-tmem-dmn---lane-column-d--d-base-column)

## Sparse metadata and block-scale factors

- Metadata: one nibble per K group, idx0 = min(bits[1:0], 2), idx1 = max(bits[3:2], 1); 2:4 for 16-bit (K 32) and 8-bit (K 64) kinds, 4:8 pair-wise for mxf4, nvf4 (K 128). 8-bit at M128: column meta + g/8, lane m, nibble g%8.
- SFA: scale j of A row m at lane m, column sfa + m/32, byte j. SFB: scale j of B row n for D row m at lane 32·(m/32) + n%32, column sfb + n/32, byte j [E0591]; untested: n 224 to 255, the lane law for n ≥ 128, and TS. 2X: block j uses byte sf_id + j; 4X: bytes 0-3. cg2 M256: each CTA holds SFB for all N [E0591]. tcgen05.cp 32x128b.warpx4 should produce the 4x SFB replication [U].

More: 16-bit and tf32 metadata maps, cg2 M128 SF law, lane mask and .ws zero-column mask fields → [uarch-wiki](../../uarch-wiki/tcgen05-isa.md#2-runtime-ur-inputs); mask and shift costs → [uarch-wiki](../../uarch-wiki/tcgen05-isa.md#38-mask-and-shift-costs-ws)

## UR forwarding and ordering

RAW, first distance in cycles that reads the new UR [E0590]:

| consumer | R2UR | UIADD3 | UMOV |
|---|---|---|---|
| UTCHMMA, UTCIMMA, UTCQMMA | D TMEM address 6 [E0590] [E0640]; B descriptor high word 7 (UTCQMMA, UTCOMMA.4X; plain or .BROADCAST; B200, B300) [E0640] | 2 (D address only) | ≤1 (D address only) |
| STTM, UTCCP (4dp256bit), LDTM | 12 | 8 | 2 (LDTM inferred) |
| UTCBAR [E0591] | ≤13 (only 13 run) | — | — |

- B300 reproduces 6, 2, 1 to UTCHMMA [E0590 B300]. Read at issue (safe to overwrite next cycle): UTCHMMA A descriptor, UTCCP destination, UTCBAR mbarrier address, LDTM/STTM address URs, STTM data registers [E0591].
- Ordered without sync (one thread, stall 1): UTCCP → MMA operand (TS-A, SFA) [E0590]; one STTM 32x32b.x8 → TS-A at 1 to 64 cycles; STTM 32x32b.x8 (warp 0) → D of TS or SS UTCHMMA M128 with up to 4 queued [E0591].

More: Law Y conditions → [uarch-wiki](../../uarch-wiki/tcgen05-isa.md#2-runtime-ur-inputs); UTCCP → .WS D, UTCSHIFT pairs → [uarch-wiki](../../uarch-wiki/tcgen05-isa.md#14-utccp-tcgen05cp)

## Arithmetic and collectors

- Dense float: products exact, anchored on s_k = ea_k + eb_k (a subnormal operand counts as its format's 1−bias); X = the largest s_k of the nonzero products and e_C of a nonzero fp32 C (subnormal C = −126); products and C truncated toward zero to a multiple of 2^(X−25); exact sum; Any NaN → 0x7fffffff for F32 output, 0x00007fff for F16 output [E0590].
- tf32 truncates to 10 mantissa bits. i8: exact int32 dot product. mxf4/nvf4 truncate per 16-element chunk to 2^(E−35), RZ sum. ue8m0 0x00 = 2^−127 [E0590].
- scale_input_d s = 1 to 15: D = A·B + D_old·2^−s. .ASHIFT: MMA reads A unshifted, then lane i ← lane i+1 of the 8 A columns, lanes 31, 63, 95, 127 keep [E0590].
- One A collector, owned by the warp that filled it last; inside the reuse window .A_REUSE ignores its descriptor; window 177 / 209 cycles (last keep / first drop) at M=128 N=256 with none queued, 593 / 625 with 4 queued [E0591]. .ws B buffers BUFFER0-3 survive commit and wait; any non-.ws MMA invalidates all [E0590][E0591].

More: full accumulation law, specials, format decodes, LAW-Q, collector details → [uarch-wiki](../../uarch-wiki/tcgen05-isa.md#3-semantics)

## B300 (sm_103a) deltas

- Field positions identical; b63 = 1, b62 = 0 prints UTCOMMA.BLOCK16. Forms outside the sample (.ws TS, Q and I .ws) not run [E0591 B300]; block-scaled mxf8 TS runs, at 32 and 128 cy per MMA at N64 and N256 [E0590 B300]. B200 value laws unverified [E0590 B300], except LAW-O at F=35 (mxf4, nvf4; K=64 and K=96; SS and TS; M128 N64): bit-exact on cancelling data, while F=34, F=36, exact-then-RZ miss 3,688-8,072 of 8,192; nvf4 cannot separate F=36 from exact, or the sum of scale floors from floor(log2(sfa·sfb)); C truncation untested [E0650].
- K=96 FP4 (idesc bit 31 on UTCOMMA / BLOCK16): nvf4 M128 N16 = 59 cy/MMA; no-op on mxf8f6f4, f8f6f4, bf16 [E0590 B300]. smem: the first 48 B of each K-major row are read, so LBO 128 SBO 256 overflows (7669-7677 of 8192 wrong with random A [E0638]); SBO 384 and 512 give 0 of 8192 wrong with random A, mxf4 and nvf4 [E0638], and cost the same as SBO 256 with uniform A [E0591 B300] (E0638 compared single-MMA latency only). TS-A: 12 columns [E0590 B300][E0591 B300].
- K=96 scales: mxf4 block 2 at byte 2 of the same word; nvf4 blocks 4, 5 at column O + q/g, byte s - 4, O = 4 x ceil(G/4), G = M/32 or N/32 (SFB measured; SFA and TS extrapolated) [E0591 B300].

More: K=96 value checks, LDTM.STAT, TMEM timing, SF cells → [uarch-wiki](../../uarch-wiki/tcgen05-isa.md#4-sm_103a-b300-deltas)

## Tricks

### T17. Drain or ping-pong queued tcgen05 URs behind a read scoreboard
(B200 and B300 for the RAW distances; B200 for WAR; needs SASS)
- RAW, idle pipe: an MMA reads the D TMEM address 6 cy after a plain R2UR, 2 cy after UIADD3 (UTCHMMA, UTCIMMA, UTCQMMA [E0590] [E0640]; UTCHMMA on B300 [E0590 B300]). The B descriptor's high word needs ≥ 7 cy after a plain R2UR or R2UR.BROADCAST before UTCQMMA or UTCOMMA.4X, B200 and B300, idle or right after 6 back-to-back MMAs; 4-6 cy read the old value, which was E0637's failure; M128 N16 SS, one warp, one CTA; deeper backlogs, A descriptor, idesc, SF URs untested [E0640], and UIADD3 or UMOV into any descriptor untested [E0590]. Build with force mode only for the 6-cy D address, as E0590 did [E0590]; the 7-cy edge was measured with patched control words, not force [E0640]. Or compute descriptors with UIADD3.
- Rewrite a queued MMA's UR only after its MMAs release their read scoreboard: ping-pong two UR sets, or keep the read-barrier wait of ptxas and nvidia_mimicry (once called exact_safe) [U: our tools]. NOP distances (≥5 cycles B descriptor, ≥8 D address and idesc) only on an idle pipe [E0591]; under a queue not evaluated [U: inference]. Leave the tcgen05 row unpinned [E0591].
- Payoff not measured end to end; KernelScope models R2UR as 16 cycles before UTCHMMA, 32 before UTCIMMA on sm_100a, 13 on sm_103a [E0590][E0590 B300][E0591], so it over-spaces an R2UR writing the D address by 10, 26 and 7 cycles (computed from [E0590][E0590 B300]). WAR from one SS bf16 M128 N8 MMA, one CTA; UTCQMMA, UTCOMMA, SF URs, B300 untested [E0591]. nvidia_mimicry's read barrier releases ~14 cy after an idle UTCHMMA issues; under a queue not measured [E0591].

### T18. Preload D for an accumulating TS MMA by STTM, not by UTCCP
(B200)
- UTCCP → D of a TS MMA races by lane (Hazards); → D of an SS MMA: no race seen, but short 32x128b_x4 copies passed only by finishing first, so ordering is not shown [E0590][E0591]; STTM 32x32b.x8 (warp 0) → D of TS or SS UTCHMMA M128 ordered in 88 of 88 cells at 1 to 64 cycles [E0591].
- Write the bias or partial sum with tcgen05.st 32x32b, then the accumulating MMA. Warp 0 covers lanes 0-31; warps 1-3 need tcgen05.wait::st and a barrier first, untested. If UTCCP must feed D, commit + mbarrier wait between.
- Payoff: correctness (up to 104 of 128 lanes lost at N8 [E0590]); avoids a commit (~61.75 cycles of issue in a loop with work in flight [E0551]) and its wait until the pipe drains (~200 cycles per MMA group in E0554's loop [E0554]). Limits: ≤4 queued STTMs, N8 and N256 [E0591]; cg2 D untested.

## Unknown

- UR WAR windows under queued MMAs; UTCCP vs a cg2 MMA's D; A collector per SM or per CTA [E0591].
- Whether the MEMBAR or the bare FENCE.VIEW.ASYNC.S is needed between STS and an MMA read [E0591]; scale-factor alignment beyond tested cells & SF lane map [E0591].
- sm_103a: laws outside the validation sample; K=96 with .ws, scale_d or collectors [E0590 B300][E0591 B300].
