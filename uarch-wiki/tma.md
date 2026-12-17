---
updated: 2026-12-17
---
# TMA: the asynchronous copy engine

The Tensor Memory Accelerator (TMA) is an asynchronous copy engine one thread drives with uniform-register operands, moving bytes between global and shared memory; a tensor copy also applies a swizzle, bounds check and out-of-bounds fill. Cycles are B200 (sm_100a) SM cycles at 1956-1965 MHz unless a row says otherwise [E0585]. Functional rules are the same on B300 (sm_103a) except the 96-byte swizzle, which only B300 honours [E0587 B300]. A faulting mbarrier program also ends with 719 more often on B300, a rate covered under the faults section below. The RTX PRO 6000 (sm_120a) is a different TMA product, with its facts last. Nothing was measured on sm_90a.

## What the unit does

The engine is the PTX "async proxy", the memory path that TMA and bulk copies take.

| operation | moves | completion | SASS |
|---|---|---|---|
| cp.async.bulk, global to shared, shared to global, shared to shared | contiguous bytes, size and 0xFFFF0 | mbarrier transaction credit for global-to-shared and shared-to-shared, a bulk group for shared-to-global | UBLKCP.S.G, .G.S, .S.S |
| cp.reduce.async.bulk, into global or shared::cluster | an element-wise reduction | a bulk group into global, an mbarrier into shared::cluster | UBLKRED.G.S, .S.S |
| cp.async.bulk.tensor load: tile, im2col, im2col::w, im2col::w::128, tile::gather4 | a box from a 128-byte tensor map and coordinates, with bounds check, out-of-bounds fill, swizzle, tf32 rounding and multicast | mbarrier transaction credit | UTMALDG.nD with the IM2COL, W, W128 or GATHER4 modifier |
| cp.async.bulk.tensor store (tile, im2col_no_offs, tile::scatter4) and the tensor reduction | a shared box into global, clipped | a bulk group | UTMASTG, UTMAREDG |
| cp.async.bulk.prefetch.L2 and cp.async.bulk.prefetch.tensor | nothing architectural, an L2 fill | none | UBLKPF.L2, UTMAPF.L2 |
| prefetch.tensormap and the tensormap fences | descriptor cache control | none | UTMACCTL.PF, UTMACCTL.IV |

A copy completing on an mbarrier (an asynchronous barrier) gives it transaction credit, so its bytes count against the transaction count the barrier waits for, while completion into a bulk group is counted on scoreboard SB0 instead, the bulk-group counter [E0582]. The table's tags are [E0582] for encodings and [E0583] for semantics on B200.

st.async and red.async are not TMA: they write at most 16 B into a cluster CTA (a thread block in the cluster) for mbarrier credit, as STAS and REDAS with release forms USTGR and UREDGR [E0582]. On B300 they issue on the lsu pipe, and STAS and REDAS run only in a cluster launch [E0576 B300]; [pipes-and-rates](pipes-and-rates.md) owns the pipe row. Their timing is on [clusters](clusters.md) [E0606], and LDGSTS timing is on [memory-hierarchy](memory-hierarchy.md) [E0396].

sm_103a ptxas emits byte-identical words to sm_100a's, control bits included, for every TMA, bulk and SYNCS spelling over 772 + 1,348 + 871 accepted kernels, and nvdisasm decodes 52,312 + 171,939 words identically [E0582]. Larger kernels order non-TMA instructions differently in 2 of 18, with no TMA, bulk or SYNCS word moved [E0587 B300].

ptxas wraps TMA loads and reductions (UTMALDG, UBLKCP.S.G, UBLKCP.S.S, UTMAREDG, UBLKRED.G.S and UBLKRED.S.S) in a loop of ELECT, PLOP3 and BRA.U.ANY that retires only the elected lane and compares no operands, so each active lane issues its own copy even when all lanes pass identical operands [E0582]. A full warp issuing the bulk copy into distributed shared memory (DSMEM), UBLKCP.S.S, issued 32 copies and over-ran the receiving barrier's byte count [E0606]. Only UBLKCP.S.S was run, so that a full warp likewise issues 32 tensor loads or reductions is read from the identical loop [U: inference from E0582's SASS]. Stores and prefetches (UTMASTG, UBLKCP.G.S, UTMAPF, UBLKPF and UTMACCTL.PF) with uniform operands compile to a single instruction with no loop [E0582]. A predicate guard inside the asm block, from elect.sync or a lane-0 test, drops the loop while a C-level if (threadIdx.x == 0) keeps it, and without one the guard field is UPT [E0606]. That guard was checked only on UBLKCP.S.S, so issue every TMA load or reduction from one lane with such a guard.

## Instruction forms and encodings

The PTX spellings and their SASS follow [E0582].

| PTX | SASS |
|---|---|
| cp.async.bulk.tensor.Nd.shared to cta or cluster, complete_tx bytes, optional multicast, cta_group, cache hint | UTMALDG.ND with optional MULTICAST and 2CTA, URa, URb, optional URc, optional desc[URd] |
| cp.async.bulk.prefetch.tensor.Nd.L2.global | UTMAPF.L2.ND with the same operand pattern |
| cp.async.bulk.tensor.Nd.global.shared to cta, tile, im2col_no_offs or tile::scatter4, bulk_group | UTMASTG.ND[.IM2COL][.SCATTER4] URa, URb |
| cp.reduce.async.bulk.tensor.Nd.global.shared to cta, tile or im2col_no_offs, bulk_group | UTMAREDG.ND[.IM2COL].OP, with the type from the map |
| cp.reduce.async.bulk.tensor.2d.tile::scatter4, not in the PTX grammar | UTMASTG.2D.SCATTER4, a plain store |
| cp.async.bulk.shared to cta or cluster, complete_tx bytes, optional multicast and ignore_oob | UBLKCP.S.G with optional MULTICAST and STRONG.SM, GPU or SYS, with ignore_oob dropped |
| cp.async.bulk.global.shared to cta, bulk_group, optional cp_mask | UBLKCP.G.S[.DST_G_BYTE_MASK] |
| cp.async.bulk.shared::cluster.shared::cta complete_tx bytes | UBLKCP.S.S |
| cp.reduce.async.bulk into global or shared::cluster | UBLKRED.G.S or .S.S with the OP and TYPE suffixes |
| cp.async.bulk.prefetch.L2.global | UBLKPF.L2 URb, URc |
| prefetch.tensormap, .param and .const | UTMACCTL.PF [URb], with the address made generic by ptxas |
| st.async and red.async into a cluster CTA | STAS[.64][.128] and REDAS.OP |
| st.async.release and red.async.release to global | MEMBAR.ALL.CTA then USTGR.E.NA or UREDGR.E.ADD.NA, always ADD |
| st.bulk [a], size, 0 | UMEMSETS.64 |
| commit_group, wait_group.read N, wait_group N | UTMACMDFLUSH, DEPBAR.LE SB0 min(N,63), and the same DEPBAR plus CCTL.IVALL |

The word is 128 bits, the opcode bits 0..11, the guard a uniform predicate in bits 12..14 with its negate bit at 15. Bit 91 must be 1 on every TMA and bulk opcode except UTMACCTL, where it selects the operand form. The control field is bits 105..125: stall 105..108, no-yield 109, write scoreboard 110..112, read scoreboard 113..115, wait mask 116..121 and reuse 122..125, with bits 126..127 ignored. The uniform-register fields are URb 24..31, URa 32..39, URd 40..47 and URc 64..71; URd prints only under desc_en, bit 76 [E0582].

| opcode | value | modifier fields, bits and values |
|---|---|---|
| UTMALDG | 0x5b4 for the 2-UR form, 0x3b4 for the 3-UR form | 75 MULTICAST in the 3-UR form, 76 desc_en, 79..81 dim = rank minus 1, 82..84 mode 0 tile, 1 IM2COL, 2 W128, 3 W, 4 GATHER4, 85 2CTA |
| UTMAPF | 0x5b8 or 0x3b8 | as UTMALDG without MULTICAST and 2CTA |
| UTMASTG | 0x3b5 | 79..81 dim, 82..83 mode 0 tile, 1 IM2COL, 2 SCATTER4 |
| UTMAREDG | 0x3b6 | 79..81 dim, 82 mode 0 tile, 1 IM2COL, 87..89 op ADD MIN MAX INC DEC AND OR XOR |
| UBLKCP | 0x3ba | 73..74 direction 0 .G.G, 1 .S.G, 2 .G.S, 3 .S.S, 75 MULTICAST, 77..80 sem 0 weak, 5 STRONG.SM, 7 STRONG.GPU, 10 STRONG.SYS, 81..82 LTC64B or 128B or 256B, 83 SEQUENCED, 84 DST_G_BYTE_MASK, 85 COUNTED |
| UBLKRED | 0x3bb | direction 73..74, sem 77..80, type 81..84 with 0 u32 or b32, 1 S32, 2 U64, 3 S64, 4 F16.RN, 5 F32.RN, 6 F32.FTZ.RN, 7 F64.RN, 8 BF16.RN, 85 COUNTED, op 87..89 |
| UBLKPF, UTMACCTL | 0x3bc, 0x9b9 | UTMACCTL has bit 91 as the operand form, 82 = 1 for PF [URb] and 0 for IV [URb], and 83 IVALL with no operand |
| STAS, REDAS | 0xdbd, 0xdbe | an R-register address in Ra 24..31, data in Rb 32..39, imm24 at 40..63 and URc, plus size, type and op fields |
| USTGR, UREDGR, UMEMSETS | 0x377, 0x378, 0x3cb | UREDGR names only op 0, ADD, at 87..89 |
| SYNCS.EXCH.64, ARRIVE.TRANS64, PHASECHK.TRANS64, CCTL, LD.64 | 0x5b2, 0x9a7, 0x5a7, 0x9b1, 0x5b1 | ARRIVE aop 84..86: 0 arrive plus expect_tx, 1 A1T0, 2 A0T1, 3 A0TR, 4 A0TX, 5 ART0, with 73..74 TMASK or RED and 75 OPTOUT. PHASECHK has 72 TRYWAIT and the predicate destination at 81..83 |
| UTMACMDFLUSH, DEPBAR, FENCE.VIEW.ASYNC, MEMBAR, ELECT | 0x9b7, 0x91a, 0x3c6, 0x992, 0x82f | the control-word rules are in the paragraph after the operand tables, and the general scoreboard rules are in [issue-and-stalls](issue-and-stalls.md) |

multicast::cluster::16b encodes the same word as multicast::cluster, cta_group::1 as no qualifier, and shared::cta against shared::cluster is not encoded in 144 of 144 pairs [E0582].

ptxas 13.4 rejects these forms for sm_100a and sm_103a, and PTX 9.4 says most need sm_107f or later: multicast::cluster::32b, override::global_address, override_attribute, mbarrier::report, the wide im2col_no_offs form, applypriority.async.bulk and its tensor form, bulk prefetch with the evict-last hint, and on tensor stores cta_group, shared::cluster source or mbarrier completion. It also rejects im2col stores and reductions with offsets, and im2col_no_offs loads [E0582, E0583]. A well-formed override_attribute assembles for sm_107a, compiler evidence only [E0583].

Some encodings are legal to nvdisasm but no PTX spelling emits them, and their silicon behaviour is open: UBLKCP.G.G, the LTC hints, SEQUENCED, COUNTED, UBLKRED.F32.FTZ.RN, UTMACCTL.IV alone, MULTICAST in the 2-UR format, the INVALID modes, SYNCS.CCTL.WB or WBALL and SYNCS.LD.64.WATCH [E0582].

nvdisasm's control legality is keyed by stall, no-yield bit and reuse. For every TMA and bulk opcode and 17 sync-family opcodes, 99 of the 256 keys are illegal: (stall, no-yield) in (0, set) or (12 to 15, set), reuse not 0 with stall 0, and reuse in 6 or 7. DEPBAR, ELECT, ERRBAR and UCGABAR_WAIT use stricter tables. Bit 125 never matters, and ptxas always writes reuse 0, so on these opcodes reuse is a scheduling code, not operand reuse [E0582]; a hand-written row with stall 12 to 15 and the no-yield bit set cannot be encoded, and [legality](legality.md) has the general rules.

The uniform-register operands follow [E0582, E0583].

| form | operand | role |
|---|---|---|
| UTMALDG | URa+0, URa+1 | destination shared address as a cluster-window address, (SR_CgaCtaId << 24) + shared offset, and the mbarrier in the same form |
| | URa+2 to URa+1+n | tensor coordinates, innermost first, with gather4 taking column then rows 0 to 3 |
| | URb+0:1 | generic address of the 128-byte map; for a __grid_constant__ parameter it is c[0x0][0x348] plus the parameter offset, and a trace log read the driver map there in 219 of 219 records [E0586] |
| | URc[15:0] | im2colInfo: offW in 3D; offW bitwise-ORed with offH<<8 in 4D, packed with UPRMT bytes; offW + offH<<5 + offD<<10 in 5D, packed with ULEA adds, so an overflow carries; and wHalo + wOffset<<11 for the wide form |
| | URc[31:16] | ctaMask for multicast |
| | URd+0:1 | 64-bit L2 cache policy when desc_en is set |
| UTMAPF | URa.., URb, URc, URd | coordinates, map, im2colInfo and policy, with no shared address and no mbarrier |
| UTMASTG, UTMAREDG | URa+0, URa+1..n, URb | shared source as a cluster-window address, coordinates (scatter4: column then rows 0 to 3), map |
| UBLKCP.S.G | URa+0, URa+1, URb+0:1, URc | shared destination, mbarrier, global source, size>>4 in bits 15..0 and ctaMask in bits 31..16 |
| UBLKCP.G.S, UBLKRED.G.S | URa+0:1, URb+0, URc | global destination, shared source, size>>4, with cp_mask in bits 31..16 |
| UBLKCP.S.S, UBLKRED.S.S | URa+0, URa+1, URb+0, URc | shared::cluster destination via mapa, mbarrier, shared source, size>>4 |
| UBLKPF | URb+0:1, URc[15:0] | global address, size>>4 |
| UTMACCTL | URb+0:1 | generic address of the map |
| STAS, REDAS | Ra and Rb.. | shared::cluster destination with the mbarrier in the .64 pair, then data registers |
| SYNCS.EXCH.64 | URa+imm, URb:URb+1 | barrier address, then init word low and high |
| SYNCS.ARRIVE | [Ra+URa+imm], Rb, Rd+1 | address, uniform via URa or per-thread via Ra, with the rank in bits 24..31; Rb is the count, expected bytes or completed bytes; Rd+1 receives the prior word's high 32 bits |
| SYNCS.PHASECHK | Rb bit 31 | parity under test; the predicate destination is set when bit 31 differs from the phase |

## The 128-byte tensor map

Every tensor copy is described by a 128-byte CUtensorMap, which the driver writes and the hardware reads at the generic address in the URb pair. The map is 32 little-endian 32-bit words, bit numbering 32 times the word plus the bit within it [E0581].

| word | bits | field | encoding | hardware |
|---|---|---|---|---|
| w0:w1 | 0..63 | globalAddress | raw | used; a value not 16-B aligned gives 716 and one at least 2^57 gives 700 |
| w2 | 0 | im2col | 1 for im2col and im2col-wide maps | must match the instruction, so a tile op on an im2col map gives 715 |
| w2 | 4..6 | rank minus 1 | | a mismatch with the instruction rank gives 715 |
| w2 | 7..10 | element type, hardware code | u8 0, u16 1, u32 2, s32 3, u64 4, s64 5, f16 6, f32 7, f32.ftz 8, f64 9, bf16 10, 16U4_ALIGN8B 11, 16U4_ALIGN16B 12, 16U6_ALIGN16B 13 | 14 and 15 give 715 |
| w2 | 11..12 | interleave | 0 none, 1 16 B, 2 32 B | 3 gives 715 |
| w2 | 13..14 | swizzle span | 0 none, 1 32 B, 2 64 B, 3 128 B | the swizzle table below |
| w2 | 15 | out-of-bounds NaN fill | 1 is NAN_REQUEST_ZERO_FMA | fills 0x7FF7 per 16 bits; on an integer or packed type a load gives 715 |
| w2 | 16 | tf32 | set for TFLOAT32 with f32 and TFLOAT32_FTZ with f32.ftz | loads round f32 to tf32; on u32 it gives 715, and other types were not tested |
| w2 | 17..18 | L2 promotion | none, 64, 128 or 256 B | no data effect |
| w2 | 19..20 | swizzle atomicity | 0 16 B, 1 32 B, 2 32 B with an 8-B flip, 3 64 B, span 3 only | ignored with span 0 |
| w2 | 21 | large span | derived, set when the span is at least 2^17 | ignored |
| w2 | 22 | 96-B swizzle | the driver never sets it; sm_103a ptxas swizzle_mode 4 is span 0 plus this bit | ignored on sm_100a, honoured on sm_103a |
| w3..w6 | 0..31 | globalStrides 0 to 3 | stride >> 4, low 32 bits | used |
| w7 | 0..15 | stride high nibbles | nibble i is stride[i] >> 36 | up to 2^40 minus 16 [E0583] |
| w8..w12 | 0..31 | globalDim 0 to 4 minus 1 | | the out-of-bounds boundary, and a dimension above 2^31 gives 715 |
| w13 | 0..14 | elementStrides minus 1 | 3 bits each | ceil(box/estride) elements, and the dim-0 stride is ignored without interleave |
| w13 | 24..31 | boxDim 0 minus 1, or channelsPerPixel minus 1 for im2col | | used |
| w14 | 0..31 | boxDim 1 to 4 minus 1, or the im2col pixel-box corners | for im2col rank 3 and every wide map, s16 lower W in bits 0..15 and s16 upper W in 16..31; rank 4 uses four s8, and rank 5 uses six s5 at 0, 5, 10, 16, 21 and 26 | the corners are parsed by the instruction's mode |
| w15 | 0..9 | pixelsPerColumn minus 1 | im2col, and also written in W128 mode | |
| w16 | 0..31 | copy bytes, the driver's count | derived, at most 233,472 | ignored, and it is not the transaction count |
| w18 | 0..31 | swizzle period | 16, 256, 512 or 1024 | ignored |
| rest | | reserved: w2 bits 1..3 and 23..31, w7 bits 16..31, w13 bits 15..23, w15 in tiled mode, w17, w19..w31 | 0 | ignored |

im2col and wide maps differ only in the w14 layout. No bit records wide, W or W128, and rank-3 im2col maps are byte-identical to wide maps [E0581].

The driver derives fields. For a tiled map w16 is the element size times the product over dimensions of floor(boxDim / elementStride), with element size 0 for packed types and the interleave chunk when interleaved; for im2col it is channelsPerPixel times pixelsPerColumn times the element size. w2[21] is set when the span, globalDim[0] times the element size plus the sum over i of (globalDim[i] minus 1) times globalStrides[i minus 1] modulo 2^64, is at least 2^17; driver 13000 computes that bit differently in 18 cases. The driver writes all 128 bytes on success, a CPU model matches it on 60,000 fuzz cases, and B200 and B300 driver bytes are identical on 60,000 maps [E0581].

Driver and hardware rules differ, so some maps the driver accepts still fault on B200. Driver 13030 returns CUDA_ERROR_INVALID_VALUE (error code 1) for a broken driver rule [E0581].

| rule | what the driver accepts |
|---|---|
| rank | tiled 1 to 5, im2col and wide 3 to 5, and interleave needs rank at least 3 |
| address | below 2^57 and 16-B aligned, 32 B for the interleaved 32-B form and the two ALIGN16B packed types |
| globalDim | 1 to 2^32 |
| strides | multiples of 16 B, 32 B for the packed cases, below 2^40; zero and non-monotonic strides are accepted |
| box | 1 to 256 per dimension; for a non-interleaved map floor(box0 times bits / 8) must be a multiple of 16; a box larger than the tensor's dimension is accepted |
| element strides | 1 to 8 for every dimension, including dimension 0 |
| packed | 16U4_ALIGN8B needs an even dims0; the ALIGN16B types accept box0 or cpp of 128 or 129 and dims0 of 1, 129 or 257 |
| swizzle | 0 to 6, with 7, the 96-B mode, rejected on B300 too and for wide mode W; a non-interleaved inner row must fit the span, and there is no check when interleaved |
| NaN fill | float types 6 to 12 only |
| copy bytes | w16 at most 233,472 B, or 228 KiB |
| im2col corners | s16 for rank 3, s8 for rank 4, s5 for rank 5, s16 for wide, and int32(dim plus upper) above lower |
| cpp and ppc | 1 to 256, with cpp times the element size a multiple of 16, and ppc 1 to 1024, also in W128 mode |
| wide swizzle | mode W takes 64 B, 128 B or ATOM_32B; mode W128 takes any 0 to 6 on driver 13030 and the W set on 13000 |
| output slot | no alignment needed |

The driver accepts these maps, the hardware faults them with 715 on B200: a globalDim from 2^31 to 2^32, INTERLEAVE_32B with a swizzle other than 32 B, 16U4_ALIGN16B with SWIZZLE_64B or FLIP_8B, 16U6_ALIGN16B with FLIP_8B, 16U4_ALIGN8B with box0 = 33, ALIGN16B with box0 or cpp = 129 or with dims0 not a multiple of 128 in im2col, 16U4_ALIGN16B with any interleave, W128-encoded wide maps and rank-3 im2col maps with swizzle NONE, 32 B or FLIP_8B used by wide loads, and interleaved maps used by wide instructions [E0581, E0583].

A map that a kernel writes needs a release fence from the writer and an acquire fence from the issuer before its first use [U], and modifying a global tensor map in-kernel without `fence.proxy.tensormap::generic.release.gpu` plus `.acquire.gpu` serves stale descriptor data on B200 [E0627]. [Descriptor cache and cold state](#descriptor-cache-and-cold-state) has the cache that the acquire invalidates. tensormap.replace.tile.<field> has no dedicated SASS, being a load, LOP3 bit insert and store on the 128 bytes, with three quirks: replacing the element type with a non-tf32 type keeps w2[16] and then faults with 715 on a non-f32 type, the global_stride ordinal 4 overwrites w7, which holds the high nibbles of strides 0 to 3, and replace never updates w16, w18 or w2[21], which the hardware ignores. tensormap.cp_fenceproxy is 32 lanes of LDS plus ATOMG.E.EXCH.STRONG.GPU. The release fence is MEMBAR.ALL.GPU, ERRBAR and CGAERRBAR, with MEMBAR.ALL.SYS for system scope and a leading MEMBAR.ALL.CTA in a function holding an mbarrier; the acquire fence is DEPBAR on scoreboards 0 to 5, CCTL.E.C.LDCU.IV.DEEP on the address, UTMACCTL.IV and UTMACMDFLUSH [E0581, E0582].

## Address model: which global bytes land where

Tensor-byte placement in shared memory is a closed form, byte-exact on silicon for tile, im2col and bulk copies: one row per byte with destination CTA, shared address, global address and fill flag, under a swizzle of absolute shared address bits [E0583].

### Tile mode

For a non-interleaved, non-packed map, let s be the element size, B_i the box dimensions, e_i the element strides, c_i the coordinates innermost first, S the shared base:

~~~
n_0 = B_0;  n_i = ceil(B_i / e_i) for i >= 1        # the dim-0 element stride is ignored
element k reads x_0 = c_0 + k_0, x_i = c_i + k_i * e_i, in bounds iff 0 <= x_i < globalDim_i
global  = base + x_0*s + sum over i>=1 of x_i * globalStrides[i-1]
row     = k_1 + n_1*(k_2 + n_2*(k_3 + ...));  R = B_0*s;  P = R without a swizzle, else the span
shared  = swizzle(S + row*P + k_0*s + byte)          # the swizzle uses the absolute address
complete_tx = product(n_i) * R                       # includes OOB fill, excludes row padding
~~~

A row narrower than the span occupies the whole span, and pad bytes stay untouched. The closed form agrees with the byte map on random driver-valid non-interleaved maps of ranks 1 to 4, swizzles 0 to 5 [E0583].

| swizzle | physical address | period | allowed on |
|---|---|---|---|
| NONE | A | | all forms |
| 32B | A XOR ((A>>7 and 1) << 4) | 256 | all |
| 64B | A XOR ((A>>7 and 3) << 4) | 512 | all |
| 128B | A XOR ((A>>7 and 7) << 4) | 1024 | all |
| 128B_ATOM_32B | A XOR ((A>>7 and 3) << 5), so bits 7-8, not the 8-9 of the PTX picture | 512 | all |
| 128B_ATOM_32B_FLIP_8B | ATOM_32B XOR ((A>>7 and 1) << 3) | 512 | loads and prefetch, while stores and reductions give 715 |
| 128B_ATOM_64B | A XOR ((A>>7 and 1) << 6), so bit 7, not 9 | 256 | stores, reductions and prefetch, while loads give 715 |
| 96B on sm_103a, w2[22] | pitch 96 B, A XOR ((A>>7 and 1) << 4) | | the B300 section |

The atomic swizzles trap hand-written address maps: ATOM_32B uses bits 7 to 8 and ATOM_64B bit 7, not positions the PTX diagrams suggest [E0583].

### Out-of-bounds, fill and values

A load fills zero, or the repeated 16-bit pattern 0x7FF7 for NaN fill: 0x7FF7 for f16 and bf16, 0x7FF77FF7 for f32 and tf32, 0x7FF77FF77FF77FF7 for f64, per element, and no out-of-bounds size up to plus or minus 2^31 ever faults on a load [E0583].

A store or reduction writes no out-of-bounds element, except that dimension 0 is bounded per 16-byte chunk, so a row's last partial chunk is written whole past globalDim[0] and corrupts neighbours. With overlapping or zero strides the last element in traversal order wins for stores and reductions accumulate [E0583].

TFLOAT32 and TFLOAT32_FTZ loads round f32 to tf32 by round-to-nearest-even on the low 13 bits: 0x1000 rounds down, 0x3000 rounds up, overflow goes to infinity, every NaN becomes 0x7FFFE000, and subnormals are kept unflushed. FLOAT32_FTZ loads and every store keep the bits. 16U4_ALIGN8B is plain bytes, two values per byte, 16U4_ALIGN16B loads put 8 data bytes in a 16-byte slot and leave 8 pad untouched, and 16U6_ALIGN16B puts 12 data bytes there and leaves 4 pad untouched, its stores pack 16 shared bytes' 6 low bits into 12 bytes. complete_tx counts global bytes, and dim-0 coordinates count values for packed types [E0583].

An interleaved map counts a dim-0 index as one unit of the interleave size, so dims0, box0, c0 and element stride 0 are in units; any c0 works and element stride 0 is honoured. Dimension rank minus 2, the C slice, is not traversed: its coordinate adds c times the stride, and if out of bounds the whole box is blank. A shared::cluster copy into a peer CTA uses the same layout at the peer's offsets, and L2 promotion changes no byte [E0583].

### im2col

The im2col family reads a tensor as non-interleaved (C, W, optional H and D, N), or as interleaved (W, optional H and D, C/x, N) with an implicit 16-B or 32-B slice, and corner index 0 is W. The walk and layout laws follow [E0583].

| item | law |
|---|---|
| pixel walk, non-wide | the start is the instruction's spatial coordinates, with the offsets not added; W advances by its element stride; past the top W it wraps to the lower corner and H advances, then D; past the last spatial dimension N advances; a start left of the lower W corner walks from there; pixelsPerColumn pixels are read |
| element read | (n, pos_W+offW, pos_H+offH, pos_D+offD, c0 to c0+cpp-1), and any coordinate outside the tensor is filled on a load or not written on a store |
| the wide form | H and D are fixed; wOffset is added to the start W and to both W corners; ppc plus wHalo consecutive walk pixels are read, and the halo continues across the wrap |
| W128 | 128 walk pixels, then row 128 + 4j + g for halo j and 32-pixel group g is walk pixel 32(g+1) + j; pixelsPerColumn is ignored |
| corner word | parsed by the instruction's mode, wide as an s16 pair and otherwise as s8 or s5 by rank; a cross-mode map is silently re-read, or faults if the re-read W box is empty |
| shared layout | one row per pixel in walk order, with pitch cpp times the element size, or one swizzle span when swizzled; an interleaved map gets one 16-B or 32-B slice per pixel whatever cpp says |
| channels | a load bounds C per element, with 16U4_ALIGN8B per byte; stores and reductions bound per 16-byte chunk |
| complete_tx | pixels times row data bytes, with ALIGN16B counting 8 or 12 global bytes per 16 values and an interleaved map counting pixels times the slice |
| values, fill, swizzle | as in tile mode |

### 1D bulk

A 1D bulk operation moves the bytes below size and 0xFFFF0. The low 4 bits of the size are dropped, so a size of 17 to 31 moves 16 B and 1 to 15 moves nothing, and bits 20 and above are ignored, so 2^20 plus 256 moves 256 B and 2^31 moves 0; this holds for global-to-shared, shared-to-global, shared-to-shared, reductions and the mbarrier credit. The credit is that many bytes, delivered in pieces cut at 32-B boundaries of the global source; an expect_tx smaller than the copy can complete the phase early only if the expected count is a subset sum of the pieces, a necessary condition; the map's w16 can be short, so arm arrive.expect_tx with the bytes the copy moves [E0583]. Bit i of cp_mask selects byte i of every 16-byte chunk, ptxas drops ignore_oob, which has no effect at any size, and the relaxed, weak and cache-hint spellings move the same bytes [E0583].

### gather4 and scatter4

gather4 and scatter4 are rank-2 tile modes with boxDim[1] = 1. Row j of the four lands at S + j times P, where P is B_0 times s or the span when the row is narrower, and holds source row rows[j] from column col to col+B_0-1 under the absolute-address swizzle; elementStrides are ignored. With ATOM_64B gather4 faults with 715 and scatter4 applies bit 6 XOR bit 7. gather4 handles out-of-bounds per element, negative coordinates included, with zero or NaN fill, never faults, and credits four times the row's global bytes. scatter4 faults with 715 on a negative coordinate, skips rows at or beyond the tensor height and chunks starting at or beyond the tensor width, checks bounds per 16-byte chunk, and when rows repeat the later row wins [E0583].

### Multicast and peer CTAs

Bit i of ctaMask stands for the CTA whose %cluster_ctarank is i. Each CTA whose bit is set receives the bytes at the destination's CTA-relative offset, and rank bits of the destination and mbarrier addresses are ignored; the issuer need not be in the mask, a mask of 0 is a no-op, and every mask at cluster sizes 2, 4, 8 and 16 was checked [E0583].

With .cta_group::1 each receiver's credit goes to its own barrier at the mbarrier offset; without multicast the destination CTA's barrier is credited even when the mbarrier address names another CTA. Under .cta_group::2, destination d signals the barrier at (d and not 1) or (rank(mbar) and 1); if both pair members are in the mask that barrier is credited twice, and if only one is, the barrier of the mbarrier's parity is credited and may lie outside the mask. A unicast .cta_group::2 copy whose mbarrier lies outside the destination's pair faults with 715 [E0583].

In a cluster launch, cvta.to.shared gives (rank << 24) plus the offset and mapa replaces bits 24 and above; without one the rank bits are 0. A DSMEM bulk copy works to another CTA and to the issuer, st.async copies bytes verbatim and its credit equals them, and red.async has 13 forms including add.s64; [clusters](clusters.md) has the cluster-level rules [E0583].

On B200 a hot multicast ran fastest with a DRAM prefetch ring on the other SM of its TPC [E0621]. In E0621 each TPC's two-CTA cluster multicast a 5 KiB L2-resident tile from SM1, while SM0 ran a ring of 2 KiB tiles, each 32 bytes from 64 DRAM rows 256 bytes apart. With no LDG, up to 8 ring tiles in flight moved the multicast's median and 99th percentile from 389 and 404 cycles to 393 and 412 [E0621]. With 6 ring tiles and LDG from none to 65 bytes per cycle per SM, running both on SM0 cost 4 to 22 cycles more at the median and 46 to 64 more at the 99th percentile [E0621]. Past about 65 bytes per cycle per SM of LDG the multicast's tail grows fast [E0621]. At about 48 bytes per cycle per SM, four LDG warps of 8 back-to-back loads gave a 99th percentile of 532 cycles, against 627 for eight warps of 8 loads at least about 83 cycles apart [E0621]. They held at most 32 and 64 KiB in flight, and each comparison ran on one board [E0621].

### Reductions

A bulk or tensor reduction runs this table's operations; any other operation with the map's type gives 715 [E0583].

| map type | operations that run | arithmetic |
|---|---|---|
| UINT32 | all eight | add wraps; inc is d >= s ? 0 : d+1; dec is (d == 0 or d > s) ? s : d-1 |
| INT32, UINT64 | add, min, max, and, or, xor | signed or unsigned compare by type |
| INT64 | min, max | |
| FLOAT16, BFLOAT16 | add, min, max | round-to-nearest-even, subnormals kept, NaN becomes 0x7FFF; in min and max a NaN operand loses and negative zero is less than positive zero |
| FLOAT32, TFLOAT32 | add | round-to-nearest-even, subnormals kept, NaN becomes 0x7FFFFFFF, no tf32 rounding |
| FLOAT32_FTZ, TFLOAT32_FTZ | add | inputs and results flush to signed zero |
| FLOAT64 | add, not in the PTX table | NaN payload propagated bit-exact, source first, sNaN not quieted; infinity plus minus infinity gives 0xFFF8000000000000 |
| UINT8, UINT16, packed | none | |

1D global bulk reductions accept exactly the PTX 9.4 table. f16 and bf16 add require the no-flush qualifier, and add.f32 equals add.noftz.f32. Shared::cluster bulk reductions accept only u32, s32 and b32 plus add.u64 [E0582].

## Faults and error codes

A TMA operation that breaks a runtime rule fails with one of four CUDA errors, and each kills the context: 715 ILLEGAL_INSTRUCTION, 716 MISALIGNED_ADDRESS, 700 ILLEGAL_ADDRESS and 719 LAUNCH_FAILED, checked in a fixed order of precedence the descriptions below follow [E0583].

| mode | checked first, 715 | then | then |
|---|---|---|---|
| tile | a rank mismatch; a dimension above 2^31; a bad interleave and swizzle pair; c0 times the element size not a multiple of 16, with 16U4_ALIGN8B needing c0 a multiple of 32 and ALIGN16B needing c0 a multiple of 128, while an interleaved map accepts any c0; a negative coordinate on a store or reduction; an ATOM_64B load; a FLIP_8B store or reduction; a 16U4_ALIGN16B store or reduction; NaN fill on a non-float load; an unsupported op and dtype pair; a box row not a multiple of 16 B; a swizzled row wider than the span, except for prefetch; ALIGN16B with box0 not 128, a swizzle outside the allowed four, or interleave; the im2col bit, interleave 3, element type 14 or 15 and tf32 on a non-f32 | a misaligned operand gives 716, a shared address not a multiple of 128 B or a hand-made map address not a multiple of 16 or 32 B, but 700 if the shared start is at or after the window end W | 700 if a shared byte actually accessed lies at or after W = ceil128(dynamic base + dynamic size), for loads counting every element including fill and for stores and reductions counting in-bounds elements only |
| im2col | every rule of the im2col table: ATOM_64B loads, the interleave and swizzle pairs, the channel c0, a start beyond the box, a wide W start, a halo above 511 or 31, ppc plus halo above 1024, rank, a dimension above 2^31, wide loads with a disallowed swizzle, wide on interleaved, ALIGN16B swizzle, dims0 or cpp, 16U4_ALIGN16B interleaved, an empty W box in the instruction's view, and a store or reduction with a negative start, non-zero corners, FLIP_8B, 16U4_ALIGN16B or an unsupported op and dtype | a shared address not a multiple of 128 B gives 716 | the window rule was not evaluated for im2col |
| 1D bulk and DSMEM | shared-to-shared, cluster bulk reductions, st.async and red.async in a launch without a cluster attribute, even in range, at size 0 or misaligned, all give 715 | any 16-B misalignment gives 716 before 700 or 719 | overrun: a source overrun or an own-CTA global-to-shared destination overrun gives 700; a global-to-shared copy into another CTA and any shared-to-shared or cluster-reduction destination, own CTA included, give 719; a global address past a mapped range gives 700 per mapped range |
| multicast | a .cta_group::2 unicast whose mbarrier is outside the destination's pair gives 715 | | a mask bit at or above the cluster size gives 719 in a cluster launch and 700 without one |
| gather4, scatter4 | rank not 2, box1 not 1, column times element size not a multiple of 16 with packed types needing 32 or 128; a gather4 ATOM_64B; a scatter4 FLIP_8B, 16U4_ALIGN16B or negative coordinate; ALIGN16B with FLIP_8B | a shared address not a multiple of 128 B gives 716 | |
| prefetch | tensor coordinate, c0, halo, rank and dimension rules and the shape rules except the swizzle ones | a misaligned hand-made map address gives 716, and a misaligned 1D size gives 716 | no shared-window rule, and a 1D prefetch accepts any size and unmapped addresses |

Never faulting: out-of-bounds of any size or sign on loads, partial boxes, zero or overlapping strides, an N start, a wide H or D, an out-of-range interleave slice in im2col, and prefetch with a NaN fill on an integer type or ATOM_64B. The low end of the shared window is unprotected, so a load into shared address 0, below the dynamic base, runs [E0583].

B300 checks the same rules and precedence [E0587 B300]. The one fault-behaviour difference is how often each failure form occurs, and both forms occur on both chips: a faulting mbarrier program ended in 719 in 21 of 21 programs on B300 against 12 of 21 on B200 [E0582], and in a repeat of six programs run 4 times each, B300 ended 19 times in 719 and 5 times in a hang, while B200 ended 5 times in 719 and 19 times in a hang, at p about 1.2 times 10^-4 [E0587 B300].

## The mbarrier

An mbarrier is a 64-bit little-endian word, 8-B aligned in shared memory, laid out identically in .layout::v0 and ::v1 [E0582].

| bits | field | encoding |
|---|---|---|
| 63 | PHASE | current phase parity, 0 after init |
| 62..43 | PEND | (2^20 minus pending arrivals) modulo 2^20 |
| 42 | ERR | must be 0; any SYNCS operation on a word with it set gives 719 or a hang |
| 41..21 | TX | 21-bit two's complement, completed bytes minus expected bytes |
| 20..1 | EXP | (2^20 minus expected arrivals) modulo 2^20, the reload value of PEND |
| 0 | V1 | 1 marks .layout::v1 |

init(N) writes low as ((2^20 minus N) << 1) or v1 and high as (2^20 minus N) << 11, for N from 1 to 2^20 minus 1, so a count of 1 gives 0x7FFFF800001FFFFE; ptxas rejects the immediates 0 and 2^20, and an out-of-range register count wraps, 0 giving 0x8000000000200000 and 2^20 plus 1 giving 0xFFFFF800FFFFFFFE [E0582]. A uniform address and count compile to SYNCS.EXCH.64, a per-thread one to STS.64, FENCE.VIEW.ASYNC.S and SYNCS.CCTL.IVALL [E0582].

expect_tx(T) subtracts T from TX, and complete_tx(T), like every byte a TMA delivers, adds T to TX, exactly for copies of 16 to 65,520 B. A phase completes when PEND and TX are both 0, checked after each operation; then PHASE toggles and PEND reloads from EXP, while with PEND 0 and TX not 0 the word waits and an expect_tx that brings TX to 0 completes it. Over-arrival (any count above pending, including an arrive while PEND is 0), TX leaving the range minus (2^20 minus 1) to 2^20 minus 1, and ERR set, fault with 719 or a hang nondeterministically; arrive(0) and an arrive_drop to 0 expected arrivals are not faults [E0582].

Because `TX` is a signed 21-bit field, a speculative depth-1 `cp.async.bulk.shared::cluster.global.multicast::cluster` (`UBLKCP.S.G.MULTICAST`) poller on a `2,048`-byte activation chunk can skip per-retry `expect_tx` re-arms: either by routing retries to a separate `trash_mbar` armed with amortized `TX` credit, verifying arrival on the issuer with `1+8` strided `LDS.32` checks (`9.5` to `16.0` µs/token faster than `4xLDS.128` across `148` SMs), and issuing one `mbarrier.arrive.relaxed.cluster` to the partner on hit, or by counting `n_sent` retries into an unarmed mbarrier (capped at `192` probes to stay inside signed `TX`) and issuing one `mbarrier.arrive.expect_tx.cluster(n_sent * 2048)` on hit [U]. The `trash_mbar` form is a race, and no sealed record tests it. Seeing 9 of 512 words does not show that the issuer's own 2 KB has landed, because a bulk copy is credited in pieces cut at 32-B global boundaries, merged and reordered by timing [E0583]. The partner's copy is not ordered before the issuer's either. For a 2 KB `UTMALDG.2D.MULTICAST` on an idle B200, timed as barrier completion, the receivers' median lead was 22.5 to 27.5 cycles, but with one receiver it completed after the issuer in 2 of 30 reps, by up to 20.5 cycles, and with three receivers in 14 of 30, by up to 21.5 cycles [E0585]. The bulk form was not timed this way. A relaxed arrive orders neither copy, so the partner must wait on the mbarrier that the copy credits. With `.cta_group::1` that is its own, but under `.cta_group::2` a pair credits one barrier, picked by the parity of the mbarrier address's rank, and a partner that waits on the other one waits forever [E0583]. On `148`-SM `L2`-hot dual-die Llama-3.2-1B decode (`cl2`), the `trash_mbar` form reaches `237.8` µs chain latency (`49.5` µs faster than `LDG+STAS` at `287.3` µs, with `0` / `64` ns `p50`/`p90` cluster skew), whereas on full-chip HBM decode where all `148` SMs also run `2D TMA` (`UTMALDG.2D`) weight prefetch, sharing the SM TMA engine with speculative multicast polling costs about `10` µs/token against `LDG+STAS` (`353.6` against `343.1` µs/token), and running `4` simultaneous multicast pollers per cross-TPC `cl4` cluster without inter-retry pacing corrupts outputs through overlapping retries (`cl2` and single-poller `cl4` pass bit-exact) [U].

A plain shared load returns a stale write-back word for a barrier whose 16-byte line, which holds two adjacent barriers, is among the 16 most recently touched lines: with 64, 512 and 4,096 barriers initialised, 32, 480 and 4,064 were visible, and a launch's first read shows the previous launch's final words. This was measured with one CTA per SM on B200 [E0584], and [ordering-and-atomics](ordering-and-atomics.md) has the eviction rules. On B300 the stale read of a live barrier and the write-back by mbarrier.inval reproduced [E0587 B300]. More than one CTA per SM, cluster arrives and multicast arrives were not tested.

Arrive returns the prior word's high 32 bits in Rd+1 and does not write Rd; test_wait uses only bit 63, and pending_count is (2^20 minus state bits 62..43) modulo 2^20 [E0582]. In SASS, arrive is SYNCS.ARRIVE.TRANS64.A1T0, arrive(count) .ART0, arrive.expect_tx SYNCS.ARRIVE.TRANS64 with a transaction register, expect_tx .RED.A0TR, complete_tx .RED.A0TX, arrive_drop .OPTOUT, and a release-cluster arrive adds MEMBAR.ALL.CTA, MEMBAR.ALL.GPU, ERRBAR and CGAERRBAR. test_wait and try_wait are SYNCS.PHASECHK.TRANS64 with optional TRYWAIT, a time hint adds NANOSLEEP.SYNCS, and an acquire-cluster wait adds a predicated CCTL.IVALL; fence.mbarrier_init.release.cluster compiles to nothing, and elect.sync is ELECT with the membermask unencoded [E0582].

## Operand reads and the scoreboard law

A TMA operation's uniform-register operand read depends on the unit's queue, and the read scoreboard ptxas arms is the protection: d is the issue distance from the TMA or SYNCS instruction to the overwriting instruction, and the release is the cycle at which a CS2R waiting on that scoreboard issues [E0584].

1. On an idle TMA unit every operand E0584 tested was read at issue, and an overwrite at d = 1 never changed the operation, over 30 operand cells at d from 1 to 15 and d to 2,000 cycles: UTMALDG.2D and its multicast mask, UBLKCP.S.G, UBLKCP.G.S, UBLKRED.G.S, UTMASTG.2D, UTMAREDG.2D, and the operands of SYNCS.ARRIVE and SYNCS.PHASECHK [E0584]. 3D to 5D, im2col, gather4 and .2CTA operands, the cache-policy desc[UR], the shared-to-shared forms and UBLKPF were not tested. SYNCS.EXCH.64 (mbarrier.init) is the exception: E0584 scored its high value word as read at issue, but E0596 found both value words read late at d up to 3 even when idle (item 3) [E0596].

2. Under back-pressure the read is deferred. On a TMA-unit instruction (UTMALDG, UTMASTG, UTMAREDG, UTMAPF, UTMACCTL.PF, UBLKCP, UBLKRED, UBLKPF), the first bracket group [URa..] and the trailing scalar URc are read when the unit accepts the operation, as late as the read-scoreboard release, 57 to 435 cycles after issue with 4 to 15 loading warps; the second bracket group [URb..] is read at issue. With 15 loading warps plus 16 of the warp's own queued copies the read was late again, so deferral follows the unit's queue, not the instruction [E0584].

3. SYNCS.ARRIVE, RED and PHASECHK operands are read at issue, idle and loaded, so d = 1 is safe, while SYNCS.EXCH.64, or mbarrier.init, reads both value words late: on B200, B300 and the RTX PRO 6000, with one CTA per SM, an unwaited overwrite at d up to 3 changes the stored word and one at d at least 4 does not, though with 8 co-resident CTAs per SM a few overwrites up to d = 8 still change it, and a wait at stall 1 did not protect [E0596]. [ordering-and-atomics](ordering-and-atomics.md) has the occupancy and stall rules.

4. Under back-pressure an overwrite of a deferred operand changes the operation exactly when writer_issue plus 13 is below the release, both on the same clock origin, which held in 7,236 loaded launches with 0 misses and 2,268 idle launches with 0 late [E0584].

5. The read scoreboard ptxas sets is necessary and sufficient for TMA-unit operations: without the wait 18 loaded cells changed, with it none did. No static stall replaces it, because the release depends on the queue and CTA size: UBLKCP.S.G at 4 loading warps releases in 57 cycles with a CTA of 5 to 9 warps and 69 to 132 with 512 threads [E0584].

The deferred operands and release per form are these [E0584].

| form | read late under load | read at issue | read-scoreboard release, idle then 4, 8, 15 loading warps |
|---|---|---|---|
| UTMALDG.nD | URa+0 shared, URa+1 mbarrier, the coordinates, URc | the URb pair, the map | 9, then 141, 257 and 382 cycles |
| UTMALDG.2D.MULTICAST | URc ctaMask | | 10, then 163, 284 and 413 |
| UTMASTG, UTMAREDG | URa+0 shared source and the coordinates | the URb map | 9, then 143, 266 and 394, and for the reduction 140, 263 and 391; the source bytes are read until wait_group.read |
| UBLKCP.S.G | URa shared destination, URa+1 mbarrier, URc size and mask | the URb global source | 10, then pooled 57-171, 185-295 and 313-426 |
| UBLKCP.G.S, UBLKRED.G.S | the URa pair global destination and URc size | the URb shared source | 9, then 83, 207 and 435, and for the reduction 157, 281 and 409 |
| UTMAPF, UTMACCTL.PF | coordinates and map pair by inference | | 9 or 7, then about 120, 248 and 376; treat as deferred because the values are not observable |
| UBLKCP.S.S, UBLKRED.S.S, UBLKPF | not evaluated, deferred by the same rule | | wait the read scoreboard |
| SYNCS.ARRIVE.TRANS64 | none | address and transaction count | 8, then 5, 8 and 8; ptxas arms none, rightly |
| SYNCS.EXCH.64 init | both value words, idle too | address | 10, then 13, 11 and 10; the read scoreboard is needed for the value pair |
| SYNCS.PHASECHK, TRYWAIT | none | address and parity | 8 throughout; Rb needs no read scoreboard and the predicate needs the write scoreboard |

The 3D to 5D, im2col, gather4 and .cta_group::2 operand registers and cache-policy URd follow the same deferred rule by inference; shared-to-shared forms and loads from other CTAs or SMs were not evaluated [E0584]. Three control-word rules apply to hand-scheduled TMA code: a scoreboard wait must issue at least 2 cycles after the row that sets it, a UR written by R2UR was still stale when read 3 cycles later, so give R2UR its latency, and ptxas keeps at least 2 stall cycles between the last fixed-latency UR writer and TMA row [E0584]. ptxas arms a read scoreboard, mostly SB0, on every TMA and bulk instruction and never a write scoreboard, at stall 1 to 12, and every later writer of an operand UR waits on that scoreboard. USTGR and UREDGR issue at stall 2 (USTGR also at 6) with the no-yield bit set and read scoreboard SB2, after a MEMBAR.ALL.CTA that they wait on, and STAS and REDAS issue at stall 1 with no scoreboard. nvdisasm rejects any write scoreboard on UMEMSETS, USTGR and UREDGR [E0582].

## Completion, bulk groups and visibility

A load's bytes are visible to shared loads once its mbarrier phase completes: a shared load immediately after a successful try_wait saw them with no fence at 1, 8 and 32 KB, with no wrong word in 2D and 1D cases under two reader styles, while no-wait controls failed [E0584]. The same holds for two concurrent 1D bulk copies, whether they complete on one shared mbarrier or on one each: plain 32-bit shared loads after a successful try_wait found 0 bad words in 2,400 trials at 1024, 4096 and 16384 B per copy, while reads without the wait found 1,920 to 17,912 [E0627].

Across GPUs, [multi-gpu](multi-gpu.md) owns the TMA results, and four rules from it matter here. On NVSwitch4, a 1D or 2D TMA load from a multicast address faults with 700, while TMA stores and reductions to it succeed [E0623, E0628]. In every type tested those reductions round to nearest even without flushing subnormals, unlike the switch's truncating SHARP reductions, though the 2D ones were read back on GPU 0's copy only [E0623, E0628]. Over NVLink5, a 64 KiB peer-to-peer TMA store needs wait_group 0 plus fence.release.sys or red.release.sys before its signal [E0624, E0629]. Do not rely on an NVLink5 TMA store above 128 B arriving whole, because whether larger ones tear is open [E0624].

A store or reduction completes into a bulk group. commit_group compiles to UTMACMDFLUSH, wait_group.read N to DEPBAR.LE SB0, min(N,63), and wait_group N to the same DEPBAR plus CCTL.IVALL, with SB0 the bulk-group counter [E0582]. A shared-to-global copy releases its shared source at wait_group.read 0, 43 plus bytes/32 cycles after the last store's issue over 256 B to 64 KB; the full wait_group 0 releases at the same time, adding one CCTL.IVALL row, so the two differ by one row, not 11 cycles [E0584]. The shared source may be overwritten right after .read 0 by the issuer or by other threads after a barrier, and an overwrite that lands before that release corrupts a suffix of the copied data, because the copy reads its shared source at about 41 bytes per cycle until then [E0584]; the destination's last 16 words were already visible at the .read release, which PTX does not promise, so read the global result back after wait_group 0. A generic store read by the async proxy needs fence.proxy.async.shared::cta from the writers before the barrier that hands the data over [U]. The scheduler used for B300 also waits that fence's token at the barrier [U]. No missing-fence stale chunk appeared in 114 paired steps, so the fence was not observably needed, and it is kept because the PTX rule requires it [E0584]. Completion order is not issue order: a warm copy issued 11 cycles after a cold one completes first, in 16 of 16 cells at 4 and 16 KB, 14 of 16 at 64 KB and 92 of 96 cells in all, while a descriptor miss blocks the copies behind it [E0585].

Before signalling another CTA to read a TMA store's data, wait for the store [E0633, E0645]. Under 20.7 to 24.0 TB/s of TMA and L2 load on B200, every waited arm, wait_group.read 0 or wait_group 0 with or without a fence and with relaxed or acquire loads, tore 0 times in 768,000 forward-scan trials [E0633] and 768,000 tail-first trials [E0645]. Both ran 128 B, 16 KiB and 64 KiB copies in one TPC, on a far TPC of the producer's die, and across dies with the destination on either die [E0633, E0645]. Without the wait, a flag stored right after the commit tore 98 to 100 percent of tail-first reads at 64 KiB in all four placements and 25 to 49 percent at 16 KiB in three, so there the wait is needed [E0645]. At 16 KiB only the tail read tore [E0645]. E0633's own tail-first probe tore 0 of 12,000 times there without the wait, and which difference between the two probes causes that is not known [E0633, E0645]. Neither that flag nor one stored before the commit tore at 128 B, or at 16 KiB across dies with the destination on the producer's die, so those zeros do not show that the wait is needed [E0645]. Weak consumer loads tore 2,000 of 2,000 times, a test of L1 staleness, not of ordering [E0633]. The median one-way time of a 64 KiB handoff across dies, which includes the consumer's read of all 64 KiB, was 8,080 to 8,160 ns with the destination on the consumer's die, against 11,408 to 11,472 ns on the producer's [E0633].

## mbarrier costs, waits and fences

Costs are issue cycles per operation in steady state unless the row gives a latency. An isolated ladder is N copies of the operation's rows between two clock reads with every scoreboard cleared, a ptxas ladder keeps ptxas's stalls and scoreboards, and an adjacent stamp puts the clock row just before the instruction [E0584].

| operation | SASS | issue cycles | latency |
|---|---|---|---|
| mbarrier.arrive, including arrive_drop | SYNCS.ARRIVE.TRANS64 with the optional OPTOUT and A1T0 | 5.5, 6.0 steady | read 7, state result write 26 |
| arrive.expect_tx, expect_tx, complete_tx | SYNCS.ARRIVE.TRANS64 and the two RED forms | 7.31, 8.0 steady | read 8 |
| mbarrier.init with uniform operands | SYNCS.EXCH.64 | 5.75 | write 29, read 10 |
| mbarrier.inval, and inval plus init | SYNCS.CCTL.IV | 5.5, and 16 | write 31, and 37 |
| test_wait and try_wait, phase complete | SYNCS.PHASECHK.TRANS64 with the optional TRYWAIT | 7.31, 8.0 steady, 13.7 when every predicate is consumed | predicate 34, the same on a hit and a miss |
| elect.sync | ELECT | 2.0 | |
| n warps arriving on one barrier | | 6.44, 6.83, 8.83, 16.8, 31.9 and 64.0 cy/arrive at n = 1, 2, 4, 8, 16 and 32, so about 0.5 arrive instructions/cycle per SM | |

The arrive contention figure is a per-SM SYNCS limit: one or 32 lanes and one or eight warp-aligned barriers all gave the same numbers [E0584]. mbarrier.init with per-thread operands lowers to STS.64 and a fence and is untimed [E0584]. A remote arrive issues in 6 cycles [E0584], and a 2-CTA remote ping-pong with a release-cluster arrive and an acquire-cluster wait takes 859 cycles per round trip [E0584], against 114 for a relaxed one [E0606]; [clusters](clusters.md) has the cluster ordering rules.

A waiting warp wakes 57 cycles after the completing arrive [E0584], and a suspended warp woken by a local arrive takes 49 to 51 cycles [E0607]. A hint loop wakes in 87 cycles and an acquire-cluster loop in 59, while a test_wait poll loop costs 46 to 138 cycles, mean 91 [E0584]. A failing try_wait costs 42 cycles while another lane of the calling warp can still run; with no other lane able to run it returns after the hardware limit of about 7,764 cycles, about 4 microseconds, and a complete phase returns in 71 cycles [E0584]. A hint is not a reliable bound in either direction. With ptxas 13.4 and no live lane, hints of 0 or 1,000 ns gave 7,874 cycles and hints of 10,000 and 100,000 ns gave 32.1 thousand and 257 thousand [E0584]. With ptxas 13.5 the hinted call lasted 7,860 to 7,883 cycles for every hint from 0 to 10^7 ns when the warp was converged or its other lanes had exited, but with the other lanes blocked at BSYNC a 10,000 ns hint lasted 32.1 thousand cycles and CUTLASS's 10^7 ns hint up to 2.06 million cycles, about a millisecond, so a large hint can stall an elected-lane waiter that long [E0607]. Whether the compiler explains the converged-case difference is untested, and how each window splits between the TRYWAIT and the NANOSLEEP.SYNCS after it was not measured [E0607]. With another lane of the warp able to run, a failing try_wait with a hint of 0 ns costs 306 cycles and one with a hint of 1,000 ns costs 1,846 cycles, against 42 cycles with no hint [E0584]. [ordering-and-atomics](ordering-and-atomics.md) has the poll-loop rules. A pipeline estimates its clock pair as 57 plus G, where G is the stall sum of the rows between its clock and the arrive minus 1, plus 57 per predicated-off ERRBAR and 5 per S6 fence row [E0584]. In `148`-SM persistent decode rings (`65` or more barriers per step), dropping timeout hints (`, 0x100000`) from `mbarrier.try_wait.parity` and replacing blocking `SYNCS.PHASECHK.TRANS64` sleeps with tight `SYNCS.PHASECHK.TRANS64.TRYWAIT` loops recovers `0.8` to `2.5` µs/token [U].

| PTX | SASS | isolated ladder | ptxas ladder | stall 1 with the no-yield bit set |
|---|---|---|---|---|
| fence.proxy.async.shared::cta | MEMBAR.ALL.CTA and FENCE.VIEW.ASYNC.S | 7 | 9.0 | 5 |
| fence.proxy.async, the shared-cluster scope | optional MEMBAR.ALL.CTA, then MEMBAR.ALL.GPU and FENCE.VIEW.ASYNC.S | 145 | 152.0 | 38 |
| fence.proxy.async.global | FENCE.VIEW.ASYNC.G | 4 | 4.0 | 1 |
| tensormap release | optional MEMBAR.ALL.CTA, then MEMBAR.ALL.GPU, ERRBAR and CGAERRBAR | 263 | 270.0 | 143 |
| tensormap acquire of 128 bytes | DEPBAR on scoreboards 0 to 5, CCTL.E.C.LDCU.IV.DEEP, UTMACCTL.IV and UTMACMDFLUSH | 9 | 62.0, of which 10 rows and 52 scoreboard waits, and 116 in a loop | 8 |
| release plus acquire | | 272 | 332 straight line, 376 per loop iteration, with release alone 304, acquire 116 | |
| tensormap.replace plus release plus acquire, per iteration | | | 497 to 853, with replace alone 22 to 44, depending on the descriptor line's launch history | |
| fence.mbarrier_init.release.cluster | nothing | 0 | 0 | |
| cp.async.bulk.commit_group | UTMACMDFLUSH | 4 | | 4 |

Inside fence.proxy.async the components cost 6 cycles for MEMBAR.ALL.CTA, 144 for MEMBAR.ALL.GPU and 1 for FENCE.VIEW.ASYNC.S, and the two-row form reads 145 back to back and 146 for its first instance [E0584, E0404]. A bare MEMBAR.ALL.GPU in a release reads 179 to 206 cycles from a clean state [E0584, E0607]. No record explains why the same row costs about 145 in one context and 179 to 206 in the other, so budget the higher figure for a release. ptxas prepends MEMBAR.ALL.CTA to fence.proxy.async, its shared-cluster form and the tensormap release in any function containing an mbarrier instruction; the shared-to-CTA, global and acquire forms do not depend on context [E0584].

## Latency laws

These are single-operation latencies on an idle SM with warm L2, in B200 SM cycles, from issue to the completion the instrument observes: a tight try_wait poll on a 46 to 47-cycle grid, an edge estimator returning 46 cycles after completion, or a waiting try_wait. A read latency is the SM-side bulk-group scoreboard's release, not visibility to another SM [E0585].

| operation | law and points |
|---|---|
| global-to-shared 1D bulk | 339 + b/123.0, b from 16 B to 192 KB, floor 319; 16 B to 2 KB is 319 to 366, 4 KB 366, 16 KB 460, 64 KB 883, 192 KB 1917. Edge 354 + b/126.2 for b at least 4 KB. On a tight poll the shared window start matters: when global and shared starts differ by 16 modulo 32 B the byte path halves, so 4 KB goes from 366 to 413 and 64 KB from 883 to 1353, and the absolute 16-B offset does not matter |
| tile load, ranks 1 to 5 | X = 271 + 1.009 E + 2.68 min(rows, 17), with E the engine cycles below, an rms of 9.5 cycles on the fit and 14.7 on 236 held-out cells. A 4 KB box at 16, 32, 64, 128 and 256-B rows takes 561, 437, 385, 361 and 355 cycles; one row of 16 B to 2 KB takes 265 to 289; a 16 KB box of 128 rows of 128 B takes 445 to 449. Rank 3 to 5 add 5 to 9 cycles, the six loadable swizzles differ by 5, 13 dtypes are equal, and a map in global, a parameter or constant memory is identical at 371 cycles |
| placement | the same 64-B tile at 24 addresses of one buffer takes 259 to 311 cycles, a 4 KB tile 316 to 346, and the same configuration on other containers or boards moves up to 63 cycles |
| out-of-bounds tile | a fully out-of-bounds tile is 6 to 8 cycles faster, an x-straddle costs 8 to 26 cycles by fraction, a y-straddle 0 or −6 cycles, and NaN fill within 2 cycles of zero fill |
| im2col, wide and gather4 loads | equal to a tile load moving the same bytes in the same rows, bin for bin: 4 KB 370, 16 KB 462, 64 KB 876 cycles, and gather4 of four rows equals a four-row tile box |
| global-to-shared from DRAM | minimum 601 cycles at 16 to 512 B and 742 at 4 KB; median 1066 + b/117 for b at least 6 KB; small sizes are bimodal near 600 and 1100 by home L2 partition, and a never-touched tile takes 1039 to 2603 cycles with a median near 1100. These are translation-warm latencies. The bulk probes read never-read lines of already-touched 2 MiB pages in a 1 GiB buffer, and the tile probes ran inside a 64 MiB buffer [E0585]. The first touch of a 32 MiB region that is not in the last-level TLB adds a page walk of hundreds of cycles ([cold state](#descriptor-cache-and-cold-state)), and random reads over more than 64 GiB miss the L2 TLB ([memory-hierarchy](memory-hierarchy.md#tlb)) [E0585, E0656] |
| L2 hit in the other partition | about 700 to 789 cycles for 4 KB against 366 near, inferred from near and far with no partition oracle |
| shared-to-global 1D | from the probe's start stamp, which sits about 6 cycles before the issue, 47 + b/32.0, giving 47, 175 and 2095 cycles at 16 B, 4 KB and 64 KB; from the issue itself 41 to 43 + b/32; the model's bulk law is 37 + min(4, w0) + the sum of w, or 41 + b/32 for aligned sizes at least 128 B. The full wait is the read plus one cycle, the same DEPBAR plus one CCTL.IVALL row |
| tensor store, including im2col_no_offs and scatter4 | read is 40 + min(4, w0) + the sum of the box rows' w cycles from the issue, where w is a row's write cycles: the row size in bytes divided by 32 for aligned rows at least 32 B, 1 for a 16-B row, and the out-of-bounds part costs ceil(oob/128). A 4 KB box as 32 rows of 128 B takes 172 cycles from the issue, scatter4 is the four-row box plus 2, and the first operation of a configuration in a launch adds 226 to 266 cycles |
| reductions | 1D 47 + b/25.6 and tensor 54 + b/25.6 over all op and type pairs, which is 5 cycles/128-B line; a 4 KB tensor reduction is 214 cycles against 182 for the store |
| shared-to-global with a partial cp_mask | 47 + b/25.6, because it is a read-modify-write at the reduction rate; a full mask equals a plain store |
| shared-to-shared, own CTA | max(178, 164 + b/21.39) on a tight poll, or 142 + b/21.3 on one board with 9 to 17 cycles more on two others, constant within a board |
| DSMEM shared-to-shared into a peer | the own-CTA latency plus 2 to 35 cycles, independent of peer rank within 4 and of cluster size 2 against 16 within 12 |
| global-to-shared into a peer CTA | the local latency on one rig and 30 to 70 cycles later than into the issuer on another |
| multicast, 2 to 16 receivers, 4 to 64 KiB | the last receiver completes 0 to 73 cycles after the issuer, and at 2 KB the receivers' median lead over the issuer was 22.5 to 27.5 cycles on an idle B200, but single reps completed up to 21.5 cycles after it, so no ordering between receivers and issuer holds at any size [E0585]. With four CTAs a 4 KB copy is 12 cycles early to 18 late, and a 16 KB copy 5 to 35 late |
| a load after a prefetch | a load D cycles after a P-byte prefetch waits max(0, P/128 minus D) cycles, because it queues behind the prefetch and nothing persists after P/128 cycles; a line prefetched into its home partition still costs a far SM 742 to 789 cycles at 4 KB |

## Engine cost, issue cost and rings

The load engine costs E = max(S + fill, B) cycles per tile operation on one SM, S the segment count, fill the out-of-bounds part and B the byte path [E0585].

| term | rule | consequence |
|---|---|---|
| S, segments | each box row's in-bounds global bytes are cut at 128-B lines, and a piece costs 1 cycle per non-empty part among an unaligned head to the next 32-B boundary, a 32-B-aligned body and an unaligned tail; a piece inside one sector costs 1; rows never merge, even when contiguous | aligned rows of at most 128 B move one row per cycle, so 16, 32, 64 and 96-B rows give exactly 16, 32, 64 and 96 B/cy, a 48-B row costs 2 pieces or 24 B/cy, an aligned 160-B row 2 cycles, and a 128-B row starting 48 B off 2 |
| fill | 1 cycle per 128 B of a row's out-of-bounds part | an x-half-out-of-bounds tile of 128-B rows gives 64.0 B/cy, and a fully out-of-bounds tile 126.1 |
| B, byte path | a row's shared bytes at 126.8 B/cy when its global start and dense pre-swizzle shared start agree modulo 32 B, otherwise 63.4 | wide rows misaligned by 16 B run at half rate, and mixed rows near 83 |
| op rate | 12.2 to 12.6 cy/op per SM across producers, 11.4 at 64 loads in flight | small single-row boxes are op-bound |

Swizzle, dtype including TF32 rounding, rank, element strides and interleave do not change E, and 16U6_ALIGN16B rows cost 2 cycles, or 47.9 bytes per cycle [E0585]. The ceiling into one SM is 124.8 to 126.8 bytes per cycle for every load form sourced from L2 with enough depth, re-measured at 126.4 to 127.0 [E0585]. LDG into the same SM shares it. TMA alone reaches 125.6 bytes per cycle and LDG.E.128 alone with 24 warps 125.8 [E0585], and while both run the two together reach 124.5 to 126.2, in shares that roughly follow the bytes each keeps in flight. A 50-50 merge whose queues are each empty part of the time fits the same shares, and on one board a lone load and a lone copy each waited mainly behind their own path's traffic [E0620], which suggests separate queues in front of the intake [U: inference]. [ninja-tricks](ninja-tricks.md) trick 31 gives the rough rule. On 148 SMs, TMA added to eight LDG warps per SM gave a total read rate from L2 between 0.60 percent below and 0.92 percent above the same repeat's LDG alone, 20,313 to 20,624 against 20,378 to 20,435 GB/s, and on 70 SMs between 0.34 percent below and 1.55 percent above [E0635]. About 20.4 TB/s is the rate of those loads, not the chip's L2-to-SM limit [E0649]. On one B200 whose dies held 70 and 78 SMs, at an SM clock of about 1,964 MHz, all 148 SMs read L2-resident data on their own die in one 2.5 ms window [E0649]. There LDG alone moved 20.1 to 20.2 TB/s, a ring of 4 TMA copies of 16 KiB in flight per SM 20.3 to 20.4 TB/s, and a ring of 12 copies 21.2 TB/s, 5.2 to 5.4 percent more than LDG [E0649]. That lead is over E0635's LDG load of 8 warps per SM. In E0589, 32 warps of `LDG.E.128.STRONG.GPU` per SM read 21.3 to 21.6 TB/s on B200, 1.1 to 1.2 percent above that record's own ring of 8 TMA copies of 16 KiB, and no run has compared a deep LDG load with the 12-copy ring [E0589, E0649].

One thread's issue cost is these intervals [E0584, E0585].

| quantity | value |
|---|---|
| hardware interval, back-to-back ops with distinct operands | UBLKCP.S.G 8.53 cycles and the same destination 8.0; UBLKCP.G.S 8.56 and 6.0 for the same destination; UBLKRED 8.6; UBLKCP.S.S 8.53; UBLKPF 6.0; UTMALDG and UTMASTG 8; UTMAPF max(6, 128-B line pieces), 6.0 for 128 to 768-B tiles and 7.97 for 640 B as four 160-B rows |
| byte acceptance | a stream costs max(c, b/R) per op, because the unit back-pressures the instruction until the previous op's bytes pass: R is 128 B/cy for global-to-shared, tensor loads and prefetch, 32 for stores and tensor stores, 25.6 for reductions and 21.3 for shared-to-shared |
| one operation in a clock window | UBLKCP 2 cycles; UTMALDG 4 more for ranks 1 and 2 and 8 more for ranks 3 to 5; arrive.expect_tx plus one tile load 13; UTMACCTL.PF 13 |
| arrive.expect_tx plus copy as a stream | 15.3 cycles/pair for 1D copies of 16 B to 2 KB, and max(15.3, b/128) above that |
| reusing a UR operand block | 44 / k cy/op for k rotating operand blocks, so 11 cy/op at k = 4 for every operation class, and 20 to 21 cy/op when one block is rewritten per op |
| front-end queue | stores hold about 10 ops, loads about 8, and prefetches block issue after about 8 |

A ptxas-compiled PTX copy costs 69 cycles per cp.async.bulk.tensor.2d, 90 for a cp.async.bulk global-to-shared and 95 for an expect_tx plus tensor pair, because of the single-lane ELECT loop and set-up [E0584]. The per-thread floor is the producer loop's instruction chain: the stall fields plus the TRYWAIT predicate, about 32 to 34 cycles, plus the read-scoreboard release before a UR rewrite, about 10 cycles, predicts every measured loop within 3 to 8 percent. The loops measure 117 cycles in a 1D ring, 201, 109 and 86 in tile rings, 228 and 222 in one-register-set rings, 37.2 cycles/store, 61.5 for scatter4 and 67 in a shared-to-global ring. One bare thread issues a copy every 8.5 cycles, and one thread saturates the 128 bytes per cycle engine once b is 128 times the loop time or more: 24 KB for a 189-cycle loop, 15 KB for a 117-cycle loop, 1.1 KB for a bare stream [E0585].

The rate per SM is the minimum of five terms, for P producers in each of C CTAs issuing copies of b bytes through S stages: the producer term P times C times b over the loop time, the in-flight term P times C times S times b over the sum of the open latency and the wake-up, the engine term b/E, the SM's DRAM path near 117 bytes per cycle, and the chip ceiling divided by the SM count [E0585]. P producers in C CTAs behave as C times P producers in one CTA. For DRAM rings X is the mean latency, and the ring latency is X + skew + 70u/(1-u) with u the chip's DRAM utilisation; the skew is +160 cycles for tensor loads of fresh lines, +63 for 1D copies of at least 6 KB and minus 32 for 1D copies below 6 KB, where the home partition makes latency bimodal [E0585].

| family | ceiling per SM | what binds below it |
|---|---|---|
| loads from L2, 1D, tile, im2col and wide | 124.8 to 126.8 B/cy, with 63.4 on half-rate rows and one row/cycle for aligned rows of at most 128 B | loop, in-flight depth, op rate, collapse |
| gather4 | 0 to 12 percent below a tile ring of equal depth, and 3.7 to 3.8 times four one-row loads of the same bytes | |
| loads from DRAM | 96 to 117 B/cy on one SM, 116.6 measured; 128 KiB in flight already reaches 112.4 B/cy, so effective latency is about 1.2 thousand cycles. Sequential streams through a 1 GiB buffer with translations warm; random access over many GiB was not measured with TMA [E0585] | in-flight bytes, by Little's law |
| stores, shared-to-global and tensor | 32.0 B/cy, 1 + b/32 cy/op, from 2 KB with a wait_group.read depth of at least 1; depth 0 serialises each copy and tensor stores then cost 43 + b/32 cy/op | the per-producer floor, 37.2 cy/store op and 67 in a 1D loop, below 2 KB; four producers reach one 256-B store per 9.3 cycles |
| reductions | 25.6 B/cy, 5 cycles/128-B line, 0.80 of stores for aligned rows of at least 128 B and 0.67, 0.50 or 1.0 at 64, 32 or 16-B rows | the same floors |
| shared-to-shared, own CTA | 21.3 B/cy with a 101-cycle loop | |
| DSMEM bulk ring | 20.0 B/cy at cluster 2 down to 18.4 at cluster 16 per sending SM | |
| global-to-shared into a peer CTA | 84 to 89 B/cy per SM with four producers | |
| prefetch | 128 B/cy accepted, with no completion observable | |

Load rings collapse when about 27 or more byte-bound operations are queued per SM from 7 or more polling producers, for example 8 to 12 producers with 4 to 6 stages of 2 to 4 KB: the engine collapses erratically to 10 to 90 bytes per cycle, identical launches differ by 1.2 to 3.5 times, and 72 queued 1.5-KB copies gave 10.8 bytes per cycle [E0585]. Row-bound tiles never collapse, and 32-B rows with 48 queued still give 32.0 bytes per cycle. Collapse is not try_wait suspension, because test_wait polling collapses identically, and not bytes in flight, because 16-KB tiles with 192 KB queued run at 125 bytes per cycle; up to about 24 queued operations every configuration is stable, and the mechanism is not known [E0585]. With 6 or more producer threads the loop runs 5 to 40 percent slower than its quiet time, and when the producer and in-flight terms are within about 10 percent of each other the ring runs 4 to 23 percent below both; in E0585's bandwidth-grid kernel, whose producer loop takes 228 cycles per copy, a 2D ring with 8 producers and 4 stages of 4 KiB reads 73 bytes per cycle where the same kernel's 1D ring reads 125, which is open, while E0585's 1D ring kernel collapsed at that shape (see [B300 differences](#b300-sm_103a-differences)) [E0585].

A deep ring of 1D bulk copies delays one warp's 4-byte flag poll of the same SM, which takes 143.0 to 144.6 ns with no weights; the delay column below is the poll median minus that no-weights median, measured on GPU 0 of the 2xB200 box with each SM re-reading its own 384 KiB of L2-resident weights, where one SM means one SM's path with 4 SMs per die streaming and every SM means 146 SMs [E0615]. Keep about 48 to 64 KiB in flight per SM when every SM streams, in copies of 16 KiB or more [E0615]. [memory-hierarchy](memory-hierarchy.md) compares other load forms.

| scope | ring | bandwidth | delay | source |
|---|---|---|---|---|
| one SM | up to 96 KiB | 221.9-222.1 GB/s, 90 % of the best 247.1-247.2 GB/s, or 125.8 B/cy | poll under 10 ns | [E0615] |
| one SM | 128 KiB as eight 16-KiB copies | | 53.5-69 ns | [E0615] |
| one SM | 128 KiB as two 64-KiB copies | | 17.9-20.9 ns | [E0615] |
| every SM | three 16-KiB copies per SM | 19.08-19.10 TB/s | 21.6-23.1 ns | [E0615] |
| every SM | four 16-KiB copies per SM | 20.81-20.83 TB/s, 97.4-97.5 % of the best total measured, 21.37 TB/s | 45-48 ns | [E0615] |
| every SM | 128 KiB as two 64-KiB copies | 20.88-20.96 TB/s | 98-100 ns | [E0615] |
| every SM | 128 KiB as eight 16-KiB copies | 20.88-20.96 TB/s | 123-177 ns | [E0615] |
| every SM | 128 KiB as thirty-two 4-KiB copies | 20.88-20.96 TB/s | 189-193 ns | [E0615] |
| every SM | a single 64-KiB copy, path idles between copies | 15.16-15.20 TB/s | 19-22 ns | [E0615] |
| 16 producer threads per SM | 1-KiB copies, each thread issuing one every 520-527 cycles | 60.9-61.5 GB/s per SM | | [E0615] |
| every SM, collapsed ring | 128 or 192 copies of 1 KiB | 10.6-13.0 B/cy/SM | poll median varied per launch | [E0615] |
| every SM, collapsed ring | 48 copies of 4 KiB | 41-45 B/cy/SM | poll median varied per launch | [E0615] |

## Throughput ceilings

A chip bandwidth is measured with all SMs active over a common window, and a sum of per-SM rates is not the chip ceiling [E0589]; 1 TB/s is about 3.44 bytes per cycle per SM at 148 SMs and 1.965 GHz.

| path | per SM at 148 SMs | chip | knee |
|---|---|---|---|
| L2 to shared, every load form | 74.3 to 75.4 B/cy, with im2col and tile 68 to 69 and gather4 57.8 at 1 KB | span 18.1 to 19.9 TB/s; the per-SM sum 11.0 to 11.2 thousand B/cy, or 21.5 to 21.9 TB/s, and the re-measure 11.18 to 11.49 thousand B/cy | flat to 37 to 64 SMs, knee near 88 to 96 SMs |
| DRAM to shared | 24.6 to 27.4 B/cy, and 26.4 to 26.8 in long windows, for sequential streams through a 1 GiB buffer with translations warm; random access over many GiB was not measured with TMA [E0585] | span 6.2 to 7.4 TB/s; NCU's DRAM reads over whole synchronised kernels 7.43 to 7.57 TB/s [E0635] | knee near 40 to 64 SMs |
| stores, rewriting L2-resident lines | 29.7 to 30.0 B/cy | span 7.3 to 7.8 TB/s, per-SM sum 8.6 to 8.7 | 31.75 flat to 37 SMs and 31.5 at 74 |
| stores, streaming fresh lines into a DRAM-sized destination | 23.8 to 26.6 B/cy | span 5.7 to 6.3 TB/s, per-SM sum 6.9 to 7.7 | |
| reductions, L2-resident and DRAM-sized | 23.2 to 23.7 and 10.8 B/cy | span 5.9 to 6.0 TB/s and 2.76 TB/s, per-SM sums 6.7 to 6.9 and 3.1 | |
| one tile reduced by every SM | | the tile absorbs one update per 13 to 19 cycles chip-wide for tiles of 1 to 16 KB, u32 and f32 alike, with 37 to 148 SMs; the rate depends on placement, with two runs differing by up to 60 percent at 16 to 74 SMs, and there is no fitted law [E0585] | |
| prefetch acceptance | 64 to 106 B/cy | an apparent 19 to 26 TB/s, not throttled by DRAM | |
| DSMEM bulk and global-to-shared into a peer, measured on 112 SMs, not 148 | 18.4 to 20.0 and 84 to 89 B/cy | 3.4 to 4.2 TB/s and about 17 TB/s | |

The two chip columns are not the chip rate, because a per-SM sum overstates it when per-SM windows do not overlap and the span includes launch skew; the record's own span divided by its sum moves from 0.81 to 0.99 with ring length and CTAs per SM [E0585]. A grid-synchronised L2 run with an 18.5 MiB footprint at 148 CTAs reads 1.9 to 4.3 percent below E0585's summed ceiling, which used a footprint of up to 37 MiB, while the run's own span and per-SM sum agree to 0.04 percent [E0589]. TMA DRAM spans reach 7.41 TB/s, median 7.26 and range 6.96 to 7.41 [E0585]. NCU measured 7.43 to 7.57 TB/s of DRAM reads, averaged over whole kernels, when 70 or 72 SMs of a 148-CTA grid ran globaltimer-synchronised 2.5 ms bursts of 2D TMA copies beside an L2-resident LDG load [E0635]. That is above the 7.33 to 7.38 TB/s that plain loads read [E0348], but it is a lower bound on the rate inside the burst, and it counts the 256-byte lines that L2 promotion fetched, so it measures DRAM traffic, not payload [E0635].

The chip's L2-to-shared ceiling is fixed in bytes per L2 slice per L2-slice cycle, so it follows the L2 slice clock, not the SM clock [E0589]; [memory-hierarchy](memory-hierarchy.md) has the slice counts and power-cap evidence, and [clocks](clocks.md) the clock domains.

### Store and reduction write port

Writes from one SM to L2 leave through one 32 bytes per cycle port per SM, shared with plain stores, and [memory-hierarchy](memory-hierarchy.md) owns that port [E0462].

| write form | port cost | condition | source |
|---|---|---|---|
| store | 1 + the sum over rows of w cycles | w is the number of 32-B sectors per piece plus 1 for a piece that starts on a sector and ends inside a later one, and the out-of-bounds part costs 1 per 128 B | [E0585] |
| reduction | 5 cycles/128-B line | for a piece of at least 32 B, n + 1 | [E0585] |
| scatter4 ring | floor of 61.5 cy/op | | [E0585] |

wait_group.read 1 reaches the port from 2 KB with one producer, and an L1-bypassing load from the issuing SM sees the stored data once wait_group.read 0 returns, within one poll period of 300 cycles [E0585].

### L2 hints and promotion

A cache hint does not change the L2-hit latency, the DRAM latency or DRAM streaming. A global-to-shared evict-first hint demotes lines at put time, so 38 percent of a 37 MiB put stays resident with no pressure, and an L2-resident whole-chip loop drops from 17.3 to 11.0 TB/s. evict-last on either direction, and prefetched lines, keep 61 to 68 percent residency through 160 MiB of streaming against 7 to 16 percent without, but the survivors answer in about 630 cycles because they come from the home copy, and prefetched lines are never replicated near the requester, so a re-read gets 32 bytes per cycle per SM instead of 60. The map's L2 promotion sets fill size: NONE and 128 B both fill the 128-B line, 64 B fills only 64 B and cuts the chip's 32-B-row DRAM streaming from 5.18 to 3.17 TB/s, and 256 B fills 256 B and gains 13 percent [E0585].

**A whole-chip DRAM prefetch by 2D TMA copies of 16 or 32 bytes per 256-byte row loads the L2-to-SM path only with the bytes it lands in shared memory, but it fills L2 at the full 256 bytes per row [E0621, E0630, E0635, E0638].**

- **The L2-to-SM path carries only the 16 or 32 bytes per row that reach shared memory, a sixteenth or an eighth of the 7.53 TB/s that the stream draws from DRAM by span timing [E0630, E0635, E0638].** With 256-byte L2 promotion and a source larger than L2, NCU counted shared-memory, L2 and DRAM bytes at 1 to 16 to 16 for 16 bytes per row, 1 to 8 to 8 for 32 bytes, and 1 to 1.5 to 1 for dense 128-byte rows at a 33.3 percent L2 hit rate [E0635]. Without promotion the 16- and 32-byte copies read half the DRAM and L2 bytes [E0635]. Beside an L2-resident LDG load of 32 KiB per SM, the 16-byte stream cut LDG by about 2.3 percent on B200, from 16.3 to 15.9 TB/s, and by 1.4 percent on B300 [E0635, E0638]. Dense 128-byte rows cut LDG by about 24 percent on B200 and 21.3 percent on B300, and raised the 99th-percentile half round trip of a flag poll on a bulk L2 slice to 375.2 to 398.1 ns [E0630, E0635, E0638].
- **The prefetch still turns L2 over at the full 256 bytes per row, about 3.77 TB/s into each die's 59.0 MiB [U: inference from E0630 and E0533], so keep the ring in step with its consumer.** A ring that stays a fixed window ahead of its consumer, each side waiting for the other, kept most prefetched tiles in L2 at windows of up to 48 MiB per die when its TMA copies used evict_normal and the consumer's loads evict_first [E0635]. At 32 MiB per die the consumer found 92.13 to 92.97 percent of tiles still in L2, at a median probe of 291 to 293 cycles, and the runs took 2.43 to 2.44 ms, 37 percent less wall time than a free-running ring [E0635]. Free-running rings kept 0.0 percent and read 1.99 times the stream from DRAM, and evict_first on the TMA kept 0 to 6.6 percent [E0585, E0635]. Beside the 16-byte stream, LDG over a reused 16 MiB per die evict_last set read 65 to 69 percent less on B200 than LDG over 32 KiB per SM evict_last slices alone [E0630], and on B300 the 16 MiB set read 49 percent less than alone [E0638]; both records attribute this to TMA fills evicting the set.
- **Keep the unpaced 16-byte-row stream at most 8 tiles deep per SM [E0621, E0630].** At a depth of 16 with no LDG, the 99th-percentile one-way time of a retry poll on a bulk L2 slice rose to 443 ns in one run, against 245 ns at a depth of 8, while polls on light slices ([memory-hierarchy](memory-hierarchy.md)) stayed at 278 ns [E0630].

E0635's other counts behind these bullets, over both repeats on B200, are these [E0635].

| quantity | value |
|---|---|
| LDG's own L2 reads by NCU beside the 16-byte stream, the 58.7 GB total less the stream's 19.2 to 19.4 GB, against LDG alone | 39.2 to 39.5 GB against 40.4 GB |
| tiles the in-step ring kept in L2 at 48 MiB per die, without a hot set and beside a 16 MiB per die evict_last LDG set | 63.05 to 67.71 and 51.60 to 56.19 percent |
| the same at 56 and 64 MiB per die without a hot set, which the two repeats leave unsettled | 77.57 and 49.82 percent, and 63.02 and 38.58 percent |

## Descriptor cache and cold state

The descriptor cache has two levels. A level-1 miss with the map in level 2 costs +43 cycles, one poll quantum, for global maps: 43 in the main probe, 39, 53 or 62 on other B200 boards, and 62 at 1-cycle resolution on the B300 board, where 14.6 percent of samples read +86 [E0585, E0587 B300]. Level 1 holds exactly 8 entries, so 8 or fewer rotating maps hit and 9 or more miss every access; LRU-8 matched 14 of 16 SMs, FIFO-8 was wrong. Level 2 holds at least 62 maps, no full miss at 62, keyed by map address at 128-B granularity and no content dedup [E0585]. A fresh global map's first launch use costs its 128-B line latency: +215 or +258 cycles near L2, +559 to 645 far, +516 to 946 from DRAM; a __grid_constant__ map's first use costs +43, +86 on one probed map, and +47 plus or minus 23 in another track [E0585]. Nothing survives a kernel boundary: a global map is refetched each launch and a rewrite between launches is picked up, and no decay appears up to 5 times 10^7 idle cycles on either level [E0585, E0587 B300]. prefetch.tensormap costs 13 cycles and turns a later first load into a 353-cycle hit at every gap from 0 to 3200 cycles, against 611 or 955 without it. The front end is in order, so a miss in front delays every later queued copy by the full miss cost, while a miss last overlaps earlier copies; a 1 KiB tile with near-L2 data hits in 353 cycles wherever the map lives. Some SMs are lenient, per SM not per run: 16 of 148 on one B200 board and 12 to 14 per board on B300 differ from LRU-8, mechanism open [E0587 B300].

In E0637's grouped-GEMM TMA frontend on B200, which copies 32 tiles through 16 tensor maps and runs no MMA, map prefetch made the kernel slower [E0637]. A hand-scheduled SASS producer that rotates four UR operand blocks, [ninja-tricks](ninja-tricks.md) trick 24, issued copies 3.84 to 4.24 times faster than ptxas's loop, at 98.6 to 101.7 cycles per tile against 390.8 to 418.3, and the kernel took 36,712 to 37,062 cycles against 38,143 to 38,463 [E0637]. These comparisons do not isolate the rotation, because ptxas's loop also loaded each copy's group index from global memory for its map address and read the clock before each copy, and the unpatched ptxas build of trick 24's kernel never ran [E0637]. Adding trick 26's UTMACCTL.PF map prefetch with an explicit wait raised producer issue to 228.4 to 232.8 cycles per tile and the kernel to 39,250 to 39,430 cycles, slower than trick 24 alone and ptxas [E0637]. NCU's one run per arm timed the three kernels within 2.8 percent of each other, too close to show trick 24's gain or trick 26's loss [E0637]. Its second-pass median time from a tile's issue to its consumption was 24,410 to 24,449 cycles, against 26,043 to 26,295 with trick 24 alone [E0637]. A consumer that checks tiles one at a time sets that time [E0637], so the drop comes from the producer issuing later [U: inference]. NCU, run once per arm, put wait stalls at 8.42 percent with trick 24 against 11.11 with ptxas, and long-scoreboard stalls at 3.62 percent with both tricks against 4.58 [E0637]. Grouped-GEMM gains were not measured end to end.

**The first copy from a 32 MiB region that is not in the last-level TLB pays a page walk.** On B200 the first access to a 32 MiB-aligned region of a buffer just uploaded from the host costs +730 to 1290 cycles over a warm DRAM access to the same address, median +800 to 925, whether it is a TMA copy or an SM load. Afterwards any page of that region is warm for other SMs, in later launches too [E0585]. The last-level TLB is one per die, so on B200 and B300 an SM on the other die pays once more. That was measured with SM loads, and TMA was not tested across dies [E0656]. A 16-B touch 16 MiB away removes the cost and one 32 MiB away does not [E0585], and GB202 shows the same, at about +1000 cycles with the same bracket [E0602]. The region is the coverage of one TLB entry, and the cost is not special to uploads: with no host action at all it returns once other traffic has evicted the entries, on B200, B300 and RTX PRO 6000 [E0656]. A buffer that a kernel has just written does not pay [E0585], probably because the kernel's stores have left its entries in the TLB [U: inference]. Being the first TMA of a launch or of an SM adds nothing, and the first TMA of launch 0 costs 1.1 to 2.9 thousand cycles from cold code and data, not from TMA state [E0585]. The TLB levels, their reach and what random access over more than 64 GiB costs are on [memory-hierarchy](memory-hierarchy.md#tlb).

## Multicast performance

Multicast changes little for one copy; its latency is in the latency table above. With two stages, the throughput per receiving CTA equals a private copy at 4 KiB for 2 receivers, is 5 to 14 percent slower for 4 to 16, and at 16 KiB for 4 or more receivers is 20 percent slower because the producer waits for remote releases, at 36.5 against 45.5 bytes per cycle with a stage round trip of 896 against 714 cycles; it is 29 percent faster where the chip's L2 binds, at 99.6 against 77.4 bytes per cycle per CTA for 2 receivers and 64 KiB at 148 CTAs [E0585]. The L2 reads are 1/C of the delivered bytes by construction, though no counter run measured it, and private reads of the same tile by 4 to 8 CTAs already exceed the distinct-data ceiling at 13.8 to 14.1 thousand bytes per cycle, so the multicast margin there is 2 to 5 percent. Slices, each CTA multicasting 1/C of a tile, are slowest at 8 and 16 CTAs, at 21.9 and 13.8 bytes per cycle for 16 KiB. DSMEM stores into the receiving CTA cut its TMA ring by 33 to 41 percent through the shared write path, and a release-cluster arrive makes ptxas emit MEMBAR.ALL.CTA, MEMBAR.ALL.GPU, ERRBAR and CGAERRBAR before it, so a DSMEM ring runs at 8.0 instead of 19.9 bytes per cycle with a relaxed arrive [E0585].

A multicast poll loop pays a re-arm per round, not per copy. The issuer may not reuse a buffer until every receiver is done, each receiver arrives on an empty barrier in the issuer's shared memory, and that handshake is most of the cost: arming and issuing takes 99 to 124 cycles against 75 for one CTA's copy, and with eight CTAs a round costs 214 to 240 cycles an iteration over one CTA's bulk-copy poll loop for LOCK and DBUF from 16 B to 5 KiB, and 232 and 240 at 512 B [E0619]. For a pure poll use LOCK, one buffer, each receiver arming its own barrier and freeing it at the top of its next iteration: 680, 743 and 753 cycles for 2, 4 and 8 CTAs at 512 B and 946 at 8 CTAs and 5 KiB. DBUF uses two buffers, frees one right after the check, and costs as much or more except at 16 B with 4 or 8 CTAs. Do not use DBUF or DBUFS when the payload is read after the check, because their receivers free the buffer before the payload is read, so the issuer can copy into it again two iterations later while a slower receiver still reads it [E0619]. For a payload read after the check use LOCKF, which frees the buffer after the read, costs 339 cycles an iteration over LOCK at 512 B with 8 CTAs, and needs every reading lane to run the async-proxy fence and meet at a warp sync before one lane releases. LOCKF covers one reading warp per CTA, and several reading warps would need a named barrier, which was not measured. LOCK and DBUF re-arm with default-semantics arrives that ran without a failed wait but are not formally ordered by the memory model [E0619]. LOCKS uses a release-cluster arrive and an acquire-cluster wait and costs 241 to 268 cycles over LOCK, because MEMBAR.ALL.GPU precedes every remote arrive. A satisfied wait for a buffer freed more than an iteration earlier costs 126 to 127 cycles as a try_wait loop and 79 to 80 as a single try_wait, and eight CTAs that each poll with LDG avoid the handshake, at 478 cycles an iteration at 512 B [E0619].

Issue every multicast of a ring from one CTA rather than alternating the issuing CTA between stages [E0637]. In E0637's B200 clusters of 2 or 4 CTAs, a 4 KiB multicast issued from the CTA that also ran a DRAM prefetch had a median latency of 745 to 990 cycles with no LDG or four L2-hot LDG warps per SM, and 1,078 to 1,499 with eight [E0637]. Alternating the issuing CTA took 4.6 to 5.0 thousand cycles at the median and up to 5.7 thousand at the 99th percentile [E0637]. [clusters](clusters.md) covers cluster launches without `__cluster_dims__`.

## B300 (sm_103a) differences

One functional difference: descriptor bit w2[22], the 96-B swizzle, is honoured on B300 and ignored on B200. Everything else checked is identical: the driver's bytes, the SASS words, 203 of 204 descriptor field items, the address model, the fault codes and their precedence, the mbarrier word in 673 of 674 slots, the other differing in a poll count, the TMA-unit operand-read hazards and try_wait suspension to the cycle [E0587 B300]. The mbarrier.init value words are read late on B300 as on B200 [E0596]. E0587's read-at-issue result is unexplained, because E0596 also found both words read late on a resident line [E0596].

| w2[22] = 1, span 0, atomicity 0 | B300 | B200 |
|---|---|---|
| tile load, store or reduction, box row of at most 96 B | row pitch 96 B with the pad untouched, then the address XOR ((A>>7 and 1) << 4) | ignored: dense rows and no XOR |
| a box row wider than 96 B, span or atomicity nonzero, interleave 16 B, 16U6_ALIGN16B, or the W128 form | 715 | runs as the span says, or 715 for W128 |
| im2col wide form with span 0 | runs, one pixel per 96-B row with the same XOR | 715 |
| tile prefetch | runs | runs |
| complete_tx | data bytes | data bytes |

No driver enum produces the bit, and all four encoders on B300 reject swizzles 7 to 9; only a hand-written map or sm_103a ptxas with tensormap.replace.swizzle_mode 4 sets it [E0587 B300]. Set that way, it placed a 64-row tile of 96 non-uniform bytes per row exactly where the table's XOR puts it, with 0 of 6,144 bytes wrong, while an unswizzled map's output mismatched that layout in 3,072 of 6,144 [E0638]. It added no time per copy in a loop bound at about 340 cycles per copy, and its cost at full TMA bandwidth was not measured [E0638]. The 96-B swizzle was not run on B300 with gather4, scatter4, non-wide im2col, multicast, cta_group::2, 16U4_ALIGN16B, rank 4 or 5, or the NaN fill [E0587 B300].

| class | B300 against B200, same session, B200 cubins retargeted |
|---|---|
| SM-clocked quantities: issue costs, the engine ceiling of 125.5 to 126.6 B/cy, the engine-cost cells, the store port, the reduction rate, shared-to-shared, prefetch acceptance, producer loops, the read-latency laws, the descriptor cache and the fence modes | cycle-identical, 95 of 96 cells the same, 1 within spread |
| L2-bound chip rates at 148 SMs | 0.947 to 0.980 times per SM cycle, equal in bytes per second because the SM runs at 2032 MHz against an L2 slice clock of 1972.5 MHz |
| DRAM-bound rates and latencies | 0.937 to 0.989 times per SM cycle and equal in GB/s, with DRAM latencies within a poll of 3.4 percent in cycles |
| store, reduction and prefetch rings with 4 producers on 148 SMs | 1.9 to 3.0 percent faster per cycle, or 5.4 to 6.6 percent in GB/s, not a clock effect, mechanism not known |
| 1D collapse onset | it depends on the kernel, not only on the number of queued copies. In E0585's 1D ring on B200, 32 queued 4-KiB copies already collapsed: 8 producers by 4 stages gave 69 to 88 B/cy, 16 by 2 gave 57 to 68 and 4 by 8 gave 99 [E0585]. In E0585's bandwidth-grid kernel, whose producer loop takes 228 cycles per copy, the same 8 by 4 by 4 KiB held 124 B/cy on three B200 boards and partly collapsed to 109 to 115 on two B300 boards [E0587 B300]. So in that kernel B300 collapses earlier than B200, but neither chip has a single onset count, and the slower producer loop as the reason is an inference [U: inference] |
| level-1 descriptor miss | +86 instead of +43 in 14.6 percent of samples on the one B300 board, against 5.0 and 2.2 percent on two B200 boards, concentrated on SMs 142, 143, 146 and 147, with board versus architecture not separated |
| tile-load L2 latency over a 96-box grid | B300 minus B200 of −9 to −11.5 cycles median, inside B200's own board-to-board term with a 95th percentile of 59 cycles, so no B300 2D offset of 40 to 45 cycles |
| tensormap replace plus release plus acquire | one of two address-set levels on both GPUs, about 505 to 565 or 845 to 955 cycles/iteration |
| descriptor decay and lenient SMs | no decay to 5 times 10^7 cycles, and lenient SMs exist on B300 at 12 to 14 per board |
| an sm_103a rebuild of the same source | changes only control fields: tight-poll windows from −9 to +10 cycles, three loops 1 cycle/iteration slower, 3D tile issue 0.57 cy/op slower, and the 256-B store floor 0.5 cy/op slower |

## RTX PRO 6000 (sm_120a)

On sm_120a, use .shared::cta destinations. A global-to-shared copy into .shared::cluster compiles to a run-time rank check: the CTA's own rank runs native UTMALDG or UBLKCP.S.G, another CTA does a CALL.ABS.NOINC to a driver syscall, __cuda_syscall_cp_async_bulk with the tensor and unicast suffixes, and the cluster form costs about 106 cycles more per copy even for the own CTA; shared-to-shared is native [E0601, E0602].

Do not use multicast. .multicast::cluster lowers to a driver syscall, __cuda_syscall_cp_async_bulk_multicast for 1D and its tensor-2D-tile form, where sm_100a and sm_103a emit UBLKCP.S.G.MULTICAST and UTMALDG.2D.MULTICAST; a 2-CTA 4 KB multicast takes 252,963 to 266,290 cycles, about 600 times B200's 380 to 445, and a run-time mask of 1 can branch to a native unicast [E0401, E0601].

Own-CTA 1D bulk copies and 2D tensor loads of 1 to 64 KiB had 0 bad words, the 2D loads with no swizzle or a 32, 64 or 128-byte swizzle and with zero or NaN out-of-bounds fill, on a board whose edition E0639 did not record [E0639]. Own-CTA copies follow the functional model above in every sampled configuration with a shared window of at most 99 KiB, and ignore w2[22] [E0601]. A .shared::cluster probe launched without cluster dimensions failed with CUDA_ERROR_OUT_OF_MEMORY, and nothing shows that this is a Workstation Edition property [E0639]. The driver refuses some interleaved maps and the forced-fault im2col family is unverified; peer-CTA and multicast forms raise CUDA error 710 for the tested ATOM swizzles, packed types and two cluster probes, and for misaligned multicasts where B200 raises 716; an oversized multicast faults with 719 where B200 runs it, one peer TF32 load arrived unrounded, and the low 32 bits of the state arrive returns were not tested [E0601].

From L2, global-to-shared copies top out at 32 bytes per cycle per SM with up to 8 copies in flight, the GB202's per-SM rate for L2-resident data [E0602], not B200's 124.8 to 126.8 [E0585]. Two to four issuing warps with two copies each in flight, 32 to 64 KiB in all, reached 31.77 to 32.04 bytes per cycle per SM, while one warp with four or eight 4 KiB copies in flight reached 19.67 to 19.69 in 1D and 20.14 to 20.18 in 2D, board edition not recorded [E0639]. E0639 ran no ring with less than 32 KiB in flight from two or more warps [E0639]. 2D tiles move one row per cycle, so 16-byte rows give 16.00 to 16.01 bytes per cycle [E0602, E0639]. prefetch.L2 is legal: with a 20,000-cycle lead the next load matches the L2-hit repeat, going from 1179 to 761 cycles, and with no lead there is no resolved gain [E0602].

## Traps that hang or corrupt

| trap | what happens | source |
|---|---|---|
| arming a barrier from the descriptor's w16 | w16 uses floor(box/estride), the hardware moves ceil, so a 64-B row with a box dimension of 7 and element stride 2 gives w16 192 B while the copy moves 256 B and the barrier never completes; arm with the product of the ceils times the row bytes | [E0581] |
| a driver-accepted map with a hardware-only fault | 715 at the first load for the forms in the map section, and the context dies | [E0581] |
| a 1D size that is not a multiple of 16 B | the low 4 bits are dropped from the copy and the credit, so expect_tx(size) hangs, and a size of 2^20 or more is silently truncated | [E0583] |
| an expect_tx below the copy size | the phase can complete before all bytes land, because pieces are counted at 32-B global boundaries | [E0583] |
| shared alignment | every tensor mode needs a 128-B aligned shared address, else 716, and 700 if the shared start is at or after the window end; an extern __shared__ array placed after static __shared__ may be misaligned, so align it to 1024 B or align the pointer | [E0583] |
| innermost coordinate alignment | c0 times the element size not a multiple of 16 gives 715, in tile, im2col channel and gather4 column alike | [E0581] |
| the shared window | a box crossing ceil128(dynamic base plus dynamic size) gives 700, and nothing protects the low end, so a copy into shared address 0 runs | [E0583] |
| cluster operations without a cluster launch | DSMEM bulk copies, cluster reductions, st.async and red.async give 715 even in range, and a one-CTA cluster launch runs them | [E0583] |
| a multicast mask bit at or above the cluster size | 719 in a cluster launch and 700 without one | [E0583] |
| reading a live barrier with a plain load | stale while its line is among the 16 most recently touched, and a launch's first read shows the previous launch's words | [E0584, E0582] |
| a cross-mode im2col map | the corner word is re-read by the instruction mode, and an empty re-read W box gives 715 | [E0583] |
| tensormap.replace | a non-tf32 element type keeps the tf32 bit and faults, and global_stride ordinal 4 clobbers w7, which holds the high nibbles of strides 0 to 3 | [E0581] |
| ignore_oob, and the bulk-reduce semaphore | ptxas drops ignore_oob; a bulk reduce without a sem qualifier encodes sem 0, not STRONG.SYS, and the silicon difference is unknown | [E0582] |
| red.async.release with any op | ptxas accepts it and emits the ADD word, so it always adds | [E0582] |
| a scatter4 tensor reduction | accepted although not in the PTX grammar, and it compiles to the scatter4 store, so silicon stores without reducing | [E0582] |
| TF32 and FTZ maps | tf32 rounding applies on loads only, not stores or reductions; the flush applies in reductions only, not loads | [E0583] |
| an f64 tensor reduction | it runs although absent from the PTX table, and it propagates NaN payloads, unlike f16, bf16 and f32 | [E0583] |
| fence.mbarrier_init.release.cluster | it compiles to nothing, so do not rely on it to order a barrier's initialisation | [E0582] |
| an mbarrier with a bad word | over-arrival, a transaction count out of range and a set error bit all give 719 or a hang nondeterministically, and an arrive while pending is 0 counts as over-arrival | [E0584, E0582] |
| an unwaited overwrite of the mbarrier.init value pair | with one CTA per SM, an overwrite at d up to 3 changes the stored word. One B300 fuzz kernel with an unwaited overwrite at stall 1 hung deterministically, and a wrong barrier count is the inferred reason, not an observed one [E0596] | [E0596] |
| a full warp issuing a TMA load or reduction | ptxas's operand-free loop issues one copy per active thread, so a warp issuing a bulk DSMEM copy issued 32 copies and over-ran the receiving barrier's byte count; the other loads and reductions have the same loop but were not run | [E0606, E0582] |
| a tensor store at the right edge of dimension 0 | the last partial 16-B chunk of the row is written whole past globalDim 0, which corrupts neighbouring data | [E0583] |
| an mbarrier.init count outside 1 to 2^20 minus 1 | an immediate is rejected, but a register value wraps silently to a wrong count | [E0582] |
| more than 8 maps live per SM | each level-1 miss costs 39 to 62 cycles by board, and a miss in front blocks every later queued copy | [E0585] |
| a deep ring of small copies | about 27 or more queued byte-bound operations per SM from 7 or more producers collapse the engine to 10 to 90 B/cy erratically, and the same launch differs by up to 3.5 times | [E0585] |

## Not known

- What the never-emitted encodings do on silicon, and whether a bulk reduction with sem 0 differs from STRONG.SYS.
- The cta_group::2 im2col forms, cta_group::2 with odd cluster sizes, and cache-hint im2col forms, which compile but were never run.
- Whether the shared window end is the dynamic size rounded to 128 B or the allocation granule, the window rules for a peer-CTA destination and im2col, and the hand-made-map rules beyond the listed faults.
- The exact credit-piece law of 1D copies, because the subset-sum condition is only necessary.
- The collapse mechanism and the mechanism of the multicast size term.
- An address-to-L2-slice classifier, which would turn the -37 to +27-cycle placement band into a prediction [E0585].
- The mbarrier word cache on sm_103a with more than one CTA per SM, cluster or multicast arrives, and above 32 live barriers per SM.
- Whether the per-thread mbarrier.init lowering follows the same late-read rule as the single-thread form [E0596].
- TMA against the TLB levels on B300; the 96-B swizzle with gather4, scatter4, non-wide im2col, multicast, cta_group::2, the packed types, ranks 4 to 5 and the NaN fill; what sets the 1D collapse onset in each kernel, and why B300 collapses earlier than B200 in the bandwidth-grid kernel; and the mechanism of the B300 write-side gain.
- On sm_120a, the descriptor cache, the mbarrier word, the try_wait suspension and the TMA unit's operand-read timing.
