---
updated: 2026-12-17
sources: uarch-wiki/tma.md, uarch-wiki/ninja-tricks.md
---
# TMA: the asynchronous copy engine (B200, B300, GB202)

Owns TMA, bulk copies and the mbarrier. Neighbours: [clusters](clusters.md), [memory-hierarchy](memory-hierarchy.md), [ordering-and-atomics](ordering-and-atomics.md).

- Chips: no chip named = B200 (B300 functionally identical except the 96-B swizzle, SM-clocked costs cycle-identical [E0587 B300]). GB202 (sm_120a) is a different TMA product: only its own section applies, and its descriptor cache, mbarrier word, try_wait suspension and operand-read timing are not known. Cycles: B200 SM cycles at 1956-1965 MHz unless stated [E0585].

## Hazards

Faults kill the context, checked as 715 (illegal instruction), then 716 (misaligned), then 700 (illegal address) or 719 (launch failed); B300 same [E0583, E0587 B300].
- !! Full warp issuing a TMA load or reduction (UTMALDG, UBLKCP.S.G, UBLKCP.S.S, UTMAREDG, UBLKRED.G.S, UBLKRED.S.S): ptxas's ELECT loop compares no operands → one copy per active lane [E0582]. A warp's UBLKCP.S.S issued 32 [E0606]; the other forms are inferred from the same loop [U: inference]. Stores and prefetches compile to one instruction, no loop [E0582]. Guard inside the asm block (elect.sync or lane-0 test); a C-level if keeps the loop [E0606].
- !! expect_tx from map w16 (floor(box/estride), hardware moves ceil: 64-B row, box 7, estride 2 → w16 192 B, copy 256 B, never completes) [E0581]. expect_tx below the copy size can complete early [E0583]. Use T29.
- !! 1D bulk size: low 4 bits dropped from copy and credit → expect_tx(size) hangs unless size is a multiple of 16; bits ≥ 20 ignored [E0583].
- !! Tensor-mode shared address not 128-B aligned → 716 (extern __shared__ after static __shared__: align to 1024 B). c0 × element size not a multiple of 16 → 715. Accessed byte ≥ ceil128(dynamic base + dynamic size) → 700 (loads count fill); shared address 0 is not protected [E0581, E0583].
- !! Driver-accepted maps B200 faults 715 at first load: globalDim 2^31 to 2^32, and packed 16U4/16U6, interleave and wide-load swizzle combinations (More) [E0581, E0583].
- !! DSMEM bulk, cluster reductions, st.async, red.async without a cluster launch → 715 (one-CTA cluster launch runs them). Multicast mask bit ≥ cluster size → 719 in a cluster launch. Unicast .cta_group::2 with mbarrier outside the destination's pair → 715 [E0583].
- !! TMA-unit operand UR rewritten before its read SB releases: under back-pressure [URa..] and URc are read at acceptance, 57 to 435 cy after issue → op uses the new value. Wait the read SB; no static stall replaces it [E0584].
- !! SYNCS.EXCH.64 (mbarrier.init) reads both value words late, idle too (B200, B300, GB202): unwaited overwrite at d ≤ 3 changes the word (8 CTAs/SM: a few up to d = 8); a wait at stall 1 did not protect. Wait its read SB [E0596].
- !! R2UR result read 3 cy later was stale; a SB wait must issue ≥ 2 cy after the row that sets it [E0584].
- !! s→g source overwritten before wait_group.read 0 → corrupt suffix; read the global result only after wait_group 0 [E0584].
- !! Store or reduction at dim-0 right edge is bounded per 16-B chunk → last partial chunk written whole past globalDim[0] [E0583].
- !! Plain load of a live mbarrier is stale while its 16-B line is among the 16 most recently touched; a launch's first read shows the previous launch's words (one CTA/SM) [E0584, E0587 B300].
- !! Over-arrival (incl. arrive while PEND is 0), TX outside -(2^20 minus 1)..2^20 minus 1 or ERR set → 719 or hang, nondeterministic. A register init count outside 1..2^20 minus 1 wraps silently. fence.mbarrier_init.release.cluster compiles to nothing [E0582].
- !! Generic stores read by the async proxy: fence.proxy.async.shared::cta by the writers before the handover barrier [U] (not observably needed in 114 paired steps; PTX requires it) [E0584]. Kernel-written map: release by writer, acquire by issuer [U]; stale map never measured.
- !! tensormap.replace: non-tf32 type keeps w2[16] → 715 on non-f32; global_stride ordinal 4 overwrites w7 [E0581].
- !! red.async.release with any op always adds; a scatter4 tensor reduction only stores [E0582]. TF32 rounding on loads only; FTZ flush in reductions only [E0583].
- !! w2[22] (96-B swizzle) on B200 is ignored → dense rows, XOR consumer reads wrong data [E0587 B300].
- !! Multicast poll with DBUF or DBUFS and payload read after the check: buffer freed before the read, so the issuer can refill it while a slow receiver reads. Use LOCKF [E0619].
More: im2col corner re-read, overlapping strides, ignore_oob, per-mode 715 lists, overrun 700 vs 719 → [uarch-wiki](../../uarch-wiki/tma.md#traps-that-hang-or-corrupt), [faults](../../uarch-wiki/tma.md#faults-and-error-codes)

## Forms and encoding [E0582]

| PTX | SASS |
|---|---|
| cp.async.bulk g→s, s→g, s→s | UBLKCP.S.G [MULTICAST]; .G.S[.DST_G_BYTE_MASK]; .S.S |
| cp.reduce.async.bulk | UBLKRED.G.S, .S.S |
| tensor load (tile, im2col, ::w, ::w::128, gather4) | UTMALDG.nD [IM2COL, W, W128, GATHER4] [MULTICAST] [2CTA] |
| tensor store, reduce | UTMASTG.ND, UTMAREDG.ND.OP |
| commit_group; wait_group.read N; wait_group N | UTMACMDFLUSH; DEPBAR.LE SB0 min(N,63); + CCTL.IVALL |

- Loads and s→s complete on mbarrier tx credit; writes to global on the bulk group (SB0).
- sm_103a words byte-identical to sm_100a. Bit 91 = 1 on every TMA and bulk opcode except UTMACCTL. Control: stall 105..108, no-yield 109, write SB 110..112, read SB 113..115, wait mask 116..121, reuse 122..125. URb 24..31, URa 32..39, URd 40..47 (desc_en, bit 76), URc 64..71.
- Illegal control keys: (stall, no-yield) = (0, set) or (12 to 15, set); reuse ≠ 0 with stall 0; reuse 6 or 7. ptxas writes reuse 0, arms a read SB (mostly SB0) on every TMA row, never a write SB.
- UTMALDG 0x5b4 2-UR, 0x3b4 3-UR: 75 MULTICAST (3-UR form only; 2-UR MULTICAST is never emitted, behaviour open), 79..81 rank minus 1, 82..84 mode 0 tile 1 IM2COL 2 W128 3 W 4 GATHER4, 85 2CTA. URa+0 dest shared, URa+1 mbarrier, both (SR_CgaCtaId << 24) + offset; URa+2.. coords innermost first; URb+0:1 map address (__grid_constant__: c[0x0][0x348] + param offset [E0586]); URc[31:16] ctaMask.
- UTMASTG 0x3b5: URa+0 shared source, URa+1..n coords, URb map. UBLKCP 0x3ba, dir 73..74 (1 .S.G 2 .G.S 3 .S.S): .S.G URa+0 dest, URa+1 mbarrier, URb+0:1 source, URc size>>4; .G.S URa+0:1 dest, URb+0 source.
More: prefetch forms, UTMAREDG, UBLKRED, SYNCS and STAS fields, im2colInfo, rejected PTX, never-emitted encodings → [uarch-wiki](../../uarch-wiki/tma.md#instruction-forms-and-encodings)

## Tensor map and address model [E0581, E0583]

~~~
n_0 = B_0; n_i = ceil(B_i / e_i), i >= 1  # dim-0 estride ignored
x_0 = c_0 + k_0, x_i = c_i + k_i*e_i; in bounds iff 0 <= x_i < globalDim_i
row = k_1 + n_1*(k_2 + n_2*(...)); R = B_0*s; P = R unswizzled, else span
shared = swizzle(S + row*P + k_0*s + byte)
complete_tx = product(n_i) * R  # incl. OOB fill, excl. row padding
~~~
(tile, non-interleaved, non-packed). Swizzle uses absolute shared address bits; a row narrower than the span takes the whole span.

| swizzle | physical address | period |
|---|---|---|
| 32B, 64B, 128B | A XOR ((A>>7 and m) << 4), m = 1, 3, 7 | 256, 512, 1024 |
| 128B_ATOM_32B | A XOR ((A>>7 and 3) << 5): bits 7-8, not 8-9 per PTX picture | 512 |
| 128B_ATOM_64B (loads 715) | A XOR ((A>>7 and 1) << 6): bit 7, not 9 | 256 |

- Load OOB up to ±2^31 never faults. 1D credit arrives in pieces cut at 32-B global boundaries.
- Multicast: ctaMask bit i = %cluster_ctarank i; each set CTA gets bytes at the CTA-relative offset and (cta_group::1) credits its own barrier; issuer need not be in mask. cta_group::2: d signals barrier (d and not 1) or (rank(mbar) and 1).
- Reductions (else 715): u32 all eight; s32, u64 add, min, max, and, or, xor; s64 min, max; f16, bf16 add, min, max; f32, f64 add; u8, u16, packed none.
More: the 128-B map's field table, driver rules, FLIP_8B, TF32, packed, im2col, gather4 → [uarch-wiki](../../uarch-wiki/tma.md#the-128-byte-tensor-map), [address](../../uarch-wiki/tma.md#address-model-which-global-bytes-land-where)

## mbarrier, completion and fences [E0582, E0584]

Word: 63 PHASE; 62..43 PEND = (2^20 minus pending) mod 2^20; 42 ERR; 41..21 TX (completed minus expected bytes); 20..1 EXP; 0 V1. expect_tx subtracts from TX, TMA bytes add; phase completes when PEND = TX = 0 → PHASE toggles, PEND ← EXP.
- Load bytes visible to shared loads right after a successful try_wait, no fence [E0584]; also for two concurrent 1D bulk copies on one shared mbarrier or one each: 0 bad words in 2,400 trials at 1024, 4096 and 16384 B vs 1,920 to 17,912 without the wait [E0627]. Across GPUs → [multi-gpu](multi-gpu.md): on NVSwitch4 a TMA load from a multicast address faults 700, stores and reductions succeed, and in every type tested reductions round to nearest even without flushing subnormals, unlike SHARP's truncation, though 2D ones were read back on GPU 0's copy only [E0623, E0628]; over NVLink5 a 64 KiB P2P TMA store needs wait_group 0 and fence.release.sys or red.release.sys before its signal [E0624, E0629]; atomicity of stores above 128 B is open [E0624]. Modifying a global tensor map without fence.proxy.tensormap::generic.release.gpu and .acquire.gpu serves stale descriptor data [E0627]. s→g source released at wait_group.read 0, 43 + bytes/32 cy after the last store's issue. Completion ≠ issue order; a descriptor miss blocks copies behind it [E0585].
- B200 TMA store read by another CTA: wait for the store (wait_group.read 0 or wait_group 0) before the signal. Under 20.7 to 24.0 TB/s TMA + L2 load, waited arms, fence or not, tore 0 of 768,000 forward-scan [E0633] and 768,000 tail-first trials at 128 B, 16 KiB and 64 KiB in 4 placements [E0645]. Unwaited, tail-first reads tore 98 to 100 % at 64 KiB (all 4) and 25 to 49 % at 16 KiB (3), there only in the tail read → wait needed [E0645]; E0633's own tail-first probe tore 0 of 12,000 at 16 KiB, cause of the gap unknown [E0633, E0645]; no control tore at 128 B or at 16 KiB cross-die with the destination on the producer's die → not shown [E0645]. Cross-die 64 KiB one-way median, incl. the consumer's 64 KiB read: 8,080 to 8,160 ns with the destination on the consumer's die vs 11,408 to 11,472 on the producer's [E0633].
- Issue cy (steady) and latency: arrive 5.5 (6.0), read 7, result write 26; arrive.expect_tx, expect_tx 7.31 (8.0), read 8; init 5.75, write 29, read 10; try_wait (complete) 7.31 (8.0), predicate 34.
- Arrives cap near 0.5/cy per SM. Wake 57 cy after the completing arrive. Failing try_wait: 42 cy if another lane of the calling warp can run, else ~7,764 cy (~4 µs). A hint is not a reliable bound: with the other lanes blocked at BSYNC, CUTLASS's 10^7 ns hint stalled up to 2.06 million cy (~1 ms) [E0607].
- Speculative `2,048`-byte multicast TMA polling: route retries to a separate `trash_mbar` with `1+8` strided `LDS.32` hit checks (`9.5` to `16.0` µs/token faster than `4xLDS.128`) plus one `mbarrier.arrive.relaxed.cluster` (`237.8` µs `L2`-hot chain latency vs `287.3` µs `LDG+STAS`, `0` / `64` ns skew), or use signed 21-bit `TX` (`192`-probe cap + one `expect_tx(n_sent * 2048)` on hit); on full-chip HBM decode with `148`-SM `2D TMA` prefetch, TMA engine sharing costs `10` µs/token (`353.6` vs `343.1` µs/token), and `4` concurrent multicast pollers per `cl4` cluster corrupt without retry pacing (`cl2` / single-poller `cl4` bit-exact) [U]. !! The `trash_mbar` form is an untested race: 9 of 512 words do not show the issuer's copy landed [E0583], and at 2 KB receivers completed after the issuer in 14 of 30 idle reps [E0585]. Let the partner wait on the mbarrier the copy credits: its own in cg1; in cg2 a pair credits one, by mbarrier parity, and waiting on the other hangs [E0583].
- Drop `, 0x100000` hints and blocking `SYNCS.PHASECHK.TRANS64` sleeps on hot persistent rings (`65`+ barriers/step) in favour of `TRYWAIT` spin (`0.8` to `2.5` µs/token saved) [U].
- Fences, isolated: proxy.async.shared::cta 7 cy; cluster form 145 (MEMBAR.ALL.GPU 144 there, but 179 to 206 bare in a release, unexplained: budget the higher); .global 4; tensormap release 263, acquire 9 (replace cost: T26).
More: init words, SASS spellings, hinted waits, ping-pong, inter-CTA store trials → [uarch-wiki](../../uarch-wiki/tma.md#the-mbarrier), [costs](../../uarch-wiki/tma.md#mbarrier-costs-waits-and-fences), [visibility](../../uarch-wiki/tma.md#completion-bulk-groups-and-visibility)

## Operand reads and the scoreboard law [E0584]

- Idle unit: every tested TMA-unit operand read at issue; 3D to 5D, im2col, gather4, .2CTA, shared-to-shared and UBLKPF untested [E0584]. Under back-pressure TMA-unit rows read [URa..] and URc at acceptance, [URb..] at issue; an overwrite changes the op iff writer_issue + 13 < release. ptxas's read SB is necessary and sufficient. SYNCS.ARRIVE, PHASECHK read at issue (d = 1 safe). ptxas keeps ≥ 2 stall cycles after the last fixed-latency UR writer.
- Read-SB release cy, idle; 4, 8, 15 loading warps: UTMALDG.nD 9; 141, 257, 382. UTMASTG 9; 143, 266, 394. UBLKCP.S.G 10; 57-171, 185-295, 313-426.
More: per-form deferred operands, other forms → [uarch-wiki](../../uarch-wiki/tma.md#operand-reads-and-the-scoreboard-law)

## Latency [E0585]

Single op, idle SM, warm L2, issue to SM-side completion.

| op | cy |
|---|---|
| g→s 1D bulk | 339 + b/123.0, floor 319; 4 KB 366, 64 KB 883 (413 at 4 KB if global and shared starts differ by 16 mod 32 B) |
| tile load | 271 + 1.009 E + 2.68 min(rows, 17), E engine cost |
| g→s from DRAM | min 601 (16 to 512 B), 742 (4 KB); median 1066 + b/117 for b ≥ 6 KB; translation-warm (bulk in touched pages of a 1 GiB buffer, tiles in a 64 MiB buffer) |
| s→g 1D; tensor store | 41 to 43 + b/32; 40 + min(4, w0) + sum of rows' w (w = bytes/32, aligned rows ≥ 32 B), first in a launch +226 to 266 |
| reductions | 1D 47 + b/25.6, tensor 54 + b/25.6 |
| s→s own CTA | max(178, 164 + b/21.39); DSMEM peer + 2 to 35 |

More: placement band, OOB tiles, multicast skew, far-partition hits, prefetch → [uarch-wiki](../../uarch-wiki/tma.md#latency-laws)

## Engine, issue cost and rings [E0585]

E = max(S + fill, B) cy per tile op per SM. S: each row's in-bounds bytes cut at 128-B lines, 1 cy per non-empty part of {head to 32-B boundary, aligned body, tail}; rows never merge → aligned rows ≤ 128 B one row/cy (16, 32, 64, 96 B/cy). fill 1 cy per 128 B OOB per row. B: the row's shared bytes at 126.8 B/cy if its global start ≡ the dense pre-swizzle shared start mod 32 B, else at 63.4 B/cy.
- One thread: UBLKCP.S.G 8.53 cy, UTMALDG 8 back-to-back; byte acceptance max(c, b/R), R = 128 B/cy loads, 32 stores, 25.6 reductions; arrive.expect_tx + copy 15.3 cy/pair to 2 KB. ptxas: 69 cy per 2D tensor copy. Producer-loop floor ≈ stall fields + TRYWAIT ~32 to 34 + read-SB release ~10.
- Rate/SM = min(P × C × b / loop, P × C × S × b / (latency + wake), b/E, ~117 B/cy DRAM, chip ceiling / SMs), P producers in each of C CTAs, S stages. Per SM: L2 loads 124.8 to 126.8 B/cy; DRAM loads 96 to 117; stores 32.0 from 2 KB at wait_group.read depth ≥ 1 (depth 0: 43 + b/32 cy/op); reductions 25.6; DSMEM ring 20.0 to 18.4 (cluster 2 to 16).
- Collapse: ≥ ~27 byte-bound ops queued per SM from ≥ 7 polling producers → erratic 10 to 90 B/cy; ≤ ~24 queued stable; row-bound tiles never collapse.
More: op rate, queue depth, DRAM ring latency, gather4 and peer ceilings, flag-poll table → [uarch-wiki](../../uarch-wiki/tma.md#engine-cost-issue-cost-and-rings)

## Chip ceilings, write port, L2 hints (B200, 148 SMs) [E0585]

| path | per SM | chip span |
|---|---|---|
| L2 → shared | 74.3 to 75.4 B/cy, knee 88 to 96 SMs | 18.1 to 19.9 TB/s |
| DRAM → shared, sequential, translations warm | 24.6 to 27.4 B/cy | 6.2 to 7.4 TB/s |
| L2-resident stores; reductions | 29.7 to 30.0; 23.2 to 23.7 B/cy | 7.3 to 7.8; 5.9 to 6.0 TB/s |

- A per-SM sum is not the chip ceiling [E0589]. One 32 B/cy write port per SM, shared with plain stores [E0462]. evict-first g→s demotes at put (38 % of a 37 MiB put stays resident; L2-resident chip loop 17.3 → 11.0 TB/s): keep it off reused data and TMA weight prefetches meant to stay in L2 [E0585]. L2 promotion 64 B cuts 32-B-row DRAM streaming 5.18 → 3.17 TB/s.
- DRAM prefetch by 2D TMA of 16 or 32 B per 256-B row: the L2→SM path carries only the 16 or 32 B landed per row, not the 7.53 TB/s DRAM stream; NCU SMEM, L2, DRAM bytes 1 to 16 to 16 and 1 to 8 to 8 with 256-B L2 promotion, half the DRAM and L2 bytes without [E0630, E0635]. Beside 32 KiB/SM L2-resident LDG, 16-B rows cut LDG ~2.3 % on B200 and 1.4 % on B300, dense 128-B rows ~24 % and 21.3 % [E0630, E0635, E0638].
- L2 still fills at the full 256 B/row, ~3.77 TB/s per 59.0 MiB die [U: inference] → keep the ring a fixed window ahead of its consumer, each waiting on the other, with TMA evict_normal and consumer LDG evict_first: at 32 MiB/die 92.13 to 92.97 % of tiles stayed in L2 and the run took 37 % less wall time than free-running, which kept 0.0 %; TMA evict_first kept 0 to 6.6 %; most tiles stayed up to 48 MiB/die, 56 and 64 MiB/die not settled [E0585, E0635]. A reused 16 MiB/die evict_last LDG set beside the 16-B stream read 65 to 69 % less on B200 than 32 KiB/SM slices alone [E0630], 49 % less than alone on B300 [E0638]; both records blame TMA fills evicting it.
- Unpaced 16-B-row stream ≤ 8 tiles deep per SM: depth 16 raised bulk-slice poll p99 to 443 vs 245 ns at depth 8, one run [E0621, E0630].
More: DRAM-sized writes, DSMEM, prefetch, evict-last, the prefetch's byte counts and ring survival by window → [uarch-wiki](../../uarch-wiki/tma.md#throughput-ceilings), [hints](../../uarch-wiki/tma.md#l2-hints-and-promotion)

## Descriptor cache and cold state [E0585]

- Level 1 exactly 8 entries, LRU-8: ≥ 9 rotating maps miss every access, +43 cy for global maps. Level 2 ≥ 62 maps keyed by 128-B address. Nothing survives a kernel boundary.
- Fresh global map's first use per launch +215 or +258 near L2, +516 to 946 from DRAM; prefetch.tensormap (13 cy) makes it a 353-cy hit. In-order front end: a miss in front delays every later queued copy.
- The first access to a 32 MiB region that is not in the die's last-level TLB pays a page walk, once per die (shown with SM loads; TMA untested across dies): +730 to 1290 cy on B200 for a buffer just uploaded from the host [E0585]. It is not special to uploads: with no host action it returns once other traffic evicts the entries, on B200, B300 and RTX PRO 6000 [E0656]; a buffer a kernel has just written does not pay [E0585]. Random reads over more than 64 GiB miss the L2 TLB → [TLB levels](../../uarch-wiki/memory-hierarchy.md#tlb) [E0656].
More: B300 +86 misses, lenient SMs, granule warm-up → [uarch-wiki](../../uarch-wiki/tma.md#descriptor-cache-and-cold-state)

## Multicast performance

- Two-stage ring: 2 receivers at 4 KiB = private copy; when it pays, T30. DSMEM stores into a receiving CTA cut its TMA ring 33 to 41 percent [E0585].
- Poll loop [E0619]: LOCK (one buffer, each receiver frees it at the top of its next iteration) 680, 743, 753 cy for 2, 4, 8 CTAs at 512 B. LOCKF (payload read after the check; free after the read: every reading lane fences async proxy and meets at a warp sync, then one lane releases) +339 at 512 B with 8 CTAs. LOCKF covers one reading warp per CTA; several reading warps need a named barrier before the release, which was not measured [E0619]. LOCKS (release/acquire-cluster) +241 to 268. LOCK re-arms are not formally ordered.
- Issue every multicast of a ring from one CTA: in clusters of 2 or 4, a 4 KiB multicast from the CTA that also ran a DRAM prefetch took a median 745 to 990 cy with no LDG or 4 L2-hot LDG warps/SM, 1,078 to 1,499 with 8, vs a median 4.6 to 5.0k cy and p99 up to 5.7k when the issuing CTA alternates between stages [E0637]. Cluster launch without `__cluster_dims__` → [clusters](clusters.md). Grouped-GEMM frontend: T26.
More: 4 to 16 receivers, slices, DBUF, LDG polling → [uarch-wiki](../../uarch-wiki/tma.md#multicast-performance)

## B300 and GB202 [E0587 B300]

- B300: only functional difference w2[22], the 96-B swizzle → T32: exact, 0 of 6,144 bytes wrong vs 3,072 of 6,144 for the unswizzled control; no added time per copy, cost at full TMA bandwidth not measured [E0638]. L2-bound chip rates equal in bytes/s (0.947 to 0.980 × per SM cycle). 1D collapse onset depends on the kernel: 32 queued 4-KiB copies collapse on B200 in E0585's 1D ring (69 to 88 B/cy), and in its bandwidth-grid kernel on B300 only (109 to 115 vs 124 B/cy) [E0585, E0587].
- GB202: use .shared::cta destinations: .shared::cluster adds a rank check, a syscall for other ranks, and ~106 cy per copy even for the own CTA [E0601, E0602]. No multicast (syscall, 252,963 to 266,290 cy, ~600× B200) [E0401, E0601]. E0639, board edition not recorded: from L2, 2 to 4 issuing warps with 32 to 64 KiB in flight reach 31.77 to 32.04 B/cy, 1 warp with 4 or 8 copies of 4 KiB 19.67 to 19.69 (1D) or 20.14 to 20.18 (2D); less in flight from ≥ 2 warps not run [E0639]. Own-CTA 1D and 2D loads of 1 to 64 KiB had 0 bad words [E0639]; a .shared::cluster probe without cluster dimensions failed with CUDA_ERROR_OUT_OF_MEMORY, not shown to be a Workstation Edition property [E0639].
More: B300 deltas, GB202 faults, swizzles checked, row law → [uarch-wiki](../../uarch-wiki/tma.md#b300-sm_103a-differences), [GB202](../../uarch-wiki/tma.md#rtx-pro-6000-sm_120a)

## Tricks

### T24. Rotate four UR operand blocks with private read scoreboards
(B200, B300; needs SASS)
- How: block k's TMA row sets read SB(k+1); rows rewriting block k wait that SB only [U: inference]. Never SB0, the bulk-group counter that `DEPBAR.LE SB0` waits on; pin every span, as KernelScope's scheduler shares SBs and can pick SB0 [E0585]. Wait ≥ 2 cy after the setting row [E0584]. R2UR 12 cy before the TMA row (12 fed a USTGR [E0461-ustgr-feeds]), UIADD3 8 (T6 [E0573]) [U: inference]. PTX: `@p` inside asm drops the ELECT loop (DSMEM bulk only confirmed) [E0606].
- Payoff: small copies (256 B stores, up to 1 KB loads) 11 cy/op vs 15 to 21 for most classes with shared SBs [E0585].
- Limits: bigger copies byte-bound (4 KB load 32 cy/op, store 128). 44/k measured at k = 4 only; B300 by cycle-identical issue [E0585, E0587]. try_wait per stage floors a loop at ~32 to 34 cy + release.

### T25. Copy a box of contiguous narrow rows as one 1-D bulk copy
(B200, B300)
- How: rows contiguous (2-D: box0 = globalDim0, stride[0] = globalDim0 × s, dim-1 element stride 1), unswizzled in shared at pitch R → one cp.async.bulk of box1 × R bytes, expect_tx that count. Box wholly in bounds, no conversion or padding (no OOB fill, TF32 rounding) [E0583]. Keep global ≡ shared mod 32 B [E0585].
- Payoff, 4 KB box: 16, 32, 64-B rows 561, 437, 385 cy vs 1-D copy 366 [E0585]; ring gain not measured.
- Limits: swizzled narrow rows can't fold [E0583]. At 148 SMs the L2 ceiling should bind first for rows ≥ 96 B [U: inference]. Not for swizzled MMA operands. Row gathers: gather4 runs 3.7 to 3.8 times faster than four one-row loads [E0585].

### T26. Keep ≤ 8 live tensor maps per SM, prefetch the next tile's maps, issue a missing map last
(B200, B300)
- How: grouped GEMM: one precomputed map per group in a 128-B-aligned global slot, written by host or an earlier kernel, so no in-kernel fence (replace + fences 497 to 853 cy) [E0584, E0585]. prefetch.tensormap the next tile's maps one tile ahead. ≤ 8 live maps per SM, about three groups × two maps + epilogue [U: inference]. Issue the copy whose map may miss last in its stage. Point identical maps at one address.
- Payoff: a prefetched first load is a 353-cy hit at gaps of 0 to 3200 cy vs 611 or 955 without [E0585]. In E0637's 16-map grouped-GEMM TMA frontend without MMA, T24 alone cut producer issue 3.84 to 4.24× and the kernel to 36,712 to 37,062 cy, but ptxas's loop also did a global group-index load and a clock read per copy, so the rotation is not isolated; adding UTMACCTL.PF with its wait slowed the kernel to 39,250 to 39,430 cy, above ptxas's 38,143 to 38,463 [E0637]. NCU, one run per arm: the three kernels within 2.8 % of each other → neither change shown [E0637].
- Limits: B300: 14.6 % of descriptor-cache level-1 misses cost +86 cy instead of +43, and 12 to 14 SMs per board depart from LRU-8 [E0587]. Grouped-GEMM gains not measured end to end.

### T27. Hold 48 to 64 KiB of TMA weight stream in flight per SM when the same SM polls a flag
(B200, B300 note)
- How: copies ≥ 16 KiB, one CTA per SM, several producer threads or a tight loop (a compiled loop issued every 520 to 527 cy). Three 16-KiB copies when poll latency matters, four for bandwidth. TMA, not LDG: about half the poll delay at equal throughput [E0615].
- Payoff (2x B200, every SM streaming L2-resident weights, about one producer thread per copy; delay over no-weights poll) [E0615]:

| per SM in flight | chip bandwidth | poll delay |
|---|---|---|
| 3 x 16 KiB | 19.08-19.10 TB/s | 21.6-23.1 ns |
| 4 x 16 KiB | 20.81-20.83 TB/s | 45-48 ns |
| 8 x 16 KiB | 20.94-20.95 TB/s | 123-177 ns |

- Limits: size, count and threads changed together, so what sets the delay is open [E0615]. Keep 1-D rings of 4-KiB copies below 32 queued per SM on B200 and B300 [E0585, E0587]. Many threads with many small stages collapse, like launch noise.

### T28. In TMA store epilogues use a full cp_mask, keep one store in flight, widen reduction rows
(B200, B300)
- How: aligned body with a full mask, ragged tail by masked STG (partial cp_mask = read-modify-write, 47 + b/25.6 cy) [E0585]. Double-buffer staging, wait_group.read 1 (`DEPBAR.LE SB0, 0x1`) before reusing the older buffer [E0584]. Budget split-K UTMAREDG at 25.6 B/cy; avoid 32-B rows (0.50 of store rate vs 0.80 at ≥ 128 B) [E0585]. Stagger destinations when many CTAs reduce into one region.
- Payoff: depth 1 → 1 + b/32 cy/op vs 43 + b/32 [E0585]. One 64 KiB window for the grid 15.7 B/cy per SM vs 38.3 for 148 windows, measured with STG [E0513]; for TMA [U: inference].
- Limits: the window penalty is for CTAs sharing a region, not distinct tiles. B300 store rings 1.9 to 3.0 % faster per cycle [E0587].

### T29. Arm expect_tx with the full box, OOB fill included, never from w16
(B200, B300)
- How: one compile-time constant for every tile, B_0 × s × product over i ≥ 1 of ceil(B_i/e_i) (non-interleaved, non-packed) [E0583]; interleaved and packed maps count differently, check on chip. Issue edge tiles rather than branch (loads never fault for OOB up to ±2^31). Skip wholly OOB tiles: full engine time, only 6 to 8 cy sooner [E0585, E0587]. gather4 credits four times the row's bytes [E0583].
- Payoff: correctness; w16 arming hangs, a short count can complete early [E0581, E0583].
- Limits: bites maps with element strides and ragged M and N edges.

### T30. Multicast only for 2 receivers where L2 binds; keep release-cluster arrives off a DSMEM ring
(B200, B300)
- How: multicast 2-receiver clusters in full-chip L2-bound GEMMs; test private loads for ≥ 4 receivers. Relaxed arrives where the payload is ordered otherwise; fence.proxy.async.shared::cta (7 cy), not the cluster form (145), for CTA-local data [E0584]. cta_group::2 with both pair members in the mask credits one barrier twice → arm it with both members' bytes; a one-member mask credits a barrier that can lie outside the mask [E0583].
- Payoff: L2-bound +29 % for 2 receivers at 64 KiB, 148 CTAs; −20 % at 16 KiB with ≥ 4; private reads by 4 to 8 CTAs within 2 to 5 % [E0585]. Multicast from one SM of a TPC and a 32-B-per-256-B-row DRAM prefetch ring from the other, not both from one SM: with 6 ring tiles and LDG of none to 65 B/cy per SM, multicast p99 46 to 64 cy lower; at ~48 B/cy LDG, 4 warps of 8 back-to-back loads (≤ 32 KiB in flight) gave p99 532 cy vs 627 for 8 warps of 8 paced loads (≤ 64 KiB), 1 board [E0621]. Release-cluster arrive drops a DSMEM ring 19.9 → 8.0 B/cy [E0585].
- Limits: LOCK re-arms never failed but are not formally ordered [E0619]. Why private reads of a shared tile run cheaper is not measured.

### T31. On one SM, TMA and LDG.E.128 share about 126 B/cy, in shares that roughly follow bytes in flight
(B200)
- How: TMA + LDG into one SM sum to 124.5 to 126.2 B/cy while both run (what either reaches alone), in shares that roughly follow bytes in flight, so a split does not pass 128 B/cy [E0620]. 50-50 not settled: a 50-50 merge whose queues are each empty part of the time gives the same shares [E0620]. On one board a lone load or copy waited mainly behind its own path's traffic [E0620], so separate queues are likely [U: inference]; the old larger reading is in [known-wrong](known-wrong.md). Set bytes in flight roughly in the ratio of the wanted shares, then measure (ring = stages × copy; LDG warp = loads in flight × 32 lanes × bytes a lane × its busy share, at most 75 to 94 %; full batches overstate LDG's byte share). Beside 8 LDG warps with up to 128 KiB in flight, rings of 2, 4, 6, 8, 13 stages of 16 KiB left LDG 73, 60.5, 52, 47, 37 %, within 4 points of the busy-weighted byte share and 1.4 to 7 below the full-batch one [E0620]. L1::no_allocate, SMSP crowding, more producers, tiles vs bulk: no change; 32-B loads got no more, if anything less (23.3 to 23.7 vs 26.1 to 26.4 B/cy, warp count or batch also changed) [E0620]. Beside 10 to 12 stages, LDG warps with equal bytes in flight can split fast/slow 37 % apart [E0620]. Never stage the LDG data in shared [E0522].
- Payoff: no extra bandwidth; a rough split, within −15 % to +50 % (LDG 0.85 to 1.50 × its busy-weighted byte share) [E0620].
- Limits: one SM, five boards, L2 only; per-path delays measured on a sixth board, separate queues only inferred from them [U: inference]. No floor above 5 % (LDG) or 27 % (TMA) [E0620]. Whole chip: TMA added to 8 LDG warps/SM read 0.60 % less to 0.92 % more than LDG alone on 148 SMs (20,313 to 20,624 vs 20,378 to 20,435 GB/s), 0.34 % less to 1.55 % more on 70 [E0635]; ~20.4 TB/s is not the chip's L2→SM limit: a ring of 12 x 16 KiB TMA copies/SM moved 21.2 TB/s, 5.2 to 5.4 % more than LDG alone (148 SMs reading own-die L2 data, one 2.5 ms window, one 70/78 B200 at SM clock ~1,964 MHz) [E0649].

### T32. On B300, pack 96-B rows with the hidden 96-B swizzle w2[22]
(B300 only; verified exact, rate cost not measured)
- How: map with SWIZZLE_NONE, set word 2 bit 22 (mask 0x00400000) on the host or tensormap.replace.swizzle_mode 4 in sm_103a code [E0581, E0587]. box0 × s ≤ 96 B, shared base 128-B aligned. Element (r, c) at phys(S + 96r + c), phys(A) = A ^ (((A >> 7) & 1) << 4). Guard on sm_103a at compile time.
- Payoff: saves the 32 B/row pad of a 128-B span; footprint 0.75 by arithmetic. Exact: 0 of 6,144 bytes wrong on a non-uniform 64-row tile vs 3,072 of 6,144 for the unswizzled control; no added time per copy in a loop bound at ~340 cy per copy [E0638].
- Limits: cost at full TMA bandwidth not measured [E0638]. B200 silently writes unswizzled rows. Rows > 96 B, nonzero span, 16U6_ALIGN16B or W128 → 715; gather4, multicast, cta_group::2, ranks 4 and 5 never run [E0587]. No 96-B tcgen05 layout → LDSM, not UMMA operands.

## Unknown

- Collapse mechanism: avoid deep byte-bound queues.
- mbarrier word cache with > 1 CTA/SM, cluster or multicast arrives.
- Bulk reduction with sem 0 (ptxas's default) vs STRONG.SYS on silicon.
More: never-emitted encodings, cta_group::2 im2col, window-end rule, 1D credit pieces, sm_120a descriptor/mbarrier → [uarch-wiki](../../uarch-wiki/tma.md#not-known)
