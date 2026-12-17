---
updated: 2026-12-17
sources: uarch-wiki/memory-hierarchy.md, uarch-wiki/ninja-tricks.md
---
# Memory hierarchy: SMEM, L1, L2, DRAM (B200, B300, GB202)

Owns latency, bandwidth and conflict rules of SMEM, L1, L2 and DRAM. Neighbours: [tma](tma.md), [ordering-and-atomics](ordering-and-atomics.md), [clocks](clocks.md), [placement](placement.md), [multi-gpu](multi-gpu.md). Default chip B200; B200/B300 on Modal; cross-die ns rows on two B200s over NVSwitch. GB202 runs ~2.3-2.4 GHz [E0463] → compare its tiers in ns.

## Hazards

- !! L2 has its own PLL: L2 latency in SM cy holds only at boost [E0588, E0589]. Cross-container L2 deltas < ~9 % peak to peak are noise [E0457].
- !! Never derive an SM's L2 side from smid: `smid < 74` or `< 80` classifies only 0.554-0.595 of SMs [E0458]; the map is per context [E0507]. → Grid = `%nsmid`, measure each SM's side once in the using context, cache a side byte [U].
- !! The address→home map is redrawn between items of one batch (62.5 % agreement) and o(page) on every new allocation [E0507, E0525] → measure homes in the kernel's own batch item [E0517].
- !! A cross-partition L2 hit (667 cy) is slower than an own-side DRAM fill (623) [E0490]. A 4 B store invalidates every non-home copy, so a far reader pays 643-674 cy after each write [E0492].
- !! `discard.global.L2` is not a flush: the third copy survives (281-290 cy) [E0490]. Dirty-line data loss untested.
- !! A store of less than a 32 B sector into a line not in L2 leaves the first read as slow as an untouched line: after scattered 4 B stores, or a chain built with 8-byte stores, the first read is cold (822-862 cy) [E0459], and after a 1 or 4 B write the written word reads 319-325 ns vs 145-165 ns for an L2 hit [E0616]; timing does not separate no allocation from a partial sector the read must complete. A full 32 B sector makes that sector hit (153-154 ns) while the rest of the line fills (326-327 ns) [E0616] → add a read pass to any write warm-up.
- !! Retention hints (`evict_last`, `createpolicy`) protect only the home copy, never a replica [E0491].
- !! Measuring: an L2 lookup miss is not a DRAM fetch [E0474], and B200's non-LRU L2 served 86 %, 27 % or ~2 % of a 268 MB "DRAM" stream by kernel shape [U: our B200 GEMV work] → report `dram__bytes_read` from the same run. An init pass in the timed launch reads 15-20 % low [E0348]. `lts__t_sectors_op_write.sum` reads 1.5000x on B200/B300 [E0462]. An L2-hint test without L2 pressure measures nothing [E0465, E0466].

## Latency

One warp, dependent chain, slope over chain lengths (cy), B200 = B300 [E0364, R0006, E0367]: LDS 23 conflict-free, 85 32-way (GB202 28, 90); LDC 25; LDG L1 hit, same address 31; ATOMS.ADD 26, CAS 30 (GB202 31, 35). Dependent LDS→IADD3→STS→LDS link 32 cy (23 + 4 + 5); an independent STS hides [E0370].

| pointer-chase tier, cy | B200 | B300 | tag |
|---|---|---|---|
| L1 hit, any footprint 1-192 KiB, warmed in the launch | 32 | 32 | [E0656] |
| L2 plateau 320 KB-50 MB | 298 (152.0 ns at 1961 MHz) | 293.8 (144.6 ns at 2032 MHz) | [E0340] |
| 64 MB / 80-112 MB / 128 MB | 476 / 658-663 / 794 | 470 / 654-663 / 777 | [E0340] |
| DRAM, random, 512 MB | 828 +/- 15 (422 +/- 8 ns) | 842 +/- 13 (414 +/- 7 ns) | [E0457] |
| DRAM, random, 1-64 GiB | 826-829 (421-422 ns) | 846-849 (416-418 ns) | [E0656] |
| DRAM, random, past 64 GiB | 914 (466 ns) at 170 GiB | 942 (464 ns) at 250 GiB | [E0656] |

- L1 is empty at every launch: a chase not warmed in its own launch misses every line on its first lap and, with the lines in L2, reads 40 cy at 32 KiB, 79 at 192 KiB on B200 over 8,192 loads, which is not hit latency [E0656]. RTX PRO 6000 L1 hit 38 cy up to 64 KiB [E0656].
- L2 hit band ~287-300 cy B200/B300 [E0340], ~347 GB202 [E0363]. R0012's B300 cells chase at most 48 lines whatever the footprint label (mostly the init's write size) with a ~5 cy IMAD per step → not a footprint curve; its 310-317 is an L2 hit + IMAD [R0012]. A one-warp dependent DRAM chase gets no sequential-prefetch benefit (sequential = scattered within ±1.5 %); many-stream prefetch untested [E0472].
- **GB202 Workstation Edition** (~2830 MHz boost): usable L1 (112, 120] KiB with the default carveout and no SMEM: a one-thread `.ca` chase over 128-B nodes hits at 43 cy/hop to 112 KiB, misses ~1/4 of hops at 120 KiB; largest carveout not tested [Workstation Edition, E0653]. Server Edition: usable L1 edge (64, 128] KB, dependent 64-bit L1 hit 38 cy [E0356]. Chase stepping 2,176 B forward: L1 hit 44.02 cy (15.44-15.50 ns) up to 64 KiB, 143.1-143.3 cy at 128 KiB, 316.0-316.2 at 256 KiB; L2 hit 354.4-355.0 cy (124.5-124.7 ns) from 4 to 96 MiB, 346.6 at 512 KiB, 362.2-452.4 at 128 MiB; DRAM 935.0-984.3 cy (328.3-345.7 ns) at 192-384 MiB [Workstation Edition, E0639]. Keep its clock and chase cycles apart from Server Edition's 2.43 GHz [E0605]. E0639's 512 MiB stream rates come from a run with no clock and no L2 flush, so its board and how much L2 served are unknown → uarch-wiki.

| PTX | SASS | cost vs weak load, B200/B300 [E0343] |
|---|---|---|
| `.ca` | `STRONG.SM` | free |
| `.cg`, `.cv` | `STRONG.GPU`, `STRONG.SYS` | bypass L1: L1-resident data reads at L2 latency, ~287, ~+255 over a warm 32 cy L1 hit [U: re-analysis of E0343, E0656] |
| `.cs`, `.lu` | `EF`, `LU` | L2 evict-first; `.lu` also evicts own L1 copy |
| `.nc` | `CONSTANT` | +1 at L1, +11 at L2 |

- A `.cg` chain on a line just read 32 times costs 305-321 cy/link vs 52 weak [E0376, E0378]. 128-bit loads +7 at L1, +17-34 on L2/DRAM [E0344].

### TLB [E0656]

Three levels before the page walk. Costs are added to one dependent load that hits L2 and the L1 TLB (281 cy B200, 304 B300, 348 RTX PRO 6000). `cudaMalloc` and 2 MiB `cuMemMap` memory behave the same.

| level | entries × size, reach | shared by: B200, B300 / RTX PRO 6000 | miss cost, cy: B200 / B300 / RTX PRO 6000 |
|---|---|---|---|
| L1 TLB | 16 × 16 MiB, 256 MiB | one SM / one TPC | +10 / +12 / +10 |
| L2 TLB | 2,048 × 32 MiB, 64 GiB | 3-4 TPCs (23 groups on B200, 24 on B300) / one GPC | +114 / +132 / +104 |
| L3 TLB | 16,384 × 32 MiB, 512 GiB, one per die / 4,096 × 32 MiB, 128 GiB, one per chip | | page walk +450 to +840 / +450 to +810 / +450 to +660, more over wider spans |

- !! Random loads slow down past 64 GiB and collapse well past it: B200 whole-chip random 8-byte loads run 36.4 G/s over 64 GiB and 7.9 G/s over 170 GiB. The ceiling is ~4.9 G L2 TLB misses/s on B200, 5.0 on B300, 2.0 on RTX PRO 6000. Latency rises only 10 % while throughput falls 4.6x. Sequential reads do not care (6.89 TB/s at 8 and 170 GiB on B200).
- The L1 TLB costs below 64 GiB: over 32 GiB, confining each B200 SM to its own slice raises 36.5 → 48.6 G loads/s.
- An L1 hit does not wait for a translation. The first access to a 32 MiB region out of the die's L3 TLB pays the walk once per die (894 vs 302 cy per load on B200); this is also a freshly uploaded buffer's first-touch cost [E0585, E0602].
- → Keep what the grid gathers at random under 64 GiB or give each SM its own part; keep one SM's random set under 256 MiB where possible; else sort indices so nearby loads share 32 MiB regions [U: follows from the entry size; not timed]. Stores, atomics, TMA, managed, host, peer memory and MIG not measured.

More: R0012 cells, L1 edge, per-line L2 spread, TLB rates by buffer size, cold-DRAM rows, GB202 tiers, flavour anchors → [uarch-wiki](../../uarch-wiki/memory-hierarchy.md#latency)

## Shared memory

- 32 banks × 4 B; non-power-of-two strides cost 2 × gcd(S, 32) cy/op [E0364].
- Throughput cy per warp instruction = 2 × P × min(H, 32/P); P = width / 4 B, H = distinct addresses on the busiest bank per phase. One warp = 64 B/cy any width [E0364, E0021, E0052, E0061]. No-yield bit clear; with it set an LDS stream runs ~12 cy per instruction [E0364].
- Latency rt = base + step × (P - 1) + 2P × (min(S, 32/P) - 1); base, step = 23, 3 (B200, B300), 28, 4 (GB202); S = per-lane stride in access widths [E0364].
- Stores +2 at H = 1 [E0364, E0371]. B200 max 232,448 B per CTA [E0413]. SM ceiling 128 B/cy, reached by two warps on different SMSPs → bytes bind [E0365].
- ldmatrix [E0366]: `LDSM.16.M88`/`.MT88` x1, .2, .4 = 23, 25, 29 cy. Row pitch 16 B → 29 cy, 128 or 256 → 85; 48 B conflict-free.
- ATOMS [E0367, E0046]: same-word contention +2 cy per lane of latency (26 → 88 cy at 32 lanes; GB202 31 → 93); a full warp on one word drains at 64 cy per instruction. `ATOMS.POPC.INC.32` (unused-result `atomicAdd(&s[i], 1)`) stays 2.00 cy/op. Only 32-bit integer ops are native; f32, `__half2`, `__nv_bfloat162`, 64-bit become an `ATOMS.CAST.SPIN` loop.

- Broadcast throughput is unmeasured: broadcast cells read ~0 cy per instruction, a timing-window artifact, not a free broadcast [E0364, E0021].

More: bank-law tables, per-warp-count SM rates, MIO-acceptance artifacts, new LDSM/STSM forms → [uarch-wiki](../../uarch-wiki/memory-hierarchy.md#shared-memory)

## L2 structure

- B200/B300: two partitions, one per die [E0477, E0479, E0483, E0484]. A physical hash picks each line's home; each SM is affine to one partition, per GPC [E0504, E0494, E0507]. ~46 % of an SM's own pages land far [E0477, E0479]. See [placement](placement.md).
- B200 home side = parity(VA bits 12, 13, 14, 15, 17, 18, 19, 20) xor o(page); o = orientation bit of the physical 2 MiB page, not computable from VA [E0525, E0507, E0530]. Granule exactly 4 KiB on B200, B300 [E0488]. B300 in-page fit `1 xor b12 xor b13 xor b14 xor b15 xor b17 xor b18`, bits 19, 20 unsettled [E0495].
- 184 slices on B200 and B300, built 126.500 MiB [E0499, E0533]. B200 slice hash: 256 B granule, bits 7 and 9 out → an aligned 1 KiB block holds two slices A, B, A, B [E0525]. On B200 use 175.5 slice equivalents (87.8 per side) for chip-scale arithmetic [E0535, E0537].
- B300: NCU's least-loaded slice carries 0.4995 of the mean → at least one half-share slice, count and place unknown; a partial census of 32 candidate slices found none [E0638]. B300's hash, 92 + 92 split, light-slice census and slice-to-DRAM map are not measured.
- GB202, 188 SMs, a run with no clock, so board unknown: per-SM L2 medians 339.0-404.5 cy in 7 blocks of 24 SMs + 1 of 20; the two medians of each pair {2k, 2k+1} agree within 2.5-3.0 cy over 4 maps; each SM's distribution ~80 cy wide, single-peaked in the 4 SMs sampled [E0639].
- B200 light slices stay 24 of 24 resident (266 to 282 cy) up to 160 to 224 MiB vs bulk evicted by 112 to 128 MiB [E0630]; E0636 verified no bulk line, so cannot test it [E0636]. On one 70/78 B200, with working barriers, E0636's light search found no light line in the first 258 of its 511 candidates, where E0636 had found light lines, and 45 of 48 die-0 bulk candidates fell in its oracle light band (16 to 29 hits of 4,096); a 128 MiB `.cg` stream from 147 SMs evicted all 45 → neither confirms nor refutes E0630's split [E0648]; a band this common may not mark a light slice [U: inference]. Flags on light slices gain nothing quiet or below ~17 TB/s (288 / 352 / 384 ns at 16.8 TB/s) [E0630]. At 20.0 TB/s: light 308.0 / 330.5 / 353.0 ns p50/p90/p99 vs an unclassified line 342.5 / 442.5 / 566.5 ns, 2-repeat means, p99 gaps 202 and 225 ns; the pair shared the nearest of 8 die-0 probe SMs, not a measured L2 port [E0636]. E0630's 4-deep polls agree (198-262 vs 225-667 ns) [E0630]. Deduplicated accumulators on a light slice cut 70-SM RMSNorm hops 13 to 18 % in PTX under 18 to 21 TB/s of L2→SM reads plus a 16 B-per-256 B-row TMA prefetch fetching ~8 TB/s of DRAM rows but delivering ~0.5 TB/s (E0632 sums them as 26 to 29 TB/s), i.e. at or just below the knee [E0632, E0630], whose adds compiled to ATOMG.E.ADD.64, and 8 to 9 % in 2-stripe SASS with REDG.E.ADD.64 [E0632] → [ordering-and-atomics](ordering-and-atomics.md).

More: per-context map agreement, GB202 partitions, slice rates, light slices, latency plane, warm `.cg` hit classes → [uarch-wiki](../../uarch-wiki/memory-hierarchy.md#l2-structure)

## L2 copies (B200, B300)

| reader finds (cy) | B200 | B300 |
|---|---|---|
| a copy in its own partition | 278-288 | 283-288 |
| DRAM fill, homed in reader's partition | 592-597 | 586-608 |
| only copy in other partition (its home) | 654 | 672 |
| DRAM fill, homed in other partition | 970-999 | 998-1062 |

- [E0490, E0507]. Replicated line: affinity term 6 cy → cold placement dominates. The first cross read is +0 or ~+370 (B200) / ~+390 (B300) by home, ~half each → size fills from the split [E0490]. A copy is per partition and costs a capacity slot [E0484].

| operation [E0490, E0491, E0492] | home copy | issuer-side copy | third copy |
|---|---|---|---|
| `discard.global.L2` | invalidated | invalidated | survives |
| 4 B `st.global` | updated in place | invalidated unless home | invalidated |
| `ld.global.cs`, `L2::evict_first` | invalidated only if issuer is home | demoted or evicted | untouched |

- B300 fresh writes, cy/hop incl. loop overhead [R0053 B300]: full aligned line 344 near, 714 far; first 32 B sector only ~1088 far; a head 16 B into its line 820-850 far → align ring strides to 128 B. A cross-side read replicates [R0049 B300].
- 2x B200 box: a full 128 B line write into a line not in L2 makes it hit; after a 1 or 4 B write the first read is as slow as an unwritten line; a pre-touched line survives ~56 MiB of other traffic through its die's L2 [E0616]. The partial line fill after a far atomic [E0612] did not reproduce on another B200 pair (far loads 664-667 cy with or without a home pre-touch) [E0622].

More: miss-latency decomposition, hint and re-read rows, writer residue, far-atomic partial fill, locality-placed fills → [uarch-wiki](../../uarch-wiki/memory-hierarchy.md#l2-service-classes-and-copies)

## L2 capacity and hints

- Held per partition 59.00 +/- 0.28 MiB B200, 58.75 +/- 0.25 B300 [E0533]. The replacement variable is insertions, not footprint [E0459]. Slot rule: one home slot per line plus a replica per far-homed line read; one SM's footprint must fit its own partition [E0474, E0484].
- Resident up to: one reader side per line 76.20 +/- 0.61 MiB B200, 75.40 +/- 0.85 B300 [E0527]; one CTA pulls everything (48, 64] MB; every line read from both sides (56, 64] MB [E0474]. Home-side reading on all 148 B200 SMs holds ~118 MiB: each die reading only its own placed buffer gets 92.4-93.0 % L2 hit at 1.63-2.25x the working set from DRAM over 32 passes. Die-blind: 1.21-1.26x at 56 MiB, 6.39-7.48x at 80, 11.38x (49.4-49.5 % hit) at 118 → collapse between 56 and 80 MiB. Reading a parity-selected half of the 4 KiB granules of the same placed buffers, not a test of home-die routing [E0525]: 1.00-1.07x (95.8-96.5 % hit) at 56-80 MiB; at 118 MiB 3.55-5.76x at 1 CTA/SM (83.4-84.9 %), 3.51-3.68x at 5 (86.7-88.2 %) [E0635].
- `L2::evict_last` on every load of a full-grid footprint does not move the capacity edge (miss fraction 0.029 / 0.667 at 80 / 96 MB vs 0.000 / 0.698 plain) [E0474]; `evict_normal` protects the home copy equally well [E0491]. E0360's flavour ladder measured read order, not retention [E0360]. `L2::evict_first` removes every tagged copy under a 40 MB own-partition fill [E0491]. Beside a 7.53 TB/s whole-chip 2D TMA prefetch of 16 or 32 B per 256 B row, L2→SM contention tracks only the 1/16 or 1/8 that reaches SMEM, while L2 capacity turns over at the full 256 B per row: fine for a 2-way-synced window below the 48-56 MiB/die cliff (ring survival in Kernel-level laws), but reused evict_first buffers and unsynchronized reused 16 MiB/die buffers are evicted even under `L2::evict_last` [E0533, E0616, E0621, E0630] → [tma](tma.md). `prefetch.global.L2`: E0362's test shows nothing on any part (its sweep read the target); B200/B300 untested [E0362]. `CCTL` is not reachable from PTX.

More: home-parity mask scan, H100 calibration, 3.5 % gap, other reader shapes, GB202 edge → [uarch-wiki](../../uarch-wiki/memory-hierarchy.md#l2-capacity); store-flavour readback, GB202 promotion → [uarch-wiki](../../uarch-wiki/memory-hierarchy.md#l2-policies-and-control)

## Bandwidth

| path, B200 and B300 | B/cy/SM | tag |
|---|---|---|
| LDG L1 hit, 256 threads/SM | 84.2 and 85.7 | [E0352] |
| `.cg`, 37 MB L2-resident, all SMs | 60-64 B200 (~17.7-18.8 TB/s), 59-62 B300 | [E0498, E0499, E0513] |
| `LDG.E.128.STRONG.GPU`, 32 warps/SM, own 128 KiB per CTA, boost | 73.6-74.6 B200 (21.3-21.6 TB/s), 71.5-71.8 B300 | [E0589] [U: re-analysis of E0589] |
| store to L2, one SM | 32.0, the port limit | [E0462, E0480] |

- The L2 read rate needs 8 independent loads in flight per thread [E0498]; 32-bit reads halve it [E0351, E0462]. It runs on the L2 clock [E0589]. With `.cg`, sparsity is free up to a 4 KiB period (60.2-62.0 B/cy/SM); the plain-LDG sparsity table is mostly L1 hits [E0498, E0499].
- `cp.async.cg` costs a fixed +292 cy over `.ca` on B200 → exposed latency. One `commit_group` + `wait_group 0` per op costs 86.8 cy vs 11.1 pipelined [E0396].
- Same-sector reads by SMs of one GPC merge (complete for ≤ 4 readers), not across GPCs [E0515, E0520].
- STG and TMA S2G share the 32 B/cy/SM port → bulk stores buy no write bandwidth [E0462]. One SM's TMA + `LDG.E.128` reach 124.5-126.2 B/cy/SM together while both run [E0620]. Chip L2→SM: ~20.4 TB/s is one LDG pattern's rate alone or with TMA (148 SMs, 8 LDG warps/SM: 20,378-20,435 GB/s alone, -0.60 % to +0.92 % with TMA) [E0635], not B200's limit: in one 2.5 ms window on one 70/78 B200 at SM clock ~1,964 MHz, a ring of 12 x 16 KiB TMA copies/SM moved 21.2 TB/s, 5.2-5.4 % more than E0635's 8-warp LDG load alone (20.1-20.2 TB/s) [E0649]; 32 warps of `LDG.E.128.STRONG.GPU` read within ~1 % of an 8-copy TMA ring [E0589]. Chip write ceiling unsettled: span 7.55 TB/s B200, 7.99 TB/s B300, binding above ~40 writing SMs; quote the instrument [E0462]. GB202: smids {2k, 2k+1} share ~32 B/cy [E0602, E0603]; on Workstation Edition 94 even SMs write 5.34–5.35 TB/s (STG) and 4.93–5.24 TB/s (TMA S2G) at 94 MiB, and all 188 SMs 1.68–1.69 TB/s at 188 MiB [Workstation Edition, E0639].
- DRAM streams (cyclic 1 GiB, one wave): read 7.33-7.38 TB/s B200, 7.10-7.27 TB/s B300, 1538 GB/s GB202 Server Edition; write 6.20-6.36 B200 [E0348, E0354, E0597, E0463]. GB202 Workstation Edition, 256 MiB: 3rd to 5th of 5 timed reads 1,612.6-1,625.4 GB/s, 1st 1,546.3-1,752.7, 2nd 1,561.8-1,591.5, by L2 state; write 1,684.8-1,715.5 GB/s [Workstation Edition, E0654]. HBM3e 32-bit streams lose 8-10 % [E0348]. Sparse reads cost whole 128 B lines [E0354]. A random full-line gather over 1 GiB runs at 71-73 % of sequential, translation not separated from DRAM locality [E0355, E0354]. The ceiling needs ~5 CTAs/SM; 1 CTA/SM gives 41 % [E0349, E0416].
- A busy SM's flag polls queue behind its own traffic: 188-200 ns quiet vs 268-295 ns with L2 load streams (2x B200 box) [E0613]. See [multi-gpu](multi-gpu.md).
- HBM3e slow tail ≥ baseline + 400 cy holds 4.06-4.11 % (B200) of cold reads → size cold passes with it [E0509, E0510].
- NVLink5 peer loads cache L1-only (never local L2), 4-byte STG.SYS/multimem.st bypass cold peer L2 while 128-byte stores/4-byte REDG/cudaMemcpyPeer allocate it → [multi-gpu](multi-gpu.md) [E0622, E0628].

More: GB202 no-merge, per-SM path rows, TMA + LDG one-SM and one-die rates, warp ramp, write roll-off, drain rates, merge table and NCU replay residual, copy rates → [uarch-wiki](../../uarch-wiki/memory-hierarchy.md#bandwidth); DRAM units and mapping, trim model, GDDR7 refresh → [uarch-wiki](../../uarch-wiki/memory-hierarchy.md#dram-mapping)

## Kernel-level laws

- Staging through SMEM crosses the 128 B/cy/SM port twice: cost `bytes_per_stage x 2 / 128` cy [E0522] → stage when bytes are reused or registers bind [U: a probe from our B200 GEMV work].
- Group granularity is L2 lines [E0523].
- Keep outstanding TMA prefetch + active consume windows under ~48 to 56 MiB/die [E0533, E0616, E0630] and pair TMA evict_normal with consumer LDG evict_first: 92.1 % survival at 32 MiB/die, 63.1-67.7 % at 48 MiB/die or 51.6-56.2 % beside a 16 MiB/die evict_last set, vs 0.0 % for a free-running ring [E0635]. Stage persistent-dispatcher metadata in SMEM rather than global memory (1.74–1.76× faster cold DRAM, 1.16–1.18× warm L2, staging excluded: it ran before the timer) [E0637]. Prologue `L2::evict_last` warming requires a live SMEM sink (an XOR reduction into SMEM keeps 1 LDG.E.NA.128), because `(void)` casts are 100 % dead-code eliminated by `ptxas` (0 LDG) [E0637].

## Tricks

### T33. Route each 4 KiB granule of a reused working set to SMs on its home side
(B200, and B300 with a hedge)
- Why: one home per granule [E0488]; a far read adds a replica slot [E0484]. When each die reads its own placed buffer, all 148 B200 SMs hold 118 MiB at 92.4-93.0 % L2 hit vs die-blind 49.4-49.5 % [E0635]; E0635's 4 KiB parity mode is not a test of home-die routing [E0525] (its rates: L2 capacity above); hits near (286 vs 667 cy) [E0490].
- How: allocate halves with `place: side0` / `place: side1` [U: KernelBox], or in the kernel's batch item side = page_side[page] ^ parity(addr & 0x1EF000) [U: KernelBox]. One work list per side, picked by `%locality_domain_id` on CUDA 13.5 or `exec_side` [U: KernelBox]. B300: decide per aligned 512 KiB block [U: inference].
- Limits: warm replicated reuse is placement-blind [E0490]; pre-warmed streams gained nothing at 45.6 B/cy/SM, cause of that rate unknown; higher rates untested [E0513]; one die's buffer caps a one-side reader at 59.00 MiB [E0533].

### T34. Home each cross-die handoff line on the consumer's die, write whole aligned lines, pre-touch
(B300 and B200)
- Why: a 4 B store invalidates non-home copies [E0492]. Consumer-homed full-line writes read 329.7 to 331.1 cy/hop vs 717.4 to 720.0 writer-homed (B300) [R0054].
- How: rings with `place` on the consumer's die, or consumer-homed granules via `page_side` [U: KernelBox]. Slots on 128 B boundaries, whole-line writes. Pre-touch at init, re-touch after ~56 MiB of other traffic [E0616]. If the writer's side also polls, write ≥ a full 32 B sector [R0054].
- Payoff: B300 handoff 256 to 288 ns vs 448 ns [R0054]; aligned line 714 cy/hop far vs ~1,088 one-sector [R0053]. On B200, consumer-homed 128 B cross-die split-K takes 2.4 % less time per iteration than die-blind staging quiet (48.59 vs 49.77 us) and 1.9 % less contended (53.06 vs 54.09 us), while a 2-hop route adds 14 us per iteration [E0636]; putting the TMA destination on the consumer's die cuts the one-way p50 of a saturated 64 KiB cross-die TMA publication from 11,408–11,472 to 8,080–8,160 ns [E0633].
- Limits: E0616 is the 2x B200 box. Home follows the address, not the first writer [E0610].

### T35. Warm L2 for a far reader with a real read from its side; keep evict_first off reused TMA data
(B200 and B300)
- Why: hints protect only the home copy and prefetched lines are never replicated near the requester, so a far reader gets ~630 cy and 32 instead of 60 B/cy/SM [E0491, E0585]. Among reads only a cross-side demand read replicates [R0049, R0052]; an aligned cross-side write does too [R0054]. For 2-way synced TMA prefetch rings below 48–56 MiB/die, pair TMA evict_normal with consumer LDG evict_first (92.1 % at 32 MiB/die, 63.1-67.7 % at 48 MiB/die or 51.6-56.2 % beside a 16 MiB/die hot set, vs 0.0 % for a free-running ring or 0–6.6 % with TMA evict_first) [E0635].
- How: far SMs demand-read (LDG, or TMA into a scratch stage) in a prologue reduced into a live SMEM sink (never `(void)`, 100 % DCE'd [E0637]), not UBLKPF or UTMAPF. evict_last only for home-side readers; no evict_first on reused TMA tiles, and tag single-pass consumer reads `evict_first` instead [E0585, E0635]. Narrow-row DRAM streams: map L2 promotion (w2 bits 17-18) 256 B, never 64 B [E0581, E0585].
- Payoff: evict_first drops an L2-resident loop 17.3 → 11.0 TB/s; promotion 256 B lifts 32-B-row streams 5.18 → 5.87 TB/s [E0585].
- Limits: budget two slots per far line [E0484]; B200/B300 prefetch.global.L2 is untested [E0362].

### T36. Space hot read-shared 256 B units ≥ 1 KiB apart, never 512 B apart, never packed
(B200, and B300 for the 512 B conflict)
- Why: only 512 B spacing conflicts (0.64x B200, 0.66x B300), contiguous units collide too; spaced units add ~381 B/cy each, chip-wide with `.cg` from the whole grid [E0500]. The hash omits bits 7 and 9 [E0525] [U: inference].
- How: each hot unit (scales, LUTs, flags) gets a 1 KiB-aligned block. Pad 512 B records to 1 KiB, not 768 B [U: inference].
- Payoff: 32 contiguous units 3,019 and 3,497 B/cy, barely above 8 units spaced 16 KiB (2,910 and 2,951) [E0500]. 1 KiB spacing not measured as a set.
- Limits: hash fitted on B200 only; matters for hot sets below ~64 KiB [E0498].

## Unknown

- L1 associativity and carveout-controlled capacity; whether STG allocates in L1.
- Which copies survive full-line stores; the chip write ceiling across instruments.
- The `cp.async` `.cg` cost mechanism [E0396]; L2 latency off boost.
