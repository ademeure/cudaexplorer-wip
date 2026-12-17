---
updated: 2026-12-17
---
# Memory hierarchy: shared memory, L1, L2 and DRAM

The measured latency, bandwidth and conflict rules of shared memory, L1, L2, DRAM and the DRAM streaming path on B200 (sm_100a), B300 (sm_103a) and the RTX PRO 6000 Server Edition (sm_120a, GB202). The default chip is B200. B200 and B300 measurements ran on Modal unless a line names another board. Cross-die results come from two B200s joined by an NVSwitch fabric. CTA, SMSP, TPC and GPC are defined in the [README](README.md) glossary.

Cycles are SM clock cycles, bandwidth is decimal TB/s and capacity is in MiB or GiB. The L2 runs on its own PLL, so an L2 latency in SM cycles holds only at boost. A power cap moves the two clocks apart [E0588, E0589]. The domain clocks, including the tensor-load shortfall [E0599], are on [clocks](clocks.md). [tma](tma.md) owns TMA, and [ordering-and-atomics](ordering-and-atomics.md) owns reordering, fences and atomics.

## Latency

### Scoreboard round trips

Each entry is a slope over chain lengths, not one rung, from a one-warp dependent chain with a scoreboard wait, stall 1 and no ALU in the link.

| probe | B200 and B300 | GB202 | source |
|---|---|---|---|
| LDS, conflict-free | **23** | **28** | [E0364] |
| LDS, 32-way conflict | 85 | 90 | [E0364] |
| LDC | 25 | not measured (about 26 inferred) | [R0006] |
| LDG, L1 hit, same address | 31 | not measured (about 36 inferred) | [R0006], [E0059] |
| ATOMS.ADD, conflict-free | 26 | 31 | [E0367, E0046] |
| ATOMS.CAS | 30 | 35 | [E0367] |

The LDS ladder is `elapsed = 23n - 19` on B200 and B300 and `28n - 24` on GB202. The LDC and LDG values are three-rung ladders on B300. B200's elapsed counts at n = 8 are bit-identical to B300's [E0059]. A bank conflict costs +2 cycles per extra address on the busiest bank on every part.

**A dependent store-to-load link through shared memory costs 32 cycles** on B200 and B300, from an LDS through an IADD3 and an STS to the next LDS [E0370], which is 23 for the load, 4 for the increment and 5 for the store. The alias is free, because a store to another word also costs 32. Wider stores add +9 cycles at 8 B and +17 at 16 B, relative to E0364's width baselines and not to a control in the same launch [E0370]. A 32-way-conflict store adds +67. An STS that does not depend on the load in flight hides behind it. GB202 was not measured.

### The pointer chase: L1, L2 and DRAM tiers

| tier | B200 | B300 | source |
|---|---|---|---|
| L1 hit, dependent chase, any footprint from 1 to 192 KiB | 32 | 32 | [E0656] |
| L1 at 1 KB, hand-written chase, 4 containers | 34.25 +/- 0.03 | 34.23 +/- 0.01 | [E0457] |
| L1 hit, dependent 64-bit | 33 | 33 | [E0356] |
| L2 plateau, 320 KB-50 MB | 298 cycles = 152.0 ns at 1961 MHz | 293.8 cycles = 144.6 ns at 2032 MHz | [E0340] |
| L2 plateau, 4 fresh containers | 275-298 (140.4-152.0 ns) | 279-306 (137.4-150.4 ns) | [E0457] |
| 64 MB, 80-112 MB, 128 MB | 476, 658-663, 794 | 470, 654-663, 777 | [E0340] |
| DRAM, random, 512 MB, 4 containers | 828 +/- 15 (422 +/- 8 ns) | 842 +/- 13 (414 +/- 7 ns) | [E0457] |
| DRAM, random, 1-64 GiB | 826-829 (421-422 ns) | 846-849 (416-418 ns) | [E0656] |
| DRAM, random, past the 64 GiB TLB reach | 914 (466 ns) at 170 GiB | 942 (464 ns) at 250 GiB | [E0656] |
| cold DRAM, one CTA per SM | 827-851 (421-433 ns) | 872-874 (431 ns) | [E0509] |

These are fixed-length means at one chain length, not slopes. R0012's B300 slopes between 24- and 48-step chases are not a footprint curve. One warp first writes the whole buffer in the same launch, and every cell then chases at most 48 lines at one fixed stride, masked to the buffer size, with a dependent IMAD.WIDE of about 5 cycles on every step. Cells share many of their addresses, so the footprint label is mostly the size of the buffer the init wrote, not the chase's working set [R0012]. The "256 KB", "1 MB" and "4 MB" cells chase identical addresses in the first 100 KB and read 84, 313 and 310 cycles per step, and the "256 MB" and "512 MB" cells chase identical addresses at 96-192 MB and read 785 and 896, so each pair differs only in how much the init wrote after those lines [R0012] [U: re-analysis of R0012]. Read R0012 as 39 cycles per step for an L1 hit plus the IMAD (the "64 KB" cell), 310-317 for an L2 hit plus the IMAD ("1 MB" to "32 MB") and 785-900 for a mostly-DRAM chase, and do not compare its cells with the footprints in the table [R0012].

- **L1 hit latency does not depend on the footprint.** A chase over a dense buffer that is warmed inside the timed launch reads 32 cycles at every size from 1 to 192 KiB on B200 and B300, and 38 cycles up to 64 KiB on RTX PRO 6000 [E0656]. L1 is empty at the start of every launch, so a chase that is not warmed inside its own launch misses on every line of its first lap. With the lines already in L2, and over 8,192 loads, the same buffers then read 40 cycles at 32 KiB, 63 at 128 KiB and 79 at 192 KiB on B200, which looks like a latency that grows with the footprint and is not one [E0656].
- **The L1 capacity edge lies in (192, 256] KB** by the chase, and E0356 brackets it in (128, 256] KB. The 211-215 cycles at 256 KB mix hits and misses [E0340]. The carveout was not controlled. No set conflict appears for up to 24 co-resident lines at any stride up to 64 KB, although the way count was not resolved [E0356].
- **The rise from 64 MB to 128 MB is a graded mix of misses**, not a far-L2 tier. By 160 MB the curve is at DRAM level [E0340]. It is cache behaviour, not a TLB effect, because the probe's page set is fixed [E0459]. A 256 MB footprint reads about 35 cycles below the DRAM plateau of 512 MB and above, on both parts (824.7 against 859.6 cycles on B200 and 810.2 against 845.3 on B300), because about 6 % L2 hits survive at a reuse distance of 2x capacity [E0340]. Non-LRU replacement is unverified, because replicas in two partitions could explain it [E0340].
- **Sequential order buys nothing on the DRAM chase.** Sequential and scattered orders agree within +/-1.5 % at every stride from 128 B to 4 KB, and on a footprint just built and resident in L2 (644.1 against 644.0 cycles) [E0472]. A single-warp dependent chase gets no sequential-prefetch benefit at DRAM, but a prefetcher that acts only on many concurrent streams was not tested [E0472]. The break near 128 MB is L2 capacity, not TLB reach [E0459]. Sequential 32 B steps cost 333-460 cycles, the mix of one miss and three hits, and GB202 reads 347 cycles either way [E0363].
- **L2 hit latency is about 287-300 cycles on B200 and B300** by four instruments: the chase plateau 293.8-298 [E0340], ladder lap 2 at 290-311 [E0349], a third re-read of 512 already-read lines at 287-290 [E0360] and a per-line ladder 286-363 [E0341]. On GB202 it is about 347 cycles. R0012's B300 chase reads 310-317 cycles over 1-32 MB, which includes a dependent IMAD.WIDE of about 5 cycles per step, so its L2 hit is about 305-312 cycles, at the top of this band and inside the container spread [U: re-analysis of R0012].
- **Results spread between containers.** L1 does not vary, so quote it to +/-0.1 %. The L2 plateau moves by +/-4-5 % half-range between containers at the same SM clock and the DRAM tier by +/-13-15 cycles, for an unknown cause. At boost the L2 clock reads 1963.6-1969.9 MHz on B200 and 1965.0-1983.9 MHz on B300 across 6 containers each, which is too tight to explain it [E0588, E0589]. Quote tiers as bands with the container's MHz and treat a cross-container L2 delta under about 9 % peak to peak as noise [E0457]. B200 and B300 are indistinguishable at this precision.
- **Per-line L2 latency is deterministic inside a container** (r = 0.97 across launches) but does not carry to another container (r from -0.57 to +0.48), because physical placement sets it. The per-line span is about 270-360 cycles. No virtual-address bit from 7 to 23 carries a class above +/-1.5 cycles [E0341, E0456].
- **A zero-filled line that was never written reads as ordinary DRAM**, at 853 cycles on B200, 860 on B300 and 922 on GB202. A 256 MB stream of such lines moves exactly 256.00 MiB from DRAM. There is no zero-fill read path, and `discard.global.L2` on it is a no-op [E0460-nevertouched-zero-path]. A 128 MB read of all zeros runs at 3755 GB/s against 3772 for random data, so there is no compression [E0363].

**GB202 Server Edition** reads L1 in 44.1 cycles, L2 flat at 351-355 cycles from 256 KB to 128 MB with no cliff, and DRAM at about 850-870 cycles [E0029]. Cold DRAM reads 814-820 cycles (346-348 ns), against an L2 control at 353-354 [E0509]. A dependent 64-bit L1 hit takes 38 cycles. The usable L1 edge lies in (64, 128] KB [E0356]. The Server Edition runs at about 2.3-2.4 GHz in kernel [E0463], so compare its tiers with B200 in ns, not cycles [clocks](clocks.md).

**The GB202 Workstation Edition** boosts to about 2830 MHz. Its usable L1 is above 112 and at most 120 KiB under the default carveout of a kernel with no shared memory, and the largest L1 carveout was not tested [Workstation Edition, E0653]. A one-thread `ld.global.ca` chase over 128-byte nodes hits L1 at 43 cycles per hop up to 112 KiB, and misses about a quarter of its hops at 120 KiB and a third at 128 KiB [Workstation Edition, E0653]. A one-thread pointer chase that steps forward 2,176 bytes per hop hits L1 at 44.02 cycles (15.44-15.50 ns) up to 64 KiB, averages 143.1-143.3 cycles at 128 KiB and reads 316.0-316.2 cycles at 256 KiB [Workstation Edition, E0639]. L2 hits read 354.4-355.0 cycles (124.5-124.7 ns) from 4 MiB to 96 MiB, against 346.6 at 512 KiB, and a 128 MiB footprint reads 362.2-452.4 cycles. DRAM reads 935.0-984.3 cycles (328.3-345.7 ns) at 192-384 MiB [Workstation Edition, E0639]. Do not mix these clocks or chase cycles with the Server Edition's 2.43 GHz [E0605] ([known-wrong](known-wrong.md)). A separate E0639 run recorded no clock, so its board is not known. Its 512 MiB streams wrote at 1656-1680 GB/s and read at 1590-1682 GB/s, but no L2 flush preceded them, so L2 may have served part of each [E0639]. A 64 MiB footprint in L2 wrote at 4723-4755 GB/s and read at 6899-7232 GB/s in that run [E0639].

### TLB

**Random access slows down once the buffer passes 64 GiB, by several times on the largest buffers, because the second-level TLB reaches 64 GiB.** On B200, random loads from the whole chip run at 36.4 G loads/s over a 64 GiB buffer, 34.4 over 68 GiB and 7.9 over 170 GiB, while a sequential read runs at 6.89 TB/s over both 64 and 170 GiB [E0656].

Three levels of TLB sit in front of the page walk. Costs are cycles added to one dependent load that hits in L2. `cudaMalloc` memory and memory mapped with `cuMemMap` in 2 MiB chunks behave the same [E0656].

| | B200 | B300 | RTX PRO 6000 Server Edition |
|---|---|---|---|
| load that hits L2 and the L1 TLB | 281 cycles | 304 cycles | 348 cycles |
| **L1 TLB**: 16 entries of 16 MiB, reach 256 MiB | one per SM | one per SM | one per TPC (two SMs) |
| miss that hits the L2 TLB | +10 cycles | +12 | +10 |
| **L2 TLB**: 2,048 entries of 32 MiB, reach 64 GiB | one per 3-4 TPCs (23 on the board tested) | one per 2-4 TPCs (24) | one per GPC (12) |
| miss that hits the L3 TLB, on top | +114 cycles | +132 | +104 |
| **L3 TLB**: entries of 32 MiB | 16,384 entries, reach 512 GiB, one per die | 16,384 entries, reach 512 GiB, one per die | 4,096 entries, reach 128 GiB, one for the chip |
| miss, which needs a page walk, on top | about +450 to +840 cycles | about +450 to +810 | about +450 to +660 |

A page walk costs more the wider the span of addresses being walked: the low ends are 1,024 regions over 64 GiB and the high ends 20,480 regions over 1.25 TiB. The entry counts are for evenly spread regions, and a sparse set of regions can conflict in a TLB's sets and miss earlier. A GeForce RTX 5070 (GB205) has the same entry counts, sizes and sharing as the RTX PRO 6000, with misses of +10, +153 and +360 to +560 cycles [E0656].

What that does to loads that miss L2, by the size of the buffer their addresses are drawn from uniformly [E0656]. Latency is one dependent chase. Loads per second are 8-byte `ld.global.cg` from the whole chip at full occupancy, eight in flight per thread.

| buffer | B200 latency | B200 random loads | B300 latency | B300 random loads | RTX PRO 6000 latency | RTX PRO 6000 random loads |
|---:|---:|---:|---:|---:|---:|---:|
| 1 GiB | 421 ns | 43.5 G/s | 416 ns | 43.3 G/s | 371 ns | 17.6 G/s |
| 32 GiB | 422 ns | 36.5 G/s | 418 ns | 37.7 G/s | 372 ns | 15.4 G/s |
| 64 GiB | 422 ns | 36.4 G/s | 418 ns | 37.6 G/s | 372 ns | 15.3 G/s |
| 72 GiB | 430 ns | 31.6 G/s | 424 ns | 32.5 G/s | 377 ns | 15.3 G/s |
| 80 GiB | 436 ns | 22.6 G/s | 430 ns | 23.0 G/s | 381 ns | 10.3 G/s |
| 88 GiB | | | | | 384 ns | 7.2 G/s |
| 96 GiB | 446 ns | 14.4 G/s | 438 ns | 14.6 G/s | | |
| 128 GiB | 457 ns | 9.8 G/s | 449 ns | 9.9 G/s | | |
| 170 GiB | 466 ns | 7.9 G/s | | | | |
| 250 GiB | | | 464 ns | 6.7 G/s | | |

- **Well past 64 GiB the limit is TLB misses per second**: about 4.9 billion on B200, 5.0 billion on B300 and 2.0 billion on RTX PRO 6000. Over S GiB a uniform random load misses the L2 TLB with probability about 1 - 64/S, and from 96 GiB up the measured rate is the ceiling divided by that probability, within 3 % on B200 and B300 [E0656]. Latency gives little warning: it rises 10 % while throughput falls 4.6 times.
- **The loss is translation, not DRAM.** Over one 250 GiB buffer on B300, random loads confined to 2,048 regions of 32 MiB spread over all of it run at 41.3 G loads/s, and confined to 4,096 regions at 11.4 G/s. And the uniform loads that get 7.9 G/s over 170 GiB on B200 get 39.3 G/s when each SM draws its addresses from its own 1/148 of the same buffer. How the regions are spread matters as well as how many there are: on one B200 board, 2,048 regions spread over 170 GiB already ran at 19.9 G/s against 39.0 for 512 [E0656].
- **The L1 TLB costs throughput well below 64 GiB.** Over 32 GiB, confining each B200 SM to its own 221 MiB, which its L1 TLB covers, raises the rate from 36.5 to 48.6 G loads/s [E0656].
- **Sequential reads do not care.** They run at 6.89 TB/s over both 8 and 170 GiB on B200 and at 6.96 TB/s over both 8 and 250 GiB on B300 [E0656].
- **An L1 hit does not wait for a translation.** L1-resident lines hit at the same latency straight after their translations have been evicted from all three levels, while the same lines read with `ld.global.cg` then take 850 cycles on B200 [E0656].
- **The first access to a 32 MiB region that is not in the die's L3 TLB pays the page walk, once per die.** A walk over 1,024 such regions reads 894 cycles per load and the next walk over them 302 on B200, 901 and 305 on B300, and 884 and 375 on RTX PRO 6000. After one SM has paid, an SM on the same B200 die reads the regions at 307 cycles and an SM on the other die pays again, at 853 [E0656]. This is the first-touch cost of a buffer just uploaded from the host [E0585, E0602].

For a kernel that gathers from a large table:

1. Keep what the grid touches at random under 64 GiB, or give each SM its own part of the table.
2. Where there is a choice, keep what one SM touches at random under 256 MiB.
3. If neither is possible, sort or bucket the indices by address so that nearby loads share 32 MiB regions [U: follows from the entry size; not timed].

Not measured: stores, atomics and TMA against the TLB levels, managed memory, host memory, peer memory and MIG. [methodology](methodology.md#sample-size-and-state) says how to probe a TLB without measuring a cache instead.

### Load flavours

On all three parts the PTX qualifiers compile to these SASS forms, with the cost against a weak load on B200 and B300 [E0343].

| PTX | SASS | cost |
|---|---|---|
| plain | `LDG.E` | |
| `.ca` | `STRONG.SM` | free (+/-0.1 cycle) |
| `.cg`, `.cv` | `STRONG.GPU`, `STRONG.SYS` | bypass L1: an L1-resident chase reads at L2 latency, about 287 cycles, which is about +255 over a warm 32-cycle L1 hit [U: re-analysis of E0343, E0656] (+237 against the harness's cold-launch 64 KB mean of 50); -2 to -4 on the L2 path, +20 to +22 at DRAM |
| `.cs` | `EF` | L1-normal, L2 evict-first (+135 on an L2-resident chase) |
| `.lu` | `LU` | evicts its own L1 copy, so L1-resident reads take L2 latency, and demotes in L2 (+89 on the L2 tier) |
| `.nc` | `CONSTANT` | +1 cycle at L1, +11 at L2, +10 at DRAM |

On GB202 all seven semantics reproduce, and `.ca` at 59.4 cycles matches the weak load's 59.1 at 64 KB. The L2 demotion by `.cs` and `.lu` shows only under pressure, at +9 and +11 cycles at an 8 MB arena and +271 and +280 at 256 MB (618.9 and 627.3 against 347.8 for the weak load). That run's 64 KB anchors, 59.1 cycles on GB202 and 49.8 on B200, are not L1 hit latencies, because each is the mean of an 8192-step launch that starts with L1 empty and pays an L2 hit on the first visit of each of its 512 lines, which adds about 16 cycles on B200 and about 19-21 on GB202 [U: re-analysis of E0343, E0465]. A warm L1 hit is 32 cycles on B200 and 38 on GB202 [E0656], and an L2 hit is 288.5 cycles on B200 and 344.6-348.4 on GB202 in these runs. Compare in ns because the clocks differ [E0343, E0465, E0466]. An L2-hint test without L2 pressure measures nothing. The B200 `.cs` figure of +135 cycles on the 8 MB chase in the table is a pressure effect only by accident of the allocation path, and the B200 and B300 arm at 256 MB was not run [E0343, E0465].

Scope has a cost. A `.cg` chain on a line the thread has just read 32 times still costs 305-321 cycles per link against 52 for the weak form, because `STRONG.GPU` forces an L2 round trip on every access [E0376, E0378]. Immediate offsets are free. Routing a loaded pointer through two MOVs costs +6-7 cycles at L1. At L1, 32-bit loads are about 2.5 cycles faster than 64-bit ones, and 128-bit loads cost +7 cycles at L1 and +17-34 on the L2 and DRAM paths [E0344]. A B300 chase that is warm, resident in L1 and run by one warp gives +7 cycles for `.64` and +13 for `.128` over its 32-bit form, at 79.00, 86.00 and 92.00 cycles per hop. The two surcharge families are not reconciled [R0034]. The ordering rules are on [ordering-and-atomics](ordering-and-atomics.md).

## Shared memory

### Bank law

**Throughput in cycles per warp instruction is 2 x P x min(H, 32/P).** P is the access width in bytes divided by 4, and H is the number of distinct addresses on the busiest bank within one phase. A warp's request splits into P phases of 32/P lanes. One warp gets 64 bytes per cycle whatever the width. The worst case is 64 cycles per instruction [E0364, E0021, E0052, E0061]. The table gives measured cycles per instruction, the same on B200 and B300, with the no-yield bit clear. S is the per-lane stride in units of the access width, so lane t reads byte t x width x S.

| op | S=1 | S=2 | S=4 | S=8 | S=16 | S=32 |
|---|---|---|---|---|---|---|
| LDS | 2.00 | 4.00 | 8.00 | 16.00 | 32.00 | 64.00 |
| LDS.64 | 4.00 | 8.00 | 16.00 | 32.00 | 64.00 | 64.00 |
| LDS.128 | 8.00 | 16.00 | 32.00 | 64.00 | 64.00 | 64.00 |

The 4 B row holds on GB202 too. With the no-yield bit set an LDS stream runs at about 12 cycles per instruction [E0364].

**Latency in cycles is rt = base + step x (P - 1) + 2P x (min(S, 32/P) - 1).** The base is 23 cycles and the step 3 on B200 and B300, and 28 and 4 on GB202. A 16 B access never sees worse than an 8-way conflict [E0364].

| width | part | broadcast | S=1 | S=2 | S=4 | S=8 | S=16 | S=32 |
|---|---|---|---|---|---|---|---|---|
| 4 B | B200 and B300 | 23 | 23 | 25 | 29 | 37 | 53 | 85 |
| 8 B | B200 and B300 | 23 | 26 | 30 | 38 | 54 | 86 | 86 |
| 16 B | B200 and B300 | 26 | 32 | 40 | 56 | 88 | 88 | 88 |
| 4 B | GB202 | 28 | 28 | 30 | 34 | 42 | 58 | 90 |
| 8 B | GB202 | 28 | 32 | 36 | 44 | 60 | 92 | 92 |
| 16 B | GB202 | 32 | 40 | 48 | 64 | 96 | 96 | 96 |

Padding a 16 B access out of conflict is worth up to 56 cycles per instruction. Broadcast throughput has not been measured cleanly, because the broadcast cells read about 0 cycles per instruction, a timing-window artifact, not a free broadcast [E0364, E0021].

- **Timing alone shows 32 banks of 4 B** [E0364]. Strides that are not powers of two cost exactly 2 x gcd(S, 32) cycles per instruction, so S = 3, 5, 9 and 33 run at 2.00, while S = 6, 12 and 24 run at 4.00, 8.00 and 16.00. An array of 16 banks of 8 B would make stride 3 cost 4.00.
- **Stores add a fixed +2 cycles** at H = 1: STS costs 4.00, STS.64 6.00 and STS.128 10.00. Above H = 2 the store and load curves are identical [E0364, E0371].
- **Allocation size is free.** The same cubin with 1, 32, 48, 64 or 96 KB allocated gives bit-identical elapsed times at 23.00 cycles, so opting in past 48 KB costs occupancy, not latency [E0368]. One CTA can get 232,448 B (227 KB) on B200 [E0413].

### What one SM sustains

| warps | LDS cy/op | B/cy | LDS.128 cy/op | B/cy | STS cy/op | B/cy |
|---|---|---|---|---|---|---|
| 1 | 2.00 | 64.0 | 8.00 | 64.0 | 2.81 | 45.5 |
| 2 | 2.00 | **128.0** | 8.00 | **128.0** | 2.81 | 91.0 |
| 8 | 7.69 | 133.2 | 30.13 | 136.0 | 7.56 | 135.4 |
| 32 | 29.50 | 138.8 | 114.13 | 143.6 | 29.25 | 140.0 |

The cy/op columns are each warp's cycles per instruction, and the bytes-per-cycle columns are the whole SM's rate, for one block per SM with its warps aligned by a barrier and the no-yield bit clear. B300 reproduces every row [E0365, E0371]. **Two warps saturate the array** at 128 bytes per cycle whatever the width, and LDS.128 gets there at a quarter of the instruction rate, so bytes are the limit, not instructions. The two warps sat on different SMSPs. A pair on one SMSP is untested. GB202's SM ceiling was not measured. Readings above 128 bytes per cycle at 4 or more warps are estimator skew, because each warp's window undercounts the span of all warps, while the W = 1 and W = 2 LDS cells are exact. The STS cells at 1-4 warps are MIO acceptance rates, not drain rates, and W = 4 reads 199.8 bytes per cycle, above the ceiling. Drained, one warp's STS runs at 4.00 cycles, which is 32 bytes per cycle [E0364, E0045]. By 8 warps stores reach the load ceiling, so the +2 cycle adder is a per-warp issue effect. On B300 one warp's back-to-back same-address L1-hit `LDG` is accepted at about 2 cycles per op for its first 16 ops or so and then at exactly 4.00 cycles per op, the same pattern as `STS`, while spread-address `LDS` stays at 2.00 cycles per op to a depth of 64 [R0006].

**`ldmatrix` has no return path of its own.** `LDSM.16.M88.4` tracks LDS.128 exactly, at 8.00 cycles with one warp and 7.94 (129 bytes per cycle) with two [E0371]. At 32 warps an SM reads as issuing about 1.08-1.12 LDS and 1.07-1.09 STS warp instructions per SM cycle on both parts, but those readings include 5 to 12 % estimator skew, and the sustained rate is 1.0 per cycle, which is 128 bytes per cycle [E0365].

### ldmatrix, stmatrix and movmatrix

| op | B200 and B300 | GB202 |
|---|---|---|
| `LDSM.16.M88` x1, .2, .4 | 23, 25, 29 | 28, 30, 34 |
| `LDSM.16.MT88` x1, .2, .4 | 23, 25, 29 | 28, 30, 34 |
| `LDS.128` on the same 512 B per warp | 32 | 40 |
| `MOVM.16.MT88` | 2.00 | 2.00 |

The round trip is base + 2 x (x - 1), because each matrix is one 128 B wavefront through the ordinary bank array with a free address permutation. Transpose is free. In throughput LDSM.x4 and LDS.128 are one op, at 8.00 cycles [E0366]. Both distributions were checked value by value as permutations.

**Row pitch is the real cost.** Following the 16 B conflict law, a row pitch of 16 B costs 29 cycles, 32 B costs 37, 64 B costs 53, 128 B costs 85 and 256 B costs 85, while a 48 B pitch is conflict-free. A tile whose row pitch is a multiple of 128 B costs 85 cycles instead of 29, or 2.9x [E0366].

Three forms from nvcc 13.4 compile on sm_100a, sm_103a and sm_120a, and ptxas refuses them on sm_90a: `LDSM.8.MT1616[.2]`, `STSM.8.MT168` and `LDSM.U6x16P32TO8.M816` (a 6-bit-packed source unpacked to 8 bits on the way out). Their cost is not measured [E0366].

### Shared-memory atomics

- `ATOMS.ADD`, `EXCH`, `MIN.S32` and `OR` all cost the conflict-free LDS latency + 3 cycles. `ATOMS.CAS` costs 4 more [E0046, E0367].
- **Same-word contention costs exactly +2 cycles per contending lane.** As G goes from 1 to 32 lanes per word the cost reads 26, 28, 32, 40, 56 and 88 cycles on the data-center parts and 31, 33, 37, 45, 61 and 93 on GB202, following base + 2(G - 1). A full warp on one word drains at 64 cycles, like a 32-way bank conflict, while the plain LDS control at the same addresses stays at 2.00 because one shared address is a broadcast [E0367, E0046].
- The issue-rate arm reads a flat 2.81 cycles per instruction on the data-center parts, because a burst fits in the MIO queue, about 28 entries deep [E0045]. GB202's queue is about 16 deep, so the arm reads 4.00 through G = 4 and then 6.06, 11.06 and 21.06. Read the latency arm.
- The no-return form `ATOMS.ADD RZ` does not follow that burst: it runs a short front window at about 2.4 cycles per op and then exactly 4.00 cycles per op, the `STS` pattern, in one B300 run [R0016 B300].
- **`ATOMS.POPC.INC.32`**, which ptxas emits for an `atomicAdd(&s[i], 1)` whose result is unused, costs 2.00 cycles per instruction both with one lane per word and all 32 lanes on one word, because warp aggregation removes the contention. That is 32x faster than the 64 cycles the general form takes for a full warp on one word when drained. Reading the old value forces the general form [E0367, E0046].
- On nvcc 13.4 the native shared atomic is 32-bit integer only, covering ADD, AND, OR, XOR, MIN, MAX, INC, EXCH, CAS and POPC.INC.32. f32, `__half2`, `__nv_bfloat162` and every 64-bit op become an `ATOMS.CAST.SPIN` retry loop in a `BSSY`/`BSYNC` region, with the retry flag in a predicate on Blackwell. The costs above apply only to the integer family.

## L2 structure

### Two partitions

The L2 is two **partitions**, one per die on B200 and B300 [E0477, E0479, E0483, E0484]. A physical-address hash picks each line's **home** partition. Each SM is **affine** to one partition, its near partition, with affinity per GPC and half the GPCs on each side [E0504, E0494, E0507]. About 46 % of an SM's own private pages land far [E0477, E0479]. Over smids 0-79 the two classes repeat with period 16, with 8 near and 8 far smids in each period, in runs of 2 to 6 smids made of whole TPC pairs, so smids 2k and 2k+1 always agree [E0458, E0477]. The pattern exists because smids are numbered round-robin over GPCs and each GPC faces one side [E0504], not because of a dispatch order (see [placement](placement.md)). A contiguous smid threshold, such as `smid < 74` or `< 80`, therefore classifies only 0.554-0.595 of SMs, against 0.5 by chance [E0458]. Do not compute the side from smid. Launch one block per SM (a grid equal to `%nsmid`), measure each SM's side once in the context that will use it, cache it as a side byte, and gate on that byte [U].

- The map from smid to partition is local to a context. Across two boards it was neither equal (agreement 0.486) nor flipped (0.514), although the 14 measured GPC classes were byte-identical and affinity is constant inside each GPC. Differing floorsweeps are the likely reason [E0507]. The map was identical across 4 B300 containers and agreed at 0.76 across one B200 pair [E0478]. Measure an SM's class in the context that uses it.
- **There are two maps, not one.** The load-path replication class belongs to the SM, because rotating the addresses leaves every SM's class unchanged (agreement 1.000 against 0.459, 0.811 and 0.485 for an address explanation) [E0484]. The home is chosen by the address [E0458, E0477].
- **A partition is not a die label.** The monolithic H100 shows the same structure, with a crossing costing 213-221 cycles on atomics and +173-181 on the fill, against +417-431 and +366-388 on B200 and B300 [E0478].
- On GB202 the uncontended returning atomic does not make half the SMs far. The far fraction ranges over 0.037-0.883 with no line at 0.5, and the 5th and 95th percentiles are 410.5 and 510.0 cycles per link, a ratio of 1.24x against 2.7x on B200. E0488's home law fits GB202 at 0.507, which is chance. Warm `.cg` hits take 390.9 cycles per link at 2350 MHz, from one container and one probe [E0495]. GB202's partition count is not established.

### Home law

**B200 home side = parity of VA bits 12, 13, 14, 15, 17, 18, 19 and 20, xor o(page)**, where o(page) is an orientation bit of the physical 2 MiB page [E0525, E0507, E0530]. o(page) is not computable from the virtual address, is redrawn whenever the allocator hands out new pages, and can differ between pages of one buffer. Whether a line is replicated also xors in the side of the reading SM. Measure o per page, in the same batch item, one entry of a `run_cubin_batch` call.

- The home granule is exactly 4 KiB on B200 and B300. All 32 lines of a page share a home, and 0 of 136 lines were ambiguous [E0488]. No bit below 12 changes it.
- The law is the only fit, out of all 2^14 bit subsets, to 180 line observations from 4 containers. Further scan, certification, retrodiction and mixed-partition items confirmed it [E0525]. Bit 16 is not in it and bit 19 is. On B300, E0495's in-page fit is `1 xor b12 xor b13 xor b14 xor b15 xor b17 xor b18`, which reads bits 19 and 20 as absent. B300 has not been re-fitted, so its bits 19 and 20 are unsettled.
- Across 2 MiB pages no linear function of VA bits 7-25 fits, so compare homes inside one page or measure them [E0495]. A design holding only some bits constant got a perfect 50/50 split on 640 lines.
- The map from address to home is redrawn between items of one batch, with 62.5 % agreement over 768 units, while each item fits `aff[smid] xor home[unit]` at 1.000 [E0507]. Never join address-keyed planes from different items unless they share a trusted session [E0517]. Labels from `discard.global.L2` and from a real 512 MiB flush agree on 592 of 592 SM-page blocks [E0488].

### Slices [E0499, E0533]

An LTS is one L2 slice instance, the unit that NCU counts as `lts`.

| part | LTS instances | built L2 | `.cg` read, chip B/cy | per slice | write, chip B/cy | per slice |
|---|---:|---|---:|---:|---:|---:|
| B200 | **184** | 126.500 MiB = 184 x 704.000 KiB | 9036 | 49.1 | 4156 | 22.6 |
| B300 | **184** | 126.500 MiB | 9143 | 49.7 | 4008 | 21.8 |
| GB202 | **64** | | 2844 | 44.4 | 1695 | 26.5 |

The build size is the driver's L2 attribute (132,644,864 B) [E0499, E0533], and the count is NCU's per-instance rollup, exact to five decimals, and an H100 check shows the instance is one slice (80 x 640.000 KiB = 50.000 MiB) [E0533]. The per-slice rates are averages over a 37 MB stream, not port limits, and writes in it run at 0.7-0.8 sectors per cycle per slice.

**The slice hash on B200** [E0525]. The granule is 256 B, because address bit 7 is not in the hash. Bit 9 is not in it either, while bits 8 and 10-20 all enter, so an aligned 1 KiB block holds two slices in an A, B, A, B pattern. Inside a 2 MiB page the input is 12 bits, `q = (1 KiB block index) << 1 | b8`, which gives 4096 classes of 4 lines each. One 128 B line is served by exactly one LTS instance. A far line is charged on two, its home and its replica, at exactly 50/50.

- The home bit splits the 184 instances into two disjoint sets of 92. An even sweep restricted to one home class from one CTA leaves 92 instances at exactly 0 [E0525]. The index inside a partition is not `q mod 23`, `mod 92` or `mod 184`: a birthday scan of 2970 pairs gives a same-slice rate of 1/124 pooled and 1/113 on non-replicated items, consistent with 92 instances per class and against a shared pool of 184.
- A congruence class does not isolate a slice, because the rate is flat in stride from 1 KiB to 1 MiB [E0499]. A throughput knee cannot count slices because the SM side binds at about 24 units [E0500].
- The in-page class map is not a function of bits 8-20 alone. Two pages of one allocation share 5.2 % of same-class pairs, so physical bits from 21 up enter. Items with the same allocation shape replay exactly (8,386,560 of 8,386,560 pairs) while different sizes agree at 0.04-0.23 against a chance rate of 0.008 [E0530]. The structure is the same on every page but the membership is not, and an NCU certification cannot label a run-batch plane (0 of 15).
- On B300 the count of 184 units, the build size, the even-stream profile and the capacity are measured. NCU's slice aggregates show at least one slice at half the mean load, because the least-loaded slice carries 0.4995 of the mean, but not how many such slices there are or where. A partial census of 32 candidate slices found no light slice in either repeat [E0638]. The hash, the 92 + 92 split, the light-slice census and the slice-to-DRAM map are not measured.
- **On GB202 the two SMs of each aligned pair {2k, 2k+1} have L2 latency medians within 2.5-3.0 cycles of each other**, over four maps of 188 SMs. The per-SM medians run from 339.0 to 404.5 cycles, in seven blocks of 24 SMs and one of 20. In the four SMs sampled, each SM's distribution is single-peaked and about 80 cycles wide. The run recorded no clock, so its board is not known [E0639].

**Light slices on B200** [E0535, E0537, E0630, E0632, E0636, E0648]. Eight slices each carry 0.5105 +/- 0.0033 of an even share, and the 175 bulk slices carry 1.0223 +/- 0.0006 over 117 clean bulk slices, with nothing between 0.52 and 1.02. Per 2 MiB page a light slice holds 11.36 +/- 0.07 units and a bulk slice 22.76 +/- 0.03. No instance is idle. On one chip's labels the light slices are 7, 9, 10 and 12 and 107, 120, 121 and 123, four per side in four cross-die pairs. Where they sit on the die is not established, and their capacity was not measured. The number of slice equivalents, `184 x avg/max`, is 166 over one page and **175.5** over a large range, 87.8 per side, the number for chip-scale arithmetic. For an even stream from all SMs, NCU's `op_read.sum` divided by the requested sectors is 1.5007 +/- 0.0006, so half the lines are read on both sides. In eviction sweeps from 48 to 288 MiB, half-share light slices stay 24 of 24 resident (266 to 282 cycles) up to 160 to 224 MiB, whereas bulk slices evict to 0 or 1 of 24 (570 to 613 cycles) by 112 to 128 MiB [E0630]. E0636 cannot test that split, because the oracle that labelled its bulk targets ran without working barriers and verified no bulk line [E0636]. On one B200 whose dies held 70 and 78 SMs, E0636's light search, run with working barriers over the first 258 of its 511 candidates, found no light line, although E0636 had found light lines at candidates in that range [E0648]. E0636's same-slice oracle, run with working barriers, placed 45 of 48 bulk candidates homed on die 0 in its light band of 16 to 29 hits of 4,096 [E0648]. A 128 MiB `ld.global.cg` stream from 147 SMs evicted all 45, each missing in at least 31 of 32 trials, which neither confirms nor refutes E0630's split [E0648], because a band this common may not mark a light slice [U: inference]. Light slices give a flag no latency advantage below about 17 TB/s of total load, because bulk slices are still on the flat part of the queueing curve. At 16.8 TB/s both kinds read 288, 352 and 384 ns at p50, p90 and p99 [E0630]. Above the knee at about 20 to 22 TB/s, bulk slices saturate first, since each carries about twice a light slice's traffic, while light slices keep about 50 % headroom. At 20.0 TB/s a flag line on a light slice read 308.0, 330.5 and 353.0 ns at p50, p90 and p99, against 342.5, 442.5 and 566.5 ns on a line of unmeasured slice class [E0636]. These are means of two repeats, whose p99 gaps were 202 and 225 ns. The two lines were picked to share the nearest of eight evenly spaced die-0 probe SMs, which is not a measured L2 port [E0636]. E0630's 4-deep polls above the knee agree, at 198 to 262 ns on light slices against 225 to 667 ns on their bulk twin [E0630]. In a 70-SM chain of Residual and RMSNorm layers under about 18 to 21 TB/s of L2-to-SM reads plus a 2D TMA prefetch of 16 B per 256 B row that fetched about 8 TB/s of DRAM rows but delivered only about 0.5 TB/s to shared memory, which E0632 sums as 26 to 29 TB/s, so the L2-to-SM load sat at or just below the knee [E0632, E0630], deduplicated accumulators on a light slice cut the hop by 13 to 18 % in PTX, whose 64-bit adds compiled to ATOMG.E.ADD.64, from 1,726.0-1,740.0 to 1,415.0-1,519.0 ns [E0632]. With REDG.E.ADD.64 in 2-stripe SASS they cut it by 8 to 9 %, from 1,611.0-1,736.0 to 1,470.0-1,603.0 ns [E0632]. [ordering-and-atomics](ordering-and-atomics.md) covers the hop.

**The latency plane on B200** [E0530] resolves **120 latency classes**, and a contention oracle resolves **183 slices** on the page, 92 + 91 by side, consistent with 92 + 92 because the one under-resolved class sits on the deficient side. A class is one, two or three slices of one port (68 + 41x2 + 11x3 = 183) [E0530, E0543], with 70 classes of 12-24 units, 38 of 44-46 and 12 of 66-70. The size bands and the slice counts disagree for three classes, two 24-unit classes and one 70-unit class, which resolve to two slices each, so the size law round(size / 22.4) predicts the slice count for 117 of 120 classes [E0530]. Each 46-unit class is two slices, not one heavy slice (38 of 38). Bit 8 splits no class (<= 0.0030 cycles). The route model and its port geometry are on [placement](placement.md).

**Warm `.cg` hits.** Two adjacent 128 B lines always share a latency class. The block over which every SM is equidistant is 1 KiB on B200, B300 and GB202. There is no VA period below 2 MiB on B200 and B300, and no XOR of up to 4 bits from bits 7-21 fits the map above 0.93, so it is a physical-address hash [E0488, E0493, E0494]. The hit has a per-line offset independent of the SM, range 24-25 cycles (306.1-330.0 on B200 and 311.2-336.5 on B300), flat to +/-0.5 cycles inside each 1 KiB block, and a binary class that depends on the SM and adds +39.1 to +44.8 cycles. That class is one machine-wide split, orthogonal to partition affinity (r -0.04 to +0.09) [E0488, E0494]. An SM affine to the line's home reads a replicated line 5.9-7.0 cycles faster [E0494].

## L2 service classes and copies

### Four ways one line is served [E0490, E0507]

| what the reader finds | B200 | B300 | B200 plane |
|---|---|---|---|
| a copy in its own partition | 278-288 | 283-288 | **286** |
| DRAM fill, line homed in the reader's partition | 592-597 | 586-608 | **623** |
| only copy in the other partition, its home | 654 | 672 | **667** |
| DRAM fill, line homed in the other partition | 970-999 | 998-1062 | **1006** |

In the plane, which holds class medians from one chip, the far toll is +381 cycles on the hit path and +383 on the DRAM path, so 623 + 383 = 1006, and a DRAM fill over an own-side hit costs 337 cycles [E0490, E0507, E0543]. The mode-based re-measurement in the next paragraph reads 304.6 and 378.2 cycles for the DRAM leg and the miss-path crossing, and E0507's medians sit between its mode-band and all-sample values [E0550]. **A cross-partition L2 hit at 667 cycles is slower than a DRAM fill on your own side at 623.** On a line already replicated on both sides the affinity term is 6 cycles (283 against 289), so placement matters little in steady state and cold placement dominates.

**Miss latency on B200** [E0550]. A miss costs **601.6 cycles** on the near die and **979.8** on the far die at 1965 MHz, or 640.8 and 1019.0 with the slow tail. Cold minus warm is **304.6 cycles + B[slice]**, where B is a per-slice term. A miss's SM-side route equals a hit's within 0.15 cycles, so the DRAM leg, about 620 DRAM clocks at 3996 MHz or 155 ns, comes after it. B has an sd of 4.6 cycles and is a per-port pattern of -0.2, +1.2, +2.7 and -3.9 cycles by port index, identical on all four (die, strip) blocks, plus a 12-slot profile with an sd of 3.7 within a port. The three slices of a DRAM unit do not share a miss term, so latency cannot name a DRAM unit. The die crossing on the miss path is **378.2 cycles** (per-slice sd 11.7, range 357.6-409.9), so `cold_far - warm_far = 676.8 = 304.6 + 378.2 - 6.0`.

### Replication and the copy lifecycle

- The crossing is paid only on the fill. After a `discard.global.L2` a far SM pays +361 to +381 cycles, and nothing on the next access (|delta| <= 3 cycles, 6 of 6 containers) [E0479]. **The first cross read is bimodal on the line's home**: it costs +0 cycles if the line is homed in the reader's partition, because a copy is there already, and otherwise about +370 on B200 (654 - 284) and +390 on B300 (672 - 282), with about half going each way [E0490]. Size a cross-partition fill from the split, not from a mean.
- The copy is per partition, so a second SM of the same class pays 0.0 cycles. It is a copy, not a migration [E0483]. Replication costs capacity: after an 80 MB fill by one class, that class reads the probe at DRAM speed while the other class still hits, at 620.8 against 280.7 cycles on B200 and 636.8 against 279.8 on B300 [E0484].
- A footprint homed entirely in one partition streams at the same rate as a mixed one once it is read from both sides. Twenty cells with the instruction stream held identical give 45.17 to 45.79 bytes per cycle per SM on B200 for every home mask, but something other than the home held those arms at that rate, since the same record's contiguous arm, which differs in both its address code and its page set, reaches 81.4 bytes per cycle per SM, so a home limit above 45.6 is untested. Within that bound a stream should not be placed by its home [E0513].

In the table, **home** is the line's hash partition, **issuer** the SM's partition, and **third** the other partition when the issuer is the home [E0490, E0491, E0492].

| operation | home copy | issuer-side copy | third copy |
|---|---|---|---|
| `discard.global.L2` | invalidated | invalidated | **survives** (281-290 cycles) |
| 4 B `st.global` (.wb, .cs or .wt) | **updated in place** | invalidated unless it is the home | invalidated |
| `ld.global.cs`, `L2::evict_first` | invalidated only if issuer is home | demoted or evicted | untouched (63-64 of 64 hits) |
| `L2::evict_last`, `evict_normal`, `createpolicy` hint | **protected** | not protected unless it is the home | not protected |
| plain `ld.global.cg` re-read | unchanged, no re-arm | unchanged | unchanged |
| `applypriority` to evict_normal, normal line | no-op | no-op | no-op |

- **`discard.global.L2` is not a flush.** An SM of the other class hits the survivor about half the time [E0490]. All the lines were clean, so a dirty-line data-loss warning is untested. The issue cost is 17 cycles per line on GB202, 25 on B300 and 27 on B200 [E0362].
- **Stores.** After a single-thread 4 B store to a line resident on both sides, the reader on the home side hits at 274-290 cycles and reads the new value, while the other side pays 643-674 cycles, a cross to the home and not a DRAM fill [E0492]. Data passed from a producer to a consumer and homed on the consumer's far side pays that on every first read after a write phase. CTA placement cannot move it. Full-line and dense stores were not tested this way. E0361's `.wb` readback of dense 8 B stores read as near hits, but that test ran the flavours in a fixed order over one region and cannot separate flavour from order [E0361].
- **Hints.** `evict_first` and `.cs` tag the copy on the requester's side, and `.cs` is weaker because from the far side it kills only replicas. A retention hint protects only the home copy, never a replica. Under an 80 MB fill by its own class the issuer keeps its home-side lines at 282-296 cycles and loses the replicas (645-679), and a plain `.cg` re-read protects nothing (610 and 646 cycles on B200, 608 and 677 on B300) [E0491]. Whether `evict_last` retains more than `evict_normal` is open (284 against 282 cycles on B200, 293 against 296 on B300). When the whole chip prefetches from DRAM with 2D TMA copies of 16 or 32 bytes per 256-byte row, L2-to-SM read contention tracks only the bytes returned to shared memory, 1/16 or 1/8 of the 7.53 TB/s DRAM span. L2 capacity still turns over at the full 256 B per row. That is safe for a two-way-synced streaming window below the insertion cliff at 48 to 56 MiB per die. But it evicts reused L2::evict_first buffers, and unsynchronized, persistently reused 16 MiB per die buffers across turnovers even with L2::evict_last [E0533, E0616, E0621, E0630]. [tma](tma.md#l2-hints-and-promotion) has the details.

### A fresh write and its sector coverage

The near L2 serves a write one 32 B sector at a time, so a fully written first sector reads at plain hit cost and a partial one pays a merge. The far path wants the whole line, so even a full first sector is slower there than a full line [R0053 B300]. The cy/hop values are the elapsed time of one dependent chase hop, so they include the chase loop's own instructions and read above a load-to-use latency (the same loop family carried about 39 cycles of such overhead in R0042), and differences between cells are unaffected [R0042 B300, R0053 B300].

| written part of a 128 B line | near read, cy/hop | far read, cy/hop | source |
|---|---:|---:|---|
| the full line, aligned | 344 | 714 | [R0053 B300] |
| the first 32 B sector only, rest unwritten | 344 | ~1088 | [R0053 B300] |
| half of the first sector, 16 B | 711-738 | 1065-1080 | [R0053 B300] |
| the head word in a partial sector, 87 % of the line covered | 490-493 | 969-984 | [R0053 B300] |

A line head that sits 16 B into its line reads 820-850 cycles on the far side against 714 for an aligned head, even after the line settles, so align a ring stride to 128 B [R0053 B300]. A write leaves its fast copy along its path:

| write | another SM on the write's side (cycles) | reader on the other side (cycles) | source |
|---|---:|---:|---|
| an aligned full line, homed on the writer's side | 340.4-342.5 | 717.4-720.0 | [R0054 B300] |
| a far-homed line | 342.0-342.6 | 329.7-331.1 | [R0054 B300] |

A read invalidates nothing, and a cross-side read replicates the line into the reader's L2 while the home keeps its own, so both sides then serve near cost, while a home-side read leaves the only copy in the home L2 and the other side pays the far hit [R0042 B300, R0049 B300]. A far-side write leaves a writer-side residue: after a home-side read settles the line, a read from the writer's side costs 517-519 cycles per hop against 831-851 cycles per hop on a ring with no writer history, so the residue survives the settle but is not a copy. Full replication still needs a cross-side read [R0049 B300, R0052 B300]. The residue was measured on a ring whose line heads sit 16 B into their lines, so its size on 128 B-aligned rings is unmeasured, and the executing SM moves the far hit by +/-35 cycles while the near hit stays flat within +/-6 cycles [R0052 B300].

### Copies and fills across the dies, on the 2x B200 box

These come from two B200s on an NVSwitch fabric, not Modal, in ns at about 1.96 cycles per ns, with strong loads that skip L1 [E0610, E0611]. Compare atomic times only within one record, because E0611's shorter timing span reads the same atomics 41-46 ns lower, and E0612's atomics read 15-29 ns above E0610's.

| case | observed (ns) | source |
|---|---|---|
| load, line homed on the loader's die | 157-164 | [E0610] |
| first load from the other die | 348-353 | [E0610] |
| later load on the new copy | 160-168 | [E0610] |
| load after a store, `fence.sc.sys` and a signal | refetch +184.9-189.3 ns slower, new value, the reader's copy served it in none of 512 trials per run | [E0610] |
| atomic from the home die, copy on the other die | 185.8-187.6 | [E0610] |
| atomic from the die that holds the copy | -0.5 to +1.8 | [E0610] |
| next remote load after a remote load | no copy serves it | [E0610] |
| far atomic that misses, filling part of its line | 567-573 | [E0612] |
| home load of the sector it touched | 158-164, a hit | [E0612] |
| home load of sector 1 | 324-330, a miss | [E0612] |
| next far load | 518-522, as much as a far load of a line in no L2, so the line costs about 170 ns extra | [E0612] |

[multi-gpu](multi-gpu.md) has what these mean for flags. The partial fill after a far atomic was seen on this box only. An earlier run of E0610's kernel on another pair of B200s saw far atomics miss with no slow far load afterwards [E0612], and a copy of E0612's probe on another pair of B200s saw no partial fill either, with far loads at 664-667 cycles with or without a home pre-touch [E0622]. Measure it before relying on it on another system.

**After a write of less than a sector into a line that is not in L2, the first read of the written word costs as much as a line nothing wrote**, 319-325 ns against 145-165 ns for an L2 hit, which E0616 counts as a DRAM fill of about 165 ns [E0616]. The timing cannot tell a write that does not allocate the line from a partly written sector that the read must complete from DRAM, so the mechanism is not separated. Touching the line beforehand removes the cost [E0616].

| what was written | the written word (ns) | the whole line (ns) | source |
|---|---:|---:|---|
| nothing, for comparison | 312-327 | | [E0616] |
| 1 or 4 B, from the other GPU or an SM of either die | 319-325, as slow as an unwritten line | | [E0616] |
| a full 32 B sector | 153-154, a hit | 326-327, a fill | [E0616] |
| a full 128 B line | 152-159, a hit, and 2 us later | same | [E0616] |
| four sectors loaded, or the line cleared with weak 16 B zero stores and `fence.release.gpu` | 150-165, a hit after any write | | [E0616] |
| an L2 hit, for comparison | 145-165 | | [E0616] |

A pre-touched line lasts until about 56 MiB of other traffic has passed through its die's L2: 64 of 64 lines still hit after 56 MiB and only 1 or 2 of 64 after 64 MiB. Inside a busier launch 375 of 384 survived 48 MiB and 15 of 384 survived 64 MiB. Measure fills in locality-placed memory, because a cold line of a `cudaMalloc` buffer took 429-518 ns against 333-345 ns in a die-0 `cuMemCreate` allocation [E0616].

## L2 capacity

**Built: 126.500 MiB on B200 and B300.** The table gives the capacity held, with one partition measured alone by 16 SMs of one guaranteed GPC and lines picked by home parity. The edge is a single sharp step from 288 to 654 cycles [E0533].

| part | held per partition | cells, containers, arms |
|---|---:|---|
| B200 | **59.00 +/- 0.28 MiB** | 286, 4, 8 |
| B300 | **58.75 +/- 0.25 MiB** | 88, 1, 2 |
| H100 80GB HBM3 calibration, 50.000 MiB built | 24.16 +/- 0.31 MiB | 132, 4, 8 |

The same instrument reads 96.65 % of H100's driver-stated size. Applying that factor gives 61.05 +/- 0.85 MiB per side, or 122.1 +/- 1.7 MiB in total (121.6 +/- 1.8 on B300), but carrying the factor over is an inference. About 3.5 % of the built size is not held (2.6 sd). The cause is open. A traffic-share model that assumes equal 704 KiB slices predicts the first overflow at 60.33 MiB per side and 10 % overflow by 61.66, which brackets 61.05. That is conditional agreement, not an independent check of the transfer from traffic to storage, and it does not identify the cause of the gap [E0535].

- Displacement is charged per 128 B line, not per sector, because one sector or four per line give the same edge (59.00 +/- 0.35 against +/- 0.28) [E0533].
- **A wrong home-parity mask looks like a smaller cache.** On B200 the masks 0x01, 0x03, 0x1E3 and 0x1FF alias and read the edge about 30 % low, while 0x1EF (the law), 0x13, 0xEF and 0x1F3 give the sharp 59 MiB edge. Publish a mask scan with any hash-filtered capacity [E0533].
- **A lookup miss is not a DRAM fetch.** At 16-48 MB the footprint is fully resident, with DRAM traffic of one lap, while 32 % of L2 read-sector lookups miss and the L2 sees 1.16x the sectors L1 sent [E0474]. Build capacity claims on `dram__bytes_read.sum`, not the lookup hit rate.
- **The replacement variable is insertions, not footprint.** With nested fills the same 96 MB cell reads 30.8 % to 98.1 % displacement depending on what L2 held first. Descending always displaces more than ascending [E0459].

**Capacity by reader shape** [E0474, E0484]. A footprint read from one side needs one home slot plus a replica for its far-homed half, a line read from both sides needs two, and one SM's footprint must fit in its own partition.

| shape | measured |
|---|---|
| full grid, one reader side per line | resident at 80 MB (0.9 % miss per lap), 7.5 % at 84, 12.6 % at 88, 70 % at 96 |
| 32 readers inside one CTA | resident at 80 MB (DRAM = 1.007 x footprint) |
| one CTA pulls the whole footprint | (48, 64] MB |
| every line read from both sides | (56, 64] MB, DRAM 4.0x footprint at 64 and 17.5x at 80 |
| warm probe against a fill by its own partition class | (56, 64] MB on both data-center parts |
| warm probe against a fill by the other class | (96, 112] MB |
| all-SM displacement of a 512 KB probe | (72, 96] MB: 2.6-20 % at 56-72 MB (a reproducible residual, 10 % at 72 MB in one of three runs), 44-72 % at 80, 57-91 % at 88, >= 98 % at >= 96 [E0459] |

The same 80 MB footprint, in the same order over the same 21-23 ms, is fully resident with its 32 readers in one CTA and thrashes 17.5x in 32 CTAs [E0474]. The probe is clean of L1: plain and `.cg` loads read 285.50 and 285.51 cycles on B200 and 289.24 and 289.29 on B300, and `.cg` gets 0 L1 hits in 16384 accesses [E0476, E0485]. Measured in 0.5 MiB steps, the B200 edges are 57.00 +/- 0.70 MiB against a fill by the probe's own class and 76.20 +/- 0.61 MiB with one reader side. B300's one-reader-side edge is 75.40 +/- 0.85. Their ratio, 0.748 against the slot model's 0.750 (0.743 on B300), is a measured mixing factor for these parts, not a general law [E0527]. A one-CTA probe has two edges, because own-partition copies die at S = C/2 and far home copies at S = C, where S is the footprint and C the capacity. Between them the chase reads a plateau of 647-652 cycles per step on B200 across 9 containers, with half the lines hitting the far partition and half coming from DRAM, so normalise a one-class sweep against that plateau and not against DRAM [E0527].

**Reading each line only from its home die holds about 118 MiB across all 148 SMs** [E0635]. Over 32 passes, a die-blind sweep reads 1.21-1.26 times its working set from DRAM at 56 MiB, 6.39-7.48 times at 80 MiB and 11.38 times at 118 MiB (49.4-49.5 % L2 hit). It collapses somewhere between 56 and 80 MiB, where no working set ran. When each die reads only a buffer placed on its own die, 118 MiB holds at 92.4-93.0 % L2 hit and 1.63-2.25 times the working set, by avoiding cross-die replication [U: inference]. A mode that reads a parity-selected half of the 4 KiB granules of those same placed buffers is not a test of routing each 4 KiB granule to SMs on its home die [E0525]. It holds 56-80 MiB at 1.00-1.07 times the working set (95.8-96.5 % hit), and at 118 MiB it reads 3.55-5.76 times at one CTA per SM (83.4-84.9 % hit) and 3.51-3.68 times at five (86.7-88.2 %) [E0635].

After a 256 MB write, the oldest-written 128 MB reads at 737.8 cycles per step on B200 and 753.2 on B300, between that instrument's L2-hit and DRAM anchors (324.6 and 853.1, 314.7 and 859.9), and at 670.3 on GB202 (anchors 389.6 and 922.1). The newest half was not sampled, and on B200 and B300 a far-home hit also reads between the anchors, so how much of the write L2 keeps is not measured [E0460-nevertouched-zero-path]. On GB202 the displacement edge is (160, 192] MB, above the nominal 128 MB: 128 and 160 MB displace 0.0-0.1 %, 176 MB 70 % and 192 MB 100 %. Full-entropy data moves it by one rung, so it is not compression. Treat it as unexplained [E0459].

## L2 policies and control

- **`L2::evict_last`** on every load of a full-grid footprint does not move the capacity edge: B200's steady-state miss fraction at 80 and 96 MB is 0.029 and 0.667 with `createpolicy.fractional.L2::evict_last 1.0`, against 0.000 and 0.698 for plain `ld.global` and 0.012 and 0.713 for `.cg` [E0474]. Under an 80 MB fill by the issuer's own class it protects the home copy, never a replica, and `evict_normal` protected the home copy equally well in the same test [E0491]. **`L2::evict_first`** demotes: under a 40 MB fill from the issuer's own partition that leaves the control at 64 of 64 hits, every tagged copy is gone (0 of 64 hits, 584-668 cycles) [E0491]. E0360's flavour ladder, which showed `evict_last` flat at 287-290 cycles and `evict_first` at 108-140, timed the same 512 lines for all four flavours in a fixed order (default, `.cg`, `evict_last`, `evict_first`), so it measured which flavour read the lines first, not retention [E0360].
- **Store flavours.** For a 4 B store to a line already resident on both sides, `.wb`, `.cs` and `.wt` behave the same: the home copy is updated in place and every other copy is invalidated [E0492]. `.cg` stores and full-line or dense stores were not tested that way. E0361 wrote 8 B into every 128 B line of one 32 MB region with `.wb`, `.wt`, `.cg` and `.cs` in that fixed order and timed only 256 lines of each readback. `.wb` read at 281-287 cycles on B200 and B300 and the others at 470-473, close to the mean of a near hit and a far-home hit, and GB202 read all of them at 347. Its "cold" control was read by its own eviction sweep and hit L2 too, so the split cannot be attributed to the flavour, and the `.wb` value is unexplained [E0361].
- **A scattered sub-line store leaves the line's first read as slow as an untouched line's** [E0460-nevertouched-zero-path]. As with E0616, the timing does not separate no allocation from a partly written sector that the read must complete. After 8192 stores of 4 B at a 16 KB stride the first read costs 836.8 cycles on B200 and 874.5 on B300, like lines that were never touched (835.8 and 876.4), while after 8192 full 128 B lines it costs 495.2 and 519.8 and after a contiguous 1 MB write 405.9 and 427.0. Every second read is about 310. A pointer chain built with 8-byte stores is not warm either, because its first traversal pays DRAM latency (822-862 cycles) [E0459]. Add a read pass to any write warm-up.
- E0362's single-line test of `prefetch.global.L2` shows nothing on any part, because its eviction sweep read the target line itself, with only 122 MB of traffic after it, and there was no no-prefetch control [U: re-analysis of E0362]. The 348 cycles on GB202 is a line that was still resident, and the 669-698 cycles on B200 and B300 matches the far-home hit class [E0362]. On GB202 a `prefetch.global.L2` sweep with a short lead partly warmed a GEMV stream, at 49.4k cycles against 54.3k without it and 22.2-22.4k fully warm [E0076], but in a launch chain the L2 refused these hints against the previous launch's read-hot data [E0332]. B200 and B300 are untested. The true SASS `CCTL` and `CCTL.I` are not reachable from PTX. GB202 promotes about 64 B on a demand miss, since X + 32 hits at 346 cycles and X + 64 misses at 776. It does no adjacent-line prefetch [E0359]. B200 and B300 were not measured, because the probe was contaminated [E0359].

## Bandwidth

### Per SM and per path

In the B/cy/SM column, a two-value cell gives B200's first and B300's second.

| path | B/cy/SM | source |
|---|---|---|
| LDS, 128-bit | 117.8 and 120.8 (32-bit 85 and 88) | [E0352] |
| LDG L1 hit | 84.2 and 85.7 at 256 threads per SM (512 threads -26 %, 1024 -52 %; 32-bit 44 and 45) | [E0352] |
| shared memory, two or more warps | ~128 | [E0365] |
| LDG from a 37 MB L2-resident set, all SMs, 8 loads in flight | 98.9 and 98.9 delivered (28.0 and 29.6 TB/s), of which only 19-20 % of requests reach L2 | [E0498, E0499] |
| `.cg` with L1 bypassed, same set | **60-64** on B200 (9.0-9.5 kB/cy chip, about 17.7-18.8 TB/s) and 59-62 on B300; GB202 15 (2.8 kB/cy) | [E0498, E0499, E0513] |
| `LDG.E.128.STRONG.GPU` (L1 bypassed), 32 warps per SM, each CTA re-reading its own 128 KiB, at boost | **73.6-74.6** on B200 (21.3-21.6 TB/s) and 71.5-71.8 on B300 (21.5-21.6 TB/s) | [E0589] [U: re-analysis of E0589] |
| `.cg`, 148 distinct 64 KiB windows | 67-68 | [E0513] |
| `.cg`, whole grid on one 64 or 256 KiB window | 79-81 on B200 (23.1-23.7 TB/s), 73-75 on B300, so same-line merging is worth +18 % | [E0513] |
| `.cg`, one CTA per SM on one shared 2 MiB block | 84.4 at 256 threads per CTA, 79 at 512 | [E0501] |
| one SM alone, LDG | 122.7 on a 256 KB ring, 110.9 on 48 MB, 43.0 on 448 MB; `LDG.E.128` 125.8 on B200 | [E0480, E0585] |
| one SM, TMA and `LDG.E.128` together while both run | 124.5-126.2 on B200; in E0635's one-SM run, TMA plus eight LDG warps read 116.1-116.6 (228.1-229.1 GB/s) | [E0620, E0635] |
| LDGSTS (`cp.async`), 8 warps | 85.8 and 87.2 (GB202 31.8; one warp 43.4 and 43.3, GB202 30.4) | [E0396] |
| store to L2, one SM | **32.0**, the port limit | [E0462, E0480] |

- The all-SM LDG figure mixes L1 and L2, because 37 MB over 148 SMs is L1-sized. The `.cg` rate, which skips L1, is a stream rate, not a port limit: 32 warps per SM of `LDG.E.128.STRONG.GPU`, which also skips L1, read 21.3-21.6 TB/s on B200 [E0589].
- The read rate needs 8 independent loads in flight per thread: on B200, U = 1, 2, 4 and 8 give 54.6, 70.9, 90.7 and 98.9 bytes per cycle per SM [E0498]. 32-bit reads halve L2 read throughput, because the read path is limited by requests below 128 bit [E0351, E0462]. The rate scales near-linearly with CTAs, at 53.5 bytes per cycle per SM with 2 CTAs per SM and 95.7 with 5 [E0351].
- **E0351's footprint ladder does not measure footprint.** It reads 15.2, 19.5, 24.1, 26.9, 20.7 and 19.1 TB/s on B200 at 8, 16, 32, 48, 64 and 96 MB [E0351], but its kernel runs all of the 8 and 16 MB cells, 28 % of the 32 and 64 MB cells and 4 % of the 48 and 96 MB cells in a tail loop with one load in flight per thread, and each SM rereads the same addresses on every pass, so the 8-32 MB cells (55-221 KB per SM) are mostly L1 hits [U: re-analysis of E0351, E0462, E0499]. A kernel with no tail and every warp busy reads 98.9 bytes per cycle per SM at 37 MB and 95.2 at 74 MB, so there is no 23 % capacity loss at 64 MB [E0498]. The drop at 96 MB is the only cell free of both confounds, and no DRAM counter checked it. No clean all-SM L2 read rate below 37 MB exists, because E0498's 9.2 and 18.5 MB cells left 75 % and 50 % of warps idle [U: re-analysis of E0498]. With `.cg`, 64 KiB of distinct data reaches 95 % of the 37 MB `.cg` rate [E0500]. The LDGSTS figure is a single point at 8 warps, and whether a wider burst of L1-hit LDGs beats 84 bytes per cycle is open.
- **`cp.async.cg` costs a large constant over `.ca` that the source window does not change**: +292 cycles on B200, +297 on B300 and +286 on GB202 in one run, and in a second run an 8 MB window cost exactly what a 64 KB window did on each chip (`.ca` 141 and `.cg` 429 cycles at both windows on B200), so it is not the L1-to-L2 step [E0396]. On B300 the second run read +230, so the size of the gap there moves between runs. Pipelined issue rate is unchanged, so the penalty is exposed latency, and on B200 eight outstanding 16 B ops cost 103 cycles against 101 for one. Below 16 B per lane LDGSTS is issue-limited, at 50.3, 47.1 and 61.1 cycles per op for 4, 8 and 16 B on B200, and one `commit_group` plus `wait_group 0` per op costs 86.8 cycles on B200 and B300 against 11.1 pipelined [E0396].
- **The all-hit L2 read bandwidth runs on the L2 clock.** Across power-capped and boost states, with the L2 clock at 1363-1984 MHz, the bytes per L2 cycle stay within 0.6 % while the bytes per SM cycle move by +27 to +39 %. 148 CTAs that each re-read a disjoint 128 KiB move 57.5-59.3 B per slice per L2 cycle, which is 10.6-10.9 kB per L2 cycle, or up to 11.1 kB at 112 CTAs [E0589].
- **About 20.4 TB/s is the L2 read rate of one LDG access pattern, alone or with TMA, on 148 SMs, not B200's L2-to-SM limit.** Eight LDG warps per SM alone read 20,378-20,435 GB/s from L2, and adding TMA changed the total by -0.60 % to +0.92 %, to 20,313-20,624 GB/s. On the 70 SMs of one die the change was -0.34 % to +1.55 %, from 9,886-9,905 GB/s for the LDG warps alone to 9,872-10,059 GB/s [E0635]. Each SM reread its own slices of its die's buffer, so these are the rates of that access pattern. On one B200 whose dies held 70 and 78 SMs, at an SM clock of about 1,964 MHz, all 148 SMs read with that pattern in one 2.5 ms window [E0649]. There a TMA ring of 12 copies of 16 KiB in flight per SM moved 21.2 TB/s, 5.2-5.4 % more than E0635's 8-warp LDG load alone at 20.1-20.2 TB/s [E0649]. That lead is over one shallow LDG pattern, not over LDG in general: in E0589, 32 warps of `LDG.E.128.STRONG.GPU` per SM read 21.3-21.6 TB/s on B200, within about 1 % of that record's own ring of 8 TMA copies of 16 KiB (21.1-21.3 TB/s), and no run has compared a deep LDG load with the 12-copy ring [E0589, E0649].
- **Cross-GPU peer-L2 caching, HBM contention and remote write allocation.** Over NVLink5, weak peer loads cache only in the reading SM's own L1 (never local L2), single-die local HBM reads slow beside P2P writes, and 4-byte STG.SYS or multimem.st bypass a cold peer L2 while 128-byte stores, 4-byte REDG and cudaMemcpyPeer allocate it; see [multi-gpu](multi-gpu.md) [E0622, E0628].

### Sparsity, hot lines and merging

**Sparsity is free on the L2 path up to a 4 KiB period.** With `.cg` loads (L1 bypassed), U = 8 and the same 37 MB of touched 128 B lines, touching 128 B of every 256 B, 1 KiB, 2 KiB or 4 KiB, or 256 B of every 1 KiB, streams at 60.2-62.0 bytes per cycle per SM on B200, as dense does, over address spans up to 1.2 GB [E0498]. Periods above 4 KiB and larger spans were not measured on the L2 path. The plain-`LDG` table below is mostly L1 hits, because only 19-20 % of its requests reach L2 [E0499]. Its 8 KiB and 16 KiB rows ran with 50 % and 25 % of warps idle, on sets of 18.5 and 9.2 MB that fit in L1, so they say nothing about L2 [U: re-analysis of E0498].

| pattern, plain `LDG`, mostly L1 hits | B200 | B300 |
|---|---|---|
| dense | 98.89 | 98.91 |
| 128 B of every 1 KiB | 99.79 | 99.70 |
| 128 B of every 4 KiB | 99.54 | 99.72 |
| 128 B of every 16 KiB against matched dense | 59.07 against 59.01 | 59.41 against 59.09 |

Writes do not depend on sparsity either, at 26.5-28.1 bytes per cycle per SM on B200 and 9.01-9.03 on GB202 over eight patterns. With plain `LDG`, two 128 B lines per period cost about 10 %, but with `.cg` they cost nothing (61.96), so that cost is on the L1 path [E0498].

**One hot 256 B unit delivers about 381 bytes per cycle chip-wide** (0.75 TB/s on B200) with `.cg` from the whole grid, about 8x a slice's balanced share. Distinct units add linearly: 381, 364, 380, 369 and 337 bytes per cycle per unit for 1, 2, 4, 8 and 16 units, and 256 units (64 KiB) reach 8569 bytes per cycle, 95 % of the 37 MB ceiling [E0500]. Of 32 spacings from 256 B to 4 MiB between two hot units, only **d = 512 B** conflicts (0.64x on B200 and 0.66x on B300).

**Same-sector reads merge in a GPC-side coalescer** [E0515, E0518, E0520]. Concurrent reads of one sector by SMs of one GPC become one L2 request before reaching the slice, so a pair of SMs in the same GPC issues 1.97x the L1 sectors but 0.96-1.03x the L2 requests.

| readers | L2 requests against 1 SM | merge | part |
|---|---:|---:|---|
| 2, one GPC | 0.98x | 2.04x | B200 |
| 4, one GPC | 1.00x | 3.88x | B200 (B300 1.03x and 3.94x) |
| 7, one GPC | 1.95-2.01x | 3.41-3.61x | B200, B300 (and H100) |
| 16, one GPC | 3.82x | 4.13x | B200 |
| 7, seven GPCs | 6.20 to 6.62 to 6.81x | 1.12 to 1.05 to 1.03x | B200 at 3, 9 and 25 NCU passes |
| 7, seven GPCs, disjoint buffers | 6.81x | 1.02x | B200 |
| 10, on one GPC or on ten | 9.88x on one, 9.86x on ten | 1.01x | GB202 |

Eight SMs of one GPC in lockstep, reading 128-bit `.cg` from 2 MiB resident in L2, merge 4.30x on B200 and 3.98x on B300 [E0515]. Inside a GPC the merge is complete for K <= 4 readers and settles at about K/4 requests for K >= 7. A 16-SM GPC still sends about 4 requests per line, so the merge is not one chip-wide funnel.

- Across GPCs the merge is zero. The residual falls as 1/passes, from 0.123 at 3 passes to 0.048 at 9 and 0.027 at 25, because NCU flushes between replays and the seven readers share one cold fill [E0520]. Dilute an NCU ratio with passes and run a disjoint-buffer control in the same call.
- The merge needs the same sector read at the same time: a phase offset of about 1.5 us gives 1.15x. The window closes between 32 and 64 ns. SMs outside the GPC merge 1.05x, while GPC mates 16.2 cycles apart merge 1.96x. There is no per-TPC step. Sixteen simultaneous duplicates collapse to 12.7 and 148 to 58, never to 1, and L1 is not the merging agent [E0501, E0515].
- In time the merge is worth +3.4 % at 256 threads per CTA and +23.9 % at 512 on B200 [E0501, E0502]. A group in one GPC runs 2-3 % slower than the same number of SMs spread out. Aggregate bandwidth stays within +/-3 % whatever the placement [E0520].
- **GB202 does not merge** (1.000 and 1.0002) [E0502]. One GB202 GPC caps L2 egress at **257-265 bytes per cycle**: 16 SMs at 16.1-16.6 each, while 8 SMs reach 226.8 and 7 SMs 206.5, and ten SMs placed one per GPC hold 30.8 each [E0520, E0505]. Do not read the per-SM bytes per cycle of these loops as bandwidth, because ptxas keeps only 2-4 of the 8 loads in flight [E0520].

### Writes

**SM to L2 write is min(32 bytes per cycle per SM, a chip write ceiling)** [E0462, E0480]. One SM alone holds 32.0 bytes per cycle on B200, B300 and GB202, measured by the `%globaltimer` span and by `clock64`.

- **The 32.0 bytes per cycle per SM is a rate port, not a credit pool** on B200 and B300 [E0480, E0481], because E0480 did not run on GB202. One SM holds 31.97-32.01 bytes per cycle from a 256 KB L2-resident ring to a 448 MB cold stream, while the store acknowledge latency moves from 334.7 to 352.3 cycles. 32-bit stores issue 4x the requests at the same rate, and at unroll 8 the warp ramp is 12.226 bytes per cycle at 1 warp, 24.378 at 2 and 32.000 at 4-32 warps. A fixed credit count would predict 30.4 bytes per cycle. The cold arm measured 32.000, and for stores to addresses not rewritten within the kernel no store shape gets above 32 across footprints, widths of 32-256 bit, unrolls, 1-32 warps and three kernels.
- **`STG` and TMA S2G share the port.** In one CTA they sum to 32.1 bytes per cycle (15.9 + 16.2), so bulk stores buy no write bandwidth [E0462].
- **The chip write ceiling is not settled.** The span instrument reads **7.55 TB/s (3849 bytes per cycle) on B200 and 7.99 TB/s (3931 bytes per cycle) on B300**, binds above about 40 writing SMs, and gives 31.99 bytes per cycle with 1 writing SM, 31.83 with 4, 31.88 with 16, 31.47 with 37, 29.84 with 74 and 25.95 with 148 [E0462]. Since 148 x 32 bytes per cycle is 9.3 TB/s, the port and the fabric are separate resources. Other instruments read differently and none is reconciled with it: the slice table above gives 4156 bytes per cycle on B200 and 4008 on B300 over a 37 MB stream [E0499], and TMA S2G from all 148 SMs on B200 gives 29.7-30.0 bytes per cycle per SM, a span of 7.3-7.8 TB/s, when rewriting L2-resident lines [E0585] ([tma](tma.md) has the table). Quote the instrument with the number.
- The ceiling is not an issue-rate effect. Widths of 32-256 bit, unrolls of 2-16, 1-5 CTAs per SM and blocks of 128-1024 threads are all flat within +/-3 %. `STS.128` from the same warps sustains 107 bytes per cycle per SM [E0462]. With all 148 SMs writing 48 MB, narrow writes cost nothing extra: 32-, 64- and 128-bit stores all give 26.1 bytes per cycle per SM on B200 and 25.7-26.7 on B300, which is the roll-off value of the chip ceiling above [E0462, E0351]. The whole grid storing into one 64 KiB window runs at 15.7 bytes per cycle per SM, and 148 distinct 64 KiB windows run at 38.3 (11.15 TB/s) [E0513]. The 38.3 is above both the 32 bytes per cycle per SM port and the 7.55 TB/s chip ceiling above, and B300 (39.5) and H100 show the same excess. In this kernel each thread rewrites each of its addresses 8 times, and each window receives about 512 writes per byte [U: re-analysis of E0513], so either repeated stores to one line merge before the port or the port law has an exception for this shape. That is not resolved, so read these two rates as store instructions retired, not bytes written to L2, and trust only their order.
- **On GB202 the two SMs of an aligned pair {2k, 2k+1} share about 32 bytes per cycle** for L2-resident `STG` and TMA S2G [E0602, E0603, E0639]. A lone writer gets 32.0 bytes per cycle, two writers of one pair get 16.0 each, and writers in different pairs get 32.0 each wherever they sit, on two boards [E0603]. Two writers in different pairs total about 64.0 on the Workstation Edition [Workstation Edition, E0639]. On the Workstation Edition, 94 even SMs writing 94 MiB reach 5.34-5.35 TB/s with `STG` and 4.93-5.24 TB/s with TMA S2G, and all 188 SMs writing 188 MiB, which is DRAM-bound, reach 1.68-1.69 TB/s [Workstation Edition, E0639]. A small grid lands on consecutive smids, so its CTAs share pairs and the grid is held to the pair rate [E0603]. What the pair shares is not identified. GB202 Server Edition's chip write ceiling is about 3.93 TB/s, or 8.5-9.0 bytes per cycle per SM at 188 SMs [E0462]. B200 shows no pair sharing [E0602].
- **On the 2x B200 box small stores drain at the SMs' issue rate.** With all 148 SMs storing into L2-resident regions, timed to their own `fence.release.gpu`, a 1- or 4-byte store and a 32-byte sector written by 32 one-byte lanes drained at 45-49 G instructions per second on the same die and across the dies alike, 303-332 M per SM. Full 128-byte lines drained at 6.19 TB/s on the same die and 4.67 across the dies, 512-byte instructions at 7.73 and 4.74, and weak `st.global` lines at 4.20 and 3.03, while one SM alone drained 42 GB/s with lines and 63 GB/s with 512-byte instructions [E0616]. That is a slope ending at each producer's fence, a different instrument from the span above, so the two are not reconciled.
- `lts__t_sectors_op_write.sum x 32 B` reads exactly 1.5000x the bytes written on B200 and B300 and 1.0000x on GB202 [E0462]. Do not quote absolute write bytes on the data-center parts from it, although ratios are safe.

### DRAM streams

| part | read | write | copy | source |
|---|---|---|---|---|
| B200 | **7.33-7.38 TB/s** (7.40 in a later matched container) | 6.20-6.36 | 6.06-6.11 | [E0348, E0354, E0597] |
| B300 | **7.10-7.27 TB/s** over all cells; 7.15-7.22 with 256-bit loads | 6.41 | 6.32 | [E0348, E0597] |
| GB202 Server Edition | 1538 GB/s, 96.3 % of the 1597.6 GB/s pin | 1537 GB/s, 96.2 % | 1466 GB/s, 91.8 % | [E0463] |
| GB202 Workstation Edition, 256 MiB, three repeats, `%globaltimer` | third to fifth of five timed reads 1,612.6-1,625.4 GB/s; second 1,561.8-1,591.5; first, after writes or fills, 1,546.3-1,752.7, depending on what L2 held | 1,684.8-1,715.5 GB/s | | [Workstation Edition, E0654] |

The B200 and B300 figures come from cyclic 1 GiB streams launched as one wave, timed by the `%globaltimer` span and checksummed, with an NCU DRAM purity of 100.002 % [E0354]. In the one matched pair whose B200 control passed, B300 read 7.17-7.27 TB/s, 0.5-2.5 % below its partner [E0597]. Quote each chip with its board. GB202's pin figure is inferred from other Server Edition boards and from NCU, because that board did not log its memory clock [E0463].

**Measure it right.** Without a purity counter there is no DRAM number. B200's L2, at about 126 MiB, is not LRU. It serves a share of a "DRAM" stream that depends on the kernel's shape: a cyclic wrap over 268 MB was 86 % served by L2 in one kernel, 27 % in a probe with no math and about 2 % in a cp.async kernel [U: our B200 GEMV work]. Report `dram__bytes_read` divided by the duration from the same run next to the aggregate rate, and quote the footprint with the number. Time without the init pass, because an init pass and timed passes in one launch read 15-20 % low as the init's writes finish with 150-580 us of per-block skew inside the timed window [E0348].

- **Width acts through issue cost.** On HBM3e, 32-bit streams lose 8-10 %, and streams from 64-bit to 256-bit lie within 2.5 % of each other [E0348]. The 32-bit loss is a fact about HBM3e, not DRAM in general. 128-bit and 256-bit streams agree within 0.05 % on GDDR7 too [E0463]. `__ldcg` equals plain loads within noise at one-wave occupancy [E0348].
- **Pure writes do no DRAM reads**, so there is no write-allocate at DRAM. Writes reach about 80 % of the pin rate on both parts [E0348, E0354].
- **Sparse reads cost whole 128 B lines.** Reading one u32 per line pulls 2.79 GiB from DRAM, where a model of 32 B sectors predicts 0.75 GiB and whole lines predict 3.0 GiB. B300 reads 2.789 GiB [E0354]. Strides of 64-256 B run at the dense stream's rate of about 56 G lines/s [E0350]. On B200 a random gather of full 128 B lines over a 1 GiB footprint runs at 71-73 % of the sequential rate and is 98 % served by DRAM [E0355, E0354]. The test did not separate DRAM row locality from address translation. A 1 GiB footprint is four times the L1 TLB's 256 MiB reach, and over 32 GiB L1 TLB misses alone cut B200's random 8-byte loads from 48.6 to 36.5 G loads/s, about 25 % [E0656], but the full-line gather over 1 GiB was not split that way. Well past 64 GiB a random gather is bound by L2 TLB misses ([TLB](#tlb)).
- **Whole-kernel figures are lower.** Whole-kernel figures sit below the stream ceiling and move with the footprint, so quote the footprint with any whole-kernel number. A real FP4 expert kernel moving 347.7 MB reaches 2.85-2.94 TB/s [U: an envelope from our B200 GEMV work]. The kernel-shape figures that once stood in for a ceiling are on [known-wrong](known-wrong.md).
- **Bytes in flight** [E0349, E0416]. A single-thread chase reads 396 ns (779 cycles) per hop on B200 and 385-387 ns (782-785 cycles) on B300 [E0349]. That is about 50-80 cycles below the other DRAM chase figures in the latency table, and the gap is not explained. The record labels it warm-TLB and its chain 512 MiB, but the code builds a 256 MiB chain [U: re-analysis of E0349]. That chain fits the L2 TLB's 64 GiB reach and about the L1 TLB's 256 MiB [E0656], so translation explains little of it, but the chain was written just before the chase, so some hops may have hit L2 [U: inference]. One CTA of 256 threads at unroll 8 with 128-bit loads delivers 20.7-20.9 GB/s. At 396 ns that is about 8.2 KB per latency, a quarter of the 32 KB of loads the source puts in flight per CTA, and the SASS consumes the first load before it issues the sixth [E0349] [U: re-analysis of E0349]. The ceiling needs about 5 CTAs per SM (740 CTAs, 24 MB of loads in the source). The bytes actually in flight and the loaded latency near peak were not measured, so no loaded latency follows from these numbers [E0349]. Warp count alone does not set the rate: one 256-thread CTA per SM (8 warps) reaches 41 % of peak with E0349's kernel, while E0416's streaming kernel reaches 52 % at 8 warps per SM and 98 % at 32 [E0349, E0416].
- **A busy SM's other loads wait behind its own traffic.** On the 2x B200 box a flag poll of a line in L2 took 188-200 ns from an SM of a quiet GPU, 268-295 ns from an SM whose 15 other warps streamed L2 loads at 20.1 TB/s per GPU, 359-408 ns with L2 loads and stores at 13.1 TB/s, and 444-494 or 842-910 ns with a large load stream, while a flag round trip between two SMs that ran none of this moved only +41 to +53 ns under the same L2 load [E0613]. With every SM reading its own 384 KiB of L2-resident weights, an SM's own weight reads delay its flag polls by +4.8 ns (LDGSTS weights) to +12.1 ns (4 warps of 16 LDG loads, which move only 8.8 TB/s) at 32 KiB in flight per SM, by +5.5 to +5.7 ns for standard LDG weights and +7.1 to +7.9 ns for TMA copies at that size, by +16.3 to +16.4 ns (LDG) and +21.6 to +23.1 ns (TMA) at 48 KiB, and by more past that [E0615]. TMA weights delay it less than LDG weights at equal throughput, about half as much near the plateau: three 16 KiB copies move 130.7-130.8 GB/s per SM at +21.6 to +23.1 ns, while the best LDG form needs 64 KiB in flight for 130.9-131.0 GB/s at +46.3 to +46.7 ns [E0615]. With a saturating DRAM load stream the delay is a queue on the issuing SM [E0613]. With L2-resident weights it is not a share of the queue: it is a step between 96 and 128 KiB in flight per SM that depends on how the bytes are split, and polling from a partner SM through forwarding did not lower the median sighting [E0615]. [tma](tma.md) gives the in-flight limit. [multi-gpu](multi-gpu.md) covers the poll itself.

**Lossless weight compression trades decode latency for bit-width** [U: our Llama-1B B200 work]. The body-stream rows below come from a persistent 16-layer decode megakernel (`F=4`, SoA128) over a 2.4715 GB BF16 model whose lossless weights take 1.8562 GB, and the uncompressed row from an `F=8` decode megakernel. The last three designs are lossless for BF16.

| design | bits per weight | single step | per token over 16 steps |
|---|---|---|---|
| 4-bit body stream only, no escape fixups, run V9c | | 287.43 us at 8.599 TB/s effective | |
| the same, run V9d | | 303.63 us at 8.140 TB/s effective (`w1536`) | 303.70 us |
| uncompressed | 16 | 345.68 us at 7.150 TB/s raw (`w1280`) | 336.25 us at 7.351 TB/s raw |
| variable-length Huffman, 4096 x u16 shared-memory table | 11.02 | 1136.67 us at 2.174 TB/s effective | |
| `k=8` fixed SWAR, sequential escape lists | 11.48 | 498.29 us at 4.960 TB/s effective | |
| `k=16` even-base register SWAR, direct-indexed 16 B escape slots, a resident shared-memory escape mask, escape fixups before `d_full` | 12.02 | 313.19 us at 7.891 TB/s effective, 3,192.9 tokens per second (`w1792`) | 310.53 us at 7.960 TB/s effective, 3,220.3 tokens per second (`w1280_s16`) |

Over 32 steps the uncompressed kernel takes 348.14 us per token at 7.101 TB/s raw. Huffman decoding makes 128 serial dependent LDS.U16 reads per stage, and the `k=8` design stalls the collector drain. The `k=16` design overlaps its escape FMAs inside the tcgen05 MMA shadow, with a `W12 wait d_empty` time of 23.97 us in a single step and 21.64 us over 16 steps, so it runs only 2.2 to 3.1 % above run V9d's body stream alone [U: our Llama-1B B200 work].

## DRAM mapping

### Rows and units

- **There is no open-row bonus at any spacing.** A cold dependent pair, a read of A then A + d over 64 bases 8 MiB apart with both L2 copies flushed, differs by -15 to +14 cycles at every d from 128 B to 1 MiB, where a same-row hit would save tRP + tRCD of about 50-60 cycles [E0512]. The row map has not been located.
- **Sub-block density is free, and there is no over-fetch.** Full-grid streams confined to chosen 256 B positions of each 1 KiB chunk all run at the same rate, and `dram__bytes_read` divided by touched bytes is 0.902, 0.904 and 0.904 for the 4-, 1- and 2-position sets, with per-channel max/avg 1.088. Asking for one 256 B sub-block fetches 256 B [E0512]. The run-path rates of the thirteen position sets, 7371-7940 GB/s on B200 and 7272-7840 on B300, count touched bytes. About 10 % of those bytes were L2 hits on B200, so the B200 rate backed by DRAM is at most about 7.2 TB/s.
- **There are 64 DRAM units** on B200 and on B300 [E0512, E0527], and **one L2 slice is served by one DRAM unit** [E0540]. A one-slice footprint puts every line on one of the 64 units in 50 of 50 items, with `max/model` 0.9982-1.0165 and the least-loaded unit at 0 in 49 of 50. Light slices obey the same law (22 of 22). In the controls, two different slices give two units (sum/max 2.03-2.27, 6 of 6), and all the lines of a page reach all 64 units (59.5-59.9). The map is `unit = f(slice)`, and it does not depend on the page up to 128 x 2 MiB: `max/model` is 1.0000 at 8 pages, 1.0000 at 48 and 1.0021 at 128, so bits from 21 up do not enter at that scale. Beyond 256 MiB it was not measured [E0540]. The four lines of a 1 KiB block that share a slice also share one unit, and bits 8 and 10-17 move the slice and the unit together [E0537].
- **A partition is consistent with a DRAM half**, but this is an inference [U]. Streaming the lines of one page that belong to one home class reads a `dram__sectors_read` sum/max of 29.5 with a min of 0. Streaming every line of that page reads 58.8 with a min of 544, in one chip and one call [E0543]. These aggregates allow anywhere from 30 to 63 nonzero units, so 32 active units, complementary halves and the unit membership are not measured. A stream restricted to one value of address bit 22 or 23 runs at the full machine rate on B200, 7.00 to 7.26 TB/s against 6.77 TB/s for the unrestricted control, so a coarse address bit cannot isolate one die's DRAM bandwidth [E0353].
- **A single slice's cold miss stream tops out at about 37 GB/s.** It reads 37.3 GB/s (36.0-38.2 over 3 containers x 2) against 161.7 warm, two slices reach 69.3 and four reach 118.7, a light slice reaches 27.5 cold and 132 warm. The floor for 32 KiB is 2.08 us [E0540]. That is about 3x below one unit's 1/64 share of the chip, so the slice binds, not the unit, and why is open.

### The trim model [U]

The model says the part enables 180 of 192 GiB (15/16), which is 60 of 64 units' worth, as 56 full units of 3 bulk slices plus 8 half-populated units of 1 bulk and 1 half-share slice, one per HBM stack. It rests on the anchors above: traffic on every unit (max/avg 1.07, min/avg 0.53, sum/max 59.5-59.9 [E0540]), eight half-share slices, four per die [E0537], one DRAM unit per slice [E0540], and a die's 92 slices with four empty slots, two in each of two ports [E0543]. Its predictions against measurement are min/avg 0.532 against 0.529-0.535, max/avg 1.067 against 1.068-1.076, sum/max 60.0 against 59.5-59.9, units per page on a trimmed unit 34.13 against 33.75-34.00 and on a full unit 68.25 against 67.5-68.5, and a trimmed to full share of 1:2.007 against 1:2.02 [E0540, E0545]. That the eight light slices sit on eight distinct units is not established chip-wide, although four distinct units per side were measured within sampled quads [E0545]. In the channel reading a unit owns 2 HBM3e channels (4 pseudo-channels) and fronts 3 slots, and one disabled channel gives one dead slot and one half-share slot, so 8 trimmed units are 8 of 128 channels or 12 GiB. Nothing counts channels, and "a light slice keeps its full 704 KiB" is not measured.

### Cold tails

- **GDDR7 refresh is visible on GB202.** A stall of +505 cycles (about +215 ns over a 347 ns baseline) recurs with a period of **3148.1 +/- 1.6 ns** and catches 1.2-1.4 % of cold accesses. It runs in one device-wide phase, with a cross-SM phase concentration of 0.709 and 0.755 against a 0.073 floor, and no address bit from 13 to 24 moves it by more than 0.05 of a period. The enriched band of about 0.30 of the period holds 65-68 % of the events [E0509, E0510]. The instrument recovers an injected 8192 ns stall as 8192.1 ns [E0511].
- **HBM3e on B200 and B300 shows no device-synchronous stall between 350 ns and 30 us.** Its slow tail, at baseline + 400 cycles or more, holds 4.06-4.11 % of cold reads on B200 and 4.30-4.31 % on B300 and is independent across SMs, and a cold `.cg` read after a full flush has 9.4 % of reads above 800 cycles [E0509, E0510, E0507]. Near and far readers show the same tail, so the wait is on the DRAM side [E0550]. A flat plateau of about +100 to +500 cycles, a roughly uniform wait of about 250 ns, holds 13.1 % of samples, is the same on every slice (sd 0.23 %) and SM (0.18 %), and adds +39.2 cycles to the mean. Whether this is per-bank refresh is not established [U]. Size a cold pass with the tail included.

## Kernel-level laws

**Staging through shared memory costs two port crossings** [E0522]. A byte staged by `cp.async.bulk` or LDGSTS crosses the 128 bytes per cycle per SM shared port twice, once when the copy writes it and once when LDS reads it, while a register path crosses it zero times. The price is `bytes_per_stage x 2 / 128` cycles. In that kernel it is 68 KiB x 2 / 128 = 1088 cycles per pass per SM, or 14.4 us over 26 passes, against a measured penalty of 10.6 us. The staged build was 9 % slower than per-lane loads, with correct double buffering and no bank conflicts, while a `cp.async` ring of weights used once won at 6.50 against 6.06 TB/s, because it kept bytes in flight without costing registers [U: a probe from our B200 GEMV work]. A tile of decoded operands that must cross the port again to reach the tensor core also loses. Stage when the bytes are reused or the register cost of holding them is the binding limit, not when the register path already hides the latency.

**Group granularity is L2 lines, not elements** [E0523]. A grouped fp8 GEMV on a 32768 x 1024 matrix at TB = 8 in one window takes 26.6 us with a scalar control against 14.3 us for the best KGRP = 128 setting at 448 threads, a bandwidth decision, not an arithmetic one. The sizing rule is on [tensor-cores](tensor-cores.md).

**Keep a TMA prefetch window well below the L2 partition's capacity of about 59 MiB per die.** Keep the outstanding prefetch and the tiles being consumed under the insertion cliff at about 48 to 56 MiB per die [E0533, E0616, E0630]. A synced ring whose TMA loads use evict_normal and whose consumer LDGs use evict_first then keeps 92.1 % of its tiles in L2 at 32 MiB per die [E0635]. At 48 MiB per die it keeps 63.1-67.7 %, or 51.6-56.2 % beside a 16 MiB per die evict_last working set, and a free-running ring keeps 0.0 % [E0635].

**Keep a persistent dispatcher's metadata in shared memory.** Reading it from shared memory instead of global memory made the dispatcher's run 1.74-1.76 times faster with cold DRAM and 1.16-1.18 times faster with a warm L2 [E0637]. The speedup leaves out the staging, which ran before the timer started.

**Warm L2 in a prologue by reducing the loaded words into a live shared-memory sink.** `ptxas` removes every warming load whose value is only cast to `(void)`, leaving 0 LDG in the SASS, while an XOR reduction into shared memory keeps its LDG.E.NA.128, which an `L2::evict_last` warm-up needs [E0637].

## Not known

- L1 associativity, and its capacity under a controlled carveout. Whether `STG` allocates in L1 is unresolved, because the counter shows zero L1 load operations, which does not test allocation.
- The throughput of wide broadcasts on the data-center parts, warp pairs sharing one SMSP's array, and how fast STS, STSM and ATOMS drain at low warp counts.
- For the L2 hash: the in-page map from 4096 classes to 92 instances, its form across pages, B300's hash, split, light-slice census and slice-to-DRAM map, and GB202's partition count.
- For L2 capacity: the 3.5 % gap between held and built size, a light slice's capacity, and GB202's edge above the nominal 128 MB.
- For DRAM: which units each partition uses, whether a unit is a channel, why one slice stops at about 37 GB/s, and the miss levels per 1 KiB block.
- For copies: which sectors a far atomic's miss leaves out of its line, whether a remote atomic from another GPU does the same and why two other B200 pairs did not, whether a sub-sector write into a line not in L2 allocates it, which copies survive full-line stores and by flavour, and why an L2 priority hint re-arms the home copy while a plain hit does not. The mid-band reading near 495 cycles and why one per-access histogram put about 0.97 of its weight near 967 cycles are open too.
- For writes: the chip write ceiling across instruments, why repeated stores to 148 windows exceed the per-SM write port, the roll-off shape between 37 and 148 SMs, why the L2 write counter reads 1.5x on the data-center parts, and what the GB202 SM pair shares.
- The per-SM DRAM memory-level parallelism, confounded by how many loads ptxas keeps live, the bytes in flight near the DRAM peak, and the all-SM L2 read rate below 37 MB and between 74 and 126 MB, measured with every warp busy, no tail loop and a DRAM counter.
- The mechanism of the fixed `.cg` cost over `.ca` for `cp.async` [E0396], and the L2 latency off boost.
