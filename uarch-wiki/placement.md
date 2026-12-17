---
updated: 2026-12-17
---
# CTA placement, occupancy and the SM map

The front end places CTAs (thread blocks) deterministically for a given grid size: consecutive CTAs land in TPC
pairs (two SMs in one texture processing cluster, TPC), a plain launch gives each GPC (graphics processing cluster) one contiguous blockIdx range, and small grids spread across
GPCs instead of packing into a few. Past the resident window it places one CTA about every 0.51 ns [E0414].
The page covers the occupancy limits, where CTAs land, the dispatch rate, wave quantisation, the map
from smid to TPC, GPC and L2 side, the floorsweeping that makes that map per board, and the physical
layout of one B200. The default chip is B200 (sm_100a); B300 (sm_103a) matched on the cells where
both were run, and the RTX PRO 6000 (sm_120a, GB202) is named where it differs. GPC sizes, disabled
TPC slots, the per-die SM split and the side map are per-board observations, so measure them on the
board in front of you.

## Limits per SM and the occupancy formula

On B200 and B300 the number of resident CTAs per SM is the smallest of four limits: the CTA slots,
the warp slots, the registers and the shared memory.

```
CTAs/SM = min( 32,
               64 / ceil(block/32),
               65536 / (REG * 32 * ceil(block/32)),
               233472 / (dynamic_smem + 1024) )      [floor divisions]
```

The formula is exact in 34 of 34 measured cells on each part, where `REG` is the cubin's declared
count from `cuobjdump -res-usage` [E0413]. All the cells use one kernel shape, so heavy barriers or
clusters may hit a limit the ladder never asked for. The register allocation granule is not
resolved, because rounding `REG` up to a multiple of 8 changes no cell [E0413]. Each CTA also holds
1,024 B of reserved shared memory, so the SM capacity is 1 KB above the largest dynamic request
[E0413, E0419].

- **Small blocks cap occupancy.** A 32-thread block caps warp occupancy at 50 %, because the 32 CTA
  slots hold one warp each out of 64 warp slots [E0413]. On GB202 the cap is 24 of 48 [E0452].
- **GB202 has fewer slots.** It has 24 CTA slots and 48 warp slots, and blocks of 64-512 threads all
  reach exactly 48 warps. Its register law is not measured, and its 65,536 registers come from two
  flat rungs only [E0452].
- **A requested shared-memory size that is too large fails, and it is not clamped.** On B200 and
  B300, 232,448 B launches and 233,472 B is refused. On GB202, 101,376 B launches and 114,688 B is
  refused [E0419, E0452]. The error is `CUDA_ERROR_INVALID_VALUE`.
- **An empty dynamic request does not wrap.** Storing to `extern __shared__` with 0 dynamic bytes
  requested gives `CUDA_ERROR_ILLEGAL_ADDRESS` (700) [E0413].

Worked example, computed here from the formula. On B200 a block of 256 threads with a declared
`REG` of 40 and no dynamic shared memory: the block has 8 warps, so the warp limit gives 64 / 8 = 8
CTAs, the CTA-slot limit gives 32, the register limit gives 65,536 / (40 x 32 x 8) = 6.4, floored to
6, and the shared-memory limit gives 233,472 / 1,024 = 228. The block therefore runs 6 CTAs per SM,
which is 48 warps and 1,536 threads. Raising the declared register count to 48 drops it to 5. A count of 42 gives 6 CTAs if the hardware allocates the declared count but 5 if it rounds up to a multiple of 8, and the measured cells cannot tell which, so check the occupancy of such a kernel on the board [E0413].

## Where CTAs land

A plain launch, without clusters, follows six rules [E0412]:

1. **TPC pairs.** CTAs 2k and 2k+1 land on smids s and s+1 of one TPC (a pair of SMs), at every grid
   measured, on all three parts. Clusters of 2, 4 and 8 keep the pairs, but `__cluster_dims__(1)`
   breaks them and puts consecutive blocks on different TPCs (smid 142, 144, 146, and so on)
   [E0412, E0406].
2. **One contiguous blockIdx range per GPC**, when the grid is no larger than the SM count. GPCs go
   in order of their lowest smid, with B200 and B300's pair-only TPCs 142-147 first. The ranges
   balance TPCs across GPCs, capped by each GPC's TPC count, and inside a GPC the TPCs fill in smid
   order. Small grids therefore spread one TPC per GPC and do not pack: on B200 grid 16 goes to
   142-147 and then to smids 0-9, five GPCs. This rule reproduces all 34 one-wave launches in
   E0412's raw data [E0412]. Its limits: one board per part, small grids of 32-thread CTAs that exit
   at once, and it does not fully capture grids above one CTA per SM.
3. **CTA 0 lands on smid 142** on B200 and B300, with the first six CTAs on 142-147 and stable over
   25 launches in one container, and on smid 0 on GB202 [E0412].
4. **Deterministic, but dependent on the grid size.** Repeats are bit-identical on all three parts,
   in 3 of 3 runs at grids 148, 188 and 512 and 2 of 2 at 4096. On B200 and B300, the order's prefix agrees with the
   grid-4096 order in only 8 of 16 positions at grid 16, 32 of 128 at 128, 108 of 148 at 148 and 414
   of 512 at 512 (388 of 512 on GB202). A persistent layout keyed by smid and tuned at one grid size therefore does not
   transfer to another [E0412].
5. **Blind to the grid's shape.** (148,1,1), (37,4,1), (2,2,37), (1,1,148) and (1,148,1) give
   byte-identical smid sequences when linearised with x fastest, on B200 and B300 [E0419].
6. **Balanced to one CTA.** The maximum minus the minimum number of CTAs per SM is 1 at every grid
   from 256 to 4096, on all three parts [E0412].

Cluster launches keep the TPC pairing but deal clusters in a different order, and the rules at the
SM level are these.

- A lone 8-CTA cluster takes the first four TPCs of one GPC [E0506]:

| GPU | smids of ranks 0-7 |
|---|---|
| B200, B300, H100 | 0 1 16 17 32 33 48 49 |
| RTX PRO 6000 | 0 1 24 25 48 49 72 73 |

Ranks 2k and 2k+1 share a TPC, and a GPC's TPCs sit a nominal 16 smids apart (24 on RTX PRO 6000),
so this set is one GPC, not four [E0506, E0518]. Consecutive clusters go to different GPCs: cluster 1
sits at +2 on every smid and cluster 2 at +4, at C = 8 on B200 and B300 [E0406, E0518].
- On B200 and B300 a 10-CTA cluster lands on exactly `0 1 16 17 32 33 48 49 64 65`, and smids
  142-147 never join a cluster larger than 2 [E0518]. Co-resident 16-CTA clusters are in different
  GPCs, so a 16-CTA cluster labels a GPC and an 8-CTA cluster does not.
- Cluster launches deal clusters in smid order at grid 128 on B200 and B300: 2-CTA clusters take
  142/143, 144/145 and 146/147, then 0/1, 2/3 and so on. A 4- or 8-CTA cluster takes the first TPCs of
  one GPC (`0 1 16 17 ...`), and the next cluster takes the same slots shifted by 2. Only one grid
  size was measured [E0406]. A `__cluster_dims__(1)` launch breaks the pairing and puts consecutive
  blocks on different TPCs (142, 144, 146) [E0406].
- Cluster capacity behaves as a floor that NVIDIA fixes [U], not as the physical GPC size: every
  B200 and B300 board measured offers seven 16-CTA domains, one 10-SM domain and six SMs that only
  take pairs, even though on one B200 the physical GPCs hold 20/20/20/20/20/18/18/12 SMs [E0518,
  E0543]. Never size a cluster from a physical GPC count. [clusters](clusters.md) owns launching,
  cluster sizes and the barriers.

## Dispatch rate and launch overhead

- **Past the resident window the front end places one CTA every about 0.51 ns (1.95 G CTA/s).** It
  measured 0.502-0.517 ns/CTA from grid 32,768 to 2,097,152, ending at 0.5166 ns on B200 and 0.5128
  ns on B300 [E0414].
- **The rate is fixed in nanoseconds.** On L4 (58 SMs) and H100 (132 SMs) it is 0.601 ns/CTA within
  0.05 % of each other, so neither the SM clock nor the SM count sets it. B200 and B300 differ by
  3.4 % in SM clock but only by 0.7 % in ns/CTA [E0414].
- **Inside the resident window placement is parallel.** 2,048 one-warp CTAs all start within 160 ns
  on B200 and 224 ns on B300. Holding each CTA for 2 µs grows the span of B200's start times by
  1.6 % at grid 131,072 and 3.5 % at 32,768, so at those sizes the limit is placement, not
  retirement. At grid 8,192 the span grows by 54 %, from 3,296 to 5,088 ns [E0414].
- **At 2 CTAs per SM null CTAs start only every 1.05-1.07 ns**, whether a 1,024-thread block or a
  96 KB shared-memory request sets the limit. With 296 slots that is about 310 ns per slot from one
  CTA's start to the next [U: re-analysis of E0414], so the limit may be how fast a slot frees and
  refills rather than the front end, and no hold control was run at this occupancy [E0414]. At 6-32 CTAs per SM it is 0.46-0.52 ns/CTA on B200, with
  B300 within 4 %. 1 and 4 CTAs per SM were not measured, so the shape of the slowdown is open
  [E0414].
- **The GPU's own launch overhead has not been measured.** Back-to-back null launches through the
  KernelBox worker take 175-317 µs at the median, and that time is the worker's host loop: the gap
  does not shrink when the first kernel runs longer, and on B200 removing the per-step sync makes it
  slower [E0414]. The GPU-side latency from one kernel to the next is below 168 µs, and exposing it
  needs CUDA graphs or a device-side enqueue [E0414].

## Wave quantisation

Equal-length CTAs make kernel time an exact staircase in grid size, stepping at
SMs x CTAs-resident-per-SM [E0418]. On B200 with blocks of 1,024 threads (2 CTAs per SM, so a wave is
296 CTAs) and CTAs that each run 20 µs, grid 296 takes 20.16 µs and grid 297 takes 40.22 µs. The
steps land on 296, 592 and 888, and the time is flat to 0.2 % inside a wave. B300 agrees to 0.1 %
[E0418]. A 160-SM grid on a 148-SM board runs a straggler second wave, which cost 10-15 % of DRAM
bandwidth in one stream [E0436, E0348].

## The smid numbering

- A **TPC** is the smid pair (2k, 2k+1) on all three parts, and no GPC class splits a pair [E0412,
  E0504, E0518].
- smids are numbered round-robin over GPCs, so consecutive TPCs in smids 0-141 are in different
  GPCs. A GPC's TPCs sit a nominal 16 smids apart, 14 from smid 80 to 135, and 24 on GB202, with
  exceptions at strides of 6 and 32 and of 20 on GB202 [E0412, E0504, E0518]. The blocks of the
  numbering are 0-15 to 64-79 (16 each), 80-93 to 122-135 (14 each) and 136-147 (12) on B200 and
  B300, and 0-23 to 144-167 (24 each) and 168-187 (20) on GB202 [E0412].
- **No smid formula names the GPC.** On B200, `GPC = smid//16` fits 98 of 1,230 within-GPC pairs
  and `(smid%16)//2` fits 406 [E0504]. A GPC label needs a cluster launch or the pair-merge test,
  and the ordering of the smid numbering is a numbering fact, not a dispatch order.
- An SM reads its id with `S2R Rx, SR_VIRTUALSMID`, which is the `%smid` spelling [E0429]. On B300, `SR_SMID` does not assemble [R0029].

## The GPC map

A GPC label comes from a 16-CTA non-portable cluster at one CTA per SM, or one pair at a time from
the pair-merge test. The hardware guarantees that a cluster's 16 CTAs share a GPC, and two clusters
resident at the same instant on disjoint SMs are in different GPCs, because no GPC holds 24 or more
SMs. If one did, a 12-CTA cluster would fit twice and the 12-cluster capacity would exceed the
16-cluster one, which it does not: both capacities are 7 on B200, B300 and H100 [E0518]. Co-residency
of 2-, 4- or 8-CTA clusters proves only that SMs are in the same GPC, and the union-find classes
built from it are not a label source. A latency class, an smid formula and the CTA dispatch order are
not labels either [E0504].

| part | SMs | labelled | co-resident 16-clusters | GPC size | unlabelled |
|---|---:|---:|---:|---|---:|
| B200 (sm_100a) | 148 | 112 (7 x 16) | 7 | under 24 SMs | 36 |
| B300 (sm_103a) | 148 | 112 (7 x 16) | 7 | under 24 SMs | 36, same smids |
| RTX PRO 6000 (sm_120a) | 188 | 160 (10 x 16) | 10 | 12 GPCs, all at least 14 and none at least 28 | 28 |

[E0518]

On B200 and B300 cluster c (c = 0 to 6) is `{2c+2, 2c+3, 2c+18, 2c+19, ...}`. For example, cluster
0 is `2 3 18 19 34 35 50 51 66 67 80 81 94 95 108 109` on one container with a 256-thread block
and 120 KiB of shared memory. The sets were identical across block sizes of 128, 256 and 1,024
threads, across 1-7 requested clusters, and on two B200 and two B300 boards; read the board's own
JSON rather than copying the sets [E0518]. These are the unlabelled SMs:

- **B200 and B300 `0 1 16 17 32 33 48 49 64 65`** form a 10-SM cluster domain. A 10-CTA cluster
  lands on exactly these ten, and nothing larger ever does [E0518].
- **B200 and B300 `122-141`** are outside the reference launch, but each joins one of the seven
  sets by sameness. On every board some of them sat inside a one-CTA-per-SM 16-cluster in other
  launches (134/135 on one B200; 130/131 and 136/137 on one B300), and the rest joined at two CTAs
  per SM. The seven classes then hold 18, 18, 18, 18, 20, 20 and 20 SMs [E0518].
- **B200 and B300 `142-147`** are never in a cluster larger than 2. 74 two-CTA clusters fill all
  148 SMs, but the 4-cluster capacity is 33 and the 6-cluster capacity is 22, so the scheduler joins
  these six SMs with no other TPC. Why is not known [E0518].
- **GB202 `0-3 24-27 48-51 72-75 96-99 120-123 144-147`** are exactly the two 14-SM GPCs, which a
  14-CTA cluster covers. On a second board, with no 14-cluster launched, 144-147 reached only sizes
  2 and 6, and that difference is not resolved [E0518].

More launches add no GPC, because the 10-SM domain and 142-147 never join a 16-CTA cluster [E0518].
Clusters cannot show whether these SMs sit inside one of the seven labelled GPCs.

## Binning, the per-die split and MLOPart

Binning sets each GPC's SM count, which can differ between the dies of one chip and between chips.
NVIDIA guarantees at least 70 SMs per die, and MLOPart exposes 70 SMs per side, which hides the
variance and gives every chip the same cluster capacity [U]. SMs above the floor still belong to a
physical GPC [U] but are never offered to a large cluster [E0518], and whether that capacity is a cap below what
the physical GPCs could host is not measured [E0518].

The per-die SM split varies per board. B200 boards have shown 78/70 [E0543], 70/78, 72/76 and 74/74 [E0540] and 76/72 [E0636], and B300 boards have shown 76/72 [R0043] and 70/78 [E0638]. An earlier B300 is recalled at 74/74 from pre-reboot records and peer memory, which no sealed record holds [U]. Never write any
single split as the SKU's. Which GPCs sit on which die varies too. On the one B200 where the question
was checked, all 16 SMs of every guaranteed cluster sat on one die: die 0 held GPCs 1, 4, 5 and 6
with 78 SMs, and die 1 held GPCs 0, 2, 3 and the 12-SM GPC with 70 SMs, and each die's SMs spread
over the whole smid range, with a die margin of at least 5.99 cycles on all 148 SMs [E0543]. On a second pair of B200s joined
by NVSwitch4, GPU 0 has 78 SMs in locality domain 0 and 70 in domain 1, GPU 1 has the reverse, and
domain 0 is always the NVLink-near die on both GPUs; [multi-gpu](multi-gpu.md) gives the per-die NVLink
latency step [E0622, E0628]. CUDA 13.5 adds `%locality_domain_id`, which CUDA 13.4 rejects, and
compiles it to `S2R SR_VIRTID` followed by a constant-bank load from `c[0x0][R3+0x40]` [E0627]. B300 and
GB202 were not checked, so "a cluster never crosses a die" is a B200 observation.

A portable design therefore counts on at least 70 SMs per side until it reads the board. To gate
work by side, it launches one block per SM, with the grid equal to the SM count that `%nsmid`
reports and enough shared memory per block that no SM takes two, and looks up a side byte measured
on that board by smid, rather than computing the side from smid. The gate was measured on an idle
B300 with 148 blocks and no shared memory [R0042 B300]; a 70-SM board or partition was not tested.
E0633 states, without a recorded run, that its 148-block B200 kernels put two CTAs on one SM unless
each block asked for a large shared-memory allocation, while E0412's plain 148-block grids of
one-warp CTAs landed on 148 distinct SMs in all three repeats on B200 and B300 [E0412, E0633]. To
force one CTA per SM, request more than 115,712 B of dynamic shared memory (for example 120 KB) and
check that the smids are distinct.
In symmetric `50`/`50` dual-die `N=2` Megatron-TP decode (`7.2` to `7.5` TB/s), the smaller die (`70` against `74` SMs) paces both dies at every layer barrier (`5.7` %, or `16` to `20` µs/token across boards, alongside board-to-board DRAM bin variance even at equal `74`/`74` or `76`/`72` SM splits) [U].
The side map itself is on [memory-hierarchy](memory-hierarchy.md), which owns the L2 partitions and
the home law.

On a 70/78 B200, `%locality_domain_supplemental_sm` marks 8 of the 148 SMs as supplemental and the
other 140 as base [E0636]. A persistent tcgen05 GEMM ran 1,120 tasks over weights larger than L2,
using each of 560 weight tiles twice, on a board whose split is unknown [E0636, E0644]. With 148 workers and equal
work per task, die-aware dual queues, which let both dies read each shared tile together, took
9.8-9.9 % less time than one index-order queue [E0636]. On a 74/74 B200 with 4 supplemental SMs per
die, they took 10.75-10.92 % less with 148 workers and 11.07-11.62 % with the 140 base SMs
[E0644]. They work through L2 reuse: NCU on another B200 counted DRAM reads of 2.0 times the
280 MiB of weights under one queue and 1.0 under dual queues, and with no tile read twice they
changed the time by at most 0.13 % [E0644]. No record tested a die-blind single queue that hands
out a tile's two tasks back to back (0, 560, 1, 561, ...), so whether the die split matters, or only
the pairing in time, is not known. The supplemental SMs saved a further 0.69-1.09 % as
workers and 0.15-0.88 % as L2 prefetch helpers, inside the 3 % the run's rules count as about zero,
and all eight on one die was not measured [E0644]. With twice the K in the first 560 tasks, which
index order spreads over both dies, static assignment over all 148 SMs took 1.9 % and 3.5 % more
time than over the 140 base SMs, with 8 tasks on the busiest SM in both [E0636]. As extra workers on the
index-order queue, the eight took 0.5-1.8 % less time than static assignment over the base SMs, in
either workload [E0636]. Trick 34 in [ninja-tricks](ninja-tricks.md) gives a split-K exchange
homed on the consumer's die [E0636].

## Measuring the map on your board

- **The cluster probe.** Launch 16-CTA non-portable clusters at one CTA per SM, with at least 120 KB
  of dynamic shared memory (96 KB on GB202) so that each CTA takes its own SM, then read each CTA's
  `%smid` and label GPCs from co-residency in the same launch [E0518]. The 16-CTA launch uses 112
  of the 148 SMs on B200 and B300, so it labels part of the chip; the pair test fills the rest.
- **The pair test.** Two SMs merge concurrent reads of the same sector if and only if they share a
  GPC. Under NCU a same-GPC pair issues 0.98-1.00 times the `lts__t_requests_op_read` of one
  reader, which is a merge of 2.0 times, while a pair guaranteed to be in different GPCs issues
  1.94-1.95 times, a merge of 1.01-1.04 times. Both results are on B200 and H100 [E0520]. The test
  gives one of two values and has a positive control, so an unlabelled SM can be attached to a GPC
  one pair at a time.
- **Clock epochs are a check, not a label.** `clock64` has one epoch per GPC, and raw `clock64` is
  never comparable across GPCs ([clocks](clocks.md) has the epoch counts and spreads) [E0412]. An
  epoch group is still not a GPC label, and the two questions can disagree on a board [E0412, E0518].
- **The side.** The per-smid side map is stable byte for byte on one board and must be measured
  there, because it differs between contexts [E0537]. The low-cost probe reads the near and far
  atomic round trips and classifies the SM. Gate by a cached side byte measured on the board, never by
  computing the side from smid [R0042 B300]. A chase-latency probe on one B300 read 292.6 cycles per hop near and
  354.5 cycles per hop far, a 21 % aggregate margin, which is a concurrent best-case composite
  valid only for classifying sides [R0043 B300]. The measured gate keeps one block per SM with the
  grid equal to the SM count on an idle GPU, reads `S2R Rx, SR_VIRTUALSMID`, and compares the
  cached side byte against the target side. The byte packs the side in bit 7 and the rank in the
  low bits, so one compare with a predicated EXIT keeps the rank-0 SM of the target side, with no
  atomics and no divergence [R0042 B300, R0043 B300].
- **Measure in the item that uses the map.** A map from one launch, one container or one item is not
  evidence for another [E0504, E0537].

## The L2 side of an SM

Each GPC as a whole faces one L2 side, so all its SMs share the same faster home side, and the
labelled GPCs split 4 + 3 between the sides on B200, B300 and H100 [E0518, E0504]. Which side a
given cluster id faces differs between boards. On 13 B200 GPUs, cluster 1's home side read P = 0 on
six and P = 1 on seven, the split of the seven cluster ids into two sides took five different
forms, and two items on one GPU agreed; the atomic probe cost 313-334 cycles to the near side and
710-737 to the far one [E0537]. A cluster id is therefore not a side label across boards, no record
tested whether it is stable across containers on one board, and [memory-hierarchy](memory-hierarchy.md) owns the side map and the home law.

A latency pattern can tell which side an SM faces but not which GPC it is in. Two SMs of one GPC
differ by a fixed offset in warm `.cg` chase latency to 96 units of one 2 MiB region (sd 4.6 cycles
on B200, 4.8 on B300, 2.1 on H100 and 0.35 on GB202), while the offset between SMs of different GPCs
varies with an sd of 23-28 cycles on the datacenter parts and 15 on GB202. GPCs of the same side are
the exception, because their offset is fixed again (sd 1.1-8.6) [E0518]. A classifier built on these
patterns mislabels about a quarter of the SMs into same-side neighbours, so use the pair test to
label a GPC.

## What placement buys

Same-sector reads merge only inside one GPC, so a group of readers that share sectors should stay in
one GPC, and a cluster or one contiguous blockIdx range gives that. With up to 16 latency-bound
readers at about 24 B/cy per SM on B200 and B300, placement moved aggregate bandwidth by at most 3 %,
the same-GPC arms being 2-3 % slower [E0520]. Whether keeping sharers in one GPC pays when L2
bandwidth binds is not measured. On GB202 nothing merges and one GPC caps L2 egress, so
spreading SMs one per GPC is how to reach the chip's rate. A cluster adds no bandwidth over CTAs
pinned by `%smid` to the same SMs ([clusters](clusters.md)) [E0506].
[memory-hierarchy](memory-hierarchy.md) owns the merge table and the per-GPC ceiling.

## Traps in placement and occupancy

- A 32-thread block caps occupancy at 50 % on B200 and B300 and at 24 of 48 warps on GB202, so a
  one-warp-per-block design cannot exceed 50 % warp occupancy, whatever its register count [E0413, E0452]. Whether that costs throughput depends on the kernel, but a plain streaming loop reaches 98 % of its DRAM plateau at 32 resident warps per SM [E0416].
- `__cluster_dims__(1)` changes a plain launch's placement, because consecutive blocks go to
  different TPCs instead of pairing, so do not add a singleton cluster dimension for cosmetic reasons
  [E0406].
- A persistent layout keyed by smid does not transfer between grid sizes, because the blockIdx-to-smid
  order changes with the grid [E0412].
- A small grid spreads over GPCs, so a design that assumes one contiguous blockIdx range is one GPC
  must use a cluster or a grid at least as large as the SM count [E0412].
- A shared-memory request over the limit fails with `CUDA_ERROR_INVALID_VALUE` and is not clamped,
  and a store to `extern __shared__` with 0 dynamic bytes faults with 700 rather than wrapping
  [E0419, E0413].
- GB202's shared memory per SM is at most 131,072 B against 233,472 B on B200 and B300, so a
  datacenter-tuned block size can fail to launch there [E0452, E0419, E0413].

## Physical layout of one B200 [U]

The route model below comes from one B200 chip's warm-hit plane, a matrix of latencies from every SM
to every latency class of L2 slice [E0543]. The fit is to sealed data, and the labels die,
half, type, route group and port are readings of a die-shot baseline that is not verified on this
silicon. The model is:

`latency(s, k) = a[s] + T[route(s), port(k)] + delta[k] + 6.0 * [home(k) != die(s)]`

It leaves 0.047 cycles rms on the chip's plane, against 19.0 for an additive `a[s] + b[k]` that
explains 0.187 of the variance. That is an in-sample fit with 1,037 parameters (654 in a re-count). Its rms of 0.047 cycles is about 12 times the 0.004-cycle noise of a class cell, and it was never tested on held-out data
[E0543]. The geometry that should transfer is the 1-D line, which puts ports and route groups on one
axis with the far block entered at its midline end. It fits the 12 x 8 route table, an average over dies and SM parity, to 1.21 cycles rms
with 18 parameters [E0543], and it fits the same chip's 148 x 120 plane cell by cell to 1.467 cycles rms, with a maximum of 4.9 cycles and 278 parameters [E0546]. Both fits are in-sample on one chip.
For a kernel writer the consequence is that the latency to a slice is set by the SM's route (its die,
half, type, route group and parity), its TPC row, and the slice's block, port and constant, not by
smid order [E0543].

The labels are these. The **die** of an SM is read from the 6.0-cycle replica term. The **half** is a
P-independent plus or minus 17.5 plus or minus 4.0-cycle per-class term, read as the L2 block an SM
sits beside, and it is not known to be the physical L2 block. The **type** says which GPC of a (die,
half) pair an SM is in, and type 1 pays 4.2 cycles on the half crossing. A **route group** is A, B or
C, one profile per group to 0.004 cycles, read as a CPC, NVIDIA's group of TPCs inside a GPC, and it
is written "route group" here. A **port** of a slice is one of 16 class clusters, 8 per die, with 12
slots each, and a **strip** is an L2 block. A **row** is a TPC's position inside its route group, with a 6.0-cycle step. The index
`pos8 = strip*4 + port`. Write "route group"
and "port", never "CPC" or "crossbar port": the counts and their ranking are sealed, the drawing is
not [E0546, E0550].

One warp reading one warm line alone on the GPU sees 5-7 adjacent values (sd 1.0-1.5 cycles), so
every hop in the table below is a mean [E0546]. The 1-D line has 278 parameters and leaves 1.467 cycles rms per cell. Alternatives with a comparable number of parameters fit worse: an additive model leaves 19.04 cycles rms, half by strip 7.13, the 1-D line with the far block entered at its outer end 6.03, and two hub variants 5.94 and 5.87. A 2-D per-GPC entry gains nothing, at 1.467, because its x terms collapse to within 0.24 of zero. Only two free tables fit better, a free (type, group) by port table at 0.815 with 462 parameters and the full 48-group table at 0.047 with 654 parameters, and they are tables, not a geometry [E0546]. The 1-D line is the version worth carrying to another board.

The drawing has two dies, each with two L2 blocks, one on each side of a midline, four ports along
each block and a GPC on each side of each block. A block has 4 ports x 12 slots = 48 slots, and block
1 has 2 disabled slots in port 1 and 2 in port 3, so 44 are enabled. Each die has 92 slices, and the
die's four light slices are the survivors of the two trimmed ports. The two GPCs of a half differ by
a constant plus or minus 1.9-2.2 cycles, with the opposite sign over the far block, so there is no
left/right term [E0546].

| hop | value |
|---|---|
| SM in a TPC (odd minus even) | -2.31 plus or minus 0.91 mean, odd faster in 74 of 74 pairs (group A -1.41, B -2.16, C -3.56) |
| TPC row step inside a route group | 6.0 (5-7) |
| route-group entry, B - A and C - A | -2.7 and +2.1 |
| port walk | 5.83 plus or minus 0.11 per unit; the four ports sit at 0, 0.98, 2.20 and 3.33 |
| route-group coordinate | A 0.45, B 2.11, C 3.30 (2.6, 12.3 and 19.2 cycles from port 0) |
| half crossing | 19.0 plus or minus 1.0 for type 0, 23.2 plus or minus 1.0 for type 1 |
| replica-hit surcharge | 6.00 |
| die crossing, hit path with no replica | 381, per-SM sd 3.1, measured on another B200 board than the fitted chip [E0507] |
| die crossing, miss path | 378.2, per-slice sd 11.7, per-SM 7.2, measured on another B200 board [E0550] |
| DRAM fill over an own-die hit | 304.6 plus a per-slot term (sd 4.6, range plus or minus 10), measured on another B200 board [E0550] |

[E0546, E0550]

Only the TPC row (6.0) and the replica (6.00) are sharp enough for a plus or minus 0.1 integer test,
and both are integers in SM cycles [E0546]. All three model files still carry the older DRAM fill of
337 cycles and miss-path crossing of 383 cycles; use the E0550 rows instead. The odd-SM advantage depends on the destination. To far-block ports it is -2.4 to -4.0 cycles, with 10 of the 12 group-by-port cells between -3.1 and -4.0, and to near-block ports it runs from +2.25 to -3.8 cycles by group and port, so the odd SM is not always faster there. That dependence is not explained [E0546].

NCU enumerates 32 `fbpa`, 184 `lts` (192 slots), 184 `lrc` and 64 `dram` on B200, the same
counts on B300, and 20, 80, 80 and 40 on H100 [E0546]. The 192 slots are the model's count, and "a
port is 2 FBPA", 12 slots and 4 DRAM units, is arithmetic on those counts, not a measured mapping.
"Half an HBM stack" is a drawing choice [U]. A partition is consistent with a DRAM half, but which
DRAM units back each partition has never been measured, so [memory-hierarchy](memory-hierarchy.md)
owns the capacity and miss-path rules.

The hops are SM cycles at the plane's 1964.8 MHz. At B200 boost they are also L2-side cycles, because
the L2's boost ceiling equals the SM's 1965 MHz, but under a power cap the two clocks part, so an L2
hop counted in SM cycles holds at boost only ([clocks](clocks.md) has the domains and ratios)
[E0546, E0588, E0589].

### The same model as a floor

The JSON model also writes every route as a floor of 246.85 SM cycles (246.89 L2 cycles, 502.5 DRAM
cycles) plus increments that are all non-negative. It is the same model rearranged: the two forms
agree on all 148 x 240 measured cells to 1.1e-13 cycles, and rebuilt from the JSON alone they agree
to 7.6e-9 with 0 negative increments [E0546]. The model's best cell is 256.06 cycles, even SM 68 in
GPC 1, group A, row 0, reading class 98 at near port 1. The measured minimum is 256.78 cycles, even
SM 122 in GPC 0 on die 1, group A, row 0, reading class 115 at strip 1 port 1, which is the floor
plus 9.93. No cell reaches the floor, because each term's minimum sits at a different destination,
and 0 of 35,520 cells sit below it [E0546].

### This chip's binning does not transfer

This chip has 78 SMs on die 0 and 70 on die 1, and its GPCs hold between 12 and 20 SMs.

| die | half 0 | half 1 | SMs |
|---|---|---|---:|
| 0 | GPC 1 (type 0, 18: one A-slot off), GPC 4 (type 1, 20) | GPC 6 (type 0, 20), GPC 5 (type 1, 20) | 78 |
| 1 | GPC 7 (type 0, 12: 2 A, 1 B and 1 C slot off), GPC 3 (type 1, 20) | GPC 0 (type 0, 18: one A-slot off), GPC 2 (type 1, 20) | 70 |

The GPC ids are guaranteed by 16-CTA clusters. GPC 7 is the 10-CTA domain plus 142 and 143, inferred
from latency, and the pair-only SMs 144/145 sit physically in GPC 2 and 146/147 in GPC 3. So the
scheduler's fixed domains, three 20s, four 18s, one 10 and six pair-only SMs, sit here on physical
GPCs of 20/20/20/20/20/18/18/12 SMs [E0543].

The general structure is expected to transfer to other B200s, but nobody has tested it on a second
chip.

- **Expected to transfer, not tested on a second chip:** the 2 x 2 x 2 GPC cube, the 4/3/3 route
  groups, 4 ports x 12 slices per block, the mirror replica map, the hop costs and the midline-end
  entry to the far block [E0543].
- **Seen on four boards and two pages:** the miss-path slot terms and the port pattern [E0550].
- **This chip only:** which logical GPC sits on which die, half and type, the disabled TPC slots, the
  78/70 split and the light slots' physical identity [E0543].
- **Forced by the plane:** the die, half, type, route group and row of every SM, the strip and port
  of every slice, the mirror map, the light ports, the absence of a left/right term and the far
  block being entered at port 0 [E0543].
- **Free drawing choices:** the top and bottom names, the port to HBM-stack pairing, the rows of
  disabled slots and die 1's rotation [E0543].

## Not known

- Which physical GPC holds the 10-SM domain and 142-147, and whether the clock epochs and the
  dispatch order follow a logical or a physical GPC. One item with clocks, a 16-cluster map and
  pair-test arms would decide it [E0412, E0518].
- Whether the fixed cluster capacity is a cap below what the chip's GPCs could host [E0518].
- The destination dependence of the odd-SM term, and why wire length would not set it [E0546].
- Whether a "half" is the physical L2 block, and which DRAM units back each partition [E0546,
  E0550].
- Whether the light ports are a floorsweep coincidence or a fixed remap of the SKU; compare port
  index, never sid, across boards [E0543].
- The route model needs a held-out test on a second chip. B300 was never fitted, and GB202's
  partition count is not established [E0543, E0495].
- On sm_120a, the dispatch rate, the wave staircase, blindness to the grid shape and the register law
  were not measured; its CTA, warp and shared-memory limits are [E0452].
- Placement above one CTA per SM with CTAs that do real work, and cluster grids other than 128
  [E0412, E0406].
- How two concurrent grids share the SMs. This is not measurable through the current harness, which
  runs one in-order stream per plan [E0414].
- Whether a cluster's 16 CTAs can span two dies on B300 or GB202; the check exists only for one B200
  [E0543].
