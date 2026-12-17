---
updated: 2026-12-17
sources: uarch-wiki/placement.md, uarch-wiki/ninja-tricks.md
---
# CTA placement, occupancy and the SM map (B200, B300, GB202)

Occupancy, CTA landing, dispatch, waves, the smid → TPC/GPC/side map; see also [clusters](clusters.md). B300 matched B200 on every cell run on both. TPC = smid pair (2k, 2k+1); GPC = graphics processing cluster; side = L2 half an SM faces.

## Hazards

- !! Smem request over the limit fails `CUDA_ERROR_INVALID_VALUE`, not clamped: B200/B300 232,448 B launches, 233,472 B refused; GB202 101,376 B launches, 114,688 B refused [E0419, E0452].
- !! Store to `extern __shared__` with 0 dynamic bytes → `CUDA_ERROR_ILLEGAL_ADDRESS` (700) [E0413].
- !! `__cluster_dims__(1)` breaks TPC pairing → never add it cosmetically [E0406].
- !! blockIdx → smid order changes with grid size → smid-keyed layouts don't transfer [E0412].
- !! A small grid spreads one TPC per GPC → "contiguous blockIdx range = one GPC" needs a cluster or grid ≥ SM count [E0412].
- !! Cluster capacity is the scheduler's fixed domains, not physical GPCs [E0518, E0543].
- !! No smid formula gives GPC or side; the side map differs between contexts → gate by a side byte measured on the board [E0504, E0537, R0042 B300].
- !! B300: `SR_SMID` does not assemble; read `S2R Rx, SR_VIRTUALSMID` (= `%smid`) [R0029, E0429].

## Occupancy (B200, B300)

```
CTAs/SM = min( 32,
               64 / ceil(block/32),
               65536 / (REG * 32 * ceil(block/32)),
               233472 / (dynamic_smem + 1024) )      [floor divisions]
```

- REG = declared count (`cuobjdump -res-usage`); exact on one kernel shape. Register granule unresolved: REG 42 at 256 threads gives 6 or 5 → check on the board [E0413].
- 32-thread blocks cap warp occupancy at 50 % (GB202 24 of 48 warps). A streaming loop reaches 98 % of its DRAM plateau at 32 warps per SM [E0413, E0452, E0416].
More: worked example, GB202 limits → [uarch-wiki](../../uarch-wiki/placement.md#limits-per-sm-and-the-occupancy-formula)

## Where CTAs land

- CTAs 2k, 2k+1 share a TPC, every grid; clusters of 2, 4, 8 keep pairs [E0412, E0406].
- Grid ≤ SM count → one contiguous blockIdx range per GPC, TPCs balanced across GPCs; CTA 0 on smid 142 (B200, B300). Small 32-thread grids, one board per part [E0412].
- Deterministic per grid size (all three chips); blind to grid shape (B200, B300); per-SM CTA counts differ by at most 1 at grids 256-4096 [E0412, E0419].
- Lone 8-CTA cluster = first four TPCs of one GPC (`0 1 16 17 32 33 48 49` on B200, B300). 142-147 never join clusters > 2 [E0506, E0518].
- B200, B300: past the resident window one CTA per ~0.51 ns, fixed in ns [E0414].
- Waves (B200, B300): exact staircase at SMs × CTAs/SM. A 160-SM grid on 148 SMs cost 10-15 % of DRAM bandwidth in one stream [E0418, E0436]. GB202's dispatch rate, staircase and shape-blindness are not measured.
More: the six landing rules in full, cluster dealing order → [uarch-wiki](../../uarch-wiki/placement.md#where-ctas-land); dispatch at 2 CTAs/SM → [uarch-wiki](../../uarch-wiki/placement.md#dispatch-rate-and-launch-overhead); wave example → [uarch-wiki](../../uarch-wiki/placement.md#wave-quantisation)

## The GPC map, dies and sides

- smids round-robin over GPCs. GPC labels only from 16-CTA non-portable clusters at one CTA per SM (112 of 148 labelled) or the pair test [E0412, E0518, E0520].
- Scheduler domains (B200, B300): seven of 18, 18, 18, 18, 20, 20, 20 SMs, a 10-SM domain `0 1 16 17 32 33 48 49 64 65`, and 142-147 pairs only; one B200's physical GPCs differ, a floor NVIDIA fixes [U] [E0518, E0543].
- ≥70 SMs per die guaranteed, MLOPart exposes 70 per side [U]; die split varies [E0540] (second B200 pair: GPU 0 has 78 SMs in locality domain 0 and 70 in domain 1, GPU 1 the reverse, and domain 0 is always NVLink-near [E0622, E0628] → [multi-gpu](multi-gpu.md)) → assume ≥70 per side until the board is read. CUDA 13.5 adds `%locality_domain_id` (CUDA 13.4 rejects it), compiled to `S2R SR_VIRTID` then a constant-bank load from `c[0x0][R3+0x40]` [E0627].
- 70/78 B200: `%locality_domain_supplemental_sm` marks 8 of 148 SMs supplemental, 140 base [E0636]. Persistent tcgen05 GEMM larger than L2 (1,120 tasks, each of 560 weight tiles used twice; board split not recorded) → one task queue per die, so both dies read each shared tile together: 9.8-9.9 % less time than one index-order queue on 148 SMs, equal work per task [E0636, E0644]. 74/74 B200, 4 supplemental SMs per die: 10.75-10.92 % less with 148 workers, 11.07-11.62 % with the 140 base SMs; DRAM reads 1.0 instead of 2.0 times the 280 MiB of weights (NCU, another B200); ≤0.13 % time change when no tile is read twice; the supplemental SMs then save 0.69-1.09 % as workers, 0.15-0.88 % as L2 prefetch helpers, both under the 3 % counted as about zero; all eight on one die not measured [E0644]. A die-blind queue handing out a tile's two tasks back to back was not tested, so whether the die split or only the pairing in time matters is open. Consumer-homed split-K → T34 in [memory-hierarchy](memory-hierarchy.md).
- Side gate (B300, measured on an idle GPU with no smem): one block per SM, grid = `%nsmid`, and enough smem per block that no SM takes two: > 115,712 B dynamic (e.g. 120 KB), then check the smids are distinct. E0633 states without a recorded run that its 148-block B200 kernels doubled up without large smem; E0412's plain 148-block one-warp grids landed on 148 distinct SMs [E0412, E0633]; `S2R Rx, SR_VIRTUALSMID`; cached side byte (side in bit 7, rank in low bits); one compare + predicated EXIT keeps the rank-0 SM of the target side [R0042 B300, R0043 B300].
- Same-sector reads merge only within a GPC → keep sector-sharing readers in one GPC. With ≤16 latency-bound readers (~24 B/cy per SM) placement moved bandwidth ≤3 %; where L2 binds, not measured. GB202: spread one SM per GPC [E0520, E0506].
- Symmetric `50`/`50` dual-die `N=2` Megatron-TP decode (`7.2` to `7.5` TB/s): the smaller die (`70` vs `74` SMs) paces both dies at every layer barrier (`5.7` %, `16` to `20` µs/token across boards, plus board-to-board DRAM bin variance even at `74`/`74` or `76`/`72`) [U].
More: cluster sets, unlabelled SMs, GB202 map → [uarch-wiki](../../uarch-wiki/placement.md#the-gpc-map); die splits, supplemental SMs on one queue or a twice-K workload → [uarch-wiki](../../uarch-wiki/placement.md#binning-the-per-die-split-and-mlopart); probes → [uarch-wiki](../../uarch-wiki/placement.md#measuring-the-map-on-your-board); one B200's physical route model and hop table → [uarch-wiki](../../uarch-wiki/placement.md#physical-layout-of-one-b200-u)

## Tricks

### T42. Home each flag on its poller's L2 side; write a two-sided flag into a far-homed line as a full 32-byte sector
(B200 and B300, measured on B300 and one B200 pair)
- Why: flag latency follows its line's home side: round trip 918-994 cy near vs 1626-1764 far in one 70-SM MPS partition [R0030 B300]. A full 32-byte sector written into a far-homed line leaves a fast copy on both sides → a flag both sides poll belongs in a line homed opposite its writer [R0054 B300].
- How: side = `page_side[page]` xor parity(addr & 0x1EF000) per 2 MiB page, or allocate with `place: side0`/`side1`; CTA side from `sm_side` or `%locality_domain_id` on CUDA 13.5 [U: KernelBox]. Two-sided flag = 8 lanes of 4 B, sequence number in every word.
- Payoff: a side-1 poller saw a side-1-homed flag 160-192 ns sooner [R0054 B300] (timer offset cancels [U: inference]).
- Limits: B300 with MLOPart and MPS, one writer on side 0, 32 ns `%globaltimer` quantum [R0054 B300]. Two 16-byte lanes per sector not measured.

### T45. Size persistent cluster grids to the scheduler's fixed domains; use a cluster only for DSMEM or multicast
(B200 and B300, one CTA per SM)
- Why: capacity = sum of floor(domain size / C) → 22 six-CTA clusters fill 132 SMs; 7 of 12 or 14 fill 84 or 98 [E0518]. Clusters add no bandwidth over `%smid`-pinned CTAs (within 0.6 %) [E0506].
- How: large clusters only for DSMEM or multicast, else pin a plain grid by `%smid`. Measure capacity with a `%smid` probe and assert it at launch (`cudaOccupancyMaxActiveClusters` unchecked) [U]. Give idle SMs a concurrent non-cluster kernel.
- Payoff: C = 12 idles 64 of 148 SMs, C = 14 idles 50 (computed) [E0518]; kernel effect not measured.
- Limits: two boards each of B200 and B300; at two CTAs per SM some of 122-141 join large domains [E0518]; MLOPart changes the picture [U]. Recheck on a new driver. Dynamic cluster launch with TMA cluster copies → [clusters](clusters.md).

## Unknown

- Clusters spanning dies on B300 or GB202 [E0543].
- Placement above one CTA per SM with real work; concurrent grids [E0412, E0414]; GB202 dispatch rate, staircase, shape-blindness and register law [E0452].
