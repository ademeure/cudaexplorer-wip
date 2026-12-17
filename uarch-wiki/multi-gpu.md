---
updated: 2026-12-11
---
# Signalling between two B200s over NVLink

To hand a tile from one B200 to the other, read all of it at once rather than one piece at a time. In the two-GPU megakernel shape used throughout (one batch row, S tokens, hidden size 5,120 in MXFP8), the all-at-once kinds know all four quarters several microseconds before the fenced recipe the PTX ISA guarantees at S = 4 [E0618]. Every number is measured on two pairs of B200s (sm_100a) joined by an NVSwitch4 fabric, and none is measured on B300 or outside NVSwitch4. The ten rules that decide kernel speed are in [start-here](start-here.md); single-GPU ordering and atomics are in [ordering-and-atomics](ordering-and-atomics.md), cluster handoffs in [clusters](clusters.md) and clock conventions in [clocks](clocks.md).

## What the measurements cover

The box holds two B200s joined through an NVSwitch fabric, with 18 NVLinks of 53.125 GB/s on each GPU as `nvidia-smi` reports them, a nominal rate [E0613]. GPU 0 has 70 SMs on die 0 and 78 on die 1, GPU 1 has 74 and 74 on E0613's board; on a second 2x B200 NVSwitch4 pair, GPU 0 splits 78 SMs on dom0 and 70 on dom1 while GPU 1 is inverted (70 on dom0 and 78 on dom1), and %locality_domain_id 0 (dom0) is always the NVLink-near die on both GPUs [E0613, E0622, E0628]. The SM clocks of the two GPUs ran 1,955-1,965 MHz in E0608's probes, one rate per GPC [E0608], and E0619 ran both GPUs at 1,965 MHz [E0619]. The driver was 580.126.09 and nvcc 13.5.37, and E0618 ran 148 CTAs of 512 threads per GPU at 1,943-1,965 MHz [E0609, E0618]. Another tenant's inference server held memory on both GPUs and ran short jobs, so runs were screened for stalls and some dropped [E0613].

A **writer** stores a flag line F in the other GPU's memory, and a **responder** polls F. The responder answers on a line G in the writer's memory; the writer's poll of it is the **ack**. A line's **home die** is the die whose half of the L2 holds it, on the GPU whose memory the line is in. A **far** access comes from the other die of that GPU. An **end** is one GPU's part of a signal: the writer SM and its polled line on the writing GPU, the flag line and its poller on the other. **Push** puts a flag in the poller's own memory and **pull** in the writer's. A **strong** load is `.relaxed` or `.acquire` at `.gpu` or `.sys` scope, or `ld.volatile`; `.cg` and `.cv` are weak with a cache hint. A **P2P** store goes to the other GPU's ordinary unicast address [U].

**The go** is a 4-byte store from the consuming GPU that starts each iteration's producers, and a **quarter** is a quarter of the hidden size for all S tokens. A consumer **knows** a quarter when its last reading warp has decided it complete and staged its share in shared memory. E0618's **light load** is the consumers' own L2 weight reads, 384 KiB of L2-resident weights per consumer SM, 48 KiB in flight, plus one warp of every producing SM storing 512 bytes every 400 cycles to the consuming GPU, 0.37 TB/s over NVLink [E0618]. E0617's **heavy** load is two storing warps with no pause and L2 reads that do not wait for each other, 0.68-0.69 TB/s over NVLink and 14.6-14.7 TB/s of L2 reads per GPU; its **moderate** load is, on each SM that does not write in the cell, one warp storing 4 KiB to the other GPU and then sleeping 2 µs, plus two warps reading L2-resident data, each read waiting for the one before [E0617]. E0619's light load is 118 SMs of the polling GPU reading L2-resident weights, 11.69 TB/s summed over the 118 SMs, while the other GPU stores 0.295 TB/s into it [E0619]. That L2 weight stream may have run slow, 99.0 GB/s per streaming SM against 112.4-112.5 GB/s in E0615's 48 KiB cells, for a reason not established, so E0619's costs hold only against its own streams in the same runs [E0619, E0615].

## Which loads see another GPU's stores

**Poll another GPU's stores with `ld.relaxed.sys` or `ld.volatile`, reading the store's own scalar elements, or with `ld.relaxed.gpu`, which saw every store but is not promised. A weak, `.nc` or `.cg` load is never a safe poll.** The PTX ISA makes a `.sys` or `.volatile` load morally strong with the other GPU's `st.relaxed.sys`, so the two are coherent when every scalar element the load reads covers the same bytes as one element the store wrote; no latency is promised [U]. E0616 timed a 4-byte round trip with lane 0 polling alone in each form, one load in flight, every loop SASS-checked for reissue, 1,152 trials per form at a fixed phase [E0616]:

| poll form | SASS under nvcc 13.5 | saw the store | added to the round trip, push quiet, three runs | added to the round trip, pull quiet | poll loop, ns per iteration: push / pull |
|---|---|---:|---:|---:|---:|
| weak `ld.global` | `LDG.E` | 0 of 1,152 | - | - | - |
| `ld.global.nc` | `LDG.E.CONSTANT` | 0 of 1,152 | - | - | - |
| `ld.global.cg` | `LDG.E.STRONG.GPU` | 1,152 of 1,152 | +33 / +30 / +36 | -4 / +12 / -2 | 231 / 1,570 |
| `ld.global.cv` | `LDG.E.STRONG.SYS` | 1,152 of 1,152 | -2 / -2 / -4 | -3 / +8 / -9 | 229 / 1,568 |
| `ld.relaxed.gpu` | `LDG.E.STRONG.GPU` | 1,152 of 1,152 | +16 / +17 / +20 | +2 / +5 / -11 | 230 / 1,569 |
| `ld.volatile` | `LDG.E.STRONG.SYS` | 1,152 of 1,152 | +22 / +18 / +20 | -1 / +3 / -5 | 230 / 1,570 |
| `ld.relaxed.sys` | `LDG.E.STRONG.SYS` | 1,152 of 1,152 | 0, at 1,805 / 1,939 / 1,799 ns | 0, at 2,540 ns pooled | 228 / 1,568 |
| `ld.acquire.gpu` | `LDG.E.STRONG.GPU`, `CCTL.IVALL` | 1,152 of 1,152 | +207 / +108 / +221 | +117 / +121 / +114 | 271 / 1,609 |
| `ld.acquire.sys` | `LDG.E.STRONG.SYS`, `CCTL.IVALL` | 1,152 of 1,152 | +146 / +36 / +151 | +156 / +172 / +159 | 283 / 1,622 |
| 16-byte `cp.async.bulk` | `UBLKCP.S.G` and an mbarrier wait | 1,152 of 1,152 | +262 / +124 / +280 | +378 / +384 / +383 | 355 / 1,696 |

- **Every load that compiles to a strong `LDG`, `.cg` and `.cv` included, saw every store the other GPU made, and weak loads saw none.** Weak `ld.global` and `ld.global.nc` keep hitting the copy in the poller's L1, an inference from the SASS and from reissued loads. Only `.sys` and `.volatile` are promised coherent; `ld.relaxed.gpu` is a measured option [E0616].
- **A 16-byte bulk-copy poll trails an LDG poll by tens of nanoseconds.** With the whole warp polling, a 16-byte bulk copy checking the word a 4-byte store wrote saw it 13 ns later than a 4-byte LDG poll from the same die and 34 ns later from the other GPU; bulk copies of 512 bytes and 5 KiB trailed LDG polls of the same bytes by 26-50 ns [E0619]. A +221 ns pooled mean for the bulk copy in fixed-phase sampling is not its cost; from the other GPU, E0616's own bulk-copy loop ran +87 ns over its `ld.relaxed.sys` loop with a jittered gap, +89 ns with a fixed gap and the answer polled at once, and +124 ns with a fixed gap and a random answer start. Phase locking as the cause of E0616's extra 100 ns is plausible but unproven [E0616, E0619].

## How to poll

**Poll with `ld.relaxed.sys` from one SM on the flag's home die, with several warps that each keep one load in flight at staggered slots, and acquire once on a sighting.** One SM with 16 warps samples the line about every 20 ns; on the four paths whose pollers sit on the line's home die the earliest of 64 such SMs saw a store only -6.5 to +14.4 ns sooner than one SM at the median, within the lone poller's movement between runs [E0609]. Across from the home, the earliest of 4, 16 or 64 SMs read 10.0-26.1 ns sooner than one SM, but the earliest of N noisy times reads low by itself, 6.4 ns for N = 4 and 14.6 ns for N = 64; the median poller, which carries no such bias, beat the lone one by 4.3-15.4 ns with 4 pollers and by -5.7 to +7.0 ns with 64 [E0609]. A single warp with one load in flight samples the flag once per poll, a mean of 188-200 ns on a quiet GPU, and its quiet round trip with every end on die 0 was 1,826-1,884 ns at the median with one flag, against 1,757-1,784 ns with 16 polling warps in E0609's probe [E0609, E0613]. The two probes differ in other ways too, and no record compares them directly, so the gap is not a measured effect of the warp count. Where many responders answer on one word their duplicate answers land together and its pollers wait behind them [E0609].

### Poll loops

**A one-warp LDG poll loop has a shorter period than a bulk-copy loop and sees a store sooner on a quiet link.** The bare loop's mean period and mean time to see a store, one warp and one CTA quiet, under a convention subtracting half a 4-byte LDG round trip [E0619]:

| loop | period, cycles | time to see a store, ns |
|---|---:|---:|
| LDG, 4 B | 399 | 993 |
| LDG, 512 B | 473 | 1,094 |
| LDG, 5 KiB | 641 | 1,293 |
| bulk copy of 16 B | 469 | 1,027, which is +34 ns over LDG |
| bulk copy of 512 B | 504 | +38 ns over LDG |
| bulk copy of 5 KiB | 694 | +50 ns over LDG |

- **Quiet and under E0619's light load, poll with LDG.** One LDG warp has the shorter period at every size and sees a store 6-50 ns sooner than a bulk-copy poll quiet and 34-67 ns sooner under the light load [E0619].
- **Do not pipeline a bulk-copy poll in one warp.** Every such loop saw a store later than the serial one: two copies in flight waited in issue order 29-171 ns, and a loop checking the newest landed copy 196-244 ns. For LDG, two copies in flight with `cp.async.cg` saw a 512-byte store 32 ns sooner and gained nothing at 16 bytes or 5 KiB, and at depth 4 waited in order [E0619].
- **Staggered warps gain little unless a weight stream is loading the SM, and they multiply the requests to the polled line.** Quiet, four warps polling one address fell into step, with a median gap of 4-78 cycles, and gained at most 67 ns; beside the HBM weight streams they gained 79 ns at 5 KiB beside TMA weights and 53-209 ns beside LDG weights. E0619 measured one polling SM, not 37 or 148 [E0619].

### A poll beside a weight stream

**Stream the weights with TMA, because TMA weights delay the poll least: a one-warp 4-byte LDG poll saw a store from the other GPU about 21 ns later than quiet beside TMA weights from HBM, against 99 ns beside LDG weights at their 48 KiB plateau and 308 ns at 96 KiB in flight** [E0619]. TMA kept up to 128 KiB in flight per SM against LDG's 48 or 96, on 118 streaming SMs beside one polling SM, and their sum rates were 7.61 TB/s for TMA and 5.95-6.06 TB/s for LDG with 8 weight warps per SM. 7.61 TB/s is above B200's 7.38 TB/s DRAM read ceiling, so some of its bytes may come from L2, while LDG with 40 warps per SM reads 7.20-7.38 TB/s from DRAM [E0348]. Neither stream feeds a tensor core, and the flag and poller sat on die 0 of the polling GPU, so die-1 pollers and flags were not measured [E0619]. This holds for one polling SM. Where every SM polls, E0615's eight 16 KiB TMA copies in flight per SM, beside L2-resident weights on every SM, left the polls of 41-63 SMs slow, so keep each polling SM's own weight reads to about 48-64 KiB in flight, as [tma](tma.md) says. Whether eight copies per SM from HBM split many polling SMs was not measured, and E0619 does not show that TMA weights stream faster than LDG weights [E0615, E0619].

The table times the poll on the stream's own SM; each cell gives the period in cycles, the time to see a store from the other GPU in ns, and the change in the poller's SM weight rate, where about ±1 % is noise. Every LDG poll here is `ld.relaxed.gpu`, and the times carry the half-round-trip convention, which beside a weight stream is uncertain by up to half the 4-byte poll's own slowdown, though differences between polls beside one stream do not depend on it. Bold marks the soonest sight among forms that cost the weights under 5 %, with forms within 20 ns tied [E0619]:

| poll | size | beside TMA weights: period / seen / weights | beside LDG weights, 48 KiB: period / seen / weights |
|---|---|---|---|
| LDG, one warp | 4 B | **409 / 1,014 / +0.1 %** | 592 / 1,093 / -1.0 % |
| LDG, 4 staggered warps | 4 B | 100 / 1,013 / -0.5 % | **149 / 1,040 / -1.9 %** |
| bulk copy, one warp | 16 B | 525 / 1,081 / -0.4 % | 605 / 1,142 / -0.5 % |
| LDG, one warp | 512 B | **487 / 1,112 / +0.5 %** | 663 / 1,183 / +0.1 % |
| LDG, 4 staggered warps | 512 B | 124 / 1,118 / -0.7 % | **170 / 1,130 / -1.5 %** |
| bulk copy, one warp | 512 B | 590 / 1,161 / -0.2 % | 647 / 1,209 / -0.5 % |
| LDG, one warp | 5 KiB | 690 / 1,322 / -0.7 % | 1,036 / 1,545 / -5.3 % |
| LDG, 4 staggered warps | 5 KiB | **195 / 1,244 / -2.9 %** | 294 / 1,459 / -16.1 % |
| bulk copy, one warp | 5 KiB | 789 / 1,411 / -0.9 % | **895 / 1,477 / -2.0 %** |

- **If the weights stream with LDG, keep them at 48 KiB in flight and choose the poll by size.** At 4 and 512 bytes poll with four staggered LDG warps; at 5 KiB one bulk-copy warp (`cp.async.bulk`, an mbarrier `try_wait`, `ld.shared`, the check) beats the LDG loop for 2.0 % of the weights against 5.3 % [E0619]. That bulk-copy poll is measured, not promised: every bulk copy E0619 ran was the default weak `cp.async.bulk`, which saw every store there, but the PTX ISA does not promise it. Use one only where a check of every byte rejects what has not arrived, as Z's zero test does, because a bulk read of a 33-byte block tore in 0.43 % of E0617's reads; where the ISA's guarantee matters, poll with a strong load [E0619, E0617].

## What other traffic costs a flag

**Many pollers cost the round trip nothing the runs resolve, one flag line beats eight, and of the background traffic tested only NVLink stores cost more than about 50 ns.** E0613 timed the round trip with every end on die 0, with 1 SM, 16 SMs, every SM of GPU B die 0 or every SM of GPU B polling flag lines homed there, each poller one warp with one `ld.relaxed.sys` in flight, while SMs of both GPUs ran background traffic of four kinds at four levels. The writer's and responder's SMs ran no background, so the round trip measures the shared path: the L2 slices, crossbar and NVLink [E0613].

| background (rate) | round-trip cost, pooled over the background's cells | one poll from a polling SM, mean |
|---|---|---|
| L2 loads, 1-4 warps on every SM (2.0-7.7 TB/s), or loads with stores, 1-6 warps (1.6-8.6 TB/s) | none resolved (-10 to +11 ns) | |
| L2 loads with stores, 15 warps on every SM (13.1 TB/s) | +3 to +19 ns | 359-408 ns |
| L2 loads, 15 warps on every SM (20.1 TB/s) | +41 to +53 ns | 268-295 ns |
| NVLink stores, 1 warp on every 16th SM (0.07-0.08 TB/s) | +2 to +29 ns | 189-206 ns |
| NVLink stores, 1 warp on every 4th SM (0.31 TB/s) | +73 to +116 ns | 190-203 ns |
| NVLink stores, 1 warp on every SM (0.53-0.60 TB/s) | +0.81 to +1.78 µs, varying by run | 333-440 ns |
| NVLink stores, 15 warps on every SM (0.71 TB/s) | +1.89 to +3.75 µs, varying by run | 3.30-4.92 µs |
| large load stream, 15 warps with 4 KiB / 12 KiB in flight each (6.1 / 6.6 TB/s) | none resolved, -12 to +8 ns for the 12 KiB level | 444-494 / 842-910 ns |

"Every SM" means every SM but the writer's and the responder's. At NVLink's two lowest levels only every 16th or 4th SM ran a background warp, so most polls in those rows came from SMs without background; at every other level each polling SM ran the background too. The cost is a cell's median round trip minus the quiet median of the same direction and flag count (1,826-1,888 ns) [E0613].

- **Pollers.** With no background the number of pollers moved the round trip by -18 to +17 ns, and none of 36 cells' 95 % intervals excludes 0. A direct comparison of every SM of both dies polling against one poller resolved a cost in one of eight cases, +34.5 ns (+7.7 to +64.3, GPU 1 writing, eight flags, one run), and bounds the cost within about ±60 ns. The pollers' cost shows in the all-SMs-seen spread, the time from the first to the last poller of a die seeing the value, which is about one poll. Its median is 187-191 ns on GPU B die 0 when every SM of that die polled, and about 35 ns on GPU B die 1, whose pollers read the line from across its home [E0613].
- **Eight flag lines on one die are slower, not faster.** With the pollers split over eight lines on GPU B die 0 that one `STG` writes, the spread grew to 216-234 ns on GPU B die 0 and 121-127 ns on GPU B die 1, and the round trip grew by 3-10 ns, resolved in one of four direction-runs. One line was never the bottleneck [E0613].
- **NVLink stores are the expensive case.** Both GPUs stored to each other at once, so no cell isolates one direction. The cost grows steeply past about 0.3 TB/s per direction, and the number of polling SMs does not drive it. At 0.53 TB/s and above most of it is on the answer's way back into the writing GPU, so the traffic into the writing GPU costs at least as much as the traffic into the polled GPU; at 0.31 TB/s the split is unresolved. The NVLink stores also ran a `.sys` fence every 16 iterations, so contention between fences, not only the bytes, may be part of the cost, which is untested. The cost moves between runs by up to a factor of two, so compare NVLink costs across several runs [E0613].
- **What polling costs the work.** Polling from every SM of both dies cost a 6.6 TB/s load stream 1.6-1.8 % of its bandwidth, 0.6-0.9 % with every SM of GPU B die 0 polling, and 0.1-0.2 % with 16 SMs; L2 traffic stayed within ±0.3 %. That is the cost of E0613's instrumented poller, which spends about 2.4 µs of each 6.1 µs trial on timer reads and records, not of a bare poll. Under 0.71 TB/s of NVLink stores the sharing pollers issued only 0.07-0.10 loads per µs, against 4.2-4.5 on a quiet GPU, so the traffic throttles the polls rather than the reverse [E0613].

## The handoff at the real shape

**At S = 4, read every quarter at once.** All four quarters known, in µs from the go as median SM / slowest SM / worst iteration's slowest SM, and median SM from the producers' start [E0618]. The row labels are E0618's kind names, defined below: P5A and P5X are LL-style words, P5A reading every quarter at once and P5X one quarter in turn; ZA0, ZA, ZDX and ZH are variants of protocol Z; and P0X is the fenced recipe, with a fence and a counter per quarter [E0618]:

| kind | light run 1 | light run 2 | quiet | from the producers' start: light 1 / light 2 / quiet |
|---|---|---|---|---|
| P5A | 4.83 / 5.24 / 5.58 | 4.80 / 5.20 / 5.50 | 4.23 / 4.52 / 4.62 | 3.74 / 3.72 / 3.24 |
| ZA0 | 4.95 / 5.42 / 6.42 | 5.09 / 5.47 / 6.79 | 4.28 / 4.57 / 4.69 | 3.85 / 4.01 / 3.29 |
| ZDX | 5.68 / 6.07 / 7.94 | 5.77 / 6.24 / 9.25 | 4.85 / 4.93 / 5.25 | 4.59 / 4.69 / 3.86 |
| ZA | 6.38 / 6.68 / 7.74 | 6.78 / 7.05 / 7.77 | 4.68 / 4.74 / 5.05 | 5.29 / 5.70 / 3.68 |
| P5X | 6.88 / 7.63 / 11.77 | 6.92 / 7.62 / 11.76 | 5.80 / 6.29 / 9.69 | 5.79 / 5.84 / 4.81 |
| ZH | 7.37 / 7.52 / 9.05 | 7.88 / 8.06 / 9.56 | 5.74 / 5.82 / 6.02 | 6.27 / 6.80 / 4.75 |
| P0X | 13.58 / 13.74 / 14.08 | 13.63 / 13.80 / 14.08 | 11.18 / 11.25 / 11.56 | 12.49 / 12.55 / 10.18 |

Each figure is a median over 64 timed iterations of a statistic over the 148 consumer SMs, and the worst iteration's slowest SM is the largest of the 64 slowest SMs. The producers'-start column is the go column less the go leg, the go's trip, which was 1.09 and 1.08 µs in the two light runs and 1.00 µs quiet; it is the column a megakernel sees, because its producers start when their own work ends and no go precedes them [E0618, U]. A consumer on the consuming GPU's die 1 carries that die's timer offset, which no timing can measure and E0618 takes as 0 (two untested symmetries put it near -55 to -75 ns, see the section on how cross-GPU times are measured), so the absolute median-SM and slowest-SM times carry part of it, while comparisons between kinds hold because the offset is common to every cell of a run [E0618, E0608, U].

**Quarter 0 known at S = 4**, the same statistics, in µs [E0618]:

| kind | light run 1 | light run 2 | quiet | from the producers' start: light 1 / light 2 / quiet |
|---|---|---|---|---|
| ZDX | 3.97 / 4.36 / 6.43 | 4.11 / 4.55 / 7.59 | 3.21 / 3.29 / 3.57 | 2.87 / 3.03 / 2.21 |
| P5X | 4.35 / 4.82 / 8.95 | 4.33 / 4.81 / 8.80 | 3.83 / 4.21 / 7.24 | 3.25 / 3.25 / 2.84 |
| P5A | 4.44 / 4.96 / 5.29 | 4.44 / 4.95 / 5.26 | 3.84 / 4.27 / 4.40 | 3.34 / 3.36 / 2.84 |
| ZA0 | 4.56 / 5.04 / 6.04 | 4.69 / 5.12 / 6.51 | 3.99 / 4.25 / 4.36 | 3.47 / 3.61 / 2.99 |
| ZH | 5.56 / 5.84 / 7.12 | 6.03 / 6.31 / 7.87 | 3.97 / 4.04 / 4.25 | 4.46 / 4.95 / 2.97 |
| ZA | 6.02 / 6.35 / 7.41 | 6.44 / 6.69 / 7.42 | 4.37 / 4.44 / 4.75 | 4.93 / 5.36 / 3.38 |
| P0X | 10.35 / 10.49 / 10.81 | 10.37 / 10.54 / 10.78 | 8.10 / 8.15 / 8.49 | 9.25 / 9.29 / 7.10 |

- **P5A leads ZA0, and its lead comes from the consumers on the receive buffer's die.** P5A knew all four quarters 0.11 and 0.29 µs before ZA0 at the median SM under light load and 0.05 µs quiet, 0.18, 0.27 and 0.05 µs at the slowest SM, and 0.84, 1.29 and 0.07 µs at the worst iteration's slowest SM; the first run's 0.14 µs median lead is inside ZA0's own change between light runs. On the receive buffer's die P5A's median SM led by 0.36, 0.48 and 0.15 µs; on the far die ZA0 led by 0.06 light, P5A by 0.09 in the second light run and ZA0 by 0.10 quiet, 4.25 against 4.35 µs [E0618]. Every run ran the cells in one order, so no lead between kinds excludes an effect of a cell's position, and P5A's 0.05 µs quiet lead rests on one pair of cells [E0618].
- **All at once wins.** Both all-at-once kinds led every one-quarter kind by at least 0.65 µs under light load, at the median SM and at the slowest. From quarter 0 known to all four known took them 640-766 cycles, against 3,111-6,256 cycles for one quarter after another at 1.964 cycles per ns. Reading every quarter at once puts all the loads in flight together, so all four quarters follow quarter 0 within about one L2 round trip, while polling one quarter after another waits for each quarter in turn [E0618].
- **Start with quarter 0 (ZDX), and accept a long tail.** At S = 4, ZDX knew quarter 0 0.33-0.59 µs before the all-at-once kinds under light load and 0.63-0.78 µs quiet, but its worst iteration's slowest SM knew quarter 0 late under light load, and its quarters 1 to 3 then cost another 1.6-1.7 µs. A gate that waits for a quarter's scale bytes before reading its data costs a round trip and proves nothing. Under light load ZA, which gates quarter 0 and then reads every quarter at once, and ZH, which gates quarter 0 and then polls one quarter at a time, knew quarter 0 1.6-2.3 µs after ZDX at the median SM, 5.56-6.44 against 3.97-4.11 µs [E0618].
- **P5A is a probe at S = 4 only.** Its read keeps 25 16-byte loads a thread, 100 registers, in flight; at S = 6 it did not fit. ZA0 at S = 6 knew all four at 5.38 and 5.44 µs light and 4.67 µs quiet, against 5.77, 5.81 and 4.90 µs for ZDX; ZDX's quiet slowest SM was ahead, 4.96 against 5.04 µs. From S = 4 to 6 ZA0 cost another 0.35-0.43 µs and ZDX at most 0.09. S = 1 to 3 and 5 were not timed with the final build; by other endpoints ZDX knew all four in 4.87-5.04 µs quiet at S = 1, 2, 4 and 6 [E0618].
- **ZA0 puts fewer bytes on NVLink and in shared memory than P5A.** At S = 4 ZA0's producers put 21,120 bytes on NVLink against P5A's 51,200, so use ZA0 where link bytes matter. P5A also stages 51,200 bytes in shared memory against ZA0's 21,120, so a GEMV that reads the staged activation reads 2.4 times the bytes or compacts them first; neither was measured. Under light load the two slowed the consumers' weight reads alike per microsecond, to 94.8 and 94.7 % of the rate with no hand-off with P5A against 94.7 and 94.1 % with ZA0, but P5A's probe iterations took about twice as long as ZA0's, for reasons the record does not establish [E0618].

### How to build P5A

**P5A puts 4 bytes of payload and a 4-byte epoch in each 8-byte word, so the PTX ISA guarantees each word whole in a program with no mixed-size race.** Each block and token is ten words: words 0 to 7 carry the block's 32 data bytes, word 8 its scale byte and 3 bytes of padding, and word 9 padding, so 33 bytes travel in 40 payload bytes, and S = 4 needs 160 blocks x 4 tokens x 80 bytes = 51,200 bytes on NVLink. Stores are two words at a time with `st.relaxed.sys.global.v2.b64`, five pairs a block and token, no fence. Loads are the same pairs with `ld.relaxed.sys.global.v2.b64`, every pair of all four quarters in flight, 25 a thread at S = 4, which is `LDG.E.128.STRONG.SYS` in the SASS, ZA0's instruction too; only the PTX form keeps the guarantee, since a `.v4.u32` load of the words is a mixed-size race that voids it [E0618].

- **Test the epoch for equality, not `>=`.** A word is accepted when both its words' epochs equal the iteration's generation, a 32-bit number unique to each iteration of a launch. A later generation's epoch appears only if the hand-back failed, and then `>=` would accept the wrong data, so equality waits into the deadline and reports a hang; it needs only that the epoch not wrap within the ring's life [E0618]. This is the opposite of the signed `>=` test that waits for a flag or counter signalling data elsewhere (Z's rules 3, 4 and 8, and rule 4 of the guaranteed signal): a word that carries its own data's epoch is tested for equality.
- **The ring** is two receive buffers of 81,920 bytes, alternating by iteration, so a producer writes the buffer its consumers read two iterations earlier. E0618 used no hand-back per buffer: after the value check each consumer SM added 1 to a counter with `red.relaxed.gpu`, each producer SM added 1 to another with `red.relaxed.sys`, and the go warp waited with relaxed loads until both reached 148 before storing the next go. No fence lies on that path, so the reuse rests on measured ordering behind a barrier; the promised hand-back is a `.sys` release in every consumer CTA after its last read and an acquire in the producer before its first store. A P5A ring with no barrier and no fence is not promised, and E0624 measured one only in its own harness, described in the heavy-load section below, so give every wait a deadline [E0624]. A program that also runs ZA0 or any Z kind loses P5A's guarantee [E0618, U].

## The rules of protocol Z

**Z reads each quarter's 16-byte data chunks and 4-byte scale words for zero bytes and re-reads only the chunks that held one, so a scale can arrive before its data without harm. It is correct because each chunk byte, scale included, is written by one producer and tested for zero; it is measured, not promised.** [E0616, E0617, E0618].

1. **Three or more buffers, three control words per buffer, each on its own 128-byte line and zero at the start.** Generation g uses buffer b = g mod R for R buffers. The free mark lives in the producing GPU's memory, and the cleared epoch and the done count live in the consuming GPU's memory, so each word is polled in its reader's own GPU. The clearer stores the free mark and the cleared epoch, each holding the last generation of buffer b whose use has been cleared, the producers poll the free mark, and the consumers poll the cleared epoch. Each consumer SM adds 1 to the done count when it has finished with the buffer, the count is never reset, and the clearer waits on it. Keep both GPUs' kernels resident at once, or a consumer waits for a producer that never runs. A signed difference test, `(int)(value - expected) >= 0`, on every lane's load gives wrap-around safety. E0617 ran rings of three and of two buffers, both clean with the guard and the fenced clear [E0617].
2. **No byte of the payload is ever zero. A zero byte is the arrival flag.** The producer stores each 32-byte data block, one whole sector, and then its 1-byte scale, both with `st.relaxed.sys`, and patches a zero byte to a different non-zero one, which the consumer's zero test accepts. Store an FP8 +0 as -0 (0x80) and clamp an E8M0 scale of 0 to 1, even for an all-zero block. Test each word v with `(v - 0x01010101) & ~v & 0x80808080`, non-zero exactly when a byte of v is zero [E0616, E0617].
3. **Every producer lane polls the free mark itself with `ld.relaxed.sys` until `(int)(free[b] - (g - R)) >= 0`, then stores its data and its scale with `st.relaxed.sys`, with no fence.** For the first R generations g - R is at most zero, so the wait passes at once. When every lane polled the go flag, a producer took 101 cycles from its sighting to the end of the shuffles that follow it, against 584-606 cycles when one control lane polled and handed the result to the others [E0618]; E0617's producers polled the free mark on every lane. Under heavy load the two store orders retried alike, 1.0 % of trials with data first and 1.3 % with scale first [E0616, E0617, E0618].
4. **Before touching buffer b, wait until `(int)(cleared[b] - (g - R)) >= 0`, and issue the buffer's first poll only after that value has returned and been compared.** That is the clear of generation g - R, never of g, whose clear waits for g's own consumers; waiting for g deadlocks. If one thread checks, the SM's other warps wait at a barrier. Without the guard, 29-71 % of heavy-load trials saw an earlier generation's bytes whatever fence the clearer used. E0617's consumer issued the epoch load with its first scale poll and was safe only because the probe compared every byte; a real consumer tests only for zero and could not catch a stale byte. Check in the SASS that the first poll's `LDG` follows the branch on the epoch's value; an acquire after the epoch load also orders them, at the cost of an L1 invalidate. No record ran this stricter order, because E0617's consumer issued the epoch load together with its first poll [E0617, E0616].
5. **Read every quarter at once, and re-poll only the chunks still missing (ZA0).** Every reading thread loads all its 16-byte data chunks of all four quarters and their 4-byte scale words with `ld.relaxed.sys`, every load in flight, tests them for zero bytes in one pass, stages the complete chunks in shared memory, and reloads only the chunks that held a zero. ZA0 issues every load of a round before it reads any, 12 a thread at S = 4 and 17 at S = 6, and at S = 4 knew all four 0.68-0.73 µs before ZDX under light load at the median SM, and 0.57 µs before it quiet [E0618]. To start on quarter 0 first, poll quarter 0's data and scale words alone until no byte is zero, then each later quarter in turn (ZDX). A load whose scalar elements are wider than the 1-byte scale stores it reads is a mixed-size race, so the PTX ISA promises nothing for it whatever its scope; only a load that reads each scale as a 1-byte element would be guaranteed, and `ld.relaxed.gpu` would still not be [E0618, U].
6. **Accept a chunk only when none of its bytes is zero.** A scale can be visible before its block's data: under heavy load a consumer that polled the scales first found a zero data chunk after its gate had opened in 4.4-19.7 % of quarter-checks, and one that trusted the gate without the test accepted chunks that had not arrived in 251,172 of 2,424,832 heavy-load quarter-checks, neither of which happened quiet or under light load. The test costs 26 cycles, 13 ns, per dependent 16-byte step and 5.5 cycles per KiB streamed, but in an all-at-once read it is most of a round: ZA0's first pass spent 895 cycles quiet and 1,032 under light load on it. Read with strong loads rather than bulk copies: after Z's gate, quiet, at S = 4, in an earlier build of E0618 with that build's endpoints, a default weak `cp.async.bulk` read of a quarter cost 1.41 µs with its proxy fence, issue and wait, against 1.27 µs for strong 16-byte loads [E0618, E0617, E0616].
7. **Join the reading warps before bumping the done count.** All of a consumer SM's reading warps must finish with buffer b before one thread adds 1 to done[b], so the barrier after the last read is part of the protocol. This is reasoned and never tested, because E0617's consumer was a single warp. A count ahead of a warp's last read lets the clearer free a buffer still being read, and then a warp still re-reading a chunk can see the clear's zeros, retry, and accept the next generation's bytes as its own [E0617].
8. **The clearer waits for every consumer's done count, zeroes the buffer, releases, and only then publishes the cleared epoch and the free mark.** Its warp waits until `(int)(done[b] - C * ((g - 1) / R + 1)) >= 0` for C consumer SMs, joins its own lanes, zeroes the buffer with weak 16-byte stores, runs `fence.release.gpu` after those zeroes on every lane that wrote them, stores the cleared epoch with `st.relaxed.gpu`, and stores the free mark with `st.relaxed.sys`. In E0618 each SM's share of the 148-SM clear took 730 ns with the fence and the counter against 238 ns without, quiet, and 9.6 µs against 0.84 µs heavy [E0618]. Without the fence, under heavy load, 46 of 3,943 trials with two buffers and 13 of 3,390 with three saw a stale scale after the new epoch, and 16 heavy-load trials with each ring size hung on erased data. The clearing warp's `fence.release.gpu` costs 403 ns quiet, 532 ns moderate and 10.7 µs heavy per 528-byte clear, against 85 ns, 84 ns and 1.1 µs with no fence. A `.gpu` release does not promise to order the clear before the other GPU's next stores; that it does is measured. The promised form needs `.sys`: a `fence.release.sys` on the clearer with an acquire on the producer cost 1.7 µs per clear quiet and 20.8 µs heavy [E0617, E0616, E0618, U]. If the clear is split over several warps or SMs, each fences and all of them join before the two stores, by `bar.sync` inside a CTA and by a counter across SMs, and E0618's 148-SM clear was measured only behind its go barrier. The clear also relies on every byte the producers wrote having been seen non-zero by some consumer before it, because a byte no consumer checked could have a store in flight that lands after the clear, survives it, and is accepted at the buffer's next use [E0617, E0618].
9. **Clear as soon as the consumers finish, and keep the traffic through the buffer's die until its next use below about 48 MiB.** The producers wait for the free mark, which waits for the clear, so a late clear sits on the producers' path. The clear also pre-touches the buffer's lines, which spares the first read of each line that takes only partial writes a DRAM fill of about 165 ns. With R buffers that is the traffic of about R - 1 hand-offs [E0616, U].
10. **Put a deadline on every wait, and report a hang.** The recycle race fails by hanging when a clear erases the producers' next stores and when a buffer is freed before it is cleared. E0617 bounded every wait at 2 ms per trial under heavy load and 200 µs otherwise, and E0618 gave every iteration a 400,000-cycle deadline [E0617, E0618].

## What Z relies on

**Z's guarantee is measured, not promised, and a guaranteed version would need six changes.** The PTX ISA promises nothing for a program with Z's mixed-size scale race, so Z's correctness rests on the tests, the measured ordering in rules 4, 6 and 8, and the reasoned join in rule 7. A promised version would need scale reads matching the scale stores' scalar elements, a released done count that the clearer acquires, joins of the clearing lanes, a `.sys` release before the free mark, acquires by producer and consumer, and a proxy fence before TMA reads. Nobody built or timed it [E0617, U].

Over 22 runs of E0618 and every Z kind but the weak-read and no-test controls, 186,105,856 quarter-checks saw no wrong value, 28,491,776 under light load and 41,222,144 under heavy load, with ZA0 alone 9,093,120. Counting one trial per iteration, the exact one-sided 95 % bound is below 9.6e-06 per iteration over 314,368 iterations, and the only hangs, 843, came in two runs that another process disturbed. E0618's go waited for every clear, so no consumer reached a buffer before its clear had published and these runs never met the recycle race at the real shape [E0618]. The failures are ordering, not atomicity. A flag stored on another line than its data was early only under heavy load: in 7.1-16 % of sightings with no fence, in 0.38-0.45 % after a `.gpu` release, and in none after a `.sys` release, 0 of 114,437 sightings over at least 12,813 generations; with no fence at all on a quiet link none was early either, 0 of 1,842,594. An unfenced counter fails even on a quiet link and under light load, as the table below shows. The rates swung by hundreds of times between runs. Read the heavy-load rates as "this can fail", not as rates to budget [E0617, E0618].

## The other protocols

The other protocols measured at the real shape, and what each rests on [E0617, E0618]:

| protocol | what it is | what it rests on | measured cost or failure |
|---|---|---|---|
| LL-style words (P5A, P5X) | 4 bytes of payload and a 4-byte epoch per 8-byte word, all pairs of all quarters in flight | the PTX ISA, word by word, in a program with no mixed-size race | all four at S = 4 in 4.80-4.83 µs light, 4.23 µs quiet; 51,200 bytes on NVLink |
| the fenced recipe (P0X) | data, `bar.sync`, `fence.release.sys` and a relaxed counter, the consumer polls and acquires | the PTX ISA | 13.58-13.63 µs light, 11.18 µs quiet; 3.1-3.4 times P5A from the producers' start |
| LL128-style lines | 128-byte lines with a flag chunk in the line, a control lane polling | measured only; the store can split at run time | tore 1,557 of 606,208 quiet quarter-checks with the control lane at lane 31, and 3,495 under heavy load |
| NCCL 16-byte | each lane stores 16 bytes and checks a flag, then re-reads on a miss | measured only | tore 9 times under heavy load after the flag check |
| unfenced counter (P1) | data stores and `red.relaxed.sys.add` on a counter, no fence | nothing | announced incomplete data in 516 of 124,447 quiet sightings with 8 warps' data on the consuming GPU's die 1 (one warp's data, 6 of 148,574) [E0617]; at the real shape, 1,209 and 1,090 of 1,212,416 quarter-checks failed under light load with relaxed and `.cg` loads, and 5.4-22.9 % under heavy load [E0618] |

## Traps

1. **ptxas hoists weak, `.nc` and `.cg` poll loads out of their loop, so `.cg` is not a poll.** In a loop with no other memory operation and an address that does not change, it emits the load once before the loop, at 4 and 16 bytes per lane and even inside `asm volatile` with a `"memory"` clobber, so the loop spins on its first value. `ld.global.cg` compiles to the strong `LDG.E.STRONG.GPU` and saw every store, but the PTX load is weak, so the PTX ISA lets ptxas hoist it. ptxas kept `ld.relaxed.gpu` in its loop, and the PTX ISA forbids hoisting `ld.volatile`. E0616's witness tested only `ld.relaxed.gpu` among the relaxed forms, so check in the SASS that every poll's `LDG` sits inside its loop [E0616, U].
2. **A lane that runs code alone before a store its warp shares can split the store at run time.** A producer warp whose control lane polls the go and issues the reds split its one `STG.E.128.STRONG.SYS` into two groups in all 9,472 warp-iterations of every cell: the control lane alone, then the other 31 lanes 0.85-0.89 µs later quiet and 1.00-1.01 µs later heavy. With only `__shfl_sync` before the store, lane 0 ran late and 16.5-18.6 % of LL128 lines tore. Neither the PTX ISA nor CUDA promises that a warp's lanes store together, so run the same code on every lane up to its shared stores, or keep the control lane out of the lines the others write [E0618, E0617, U].
3. **Partial writes into lines not in L2.** A 1- or 4-byte write into a line missing from the receiver's L2 does not bring the line in, from the other GPU or the same GPU's other die, so its first read pays a DRAM fill and is no faster than one nothing wrote; [memory-hierarchy](memory-hierarchy.md) has the table [E0616].
4. **A weak or `.nc` read of a receive buffer hangs or accepts stale bytes.** Both appear to keep hitting the copy in the poller's L1. Across a Z buffer's clear and rewrite they hung in every generation in three of E0616's four cases. In the fourth, with another SM clearing under background traffic, they accepted stale non-zero bytes in 78 (weak) and 68 (`.nc`) of 192 generations, which is silent corruption. At the real shape, Z read with weak loads accepted stale bytes in about half of its quarter-checks and hung in 18 % on a quiet link, and showed neither beside weight reads, which evict L1. The PTX ISA permits both outcomes. A weak read of the data after a strong gate was right in 768 of 768 generations, but the reason is not known, so do not rely on it [E0616, E0618, U].

## The guaranteed signal

**The PTX ISA's contract for a release and an acquire, in seven rules** [U].

1. **Join the producer's warps before the release, and release once per CTA.** The threads that wrote the tile must reach a CTA barrier first [ordering-and-atomics](ordering-and-atomics.md). A tile that several CTAs write needs one flag per CTA, or a counter each CTA bumps with `red.release.sys.add` and the consumer acquires; across 4,096 CTA tiles of 64 KiB under 64-CTA NVLink5 background load, both STG stores followed by `red.release.sys.add` and a TMA store followed by `cp.async.bulk.wait_group 0` and `red.release.sys.add` passed 0 of 4,096 bad trials (0 hangs), whereas unfenced `red.relaxed.sys.add` negative controls failed 15 of 4,096 trials in both modes [E0629]. Non-returning `red.release.sys` matches `fence.release.sys` followed by `red.relaxed.sys` or `st.relaxed.sys` at the `.sys` fence plateau (1.94 µs per operation from 1 CTA, and 3.22-3.25 µs from 8 to 148 CTAs whether they shared one hot counter or used one counter each), while returning `atom.release.sys.add` adds a round trip (3.42 µs from 1 CTA, 4.51-4.90 µs from 8 to 148 CTAs) [E0629]. Bumped with `red.relaxed.sys.add` and no fence, a counter announced incomplete data in 516 of 124,447 quiet sightings when 8 warps' data sat on the consuming GPU's die 1 (6 of 148,574 with one warp), and in 10-26 % of sightings under heavy load with the flag apart from the data [E0617, E0616, U].
2. **The consumer acquires, then joins the warps that read.** The polling warp reads the flag once more with `ld.acquire.sys` or issues `fence.acquire.sys`. An `ld.acquire.sys` poll iteration cost about 54 ns more than a relaxed one. Do not acquire with `fence.acq_rel.sys` or `fence.sc.sys`: both carry a full `.sys` fence, whose MEMBAR costs 3,043-3,192 cycles from one SM, about 1.6 µs, and more when many SMs fence at once (see the budget table below) [E0471, E0404], while `fence.acquire.sys` compiles to a lone `CCTL.IVALL` [E0617]. The acquire covers only the polling thread, so the other warps must reach a CTA or named barrier after it; a plain shared-memory flag is not enough [E0616, E0615, E0617, U].
3. **Poll with `ld.relaxed.sys` or `ld.volatile`, reading the flag store's own scalar elements.** Only these and `ld.acquire.sys` are promised coherent with the other GPU's `st.relaxed.sys`; `ld.volatile` has relaxed `.sys` semantics and a `.gpu` load is not. A poll that reads a 16-byte vector whose store was 4 bytes is a mixed-size race that may tear its sequence number, so read the flag's own 4 or 8 bytes and keep the strong load inside the loop [E0616, U].
4. **Wait for the sequence number to reach at least the generation, using a signed difference.** A consumer accepts `>=` the expected generation, not equality, because a reused flag may already hold a later number; test `(int)(value - expected) >= 0` so wrap-around is ordered. This is for a flag or counter that signals data elsewhere; a word that carries its own data's epoch, as in P5A, is tested for equality. Both GPUs' kernels must also be resident at once, or a consumer spins on a producer that never runs; E0613 used one cooperative launch over both GPUs [E0617, E0613, U].
5. **The TMA proxy needs its own fence, and over NVLink5 a P2P TMA store needs `wait_group 0` plus `fence.release.sys` or `red.release.sys` before signalling.** A thread that wrote the shared copy issues `fence.proxy.async.shared::cta` and meets at a CTA barrier before one thread issues the copy, and a consumer that will read the tile with TMA issues `fence.proxy.async.global` after its acquire. Over NVLink5 (64 KiB P2P TMA store under 64-CTA background load), both `cp.async.bulk.wait_group.read 0` (51-58 bad trials of 4,096) and `cp.async.bulk.wait_group 0` without `.sys` release (43-49 bad trials of 4,096) or with `red.relaxed.sys.add` (15 bad trials) fail, whereas `cp.async.bulk.wait_group 0` followed by `fence.release.sys` or `red.release.sys.add` passes 0 of 4,096 [E0624, E0629]. [tma](tma.md) has the single-GPU copy mechanics [U].
6. **Hand each buffer back with a release and an acquire, per CTA.** Before a producer overwrites a buffer its consumers already read, every consumer CTA that read it must release and some producer must acquire, or a load may read the overwrite. Let a warp other than the polling warp issue it, or that warp's next poll waits behind a full `.sys` fence. Protocol Z replaces this hand-back with a clear on the consumer's GPU behind a `.gpu` fence, an epoch the consumers check and a free mark, which is measured rather than promised [E0617, E0609, U]. If the producer overwrites the buffer with a bulk store, the thread that issues it also issues `fence.proxy.async.global` after the CTA barrier that follows its acquire and immediately before `cp.async.bulk`, because the copy writes through the async proxy what the consumers read through the generic one; this rests on the PTX ISA's prose and example, not on its formal clause list [U].
7. **Poll each GPU's own unicast copy, never a multicast address.** Only `multimem.*` operations are valid on a multimem address; any other access is undefined [E0614, U].

### The recipe and its budget

**The guaranteed recipe**, with the fence-free protocols above [E0618, U]:

1. **Store the tile** into the consumer GPU's memory with P2P `st.relaxed.sys`, whole 32-byte sectors where the data allows. Reads favour lines homed on the consumer's die, because a first access from the other die crosses between the dies, about 193 ns, and the release favours die 0: one after data on the consuming GPU's die 1 added 210-322 ns more than after data on its die 0, a fixed-phase sample [E0617, E0507, E0550].
2. **Join the CTA's warps.**
3. **One thread issues `fence.release.sys` and stores the tile's sequence number to each flag line with `st.relaxed.sys`**, one line per die that holds consumers; with one line, `st.release.sys` alone does.
4. **Each consumer SM's one warp polls its die's flag** with `ld.relaxed.sys` until it reads at least the number.
5. **That warp acquires** and meets the SM's other warps at a CTA barrier.
6. **The warps read the tile.**
7. **Each consumer CTA hands the buffer back**, as rule 6 says [E0617, U].

**The budget.** The parts of one hand-off, each measured where it could be [E0616, E0617, E0613, E0618, E0609, E0471]:

| part | cost |
|---|---|
| the flight, last store instruction to data complete in the receiver's L2, a derived bracket and not a timed span | 1.03-1.62 µs quiet, 1.37-2.32 µs under light load |
| a poll of the other GPU's flag with `ld.relaxed.sys`, every end on die 0, in E0616's fixed-phase harness | 1,829 ns push (1,799-1,939 ns by run), 2,540 ns pull, the round trip, medians of three pooled runs |
| one poll iteration, `ld.relaxed.sys` / `ld.acquire.sys` / 16-byte bulk copy | 228 / 283 / 355 ns push |
| the producer's release after 16 bytes to 4 KiB of data | +1.54-1.60 µs quiet, +7.3-8.1 µs heavy; 1.5-1.9 and 7.3-8.7 µs over every placement |
| an empty `.sys` fence, 8 / 24 or more SMs fencing at once | 3,857 / 7,632-7,646 cycles, about 2.0 / 3.9 µs |
| the whole fenced recipe at S = 4, P0X | 12.49-12.55 µs light and 10.18 µs quiet from the producers' start, 13.58-13.63 and 11.18 µs from the go |

Budget with the measured end-to-end time, not the sum of the parts: they are sampled differently and the release grows with the fencing SMs. Quarter 0 took P0X 9.25-9.29 µs from the producers' start under light load and 7.10 µs quiet, against 2.87-3.03 and 2.21 µs for ZDX, so the release, the counter and the acquire added about 6.3-6.4 µs light and 4.9 µs quiet, more than one warp's release alone. A likely reason, an inference, is that all 148 producer SMs release at once and an empty `.sys` fence costs about 3.9 µs once 24 or more SMs fence [E0618, E0471].

### Ordering data before the flag

**A release is what orders the tile's stores before the flag, and its cost is the wait for the data's stores plus the fence itself, in a split nobody measured; an empty release costs more from a die-1 writer.** Replacing the flag's `st.relaxed.sys` with an empty `st.release.sys` added 1,572-1,589 ns with the writer on GPU A die 0 and 1,858-1,887 ns with it on die 1, at the median over 64 pollers, so a die-1 writer's release costs 286-298 ns more. A release after real data waits for the data's acknowledgements, so it costs more than an empty one [E0609, E0617]. Use `red.relaxed.sys.max` instead of `st.relaxed.sys` only where many writers race and the maximum is all that matters: it was 7-23 ns sooner at the median over 64 pollers [E0609]. In E0613's background pattern, a `fence.acq_rel.sys` after a warp's own 64 KiB of NVLink stores waited a mean of 4.32-5.34 µs at 0.07-0.31 TB/s per direction, 10.40-10.99 µs at 0.54-0.58 TB/s and 27.76-30.31 µs at 0.71 TB/s, so budget these for a producer that releases after real data, as an inference for a fresh tile [E0613].

## What a write costs, by destination

**A 1-byte store costs what a 4-byte one does in latency to every destination, but to the other GPU the rate is set by stores per second up to a sector and by bytes beyond: 148 SMs achieved about 8 G checked store instructions per second up to a sector, then about 625 GB/s, and a 1-byte store achieves 8 % fewer stores per second than a 4-byte one and 22-28 % fewer than a full sector** [E0616].

**Latency.** Added round trip against one lane storing 4 bytes, in ns, at the median of three runs with a 95 % interval [E0616]:

| destination | 4-byte round trip | one lane, 1 B | a full 32-byte sector | a full 128-byte line | 32 lanes of 4 B over 32 lines |
|---|---:|---:|---:|---:|---:|
| the other GPU | 2,008 | -4 (-23 to +24) | -28 (-51 to -6) | -27 (-60 to -1) | +89 (+71 to +99) |
| the other GPU, through the multicast address | 2,014 | +6 (-13 to +34) | -39 (-63 to -16) | +8 (-23 to +29) | +72 (+55 to +83) |
| the same GPU, the same die | 634 | +51 (+10 to +78) | -36 (-45 to -26) | -36 (-51 to -24) | +45 (+36 to +62) |
| the same GPU, the other die, polled at the line's home | 778 | +0.5 (-12 to +14) | -31 (-39 to -18) | -16 (-28 to -3) | +29 (+16 to +46) |
| the same GPU, the other die, polled on the writer's die | 848 | +9 (-2 to +19) | -214 (-230 to -202) | -267 (-277 to -256) | +75 (+57 to +93) |

- **Size and lane shape inside one sector do not change the latency, with one exception: a line homed on the writer's other die and polled from the writer's die.** There a one-lane store of 1-16 bytes took 817-904 ns from store to answer, while a full sector took 564 ns and a full line 545 ns, 206-284 ns sooner than a 4-byte store in every run. A plausible reading is that the writer's die keeps a valid copy of a fully written sector of a far line, while a partly written one must be completed at its home first, an inference from timing. The 1-byte store on the same die reads +51 ns, but its three runs gave +65, +49 and +4 ns, so no difference is claimed [E0616].
- **The rate is per store up to a sector, then per byte.** 148 SMs reached 7.4, 8.0 and 9.5-10.2 G checked store instructions per second at 1 byte, 4 bytes and a full sector, and 11.6, 15.2 and 14.2-15.5 G drained; bytes per second with lines or 512-byte instructions were 622-628 GB/s checked and 669-705 GB/s drained. The checked rate runs until 148 receiver SMs have read every byte, with no fence; the drained rate until every producer's own fence has completed, and neither is a proven limit. The gap is not separated: the checkers' reads compete with the incoming writes, and a producer's `.sys` fence may complete before a receiver can read the stores [E0616].
- **Weak stores are slower than strong ones.** Weak `st.global` of full 128-byte lines delivered 353 GB/s, checked, against 628 GB/s for `st.relaxed.sys`; the weak producers left their stores in 1.4-8.9 µs of a 61-64 µs repetition and reached the receivers over 27-37 µs [E0616].
- **In the real producer pattern the bytes are not the limit.** Two stores per token from every SM delivered 10.8 G store instructions per second to the other GPU, checked end to end, 5.41 G block-and-scale pairs and 178 GB/s, far below the link's byte rate, while its producers issued about 27.8 G instructions per second, 187.6 M per SM, so the number of stores and their completion set the time [E0616].
- **What to do.** Write whole 32-byte sectors, do not scatter one instruction over many lines, use strong stores in bulk, and send unicast rather than multicast, which costs stores per second (see the multicast section); all of this is measured, not promised [E0616].

## Flag round trips by die path

**The four fast paths poll every flag on its home die, and each GPU whose end sits on die 1 adds about 145 ns.** A writer SM on GPU A stores a sequence number to a flag line F in GPU B's memory with `st.relaxed.sys`, a responder SM on GPU B polls F with `ld.relaxed.sys` and stores the same number to an answer line G in GPU A's memory, and the writer polls G, timing the round trip on its own clock so no shared clock enters. One 16-warp CTA ran on every SM, one responder, 128 round trips per path, figures over two runs and both directions [E0609]:

| pattern | best | median |
|---|---:|---:|
| writer's end and line, poller's end and flag all on die 0 | 1,674-1,708 | 1,757-1,784 |
| GPU B's end on die 1, polling a flag homed on die 1 | 1,808-1,850 | 1,907-1,924 |
| GPU A's end on die 1, flag and poller on die 0 | 1,803-1,847 | 1,899-1,928 |
| both GPUs' ends on die 1, all four parts there | 1,966-1,997 | 2,049-2,066 |

- **Each end costs the same 135-150 ns, and no address escapes it; both ends add 272-294 ns.** E0611 timed every 128-byte line of two 2 MiB pages per GPU and every 32-byte sector of a third; no line took another die path than its dies predict, at a sensitivity that catches a whole die step on all but 16 of the 262,138 lines and sectors. Choose dies, not addresses [E0609, E0611].
- **Polling a flag across from its home costs 203-237 ns more at the median than putting that GPU's whole end on die 1.** Against every end on die 0, one flag polled across adds 347-383 ns when the other GPU's end sits on die 0 and 488-521 ns when it sits on die 1, and polling both flags across adds 700-737 ns. In the one-way time from a die-0 writer on GPU A to one 16-warp poller SM on GPU B die 1, a flag homed on GPU B die 1 was seen 206-215 ns sooner than one homed on GPU B die 0, at the median per run and direction; both times carry the same timer offset, so it cancels [E0609].

## Placing roles and lines on dies

**A kernel can put each role on the die it wants, but must give roles to SMs by their die at run time and learn each line's home die; neither the launch nor the virtual address does it** [E0609, E0614].

- **Roles.** Launch one CTA on every SM and let each CTA take its role from its SM's die, read from `%locality_domain_id`, a register that needs CUDA 13.5 or later, and its rank among that die's SMs. E0609's CTAs each took 163,840 bytes of shared memory, and E0614 launched one CTA per SM cooperatively and kept one SM of the chosen die; other ways to bind work to one die were not used [E0609, E0614].
- **The writer's end** goes on die 0, and so does the answer line it polls. Put each flag on the die of the SMs that read it, one line per die of the receiving GPU, homed on that die. One warp's `STG` can write both lines lane by lane, though E0613's eight lines all sat on one die [E0609, E0613].
- **A line on a chosen die, with the locality API.** `cuMemCreate` with a `CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN` location allocates on one die; E0614's multicast probe is a worked example with peer mapping and multicast binding, and 512 of 512 lines in each of E0610's four placed buffers were homed on their die [E0614, E0610].
- **A line's home in an ordinary allocation is not visible to the driver,** which reads the locality domain of plain memory back as -1, nor to the virtual address. It is the parity of virtual-address bits 12, 13, 14, 15, 17, 18, 19 and 20, exclusive-or'd with an orientation bit of the physical 2 MiB page, redrawn whenever the allocator hands out pages and possibly different between the pages of one buffer, so measure the page where the flag will live. [memory-hierarchy](memory-hierarchy.md) owns the law and [placement](placement.md) the SM map [E0614, E0610, E0525, E0507].
- **Measure the orientation with atomics, not with first atomics.** Load a probe line in the page once, then time several atomics on it from a die-0 and a die-1 SM of the same GPU, and compare the medians of all but each die's first: the home die's are about 200 ns faster. A first atomic from each die picked the wrong home for 66-71 of the 1,088 ordinary lines per GPU and run, where the median of the next three never did [E0610, E0611].

## Remote atomics and loads by die path

**A remote atomic costs 1.53 µs at the median with both ends on die 0 (1.43-1.44 µs at the minimum), and each end on die 1 adds about 145 ns, the same as for a flag.** A requester on GPU A and a line homed on the same die number of GPU B, each cell holding 12,480-12,864 warm atomics from 4 SMs, over two runs and both directions [E0610, E0611]:

| pattern | minimum | median |
|---|---:|---:|
| requester and line's home both on die 0 | 1,431-1,440 | 1,528-1,529 |
| one end on die 1 | - | +144.6-147.7 |
| both ends on die 1 | 1,728-1,735 | 1,819-1,822 |

- **The die costs add.** Each end contributes about 145 ns and both about 290, as for the flag's round trip, so a signal's die cost counts its ends on die 1, not the path between the dies [E0610].
- **The per-line spread after the die terms is smaller than one die step.** A remote atomic's per-line residual had a standard deviation of 18.0 ns, so no address is a shortcut [E0611].
- **E0611's shorter timing span reads the same remote atomics 42-47 ns lower per path, and the die costs agree between the two records to within 1.5 ns** [E0610, E0611].
- **A single remote read costs the same with any kind of load.** The first load of a remote line from an SM took the same time as a weak, `.gpu` or `.sys` load to within 1 ns, 15-21 ns less than a remote atomic, but only for a load the L1 cannot serve, so repeat a read only with a strong load [E0611].
- **A copy on the other die costs the next atomic.** The first atomic after the other die read the line waits 178-182 ns longer than on a line without a copy; [memory-hierarchy](memory-hierarchy.md) has the same effect for loads. Keep SMs of a line's other die from reading a line that atomics update [E0610].

## Copies on the other die and the one-GPU round trip

**On this box, a far atomic that misses the L2 leaves its line only partly filled, and the next far load pays for it; create a flag or counter from its home die.** Loading every sector from the home die first avoids the fill; [memory-hierarchy](memory-hierarchy.md) has the fill times [E0612]. An earlier run of E0610's kernel on another pair of B200s saw no slow far load, and E0612 never ran there, so measure it before relying on this on other boards [E0612].

**One GPU's round trip, with every SM and line on die 0, is 313-331 ns at best and 349-358 ns at the median, and a trip through the other die costs 198-213 ns more at best, 526-529 ns.** Paths with one die round trip cost 184-213 ns more at best than their writer's all-same-die path, those with two 357-403 ns and those with three 532-578 ns. One cost per die round trip does not fit, because the step falls 197-204, 181-190 and 167-173 ns as the path grows, so use the measured differences [E0609].

## NVLS multicast

**A multicast store reaches both GPUs' copies in one operation, and with two GPUs it adds a few ns to the flag round trip and costs stores per second.** A multimem address maps the same bytes on both GPUs, and the NVSwitch fabric writes a store through it into every copy; each GPU then polls its own unicast copy. Binding needs a multicast object, the devices added and the buffers bound; E0614's probe is a worked example [E0614, U]. With two GPUs, plain stores to a multicast address reached 5.0 G stores per second at 4 bytes and 505 GB/s with full lines and 523 GB/s with 512-byte instructions, checked, against 8.0 G and 628 and 622 GB/s unicast, and the real producer pattern at S = 6 added 1,621 ns over its control against 853 ns unicast [E0616].

E0614 compared a multimem flag against a P2P flag with every part on one die of its GPU; six modes took turns on the same lines in three sessions at least 45 minutes apart that agreed within their standard errors. Change in the round trip at the median, mean ± standard error over the sessions [E0614]:

| what goes through multicast | die 0, P2P 1,768 ns | die 1, P2P 2,058 ns |
|---|---:|---:|
| the flag only | +3.6 ± 0.5 | +5.0 ± 0.8 |
| the ack only | +2.5 ± 0.1 | +0.9 ± 0.7, not established |
| the flag and the ack | +6.7 ± 0.8 | +6.4 ± 0.7 |
| 95 % bound for flag and ack, at the median | 10.1 ns | 9.4 ns |

- **Single lines differ widely.** One line's multicast-minus-P2P cost at the median ranged from -72.7 to +74.5 ns over die 0's 600 lines, with a standard deviation of 23.5 ns, while the averages stayed at a few ns. So for one buffer's flag, measure that buffer [E0614].

- **The writer's own GPU sees a multicast flag late.** The writer saw its own copy change 877 ns on die 0 and 1,035 ns on die 1 after the store, one load's return included, against the one-GPU round trip above. Readers on the writer's GPU are likely better served by a local store beside the P2P one, an inference [E0614, E0609].
- **Multicast flag ordering against unicast data.** Under background NVLink traffic, publishing unicast stores with an unfenced multicast flag failed 1,131 of 5,000 trials (459 of 2,000 in repeat), whereas publishing multicast writes with an unfenced multicast flag passed 0 of 5,000. Protocol Z with its data stored through the multicast address, and no separate flag, also passed 0 of 5,000 and ran 2.04 times faster than publishing unicast stores behind a system release fence and a multicast flag [E0623].
- **NVSwitch4 SHARP reduction rounding (RTZ against RNE), FTZ, and extended dtypes.** All SHARP multicast ALU reductions (`LDGMC.E.ADD` and `.acc::f32` `LDGMC.E.HPADD` on BF16x2 and F16x2) truncate strictly toward zero (RTZ) across all 24 adversarial rounding cases, whereas SM arithmetic and `REDG` round to nearest even (RNE); `REDG.F32` forces flush-to-zero (`.FTZ`) while `LDGMC.F32` normalizes -0 + -0 to +0 [E0623]. On the NVSwitch4 multicast address, `LDGMC.E.ADD` also executes `.f64`, `.e4m3x4` and `.e5m2x4`, and each returned the exact sum of its one test input [E0628].
- **TMA directly to multimem and L2-atomic rounding.** On NVSwitch4, `cp.async.bulk` 1D stores and 2D stores with `SWIZZLE_NONE` or `SWIZZLE_128B` to the multicast address succeed at 607 to 610 GB/s one way and 687 to 689 GB/s summed over both directions [E0623, E0628]. `UTMAREDG.2D.ADD` on F32 and BF16 and all six typed 1D `UBLKRED` reductions (`.noftz.add.f16`, `.noftz.add.bf16`, u32 add, s32 min, u32 max and b32 xor) succeed too, whereas 1D and 2D `UTMALDG` from the multicast address fault with `CUDA_ERROR_ILLEGAL_ADDRESS` (700) [E0623, E0628]. With both GPUs reducing at once, `UBLKRED` reached 655.7-655.8 GB/s [E0628]. `UBLKRED` on BF16, F16 and F32, and `UTMAREDG.2D` on BF16 and F32 read back from GPU 0's copy, match bit-exact vectors for round-to-nearest-even arithmetic that keeps -0 + -0 as -0 and keeps subnormals, unlike the SHARP ALU's truncation [E0623, E0628]. That indicates they execute outside the switch, presumably in each GPU's local L2 atomic unit [U: inference].
- **Two-GPU AllReduce: direct P2P beats NVLS across 4 KiB to 32 MiB.** With only two GPUs, direct P2P AllReduce reaches 626.7-630.1 GB/s algorithmic bandwidth at 32 MiB versus 387.9-388.6 GB/s for NVLS multimem, outperforming NVLS at every tested size from 4 KiB to 32 MiB [E0623].

## How cross-GPU times are measured

**A round trip is physical and needs no convention, but a one-way time rests on conventions no measurement can check.** A writer timing its store and the load that saw the answer measures a round trip on its own clock; a one-way time needs both GPUs' `%globaltimer`s and three conventions [E0608, E0609, U]:

- **The offset between the GPUs.** [clocks](clocks.md) has the timers' offset and drift. A symmetric round trip, with the writer and responder on one die number and both lines homed on one, gives the offset if both halves are equally fast; E0609 interpolated each trial's offset between 44 such points per launch, which fit one straight line to 3.2-3.6 ns rms. A path slower in one direction cannot show in these points, so every cross-GPU one-way time assumes there is none [E0608, E0609].
- **The offset X between one GPU's two dies.** X is die 1's timer minus die 0's; it cancels from every round trip and no timing can measure it, so a one-way time between die numbers carries +X or -X, and only sums over both dies' ends or differences carrying the same X are physical. The two dies' sync points agree to 4.9-6.1 ns rms, so X is the same on both GPUs, though not necessarily zero; two untested symmetries put X near -55 to -75 ns [E0608, E0609, U].
- **Equal timer views within a die, and the earliest-of-N bias.** The earliest of several pollers compares SMs assumed to read their die's timer alike, bounded only to about ±30 ns with each SM's own path. [clocks](clocks.md) has the event-placement convention and the earliest-of-N bias; both apply to every one-way time here [E0608, E0609].

**One-way times**, from the writer's store to the first sighting on GPU B, on the timers and with the offsets above. A sighting's time is read after the load that saw the value returns, so each one-way time includes that load's way back from L2 to the SM [E0609]. A row whose writer and pollers sit on different die numbers carries X, as marked; each figure ranges over two runs and both directions, 128 trials per cell, from one SM with 16 warps best/median and the earliest of 64 SMs best/median [E0609]:

| writer's die | F's home | pollers' die | carries | one SM | earliest of 64 |
|---|---|---|---|---|---|
| die 0 | die 0 | die 0 | | 820-833/877-897 | 825-838/872-889 |
| die 0 | die 1 | die 1 | +X | 820-845/884-893 | 823-831/882-890 |
| die 1 | die 0 | die 0 | -X | 954-974/1,020-1,037 | 952-969/1,018-1,034 |
| die 1 | die 1 | die 1 | | 963-974/1,018-1,032 | 972-983/1,024-1,034 |
| die 0 | die 0 | die 1 | +X | 1,013-1,047/1,098-1,099 | 1,001-1,028/1,078-1,085 |
| die 1 | die 0 | die 1 | | 1,175-1,197/1,239-1,244 | 1,151-1,186/1,221-1,229 |
| die 0 | die 1 | die 0 | | 1,171-1,183/1,240-1,253 | 1,159-1,176/1,221-1,234 |
| die 1 | die 1 | die 0 | -X | 1,309-1,338/1,383-1,393 | 1,303-1,315/1,360-1,370 |

- **Split a die-1 end only as a sum.** Splitting each one-responder round trip at the responder's sighting, a store leaving GPU A from die 1 costs 143 + X ns more than one leaving from die 0, and a line homed on GPU B die 1 polled there costs 6 - X ns more than on die 0. Only their sum, about 150 ns, is physical, and it agrees with half the all-die-1 round trip's excess, 136-147 ns. Whether a die-1 end's cost sits in leaving or arriving cannot be told [E0609].

## NV18 topology, coherence, bandwidth and compute overlap [E0622, E0628, E0629]

All of this comes from the second pair of B200s, whose die split the opening section gives [E0622, E0628, E0629].

- **Die 0, the die with %locality_domain_id 0, is the NVLink-near die on both GPUs of this pair, whichever die has more SMs.** Every one of the 148 SMs of each GPU fell into one of two bands in a round trip to a line on the other GPU's die 0: 1,504 ns at the median from die 0 and 1,664 ns from die 1, a step of 160 ns, with no GPC outside its die's band [E0628]. With both ends moved together, an atomic or a load took 1,476-1,502 ns from die 0 to die 0 and 1,772-1,795 ns from die 1 to die 1, 143 to 150 ns per die hop, and E0612's slow far load after a far atomic appeared on both GPUs [E0612, E0622].
- **Remote stores slow only when they land in the other GPU's die 1, while TMA bulk loads slow for die 1 at either end.** With 70 SMs of one die sending to one die of the other GPU, 16-byte `st.relaxed.sys` stores and TMA bulk stores ran 697-704 GB/s one way into die 0 and 659-674 GB/s into die 1, from either die. TMA bulk loads ran 545 GB/s with both ends on die 0, 513 GB/s with one end on die 1 and 483 GB/s with both on die 1 [E0628]. E0628's `LDG.sys` figures from this test read only 8 of each 16 bytes and are retired in [known-wrong](known-wrong.md).
- **A weak or `.nc` load of another GPU's memory caches the line only in the reading SM's L1, not in the reader's L2, and `.relaxed.gpu` and `.relaxed.sys` loads bypass both.** A repeat weak load from the same SM took 79 cycles and a repeat `.nc` load 97, while first loads, from that SM or from a second SM reading the same word, took 2,891-3,055 cycles across NVLink [E0622].
- **Incoming P2P traffic slows a GPU's own HBM reads.** On GPU 1, local HBM reads fell from 2,530-2,552 GB/s alone to 2,260-2,287 GB/s, 10.4 to 10.7 % less, while GPU 0 stored into GPU 1, and to 2,436-2,440 GB/s, 3.5 to 4.5 % less, while GPU 0 loaded from it [E0622].
- **A remote 4-byte store or 4-byte multicast store does not bring its line into the receiving GPU's L2, while a 4-byte reduction, a whole 128-byte line of stores, a 128-byte multicast store and a peer copy do.** After the receiver's L2 was flushed, its first read of the line took 631-638 cycles after a 4-byte `STG.SYS` or `multimem.st`, and 323-331 cycles after a 4-byte `REDG.E.ADD.STRONG.SYS`, a 128-byte line written with 16-byte P2P stores, a 128-byte `multimem.st` or a `cudaMemcpyPeer`. The sender's own copy of a multicast line follows the same rule: its first read took 717-721 cycles after a 128-byte `multimem.st` and 1,032-1,034 after a 4-byte one [E0628].

NVLink rates between the two GPUs, by traffic kind, in GB/s:

| traffic | one way | both ways | tag |
|---|---:|---:|---|
| copy engine | 744-746 | 1,416-1,418 | [E0622] |
| 16- and 32-byte `STG.sys` stores | 698-702 | 1,389-1,400 | [E0622, E0629] |
| 16-byte `LDG.sys` loads that use all 16 bytes | 633-779 | 1,203-1,206 | [E0622] |
| 32-byte `LDG.256` loads (`LDG.E.ENL2.256.STRONG.SYS`) | 710-714 | 1,232-1,247 | [E0629] |
| the same, four loads unrolled | 760-763 | 1,301-1,303 | [E0629] |
| TMA bulk loads of 16 KiB | 762-764 | 1,311-1,312 | [E0622] |
| TMA bulk loads of 4 KiB, one in flight | 321 | 620 | [E0629] |
| TMA bulk stores of 4 or 16 KiB | 703-706 | 1,397-1,405 | [E0622, E0629] |
| TMA bulk stores of 256 B | 672-673 | 1,346-1,349 | [E0629] |
| `red` f32 | 693-694 | | [E0622] |

The `LDG.256` loads wrote only 2 of their 8 registers (writeback mask 0x81) [E0629], so their rates rest on the inference that the link still carried all 32 bytes of each load [U: inference]. In a sweep of P2P store strides from 4,608 bytes to 2.25 MiB, each 9 times a power of two, stores dipped to 647.87-652.12 GB/s at 36,864 bytes, against 678.64-707.27 GB/s at the other strides [E0622].

**A copy-engine transfer leaves a flag's median round trip near quiet but stretches its tail five to six times, while bidirectional stores and multicast stores slow the median.** The round trip in ns beside traffic in both directions, its rate measured during the run, over two runs [E0629]:

| background traffic | rate, GB/s | median | p99 | maximum |
|---|---:|---:|---:|---:|
| none | 0 | 2,272-2,336 | 2,368-2,464 | 2,368-2,464 |
| a 32-bit `LDG.sys` probe that read 4 bytes per 16-byte slot | 310 | 2,304 | 2,336 | 2,464-2,496 |
| copy engine | 919-1,118 | 2,368-2,624 | 10,848-12,832 | 14,752-14,784 |
| 16-byte `st.relaxed.sys` stores or 16 KiB TMA bulk stores | about 1,390 | 2,784-3,136 | 3,456-4,448 | 3,936-5,248 |
| `multimem.st` | 686 | 2,944-3,808 | 4,448-4,960 | 5,408-5,760 |

- **NVLink traffic did not slow compute-bound `tcgen05` kernels.** `tcgen05` BF16, FP8 and FP4 kernels on all 148 SMs, bound by compute or shared memory, ran 0.00 % slower beside 1.23-1.28 TB/s of bidirectional copy-engine traffic, and 100 FP4 CTAs ran 0.00 % slower beside 48 CTAs moving 1,452.44 GB/s of bidirectional SM P2P traffic [E0622].

## Heavy-load protocol scaling, .sys fences and NVLink atomicity [E0624, E0629]

**Under a 64-CTA NVLink store storm, the hybrid Z consumer, which polls quarter 0 alone and then reads quarters 1 to 3 at once, was fastest at S = 32 but not at every S.** In E0629's storm, 64 CTAs on each GPU stored 16-byte `st.relaxed.sys` into the other GPU, and the protocols' data went from GPU 0 to GPU 1. One warp per consumer CTA read its own SM's slice, where all of E0618's consumer SMs read one shared buffer. The ZA0, ZDX and hybrid consumers also re-polled every chunk on each retry and tested only 2 of each chunk's 16 bytes for readiness [E0629]. All four quarters known, as the mean over consumer SMs and iterations in µs, run 1 / run 2 [E0629]:

| load | S | ZA0 | ZDX | hybrid | P0X with `red.release.sys.add` | P0X |
|---|---:|---|---|---|---|---|
| quiet | 4 | 4.96 / 4.99 | 6.70 / 6.66 | 5.29 / 5.27 | 21.41 / 20.99 | 21.30 / 21.07 |
| quiet | 8 | 6.75 / 6.76 | 7.47 / 7.44 | 6.78 / 6.72 | 21.65 / 21.53 | 21.57 / 21.32 |
| quiet | 16 | 10.45 / 10.40 | 9.92 / 9.92 | 9.78 / 9.79 | 23.93 / 23.34 | 23.99 / 23.38 |
| quiet | 32 | 16.50 / 16.45 | 15.38 / 15.41 | 15.79 / 15.64 | 29.85 / 29.20 | 29.49 / 28.86 |
| storm | 4 | 20.99 / 29.29 | 26.22 / 37.94 | 22.02 / 31.47 | 183.96 / 189.80 | 181.00 / 193.95 |
| storm | 8 | 28.39 / 38.83 | 29.95 / 36.07 | 27.32 / 36.11 | 187.83 / 192.83 | 185.11 / 186.67 |
| storm | 16 | 46.92 / 51.97 | 40.52 / 45.80 | 36.89 / 46.13 | 187.93 / 194.23 | 188.88 / 197.31 |
| storm | 32 | 84.64 / 92.05 | 64.46 / 73.20 | 63.03 / 66.59 | 215.37 / 224.09 | 219.44 / 232.11 |

Under the storm the hybrid led every cell but S = 4, where ZA0 led, and S = 8 and 16 in run 2, where ZDX led narrowly. On a quiet link ZA0 led at S = 4 and, in run 1, at S = 8, ZDX led at S = 32, and the hybrid led the rest [E0629]. Rule 5's ZA0 re-polls only the chunks still missing, so ZA0's place here may not carry over to it [U: inference]. P0X with `red.release.sys.add` in place of its fence and relaxed counter bump came within about 3-5 % of P0X [E0629].

- **E0629's protocol runs found no corrupted word, but only in that one-way harness with one reading warp per CTA.** Its hang counter could not record a hang for ZA0, ZDX, the hybrid or P5A, though no cell exceeded 263.2 µs against its 100 ms deadline [E0629]. E0624's own harness found 0 corruptions and 0 hangs from S = 1 to 8 but used another endpoint, so compare timings only within one record: under heavy load there, the hybrid took 55.35-55.84 µs at S = 4 and 88.63-88.94 µs at S = 8, against 136.53-136.60 and 157.32-163.37 µs for P0X [E0624]. There ZA0 took 58.84-59.18 µs at S = 4, behind the hybrid, the reverse of E0629's order [E0624, E0629].
- **A P5A ring needs each consumer CTA to join its warps before warp 0 hands a slot back.** In E0624's ring, warp 0 of each consumer CTA handed a slot back by storing a flag on the producer's GPU. Without the join (`__syncthreads()`), the consumers timed out after 100 ms on 5,760-10,752 32-bit words, two for each of 2,880-5,376 timeouts, at ring sizes 2 and 3 in both runs. With the join and no `.sys` fence, both runs passed with 0 bad words and 0 hangs, which shows the fence was not needed in this harness, not that it is never needed [E0624].
- **A `.sys` fence costs about twice as much when 8 to 64 SMs fence at once as when one does.** At the median, `fence.release.sys`, `fence.acq_rel.sys` and `fence.sc.sys` took 3,540-3,649 cycles from one SM, and 7,178-7,550 cycles from 8 to 64 SMs that had each stored 0 or 64 bytes first. From all 148 SMs they took 5,869-6,130 cycles after 0 bytes to 4 KiB per SM, and 6,263-6,551 cycles after 64 KiB per SM [E0624]. On one quiet CTA of 256 threads, one `.sys` fence per 64 signals took 3.01 µs against 113.8-114.1 µs for a fence per signal, 37.7 times faster, but a run with no fence took 1.32 µs and also passed, so the test does not show which fences are needed. After `fence.acquire.sys`, re-reading 32 warm local 128-byte lines took 489-492 cycles against 252 before it, so the acquire invalidates L1 [E0624].
- **Many SMs polling one line on the other GPU did not serialize.** With 1 to 148 SMs polling one line on the other GPU, one thread each, the slowest SM took 3,182.1-3,266.7 cycles per `ld.relaxed.sys` poll and 3,242.2-3,320.5 cycles per `atom.relaxed.sys.cas` poll [E0624].
- **Do not rely on an NVLink store larger than 128 bytes arriving whole.** Under 64-CTA background load, 128-byte coalesced stores, with all lanes in lockstep or with lane 0 storing after reconvergence, and 128-byte TMA bulk stores showed 0 mismatches between the first and last words a reader saw, while 256-, 512- and 4,096-byte TMA bulk stores showed 95,371-196,577. Above 128 bytes the two checked words lie in different 128-byte lines, so these counts do not separate torn stores from a reader that saw the two lines at different times. 32-byte stores were tested only without that load [E0624].

## Not known

- **Protocols above S = 32 tokens,** and a P5A consumer that reloads only the chunks still missing [E0618, E0624, E0629].
- **More than two GPUs on one NVSwitch4 node, and SHARP across nodes,** including whether NVLS multimem reductions then overtake direct P2P collectives [E0623, U].
- **Cross-GPU L2 retention hints (`ELL2` and `EFL2`) when the working set overflows L2, above 80 MiB.** E0629's check, an 8 MiB target beside a 64 MiB distractor, fit in L2 and could not tell [E0629].
- **How much a `nanosleep` backoff delays a poll's sighting of a store, and whether atomic polls of one line by many SMs of the line's own GPU serialize** [E0613, E0615, E0616].
- **A flag's round trip beside full-width 16-byte `LDG.sys` traffic at 633-779 GB/s** [E0622], because E0629's probe read only 4 bytes per 16-byte slot [E0629].
- **Whether a cross-die HBM copy slows P2P stores,** because E0628's background kernel was a 32-bit read loop on one die's SMs that copied nothing, and one of its two arms read its own die's memory [E0628].
