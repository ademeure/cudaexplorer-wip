---
updated: 2026-12-17
sources: uarch-wiki/multi-gpu.md, uarch-wiki/ninja-tricks.md
---
# Multi-GPU signalling over NVLink (B200 pair)

Cross-GPU polls, tile hand-offs, remote stores and atomics, multicast; two B200 pairs (sm_100a) on NVSwitch4 [E0613, E0622], nothing on B300. Neighbours: [ordering-and-atomics](ordering-and-atomics.md), [tma](tma.md).

Terms: **home die** = die whose L2 half holds the line; **end** = writer SM + its polled line, or flag line + its poller; **strong** load = `.relaxed`/`.acquire` at `.gpu`/`.sys`, or `ld.volatile`; **go** = store from the consuming GPU starting producers; **quarter** = 1/4 of hidden 5,120 (MXFP8) for all S tokens; **light** = consumers' L2 weight reads + 0.37 TB/s NVLink stores, **heavy** = 0.68-0.69 TB/s NVLink + 14.6-14.7 TB/s L2 reads [E0618, E0617].

## Hazards

- !! Weak `ld.global` and `.nc` saw 0 of 1,152 remote stores → hang; on a reused buffer, silent stale bytes. Strong loads for every cross-GPU read [E0616, U].
- !! ptxas hoists weak, `.nc` and `.cg` poll loads out of a loop with no other memory op, even in `asm volatile` with `"memory"`; `.cg` is weak in PTX → not a poll. Check in SASS the poll LDG is inside its loop [E0616, U].
- !! Mixed-size race voids the PTX guarantee: 16-byte read of a 4-byte flag, `.v4.u32` over `.v2.b64` LL words, >1-byte read of 1-byte scale stores [E0616, E0618, U].
- !! No release before the flag: an unfenced `red.relaxed.sys.add` counter announced incomplete data in 516 of 124,447 quiet sightings and 5.4-22.9 % heavy. A flag on another line than its data was early under heavy load in 7.1-16 % of sightings with no fence and 0.38-0.45 % after a `.gpu` release, and in 0 of 114,437 after a `.sys` release. With no fence on a quiet link, 0 of 1,842,594 were early, so quiet tests hide it. Release at `.sys` scope [E0617, E0618].
- !! A lane running code alone before a warp-shared store splits it at run time → same code on every lane up to shared stores [E0618, U].
- !! LL128-style lines, the NCCL 16-byte scheme and weak `cp.async.bulk` reads all tore → bulk reads only behind a check of every byte [E0617, E0618].
- !! Acquire covers only the polling thread → CTA or named barrier after it [U].
- !! Flag/counter: accept `(int)(value - expected) >= 0`; LL word carrying its own data's epoch: equality [E0617, E0618, U].
- !! Both GPUs' kernels co-resident (cooperative launch); deadline every wait, report the hang [E0617, E0613, U].
- !! Only `multimem.*` is valid on a multicast address → poll each GPU's unicast copy [E0614, U].
- !! TMA proxy: `fence.proxy.async.shared::cta` + CTA barrier before the copy; TMA reader `fence.proxy.async.global` after the acquire; producer `cp.async.bulk.wait_group 0` (no `.read`) before releasing; bulk overwrite of a handed-back buffer: `fence.proxy.async.global` right before `cp.async.bulk` (PTX prose) [U].
More: stale-byte and tear counts, the four traps in full → [uarch-wiki](../../uarch-wiki/multi-gpu.md#traps)

## Polling

4-byte round trip added vs `ld.relaxed.sys` push quiet, 3 runs; loop ns/iter push / pull [E0616]:

| form | SASS | added ns | loop ns |
|---|---|---:|---:|
| `ld.relaxed.sys` | LDG.E.STRONG.SYS | 0 at 1,805 / 1,939 / 1,799 | 228 / 1,568 |
| `ld.relaxed.gpu` | LDG.E.STRONG.GPU | +16 / +17 / +20 | 230 / 1,569 |
| `ld.acquire.sys` | + CCTL.IVALL | +146 / +36 / +151 | 283 / 1,622 |

- Only `.sys` and `.volatile` are promised coherent with `st.relaxed.sys`; `ld.relaxed.gpu` is measured only [E0616, U].
- Poll `ld.relaxed.sys` from one SM on the flag's home die, warps with one load in flight at staggered slots, acquire once on a sighting; more SMs barely help [E0609].
- LDG polls beat bulk-copy polls quiet and under E0619's light load (118 SMs streaming L2-resident weights, 0.295 TB/s of incoming stores), by 6-50 ns quiet and 34-67 ns loaded [E0619].
- Stream weights with TMA: with weights from HBM, a 4-byte poll saw a store ~21 ns later than quiet beside TMA weights vs 99 ns beside LDG weights at their 48 KiB plateau (one polling SM, 118 streaming) [E0619]. Every SM polling: keep each polling SM's weight reads ~48-64 KiB in flight [E0615].
- Background cost to a flag round trip whose writer and responder SMs run no background (the shared path only): L2 ≤ +53 ns; NVLink stores +73 to +116 ns at 0.31 TB/s, +1.89 to +3.75 µs at 0.71 TB/s. A poll from an SM that runs the traffic itself takes 268-295 ns (L2 loads, 20.1 TB/s), 359-408 ns (loads with stores, 13.1 TB/s) or 444-494 / 842-910 ns (large load stream), against 188-200 ns quiet [E0613].
More: other poll forms → [uarch-wiki](../../uarch-wiki/multi-gpu.md#which-loads-see-another-gpus-stores); bulk-copy polls, bare-loop periods, weight-stream poll choice by size → [uarch-wiki](../../uarch-wiki/multi-gpu.md#how-to-poll); traffic table → [uarch-wiki](../../uarch-wiki/multi-gpu.md#what-other-traffic-costs-a-flag)

## Hand-off at the real shape (S = 4)

All four quarters known, µs, median SM, from the go light run 1 / quiet, and from producers' start (megakernel view) light / quiet [E0618]:

| kind | from go | from producers' start |
|---|---|---|
| P5A (LL words, all at once) | 4.83 / 4.23 | 3.74 / 3.24 |
| ZA0 (Z, all at once) | 4.95 / 4.28 | 3.85 / 3.29 |
| ZDX (Z, quarter 0 then each) | 5.68 / 4.85 | 4.59 / 3.86 |
| P0X (fenced recipe) | 13.58 / 11.18 | 12.49 / 10.18 |

- Read every quarter at once: ≥0.65 µs ahead of one-quarter kinds light [E0618].
- ZA0 moves 21,120 B on NVLink vs P5A 51,200 → ZA0 where link bytes matter; P5A fits S = 4 only [E0618].
- ZDX knows q0 0.33-0.59 µs sooner, then quarters 1-3 cost 1.6-1.7 µs more. A scale-byte gate before data costs a round trip, proves nothing [E0618].
More: second runs, slowest-SM columns, P5X/ZA/ZH, quarter-0 table, S = 6, P5A ring → [uarch-wiki](../../uarch-wiki/multi-gpu.md#the-handoff-at-the-real-shape)

## Protocol Z (measured, not promised)

Zero byte = not arrived; consumers re-read only chunks with a zero [E0616, E0617, E0618].

1. R ≥ 3 buffers, b = g mod R; free mark (producer GPU), cleared epoch + done count (consumer GPU), each on its own 128-byte line, zero at start [E0617].
2. Payload never zero: 32-byte block then 1-byte scale, `st.relaxed.sys`; FP8 +0 → -0 (0x80), scale 0 → 1. Test `(v - 0x01010101) & ~v & 0x80808080` [E0616, E0617].
3. Every producer lane polls `ld.relaxed.sys` until `(int)(free[b] - (g - R)) >= 0`, then stores, no fence [E0617].
4. Consumer waits `(int)(cleared[b] - (g - R)) >= 0` (waiting for g deadlocks), first poll only after the compare (check SASS; never run in this strict order) [E0617].
5. Accept a chunk only with no zero byte, gate or not [E0618].
6. Join all reading warps before one thread adds 1 to done[b] (reasoned, untested) [E0617].
7. Clearer: wait `(int)(done[b] - C * ((g - 1) / R + 1)) >= 0`, join its lanes, zero, `fence.release.gpu` on every writing lane, then `st.relaxed.gpu` the cleared epoch and `st.relaxed.sys` the free mark. A clear split over warps or SMs fences in each and joins all of them (`bar.sync` in a CTA, a counter across SMs) before the two stores. It is safe only if consumers saw every producer byte non-zero first. No fence → stale scales and hangs heavy; `.gpu` ordering is measured only [E0617, E0618, U].
More: rule detail, ZA0 read pattern, clear costs → [uarch-wiki](../../uarch-wiki/multi-gpu.md#the-rules-of-protocol-z); evidence, what a guaranteed Z needs → [uarch-wiki](../../uarch-wiki/multi-gpu.md#what-z-relies-on); other protocols → [uarch-wiki](../../uarch-wiki/multi-gpu.md#the-other-protocols)

## Guaranteed recipe (PTX contract) [U]

1. P2P `st.relaxed.sys` the tile, whole 32-byte sectors, into lines homed on the consumer's die [E0617].
2. `bar.sync` the writers; one thread `fence.release.sys`, then `st.relaxed.sys` the sequence number to one flag line per consumer die (one line: `st.release.sys` alone). Multi-CTA tile: flag per CTA or `red.release.sys.add` counter (`0/4,096` bad with `STG` or `TMA + wait_group 0` under 64-CTA NV18 load) [E0617, E0629, U].
3. One warp per consumer SM polls, then `ld.acquire.sys` once or `fence.acquire.sys` (a lone CCTL.IVALL [E0617]), never `fence.acq_rel.sys` or `fence.sc.sys` (MEMBAR 3,540-3,649 cy on this box, 3,043-3,192 on single-GPU B200s); CTA barrier; read [E0616, E0624, E0471, E0404].
4. Hand back per consumer CTA (release, producer acquires), from a warp other than the poller [E0617, U].
- Budget end to end, not by parts: release after 16 B-4 KiB +1.54-1.60 µs quiet, +7.3-8.1 heavy [E0618].
More: the 7 contract rules, budget table, release costs after data → [uarch-wiki](../../uarch-wiki/multi-gpu.md#the-guaranteed-signal)

## Stores, dies, atomics

- 4-byte store round trip: other GPU 2,008 ns, same die 634. 1 B costs what 4 B does. Rate is per store up to a sector (8.0 G checked instr/s at 4 B, 148 SMs), then ~622-628 GB/s; weak `st.global` 353 GB/s in E0616's short bursts, but 703.5-704.5 vs 701.1-701.3 strong in E0622's sustained stream → whole sectors, strong stores, unicast [E0616, E0622].
- A partial write into a line missing from the receiver's L2 does not fill it → first read pays DRAM; pre-touch [E0616].
- Each die-1 end adds 135-150 ns to a flag round trip, no address escapes it → choose dies [E0609, E0611].
- Roles from `%locality_domain_id` (CUDA 13.5 or later); writer's end on die 0, each flag homed on its readers' die (`cuMemCreate` + `CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN`, or measure the home by atomics) [E0609, E0614, E0610].
- Remote atomic both ends die 0: median 1,528-1,529 ns; a copy on the other die costs the next atomic 178-182 ns. Create flags and counters from their home die (this box only) [E0610, E0612].
- Multicast: 5.0 G stores/s vs 8.0 G unicast; publishing unicast data behind an unfenced multicast flag failed 1,131 of 5,000, while multicast over multicast and `Z_over_mc` failed 0 of 5,000 [E0616, E0614, E0623, U].
More: store-shape table → [uarch-wiki](../../uarch-wiki/multi-gpu.md#what-a-write-costs-by-destination); die-path tables → [uarch-wiki](../../uarch-wiki/multi-gpu.md#flag-round-trips-by-die-path), [uarch-wiki](../../uarch-wiki/multi-gpu.md#remote-atomics-and-loads-by-die-path); VA home law → [uarch-wiki](../../uarch-wiki/multi-gpu.md#placing-roles-and-lines-on-dies); multicast details → [uarch-wiki](../../uarch-wiki/multi-gpu.md#nvls-multicast); one-way times → [uarch-wiki](../../uarch-wiki/multi-gpu.md#how-cross-gpu-times-are-measured)

## Tricks

### T41. Break the ptxas and L2 poll-loop traps; as an expert option, replace the consumer's acquire with strong loads
(B200 and B300; the expert option needs hand-written SASS and is outside the PTX memory model)
- How: poll `ld.relaxed.sys` or `ld.volatile` across GPUs, `ld.relaxed.gpu` within one; check the LDG is inside the loop; pre-touch each receive buffer from its home die. Expert, for a consumer whose L1 holds reusable read-only data: keep the producer's release, replace the exit acquire with a strong relaxed load, read every cross-SM word with LDG.E.STRONG.GPU after the branch on the polled value; delete the CCTL.IVALL after a compiled `ld.acquire` (KernelBox `sass_textedit`); audit later cross-SM loads for plain LDG.E or LDG.E.CONSTANT.
- Payoff: pre-touch spares ~165 ns per partially written line [E0616, U]; expert option avoids a ~1.1-1.2 thousand-cycle refill per barrier for a 32-lane re-touch of 16-64 KB [E0404, E0409] and a 282.7 cy (B200) / 304.2 (B300) acquire [E0408]. Whole barrier not measured.
- Limits: one cell, two runs, B300, one warp per CTA, L2-resident payload [R0029 B300]. Producer's release is an inference [U: inference]. One plain or `.nc` cross-SM load breaks it [E0405]. Hoisting witness tested only `ld.relaxed.gpu` among relaxed forms.

### T46. Hand data between GPUs in fence-free LL words, a 4-byte epoch in every 8-byte word loaded as .v2.b64
(B200 pair on NVSwitch)
- Why: the fenced recipe is slow, probably because all 148 producer SMs fence at system scope at once [U: inference]; LL words keep the PTX guarantee word by word with no fence [E0618].
- How: 4 B payload + 4-byte epoch per word. Store `st.relaxed.sys.global.v2.b64` pairs; load every pair of every quarter with `ld.relaxed.sys.global.v2.b64` before the first compare (never `.v4.u32`); accept on epoch equality; reuse a buffer only after a hand-back (`.sys` release per consumer CTA + producer acquire). E0618 reused its buffers only behind its go barrier; a fence-free ring is not promised, and E0624's passed only with each consumer CTA joined before the hand-back [E0624]. Deadline every wait [E0618].
- Payoff: from the go, 4.80-4.83 µs light, 4.23 quiet vs 13.58-13.63 and 11.18 fenced, 2.6 to 2.8 times faster [E0618].
- Limits: S = 4 only in E0618; 2.4 times the NVLink bytes [E0618]. A program that also runs a protocol-Z kind loses the guarantee [E0618, U].

## NV18 topology, scaling and SHARP [E0622, E0623, E0624, E0628, E0629]

- Second pair (GPU 0 78 SMs on die 0, 70 on die 1; GPU 1 the reverse): die 0 (`%locality_domain_id` 0) is NVLink-near on both. Round trip to the other GPU's die 0, median 1,504 ns from die 0 vs 1,664 from die 1 [E0628].
- 70 SMs of one die to one die of the other GPU: 16-B `st.relaxed.sys` and TMA stores 697-704 GB/s into die 0 vs 659-674 into die 1, from either die; TMA loads 545 GB/s die 0 to die 0, 483 die 1 to die 1 [E0628]. E0628's `LDG.sys` rows read 8 of each 16 bytes → [known-wrong](known-wrong.md).
- Weak or `.nc` peer loads cache only in the reading SM's L1, not its L2 (repeat 79 / 97 cy vs 2,891-3,055 first); `.relaxed.gpu` and `.relaxed.sys` bypass both [E0622]. GPU 1's own HBM reads 10.4-10.7 % lower while GPU 0 stores into it, 3.5-4.5 % while GPU 0 loads from it [E0622].
- Cold receiver L2, first read: a miss (631-638 cy) after a 4-B `STG.E.STRONG.SYS` or 4-B `multimem.st` (no line or a partly written sector, not separated); a hit (323-331 cy) after a 4-B `REDG`, a 128-B line of 32 lanes × 4-B `STG.E.STRONG.SYS`, a 128-B `multimem.st` or `cudaMemcpyPeer` [E0628].
- NVLink GB/s, one way / both ways: copy engine 744-746 / 1,416-1,418; 16- and 32-B `STG.sys` 698-702 / 1,389-1,400; 16-B `LDG.sys` using all 16 bytes 633-779 / 1,203-1,206; TMA loads of 16 KiB 762-764 / 1,311-1,312 [E0622, E0629]. 32-B `LDG.256` 710-714 / 1,232-1,247 wrote 2 of 8 registers (mask 0x81) [E0629] → 32 B per load on the wire is an inference [U: inference].
- Flag round trip, median (quiet 2,272-2,336 ns): 2,304 beside a 32-bit `LDG.sys` probe (4 B per 16-B slot); copy engine 2,368-2,624, but p99 10,848-12,832; `st.relaxed.sys` or TMA stores at ~1,390 GB/s 2,784-3,136; `multimem.st` at 686 GB/s 2,944-3,808 [E0629]. `tcgen05` BF16, FP8, FP4 on 148 SMs with operands only in SMEM (no global traffic while timed): 0.00 % slower beside 1.23-1.28 TB/s copy-engine traffic; 100 FP4 CTAs beside 48 SM P2P CTAs at 1,452.44 GB/s: also 0.00 %. Rules out clock and power coupling only; a TMA-fed GEMM is untested [E0622].
- SHARP (`LDGMC.E.ADD`, `.acc::f32` `LDGMC.E.HPADD`, BF16x2, F16x2) truncates in all 24 rounding cases; SM math and `REDG` round to nearest even, `REDG.F32` flushes to zero [E0623]; `LDGMC.E.ADD` also adds `.f64`, `.e4m3x4`, `.e5m2x4`, exact for one test input each [E0628]. To the multicast address: 1D and 2D TMA stores 607-610 GB/s one way, `UTMAREDG.2D.ADD` (F32, BF16) and six typed `UBLKRED` forms run, `UTMALDG` faults 700 [E0623, E0628]. `UBLKRED` (BF16, F16, F32) and `UTMAREDG.2D` (BF16, F32, GPU 0's copy) round to nearest even and keep -0 and subnormals [E0623, E0628] → probably each GPU's L2 atomic unit, not the switch [U: inference]. Two GPUs: P2P AllReduce 626.7-630.1 GB/s vs NVLS 387.9-388.6 at 32 MiB, ahead at every size from 4 KiB [E0623].
- Store storm (64 CTAs per GPU, 16-B `st.relaxed.sys` into the other GPU), all quarters known, µs: hybrid Z (q0 alone, then quarters 1-3 at once) fastest at S = 32, 63.03-66.59 vs ZDX 64.46-73.20, P0X 219.44-232.11; ZA0 wins S = 4, ZDX narrowly S = 8 and 16 in run 2; quiet, ZA0 wins S = 4 (S = 8 in run 1), ZDX S = 32 [E0629]. E0629's harness: data GPU 0 → GPU 1 only, one warp per CTA on its own SM's slice (E0618: one shared buffer), every chunk re-polled per retry, 2 of 16 bytes tested → ZA0's rank may not carry to a ZA0 re-polling only missing chunks [U: inference]; 0 bad words there; hangs not countable for ZA0, ZDX, hybrid, P5A [E0629]. E0624 (other endpoints): hybrid ahead at S = 4 → records disagree [E0624].
- P5A ring: join the consumer CTA's warps (`__syncthreads()`) before warp 0 hands the slot back. Unjoined, consumers timed out (100 ms) at ring sizes 2 and 3 in both runs; joined, no `.sys` fence: 0 bad, 0 hangs → fence not needed in this harness, not shown never needed [E0624].
- 64 KiB P2P TMA store: `wait_group 0` + `fence.release.sys` or `red.release.sys` → 0 of 4,096 bad; `wait_group.read 0`, no `.sys` release or `red.relaxed.sys` all failed [E0624, E0629]. `red.release.sys` costs what a `.sys` fence does (1.94 µs per op from 1 CTA, 3.22-3.25 from 8-148 CTAs, hot counter or not); returning `atom.release.sys` 3.42 / 4.51-4.90 µs [E0629].
- `.sys` fence, median: 3,540-3,649 cy from 1 SM; 7,178-7,550 from 8-64 SMs at once, each storing 0 or 64 B first; from 148 SMs 5,869-6,130 after ≤ 4 KiB per SM, 6,263-6,551 after 64 KiB, but the clock started after a grid barrier that followed the stores, so this is not a fence waiting for that data. One quiet 256-thread CTA: a fence per 64 signals 3.01 µs vs 113.8-114.1 per signal, but no fence (1.32 µs) also passed → which fences are needed is not shown. `fence.acquire.sys` invalidates L1. 1-148 SMs polling one line on the other GPU, with `ld.relaxed.sys` or CAS, don't serialize [E0624].
- Don't rely on >128-B NVLink stores arriving whole: under 64-CTA background load, 128-B coalesced stores (lockstep, or lane 0 after reconvergence) and 128-B TMA stores showed 0 first-vs-last word mismatches, 256- to 4,096-B TMA stores 95,371-196,577, but those words sit in different 128-B lines → tear vs reader skew unresolved; 32-B stores tested only without load [E0624].
More: rate and round-trip tables, die and L2 detail → [uarch-wiki](../../uarch-wiki/multi-gpu.md#nv18-topology-coherence-bandwidth-and-compute-overlap-e0622-e0628-e0629); storm table, P5A timeouts, fence and poll cycles → [uarch-wiki](../../uarch-wiki/multi-gpu.md#heavy-load-protocol-scaling-sys-fences-and-nvlink-atomicity-e0624-e0629)

## Unknown

- Protocols above S = 32 tokens and `P5A` partial-chunk reload; >2-GPU NVSwitch4 single-node vs multi-node SHARP scaling; cross-GPU L2 retention hints (`ELL2`/`EFL2`) above 80 MiB (8 + 64 MiB check non-discriminating); QoS flag RTT beside full-width 16-B `LDG.sys`; whether a cross-die HBM copy slows P2P stores (E0628's background was a read loop, not a copy) [E0618, E0623, E0624, E0628, E0629].
