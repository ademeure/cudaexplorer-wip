---
updated: 2026-12-17
---
# Thread-block clusters, distributed shared memory and grid-wide synchronisation

A cluster buys placement, not bandwidth. A cluster, CGA in hardware terms, is a group of CTAs
co-scheduled on one GPC, with shared memory addressable across the group (distributed shared memory,
DSMEM) and one hardware barrier. Eight cluster CTAs reading one L2-resident 2 MiB buffer match eight
CTAs pinned by `%smid` to the same SMs within 0.6 % on B200 and B300, 1.3 % on H100 and 3.4 % on RTX
PRO 6000 [E0506]. In that test each SM read only about 43 B/cy [U: re-analysis of E0506], far below
any L2 limit, and sharing the buffer gained nothing over disjoint buffers [E0506]. Same-GPC readers
of one buffer send 2-4 times fewer L2 read requests [E0520], so sharing may pay where L2 bandwidth
binds, but no record has tested that by placement. A whole-chip lockstep merge without placement
control gained only 3.4 % with a well-shaped 256-thread kernel [E0501]. The default chip is
B200; B300 matched where both were run and is named where it differs, and the RTX PRO 6000 (sm_120a,
GB202) is named where it differs. It covers launching and placement, DSMEM costs, cluster barriers,
handoffs between CTAs and grid-wide synchronisation for persistent kernels.

## Cluster sizes and launching

All three parts take portable clusters of up to 8 CTAs.

| | B200 | B300 | RTX PRO 6000 |
|---|---:|---:|---:|
| largest portable size | 8 | 8 | 8 |
| 16-CTA clusters resident at once (non-portable) | 7 | 7 | 10 |
| 12- or 14-CTA clusters resident at once | 7 | 7 | 12 |

[E0406, E0518]

- Above 8 CTAs a cluster needs `cudaFuncAttributeNonPortableClusterSizeAllowed`. Without it, a cubin
  whose `__cluster_dims__` is 16 or 32 fails with `CUDA_ERROR_INVALID_CLUSTER_SIZE` (912) [E0406].
  `cuLaunchKernelEx` with `CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION` launches clusters of 1-16 CTAs,
  even of a kernel without `__cluster_dims__`, where 16 needs `NON_PORTABLE_CLUSTER_SIZE_ALLOWED`
  (attribute 14) [E0583, E0643].
- `%cluster_ctarank == blockIdx.x % C` held for 128 of 128 blocks at each of 4 cluster sizes on 3
  GPUs. The launch cost does not depend on the cluster size, because 128 blocks start within about
  200 ns at C = 1, 2, 4 or 8. On RTX PRO 6000 that spread falls from 160 to 32 ns, with one wave and
  a 32-ns timer [E0406].
- To get one CTA per SM, ask for at least 120 KB of dynamic shared memory (96 KB on RTX PRO 6000)
  and check that the smids are distinct. With no shared memory, CTAs of different clusters share
  SMs, so the smids of a launch repeat, but no record has seen two CTAs of one cluster on one SM
  [E0518, E0606]. On 148-SM B200 chips, `preferred_cluster=[4,1,1]` over `cluster=[2,1,1]` with `cluster_policy="load_balancing"` packs 4-SM clusters and fills leftover die SMs with 2-SM clusters across all 148 SMs [U]. In a KernelBox plan a cluster forms only from `__cluster_dims__`: a step's
  `cluster` key leaves a kernel without it an ordinary grid (`%cluster_nctarank` 1), where a DSMEM
  load from the other CTA or a multicast to it faults with 700 on B200, while a TMA load into the
  CTA's own shared memory runs [E0643].

## Cluster placement

[placement](placement.md) owns the SM-level placement rules, the smid sets, the capacity floor,
floorsweeping and the per-board die question, including the one-die check [E0543]. A cluster buys no
locality beyond its own GPC. A grid of 16-CTA clusters at one CTA per SM places only 7 clusters, which cover 112 of the 148 SMs on B200 and B300, so it cannot cover the chip [E0518].

## DSMEM addressing

A CTA's own `__cvta_generic_to_shared` result is `(rank << 24) | offset`, and `mapa(a, r)` replaces
the rank field, so `mapa(a, own_rank)` is the identity. It is pure address arithmetic at 1.8-1.9
cycles per op, and there is no MAPA opcode in the SASS [E0407]. TMA, bulk and SYNCS (mbarrier)
instructions take their shared operand in this form, which ptxas builds with `ULEA ..., SR_CgaCtaId,
..., 0x18` even for `.shared::cta`. Without a cluster launch the rank bits are 0 [E0582, E0583].

`ld.shared::cluster` and `st.shared::cluster` compile to the generic `LD.E` and `ST.E`, not to `LDS`
and `STS` [E0411]. A peer's rank in address bits 24-31 faults `LDS` and `STS` with error 715
[E0606]. A remote access therefore pays twice, once for the generic addressing mode and once for the
hop to the peer. Never use `::cluster` for your own CTA's shared memory.

## DSMEM latency and bandwidth

A dependent chase through remote DSMEM costs 8-10 times a local one [E0407, E0606], and independent
remote loads are latency-bound. One warp of 16-byte remote loads sustains 8.9 B/cy, four warps reach
the 21.3 B/cy that one SM serves to one reader, and a reader of 2-15 peers takes in about 32 B/cy
[E0606, E0607]. The first table is for a cluster of 2 and one
warp [E0411], and in the second the bandwidth row is one SM's cap, reached by one warp for stores
and four for loads [E0606].

| | local LDS/STS | `::cluster`, own window | `::cluster`, peer |
|---|---:|---:|---:|
| load chase, cy/load, B200 = B300 | 29 | 55 (+26 generic path) | 225.6-227.8 (+168 to +173 hop) |
| load chase, RTX PRO 6000 | 34 | 56 (+22) | 270 (+214) |
| u32 store, cy/warp-op, B200 | 4.93 | 9.50 (+4.6 addressing) | 10.58 (+1.0 hop) |
| v4 store | 9.70 | 15.83 (+6.1 addressing) | 25.26 (+9.4 hop) |

[E0411]

E0411 also printed 1.38, 1.83 and 1.61 cycles per warp-op for local, own-window and peer u32 loads
from short unrolled bursts. These are issue rates, not throughputs: its peer-load loop ran about 38
cycles per iteration of eight loads against a hop latency of about 170 cycles [U: re-analysis of
E0411], and the sustained rates are the ones above [E0606]. One warp's conflict-free `LDS` runs at
2.00 cycles per op, 64 B/cy [E0364].

Most of the +26 generic path of the load row is not the generic load: ptxas puts a `MOV` between
dependent `ld.shared::cluster` loads, and a chase whose `LD.E` reads its address straight from the
previous load costs 25.00 cycles per load against 23.00 for `LDS` [E0606].

| | B200 | B300 | RTX PRO 6000 |
|---|---:|---:|---:|
| `ld.shared` dependent chase, cy/load | 23-29 | 23-29 | 28-34 |
| `ld.shared::cluster` chase, near peer | 224-231 | 223-230 | 233 in one rig, 270 in the other |
| `ld.shared::cluster` independent, one warp, issue rate (not bandwidth), cy/op | 1.6-2.1 | 1.6-2.1 | 2.0-3.2 (two rigs) |
| `ld.shared` independent, one warp, conflict-free u32, cy/op | 2.00 | 2.00 | 2.00 |
| `st.shared`, one warp | 4.9 | 4.9 | 5.3 |
| `st.shared::cluster`, own window and peer | 9.5 own, 10.6 peer | 9.8 own, 10.6 peer | own not run, 54.4 peer |
| `red.shared::cluster.add` | 17.8 | 17.6 | 53.7 |
| `barrier.cluster.arrive` + wait | 349-360 | 327-360 | 319-347 |
| `barrier.cluster.arrive.relaxed` + wait | 59-84 | 59-84 | 66-76 |
| remote chase by position, one CTA per SM | h(reader) + h(target), h = 90-116; a TPC pair 179-228 | not measured | not measured |
| relaxed barrier, last arrive to release, and back to back | 73-76 (55-94); 94-109 per barrier | not measured | not measured |
| DSMEM bandwidth, one SM sends and one receives | 21.33 B/cy out (64 B per 3 cycles), about 32 in | not measured | not measured |

[E0364, E0407, E0411, E0606, E0607]

The B200 and B300 store and `red` rows are the first two rungs of a ladder that saturates at 32 ops
per rung, at about 25 cycles per u32 store and 52.6 per `red`, and the RTX PRO 6000 values are
slopes over three rungs [E0407, E0411, E0606].

1. **Pipeline DSMEM reads and never chase them.** On B200 whatever the operation (`ST.E`, `STAS`,
   `LD.E` at 32-128 bits, bulk copies) and however many peers it talks to, a warp instruction has no
   fixed cost: a 32-byte request costs as much as a 64-byte one. `red.async.add.u32` is capped at
   17.07 B/cy per SM. With both directions busy, each SM keeps 20.4 B/cy each way for stores and
   17.07 for loads [E0606, E0607]. In 13 of 14 GPC instances on two boards, six SMs could send at most about
   118 B/cy of store data in total, and with every TPC pair streaming both ways most SMs dropped to
   about 19.0-19.3 B/cy [E0607]. On a GB202 Workstation Edition board, a push with `STAS` stores
   wins at 128 B, taking 929-955 cycles against 1,188-1,194 for the faster pull. From 2 KiB to
   64 KiB a pull with cluster loads that signals with a 4-byte `st.async` wins, taking 1,734-1,787
   cycles at 2 KiB and 21,450-21,528 at 64 KiB, 3.04-3.06 bytes per cycle against the push's
   1.89-1.90. So the two cross over between 128 B and 2 KiB, and no size between them was tested. A
   pull that ends with `barrier.cluster` instead still loses to the push at 2 KiB. The 2-CTA
   clusters sat on SMs 0 and 1, and the 4-CTA clusters on SMs 0, 1, 24 and 25
   [Workstation Edition, E0639]. A saturated queue adds latency:

   | remote load to the TPC peer | cycles per load | source |
   |---|---:|---|
   | alone | 193 | [E0607] |
   | intake full | 348-354 | [E0607] |
   | other readers at its cap, or the reader's `ST.E` | about 1,620-1,680 | [E0607] |
   | `STAS` streaming on the reader's SM, batch | about 18,360 | [E0607] |

   On one SM, `STAS` starves `STG` (0.09-0.30 B/cy left next to 8-16 warps of it) and `ST.E` slows
   it to 8.6-8.7 B/cy, while bulk DSMEM copies split the store port evenly with it [E0607]. Bulk DSMEM
   rings move 18.4-20.0 B/cy per sending SM [E0585].
2. **For data, where the two SMs sit matters, not whether they share a TPC.** A dependent load chase
   costs `h(reader) + h(target)`, where a TPC pair's 179-228 cycles is the full round trip. The same
   additive model, with no TPC term, fits `st.async` round trips and store-flag round trips on 840
   pairs. h depends on the TPC's slot in its GPC (89-96 % of its variance), and the smid of a slot
   differs between boards, so a per-smid table holds for one board only [E0606, E0607]. DSMEM stores
   get no TPC shortcut either: `h(a) + h(b)` with a same-TPC term of 0.00-0.73 cycles, and only the
   relaxed mbarrier arrive has a -157.5-cycle TPC shortcut [E0607]. A ladder that times each rung on
   a different SM pair reports the far peer as faster [E0407].
3. **RTX PRO 6000's DSMEM stores cost 2.2-7 times the datacenter parts'** on matched estimators (5-7
   times in one rig), with the same local store cost. Its remote-load issue rate is 1.6 times local
   (3.20 against 2.04 cycles per op), which says nothing about bandwidth, but a measured pull with
   cluster loads beat a `STAS` push from 2 KiB to 64 KiB, at 3.04-3.06 against 1.89-1.90 B/cy at 64 KiB
   [E0407, E0411, Workstation Edition, E0639]. A push pattern that is merely expensive on B200 is
   pathological there, so from 2 KiB up let the consumer pull (item 1).

## Cluster barriers

`barrier.cluster.arrive` carries `MEMBAR.ALL.GPU ; ERRBAR ; CGAERRBAR`, and `.wait` carries
`CCTL.IVALL` [E0404]. The `.relaxed` arrive is a bare `UCGABAR_ARV`, 4.3-5.9 times cheaper [E0407].
It publishes nothing, so use it only where no earlier write must be seen across the barrier, and
that includes DSMEM [E0606]. The warps' stamps after the wait lie 73-76 cycles after the last
arrive's stamp at C = 2-16, all within 0-5 cycles of each other, and back-to-back costs are 94, 101,
104 and 109 cycles at 2, 4, 8 and 16 CTAs. Removing the wait's `CCTL.IVALL` changed nothing with a
cold L1 [E0606]. The default arrive's `MEMBAR.ALL.GPU` alone costs 179-206 cycles from a clean state and
330-347 or 683-697 in a lone cluster after a `STG`, a cold-L1 `ld.global`, an `ld.global.cg` or a bulk copy since the SM's last GPU-scope fence (293-749 per SM across a full-chip launch, depending on the line's address). Whether L1-hit loads, tensor TMA and multicast loads count is not settled [E0607].

A relaxed cluster barrier does not order DSMEM. `MEMBAR.ALL.GPU` or `.VC` does, and
`CGAERRBAR` alone leaves 1.3 % of the elements stale at 8 KB and `ERRBAR` alone leaves 23 %, both on the TPC peer [E0606]. SASS `MEMBAR` has no cluster scope, so a
release-cluster is a GPU-scope fence at GPU-scope cost [E0404, E0582]. A `.relaxed.cluster` arrive or wait adds no SASS. A release-cluster
arrive followed by an acquire-cluster wait on a 2-CTA remote ping-pong costs 859 cycles per round
trip [E0584], against 114 for relaxed [E0606]. `.cluster` is not a memory scope of its own.
[ordering-and-atomics](ordering-and-atomics.md) owns the scope rules.

## Signalling another CTA with an mbarrier

A relaxed remote arrive reaches the other SM of the TPC almost at once by a path of its own, so what
you pay is the waiting warp's wake-up. Wait with all 32 lanes [E0606, E0607].

- A wait polls whenever its warp has another lane that can still run. A failing `TRYWAIT` then
  returns after about 47 cycles, and the `YIELD` ptxas puts at the head of every wait loop without a
  suspend-time hint hands the warp to the other lanes and back, about 98 cycles more when they wait
  in `WARPSYNC.ALL`. A one-lane wait therefore polls about every 150 cycles, and its round trips
  alternate between 210 and 360 cycles to a TPC peer and between 373 and 523 across TPCs [E0606, E0607].
  Lanes that have exited, or are blocked at a `BSYNC` they already executed, do not count; lanes in
  `WARPSYNC`, spinning, sleeping or not yet run up to their `BSYNC` do. A `suspendTimeHint` of 1,000
  ns makes most wakes of a polling wait land at one fixed time but not earlier on average, a hint of
  0 still polls, spinning lanes still starve the waiter, and the hint form adds about 30 cycles to a
  converged wait [E0607]. A converged warp's wake has no granularity: its wake time is one value per
  compiled copy of the loop, and each extra warp waiting on one barrier starts about 2 cycles apart
  [E0607].
- One way, from the send stamp to the woken warp's stamp: 45-48 cycles for a local arrive, 54-59 for
  a remote arrive from a TPC peer at C = 2, 4, 8 and 16 alike, and 124-148 from another TPC [E0606]. The two remote one-way values are differences between two SMs' clocks. The record sets no bound on their offset, but inside one GPC clock64 values agree to at most 40 cycles on B200 and 43 on B300, and to under 20 inside a TPC [E0412], so the round trips that follow are the firm numbers [E0606, E0607].
  Whole-warp round trips are 114 cycles for the TPC pair of a 2-CTA cluster on every TPC of the
  chip, and 270-323 across TPCs [E0606]. Across TPCs the arrive rides the data network: its round
  trip is exactly the `st.async` round trip minus 46 cycles on every pair, and both fit `h(a) +
  h(b)` with no distance term [E0607].
- A remote arrive is visible to the TPC peer 1 cycle after the sender's stamp on all 74 TPCs,
  whatever the TPC's position, while a 4-byte DSMEM store lands 77.5-107.5 cycles after its stamp
  depending on the TPC's slot in the GPC. Within a TPC the signal therefore overtakes the data.
  Stores into either SM do not slow the arrive's median, but a warp on the responder's SM spinning
  `test_wait` over 16 mbarriers raised its round trip from 111 to 248-265 cycles [E0607]. The 111-cycle baseline comes from E0607's D build and the 114 cycles above come from E0606 F7, so the two are not directly comparable.
- Forwarding a global-memory sighting to the TPC partner never brought the partner's median sighting
  earlier: polling for itself won by 96.5 ns or more in every cell but one, and the `st.async`
  forward won at p99 only under twelve 16 KiB TMA copies, for 16.5-19.5 ns more at the median
  [E0615].

## Handing data to another CTA

Push the data with an operation the receiver's mbarrier counts, and wait with the whole warp. From
about 2 KB per CTA, split the tile so that each CTA sends the half the other one finalises [E0607].

Once per kernel, initialise the receiving mbarrier and pass a full cluster barrier before the first
push, with another cluster barrier before exit. The mbarrier-init fence compiles to nothing, so the
cluster barrier is what orders the initialisation ([tma](tma.md) has the trap). Per handoff, arm the
receiver's barrier in advance with a local `mbarrier.arrive.expect_tx`, and wait with
`try_wait.parity.acquire.cluster` [E0607].

| per CTA, 2-CTA cluster, one-shot | best handoff measured | cycles | added over one CTA that only stores |
|---|---|---:|---:|
| 128 B | `st.async`, 32 lanes x 4 B | 178 | +176 |
| 256 B | `st.async`, 32 x 4 B x 2 | 192 | +190 |
| 512 B | `st.async`, 32 x 4 B x 4 | 214 | +212 |
| 2 KB | reduce-scatter with `st.async` | 267 | +251 |
| 8 KB | reduce-scatter, a barrier per warp | 401 | +385 |
| 32 KB | reduce-scatter, a barrier per warp | 1096 | +911 |
| 64 KB | reduce-scatter, `ST.E` + `red.async` flag, a barrier per warp | 2091 | +465 |

[E0607]

Every element of these rows was checked, with 0 stale values. Up to 512 B the time runs from the
master reaching its wait to the master's last `STG`; from 2 KB it runs from the later of all warps'
start stamps on both CTAs to the later CTA's last `STG`. The single-CTA baseline at 64 KB is itself
store-bound (1,626 cycles), which is why the added cost falls there [E0607].

Every row ran on smids 142/143, a fast TPC where a 4-byte store lands after 84.5/86.5 cycles against
77.5-107.5 over all TPCs, so other positions add up to about 20-23 cycles, and another board read the
sub-1 KB `st.async` arms about 12 cycles higher, so compare inside one dispatch. The 8 KB and larger
rows replaced ptxas's `BSSY`/`BSYNC` around the wait with NOPs, and compiled code read 18 cycles
lower to 70 cycles higher where both ran. These are single handoffs, so reusing a buffer needs an
ordering edge back to the sender, a cluster barrier, an acknowledgement or double buffering, whose
cost is not in the table [E0607].

- **Below 1 KB the cost is the signal.** The master wakes 136-172 cycles after reaching its wait and
  needs 30-42 more to load, add and store. 4-byte lanes beat wider ones (16-byte lanes add about 6
  cycles), each further `STAS` instruction of a warp adds about 6.7 cycles, and one lane sending
  many `STAS.128` is the worst shape (567 cycles at 512 B). If the secondary pushes 150 or more
  cycles before the master looks, the handoff adds only 75-79 cycles [E0607].
- **Plain stores plus one `red.async ... complete_tx` flag** cost 2-9 cycles more than `st.async`
  from a full warp at 128-256 B, and 35-42 more with a partial warp [E0607].
- **Polling the data does not win when the CTAs are in step.** A sentinel protocol with
  `st.relaxed.cluster` and `ld.relaxed.cluster` took 200 cycles against 181 at 128 B, averaged over
  skews of 0 to 200 cycles [E0607].
- **Large tiles are bandwidth.** A one-shot push wakes the master 155.6 + bytes / 21.41 cycles after
  the tile is ready, within plus or minus 11 cycles from 2 KB to 64 KB and for 1 to 16 warps. With
  8-16 warps give each warp its own barrier so that warps whose slices have landed start early (one
  way at 64 KB over 16 warps: 3,474 against 5,295 cycles). An all-reduce, where both CTAs keep the
  full sum, never beat the one-way push [E0607].
- **Why these pushes read no stale data without a fence.** Later `st.async`, `red.async` and plain
  store flags never overtook earlier DSMEM stores from the same SM to the same peer, in any shape
  tested including four warps joined by `bar.sync` (0 of 22,020,096 words), and the barrier's transaction count becomes visible together with the data [E0607]. Bulk DSMEM copies are not ordered with any of these flags [E0607]. Only the `red.async` flag's
  ordering is a PTX promise, so do not build a protocol on a plain store flag.

A DSMEM store followed by a relaxed arrive is never safe: on the TPC peer the receiver read stale
data in every element at 512 B and 2 KB, and neither CTA-, CTA.PARTIAL- nor SM-scope `MEMBAR`, nor
`ERRBAR` or `CGAERRBAR` alone, nor CUTLASS's default remote arrive `ClusterBarrier::arrive(cta_id, pred)`, fixed it. PTX reads that arrive as `.release.cta`, and it compiles to the bare `SYNCS.ARRIVE.TRANS64.RED.A1T0`. Across TPCs the same protocol read 0 stale trials on one
board and all stale on another with identical SASS [E0606, E0607]. A GPU-scope fence works but is
expensive. [ordering-and-atomics](ordering-and-atomics.md) gives its cost [E0606, E0607]. NVIDIA's
production kernels avoid it: in 8,772 CUTLASS-built sm_100 kernels of cuBLASLt no GPU-scope `MEMBAR`
is the nearest fence in the 12 rows before any of 60,624 cluster signals, and trtllm-gen's tile
scheduler is the one deliberate exception found [E0607]. The Programming Guide's `cluster.sync()`
pays it. An `.acquire.cluster` on the wait adds one `CCTL.IVALL`, under 4 cycles with staggered
warps on per-warp barriers, but 24-76 cycles when 16 warps, or 8 warps at 32-64 KB, wake on one
barrier at once [E0606, E0607].

## Async DSMEM writes and multicast

`st.async`, `red.async`, the `shared::cluster` bulk reductions and the bulk DSMEM copy work into
another CTA and into the issuer itself, with exact values on B200 and B300, and on RTX PRO 6000 for `st.async`, `red.async` and the cluster reductions [E0583, E0587, E0601]. The bulk DSMEM copy compiles natively on RTX PRO 6000, but its values were not checked there [E0601].
All four fault with error 715 in a launch without a cluster attribute, even when the addresses are
in range, while a 1-CTA cluster launch runs them. An overrun of a DSMEM destination faults 719 (the
issuer's own CTA included) and an overrun of the source faults 700 [E0583]. See [tma](tma.md) for
the encodings, credits and fault table.

Writes into another CTA cost:

| operation | cost (cy) | source |
|---|---|---|
| `st.async`, one warp, `.b32`, 128 B | wakes 168-174 after issue on the TPC peer, 21.3 B/cy, the plain remote-store rate | [E0606] |
| cluster bulk reduction | 168-180 at 16 B, then 1 cycle per 17.07 B | [E0606] |
| bulk DSMEM copy | 164-176 at 16 B, and 180-192 at 4 KB to 64 KB plus 1 cycle per 21.3 B, from issue to the receiver's whole-warp wake | [E0585, E0606] |
| global-to-shared copy, peer CTA | 30-70 after one into the issuer, 84-89 B/cy per SM with 4 producers | [E0585] |

One way, it costs the issuing CTA's copy plus 2-35 cycles for any peer rank or cluster size. ptxas
accepts only integer types for a `shared::cluster` destination, rejects every float type, `.add.f32`
and `.add.bf16` included, and a global destination accepts them [E0606].

Multicast is a TMA copy to several CTAs of a cluster. Bit i of the ctaMask stands for the CTA whose
`%cluster_ctarank` is i, each set bit receives the bytes at the destination's CTA-relative offset,
the issuer need not be in the mask, and a mask of 0 is a no-op; this held on 65,896 clusters with
every mask value at C = 2, 4, 8 and 16 [E0583]. A mask bit at or above the cluster size faults 719
in a cluster launch and 700 without one [E0583]. On B200 a multicast delivers exactly the bytes its
mask names, with throughput from equal to private copies down to 20 % below them, and it wins where
the chip's L2 is the bottleneck. On RTX PRO 6000 do not use it: `.multicast::cluster` lowers to a
driver syscall, and one 4 KB multicast to 2 CTAs takes about 253,000-266,000 cycles, about 600 times
a clean B200 multicast [E0401, E0585]. The delivery, latency and throughput rules are on
[tma](tma.md).

In `148`-SM persistent dual-die BF16 decode (`2.47` GB weights per step), shrinking `LDG.128 + STAS.128` activation multicast from cross-TPC `cl4` (`preferred_cluster=[4,1,1]`) to intra-TPC `cl2` (`cluster=[2,1,1]`) cuts `DOWN` cluster skew from `1,280` ns to `288` ns, eliminates `cl4` tail-cluster mismatch on `70`/`78` dies (`35` plus `39` exact `cl2` pairs), and computes `inv_rms` locally on both ranks without scalar `STAS`, beating `cl4` on matched boards (`343.06` against `345.54` µs/token on `70`/`78`, `3.27` µs/token faster at `ctx=32, s=127`, reaching `7.454` TB/s at `s=127` and `7.506` TB/s at `s=32`) [U]. Gating persistent global `LDG.128` pollers behind a `tile_tickets` threshold with `__nanosleep(63)` (and sleeping `__nanosleep(63)` on between-step `argmax_done` waits) avoids polling before producers dispatch, cutting sustained power by `16` to `50` W (`983` against `1,016` W on `sw_power_cap` boards, holding SM clocks `90` MHz higher and gaining `0.81` to `1.66` µs/token at `s=127` with zero penalty at `s=32`) [U].

## Grid-wide synchronisation

A soft grid barrier costs a few thousand cycles on B200 and B300 [E0409], and a cooperative `grid.sync()` costs about 2.3 thousand cycles at 1-2 CTAs per SM [E0417]. A persistent-grid kernel launches only as many blocks as can
stay co-resident and synchronises them with a soft grid barrier instead of ending the kernel, so a
whole layer or pipeline fits in one launch. The barrier is an atomic arrival counter plus a
generation flag in global memory.

### Cooperative grid.sync

`cooperative_groups::this_grid().sync()`, all CTAs arriving together, blocks of 128 threads [E0417]:

| CTAs (per SM) | B200 | B300 |
|---|---:|---:|
| 148 (1) | 2276.8 | 2366.3 |
| 296 (2) | 2371.2 | 2386.5 |
| 592 (4) | 3141.5 or 3364.1 | 3083.0 |

Each cell is a two-rung slope with one run per rung, and the two rungs may come from different boards [E0417]. The B300 cells come from the raw log, `stdout_103a.log`, because the record's README table gives different values for the same cells, and [known-wrong](known-wrong.md) lists the README's retired 592-CTA value. CTAs leave within 0.5 % of each other. This is the balanced floor. Without the
cooperative launch flag the kernel fails with `CUDA_ERROR_LAUNCH_FAILED` (719) on B200 and B300, so
the barrier is never silently dropped [E0417].

### A soft grid barrier

Arrive with `atom.release.gpu.add`, spin with `ld.relaxed.gpu`, and leave with one `ld.acquire.gpu`.
Spin relaxed and acquire once, because each acquire load invalidates L1. Never use relaxed
operations alone: with no invalidate anywhere, the barrier reads stale [E0405].
[ordering-and-atomics](ordering-and-atomics.md) owns the rest of the protocol, including the acquire
costs and the `.cta` acquire for an edge inside a block.

The table gives cycles per barrier for 64 blocks of 32 threads re-touching an L1 working set after
each barrier, on B200, B300 and GB202 in that order [E0409]:

| implementation | no working set | 16 KB | 64 KB |
|---|---|---|---|
| `fence`: `__threadfence()`, relaxed atomic and spin, `__threadfence()` | 2320 / 2460 / 1856 | 3855 / 3976 / 3064 | 4178 / 4296 / 3389 |
| `relacq`: `atom.release.gpu`, relaxed spin, one `ld.acquire.gpu` | 2589 / 2629 / 1928 | 3445 / 3459 / 2946 | 3683 / 3739 / 3280 |
| relaxed, no ordering (incorrect) | 1378 / 1421 / 950 | 1583 / 1751 / 1397 | 1987 / 2125 / 1801 |
| `__syncthreads()` only | 14 / 14 / 14 | 305 / 305 / 308 | 722 / 722 / 716 |

- The barrier's cost is set by its protocol. The grid edge alone, the atomic round trip plus the
  spin, takes 1,264-1,446 cycles on B200 and B300 and is nearly flat across working sets; on GB202
  it rises from 936 to 1,089 [E0409].
- Correct ordering adds 978-1,862 cycles. With no working set the `relacq` barrier loses by 269
  cycles on B200, 168 on B300 and 71 on GB202, because it trades one invalidate for one more acquire
  round trip [E0409].
- The refill cost saturates: the `fence` barrier's extra refill is about 1,240 cycles at 16 KB and
  about 1,150 at 64 KB on B200, because the wider touch loop overlaps its own misses [E0409].
- Only block 0's clock is recorded and the spin cost grows with the number of arriving blocks, so
  port the ranking to other setups, not the cycle counts [E0409].

### The L1 invalidate and its refill

On silicon exactly the invalidating operations turn a primed L1 cold for one pass: all 10 of the 10
invalidating operations did, and all 8 of the 8 others left it warm, including `__syncthreads()`,
`st.release.gpu`, `fence.proxy.async` and every `.cta` fence [E0404]. For a 16 KB chase over 64
lines the cost per load goes 39.0 resident to 286 after one `fence.sc.gpu` and 43.0 on the next pass
on B200, 39.0 to 290 and 43.0 on B300, and 44.0 to 341 and 49.1 on GB202 [E0404]. The invalidate
itself adds little issue time: `MEMBAR.ALL.GPU ; ERRBAR ; CGAERRBAR` alone already costs 263 cycles
on B200 [E0584] against 266-267 for the full fence [E0404]. The two numbers come from two kernels and two instruments, so the comparison is medium-confidence, and what costs is the refill:

refill is about re-touched lines x (L2 hit - L1 hit) / memory-level parallelism.

A dependent chase over 16 KB that touches one line at a time pays about 15,500 cycles on B200
[E0404]. When a 32-lane warp re-touches the set, the refill is only about 1.2 thousand cycles per
barrier at 16 KB and 1.1 thousand at 64 KB on B200 and B300 [E0409].

- **The waiter needs an acquire load.** A release arrive followed by a spin does not by itself make
  the spin's loads read the published data, so the waiter needs one acquire load [E0405, E0408]. The
  full fence and acquire table is on [ordering-and-atomics](ordering-and-atomics.md).
- **A release store spares the refill.** Whether it saves issue time over `fence.acq_rel.gpu ;
  st.relaxed.gpu` is not established on B200 and B300, and on GB202 where the ladders are linear it
  costs more (582 against 509 cycles), as does `atom.acq_rel.gpu.add` against a fence plus a relaxed
  atomic (923 against 529) [E0408].
- **Measure a barrier by removing** the real operation, never by adding a fence, because the added
  fence runs against an L1 that the first one already emptied.

### Residency and persistent-kernel ordering

The E0336 results come from one decode kernel on a local RTX PRO 6000 Workstation Edition, not the
Server Edition, and do not transfer to other chips or boards.

- **Residency.** If fewer blocks are resident than the barrier waits for, the kernel deadlocks.
  Assert the occupancy result before dispatch, so that a regression in registers or shared memory
  fails instead of hanging [U]. [placement](placement.md) has the occupancy formula.
- **When a barrier is needed.** One consumer unit reading what several blocks wrote needs a barrier.
  If one warp or block owns the unit on both sides, the edge can collapse to `__syncwarp()` or
  `__syncthreads()`. A barrier orders every write since the previous one, so a producer and consumer
  within one block say nothing about a small writer in block 0 elsewhere in the window. To remove a
  barrier soundly, read back to the previous barrier, list every write that crosses blocks, mark
  each edge fundamental or incidental, move incidental writers whose inputs were ready earlier,
  re-run the correctness check on every input, and time the rewrite. A failure on only a subset of
  inputs often names the forgotten edge [U, analysis/dsv4_flash/PROFILE.md on GB202].
- **Downgrade probes are bounds and do not add.** Racy downgrades of single sites rank them, but
  removing all sites saves more than the sum of the single rows, because consecutive barriers hide
  behind each other and removing one moves the waiting to the next [E0336].
- **Serial work behind a barrier hides in stage profiles**, which charge it to the window that
  contains it: an epilogue, an argmax or a normalisation constant computed on one lane or one warp
  while every block waits. Parallelise it with warp shuffles at a fixed gather order so the result
  stays bit-exact, dissolve it by computing the tiny result redundantly in every block's shared
  memory, or overlap it with work that does not need it [U, analysis/dsv4_flash/PROFILE.md on GB202].
- **One block per SM leaves a lone warp nothing to hide latency behind.** Dependent chains then cost
  far more than their issue rate, and independent misses overlap only up to a floor: the per-chain
  cost of scattered L2 gathers is 334, 179, 98 and 89 cycles for 1, 2, 4 and 8 chains in flight, so eight chains from one warp take about 713 cycles per hop, which is about 2.1 times the 334 cycles of one chain and 3.8 times faster than running the eight chains one after another [R0034 B300]. Six fp32 divides on one lane took
  5,873 cycles, and on six lanes they cost about one divide latency [U, analysis/dsv4_flash/PROFILE.md on GB202]. The 8-chain floor is
  slightly pessimistic because chains share scoreboards in pairs [R0034 B300].
- **Geometry.** On the 188-SM part the full-kernel sweep is flat past 128 blocks, and even without
  barriers 188 blocks took 48.56 µs per layer against 45.9 at 128 [E0336 GB202]. The claim that 128
  blocks already reach the L2's total bandwidth is an inference from a per-SM peak, not a
  measurement, so keep 128 compute blocks and use idle SMs for DRAM-side work such as evict-first
  and prefetch [E0333, E0336]. This was not measured on other chips.

## Not known

- What the RTX PRO 6000's sustained remote DSMEM load bandwidth is. Only issue rates and E0639's
  pull handoff were measured, and the two rigs' 32-bit issue rates disagree (2.09 against 3.20
  cycles per op) on the same silicon and day. They differ in arena size (2 KB against 4 KB) and in
  address wrap, and the separating cell was never run [E0407, E0411, E0639].
- What a DSMEM access to another CTA of the same cluster on the same SM costs: the scheduler never
  put two CTAs of one cluster on one SM in 16 launches [E0606].
- Whether the TPC-local arrive path exists for 2-CTA tensor-core signalling, and what the `MEMBAR`
  `.VC` scope is [E0607].
- Why lanes waiting in `WARPSYNC` keep a waiting lane polling while lanes blocked at `BSYNC` do not,
  and what causes a one-time stall of about 4,000-5,000 cycles per launch in divergent waits
  [E0607].
- The cause of the pair-only SMs 142-147 and of the fixed cluster capacity. The behaviour is
  measured; why the six SMs host 2-CTA clusters only is not [E0518].
- Whether `st.async` is ordered after the SM's generic DSMEM stores by design: no overtake was
  observed in 22 million checks, but PTX 9.5 does not promise it for `st.async` [E0607].
- Whether the 3-cycle step per 64-byte granule in DSMEM bandwidth is a fabric at 2/3 of the SM clock
  or a step inside the SM, and whether the three-TPC groups are the CPCs [E0607].
- Whether the two SM cost bands after a global access (330-347 against 683-697 cycles in a lone
  cluster [E0607]) still split the SMs of one die when no other SM is spinning.
  [ordering-and-atomics](ordering-and-atomics.md) has the cross-die and concurrent-spin results
  [E0629].
- Whether the Workstation Edition's crossover between push and pull holds on the Server Edition,
  where no record timed a pull handoff against a push.
- Whether a GPC has a total DSMEM bandwidth limit beyond the six-SM groups measured [E0607].
- Whether imbalance between CTAs adds to the cooperative grid.sync's balanced floor or hides behind
  it [E0417].


