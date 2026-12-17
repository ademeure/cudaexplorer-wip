---
updated: 2026-12-17
sources: uarch-wiki/clusters.md, uarch-wiki/ninja-tricks.md
---

# Clusters, DSMEM and grid-wide sync (B200, B300, GB202)

Cluster launch, distributed shared memory (DSMEM), signalling, handoffs, multicast, grid sync. See [placement](placement.md), [ordering-and-atomics](ordering-and-atomics.md).

- No chip named = B200; B300 matched where both ran. A cluster buys placement, not bandwidth: CTAs sharing one L2-resident buffer match `%smid`-pinned CTAs within 0.6 % [E0506].

## Hazards

- !! DSMEM store then relaxed arrive is never safe: every element stale on the TPC peer at 512 B and 2 KB. CTA- or SM-scope MEMBAR, ERRBAR or CGAERRBAR alone don't fix it, nor does CUTLASS's default `ClusterBarrier::arrive(cta_id, pred)` (bare `SYNCS.ARRIVE.TRANS64.RED.A1T0`). Across TPCs it passed on one board, failed on another [E0606, E0607]. Fix: T37 or a GPU-scope fence. Grep SASS for `ST.E` to a peer then that arrive with no `MEMBAR.ALL.GPU` between.
- !! `barrier.cluster.arrive.relaxed` publishes nothing, DSMEM included. DSMEM ordering needs `MEMBAR.ALL.GPU` or `.VC`; CGAERRBAR alone leaves 1.3 % stale at 8 KB [E0606].
- !! The mbarrier-init fence compiles to nothing → a full cluster barrier after init before the first push, and one before exit [E0607].
- !! Reusing a handoff buffer needs an edge back to the sender (cluster barrier, acknowledgement, double buffering) [E0607].
- !! Bulk DSMEM copies are not ordered with any flag → wait on the copy's own mbarrier. Only the `red.async` flag's ordering is a PTX promise [U].
- !! Persistent grid with fewer resident blocks than the barrier waits for → deadlock. Assert occupancy [U].
- !! Soft grid barrier from relaxed ops alone reads stale; the waiter needs one acquire load [E0405, E0408].
- !! Measuring: remove the real operation, never add a fence.

## Launching

- Portable max 8 CTAs. 16-CTA clusters: 7 resident B200, B300, covering 112 of 148 SMs at one CTA per SM; 10 GB202 [E0406, E0518]. > 8 needs `cudaFuncAttributeNonPortableClusterSizeAllowed`, else error 912 [E0406].
- `%cluster_ctarank == blockIdx.x % C` [E0406]. One CTA per SM: ≥ 120 KB dynamic shared memory, check smids [E0518].
- `preferred_cluster=[4,1,1]` over `cluster=[2,1,1]` with `load_balancing` packs 4-SM clusters plus 2-SM remainders across all 148 B200 SMs [U]. A KernelBox plan forms a cluster only from `__cluster_dims__`: its `cluster` key leaves a kernel without it an ordinary grid (`%cluster_nctarank` 1), where a DSMEM load from or multicast to the other CTA faults 700 on B200 and own-CTA TMA loads run [E0643]; `cuLaunchKernelEx` with a cluster dimension clusters such a kernel [E0583, E0643].

More: 12/14-CTA counts, GB202 sizes, launch attribute → [uarch-wiki](../../uarch-wiki/clusters.md#cluster-sizes-and-launching)

## DSMEM addressing

- Own `__cvta_generic_to_shared` = `(rank << 24) | offset`; `mapa(a, r)` swaps the rank, 1.8-1.9 cy/op [E0407]. TMA, bulk and SYNCS take shared operands in this form [E0582, E0583].
- `ld/st.shared::cluster` → generic `LD.E`/`ST.E` [E0411]; a peer rank faults LDS/STS with 715 [E0606] → never `::cluster` for your own shared memory.

## DSMEM latency and bandwidth

- Cluster of 2, one warp: peer load chase 225.6-227.8 cy vs 29 local [E0411]. Independent remote loads are latency-bound: one warp of 16-byte loads 8.9 B/cy, four warps 21.3 B/cy [E0606] → pipeline remote reads over several warps, never chase. E0411's 1.61 cy/op peer-load figure is an issue rate, not bandwidth.
- Peer u32 store 10.58 cy/warp-op, 4.93 local [E0411]; first rungs, saturating at ~25 cy per u32 store, 52.6 per `red` [E0407, E0411, E0606].
- One SM: 21.33 B/cy out, ~32 in [E0606, E0607].
- Chase = h(reader) + h(target), h = 90-116 cy, no TPC term for data [E0606, E0607].
- GB202 Workstation Edition: a `STAS` push wins at 128 B (929-955 vs 1,188-1,194 cy); a pull with cluster loads and a 4-byte `st.async` signal wins from 2 KiB (1,734-1,787 cy) to 64 KiB (21,450-21,528 cy, 3.04-3.06 vs 1.89-1.90 B/cy push), while a pull ending in `barrier.cluster` loses to the push at 2 KiB; crossover between 128 B and 2 KiB, sizes between untested; clusters of 2 on SMs 0, 1 and of 4 on SMs 0, 1, 24, 25 [Workstation Edition, E0639] → T49.

More: GB202 rows, v4 stores, queueing, two-way rates → [uarch-wiki](../../uarch-wiki/clusters.md#dsmem-latency-and-bandwidth)

## Cluster barriers and mbarrier signalling

- `barrier.cluster.arrive` = `MEMBAR.ALL.GPU ; ERRBAR ; CGAERRBAR`, `.wait` = CCTL.IVALL [E0404]: arrive + wait 349-360 cy vs `.relaxed` 59-84 [E0407, E0606]. Release-cluster costs GPU scope [E0404, E0582].
- A remote arrive reaches the TPC peer at once; the cost is the waiter's wake → T38. A one-lane wait polls every ~150 cy when other lanes can run; exited and BSYNC-blocked lanes don't count [E0606, E0607].
- Whole-warp round trip 114 cy TPC pair, 270-323 across TPCs; trust round trips over cross-SM stamps [E0606, E0412]. In a TPC the arrive lands before a 4-byte store (77.5-107.5 cy) [E0607].

More: suspend hint, one-way values, `test_wait` spinner cost → [uarch-wiki](../../uarch-wiki/clusters.md#signalling-another-cta-with-an-mbarrier)

## Handing data to another CTA (B200)

- Recipe: init + cluster barrier once; per handoff arm the receiver with a local `mbarrier.arrive.expect_tx`, push with an op the mbarrier counts, wait whole-warp with `try_wait.parity.acquire.cluster`. From ~2 KB per CTA, reduce-scatter: each CTA sends the half the other finalises [E0607].

| per CTA, 2-CTA, one-shot | best handoff | cy |
|---|---|---:|
| 128 B | `st.async`, 32 lanes x 4 B | 178 |
| 2 KB | reduce-scatter, `st.async` | 267 |
| 8 KB | reduce-scatter, barrier per warp | 401 |
| 64 KB | reduce-scatter, `ST.E` + `red.async` flag, barrier per warp | 2091 |

[E0607]

- Below 1 KB 4-byte lanes are best [E0607].

More: other sizes, flag and sentinel variants → [uarch-wiki](../../uarch-wiki/clusters.md#handing-data-to-another-cta)

## Async DSMEM writes and multicast

- `st.async`, `red.async`, cluster bulk reductions, bulk DSMEM copy: exact on B200, B300; without a cluster attribute they fault 715 [E0583]. `shared::cluster` destinations take integers only [E0606].
- Multicast ctaMask bit i = `%cluster_ctarank` i, 0 = no-op; a bit ≥ cluster size faults 719 [E0583]. B200: equal to private copies down to 20 % below, wins where L2 binds; GB202: don't, ~600 times B200 [E0401, E0585].
- Persistent `148`-SM dual-die BF16 decode (`2.47` GB/step): intra-TPC `cl2` `LDG.128 + STAS.128` beats cross-TPC `cl4` on matched boards (`343.06` vs `345.54` µs/token on `70`/`78`, `DOWN` skew `288` vs `1,280` ns, local `inv_rms`, up to `7.454` TB/s at `s=127` and `7.506` TB/s at `s=32`); gating early `LDG.128` polls behind `tile_tickets` + `__nanosleep(63)` cuts power `16` to `50` W (`983` vs `1,016` W, `90` MHz higher SM clock, `0.81` to `1.66` µs/token faster at `s=127`) [U].

More: overrun faults, write costs → [uarch-wiki](../../uarch-wiki/clusters.md#async-dsmem-writes-and-multicast)

## Grid-wide sync

- `grid.sync()`, 128-thread blocks: 2276.8 cy B200, 2366.3 B300 at 148 CTAs, balanced. No cooperative flag → error 719 [E0417].
- Soft barrier: `atom.release.gpu.add`, `ld.relaxed.gpu` spin, one `ld.acquire.gpu` exit [E0405]. 64 blocks of 32 threads re-touching 16 KB: `fence` 3855 vs `relacq` 3445 cy; with no working set `fence` wins, 2320 vs 2589. Only block 0 timed → port the ranking [E0409].
- Refill ≈ lines × (L2 hit - L1 hit) / memory-level parallelism [E0404]: 32-lane re-touch ~1.2 thousand cy at 16 KB [E0409].

More: 2-4 CTAs per SM, B300 and GB202 cells, release-store costs, GB202 barrier practice → [uarch-wiki](../../uarch-wiki/clusters.md#grid-wide-synchronisation)

## Tricks

### T37. Hand DSMEM data over with st.async into the receiver's mbarrier; keep cluster fences off the per-handoff path
(B200, B300 for fence lowering; B200 for handoff costs)
- How: `st.async` from 32 lanes of 4 B to the `mapa` addresses of the peer's buffer and barrier. PTX ISA 9.5 promises release for `red.async`, no longer `st.async`, so its order is a hardware observation; plain stores + one `red.async` complete_tx is the promised form, 2 to 9 cy more than `st.async` from a full warp at 128-256 B, 35-42 more with a partial warp [E0607].
- Payoff: 128-512 B handoff 178-214 cy incl. master's 30-42 cy, 0 stale [E0607], vs fenced cluster barrier alone 349-360, release/acquire round trip 859 [E0584, E0606]. Push ≥ 150 cy early → 75-79 [E0607].
- Limits: 2-CTA, fast TPC (others up to ~20-23 cy more); reuse cost excluded [E0607].

### T38. Wait and poll with the whole converged warp; keep atomics on one lane
(B200; the no-YIELD option needs SASS)
- How: enter every `try_wait` loop with all 32 lanes. For a global flag, every lane issues the same-address strong load, and runs identical code up to any store the warp issues together [E0618, E0617]; that the wake result holds for flags is probable [U: inference]. Lone-lane wait: replace the loop's YIELD with a NOP. Atomic polls on one lane [R0029 B300].
- Payoff: whole-warp 114 cy round trip [E0606] vs one-lane 210 / 360 [E0606, E0607], different builds. Go flag on every lane ready 101 cy after sighting vs 584-606 with one control lane [E0618]. No-YIELD one-lane trip 52-53.4 cy vs 150.1 [E0607].
- Limits: B200 2-CTA clusters; 101 cy is a cross-GPU go flag. A control lane running alone split one `STG.E.128.STRONG.SYS` into two groups 0.85-0.89 µs apart [E0618, E0617]. NOP'd YIELD measured with lanes in `WARPSYNC.ALL`; it can starve a lane that must produce the awaited arrive [E0607].

### T39. Split big DSMEM tiles over per-warp mbarriers; push with bulk copies on an SM that also streams to global
(B200, 2-CTA clusters)
- How: ≥ ~2 KB is bandwidth (155.6 + bytes / 21.41 cy). One receive mbarrier per consumer warp with `expect_tx` for its slice. Push with `st.async`, or `cp.async.bulk.shared::cluster` when the SM also streams STG, because STAS starves STG and bulk splits the port [E0607]; bulk for an STG epilogue is [U: inference]. Never chase `ld.shared::cluster` beside streaming STAS.
- Payoff: 64 KB over 16 warps 3,474 vs 5,295 cy one way; STG keeps 0.09-0.30 B/cy beside STAS vs 13.8-16.4 beside bulk; per-warp barriers hold the acquire's CCTL.IVALL < 4 cy vs 24-76 [E0606, E0607].
- Limits: no real epilogue timed. Remote load 193 cy alone vs ~18,360 beside STAS [E0607].

## Unknown

- DSMEM cost to a same-SM CTA of the cluster [E0606].
- TPC-local arrive for 2-CTA tensor-core signalling; MEMBAR `.VC` scope [E0607].
- Whether `st.async` ordering after generic DSMEM stores is by design [E0607].
- Same-die split of the two GPU-fence SM cost bands (330-347 vs 683-697 cy lone cluster [E0607]) with no other SM spinning → lone-SM sweep open.
- Whether the Workstation Edition's push and pull crossover holds on the Server Edition.

More: GB202 load rigs, polling causes, SMs 142-147, `grid.sync()` imbalance, cross-die fence bands → [uarch-wiki](../../uarch-wiki/clusters.md#not-known)
