---
updated: 2026-12-17
sources: uarch-wiki/ordering-and-atomics.md, uarch-wiki/ninja-tricks.md
---

# Ordering, fences and atomics (B200, B300, GB202)

Load order, fences, L1 coherence, mbarriers, atomics, CTA handoffs. See [clusters](clusters.md), [multi-gpu](multi-gpu.md).

- No chip named = B200; B300 matched where checked. B200 load order and the effect of `CCTL.IVALL` were measured in hand-written SASS [E0634].

## Hazards

- !! Every LDC needs its own wait: a waited later `LDC.64` didn't cover an earlier unwaited one → fault 15 of 15; one real kernel [E0578 B300].
- !! BAR.SYNC or BAR.SYNC.DEFER_BLOCKING at stall ≤ 4 (no-yield bit set) or ≤ 5 (clear): the next LDS reads stale data on all three chips, an STS races on B200 and B300, and an LDG races on B200 but waited for release at every stall 1-10 on B300 [R0055 B300, E0634, E0638 B300, E0639]. GB202 Workstation Edition, 128-thread CTA, last warp 1,283-2,011 cy late: LDS, LDG and STS all race [E0653]; E0639's board not recorded. Hand-written BAR → stall ≥ 6; DEFER_BLOCKING overlap → T5; floors per chip → [issue-and-stalls](issue-and-stalls.md).
- !! L1 is not coherent across SMs in a kernel: a plain `LDG.E` poll of a remote line spins forever. Poll with `LDG.E.STRONG.GPU` or a single-lane atomic; read the payload strong too, since a plain re-read of a pre-touched line stays stale [R0029 B300].
- !! Relaxed-only grid barrier → 1024 of 1024 words stale, all three chips [E0405]. Publish ends with release or full fence, subscribe has one acquire or full fence [E0404, E0405].
- !! Persistent barrier: the last arriver must acquire-load the counter before resetting it; a release arrival doesn't acquire others' writes. Skipping it can seem to work [E0408, E0405].
- !! Per-lane atomic polling can take ~48 million cycles → one lane [R0029 B300].
- !! mbarrier init (`SYNCS.EXCH.64`) reads its value pair late: an overwrite within 3 cy changes the word, with eight CTAs per SM up to 8 cy. No spacing is safe → wait its read scoreboard at stall ≥ 2 [E0596].
- !! Never read a live mbarrier with `ld.shared`: stale while among the 16 most recently touched lines, written back only on eviction, `mbarrier.inval`, CTA exit. Use `test_wait`/`try_wait`. One CTA per SM, B200 [E0584].
- !! DSMEM store then relaxed cluster arrive is never safe [E0606]. Bulk copies are ordered with no flag → own mbarrier [E0607]. Only the `red.async` flag's ordering is a PTX promise [U].
- !! Timing: a clock after `red` dates issue → REDG throughput ladders give issue rates, not retirement, at any word count [E0373, E0482]. A `CS2R` right after a fence skips ERRBAR/CGAERRBAR, which retire ~86 cy later [E0607].

## Load order and CTA barrier

- B200, hand-written SASS: a later L1 hit waited first releases at 38.5-39.0 cy while a same-warp L2 (295-309 cy) or DRAM (784-979 cy) miss is in flight [E0634]; GB202 Workstation Edition, load order set in SASS: 42 cy, as behind another L1 hit [E0655]. ptxas-scheduled code shows it on B200 and B300 [E0410] → T7.
- B200: a later L2 load behind a same-warp DRAM miss waits for it, median 819.5-907.5 cy, minima 570-585 [E0634]. With both loads from L2, 12 of 16 samples took 280-341 cy and four took 652-691, but the test can't show whether an L2 hit waits for an earlier one [E0634]. GB202 Workstation Edition: medians 910.5 and 919.5 cy vs 349.5 and 351.5 alone [E0655]. B300 unmeasured.
- Other warps don't wait: on B200 warp 1's L1 hit takes 34-36 cy and its L2 load 290.5-309.0 cy during warp 0's 626-964.5-cy DRAM miss [E0634], on the GB202 Workstation Edition 38 and 325-371 cy, as with warp 0 idle [E0655]; ptxas code agrees on all three chips [E0410].
- `CCTL.IVALL` (`0x00000000ff00798f`) turns a primed 34.0-cy hit into a 278.5-303.0-cy load on B200 [E0634]; that the load then waits behind an earlier DRAM miss is inference [U: inference from E0634]. A waited `SYNCS.CCTL.IVALL` (`0x00000000000079b1`) left a line primed by `ld.global.ca.u32` on one B200: next load 34 cy, issued at once or 4,142 cy after the wait, vs medians 277.0-305.5 after `CCTL.IVALL` [E0646].
- TMA copies complete by data latency; descriptor front end in order [E0403, E0585]. A 2D tile or one 1D copy of 1, 8 or 32 KB is visible to shared loads after `try_wait`, no fence [E0584].
- STL then same-thread LDL: no hazard seen at solo occupancy, not a guarantee [R0021 B300]. `__syncthreads` LDG-to-LDS handoff, 2-5 warps: 52-78 cy [R0055 B300] → T5.

More: per-chip latencies, TMA overtake margins, barrier timing parts → [uarch-wiki](../../uarch-wiki/ordering-and-atomics.md#what-the-memory-pipeline-reorders)

## Fences, scopes, L1

GPU-, cluster- and sys-scope acquires and full fences invalidate the SM's whole L1; release-only and CTA-scope ops don't. Cluster scope is GPU scope [E0404].

| scope | chips | cy/fence | tag |
|---|---|---:|---|
| `.cta` | all three | 6-14 | [E0404] |
| `.gpu` = `.cluster` | B200, B300 | 266-271 | [E0404] |
| `.sys`, 1 fencing SM | single-GPU Modal B200, B300 | 3.0-3.3 thousand | [E0471] |
| `.sys`, 24-148 SMs | single-GPU Modal B200 / B300 | 7632-7646 / 8750-8947 | [E0471] |
| `.sys`, 1 / 8-64 / 148 SMs | two-B200 NVSwitch box | 3542-3551 / 7178-7550 / 5869-6125 | [U: re-analysis of E0624] |

- Clean-state costs; after a global access since the last GPU fence: 330-347 or 683-697 cy in a lone cluster, 293-749 per SM full-chip; also waits for outstanding stores [E0607].
- CCTL.IVALL (ptxas 13.4) is in gpu/cluster/sys `fence.{sc,acq_rel}`, `ld.acquire`, `atom.acq_rel`, `barrier.cluster.wait`; not in release ops, CTA-scope ops, `fence.proxy.async`, `__syncthreads()` [E0404].
- GPU acquire load 282.7 cy B200, 304.2 B300 vs ~12-21 relaxed (rough); `ld.acquire.cta` 33.9, no invalidate; `red.global.add` issues in 6.0 [E0408]. `fence.proxy.async` 145 cy GPU form, 9 cy `shared::cta` [E0404]; hoist the mbarrier wait and `.shared::cta` fence per active chunk across multi-consumer projections [U].
- Prefer release to fence; the consumer's one acquire supplies the invalidate [E0404]. Only a stream-ordered launch invalidates L1 automatically [E0405]; an invalidate lasts one pass → refill ([clusters](clusters.md)) [E0404].

More: GB202 and 8-16-SM rows, `.sys` contention, SASS lowering, back-to-back costs → [uarch-wiki](../../uarch-wiki/ordering-and-atomics.md#fences-and-their-scopes)

## Global atomics

Rates: whole-GPU ops per SM-clock cycle. Executes at the line's L2 home; L1 never helps [E0378].

- Same-line chain 265-325 cy home near, 700-725 far [E0376]; new line per link 536.7 B200, 529.5 B300 with the line in L2, 837.8 and 852.4 from DRAM [E0372]. All CTAs on one address: near 311-335, far 695-726 cy/link [E0458, E0477].
- `REDG.E.ADD` same-line chain 15.8 cy vs ~530 returning, an issue chain [E0372]. ATOMG, value-anchored: one word 0.82 B200, 0.92 B300; 4096 lines 127.15, 118.88 [E0373, E0374]. REDG rates are issue-side → no RED-over-ATOM speedup is measured; quote ATOMG [E0373, E0482].
- Whole grid on one word, B300: f32 ATOMG 0.35 vs u32 0.92, the same uncontended [E0375] → T44.
- Dispatch index = address bits ≥ 10 plus bit 8; sectors run in parallel iff indices differ [E0496]. Rate ~r1 × n / m (≤ m of n sectors per index), r1 11.9 ± 1.9 B200, 11.7 ± 2.0 B300, exact up to n/m = 8 and ~10 times too high at n/m = 512 [E0497]. Ceiling, 4096 counters eight per sector every 256 B: 645.5 B200, 622.3 B300 [E0497] → T43.

More: DRAM and GB202 latencies, B300 rates, CAS, sector additivity, 32-counter table → [uarch-wiki](../../uarch-wiki/ordering-and-atomics.md#global-atomics)

## Handoff between CTAs

- Global: release ends the producer's writes, acquire begins the consumer's [E0404]; producers meet at a CTA barrier before one thread releases, readers at one after one thread acquires [U]. Spin relaxed, acquire once [E0408].
- B300 70-SM MPS partition: round trip 918-994 cy flag homed near vs 1626-1764 far [R0030 B300] → home a cross-die flag on the consumer's side; if both sides poll, write a far-homed flag as ≥ a full 32 B sector [R0054 B300].
- B200 flag poll: four `LDG.E.STRONG.GPU` in flight on separate scoreboards, ~60 cy apart, sample every 87.2 cy (44.5 ns), 3.8× as often as a tight strong poll (332.5 cy) [E0630]. 32 SMs polling: p99 314-353 ns vs 416-424 tight [E0630]. Same die, light slice: 213-259 ns p50 to p99 quiet; across dies under mixed load 592-704 ns light slice, 624-944 bulk [E0630]. B300 same-die half round trip p50: four-deep poll whose reply waits for all four loads 703-869 cy [E0638], tight poll between die-0 SMs 614.0-688.0 cy at 2,032 MHz [E0651]; one-way not established [E0638, E0651].
- B200 128 B one-way p50 under mixed saturation: release + `fence.acq_rel` with its `CCTL.IVALL` 992-1024 ns; no invalidate, tight strong poll 736-760, payload loads must be strong and pinned behind the poll's branch [E0630]; SASS issuing 4× `LDG.E.256.STRONG.GPU` at the first hit of a four-deep poll 688-704 [E0631]. Inline epoch, a sequence number in every 16 B, no fence or flag: 128 B 336-368 ns, 16 B 240-288 in SASS [E0631]; 0 tears in 2,560 saturated trials per mode in PTX [E0630]. E0633's flag-polled arms ran slower (1,024-1,264 ns p50 in a die without `CCTL.IVALL`), cause unknown → compare within one record [E0633]. Its release-acquire arm, loads serialized by ptxas: 1,888-2,272 ns p50 in a die [E0633]; in its harness, loads issued together, writer's clock read after its hashing: 672-768 ns p50 in a die, quiet or 21.0-23.6 TB/s; serial loads add 976-1,184 ns; relaxed poll without `CCTL.IVALL` within 32 ns [E0641].
- `tcgen05` BF16 GEMM chain over 148 SMs, direct stores and a ring polled by 256-bit strong loads: 1,233-1,251 ns p50 vs 3,028-3,348 with global barriers, 2,035-2,136 with an `ld.acquire` ring; the hop adds 665-689 ns to the 562.5-571.2 ns shared-memory chain. Each round followed a fenced 148-SM barrier → a ring with no fence is unmeasured. Two-CTA cluster with DSMEM: 807.9-808.1 ns [E0630].
- E0633, B200, 60,000 trials per arm, half quiet, half at 18.8-23.6 TB/s: 0 tears in every positive arm. Fastest 128 B: eight-vector ping-pong, p50 416-464 ns in a die, 656-672 across dies, ahead of 256-bit `STG.E.ENL2.256` + `LDG.E.ENL2.256.STRONG.GPU` [E0633]; the flag-polled arm also stops its clock after its data arrives [E0641].
- !! Unfenced payload + flag: 0 of 140,000 tears at ~23.5 TB/s [E0633], 0 of 40,000 beside planted late stores, where E0633's reader caught a chunk stored 541 cy (~276 ns) after the flag in 63-67 % of same-TPC trials, across dies from 1,048 cy (~534 ns), none at 151 cy [E0642] → the zeros say nothing about drain order for shorter reorders; keep `st.release` or an inline epoch [E0633]. Divergent LL128 tore 1,000 of 1,000 only with lane 0's store delayed 5,000 cy (0 of 1,000 with `__syncwarp`); the weak-producer control 0 of 60,000 [E0633].
- Residual + RMSNorm chain, quiet, 70 SMs, near-die 4 KiB home pinning + four striped `REDG.E.ADD.64` + four-slot SASS poll: 787.0-795.5 ns per layer mean vs 909.5-914.0 unpinned and 1,580.0-1,582.5 two-phase PTX [E0632]. Under ~18-21 TB/s of L2 reads + a TMA stream fetching ~8 TB/s of DRAM rows but delivering ~0.5 (E0632 sums them as 26-29 TB/s) a light-slice accumulator cuts the hop 8-9 % with `REDG.64`, 13-18 % with `ATOMG.64` [E0632].
- Light-slice line vs an unclassified line at ~20.0 TB/s: retry poll p99 353.0 vs 566.5 ns; lines matched by the nearest of eight die-0 probe SMs, not a measured L2 port [E0636]. Quiet `REDG.64` takes 18-25 % less time than `ATOMG.64` on 148 SMs in E0636, not settled on 70 [E0636]; a port on one board with 70 and 78 SMs per die: 5.1-7.0 % at 70 SMs, 8.1-15.2 % at 148, but its `ATOMG.64` took 12-17 % less time than E0636's on such boards → it measures the port [E0648]. Under ~26-27 TB/s as E0636 counts it (L2 reads + TMA row span, split not recorded) a light-slice ring takes 0.33-0.35 µs per layer less than a ring on unclassified lines with `ATOMG`, only 0.10-0.13 less with `REDG`, under the 12 % repeat-to-repeat change, and 0.66-0.70 less in the AllGather [E0636].
- Weights > L2 (384-392 MiB via 2D TMA): with `REDG.64` in both, two-hop PTX and SASS chains tie within 0.1-0.4 µs per layer; a four-slot ring adds 0.3-0.8 and still beats one-hop SASS and DSMEM hybrids [E0636]. E0632's 8 KiB-in-shared-memory chains, whose PTX used `ATOMG.64`: two-hop SASS fastest in every shape [E0632].
- Sentinel poll on B200: per-half BF16 −0.0 sentinel, slots start 0x80008000, the producer turns −0.0 halves into +0.0, relaxed poll until no half reads 0x8000 → no `CCTL.IVALL` in the poll [E0633]. F32 0x80000000 not measured; E0632 used BF16 NaN 0x7FFF7FFF [E0632]. Clear the slot before reuse: no clear tore 1,000 of 1,000 at 5,000-cy pacing, a weak unfenced clear 0 of 80,000 → fenced clear is prudence [U: inference from E0633].

More: strong-poll round trip, flag-sighting ns table, timer-offset caveat → [uarch-wiki](../../uarch-wiki/ordering-and-atomics.md#handing-data-between-ctas)

## Tricks

### T5. Fill a BAR.SYNC.DEFER_BLOCKING wait at stall ≤ 5 with independent ALU rows, never LDS first (nor STS on B200, B300, GB202 Workstation Edition)
(measured on B300, and on B200 and GB202 Workstation Edition for whether a BAR holds the next row; needs SASS)
- How: `BAR.SYNC.DEFER_BLOCKING 0x0 {S6}`, then independent ALU rows, then the LDS. Pin the span; keep LDG, STG, STS, atomics, MUFU, fp64 out of the window. An IADD3 (and DFMA on B200) issues inside the wait at every stall 1-10, while MUFU.RCP waits from stall 5 (bit set) or 6 (clear) on B200 and B300 [E0634, E0638 B300]; LDS and STS floors: Hazards. A BAR at stall 6 (clear) or 5 (set) presumably keeps the ALU overlap and makes an early LDS safe [U: inference from E0638].
- Payoff: BAR at stall 5, consumer parked ~690 cy early, 16 IADD3 free: 48 cy vs 81 after `BAR.SYNC`; release ~14 and LDS 23-24 stay exposed [R0055 B300].
- Limits: one producer, one consumer warp, 2-5 warps; a load can't hide [R0055 B300]. ptxas already emits DEFER_BLOCKING on B200 [E0607], so the gain is work ptxas didn't place.

### T7. Wait on expected hits first; keep a cold DRAM stream in its own warp
(bypass on B200, B300, GB202; serialization B200 and GB202 Workstation Edition; wait order needs SASS)
- How: wait for the expected L1 hit before the miss's consumer. Issue early L2 loads before cold DRAM ones, or move cold streams to a separate warp. After `CCTL.IVALL` (a primed hit became a 278.5-303.0-cy load [E0634]), treat all loads as in-order misses.
- Payoff: B200, B300: 7 vs 283-324 cy [E0410]; an L2 load behind a DRAM miss waits 819.5-907.5 cy vs 295-309 alone [E0634].
- Limits: Cross-CTA and cross-SM miss independence unmeasured; `LDC` fault from one kernel [E0578 B300].

### T40. Wait on the mbarrier init's read scoreboard; never split a warp's arrivals over barriers
(B200, B300, GB202 for init; needs SASS)
- How: wait the init's read scoreboard at stall ≥ 2 [E0596]. Dropping the waits of `SYNCS.ARRIVE`, `expect_tx`, `SYNCS.PHASECHK` is an experiment: E0596 contradicted E0584's read-at-issue instrument, unexplained [E0584, E0596]. Arrivals retire ~0.5 per cy per SM, a whole-warp arrive folds into one [E0473, E0584]: all lanes of a warp arrive on one barrier; if arrivals bind, cut warps [E0584].
- Payoff: no `tid % 8` split ~seven times, 3465-3504 vs ~502 cy per phase at 1024 threads [E0473].
- Limits: `tid % n` mechanism not isolated [E0473].

### T43. Lay out contended counters by dispatch index: eight u32 per sector, one group per index
(B200, B300)
- How: `u32 ctr[G][256]`, only `ctr[g][0..7]` used → group g at 1 KiB × g; a second group 256 B in flips bit 8. Spread a warp's lanes over one sector's eight words (k = gtid % 8). Many groups: avoid 4-16 KiB strides [E0496]. One counter per 128-byte line is among the worst: one word per sector over eight lines ran 6.3 times slower B200, 6.6 B300 [E0482].
- Payoff: 32 contended counters as four full sectors 4 KiB apart: 50.12 B200, 43.61 B300 vs 8.92, 8.05 on 32 lines at 128 B, ~5.6 and 5.4 times [E0482]. 64 sectors B200: 518 at 1 KiB vs 191 at 8 KiB [E0496].
- Limits: contended ATOMG, whole grid. Four counters on four pages beat one sector, 4.04 vs 3.51 → apply n/m [E0482]. GB202 untested.

### T44. Accumulate a contended total in fixed-point integers; never let a float atomic become a CAS loop
(B200, B300)
- How: scale from value range and count, `red.global.add.u64` (or `red.async.add.u32` into a peer), convert once. Reduce floats in registers in a CTA. A pure count: return-free +1 → `ATOMS.POPC.INC.32`; nvcc makes shared f32, `__half2`, 64-bit atomics an `ATOMS.CAST.SPIN` loop [E0367]. `f16x2` RED adds lane-wise. DSMEM `red` takes integers (scalar float untested) [E0606].
- Payoff: one word ATOMG 0.92 u32 vs 0.35 f32, B300 [E0375]; bit-exact. CAS loop, one word, 2048 threads: ~570 times slower on B300, ~450 on B200 [U: re-analysis of E0375].
- Limits: needs many SMs on one word; f32, u64 B300 only [E0375]. Hot-word rate follows the L2 clock under a power cap [E0588].

## B200 TMA & NVLink5 verification [E0624, E0627, E0629]
- Two concurrent 1D `cp.async.bulk` copies leave all bytes visible to plain `ld.shared.u32` after `try_wait` with no fence: 0 bad words in 2,400 trials at 1024 B, 4096 B and 16384 B, on one mbarrier or two, vs 1,920 to 17,912 bad words without the wait [E0627].
- Cross-GPU 64 KiB P2P TMA stores need wait_group 0 + fence.release.sys or red.release.sys; .sys fence scaling, 37.7x batching, acquire L1 invalidation and peer polling → [multi-gpu](multi-gpu.md) [E0624, E0629].

## Unknown

- Whether a warp's misses keep issue order on B300; on B200 and GB202, whether an L2 hit waits for an earlier one, or a DRAM miss for an earlier DRAM miss.
- What `SYNCS.CCTL.IVALL` acts on; whether its unwaited form leaves a primed L1 line.
- Miss independence across CTAs and SMs.
- LDGSTS, `.STRONG`, `.CG` return order.
- Per-op cost of release stores and returning release atomics.
- L1 invalidation across PDL, CUDA graphs, context switches.
- Why SMs that access a line on their own die split between the two GPU-fence cost bands; no lone-SM sweep without spinning neighbours has run [E0607, E0629].

More: fence-state groups, atomic units, GB202 dispatch law → [uarch-wiki](../../uarch-wiki/ordering-and-atomics.md#not-known)
