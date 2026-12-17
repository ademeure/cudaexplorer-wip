---
updated: 2026-12-17
---

# Ordering, fences and atomics

The rules below give what the memory pipeline may reorder, the cost of each fence and acquire scope,
the mbarrier rules, atomic latency and ceilings, L1 coherence
inside one kernel, and the handoff rules between CTAs (thread blocks). The default chip is B200 (sm_100a). B300
(sm_103a) matched where it was checked and GB202 (sm_120a) is named where it differs. Cycles are SM
clock cycles. [memory-hierarchy](memory-hierarchy.md) owns the L1, L2 and DRAM structure that these
rules act on, including the near and far L2 home classes and the two-partition L2.
[clusters](clusters.md) owns cluster barriers, distributed shared memory (DSMEM) and grid-wide
synchronisation, and [tma](tma.md) owns the TMA engine and the mbarrier word. The B200 load-order
rules and the effect of `CCTL.IVALL` on a primed L1 line were measured in hand-written SASS [E0634].

## What the memory pipeline reorders

**A later L1 hit is released and can be used while an earlier miss is still in flight, so order the
waits by when the values are consumed, not by when the loads were issued.** TMA copies finish by
their own data and translation latency, not in issue order.

### Hits bypass misses

Waited first, the hit releases at 38.5-39.0 cycles on B200 in hand-written SASS while an L2-tier
(295-309 cycles) or DRAM-tier (784-979 cycles) miss is still in flight [E0634]. On the GB202
Workstation Edition, in ptxas code whose load order was set in the SASS, it released at 42 cycles,
as behind another L1 hit [E0655]. In ptxas-scheduled code on B200 and B300, consuming the hit
first costs 7 cycles against 283-324 for the same loads consumed in issue order [E0410]. Another warp's
miss does not hold it either: the hit takes 33 cycles on B200, 33 on B300 and 38 on GB202, against
336-353, 327-366 and 411-424 for an L2-hit load with the neighbour idle [E0410]. An isolated L1
hit releases in 34.0 cycles on B200 [E0634], and a dependent L1-hit chase costs 39 cycles per link
on B200 and B300 and 44 on GB202 [E0404]. E0410's arms time consumption from the opening clock
read, not latency, so its hit anchor, which issues the load before that read, gives 20-22 cycles
and is not a hit latency, and its L2-hit anchor gives 292-402 cycles across the three chips
[E0410]. On B300 the bypass holds against a cold DRAM+TLB miss: the hit's wait releases
at 39 cycles while the earlier miss takes 1433-1457, and a hit issued first releases at 35
[R0017 B300]. The scope is one hit and one miss in one warp.

`CCTL.IVALL`, encoded as `0x00000000ff00798f`, invalidates the executing SM's L1 data cache. On B200
it turned a primed 34.0-cycle hit into a load of 278.5-303.0 cycles, the medians of two repeats
[E0634]. That such a load then also waits for an earlier DRAM miss, as an L2-tier load does, is an
inference from two separately measured cases [U: inference from E0634]. On one B200, a
`SYNCS.CCTL.IVALL` (`0x00000000000079b1`) that the warp waited for left a line primed by
`ld.global.ca.u32` in place: the next load took 34 cycles whether it issued at once or 4,142 cycles
after the wait, against medians of 277.0 to 305.5 cycles after `CCTL.IVALL` [E0646].

### A warp's misses keep issue order

A later L2-tier load that is waited on first releases only once the same warp's earlier DRAM miss
has completed. On B200 (sm_100a), when a warp loads A from DRAM, then B from L2, and waits on B
first, B arrives only after the DRAM miss, at a median of 819.5-907.5 cycles per repeat with minima
of 570-585 cycles, as when it waits on A first [E0634]. When A also comes from L2, 12 of 16 samples
of B took 280-341 cycles and four in the first repeat took 652-691 cycles, but that test times A
only after B, so it cannot show whether a later L2 hit waits for an earlier one [E0634]. On the
GB202 Workstation Edition, in ptxas code whose load order was set in the SASS, such a load took
medians of 910.5 and 919.5 cycles behind the DRAM miss, against 349.5 and 351.5 alone [E0655]. B300
was not measured.

### Misses of different warps are independent

One warp's miss does not hold up another warp's later miss in the same CTA. On B200, while warp 0's
DRAM miss took 626-964.5 cycles, warp 1's L1 hit took 34-36 cycles and its L2 load 290.5-309.0
cycles [E0634], and on the GB202 Workstation Edition 38 and 325-371 cycles, as with warp 0 idle
[E0655]. ptxas-scheduled code agrees on B200, B300 and GB202 [E0410]. Two CTAs on one SM, and two
SMs, were not measured.

### Other load paths and TMA

- **Every LDC needs its own wait.** A waited later `LDC.64` did not imply that an earlier unwatched
  `LDC.64` had written its registers, and the kernel faulted in 15 of 15 cases until the earlier
  load got its own wait [E0578 B300]. This rests on one real kernel, with no two-LDC minimal
  cell built.
- **LDGSTS and the `.STRONG` and `.CG` modifiers** have no measured return order [U].
- **TMA copies complete by data latency.** A warm copy issued after a cold one usually finishes
  first, in 8 of 8 reps, ahead by 728-1176 cycles on B200 and 787-1273 on B300 [E0403], and in 92 of
  96 cells at 4, 16 and 64 KB [E0585]. Wait on each copy's own mbarrier. The descriptor front end is
  still in order, so a descriptor miss delays every copy queued behind it [E0585]. The bytes of a 2D tile load or of one 1D copy of 1, 8 or 32 KB are visible
  to shared loads after a successful `try_wait` with no fence [E0584]. Two concurrent 1D
  `cp.async.bulk` copies also leave all bytes visible to plain `ld.shared.u32` after a successful
  `try_wait` with no fence: 2,400 trials over two runs at 1024 B, 4096 B and 16384 B, with both
  copies on one mbarrier or each on its own, found 0 bad words, while controls that skipped the wait
  found 1,920 to 17,912 [E0627]. Over NVLink5, 64 KiB P2P TMA bulk stores require `cp.async.bulk.wait_group 0` plus `fence.release.sys` or `red.release.sys`, as [multi-gpu](multi-gpu.md) explains [E0624, E0629]. [tma](tma.md) gives the completion rules.

### Store-to-load and barrier handoffs

**A spill store and its reload are self-ordered at solo occupancy.** A same-thread LDL of a word
just written by an STL returns the stored value at every elapsed distance from 1 to 16 cycles, with
or without a read scoreboard on the store, so a spill reload needs no explicit protection from its
own store [R0021 B300]. The scope is one warp and adjacent frame slots, and multi-warp effects were
not probed. Every cell passed, so the instrument never showed that it could detect the failure: treat
this as no hazard observed at solo occupancy, not as a guarantee.

**A shared-memory handoff through `__syncthreads` costs 52-78 cycles.** From the producer's LDG
scoreboard satisfying to the consumer's LDS scoreboard satisfying, a block of 2 to 5 warps pays
52-78 cycles, with a best of 52 at 5 warps, and about 8-10 of that is the timestamp chain, so a
producer that stores the loaded data directly should pay about 38-42 cycles, an estimate from taking the timestamp chain out of the measured
handoff, not a measurement [R0055 B300]. The barrier's release
is about 14 cycles and the LDS round trip 23-24, and the last-arriving warp's first post-barrier
instruction issues 5 cycles after its arrival, 12-14 on a near-tie [R0055 B300].

**Give a hand-written BAR a stall of at least 6.** With too small a stall field, a warp that waits at
the barrier issues its next instruction at its own arrival, before release, so a following LDS
reads stale pre-barrier data and a following STS races [R0055 B300, E0638 B300]. In either BAR form
that happens through stall 5 with the no-yield bit clear and stall 4 with it set
[R0055 B300, E0634, E0638 B300]. An LDG has the same floor on B200 but waited for release at every
stall from 1 to 10 on B300, and [issue-and-stalls](issue-and-stalls.md) gives each chip's floors
[E0634, E0638 B300]. On a GB202 Workstation Edition board an LDS, LDG or STS ran before the release
through the same stalls in either form, in a CTA of 128 threads whose last warp arrived 1,283 to
2,011 cycles late [E0653]. From stall 3 on, plain `BAR.SYNC` holds the rows after the first until
release on B300 [R0055 B300, E0638 B300], while on the Workstation Edition an IADD3, MUFU.RCP or
DFMA, or the clock read after it, was held only from stall 4 [E0653]. `BAR.SYNC.DEFER_BLOCKING`
instead keeps issuing ALU work inside the wait, an IADD3 at every stall from 1 to 10, and holds the
first shared-memory access, dependent or not [R0055 B300, E0634, E0638 B300]. So DEFER_BLOCKING at
stall 6 with the bit clear, or 5 with it set, presumably keeps that ALU overlap and also makes an
early LDS safe [U: inference from E0638].

## Fences and their scopes

**Scope sets the price.** Every GPU-, cluster- or system-scope acquire or full fence invalidates the
executing SM's whole L1, and release-only and CTA-scope operations do not [E0404].

| scope, issue side, at most a shared-memory store before each fence | parts measured | cycles per fence | source |
|---|---|---:|---|
| `.cta` | B200, B300 and GB202; B300 matched B200 | 6-14 | [E0404] |
| `.gpu` = `.cluster` | B200 and B300; B300 matched B200 | 266-271 | [E0404] |
| `.gpu` and `.cluster` | GB202 | 260-298 | [E0404] |
| `.sys`, 1 fencing SM | single-GPU Modal B200 and B300 | 3.0-3.3 thousand | [E0471] |
| `.sys`, 8-16 fencing SMs | single-GPU Modal B200 and B300 | 3.9-4.5 thousand | [E0471] |
| `.sys`, 24-148 fencing SMs | single-GPU Modal B200 | 7632-7646 | [E0471] |
| `.sys`, 24-148 fencing SMs | single-GPU Modal B300 | 8750-8947 | [E0471] |
| `.sys`, 1 / 8-64 / 148 fencing SMs | B200 in the two-B200 NVSwitch box | 3542-3551 / 7178-7550 / 5869-6125 | [U: re-analysis of E0624] |
| `.sys` | GB202 | 867-875 from one SM, 913-944 with concurrent SMs | [E0404] |

B300 matched B200 within 1.5 cycles on the first two rows.

A cluster-scope ordering operation is a GPU-scope one. ptxas 13.4 compiles
`fence.{sc,acq_rel}.cluster` to the `.gpu` `MEMBAR` plus `ERRBAR`, `CGAERRBAR` and `CCTL.IVALL`,
`st.global.release.cluster` to `MEMBAR.ALL.GPU` and `STG.E.STRONG.GPU`, and
`ld.global.acquire.cluster` to `LDG.E.STRONG.GPU` and `CCTL.IVALL` [E0404]. There is no
`MEMBAR.*.CGA` opcode, so no cheaper cluster fence exists.

- **Only `.sys` has a contention term**, and it saturates, so do not extrapolate it. On
  single-GPU Modal B200s and B300s it reaches its plateau at 24 fencing SMs [E0471], and on the
  two-B200 NVSwitch box it already holds at 8 [U: re-analysis of E0624]. Other SMs' DRAM reads do not count, because 16 fencing SMs among 132 streaming SMs cost the
  8-16 SM step, so only other SMs' fences matter. Write traffic and atomic traffic were not tested,
  and the mechanism is unknown [E0471].
- **The table is an issue cost from a clean state, and the state changes it.** A bare
  `MEMBAR.ALL.GPU` costs 179-206 cycles. A release's `ERRBAR` and `CGAERRBAR` retire about 86
  cycles after it: a following `BSSY` or `SYNCS.ARRIVE` waits for them, but a `CS2R` right after
  the fence does not, so a clock read after one fence leaves them out [E0607]. The same three-row
  release sequence reads 263 cycles per fence back to back and 179 for its first instance [E0584],
  and that 84-cycle gap fits each fence waiting for the error barriers of the one before it
  [U: inference from E0584 and E0607]. After a global access since the last
  GPU-scope fence it costs 330-347 or 683-697 in a lone cluster, and 293-749 per SM in a full-chip
  launch depending on the line's address. The accesses tested are STG, a cold `ld.global`,
  `ld.global.cg` and bulk copies; whether L1-hit loads, tensor TMA and multicast loads count is
  untested. The fence also waits for outstanding stores, so it reads 472 cycles with 16 warp-wide
  16-byte DSMEM stores, 8 KB, still outstanding, and the full release with its arrive reads 558
  [E0607]. A GPU-scope fence resets the state and a CTA-scope fence does not. Whether the state is
  per SM or per CTA was not separated [E0607]. In a full-chip launch whose SMs took turns through a
  spinning ticket lock, the two bands after a global access were 394-551 and 717-820 cycles per SM
  over two runs [E0629]. Every SM that accessed a line on the other die was in the slow band, 0 of
  70 and 0 of 78 fast, while SMs that accessed a line on their own die split between the two [E0629].
- **Which operations invalidate.** ptxas 13.4 puts `CCTL.IVALL` in `fence.{sc,acq_rel}` at GPU,
  cluster and system scope, in `ld.acquire` at those three scopes, in `atom.acq_rel` and in
  `barrier.cluster.wait`. It does not put it in a release store, a release atomic, a CTA-scope
  operation, `fence.proxy.async` or `__syncthreads()` [E0404]. This is compiler policy, not
  hardware.
- **An acquire load is expensive and a CTA-scope acquire is not.** Each GPU-scope acquire load
  invalidates L1 and costs 282.7 cycles on B200, 304.2 on B300 and 294.1 on GB202, against about
  12-21 for a relaxed load, a rough bound [E0408]. `ld.acquire.cta` compiles to `LDG.E.STRONG.SM`,
  which does not invalidate, and costs 33.9, 34.0 and 39.3 cycles [E0408].
- **A non-returning reduction never waits for a reply.** `red.global.add` issues at 6.0 cycles per
  warp instruction on B200, 6.4 on B300 and 8.2 on GB202. That is slower to issue than a plain load
  (1.7-1.9 cycles) or a plain store (below the rig's resolution), but far cheaper than an ordered
  publish such as a release atomic (214, 225 and 450 cycles) [E0408]. It returns nothing, so a
  clock taken after it dates the issue and not the completion [E0482].
- **The proxy fence does not invalidate.** `fence.proxy.async` costs 145 cycles in its GPU form and
  9 in its `shared::cta` form, and it orders async-proxy traffic without a `CCTL.IVALL` [E0404]. Use
  it for TMA traffic, not for a handoff between threads. When multiple warps or projections consume an
  async-written shared-memory buffer, hoisting the mbarrier wait and `fence.proxy.async.shared::cta`
  per active chunk avoids repeating the fence on every inner consumer [U].
- **Use the narrowest scope that works.** A scope on a relaxed atomic has no consistent cost, with
  the largest spread within one triple at 17.5 %, so choose scope for the ordering it gives, not for
  speed [E0374]. Cross-GPU system-scope fence scaling across 1 to 148 SMs, 37.7x batching across 64
  signals, `fence.acquire.sys` L1 invalidation and non-serializing peer polling across 1 to 148 SMs are in
  [multi-gpu](multi-gpu.md) [E0624].

## L1 coherence inside a kernel

**L1 is not coherent across SMs inside a kernel, and a stream-ordered kernel launch is the only
automatic invalidate.** Inside one kernel, across a software grid barrier built from relaxed
operations with no invalidate anywhere, 1024 of 1024 words read the old value on B200, B300 and
GB202. Across a kernel boundary 0 of 1024 did, with every block on the same SM before and after and
every region written by a different SM [E0405].

Only an operation that carries `CCTL.IVALL` clears L1, and clears it for one pass, so the next touch
of a primed working set is a miss that hits in L2 [E0404]. The cost is that refill, and
[clusters](clusters.md) gives the measured refill costs for a barrier that re-touches a working set.
A store from another SM lands in L2 and leaves the consumer's L1 line stale until the kernel ends.

- **Never poll a flag with a plain load.** A plain `LDG.E` of a line that another SM writes never
  refreshes its L1 copy, so the poll can spin forever. A retry poll of a remotely written line
  produced no handoffs in 131 thousand polls, so poll with `LDG.E.STRONG.GPU` or a single-lane
  atomic [R0029 B300].
- **Read the payload with a strong load too.** A plain re-read of a pre-touched payload line returns
  stale data even after the flag handshake [R0029 B300]. A store into a line that the producer itself
  later re-reads with a plain load comes back at L1 cost on B300, because the store allocates or
  forwards into that SM's L1, which is not a coherence promise to anyone else [R0052].

## mbarrier init, arrive and wait

**Three rules keep an mbarrier protocol correct.** Wait on the read scoreboard after
`mbarrier.init`, never read a live barrier with a plain shared load, and use one barrier per
pipeline stage with a `try_wait.parity` loop.

- **Initialisation reads its value pair late.** An overwrite that does not wait on the
  `SYNCS.EXCH.64` read scoreboard changes the stored word if it comes within 3 cycles, and with
  eight co-resident CTAs per SM a few overwrites up to 8 cycles later did too. No fixed spacing is
  safe, so arm the read scoreboard and wait it at stall 2 or more after the init [E0596]. This held
  on B200, B300 and GB202 [E0596].
- **Never read a live barrier with `ld.shared`.** A plain shared load returns a stale word while the
  barrier's line is among the 16 most recently touched, up to 32 adjacent barriers, because the unit
  writes a word back only on eviction, on `mbarrier.inval` and at CTA exit, never with time and
  never on a fence. Read the state with `test_wait` or `try_wait` instead [E0584]. This was measured
  with one CTA per SM on B200. [tma](tma.md) has the word layout.
- **The arrive address, the transaction count and the wait parity are read at issue**, both idle and
  under TMA load, so the next instruction may rewrite them. It may not rewrite the init's value
  pair, which is read late instead [E0584].

**Arrivals contend per SM, not per barrier.**

| arrival pattern | per arrive (cycles) | full phase, spin loop included (cycles) | source |
|---|---:|---:|---|
| one warp | 6.0 | 193-203 at 1-8 warps | [E0473, E0584] |
| 32 warps on one barrier | 63.8-64.8 | about 502 at 32 warps | same |
| 1024 threads over eight barriers | | 3465-3504 against 502, about seven times worse | [E0473] |

The SM retires about 0.5 arrives per cycle across all barriers, and a whole-warp arrive folds its 32 lanes into one, so electing one thread saves no issue cycles. `arrive.expect_tx` costs the same under contention, and B200 and B300 agree within 1.4 % [E0473]. Do not shard one block's arrivals by `tid % n`. The SASS is one `SYNCS.ARRIVE.TRANS64` with a per-lane address, and the likely cause is that each warp's lanes span barriers so the fold is lost, but the mechanism was not isolated [E0473]. A warp-aligned split costs the same per arrive instruction as one barrier, so it gives no relief [E0584]. [tma](tma.md) has that measurement.

Re-arming by phase parity costs nothing [E0584]. The poll and wake costs are on [tma](tma.md).

## Global atomics

**A global atomic executes at the line's L2 home, so its latency is set by the home class, and its contended throughput is set by how
many requests share an atomic dispatch index. L1 residency never helps it, and the ceiling is 645.5
whole-GPU operations per SM-clock cycle on B200 and 622.3 on B300 [E0497].**
[memory-hierarchy](memory-hierarchy.md) owns the home law and the partition structure.

### Latency

- **An atomic never runs in L1.** On a resident 16 KiB working set a weak `LDG.E` drops from 296-366
  cycles per link to 52.2 on B200, 52.1 on B300 and 55.7 on GB202, while `ATOMG.E.ADD` does not
  move, reading 507.7 to 518.9 on B200 and 528.1 to 515.0 on B300 [E0378].
- **A repeated same-line atomic has no fast path.** A dependent chain on one line costs 265-325
  cycles per link when the line's home is on the SM's side, a median of about 302 on B200 and about
  310 on B300, 153-154 ns on both, and 700-725 when the home is far [E0376]. On B300 a conflict-free dependent chain on a freshly touched per-thread word measured 350.0 and 350.5 cycles per link in two runs at one address placement that was not controlled, so the line state and the L2 side move the value, and a quoted figure should name its placement [R0025 B300].
- **A new line per link** costs 536.7 cycles on B200 and 529.5 on B300 when the line is in L2, and
  837.8 and 852.4 from DRAM. On GB202 an L2-resident line costs 380.2 per link against 363.3 for a
  load. The new-line values are consistent with a mix of near and far homes [U], so the gap over
  a load is an average and not a per-line surcharge, although this was not re-fitted. On the data-center parts the average gap is about 200 cycles and on GB202 17-28 [E0372]. On a DRAM miss the gap is about 0, 834.3 cycles for the load against 837.8 for the atomic on B200 and 859.4 against 852.4 on B300 [E0372]. Why is not known. The read-modify-write may overlap the DRAM fill, or a load that misses L2 may lose the near-copy advantage it has on an L2 hit and pay the line's home as an atomic does, and no experiment separates the two [U].
- **Contention is a place, not a queue.** With every CTA on one address the SMs fall into a near
  class at 311-335 cycles per link and a far class at 695-726, a ratio of 2.10-2.26 on B200 and
  B300. Removing the other class, or cutting 148 contenders to about 18, leaves both values in
  place, so the cost comes from the home's side. Serialised by a global ticket, one SM at a time,
  the figures are 307-314 near and 725-746 far [E0458, E0477].
- **The type costs nothing.** On B300 u32 takes 529.5 cycles, u64 530.4, f32 531.4 and CAS 534.4, a
  0.9 % spread. The spread is 4 % on GB202 and 9 % on B200 [E0372].
- **GB202 shows no clean near and far split for atomics.** An uncontended returning atomic does not
  make half the SMs far there, and its far fraction ranges from 0.037 to 0.883 with no line at 0.5.
  This comes from one container and one probe, and [memory-hierarchy](memory-hierarchy.md) gives the
  partition status [E0495].
- **A returning float atomic costs about 2.6 times an integer one on B300, but only when the whole
  grid hits one word.** There f32 runs at 0.35 whole-GPU operations per SM-clock cycle against 0.92
  for u32, and uncontended they cost the same [E0375]. The reduction (RED) forms read 0.37-0.41 for
  f32, `f16x2` and `bf16x2` against 0.80-0.93 for integers, but those single-word REDG ladders are
  non-monotone, so they date issue and not retirement and do not rank the forms [E0375, E0373
  erratum]. `f16x2` and `bf16x2` carry two values per request [E0375].

### RED against ATOM

- **A chain of `REDG.E.ADD` to one line runs at 15.8 cycles per link on B200 and B300 and 16.0 on GB202, against about 530 for the returning form, about 33 times less** [E0372]. Read this as an issue chain, because a reduction returns nothing.
- **Only the returning atomic has a measured throughput here.** Rates are whole-GPU operations per SM-clock cycle, and the ATOMG figures are value-anchored:

| chip | whole grid on one word, ATOMG | 4096 words over 4096 lines, ATOMG | source |
|---|---:|---:|---|
| B200 | 0.82 | 127.15 | [E0373, E0374] |
| B300 | 0.92 | 118.88 | [E0373] |

REDG returns nothing, so the closing clock of these ladders dates the issue of the last reduction and not its retirement. The REDG figures for the same cells, 0.93 and 0.80 on one word, 299.84 and 294.02 over 4096 lines and 1925-2611 coalesced, are issue-side numbers, not retirement throughput, and the single-word REDG ladders are non-monotone in every run [E0373 erratum, E0482]. So no ladder here measures a RED-over-ATOM throughput speedup at any geometry, and the only measured RED gains are the whole-kernel layer times under [handing data between CTAs](#handing-data-between-ctas) [E0636, E0648]. E0482's B300 REDG ladders are non-monotone at 1 and 4 words per line too, so no word count makes the REDG ladder safe [E0482]. Quote ATOMG.

- **On B300, a lock-free CAS loop on one word at 2048 threads (8 blocks of 256) is about 570 times
  slower than the hardware atomic at the same grid**, at 0.0012 against 0.679 whole-GPU operations
  per SM-clock cycle, and on B200 about 450 times (0.0018 against 0.80) [U: re-analysis of E0375].
  On 4096 separate words at that grid it is 1.9 times slower on B300 and 2.1 times on B200, but
  there both arms are latency-bound per thread, at about 930-980 cycles per increment for the
  load-then-CAS pair against about 465-495 for one ATOMG, so that ratio counts round trips, not
  throughput [E0375, U: re-analysis of E0375]. The full grid was not run, because a same-address
  CAS storm grows quadratically with the thread count. `ATOMG.E.CAS` itself costs what
  `ATOMG.E.ADD` costs [E0375].

### Throughput: sectors and dispatch indices

A rate here counts whole-GPU operations per SM-clock cycle, not per SM. The atomic execution point
is an index over address bits 10 and above plus bit 8. Bits 5, 6, 7 and 9 are ignored. Two contended
sectors run in parallel exactly when their indices differ, so a pair is slow when bit 8 and every
bit from 10 up agree [E0496]. For n contended sectors of which at most m share an index, the rate is
about r1 times n divided by m, with r1 at 11.9 plus or minus 1.9 whole-GPU operations per SM-clock
cycle on B200 and 11.7 plus or minus 2.0 on B300. The product model is exact for n over m up to 8, and it is about 10 times too high at n over m of
512 [E0497]. A 2 KiB region has only 4 indices, one per combination of bit 10 and bit 8, which caps it
at 43-47 whole-GPU operations per SM-clock cycle on B200 and 37-43 on B300, and more sectors inside
the same 2 KiB never do better. One 1 KiB block holds two atomic units that serve its 256-byte slice
positions {0, 2} and {1, 3}, and 128-byte padding helps only if it moves bit 8 [E0496].

- **The additive unit is the 32-byte sector.** In one sector, 1, 2, 4 and 8 contended u32 words run
  at 0.89, 2.09, 3.51 and 11.08 whole-GPU operations per SM-clock cycle. Four words in one sector
  run at 3.51 on B200 and 3.49 on B300, while spreading them over the line's four sectors gives
  1.00 on B200 and 0.82 on B300, the single-word rate [E0482].
- **Pack up to eight u32 counters in one sector and give each group its own index**, a distinct
  combination of address bits 10 and above with bit 8. A plain 256-byte stride gives two groups per
  index, so four groups at 256 B run at 19.8 whole-GPU operations per SM-clock cycle against 51.3 at
  1 KiB [E0482, E0496]. For 32 contended counters the whole-GPU rates on B200 and B300, in that
  order, rank 51.33 and 43.61 with eight per sector in four groups at least 1 KiB apart (B200 swept the
  spacing and ran 49.76-51.33 from 1 KiB to 64 KiB, while B300's 43.61 is the 4 KiB cell), 19.52 and
  20.12 with eight per sector in four lines, 12.25 and 12.63 on 32 pages, 8.90 and 10.25 in one
  line, and 8.92 and 8.05 on 32 lines at 128 B [E0482].
- **Do not pad groups to 4-16 KiB.** At a fixed index count those strides alias and lose 2-3 times.
  With 64 sectors on B200 a 1 KiB stride gives 518 whole-GPU operations per SM-clock cycle, 2 KiB
  gives 342, 4 KiB 221, 8 KiB 191, 16 KiB 272 and 64 KiB 322 [E0496].
- **The ceiling.** Packed as above, with the whole chip contending and every cell value-anchored,
  4096 counters with eight per sector every 256 B over 128 KiB run at 645.5 whole-GPU operations per
  SM-clock cycle on B200 and 622.3 on B300, which is 4.36 and 4.21 per SM per cycle and 79 % and
  85 % of the uncontended coalesced rate of 816.4 and 728.9 whole-GPU operations per SM-clock cycle.
  With each group one 32 B sector and 2 KiB apart, there is no knee from 1 to 512 groups, where the
  rate goes from 13.2 to 514 whole-GPU operations per SM-clock cycle on B200 and from 13.8 to 514 on
  B300, and the wall is the L2 atomic path as a whole [E0497].
- **Whole-GPU throughput on a single address is about 1 whole-GPU operation per SM-clock cycle**,
  0.80-0.92 over the four value-anchored ATOMG cells, two runs on each chip, or about 1.6-1.9 billion
  operations per second [E0373].

## Handing data between CTAs

**A handoff that crosses a CTA boundary in global memory needs a release on the producer side and
one acquire on the consumer side, because L1 is not coherent. A handoff inside a cluster can push
the data with `st.async` or a `red.async` flag into the receiver's mbarrier and wait with the whole
warp.** [clusters](clusters.md) gives the DSMEM push latencies, signalling rules and costs.

- **Global memory.** End the producer's writes with a release or a full fence. Begin the consumer's
  reads with an acquire or a full fence, because only those carry `CCTL.IVALL` [E0404]. A release or an acquire covers the executing thread and what reached it through a barrier, so the producer's warps meet at a CTA barrier before one thread releases, and after one thread acquires, the reading warps meet at a CTA barrier before they read [U]. [multi-gpu](multi-gpu.md) has the seven rules for this contract. Poll and
  read the payload with strong loads [R0029 B300]. A plain-store producer with a strong
  `LDG.E.STRONG.GPU` poll gives a 1002-1004-cycle round trip between two one-warp CTAs whose flags sat on separate
  L2-resident 128 B lines and whose placement on different SMs was assumed. The round trip includes
  the poll-loop quantum and both directions, so it is an upper bound on one hop, and half of it, about
  500 cycles, bounds only the mean of the two hops [R0029 B300]. The home side of the flag line moves it: with the executing SMs in one MPS partition
  of 70 SMs, a round trip took 918-994 cycles with the flag homed on their side and 1626-1764 cycles
  homed on the far side [R0030 B300]. Polling with per-lane atomics can blow a cell up to about 48
  million cycles, so poll on one lane [R0029 B300]. The acquire is expensive at GPU scope, 283-304 cycles per load, so spin relaxed and
  pay one acquire when the flag arrives [E0408].

**A flag handoff is observed in about 220-290 ns when the poller sits on the flag's home side, and in about 450 ns when a writer-homed flag is polled from the other die or a bare 4-byte far-homed flag from the writer's die, but the cross-die times include an unmeasured offset between the two dies' `%globaltimer` readings** [R0054 B300, E0608]. The writer and the poller each read `%globaltimer` on their own die, so a one-way time between the dies is a convention, as [clocks](clocks.md) explains. Under a tight strong poll:

| flag placement | poller on the flag's home side | poller on the other side | source |
|---|---:|---:|---|
| homed on the writer's side (the near L2) | a median 224-256 ns (about 460-520 cycles) | 448 ns (about 910 cycles), a maximum of 544 ns, no longer tail | [R0054 B300] |
| homed on the other side (far-homed), so the writer's own side is the other-side poller | 256-288 ns | 256 ns with at least a 32 B sector written, 448 ns for a bare 4 B flag | same |

Write a cross-die flag to the consumer's side. If the producer's side also polls, give a far-homed flag at least a full 32 B sector [R0054 B300].

Every cell whose writer and poller sit on different dies subtracts an unmeasured offset between the two dies' `%globaltimer` clocks. Those cells are the 448 ns far-poller cell in the near-L2 row and the 256-288 ns home-side cell in the far-homed row, so their figures carry an unknown error. R0054 treats the timer as GPU-global, E0608 showed on B200 that no timing can measure the offset between the dies, and B300's offset was not checked [R0054 B300, E0608, U]. The same-die cells are not affected, and [clocks](clocks.md) lists the offset as unknown. A clock-free round trip with each leg's flag homed on the receiver's side has not been run [U].

- **Inside a cluster.** `st.async` and `red.async` carry no fence in ptxas 13.4 [U]. Only the
  `red.async` flag's ordering is a PTX promise, so do not build a protocol on a plain store flag
  [U]. In measurement, later `st.async`, `red.async` and plain store flags never overtook earlier
  DSMEM stores from the same SM to the same peer, in 0 of 22,020,096 words, but that is an
  observation, not a promise [E0607]. Bulk copies were ordered with none of the flags, so do not signal a bulk copy's data with a flag, and wait on the copy's own mbarrier instead [E0607]. A DSMEM store followed by a relaxed cluster arrive is never
  safe, because the arrive publishes nothing. [clusters](clusters.md) has the fence rules for that
  case [E0606].
- **Do not use a fence where a release will do.** A release store or a release arrive orders earlier
  writes without an L1 invalidate, so it skips the L1 refill that a fence pays, though it still carries a GPU-scope `MEMBAR`, and the consumer's single acquire
  supplies the invalidate [E0404].
- **A sentinel value in the payload lets a ring's consumer poll without an acquire.** On B200, E0633
  verified a per-half BF16 −0.0 sentinel. Each slot starts as 0x80008000, the producer turns any −0.0
  half of its payload into +0.0, and the consumer polls the payload with relaxed GPU-scope loads until
  no 16-bit half reads 0x8000, so the poll needs no `CCTL.IVALL` [E0633]. An F32 sentinel of
  0x80000000 was not measured, and E0632's chains used the BF16 NaN 0x7FFF7FFF instead [E0632]. The
  consumer must set a slot back to the sentinel before the producer reuses it. Reuse without that
  clear tore 1,000 of 1,000 handoffs at 5,000-cycle writer pacing and 1 to 3 in 5,000 unpaced, while
  a weak clear with no GPU-scope fence passed 0 of 80,000 [E0633]. So an ordered and fenced clear is
  PTX prudence, not a measured need [U: inference from E0633].

### End-to-end retry-poll optimization on B200 [E0630, E0631]

- **Poll a flag with four strong loads in flight.** Four `LDG.E.STRONG.GPU` loads on separate
  scoreboards, issued about 60 cycles apart, sample the flag every 87.2 cycles (44.5 ns). That is 3.8
  times as often as a tight poll of one strong load, which takes 332.5 cycles (169.5 ns) for a flag
  homed on the poller's die and 348.2 cycles (177.5 ns) on the other die [E0630]. A tight `ld.relaxed.gpu`
  poll takes 314.6 cycles (160.4 ns) [E0630]. With 32 SMs polling at once beside mixed background
  load, the four-deep poll's one-way time is 274-308, 303-337 and 314-353 ns at p50, p90 and p99,
  against 320-360, 384-424 and 416-424 ns for a tight poll [E0630]. On B300 a same-die handoff's
  half round trip at p50 is 703-869 cycles (346-428 ns) with a four-deep poll whose reply waits for
  all four loads [E0638], and 302.1-338.6 ns (614.0-688.0 cycles at 2,032 MHz) with a tight poll
  between two die-0 SMs [E0651]. Neither establishes the one-way time [E0638, E0651].
- **Load the payload as soon as one flag load hits.** For a 128 B payload behind a separate flag,
  waiting for all four flag loads first takes 864 ns at p50, against 736-760 ns for a tight poll
  [E0630]. Hand-written SASS that issues four `LDG.E.256.STRONG.GPU` payload loads at the first hit
  and then waits for the other three flag loads takes 688-704 ns at p50 under saturation, and its half
  round trip is 499.3-500.3 ns at p50 [E0631]. E0631 did not test that variant for tearing across lanes, and
  its ring benchmark reset barriers between trials [E0631].
- **Keep producer and consumer on one die, and keep L2 load below its knee of about 20-22 TB/s or
  the flag on a light slice.** A same-die four-deep hop on a light slice takes 213-259 ns from p50
  to p99 quiet and about 260 ns at p99 under saturation, while across dies under mixed load it takes
  592-704 ns on a light slice and 624-944 ns on a bulk one [E0630]. The two SMs of one TPC gain
  little, because the flag still goes through L2, at 292-303, 319-331 and 330-344 ns at p50, p90 and p99 against 320-352 ns
  for a quiet tight poll [E0630]. At the knee, bulk slices slow first [E0630].
  [tma](tma.md#l2-hints-and-promotion) gives what a TMA prefetch adds to this load, and
  [memory-hierarchy](memory-hierarchy.md) describes light slices.
- **To shorten a 128 B or 16 B handoff, drop the consumer's `fence.acq_rel` and its `CCTL.IVALL`
  behind a strong poll, or carry a sequence number in the payload.** Inline-epoch handoffs of 16 B,
  one vector holding a 12 B payload and a 4 B sequence number, and of 128 B, eight such vectors, saw
  0 tears in 2,560 saturated trials per mode [E0630]. Without the invalidate, the payload loads must
  be `LDG.E.STRONG.GPU`, which bypasses L1, pinned behind the poll's branch in SASS, so the recipe
  breaks if PTX hoists them or mixes in a weak `LDG` [E0630]. One-way times from SM 0 to SM 1 on B200:

| 128 B or 16 B handoff, under mixed TMA and L2 saturation | p50 (ns) | p90 (ns) | p99 (ns) | source |
|---|---:|---:|---:|---|
| 128 B, standard: eight `st.v4` and a `st.release.gpu` flag; tight poll, `fence.acq_rel.gpu` with its `CCTL.IVALL`, eight `ld.v4` | 992-1024 | 1024-1088 | 1056-1120 | [E0630] |
| 128 B, no invalidate: tight strong poll, eight `ld.relaxed.gpu.v4` | 736-760 | 768-824 | 800-856 | [E0630] |
| 128 B, no invalidate, after a four-deep poll that waits for all four flag loads | 864 | 864-896 | 896 | [E0630] |
| 128 B, no invalidate, hand-written SASS: four `LDG.E.256.STRONG.GPU` at the first hit of a four-deep poll | 688-704 | 704-720 | 720-736 | [E0631] |
| 128 B, inline epoch in PTX: eight `st.relaxed.gpu.v4` and `ld.relaxed.gpu.v4`, sequence number in word 3 of each, no fence or flag | 416-456 | 544-584 | 576-616 | [E0630] |
| 128 B, inline epoch in hand-written SASS: eight `LDG.E.128.STRONG.GPU` checked by chained `ISETP.EQ.AND`, two-deep poll, two buffers | 336-368 | 400-432 | 432-464 | [E0631] |
| 16 B, inline epoch in PTX: one `st.relaxed.gpu.v4` and `ld.relaxed.gpu.v4` | 288-320 | 352-384 | 384-416 | [E0630] |
| 16 B, inline epoch in hand-written SASS: four-deep `LDG.E.128.STRONG.GPU` poll, four buffers | 240-288 | 272-288 | 304-320 | [E0631] |

E0633 timed flag-polled 128 B handoffs on B200 slower, over quiet and saturated runs together: 1,024-1,264 ns
at p50 within a die without `CCTL.IVALL`, and 1,888-2,272 ns for a release-acquire arm whose payload
loads ptxas serialized [E0633]. Why the records differ is not known, so compare numbers only within
one record [E0630, E0633]. In E0633's harness, with the eight loads issued together and the writer's
clock read after its payload hashing, that arm took 672-768 ns at p50 within a die and 1,232-1,280 ns
across, quiet or under 21.0-23.6 TB/s [E0641]. Serializing the loads added 976-1,184 ns, and a
relaxed poll without `CCTL.IVALL` came within 32 ns of that arm [E0641].

- **A `tcgen05` GEMM chain over all 148 SMs runs fastest with direct global stores and a ring polled
  by 256-bit strong loads.** A BF16 chain of GEMM, epilogue, hop, load and GEMM then takes
  1,233-1,251 ns at p50, against 3,028-3,348 ns with global barriers and 2,035-2,136 ns with a ring
  polled by `ld.acquire` [E0630]. Each round began after a fenced barrier of all 148 SMs, which
  covered the ring's unfenced sentinel reset, so a ring with no fence or barrier at all was not
  measured [E0630]. The hop adds 665-689 ns to the 562.5-571.2 ns of the chain kept in shared
  memory, with or without background load [E0630]. On one two-CTA cluster with a DSMEM handoff the
  chain takes 807.9-808.1 ns, a hop of about 246 ns, and the raw DSMEM half round trip is 149 cycles
  (76.0 ns) [E0630].
- **On B200, E0633 saw no tear in any positive 16 B or 128 B handoff, but its times are not one
  metric.** Each arm ran 60,000 trials, 30,000 under 18.8-23.6 TB/s of background and 30,000 quiet.
  The first three rows below stop the clock when the data arrives and compare directly [E0633], and
  the flag-polled arm also stops it after its data arrives [E0641].

| E0633 handoff, 0 tears in 60,000 trials | within a die, p50 (ns) | across dies, p50 (ns) |
|---|---:|---:|
| 16 B, one vector with an inline epoch | 320-400 | 640-672 |
| 128 B, a ping-pong of eight 16 B vectors with inline epochs, the fastest 128 B arm | 416-464 | 656-672 |
| 128 B, 256-bit `STG.E.ENL2.256` and `LDG.E.ENL2.256.STRONG.GPU` | 448-576 | 736-784 |
| 128 B, a separate flag polled without `CCTL.IVALL` | 1,024-1,264 | 1,568-1,600 |
| 128 B, LL128 in lockstep | 1,480-1,600 | 1,824-1,872 |
| 128 B, LL128 delayed, then reconverged with `__syncwarp` | 1,792-1,888 | 2,112-2,176 |

The weak-flag poll hung in all 12 runs and weak payload reads tore 5,000 of 5,000, which shows L1
staleness [E0633]. Divergent LL128 tore 1,000 of 1,000 only with lane 0's payload store delayed
5,000 cycles behind lane 31's epoch store, and 0 of 1,000 with that delay and `__syncwarp`, while
the weak-producer control never failed in 60,000 [E0633]. Unfenced payload-plus-flag handoffs tore
0 of 140,000 times under about 23.5 TB/s [E0633], and 0 of 40,000 in a test that also planted late
stores [E0642]. There E0633's reader caught a chunk stored 541 cycles (about 276 ns) after the flag
in 63-67 % of same-TPC trials and, across the dies, chunks stored from 1,048 cycles (about 534 ns)
on, but none of 40,000 stored 151 cycles after it [E0642]. So the zeros say nothing about store
drain order for reorders shorter than about 276 ns on one TPC or 534 ns across the dies [E0642]. Keep
`st.release` or an inline epoch in every recipe [E0633].

### Chained Residual + RMSNorm (+ AllGather), collectives and `>L2` GEMM hops [E0632, E0636]

- **Pinning a chained Residual and RMSNorm to near-die L2 homes brings a quiet layer below 800 ns.**
  The chain pins its 64 layer slots to 4 KiB L2 home granules on the SMs' own die [E0525], runs one
  worker warp per SM, polls four slots in hand-written SASS, and stripes four `REDG.E.ADD.64`
  accumulators over distinct slices, each a 16-bit count beside a 48-bit fixed-point sum of squares.
  Quiet on 70 SMs it takes 787.0-795.5 ns per layer on average, 792.0-797.0 ns at p50 and
  1,075.7-1,092.5 ns at p99, 13 % below the unpinned control's 909.5-914.0 ns and 50 % below a
  two-phase PTX version's 1,580.0-1,582.5 ns [E0632]. With 128 elements per SM in four warps
  instead of 32 in one (H = 8,960) it takes 820.5-821.5 ns, about 29 ns more [E0632].
- **A flag or accumulator on a light L2 slice keeps the tail short under heavy load.** Under about
  18-21 TB/s of L2-to-SM reads plus a 2D TMA prefetch stream that fetched about 8 TB/s of DRAM rows
  but, at 16 B of each 256-B row, delivered only about 0.5 TB/s to shared memory, which E0632 counts
  together as 26-29 TB/s of background [E0632, E0630], an accumulator on a light slice cut the 70-SM
  hop time by 8-9 % with
  `REDG.64` and by 13-18 % with `ATOMG.64` [E0632]. Under about 20.0 TB/s, a retry poll on a light
  slice took 308.0, 330.5 and 353.0 ns at p50, p90 and p99, against 342.5, 442.5 and 566.5 ns on a
  line whose slice class was not measured, as means of two repeats whose p99 gaps were 202 and
  225 ns [E0636]. The two lines shared the nearest of eight evenly spaced die-0 probe SMs, probe 2
  in one repeat and 6 in the other, which is not a measured L2 port [E0636].
- **`REDG.64` beats `ATOMG.64` on isolated reductions, but the margin differed between runs.** With
  no background load, `REDG.64` took 18-25 % less time per layer than `ATOMG.64` on 148 SMs in both
  of E0636's repeats, 0.95-1.01 against 1.23-1.27 µs [E0636]. On 70 SMs the gain was 21-27 % in one
  repeat and 1-8 % in a repeat whose two arms ran on different boards, so it is not settled there
  [E0636]. A port of that reduce, with both arms on one B200 whose dies held 70 and 78 SMs, gave
  `REDG.64` 5.1-7.0 % less time at 70 SMs and 8.1-15.2 % less at 148 [E0648]. Its `ATOMG.64` took
  12-17 % less time than E0636's on that board type, so it measures the port, not E0636's kernel
  [E0648]. Under about 26-27 TB/s of background as E0636 counts it, which adds L2 reads to the
  same kind of TMA stream counted at its full DRAM row span, with the split not recorded, a
  light-slice ring of accumulators took
  0.33-0.35 µs per layer less than a ring on unclassified lines in `ATOMG` reductions and 0.66-0.70 µs
  less in the AllGather [E0636]. In `REDG` reductions it took only 0.10-0.13 µs less, under the 12 %
  by which the 70-SM `REDG` light-slice time moved between repeats [E0636]. With no background load,
  rotating peers saved the AllGather 0.40 µs per layer on 148 SMs [E0636]. Fresh-page accumulators,
  near or far, took 1.46-1.78 µs per layer under the same load, about half the ring rows' time, with
  a different per-layer protocol [E0636].

| E0636 under about 26-27 TB/s of background as E0636 counts it, two-repeat means, µs per layer | light-slice ring | ring on unclassified lines at the start of a die-0 page |
|---|---:|---:|
| `ATOMG.64` reductions, 70 SMs | 3.32 | 3.65 |
| `ATOMG.64` reductions, 148 SMs | 3.75 | 4.10 |
| AllGather, 148 SMs | 13.84 | 14.50 |

- **In GEMM chains whose weights exceed L2, a two-hop PTX chain is as fast as the hand-written SASS
  one when both accumulate with `REDG.64`.** Each layer streams its own `W·X^T` weights from DRAM
  through 2D TMA, 384-392 MiB in all, about three times L2 [E0636]. The two chains tie within
  0.1-0.4 µs per layer over M = 64 and 128, H = 4096 and 7168 and B = 1 and 8, apart from one outlier
  layer of the SASS chain in the second repeat at M = 128, H = 4096, B = 8. A four-slot ring keeps
  the buffer footprint constant for 0.3-0.8 µs more per layer and still beats the one-hop chain and
  the cluster DSMEM hybrids [E0636]:

| E0636 chain, B = 8, µs per layer | M = 64, H = 4096, 64 SMs | M = 128, H = 7168, 56 SMs |
|---|---:|---:|
| two-hop, PTX | 39.832 | 111.820 |
| two-hop, hand-written SASS | 39.741 | 111.834 |
| two-hop SASS on a four-slot ring | 40.079 | 112.624 |
| one-hop SASS | 44.51 | 120.49 |
| cluster DSMEM hybrid | 45.20 with clusters of 2 | 118.50 and 119.85 with clusters of 2 and 4 |

At M = 64, H = 7168 on 112 SMs with B = 8, the two-hop SASS chain took 65.69 µs per layer with
every AllGather shard on die-0 pages, against 67.71 µs with each SM's shard on its own die's pages,
and the cause was not measured [E0636].

E0632 ran the same chains with 8 KiB weights resident in shared memory, its PTX chain accumulating
with `ATOMG.64`, its SASS chains with `REDG.64`, and its four-slot ring on the one-hop body [E0632].
The two-hop SASS chain is the fastest in every row. Each cell is the range over two repeats in ns per
layer, and loaded rows ran beside background TMA and L2 reads, about 22.7-22.8 TB/s in the H = 4096
rows [E0632]:

| shape and load | GEMM and norm alone | two-hop, PTX, `ATOMG.64` | two-hop, SASS, `REDG.64` | one-hop, SASS | one-hop SASS on a four-slot ring |
|---|---:|---:|---:|---:|---:|
| H = 4096, M = 64, 64 SMs, B = 1, quiet | 3,877.0-3,911.5 | 5,639.5-5,676.0 | 5,422.5-5,461.0 | 5,999.0-6,128.5 | 5,657.0-5,699.0 |
| H = 4096, M = 64, 64 SMs, B = 1, about 22.7 TB/s | 4,336.0-4,396.5 | 7,638.0-7,644.5 | 7,118.5-7,197.0 | 7,628.5-7,638.0 | 7,615.0-7,640.5 |
| H = 4096, M = 64, 64 SMs, B = 8, quiet | 4,298.5-4,406.5 | 11,520.0-11,587.0 | 10,612.0-10,676.5 | 13,124.5-13,211.0 | 13,258.0-13,320.5 |
| H = 4096, M = 64, 64 SMs, B = 8, about 22.8 TB/s | 4,761.5-4,941.0 | 13,902.0-13,928.5 | 13,160.5-13,217.5 | 15,093.5-15,276.5 | 15,100.0-15,341.0 |
| H = 7168, M = 128, 56 SMs, B = 1, quiet | 10,174.0-10,260.0 | 13,020.5-13,062.0 | 12,650.0-12,672.0 | 13,715.0-13,766.0 | 13,723.5-13,751.0 |
| H = 7168, M = 128, 56 SMs, B = 1, loaded | 10,464.5-10,503.0 | 14,634.5-14,752.5 | 14,072.5-14,225.5 | 15,242.5-15,315.0 | 15,293.5-15,373.5 |
| H = 7168, M = 128, 56 SMs, B = 8, quiet | 10,586.0-10,610.5 | 22,214.0-22,337.0 | 20,773.5-20,863.5 | 25,333.5-25,415.5 | 25,485.0-25,655.0 |
| H = 7168, M = 128, 56 SMs, B = 8, loaded | 10,989.5-11,016.5 | 24,909.5-25,020.0 | 23,671.5-23,709.0 | 28,421.5-28,467.5 | 28,537.5-28,547.0 |
| H = 7168, M = 64, 112 SMs, B = 1, quiet | 6,395.5-6,401.0 | 9,932.0-9,943.5 | 9,488.0-9,503.5 | 10,315.0-10,377.0 | 10,323.0-10,355.0 |
| H = 7168, M = 64, 112 SMs, B = 1, loaded | not run | 11,690.0-11,837.5 | 11,263.5-11,406.5 | 12,501.5-12,526.5 | 12,678.5-12,709.0 |
| H = 7168, M = 64, 112 SMs, B = 8, quiet | 6,877.0-6,886.5 | 22,264.0-22,386.5 | 20,082.0-20,131.0 | 23,838.5-23,905.5 | 24,030.5-24,163.5 |
| H = 7168, M = 64, 112 SMs, B = 8, loaded | not run | 25,449.5-25,586.0 | 23,097.0-23,250.0 | 27,423.0-27,578.5 | 27,674.5-27,799.5 |

## Persistent-kernel ordering

**A persistent kernel's publish must end with a release and its subscribe must contain one acquire,
because nothing else invalidates L1 inside a kernel.** The pattern that works is a release arrival,
for example `atom.release.gpu.add`, relaxed loads in the spin, and one `ld.acquire.gpu` to leave
[E0405, E0408].

- The last block to arrive, and only that block, must load the completed counter with acquire
  semantics before resetting it, because a release arrival does not acquire the other blocks' writes
  [E0408, E0405]. Skipping this can seem to work, because the L1 invalidate is stronger than the
  memory model requires [E0408].
- The barrier's cost, the fence-versus-release implementation choice, the cooperative launch rules
  and the over-subscription deadlock trap are on [clusters](clusters.md).

## Not known

- The return order of LDGSTS and of the `.STRONG` and `.CG` loads, and LDC ordering beyond the one
  kernel that faulted.
- Whether a warp's misses keep issue order on B300, and on B200 and GB202 whether a later L2 hit
  waits for an earlier one, or a DRAM miss for an earlier DRAM miss.
- What `SYNCS.CCTL.IVALL` acts on, and whether it leaves a primed L1 line in place when the warp
  does not wait for it.
- Whether misses of different warps stay independent across CTAs and across SMs, and how deep the
  miss status holding registers (MSHRs) are.
- The mechanism of the `.sys` fence's contention term, its cost under write or atomic traffic, and
  whether the two state-dependent GPU-fence costs are per SM or per CTA.
- How much a release store and a returning release atomic cost per operation. Only the acquire side
  and the non-returning reduction have usable single-operation costs.
- Which L2 units serve atomics and how many atomic units one partition has.
- The retirement throughput of `REDG`, and so whether a non-returning reduction beats a returning
  atomic at any geometry, and why an atomic costs no more than a load on a DRAM miss.
- Whether a store allocates in L1 on B200, and whether fill order and signal order can differ for a
  miss.
- L1 invalidation across programmatic dependent launch, CUDA graphs and context switches, and
  whether a cooperative `grid.sync()` invalidates when the CTAs are imbalanced.
- Whether GB202's atomics follow the dispatch-index law and the contended ceilings of B200 and B300.
- Why SMs that access a line on their own die split between the two GPU-fence cost bands, and
  whether they still split with no other SM spinning, because no lone-SM sweep has run
  [E0607, E0629].
- What the about 10-cycle intercept of the dependent atomic chain is [R0025].
