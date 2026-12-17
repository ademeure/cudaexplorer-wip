---
updated: 2026-12-17
sources: uarch-wiki/ninja-tricks.md
---
# Ninja tricks: index, patterns and open hypotheses (B200, B300, GB202)

The 49 tricks of [uarch-wiki/ninja-tricks](../../uarch-wiki/ninja-tricks.md), numbered as there. Each lives under the heading "### T<n>." in the Tricks section of the page that owns its facts. They combine measured facts in ways the docs and ptxas do not, and many need hand-written SASS. A trick holds only on the chips in its scope line: a B200-only result is a hypothesis on B300 and GB202, and control words never port between chips. Read a trick's Limits before you build on it, and value-check every lowered spacing.

## Issue, registers and the slow-fp64 chips

- T1 [pipes-and-rates](pipes-and-rates.md) (measured B200, inference B300; needs SASS): Move ptxas's IMAD and VIADD rows back to the ALU port in a packed-FMA loop
- T2 [pipes-and-rates](pipes-and-rates.md) (XU rates B300 and B200; slot rule B200, B300, GB202): Spread XU work across the four SMSPs by hardware slot, not by adding warps
- T3 [issue-and-stalls](issue-and-stalls.md) (19-cy step B200 and B300; capacity figures B300 and B200): Budget ~24 KB of warm SASS on B300, and treat the 5-6 KB edge as a flat 19 cy per lap
- T4 [issue-and-stalls](issue-and-stalls.md) (B300 branch costs; needs SASS): Skip a warp-uniform dead block with BRA.U instead of predicating it off
- T5 [ordering-and-atomics](ordering-and-atomics.md) (measured on B300, and on B200 and GB202 Workstation Edition for whether a BAR holds the next row; needs SASS): Fill a BAR.SYNC.DEFER_BLOCKING wait at stall ≤ 5 with independent ALU rows, never LDS first (nor STS on B200, B300, GB202 Workstation Edition)
- T6 [pipes-and-rates](pipes-and-rates.md) (LDG/STG/ATOMG B200, STG B300, USTGR B200; needs SASS): Space a UR address on a vector memory row 8 cy after UIADD3 and 12 after R2UR, not 6
- T7 [ordering-and-atomics](ordering-and-atomics.md) (bypass on B200, B300, GB202; serialization B200 and GB202 Workstation Edition; wait order needs SASS): Wait on expected hits first; keep a cold DRAM stream in its own warp
- T8 [clocks](clocks.md) (free split measured on B200; needs SASS): Stamp a real kernel's phases for free with a CS2R.32 split into an existing stall
- T9 [pipes-and-rates](pipes-and-rates.md) (B300 and GB202; needs SASS): Arm one scoreboard on the last op of an fp64 batch
- T10 [pipes-and-rates](pipes-and-rates.md) (B300 only; needs SASS): Keep DFMA's c operand in a register, and issue DADD and DMUL as register-c DFMA
- T11 [pipes-and-rates](pipes-and-rates.md) (B200 only; needs SASS): Budget register-bank reads per SMSP, give co-SMSP roles disjoint reuse keys, and re-check flags after every edit

## Tensor cores

- T12 [tensor-cores](tensor-cores.md) (B200): At decode N, issue TS with A in TMEM, refilled by STTM from producer warps
- T13 [tensor-cores](tensor-cores.md) (B300 only): On B300 FP4, set idesc bit 31 for K=96 and hold A in TMEM
- T14 [tensor-cores](tensor-cores.md) (B200; B300 reproduces the cells tested): Pick tcgen05 N at any multiple of 8
- T15 [tensor-cores](tensor-cores.md) (B200, needs SASS): Keep ≤4 2-cycle math ops beside each 10-read HMMA
- T16 [tensor-cores](tensor-cores.md) (B200, B300, GB202, needs SASS): Space the HMMA epilogue by elapsed cycles per chip; pay the one-warp shortfall in the loop tail
- T17 [tcgen05-isa](tcgen05-isa.md) (B200 and B300 for RAW; B200 for WAR; needs SASS): Drain or ping-pong queued tcgen05 URs behind a read scoreboard
- T18 [tcgen05-isa](tcgen05-isa.md) (B200): Preload D for an accumulating TS MMA by STTM or through the SS form, not by UTCCP
- T19 [tensor-cores](tensor-cores.md) (B200; issuer-count cells also B300): Keep tcgen05 issue clean: one MMA warp, no guard-false MMAs, relinquish the alloc permit at once
- T20 [tensor-cores](tensor-cores.md) (B200 rules; B300 matches 25 of 25 cg2 K=64 cells): Use cta_group::2 per SM at N32-N112 and at 64 rows per SM, with replicated operands and no concurrent cg1 work (it hangs)
- T21 [tensor-cores](tensor-cores.md) (B200): Pair fp8 activations with fp4 weights in kind::f8f6f4, the TS e2m1 code in bits [2:6) of each byte
- T22 [tensor-cores](tensor-cores.md) (measured on B300): On B300, run int8 GEMMs as kind::f16 on widened operands, chunked at K = 1024
- T23 [tensor-cores](tensor-cores.md) (measured on B200, and on B300 at K=64 and K=96): Format code 0 in a UTCOMMA.4X idesc reads sign-magnitude int4

## TMA, L2 and memory

- T24 [tma](tma.md) (B200, B300; needs SASS): Rotate four UR operand blocks with private read scoreboards
- T25 [tma](tma.md) (B200, B300): Copy a box of contiguous narrow rows as one 1-D bulk copy
- T26 [tma](tma.md) (B200, B300): Keep ≤ 8 live tensor maps per SM, prefetch the next tile's maps, issue a missing map last
- T27 [tma](tma.md) (B200, B300 note): Hold 48 to 64 KiB of TMA weight stream in flight per SM when the same SM polls a flag
- T28 [tma](tma.md) (B200, B300): In TMA store epilogues use a full cp_mask, keep one store in flight, widen reduction rows
- T29 [tma](tma.md) (B200, B300): Arm expect_tx with the full box, OOB fill included, never from w16
- T30 [tma](tma.md) (B200, B300): Multicast only for 2 receivers where L2 binds; keep release-cluster arrives off a DSMEM ring
- T31 [tma](tma.md) (B200): On one SM, TMA and LDG.E.128 share about 126 B/cy, in shares that roughly follow bytes in flight
- T32 [tma](tma.md) (B300 only; exact, full-rate cost not measured): On B300, pack 96-B rows with the hidden 96-B swizzle w2[22]
- T33 [memory-hierarchy](memory-hierarchy.md) (B200, and B300 with a hedge): Route each 4 KiB granule of a reused working set to SMs on its home side
- T34 [memory-hierarchy](memory-hierarchy.md) (B300 and B200): Home each cross-die handoff line on the consumer's die, write whole aligned lines, pre-touch
- T35 [memory-hierarchy](memory-hierarchy.md) (B200 and B300): Warm L2 for a far reader with a real read from its side; keep evict_first off reused TMA data
- T36 [memory-hierarchy](memory-hierarchy.md) (B200, and B300 for the 512 B conflict): Space hot read-shared 256 B units ≥ 1 KiB apart, never 512 B apart, never packed

## Synchronisation, clusters, multi-GPU, clocks and GB202

- T37 [clusters](clusters.md) (B200, B300 for fence lowering; B200 for handoff costs): Hand DSMEM data over with st.async into the receiver's mbarrier; keep cluster fences off the per-handoff path
- T38 [clusters](clusters.md) (B200; the no-YIELD option needs SASS): Wait and poll with the whole converged warp; keep atomics on one lane
- T39 [clusters](clusters.md) (B200, 2-CTA clusters): Split big DSMEM tiles over per-warp mbarriers; push with bulk copies on an SM that also streams to global
- T40 [ordering-and-atomics](ordering-and-atomics.md) (B200, B300, GB202 for init; needs SASS): Wait on the mbarrier init's read scoreboard; never split a warp's arrivals over barriers
- T41 [multi-gpu](multi-gpu.md) (B200 and B300; the expert option needs hand-written SASS and is outside the PTX memory model): Break the ptxas and L2 poll-loop traps; as an expert option, replace the consumer's acquire with strong loads
- T42 [placement](placement.md) (B200 and B300, measured on B300 and one B200 pair): Home each flag on its poller's L2 side; write a two-sided flag into a far-homed line as a full 32-byte sector
- T43 [ordering-and-atomics](ordering-and-atomics.md) (B200, B300): Lay out contended counters by dispatch index: eight u32 per sector, one group per index
- T44 [ordering-and-atomics](ordering-and-atomics.md) (B200, B300): Accumulate a contended total in fixed-point integers; never let a float atomic become a CAS loop
- T45 [placement](placement.md) (B200 and B300, one CTA per SM): Size persistent cluster grids to the scheduler's fixed domains; use a cluster only for DSMEM or multicast
- T46 [multi-gpu](multi-gpu.md) (B200 pair on NVSwitch): Hand data between GPUs in fence-free LL words, a 4-byte epoch in every 8-byte word loaded as .v2.b64
- T47 [clocks](clocks.md) (B200, B300, GB202): Back off with nanosleep requests of 2^k - 1 ns, capped at 32767 ns
- T48 [clocks](clocks.md) (B200, B300): Under a power cap the SM and L2 clocks separate: budget L2-bound work in L2 cycles or ns, tune in the sustained state
- T49 [chips](chips.md) (GB202 only): On GB202, spell TMA .shared::cta, give each writer its own SM pair, pull DSMEM

## Where the next trick hides

Six patterns behind the tricks. Each says where to measure, not what you will find.

- **Tool model vs silicon.** ptxas and KernelScope space code from conservative or mined tables: R2UR → MMA modeled at 13 to 32 cy where an R2UR needed 6 for D's address [E0590, E0640] and 7 for the B descriptor's high word [E0640] (T17), a same-accumulator HMMA pair padded to 20 cy where 15 suffice (T16), and a table mined from compiled code cannot see the stale band below 4 cy [E0053, E0056]. Measure the edge on the chip before lowering it.
- **Encodings nobody emits.** Fields that decode, run and change results with no compiler setting them: idesc bit 31 for K=96 on B300 (T13), the 96-B swizzle bit (T32), format code 0 for int4 (T23). Try one with a `.word` row. Only a run shows it legal, and a field one chip ignores silently changes results on another.
- **The unit that is really shared.** SMSP register read ports (T11), the SMSP's XU and B300's one fp64 unit per SM (T2), TPC instruction fetch [U: KernelBox], the GB202 SM-pair write port (T49), the TMA engine's cycle per 128-B row piece (T25), the atomic unit that address bits select (T43), the L2 slice the hash selects (T36). Find which unit an op occupies (a 1:1 mix with one op of each pipe shows it, as E0524 did [E0524]), then move work between units, warps or SMs.
- **Placement is a free variable.** Line home, buffer die, a CTA's SM and a role's warp slot are choices. KernelBox measures them with `page_side` and `sm_side` and sets them with `place` and `exec_side` [U: KernelBox] (T2, T33, T34, T42).
- **Exact safety rules delete caution.** Knowing which operands are read late (T24, T40), which scoreboard covers which result (T9) and which arrive orders which store (T37) lets you drop waits, fences and acquires a careful compiler keeps, and exposes unsafe defaults such as CUTLASS's default remote arrive (T37).
- **The chips invert each other's recipes.** fp64 is fast and stall-spaced on B200 but slow and scoreboarded on B300 (T9, T10). Multicast pays for 2 receivers on B200 and B300 (T30) but is a driver call on GB202. DSMEM probably wants a push on B200 and a pull on GB202 (T37, T49) [U: inference]. Derive each design from the chip's own facts.

## Hypotheses nobody has measured

One cheap experiment each, not recommendations:

1. **Decode from L2, not DRAM.** All 148 SMs reading L2-resident data in one synchronised window moved 20.1-21.6 TB/s on B200 [E0589, E0635, E0649] vs 7.33-7.38 TB/s for plain loads of a 1 GiB DRAM stream [E0348]. Home-side reading keeps most of a 118 MiB set in L2 (T33), so an MoE layer whose active experts fit it might run at the L2 rate [U: inference]. E0635 measured only residency and bandwidth for such a set (placed 6,484-6,581 vs die-blind 5,522-5,546 GB/s at 5 CTAs/SM), with no expert routing [E0635]. Time one routed expert set against an unplaced one in one dispatch.
2. **SHARP crossovers beyond 2 GPUs, collectives beyond S = 32.** On two B200s direct P2P AllReduce beats one-shot NVLS multimem at every size from 4 KiB to 32 MiB [E0623], and T46's Z_HYBRID was compared only with other P2P protocols up to S = 32 [E0629]. NVLS and SHARP fan-in crossovers on 4 or 8 GPUs, T46's P5A read beyond S = 32, multimem beside 256-bit LDG.sys and adaptive backoff across GPUs are unmeasured ([multi-gpu](multi-gpu.md)).
3. **A whole B300 decode loop.** T22 and T23 (K=96 for int4) were measured alone on B300 [E0638], a 2-way synced TMA prefetch ring (T35) only on B200 [E0635], and a 74/74 B200's supplemental SMs as prefetch helpers saved 0.15-0.88 % in T45's GEMM, counted as about zero [E0644]. No multi-layer decode with weight streaming has been timed end to end.
4. **Rubin hardware timings.** sm_107a has only compiler and disassembler metadata, so its SASS latencies, tcgen05 rules and L2 topology are unmeasured on silicon ([chips](chips.md)).

When one pays, record it as a measurement and add it to uarch-wiki first.
