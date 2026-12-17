---
updated: 2026-12-17
sources: uarch-wiki
---
# agent-wiki/uarch: Blackwell SASS facts for kernel agents (B200, B300, GB202)

Dense view of [uarch-wiki](../../uarch-wiki/README.md), condensed to about a fifth of its words for agents that design and tune kernels. It holds no facts of its own, and uarch-wiki wins on any conflict. Load only the pages your task needs.

Each page condenses the uarch-wiki page of the same name, and its Tricks section holds the ninja tricks whose facts it owns, under their uarch-wiki numbers as T<n>. For the evidence or the full conditions behind a line, read the uarch-wiki page of the same name.

## Legend

- Chips: B200 = sm_100a, B300 = sm_103a, GB202 = RTX PRO 6000 (sm_120a). A chip prefix scopes a bullet, and a bullet with no prefix holds on every chip its page heading names.
- !! = hazard: a wrong result, a hang or a fault with no error from the tools.
- [E####] and [R####] name records of a private archive of experiments, and the [R####] records ran on a B300. Only E0590 and E0591 are included here, in trimmed form, in [measured/uarch-wiki-raw](../../measured/uarch-wiki-raw/README.md). A chip after a tag, as in [E0590 B300], names the run's chip. An erratum overrides its record.
- [U], [U: inference], [U: KernelBox], [U: our tools] and [U: PTX ISA] = no record measured it, so treat it as a hypothesis.
- cy = SM cycles, cy/op = issue interval, B/cy = bytes per cycle per SM unless marked chip-wide, KiB and MiB are binary.
- → = so or gives, ~ = about, vs = against.
- More: ends a section and links the uarch-wiki section that holds what the page cut, such as rare forms, full tables and the evidence.

## Load by task

| task | load |
|---|---|
| tcgen05 GEMM or attention (B200, B300) | [tensor-cores](tensor-cores.md), [tcgen05-isa](tcgen05-isa.md), [tma](tma.md), [ordering-and-atomics](ordering-and-atomics.md) |
| decode GEMV or other memory-bound kernel | [memory-hierarchy](memory-hierarchy.md), [tma](tma.md), [placement](placement.md) |
| TMA pipeline | [tma](tma.md), [ordering-and-atomics](ordering-and-atomics.md), [clusters](clusters.md) |
| hand-scheduling SASS | [issue-and-stalls](issue-and-stalls.md), [pipes-and-rates](pipes-and-rates.md), [legality](legality.md), [known-wrong](known-wrong.md) |
| fp64 code | [pipes-and-rates](pipes-and-rates.md), [issue-and-stalls](issue-and-stalls.md), [chips](chips.md) |
| cross-SM handoff, atomics | [ordering-and-atomics](ordering-and-atomics.md), [clusters](clusters.md), [memory-hierarchy](memory-hierarchy.md) |
| cross-GPU handoff | [multi-gpu](multi-gpu.md), [ordering-and-atomics](ordering-and-atomics.md), [clocks](clocks.md) |
| persistent kernels, grid sizing | [clusters](clusters.md), [placement](placement.md), [ordering-and-atomics](ordering-and-atomics.md) |
| measuring a microbenchmark | [methodology](methodology.md), [clocks](clocks.md), [known-wrong](known-wrong.md) |
| RTX PRO 6000 work | [chips](chips.md), [tensor-cores](tensor-cores.md), [memory-hierarchy](memory-hierarchy.md), [tma](tma.md) |
| tricks (index of 49) | [ninja-tricks](ninja-tricks.md) |

## Rules that matter most

1. Grid = device SM count in whole waves: B200, B300 148 SMs, GB202 188; sizing B300 for 160 adds a straggler wave [E0412, E0436].
2. Find the binding limit: B200 dense bf16 tcgen05 ~300 FLOP per DRAM byte, warp mma.sync ~76 [E0590, E0534, E0348]; a bf16 decode GEMV needs ~300 batch rows, at tensor peak, before DRAM stops binding.
3. tcgen05 dense peak 256 x K MAC/SM/cy at M128 N256, same cy per instruction across kinds bar a few block-scaled cases; needs wide N, B200 bf16 SS overtakes the warp path by N24 [E0590, E0544].
4. GB202: warp mma.sync only, 512 MAC/SM/cy f16/bf16, 1024 e4m3, 2048 block-scaled fp4, at 2 warps per SMSP [E0605]; fp6 also 1024, edition not recorded [E0639].
5. B200 DRAM read 7.33-7.38 TB/s (256-bit loads, 1 GiB) [E0348]; random loads over far more than 64 GiB are bound by L2 TLB misses, 36.4 G loads/s over 64 GiB vs 7.9 over 170 GiB on B200, sequential reads unaffected → [TLB](../../uarch-wiki/memory-hierarchy.md#tlb) [E0656]; tensor loads run 6.2-6.3 % below NVML [E0599] → measure the clock in-kernel.
6. Count loads between waits in SASS; a 16-B loop in bursts of 4 loads per thread needs ~32 warps/SM for 98 % of B200's plateau [E0416].
7. B200, B300 TMA from L2: 124.8-126.8 B/cy per SM only with whole 128-B box rows on 128-B lines, shared row start = global mod 32 B, and as a guideline for 2D rings ≤~24 ops queued per SM [E0585]; GB202 TMA tops out at 32 B/cy per SM [E0601, E0602].
8. L2 writes ≤32 B/cy per SM, STG and TMA stores shared [E0462]; GB202 ~32 B/cy per aligned SM pair [E0602, E0603].
9. Narrowest sync scope: back-to-back `.gpu`, `.cluster` fences ~266-271 cy vs 6-14 at `.cta` on B200, B300 [E0404]; any `.gpu`, `.cluster`, `.sys` acquire or full fence invalidates all L1.
10. Check outputs against a reference and count target SASS instructions [E0388, E0424]; compare variants in one KernelBox call [E0423, E0523].

## Traps that hang or corrupt

- !! tcgen05: an illegal shape faults 715; some MN-major layouts add exactly 0 to D; an alloc that cannot fit spins forever, and no second CTA shares the SM until `tcgen05.relinquish_alloc_permit`.
- !! `tcgen05.commit` = one arrival per executing lane [E0598]; a `cta_group::2` commit without `.multicast` never reaches the peer's barrier [E0591].
- !! B300: ptxas 13.3 rejects `kind::i8`, a hand-made int8 MMA word faults 715; B200 ignores the K = 96 bit → K = 64, no fault [E0590, E0591].
- !! TMA: tensor smem not 128-B aligned → fault; swizzle XORs absolute smem bits → align tiles to the period; expect_tx from the map's copy-bytes field never completes when the element stride does not divide the box; 1D bulk sizes not a multiple of 16 B hang and sizes ≥2^20 B are silently truncated; tensor stores write the last 16-B chunk whole, past the edge [E0581, E0583].
- !! Hand SASS: stores, `mbarrier.init`, TMA read sources late → wait on their read scoreboard before reuse; with no-yield set an armer needs stall ≥2 or one instruction before its waiter; keep a store's arming stall at 2 (≥4 under store-queue saturation stored another register's value) [E0081].
- !! Two commits to one count-1 barrier before its wait → the first phase's parity wait hangs [E0591]. A soft barrier waiting for more blocks than are resident deadlocks → assert occupancy [U].
- !! Short spacing reads stale: ALU/FMA 4 cy same side, 5 across; ISETP → `@P` 13; XU, and fp64 on B300 and GB202, always wait; B200 fp64 ≥8 cy; B200, B300 HMMA accumulator 15 cy [E0558, R0005, E0338, E0594, E0534].
- !! Declared N registers → only R0 to R(N-3); an encoding that passes nvdisasm can fault on one chip [E0300, E0596].
- !! L1 is not coherent across SMs: a relaxed soft grid barrier read all 1024 words stale [E0405]; never `ld.shared` a live mbarrier [E0584].

## Pages

[chips](chips.md), [clocks](clocks.md), [clusters](clusters.md), [issue-and-stalls](issue-and-stalls.md), [known-wrong](known-wrong.md), [legality](legality.md), [memory-hierarchy](memory-hierarchy.md), [methodology](methodology.md), [multi-gpu](multi-gpu.md), [ninja-tricks](ninja-tricks.md), [ordering-and-atomics](ordering-and-atomics.md), [pipes-and-rates](pipes-and-rates.md), [placement](placement.md), [tcgen05-isa](tcgen05-isa.md), [tensor-cores](tensor-cores.md), [tma](tma.md).
