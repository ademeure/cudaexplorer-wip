---
updated: 2026-12-17
---
# Start here

This is the shortest path from "I need a fast kernel on B200, B300 or RTX PRO 6000" to the
measured facts that decide how fast it can be. It gives ten rules, the traps that hang or corrupt a
kernel, and where to read next. Read it in full before you design a kernel.

## Reading notes

- **Three chips.** B200 (sm_100a) is the reference part and most numbers were measured on it. B300
  (sm_103a) is the same SM with a short list of changes, including slow fp64 and int8, a faster
  MUFU.EX2, K = 96 FP4 MMAs, a 96-B swizzle for the tensor memory accelerator (TMA) and different
  clocks. The RTX PRO 6000 (sm_120a, GB202) is a different SM: no tcgen05, 48 warp slots [E0412,
  E0452], half the shuffle rate, slow fp64, GDDR7. [chips](chips.md) lists the differences. A number given for one chip is unknown on the others
  unless the page says otherwise.
- **Tags.** `[E0594]` is a sealed record, `[R0015]` a sealed B300 record,
  and `[U]` a statement not measured here. A tag may name the chip it applies to.
  [README](README.md) explains the trust rules.
- **Terms.** An SMSP is one of the SM's four scheduler partitions. TMEM is the per-SM tensor memory
  for tcgen05 accumulators, and SS means tcgen05 reads A from shared memory, while TS reads it from
  TMEM. XU is the SM's pipe for transcendentals and bit operations, such as MUFU and POPC
  ([pipes-and-rates](pipes-and-rates.md)). A MAC is one multiply-accumulate, and M, N and K are the
  tile dimensions of an MMA. KernelBox is the remote GPU service that ran the measurements.
  [README](README.md) has the full glossary.

## The ten rules that matter most

1. **Size grids from the device's SM count, in whole waves.** B200 and B300 have 148 SMs and the
   RTX PRO 6000 has 188 [E0412]. Some catalogs list B300 as 160; the boards tested have 148, and a
   grid sized for 160 leaves a straggler second wave that cost 10-15 % of DRAM bandwidth in one
   stream [E0436, E0348]. Equal CTAs finish in wave-sized steps: on B200 a 297-CTA grid of 20 us
   CTAs at 2 CTAs per SM takes 40.22 us against 20.16 us for 296 CTAs [E0418].
2. **Find the binding limit before optimising.** At E0599's tensor-load clock with uniform 1.0
   operand fills, B200's dense bf16
   tcgen05 peak is about 300 floating-point operations (FLOP) for every byte DRAM can deliver,
   computed here from 2.23 PFLOP/s (4096 MACs per SM per cycle [E0590] on 148 SMs at 1.843 GHz
   [E0599]) against 7.38 TB/s, the top of B200's 7.33-7.38 TB/s read rate with 256-bit loads
   [E0348, E0354]. Below that ratio DRAM sets the ceiling, not the tensor pipe. The warp-level
   mma.sync path stops being DRAM-bound at about 76 FLOP per byte, from 1024 MACs per SM per cycle
   at the same clock [E0534]. A decode GEMV with bf16 weights does 1 FLOP per weight byte per batch
   row, so it needs roughly 300 batch rows before DRAM stops being the limit, and only then if it
   reaches the tensor peak. Below that, work on bytes in flight, not on MMA shapes.
3. **On B200 and B300, use tcgen05.** Its dense peak is 256 x K MACs per SM per cycle at M128 N256,
   where K is the depth one MMA covers: 16 for bf16, 32 for fp8, 64 for fp4 (mxf4 and nvf4). That is
   4096, 8192 and 16,384 MACs per SM per cycle, and for bf16 it is four times the warp mma.sync path
   [E0590, E0534]. Apart from a few block-scaled cases, every data kind costs the same cycles per
   instruction, so a narrower format buys exactly its K ratio [E0544, E0590]. On B300, fp4 MMAs with
   K = 96 raise the fp4 peak to 24,576 MACs per SM per cycle with A in TMEM and 21,845 in plain SS
   [E0590 B300, E0591 B300]. tcgen05's lead over the warp path needs a wide enough N. On B200 with A and B both in
   shared memory, bf16 tcgen05 gives 840 MACs per SM per cycle at M128 N16 and 712 at M64 N16, below
   the warp path's 1024, and overtakes it by N24. fp8 and NVFP4 already exceed 1024 at N16, and with A
   held in TMEM tcgen05 wins at N16 too [E0590, E0544]. [tensor-cores](tensor-cores.md) has the cost
   model.
4. **On RTX PRO 6000, the warp mma.sync path is the only tensor path.** Each of the seven forms
   measured issues one instruction per SMSP about every 16 cycles once two warps share an SMSP, which
   gives 512 MACs per SM per cycle for f16 and bf16, 1024 for e4m3 and unscaled e2m1, 1020 for int8
   and 2048 for block-scaled fp4 [E0605]. One warp per SMSP running 4 independent accumulator chains
   reached only about 95 % of that rate, and the int8 form takes about one extra cycle per
   warp-iteration at 2 to 8 warps per SMSP, as every form does at 12. Neither cause has been
   explained [E0605]. A single warp issuing independent HMMAs with no accumulator input (C = RZ)
   reached the 16-cycle interval [E0604].
5. **Aim for measured ceilings, and match their conditions.** B200 reads DRAM at 7.33-7.38 TB/s
   with 256-bit loads in a 1 GiB stream and 7.20-7.27 TB/s with 16-byte loads; writes reach
   6.20-6.36 TB/s and copies 6.06-6.11 TB/s [E0348, E0354]. B300 reads at 7.10-7.27 TB/s over all
   cells on its two boards (7.15-7.22 with 256-bit loads), and 7.17-7.27 in the matched pair whose
   B200 control passed, 0.5-2.5 % below its partner [E0348, E0597]. The RTX PRO 6000 reads at
   1538 GB/s [E0463]. Random loads spread over far more than 64 GiB are limited by L2 TLB misses: on
   B200, whole-chip random 8-byte loads ran at 36.4 G loads/s over 64 GiB and 7.9 over 170 GiB,
   while sequential reads were unaffected ([memory-hierarchy](memory-hierarchy.md#tlb)) [E0656].
   Under 10 s synthetic tcgen05 and HMMA loads on uniform data, B200 ran at
   1.843-1.844 GHz on one board and B300 at 1.9047 GHz, 6.2-6.3 % below their NVML clocks [E0599],
   and B300's bf16 level matched on two more boards [E0591]. A dense bf16 GEMM burst drove B200 into
   its 1000 W power cap, and kernels under the cap measured 1016-1368 MHz in-kernel [E0588, E0589].
   Treat the PFLOP/s figures as upper bounds and measure the clock inside your own kernel.
6. **Keep enough bytes in flight, and check that ptxas kept them.** A B200 stream reached
   its ceiling at 740 CTAs with 32 KB of loads per CTA in the source, about 24 MB across the chip,
   about 8x what Little's law predicts from idle DRAM latency [E0349]. About 2x of that is queueing, and a
   Little's-law check found about 8 KB effectively in flight per CTA, a quarter of the source's
   32 KB; the bytes in flight near peak were not measured [E0349]. A 16-byte streaming loop that
   ptxas unrolled into bursts of four independent loads per thread needed about 32 resident warps
   per SM to reach 98 % of B200's DRAM plateau, and 8 warps per SM reached 52 % [E0416]. In CUDA C
   ptxas regroups loads, so count the loads between waits in the SASS, or hold the bytes in a
   `cp.async` or TMA ring in shared memory.
7. **Move tiles into shared memory with TMA, and shape them for it.** From L2, one SM pulls
   124.8-126.8 bytes per cycle into shared memory through TMA, but only when each box row is a whole number of
   128-byte lines starting on a 128-byte line in global memory, the shared row start agrees with
   the global one modulo 32 B, and, as a guideline for 2D rings, no more than about 24 ops are
   queued per SM [E0585]. In E0585's bandwidth-grid kernel, whose producer loop takes 228 cycles per
   copy, 32 queued 1D 4-KiB copies still ran at the engine ceiling on B200, and on B300 the same cell
   partly collapsed to 109-115 bytes per cycle [E0587]. In E0585's 1D ring kernel the same 32
   copies already collapsed on B200 [E0585], so the onset depends on the kernel. Rows that are not a whole
   number of 128-byte lines are cut at 128-byte lines, and each piece costs one cycle for each part it
   has, where the parts are an unaligned head up to the next 32-byte boundary, a 32-byte-aligned body
   and an unaligned tail. So an aligned 160-byte row takes 2 cycles, and an aligned 48-byte row also
   takes 2, one for its 32-byte body and one for its 16-byte tail [E0585]. A producer thread keeps the
   engine's 128 bytes per cycle busy only when each copy holds at least 128 B times the loop's cycles,
   about 11-29 KB for the measured loops (issue plus barrier wait, 86-228 cycles per copy) [E0584,
   E0585]. The RTX PRO 6000's TMA tops out at 32 bytes per cycle per SM [E0601, E0602].
8. **Each SM writes to L2 at no more than 32 bytes per cycle,** and STG and TMA stores share that
   limit [E0462]. When the whole chip writes, a chip ceiling binds first. On B200 the per-SM rate
   holds 32 bytes per cycle up to at least 37 writing SMs, falls to about 30 at 74, and to about 26
   bytes per cycle (7.55 TB/s by the `%globaltimer` span) with all 148 SMs, though other instruments
   read the chip ceiling differently and the readings are not reconciled [E0462]. On RTX PRO 6000 the
   two SMs of each aligned pair share about 32 bytes per cycle of writes, and the chip ceiling is about
   3.93 TB/s [E0602, E0603, E0462].
9. **Synchronise at the narrowest scope that works.** Every `.gpu`, `.cluster` or `.sys` acquire
   or full fence invalidates the whole L1. Timed back to back, a `fence.sc` or `fence.acq_rel` at
   `.gpu` or `.cluster` scope costs about 266-271 cycles on B200 and B300 and 260-298 on RTX PRO
   6000, with or without a shared-memory store before each fence, against 6-14 cycles at `.cta`
   scope [E0404]. On single-GPU Modal B200s and B300s a `.sys` fence costs about 3.0-3.3 thousand
   cycles from one SM, and once 24 or more SMs fence it costs 7632-7646 cycles on B200 and 8750-8947
   on B300 [E0471]. On the two-B200 NVSwitch box the plateau already holds at 8 SMs, 7178-7550
   cycles at 8 to 64 SMs and 5869-6125 at 148 [U: re-analysis of E0624]. A release's
   `MEMBAR.ALL.GPU` reads 179-206 cycles from a clean state, and its `ERRBAR` and `CGAERRBAR` retire
   about 86 cycles later, which a following `BSSY` or arrive waits for but a clock read does not.
   After an `STG`, an `ld.global` with L1 cold, an `ld.global.cg` or a bulk copy since the last
   GPU-scope fence, even one that finished long before, that `MEMBAR` costs 330-697 cycles in a lone
   cluster and 293-749 per SM in a full-chip launch, and L1-hit loads, tensor TMA and multicast loads
   are untested [E0607 B200]. Refilling L1 afterwards costs
   about 15,500 cycles for a dependent chase over 16 KB on B200, but about 1.2 thousand when a whole
   warp re-touches the set [E0404, E0409]. [ordering-and-atomics](ordering-and-atomics.md) gives
   each fence's lowering and cost. To hand data to another CTA of a cluster, use
   `st.async` or a `red.async` flag, for which ptxas emits no fence; the release semantics are
   stated for `red.async` only [U]. Use one mbarrier per pipeline stage with a phase bit, and wait
   with a `try_wait.parity` loop [E0403, E0551, E0584].
10. **Never trust a timing you have not checked.** Check every output against a reference, and count
    the target instructions in the SASS, because ptxas can hoist work with loop-invariant operands
    out of a timed loop or fold values it can compute while the output still checks [E0388, E0424].
    Compare variants only inside one KernelBox call [E0423, E0523]. [methodology](methodology.md)
    explains why each rule exists.

## Traps that hang or silently corrupt

These are alphabetical by area; each page has the full list with conditions.

- **Tensor.** An illegal tcgen05 shape faults at run time with error 715, because nothing checks the
  instruction descriptor at compile time. Some MN-major (transposed) layouts silently contribute
  exactly 0 to D with no fault. A `tcgen05.alloc` that cannot fit spins forever instead of
  faulting, and in a kernel that uses `tcgen05.alloc` no second CTA ever shares the SM unless the
  first calls `tcgen05.relinquish_alloc_permit`. `tcgen05.commit` is not warp-collective: each lane
  that executes it is one arrival, so an elected commit gives 1 and an unguarded whole-warp commit
  gives 32 [E0598]. Two commits to one count-1 barrier before its wait complete two phases, so a wait
  on the first phase's parity hangs, and a `cta_group::2` commit without `.multicast` arrives only
  on the issuing CTA's barrier, so the peer waits forever [E0591]. On B300, fp4 MMAs with K = 96
  exist, and with A in TMEM they reached 23,567 MACs per SM per cycle against a 24,576 peak [E0590,
  E0638]. For int8, ptxas 13.3 rejects `kind::i8` and a hand-edited int8 MMA word faults with 715
  [E0038, E0590, E0591], so run int8 as widened `kind::f16`, trick 22 in
  [ninja-tricks](ninja-tricks.md) [E0638]. On B200 the K = 96 descriptor bit is ignored,
  so the same MMA computes K = 64 with no fault [E0590]. [tensor-cores](tensor-cores.md) and
  [tcgen05-isa](tcgen05-isa.md) have the tables.
- **TMA.** A tensor-mode TMA needs its shared address aligned to 128 B or it faults. The swizzle
  XORs absolute shared-address bits, so align swizzled tiles to the swizzle period. When an element
  stride does not divide the box, the tensor map's copy-bytes field rounds down while the hardware
  rounds up, so a barrier armed from that field never completes. A 1D bulk copy drops the low 4 bits
  of its size from the copy and from the barrier credit, so `expect_tx` with a size that is not a
  multiple of 16 B hangs, and sizes of 2^20 B or more are silently truncated [E0583]. Keep sizes
  multiples of 16 B and below 2^20 B. Tensor stores bind dimension 0 only per 16-byte
  chunk, so the last partial chunk of a row is written whole, past the tensor's edge [E0581, E0583].
  [tma](tma.md) has the rest.
- **Hand-written SASS.** Stores, `mbarrier.init` and TMA instructions read some source registers
  late; wait on their read scoreboard before overwriting those registers. With the no-yield bit set,
  an instruction that arms a scoreboard needs a stall of at least 2, or any instruction in between,
  before a waiter, or the wait binds to the previous generation. For a store armed on its read
  scoreboard, keep that arming stall at 2 and pad with other instructions, because under store-queue
  saturation an arming stall of 4 or more made the store write another register's value [E0081].
  Spacing a dependency too short reads a stale value with no fault. Give a fixed-latency ALU or FMA
  result 4 cycles before a consumer on the same side and 5 before one on the other side, and never
  rely on a read at exactly 4 across the sides [E0558]. Give an ISETP result 13 cycles before an `@P`
  guard reads it, because the guard reads the old predicate at 12 [E0437, R0005]. Always wait an XU
  result on its write scoreboard [E0338, E0441], wait every fp64 result on B300 and RTX PRO 6000,
  and space a B200 fp64 consumer by at least 8 cycles [E0594]. On B200 and B300 leave 15 cycles
  before an HMMA rereads its own accumulator [E0534, E0392, R0008]. A hand-edited cubin that declares
  N registers may use only R0 to R(N-3), and R(N-2) and R(N-1) fault at run time. An encoding that passes nvdisasm can
  still fault with error 715 on one chip and not another, so run every hand-edited encoding on its
  target chip [E0026, E0300, E0086, E0596, E0584].
  [issue-and-stalls](issue-and-stalls.md), [pipes-and-rates](pipes-and-rates.md),
  [tensor-cores](tensor-cores.md) and [legality](legality.md) have the rules.
- **Synchronisation.** L1 is not coherent across SMs inside a kernel: a soft grid barrier built only
  from relaxed operations read 1024 of 1024 words stale on all three chips [E0405]. Never read a live
  mbarrier with `ld.shared`; on B200 the barrier unit caches recent barrier lines write-back, so
  shared memory holds a stale word [E0584]. A persistent kernel whose soft barrier waits for more
  blocks than are resident deadlocks, so assert the occupancy before launch [U].
  [ordering-and-atomics](ordering-and-atomics.md) and [clusters](clusters.md) have the rules.

## Where to go next

| you are working on | read |
|---|---|
| a GEMM or attention kernel on B200 or B300 | [tensor-cores](tensor-cores.md), [tcgen05-isa](tcgen05-isa.md), [tma](tma.md) |
| any kernel on RTX PRO 6000 | [chips](chips.md), [tensor-cores](tensor-cores.md) |
| a memory-bound kernel | [memory-hierarchy](memory-hierarchy.md), [tma](tma.md) |
| synchronisation, clusters or persistent kernels | [ordering-and-atomics](ordering-and-atomics.md), [clusters](clusters.md) |
| grid sizing and placement | [placement](placement.md) |
| hand-written or inline SASS | [issue-and-stalls](issue-and-stalls.md), [pipes-and-rates](pipes-and-rates.md), [legality](legality.md) |
| timing a kernel | [methodology](methodology.md), [clocks](clocks.md) |
| two GPUs | [multi-gpu](multi-gpu.md) |
| a retired value you remember | [known-wrong](known-wrong.md) |
| advanced tricks, many only possible in hand-written SASS | [ninja-tricks](ninja-tricks.md) |

## Not known

- Whether a number measured on one chip or board transfers to another. It is unknown unless the page
  says so.
- The chip-wide DRAM write ceiling on B200, where the instruments disagree [E0462].
- The bytes in flight near B200's DRAM ceiling, which were not measured [E0349].
- What made E0513's contiguous-page arm faster than its alternate-page arms on a B200 L2-resident
  1 MiB stream of 16-byte `.cg` loads, 81.4 against 45.6 bytes per cycle per SM. The arms differed
  in both their address code and their address set, and the arms said to add six more instructions
  ran the same instructions with a different runtime mask, so no arm isolated address arithmetic.
  In an earlier build of the same kernel the contiguous set read 53.1 to 53.7 and two alternate-page
  sets 62.4 to 63.3, so the compiled code moves the rate by up to 1.5 times with the address set
  fixed [E0513, E0514].
- How the SM clock and the L2 clock behave over minutes and under a power cap, what selects the
  L2 clock's mode [E0588, E0599], and why B300's HMMA rate dipped chip-wide by 8.6 % and 10.5 % for
  about 100 ms while its SM clock rose from 1905 to about 1920 MHz, in both runs of a 500 ms arm
  [E0605 B300].
- The RTX PRO 6000's occupancy register law [E0452], shared-memory bandwidth and L2 partition
  count, and its fp6 and int4 mma.sync rates on the Server Edition.
- B200's chip-wide TMA rate from DRAM, and the bytes in flight an end-to-end GEMM or attention
  kernel needs.
- Rubin (sm_107a) timing: only compiler and disassembler output exists.
