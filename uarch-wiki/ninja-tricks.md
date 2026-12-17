---
updated: 2026-12-17
---
# Ninja tricks

This page collects advanced tricks for B200, B300 and RTX PRO 6000 kernels that are unlikely to come
from the documentation or from the compiler. Most combine two or more measured facts from the other
pages, and many need hand-written SASS, because ptxas never emits the control words, register
layouts or descriptor fields they depend on. A few are ideas that no record has tested, and they
say so. The last section, [where to look for the next trick](#where-to-look-for-the-next-trick),
distils the patterns behind them and lists experiments that might turn up more.

The page assumes you have read [start-here](start-here.md) and the two guides every agent gets,
KernelBox's `kbox_help('sass')` and `kbox_help('b200')`, and it does not repeat them. A trick keeps
the tags of the facts it rests on and links the page that owns them, so read the owner page before
you build on a number. "Needs hand-written SASS" means a `__sass__` block or a text edit of the
compiled kernel, which the toolkit below describes.

## How sure each claim is

- A number with an [E####] or [R####] tag was measured, usually in a microbenchmark on one or two
  boards and often with one warp or one SM. A microbenchmark gain is not a kernel gain, and each
  trick says when no kernel was measured.
- [U: inference] marks reasoning from measured facts that no record tested. [U: KernelBox] and
  [U: our tools] mark a fact that comes from the lab's tools or their documentation rather than from
  a sealed record.
- "Idea to validate" marks a route that no record has run at all.
- A trick holds on the chips it names. A result measured on B200 alone is a hypothesis on B300 and
  RTX PRO 6000 until a run there says otherwise, and control words never port between chips.

## Using a trick safely

- Check every output against a reference before you trust a time, and count the instructions you
  expect in the SASS, because ptxas can fold, hoist or delete work
  ([methodology](methodology.md)).
- Compare the trick with its baseline inside one dispatch, with `bench_pair` or
  `run {compare: true}`, because separate runs can land on different boards [U: KernelBox].
- A too-short stall gives a fast and wrong kernel with no fault. When a trick lowers a spacing,
  value-check it with inputs that differ at every generation, as [methodology](methodology.md)
  explains.

## The toolkit

These are the levers of the lab's tools that the tricks use. The tool guides give the full syntax,
in KernelScope's `inline_sass` guide topic and KernelBox's `kbox_help('sass_edit')`.

| lever | what it gives you | where it lives |
|---|---|---|
| a control span such as `{S5 Y W1 R- B2}` | the stall, yield bit, scoreboards and waits you choose, shipped as written | a `__sass__` row, or `sass_textedit` with `ctrl: {mode: "pins"}` |
| `sched(exact)` and `force` | a spacing below the scheduler's floor, for an edge silicon was measured to allow | `__sass__` options |
| a `.word` row | a raw 128-bit instruction word, for a form the assembler refuses or a field ptxas never sets | `__sass__` with `arch(...)` and `sched(exact)` |
| virtual registers `E0`, `O0`, `D0`, `Q0`, `UV0` and `UD0` | an even or odd register for bank layout, an aligned pair or quad, and a uniform register or 64-bit uniform pair up to UR79 | `sass_textedit` |
| `sass_reschedule` | register renaming and list scheduling of a straight-line region, 1.21x over ptxas on an allocation-bound fp64 body | KernelBox [U: KernelBox] |
| `page_side`, `side_hash` and `sm_side` | the L2 side of any address of a buffer, and the side of every SM, measured on the run's own memory | KernelBox output fills |
| `place` and `exec_side` | a buffer placed wholly in one die's memory, and a kernel run on one die's SMs | KernelBox run options |
| `cycles(t)`, `__clk__` and a CS2R stamp | the cycles a region takes | `__sass__` blocks and plain CUDA |

## Contents

- **[Issue, registers and the slow-fp64 chips](#issue-registers-and-the-slow-fp64-chips)**
  - [1. In a packed-FMA loop, move ptxas's IMAD and VIADD rows back to the ALU port](#1-in-a-packed-fma-loop-move-ptxass-imad-and-viadd-rows-back-to-the-alu-port)
  - [2. Spread XU work across the four SMSPs by hardware slot, not by adding warps](#2-spread-xu-work-across-the-four-smsps-by-hardware-slot-not-by-adding-warps)
  - [3. On B300, budget about 24 KB of warm SASS, and treat the 5-6 KB edge as a flat 19 cycles per lap](#3-on-b300-budget-about-24-kb-of-warm-sass-and-treat-the-5-6-kb-edge-as-a-flat-19-cycles-per-lap)
  - [4. Skip a warp-uniform dead block with BRA.U instead of predicating it off](#4-skip-a-warp-uniform-dead-block-with-brau-instead-of-predicating-it-off)
  - [5. Put independent ALU rows right after a BAR.SYNC.DEFER_BLOCKING at stall 5 or less, and never an LDS first](#5-put-independent-alu-rows-right-after-a-barsyncdefer_blocking-at-stall-5-or-less-and-never-an-lds-first)
  - [6. Space a UR address on a vector memory row 8 cycles after UIADD3 and 12 after R2UR, not 6](#6-space-a-ur-address-on-a-vector-memory-row-8-cycles-after-uiadd3-and-12-after-r2ur-not-6)
  - [7. Wait on the expected hits first, and keep a cold DRAM stream in its own warp](#7-wait-on-the-expected-hits-first-and-keep-a-cold-dram-stream-in-its-own-warp)
  - [8. Stamp the phases of a real kernel for free with a CS2R.32 split into an existing stall](#8-stamp-the-phases-of-a-real-kernel-for-free-with-a-cs2r32-split-into-an-existing-stall)
  - [9. On B300, arm one scoreboard on the last op of an fp64 batch](#9-on-b300-arm-one-scoreboard-on-the-last-op-of-an-fp64-batch)
  - [10. On B300, keep DFMA's c operand in a register, and issue DADD and DMUL as register-c DFMA](#10-on-b300-keep-dfmas-c-operand-in-a-register-and-issue-dadd-and-dmul-as-register-c-dfma)
  - [11. Budget register-bank reads per SMSP, give co-SMSP roles disjoint reuse keys, and re-check flags after every edit](#11-budget-register-bank-reads-per-smsp-give-co-smsp-roles-disjoint-reuse-keys-and-re-check-flags-after-every-edit)
- **[Tensor cores](#tensor-cores)**
  - [12. At decode-sized N, issue TS with A in TMEM, and refill A by STTM from producer warps](#12-at-decode-sized-n-issue-ts-with-a-in-tmem-and-refill-a-by-sttm-from-producer-warps)
  - [13. On B300 FP4, set idesc bit 31 for K=96, and hold A in TMEM to reach the new peak](#13-on-b300-fp4-set-idesc-bit-31-for-k96-and-hold-a-in-tmem-to-reach-the-new-peak)
  - [14. Pick tcgen05 N at any multiple of 8, because TS pays N/2 for it and SS at M128 costs the same from N8 to N24](#14-pick-tcgen05-n-at-any-multiple-of-8-because-ts-pays-n2-for-it-and-ss-at-m128-costs-the-same-from-n8-to-n24)
  - [15. Keep at most four 2-cycle math ops beside each HMMA that reads 10 registers](#15-keep-at-most-four-2-cycle-math-ops-beside-each-hmma-that-reads-10-registers)
  - [16. Space the HMMA epilogue by elapsed cycles per chip, and pay the one-warp shortfall in the loop tail](#16-space-the-hmma-epilogue-by-elapsed-cycles-per-chip-and-pay-the-one-warp-shortfall-in-the-loop-tail)
  - [17. Drain or ping-pong queued tcgen05 URs behind a read scoreboard](#17-drain-or-ping-pong-queued-tcgen05-urs-behind-a-read-scoreboard)
  - [18. Preload D for an accumulating TS MMA by STTM or through the SS form, because UTCCP into a TS MMA's D races by lane](#18-preload-d-for-an-accumulating-ts-mma-by-sttm-or-through-the-ss-form-because-utccp-into-a-ts-mmas-d-races-by-lane)
  - [19. Keep tcgen05 issue clean: one MMA warp, no guard-false MMAs, relinquish the alloc permit at once, and read D in the layout the shape writes](#19-keep-tcgen05-issue-clean-one-mma-warp-no-guard-false-mmas-relinquish-the-alloc-permit-at-once-and-read-d-in-the-layout-the-shape-writes)
  - [20. Use cta_group::2 per SM at N32 to N112 and at 64 rows per SM, with replicated operands and no concurrent cta_group::1 work](#20-use-cta_group2-per-sm-at-n32-to-n112-and-at-64-rows-per-sm-with-replicated-operands-and-no-concurrent-cta_group1-work)
  - [21. Pair fp8 activations with fp4 weights in kind::f8f6f4, with the TS e2m1 code in bits [2:6) of each byte](#21-pair-fp8-activations-with-fp4-weights-in-kindf8f6f4-with-the-ts-e2m1-code-in-bits-26-of-each-byte)
  - [22. On B300, run int8 GEMMs as kind::f16 on widened operands, chunked at K = 1024](#22-on-b300-run-int8-gemms-as-kindf16-on-widened-operands-chunked-at-k--1024)
  - [23. Format code 0 in a UTCOMMA.4X idesc reads sign-magnitude int4](#23-format-code-0-in-a-utcomma4x-idesc-reads-sign-magnitude-int4)
- **[TMA, L2 sides and memory](#tma-l2-sides-and-memory)**
  - [24. Rotate four UR operand blocks, each with its own read scoreboard, to issue a TMA copy every 11 cycles from one thread](#24-rotate-four-ur-operand-blocks-each-with-its-own-read-scoreboard-to-issue-a-tma-copy-every-11-cycles-from-one-thread)
  - [25. Copy a box of contiguous narrow rows as one 1-D bulk copy, because the engine charges a cycle per row piece](#25-copy-a-box-of-contiguous-narrow-rows-as-one-1-d-bulk-copy-because-the-engine-charges-a-cycle-per-row-piece)
  - [26. Keep each SM's live tensor maps at 8 or fewer, prefetch the next tile's maps, and issue a missing map last](#26-keep-each-sms-live-tensor-maps-at-8-or-fewer-prefetch-the-next-tiles-maps-and-issue-a-missing-map-last)
  - [27. Hold 48 to 64 KiB of TMA weight stream in flight per SM when the same SM polls a flag](#27-hold-48-to-64-kib-of-tma-weight-stream-in-flight-per-sm-when-the-same-sm-polls-a-flag)
  - [28. In TMA epilogues, never use a partial cp_mask, keep one store in flight, and widen reduction rows](#28-in-tma-epilogues-never-use-a-partial-cp_mask-keep-one-store-in-flight-and-widen-reduction-rows)
  - [29. Arm expect_tx with the full box, out-of-bounds fill included, and never from the map's w16 field](#29-arm-expect_tx-with-the-full-box-out-of-bounds-fill-included-and-never-from-the-maps-w16-field)
  - [30. Use multicast only for 2 receivers where L2 binds, and keep release-cluster arrives off a DSMEM ring](#30-use-multicast-only-for-2-receivers-where-l2-binds-and-keep-release-cluster-arrives-off-a-dsmem-ring)
  - [31. On one SM, TMA and LDG.E.128 share about 126 bytes per cycle, in shares that roughly follow their bytes in flight](#31-on-one-sm-tma-and-ldge128-share-about-126-bytes-per-cycle-in-shares-that-roughly-follow-their-bytes-in-flight)
  - [32. On B300, pack 96-B rows with the hidden 96-B swizzle in descriptor bit w2[22]](#32-on-b300-pack-96-b-rows-with-the-hidden-96-b-swizzle-in-descriptor-bit-w222)
  - [33. Route each 4 KiB granule of a reused working set to SMs on its home L2 side](#33-route-each-4-kib-granule-of-a-reused-working-set-to-sms-on-its-home-l2-side)
  - [34. Home each cross-die handoff line on the consumer's die, write it as whole aligned lines, and pre-touch it](#34-home-each-cross-die-handoff-line-on-the-consumers-die-write-it-as-whole-aligned-lines-and-pre-touch-it)
  - [35. Warm L2 for a far reader with a real read from its side, and keep evict_first off reused TMA data](#35-warm-l2-for-a-far-reader-with-a-real-read-from-its-side-and-keep-evict_first-off-reused-tma-data)
  - [36. Space hot read-shared 256-B units at least 1 KiB apart, never 512 B apart and never packed](#36-space-hot-read-shared-256-b-units-at-least-1-kib-apart-never-512-b-apart-and-never-packed)
- **[Synchronisation, clusters, multi-GPU, clocks and RTX PRO 6000](#synchronisation-clusters-multi-gpu-clocks-and-rtx-pro-6000)**
  - [37. Hand DSMEM data over with st.async into the receiver's mbarrier, and keep cluster fences off the per-handoff path](#37-hand-dsmem-data-over-with-stasync-into-the-receivers-mbarrier-and-keep-cluster-fences-off-the-per-handoff-path)
  - [38. Wait and poll with the whole converged warp, and keep atomics on one lane](#38-wait-and-poll-with-the-whole-converged-warp-and-keep-atomics-on-one-lane)
  - [39. Split big DSMEM tiles over per-warp mbarriers, and push with bulk copies on an SM that also streams to global](#39-split-big-dsmem-tiles-over-per-warp-mbarriers-and-push-with-bulk-copies-on-an-sm-that-also-streams-to-global)
  - [40. Wait on the mbarrier init's read scoreboard, and never split a warp's arrivals over barriers](#40-wait-on-the-mbarrier-inits-read-scoreboard-and-never-split-a-warps-arrivals-over-barriers)
  - [41. Break the poll-loop traps of ptxas and L2, and, as an expert option, replace the consumer's acquire with strong loads](#41-break-the-poll-loop-traps-of-ptxas-and-l2-and-as-an-expert-option-replace-the-consumers-acquire-with-strong-loads)
  - [42. Home each flag on its poller's L2 side, and write a two-sided flag into a far-homed line as a full 32-byte sector](#42-home-each-flag-on-its-pollers-l2-side-and-write-a-two-sided-flag-into-a-far-homed-line-as-a-full-32-byte-sector)
  - [43. Lay out contended atomic counters by dispatch index, eight u32 per 32-byte sector and one group per index](#43-lay-out-contended-atomic-counters-by-dispatch-index-eight-u32-per-32-byte-sector-and-one-group-per-index)
  - [44. Accumulate a contended total in fixed-point integers, and never let a float atomic become a CAS loop](#44-accumulate-a-contended-total-in-fixed-point-integers-and-never-let-a-float-atomic-become-a-cas-loop)
  - [45. Size persistent cluster grids to the scheduler's fixed domains, and use a cluster only for DSMEM or multicast](#45-size-persistent-cluster-grids-to-the-schedulers-fixed-domains-and-use-a-cluster-only-for-dsmem-or-multicast)
  - [46. Hand data between GPUs in fence-free LL words, a 4-byte epoch in every 8-byte word loaded as .v2.b64](#46-hand-data-between-gpus-in-fence-free-ll-words-a-4-byte-epoch-in-every-8-byte-word-loaded-as-v2b64)
  - [47. Back off with nanosleep requests of 2^k - 1 ns, capped at 32767 ns](#47-back-off-with-nanosleep-requests-of-2k---1-ns-capped-at-32767-ns)
  - [48. Under a power cap the SM and L2 clocks separate, so budget L2-bound work in L2 cycles or ns, and tune in the sustained state](#48-under-a-power-cap-the-sm-and-l2-clocks-separate-so-budget-l2-bound-work-in-l2-cycles-or-ns-and-tune-in-the-sustained-state)
  - [49. On RTX PRO 6000, spell TMA as .shared::cta, give each writer its own SM pair, and pull DSMEM](#49-on-rtx-pro-6000-spell-tma-as-sharedcta-give-each-writer-its-own-sm-pair-and-pull-dsmem)
- **[Where to look for the next trick](#where-to-look-for-the-next-trick)**
  - [Hypotheses nobody has measured](#hypotheses-nobody-has-measured)

## Issue, registers and the slow-fp64 chips

### 1. In a packed-FMA loop, move ptxas's IMAD and VIADD rows back to the ALU port

*Measured on B200, an inference on B300. Needs hand-written SASS.*

A packed FP op (FFMA2, HFMA2 or HFMA2.BF16) holds both FMA sub-pipes, so an fmaheavy op serialises beside it [E0524]. The rows that ptxas emits as the ALU load grows, IMAD.MOV.U32 or IMAD.U32 for a MOV and VIADD for an IADD3 [E0576], therefore land where a packed loop has no room. Rewritten as MOV, IADD3, SHF or LEA, they fill the packed op's free gap instead. [pipes-and-rates](pipes-and-rates.md) owns the sub-pipe model.

**How.**

1. Rewrite `IMAD.MOV.U32 Rd, RZ, RZ, Rs` to `MOV Rd, Rs`, `IMAD.SHL.U32` to `SHF.L.U32` or `LEA`, and `VIADD` to `IADD3`, while the ALU rows stay at or below the number of packed ops.
2. Unpack bf16 halves with LOP3, SHF.L.U32 or PRMT, which are free beside FFMA2. f16 data has no ALU route and must keep HADD2.F32, which is fmaheavy-only [E0524].
3. Spend the gap on decode or on address math, not both, because F2FP.BF16.E2M1.UNPACK_B takes 482 cycles beside an FMA-side op but 962 beside LOP3 [E0524].
4. Re-space every consumer that changed side, because a fixed-latency result needs 4 cycles on the same side and 5 across the ALU and FMA sides [E0558].

**Payoff.** Up to about 2x on the mixed segment. A 1:1 mix of 480 instructions takes 961 cycles as HFMA2:IMAD or IMAD:FFMA2 and 483 as FFMA2:LOP3 or HFMA2:LOP3 [E0524]. Whole-kernel gains are not measured.

**Limits.** The model is measured with one warp per SMSP, stall 1 and ops interleaved 1:1 or 1:1:1, and its multi-warp arms are not evaluated [E0524]. IMAD.MOV.U32 being fmaheavy-only is inferred from IMAD [U: inference]. VIADD's fmaheavy port is a B300 NCU label, unverified on B200 [E0572, E0576], so that rewrite is an inference on both chips [U: inference]. The rewrite helps only while the ALU port has headroom.

### 2. Spread XU work across the four SMSPs by hardware slot, not by adding warps

*XU rates measured on B300 and B200, and the slot rule on B200, B300 and GB202.*

XU throughput grows with the number of SMSPs that issue XU work, not with warps, because two warps on one SMSP only split its acceptance [R0045, R0047]. A warp's SMSP is its hardware slot, SR_VIRTID mod 4, not its CTA-local warp index [E0592], so assign XU-heavy roles by slot. B300's fp64 unit is the opposite case, shared by the whole SM [R0044, R0047], so size fp64 parallelism per SM. [pipes-and-rates](pipes-and-rates.md) owns these rates.

**How.** Read `%warpid` at kernel entry, which compiles to S2R SR_VIRTID [E0429] and needs no inline SASS, and give exp, RCP and RSQ roles to warps whose residues cover 0 to 3. Give each XU warp at least three independent MUFUs between every MUFU and its first consumer in SASS order, counting across the loop's back edge, because a waited XU result resolves in about 18 cycles on B300 [R0003], so two streams issue only every 9 cycles [U: inference]. Independent chains in the source do not guarantee this. E0652's ladder had 8 of them in CUDA, but ptxas put each FMUL consumer two MUFUs after its producer, so one warp per SMSP took 298 cycles per 32-MUFU iteration instead of 256 [E0652]. A second warp per SMSP costs no XU rate, because two warps split the SMSP's 8-cycle acceptance evenly [R0047], so run two warps per SMSP unless the SASS shows enough cover. On B300, switching between XU ops cost nothing in the one mix measured, a solo-warp rotation of RCP, EX2 and POPC at (8 + 8 + 4)/3 = 6.67 cycles per op, and other MUFU pairs are unmeasured [E0338, R0003]. As an inference, send more of a B300 kernel's exponentials through MUFU.EX2 or MUFU.EX2.F16x2 and fewer through an FMA polynomial [U: inference, FlashAttention-4 practice].

**Payoff.** On B300, four RCP warps on four SMSPs each keep 8.00 cycles per op, 0.500 MUFU per SM cycle against 0.125 from one SMSP [R0045]. Two warps on one SMSP run at 15.98 and 15.82 cycles per op, and 2 or 4 warps per SMSP add nothing [R0047]. On one B300 SM, a ladder of 8 independent chains per warp, with an FMUL after each MUFU.RCP, reached 0.4295 MUFU.RCP per SM per cycle with one warp per SMSP, 0.4964 with two and 0.4996 to 0.4999 with four to eight [E0652]. So one warp per SMSP does not always reach the peak, though R0045's own loop was not re-run [E0652]. On B200, MUFU.RCP in hand-written SASS ran at 0.4991, 0.2495 and 0.1248 per SM per cycle on 4, 2 and 1 SMSPs, with four warps on each [E0634]. On one B200, a PTX loop with an FADD beside each MUFU.RCP reached 0.4867 MUFU.RCP per SM per cycle with one warp per SMSP [E0647]. Its stall fields cap one warp at 0.4990, so it does not decide whether one warp reaches the peak there [E0647]. For fp64, 4, 8 and 16 warps deliver 0.0625 to 0.0631 warp-DFMAs per SM per cycle [R0044, R0047].

**Limits.** Measured with independent streams. The GB202 XU peak of 0.5 is unverified [U], MUFU.EX2.F16x2 exists on B300 only [E0338, E0421, E0422], and the best MUFU-to-FMA split and B200's SM-wide EX2 rate are unmeasured. Start order is not warp-id order [R0040], and on GB202 a second CTA took slots 1, 2, 3 and 0 [U: unsealed GB202 runs], so read the slot in every warp. Keep the scoreboard on every EX2 consumer [E0592].

### 3. On B300, budget about 24 KB of warm SASS, and treat the 5-6 KB edge as a flat 19 cycles per lap

*The 19-cycle step holds on B200 and B300, and the capacity figures are B300's and B200's.*

Above a loop body somewhere in (5120, 6144] B, B200 and B300 charge a flat 19 cycles more per lap with no change in the per-op rate [E0385], so a long unrolled lap barely notices the edge. B300's L1 instruction cache (L1I) holds a 24 KB loop body but not a 32 KB one, as on B200 [R0051, E0634]. Warm 1-cycle streams stay issue-exact through 24 KB for a solo warp and run at 1.15 to 1.20 cycles per op at 32 KB [R0051]. Two warps on one SMSP may need twice the fetch bandwidth, and R0051 guessed their warm limit near 16 KB, but no warm two-warp run exists [U: inference, R0051]. R0047's two-warp UMOV creep from 2.02 to 2.34 cycles per op came from timed passes of 2 to 8 KB that had never executed before, and it equals a lone warp's cold rates of 2.08 to 2.33 at the same sizes, so it shows cold fetch and not L1I capacity [R0047, R0051]. By 48 KB every warm stream converges to about 2.42 to 2.43 cycles per op [R0051]. [issue-and-stalls](issue-and-stalls.md) owns fetch.

**How.**

1. Unroll until 19 cycles per lap is noise, under 2 % at a 1,000-cycle lap [U: inference].
2. On B300, keep a solo warp's warm working set at or under 24 KB [R0051], and keep two co-SMSP warps' code well under that, because their warm budget is unmeasured and may be as low as about 16 KB [U: inference, R0051]. Never pass 48 KB, where a warm lap at 2.43 cycles per op is slower than a cold pass at 2.00 to 2.14 [R0051].
3. Unroll fp64-bound code further, because its cold and warm rates differed only in their intercept [R0004]. XU-bound code at 4 or more cycles per op should be immune too, because cold fetch kept pace with a 2-cycle stream up to 48 KB [R0051], but no XU stream and no body past 64 KB was measured [U: inference].
4. On B200 stay at or under 24 KiB. With one warp per SMSP, a warm loop ran at full rate up to 24 KiB and slowed to 1.19 to 1.38 cycles per op at 32 KiB [E0634]. On GB202 stay under [4160, 5184) B of executed loop [E0074].
5. Move a mostly-taken forward target off offset 112 mod 128, where it costs 9 cycles instead of 8 on B300 [R0050]. Loop heads needed no pad in R0050's single-phase evidence, where a backward branch cost 8 [R0050].

**Payoff.** Past the B300 L1I a 1-cycle stream slows 2.4x, to about 2.42 cycles per op, while the 5-6 KB step costs 19 cycles per lap [E0385, R0051].

**Limits.** Measured on one B300 board with straight-line 1-cycle streams. Warp-specialised roles running different code add their footprints, which is unmeasured. Two-cycle streams probably start halving later [U: inference]. On B200 the two SMs of a TPC share the L1I: a sibling running an unshared 96 KiB loop slowed a 24 KiB loop 1.50 to 1.62 times at two warps per SMSP and a 32 KiB loop 2.07 to 2.28 times at one, while a 16 KiB loop slowed at most 1.02 times [E0634]. Sharing on B300 was not measured, so the B300 budget assumes the TPC's partner SM is not fetching other code [U: KernelBox].

### 4. Skip a warp-uniform dead block with BRA.U instead of predicating it off

*Branch costs are B300 figures. Needs hand-written SASS.*

A predicated-off instruction still pays its issue slot and pipe slot [E0428], while on B300 a non-divergent taken branch to a resident target costs an 8-cycle redirect over the fall-through path, whatever its direction or distance [R0050]. So when a whole warp would run a block predicated off, such as a remainder tile or a fully masked causal block, a BRA.U wins once the block holds its pipes for more than about 8 cycles. A warp-uniform branch also skips the BSSY and BSYNC pair that a divergent one needs [U], a pair that costs 15.1 cycles [E0386], and its uniform predicate reaches BRA.U 8 cycles after its UISETP, against 13 cycles from an ISETP to a guarded branch [R0013, E0592]. The 8 is taken minus untaken plus the skipped stalls, a different quantity from the 10.56-cycle interval of a BRA to the next row [R0050, E0435]. [issue-and-stalls](issue-and-stalls.md) owns branches.

**How.**

```sass
UISETP.GE.AND UP0, UPT, UV0, UV1, UPT {S1}
...                       // at least 8 cycles of other work
BRA.U !UP0, skip
...                       // the warp-uniform block
skip:
```

Keep per-lane conditions predicated. KernelScope accepts BRA.U to a block-local label with a uniform predicate and refuses BSSY and BSYNC [U: our tools]. Branch only when the block's summed pipe intervals exceed 8 cycles plus any padding the UISETP spacing forces.

**Payoff.** Not measured end to end. A false-guarded IMAD stream still costs 2.00 cycles per op [E0428, E0433], so as an inference the skip wins at 5 or more IMAD-class ops, or one or two MUFU or B300 fp64 ops [U: inference].

**Limits.** The condition must be warp-uniform. The pipe-slot cost is measured for IMAD only, and predicated-off memory ops are untested. The redirect is for resident targets in a warm loop, and streaming targets are open. B200 and GB202 have only ptxas's bound of 9 cycles for BRA.U [U: compiler only].

### 5. Put independent ALU rows right after a BAR.SYNC.DEFER_BLOCKING at stall 5 or less, and never an LDS first

*Measured on B300, and on B200 and the GB202 Workstation Edition for whether a BAR holds the row right after it. Needs hand-written SASS.*

On B300 a BAR row's stall field and its no-yield bit decide what the barrier holds [R0055 B300, E0638]. With either BAR form, an LDS or STS right after the BAR issues before the release through stall 5 with the no-yield bit clear, or stall 4 with it set, so the LDS reads pre-barrier data and the STS races. From stall 6, or 5 with the bit set, both wait for the release, and an LDG right after the BAR waited at every stall from 1 to 10 [E0638]. Plain BAR.SYNC then holds the rows after the first, from stall 3 in E0638's IADD3 test, while DEFER_BLOCKING keeps issuing ALU rows at every stall from 1 to 10 and enforces the barrier at the first shared-memory access, dependent or not [R0055 B300, E0638]. So DEFER_BLOCKING, then independent ALU rows, then the LDS, runs those rows inside the wait for free. On E0638's data a BAR at stall 6, or 5 with the bit set, keeps that overlap and also makes an early LDS safe [U: inference from E0638]. [ordering-and-atomics](ordering-and-atomics.md) owns the handoff.

**How.**

```sass
BAR.SYNC.DEFER_BLOCKING 0x0 {S6}
IADD3 $off, $off, $stride, RZ {S2}   // first row is ALU and reads nothing other warps wrote
...                                  // next tile's addresses, counters, predicates
LDS $v, [$saddr] {S1 W0}             // enforcement lands here, and the value is fresh
```

Pin the span. Keep LDG, STG, STS, atomics, MUFU and fp64 out of the window. Below the LDS floor an STS there races on B200, B300 and the RTX PRO 6000 Workstation Edition, and an LDG reads stale data on B200 and the Workstation Edition but waits for the release on B300 [E0634, E0638, E0653]. STG and atomics were not probed. Audit forced and rescheduled code for a BAR at stall 5 or less followed by a shared-memory access, which is a silent race.

**Payoff.** With the consumer parked about 690 cycles early and its BAR at stall 5, 16 IADD3 rows cost nothing after DEFER_BLOCKING, a total of 48 cycles against 81 = 49 + 16 × 2 after plain BAR.SYNC, in both runs [R0055 B300]. The release of about 14 cycles and the 23-24-cycle LDS round trip stay exposed [R0055 B300].

**Limits.** One producer and one consumer warp, in blocks of 2 to 5 warps. A load cannot hide, because an independent LDS absorbs the whole wait, at 75 cycles [R0055 B300]. ptxas already emits DEFER_BLOCKING for bar.sync on B200, where a stamp after it ran 2,047 cycles early [E0607], so the gain is only the work ptxas did not place there. B200 and GB202 have the same LDS floor as B300 [E0634, E0639]. Under DEFER_BLOCKING on B200, an IADD3 or DFMA issued before the release at every stall up to 10, while MUFU.RCP waited from stall 6, or 5 with the bit set, as MUFU.RCP and DFMA did on B300 [E0634, E0638]. Under DEFER_BLOCKING on the Workstation Edition, an IADD3 or a CS2R issued before the release at every stall up to 10, while MUFU.RCP and DFMA waited from stall 6, or 5 with the bit set [E0653]. The Workstation Edition runs used only one 128-thread CTA, whose producer warp arrived 1,283 to 2,011 cycles after the others [E0653]. [issue-and-stalls](issue-and-stalls.md) owns the floors.

### 6. Space a UR address on a vector memory row 8 cycles after UIADD3 and 12 after R2UR, not 6

*LDG, STG and ATOMG measured on B200, STG on B300, and USTGR on B200. Needs hand-written SASS.*

A vector LDG.E.128, STG.E.128 or ATOMG.E.ADD with a `[R.U32+UR]` address reads its uniform address operand 8 cycles after a UIADD3 and 12 after an R2UR, on B200 with the no-yield bit clear or set [E0634] and for STG on B300 [E0573], while an IADD3 reads a UR operand at 6 cycles. With the bit set, E0634 bridged 12 to 14 cycles after an R2UR as a stall of 8 plus a NOP of 4 to 6, and every such cell used the new address [E0634]. A stall of 12 or more is not encodable with the bit set [R0032]. USTGR on B200 also reads its address UR 8 cycles after UIADD3 or UIMAD.WIDE.U32 and 12 after R2UR [E0461-ustgr-feeds]. [pipes-and-rates](pipes-and-rates.md) owns the uniform datapath.

**How.**

Advance the 64-bit UR base, then put at least 8 cycles of independent work before the STG that reads it, or 12 after an R2UR. The base is a 64-bit uniform pair, such as `UD0` in a text edit, never a 32-bit `UV0`. Or add the UR base into a 64-bit register pair with IADD3 and IADD3.X and store through that pair. IADD3 reads the UR at the datapath's 6 cycles [E0573], and IADD3.X presumably does too [U: inference]. Check the shipped spacing with sass_analyze, because the scheduler still treats the address as a datapath read and its stopgap patch is unmerged [U: our tools].

**Payoff.** This one is about correctness. At 6 or 7 cycles every trial stored to the old address [E0573]. Correct spacing costs at most 2 cycles over the floor, 6 after an R2UR, and nothing when independent work fills the gap.

**Limits.** One warp on B200, with the no-yield bit clear and set, in 32 cubins of six kernels each [E0634], and one warp on one B300 box with the bit clear, deterministic over 45 trials per arm [E0573]. MIO pressure is unmeasured. On B300, applying 8 and 12 to loads, atomics and other UR-addressed rows is an inference, but the safe one [U: inference]. TMA rows have their own rule in [tma](tma.md).

### 7. Wait on the expected hits first, and keep a cold DRAM stream in its own warp

*The hit bypass is measured on B200, B300 and GB202, and same-warp serialization behind a DRAM miss on B200 and the GB202 Workstation Edition. Needs hand-written SASS for the wait order.*

Consume hits first, keep a cold DRAM stream out of the warp whose consumers are latency-critical, and never let one waited scoreboard stand in for another load's. Within one warp, a later L1 hit releases while an earlier miss is still in flight [E0410, E0634, E0655], but on B200 and the GB202 Workstation Edition a later L2-tier load waited until an earlier DRAM miss completed [E0634, E0655]. Misses of different warps are independent [E0410, E0634, E0655]. [ordering-and-atomics](ordering-and-atomics.md) owns the reorder rules.

**How.** Put the wait for the expected L1 hit ahead of the miss's consumer. If a computation needs a warp's L2-tier loads early, issue them before its DRAM-cold loads, or move the cold stream to a producer warp. Wait on each load's own scoreboard, LDC included, because a waited later LDC.64 did not cover an earlier unwaited one and the kernel faulted in 15 of 15 cases [E0578 B300]. After an acquire or fence that carries CCTL.IVALL, plan as if every load were a miss in issue order, because on B200 a CCTL.IVALL made a primed hit take 278.5 to 303.0 cycles instead of 34.0 [E0634].

**Payoff.** On B200 and B300, consuming the hit first costs 7 cycles against 283-324 in issue order [E0410]. In medians over two runs on B200, a hit released at 39.0 cycles behind an earlier DRAM miss that took 784 to 979 cycles alone, while an L2-tier load behind such a miss waited 819.5 to 907.5 cycles against 295 to 309 alone [E0634]. On B300 the hit's wait releases at 39 cycles while an earlier cold DRAM+TLB miss takes 1433-1457 [R0017 B300]. Reordering misses is unmeasured and delays the DRAM load's start, so it is a trade [U: inference].

**Limits.** The bypass is one hit and one miss in one warp. That a warp's misses keep issue order is measured on B200 in hand-written SASS [E0634] and on the GB202 Workstation Edition in ptxas code whose load order was set in the SASS [E0655], but not on B300. Cross-CTA and cross-SM miss independence is unmeasured. The LDC fault comes from one real kernel with no minimal cell [E0578 B300].

### 8. Stamp the phases of a real kernel for free with a CS2R.32 split into an existing stall

*The free split is measured on B200. Needs hand-written SASS.*

`CS2R.32 SR_CLOCKLO` stamps its issue cycle, issues at 2.00 cycles per copy, waits for no scoreboard and is fresh at elapsed 4 [E0434, R0019]. On B200 one placed in a producer's stall shadow is free when the stall S splits as (2, S - 2) with S at least 4, and costs 1 cycle at S = 3 [E0460-ktime-primitives]. clock() is not equivalent, because ptxas turns a stream of %clock reads into half CS2R.32 and half S2UR. S2UR is readable only after about 30 cycles [E0460-ktime-primitives], and a stream of S2UR alone slows from 2.00 to 4.81 cycles per copy past 32 copies [E0429]. KernelScope's cycles(t) drains the scoreboards and assumes a 15-cycle read [U: our tools]. [clocks](clocks.md) owns the clocks.

**How.** In sass_textedit with control spans on, take a row with stall S of 4 or more, set its stall to 2 and insert the stamp at S - 2, under ctrl mode 'pins'.

```sass
FFMA R12, R4, R5, R12 {S2}       // the producer, was {S6}
CS2R.32 R40, SR_CLOCKLO {S4}     // the new row fills the old shadow
```

Keep stamps in spare 32-bit registers and store them once after the loop, because each STS takes an issue slot and an MIO entry. To time a load, consume its register before the closing stamp [E0509, E0511]. Compare stamps only within one GPC, because smid 0 and smid 2 differ by 470 million cycles [E0412].

**Payoff.** On B200 the split probe costs 0 cycles, or 1 at S = 3 [E0460-ktime-primitives], and the stamp is readable after 4 cycles against about 30 for S2UR [E0434, E0460-ktime-primitives]. A single B300 bracket adds 2 cycles at stall 4 or more, so subtract it [R0001].

**Limits.** B300 issues CS2R.32 at the same rate [R0019], but the split is unmeasured there. Plain CS2R writes a register pair [E0003]. With the no-yield bit set, solo per-op gap values on B300 quantize at 0, 4, 8 and 34 cycles [R0038], and GB202 behaves differently with the bit set [E0556].

### 9. On B300, arm one scoreboard on the last op of an fp64 batch

*B300 and GB202. Needs hand-written SASS.*

On B300 a wait on the write scoreboard of any fp64-pipe op delivers every fp64 result issued at or before that op [R0020, R0048]. A batch of independent DFMA and DADD ops therefore needs one armed op, the last to issue, which leaves the other scoreboards for loads. The cover comes from pipe-entry arithmetic, not an in-order law. Each later op enters at least 16 or 19 cycles after the one before and completes at least 42 cycles after entry, past every earlier edge [R0004, R0037, R0048]. A wait on an earlier op's scoreboard covers nothing [R0048]. [pipes-and-rates](pipes-and-rates.md) owns fp64.

**How.**

```sass
DFMA $a, $x, $y, $c0 {S1}
DFMA $b, $x, $z, $c1 {S1}
DFMA $d, $w, $z, $c2 {S2 W5}     // issues last, so it covers $a, $b and $d
...                              // independent FP32 or integer work
DADD $s, $a, $b {S1 B5}
```

For a staged release, also arm W4 on $b's row, so consumers of $a and $b release about one issue interval earlier [U: inference]. Put the wait on the first row that rewrites a batch destination too, because unprotected fp64 results can overwrite younger writes after about 36 ops on B300, and the drain that cures it was shown on GB202 [E0440]. In a loop, the armer must issue after every producer in the same iteration, because on a backedge a textually later op is not necessarily issued later [U: inference]. Re-check after any reorder.

**Payoff.** No speed number. The batch uses 1 or 2 of the 6 scoreboards. The cover reads fresh at a release gap of 65 cycles and the reversed order stale at 50 [R0048]. Early results wait longer, at 65-69 cycles against 46-52 for a standalone arm and wait [R0048].

**Limits.** One warp and an empty fp64 queue on B300, with DADD, DFMA and I2F.F64.U32 tested [R0048]. A MUFU armer guarantees nothing, because it completes in about 23 cycles [R0048]. On GB202, board edition not recorded, the last-op cover read fresh in 32 of 32 lanes for all four DFMA and DADD pairs, and an op queued behind another was first fresh at a gap of 56 cycles, stale at 52 for DADD and 50 for DFMA, against 38 for DADD and at most 44 for DFMA alone [E0639]. B200 spaces fp64 by elapsed time, so this does not apply there.

### 10. On B300, keep DFMA's c operand in a register, and issue DADD and DMUL as register-c DFMA

*B300 only. Needs hand-written SASS.*

On B300 a DFMA issues every 16 cycles when its c operand is a register and every 19 when c is an immediate [R0004], and DADD and DMUL issue every 19 [E0281, E0420, E0126]. A constant hoisted into a register pair saves 3 cycles per op on a pipe the whole SM shares. As an inference, DADD a, b can become DFMA a, 1.0, b and DMUL a, b can become DFMA a, b, -0.0, with register operands [U: inference]. Each is one rounding, so finite values should match. Signed zeros match in every rounding mode but round-toward-minus, where an exact +0 product plus the -0.0 addend gives -0 while DMUL gives +0. NaN payloads may differ, and the rewrite was never timed or value-checked [U: inference]. [pipes-and-rates](pipes-and-rates.md) owns the fp64 intervals.

**How.** Outside the loop, load each constant into an aligned register pair, with 1.0 as 0x3FF0000000000000 and -0.0 as 0x8000000000000000. Then write `DFMA $d, $a, $b, $kc` for an immediate-c DFMA, `DFMA $d, $a, $one, $b` for `DADD $d, $a, $b`, and `DFMA $d, $a, $b, $negzero` for `DMUL $d, $a, $b`. Use -0.0, because +0.0 turns a -0 product into +0. Never use the DMUL rewrite under round-toward-minus (.RM). The DADD rewrite keeps its rounding modifier, because a × 1.0 is exact [U: inference]. ptxas will likely fold the rewrite back to DADD [U: inference], so write it in a `__sass__` block. Check it bit-exact against a DADD and DMUL gold arm with signed zeros, and re-time it as a ladder.

**Payoff.** An immediate-c DFMA goes from 19.000 to 16.000 cycles per op for a solo warp with a register c, 1.19x [R0004]. A 24-op stream with k DADDs among register-c DFMAs costs exactly 16 + k/8 cycles per op [R0037], so the full rewrite would reach 16 [U: inference]. One warp at 16 cycles equals the SM-wide 0.0625 warp-DFMAs per cycle [R0044, R0047], but the SM rate for DADD streams is unmeasured.

**Limits.** It slows dependent chains, because a register-c DFMA has an edge of 46 cycles and a round trip of 54, against 40 and 48 for a register DADD [R0037, E0594]. Each constant costs a register pair. B200 issues every form every 2 cycles [E0281]. GB202 shows 16 for a three-register DFMA and 19 for an immediate c [E0281, E0420, E0126], but its two-source register-c case is unmeasured.

### 11. Budget register-bank reads per SMSP, give co-SMSP roles disjoint reuse keys, and re-check flags after every edit

*B200 only. Needs hand-written SASS.*

A solo warp's cycles per op are max(pipe floor, stall count, reads in the busiest bank), exact at stall counts 1 to 5 and 8 [E0529, E0531]. With several warps on an SMSP the reads of a round add up, and the round takes max(stall, even reads, odd reads) [E0531]. Two roles on one SMSP keep their reuse hits only if neither ever reads the other's (slot, bank) key, flagged or unflagged [E0531]. And because a write never clears a flagged entry, a hand insert or a rename that puts a write between a flagged row and its next same-key reader serves that reader the old value, with no fault and no timing change [E0521, E0532]. [pipes-and-rates](pipes-and-rates.md) owns banks and reuse.

**How.**

1. Give each FFMA at most one read per bank after .reuse, counting the accumulator, which gets no bypass [E0526]. Skip this only where one warp per SMSP runs at stall 3 or more.
2. When two roles share an SMSP, as slots w and w + 4 do [E0592], keep every row of each loop off the other's reused keys. E0531's c1 and c4 cells are working layouts.
3. After a sass_textedit insert or a sass_reschedule rename, walk from each flagged operand to the next read of the same slot and bank, and strip the flag if anything in between writes that register, an LDG write-back included. Strip it too when a branch comes first, which is unmeasured [E0532].

**Payoff.** With 2 warps per SMSP at stall 2, disjoint keys run at 2.008 cycles per op against 3.004 unflagged [E0531]. For one warp, a stripped flag costs at most 2 cycles per instruction, and nothing at stall 3 or more [E0383, E0531].

**Limits.** Measured on B200 only, at 2 warps per SMSP. Warps that flag different keys but read each other's still lose every hit, at 6.000 cycles per op flagged and unflagged [E0531]. At ptxas's default stalls warps issue in bursts and most of the gain survives anyway [E0526]. Shared-memory writes, predicated-off writers, RZ destinations and spacings beyond 8 rows are untested for the stale read [E0532].

## Tensor cores

### 12. At decode-sized N, issue TS with A in TMEM, and refill A by STTM from producer warps

*B200.*

At small batch sizes, the TS form (A read from TMEM, B from shared memory) is the lever, and the SS form (both operands from shared memory) is the trap. At M128, SS sits on its 39-cycle floor at N8, N16 and N24, while TS with A resident costs 9 cycles at N16 and 12 at N24 [E0590][E0591]. The catch is supplying A when it changes every tile. A fresh UTCCP copy of the A tile before every TS MMA costs 66 to 128 cycles per MMA, which is slower than SS at every N of 128 or less [E0591]. STTM (tcgen05.st) moves the same 4096-byte tile from registers in 4.34 to 4.66 cycles with all four warps storing [E0549]. Because tcgen05.commit retires all of a warp's earlier tcgen05 work, the stores and the MMAs belong in separate warps, and that warp-specialised loop reached 1884 useful multiply-accumulates (MACs) per SM per cycle at bf16 N16, against 840 for SS and 1024 for warp HMMA [E0553][E0554]. The cost model is on [tensor-cores](tensor-cores.md).

**How.**
1. Producer warps 0 to 3 each wait on a refill mbarrier with every thread probing it. They load T weight tiles with LDG, write their own 32 lanes with one 32x32b.x8 tcgen05.st burst inside one asm block per group, run tcgen05.wait::st, and arrive at a named barrier (bar.sync). One asm block per store adds eight IMAD.MOVs per STTM [E0549].
2. A separate MMA warp waits at that named barrier, issues the group's T TS MMAs under one elect.sync and one commit, and the commit flips the refill mbarrier.
3. Use exactly two buffers and the largest T that TMEM allows. About 28 for bf16 and 20 for NVFP4 were the best measured [E0553][E0554].
4. Keep the mbarrier's phase bit across tiles instead of re-initialising it, because the re-init was about 100 of the 490 cycles per tile in the naive loop [E0549].
5. Keep the read-scoreboard wait before an LDG overwrites the STTM source registers, and run the loop once with a distinct value in every tile before trusting it.

**Payoff.**

| kind, N | warp-specialised TS, two buffers | SS, MMA only | ratio |
|---|---:|---:|---:|
| bf16, N16 (T = 28) | 1884 MAC/SM/cy | 840 | 2.24× |
| NVFP4, N32 (T = 20) | 11287 MAC/SM/cy | 6554 | 1.72× |

These are per-SM ceilings that contain almost no weight loading [E0553][E0554]. The loop issues all T LDG pairs of a group into the same eight registers before one store block reads them, so only the last pair is live, and ptxas deletes unused inline-asm loads, as it did in a kernel that E0637 found with 0 LDG left [E0637] [U: inference, the E0553 SASS was not kept]. Either way the rates cannot include a real 4 KiB load per tile, because that would take 235 bytes per cycle per SM for bf16 N16 (4096 B every 17.39 cycles) and 176 for NVFP4 N32 (every 23.23 cycles) [U: re-analysis of E0553], above both the 128 bytes per cycle of the L1 array [E0364] and the 124.5 to 126.2 bytes per cycle one SM takes in from L2 [E0620]. The loaded loop also ran faster than the unloaded one, 17.39 against 20.34 cycles per tile [E0553]. The SS figure includes no operand loading either. At 126 bytes per cycle a 4 KiB A tile takes at least 32.5 cycles, which caps bf16 N16 near 1000 MAC/SM/cy and NVFP4 N32 near 8000 for TS and SS alike [U: arithmetic], so with a real weight stream the lever is bytes, and the 2.24× and 1.72× ratios hold only for an A that is already resident.

**Limits.** These are PTX-built loops on one CTA on one SM, with uniform data, a 16 KiB weight footprint and probably one live LDG pair per group. At 148 SMs, bf16 N16 at 1884 would need about 68.5 TB/s of weights [E0553], so a decode from DRAM is bound by memory. The value gate filled every tile with the same value, so it cannot see a TS MMA that reads the previous tile, and these loops do not value-check the cross-warp ordering of STTM before the TS read [E0553]. Other records did: on B200, warps 0 to 3 ran STTM, tcgen05.wait::st and an mbarrier arrive before warp 4 issued the MMA over four distinct tiles, with 0 mismatches [E0637], and on B300, 64 STTM refill cases had 0 mismatches against 8,191 to 8,192 of 8,192 for a control without the mbarrier wait [E0638]. Within one warp, a TS MMA right after 3 or more queued STTM.x8 reads the old A in 15 of 16 cells, and a FENCE.VIEW.ASYNC.T that the MMA waits on, a commit plus a wait, or a gap of 8 cycles orders it, the gap tested at 4 queued STTMs only [E0591]. With one STTM.x8, or 0 to 2 queued, the MMA read the new A in every cell, but only warp 0 wrote, nothing else used TMEM, no MMA was in flight and each cell ran twice at N8 and N256, so that is a timing margin and not a guarantee. Always put tcgen05.wait::st and a fence, or a commit and a wait, between staging and the MMA [E0591]. STTM reads its data registers at issue, shown only with an idle pipe and one STTM [E0591].

### 13. On B300 FP4, set idesc bit 31 for K=96, and hold A in TMEM to reach the new peak

*B300 only.*

On sm_103a, bit 31 of the instruction descriptor (idesc, the 32-bit word that names the kind, the formats, M and N) on an ordinary block-scaled UTCOMMA or UTCOMMA.BLOCK16 makes each nvf4 or mxf4 MMA cover K=96 instead of 64 [E0590 B300]. That raises the dense FP4 peak to 24576 MACs per SM per cycle from 16384 [E0591 B300][E0599]. With cta_group::1 only an A held in TMEM reaches it, while cg2 M256 SS reaches it at N of 192 or more [E0590 B300]. TS with A held in 12 TMEM columns costs max(F, N/2), with F = 18 cycles for nvf4 and 14 for mxf4, while plain cg1 SS costs max(F, 48 + 3N/8), with F = 59 for nvf4 and 55 for mxf4, so plain SS takes 144 cycles at N256 and caps at 21845 [E0590 B300][E0591 B300][E0599]. A K=96 row is 48 bytes, so the K=64 habit of SBO 256 silently reads the wrong rows. The descriptors are on [tcgen05-isa](tcgen05-isa.md).

**How.**
- OR 1 << 31 into the idesc in the sm_103a build only. The same idesc in a B200 build silently computes K=64 with no fault [E0590].
- Lay A and B out as K-major 48-byte rows, as three 16-byte chunks at LBO 128 and SBO 384 or 512. With random A, both SBOs gave 0 of 8,192 outputs wrong for mxf4 and nvf4 [E0638].
- For TS, stage A into 12 contiguous columns [E0590 B300][E0591 B300]. Run STTM and LDTM from four warps with distinct warp % 4, as E0638's warps 0 to 3 were, because of the lane-quadrant rule [U: PTX ISA]. E0638's passing layout put the MMA on warp 4, and refilling A by STTM once every four MMAs reached 11,353 MACs per SM per cycle at K=96 N=192 with 0 mismatches [E0638]. At N of 128 or more, cg2 M256 SS, or SS with A kept in the collector by the A_KEEP and A_REUSE flags, is the alternative when A cannot live in TMEM. SS with A kept reached 23,439 MACs per SM per cycle at K=96 N=192 [E0638].
- Place the scale factors at even TMEM columns, with mxf4's third scale at byte 2 and nvf4's blocks 4 and 5 at the offset column that [tcgen05-isa](tcgen05-isa.md) gives [E0590 B300][E0591 B300].
- Value-check one tile with random data against a K=96 reference.

**Payoff.**

| N (nvf4) | TS K96 | plain SS K96 | cg2 M256 SS, per SM |
|---|---:|---:|---:|
| 64 | 32 cy | 72 cy | — |
| 128 | 64 cy | 96 cy | 78 cy |
| 256 | 128 cy | 144 cy | 128 cy |

The TS and plain SS cells are from the K=96 law [E0590 B300], and the cg2 cells from [E0591 B300]. The peak is about 13.9 PFLOP/s of dense FP4 against 9.2 for K=64 at the 1.905 GHz clock that B300 held under a tensor load with uniform 1.0 operand fills [E0591 B300][E0599]. A random-data GEMM at the power cap runs lower [E0588, E0589]. An end-to-end GEMM was not measured.

**Limits.** This holds for the nvf4 and mxf4 dense block-scaled kinds on B300. TS reaches the peak from N48 (mxf4 also at N32) [E0591 B300][E0599]. At N of 24 or less, TS stays at its 18-cycle nvf4 floor, and SS with A kept in the collector costs 10 to 12 cycles there [E0591 B300], but only with one issuing warp per SM, consecutive MMAs that share A, and nothing that evicts the collector. Those collector timings and the cg2 timings were taken at the aliased SBO 256 and were not re-timed at SBO 512. Sparse plus bit 31, cg2 M128 at K=96 and block-scaled M64 trap with 715 [E0590 B300][E0591 B300]. The nvf4 O law was measured for SFB at M128 SS only [E0591 B300].

### 14. Pick tcgen05 N at any multiple of 8, because TS pays N/2 for it and SS at M128 costs the same from N8 to N24

*B200, with B300 reproducing the cost and legality cells tested.*

N is a runtime idesc field, so a batch of 24 or 40 does not need to be padded to 32 or 48. TS costs 12 cycles at N24, 16 at N32, 20 at N40 and 24 at N48, so the exact multiple of 8 saves cycles, while SS at M128 costs 39 cycles at N8, N16 and N24, so extra tokens up to N24 ride free [E0590][E0591]. Dense N%16 = 8 runs at M128 for all 11 non-i8 kinds and at M64 for the 8 non-block-scaled ones, in SS and TS [E0591], and the dense M128 cells are value-exact with no writes beyond N in 496 of 496 cells [E0591]. For a 64-row batch on M, the plain cg1 M64 form is capped at 50 % of peak by its N/2 term, so use the .ws form (tcgen05.mma.ws) or cta_group::2 instead [E0590]. The shape table is on [tensor-cores](tensor-cores.md).

**How.** Write N >> 3 into idesc bits [17:23) at run time, so N24 gives 3 [E0590]. D then covers N columns, inside an allocation that is still a power of two of at least 32 columns [U: PTX ISA]. In TS, use the exact multiple of 8. In SS at M128, fill N up to 24 when more tokens are waiting, as in speculative or grouped decode. For 64 rows per SM, use .ws at M64 (idesc M >> 4 = 4, SASS word bit 83) at N128 or N256, or cta_group::2 M128, which beats cg1 M64 per SM from N16 (trick 20). Keep i8 at N%16 = 0 above N32, keep cg2 on multiples of 16, and keep .ws on N in {64, 128, 256} [E0590][E0591].

**Payoff.** TS at N24 costs 12 cycles against 16 at N32 (1.33×), and N40 costs 20 against 24 at N48 (1.2×) [E0590][E0591]. At 64 rows per SM, .ws SS M64 N256 costs 80 cycles against 128 for cg1 M64 (1.6×), and cg2 SS M128 N128 costs 32 cycles per SM pair against 64 per SM for cg1 M64 (2.000× per SM) [E0590]. These are per-SM issue rates, not kernel times.

**Limits.** i8 with N%16 = 8 and N of 40 or more trapped with 715 in every cell tried, 24 of 56 dense s8 cells and 6 of 56 dense u8, which is not yet a rule [E0590][E0591]. cg2 rejects M64 and N%16 = 8, and .ws runs only at N in {64, 128, 256} [E0590][E0591]. Off-grid sparse N values are timings without a value check. Block-scaled TS has a 12-cycle floor at N of 24 or less, so there N24 costs the same as N8 [E0590][E0591]. Whether PTX or CUTLASS accepts a given N is [U: PTX ISA], and ptxas cannot check a runtime idesc, so test the toolchain.

### 15. Keep at most four 2-cycle math ops beside each HMMA that reads 10 registers

*B200. Needs hand-written SASS.*

An HMMA.16816 with a C register quad reads 10 registers, and that read takes one 2-cycle slot of the shared math issue path in series with its 8 tensor cycles [E0536]. The first 2-cycle op beside it (IMAD, LOP3, MOV, FFMA2, HFMA2 or F2FP) therefore costs 2 cycles, while the second to fourth ride free, so an [HMMA + k ops] group costs 10.00 cycles at k = 1, 2 and 4 and 18.00 at k = 8 [E0534]. An HMMA with 7 or fewer register reads, such as one with C = RZ, takes no charge [E0536]. Budget 10 cycles per HMMA, not 8, once any math sits beside it, and aim for the same count of four or fewer beside every HMMA, which is the case that was measured. The co-issue tables are on [tensor-cores](tensor-cores.md).

**How.** Count the 2-cycle math ops between consecutive HMMAs of the hot loop and keep them at four or fewer per 10-read HMMA. One LDS rides free, but two cost 8.95 cycles and four 17.06 [E0534]. Use FFMA2 rather than pairs of FFMA, because with a C quad HMMA plus 2 FFMA costs 11 cycles [E0536]. Where C is zero anyway, as on the first K step, write C as RZ, and HMMA plus FFMA2 then costs 8.000 cycles against 10.000 [E0536]. For an fp4 decode, the m16n8k16 A fragment needs at least 4 F2FP.BF16.E2M1.UNPACK_B converts [E0522], and the assembler of record rejects that spelling [E0595], so emit it as a `.word` row copied from an nvcc-built cubin. Leave at least 5 cycles from the convert to the HMMA that reads it, which is the FMA-side edge of other F2FP forms [U: inference].

**Payoff.** Four 2-cycle ops beside a 10-read HMMA cost 10 cycles in total, the same as one, and eight cost 18 [E0534]. For an fp4 decode with 4 UNPACK_B per HMMA this predicts 10 cycles per HMMA, 1.25 times the pure 8-cycle cost and so 0.8 times the rate [U: inference], because the UNPACK_B form was not measured. The F2FP measured was F2FP.BF16.F32.PACK_AB [E0534].

**Limits.** These are B200 cells of uniform [HMMA + k] groups. Mixing groups that carry ops with groups that carry none was not measured, so moving ops from one HMMA to another is not known to help. The read-count threshold lies somewhere between 7 and 10 and is not located. The 1-cycle FMA class fits neither law, and FFMA still costs 9.500 cycles at k = 2 with C = RZ [E0536]. B300 and GB202 were not measured.

### 16. Space the HMMA epilogue by elapsed cycles per chip, and pay the one-warp shortfall in the loop tail

*B200, B300 and GB202. Needs hand-written SASS.*

No scoreboard protects an HMMA result on any chip [E0033]. A same-accumulator HMMA chain read a fresh accumulator at every stall tested on GB202 (the RTX PRO 6000) [E0392][Workstation Edition, E0653], and a stale one below stall 15 on B200 and B300 [E0534][E0392]. SASS that passes its value checks on GB202 can therefore be silently wrong on the datacenter chips. The read of D by a non-tensor instruction, the epilogue, is a second hazard with its own distance on each chip. It is fresh in (12, 15] elapsed cycles on B200 (MOV), at encoded stall 14 and stale at 13 or less on B300 (FADD, good to plus or minus 1), and in (19, 23] on GB202 [E0033][R0023]. On the Workstation Edition an FADD read the first result register fresh from 20 cycles, but a LOP3 read the fourth only from 28 [E0653]. Separately, ptxas's 4-chain loop at one warp per SMSP falls short of 0.500 HMMA per SM per cycle only because of its back-edge [E0605]. The warp-path rules are on [tensor-cores](tensor-cores.md).

**How.** Place the first FADD, MOV or STS that reads an accumulator at least 15 elapsed cycles after its HMMA on B200 and B300, and at least 28 on GB202 [U: inference from E0653], counting the pinned stalls in between or padding with NOPs. A write scoreboard on an HMMA protects nothing [E0033], so set none and put no wait for one on the epilogue, but keep the HMMA's own waits for its operand loads. Never use stall 0, which is exact but costs 33.000 cycles per HMMA on B300 [R0008]. For the loop, amortise the tail over more HMMAs per iteration, or run two warps per SMSP. ptxas already encodes stall 8 on every middle HMMA, and its tail is the 20-cycle stretch below [E0605].

```sass
{S1}   HMMA.16816.F32.BF16 R8, R4, R2, R8               // the last HMMA of the iteration
{S8}   @!UPT UIADD3 URZ, UPT, UPT, URZ, URZ, URZ        // padding
{S11}  BRA.U UP0, <loop top>                            // 20 cycles where 8 would do
```

**Payoff.** The tail is 12 of the 140 cycles per 16 HMMAs, which is the whole gap between 0.4570-0.4572 and 0.500 HMMA per SM per cycle, 9.4 % computed from [E0605], and 2 to 8 warps per SMSP reach 0.4998-0.5001 [E0605]. E0605's figures hold on B200 and B300 alike [E0605], and on all 148 SMs of a B300 its kernel sustained 0.4923 to 0.5006 HMMA per SM per cycle at 2 to 8 warps per SMSP, by the slope of cycles against iterations [E0652]. By its slowest warp's loop time, a heavier loop on one B300 SM reached 0.466-0.475 HMMA per SM per cycle at 2 to 8 warps per SMSP, and 11.213 cycles per HMMA at one, figures of that loop and not of the pipe [E0638, E0652]. With 32 HMMAs per iteration and the same tail, the rate would be about 0.478 [U: inference]. ptxas pads same-accumulator pairs to 20 cycles, 5 more than the silicon needs [E0388][E0534]. The epilogue distances are correctness rules, not speed-ups.

**Limits.** This covers HMMA.16816 with f16 or bf16 inputs and f32 accumulation. B300's epilogue edge was measured with FADD, B200's with MOV, and GB202's with MOV, and with FADD and LOP3 on the Workstation Edition, where the LOP3s were timed by stall counts and the third result register was not checked [E0653]. Whether a hand-written tail can drop the padding UIADD3 was not tested.

### 17. Drain or ping-pong queued tcgen05 URs behind a read scoreboard

*B200 and B300 for the read-after-write edges, and B200 only for the write-after-read windows. Needs hand-written SASS.*

An R2UR, plain or R2UR.BROADCAST, must issue at least 7 cycles before a UTCQMMA or UTCOMMA.4X that reads the uniform register (UR) it writes as the B descriptor's high word. At 4 to 6 cycles the MMA read the old value on B200 and B300, on an idle pipe and right after 6 MMAs issued back to back, and on B200 also as a launch's first MMA [E0640]. The edge depends on the operand: for D's TMEM address 6 cycles suffice on an idle B200 pipe [E0640], as E0590 found for UTCHMMA, UTCIMMA and UTCQMMA on B200 and UTCHMMA on B300, and a UIADD3 needs 2 [E0590][E0590 B300]. E0637's 6-cycle failures were the B-descriptor hazard, and its 19-cycle arm passed by distance alone, not by its scoreboard wait [E0637, E0640]. In the other direction, an MMA does not read every operand at issue. On an idle pipe, the D address and the idesc change the op if they are overwritten 6 cycles or less after issue, and the B descriptor if it is overwritten 4 cycles or less after, while the A descriptor is read at issue [E0591]. The A collector's window grows with queued work [E0591], and the UR windows under a queue were not evaluated, so trust these NOP counts only on an idle pipe [U: inference]. The UR tables are on [tcgen05-isa](tcgen05-isa.md).

**How.** Where an R2UR writes D's address for one of the MMAs measured above, build with KernelScope's force mode, as E0590 did to ship its 6-cycle distance [E0590]. Give an R2UR that writes the B descriptor's high word at least 7 cycles, an edge measured with patched control words rather than a force build [E0640]. Alternatively, compute the descriptors in the uniform datapath with UIADD3. To rewrite a UR that a queued MMA reads, ping-pong two UR sets, so that a set is rewritten only after its MMAs release their read scoreboard, or keep the read-barrier wait that ptxas and KernelScope's default preset, nvidia_mimicry [U: our tools], emit. Use NOP distances, 5 cycles or more for the B descriptor and 8 or more for the D address and idesc, only for an MMA on an idle pipe, such as the first after a commit and wait [E0591]. Leave the tcgen05 row itself unpinned, because a pinned one is refused [E0591].

**Payoff.** Not measured end to end. KernelScope models R2UR as 16 cycles before UTCHMMA and 32 before UTCIMMA on sm_100a, and 13 on sm_103a [E0590][E0590 B300][E0591], so after an R2UR that writes D's address it over-spaces each edge by 10, 26 and 7 cycles, computed from [E0590][E0590 B300]. The write-after-read rule and the 7-cycle distance decide correctness, because an overwrite inside the MMA's read window, or an MMA issued too soon after the R2UR that writes the B descriptor's high word, silently gives the MMA a wrong operand [E0640].

**Limits.** The write-after-read windows are from one SS bf16 M128 N8 MMA, one CTA and an idle pipe, with two runs at each distance, so intermittent misses near an edge cannot be excluded [E0591]. Queued MMAs, larger N, UTCQMMA, UTCOMMA, the scale-factor and metadata URs and B300 were not tested [E0591]. The default preset's read barrier releases about 14 cycles after an idle UTCHMMA issues, and its behaviour under a queue was not measured either [E0591]. The 7-cycle edge comes from M128 N16 SS UTCQMMA and UTCOMMA.4X MMAs of one warp in one CTA [E0640], with at most one or two MMAs in flight [U: inference from E0640]. A backlog in front of the tensor pipe, the A descriptor, the idesc and the scale-factor URs were not tested [E0640].

### 18. Preload D for an accumulating TS MMA by STTM or through the SS form, because UTCCP into a TS MMA's D races by lane

*B200.*

Ordering between tcgen05 ops from one thread is not uniform. A UTCCP (tcgen05.cp) into the D of a following TS MMA races by lane in 32 of 36 cells, so at N8 lanes 0 to 7 are correct, lanes 8 to 23 stale and lanes 24 to 127 lose the MMA result, and FENCE.VIEW.ASYNC.T does not fix it, while a commit plus an mbarrier wait does [E0590][E0591]. UTCCP into the D of an SS MMA raced in no cell, but ordering is not shown: behind 4 queued 128x256b copies the SS MMA waits, and it waits the same way for copies to a disjoint TMEM region, while behind 4 queued 32x128b_x4 copies it does not wait at all, and those cells passed because the short copies finished first, as a TS N8 MMA, which never waits for copies into D, also did [E0590][E0591]. STTM 32x32b.x8 from warp 0 into the D of a TS or SS UTCHMMA M128 was ordered in 88 of 88 cells at 1 to 64 cycles [E0591]. So preload a bias, a residual or a partial sum by STTM or in the SS form, and keep TS for the MMA that follows only when no UTCCP feeds its D. Put a commit and an mbarrier wait after any UTCCP into D, whichever form the MMA takes. The ordering table is on [tcgen05-isa](tcgen05-isa.md).

**How.** Write D with tcgen05.st 32x32b and then issue the accumulating MMA (UPT at word bits [87:90)). A warp reaches only its own lane quadrant, so warp 0 covers lanes 0 to 31 [E0590]. The other quadrants must be written by warps 1 to 3, which then need tcgen05.wait::st and a barrier before the MMA warp issues, and that hand-off was not tested. If UTCCP must feed the D of an MMA, TS or SS, put a commit and an mbarrier wait between them. After a short-N MMA, do not UTCCP or UTCSHIFT onto its D before a commit and wait, because MMA to UTCCP is unordered at N8 and MMA to UTCSHIFT at N8 and N64 [E0590].

**Payoff.** This is a correctness fix. The racing path loses the MMA result on up to 104 of 128 lanes at N8 with no fault [E0590]. The STTM route avoids a commit and its wait, less whatever barrier the cross-warp writes need. A commit adds about 61.75 cycles of issue in a loop with work in flight [E0551], and its wait lasts until the tensor pipe drains, a fixed ~200 cycles per group of MMAs in E0554's loop [E0554].

**Limits.** The STTM cells cover warp 0, 32x32b.x8, up to 4 queued STTMs, and N8 and N256 [E0591]. A TS UTCHMMA.WS at M128 was ordered at N64 and N128 for an unknown reason, but it completes about 35 cycles later than the plain TS form, so a timing window is not excluded, and no N8 or N16 cell and no distance ladder were run [E0591]. Whether UTCCP races the D of a cg2 MMA is untested.

### 19. Keep tcgen05 issue clean: one MMA warp, no guard-false MMAs, relinquish the alloc permit at once, and read D in the layout the shape writes

*B200, with the issuer-count cells also on B300.*

The TS form with A in TMEM is the robust choice for small N, because it keeps no per-SM state that a second issuer can evict [U: inference]. On B300 the per-SM cost of an MMA stream was the same for 1, 2 or 4 issuing warps, and only the collector's benefit was lost with 2 or more [E0590 B300]. The collector (the tensor core's operand buffer that .A_KEEP and .A_REUSE.A_KEEP use, with the .ws B buffers as its B-side cousins) is the fallback when A cannot live in TMEM, and it holds only with one issuing warp per SM, consecutive MMAs sharing A, and nothing that evicts it, a guard-false MMA included [E0590][E0591]. Where the B tiles are contiguous, one wider-N MMA should beat a fill plus reuse chain anyway [U: inference]. These rules are on [tensor-cores](tensor-cores.md).

**How.**
- Skip a tail burst with a uniform-predicate branch, never by predicating UTCxMMA rows off, because one active plus one guard-false MMA costs 43 + N/2 cycles at M128 [E0590].
- In any kernel that contains tcgen05.alloc, dealloc or relinquish (EIATTR 0x4f), call tcgen05.relinquish_alloc_permit right after the alloc, even if the alloc sits on a dead path [E0590]. Keep the co-resident CTAs' allocations within 512 columns.
- For an M64 accumulator, D sits at lane 32·(m//16) + m%16, so read lanes 0 to 15 of each quadrant with 16x64b or 16x128b, which move 512 bytes per cycle per SM, and avoid 16x256b, which moves 256 [E0590].
- For cg2 M128, columns from N/2 upward sit in lanes 64 to 127 of each CTA [E0591].
- For c_format F16, each 32-bit column holds one f16 in bits [0:16) with the high half written 0, so F16 saves no TMEM columns [E0590][E0591].
- A lane offset of +32 or +64 in the LDTM or STTM UR is silently ignored rather than faulting, so check quadrant addressing by value [E0590].

**Payoff.** Without relinquish, 0 of 148 SMs had overlapping CTAs, and the next CTA's first clock read came 1118 to 1420 cycles after the previous CTA's dealloc [E0590]. With it, all 148 overlapped [E0590]. Kernel-level gains were not measured.

**Limits.** Relinquish pays only when another CTA fits by registers and shared memory and the grid exceeds one wave. A co-resident CTA whose alloc cannot fit yet spins for about 199,000 cycles and returns 58 to 269 cycles after the holder deallocates, while it holds an SM slot, but a second alloc in the same CTA that cannot fit hangs [E0590]. The admission gate was measured on B200 only. PACK16BIT and EXPAND16BIT at .x4 and wider never ran [E0591]. Whether there is one A collector per SM or per CTA was not tested.

### 20. Use cta_group::2 per SM at N32 to N112 and at 64 rows per SM, with replicated operands and no concurrent cta_group::1 work

*B200 for the rules, with B300 matching 25 of 25 cg2 K=64 cost cells.*

cta_group::2 (cg2, one MMA spanning a pair of SMs) is not only for big tiles. Per SM, cg2 M256 is cheaper than cg1 M128 by 1.026× to 1.147× at N32 to N112, and at 64 rows per SM cg2 M128 beats cg1 M64 by 1.211× at N16, 1.143× at N32, 1.280× at N64 and 2.000× at N128 [E0590]. At small N with A in TMEM, though, cg1 TS stays the better form, because cg2 TS never beats the best cg1 TS per SM, at 12 cycles against 9 at N16 [E0590][E0591]. The pair has hard rules. Concurrent cg1 and cg2 streams on the same SMs hang with a WorkerTimeout and no CUDA error, and some operands must be replicated by hand with nothing to check them [E0590][E0591]. The cg2 tables are on [tensor-cores](tensor-cores.md).

**How.** When both CTAs' epilogues wait, commit with `UTCBAR.2CTA.MULTICAST [URbar], URZ, URmask` and URmask = 3 [E0591]. Handle M and N tails inside the cg2 path, with the disable-output-lane mask, whose 8 URs give words 0 to 3 to rank 0 and 4 to 7 to rank 1 [E0590], or with a narrower cg2 N on a multiple of 16, rather than with a cg1 MMA in flight beside cg2 work. For TS M128, write every A row twice, into lanes 0 to 63 and 64 to 127, and for block-scaled M256 copy SFB for all N into each CTA [E0591].

**Payoff.** Up to 1.147× per SM over cg1 M128 at N32 to N112, and 2.000× over cg1 M64 at N128 [E0590]. The rest of the trick avoids hangs and wrong values.

**Limits.** cg2 rejects M64 and N%16 = 8 [E0590][E0591]. Some clusters on the SM pairs (16,17) to (30,31) run narrow TS at +1 cycle per MMA, and which ones varies by board [E0590][E0591]. The commit, mixing and replication results are B200 only. A cg1 tail run after cg2 work had drained, behind a commit, an mbarrier wait and a cluster barrier, gave 0 mismatches, though it took 4,224 to 4,256 ns against 2,496 to 2,528 for a masked cg2 tail [E0637].

### 21. Pair fp8 activations with fp4 weights in kind::f8f6f4, with the TS e2m1 code in bits [2:6) of each byte

*B200.*

kind::f8f6f4 and kind::mxf8f6f4 take the A and B formats independently, so fp8 activations can meet fp4 weights without the per-warp F2FP decode, and only mxf4 and mxf4nvf4 force e2m1 on both [E0590]. When the fp4 operand is the TMEM A of a TS MMA, the hardware decodes each byte as E2M3 from its low 6 bits, so the e2m1 code must sit in bits [2:6), with bits [0:2) zero, because they are read [E0590][E0591]. UTCCP's 4-bit decompression mode d1 produces exactly that layout, while packed nibbles in TMEM silently compute garbage [E0590]. Verified exact at M128 N16 on B200 (0 of 2,048 mismatches for `e2m1 x e4m3`) [E0625], and the idesc codes are on [tcgen05-isa](tcgen05-isa.md).

**How.** On UTCQMMA (kind bits [72:74) set to binary 11), set the weight operand's format to 5 (e2m1) and the activation operand's to 0 (e4m3) [E0590]. For SS, store the weights chunk16-padded in shared memory, 16 elements in the first 8 bytes of each 16-byte chunk [E0590]. For TS, stage A with `tcgen05.cp.cta_group::1.128x256b.b8x16.b4x16_p64` (UTCCP d1), or expand each nibble to bits [2:6) of its own byte with PRMT and LOP3 before an STTM [U: inference]. On sm_103a, patch the kind bits of a KernelScope TS block-scaled UTCQMMA to 11, because it emits 00, which traps with 715 [E0590 B300].

**Payoff.** At TS M128 N256 on B200, W4A8 (`e2m1 x e4m3`) reaches 128.0 cycles per MMA, matching the 8,192 MACs per SM per cycle fp8 ceiling [E0625]. At M128 N16, fp8 reaches 1680 MACs per SM per cycle against 1024 for warp HMMA (1.64×) [E0544].

**Limits.** The TS byte decode was measured at M64 and M128 for every N, dense and sparse [E0591]. The chunk16 container doubles the shared-memory bytes per fp4 element in SS. UTCCP d1 costs 64 cycles per 128x256b copy [E0590], so it suits a resident A, not a refill per MMA.

### 22. On B300, run int8 GEMMs as kind::f16 on widened operands, chunked at K = 1024

*Measured on B300.*

On B300 the warp IMMA is slow and tcgen05 offers no usable int8 kind, so run int8 as widened kind::f16. IMMA.16816 issues every 65.00 cycles on B300 [R0023], against 8.00 on B200, from E0034's n16-to-n32 slope [E0034], and ptxas rejects kind::i8 there [E0038]. A hand-edited SS kernel with bit 72 set and an s8 idesc faulted with 715 [E0591 B300], and E0638's patched SS and TS probes failed with an unrecorded CUDA error [E0638]. bf16 holds every int8 value exactly, and products of int8 values should accumulate exactly while every |D| stays at or below 2^24 [U: inference], which held for int8 on B300 [E0638]. The law is on [tcgen05-isa](tcgen05-isa.md).

**How.** Widen int8 to bf16 or fp16 once, offline for static weights and in the producer warps for activations, because TMA cannot widen. Issue ordinary kind::f16 MMAs into fp32 TMEM accumulators. With products of at most 2^14, K of 1024 keeps |D| at or below 2^24 in the worst case [U: inference], so when worst-case inputs are possible, read each 1,024-deep chunk with tcgen05.ld, convert it with F2I and add the chunks in int32 registers. On B300, random and worst-case ±128 inputs gave 0 of 2,048 outputs wrong at K of 256, 512 and 1,024, while worst-case inputs at K of 2,048 gave 1,024 of 2,048 wrong in one pass and 0 when chunked this way [E0638].

**Payoff.** On B300, kind::f16 on widened int8 ran at 3,902.6 MACs per SM per cycle at M128 N256, 15.50 times the 251.8 of a saturated 32-warp IMMA.16832, with int32-exact outputs [E0638].

**Limits.** Widened operands double the shared-memory and L2 bytes. Chunking at K of 2,048 adds 235 epilogue cycles, 471 against 236 without it, beside 8,500 to 8,508 MMA cycles at M128 N16 [E0638]. With E0638's probe errors unrecorded and no TS run with the u8 idesc [E0638], whether B300 has tcgen05 int8 hardware is unknown [E0038][E0591].

### 23. Format code 0 in a UTCOMMA.4X idesc reads sign-magnitude int4

*Measured on B200, and on B300 at K = 64 and K = 96.*

Setting a_fmt or b_fmt to 0 in an mxf4nvf4 block16 (UTCOMMA.4X) idesc makes the tensor core read that operand's nibbles as sign-magnitude int4, codes 0 to 7 giving 0 to 7 and codes 8 to 15 giving -0 to -7, under ue4m3 or ue8m0 block scales, on A and on B [E0590]. Bit 3 of the nibble is the sign. The idesc table is on [tcgen05-isa](tcgen05-isa.md).

**How.** Build an mxf4nvf4.block16 (scale_vec::4X) MMA as usual, then clear idesc bits [7:10) for an int4 A and [10:13) for an int4 B. Either operand can stay e2m1 with code 1. Choose the scale format with bit 23, 1 for ue8m0 and 0 for ue4m3 [E0590]. Re-encode the weights offline to sign-magnitude, with bit 3 as the sign and bits [0:3) as the magnitude, and clip or rescale -8, which has no code. Pack two per byte as for nvf4.

**Payoff.** The results are bit-exact, with 0 of 2,048 outputs wrong under ue4m3 and ue8m0 scales for int4 × int4 and int4 × e2m1, on B200 and on B300 [E0625, E0638]. TS at N=256 reached 16,384 MACs per SM per cycle on B200 [E0625], and on B300 15,846 at K = 64 and 23,746.9 at K = 96 with idesc bit 31 set, 1.50 times as much [E0638].

**Limits.** Only 15 distinct values exist and -0 equals +0, so schemes with zero points or a -8 code need a rescale.

## TMA, L2 sides and memory

### 24. Rotate four UR operand blocks, each with its own read scoreboard, to issue a TMA copy every 11 cycles from one thread

*B200 and B300. Needs hand-written SASS.*

For small copies, measured at 256 B for stores and reductions and up to 1 KB for loads and prefetches, one producer thread issues a TMA copy every 11 cycles if it rotates four uniform-register (UR) operand blocks and gives each block a private read scoreboard, the one that releases once the unit has read the operands [E0585]. Larger copies are bound by bytes, at 32 bytes per cycle for stores, 25.6 for reductions and 128 for loads and prefetches, so a 4 KB tile load takes 32 cycles per op and a 4 KB store 128 [E0585]. Under back-pressure a TMA row reads its [URa..] block (shared address, mbarrier, coordinates) and trailing URc only when the unit accepts the op, 57 to 435 cycles after issue, but its [URb..] map pair at issue [E0584]. So a block may be rewritten only after its own scoreboard releases. See [tma](tma.md).

**How.** Set read scoreboard SB(k+1) on block k's row, and make the rows that rewrite block k wait on that one only. The sketch below, in KernelScope control spans, shows only that scoreboard pattern [U: inference]. It leaves out the arrive rows, so copy the real UTMALDG operands from a dump of a compiled copy.

```sass
{S1 Y R1} UTMALDG.2D [UR8],  [UR20]                 // block 0, SB1
{S1 Y R2} UTMALDG.2D [UR12], [UR20]                 // block 1, SB2
{S1 Y R3} UTMALDG.2D [UR16], [UR20]                 // block 2, SB3
{S1 Y R4} UTMALDG.2D [UR24], [UR20]                 // block 3, SB4
{S8 Y B1} UIADD3 UR10, UPT, UPT, UR10, 0x40, URZ    // block 0's next x waits on SB1 only
{S2 Y R1} UTMALDG.2D [UR8],  [UR20]
```

Never use SB0, the bulk-group counter that `DEPBAR.LE SB0` waits on [E0585]. Wait at least 2 cycles after the row that sets a scoreboard [E0584]. Give an R2UR 12 cycles before the TMA row, because 3 cycles read stale [E0584] and R2UR fed a USTGR address at 12 [E0461-ustgr-feeds] [U: inference]. ptxas keeps at least 2 stall cycles between the last fixed-latency UR writer and a TMA row [E0584], but a vector row's UR address read stale below 8 cycles after UIADD3 (trick 6) [E0573], so the sketch spaces it by 8 until a TMA row is measured [U: inference]. Pin every span, because KernelScope's scheduler shares one or two scoreboards across the blocks and can pick SB0 [E0585]. In PTX, an `@p` guard inside the asm block drops ptxas's single-lane ELECT loop, confirmed only for the DSMEM bulk copy [E0606].

**Payoff.** 11 cycles per op for every small op class, against 15 to 21 for most classes with the scheduler's shared scoreboards [E0585]. SB0 on a store's read scoreboard cost 14 more cycles per op on every 2D store ring [E0585]. A ptxas-compiled copy costs 69 to 95 cycles, including that kernel's run-time kind switch, against 8 to 10 for a hand-scheduled expect_tx plus tensor pair [E0584]. Across producers an SM reached one load per 11.4 to 12.6 cycles and one 256-B store per 9.3 [E0585], so one thread at 11 already runs near the SM's load rate.

**Limits.** The 44/k-cycles-per-op rule for k blocks was measured at k = 4 only, in one build [E0585], and the B300 claim rests on E0587's cycle-identical issue costs [E0587]. A loop with a try_wait per stage has a floor of about 32 to 34 cycles plus the release [E0585], so the gain is largest for small copies and several copies per wait. mbarrier.init (SYNCS.EXCH.64) reads its value words late, and a wait at stall 1 did not protect them [E0596].

### 25. Copy a box of contiguous narrow rows as one 1-D bulk copy, because the engine charges a cycle per row piece

*B200 and B300.*

The TMA load engine cuts every box row at 128-B lines, charges one cycle per piece and never merges contiguous rows, so aligned 16 to 96-B rows move only their own width per cycle and a 48-B row moves 24 bytes per cycle [E0585]. When a box's rows are contiguous in global memory and dense in shared memory, one cp.async.bulk moves the same bytes into the same layout at the full byte rate. For row gathers, gather4 runs 3.7 to 3.8 times faster than four one-row loads [E0585]. See [tma](tma.md).

**How.** In a 2-D map, rows are contiguous when box0 = globalDim0, stride[0] = globalDim0 x s with s the element size, and dimension 1's element stride is 1. A map of higher rank is contiguous only if every box dimension but the last spans its whole global dimension and every stride equals the bytes of the dimensions below it [U: inference]. The box must also lie wholly in bounds, and the map must not convert or pad values, because a byte copy neither fills out-of-bounds elements nor rounds TFLOAT32 or pads the packed 16-B types as a tensor load does [E0583]. If shared memory is unswizzled at a pitch of R bytes, a 2-D box takes one cp.async.bulk of box1 x R bytes, with expect_tx armed with that count. Folding the map into one dimension is capped at 256 elements per box dimension [E0581], only 512 B in bf16, and moves out-of-bounds fill to the folded end. Swizzled narrow rows cannot be folded, because a row narrower than the span occupies the whole span [E0583]. Start rows where the global and shared addresses agree modulo 32 B, or the byte path halves from 126.8 to 63.4 bytes per cycle [E0585].

**Payoff.** A 4 KB box takes these times [E0585]. The gain in a full ring was not measured.

| box rows | 16 B | 32 B | 64 B | 128 B | 256 B | 1-D copy |
|---|---|---|---|---|---|---|
| cycles | 561 | 437 | 385 | 361 | 355 | 366 |

**Limits.** Small single-row boxes are bound by the SM's op rate instead, about one load per 11.4 to 12.6 cycles [E0585]. With all 148 SMs streaming, the L2-to-shared ceiling of 74.3 to 75.4 bytes per cycle per SM [E0585] should bind first for rows of 96 B or more [U: inference]. It does not apply to operands an MMA reads swizzled. Row-bound rings never collapse, and 32-B rows with 48 ops queued still give 32.0 bytes per cycle [E0585].

### 26. Keep each SM's live tensor maps at 8 or fewer, prefetch the next tile's maps, and issue a missing map last

*B200 and B300.*

A grouped or ragged GEMM should precompute one tensor map per group in global memory rather than edit one in place, because tensormap.replace with its fences costs 497 to 853 cycles per iteration [E0584], and editing a global tensor map without `fence.proxy.tensormap::generic.release.gpu` plus `.acquire.gpu` serves stale descriptor data [E0627]. The descriptor cache's level 1 holds exactly 8 maps in LRU order, so 9 or more rotating maps miss on every access. Its level 2 holds at least 62 maps keyed by address with no dedup of identical contents, and nothing survives a kernel boundary [E0585]. See [tma](tma.md).

**How.**
1. Write each map to a 128-B-aligned global slot from the host or an earlier kernel. The next launch refetches it, so no in-kernel fence is needed [E0585].
2. Issue prefetch.tensormap (UTMACCTL.PF, 13 cycles) for the next tile's maps one tile ahead [E0585].
3. Keep each SM's live maps at 8 or fewer, about three groups at two maps each plus the epilogue maps [U: inference].
4. Issue the copy whose map may miss last in its stage, because the front end is in order and a miss delays every later queued copy [E0585].
5. Point identical maps at one address.

**Payoff.** A prefetched first load was a 353-cycle hit at every added gap from 0 to 3,200 cycles, against 611 or 955 without, though even gap 0 left at least about 150 cycles of harness work between the prefetch and the load [E0585]. A level-1 miss costs 43 more cycles in the main probe, 39 to 62 on other B200 boards and 62 on the B300 board [E0585]. E0637's one-CTA grouped-GEMM TMA frontend on B200 had 16 maps, 32 tiles and no MMA [E0637]. Adding this trick's UTMACCTL.PF, with a wait on its read barrier, to trick 24's producer made the whole kernel 2,188 and 2,718 cycles slower than trick 24 alone, and 1,107 and 967 cycles slower than ptxas [E0637]. NCU's one run per arm put the three kernel times within 2.8 % of each other, too close to show that loss [E0637].

**Limits.** On B300, 14.6 % of descriptor-cache level-1 misses cost 86 cycles more than a hit instead of 43, mostly on SMs 142, 143, 146 and 147, and 12 to 14 SMs per board depart from LRU-8 [E0587 B300]. Grouped-GEMM gains were not measured end to end.

### 27. Hold 48 to 64 KiB of TMA weight stream in flight per SM when the same SM polls a flag

*B200, with a B300 note.*

A persistent kernel that streams weights with TMA and polls a flag on the same SM should hold 48 to 64 KiB in flight per SM, in copies of 16 KiB or more. Past that, bandwidth barely rises while the poll delay doubles and more (table below) [E0615]. The poll does not wait behind the bytes ahead of it and its delay does not follow the queue, and copy size, copy count and producer threads changed together in these runs, so what sets the delay is open [E0615]. A ring collapses only with about 27 or more queued byte-bound ops and 7 or more polling producers [E0585]. See [tma](tma.md).

**How.** Use one CTA per SM, and spread the issue over several producer threads or write a tight producer loop, because a compiled producer loop issued a copy only every 520 to 527 cycles [E0615]. Hold three 16-KiB copies when poll latency matters most and four when bandwidth does. Stream with TMA rather than LDG. At this trick's operating point, three 16 KiB copies at 130.7 to 130.8 GB/s per SM, TMA delayed the SM's own polls by 21.6 to 23.1 ns against 46.3 to 46.7 ns for the best LDG form at the same rate, but at 110 GB/s per SM the two were only 3.0 to 3.5 ns apart and at 90 GB/s within 1.1 ns [E0615].

**Payoff.** Measured on the 2x B200 box with every SM streaming L2-resident weights and about one producer thread per copy, up to four for 16-KiB copies [E0615].

| per SM in flight | chip bandwidth | poll delay |
|---|---|---|
| 3 x 16 KiB | 19.08-19.10 TB/s | 21.6-23.1 ns |
| 4 x 16 KiB | 20.81-20.83 TB/s | 45-48 ns |
| 2 x 64 KiB | 20.88-20.91 TB/s | 98-100 ns |
| 8 x 16 KiB | 20.94-20.95 TB/s | 123-177 ns |

**Limits.** On B300, 32 queued 4-KiB copies per SM partly collapse, to 109 to 115 against 124 bytes per cycle, so keep 1-D rings below 32 copies [E0587]. Warp-specialised producers with many threads and many small stages fall into the collapse regime, which looks like launch-to-launch noise.

### 28. In TMA epilogues, never use a partial cp_mask, keep one store in flight, and widen reduction rows

*B200 and B300.*

Three costs hide in TMA store epilogues beyond the shared write port. A shared-to-global copy with a partial cp_mask is a read-modify-write costing 47 + b/25.6 cycles, while a full mask equals a plain store [E0585]. Stores reach 32.0 bytes per cycle only with a wait_group.read depth of at least 1, and depth 0 serialises each copy at 43 + b/32 cycles [E0585]. Reductions run at 0.80 of the store rate for aligned rows of 128 B or more, but at 0.50 for 32-B rows [E0585]. See [tma](tma.md).

**How.** Copy the aligned body with a full mask and write a ragged tail with masked STG. Double-buffer the staging and wait with cp.async.bulk.wait_group.read 1 (DEPBAR.LE SB0, 0x1) before reusing the older buffer, because a copy holds its source until 43 + bytes/32 cycles after the last store issues, and an earlier overwrite corrupts a suffix [E0584]. Budget UTMAREDG split-K reductions at 25.6 bytes per cycle and avoid 32-B rows [E0585]. When many CTAs reduce into one region, stagger their destinations.

**Payoff.** Read depth 1 costs 1 + b/32 cycles per op against 43 + b/32 [E0585]. The grid storing into one 64 KiB window runs at 15.7 bytes per cycle per SM, against 38.3 for 148 distinct windows [E0513]. Both rates count repeated stores to the same addresses, and 38.3 exceeds the 32 bytes per cycle per SM write port, so compare only their order.

**Limits.** B300's store rings run 1.9 to 3.0 % faster per cycle [E0587]. The one-window penalty was measured with STG [E0513], so applying it to TMA stores and reductions is an inference [U: inference], and it concerns many CTAs sharing a region, not epilogues that write distinct tiles.

### 29. Arm expect_tx with the full box, out-of-bounds fill included, and never from the map's w16 field

*B200 and B300.*

complete_tx credits every element of the box, out-of-bounds fill included, so an edge tile needs the same expect_tx as an interior tile [E0583]. For a non-interleaved, non-packed map the count is B_0 x s times the product over i ≥ 1 of ceil(B_i/e_i), with B the box, e the element stride and s the element size, because dim 0's element stride is ignored [E0583]. Interleaved and packed maps count differently, so check their counts on the chip [E0583]. The map's w16 field uses floor(box/estride) while the hardware moves ceil, so a 64-B row with box 7 and stride 2 shows 192 B in w16 while the copy moves 256 B, and the barrier never completes [E0581]. See [tma](tma.md).

**How.** Compute that one constant at compile time and use it for every tile. Loads never fault for out-of-bounds coordinates up to plus or minus 2^31 [E0583], so issue edge tiles rather than branch around them. Skip a tile that lies wholly out of bounds, because it still costs a full tile's engine time [E0585, E0587]. gather4 credits four times the row's global bytes [E0583].

**Payoff.** Correctness. Arming from w16 hangs, and a count below the bytes moved can complete a phase early [E0581, E0583]. A fully out-of-bounds tile completes only 6 to 8 cycles sooner at equal throughput [E0585], and B300 shows no speed-up either [E0587], so skipping one saves engine time.

**Limits.** It bites maps with element strides and ragged M and N edges.

### 30. Use multicast only for 2 receivers where L2 binds, and keep release-cluster arrives off a DSMEM ring

*B200 and B300.*

Multicast speeds a ring up only where the chip's L2 binds, by 29 % for 2 receivers with 64 KiB stages on 148 CTAs [E0585]. With 4 or more receivers it costs up to 20 % at 16 KiB stages, and private reads of one tile by 4 to 8 CTAs already run within 2 to 5 % of multicast [E0585]. Separately, a release-cluster arrive makes ptxas emit MEMBAR.ALL.CTA, MEMBAR.ALL.GPU, ERRBAR and CGAERRBAR before it, which drops a DSMEM ring from 19.9 to 8.0 bytes per cycle [E0585]. See [tma](tma.md).

**How.** Use multicast for 2-receiver clusters in full-chip, L2-bound GEMMs, and test private loads for 4 or more receivers. Use relaxed arrives where the payload is ordered by other means, and fence.proxy.async.shared::cta (7 cycles) instead of the cluster form (145) for CTA-local data [E0584]. Under .cta_group::2 the signal for destination d goes to the barrier at (d & ~1) | (rank(mbar) & 1), so a pair with both members in the mask credits that one barrier twice, and it must be armed with both members' bytes. A one-member mask credits that same barrier, which can lie outside the mask [E0583].

**Payoff.** Multicast gains 29 % where L2 binds and loses 20 % at 16 KiB with 4 or more receivers [E0585]. Release-cluster arrives (LOCKS) cost 241 to 268 cycles per iteration more than LOCK [E0619].

**Limits.** LOCK's default-semantics re-arms never failed a wait but are not formally ordered by the memory model [E0619]. Why private reads of a shared tile run cheaper is not measured, so do not count on lockstep reads to recreate it.

### 31. On one SM, TMA and LDG.E.128 share about 126 bytes per cycle, in shares that roughly follow their bytes in flight

*B200.*

TMA into shared memory and LDG into registers draw on one intake per SM. While both read L2-resident data they sum to 124.5 to 126.2 bytes per cycle, what either reaches alone, in shares that roughly follow the bytes each keeps in flight [E0620]. Whether the merge in front of the intake is 50-50 is not settled: a 50-50 merge whose queues are each empty part of the time gives the same shares [E0620]. On one board a lone load and a lone copy each waited mainly behind their own path's traffic [E0620], which suggests separate queues in front of the intake [U: inference]. So splitting a stream between them does not pass 128 bytes per cycle on one SM, which an earlier reading of E0585 claimed ([known-wrong](known-wrong.md)), and their bytes in flight roughly predict how a TMA operand stream and LDG traffic beside it share the SM. See [tma](tma.md).

**How.** Give the two sides bytes in flight roughly in the ratio of the shares you want, and measure the split. Count a TMA ring as its stages times its copy size, and an LDG warp as its loads in flight times 32 lanes times the bytes a lane, times the share of the time it has loads in flight (at most 75 to 94 % in E0620's rows); counting full batches overstates LDG's byte share [E0620]. Beside eight LDG warps with up to 128 KiB in flight, rings of 2, 4, 6, 8 and 13 stages of 16 KiB left LDG 73, 60.5, 52, 47 and 37 % of the intake, each within 4 points of its busy-weighted share of the bytes in flight and 1.4 to 7 points below its full-batch share [E0620]. `L1::no_allocate`, crowding the LDG warps onto one SMSP, splitting the ring into several producers and tensor tiles in place of bulk copies did not change the split, and wider loads got no more, if anything less: 32-byte loads got 23.3 to 23.7 bytes per cycle against 26.1 to 26.4 for 16-byte loads, in rows that also change warp count or batch shape [E0620]. Beside rings of 10 to 12 stages, LDG warps with the same bytes in flight can split into a fast and a slow group 37 % apart, so check the per-warp rates there [E0620]. Keep the LDG data out of shared memory, because a staged byte crosses the shared port twice [E0522].

**Payoff.** No extra bandwidth on one SM. What it buys is a rough split: LDG got 0.85 to 1.50 times its busy-weighted share of the bytes in flight, so the rule sets a row's split only to within -15 % to +50 % [E0620].

**Limits.** Measured on one SM of five boards, from L2 only, and the per-path delays on one more board [E0620]; the separate queues are an inference from those delays [U: inference]. No floor was found above 5 % of the intake for LDG and 27 % for TMA, and a smaller one would not have shown [E0620]. With all 148 SMs streaming from L2, TMA plus eight LDG warps per SM read 20,313 to 20,624 GB/s, against 20,378 and 20,435 GB/s for the eight LDG warps alone [E0635]. About 20.4 TB/s is the rate of these loads, not B200's L2-to-SM limit [E0649]. In one 2.5 ms window on one B200 with an SM clock of about 1,964 MHz, whose dies held 70 and 78 SMs, all 148 SMs read L2-resident data on their own die [E0649]. A TMA ring with 12 copies of 16 KiB in flight per SM moved 21.2 TB/s there, 5.2 to 5.4 % more than the eight LDG warps alone, which moved 20.1 to 20.2 TB/s [E0649].

### 32. On B300, pack 96-B rows with the hidden 96-B swizzle in descriptor bit w2[22]

*B300 only. Measured exact; its cost at full bandwidth was not measured.*

sm_103a honours a 96-B swizzle that no driver enum sets. With bit 22 of map word 2 set, tile rows of at most 96 B land at a 96-B pitch with address bit 4 xored by bit 7, while B200 ignores the bit and writes dense rows with no XOR [E0581, E0587]. A 64 × 96 tile of random bytes matched that layout with 0 of 6,144 bytes wrong, while an unswizzled map checked against the same formula had 3,072 wrong [E0638]. For 96-B rows, such as head dim 48 in bf16, this saves the 32 B per row that a 128-B span pads, because a row narrower than the span fills the whole span [E0583]. See [tma](tma.md).

**How.** Build the map with SWIZZLE_NONE, then set word 2 bit 22 (mask 0x00400000) on the host, or use tensormap.replace.swizzle_mode 4 in sm_103a code [E0581, E0587]. Keep box0 x s at 96 B or less and the shared base 128-B aligned. Element (r, c) sits at phys(S + 96r + c), with phys(A) = A ^ (((A >> 7) & 1) << 4). Eight rows at one 16-B column then hit eight distinct bank groups, so an 8-row LDSM should take one wavefront [U: inference]. Guard the path on sm_103a at compile time.

**Payoff.** Not measured at full bandwidth. In a B300 loop bound at about 340 cycles per copy, the swizzle added no time per copy, and 64 × 64, 96 × 64 and 128 × 64 tiles alike took about 174,300 to 174,800 cycles for 512 copies per SM [E0638]. The footprint is 0.75 of the 128-B-span layout by arithmetic. By the 16-B bank law, under which a 16-B pitch costs 29 cycles and a 32-B pitch 37 [E0366], unswizzled 96-B rows conflict 2-way and should read near 37 cycles, the swizzled ones near 29 [U: inference].

**Limits.** On B200 the same map silently writes unswizzled rows, so an XOR consumer reads wrong data [E0587]. Rows wider than 96 B, a nonzero span, 16U6_ALIGN16B or W128 fail with error 715, and gather4, multicast, cta_group::2 and ranks 4 and 5 were never run [E0587]. No 96-B tcgen05 layout appears in the records, so it suits LDSM consumers, not UMMA operands.

### 33. Route each 4 KiB granule of a reused working set to SMs on its home L2 side

*B200, and B300 with a hedge.*

Every 4 KiB granule has one home L2 partition [E0488], and a read from the other side makes a replica that takes a second slot [E0484]. If only home-side SMs read each granule, nothing replicates, so residency approaches two partitions of 59.00 MiB, about 118 MiB [E0533, E0635], against 76.20 MiB when each line merely has one reader side [E0527]. Every hit is then near, and a far-only hit at 667 cycles is slower than a near DRAM fill at 623 [E0490]. See [memory-hierarchy](memory-hierarchy.md).

**How.**
1. Simplest, allocate the buffer as two halves with `place: side0` and `place: side1` [U: KernelBox]. Placed buffers were homed on their die in 512 of 512 lines [E0610].
2. Otherwise, in the batch item that runs the kernel, compute each granule's side as page_side[page] ^ parity(addr & 0x1EF000) [U: KernelBox], because the map is redrawn between batch items [E0507].
3. Build one work list per side, and let each CTA pick its list by `%locality_domain_id` on CUDA 13.5, or run each side with `exec_side` [U: KernelBox]. A smid threshold classifies only 0.554 to 0.595 of SMs [E0458].
4. On a B200 or B300 with the CUDA 13.4 locality API, page_side calibrates its labels so that side 0 is the domain `place: side0` uses, and its result says `side_labels: "absolute"`. Elsewhere side 0 is SM 0's side [U: KernelBox]. On CUDA 13.5, `%locality_domain_supplemental_sm` marks the supplemental SMs, whose number on each die depends on the board's die split: a B200 whose dies held 70 and 78 SMs had 8, all on die 1 [E0636], and one with 74 on each die had 4 on each [E0644]. They can take smaller or stealable work [U: KernelBox].
5. On B300, whose bits 19 and 20 are not re-fitted [E0495], decide per aligned 512 KiB block, where those bits are constant, and probe one granule per block [U: inference].

**Payoff.** A near hit takes 286 cycles against 667 far-only, and a near fill 623 against 1,006 far [E0490]. With one CTA on each of 148 SMs rereading a 118 MiB working set over 32 passes, die-blind reads hit L2 49.4 to 49.5 % of the time and read 11.38 times the set from DRAM, while each die reading its own placed buffer contiguously hit 92.4 to 93.0 % and read 1.63 to 2.25 times [E0635]. Reading a parity-selected half of the 4 KiB granules of the same die-placed buffers, which is not the per-granule side routing this trick describes, hit 83.4 to 84.9 % at one CTA per SM, reading 3.55 to 5.76 times the set, and 86.7 to 88.2 % at five, reading 3.51 to 3.68 times [E0635].

**Limits.** Warm reuse of a replicated line is placement-blind, with a 6-cycle affinity term [E0490, E0507, E0543], and on B300 an L2-resident 4 MB chase ran about 333 cycles per hop in every combination [R0030]. Pure pre-warmed streams gained nothing at 45.6 bytes per cycle per SM, and higher rates are untested [E0513]. What held that rate down is unknown, because the faster 81.4 bytes per cycle arm differed in both its address code and its page set [E0513, E0514]. A whole buffer on one die caps a one-side reader at one partition's 59.00 MiB [E0533]. Retention hints protect only home copies [E0491].

### 34. Home each cross-die handoff line on the consumer's die, write it as whole aligned lines, and pre-touch it

*B300 and B200.*

A single-thread 4-byte store updates the home copy in place and invalidates the other copies, so a far reader pays 643 to 674 cycles on its first read after each write [E0492]. Aligned full-line writes instead leave a fast copy along their path, on the writer's side for a writer-homed line and on both sides for a far-homed one [R0054]. Home the line on the consumer's die instead, and the writer's store lands in the consumer's L2. On B300 a consumer-homed full-line write reads at 329.7 to 331.1 cycles per hop on the consumer's side, against 717.4 to 720.0 when homed at the writer [R0054]. See [memory-hierarchy](memory-hierarchy.md).

**How.** Allocate flag and payload rings with `place` on the consumer's die, or carve consumer-homed granules out of a page with `page_side` and the side hash [U: KernelBox]. Start each slot on a 128-B boundary and write it as one whole line. Pre-touch every line at init, because a sub-sector write into a line not in L2 does not allocate it, and the first reader then pays a fill of about 165 ns [E0616]. Re-touch after about 56 MiB of other traffic through that die's L2 [E0616]. If the writer's side also polls, write at least a full 32-B sector [R0054].

**Payoff.** On B300 the handoff takes 256 to 288 ns with a consumer-homed flag, against 448 ns for a far poller of a writer-homed flag [R0054]. A full aligned line reads at 714 cycles per hop far, against about 1,088 for a one-sector write and 820 to 850 settled, or 969 to 984 fresh, for a head 16 B into its line [R0053]. Hop values include the chase loop. On B200, a cross-die split-K staged in whole 128-B lines homed on the consumer's die took 2.4 % less time per iteration than die-blind staging when quiet, 48.59 against 49.77 µs, and 1.9 % less under contention, 53.06 against 54.09 µs, while a two-hop hierarchy added 14 µs per iteration [E0636]. Homing the destination of a saturated 64 KiB cross-die TMA publication on the consumer's die cut its one-way p50 from 11,408-11,472 to 8,080-8,160 ns [E0633]. That time includes the consumer's read of all 64 KiB, which crosses dies when the destination is on the producer's die [E0633].

**Limits.** E0616's ns values are from the 2x B200 NVSwitch box. A line's home comes from its address, not from who writes it first, so choose the line by its measured side [E0610].

### 35. Warm L2 for a far reader with a real read from its side, and keep evict_first off reused TMA data

*B200 and B300.*

A retention hint protects only the home copy, and prefetched lines are never replicated near the requester [E0491, E0585]. So a far reader of evict_last or prefetched data reads the home copy, at about 630 cycles and 32 instead of 60 bytes per cycle per SM, even while the lines look resident [E0585]. Among reads, only a cross-side demand read creates the near replica [R0049, R0052], though an aligned cross-side write leaves fast copies on both sides too (trick 34) [R0054]. For a 2-way synced TMA prefetch ring below the L2 cliff that [memory-hierarchy](memory-hierarchy.md) puts at about 48 to 56 MiB per die, pair evict_normal TMA copies with evict_first consumer loads. That pair kept 92.1 % of the tagged tiles in L2 at 32 MiB per die and 51.6 to 67.7 % at 48 MiB per die, the lower values with a 16 MiB per die hot set beside the ring, against 0.0 % for a free-running ring and 0 to 6.6 % with evict_first on the TMA copies [E0635]. See [memory-hierarchy](memory-hierarchy.md).

**How.** Have the far SMs issue a demand read (LDG, or a TMA load into a scratch stage) in a prologue reduced into a live SMEM sink, never cast to `(void)`, which ptxas deletes as dead code every time [E0637], and not UBLKPF or UTMAPF. Use evict_last only for home-side readers. Put no evict_first policy on TMA prefetch tiles reused out of L2, and tag single-pass consumer reads `evict_first` instead [E0585, E0635]. For narrow-row DRAM streams, set the map's L2 promotion field (w2 bits 17-18) to 256 B, never 64 B [E0581, E0585].

**Payoff.** A far SM still pays 742 to 789 cycles at 4 KB after a home prefetch [E0585]. evict_first drops an L2-resident whole-chip loop from 17.3 to 11.0 TB/s [E0585]. Promotion 256 B raises a 32-B-row DRAM stream from 5.18 to 5.87 TB/s and a 64-B-row stream from 6.13 to 6.42, while 64 B cuts the 32-B-row stream to 3.17 [E0585].

**Limits.** A demand warm-up makes a replica, so the set must fit with two slots per far line [E0484]. About 46 % of an SM's own pages land far [E0477]. On GB202, prefetch.global.L2 partly warms L2 from a cold or freshly written state but is refused against the previous launch's read-hot data [E0076, E0332]. On B200 and B300 it is untested.

### 36. Space hot read-shared 256-B units at least 1 KiB apart, never 512 B apart and never packed

*B200, and B300 for the 512-B conflict.*

When the whole grid hammers a small read-shared set, give each hot 256-B unit its own 1 KiB block. Units spaced 16 KiB add almost linearly, about 381 bytes per cycle each chip-wide with .cg [E0500]. Of 32 spacings from 256 B to 4 MiB between two hot units only 512 B conflicts, at 0.64x on B200 and 0.66x on B300, and contiguous units collide too [E0500]. The slice hash leaves out bits 7 and 9, so an aligned 1 KiB block holds only two slices, A, B, A, B [E0525], which explains both [U: inference]. See [memory-hierarchy](memory-hierarchy.md).

**How.** Give each hot unit of expert scales, routing tables, small LUTs, counters or flags a 1 KiB-aligned block. Pad hot 512-B records to 1 KiB, not 768 B, because offsets 256 and 768 differ only in bit 9 [U: inference]. Spread one very hot structure over many units, since 256 units reach 95 % of the ceiling [E0500].

**Payoff.** 32 contiguous units give only 3,019 and 3,497 bytes per cycle, barely more than the 2,910 and 2,951 of 8 units spaced 16 KiB, so four times the units buy 1.04 to 1.19 times the throughput [E0500]. The 1 KiB spacing was not measured as a set, but every pair spacing other than 512 B was clean [E0500].

**Limits.** The hash is fitted on B200 only. It matters only for hot sets below about 64 KiB read by many SMs at once, and washes out at full-stream scale [E0498].

## Synchronisation, clusters, multi-GPU, clocks and RTX PRO 6000

### 37. Hand DSMEM data over with st.async into the receiver's mbarrier, and keep cluster fences off the per-handoff path

*B200 and B300 for the fence lowering, B200 for the handoff costs.*

ptxas 13.4 has no cluster-scope fence, so `fence.acq_rel.cluster` is the `.gpu` `MEMBAR` plus `ERRBAR`, `CGAERRBAR` and `CCTL.IVALL`, at 266-271 cycles in a loop that touches no global memory [E0404]. Once the SM has issued any `STG`, cold-L1 `ld.global`, `ld.global.cg` or bulk copy since its last GPU-scope fence, the `MEMBAR` inside it costs 330-347 or 683-697 cycles instead of 179 in a lone cluster, and 293-749 per SM across a full-chip launch, so the fence costs up to about 510 cycles more in a lone cluster and up to about 570 more across a full-chip launch, plus the drain of any outstanding stores [E0607]. From the clean state the default `barrier.cluster.arrive` plus wait costs 349-360 cycles against 59-84 with `.relaxed` [E0407, E0411, E0606, E0607], and the fenced form pays the same extra in a kernel that has touched global memory [E0607]. Move data instead by pushing it with `st.async` into the receiver's mbarrier, which counts the bytes. PTX ISA 9.5 promises release semantics for `red.async` but no longer for `st.async`, so `st.async`'s in-order delivery is a hardware observation, and plain stores plus one `red.async` complete_tx are the form PTX promises, at 2 to 9 cycles more [E0607]. Never use DSMEM stores followed by a relaxed or CTA-scope remote arrive, which is what CUTLASS's default `ClusterBarrier::arrive(cta_id, pred)` compiles to, because inside a TPC the arrive lands 1 cycle after its stamp and a 4-byte store 77.5-107.5 cycles after [E0606, E0607]. [clusters](clusters.md) owns the handoff tables.

**How.** Once per kernel, `mbarrier.init` and pass one full cluster barrier before the first push and one before exit, because the init fence compiles to nothing [E0582, E0606]. Per handoff, the receiver arms its barrier with a local `mbarrier.arrive.expect_tx`, the sender issues `st.async` from 32 lanes of 4 B to the `mapa` addresses of the peer's buffer and barrier, and the whole receiving warp waits with `try_wait.parity.acquire.cluster`. Use `barrier.cluster.arrive.relaxed` only where no write must be published. Grep the SASS for an `ST.E` to a peer followed by `SYNCS.ARRIVE.TRANS64.RED.A1T0` with no `MEMBAR.ALL.GPU` between, because that is the bug.

**Payoff.** A whole 128-512 B handoff costs 178-214 cycles, including the master's 30-42 cycles of load, add and store, with 0 stale values [E0607]. A fenced cluster barrier alone, which moves no data, costs 349-360 cycles in a kernel that has not touched global memory since its last GPU-scope fence [E0606], and up to about 510 more in one that has, or about 570 across a full-chip launch [E0607]. A release-and-acquire cluster round trip costs 859 [E0584, E0606]. Pushing 150 or more cycles early cuts the visible cost to 75-79 cycles [E0607].

**Limits.** 2-CTA clusters on a fast TPC, so other positions add up to about 20-23 cycles, and buffer reuse needs an acknowledgement or double buffering that is not in the costs [E0607]. The unsafe pattern passed across TPCs on one board and failed on another with identical SASS [E0606, E0607]. In 22,020,096 words no later flag overtook earlier DSMEM stores, but that is an observation, and no flag ordered a bulk copy, so signal a bulk copy through its own mbarrier [E0607].

### 38. Wait and poll with the whole converged warp, and keep atomics on one lane

*B200. The no-`YIELD` option needs hand-written SASS.*

A one-lane mbarrier wait polls only about every 150 cycles when its warp's other lanes can run, because ptxas's `YIELD` at the loop head hands the warp to them and back, about 98 cycles a trip [E0606, E0607]. A converged warp's wake has no such granularity [E0607]. The same probably holds for a global flag polled with strong loads [U: inference], because E0618's figures below come from different builds [E0618]. Atomic polls are the exception, because per-lane atomics can blow a cell up to about 48 million cycles [R0029 B300]. [clusters](clusters.md) owns the wait rules.

**How.** Enter every `try_wait` loop with all 32 lanes. Lanes that have exited or are blocked at a `BSYNC` they already executed do not count, while lanes in `WARPSYNC`, spinning, sleeping or short of their `BSYNC` do [E0607]. For a flag, have every lane issue the same-address strong load, and run identical code on every lane up to any store the warp shares [E0618, E0617]. If one lane must wait alone, replace the loop's `YIELD` with a NOP.

**Payoff.** Whole-warp round trips are 114 cycles to the TPC peer [E0606], while one-lane round trips alternate between 210 and 360 [E0606, E0607], from different builds. A producer polling a go flag on every lane was ready 101 cycles after its sighting, against 584-606 with one control lane [E0618]. Without the `YIELD` a one-lane trip costs 52-53.4 cycles instead of 150.1 [E0607].

**Limits.** B200 2-CTA clusters, and the 101-cycle figure is a cross-GPU go flag. A control lane running alone split one `STG.E.128.STRONG.SYS` into two groups 0.85-0.89 µs apart [E0618, E0617]. The NOP'd `YIELD` was measured with the other lanes parked in `WARPSYNC.ALL`, and it can starve a lane that must run to produce the awaited arrive [E0607].

### 39. Split big DSMEM tiles over per-warp mbarriers, and push with bulk copies on an SM that also streams to global

*B200, 2-CTA clusters.*

Above about 2 KB a DSMEM handoff is bandwidth, 155.6 + bytes / 21.41 cycles from tile ready to master awake [E0607]. So give each consumer warp its own mbarrier, so that it starts when its slice lands, and split the tile so that each CTA finalises the half it receives. The SM's store port is shared, and `STAS`, the `st.async` instruction, starves `STG` while bulk DSMEM copies split the port evenly with it [E0607], so an epilogue that streams `STG` should push with bulk copies [U: inference]. [clusters](clusters.md) owns the bandwidth numbers.

**How.** Arm one receive mbarrier per consumer warp with `expect_tx` for its slice. Each sending warp pushes its slice with `st.async`, or with `cp.async.bulk.shared::cluster` from local shared memory when its SM also streams `STG`, and a bulk copy is waited on through its own mbarrier [E0607]. Never chase `ld.shared::cluster` loads on an SM streaming `STAS`. Spread sends over 32 lanes of 4 B below 1 KB only, where the cost is the signal [E0606, E0607].

**Payoff.** At 64 KB over 16 warps, per-warp barriers give 3,474 against 5,295 cycles one way, and reduce-scatter costs 267 cycles at 2 KB and 2091 at 64 KB [E0607]. Beside `STAS`, `STG` keeps 0.09-0.30 bytes per cycle, while beside bulk copies it keeps 13.8-16.4, an even split [E0607]. Per-warp barriers also hold an `.acquire.cluster` wait's `CCTL.IVALL` under 4 cycles, against 24-76 when 16 warps wake on one barrier [E0606, E0607].

**Limits.** No real epilogue was timed either way. A remote load to the TPC peer costs 193 cycles alone but about 18,360 in a batch with `STAS` streaming on the reader's SM [E0607]. In 13 of 14 GPC instances six SMs could send at most about 118 bytes per cycle in total [E0607].

### 40. Wait on the mbarrier init's read scoreboard, and never split a warp's arrivals over barriers

*B200, B300 and GB202 for the init rule. Needs hand-written SASS.*

The `SYNCS.EXCH.64` init reads its value pair late, so an unguarded overwrite of its sources within 3 cycles changes the stored word, and with eight CTAs per SM some up to 8 cycles later did too [E0596]. E0584 found the arrive address, transaction count and wait parity read at issue, which would make a wait on them wasted, but E0596 contradicted the same instrument for the init and could not explain why, so test before you drop those waits [E0584, E0596]. Arrivals retire at about 0.5 arrive instructions per cycle per SM across all barriers, and a whole-warp arrive folds into one [E0473, E0584]. [ordering-and-atomics](ordering-and-atomics.md) owns the mbarrier rules.

**How.** Arm a read scoreboard on the init and wait it at stall 2 or more before rewriting its source registers, because stall 1 did not protect it [E0596]. Treat dropping the read-scoreboard waits of `SYNCS.ARRIVE`, the `expect_tx` forms and `SYNCS.PHASECHK` as an experiment, not a default. Make every lane of a warp arrive on one barrier, and if arrivals bind, cut the arriving warps, because a warp-aligned split gives no relief [E0584]. The baseline's stale `ld.shared` reaches up to 32 adjacent barriers [E0584].

**Payoff.** Avoiding a `tid % 8` split over eight barriers is worth about seven times, 3465-3504 against about 502 cycles per phase for 1024 threads [E0473]. The init rule is correctness, and the saved arrive waits are not measured.

**Limits.** The stale-load window was measured with one CTA per SM on B200 [E0584]. The `tid % n` mechanism was not isolated [E0473].

### 41. Break the poll-loop traps of ptxas and L2, and, as an expert option, replace the consumer's acquire with strong loads

*B200 and B300. The expert option needs hand-written SASS and is outside the PTX memory model.*

In a loop with no other memory operation and an unchanging address, ptxas emits a weak, `.nc` or `.cg` poll load once before the loop, even inside `asm volatile` with a `"memory"` clobber, so the loop spins on its first value [E0616, U]. `.cg` compiles to the strong `LDG.E.STRONG.GPU`, but the PTX load is weak, so it is hoistable. A 1- or 4-byte write into a line missing from the receiver's L2 does not bring the line in, so its first read pays a DRAM fill [E0616]. [multi-gpu](multi-gpu.md) owns these traps.

**How.** Poll with `ld.relaxed.sys` or `ld.volatile` across GPUs and `ld.relaxed.gpu` within one, and check that the `LDG` sits inside the loop. Pre-touch each receive buffer from its home die. The expert option, for a consumer whose L1 holds reusable read-only data, keeps the producer's release, replaces the exit acquire with a strong relaxed load, and reads every cross-SM word with `LDG.E.STRONG.GPU` issued after the branch on the polled value. Delete the `CCTL.IVALL` after a compiled `ld.acquire` with KernelBox `sass_textedit`, and audit every later load of cross-SM data for a plain `LDG.E` or `LDG.E.CONSTANT`.

**Payoff.** A pre-touch spares each partially written line's first read about 165 ns [E0616, U]. On B200 under saturation, dropping the consumer's fence.acq_rel and its CCTL.IVALL cut the p50 of a 128-B handoff from SM 0 to SM 1 from 992-1,024 to 736-760 ns [E0630]. In E0633's harness the same change saved 192 to 256 ns of p50 between saturated SMs of one die and 416 to 432 ns across the dies [E0641]. In hand-written SASS, a poll that keeps four flag loads in flight and issues its 256-bit payload loads on the first hit, before draining the others, reached 688-704 ns, and an epoch packed into every 16-B chunk in place of a flag reached 240-288 ns for 16 B and 336-368 ns for 128 B [E0631]. At 20.0 TB/s of background traffic, a flag on a light L2 slice had a one-way p99 of 353.0 ns against 566.5 ns on a line of unmeasured slice class, the means of two runs whose gaps were 202 and 225 ns [E0636]. The two flags were chosen to share the nearest of eight evenly spaced die-0 probe SMs, which is not a measured L2 port [E0636]. The expert option also avoids an L1 refill of about 1.1-1.2 thousand cycles per barrier for a 32-lane re-touch of 16-64 KB [E0404, E0409] and an acquire of 282.7 cycles on B200 and 304.2 on B300 [E0408]. A whole barrier built this way was not measured.

**Limits.** The expert option rests on one cell in two runs on B300, one warp per CTA with an L2-resident payload, where a strong re-read returned the new 4104 and a plain one the stale 0, with a plain-`STG` producer and no `CCTL` [R0029 B300]. The producer's release is an inference, because an unfenced flag on another line was early in 7.1-16 % of heavy-load NVLink sightings [E0617, E0618] [U: inference]. One plain or `.nc` load of cross-SM data breaks it, because plain loads stay stale until the kernel ends [E0405]. The hoisting witness tested only `ld.relaxed.gpu` among the relaxed forms.

### 42. Home each flag on its poller's L2 side, and write a two-sided flag into a far-homed line as a full 32-byte sector

*B200 and B300, measured on B300 and on one B200 pair.*

A flag's latency is set by the side its line is homed on. In one 70-SM MPS partition a flag round trip took 918-994 cycles homed on the SMs' side and 1626-1764 homed on the far side [R0030 B300]. A write into a far-homed line leaves a fast copy on both sides if it covers a full 32-byte sector, so a flag both sides poll, such as a grid barrier's generation word, belongs in a line homed opposite its writer [R0054 B300]. [placement](placement.md) owns side placement.

**How.** Find a line's side with `page_side` and `side_hash`, side = `page_side[page]` xor parity(addr & 0x1EF000) for the 2 MiB page index, or allocate with `place: side0` or `side1`, and take each CTA's side from the `sm_side` fill or `%locality_domain_id` on CUDA 13.5 [U: KernelBox]. Write a two-sided flag as 8 lanes of 4 B with the sequence number in every word. Between GPUs keep each end off die 1, and keep the other die's SMs off lines that atomics update [E0610].

**Payoff.** A side-1 poller saw a side-1-homed flag 160-192 ns sooner than a side-0-homed one [R0054 B300], and since the writer and the poller sit on the same dies in both cells, the timer offset cancels [U: inference]. Round trips need no cancellation, 918-994 against 1626-1764 cycles [R0030 B300]. Between B200s, against every end on die 0, putting one end on die 1 adds 135-150 ns, while polling one flag from across its home adds 347-383 ns [E0609].

**Limits.** B300 with MLOPart and MPS active, one writer on side 0, timed at a 32 ns `%globaltimer` quantum, so the writer-side poller's 256 against 224-256 ns is no resolved loss [R0054 B300]. Every other cross-die one-way cell carries an unmeasured timer offset. A sector written as two 16-byte lanes was not measured, and the home is drawn per 2 MiB page.

### 43. Lay out contended atomic counters by dispatch index, eight u32 per 32-byte sector and one group per index

*B200 and B300.*

A global atomic runs in a unit chosen by address bits 10 and up plus bit 8, and the words of one 32-byte sector add in parallel [E0496, E0482]. For n contended sectors with at most m sharing an index, the rate is about r1 times n over m, r1 being 11.9 ± 1.9 whole-GPU ops per SM-clock cycle on B200 and 11.7 ± 2.0 on B300, exact up to n over m of 8 [E0497]. That r1 is for full sectors of eight contended words. The same eight words spread one per sector over eight lines ran 6.3 times slower on B200, 1.77 against 11.08 ops per cycle, and 6.6 times on B300 [E0482]. So one counter per 128-byte line, the false-sharing instinct, is among the worst layouts. Pack eight u32 counters per sector and give each group its own index. [ordering-and-atomics](ordering-and-atomics.md) owns the atomic rates.

**How.** Use an explicit stride such as `u32 ctr[G][256]` with only `ctr[g][0..7]` used, which puts group g at 1 KiB times g, and put a second group 256 B into each block to flip bit 8. Spread one warp instruction's lanes over the eight words of one sector, as E0482 did with k = gtid % 8. With many groups, avoid strides of 4 to 16 KiB, which lost 2 to 3 times at 64 sectors [E0496], while with four groups 1 KiB and 4 KiB strides both ran at full rate [E0482].

**Payoff.** For 32 contended counters, four full sectors 4 KiB apart run at 50.12 whole-GPU ops per SM-clock cycle on B200 and 43.61 on B300, against 8.92 and 8.05 on 32 lines at 128 B, about 5.6 and 5.4 times [E0482]. Only B200 swept the spacing, and every stride from 1 KiB to 64 KiB ran at 49.8 to 51.3 there [E0482]. At 64 sectors on B200 a 1 KiB stride gives 518 against 191 at 8 KiB [E0496].

**Limits.** Contended `ATOMG` with the whole grid issuing, because same-line `REDG` ladders are void at 8 or more words per line [E0482]. Four counters on four pages beat four in one sector, 4.04 against 3.51, so apply the n over m model rather than always packing [E0482]. GB202 is untested.

### 44. Accumulate a contended total in fixed-point integers, and never let a float atomic become a CAS loop

*B200 and B300.*

With the whole grid on one word, a returning f32 atomic on B300 runs at 0.35 whole-GPU ops per SM-clock cycle against 0.92 for u32, about 2.6 times slower, while uncontended they cost the same [E0375]. The single-word REDG figures date issue and not retirement, so they do not rank the forms [E0375, E0373 erratum]. A fixed-point u32 or u64 accumulator recovers the integer rate, sums bit-exactly in any order, and integer is the form the census found ptxas accepting for a `red` into DSMEM, which did not test scalar float [E0606]. A lock-free CAS loop on one word at 2048 threads is about 570 times slower than the hardware atomic on B300 and about 450 times on B200 [U: re-analysis of E0375], and nvcc turns shared f32, `__half2`, `__nv_bfloat162` and 64-bit atomics into an `ATOMS.CAST.SPIN` retry loop [E0367]. [ordering-and-atomics](ordering-and-atomics.md) owns these rates.

**How.** Pick a scale from the value range and the number of contributions, accumulate with `red.global.add.u64`, or `red.async.add.u32` into a peer, and convert once at the end. Spread the total over packed partial words as the counter-layout trick says. In a CTA, reduce floats in registers and write shared memory once. A shared counter that only counts should use a return-free 32-bit +1, which ptxas lowers to the warp-aggregating `ATOMS.POPC.INC.32` [E0367]. A packed `f16x2` or `bf16x2` RED adds lane-wise, so it suits only two independent low-precision sums.

**Payoff.** About 2.6 times the rate on one word, 0.92 for a returning u32 against 0.35 for f32 on B300 [E0375]. `ATOMG` over 4096 lines reaches 127.15 on B200 and 118.88 on B300 [E0373, E0374]. With all 32 lanes on one shared word, a return-free +1 compiles to the warp-aggregating `ATOMS.POPC.INC.32`. On RTX PRO 6000 it drained at 2.00 cycles per warp op, as cheap as an LDS, while the general `ATOMS.ADD` form that reading the old value forces cost 21.06, about 10 times as much [E0367]. On B200 and B300 the same probe's bursts fit in the MIO queue, so it shows only that both forms are accepted at 2.00-2.81 cycles, not how fast they drain, and there a contended `ATOMS.ADD` round trip takes 88 cycles against 26 uncontended [E0367].

**Limits.** The gain needs many SMs on one word. f32 and u64 were measured on B300 only, and the CAS loop at 2048 threads [E0375]. The hot-word rate follows the L2 clock under a power cap [E0588].

### 45. Size persistent cluster grids to the scheduler's fixed domains, and use a cluster only for DSMEM or multicast

*B200 and B300, at one CTA per SM.*

The cluster scheduler offers seven domains of 18, 18, 18, 18, 20, 20 and 20 SMs, a 10-SM domain `0 1 16 17 32 33 48 49 64 65`, and SMs 142-147 for pairs only [E0518]. Capacity is the sum of floor(domain size / C), so 22 six-CTA clusters fill 132 SMs and 7 clusters of 12 or 14 CTAs fill 84 or 98 [E0518]. A cluster buys no bandwidth, because eight cluster CTAs reading one L2-resident buffer match eight CTAs pinned by `%smid` within 0.6 % [E0506]. [placement](placement.md) owns the domain map.

**How.** Use a large cluster only for DSMEM or multicast, and otherwise pin a plain grid by `%smid`. Measure the capacity with a probe launch that records `%smid`, and assert it at launch, because `cudaOccupancyMaxActiveClusters` was never checked against it [U]. Give idle SMs a concurrent non-cluster kernel. Never add `__cluster_dims__(1)`, which breaks the TPC pairing [E0406].

**Payoff.** C = 12 idles 64 of 148 SMs and C = 14 idles 50, computed from the capacities [E0518]. On B200, die-aware dual queues let both dies read each shared weight tile together, in a persistent tcgen05 GEMM larger than L2. With equal work per task, they took 9.8 to 9.9 % less time than one index-order queue on all 148 SMs [E0636]. On a board with 74 SMs per die they took 11.07 to 11.62 % less with the 140 base SMs alone [E0644]. There the 8 supplemental SMs saved a further 0.69 to 1.09 % as workers and 0.15 to 0.88 % as L2 prefetch helpers, both inside the 3 % that the record counts as about zero [E0644]. Against static assignment over the 140 base SMs, adding the 8 supplemental SMs as workers took between 1.8 % less and 3.5 % more time, depending on the workload and how tasks were assigned [E0636]. [placement](placement.md) has the details.

**Limits.** Two boards each of B200 and B300. At two CTAs per SM some of SMs 122-141 join the large domains [E0518], and MLOPart's 70 SMs per side change the picture [U]. Recheck on a new driver. GB202 holds ten 16-CTA and twelve 12- or 14-CTA clusters [E0406, E0518].

### 46. Hand data between GPUs in fence-free LL words, a 4-byte epoch in every 8-byte word loaded as .v2.b64

*B200 pair on NVSwitch.*

The fenced recipe the PTX ISA guarantees, a `fence.release.sys` and a counter per quarter, is slow, probably because all 148 producer SMs fence at system scope at once [U: inference]. LL-style words, as in NCCL's LL protocol, put 4 payload bytes and a 4-byte epoch in each 8-byte word, and keep the PTX guarantee word by word with no fence [E0618]. What matters is the element size, the equality test and reading every quarter at once. [multi-gpu](multi-gpu.md) owns the protocols.

**How.** Store word pairs with `st.relaxed.sys.global.v2.b64` and load every pair of every quarter with `ld.relaxed.sys.global.v2.b64` before the first compare, because a `.v4.u32` load of the same words is a mixed-size race that voids the guarantee [E0618]. Accept a word only when its epoch equals the generation, since a later epoch appears only if the hand-back failed [E0618]. Reuse a buffer only after a hand-back, whose guaranteed form is a `.sys` release from every consumer CTA and an acquire on the producer [E0618]. E0618 reused its two buffers only behind its go barrier, and the PTX ISA does not promise a fence-free ring. Put a deadline on every wait.

**Payoff.** At S = 4, counted from the go, all four quarters were known in 4.80-4.83 µs under light load and 4.23 µs quiet, against 13.58-13.63 and 11.18 µs fenced, which is 2.6 to 2.8 times faster [E0618]. Quarters 1 to 3 followed quarter 0 in 640-766 cycles, against 3,111-6,256 one at a time [E0618].

**Limits.** Two B200 NV18 pairs across S = 1 to 32, nothing on B300. The LL read of every quarter at once, P5A, did not fit at S = 6 [E0618]. Reusing a P5A buffer needs the consumer CTA to join its warps with `__syncthreads()` before warp 0 hands the slot back. Without the join, consumers timed out after 100 ms at ring sizes 2 and 3 in both runs, while with the join and no `.sys` fence both runs passed [E0624]. Under heavy load, with one warp per consumer re-polling every chunk, Z_HYBRID, a protocol-Z kind that polls quarter 0 alone and then reads quarters 1 to 3 at once, finished all quarters fastest at S = 32, in 63.03-66.59 µs [E0629]. At S = 4 it trailed a kind that issues every load of a round before reading any, 22.02-31.47 against 20.99-29.29 µs, but led in E0624, 55.35-55.84 against 58.84-59.18 µs [E0624, E0629]. LL words move 2.4 times that kind's NVLink bytes [E0618]. A program that also runs a protocol-Z kind loses the guarantee [E0618, U].

### 47. Back off with nanosleep requests of 2^k - 1 ns, capped at 32767 ns

*B200, B300 and GB202.*

For requests of 32 ns to 32768 ns, `nanosleep` delivers the next power of two above the request, so a request of exactly 2^k sleeps 2^(k+1) ns [E0431]. On B200 a 1024 ns request sleeps 2046.9 ns while 1000 ns sleeps 1022.8 ns [E0431]. So a doubling backoff from a power of two overshoots twofold at every step, while 2^k - 1 delivers 2^k. Requests of 1-16 ns hit a floor of 43.5 ns on B200, 38.9 on B300 and 32.6 on GB202 [E0431]. [clocks](clocks.md) owns the curve.

**How.** Back off through the immediates 63, 127, 255 and so on up to 32767 ns, written as an unrolled ladder selected by a level counter, or verify a register-operand `nanosleep` against `%globaltimer` first. Use `nanosleep(1)` for the shortest pause. Above about 32 µs spin on `%globaltimer` instead, because past about 131 µs the request no longer controls the delay, and on B200 262144 ns sleeps 182.3 µs against 224 µs for 131072 [E0431].

**Payoff.** Each power-of-two request sleeps 2.0 times the request [E0431]. Halving each delivered step is computed from the law and was not run as a backoff [U: inference].

**Limits.** Immediate operand, one warp alone on its SM [E0431]. The register form, several sleeping warps, the knee, a 31 ns request and `nanosleep(0)` were not measured.

### 48. Under a power cap the SM and L2 clocks separate, so budget L2-bound work in L2 cycles or ns, and tune in the sustained state

*B200 and B300.*

A dense bf16 GEMM burst drove B200 into its 1000 W cap at 1016-1368 MHz [E0599, E0588, E0589]. Under the cap B300's SM clock falls by 42-47 % and its L2 clock only by 20-22 %, all-hit L2 read bandwidth follows the L2 clock [E0588, E0546, E0589], while the DRAM clock read 3996 MHz at boost and under a clock lock but was not measured under the cap [E0546]. So an L2 budget in SM cycles from a boost run is wrong under a cap, and on B300 already at boost, where the L2 runs at 0.971 of the SM clock [E0546, E0589]. [clocks](clocks.md) owns the clock domains.

**How.** Read `SR_CLOCKLO` and `SR_GLOBALTIMERLO` on each SM across a window of at least 1 ms, because 5 µs windows show a 38 % excursion that does not exist and GPCs differ by 0.02-1.44 % [E0415, E0560, E0608, E0615]. Tune after at least 100 ms of the same load, because B200's tensor clock settles by about 100 ms and cap recovery takes about 40-100 ms [E0591, E0599, E0588, E0589]. Quote L2-bound budgets in L2 cycles or ns, and re-run tile sweeps capped if production runs capped.

**Payoff.** Taking 1965 MHz for the 1.8434 GHz tensor clock overstates B200's bf16 peak by 6.6 % [E0599]. That clock is for uniform 1.0 operand fills, and a random-data GEMM at the power cap runs lower still [E0588, E0589]. B300 capped runs the SM at 1085-1380 MHz and the L2 at 1546-1685 MHz [E0588, E0589], an L2-to-SM ratio of about 1.12-1.55 [U: inference]. That capped kernels want other tiles is a hypothesis.

**Limits.** Boards with no clock lock, and only a synthetic GEMM burst was capped. DRAM bandwidth under the cap and what selects the L2 clock mode are open.

### 49. On RTX PRO 6000, spell TMA as .shared::cta, give each writer its own SM pair, and pull DSMEM

*RTX PRO 6000 (GB202, sm_120a) only.*

- **A `.shared::cluster` TMA destination costs about 106 cycles more per copy in a burst of 1 KiB bulk copies, even into the CTA's own shared memory** [E0602]. It compiles to a run-time rank check with a call fallback, its rings run at 0.81-0.84 of the `.shared::cta` rate, and copies of 32 KiB or more complete within 7 cycles of each other [E0602]. Write `.shared::cta`.
- **Small grids land on consecutive smids**, one SM pair per GPC, so CTAs 2k and 2k+1 share the about 32 bytes per cycle of writes of pair {2k, 2k+1} and get 16 each [E0603].
- **On the Workstation Edition a DSMEM push won at 128 B, and a pull that signals with `st.async` from 2 KiB to 64 KiB.** A push by STAS took 929-955 cycles at 128 B against 1,188-1,194 for a pull. The pull took 1,734-1,787 cycles at 2 KiB and 21,450-21,528 at 64 KiB, in clusters of 2 and 4 CTAs [Workstation Edition, E0639].
- **Two to four TMA pipelines of depth 2 reach the SM's 32.0 bytes per cycle**, while one pipeline saturates at 19.7-20.2 bytes per cycle at depth 4 to 8, and 16-B rows stop at 16.0, board edition not recorded. Single copies of 1 to 64 KiB had 0 bad words [E0639].
- **The `.sys` fence costs 867-875 cycles** from one SM, across its acq_rel, sc and membar.sys forms, against 3.0-3.3 thousand on B200 and B300 [E0404, E0471].

[memory-hierarchy](memory-hierarchy.md) owns the write-pair rule and [placement](placement.md) where CTAs land.

**How.** For a store-heavy grid with fewer writers than half the SMs, force one CTA per SM through the shared-memory request and let only even `%smid` write while the rest exit. Fill new GPCs with readers before filling one, because a GPC caps L2 egress at 257-265 bytes per cycle and reads never merge [E0520]. Pull DSMEM transfers of 2 KiB or more with pipelined `ld.shared::cluster` and an `st.async` signal [Workstation Edition, E0639]. Do not port side-placement logic, because GB202 shows no clean near and far split for atomics, from one probe [E0495, E0372], and its L2 read latency, board edition not recorded, was single-peaked in four sampled SMs [E0639]. Size for 24 CTA slots, 48 warp slots and 101,376 B of dynamic shared memory [E0452], and use only R0 to R(N-3) of N declared registers [Workstation Edition, E0639].

**Payoff.** A writer with its own SM pair gets 32 bytes per cycle against 16 when it shares one [E0603], and on the Workstation Edition 8 writers on even SMs got 31.6-32.0 each, while 94 even SMs writing L2-resident data got 19.61-19.64 each, 5.34-5.35 TB/s in all [Workstation Edition, E0639]. A 64 KiB DSMEM pull moves 3.04-3.06 bytes per cycle against 1.89-1.90 for a push [Workstation Edition, E0639]. The smid gate's end-to-end gain was not measured.

**Limits.** B200 shows no pair sharing [E0602]. Once most SMs write, a chip ceiling binds: about 8.5-9.0 bytes per cycle per SM, 3.93 TB/s, for L2-resident writes on the Server Edition [E0462]. With all 188 SMs writing 188 MiB, more than the L2 holds, the Workstation Edition reached 1.68-1.69 TB/s [Workstation Edition, E0639], against 1.54 TB/s of DRAM write bandwidth on the Server Edition [E0463]. No run had 94 consecutive writers or 188 L2-resident writers [E0639].

## Where to look for the next trick

The tricks above share six patterns, and each points at places where more are likely to hide. A
pattern tells you where to measure, not what you will find.

- **The tools' model against the silicon.** ptxas and the lab's scheduler space instructions from
  tables, and the tables are conservative or mined from compiled code. KernelScope models R2UR
  before an MMA at 13 to 32 cycles where an R2UR needed 6 for D's address [E0590, E0640] and 7
  for the B descriptor's high word [E0640] (trick 17). ptxas pads a same-accumulator
  HMMA pair to 20 cycles where 15 suffice (trick 16). A table mined from compiled code cannot see
  the stale band below 4 cycles at all [E0053, E0056]. Wherever a table and a measured edge
  disagree, there is a spacing to win, and a hazard if you guess, so measure the edge on the chip
  before you lower it.
- **Encodings nobody emits.** Some fields decode, run and change results although no compiler sets
  them: idesc bit 31 for K=96 on B300 (trick 13), the 96-byte swizzle bit (trick 32), and format
  code 0 for int4 (trick 23). [tcgen05-isa](tcgen05-isa.md) and [legality](legality.md) list what
  decodes, and a `.word` row lets you try a field. Only a run on the chip shows it legal, and a
  field that one chip ignores silently changes the results on another.
- **The resource that is really shared.** Many limits sit on a unit the programming model hides:
  - the register read ports of an SMSP (trick 11);
  - the XU of an SMSP, and B300's one fp64 unit per SM (trick 2);
  - the instruction fetch of a TPC (`sm ^ 1` shared L1I on B200 [E0634]);
  - the write port of an RTX PRO 6000 SM pair (trick 49);
  - the TMA engine's cycle per 128-byte row piece (trick 25);
  - the atomic unit that address bits select (trick 43);
  - the L2 slice that the hash selects (trick 36).

  Ask which unit an op really occupies and what else occupies it, then move work between units,
  warps or SMs. A 1:1 mix of the op with one op of each pipe shows which unit it shares, as E0524
  did for the FMA sub-pipes [E0524].
- **Placement is a free variable.** Where a line is homed, which die holds a buffer, which SM runs
  a CTA and which warp slot a role gets are all choices, and most kernels leave them to chance.
  KernelBox measures them with `page_side` and `sm_side` and sets them with `place` and `exec_side`
  [U: KernelBox], and tricks 2, 33, 34 and 42 turn them into speed.
- **Exact safety rules let you delete caution.** Knowing which operands an instruction reads late
  (tricks 24 and 40), which scoreboard covers which result (trick 9) and which arrive orders which
  store (trick 37) lets you drop waits, fences and acquires that a careful compiler keeps. The same
  precision exposes defaults that are unsafe, such as CUTLASS's default remote arrive (trick 37).
- **The chips invert each other's recipes.** fp64 is fast and spaced by stalls on B200 but slow and
  scoreboarded on B300 (tricks 9 and 10). Multicast pays for two receivers on B200 and B300
  (trick 30) but is a driver call on RTX PRO 6000. On B200 a one-way DSMEM push was fastest at
  128 to 512 B and a reduce-scatter beat it from 2 KB, with no pull timed [E0607], while on RTX
  PRO 6000 a push won at 128 B and a pull that signals with `st.async` from 2 KiB [Workstation Edition, E0639], so B200
  probably wants a push where RTX PRO 6000 wants a pull (tricks 37 and 49) [U: inference]. Derive
  each design from the chip's own facts rather than port it.

### Hypotheses nobody has measured

Each of these combines facts in a way no record tested. Treat each as a question worth one cheap experiment, not as a recommendation.

1. **Decode from L2 rather than DRAM.** A decode loop bound by weight bytes is limited by where the weights come from. All 148 SMs reading L2-resident data in one synchronised window moved 20.1-21.6 TB/s on B200 [E0589, E0635, E0649], against 7.33-7.38 TB/s for plain loads of a 1 GiB DRAM stream [E0348]. Home-side reading keeps most of a 118 MiB set in L2 (trick 33), so an MoE layer whose active experts fit that set might run at the L2 rate [U: inference]. E0635 measured only residency and bandwidth for such a set, 6,484-6,581 GB/s placed against 5,522-5,546 GB/s die-blind at five CTAs per SM, with no expert routing [E0635]. The STTM-fed TS loop of trick 12 could eat far more, about 68.5 TB/s at 148 SMs, computed from [E0553], so the bytes still bind. Test it by timing one routed expert set against an unplaced one in one dispatch.
2. **SHARP crossovers beyond two GPUs, and collectives beyond 32 tokens.** On two B200s, direct P2P AllReduce beats one-shot NVLS multimem at every size from 4 KiB to 32 MiB [E0623], and trick 46's Z_HYBRID protocol was compared only with other P2P protocols up to S = 32 [E0629]. The NVLS and SHARP fan-in crossovers on 4 or 8 GPUs, trick 46's P5A read beyond S = 32, multimem beside 256-bit LDG.sys loads and adaptive backoff across GPUs are unmeasured ([multi-gpu](multi-gpu.md)).
3. **A whole decode loop on B300.** Int8 and int4 tcgen05 GEMMs (tricks 22 and 23, with K = 96 for int4) were each measured alone on B300 [E0638], and a 2-way synced TMA prefetch ring (trick 35) only on B200 [E0635]. On a B200 with 74 SMs per die, supplemental SMs as prefetch helpers saved 0.15 to 0.88 % in trick 45's GEMM, which the record counts as about zero [E0644]. No multi-layer Llama decode that combines these with weight streaming has been timed end to end.
4. **Rubin hardware timings.** Only compiler and disassembler metadata exist for sm_107a, so its SASS latencies, tcgen05 rules and L2 topology are unmeasured on silicon ([chips](chips.md)).

When an experiment pays, seal it as a record under the owning tree's protocol, so that the wiki can
cite it and the next kernel can build on it ([methodology](methodology.md)).
