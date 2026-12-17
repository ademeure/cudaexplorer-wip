---
updated: 2026-12-17
sources: uarch-wiki/issue-and-stalls.md, uarch-wiki/ninja-tricks.md
---
# Issue and stalls (B200, B300, GB202)

Owns control word, stalls, scoreboards, edges, fetch, branches, warp scheduling, barriers. Rates, XU, fp64: [pipes-and-rates](pipes-and-rates.md).

SMSP = one of 4 scheduler partitions per SM. One warp, warm loop, empty queues, B200 and B300 unless marked. Elapsed = issue distance in cy; SB = scoreboard; bit = no-yield bit 109.

## Hazards

- !! Stall field is 4 bits: authored stall 18 or 20 encodes stall 2 or 4 with the bit set, and nvdisasm accepts it [U: E0072 worklog erratum, unsealed]. Verify the encoded field.
- !! sm_100a, sm_103a: bit set allows stall 1-11 only, clear 0-15 [R0032].
- !! A stall below the dependency floor changes the value, never the time: IADD3, FADD, FFMA, IMAD chains exact at stalls 4-6, silently stale at 1-3 [R0002] (single B300 run); ptxas never emits 1-3 on a true RAW pair [E0053, E0056]. Occupancy is no protection: at 2-4 warps/SMSP stall-1 and stall-2 IADD3 chains stay partly stale [E0065, five architectures].
- !! Never emit stall 0: 33.000 cy/op with no load outstanding, and its correct values are the trap [E0597].
- !! A SB is a no-op on fixed-latency producers (ALU, FMA, HMMA accumulator, ISETP predicate): value stays stale [E0058, E0439, R0009]. A wait on a never-armed or quiescent SB passes at once [R0024].
- !! Arm-slip: with the bit set an arm is visible ~2 cy after issue [E0026], so a d = 1 wait binds the previous generation → stale read (can fault under deep MIO backlog) [E0022, E0062]. Bit set on the armer and the next instruction waits → armer stall ≥ 2 or one instruction between [E0026, E0438, R0009].
- !! Store read SB: d = 1 lets the overwrite into the store, d = 2 holds. Under store-queue saturation a read-scoreboarded STG with arming stall ≥ 4 stored another register's value (unexplained) → arming stall ≤ 2 [E0081].
- !! XU (MUFU, POPC, F2F, I2F) has no interlock; fixed 16 cy holds only for one warp with an empty XU queue [E0338, E0592]. Wait the write SB for every XU consumer.
- !! fp64 on B300 and GB202: an unscoreboarded result can overwrite a younger write to the same register; a ~60 cy gap before that write failed on GB202, longer gaps untried, so no safe pad is known [E0440] → write SB on every slow-fp64 op whose destination is rewritten. B200: the SB did not protect a close waiter → space by elapsed, edge 8 [E0594].
- !! Cross-side (ALU↔FMA) read at 4 cy returns neither old nor new in most layouts → use 5 [E0558, E0592]. B300: a bit-set MOV producer gave a cross-pipe consumer shifting garbage [R0034].
- !! 32-bit ISETP → @P guard needs 13 cy elapsed, and a waited SB reads just as stale [E0437]. UISETP after UIADD3 needs 4 cy elapsed, else a loop runs an extra lap [E0461-warpclock-lap-control].
- !! GB202: reserve gap 5 for IADD3→IADD3 and SHF→IADD3 [U: GB202, routes not observed]; MOV.64 to an odd pair raises ILLEGAL_INSTRUCTION [E0083]; long bit-clear stall rows in a hand-written loop tail can hang the SM, so write loop exits as ptxas does [E0074].
- !! Hand-written BAR: stall ≥ 6. An LDS right after BAR.SYNC or BAR.SYNC.DEFER_BLOCKING reads stale up to stall 4 with the bit set and 5 with it clear, on B200, B300 and a GB202 whose board was not recorded [R0055 B300, E0634, E0638, E0639]. Same floor: STS on B200 and B300, LDG on B200; B300 LDG held and fresh at every stall 1-10, one harness [E0634, E0638]. Workstation Edition, one 128-thread CTA, last warp 1,283-2,011 cy late: LDS, LDG, STS early below the same floor; under BAR.SYNC IADD3, MUFU.RCP, DFMA early at stalls 1-3, held from 4 (or the clock read 1 cy after them), CS2R alone early below the LDS floor, as in E0639 [E0639] [E0653]. A dense stall-1 BAR.SYNC with no barrier wait may not synchronise [E0435].

## Control word

Bits 105-125, same on every architecture measured; SB0-SB5 per warp [E0521, E0582].

| field | bits | meaning |
|---|---|---|
| stall | 105-108 | cy before this warp issues again |
| no-yield | 109 | 1 greedy, 0 fair switch point |
| write SB | 110-112 | armed on result write, 7 none |
| read SB | 113-115 | armed on operand read, 7 none |
| wait mask | 116-121 | SBs to wait on before issue |
| reuse | 122-125 | keep slot A (122), B (123), C (124) |

- Bit clear: stall 1 or 2 → 2 cy, 3 → 3, s ≥ 4 → s [R0001, R0002]; ≤ 1 issue per 2 cy per warp, ILP does not raise it [E0380]. Bit set: not truncated (8 → 8.000 cy/op) [R0010], 1 issue/cy, cy/op = max(1, max over pipes P of f_P / acceptance_P) [E0384].
- Predicated-off op costs its issue and pipe slot: IMAD false guard 2.00 cy/op [E0428, E0433].

More: stall-0 costs per class and with a load outstanding → [uarch-wiki](../../uarch-wiki/issue-and-stalls.md#stall-0); ptxas no-yield statistics → [uarch-wiki](../../uarch-wiki/issue-and-stalls.md#the-no-yield-bit)

## Scoreboards

| producer | write SB + wait protects? |
|---|---|
| LDG, LDS, LDC | yes |
| XU | yes; B300 resolves in ~18 cy [R0003] |
| fp64 | B300, GB202 yes: DADD round trip 44 cy on B300 [R0004]; B200 no |
| ALU, FMA, HMMA accumulator, ISETP predicate | no |
| DSETP predicate | B300 [R0015], GB202 [E0063] yes; B200 untested |

- Waits are counters: one wait drains N arms on one index [E0073 GB202, U: B200 and B300].
- Bit clear: d = 1 safe for a solo warp [R0009, E0438]. d = 2 safe everywhere, even ~72 loads in flight per SM [E0073, E0077, E0078, E0080].
- XU with 8 or 32 ops queued (tested launches, not safe distances): B200 clean from 20; B300 MUFU.RCP and I2F stale through 24, clean 28-32 [E0592, E0577].

More: XU clean points per chip and launch, fp64 SB by operand form, ptxas arm-distance corpus → [uarch-wiki](../../uarch-wiki/issue-and-stalls.md#scoreboards)

## Dependency edges

Edge = smallest unwaited elapsed giving the new value; (a, b] = old at a, new at b. Base: 4 within a pipe side, 5 across ALU and FMA sides [E0558]; for ALU and FMA producers, 1-3 cy reads old, and 4 across sides usually reads neither [E0558, E0592]. Exceptions: IMAD.WIDE.U32 low word → MOV at 3 [E0592, E0595], → address at 1 for a solo warp on B300 [R0033].

| producer → consumer | edge (cy) | tag |
|---|---|---|
| IMAD.WIDE.U32 high → IADD3, MOV | 5 | [E0592, E0595] |
| IMAD.WIDE.U32 high → address | fault at 4, pass at 5 on B300 (raw output not kept) | [R0033] |
| IMAD.WIDE.U32 high → STG data | 4; 3 on GB202 | [E0595] |
| ISETP → @P guard or @P0 BRA | 13 (stale at 12) | [E0437, E0592] |
| ISETP → predicate as data (SEL) | 4 on B300 | [R0005] |
| UISETP → BRA.U | 8 on B300, stale at ≤ 7 | [R0013] |
| DSETP → @P guard | 14 on B200; 51 on B300 without SB, one run | [E0595, R0015] |
| UIADD3 → `[R.U32+UR]` (`LDG`, `STG`, `ATOMG`) | 8 on B200; B300 measured for STG only, 8 | [E0573, E0634] |
| R2UR → `[R.U32+UR]` (`LDG`, `STG`, `ATOMG`) | 12 on B200; B300 measured for STG only, 12. Bit set: stall 12 does not encode → stall 8, then a NOP of stall 4-6, 12-14 cy in all, gave the new address | [E0573, E0634, R0032] |
| HMMA accumulator → itself | 15 on B200, B300; GB202 fresh at stalls 1, 4, 8, mechanism unmeasured | [E0534, E0392, R0008] [E0653] |
| HMMA result → non-tensor | (12, 15] B200 with MOV; 14 on B300 with FADD | [E0033, R0023] |

- Stall 13 on the ISETP suffices when the guarded op follows directly [E0437, R0005].

More: MOV and MOV.64 edges, IMAD.WIDE low-word rows, IADD3 and LOP3 → STG or IMAD.WIDE rows, GB202 HMMA, emission floors, contention → [uarch-wiki](../../uarch-wiki/issue-and-stalls.md#dependency-edges); predicate tables → [uarch-wiki](../../uarch-wiki/issue-and-stalls.md#predicates)

## Instruction fetch and branches

- B200, B300: resident loop 1.000 cy/op for 512 B to 16 KB bodies; above a body in (5120, 6144] B each lap costs a flat 19 cy more [E0385]. B200 warm L1I: 24-32 KiB, shared by the two SMs of a TPC. At 1 warp/SMSP, 16 and 24 KiB loops run 1.004-1.007 cy/op, 32 KiB 1.194-1.383 by body; a sibling SM running an unshared 96 KiB loop slows a 24 KiB loop to 1.51-1.62 cy/op at 2 warps/SMSP and a 32 KiB loop 2.07-2.28 times at 1 warp/SMSP [E0634]. B300 warm L1I: a 24 KB body fits, 32 KB misses (1.15-1.20 cy/op), the same knee as B200 [R0051, E0634], see T3.
- One-shot code runs ~3.0 cy/op on B200, ~2.41 on B300 [E0385]; never call it an issue rate.
- Untaken branch: issue slot only [R0022, R0050]. B300 uniform taken branch to a resident target: 8-cy redirect, 9 when a forward target sits at offset 112 mod 128 [R0050]. Taken BRA to the next instruction: 10.56 cy [E0435].

More: B300 cold fetch and startup, warm creep, GB202 fetch and pairs → [uarch-wiki](../../uarch-wiki/issue-and-stalls.md#instruction-fetch); branch alignment → [uarch-wiki](../../uarch-wiki/issue-and-stalls.md#branches)

## Warp scheduling and barriers

- Occupancy hides memory latency but does not time-share dense compute fairly. B300 greedy dense ALU pairs run sequentially or nested inside a straight-line window of 128-512 MOVs [R0046]. Looped over 64 laps, 2 IADD3 warps/SMSP on B200 and B300 finish together, but at 8 warps/SMSP the first finishes at 2.25x solo and the rest straggle, several progressing at once, neither fair nor one at a time [E0387] [U: re-analysis of E0387 raw data]. GB202 drains dense warps a pair at a time [E0387]. Check per-warp windows overlap before quoting a multi-warp rate.
- Fair mode, B300: two ALU-pipe warps on one SMSP at stall 2 total ~0.53 op/cy, the ALU pipe's 1 per 2 cy per SMSP [R0046, R0041].
- SMSP = SR_VIRTID mod 4, not CTA-local warp index [E0592]. Start order is not warp-id order [R0040, E0071]. Warp slots per SM: 64 on B200 and B300, 48 on GB202 [E0412, E0413, E0452].
- BSSY + BSYNC around a non-divergent body: 15.1 cy on B200 and B300 [E0386]. B200, warp-uniform `cond` true on 24 of 32 laps before `__shfl_sync`: plain `if (cond)` (BSSY, BSYNC) 107.53-108.01 cy per lap vs `__all_sync(0xffffffffu, cond)` (VOTE.ALL) 120.30-120.49 [E0637]. bar.sync = 12 + 2W cy, W = participating warps, all three chips; named barriers cost the same [E0432].
- BAR.SYNC.DEFER_BLOCKING: IADD3 issues before the release at every stall 1-10 on B200 and B300, as do DFMA on B200 and CS2R on a GB202 whose board was not recorded; after MUFU.RCP, and DFMA on B300, the next clock read waits for the release from stall 5 with the bit set or 6 with it clear [E0634, E0638, E0639]. Workstation Edition: IADD3 and CS2R early at every stall 1-10 → a clock read there does not time the release; MUFU.RCP and DFMA themselves held from 5 (set) or 6 (clear) [E0653].

More: GB202 greedy starvation and combs, unfair FFMA cases, UMOV sharing, start orders → [uarch-wiki](../../uarch-wiki/issue-and-stalls.md#warp-scheduling)

## Tricks

### T3. Budget 24 KB of warm SASS on B200 and B300, and treat the 5-6 KB edge as a flat 19 cy per lap
(19-cy step B200 and B300; capacity figures B300 [R0051] and B200 [E0634])
- How: unroll until 19 cy/lap is noise, under 2 % at a 1,000-cycle lap [U: inference]. B300 solo warp ≤ 24 KB warm, 32 KB already misses [R0051]; two co-SMSP warps well under that, warm budget unmeasured, maybe ~16 KB [U: inference in R0051] (R0047's pair creep was cold fetch [R0047, R0051]); never pass 48 KB, where a warm lap at 2.43 cy/op is slower than a cold pass at 2.00 to 2.14 [R0051]. B200 ≤ 24 KiB: full rate up to 24 KiB, 1.194-1.383 cy/op at 32 KiB, 1 warp/SMSP [E0634]; GB202 under [4160, 5184) B of executed loop [E0074].
- Payoff: past the B300 L1I a 1-cy stream slows 2.4x to ~2.42 cy/op [R0051].
- Limits: one B300 board, straight-line 1-cy streams; warp-specialised roles add their footprints, unmeasured. XU-bound code at ≥ 4 cy/op should be immune, unmeasured [U: inference]. B200 shares the L1I per TPC: a sibling SM running an unshared 96 KiB loop slows a 24 KiB loop to 1.51-1.62 cy/op at 2 warps/SMSP and a 32 KiB loop 2.07-2.28 times at 1 warp/SMSP, while 16 KiB loops are unaffected at 1 warp/SMSP [E0634]. B300 sharing not measured, so the B300 budget assumes the TPC partner SM is not fetching other code [U: KernelBox].

### T4. Skip a warp-uniform dead block with BRA.U instead of predicating it off
(B300 branch costs; needs SASS)
- Why: predicated-off ops pay issue and pipe slot [E0428]; a B300 uniform taken branch to a resident target costs 8 cy [R0050] and skips the BSSY/BSYNC pair (15.1 cy [E0386]) a divergent one needs [U].
- How: when the whole warp would run the block predicated off and its summed pipe intervals exceed 8 cy plus any UISETP padding: `UISETP.GE.AND UP0, UPT, UV0, UV1, UPT {S1}`, ≥ 8 cy of other work, `BRA.U !UP0, skip`. Keep per-lane conditions predicated. KernelScope refuses BSSY and BSYNC [U: our tools].
- Payoff: not measured end to end; wins at ≥ 5 IMAD-class ops, or one or two MUFU or B300 fp64 ops [U: inference].
- Limits: warp-uniform condition; pipe-slot cost measured for IMAD only; resident targets in a warm loop only. B200 and GB202 have only ptxas's bound of 9 for BRA.U [U: compiler only].

## Unknown

- What stall 0 waits for.
- Predicate classes not measured: FSETP, PLOP3, 64-bit ISETP, @!P0, BRX, JMP, EXIT, divergent predicates, guarded fp64, memory, MUFU or R2UR consumers.
- Whether XU or slow-fp64 edges change with other kernels on the SM.
- BSSY/BSYNC cost per divergent path.
