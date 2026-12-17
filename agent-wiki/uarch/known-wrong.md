---
updated: 2026-12-17
sources: uarch-wiki/known-wrong.md
---
# Known-wrong values (B200, B300, GB202)

Retired values that still circulate; owner pages hold the conditions. XU = the MUFU pipe; UTCBAR = SASS of `tcgen05.commit`; seed = first MOV immediate of a chain.

## Hazards

- !! ISETP guard. Wrong: fresh at 1 to 3; needs 17 or 21 cy. Use: 13 cy, stale at 12 [R0005, E0592].
- !! Seed. Wrong: a 2-cy gap after the seed; MOV-immediate floor 3 cy. Use: B300 solo consumer stale at 1 to 3 → pad to 4 cy, monotone [R0033].
- !! XU. Wrong: a same-pipe MUFU interlock; 16 cy is safe; first use costs 55 extra cy. Use: no interlock, no wake-up term; 16 cy holds only solo with an empty XU queue, B300 stale through 24 with XU work queued → wait on the write scoreboard [E0441, E0338, E0577, R0003].
- !! DSETP. Wrong: latency 23 cy; safe stall 15 on B300 or 8 on B200. Use: 14 cy to a guard on B200 (scoreboard untested), 51 on B300; B300 and GB202 wait on the DSETP write scoreboard [E0595, R0015, E0063].
- !! fp64. Wrong: 8 cy for every consumer; safe stall 3; 36 cy padding is safe. Use: after a register DADD, B200 8 cy for fp64 and ALU consumers, 5 for F2F and F2I, 6 for STG.E.64 data; B300 40 for a DADD, 45 ALU high word, 43 low word, else wait on the write scoreboard [E0594, E0595]. 36 needs an empty fp64 queue: on B300 one fp64 op just ahead leaves it stale at 50 cy [R0048].
- !! Conversion. Wrong: 13 to 14 cy. Use: 16 cy to an IADD3 on B300, stale at 15; 17 not excluded [U: a review note in the B300 re-measurement] [R0014].
- !! Commit. Wrong: an elected commit completes a count-32 mbarrier. Use: each UTCBAR is one arrival → count = lanes executing it [E0598].
- !! UTCCP into a TS-form MMA's D. Wrong: a fence orders it. Use: commit plus mbarrier wait [E0591].

More: GB202 fp64 freshness at 8 warps → [uarch-wiki](../../uarch-wiki/known-wrong.md#fp64)

## Issue and pipes

| wrong | use | tag |
|---|---|---|
| 48-op ownership quanta on B200, B300 | no fixed quantum; 48-op turns are GB202's | [R0038, R0046, E0387, E0074] |
| 32/lanes rule | B300 FFMA 1.000 cy/op, DADD, DMUL 19.000, DFMA 16.000 or 19.000 by its c operand | [R0004, R0007] |
| MOV 1 cy/op, or 2 per SMSP per cy | B200, B300 2.000 cy/op, no-yield set; GB202 1.000, ≤1 per SMSP per cy | [R0031, E0381, E0468, E0087, E0083] |
| MOV → MOV fresh destination 5 cy | 4 | [R0033] |
| UMOV 3.9 cy/op | B300 2.000, no-yield clear; 1.000 set | [R0013, R0031] |
| CS2R latency 24 to 26 cy | 4 | [R0019, E0434] |
| stall 0 costs 36, 48 to 52 or 108 cy | 33.000 cy/op NOP, MOV, IADD3 B200, B300, 34.000 GB202, 75.0 fp64 B300 | [R0010, R0008, E0597] |
| yield-1 stream 3.5 cy plus 15.6 surcharge | NOP 1.000, IADD3 2.000 cy/op | [R0001, R0010] |
| .reuse halves FFMA cost; three same-parity sources cost 1 extra cy | each distinct same-bank source after the first costs 1 cy, each .reuse flag removes one | [R0007, E0383] |
| fp64 scoreboard chain 38.75 cy/link | 44.000 on B300 | [R0004] |
| fp64 back-pressure 5.6x | 3.45x at 2 warps per SMSP, ~13x at 8 | [R0026] |
| HMMA interval 7.25 cy; GB202 14.25 | 8.000 cy per warp-op B300, B200; GB202 16.0 | [R0008, E0534, E0604] |
| B200 IMMA.16816 7.62 cy (one rung) | 8.00 cy from the n16-n32 slope | [E0034] |
| tcgen05 TS refill loop loaded its tiles from L2, so no LDG prefetch is needed | a 16 KiB L1-resident set, loads mostly deleted by ptxas → rates hold only for A already on chip ([ninja-tricks](ninja-tricks.md) T12) | [E0549, E0553] |
| B300 warm L1I ~32 to 48 KB | a 24 KB loop body fits, 32 KB misses, as on B200 | [R0051, E0634] |
| B300 0.25 warp-MMA per SM per cy, or 0.466 to 0.475 HMMA (E0638's one-CTA loop, slowest warp) | 0.5: E0605's kernel 0.4923 to 0.5006 at 2 to 8 warps per SMSP, 148 SMs | [E0604, E0638, E0652] |
| GB202 fp16 ~1037 TFLOP/s | 467.8 dense f16, bf16 at 2.43 GHz | [E0605] |
| XU peak 0.55 MUFU/SM/cy | 0.500 (B300 MUFU.RCP 0.4996 to 0.4999 at 4 to 8 warps per SMSP); solo warp 8.00 cy/op; one warp per SMSP → [pipes-and-rates](pipes-and-rates.md) | [R0003, R0011, R0045, R0047, E0652] |
| tcgen05 issue floor 46.08 cy | B200 SS, cta_group::1: max(F_M, (M + N)/4, N/2), F_M = 23 at M64, 39 at M128 | [E0591] |
| one MMA completes in 113 + N/2 cy | 88 + N/2 at M64, 104 + N/2 at M128, through commit and wait | [E0590, E0591] |
| TMEM load ~145 cy | max(11, 10 + U/2), U = 32x32b column units | [E0590] |
| an invalid tcgen05 descriptor hangs | traps: idesc field 715, misaligned TMEM lane or column 716, past column 511 or smem arena 700 | [E0590] |
| tcgen05 overtakes HMMA at N ~47 | between N16 and N24, bf16 SS, B200 | [E0590] |
| R2UR → any UTC*MMA 6 cy; queued MMAs need a drain | `UTCQMMA`, `UTCOMMA.4X`: B descriptor high word 7 cy (B200, B300; idle or 1-2 MMAs in flight), D TMEM address 6 (B200, idle pipe), plain or .BROADCAST | [E0590, E0637, E0640] |
| GB202 STS, LDG, IADD3, CS2R after a BAR wait at stall 1; MUFU.RCP, DFMA after DEFER_BLOCKING from stall 4 | Workstation Edition, 128-thread CTA: STS, LDG need the LDS edge, stall 6 no-yield clear, 5 set, both BAR kinds; IADD3, CS2R issue early at stall 1 (DEFER_BLOCKING: every stall to 10); MUFU.RCP, DFMA after DEFER_BLOCKING wait from 6 no-yield clear, 5 set | [E0639, E0653] |

More: one-rung IMMA, GB202 lap rates, sm_120a tcgen05 → [uarch-wiki](../../uarch-wiki/known-wrong.md#pipes-tensor-cores-and-tcgen05); fp64 operand forms, 16 fp64 lanes per SMSP → [uarch-wiki](../../uarch-wiki/known-wrong.md#fp64)

## Memory, L2, DRAM

| wrong | use | tag |
|---|---|---|
| LDS, LDC, LDG 20.38, 22.12, 27.38 cy; LDS 34, LDC 41 | 23, 25, 31 from the slope; GB202 LDS 28 | [R0006, E0364] |
| 32-way LDS conflict 82.25 cy | 62.00 cy surcharge on B300 | [R0034] |
| pointer chase 187 cy at 256 KB | no curve: R0012 chases at most 48 lines at every footprint label (label mostly = init size). L1 leftovers 39 cy/step, 84 after a 256 KB init, L2 310 to 317, 785 or 896 at 96 to 192 MB after a 256 or 512 MB init; for latency vs footprint use memory-hierarchy | [R0012] |
| 4 KB translation granule, micro-TLB 256 to 512 entries (an L1-and-L2-capacity curve) | L1 TLB 16 × 16 MiB; L2 TLB 2,048 × 32 MiB, reach 64 GiB; last level 16,384 × 32 MiB per die (B200, B300), 4,096 (RTX PRO 6000) → [TLB](../../uarch-wiki/memory-hierarchy.md#tlb) | [E0342, E0466, E0656] |
| translation nearly free on the L2 path | L2 TLB hit +10 to 12 cy, last level +104 to 153 more, page walk ~450 to 840 more; B200 random loads 36.4 G loads/s over 64 GiB, 7.9 over 170 GiB | [E0656] |
| L1 hit latency rises with footprint, 34.0 + 0.0326 cy/line (first-lap L2 hits / 8,192) | 32 cy flat, 1 to 192 KiB, B200 and B300, L1 warmed inside the launch | [E0340, E0656] |
| cold 32 MiB granule = property of host-uploaded buffers | a last-level TLB miss (page walk), paid once per die; returns with no host action once entries are evicted; a just-written buffer does not pay | [E0585, E0656] |
| same-line atomic fast path 134.5 cy | none: ~302 cy/link B200, ~310 B300 near home, 700 to 725 far | [E0376] |
| B200 DRAM read 7.0, 6.2 or 8.2 to 8.5 TB/s; summed TMA 7.5 to 7.8 | 7.33 to 7.38 TB/s, 256-bit loads, 1 GiB stream; NCU 7.43 to 7.57 TB/s whole-kernel average for synchronised 2.5 ms 2D TMA bursts on 70 or 72 SMs of a 148-CTA grid beside L2-resident LDG, a lower bound that counts promoted bytes | [E0348, E0585, E0589, E0635] |
| TMA + LDG.E.128 together 134 to 153 B/cy into one SM (separate ingest paths) | 124.5 to 126.2 B/cy while both run, shares roughly by bytes in flight (−15 to +50 %); E0585's per-side windows most likely explain it [U: inference] | [E0620, E0585] |
| usable L2 84 MB or 63 MB | 126.5 MiB built; displacement edge 59.00 MiB per side B200, 58.75 B300; H100-calibrated (96.65 %) about 61 per side, 122 total, an inference | [E0533] |
| home law 1 XOR bits 12, 13, 21 | parity of bits 12, 13, 14, 15, 17, 18, 19, 20, XOR a page bit | [E0525] |
| E0631 one-hop chains at M = 1 and M = 8 tokens (activations on operand A, weights on B at N = 32, wasting 4 times the output width) | E0632 chains, weights on M, tokens on N: two-hop 5.42 to 5.46 µs per layer with 1 token, 10.61 to 10.68 with 8 (hidden 4,096, 64 die-0 SMs, quiet; 8 KiB of weights in shared memory) | [E0631, E0632] |
| NV18 16-B LDG.sys 369-382 GB/s (or 310-311; ptxas split each load into two 4-byte loads) | E0622 633-779 one way, 1,203-1,206 both ways; or LDG.256 710-763 one way, 2 of 8 registers written → 32 B per load inferred [U: inference] | [E0622, E0628, E0629] |
| GB202 usable L1 128 KiB | Workstation Edition above 112, at most 120 KiB (default carveout); Server Edition (64, 128] KB | [E0356, E0639, E0653] |
| B200 chip-wide L2 → SM ceiling ~20.4 TB/s | the rate of E0635's LDG load and its mixed loads; a 12-copy 16 KiB TMA ring 21.2 TB/s, 5.2 to 5.4 % more than E0635's 8-warp LDG load in the same window (one 70/78 board); E0589's 32-warp `LDG.E.128.STRONG.GPU` read 1.1 to 1.2 % above its own 8-copy TMA ring | [E0635, E0649, E0589] |
| dropping the acquire poll's `CCTL.IVALL` saves ~850 to 1,050 ns per B200 handoff | E0633's harness, eight payload loads issued together: release/acquire 128-byte handoff 672 to 768 ns p50 one way in a die, 1,232 to 1,280 across; relaxed poll within 32 ns; seven serialised payload loads cost 976 to 1,184 ns | [E0633, E0641] |
| B300 same-die handoff 128 to 144 ns p50 one way | not established: clock offset from one calibration round, uncheckable; tight poll half round trip 302.1 to 338.6 ns p50, split not established | [E0638, E0651] |
| REDG.64 19 to 25 % faster than ATOMG.64, quiet B200 reduce | E0636 by board: 18.3 to 25.1 % less time at 148 workers; at 70, 20.8 to 27.4 % (76/72) or 0.6 to 8.4 % (ops on two boards); a port on one 70/78 board (its ATOMG 12 to 17 % less time than E0636's) 5.1 to 7.0 % at 70, 8.1 to 15.2 % at 148 | [E0636, E0648] |
| multicast receivers land 22.5 to 27.5 cy before the issuer at 2 KB, so the issuer's arrival covers them | a median on an idle B200; single reps up to 21.5 cy after → race; wait on the credited mbarrier: each receiver's own in cg1, one per pair in cg2 | [E0583, E0585] |
| CAS loop on one word 679× slower than the atomic | ~570× B300 (0.0012 vs 0.679), ~450× B200, 2048 threads | [U: re-analysis of E0375] |

More: ATOMG round trip, TMA span ceilings → [uarch-wiki](../../uarch-wiki/known-wrong.md#memory-l2-and-dram)

## Clocks, boards, legality

| wrong | use | tag |
|---|---|---|
| flat 1965 MHz on B200 | tensor loads 6.2 to 6.3 percent below NVML | [E0599] |
| tensor clocks 1.843 GHz B200, 1.905 B300 for any tensor load | uniform 1.0 fills only; a random-data bf16 GEMM burst hits B200's 1000 W cap, probes 1016 to 1368 MHz | [E0599, E0588, E0589] |
| clock64 epochs follow smid mod 16 | one epoch per GPC | [E0412] |
| L2 clock = SM clock | B300 L2 on its own PLL, 0.971 x SM | [E0546] |
| 74 of 148 SMs per die | varies: B200 70/78, 72/76, 74/74, 76/72, 78/70; B300 runs 76/72, 70/78 | [E0540, E0550, R0043, E0636, E0638] |
| RTX PRO 6000 3.09 GHz, 1.792 TB/s pin | Server Edition 1597.6 GB/s pin, 2.43 GHz sustained | [E0463, E0605] |
| GB202 Workstation Edition FFMA 2193 to 2223 MHz sustained; DRAM 1656 to 1682 GB/s both ways | from ~0.5 s 2.22 to 2.34 GHz, medians 2,295.6 and 2,292.7 MHz over the last 0.5 s of two 1 s runs, under the software power cap; 256 MiB writes 1,684.8 to 1,715.5 GB/s, third to fifth of five timed reads 1,612.6 to 1,625.4 | [E0639, E0654] |
| 8 supplemental SMs cut >L2 GEMM time 10.5 to 11.2 % | the dual queues do: 11.07 to 11.62 % less time than one queue with 140 base SMs (74/74 B200); the 8 then save 0.69 to 1.09 % as workers, 0.15 to 0.88 % as helpers, both under the 3 % counted as about zero | [E0636, E0644] |
| F2FP.F16.F32.PACK_AB, LEA.X immediate + PT, FRND R24, UR77 illegal on sm_103a | assemble with readback, run twice on B300 | [R0032] |
| stall 12 to 15 with no-yield reserved for some opclasses | no instruction encodes the bit with stall 0 or 12 to 15 | [R0032, E0582] |
| B200 dynamic cluster launch without `__cluster_dims__` traps 700 | KernelBox's plan `cluster` key forms no cluster → give the kernel `__cluster_dims__`; `cuLaunchKernelEx` with a cluster dimension clusters it | [E0637, E0583, E0643] |

More: TPC drift, capped L2 clocks → [uarch-wiki](../../uarch-wiki/known-wrong.md#clocks-boards-and-topology); grid.sync → [uarch-wiki](../../uarch-wiki/known-wrong.md#clusters-and-grid-synchronisation); graphics counts → [uarch-wiki](../../uarch-wiki/known-wrong.md#legality)

## Unknown

- Which other retired values circulate; this list is a floor.
