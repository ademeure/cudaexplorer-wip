---
updated: 2026-12-17
sources: uarch-wiki/chips.md, uarch-wiki/ninja-tricks.md
---
# Chips (B200, B300, GB202)

Identity, counts, clocks and design-changing differences. A number from one chip is unknown on the others.

## Hazards

- !! Same on all chips: ALU/FMA 4 cy same side, 5 across; ISETP → guard 13 cy; XU always wait on the write scoreboard [E0558, E0437, E0338, E0441]. HMMA accumulator: B200, B300 15-cy gap, unprotected; GB202 exact at every stall tried, mechanism not measured [E0534, E0392, E0653].
- !! fp64: B200 space by stalls (edge 8 cy, scoreboard does not protect); B300, GB202 always wait on the write scoreboard, B300 edges 36-46 cy [E0594, E0595]. B300: arm a write scoreboard on every fp64 op whose destination is rewritten, else it can land 60 or more cy late over the newer value [E0440].
- !! TMA 96-B swizzle bit w2[22]: B300 honours it, B200 ignores it [E0587].
- !! B300: ptxas 13.3 rejects tcgen05 kind::i8; a hand-edited int8 MMA word faults 715 [E0038, E0591], other patched words fail with an unrecorded error [E0638] → int8 hardware unknown; run int8 as widened `kind::f16` at 3,903 MAC/SM/cy, exact for any inputs with each FP32 accumulation over K ≤ 1024; sum K = 1024 chunks in int32 after F2I [E0638].
- !! GB202 encoding rules not swept → run hand-edited encodings on the target chip [E0582, R0032].

## At a glance

Board readings, not promises.

| | B200 | B300 | GB202 | tags |
|---|---|---|---|---|
| SMs; warp / CTA slots per SM | 148; 64 / 32 | same | 188; 48 / 24 | [E0412, E0413, E0452] |
| smem per SM; max dynamic per CTA | 233,472 B; 232,448 B | same | [98,304, 131,072) B; ≥101,376 B | [E0413, E0419, E0452] |
| dense MAC/SM/cy bf16, fp8 or fp6, fp4 | 4096, 8192 (fp8), 16,384 | 4096, 8192 (fp8), 24,576 (K = 96, A in TMEM; SS 21,845) | 512, 1024 (QMMA e4m3; e5m2, e3m2, e2m3 at the same rate, edition not recorded [E0639]), 2048 block-scaled OMMA.SF (2 warps per SMSP) | [E0590, E0591, E0605, E0639] |
| registers per SM | 65,536 | 65,536 | 65,536 (occupancy register law not measured) | [E0413, E0452] |
| fp64 | independent DADDs every 2 cy | one DADD/DMUL per SM every 19 cy (8 warps: 152 cy each per dependent DADD) | DADD every 19 cy | [E0281, E0420, E0126, E0594, R0026] |
| DRAM read; write | 7.33-7.38 TB/s (256-bit loads, 1 GiB); 6.20-6.36 | 7.10-7.27 over all cells, 7.15-7.22 with 256-bit loads; 6.41 | 1538 GB/s; 1537 | [E0348, E0354, E0597, E0463] |
| L2 read, all hits, L1 bypassed, B/cy per SM at boost | 73-75 (32 warps of `LDG.E.128.STRONG.GPU`, disjoint 128 KiB per SM) [U: re-analysis of E0589]; one 37 MB `.cg` stream 60-64 | 70-72 [U: re-analysis of E0589]; `.cg` 59-62 | 15 `.cg` (GPC cap 257-265) | [E0498, E0499, E0513, E0589] |
| L2 write | 32 B/cy per SM | same | ~32 per aligned SM pair | [E0462, E0602, E0603] |
| SM clock, tensor load, uniform 1.0 fills | 1.843-1.844 GHz (NVML 1965 MHz); random-data bf16 GEMM burst → 1000 W cap, probes 1016-1368 MHz | 1.9047 GHz (NVML 2032); cap 1085-1380 MHz | 2430 MHz | [E0599, E0588, E0589, E0605] |
| stall 0, no load outstanding | 33 cy/op | 33 | 34 | [E0597, R0010] |

More: registers, L2 clocks → [uarch-wiki](../../uarch-wiki/chips.md#at-a-glance); branch costs → [uarch-wiki](../../uarch-wiki/chips.md#cross-chip-dependency-and-rate-summary)

## B300 = B200 plus these changes

Else as B200 on cells tested; L2- and DRAM-bound rates follow clocks [E0340, E0413, E0587, E0591].

- fp64 divide 474 cy vs 125 [E0424, E0427].
- IMMA int8, one warp, independent: 65.0 cy/op vs 8.0 (16816) [E0034, R0023].
- MUFU.EX2 4 cy/op vs 8 [E0338, E0421].
- TMA, 32 queued 1D 4-KiB copies per SM in E0585's bandwidth-grid kernel: 109-115 B/cy vs 124 [E0587].
- K = 96 FP4 = idesc bit 31 on UTCOMMA(.BLOCK16) [E0590, E0591].
- 96-B swizzle: rows ≤96 B at a 96-B pitch, `A ^ ((A >> 7 & 1) << 4)`; with it, rows > 96 B, nonzero span or atomicity, interleave fault 715 [E0587].
- 148 SMs, some catalogs say 160 [U] → read `%nsmid` [E0436]. L2 on its own PLL, 0.971 x SM at boost [E0546]; NCU counts 184 L2 slices, at least one at ~half the mean load, but a light-slice census found none among 32 candidates [E0638].

More: rare swizzle faults, per-board DRAM → [uarch-wiki](../../uarch-wiki/chips.md#b300-sm_103a-a-b200-with-changes)

## GB202 (RTX PRO 6000)

- MOV on the FMA side, half the shuffle rate, no tcgen05 [E0602, E0603]. HMMA.16816 1 per SMSP every 16.000 cy = half B200's warp path [E0604, E0605].
- Server Edition clock rises with load time (NVML max 2430 MHz): 5-150 us launches 2249-2325 MHz; 2430 MHz ~68 ms (run a), 77 (run b) into sustained load [E0605] → record the clock.
- Workstation Edition (never mix its clocks with Server Edition's): HMMA and QMMA loads of ~93 ms hold 2830-2837 MHz; with N = 16, 24 or 32 registers declared, `R(N-3)` usable, `R(N-2)` faults 715 [Workstation Edition, E0639]. Full-chip FFMA not sustained: ~2.8 GHz, 1.09-1.21 GHz at 113-133 ms under the software power cap, 2.22-2.34 GHz from ~0.5 s [Workstation Edition, E0654] → [clocks](clocks.md). 256 MiB DRAM: write 1,684.8-1,715.5 GB/s, third to fifth of five timed reads 1,612.6-1,625.4, first 1,546.3-1,752.7, second 1,561.8-1,591.5, by what L2 held [Workstation Edition, E0654]. E0639's 512 MiB streams, fp6, L2-pair and TMA-ring results, board unknown → [memory-hierarchy](memory-hierarchy.md), [tensor-cores](tensor-cores.md), [tma](tma.md).
- Reads never merge [E0502, E0520]; two writers in one aligned pair get 16 B/cy each [E0603].
- TMA partly emulated: a `.shared::cluster` destination costs ~106 cy more per copy → use `.shared::cta`; multicast → driver call, ~253,000-265,000 cy for 4 KB to 2 CTAs [E0602, E0585]. 1D bulk ≤32 B/cy per SM [E0601].

More: TFLOP/s, L2 latency, refresh stall, GPC layout → [uarch-wiki](../../uarch-wiki/chips.md#rtx-pro-6000-sm_120a-a-different-sm)

## Tricks

### T49. On GB202, spell TMA .shared::cta, give each writer its own SM pair, pull DSMEM >= 2 KiB
(GB202 only)
- How: `.shared::cta` TMA [E0602]. Small grids land on consecutive smids, so CTAs 2k, 2k+1 share one pair's ~32 B/cy of writes [E0603] → for a store-heavy grid with fewer writers than half the SMs, force 1 CTA/SM via the smem request and let only even `%smid` write. DSMEM: from 2 KiB pull with cluster loads and a 4-byte `st.async` signal; a `STAS` push wins only at 128 B [Workstation Edition, E0639] → cycles in [clusters](clusters.md).
- Payoff: ~106 cy per 1 KiB copy in a burst [E0602]; 32 vs 16 B/cy per writer [E0603], held up to 8 even-smid writers; 94 even SMs wrote 5.34-5.35 TB/s L2-resident in all [Workstation Edition, E0639]. DSMEM pull 3.04-3.06 vs push 1.89-1.90 B/cy at 64 KiB [Workstation Edition, E0639].
- Limits: B200 shows no pair sharing [E0602]; once most SMs write, the Server Edition's L2-resident chip write ceiling binds, ~8.5-9.0 B/cy per SM or 3.93 TB/s [E0462]. No run of 94 consecutive writers or of 188 L2-resident writers; push and pull cross between 128 B and 2 KiB, sizes between untested; push vs pull not timed on the Server Edition; the even-smid gate's end-to-end gain not measured.

More: `.sys` fence → [uarch-wiki](../../uarch-wiki/ninja-tricks.md#49-on-rtx-pro-6000-spell-tma-as-sharedcta-give-each-writer-its-own-sm-pair-and-pull-dsmem)

## Unknown

- GB202 occupancy register law [E0452], smem bandwidth, L2 clock and L2 partition count; no two-partition signature [E0458, E0495] → B200 near/far rules not known to hold.
