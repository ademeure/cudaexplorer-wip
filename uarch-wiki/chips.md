---
updated: 2026-12-17
---
# The chips: B200, B300 and RTX PRO 6000

This wiki covers three Blackwell chips at the SASS level: B200 (sm_100a), B300 (sm_103a) and the
RTX PRO 6000 Blackwell Server Edition (sm_120a, the GB202 die), with the few Workstation Edition
results labelled as such. Rubin (sm_107a) appears only where
the compiler or the disassembler is the evidence, because there is no Rubin silicon. Each subsystem
page owns its own numbers; the tables below give each chip's identity and the differences that change
a kernel design. A number measured on one chip is unknown on the others unless a page says otherwise.

## At a glance

| | B200 (sm_100a) | B300 (sm_103a) | RTX PRO 6000 (sm_120a) | source |
|---|---|---|---|---|
| compute capability | 10.0 | 10.3 | 12.0 | [E0436] |
| SMs | 148 | 148 | 188 | [E0412, E0436] |
| warp slots per SM | 64 | 64 | 48 | [E0412, E0413, E0452] |
| CTA slots per SM | 32 | 32 | 24 | [E0413, E0452] |
| registers per SM | 65,536 | 65,536 | 65,536 (occupancy register law not measured) | [E0413, E0452] |
| shared memory per SM | 233,472 B (228 KB) | 233,472 B | in [98,304, 131,072) B, consistent with 100 KB | [E0413, E0419, E0452] |
| largest dynamic shared memory per CTA | 232,448 B | 232,448 B | at least 101,376 B and below 114,688 B | [E0419, E0452] |
| tensor path | tcgen05 and warp mma.sync | tcgen05 and warp mma.sync | warp mma.sync only (HMMA, IMMA, QMMA, OMMA.SF) | [E0590, E0605] |
| dense bf16 tensor peak | 4096 MAC/SM/cy (tcgen05) | 4096 MAC/SM/cy (tcgen05) | 512 MAC/SM/cy (HMMA, 2 warps per SMSP) | [E0590, E0605] |
| dense fp8 and fp6 tensor peak | 8192 MAC/SM/cy (fp8) | 8192 MAC/SM/cy (fp8) | 1024 MAC/SM/cy (QMMA e4m3 [E0605]; e5m2, e3m2 and e2m3 at the same rate, edition not recorded [E0639]) | [E0590, E0605, E0639] |
| dense fp4 tensor peak | 16,384 MAC/SM/cy | 24,576 at K = 96 with A in TMEM, 21,845 plain SS (A read from shared memory) | 2048 MAC/SM/cy (block-scaled OMMA.SF) | [E0590, E0591, E0605] |
| FFMA | 128 FMA/SM/cy | 128 FMA/SM/cy | see [pipes-and-rates](pipes-and-rates.md) | [E0381, E0384] |
| fp64 | fast; independent DADDs issue every 2 cycles, and a dependent DADD needs 8 cycles of stall spacing because the write scoreboard does not protect it | slow; the whole SM issues one DADD or DMUL every 19 cycles: one warp issues every 19, and 8 warps on one SM each wait exactly 152 cycles (8 x 19) per dependent DADD; edges 36-46 cycles | slow; DADD issues every 19 cycles, edges by scoreboard | [E0281, E0420, E0126, E0594, R0026] |
| DRAM read | 7.33-7.38 TB/s, 256-bit loads, 1 GiB stream | 7.10-7.27 TB/s over all cells; 7.15-7.22 with 256-bit loads | 1538 GB/s (96.3 % of the pin) | [E0348, E0354, E0597, E0463] |
| DRAM write | 6.20-6.36 TB/s | 6.41 TB/s | 1537 GB/s | [E0348, E0354, E0597, E0463] |
| L2 read, all hits, L1 bypassed, 148 SMs | 73-75 B/cy per SM at boost [U: re-analysis of E0589], 21.3-21.6 TB/s and 10.6-11.1 kB per L2 cycle chip-wide, with 32 warps of `LDG.E.128.STRONG.GPU` per SM each re-reading a disjoint 128 KiB [E0589, E0585]; one 37 MB `.cg` stream reads 60-64 [E0498] | 70-72 B/cy per SM at boost, 21.5-21.6 TB/s [U: re-analysis of E0589]; one 37 MB `.cg` stream 59-62 [E0499] | 15 B/cy per SM with `.cg` (one GPC caps at 257-265 B/cy) | [E0498, E0499, E0513, E0585, E0589] |
| write to L2 | 32 B/cy per SM; chip ceiling not settled | 32 B/cy per SM; chip ceiling not settled | about 32 B/cy per aligned SM pair; 3.93 TB/s chip | [E0462, E0480, E0602, E0603] |
| SM clock, tensor load with uniform 1.0 fills (about 600 W) | 1.843-1.844 GHz (NVML, the management clock that nvidia-smi reports, 1965 MHz); a random-data bf16 GEMM burst reaches the 1000 W cap, where probes read 1016-1368 MHz | 1.9047 GHz (NVML 2032 MHz); 1085-1380 MHz under the cap | 2430 MHz (NVML 2430 MHz) | [E0599, E0605, E0588, E0589] |
| L2 clock | coincides with the SM clock at boost | own phase-locked loop (PLL), 1972.5 MHz at boost, 0.971 x SM | not measured | [E0546, E0588, E0589] |

The source column names the records behind each row, and the subsystem pages give the conditions
and the full tables. The at-a-glance numbers are readings from the boards named on those pages, not
promises for a real kernel.

## B200 (sm_100a): the reference part

B200 is the datacenter Blackwell part (GB100 silicon), and most of this wiki's numbers were measured
on it. Its SM has four SMSPs, each one scheduler partition that issues at most one instruction per
cycle, and it has 64 warp slots and 32 CTA slots [E0413]. Its fp64 runs at full rate and is scheduled with stall counts,
not protected by the write scoreboard [E0594, E0595]. It carries tcgen05, the asynchronous tensor
path, and the warp-level mma.sync path [E0590].

- **Clocks.** NVML reports 1965 MHz. Idle and FFMA loads run within 0.3 % of that with no ramp and
  no throttle over 10 s, and the clock under a DRAM read stream is not measured. Tensor loads
  (tcgen05 bf16, MXF4 and HMMA) with uniform 1.0 operand fills run at 1.843-1.844 GHz, 6.2 % below
  NVML, which keeps reporting 1965 MHz; the bf16 clock starts lower and settles by about 100 ms
  [E0415, E0599]. A dense bf16 GEMM burst on random data hits the 1000 W software power cap, and
  kernels under the cap measure 1016-1368 MHz in-kernel; NVML follows the cap [E0588, E0589].
- **Memory.** The DRAM read ceiling is 7.38 TB/s (92 % of the pin) with 256-bit loads in a 1 GiB
  stream, and a second matched container read 7.40 TB/s; a 16-byte-load stream reaches
  7.20-7.27 TB/s [E0348, E0354, E0597]. The L2 is 126.5 MiB built (184 slices of 704 KiB), and the
  held capacity depends on who reads the lines: a working set read from both sides stays resident
  to somewhere between 56 and 64 MB, while a set where only one side reads each line stays
  resident at about 80 MB [E0533, E0474, E0484]. The L2 has two partitions; that each is backed by
  one die's DRAM half is consistent with the evidence but not measured [U]. Each line has a home
  partition decided on a 4 KiB page granule [E0488, E0525]. See
  [memory-hierarchy](memory-hierarchy.md).
- **Placement.** A plain launch with grid at most the SM count gives each GPC one contiguous blockIdx
  range, GPCs in increasing smid order, with the pair-only TPCs 142-147 first; small grids spread
  [E0412]. Occupancy follows the register, warp, CTA and shared-memory limits with floor divisions
  [E0413, E0419]. Clusters of 16 CTAs at one CTA per SM use 112 of the 148 SMs, and SMs 142-147
  take only 2-CTA clusters [E0518]. The per-die SM split varies per board. B200 boards have shown 70/78,
  72/76 and 74/74 [E0540], 78/70 [E0550] and 76/72 [E0636]. B300 boards have shown 76/72 [R0043]
  and 70/78 [E0638], and a 74/74 B300 rests on pre-reboot records and peer memory [U]. Never write one split as the SKU's. See
  [placement](placement.md).
- **Topology.** No smid formula names the GPC; cluster probing labels 112 SMs as seven GPCs of 16
  and leaves the other 36 unlabelled on the two boards tested [E0504, E0518]. The label map is a
  per-chip observation, so measure the board in front of you [E0530, E0537].

## B300 (sm_103a): a B200 with changes

B300 is the B200 SM with a short list of changes. Everything not listed here or in the list below matched B200 on the
cells tested: memory latencies, TMA, tcgen05, CTA placement, issue rules and every occupancy cell,
with the L2-bound and DRAM-bound rates that follow the clocks aside
[E0340, E0412, E0413, E0457, E0587, E0591].

| what changes | B300 | B200 | source |
|---|---|---|---|
| fp64 visibility edge, register DADD to DADD | (39, 40] cycles | (7, 8] cycles | [E0594] |
| fp64 divide | 474 cycles | 125 cycles | [E0424, E0427] |
| IMMA int8, one warp, independent | 65.0 cycles per op for both forms, a 3-rung ladder | 8.0 (16816), 8.39 (16832 compiled) | [E0034, E0388, R0023] |
| tcgen05 kind::i8 | ptxas 13.3 rejects it; a hand-edited int8 MMA word faults with 715, and other patched words failed with an error code that was not recorded, so whether int8 hardware exists is open; run int8 as widened `kind::f16` at 3,903 MAC/SM/cy instead | runs at the same cycles per MMA as the other kinds | [E0038, E0590, E0591, E0638] |
| MUFU (multi-function unit) EX2 issue | 4 cycles per op | 8 cycles per op | [E0338, E0421] |
| TMA 96-B swizzle, descriptor w2[22] | honoured | ignored | [E0587] |
| SM versus L2 clock at boost | 2032 versus 1972.5 MHz, L2 on its own PLL | the two ceilings coincide | [E0546] |
| TMA, 32 queued 1D 4-KiB copies per SM in E0585's bandwidth-grid kernel | partly collapses, 109-115 B/cy on two boards | 124 B/cy on three boards | [E0587] |
| TMA store, reduction and prefetch rings, 4 producers on 148 SMs | 1.9-3.0 % faster per SM cycle, not a clock effect, mechanism not known | baseline | [E0587] |

The B300 changes that matter most for a kernel designer:

- **fp64 is slow and needs the write scoreboard.** A waiting consumer's high word is correct from at
  most 2 cycles after the producer; the raw edges without a wait are 36-46 cycles by operand form,
  larger than the field's maximum stall of 15, so every fp64 consumer waits on the producer's write
  scoreboard [E0594, E0595]. Also arm a write scoreboard on every fp64 op whose destination is
  written again later, because an unprotected result can land 60 or more cycles late and overwrite
  the newer value; B200 never showed that [E0440, E0594].
- **int8 has no tcgen05 path that ptxas 13.3 builds** (whether the hardware exists is open), and the
  warp-level IMMA is about 8.1 times slower than B200's [E0038, E0034, E0388, R0023]. A hand-edited
  int8 MMA word faults with 715 [E0591], and other patched SS and TS words failed with an error code
  that was not recorded [E0638]; [legality](legality.md) lists the probes. Run int8 GEMMs as widened
  `kind::f16` instead, at 3,903 MACs per SM per cycle, 15.50 times the rate of a saturated 32-warp IMMA loop.
  The FP32 accumulator is exact for any inputs while each accumulation spans at most K = 1024, because
  1024 worst-case products of 2^14 reach 2^24. At K = 2048 random inputs matched but worst-case inputs
  mismatched in half the outputs, so unless the data is known to stay small, accumulate K = 1024
  chunks and sum them in int32 after F2I [E0638]. The fp32 divide and 32-bit integer divide (62 cycles) match B200 [E0424, E0427]. NCU
  counts 184 L2 slices, and at least one of them carries about half the mean load, though a
  light-slice census found no light slice among 32 candidates [E0638]; see
  [memory-hierarchy](memory-hierarchy.md).
- **MUFU.EX2 is twice as fast**, so exp-bound code can run up to twice as fast as on B200 [E0338,
  E0421]. The other MUFU functions stay at 8 cycles.
- **K = 96 FP4 MMAs** are selected by idesc (the instruction descriptor, see [tensor-cores](tensor-cores.md)) bit 31 on the ordinary UTCOMMA(.BLOCK16) ([tcgen05-isa](tcgen05-isa.md)), and the field
  map is B200's. With A held in TMEM the peak is 24,576 MAC/SM/cy, against 21,845 in plain SS
  [E0590, E0591, E0599].
- **The 96-B TMA swizzle** lays box rows of at most 96 B at a 96-B pitch, and then applies
  `A ^ ((A >> 7 & 1) << 4)`. Rows over 96 B, a nonzero span or atomicity, interleave,
  `16U6_ALIGN16B` or `.im2col::w::128` fault with 715 [E0587].
- **Identity.** The part is the NVIDIA B300 SXM6 AC with 148 SMs [E0436, E0412, E0587]. Some
  catalogs say 160 [U], so read `%nsmid` from the device.
- **Clocks.** The SM runs at 2032 MHz at boost and 2023-2033 across containers under idle and FFMA
  loads. The L2 runs at 1972.5 MHz at boost, 0.971 x the SM clock; measured in-kernel it is
  1965.0-1983.9 MHz at boost and 1546-1685 MHz under a bf16 GEMM power cap while the SM drops to
  1085-1380 MHz [E0415, E0436, E0546, E0588, E0589]. Under a sustained tensor load with uniform 1.0
  fills one board's SM held about 1905 MHz, 6.2-6.3 % below NVML [E0599].
- **DRAM differs per board.** Across all cells two B300 boards read 7.10-7.27 TB/s. In E0597 run b it
  read 7.17-7.27 TB/s over all cells, 0.5-2.5 % below the B200 of the same run on each 256-bit cell,
  and an earlier B300 run read 7.16 TB/s
  [E0348, E0597].

## RTX PRO 6000 (sm_120a): a different SM

The RTX PRO 6000 Blackwell Server Edition is GB202, compute capability 12.0, 188 SMs [E0436, E0412], and its SM is
not B200's: 48 warp slots instead of 64, 24 CTA slots [E0413, E0452], MOV on the FMA side, half the shuffle rate,
slow fp64, no tcgen05, and an L2 whose write bandwidth is shared by each aligned pair of SMs [E0602, E0603]. Every
sealed sm_120a record in this wiki ran on that board through the GPU service, except E0333 and E0336, which ran on a local Workstation Edition box and are used only on [clusters](clusters.md), with that caveat [E0436, E0412]. E0639 also names a Workstation Edition board, but only its DSMEM, SM-pair write, clock, register-limit and pointer-chase runs recorded clocks above the Server Edition's 2430 MHz maximum [E0639]. E0653, E0654 and E0655 ran on a Workstation Edition board throughout.

- **Tensor path.** The warp-level mma.sync path is the only tensor path, and it covers more kinds
  than on B200/B300: HMMA.16816 for f16 and bf16, QMMA.16832 for e4m3 and e2m1, IMMA.16832 for s8,
  and the block-scaled fp4 OMMA.SF.16864 [E0605]. QMMA.16832 also runs e5m2, e3m2 and e2m3
  natively, on a board whose edition was not recorded [E0639]. HMMA.16816 issues one instruction per SMSP every
  16.000 cycles, which is 512 MAC/SM/cy, half B200's warp path [E0604, E0605]. At the sustained
  loaded clock of 2429.6-2430.0 MHz the dense peaks are 467.8 TFLOP/s for f16 and bf16, 935.6 for
  e4m3 and e2m1, 932.1-932.2 TOPS for s8, and 1871.0 TFLOP/s for block-scaled fp4 [E0605].
- **Clocks.** NVML gives a 2430 MHz maximum. On the two boards E0605 ran, the in-kernel clock depended mainly on how long the load
  had run: short launches of 5-150 us read 2249-2325 MHz, and sustained warp-MMA and FFMA loads
  reached 2430 MHz about 68 ms (run a) and 77 ms (run b) into the first load [E0436, E0605]. Record the
  measured clock with every cycle count.
- **Memory.** GDDR7 (the seventh-generation graphics memory standard), 512-bit, pin 1597.6 GB/s; the board reads 1538 GB/s (96.3 % of the pin), writes
  1537 GB/s and copies 1466 GB/s [E0463]. The L2 hit is 344.6-348.4 SM cycles, about 19 % above
  B200 in cycles but about equal in nanoseconds at GB202's higher SM clock, which is a review estimate from the clocks [U], not a measurement. The L2 is 64 instances with a
  256 B interleave; one GPC caps L2 egress at 257-265 B/cy while its 16 SMs are active, and one SM
  per GPC holds 30.8 B/cy [E0465, E0466, E0499, E0505, E0520]. Reads never merge on GB202
  [E0502, E0520]. A write fits 32 B/cy per aligned SM pair, so two writers in one pair get 16 B/cy
  each [E0602, E0603]. In a dependent cold chase, 1.2-1.4 % of accesses run at least 400 cycles
  slow [E0509]. A phase fold puts 0.7-1.0 % of all accesses in a GDDR7 refresh-shaped stall that
  recurs every 3148.1 ns, shares its phase across SMs and adds a median of about 505 cycles, while
  the other 0.4-0.6 % are not periodic and have no identified cause [U: re-analysis of E0509]
  [E0509, E0510, E0511].
- **TMA is partly emulated.** Global-to-shared copies into `.shared::cluster` destinations compile
  to a runtime rank check and a driver syscall, and a copy into the CTA's own shared memory costs
  about 106 cycles more per copy than the native form; use `.shared::cta` destinations [E0601,
  E0602]. Multicast lowers to a driver call, and one 4 KB multicast to 2 CTAs takes about 253,000-265,000 cycles, about 600 times B200's 380-445 cycles [E0401, E0585]. From
  L2, 1D bulk copies top out at 32 B/cy per SM with up to 8 in flight; 2D tiles run one row per
  cycle, so 16-B rows give 16 B/cy. `prefetch.L2` is legal [E0601, E0602].
- **Placement and topology.** CTA 0 starts at smid 0; there are 12 GPCs, each with at least 14 SMs
  and none with 28 or more. 16-CTA clusters label 160 SMs as 10 GPCs of 16, and the 28 unlabelled
  SMs form the two 14-SM GPCs [E0412, E0504, E0518].
- **Legality.** The no-yield stall corner and the full encoding rules were not swept on sm_120a, so
  run every hand-edited encoding on its target chip [E0582, R0032].
- **Workstation Edition.** Its SM clock runs higher than the Server Edition's, so never mix the two
  editions' numbers. Under HMMA and QMMA loads of about 93 ms its SM clock held 2830-2837 MHz
  [Workstation Edition, E0639]. Its full-chip FFMA clock is not sustained: it starts at about 2.8 GHz,
  falls to 1.09-1.21 GHz at 113-133 ms under the software power cap, and from about 0.5 s holds
  2.22-2.34 GHz, as [clocks](clocks.md) shows [Workstation Edition, E0654]. A
  kernel that declares N registers, for N of 16, 24 and 32, can use `R(N-3)`, while `R(N-2)` faults
  with 715 [Workstation Edition, E0639]. A 256 MiB DRAM write runs at 1,684.8-1,715.5 GB/s and the third
  to fifth of five timed reads at 1,612.6-1,625.4 GB/s, three repeats each, while the first ran at
  1,546.3-1,752.7 GB/s and the second at 1,561.8-1,591.5, depending on what L2 held [Workstation Edition, E0654]. E0639's
  512 MiB streams, fp6 rates, L2 pair latencies and TMA ring rates, from runs that recorded no board,
  are on [memory-hierarchy](memory-hierarchy.md), [tensor-cores](tensor-cores.md) and [tma](tma.md).

## Cross-chip dependency and rate summary

These are the rules a hand-written SASS kernel must not break. The source column names the records,
and the owning page named below has the evidence and the conditions.

| rule | B200 | B300 | RTX PRO 6000 | source |
|---|---|---|---|---|
| ALU/FMA raw edge, same side and across sides | 4 and 5 cycles | 4 and 5 | 4 and 5 | [E0558, E0592, E0595] |
| XU (the SMSP unit that runs MUFU, POPC, I2F, ...) result | always wait on the write scoreboard; no safe fixed spacing | same | same | [E0338, E0441, E0421] |
| fp64 consumer | space by stalls: edge 8 cycles; the scoreboard does not protect | always wait on the write scoreboard | always wait on the write scoreboard | [E0594, E0595, R0004] |
| ISETP to a guard | 13 cycles, no scoreboard help | 13 cycles | 13 cycles | [E0437, E0592] |
| HMMA accumulator chain | 15-cycle gap, no scoreboard protection | 15-cycle gap, no scoreboard protection | exact at every stall tried, by a mechanism not measured | [E0534, E0033, E0392, E0653] |
| stall 0, no load outstanding | 33 cy/op | 33 cy/op | 34 cy/op | [E0597, R0010] |
| a taken branch | 10.56 cycles to the next instruction; alignment redirect unmeasured | 8-cycle redirect to a resident target, or 9 when the target is at offset 112 mod 128; 10.56 to the next instruction | 10.56 cycles to the next instruction, handover window about 11 | [E0435, R0022, R0050] |
| fixed-latency result with a scoreboard wait | the wait adds nothing | same | same | [E0058, E0439] |

The full edge tables, including the (a, b] brackets and the tested routes, are on
[issue-and-stalls](issue-and-stalls.md); the pipe rates are on [pipes-and-rates](pipes-and-rates.md).
The instruction-encoding legality per chip is on [legality](legality.md).

## Not known

- Rubin (sm_107a) silicon: only ptxas and nvdisasm output exists, so no Rubin timing fact is known.
- Whether the RTX PRO 6000 occupancy register law [E0452], shared-memory bandwidth and L2 clock
  follow B200's rules: none of these is measured on GB202. Its L2 partition count is not
  established, and the atomic and home-law probes show no two-partition signature [E0458, E0495],
  so B200's near and far rules are not known to hold there ([memory-hierarchy](memory-hierarchy.md)).
- Whether the (160, 192] MB displacement edge that a streaming-read fill gave on the GB202 Server
  Edition [E0459] means an L2 larger than the 128 MiB the driver reports, or a low-priority insertion
  of streaming reads. The other probes point to about 128 MiB: a dependent chase stays at L2 latency
  up to 128 MB on the Server Edition [E0029], a 128 MiB chase misses on part of its hops on the
  Workstation Edition [E0639], and the oldest 128 MB of a 256 MB write reads 670.3 cycles, between L2 and DRAM latency, which does not say how much L2 keeps
  [E0460-nevertouched-zero-path]. The fills that would settle it were not run [E0474, E0475, E0486,
  E0487].
- Whether the per-die SM split on a given B300 or B200 board can be read from software, other than
  by cluster probing.
