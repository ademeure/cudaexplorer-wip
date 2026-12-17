---
updated: 2026-12-17
---
# Clocks and timers

B200, B300 and the RTX PRO 6000 Server Edition (GB202) run their SMs, L2 side, DRAM and front end on different clocks, and a cycle count is a time only after division by the clock of the domain that produced it. The sections below give the four domains, the SM cycle counter `clock64`, the 64-bit nanosecond `%globaltimer`, the SM and L2 clocks per chip and board, DVFS (dynamic voltage and frequency scaling) and power caps, and the conversion of cycles to time. The default chip is B200 (sm_100a), and clocks are in-kernel unless a line says NVML, the management reading that nvidia-smi reports. B200 and B300 measurements ran on Modal boards and the GB202 clock facts on the Server Edition board, except those labelled Workstation Edition; cross-die timer facts come from a box of two B200s joined by an NVSwitch fabric.

## The clock domains

**B200 at boost has four clock domains, and a bare cycle count means SM cycles.** Each domain has its own set of counters in Nsight Compute, or NCU. A measurement of exactly N SM cycles, a `%clock64` spin with one warp per SM, fitted against `gpu__time_duration.sum` over N = 4M and 16M gives [E0546]:

| domain | NCU units (instances) | B200 boost, MHz | B300 boost, MHz | ratio to SM on B200 | tag |
|---|---|---|---|---|---|
| SM and GPC | `sm` (148), `smsp` (592), `tpc` (74), `gpc` (8), `gcc` (8), `idc` (148), `l1tex` (148) | 1962.0-1963.8 | 2032.3 | 1 | [E0546] |
| L2 side | `lts` (184), `lrc` (184), `fbpa` (32) | 1962.6-1963.9 | 1972.5 | 0.9994-1.0007 on B200, 0.971 on B300 | [E0546] |
| DRAM | `dram` (64) | 3996.0 | 3996.0 | 2.035 | [E0546] |
| sys and front end | `fe` (1), `gr` (1), `gpu` (1), `sys` (2) | 1944-1947 | 1943 | 0.991 | [E0546] |

The table is B200 data from four containers, with B300's boost row alongside [E0546]. A GPC is a group of SMs and a TPC is a pair of them, and [placement](placement.md) owns the map from SM to TPC and GPC. The DRAM clock is fixed at 3996 MHz on both chips and equals the driver's memory clock, which nvidia-smi reports as "Memory". The sys domain runs slightly below the SM domain. The L2 side has its own phase-locked loop (PLL) and is not a divided SM clock, because under NCU's base lock the B200 SM is held at 1140.5 MHz while the L2 side runs at 1155.0 MHz and the sys domain at 1192.5 MHz [E0546].

The L2 slice clock f_L2, the rate at which the slices switch, can be measured without NCU. An atomic add into one word completes once per three L2 cycles, so a stream of `red.global.add.f32` to one word from every SM, 148 CTAs (thread blocks) of 32 warps with lane 0, gives f_L2 = 3 times ops per ns. The calibration anchor is H100, where 0.5700 times 3 = 1710.0 MHz against 1709.6 MHz from NCU `lts`. On B200 and B300 the method matches `lts` within 0.6 % by value, though the two never shared a container, and a single-lane `red.u32` runs at 0.776-0.781 times f_L2 [E0588].

| part and state | SM in-kernel, MHz | f_L2, MHz | NCU `lts`, MHz | tag |
|---|---|---|---|---|
| B200 boost, 6 containers | 1955-1965 | 1963.6-1969.9 | 1962.6-1963.9 | [E0588] |
| B200 under a power cap | 1016-1368 | 1299-1427 | not measured | [E0588, E0589] |
| B200 mid-ramp, three states | 1462, 1513, 1590 | 1460, 1517, 1593 | not measured | [E0588] |
| B300 boost, 6 containers | 2028-2032 | 1965.0-1983.9 | 1972.5 | [E0588] |
| B300 under a power cap | 1085-1380 | 1546-1685 | not measured | [E0589] |

**The L2 has DVFS states of its own.** Under the cap B300's SM falls by 42-47 % while its L2 falls by 20-22 %, and B200's L2 sits flat at 1299-1368 MHz within a cycle while its SM dithers between 1082 and 1320 MHz. The L2 clock equals the SM clock only at B200 boost and in B200's mid-ramp states [E0588]. Reductions or atomics that every SM sends to one 32 B sector complete at most once per L2 cycle, and that single-sector rate sits at a per-container mode of 1.000, 0.997, 0.972 or about 0.947 times f_L2, while what selects the mode is open [E0588]. This limits one hot sector, not a slice: all-hit reads spread over the slices move 1.80-1.88 sectors, or 57.5-60.2 B, per slice per L2 cycle [E0589]. The 0.947 mode is not a conversion factor, because on the warm-hit path at B200 boost every NCU domain reads 1962-1964 MHz. Do not scale L2 hops by 0.947 or by the video clock [E0546, E0588]. On B300 at boost the L2 runs 1972.5 MHz against the SM's 2032.3 MHz, which is 0.971 of it, and an L2-bound rate per SM cycle on B300 is 0.969-0.974 of B200's [E0546, E0589]. All-hit chip L2 read bandwidth follows f_L2 and not the SM or video clock [E0589], so the per-SM-cycle L2 read rates on [memory-hierarchy](memory-hierarchy.md) hold at boost only, while its per-L2-cycle figures hold under a cap. An L2 latency has the same count in SM cycles and in L2 cycles only on B200 at boost and in its mid-ramp states, because on B300 at boost the L2 runs at 0.971 of the SM clock and under a cap the two clocks move apart on either chip, so quote an L2 path in L2 cycles or in ns with both clocks. GB202's L2 clock is not measured.

The NVML "video" clock is none of these. In-kernel it reads 1867 MHz on B200 and 1860 MHz on B300 while the SM reads 1963.5-1964.5 MHz and 2027.3-2029.4 MHz [E0588], and no measured on-chip rate follows it. Do not convert a cycle count with it.

## The SM cycle counter and CS2R

**`CS2R.32 SR_CLOCKLO` reads the low word of `clock64` and stamps the cycle at which the instruction issues, so it waits for nothing and a consumer reads its result at elapsed 4 [E0434, R0019].** `clock64` is the SM's 64-bit cycle counter, and its epoch is shared by the SMs of one GPC. The counter belongs to one SM, so the warps of one CTA read the same clock and their per-op stamps merge into a single record of how the warps interleave [R0027, R0038]. `CS2R` copies a special register into registers.

| read | issue rate | when a consumer reads the new value | tag |
|---|---|---|---|
| `CS2R.32 SR_CLOCKLO` | 2.00 cycles per copy | fresh at elapsed 4 and stale at 2 | [E0434, E0460-ktime-primitives, R0019] |
| `S2R SR_CLOCKLO` | 2.00 cycles | elapsed 22 on B200 and B300 (stale through 19) and 26 on GB202 (stale through 22) | [E0434] |
| `S2UR SR_CLOCKLO` | 3.41 cycles per copy over 16 to 48 copies, 3.44 on GB202 | clean by about 30 cycles on B200, with its write scoreboard working at about 31 cycles | [E0429, E0460-ktime-primitives] |

`S2R` copies a special register into a general register, and `S2UR` reads into a uniform register. `S2UR` is not linear: it issues at 2.00 cycles per copy through 32 copies and 4.81 after that on B200 and B300, and GB202's ladder of 34, 75 and 144 cycles at 16, 32 and 48 copies gives 2.56 then 4.31 [E0429].

- **The stamp is the issue time.** Eight back-to-back `CS2R.32` at stall 1 step by exactly 2 cycles, and `S2R` stamps identically [E0434]. The stall-1 control word has the no-yield bit clear, defined on [issue-and-stalls](issue-and-stalls.md); at stall 1 the bit does not change this on B200 [E0460-ktime-primitives], and B300 gives the same 2.00 cycles per copy [R0019]. B300 with the bit set is not measured. On GB202 with the bit set, a `CS2R` at stall 1 issues 1 cycle from most neighbours, another `CS2R` included, in tests of two-instruction pairs only, while a `CS2R` before an IMAD or HFMA2 is held to 2 cycles [E0556], and a `CS2R` result is read fresh by an `IADD3` from elapsed 5 and by an `IMAD` from elapsed 6 there [E0556].
- **A CS2R.32 bracket adds 2 cycles on B300.** In straight-line code at stall 4 or more, n ops at stall s take s·n + 2 cycles, with zero residual at every rung for s = 4, 8 and 15 [R0001]. A differential reading cancels the 2, and a single bracket needs it subtracted. A timed loop adds its own constant per lap, so the 2 does not apply there.
- **A stamp does not wait for loads.** Right after an `LDG` that sets a scoreboard, `CS2R` stamps 4 cycles later, while a `NOP` that waits on that scoreboard costs 27 cycles, or 32 on GB202 [E0434]. A B300 bracket keeps its delta of 4 with a DRAM miss in flight [R0019].
- **The result is fresh at elapsed 4.** Waiting on the `CS2R`'s own write scoreboard at a gap of 2 cycles still reads stale on B200 [E0460-ktime-primitives]. Use `CS2R.32`, because plain `CS2R` writes a register pair [E0003].
- **A per-op probe distorts the stamp.** Under a per-op `CS2R` trace at the no-yield bit set the measured gaps on B300 quantize at 0, 4, 8 and 34 cycles, which is an instrument artifact with no measured cause [R0038].
- **ptxas does not preserve a clean `%clock` read.** It re-reads `%smid`, `%warpid` and the clocks every loop iteration, and hoists `%tid`, `%ctaid`, `%laneid`, the lane masks, `%nsmid` and `%nwarpid`. A `%clock` stream becomes half `CS2R.32` and half `S2UR`, or the uniform-register `CS2UR.32` on GB202, so a slow-result read appears in ordinary CUDA and the SASS needs checking [E0429].
- **To time a load, consume the loaded register before the closing stamp.** `LDG` then `STS` that reads the load, then the closing `S2UR SR_CLOCKLO` works, while `LDG` then `S2UR` times only the issue. A `red.global` also works as the consumer. On sm_100a ptxas has collapsed a `%clock64` pair around a load, and a restored pair still did not depend on the load, so check the SASS [E0509, E0511]. Put `#pragma unroll 1` on loops of individually timed memory operations, because unrolled ptxas issued several `ATOMG` before the first bracket closed, and 24 of 64 probes read about 5 cycles on B200, B300 and H100 while 16 of 64 did on GB202 [E0509].
- **Use a warm loop to time a short body.** On B300 a cold first pass pays a startup transient of about 85-90 cycles for operations under about 4 cycles, so run the body three times and time only the warm last lap [R0001], with warm bodies kept inside the fetch limit for the warp count in use, which [issue-and-stalls](issue-and-stalls.md) gives [R0051].
- **Inserting a stamp into a stall shadow costs nothing only for some splits.** On B200 a `CS2R` placed into a producer's stall shadow is free when the producer's stall splits as (2, S minus 2) with S at least 4, and a split at S = 3 costs exactly 1 more cycle [E0460-ktime-primitives]. `R2UR` reads the first active lane, so a warp-uniform stamp can be moved into a uniform register from any lane, including inside divergence [E0460-ktime-primitives].

## clock64 across SMs: one epoch per GPC

**Read on every SM at one `%globaltimer` instant, `clock64` forms one epoch per GPC: 8 epochs on B200, 8 on B300 and 12 on GB202.** The reads rendezvous at the tick with a spread of 0 ns across all 148 CTAs on B200 and B300 and all 188 on GB202 [E0412].

| | B200 | B300 | GB202 | tag |
|---|---|---|---|---|
| spread inside one epoch group, cycles | at most 40 | at most 43 | at most 71, about one 32 ns tick | [E0412] |
| largest offset between groups | 1.66 billion cycles, 0.84 s | 17.8 billion cycles, 8.76 s | 140 s of clock | [E0412] |

Never compare raw `clock64` values across GPCs, because smid 0 and smid 2 differ by 466 million cycles on B200 and 15.7 billion on B300 [U: re-analysis of E0412]. Inside one GPC or one cluster the values compare directly, and two SMs in one TPC agree to 30 cycles or less [U: re-analysis of E0412].

**Each GPC's counter also runs at its own rate.** On the 2×B200 box every SM of a GPC keeps one rate against its die's timer to 0.8-1.4 ppm over 26 ms and 0.1-0.3 ppm over 200 ms, while the GPCs differ: GPU 0's GPCs ran at 1960.5-1965.0 MHz, 2,171-2,264 ppm apart, and GPU 1's at 1955.1-1964.1 MHz, 4,539-4,542 ppm apart, and the same GPCs were slow in every run [E0608]. Over 1.6 ms windows a GPC's rate wanders about its mean by 15-87 ppm in the die-shared part and 18-63 ppm in the GPC-shared part, and the per-SM noise floor is 2.3-2.4 ppm [E0608]. A fit of `clock64` to the timer over a 10-40 ms phase misplaced events by up to 2.8 µs [E0609]. Convert a `clock64` interval with a rate measured on that SM over the same window, and use the timer for anything that crosses GPCs.

**How far the GPCs run apart moves with the load.** In 0.41 ms cells without weights the GPC median rates lay 0.02 % apart at the median and 0.31 % at most, and in cells where every SM read L2-resident weights 0.56 % apart at the median and 1.44 % at most. GPC 0 of die 0 was slowest in 242 of 252 loaded cells, up to 1.02 % below the median, at 1.9115 against 1.9312 cycles per ns [E0615]. Under a light load a polling probe read 0.22 % where those weight-free cells read 0.02 %, and why they differ is open [E0608, E0615].

The epoch groups equal the GPC map from cluster probing for every labelled SM [E0412, E0518]. Whether the group is the logical or the physical GPC is open, and [placement](placement.md) owns the map.

## The globaltimer

**`%globaltimer` is a 64-bit nanosecond timer that steps every 32 ns [E0430] and is one time base across the SMs of a GPU.** Across the two dies of a B200 and across two GPUs, only round trips and sums over both ends are physical.

- **Step.** The smallest step is 32 ns on B200, B300 and GB202. The low 5 bits are zero over about 400,000 reads per part, and the cycles per change are within 1.5 % of 32 ns at the calibrated clock [E0430]. The gcd over 336 windows is 32 [E0340]. On B300 a read across about 2000 cycles was a multiple of 32 ns [R0019].
- **Cost.** A dependent loop of `mov.u64 %globaltimer`, OR and a back edge costs 29.05 cycles per read, or 30.07 on GB202 [E0430], while the read alone issues at 2.00 cycles [E0429]. Nothing finer than about 30 cycles can be timed with it, not even the tick itself (63-75 cycles).
- **One base across SMs.** There were 0 inversions in 567 causally ordered cross-SM read pairs, 63 loads times 3 repeats on each of the three parts with a flag ring. The reads were at least 416 ns apart, so the test is blind below 32 ns [E0430].
- **Across the two dies of a B200.** On the 2×B200 box all 112,896 steps between consecutive timer edges in each of four runs were 32 ns, and at each tick the 69 or 78 SMs of a die read 9-10 distinct values spanning 9-10 steps, so no SM skipped a step [E0608]. A die-0 SM's store is seen on die 1 33.5-43.8 ns later than on die 0, plus X, where X is die 1's timer minus die 0's. Every closed loop crosses the dies equally often in both directions, so X cancels and no timing can measure it. A one-way time between the dies is therefore a convention, and only round trips and sums over both dies' ends are physical [E0608].
- **Across two GPUs.** The timers are seconds apart and drift. GPU 1's timer read about 4.79 s ahead of GPU 0's and drifted 2,446-2,470 ns/s within each of two launches and 2,421 ns/s between them, 201.3 s apart [E0608]. Symmetric round trips track the offset to about 5 ns within a launch if both halves are equally fast, which nothing can check [E0609]. [multi-gpu](multi-gpu.md) carries the offsets through its one-way times.
- **Pairing with the clock.** `CS2R.32 SR_CLOCKLO` followed by `CS2R.32 SR_GLOBALTIMERLO` samples the two about 1.5 ns, or about 3 cycles, apart, and the same order at both ends of a window cancels it [E0560]. One pair per window gives the launch's SM MHz [E0340].
- **Placing an event on the timer.** Right after the event at clock ce, read the clock and then the timer in a loop until the timer has changed four times, keeping at each change the new timer value eg_j and the clock read beside it ec_j. Each edge gives the event's time as eg_j minus (ec_j minus ce) times r, where r is the ns per cycle measured over tens of µs, and the event's time is the mean of the four. The four edges take about 0.6 µs. On B200 this places an event to 5-6 ns standard deviation, pairs of consecutive events give 6.1-6.4 ns, and a round trip timed on both the timer and the writer's `clock64` gives 4.9-5.0 ns per event. Why the two noise checks disagree is open [E0608, E0609]. For N events that truly coincide, the earliest of their four-edge times reads low by about 5-6 ns at N = 4 and 12-15 ns at N = 64 [E0608].

**`SR_CLOCKLO` keeps counting through a `nanosleep`.** On B200 a delayed CTA's body counted 59,652 cycles over 30.5 µs while its warps slept [E0560]. The same measurement read 1.957 GHz asleep against 1.962 GHz busy, but those came from one CTA each in two launches on GPCs it did not control, so whether sleep changes the SM clock is not measured [E0560].

### Waiting on time: nanosleep

`nanosleep` is a time from the timer's ns source, not a cycle count. For requests of 32 ns to 32768 ns it delivers the next power of two above the request, within 0.3 % up to 2048 ns and up to 3.4 % short above that at 32768 ns on B200 [E0431]. Above about 32 µs it undershoots, and past about 131 µs the request no longer controls the delay, so do not use `nanosleep` as a millisecond timer. On B200 asking for more even delivers less, since 262144 ns gives 182.3 µs against 224 µs for 131072 ns, while B300 and GB202 deliver more. These rows use the immediate operand with one warp alone on its SM, the saturated row is one sleep per repetition, and the knee was not located [E0431]:

| request | B200 | B300 | GB202 | source |
|---|---|---|---|---|
| 1-16 ns (floor) | 43.5 ns | 38.9 ns | 32.6 ns | [E0431] |
| 131072 ns | 224 µs | 257 µs | 217 µs | [E0431] |
| 262144 ns and above (saturates) | 182.3 µs | 775.7 µs | 333.1 µs | [E0431] |

The register form is not measured.

## The SM clock under load

**Idle and FFMA loads run at NVML on B200 and B300, and so does a DRAM-write (STG) storm from about 150 ms on, tensor loads with uniform operand fills run 6.2-6.3 % below it, and a power cap takes the SM clock down by 30-48 % in a dense bf16 GEMM burst [E0415, E0599, E0588, E0589].** These are in-kernel values of 1000 times Δclock64 divided by Δ%globaltimer, in MHz on Modal [E0415, E0599]:

| load | B200 | B300 | tag |
|---|---|---|---|
| idle, one warp | 1964.8 | 2032.5 | [E0415] |
| FFMA, 32 warps per SM, 1 s | 1965.1 | 2032.7 | [E0415] |
| FFMA, 64 warps per SM, 10 s, first to last second | 1959.7 to 1960.0 | 2032.4 to 2032.4 | [E0415] |
| read loop over a zero-filled 256 MB buffer, 1 s; bandwidth not measured, so not shown to be DRAM-bound | 1964.6 | 2029.8 | [E0415] |
| tcgen05 bf16 or MXF4, or HMMA, uniform 1.0 fills, 10 s | 1843-1844 | 1904.7 | [E0599] |
| STG storm, from about 150 ms on | 1964.6 | 2030.4 | [E0599] |
| probe kernels during a bf16 GEMM burst's software power cap | 1016-1368 | 1085-1380 | [E0588, E0589] |

- **Tensor load.** The tensor clock is 6.2-6.3 % below NVML and flat over 10 s, while NVML reads 1965 MHz on B200 and 2032 MHz on B300 [E0599]. Every tensor load E0599 ran, from about 410 W on HMMA to about 600 W on tcgen05, ran at this one clock, but all of them used uniform 1.0 operand fills, so the datapath barely toggled [E0599]. A dense bf16 8192 x 8192 `torch.matmul` on random data drives the board into its 1000 W software power cap, and probe kernels run during the cap read 1016-1368 MHz on B200 and 1085-1380 MHz on B300 [E0588, E0589]. Neither value is a production GEMM's clock, so measure the clock inside the timed kernel. Within a 500 ms B300 HMMA arm, all 148 SMs slowed together for about 100 ms in each of two runs, to an average HMMA rate 8.6 % and 10.5 % below the ladder's, while the SM clock rose from 1905 to about 1920 MHz, and the arm's own load check withheld its result, so the cause is unidentified [E0605 B300]. B200 starts at 1.75 GHz, rises to 1.84 GHz over the first 2 ms [E0591], and is settled by about 100 ms [E0599]. Each load was measured on one board, and B300's bf16 level matches two more boards [E0591].
- **The rest.** Idle and FFMA loads stay within 0.3 % of NVML on B200 and B300, and the first 2 ms of an FFMA burn were within 0.05 % of steady [E0415]. Drift is under 0.05 % over 10 s at the full warp cap, and the largest load effect is 0.28 % on B200 between half and full occupancy [E0415]. No clock under a verified DRAM read stream exists: E0415's read arm never measured its bandwidth, and E0599's retries reported 17.3-30.6 TB/s, above the 8 TB/s DRAM peak, and in its second run drew 982-1092 W and hit the power cap on both chips, so it was not a DRAM stream either [E0599]. A verified DRAM-write storm at 7.25-7.7 TB/s draws 941-952 W, close to the 1000 W cap [E0599]. No measurement covers minutes.
- **Persistent TMA and tcgen05 load.** Under a mixed persistent decode load across all 148 B200
  SMs, the SM clock settles at 1.78-1.86 GHz, below 1.965 GHz, depending on the tensor issue duty,
  with only mild `sw_power_cap` throttling near 1,000 W [U].
- **Containers.** Across containers the clock spans 1955-1965 MHz on B200 and 2023-2033 MHz on B300 [E0493, E0500, E0589], and one container per chip reads about 1965 MHz on B200 and 2032.7 MHz on B300 idle and under FFMA [E0415], so a clock from one container does not bind another.
- **GB202.** On the Server Edition, NVML's maximum is 2430 MHz [E0605] and idle reads 2342.7 MHz
  [E0412]. A sustained warp-MMA or FFMA load ran at 2429.6-2430.0 MHz with no drop under tensor
  load, and reached that only after continuous load: the first FFMA stretch of each call started at
  2295 and 2330 MHz and stepped up to 2430 MHz about 68 and 77 ms in. Short launches of 5-150 µs read
  2249-2325 MHz, and one of two other boards read 2398.9 MHz under FFMA in a smoke run only
  [E0605]. Across boards and containers the steady SM clock is 2281-2430 MHz
  [E0398, E0412, E0436, E0518, E0605]. On GB202 the idle clock matches neither short launches nor
  sustained loads, so an idle calibration is unreliable for the loads tested.
- **GB202 Workstation Edition.** The Workstation Edition clocks higher than the Server Edition, so never
  mix the two editions' clock or DRAM numbers. E0639's short launches on it read 2730-2815 MHz, and
  HMMA and QMMA loads of about 93 ms held 2830-2837 MHz [Workstation Edition, E0639]. A full-chip FFMA
  kernel, 188 CTAs of 1,024 threads on an otherwise idle board, does not hold its clock: it starts at
  about 2.8 GHz and falls from about 66-90 ms to 1.09-1.21 GHz at 113-133 ms. It then swings back and
  forth with shrinking swings, and from about 0.5 s holds 2.22-2.34 GHz, with medians of 2,295.6 and
  2,292.7 MHz over the last 0.5 s of two 1 s runs. nvidia-smi reported the software power cap as the active reason
  during the runs, and no thermal reason, at 38.7 degrees Celsius or below. The board's power limit
  was not recorded, and no run lasted longer than 1 s [Workstation Edition, E0654]. E0639's
  148-150 ms run fell to 1427-1517 MHz from about 102 ms [Workstation Edition, E0639] and ended long
  before the clock settled [E0654], most likely under the same cap [U: inference].
- **Store storms.** In a store storm the exit block's clock-to-timer ratio read 1.912-1.923 GHz in k_ldg8192 with 16,384 warps and two runs, and 1.860 GHz in dsv4 shared with 2,368 warps and four launches, flat over 190-1090 ns spans and 3 µs cross-warp baselines, so it is a rate and not a sampling lag on that one B200 [E0560]. In windows of at least 1 ms a 2 s storm runs at the NVML clock from about 150 ms on [E0599], so the drop belongs to µs windows and its cause is not established.

### DVFS and power caps

**The working DVFS lever on Modal is the power cap, because the clock-setting tools are refused.** `nvidia-smi -lgc`, `-ac` and `-pl` are refused even as root because there is no `CAP_SYS_ADMIN` [E0547]. A dense bf16 8192² GEMM burst on random data holds NVML reason `0x4`, SwPowerCap at 1000 W on B200, and probe kernels during the cap read the SM at 1016-1368 MHz in-kernel on B200 and 1085-1380 MHz on B300, with recovery in about 40-100 ms [E0588, E0589]. NVML follows the power cap and not the tensor clock [E0599]. While a CUDA context lives the driver holds the application clock, SM 1965 MHz on B200 [E0589]. The NCU base lock is a different lever: it holds the B200 SM at 1140.5 MHz and the L2 side at 1155.0 MHz [E0546], so an NCU duration is not at boost.

## Measuring the clock in a kernel

**Measure the clock in the timed kernel, on the same SM, as Δclock64 divided by Δ%globaltimer.**

| step | method and condition | measured basis | source |
|---|---|---|---|
| 1 | One warp per SM reads `CS2R.32 SR_CLOCKLO` and then `CS2R.32 SR_GLOBALTIMERLO` at the start and again at the end of the window, and computes (clock1 minus clock0) divided by (timer1 minus timer0) in cycles per ns, times 1000 for MHz | the pair samples the two counters about 3 cycles apart, and the same order at both ends cancels the offset | [E0560] |
| 2 | A window of at least 1 ms | 5 µs windows show a 38 % excursion that does not exist, 2 ms windows show 0.1 %, and phase-locked exits make 200 ns windows read 2.10 GHz | [E0415, E0560] |
| 3 | The rate on the SM whose cycles are converted | `clock64` is a per-GPC epoch, and the GPCs differ by 0.02-1.44 % depending on load, so a rate from another SM, GPC or launch can be off by more than 1 % | [E0608, E0615] |
| 4 | Never NVML, nvidia-smi, the driver's clock attribute or a spec sheet | under tensor load the SM is 6.2-6.3 % below NVML and NVML does not show it, and an idle calibration holds only for FFMA-bound kernels and, from about 150 ms on, a DRAM-write storm on B200 and B300 | [E0599, E0415] |
| 5 | The time from `%globaltimer`, the cycles from each SM's `clock64` | for a rate that counts cycles against wall time across SMs | [E0430, E0412] |
| 6 | A stamp is issued, not completed | a bracket around a body that waits a scoreboard includes the wait, and a bracket whose close does not consume the body's result measures issue distance only | [E0434] |

Count laps at stall 4: at stalls 1-3 the uniform loop tail runs one lap too many and silently biases a rate [E0461-warpclock-lap-control]. For the value checks and ladders that decide whether a measured rate is real, see [methodology](methodology.md).

### Converting cycles to time

A cycle count becomes a time by division, with ns equal to cycles divided by the clock in GHz. One B200 cycle is 0.542 ns at 1.8434 GHz and 0.509 ns at 1965 MHz [E0599], so a 33-cycle stall is 17.9 ns at the uniform-fill tensor clock and 16.8 ns at NVML, and an NVML conversion is 6.2 % short. An L2 path quoted in SM cycles divides by the SM clock, one quoted in L2 cycles divides by f_L2, and an interval that crosses two clock domains has no single cycle count, so quote ns with both clocks.

A peak in FLOP/s is a cycle rate times a clock. Computed here from the MAC rates and SM counts on [tensor-cores](tensor-cores.md) and [chips](chips.md). These peaks use E0599's clock for uniform 1.0 fills, and a GEMM on random data that reaches the power cap runs slower [E0599, E0588].

| part | path | inputs | peak | source |
|---|---|---|---|---|
| B200 | dense bf16 tcgen05, M128 N256 | 4096 MAC/SM/cy × 148 SMs × 1.8434e9 × 2 | 2.23 PFLOP/s | [E0599] |
| B200 at NVML | the same shape | 1965 MHz in place of the tensor clock | 2.38 PFLOP/s, 6.6 % more | [E0599] |
| B300 | the same shape | 4096 MAC/SM/cy × 148 SMs × 1.9047e9 × 2 | 2.31 PFLOP/s | [E0599] |
| GB202 | HMMA | 512 MAC/SM/cy × 188 SMs × 2.43 GHz × 2 | 467.8 TFLOP/s | [E0605] |

Each is a ceiling at a stated clock on one board, and the clock is the first input to verify.

## Not known

- GB202's L2 clock, and whether L2 hit latency follows f_L2 there.
- How the SM clock behaves over minutes and under production GEMM and attention kernels. The tensor-load clocks held for 10 s on single boards [E0599].
- What causes the µs-window clock drop in store storms [E0560].
- Whether the epoch groups are logical or physical GPCs, and how far apart the GPCs run on boards other than the one 2×B200 pair [E0412, E0608].
- Why an SM inside a large kernel saw `%globaltimer` change only every 287 cycles, about 146 ns, in steps of 128 or 160 ns, while a dedicated probe saw every 32 ns step, and why the four-edge method's two noise checks disagree [E0608, E0609].
- Whether sleeping warps change the SM clock; the asleep and busy readings, 1.957 and 1.962 GHz, came from one CTA each in two launches on uncontrolled GPCs [E0560].
- Whether the offset between the two dies' timers stays constant. No closed loop can measure it, so no kernel can.
- What the NVML video clock is.
- Why `S2UR`'s rate steps up after 32 copies on B200 and B300 [E0429].
