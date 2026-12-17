---
updated: 2026-12-17
sources: uarch-wiki/methodology.md
---
# Methodology (B200, B300, GB202)

How to measure without fooling yourself. Timers: [clocks](clocks.md). Default chip B200; an R tag is a B300 measurement.

## Hazards

- !! Timing never proves a dependency safe: a chain below its floor runs at full speed with stale values [R0002] → check values.
- !! Solo, empty-queue edges do not survive load: B300 XU edge 16 cy solo [R0003], stale through 24 with XU work queued [E0577]; one fp64 op issued 2 cy earlier keeps a result stale past 50 on B300 [R0048] → reproduce occupancy and queue, or use the scoreboard.
- !! Raw `clock64` has one epoch per GPC (8 on B200 and B300, 12 on GB202), up to seconds apart [E0412] → compare within a GPC; `%globaltimer` (32 ns tick) on one die [E0430]; across dies or GPUs only round trips and two-end sums are physical [E0608].
- !! A stamp does not wait for loads → consume the loaded register before the closing stamp [E0509].
- !! Under MPS one 700 error wedges the shared server for every user [R0030] → fault-proof kernels.
- !! Worker kernel timeout 0.8 s, not lifted by a batch-level timeout [E0493, R0054].
- !! Never grep-filter build output: it hides the stall-floor warning [R0042].
- !! A dense no-yield stream schedules exclusively, one warp can stall hundreds of cy [R0046] → save each warp's start and end stamps, check the windows overlap.

## Evidence and value checks

- Every launch starts with L1 empty → warm L1 inside the timed launch before the timed steps, or a first lap's L2 hits read as a footprint slope [E0656].
- Vary only the structure probed: a sweep that adds pages by adding cache lines measures the caches. TLB probe: bypass L1 (an L1 hit does not wait for a translation), hold a small L2-resident line count fixed, vary only the pages and their distance, and go past 64 GiB [E0656] → [TLB](../../uarch-wiki/memory-hierarchy.md#tlb). Rerunning one instrument on another chip does not confirm the instrument.
- Seal = 2 runs in separate batch submissions. Value check > timing, ladder > one rung; never upgrade a one-rung rate, a mean or a single run. A missing or degenerate cell never confirms.
- Never seed `MUFU.RCP` on 2.0 (an even number of stale links hides); use a `MUFU.SQRT` chain from 2.0 bitwise vs a scoreboard-linked gold arm [E0338], or a +1 accumulator. Pad the seed: MOV immediate stale at elapsed 2 on B300 [R0033].
- Count SASS: ptxas folded an integer-divide chain to zero [E0424] → XOR one into the dividend [E0427]. A control must be able to fail [E0310].

More: verdict labels → [uarch-wiki](../../uarch-wiki/methodology.md#read-a-number-before-you-trust-it); blind-spot table → [uarch-wiki](../../uarch-wiki/methodology.md#values-decide-correctness-not-timing)

## Ladders and fits

- Publish every rung, intercept; fit by differencing the top rungs, not OLS [E0281]. A top rung of 1.8 to 3.4 thousand cy reads the launch floor; ≥18 thousand reads throughput [E0497].
- Subtract instrument overhead (one chase arm: 79.00 cy/hop, 38 of them the instrument [R0034]) or publish only cancelling deltas. Never average issue interval, latency and throughput.
- Residual vs cell noise, not R squared [E0543]; test per unit before pooling [E0525]; only a 16-CTA cluster guarantees a GPC [E0518].

More: bias sign → [uarch-wiki](../../uarch-wiki/methodology.md#ladders-and-the-estimate); splitting cells, mask scans, bimodality → [uarch-wiki](../../uarch-wiki/methodology.md#fits-labels-and-planes)

## Clocks

- Calibrate Δ`clock64` / Δ`%globaltimer` over ≥1 ms [E0415]; never with NVML. Idle calibration holds for FFMA-bound kernels and, from ~150 ms on, an STG write storm; the clock under a DRAM read stream is not measured. Sustained tensor, uniform 1.0 fills: B200 1.843 to 1.844 GHz, B300 1.9047 GHz, 6.2 to 6.3 percent below NVML [E0599]; a 2 ms bf16 window on B200 averages 1.8192 GHz [E0591] → calibrate short tensor kernels over their own window.
- `CS2R.32 SR_CLOCKLO` stamps at issue, readable at elapsed 4; `S2R SR_CLOCKLO` fresh at 22 on B200, B300, 26 on GB202 [E0434]. B300 L2 = 0.971 times the SM clock [E0546].

More: short-window error, cross-container latency → [uarch-wiki](../../uarch-wiki/methodology.md#clocks-and-converting-cycles-into-time)

## Build and run

- One cubin, edit its SASS per arm, count each arm's instructions [E0416]. Keep address code identical across arms and vary a runtime constant: a B200 L2 stream read 81.4 vs 45.6 B/cy/SM when address code and page set changed together, cause unknown [E0513, E0514].
- One B300 board: timed bodies ≤24 KB for a warp alone, well below 16 KB for 2 warps per SMSP [R0051]. Never time one-shot code faster than ~4 cy/op on B200 or B300 → loop or warm [E0385].
- Sweep stall 0 too: 33 cy/op for NOP, MOV, IADD3 with no load outstanding on B200 and B300 [R0010, E0597]; B300 fp64 75 [R0004].
- Comparison arms in one KernelBox batch (cap 64 items [U]), interleaved: one-shot straight-line ladders of 1-3 cy/op moved up to ~1 cy/op between calls, likely cold fetch, so loop or warm them [E0423]. Each item gets a redrawn page map [E0517].
- Record `gpu_type`, `device_name`, `gpu.uuid`; never host paths, user names, IPs or container IDs. NCU locks the B200 SM at 1140.5 MHz → not a latency tool [E0546].

More: fetch costs, stall-0 per pipe → [uarch-wiki](../../uarch-wiki/methodology.md#build-the-benchmark-so-it-measures-the-edit); page-layout proofs → [uarch-wiki](../../uarch-wiki/methodology.md#run-the-measurement)

## Read a rate

- Name the denominator; per-SM x SM count is not a chip ceiling. Chip bandwidth = synchronised start, fixed window, every SM [E0589]. Show a flat ceiling can move [E0480].
- Measure a cost by removing it: later copies of an idempotent fence can be ~free. A lone-warp floor does not survive occupancy jitter [R0035, R0046].

More: sum vs span, fire-and-forget timing → [uarch-wiki](../../uarch-wiki/methodology.md#read-a-rate)

## Unknown

- Clock locking in the sandbox: `nvidia-smi -lgc` refused, the power cap is the working lever [U].
