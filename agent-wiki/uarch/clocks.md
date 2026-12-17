---
updated: 2026-12-17
sources: uarch-wiki/clocks.md, uarch-wiki/ninja-tricks.md
---
# Clocks and timers (B200, B300, GB202)

Owns clock domains, `clock64` and CS2R stamps, `%globaltimer`, nanosleep, clocks under load and caps, cycles to time. In-kernel clocks unless marked NVML.

## Hazards

- !! Never compare raw `clock64` across GPCs: each GPC has its own epoch (smid 0 vs 2: 466 million cycles on B200, 15.7 billion on B300) [U: re-analysis of E0412]. Use `%globaltimer` across GPCs.
- !! Never convert cycles with NVML, nvidia-smi, the driver attribute, a spec sheet or the NVML video clock [E0588]: under tensor load the SM runs 6.2-6.3 % below NVML, invisibly [E0599]. Never scale L2 hops by 0.947 [E0546, E0588].
- !! Clock windows under 1 ms lie: 5 µs windows show a 38 % excursion that does not exist [E0415, E0560].
- !! A stamp is the issue time; a bracket whose close does not consume the body's result times issue only [E0434]. To time a load, consume its register before the closing stamp (`LDG` → `STS` of it → `S2UR SR_CLOCKLO`, or a `red.global`); sm_100a ptxas collapsed a `%clock64` pair around a load → check SASS [E0509, E0511]. Put `#pragma unroll 1` on timed memory loops [E0509].
- !! ptxas turns a `%clock` stream into half CS2R.32, half S2UR, a slow-result read → check SASS [E0429].
- !! Read a CS2R.32 result at elapsed ≥ 4; waiting its own write scoreboard at gap 2 still reads stale on B200 [E0460-ktime-primitives]. Plain CS2R writes a register pair [E0003].
- !! Count laps at stall 4: at stalls 1-3 the uniform loop tail runs one lap too many [E0461-warpclock-lap-control]. Time a warm lap, never one-shot code [R0001, R0051].
- !! An NCU duration is not at boost: NCU's base lock holds the B200 SM at 1140.5 MHz [E0546].
- !! A one-way time between the two B200 dies, or two GPUs, is a convention; only round trips and sums over both ends are physical [E0608].
- !! nanosleep undershoots above ~32 µs, and past ~131 µs the request no longer controls the delay [E0431].

## Clock domains and load

- Boost: SM 1962.0-1963.8 MHz on B200, 2032.3 on B300; the L2 has its own PLL, 1972.5 on B300 (0.971 of SM); DRAM 3996.0 on both [E0546]. A bare cycle count means SM cycles.
- Tensor load (tcgen05 or HMMA, 10 s, uniform 1.0 fills only): 1843-1844 MHz B200, 1904.7 B300, 6.2-6.3 % below NVML [E0599]; a random-data GEMM can hit the power cap (below) → measure the clock in the timed kernel. Idle and FFMA stay within 0.3 % of NVML on B200 and B300 [E0415]; an STG storm runs at NVML from ~150 ms [E0599]; the clock under a DRAM read stream is not measured [E0599]. B200 starts at 1.75 GHz, settled by ~100 ms [E0591, E0599].
- Mixed persistent TMA and tcgen05 load across 148 B200 SMs settles at 1.78-1.86 GHz by tensor issue duty, with mild `sw_power_cap` throttling near 1,000 W [U].
- Power cap (random-data bf16 GEMM burst; probe kernels during the cap): B200 SM 1016-1368, f_L2 1299-1427 MHz [E0588, E0589]; B300 SM 1085-1380, f_L2 1546-1685 MHz [E0589]. All-hit L2 read bandwidth follows f_L2 [E0589], so per-SM-cycle L2 rates on [memory-hierarchy](memory-hierarchy.md) hold at boost only.
- Containers span 1955-1965 MHz on B200, 2023-2033 MHz on B300 [E0493, E0500, E0589]; on Modal `nvidia-smi -lgc`, `-ac`, `-pl` are refused [E0547].
- GB202 Server Edition (NVML max 2430 MHz): sustained loads step up from 2295 and 2330 MHz to 2429.6-2430.0 MHz about 68 and 77 ms in; 5-150 µs launches 2249-2325 MHz [E0436, E0605]; 2281-2430 MHz across boards [E0398, E0412, E0436, E0518, E0605]. Idle 2342.7 MHz matches neither → an idle calibration is unreliable for the loads tested [E0412, E0605].
- GB202 Workstation Edition: short launches 2730-2815 MHz; HMMA and QMMA hold 2830-2837 MHz over ~93 ms [Workstation Edition, E0639]. Full-chip FFMA (188 CTAs of 1,024 threads, idle board) not sustained: ~2.8 GHz to ~66-90 ms, 1.09-1.21 GHz at 113-133 ms, 2.22-2.34 GHz from ~0.5 s (medians 2,295.6 and 2,292.7 MHz, last 0.5 s of two 1 s runs); nvidia-smi: software power cap, no thermal reason, ≤38.7 °C; power limit not recorded, runs ≤1 s [Workstation Edition, E0654]. E0639's 148-150 ms run (1427-1517 MHz from ~102 ms) ended before the clock settled, most likely the same cap [U: inference] [Workstation Edition, E0639, E0654]. Never mix the editions' clocks.

More: NCU units, sys clock, measuring f_L2 by `red.global`, L2 rate modes, GB202 clocks, store-storm drops → [uarch-wiki](../../uarch-wiki/clocks.md#the-clock-domains), [load](../../uarch-wiki/clocks.md#the-sm-clock-under-load)

## Stamps and timers

| read | issue rate | new value read at | tag |
|---|---|---|---|
| CS2R.32 SR_CLOCKLO | 2.00 cy | 4 | [E0434, R0019] |
| S2R SR_CLOCKLO | 2.00 cy | 22 B200, B300 | [E0434] |
| S2UR SR_CLOCKLO | 2.00 cy to 32 copies, 4.81 after (B200, B300) | ~30 cy on B200 | [E0429, E0460-ktime-primitives] |

- CS2R.32 stamps at issue and waits for nothing, so after a scoreboarded LDG it stamps 4 cy later [E0434]. One counter per SM [R0027]. A B300 single bracket adds 2 cy (straight-line, stall ≥ 4) [R0001]; a differential reading cancels it.
- GPCs run at their own rates, spread 0.02 % median without weights, 1.44 % max with L2-resident weights on every SM [E0615] → convert with a rate measured on that SM over the same window.
- `%globaltimer`: ns, steps every 32 ns on all three chips, one time base across a GPU's SMs [E0430]. A dependent read loop costs 29.05 cy, 30.07 on GB202 [E0430], so nothing finer than ~30 cy is timeable with it.
- MHz = 1000 × Δclock64 / Δ%globaltimer by one warp on the SM whose cycles you convert, reading `CS2R.32 SR_CLOCKLO` then `CS2R.32 SR_GLOBALTIMERLO` in the same order at both ends of a ≥ 1 ms window [E0560, E0415].

More: GB202 CS2R → [uarch-wiki](../../uarch-wiki/clocks.md#the-sm-cycle-counter-and-cs2r); epoch spreads → [uarch-wiki](../../uarch-wiki/clocks.md#clock64-across-sms-one-epoch-per-gpc); cross-die offsets, event placement → [uarch-wiki](../../uarch-wiki/clocks.md#the-globaltimer); FLOP/s peaks → [uarch-wiki](../../uarch-wiki/clocks.md#converting-cycles-to-time)

## nanosleep

Requests of 32-32768 ns deliver the next power of two above the request (immediate operand, one warp alone on its SM) [E0431]:

| request | B200 | B300 | GB202 |
|---|---|---|---|
| 1-16 ns (floor) | 43.5 ns | 38.9 ns | 32.6 ns |
| 131072 ns | 224 µs | 257 µs | 217 µs |
| ≥ 262144 ns (saturates) | 182.3 µs | 775.7 µs | 333.1 µs |

## Tricks

### T8. Stamp a real kernel's phases for free with a CS2R.32 split into an existing stall
(free split measured on B200; needs SASS)
- How: take a row with stall S ≥ 4, set it to 2, insert the stamp at S - 2 (ctrl mode 'pins'): `FFMA R12, R4, R5, R12 {S2}` (was {S6}), then `CS2R.32 R40, SR_CLOCKLO {S4}`. Store stamps once after the loop. clock() is not equivalent (half S2UR) [E0429].
- Payoff: B200 split costs 0 cy, 1 at S = 3 [E0460-ktime-primitives]; readable after 4 cy vs ~30 for S2UR [E0434, E0460-ktime-primitives].
- Limits: split unmeasured on B300 [R0019]; GB202 differs with the bit set [E0556].

### T47. Back off with nanosleep requests of 2^k - 1 ns, capped at 32767 ns
(B200, B300, GB202)
- Why: exactly 2^k sleeps 2^(k+1) ns (B200: 1024 ns sleeps 2046.9 ns, 1000 ns sleeps 1022.8 ns) [E0431], so doubling from a power of two overshoots twofold.
- How: immediates 63, 127, 255, … up to 32767 as an unrolled ladder picked by a level counter, or verify a register-operand nanosleep against `%globaltimer` first. `nanosleep(1)` for the shortest pause. Above ~32 µs spin on `%globaltimer`.
- Payoff: each power-of-two request sleeps 2.0× the request [E0431]; halving the delivered step is computed, not run as a backoff [U: inference].
- Limits: immediate operand, one warp alone on its SM [E0431]; register form, several sleeping warps, the knee and `nanosleep(0)` not measured.

### T48. Under a power cap the SM and L2 clocks separate: budget L2-bound work in L2 cycles or ns, tune in the sustained state
(B200, B300)
- Why: B300 cap: SM falls 42-47 %, L2 only 20-22 % [E0588, E0589]; even at boost B300's L2 runs at 0.971 of SM [E0546, E0589].
- How: measure per SM over ≥ 1 ms; tune after ≥ 100 ms of the same load (cap recovery ~40-100 ms) [E0599, E0588, E0589]; re-run tile sweeps capped if production runs capped.
- Payoff: 1965 MHz in place of the 1.8434 GHz uniform-fill tensor clock overstates B200 bf16 peak by 6.6 % [E0599]; a random-data GEMM at the power cap runs lower [E0588, E0589]. That capped kernels want other tiles is a hypothesis.
- Limits: boards with no clock lock, only a synthetic GEMM burst capped; DRAM under the cap not measured [E0546].

## Unknown

- GB202's L2 clock.
- The SM clock over minutes, under a DRAM read stream, and under production GEMM and attention kernels.
- Whether sleeping warps change the SM clock [E0560].
