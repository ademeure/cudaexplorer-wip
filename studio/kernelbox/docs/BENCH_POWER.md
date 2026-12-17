# Power during timed launches (`benchmark.power`)

Every timed `run_cubin` item (`benchmark` block: `kbox run --bench`,
`kbox sass ab --remote`, `kbox climb`, KernelScope, any MCP caller) samples
the GPU's power while its timed launches run, on its own thread, and reports
a few numbers per item. This page says what is read, how fast, what the
numbers mean and do not mean, and what was measured on silicon. The code is
`studio/kernelbox/python/kernelbox/power_sampler.py`; the item contract is
`kbox_help('run_cubin')`.

## Switches

| Where | Spelling | Effect |
|---|---|---|
| request | `benchmark.power: true` (default) / `false` / `"raw"` | sample / do not / sample and also return every reading |
| MCP server | `KBOX_POWER_SAMPLES=0` (settings row `power_samples`) | the default for items that do not say becomes `false`; an item's own `true` or `"raw"` still samples |
| `kbox run`, `kbox sass ab --remote`, `kbox climb init/try/why/validate` | `--no-power` | sends `benchmark.power: false` |
| `kbox run` | `--power-raw FILE` | sends `"raw"` for the timed item and writes its readings to FILE |

A client sends the key only to a server whose `server_status.capabilities`
has `run_cubin_power_samples`. The GPU worker is deployed apart from the
MCP server: a worker older than the key refuses an item that sends it
(`unsupported options: ['power']`, to which the router appends "the GPU
worker predates benchmark.power: redeploy it, or omit benchmark.power", and,
when the server's own `KBOX_POWER_SAMPLES=0` sent the key, says to unset it:
so turn the default off only with a worker that has the capability), and
answers an item that does not send it with no power block, which the router
marks `power: {unavailable: "not honoured: ..."}` (advisory: the item's
`ok` and timings stand). A client reading a result from a server that
predates all of this prints `power: not sampled`.

## What the result says

`benchmark.power` is one of:

- `{off: why}`: the item or the server's default turned it off;
- `{unavailable: why}`: no pynvml in the worker, NVML would not start, the
  item's GPU UUID is unknown, or the board answers no power reading. Power
  never fails a run;
- the numbers:

| Key | Meaning |
|---|---|
| `counter` | the series the numbers come from: `TOTAL_POWER_SAMPLES` (the driver's own buffer), `GetPowerUsage` (polled), or `energy` (the energy counter alone) |
| `n` | readings inside the window (polled: readings that changed from 1 s into it, since `GetPowerUsage` averages the last ~1 s on Ampere, but GA100, and newer boards) |
| `interval_ms` | their median spacing: NVML's refresh period as seen |
| `window_ms` | the window: from just before the first timed sample to just after the last (no warmup, no `launches: "auto"` pilot, no check launch) |
| `busy` | the share of the window inside timed event pairs (the GPU time the benchmark measured, summed) |
| `mean_w`, `max_w` | time-weighted mean and the largest reading, W; none under 4 readings |
| `energy_mj`, `energy_mean_w` | the energy counter's difference across the window's edges, and that over the window; only when `benchtime` is at least 1 s: each edge read returns the ~100 ms counter's last refresh, so the difference spans the window +-100 ms (+-10% at 1 s); a shorter window skips the two 2-11 ms reads |
| `throttle` | clocks-event reasons seen in the window (power cap, thermal, ...), idle and settings left out |
| `note` | too few readings, a window too short for `energy_mean_w`, or a window the kernel fills less than half of |

`busy` is the honest limit on what the power is. With one launch per event
pair and the default full-clean L2 start, most of a short kernel's window is
the L2 preparation (a memset and a read sweep of scratch) and the host's
round trips: a 10 us kernel fills 2-5% of it, and `mean_w` is then the
power of that mix. The `note` says "the window's power, not the kernel's"
whenever the kernel fills less than half the window (under `l2_start: warm`
the one untimed warm launch before each sample counts too). For a kernel's own
power, chain launches (`benchmark.launches`, `--launches auto` under
`--l2-start warm` or `none`) or time a kernel long enough to fill the
window. A withheld benchmark (its check launch failed) drops the power with
the timings.

`"raw"` adds `power.raw`: the polled rows (host monotonic time after the
window opened, mW, SM MHz, reason bits; a row is the first poll that saw a
new value), the driver's samples (host unix time after the window opened,
mW), the poll count and rate and the NVML time spent. The worker returns it
inline (zlib + base64); the MCP server moves every raw block of a call into
ONE artifact (kind `bench_power_raw`) and leaves `{artifact, item, rows}`
(read it with `artifact_read`; `kbox run --power-raw FILE` does).

## Where the shared pieces live

The sampler is KernelBox's, but what KernelScope must read the same way lives in kerneltools, the
library under both apps, and KernelBox imports it back under its old names:

- The request's key, its values and their check, the capability and the router's not-honoured
  notes are `check_power` and the constants beside it in
  `studio/kerneltools/python/kerneltools/power.py`, and `power_sampler.check_request` calls it.
- One arm's power pooled over its rounds is `pool_power` in the same file, which
  `kernelbox.remote_run` re-exports. `decode_power` and `decode_sm_clock` beside it read one
  item's block and its SM clock into a fixed shape.
- The raw readings' decoder is `decode_raw` in `studio/kerneltools/python/kerneltools/phased.py`,
  which reads `bench_power_raw@1` and the phased `@2` format, and which `power_sampler` re-exports.
  `decode_artifact_item` beside it finds one item in the stored artifact, as
  `kbox run --power-raw FILE` does.

## What NVML serves

These numbers were measured in Modal containers with `studio/kernelbox/tools/power_check.py`: the
cost of one call (p50, p90) and how often its value changes, idle and under an fp16 matmul load.

| Source | H100 80GB HBM3 | L4 | RTX PRO 6000 Blackwell Server Edition | refresh |
|---|---|---|---|---|
| `nvmlDeviceGetSamples(TOTAL_POWER_SAMPLES)` | 1.0 ms, 2.7 ms | 0.27 ms, 0.47 ms | 0.28 ms, 1.2 ms | a sample every 20 ms, ~119 kept (~2.4 s), host-unix timestamps |
| `nvmlDeviceGetPowerUsage` | 0.9 us | 1.7 us | 0.8 us | ~100 ms |
| field `POWER_INSTANT` (+ `TOTAL_ENERGY`, one call) | 5.0 ms, 11 ms | 2.6 ms, 3.5 ms | 2.3 ms, 4.2 ms | ~100 ms (its timestamp is the query's) |
| `nvmlDeviceGetTotalEnergyConsumption` | 4.4 ms, 8.9 ms | 2.0 ms, 2.6 ms | 1.9 ms, 3.7 ms | ~100 ms |
| SM clock, clocks-event reasons | ~1 us | ~2 us | ~1 us | cached (on RTX PRO 6000 they share the polled power's 100 ms tick) |

So the fastest source is the driver's own buffer, at 50 samples a second. The polled power
changes 10 times a second, and the "instant" field and the energy counter cost milliseconds per
call. A first design polled the field continuously (5 ms calls back to back), and on the L4 a
1 ms kernel then read +1.55% +- 0.67% slower with power on (6 interleaved rounds), which is the
kind of shift a timing tool must not make. The sampler therefore never makes a costly call while
the launches run:

- A thread wakes every 10 ms (a tenth of the polled power's refresh) and reads only the cached
  three values (power, SM clock, reasons). After a poll that took t it waits at least 9 t, so its
  NVML time stays under 10% of its wall time even on a board where these reads are slow.
- It drains the driver's buffer once a second, and once after the window.
- The energy counter is read on the caller's thread at the window's edges, outside the timed
  samples, and only for a `benchtime` of 1 s or more.
- Which sources a board answers is probed once per process and board (the probe's energy call
  costs milliseconds), not once per timed item.

With this design (10 ms polls), all three boards gave 50 polls in a 0.5 s window (99 Hz),
0.5-1.3 ms of NVML time in all, and 25 driver samples (one per 20.0 ms) inside the window.

## Sensor timing on RTX PRO 6000 (phased runs)

Phased-timing dispatches on a Modal RTX PRO 6000 Blackwell Server Edition timed each sensor
against a load that switched on for 201.1 ms and off for 196.2 ms, its edges placed on
`%globaltimer` and mapped to the host clock through the worker's bracketed marker reads (44
rising and 44 falling edges over two dispatches). The fit models each reading as an average
over a window of width w that ends d before the reading's time, searching d from -13 to 103 ms
and w up to 103 ms. A sensor's alignment error adds the marker fit's residual, the median
spacing between its readings and half of both 95% intervals, so a delay within it cannot be
told from zero.

| Sensor | When it changes | What a reading is |
|---|---|---|
| driver buffer (`TOTAL_POWER_SAMPLES`) | a sample every 20 ms (modal spacing) | an average over about 29.5 ms (95% interval 27.0 to 32.75 ms), not an instant reading; its fitted delay, -1.75 ms, is inside its 24 ms alignment error |
| `GetPowerUsage` | every 100 ms | unresolved: the fit ran to the edge of its search |
| SM clock | on GetPowerUsage's 100 ms tick, but only at some ticks (61 changes against 88 load edges) | unresolved |
| clocks-event reasons | on the same tick, about once a load edge (88 changes for 88 edges) | unresolved |
| temperature | every 100 ms, on the same tick | lags the step by about 71.5 ms (95% interval 69.5 to 74.25 ms) |
| memory clock, P-state | never, in 2,120 readings | none to fit |

The phased poll (power, SM clock, reasons) spent a median of 85.3 us of NVML time per poll,
driver-buffer drains included. These runs are short, with a median of 6 drains in 71 polls, so
the drains alone come to about 24 to 101 us a poll, and the figure is not comparable with the
13 to 20 us a poll of an unphased window that drains once a second.

## Phased timing defaults per GPU

The phased timing keys and their defaults are `KEYS` in
`studio/kerneltools/python/kerneltools/phased.py`. A characterisation run over RTX PRO 6000
(three container sets on four boards), B200 (two boards) and B300 (two boards) chose them. The
CV targets were 0.5% for time per launch, 2% for mean power, 2% for energy per launch and 0.5%
for the mean SM clock, over 5 settled runs per container. The two main kernels were `work`, a
fixed-work compute kernel of about 1 ms, and `copyrot`, a copy of about 100 us that rotates
through at least three times the L2.

### Which defaults hold

One set held on all three GPUs: pre 1000, idle 1, measure 2000, interval 50 and post 200 ms.
The shipped defaults are quicker, measure 500 and post 100 ms, because a 2000 ms measured
phase made each run too costly. At 500 ms the fixed start transient of about 7 to 10 ms is still
roughly 2% of mean power, and a caller who needs more raises `measure_ms` in the plan. One set
serves every GPU, so `defaults_by_gpu` stays empty.

| GPU | How the defaults were decided | Settled runs (pre within 1000 ms) |
|---|---|---|
| RTX PRO 6000 | a grid of 20 settings, both main kernels, 5 runs each | 685 of 686, after 610 ms at the median, 712 ms at p90 and 814 ms at most |
| B200 | a check around the RTX PRO 6000 defaults: pass | 78 of 78, after 516 ms at the median and 911 ms at most |
| B300 | a check around the RTX PRO 6000 defaults: pass | 78 of 78, after 610 ms at the median and 721 ms at most |

Why each value holds, on RTX PRO 6000:

- **idle 1 ms** is the shortest candidate from 1 to 500 ms that met every target on both main
  kernels in all containers, and doubling it to 2 ms moved no quantity.
- **measure 2000 ms** was the only length from 100 to 2000 ms that met every target on both
  kernels. Every shorter length's doubling moved power or the clock: copyrot's power moved
  +3.75% from 100 to 200 ms, falling to +0.38% from 1000 to 2000 ms, which fits a fixed
  transient at the phase's start.
- **interval 50 ms** moves no quantity when doubled. 25 and 100 ms miss the clock target by far,
  at 1.7% and 1.8%.
- **pre 1000 ms** is a cap that ends once power and temperature settle, and the board settled
  after 610 ms at the median.

On B200 and B300 the check found the same values. Power CVs at the defaults were 0.11 to 0.44%
and time CVs at most 0.062%.

### Boards, clocks and power limits

| GPU | Clocks | Enforced power limit | Spread between boards at the defaults |
|---|---|---|---|
| RTX PRO 6000 | unlocked: the SM clock moved in most runs on every board | 600 W | work: time 2.15%, power 2.59%, energy 4.75%, clock 1.65%; copyrot: time 0.14%, power 9.23%, energy 9.35%, clock 1.65% |
| B200 | read as locked: the SM clock stayed still while power moved | 1000 W | work: time 0.086%, power 2.79%, energy 2.71%; copyrot: time 0.099%, power 3.47%, energy 3.57%; clock 0 |
| B300 | read as locked | 1100 W | work: time 0.029%, power 1.73%, energy 1.76%; copyrot: time 0.034%, power 1.49%, energy 1.52%; clock 0 |

**Compare power on one board.** Boards of one model differ in absolute power by far more than
one board's run-to-run power CV, which stays under 0.6% at a 2000 ms measured phase on all three
GPUs, so a power difference between two runs means something only when both ran on the same
board. That is the same rule as for timing two kernels with `bench_pair`. On B200 and B300 the
locked clocks also mean the clock cannot show a warm-up's effect.

### How far to trust each sensor

**The driver buffer** (`TOTAL_POWER_SAMPLES`) is the source of an interval's and a phase's
power.

| GPU | Refresh under load | Spacings within 2 ms of a multiple of 20 ms | Widest spacing | Delay d and window w |
|---|---|---|---|---|
| RTX PRO 6000 | 20 ms | 98% | 22.7 ms | d -0.75 ms [-1.75, 0.00], w 28.0 ms [26.25, 30.50] |
| B200 | 20 ms at the median and mode | 40% | 38.0 ms | not measured; 30 ms assumed for d + w |
| B300 | 20 ms at the median and mode | 51% | 33.9 ms | not measured; 30 ms assumed |

So B200's and B300's driver buffer is jittery, and an interval's sample count varies with it.
After GPU work it kept its active cadence through a 3 s post on both, where RTX PRO 6000 drops to
about one sample a second within about 1.0 to 1.4 s.

**GetPowerUsage** is a one-second average on all three GPUs, so it cannot resolve an interval:

| GPU | Refresh | Lag d | Window w | Gain, RMS |
|---|---|---|---|---|
| RTX PRO 6000 | about 100 ms (modal 96 ms under load) | 57 ms [52, 62] | 1023 ms [1013, 1033] | 0.994, 14.5 W |
| B200 | 100 ms | 52 ms [52, 52] | 1008 ms [1008, 1013] | 1.000, 8.2 W |
| B300 | 100 ms | 53 ms [53, 53] | 1010 ms [1005, 1015] | 1.000, 8.5 W |

**Temperature and the SM clock.** On RTX PRO 6000 both change on the 100 ms tick. On B200 and
B300 the temperature reads whole degrees on the 100 ms tick, and the SM clock never moved.

**Read cost.** One poll, timed as a bracket around all of its NVML calls, takes 20 us at p50 and
64 us at p90 on RTX PRO 6000, 12 and 29 us on B200, and 13 and 23 us on B300. A `%globaltimer`
marker read takes 8 to 9 us at p50 on all three.

### Limits found

- **One interval's power is not good to +-3% on every board.** On one RTX PRO 6000 board, only
  77 to 86% of `work`'s interior intervals of 10 to 50 ms were within +-3%, against 95% needed.
  Every other board passed, and 500 ms and 1000 ms windows passed wherever they ran. So when it
  matters, read power from the measured phase or from windows of 500 ms or more.
- **Power drifts over 10 s on RTX PRO 6000.** In sustained runs the last quarter's mean power lay
  about 19% above the first interval's, which is an edge interval that holds the start transient,
  while time per launch did not drift.
- **Side markers did not replace events as the interval boundary.** Their interval durations
  differed from the ring kernels' own clocks by up to about 2 us, against a marker latency spread
  of about 1.0 to 1.25 us, so `event` stays the boundary.

## The A/B: power on against off

Same kernel, same GPU, one container, the evaluator's own entry point
(`evaluate_run_payloads_json`, a grouped session), power on and off interleaved with the order
alternating per round, `benchtime` 0.3 s. The kernels were an FMA burn over `8*num_sms` blocks of
256 threads, ~5 us and ~1 ms, and the 5 us one also chained under a warm L2. The table is the
median of the item medians per arm and the paired relative difference (mean and 95% interval over
the rounds).

| GPU | kernel | on | off | on - off (12 rounds) |
|---|---|---|---|---|
| L4 | fma ~5 us, full-clean, 1 launch | 12.288 us | 12.288 us | -0.64% +- 1.28% |
| L4 | fma ~1 ms | 1900.544 us | 1900.544 us | -0.00% +- 0.23% |
| L4 | fma ~5 us, warm, chained | 10.138 us | 10.138 us | -0.04% +- 0.23% |
| H100 | fma ~5 us, full-clean, 1 launch | 13.824 us | 13.888 us | -0.19% +- 0.27% |
| H100 | fma ~1 ms | 1792.192 us | 1792.160 us | -0.00% +- 0.00% |
| H100 | fma ~5 us, warm, chained | 10.897 us | 10.900 us | +0.08% +- 0.47% |
| RTX PRO 6000 | fma ~5 us, full-clean, 1 launch | 9.824 us | 9.824 us | +0.00% +- 0.00% |
| RTX PRO 6000 | fma ~1 ms | 1377.920 us | 1377.920 us | +0.00% +- 0.00% |
| RTX PRO 6000 | fma ~5 us, warm, chained | 8.604 us | 8.605 us | -0.03% +- 0.08% |

No row moves beyond its interval. With an earlier 2 ms poll the L4's warm chain read
-0.40% +- 0.23% (power on faster, 10 rounds), and at 10 ms that is gone. The one-launch ~5 us
medians sit on each GPU's completion tick, so they mostly compare equal, while the chained and
1 ms rows resolve a few hundredths of a percent.

Power rises with the work (0.5 s windows). On the RTX PRO 6000 a one-warp spin (89 W at rest)
read 132 W mean and the FMA burn 350 W (max 373 W, limit 600 W). On the H100 they read 139 W
against 334 W (71 W at rest, limit 700 W), and on the L4 52 W against 74 W, the burn there capped
by the board's 72 W limit (`throttle: ["sw_power_cap"]`). Over those 0.5 s windows the energy
counter's mean was up to 12% off the driver samples' (RTX PRO 6000: 309 W against 350 W), inside
the +-20% its two edge reads allow at 0.5 s, hence the 1 s floor for `energy_mean_w`.

## The clock guard

The GPU image installs `nvidia-ml-py`, so `benchmark.sm_clock_mhz` is real on Modal, and the A/B
clock guard (`remote_run.clock_guard`) acts on Modal A/Bs. A flag blocks `--promote` and a climb's
update. The rule flags only when the median paired-round clock gap AND the gap between the arms'
median clocks are both over 2% (`CLOCK_GUARD_FRAC`). A clock that moves under both arms alike
leaves the comparison fair, and its swing shows up in the paired verdict's spread. Arms whose
median clocks differ are flagged.

The rule was chosen from agent-shaped `kbox sass ab --remote --no-dither` A/Bs (10 interleaved
rounds, `benchtime` 0.1 s, arm B doing 5% less work), 5 A/Bs per GPU and kernel, each in its own
container:

| GPU | kernel | SM clocks seen | median-round gap (max over A/Bs) | flagged | `--promote 1.02` kept the win |
|---|---|---|---|---|---|
| H100 | ~10 us, ~1 ms | 1980 MHz, fixed | 0.00% | 0 of 10 | 10 of 10 |
| B200 | ~10 us, ~1 ms | 1965 MHz, fixed | 0.00% | 0 of 10 | 7 of 10 (3 short ones sat on the timer step) |
| L4 | ~10 us | 2040 MHz | 0.00% | 0 of 5 | 2 of 5 (3 on the timer step) |
| L4 | ~1 ms | 1785-2040 MHz (72 W cap) | 2.46% | 0 of 5 | 5 of 5 |

An earlier rule that flagged on the paired gap alone caught one in five long L4 A/Bs, whose
clocks move under the board's power cap, though that A/B's arms had equal median clocks and it
still read the 5% win. The current rule passes arms that trade clocks every round with equal
medians, because that pattern is implausible on a real GPU and its swing widens the paired
verdict's spread anyway. The short-kernel misses are the undithered timer step, not the guard.

The rule has one home, `clock_rule` in `studio/kerneltools/python/kerneltools/power.py`, and
`remote_run.clock_guard` is an adapter over it. KernelScope's Compare and `bench_pair` read the
same rule, as a caveat beside the call rather than a block, together with a thermal check of
phased rounds (`thermal_rule` beside it). A NaN or infinite clock reading counts as no reading
(`finite_number`).

## Re-measure

```sh
cd studio/kernelbox/python
../../.venv/bin/python ../tools/power_check.py run --gpus H100,L4,RTX-PRO-6000 \
    --rounds 10 --out power_check.json
../../.venv/bin/python ../tools/power_check.py report power_check.json
```

It bills a few GPU-minutes per type. Run it from a checkout nobody edits while Modal builds the
image, because it stages this checkout's files.
