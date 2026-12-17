# Phased timing: power, clocks and per-interval timing for timed runs

Status: built. KernelBox runs phased items, and KernelScope requests, stores and draws them. The shared definitions
are in `studio/kerneltools/python/kerneltools/` (`phased.py`, `phased_stats.py`, `power.py`, `gpu_state.py`), the
GPU side is in `studio/kernelbox/python/kernelbox/` (`_session_phased.py`, `_phased_runner.py`, `_phased_hooks.py`,
`_phased_stats.py`, `_run_bench_spec.py`, `power_sampler.py`), and the worker loop is
`studio/kernelbox/src/worker/worker_phased.c`, with its wire format in `studio/kernelbox/tools/kbox_protocol.h`.
KernelScope's parts are named in section 10. This note says what every number means, how far each sensor can be
trusted, and which measurements the defaults rest on.

## 1. What it is

Phased timing is an option of the existing timed paths (`kbox run --bench`, `run_cubin`'s `benchmark` block,
ktime's `time`, Compare and `bench_pair`), not a new verb. It runs a kernel for a sustained period with no gaps
between launches, cuts that period into intervals, and reads power, clocks, temperature and throttle reasons
before, during and after it. An optional idle warm-up, a kernel that only sleeps, runs first, so a run can see the
start of a sustained period as well as its steady state.

KernelScope already uses "phased" for a two-phase build (`serve/phased.py`, and the boolean `phased` on
`recompile` and `project_build`). So the timing key only ever appears nested, as `benchmark.phased` or
`bench.phased`, and labels say "phased timing" in full.

## 2. Why the ordinary timed loop is not enough

An unphased timed item (`_bench_timed_loop` in `kernelbox/_session_bench.py`) prepares inputs, outputs and the L2
before every sample and waits for the GPU after each one. The GPU idles between samples, so during a short kernel's
window the board's power is mostly the power of the preparation, and the clocks never reach the state a sustained
workload sees.

## 3. The phase model

```text
 setup ──► pre ──► idle ──► measured: interval 1 | 2 | ... | M ──► post ──► teardown
```

| Phase | What runs | How it is timed | Optional |
|---|---|---|---|
| setup | compile and bind, wait for any worker-pool refill in flight, `LOAD` the modules, the warm-up launches, the pilot, the first output checksum | host clock | always, not a phase |
| pre | nothing on the GPU; wait up to `pre_ms` for power and temperature to settle | host clock | `pre_ms: 0` |
| idle | the `gpu_state` idle kernel (one warp of `nanosleep`) for `idle_ms`, with the measured launches queued behind it | its own `%globaltimer` record, and events | `idle_ms: 0` |
| measured | M intervals of N launches of the item's plan, back to back from the C worker | an event at every interval boundary | required |
| post | nothing on the GPU; the sampler keeps reading for `post_ms` | host clock | `post_ms: 0` |
| teardown | the end checksum, the check launch and its checks | host clock | always, not a phase |

The sampler thread reads sensors from the start of setup to the end of teardown.

**N and M come from the pilot** (`_phased_pilot` in `_phased_runner.py`, `phased_counts` in
`kernelbox/_phased_stats.py`). The pilot launches chains of 1, 2, 4, ... launches, each between its own pair of
events, until a chain lasts at least max(5 ms, `interval_ms` / 4) or one launch lasts longer than `interval_ms`. Its
time per launch t is the last chain's GPU time over its length. With `interval_ms` above 0, N = max(1,
ceil(`interval_ms` / t)), so the achieved interval N × t is never shorter than `interval_ms`, and M = max(1,
floor(`measure_ms` / (N × t) + 0.5)), the whole number of achieved intervals closest to `measure_ms`. With
`interval_ms: 0` there is one interval of N = max(1, floor(`measure_ms` / t)) launches.

M is rounded to the nearest because rounding down lost a whole interval whenever N × t was a hair over an
`interval_ms` that divided `measure_ms` (500 / 50 ran 9 intervals), and dividing `measure_ms` by `interval_ms`
instead nearly doubled the phase when t was just under the interval. So the measured phase lies within half an
achieved interval of `measure_ms`. A kernel longer than `interval_ms` gets N = 1 and the flag
`launch_exceeds_interval`. The item is refused, naming the pilot's time, when the predicted measured phase passes
the cap on `measure_ms`, or all phases pass `max_total_ms`, by more than half an achieved interval. Each interval's
GPU time is measured, so an interval that ran slower than the pilot shows up as longer, not as fewer launches.

## 4. Where each piece lives

### 4.1 Homes

KernelBox runs and measures, because only its worker has the GPU. kerneltools holds what both apps must agree on,
as stdlib-only public modules that import neither app. KernelScope validates through kerneltools, passes settings
on and draws. No import joins KernelBox and KernelScope.

| Piece | Home |
|---|---|
| Phase sequencing, the pilot, `LOAD`, settle and baseline | `kernelbox/_phased_runner.py` (`benchmark_phased`) and `_phased_hooks.py`; `_session_phased.py` holds the two worker calls and re-exports the rest; the entry is the phased branch of `_benchmark_phase` in `_run_bench.py` |
| The gap-free loop, events, the starvation check, calibration markers | the worker's `LOAD` and `PHASED` requests, `src/worker/worker_phased.c` |
| Sensor sampling | `PowerSampler(phased=True)` in `kernelbox/power_sampler.py`, the one NVML reader |
| Result block assembly and boundary clock mapping | `kernelbox/_phased_stats.py` |
| Server knobs and dev hooks | `kernelbox/_run_bench_spec.py`, `kernelbox/mcp/settings.py` |
| Settings, bounds, defaults, validator, schema, decoders, `subject`, `compact` | `kerneltools/phased.py` |
| Attribution to intervals and phases, the settle rule, the clock fit | `kerneltools/phased_stats.py` |
| `benchmark.power` constants, `decode_power`, `pool_power`, the clock and thermal rules | `kerneltools/power.py` |
| The idle kernel's PTX and its one builder, `state_cubin` | `kerneltools/gpu_state.py` |

### 4.2 The idle kernel's two placements

For a phased item, KernelBox's evaluator builds the idle cubin with `state_cubin` and the GPU container's ptxas,
`LOAD`s it in setup, and `PHASED` queues it right before the measured loop, with its record in the worker's own
phased buffer so the item's outputs stay its own. ktime's capture shards keep their own placement, as plan step 0
before one instrumented launch, built on the client by the same function. Their defaults differ on purpose.
ktime's 200 ms (`DEFAULT_MS` in `ktime/gpu_state.py`) is a precondition for one cold launch, where any state of
1 ms or more removed a 2.5 to 3.5x cold-start penalty on the first global loads. The phased default of 1 ms is the
shortest warm-up that met every target of a measured phase of many launches (section 13.5).

### 4.3 One definition across separate deploys

KernelScope's serve, the KernelBox router and the GPU worker deploy separately, and the UI is JavaScript, so each
part has one job.

The key set and its shape come from the local `kerneltools.phased` in every process. The bounds and defaults come
from the server that enforces them: its `server_status` capability `run_cubin_phased_timing` carries `schema()` as
that server computes it, so a lifted or capped bound (section 5.1) shows everywhere. Clients send
`benchmark.phased` only to a server that lists the capability, check keys, types and floors locally, and leave
ceilings to the server (`plan_eval.permissive_phased_spec`, then `mcp_exec._check_phased` against the server's
block). The worker echoes the settings it honoured, and a result without the echo is marked `phased:
{unavailable: "not honoured: ..."}` and never stored as phased. `/api/status` passes the cached block through as
`phased_timing` (`phased_timing_status` in `serve/status.py`) without a network call, reading `{"checking": true}`
while one background probe (`_CapProbe`) fills a cold cache, and the UI gates on
`UICaps.has("phased_timing.schema")`. Parity is tested per unit, never by a test that imports both apps
(KernelScope's is `tests/test_phased_timing_parity.py`).

Unphased timed items run exactly as before: the same loop, result keys, sampler path and `bench_power_raw@1`.

## 5. Settings

### 5.1 Keys (schema `kbox-phased@1`)

`benchmark.phased` is an object, and `true` means the server's defaults. Every key is a whole number of
milliseconds (`kerneltools.phased.KEYS`).

| Key | Bounds | Default | Meaning |
|---|---|---|---|
| `pre_ms` | 0 to 10000 | 1000 | the longest pre waits to settle |
| `idle_ms` | 0, or 1 to 2000 (`gpu_state.MIN_MS` to `MAX_MS`) | 1 | the idle warm-up |
| `measure_ms` | 1 to 10000 | 500 | the measured phase |
| `interval_ms` | 0, or 5 to `measure_ms` | 50 | the interval; 0 means one interval |
| `post_ms` | 0 to 10000 | 100 | the cool-down reads |

An item holds at most 2000 intervals and 20 s of phases (`LIMITS`), checked against the pilot's prediction as well
as the settings. One set of defaults holds for RTX PRO 6000, B200 and B300. They favour a quick Power press: the
measurements of section 13.5 chose a 2000 ms measured phase, and 500 ms trades roughly 2 % of mean power (a fixed
start transient of about 7 to 10 ms that 2000 ms dilutes) for a press about a quarter as long. A person who needs
the tighter number sets `bench.phased.measure_ms` in the plan.

**The dev lift.** `phased_dev_caps` (env `KBOX_PHASED_DEV_CAPS`) raises the bounds to an idle of 10000 ms, a
measured phase of 60000 ms and 90 s in all. It must be set on the router and the GPU app alike, because the GPU side
checks `idle_ms` through `gpu_state.check_request` too, which takes a `max_ms` argument so that `MAX_MS` and ktime
stay unchanged. `kernelbox.deploy` refuses the lift for the main environment. The 2000-interval limit is not lifted,
because the worker holds no more boundary events. A lifted server also takes `benchmark.phased_dev` (`DEV_KEYS`,
`DEV_HOOK_KEYS` and `check_dev` in `_run_bench_spec.py`; `kbox run --phase-dev JSON`): measurement knobs such as
`trailing_us`, `poll_ms`, `poll_extra`, `markers`, `pause_sampler`, `idle_mode` (`"load"` runs the load kernel in
place of the sleep), `host_gap_ms` (a host-side gap with no kernel) and `boundary` (section 6.2), and test hooks
(`stall`, `sigstop`, `force_refill`, `readback`, `counts`). A run that used `stall`, `sigstop` or `force_refill` is
flagged `dev_hook`, so it never passes for a clean run.

**The owner's cap on each phase.** On a box whose one GPU many people share, even a default Power press holds the
GPU too long. So an owner may set `phased_max_phase_ms` (env `KBOX_PHASED_MAX_PHASE_MS`, 50 to 10000 ms; the floor
is `MAX_PHASE_FLOOR_MS`, because the driver gives one power sample per 20 ms). `schema()` then carries the limit
`max_phase_ms`, gives `pre_ms` and `post_ms` a max and default of 0 (`NO_PHASE_UNDER_CAP`), and lowers every other
key's max and default to at most the cap, over the dev lift too. A capped box runs Power as a quick estimate of the
measured phase alone. It takes no idle baseline, stops its warm-ups once they have taken the cap's time, and shows
nothing that depends on a settle or a baseline. The settle wait is dropped rather than shortened because boards
took 610 ms at the median to settle, so a wait of a few hundred ms would nearly always read "not settled".
KernelScope reads the cap from the schema (`mcp_bench.phase_cap_ms`), says "quick estimate" beside the Power button,
and runs a phased Compare or pair in at most 2 ABBA rounds (`PHASED_CAPPED_ROUNDS`), which follows its cached
capabilities and so may lag a changed cap by up to 600 s (`_CAPS_TTL_S`). Rounding to whole intervals still lets one
launch longer than the cap run, up to twice the cap. The quick estimate's error was not measured: the start
transient is a larger share of a short phase, and 2 rounds read INCONCLUSIVE more often.

### 5.2 Spellings on each surface

| Surface | Spelling |
|---|---|
| KernelBox MCP `run_cubin`, `run_cubin_batch` | `item.benchmark.phased = {pre_ms, idle_ms, measure_ms, interval_ms, post_ms}`, or `true` |
| `kbox run` and the Python API | `--phased`, or `--phase-pre-ms`, `--phase-idle-ms`, `--phase-measure-ms`, `--phase-interval-ms`, `--phase-post-ms`, each implying `--phased`; `--power-raw FILE` also writes the intervals and the series |
| ktime | `time: {..., phased: {...}}`, or `time: true` with a plan whose bench table has `phased` |
| plan file | `bench = { phased = { idle_ms = 1, measure_ms = 2000, interval_ms = 50 }, power = "raw" }` ([LAUNCH_PLAN.md](../LAUNCH_PLAN.md)) |
| KernelScope MCP | the same keys inside `bench` on `sassrun`, `bench_pair`, `ref_compare` and `ktime` |
| KernelScope UI | Pre, Idle, Measure, Interval and Post in the Timing tab's Perf & power settings, written to the plan |

### 5.3 The existing benchmark keys under phased timing

A key a phased item cannot honour is refused with its reason, never dropped. The refused keys and reasons are
`kerneltools.phased.REFUSED`, which `schema()` exports.

| Key | Under phased timing | Why |
|---|---|---|
| `warmup` | honoured, in setup | the warm-ups come before the pilot |
| `benchtime`, `launches`, `launch_window_us` | refused | `measure_ms` and the pilot set the length and the launches |
| `l2_start` | `"warm"` only (`L2_STARTS`) | launches run back to back with the L2 carried over from setup |
| `l2_mode`, `l2_flush`, `l2_dirty`, `l2_read_only` | refused | they name a preparation before each sample, and there is none |
| `wall_time`, `verify_sample` | refused | each needs a pause between samples |
| `refresh_inputs`, `poison_outputs`, `inputs_unchanged` | refused | inputs cannot be staged again between back-to-back launches |
| `samples` | refused | intervals are not independent draws |
| `verify` | honoured, in teardown | the check launch runs after post, from the item's start state |
| `power` | honoured | `false` keeps the timing and drops the sensors; `"raw"` returns the series |
| `eval_timeout_s` | honoured | it bounds how long the GPU may go without progress (section 6.2) |

The phase dither never runs inside the intervals: `dithers()` in `remote_run.py` is false for a phased block, and
the server refuses a phased item whose plan contains `DITHER_KERNEL`.

## 6. The measured loop

### 6.1 Why the loop is in the worker

A 500 ms measured phase holds tens of thousands of launches of a short kernel. A request per launch costs host time
that a 10 µs kernel cannot hide, so the loop runs in C inside the worker, with each step resolved once.

### 6.2 The `LOAD` and `PHASED` requests

Both arrived in worker protocol version 11 (the current version is `WORKER_PROTOCOL_VERSION`), so an older worker
fails at the handshake instead of misreading a request.

**`LOAD`** puts a cubin into the module cache that `RUN` uses and forces each named function's code to load with
`cuFuncLoad`, replying with `cuFuncIsLoaded` per name. Without it a function could load lazily at its first launch,
behind the idle kernel. When one arm of an A/B adds a kernel, both arms `LOAD` the same modules in mirrored order,
because where the driver places a module has changed kernel speed by up to 0.5 %.

**`PHASED`** carries the plan's steps once, plus N, M, the idle step, the trailing-event spacing K and the number of
calibration markers R (8 by default). The worker resolves each step once; runs R markers, each a tiny kernel that
writes `%globaltimer`, bracketed by `CLOCK_MONOTONIC` reads; records the anchor event, launches the idle kernel and
records the start event; issues each interval's N plans exactly as a chained sample does (output clears and Triton
scratch zeroes are queued between launches, inside the timing) and records the interval's end event; checks for
starvation and records a trailing event every K launches (section 6.4); polls until the last boundary completes;
then runs R more markers and sends the final record.

**Replies are framed records**: `PROGRESS`, `FINAL`, `ERROR` and `RESET_DONE`. After a CUDA failure once work is
queued, the worker writes `ERROR` first, so its reason always reaches the parent, then resets its context and writes
`RESET_DONE`, which the parent waits for before reusing the worker. The parent refuses a `FINAL` that does not echo
its request. The worker sends a record whenever a boundary completes and at least every 250 ms while trailing events
complete, and the parent holds each record to max(watchdog, 0.5 s) plus the pilot's time per launch (plus `idle_ms`
for the first), so a hung kernel is caught within one deadline rather than at the end of the phase. The worker's
own deadline sits 1 s later (`PHASED_WORKER_MARGIN_MS`), so the parent's kill, with salvage, comes first.

**Events.** There are M + 1 timing-enabled boundary events, the anchor, and a ring of 1024 trailing events created
with `CU_EVENT_DISABLE_TIMING`, because they are only queried for completion. When the whole ring is pending the
worker skips a trailing record and counts the skip rather than wait. An interval's duration is
`cuEventElapsedTime` between its own two boundaries, never a difference of anchor-relative times, because the
elapsed time is a 32-bit float whose step at 10 s is about 1 µs. Each interval's resolution (the GPU catalog's
event tick plus the float step) goes in the result.

**The side-marker boundary, a dev arm.** A timing-enabled boundary event cost about 3.5 µs of GPU idle on an RTX
PRO 6000, and a timing-disabled trailing event cost none (section 13.2). So `phased_dev.boundary: "side_marker"`
(header flag `WORKER_PHASED_SIDE_MARKERS`) makes boundary events timing-disabled and has a high-priority side stream
wait on each one and write `%globaltimer` into the phased buffer. A marker issued after its event had completed is
flagged `marker_late`. It failed one part of its pass rule, so `"event"` stays the boundary, and every result names
its timer in `measured.boundary`.

### 6.3 No gaps

- **Between launches.** The worker issues launches as fast as `cuLaunchKernel` returns. Once the stream's queue is
  full the call blocks and the GPU runs from the queue. The launching thread never waits for the GPU any other way
  and never reads a sensor.
- **At the handover.** The idle kernel and the first measured launches are queued in one burst, so the queue is
  full when the idle kernel ends, and `LOAD` plus the warm-up leave no lazy load to wait behind it.
- **Sensor reads.** NVML runs in the evaluator's Python process and the launches come from the C worker, a separate
  process with its own context, so neither the GIL nor an NVML call can delay a launch. The energy counter is never
  read during the idle or measured phases (section 7.5).
- **Other contexts.** A worker-pool refill zeroes arenas and starts a worker in another context, which time-slices
  with the measured stream. So setup waits for any refill in flight, the pool starts no refill and reaps nothing
  until after post (`KernelWorkerPool.hold_refills`), and anything the hold could not prevent flags the run
  `pool_overlap`.

### 6.4 The starvation check

Every phased result says, without device timestamps, whether the host kept ahead of the GPU. Three parts run in the
worker.

1. **A stream query before every launch.** Nothing was issued since the previous launch call returned, so a
   finished stream means the GPU ran dry in that pause. The worker counts a drain and keeps its host time.
2. **Long launch calls.** A drain can also happen inside a launch call waiting for queue space, if the thread
   stalls there. A call longer than max(4 × the pilot's time per launch, 100 µs) (`WORKER_PHASED_LONG_CALL_MIN_NS`)
   counts as a possible drain, unless an event recorded before the call is still pending after it, which proves the
   GPU had work throughout (`long_calls_busy`). Without that exception, calls of up to 2 ms that waited for queue
   space behind about 6 ms of queued work (a 6.4 µs kernel, about 1021 launches queued) all counted.
3. **The lead.** At each trailing-event poll the lead is the launches issued minus those known complete, an upper
   bound on queue depth with a resolution of K launches. K puts trailing events about 50 µs of GPU time apart
   (`TRAILING_SPACING_US`), at least one per launch. A minimum lead of exactly K means the GPU reached the newest
   trailing event, which marks the run `possibly_gapped` (`min_lead_shallow`).

A run with any drain is `gapped`, and one with only possible drains is `possibly_gapped`, with each cause in
`possibly_gapped_why`. Either reports its numbers, labelled, and is never used to choose defaults.

**The start gap** is reported apart (`start_gap`, `start_gap_bound_us`, `start_gap_min_us`) and is never a drain.
Without an idle kernel it is the expected lead-in. With one it means the handover failed, so a proven start gap marks
the run `gapped` and a possible one `possibly_gapped`. Queries of the stream and of an end event recorded behind the
running idle kernel prove most cases, and the one window they cannot judge is judged by mapping the idle kernel's
own `%globaltimer` end through the clock fit (section 7.2), which can clear it (`possible_start_gap_cleared`). A bound
from the idle launch time plus `idle_ms` was tried and failed both ways, because a delay inside that launch call made
it early and a `%globaltimer` step made it late.

**Known limits.** The check samples, it does not prove, and each limit either can flag a clean run but hides no gap,
or needs a clock event not seen in practice. A drain inside a call shorter than the threshold is not seen. A
`%globaltimer` step the fit accepts as drift can misplace the idle kernel's end (on RTX PRO 6000, 456 items fitted
drifts of -12.8 to +11.6 ppm with no step). When K launches outlast the whole queue the lead check is blind and the
run says `lead_blind`. Work from another context leaves device gaps while the queue stays full, which only
`pool_overlap` catches (forced refills left 14 and 9 device gaps over 5 µs that the check missed). A host-bound short
kernel drains the queued burst at device speed and then runs at the host's rate, which looks like an
initial-to-sustained change, but the check marks it `gapped`.

## 7. Sensors

### 7.1 What is read, and when

`PowerSampler(phased=True)` runs its own thread loop, so unphased items keep the old behaviour. It polls the cheap
reads every 10 ms and keeps every poll with its bracket. The memory clock, temperatures and P-state are read at every
phase edge, and the temperature every 100 ms during pre and the baseline, because the settle rule needs it. Other
sensors join every poll only in a dev arm (`phased_dev.poll_extra`), because none joins the poll until it passes an
on-against-off A/B (section 13.3). Costs and timing below were measured on RTX PRO 6000.

| Reading | NVML call | Cost and timing |
|---|---|---|
| board power, polled | `nvmlDeviceGetPowerUsage` | about 1 µs; a 1 s boxcar (fitted w 1011 ms, d 58 ms) |
| board power, driver buffer | `nvmlDeviceGetSamples(TOTAL_POWER_SAMPLES)`, drained every 100 ms in pre, else every 1 s | 0.3 to 2.7 ms a drain; one sample per 20 ms when active, averaging about 30 ms, about one per second at idle |
| SM and memory clock | `nvmlDeviceGetClockInfo` | about 1 µs; changes only on a 100 ms tick |
| temperature | `nvmlDeviceGetTemperatureV` | whole degrees, on a 100 ms tick |
| P-state, clocks-event reasons | `nvmlDeviceGetPerformanceState`, `nvmlDeviceGetCurrentClocksEventReasons` | about 1 µs |
| clocks-event time counters | `NVML_FI_DEV_CLOCKS_EVENT_REASON_*` fields, cumulative ns | phase edges only |
| energy counter | `nvmlDeviceGetTotalEnergyConsumption` | 2 to 9 ms, refreshes about every 100 ms; phase edges only |

### 7.2 One host clock and one sensor model

Every series goes onto the host's `CLOCK_MONOTONIC`, and each NVML call's bracket of two clock reads is kept as its
time uncertainty. Driver samples carry host-unix stamps, mapped by the `time.time` to `time.monotonic` offset read at
each drain. `%globaltimer` is fitted to the host clock for offset and drift from the worker's markers. A fit whose
drift passes 100 ppm (`GT_DRIFT_MAX_PPM`) is rejected and times come from host times, flagged `clock_fit_rejected`,
because the markers form two tight clusters that a line always fits, so a clock step between them shows only as
drift. A smaller step can hide, so the fit reports `alignment.gt_step_bound_us` (the limit times the span between
clusters) and `alignment.edge_err_us`, and flags `clock_fit_unverified` when the bound passes 10 % of an interval.
A marker whose bracket is wider than 4 times the median is left out.

**The sensor model.** Each sensor is a delay d plus an averaging window w, stamped at the window's end, so a reading
stamped t describes the GPU over [t − d − w, t − d]. A polled reading is fitted against the driver buffer's mean
over that window, because square-wave step fits alias with the load's period (they returned a confident and wrong d
of 440 ms for `GetPowerUsage`). A sensor with no fitted d and w on a GPU carries `basis: "unknown"`. With no
external meter the board's own ramp and the sensor's response cannot be separated, and attribution treats both as
the sensor.

### 7.3 The provenance of every value

A point value (a reading at a boundary) carries `src`, `t_sample` (the sensor's own stamp, else the poll bracket's
midpoint), `anchor` (`"end"`), `age_ms`, `support_ms` (w), `lag_ms` (d) and `basis` (`"sensor timestamp"`,
`"inferred"` or `"unknown"`). An integrated value carries `src`, `support_ms`, `n` (samples used), `cover` (the share
of the span their windows cover), `lag_ms` and `basis`. The interval table stores these per column where they are
constant and per cell where they differ, and `kerneltools.phased.decode` refuses a number without its provenance. An
unchanged untimestamped value is "unchanged since t", never fresh, and a board without the driver buffer reports no
per-interval power rather than an interpolated one.

### 7.4 Attribution to intervals and phases

These rules are in `kerneltools.phased_stats`, which KernelBox runs on the GPU side and KernelScope's serve runs for
Compare overlays. Power and energy come from the driver buffer, each sample placed on [t − d − w, t − d] and weighted
by its overlap with the span. A cover under 0.5 is flagged (`LOW_COVER`), and a driver spacing over 30 ms is flagged
as lost samples (`LOST_SPACING_S`), because one missing 20 ms sample makes a 40 ms gap. A value at a boundary is the
last reading whose window ends at or before it. The SM clock over an interval is the time-weighted mean of the
polls. Throttle shares are the share of polls with each bit set, and a span with no poll has shares of null, never
`{}`, because no reason read is not the same as no reason set. The clocks-event counters are read at the energy
counter's edges, so their time is per phase, chosen by edge label rather than by time.

### 7.5 Energy

The energy counter is read only while no timed work runs: at the start of setup, at the end of pre, when `FINAL`
arrives and at the end of post. A read costs 2 to 9 ms and once shifted kernel time when it ran during launches. So
the idle and measured phases share one counter window, and their split, like every per-interval energy, comes from
the driver buffer. A counter window's energy is reported only when it lasts at least 1 s
(`MIN_ENERGY_WINDOW_MS`). Energy per launch is reported twice and labelled: board energy, and energy above the
board's idle baseline, with the baseline's source.

## 8. The result

### 8.1 The item block `benchmark.phased`

`benchmark_phased` builds it and `kerneltools.phased.decode` reads it. It holds `schema` and `settings` (the settings
honoured); `phases[]` (each phase's span and its power, energy, clocks, temperature, P-state and throttle summary);
`intervals` (one row per interval, columns `phased_stats.INTERVAL_COLUMNS`); `measured` (totals, the intervals'
median, quartiles and CV of time per launch, initial against sustained, `flags`, `settled_from`, `pilot`,
`boundary` and `event_timer`); `starvation` (section 6.4); `alignment` (section 7.2); `conditions` (board, driver,
power limits, whether clocks are locked, MIG and MPS state, the baseline, the pool's hold, other processes, and
`shared`, which is false only when NVML lists this item's worker and no other pid); `data` (input fill, L2 start, and
the output checksums after the first launch and at the end); and `raw` (the raw series' handle).

Boundaries are placed on the host axis from where the start event ran (the later of the idle kernel's mapped end
and the start event's own record call), plus each boundary's event time since it.

`benchmark.power` and `benchmark.sm_clock_mhz` keep their shapes, so every existing reader works, and for a phased
item they describe the measured phase only, leaving out `energy_mj` because the counter is not read around that
phase alone. The raw body is `bench_power_raw@2`, and unphased items keep `@1`. `kerneltools.phased.decode_raw`
reads both, and `decode_artifact_item` reads the artifact the router stores (`_store_power_raw` in
`kernelbox/mcp/tools/run.py`).

### 8.2 What the classic statistics mean for a phased item

A phased item's intervals follow each other on one warming board, so they are not independent samples, and the
change from initial to sustained is the point of the mode. If they were counted as iterations, the noise estimates
in KernelScope and in `kerneltools/ab_verdict.py` would shrink with the interval count. So the classic keys describe
the run as one observation: `iters` is 1, `launches_per_sample` is the measured phase's launches, `mean_ms` is its
GPU time over its launches, `median_ms`, `min_ms` and `max_ms` are over the intervals' time per launch, `cv` is the
intervals' CV, `variance_ms2` and `mean_ci95_ms` are 0.0, and `samples` is absent. The existing verdicts then behave
correctly with no phased branch, and the replication unit is the run or the ABBA round, never the interval. A test
proves that 10 and 1000 intervals of the same distribution give the same call and noise. A one-round phased Compare
is therefore INCONCLUSIVE.

### 8.3 Comparability

A phased time per launch is back to back with the L2 carried over, so it is never comparable with a clean-L2 time.
The echoed settings, made one canonical string by `kerneltools.phased.subject` (which refuses incomplete settings
rather than fill them from local defaults), join the subject (`subject_of`, `row_subject` and `launch_key` in
`serve/timing_verdict.py`, and `subjectOf` in `webui/outputpane_render.js`). For a phased block `launch_key` drops
`launches_per_sample`, because N is an output of the pilot. A row without the settings reads as unphased, so old
rows stay baselines for unphased runs. In `bench_pair`, sides whose echoed settings differ get no call
(`pair_phased_differs`), while two runs that differ only in N still get one.

## 9. Compare and pooled power

Compare (`sassrun` with `compare`) and `bench_pair` build their rounds with `mcp_bench.abba_plan`. For a phased bench
it writes no `benchtime` and passes `phased` whole, so each round is a complete phased item per side, pre included,
and `measure_ms` is repeated rather than split, because splitting would cut the sustained behaviour the mode
measures. A Compare runs 4 rounds, or 2 on a capped box. Where its phases are all the server's and the server's
default measured phase is longer than `timing_verdict.COMPARE_MEASURE_MS` (1000 ms), its items measure 1000 ms
(`compare_phased`, section 13.6); at the 500 ms default this changes nothing.

A phased Compare whose predicted length passes the GPU-task timeout (`KBOX_MCP_GPU_TASK_TIMEOUT_S`, 120 s by default)
is refused before anything is staged, with `phased_compare_too_long`. The prediction is 2 × rounds × (`pre_ms` +
`idle_ms` + `measure_ms` + `post_ms` + 1 s of setup per item), with missing settings read from the cached
capabilities, and is about 20.8 s at the defaults and 4 rounds. A one-round phased Compare puts `PHASED_ONE_ROUND`
in its `left_out`, and `bench_pair` refuses a phased pair that would fall to one round.

Each round keeps `power`, `sm_clock_mhz` and the compact phased summary (`kerneltools.phased.compact`), and every
Compare pools power across rounds with `pool_power`, so a side's power covers the same rounds as its times. Every
Compare and pair also reports two mismatch checks from `kerneltools.power`, each a caveat that never blocks or
changes the call, because the sides alternate on one board in one dispatch.

- **The clock check** (`clock_rule`, which kbox's `clock_guard` uses too) fires when both the median per-round SM
  clock gap and the gap between the sides' medians exceed 2 % of the lower clock (`CLOCK_GUARD_FRAC`). It needs no
  phased block.
- **The thermal check** (`thermal_rule`) fires when the sides' median starting temperature differs by more than
  3 °C (`THERMAL_START_C`, pinned to the settle rule's `temp_c`), their median time-weighted SM clock over the
  measured phase by more than 2 %, some slowing throttle reason's median share by more than 10 percentage points, or
  their counts of unsettled rounds (over rounds judged on both sides) by more than one. `QUIET_REASONS` (GPU idle,
  application clocks, display clock) are never compared, and a reason a summary cut from its top three is listed in
  `not_compared` rather than read as 0.

KernelScope shapes them in `serve/timing_verdict.py` (`clock_check`, `thermal_check`, `mismatch_flags`), and leaves
out a check with nothing to report, so an unphased reply keeps its size.

## 10. KernelScope

### 10.1 Requests and storage

The Timing tab sends `phased_timing` with each timed request: `"plan"` from Power, `"off"` from Perf, or custom
settings. `plan_eval.resolve_phased_timing` resolves it against the request's bench, and
`serve/phased_timing_bench.py` calls it on every serve path. Under `"plan"` the plan's `phased` table is used, else
`phased: true`, when the server advertises the capability; otherwise the run is unphased and `bench_note` says why,
so the default never becomes a refusal. When the choice makes a run phased, the table's `benchtime`, `launches` and
`launch_window_us` are not sent and `bench_note` names them, while L2 keys and `wall_time` are refused in
kerneltools' words. KernelScope asks for `power: "raw"` on phased runs.

`serve/power_store.py` keeps a run's interval tables and raw series as run payloads beside its `.h5` files
(`runs/<run_id>.phased.json.gz`, `runs/<run_id>.power_raw.json.gz`), keyed by side and round, and replaces every
whole phased block in the reply and the run record with its compact summary and a `power_get` handle. The interval
table never enters the run index row, and at 1000 intervals that trimmed a reply from about 1.4 MB to about 12 KB.
Payloads go with their run under retention and `artifact_delete`.

KernelBox writes one `bench_power_raw` artifact per call, and its artifacts never expire. So KernelScope records
every artifact id in an append-only ledger (`power_artifacts.jsonl`, `power_ledger.py`) as soon as `run_cubin_batch`
returns, and a background worker copies each claimed series into its run and deletes the KernelBox copy. An
unclaimed artifact is deleted after an hour, and one whose copy failed three times is deleted with the failure
recorded in the run.

### 10.2 MCP

The serve computes `timing.power` (`timing_verdict.power_summary`) and one `line` that the briefs show. The op
`power_get` (`serve/power_ops.py`) returns a stored run's interval table or raw series (`part`) for a `run_id`,
`side` and `round`, from KernelScope's store alone, and refuses a withheld run or a series not yet copied.

### 10.3 The UI

The Timing tab shows the plan's Pre, Idle, Measure, Interval and Post with bounds and defaults from `/api/status`
(`webui/settings_schema.js`, `benchform.js`, `timingpane.js`) and writes each change to the plan. The Power & clocks
card (`webui/powercard.js`) draws power, time per launch, clocks, temperature and throttle with the phases shaded,
and overlays the sides of a Compare or pair. The serve computes every number and the browser only draws, each driver
sample over the window it averages.

## 11. ktime

ktime's `time` key takes a bench object through `bench_of` in `serve/ktime_timed.py`, which validates it with
`plan_eval.bench_wire`. Since `bench_wire` accepts `phased`, ktime's timed base launch is phased with no change to its
engines, and `_stored` keeps the compact summary and a `power_get` handle in the base's record.

## 12. Prior art

NVIDIA documents almost no sensor timing beyond the average power reading covering the last second on Ampere and
newer. Yang, Adámek and Armour (https://arxiv.org/abs/2312.02741) found on A100 and H100 PCIe that the instant
reading averages 25 ms of every 100 ms and that a naive single run can be off by up to 70 % in energy. Tools that
report power (Kernel Tuner, Zeus, DCGM) read it every 100 ms or more slowly, and none attributes power to exact
intervals with each value's source, window and lag. This design follows the literature's method: run long enough,
correct each sensor for its lag, timestamp every sample, subtract idle power and say so, and record clocks and
temperature. Absolute accuracy is not validated, because there is no external meter, so every power number is the
board's own sensor compared with itself, and ±5 % of reading is the floor for uncalibrated on-board power.

## 13. Measurements behind the design

All thresholds were fixed before the data was taken, and a result outside them was reported as a failure or as
inconclusive, never re-thresholded. The runs used RTX PRO 6000, B200 and B300 GPUs on Modal.

### 13.2 The gap floor

Kernels wrote each launch's start and end `%globaltimer` into a ring, so idle time between launches was measured on
the device, with a plain queued arm against the phased arm in ABBA order on an RTX PRO 6000. Injected stalls that
empty the queue (a sleep between launches, a SIGSTOP of the worker inside a waiting launch call, a forced pool
refill) had to show as drains or possible drains, and a short stall had not to. These runs found the timing-enabled
boundary event's cost of about 3.5 µs (2 to 4 µs at the start event) and no cost at timing-disabled trailing events,
which is why trailing events are timing-disabled. The dev hooks of section 5.1 exist to run these controls.

### 13.3 Perturbation

Each instrumentation choice (intervals, the sampler, each extra polled sensor, the poll rate, the trailing spacing,
the per-launch query, module placement) is an equivalence test in mirrored ABBA order with at least 10 rounds per
arm, passing only when the paired difference's 95 % interval lies inside ±0.1 % in time and ±1 % in mean power.

### 13.4 Alignment

The `%globaltimer` fit must leave a residual RMS of at most 20 µs, each sensor's d and w come from step responses,
and a driver-sample cover under 0.5 of an interval is flagged.

### 13.5 The settle rule and the defaults

**The settle rule** is `kerneltools.phased_stats.settle_check`, named `phased-settle@2` (`SETTLE_RULE`), with its
constants in `SETTLE`. The baseline is the board's idle with KernelBox's contexts open, measured by the first phased
item per process and board UUID (`_BASELINES`): it waits up to 10 s for a quiet board, then takes 2 s of samples,
time-weighted. Pre is settled when power and temperature both hold.

- In the active cadence (newest driver spacing at most 100 ms), the last 300 ms hold at least 12 driver samples,
  their mean is within max(10 W, 10 % of the baseline) of it, and their slope is under 20 W/s.
- In the idle cadence, the newest two samples, at least 300 ms apart, meet the same band and slope.
- The newest four temperature reads span at most 1 °C.

Distance from the baseline temperature is not a criterion, because back-to-back runs never return to a cold
board's temperature (the heatsink cools at about 0.2 °C/s). It is reported as `temp_excess_c`, and an excess over
3 °C labels the run `warm`. Measured power moved by 0.02 to 0.09 % per °C of start temperature, so that is worth at
most about 0.7 %. `settled` is null with a reason when nothing can judge it, for example with stale driver samples,
`power: false` or no baseline. Only a fresh window outside the band makes it false and flags the run `unsettled`. A
quiet pre below the baseline lowers the baseline on that axis (`_lowered_baseline`), because idle power with the
contexts open only rises with heat, and a board without a UUID measures its own baseline for each item.

**The defaults rule.** For four quantities over the measured phase (time per launch, mean power, energy per launch
and the time-weighted SM clock), the CV over at least 5 runs in a container must meet 0.5 %, 2 %, 2 % and 0.5 %. The
default is the shortest length that meets every target and whose doubling moves no quantity's mean by more than the
95 % interval of the difference. It was applied to a fixed-work compute-bound kernel of about 1 ms and a memory-bound
copy of about 100 µs rotating through three times the L2, on three RTX PRO 6000 boards, and the result was then
checked on B200 and B300 boards, where it passed, so no GPU has defaults of its own.

| Key | Chosen | Evidence |
|---|---|---|
| `pre_ms` | 1000 | 685 of 686 RTX PRO 6000 runs settled within it (610 ms median, 814 ms max); every B200 and B300 run did |
| `idle_ms` | 1 | the shortest candidate that met every CV target on all three boards; doubling it moved nothing |
| `measure_ms` | 2000 by the rule, 500 as shipped | every shorter length's doubling moved mean power (the start transient) or the compute kernel's clock (section 5.1) |
| `interval_ms` | 50 | the rule left it open (section 13.6) |
| `post_ms` | 100 | not measured; nothing reads it yet |

Other findings: the positive control reached no power limit on any GPU, so initial against sustained was not
exercised by it. Per-interval power at 50 ms met its ±3 % check on interior intervals but failed on one RTX PRO 6000
board for the compute kernel, while the measured phase's mean power met its 2 % CV everywhere. Absolute power differed
by 9.2 % between RTX PRO 6000 boards on the copy kernel, so a power comparison belongs on one board, as Compare and
`bench_pair` run it.

### 13.6 The interval and Compare's measured length

**The interval.** Every interval candidate ran at a 500 ms measured phase. There, 25 ms and 100 ms missed the
compute kernel's clock target (1.7 % and 1.8 % on one board), and 10 ms moved power by +0.31 %, plausibly because it
is shorter than the driver's 20 ms cadence. 50 ms missed only by the 500 ms effect that the measured axis already
shows (time 0.567 %, clock 0.517 % on one board), so it stays.

**Compare's measured length.** On one RTX PRO 6000, a 4-round A/A Compare's verdict half-width at 1000 ms against
2000 ms was ±0.036 % against ±0.099 % on the compute-bound kernel and ±0.147 % against ±0.111 % on the memory-bound
one. 1000 ms stayed within twice 2000 ms's half-width on both, which was the rule set beforehand, so
`COMPARE_MEASURE_MS` is 1000.

## Appendix A. The schemas

- **A.1 Settings.** `kerneltools.phased.schema()` exports the schema version, each key's min, max, default and
  constraints, `LIMITS` (with `max_phase_ms` when capped), the refused keys with reasons and the accepted `l2_start`
  values. KernelBox publishes it as the `run_cubin_phased_timing` capability.
- **A.2 The result block** is `benchmark.phased` (section 8.1). `decode` requires `schema`, `settings`, `phases`
  and `measured`, reads `starvation`, `alignment`, `conditions`, `data`, `raw` and `dev` as optional, and refuses a
  compact summary.
- **A.3 The raw series** is `bench_power_raw@2`, zlib and base64 encoded, with the polled, driver, energy and
  counter columns named by the `RAW_*` tuples in `kerneltools.phased_stats`.
