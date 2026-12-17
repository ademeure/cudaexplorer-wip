"""Benchmark result formatting shared by iterate, the MCP and the local CLI: summary
stats in ms and us, the compact per-launch sample encoding and the headline sentence. Lines
are logged through ``_display._log``, which tests patch to capture them."""
from __future__ import annotations

import math
import re

from . import _display
# The median lives beside the A/B verdict that judges by it; benchmark formatting keeps it here.
from kerneltools.ab_verdict import median_of
# The per-launch sample codec lives in kerneltools, where the phase dither and KernelScope read it.
from kerneltools.bench_samples import (  # noqa: F401  (re-exported)
    MAX_BENCH_SAMPLES, decode_samples, encode_samples)


class WorkerTimeoutError(RuntimeError):
    """Raised when a worker dispatch times out."""
    _kbox_worker_timeout_error = True


def _fmt_time(ms):
    """A time in ms in its most readable unit (us, ms or s)."""
    if ms < 1.0:
        return f"{ms * 1000:.1f}us"
    if ms < 1000.0:
        return f"{ms:.3f}ms"
    return f"{ms / 1000:.3f}s"


def _format_bench_result(gpu_times, wall_times=None, wall_time=False,
                         print_wall=False, label=None, include_samples=False):
    """Format benchmark timings into the result dict and log one summary line. Every stat comes
    in ms and us (most kernels run under 1 ms). ``label`` replaces the summary prefix; the stat
    fields (min=/max=/median=/mean= and "(N iters)") never change, as parsers key on them. The
    input lists are sorted in place: this is the hot path."""
    _BOLD, _CYAN, _DIM = _display._BOLD, _display._CYAN, _display._DIM
    _RESET, _UNDERLINE = _display._RESET, _display._UNDERLINE

    if not gpu_times:
        _display._log("No benchmark iterations completed.", _DIM)
        return {}
    def _quantile(sorted_values, q):
        if not sorted_values:
            return 0.0
        pos = (len(sorted_values) - 1) * q
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return sorted_values[lo]
        frac = pos - lo
        return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac

    def _spread(sorted_values, mean):
        n = len(sorted_values)
        if n <= 1:
            return {
                "p25_ms": sorted_values[0],
                "p75_ms": sorted_values[0],
                "iqr_ms": 0.0,
                "variance_ms2": 0.0,
                "stddev_ms": 0.0,
                "mean_ci95_ms": 0.0,
                "cv": 0.0,
            }
        p25 = _quantile(sorted_values, 0.25)
        p75 = _quantile(sorted_values, 0.75)
        variance = sum((x - mean) * (x - mean) for x in sorted_values) / (n - 1)
        stddev = math.sqrt(variance)
        return {
            "p25_ms": p25,
            "p75_ms": p75,
            "iqr_ms": p75 - p25,
            "variance_ms2": variance,
            "stddev_ms": stddev,
            "mean_ci95_ms": 1.96 * stddev / math.sqrt(n),
            "cv": (stddev / mean) if mean else 0.0,
        }

    def _add_us_fields(stats):
        out = dict(stats)
        for key, value in list(stats.items()):
            if key.endswith("_ms"):
                out[key[:-3] + "_us"] = value * 1000.0
            elif key.endswith("_ms2"):
                out[key[:-4] + "_us2"] = value * 1_000_000.0
        return out

    # Launch-order samples, opt-in: benchtime runs make thousands and this rides RPC payloads.
    samples = list(gpu_times) if include_samples else None
    gpu_times.sort()
    _min = gpu_times[0]
    _max = gpu_times[-1]
    _mean = sum(gpu_times) / len(gpu_times)
    _median = median_of(gpu_times)
    result = {
        "min_ms": _min,
        "max_ms": _max,
        "mean_ms": _mean,
        "median_ms": _median,
        "min_us": _min * 1000.0,
        "max_us": _max * 1000.0,
        "mean_us": _mean * 1000.0,
        "median_us": _median * 1000.0,
        "iters": len(gpu_times),
    }
    if samples is not None:
        result["samples_ms"] = samples
    result.update(_add_us_fields(_spread(gpu_times, _mean)))
    if wall_time and wall_times:
        wall_times.sort()
        _wmin = wall_times[0]
        _wmax = wall_times[-1]
        _wmean = sum(wall_times) / len(wall_times)
        _wmedian = median_of(wall_times)
        wall_stats = {
            "wall_min_ms": _wmin,
            "wall_max_ms": _wmax,
            "wall_mean_ms": _wmean,
            "wall_median_ms": _wmedian,
            "wall_min_us": _wmin * 1000.0,
            "wall_max_us": _wmax * 1000.0,
            "wall_mean_us": _wmean * 1000.0,
            "wall_median_us": _wmedian * 1000.0,
        }
        for key, value in _add_us_fields(_spread(wall_times, _wmean)).items():
            wall_stats["wall_" + key] = value
        result.update(wall_stats)
    _U = _UNDERLINE
    n = result['iters']
    if label is None:
        label = "GPU:  " if wall_time else "Benchmark: "
    _display._log(f"{label}"
         f"min={_fmt_time(result['min_ms'])}  "
         f"max={_fmt_time(result['max_ms'])}  "
         f"median={_fmt_time(result['median_ms'])}  "
         f"mean={_U}{_fmt_time(result['mean_ms'])}"
         f"{_RESET}{_CYAN}{_BOLD}  "
         f"({n} iters)", _CYAN + _BOLD)
    if wall_time and wall_times and print_wall:
        _display._log(f"Wall: "
             f"min={_fmt_time(result['wall_min_ms'])}  "
             f"max={_fmt_time(result['wall_max_ms'])}  "
             f"median={_fmt_time(result['wall_median_ms'])}  "
             f"mean={_fmt_time(result['wall_mean_ms'])}", _CYAN)
    return result


# The state each ``l2_start`` gives a sample, in the headline's words.
_L2_WORDS = {
    "full-clean": "the L2 fully cleaned before each sample",
    "full-dirty": "the L2 filled with dirty scratch lines before each sample",
    "warm": "a warm L2 (the same launch ran untimed right before)",
    "none": "no L2 preparation (whatever ran before)",
}
# A cold start: one call finding nothing of its own in L2.
_COLD_STARTS = ("full-clean", "full-dirty")
# The dither spin runs inside each sample (a kbox run item, as the worker sees it), or the client
# subtracted the spin's reference (kbox run's per-launch time).
DITHER_IN_SAMPLE = "in-sample"
DITHER_SUBTRACTED = "subtracted"
# Subtracted, but the phase guard failed (``guard_why``): a time on the tick, not below it.
DITHER_UNSPREAD = "unspread"


# What the default timing is good for when the launch overhead is unknown.
FIRST_CALL_USE = ("what one call from a cold L2 sees, its launch overhead "
                  "and the event tick included: quote it for a first call, "
                  "not as a kernel's time")
# Below this overhead share the default timing is the kernel's own (a 50-280 us DRAM-bound
# kernel once read the line above).
QUOTABLE_OVERHEAD_PCT = 1.0
# Both wordings of a plan's step count.
_PLAN_STEPS_RE = re.compile(r"per plan \((\d+) steps\)|the plan's (\d+) steps")


def plan_steps(headline) -> int | None:
    """The plan's step count a headline names (None: one step, or no headline)."""
    m = _PLAN_STEPS_RE.search(headline) if isinstance(headline, str) else None
    return int(m.group(1) or m.group(2)) if m else None


def first_call_use(median_us=None, overhead_us=None, launches: int = 1) -> str:
    """What a cold, one-launch, undithered median is good for. ``overhead_us`` is one launch's
    overhead bound (a catalog fact), times ``launches`` for a plan. Under QUOTABLE_OVERHEAD_PCT
    of the median it may be quoted; else the line says how much may be overhead. Without the
    facts, plain words, no guess."""
    n = launches if isinstance(launches, int) and not isinstance(launches, bool) \
        and launches >= 1 else 1
    ok = all(isinstance(v, (int, float)) and not isinstance(v, bool)
             and math.isfinite(v) and v > 0 for v in (median_us, overhead_us))
    if not ok:
        return FIRST_CALL_USE
    bound = n * overhead_us
    pct = 100.0 * bound / median_us
    of = "" if n == 1 else f" of its {n} launches"
    if pct < QUOTABLE_OVERHEAD_PCT:
        whose = "the kernel's" if n == 1 else "the plan's"
        return (f"what one call from a cold L2 sees; the launch overhead and "
                f"event tick{of} (at most {bound:.3g} us on this board) are "
                f"under {QUOTABLE_OVERHEAD_PCT:g} % of it: fine to quote as "
                f"{whose} time from a cold L2")
    return (f"{FIRST_CALL_USE} (the overhead and tick{of}, at most "
            f"{bound:.3g} us on this board, may be {pct:.2g} % of it)")


def bench_headline(*, launches=1, l2_start=None, timer_kind=None,
                   dither=None, steps: int = 1,
                   guard_why: str | None = None,
                   median_us: float | None = None,
                   overhead_us: float | None = None) -> str:
    """One line saying what a benchmark's headline number is, from the settings that ran:
    launches per sample, L2 start, timer and phase dither. Stamped on ``benchmark.headline`` and
    printed by ``kbox run --bench``, so two numbers for one kernel say why they differ (5.44 us
    cold against 2.99 us dithered). A multi-step plan says "per plan (N steps)"; ``median_us``
    and ``overhead_us`` let a cold time say whether it is quotable (:func:`first_call_use`)."""
    n = launches if isinstance(launches, int) and not isinstance(launches, bool) \
        and launches >= 1 else 1
    many = isinstance(steps, int) and steps > 1
    plan = f"per plan ({steps} steps)" if many else ""
    head = f"median_ms {plan}" if many else "median_ms"
    if dither == DITHER_SUBTRACTED:
        what = (f"{plan or 'per launch'}: the mean of phase-dithered samples of "
                "one launch each, the dither spin alone subtracted")
    elif dither == DITHER_UNSPREAD:
        what = ((f"{plan}: " if many else "") + "the median of one launch per "
                "sample, the dither spin alone subtracted")
    elif n == 1:
        what = f"{head}: the median of one launch per sample"
    elif many:
        what = (f"{head}: the median of samples of {n} back-to-back launches "
                f"of the plan, each sample's time / {n}")
    else:
        what = (f"median_ms: per launch, the median of samples of {n} "
                f"back-to-back launches, each sample's time / {n}")
    l2 = _L2_WORDS.get(l2_start, f"L2 start {l2_start or 'unknown'}")
    if n > 1 and l2_start in _COLD_STARTS:
        l2 += " (only its first launch starts there)"
    timer = ("timed by a CUDA event pair" if timer_kind == "cuda-events" else
             "timed by side-stream %globaltimer markers"
             if timer_kind == "globaltimer-markers" else
             f"timed by {timer_kind}" if timer_kind else "timer unknown")
    if dither == DITHER_IN_SAMPLE:
        dith = ("phase-dithered: the dither spin runs first inside each "
                "sample, so this median includes it (kbox run subtracts the "
                "spin's own reference item)")
    elif dither == DITHER_SUBTRACTED:
        dith = "phase-dithered"
    elif dither == DITHER_UNSPREAD:
        dith = ("phase-dithered, but the phase guard did not pass"
                + (f" ({guard_why})" if guard_why else ""))
    else:
        dith = "not dithered"
    if dither == DITHER_SUBTRACTED:
        use = ("the kernel's time per launch as in a stream (its run plus "
               "the gap between two launches): quote it for a kernel's time")
    elif dither == DITHER_IN_SAMPLE:
        use = "not a kernel's time on its own"
    elif dither == DITHER_UNSPREAD:
        use = ("it sits on the tick, so a difference under one tick is not "
               "resolved; run again for a dithered figure")
    elif n == 1 and l2_start in _COLD_STARTS:
        use = first_call_use(median_us, overhead_us,
                             steps if many else 1)
    else:
        use = "a steady-state time"
    return (f"{what}; {l2}; {timer}; {dith}: {use}. Compare only with "
            "numbers taken with the same settings")
