"""Phased timing's interval statistics.

A phased item's sensors are read on one host axis, the host's monotonic clock in seconds after the
start of setup. This module holds the one rule that turns those readings into the numbers of a
``benchmark.phased`` block, so that KernelBox (on the GPU side) and KernelScope's serve (for Compare
overlays) compute them the same way:

- the value objects of §7.3: a point value (:func:`point_value`, a reading at a boundary with its
  stamp and age) and an integrated value (:func:`integrated_value`, a mean over a span with its
  sample count and the share of the span it covers);
- the sensor model of §7.2 (:class:`SensorModel`): a reading stamped t describes the GPU over
  [t - d - w, t - d], with d and w fitted per board, and ``basis`` "unknown" until they are;
- the raw series as both apps read it (:func:`series_from_raw` reads a ``bench_power_raw@2`` body
  into a :class:`Series`), and the column names a writer uses (:data:`RAW_POLLED_COLUMNS` and the
  other ``RAW_*`` tuples);
- attribution to spans (§7.4): power and energy from the driver buffer weighted by overlap
  (:func:`driver_window`), the last reading at a boundary (:func:`reading_at`), the time-weighted
  mean of a polled value (:func:`time_weighted_mean`) and the throttle-reason shares
  (:func:`reason_shares`);
- the interval table (:func:`interval_table`) and a phase's summary (:func:`phase_summary`);
- energy per launch, on the board and above its idle baseline (:func:`energy_per_launch`, §7.5);
- the intervals' spread and initial against sustained (:func:`interval_spread`,
  :func:`initial_sustained`, §8.1 and §13.5);
- the settle rule of the pre phase and its baseline (:func:`settle_check`, :func:`baseline_from`,
  :func:`power_slope`, §13.5 as amended for M5), and the rule's name and constants that every
  result records (:func:`settle_rule`);
- the fit of the GPU's ``%globaltimer`` to the host clock from bracketed reads
  (:func:`fit_clock`, :func:`map_clock`, §7.2).

It uses the standard library and :mod:`kerneltools.phased` only, and importing it only defines
things. Nothing here reads a sensor or a clock: every function is a pure function of its arguments.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from kerneltools import phased

__all__ = [
    "BASES", "INTERVAL_COLUMNS", "LOST_SPACING_S", "LOW_COVER", "RAW_COUNTER_COLUMNS",
    "RAW_DRIVER_COLUMNS", "RAW_ENERGY_COLUMNS", "RAW_POLLED_COLUMNS", "SETTLE", "SETTLE_RULE",
    "SensorModel", "Series", "baseline_from", "driver_window", "energy_per_launch", "fit_clock",
    "initial_sustained", "integrated_value", "interval_spread", "interval_table", "map_clock",
    "phase_summary", "point_value", "power_slope", "reading_at", "reason_shares",
    "series_from_raw", "settle_check", "settle_rule", "settled_from", "time_weighted_mean",
]

#: what a value's ``basis`` may say about its timing: the sensor's own timestamp, a model fitted
#: to this GPU's measured refresh (cited), or nothing measured yet
BASES = ("sensor timestamp", "inferred", "unknown")

#: the columns of a ``bench_power_raw@2`` body's polled rows: the bracket of the poll on the host
#: axis (us after the start of setup), board power (mW), SM and memory clock (MHz), GPU and
#: memory temperature (C), P-state, and the clocks-event reason bits. A column a poll did not
#: read is None in that row.
RAW_POLLED_COLUMNS = ("t_us", "t_after_us", "mw", "sm_mhz", "mem_mhz", "temp_c", "mem_temp_c",
                      "pstate", "reasons")
#: the driver buffer's samples, mapped from the host's unix clock onto the host axis
RAW_DRIVER_COLUMNS = ("t_us", "mw")
#: the energy counter's reads (mJ), each bracketed, with the phase edge it was read at
RAW_ENERGY_COLUMNS = ("t_us", "t_after_us", "mj", "edge")
#: the clocks-event time counters (cumulative ns per reason) read at each phase edge
RAW_COUNTER_COLUMNS = ("t_us", "edge", "counters")

#: a spacing over this between two driver samples means at least one was lost: one missing
#: 20 ms sample makes a 40 ms gap, and normal jitter stays well under 30 ms (§7.4)
LOST_SPACING_S = 0.030
#: the driver buffer's nominal sample period, the most a working (unmeasured) window may cover
#: when the loss test looks for the hole a lost sample left
DRIVER_PERIOD_S = 0.020
#: the slack, in seconds, of the settle rule's comparisons of two timestamps' difference with
#: a spacing, far below any sensor's resolution, so that a spacing of exactly 100 or 300 ms
#: judges the same whatever the timestamps' origin
TIME_TOL_S = 1e-6
#: an interval whose power samples cover less than this share of it is flagged (§13.4)
LOW_COVER = 0.5
#: the settle rule of §13.5 as amended for M5, before any M5 data
#: (:data:`SETTLE_RULE`). Every pre phase's settle record carries it (:func:`settle_rule`).
SETTLE = {
    "window_s": 0.3,            # the power window: the last 300 ms, ending at the newest sample
    "min_samples": 12,          # driver samples in that window, in the active cadence
    "power_w": 10.0,            # the mean lies within max(10 W, 10 % of the baseline)
    "power_frac": 0.10,
    "slope_w_per_s": 20.0,      # the least-squares slope's magnitude
    # A newest sample spacing over this is the board's idle cadence (about 1 s on an RTX PRO
    # 6000), where a 300 ms window holds at most one sample. Then the newest two samples, at
    # least window_s apart, must meet the band and the slope instead.
    "idle_cadence_s": 0.1,
    # The temperature has stopped moving when the newest temp_reads reads of pre span at most
    # temp_span_c, one step of a sensor that reads whole degrees.
    "temp_reads": 4,
    "temp_span_c": 1.0,
    # The newest read more than this above the baseline's labels the run warm, which does not
    # make it unsettled, and a quiet pre this far below the baseline's lowers it. M5a's thermal
    # rule pins kerneltools.power.THERMAL_START_C to this value.
    "temp_c": 3.0,
    "baseline_wait_s": 10.0,    # the baseline waits up to 10 s for a quiet board
    "baseline_take_s": 2.0,     # then takes 2 s of samples, its power time-weighted
    # the newest driver sample a settle or quiet judgement uses is at most this old: samples
    # reach the host at drains every 100 ms in pre, 20 ms apart, so a fresh series is under
    # about 130 ms old, and an older one has stopped
    "fresh_s": 0.25,
}
#: The settle rule's name, which every pre phase's settle record carries with SETTLE's values,
#: so a reader can tell runs judged by different rules apart (the M5 kit's report keeps them
#: apart; ``phased.compact`` drops the rule). Results judged by the M3 rule (the temperature
#: within 3 C of the baseline, no idle-cadence branch, a plain-mean baseline) carry no rule at
#: all. The name names item 1's text, so a fix that brings the code back to that text keeps it,
#: and a change of the text takes a new name. M5b fixed three such places, none of
#: which any M5 run met (PHASED_TIMING.md §13.5, as built in M5b).
SETTLE_RULE = "phased-settle@2"
#: the interval table's columns, in order (Appendix A.2)
INTERVAL_COLUMNS = ("i", "launches", "gpu_ms", "per_launch_us", "resolution_us", "t0", "t1",
                    "power_w", "power_n", "power_cover", "energy_j", "sm_mhz_mean",
                    "sm_mhz_n", "sm_mhz_cover", "sm_mhz_start", "sm_mhz_end", "mem_mhz_start",
                    "mem_mhz_end", "temp_c_start", "temp_c_end", "pstate_start", "reasons", "flags",
                    "t_sample", "age_ms", "unchanged_since")

# the point columns of the interval table: (column, polled quantity, which edge of the interval)
_POINTS = (("sm_mhz_start", "sm_mhz", 0), ("sm_mhz_end", "sm_mhz", 1),
           ("mem_mhz_start", "mem_mhz", 0), ("mem_mhz_end", "mem_mhz", 1),
           ("temp_c_start", "temp_c", 0), ("temp_c_end", "temp_c", 1),
           ("pstate_start", "pstate", 0))
# what the polled quantities are read with, when the series names no source of its own
_DEFAULT_SRC = {"power_w": "GetPowerUsage", "sm_mhz": "GetClockInfo(SM)",
                "mem_mhz": "GetClockInfo(MEM)", "temp_c": "GetTemperatureV",
                "mem_temp_c": "FI_DEV_MEMORY_TEMP",
                "pstate": "GetPerformanceState", "reasons": "GetCurrentClocksEventReasons",
                "driver": "TOTAL_POWER_SAMPLES", "energy": "GetTotalEnergyConsumption"}


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _num(v):
    """A finite number from data, or None."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


# ── the value objects of §7.3 ────────────────────────────────────────


def point_value(v, *, src, t_sample, at, support_ms=None, lag_ms=None, basis="unknown",
                unchanged_since=None) -> dict:
    """A reading at a boundary ``at`` (s on the host axis): its value, where it came from, its
    stamp (``t_sample``, the window's end by this design's convention) and its age at the
    boundary. ``unchanged_since`` says since when a sensor without timestamps has read the same,
    so an old value is never mistaken for a fresh one."""
    if basis not in BASES:
        raise ValueError(f"basis must be one of {BASES}, got {basis!r}")
    age = None if t_sample is None or at is None else round((at - t_sample) * 1e3, 3)
    out = {"v": v, "src": src, "t_sample": _r(t_sample), "anchor": "end", "age_ms": age,
           "support_ms": support_ms, "lag_ms": lag_ms, "basis": basis}
    if unchanged_since is not None:
        out["unchanged_since"] = _r(unchanged_since)
    return out


def integrated_value(v, *, src, support_ms, n, cover, lag_ms=None, basis="unknown") -> dict:
    """A mean or a sum over a span of ``support_ms``: ``n`` samples used, ``cover`` the share of
    the span their windows cover, ``lag_ms`` the delay correction applied. It has no age."""
    if basis not in BASES:
        raise ValueError(f"basis must be one of {BASES}, got {basis!r}")
    return {"v": v, "src": src, "support_ms": support_ms, "n": n, "cover": cover,
            "lag_ms": lag_ms, "basis": basis}


@dataclass(frozen=True, slots=True)
class SensorModel:
    """A sensor's delay ``d_ms`` and averaging window ``w_ms`` (§7.2). ``basis`` is "unknown"
    until M3 or M5 fits them on this GPU, and ``src`` says where the numbers came from. Until
    then, attribution still needs a window, so ``w_ms`` is the caller's working value (the run's
    own sample spacing, for the driver buffer) and ``d_ms`` is 0, both labelled unknown."""
    d_ms: float = 0.0
    w_ms: float | None = None
    basis: str = "unknown"
    src: str = "not yet measured"

    def entry(self) -> dict:
        """The ``alignment.sensors`` entry."""
        return {"d_ms": self.d_ms if self.basis != "unknown" else None,
                "w_ms": self.w_ms if self.basis != "unknown" else None,
                "working_d_ms": self.d_ms, "working_w_ms": self.w_ms,
                "basis": self.basis, "src": self.src}


# ── the series ───────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Series:
    """One item's readings on the host axis (s after the start of setup). ``polled`` holds dicts
    with ``t`` and ``t_after`` (the poll's bracket) and any of ``power_w``, ``sm_mhz``,
    ``mem_mhz``, ``temp_c``, ``mem_temp_c``, ``pstate`` and ``reasons`` (bits); ``driver`` holds
    ``(t, watts)`` samples; ``energy`` holds dicts ``{t, t_after, mj, edge}``; ``counters``
    holds dicts ``{t, edge, counters: {reason: ns}}``; ``sources`` names each quantity's NVML
    call; ``poll_s`` is the poll's period."""
    polled: tuple = ()
    driver: tuple = ()
    energy: tuple = ()
    counters: tuple = ()
    sources: Mapping | None = None
    poll_s: float | None = None

    def src(self, quantity: str) -> str:
        got = (self.sources or {}).get(quantity)
        return str(got) if got else _DEFAULT_SRC.get(quantity, quantity)

    def driver_spacing_s(self) -> float | None:
        """The median spacing of the driver samples, or None with fewer than two."""
        ts = [t for t, _w in self.driver]
        d = sorted(b - a for a, b in zip(ts, ts[1:]) if b > a)
        return d[len(d) // 2] if d else None


def _columns(block, names, label):
    """A columnar ``{columns?, data: {name: [..]}}`` block as row dicts; missing names are None."""
    if block is None:
        return []
    data = block.get("data") if isinstance(block, Mapping) else None
    if not isinstance(data, Mapping):
        raise ValueError(f"bench_power_raw@2 {label} must be {{data: {{column: [...]}}}}")
    lengths = {len(v) for v in data.values() if isinstance(v, list)}
    if len(lengths) > 1 or any(not isinstance(v, list) for v in data.values()):
        raise ValueError(f"bench_power_raw@2 {label} has columns of different lengths")
    n = lengths.pop() if lengths else 0
    return [{c: (data[c][i] if c in data else None) for c in names} for i in range(n)]


def series_from_raw(body) -> Series:
    """A decoded ``bench_power_raw@2`` body (:func:`kerneltools.phased.decode_raw`) as a
    :class:`Series`. Raises ValueError for any other body."""
    if not isinstance(body, Mapping) or body.get("kind") != phased.RAW_KIND_V2:
        got = body.get("kind") if isinstance(body, Mapping) else type(body).__name__
        raise ValueError(f"interval statistics read a {phased.RAW_KIND_V2} body, not {got!r:.60}")
    polled = []
    for row in _columns(body.get("polled"), RAW_POLLED_COLUMNS, "polled"):
        t, ta = _num(row["t_us"]), _num(row["t_after_us"])
        if t is None:
            continue
        mw = _num(row["mw"])
        polled.append({"t": t / 1e6, "t_after": (ta if ta is not None else t) / 1e6,
                       "power_w": None if mw is None else mw / 1e3,
                       "sm_mhz": row["sm_mhz"], "mem_mhz": row["mem_mhz"],
                       "temp_c": row["temp_c"], "mem_temp_c": row["mem_temp_c"],
                       "pstate": row["pstate"],
                       "reasons": row["reasons"]})
    drv = body.get("driver") or {}
    ts, mws = drv.get("t_us") or [], drv.get("mw") or []
    if len(ts) != len(mws):
        raise ValueError("bench_power_raw@2 driver has t_us and mw of different lengths")
    driver = tuple((t / 1e6, mw / 1e3) for t, mw in zip(ts, mws)
                   if _num(t) is not None and _num(mw) is not None)
    energy = tuple({"t": r["t_us"] / 1e6,
                    "t_after": (r["t_after_us"] if r["t_after_us"] is not None
                                else r["t_us"]) / 1e6,
                    "mj": r["mj"], "edge": r["edge"]}
                   for r in _columns(body.get("energy"), RAW_ENERGY_COLUMNS, "energy")
                   if _num(r["t_us"]) is not None)
    counters = tuple({"t": r["t_us"] / 1e6, "edge": r["edge"], "counters": r["counters"] or {}}
                     for r in _columns(body.get("counters"), RAW_COUNTER_COLUMNS, "counters")
                     if _num(r["t_us"]) is not None)
    poll = body.get("poll") or {}
    period = _num(poll.get("period_ms"))
    return Series(polled=tuple(polled), driver=driver, energy=energy, counters=counters,
                  sources=dict(body.get("sources") or {}),
                  poll_s=None if period is None else period / 1e3)


# ── attribution to spans (§7.4) ──────────────────────────────────────


def _union(parts) -> float:
    total, end = 0.0, -math.inf
    for lo, hi in sorted(parts):
        if hi <= end:
            continue
        total += hi - max(lo, end)
        end = hi
    return total


def driver_window(samples: Sequence, t0: float, t1: float, *, model: SensorModel) -> dict | None:
    """Power over [t0, t1] from driver samples ``(t, watts)``, each placed on
    [t - d - w, t - d] and weighted by its overlap with the span, so d and w are each applied
    once -> ``{mean_w, max_w, n, cover, energy_j, lost}``, or None when no sample overlaps.
    ``cover`` is the share of the span the samples' windows cover; ``lost`` is true when two
    samples lie more than :data:`LOST_SPACING_S` apart and the stretch their windows leave
    uncovered falls in the span. That stretch uses the model's window only when it was measured;
    a working window (basis unknown) counts as at most :data:`DRIVER_PERIOD_S`."""
    if model.w_ms is None or model.w_ms <= 0 or not t1 > t0:
        return None
    d, w = model.d_ms / 1e3, model.w_ms / 1e3
    w_loss = w if model.basis != "unknown" else min(w, DRIVER_PERIOD_S)
    parts, prev, lost = [], None, False
    for t, watts in samples:
        lo, hi = max(t - d - w, t0), min(t - d, t1)
        if hi > lo:
            parts.append((lo, hi, watts))
        # The stretch no window covers lies between the earlier sample's stamp and the later
        # one's window start. A working window inferred from the run's own spacing grows to cover
        # the very hole it should reveal (samples 40 ms apart read as whole), so for the loss
        # test it is held to the driver's nominal period.
        if prev is not None and t - prev > LOST_SPACING_S \
                and min(t - d - w_loss, t1) > max(prev - d, t0):
            lost = True
        prev = t
    if not parts:
        return None
    covered = sum(hi - lo for lo, hi, _w in parts)
    mean = sum((hi - lo) * watts for lo, hi, watts in parts) / covered
    span = t1 - t0
    return {"mean_w": mean, "max_w": max(watts for _lo, _hi, watts in parts), "n": len(parts),
            "cover": min(1.0, _union((lo, hi) for lo, hi, _w in parts) / span),
            "energy_j": mean * span, "lost": lost}


def _mid(row) -> float:
    return (row["t"] + row["t_after"]) / 2.0


def reading_at(series: Series, quantity: str, t: float, *, model: SensorModel | None = None,
               support_ms=None) -> dict | None:
    """The last polled reading of ``quantity`` whose window ends at or before ``t`` (its stamp
    minus the delay d), as a point value; None when there is none. A run of equal readings before
    it gives ``unchanged_since``, the stamp of the first of them."""
    d = (model.d_ms / 1e3) if model is not None else 0.0
    rows = [r for r in series.polled if r.get(quantity) is not None and _mid(r) - d <= t]
    if not rows:
        return None
    last = rows[-1]
    first = last
    for r in reversed(rows[:-1]):
        if r[quantity] != last[quantity]:
            break
        first = r
    basis = model.basis if model is not None else "unknown"
    lag = model.d_ms if model is not None and model.basis != "unknown" else None
    return point_value(last[quantity], src=series.src(quantity), t_sample=_mid(last), at=t,
                       support_ms=support_ms, lag_ms=lag, basis=basis,
                       unchanged_since=_mid(first) if first is not last else None)


def time_weighted_mean(series: Series, quantity: str, t0: float, t1: float) -> dict | None:
    """The time-weighted mean of ``quantity`` over [t0, t1], each polled reading holding from its
    stamp to the next (the reading before t0 holds at t0), as an integrated value whose ``n`` is
    the readings used; None without one."""
    rows = [(_mid(r), r[quantity]) for r in series.polled
            if r.get(quantity) is not None and _num(r[quantity]) is not None]
    if not t1 > t0 or not rows:
        return None
    before = [x for x in rows if x[0] <= t0]
    inside = [x for x in rows if t0 < x[0] <= t1]
    pts = ([(t0, before[-1][1])] if before else []) + inside
    if not pts:
        return None
    acc = 0.0
    for i, (t, v) in enumerate(pts):
        end = pts[i + 1][0] if i + 1 < len(pts) else t1
        acc += float(v) * (end - t)
    span = t1 - pts[0][0]
    if span <= 0:
        return None
    return integrated_value(acc / span, src=series.src(quantity),
                            support_ms=round((t1 - t0) * 1e3, 3), n=len(pts),
                            cover=round(span / (t1 - t0), 6))


def reason_shares(series: Series, t0: float, t1: float, bit_names: Sequence) -> dict:
    """``{shares: {reason: share of polls with its bit set}, polls}`` over the polls stamped in
    [t0, t1]; only reasons seen are listed. ``bit_names`` is ``[(bit, name), ...]``. With no
    poll in the span ``shares`` is None, because no reason read is not the same as no reason
    set."""
    polls = [int(r["reasons"]) for r in series.polled
             if r.get("reasons") is not None and t0 <= _mid(r) <= t1]
    if not polls:
        return {"shares": None, "polls": 0}
    shares = {}
    for bit, name in bit_names:
        k = sum(1 for p in polls if p & bit)
        if k:
            shares[name] = round(k / len(polls), 4)
    return {"shares": shares, "polls": len(polls)}


# ── the interval table and phase summaries ───────────────────────────


def _driver_model(series: Series, model: SensorModel | None) -> SensorModel:
    if model is not None and model.w_ms:
        return model
    spacing = series.driver_spacing_s()
    return SensorModel(w_ms=None if spacing is None else round(spacing * 1e3, 3),
                       src="not yet measured: w is this run's median driver sample spacing, "
                           "d is 0")


def interval_table(series: Series, intervals: Sequence, *, bit_names: Sequence,
                   driver_model: SensorModel | None = None) -> dict:
    """The ``intervals`` block of Appendix A.2: one row per interval, each ``{i, launches,
    gpu_ms, t0, t1, resolution_us}`` (``t0`` and ``t1`` on the host axis), with the power and
    energy the driver buffer attributes to it, the mean SM clock, the sensors at its start and
    end with their stamps and ages, the reason shares and the flags. Per-run provenance goes in
    ``column_meta``, per-cell provenance in the ``t_sample``, ``age_ms`` and ``unchanged_since``
    cells. A board without the driver buffer gets no per-interval power, never an interpolated
    number."""
    model = _driver_model(series, driver_model)
    spans = [float(iv["t1"]) - float(iv["t0"]) for iv in intervals]
    support = round(sorted(spans)[len(spans) // 2] * 1e3, 3) if spans else None
    rows = []
    for iv, span in zip(intervals, spans):
        t0, t1 = float(iv["t0"]), float(iv["t1"])
        launches = int(iv["launches"])
        gpu_ms = _num(iv.get("gpu_ms"))
        # the interval's own flags first (a late side marker at one of its edges, M5b)
        flags = [str(f) for f in iv.get("flags") or ()]
        pw = driver_window(series.driver, t0, t1, model=model) if series.driver else None
        if pw is None:
            flags.append("no_power")
        else:
            if pw["cover"] < LOW_COVER:
                flags.append("low_cover")
            if pw["lost"]:
                flags.append("lost_samples")
        sm_mean = time_weighted_mean(series, "sm_mhz", t0, t1)
        cells, t_sample, age, since = {}, {}, {}, {}
        for col, qty, edge in _POINTS:
            at = t1 if edge else t0
            pv = reading_at(series, qty, at)
            cells[col] = None if pv is None else pv["v"]
            if pv is None:
                continue
            t_sample[col], age[col] = pv["t_sample"], pv["age_ms"]
            if "unchanged_since" in pv:
                since[col] = pv["unchanged_since"]
            if pv["age_ms"] is not None and pv["age_ms"] > span * 1e3:
                # older than the interval itself: it says nothing about this interval
                flags.append(f"stale:{col}")
        shares = reason_shares(series, t0, t1, bit_names)
        per_launch = (gpu_ms * 1e3 / launches) if gpu_ms is not None and launches else None
        rows.append([
            int(iv["i"]), launches, _r(gpu_ms, 6), _r(per_launch, 4),
            _r(_num(iv.get("resolution_us")), 4), _r(t0), _r(t1),
            None if pw is None else round(pw["mean_w"], 2),
            None if pw is None else pw["n"],
            None if pw is None else round(pw["cover"], 4),
            None if pw is None else round(pw["energy_j"], 6),
            None if sm_mean is None else round(sm_mean["v"], 1),
            None if sm_mean is None else sm_mean["n"],
            None if sm_mean is None else sm_mean["cover"],
            *(cells[c] for c, _q, _e in _POINTS),
            shares["shares"], flags, t_sample or None, age or None, since or None])
    point_meta = {"support_ms": None, "lag_ms": None, "basis": "unknown"}
    meta = {
        "power_w": {"src": series.src("driver"), "support_ms": support,
                    "lag_ms": model.d_ms if model.basis != "unknown" else None,
                    "basis": model.basis},
        "energy_j": {"src": series.src("driver"), "support_ms": support,
                     "lag_ms": model.d_ms if model.basis != "unknown" else None,
                     "basis": model.basis},
        "sm_mhz_mean": {"src": series.src("sm_mhz"), "support_ms": support, "lag_ms": None,
                        "basis": "unknown"},
        **{col: {"src": series.src(qty), **point_meta} for col, qty, _e in _POINTS},
    }
    return {"columns": list(INTERVAL_COLUMNS), "column_meta": meta, "rows": rows,
            "driver_model": model.entry(),
            "poll_resolution_ms": None if series.poll_s is None else round(series.poll_s * 1e3, 3)}


def energy_per_launch(energy_j, mean_w, gpu_s, launches, *, baseline_w=None,
                      baseline_src=None) -> dict | None:
    """Energy per launch, labelled two ways (§7.5): ``board``, the board's energy over the span
    over the launches, and ``above_idle``, the mean power minus the idle baseline times the GPU
    time, over the launches; both in mJ. None without launches or energy."""
    if not launches or energy_j is None:
        return None
    out = {"board": round(energy_j / launches * 1e3, 6), "above_idle": None,
           "idle_baseline_w": baseline_w, "baseline_src": baseline_src}
    if baseline_w is not None and mean_w is not None and gpu_s is not None:
        out["above_idle"] = round((mean_w - baseline_w) * gpu_s / launches * 1e3, 6)
    return out


def phase_summary(series: Series, t0: float, t1: float, *, bit_names: Sequence,
                  driver_model: SensorModel | None = None, launches=None, gpu_s=None,
                  baseline_w=None, baseline_src=None, counter=None, counters=None) -> dict:
    """A phase's summary ``S`` of Appendix A.2 over [t0, t1] on the host axis: power and energy
    from the driver buffer, energy per launch and launches per joule when the phase ran
    ``launches`` in ``gpu_s`` of GPU time, the clocks, temperature and P-state at its edges, the
    mean SM clock, and the reason shares with the counter times. ``counter`` is the energy
    counter's word on this phase, ``{"j": float | None, "why": str | None}``, and ``counters``
    the clocks-event counters' (:func:`phase_counters`)."""
    model = _driver_model(series, driver_model)
    notes = []
    span_ms = round((t1 - t0) * 1e3, 3)
    pw = driver_window(series.driver, t0, t1, model=model) if series.driver and t1 > t0 else None
    lag = model.d_ms if model.basis != "unknown" else None
    if pw is None:
        notes.append("no driver power sample covers this phase" if series.driver
                     else "the board gave no driver power samples")
        power = {"mean_w": None, "max_w": None}
        energy_j = None
    else:
        power = {"mean_w": integrated_value(round(pw["mean_w"], 2), src=series.src("driver"),
                                            support_ms=span_ms, n=pw["n"],
                                            cover=round(pw["cover"], 4), lag_ms=lag,
                                            basis=model.basis),
                 "max_w": round(pw["max_w"], 2)}
        energy_j = pw["energy_j"]
        if pw["cover"] < LOW_COVER:
            notes.append(f"the driver samples cover {pw['cover']:.0%} of this phase")
        if pw["lost"]:
            notes.append("the driver lost samples in this phase (a spacing over "
                         f"{LOST_SPACING_S * 1e3:g} ms)")
    counter = dict(counter or {})
    energy = {"j": None if pw is None else integrated_value(
                  round(energy_j, 6), src=series.src("driver"), support_ms=span_ms, n=pw["n"],
                  cover=round(pw["cover"], 4), lag_ms=lag, basis=model.basis),
              "counter_j": counter.get("j"), "counter_why": counter.get("why")}
    out = {"power": power, "energy": energy}
    mean_w = None if pw is None else pw["mean_w"]
    if launches:
        epl = energy_per_launch(energy_j, mean_w, gpu_s, launches, baseline_w=baseline_w,
                                baseline_src=baseline_src)
        out["energy_per_launch_mj"] = epl
        out["perf_per_watt"] = {"launches_per_j": None if not energy_j
                                else round(launches / energy_j, 6)}
    out["sm_mhz"] = {"start": reading_at(series, "sm_mhz", t0),
                     "end": reading_at(series, "sm_mhz", t1),
                     "mean": time_weighted_mean(series, "sm_mhz", t0, t1)}
    out["mem_mhz"] = {"start": reading_at(series, "mem_mhz", t0),
                      "end": reading_at(series, "mem_mhz", t1)}
    out["temp_c"] = {"start": reading_at(series, "temp_c", t0),
                     "end": reading_at(series, "temp_c", t1)}
    out["pstate"] = {"start": reading_at(series, "pstate", t0)}
    shares = reason_shares(series, t0, t1, bit_names)
    counters = dict(counters or {"ms": None, "window": None,
                                 "why": "no clocks-event counter window was named for this "
                                        "phase"})
    out["throttle"] = {"shares": shares["shares"], "polls": shares["polls"],
                       "resolution_ms": None if series.poll_s is None
                       else round(series.poll_s * 1e3, 3),
                       "counters_ms": counters.get("ms"), "counters_why": counters.get("why"),
                       "counters_window": counters.get("window")}
    out["notes"] = notes
    return out


def counter_window(series: Series, a: str, b: str) -> dict | None:
    """The clocks-event counters between the reads at the edges labelled ``a`` and ``b`` ->
    ``{edges, t0, t1, ms, times_ms}``: each reason's time in ms over the window, whose host-axis
    span is ``t0`` to ``t1`` (``ms`` long); None unless both edges were read. A window is chosen by
    its edges' labels, never by time, because a read lands some milliseconds after the edge that
    asked for it (an NVML field read takes 2-11 ms)."""
    rows = {}
    for c in series.counters:
        rows.setdefault(c.get("edge"), c)
    if a not in rows or b not in rows:
        return None
    ra, rb = rows[a], rows[b]
    x, y = ra["counters"], rb["counters"]
    times = {}
    for name in sorted(set(x) & set(y)):
        p, q = _num(x[name]), _num(y[name])
        if p is not None and q is not None and q >= p:
            times[name] = round((q - p) / 1e6, 3)
    return {"edges": [a, b], "t0": _r(ra["t"]), "t1": _r(rb["t"]),
            "ms": round((rb["t"] - ra["t"]) * 1e3, 3), "times_ms": times}


def phase_counters(series: Series, a: str, b: str, *, shared_by: str | None = None,
                   report_window: bool = True) -> dict:
    """A phase's clocks-event counter word for :func:`phase_summary`: the window between the
    edge reads ``a`` and ``b`` -> ``{ms, why, window}``. ``ms`` is the phase's own times only
    when the window is this phase's alone; ``shared_by`` names the phases a shared window spans,
    and then ``ms`` is None, because the split between them is unknown.
    ``report_window`` False leaves the window to the phase that reports it, so a
    shared window is reported once."""
    w = counter_window(series, a, b)
    if w is None:
        return {"ms": None, "window": None,
                "why": f"the clocks-event counters were not read at both {a} and {b}"}
    if shared_by is None:
        return {"ms": w["times_ms"], "why": None, "window": w}
    return {"ms": None, "window": w if report_window else None,
            "why": f"the clocks-event counter window from {a} to {b} spans {shared_by}, so this "
                   "phase's own share is unknown"
                   + ("" if report_window else "; the window is reported once, with the phase "
                                                 "it ends in")}


# ── the intervals' timing (§8.1, §13.5) ──────────────────────────────


def _quantile(xs: Sequence, q: float) -> float:
    s = sorted(xs)
    pos = (len(s) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def interval_spread(per_launch_us: Sequence) -> dict | None:
    """The intervals' time per launch: median, quartiles, minimum, maximum and the coefficient of
    variation (sample standard deviation over the mean, 0.0 for one interval). These describe a
    spread within one run; the intervals are not independent samples (§8.2). None when no
    interval is a finite number. For float intervals, None also when the arithmetic passes the
    float range: a sum, a squared deviation, a quartile or the coefficient of variation past it
    gives no spread."""
    xs = [float(x) for x in per_launch_us if _num(x) is not None]
    if not xs:
        return None
    mean = sum(xs) / len(xs)
    # d * d goes to inf past the float range where d ** 2 raises OverflowError. A sum or a
    # quartile that passes the range takes a deviation with it, so the check on sd covers all
    # three; sd over a mean near zero can still pass it, so the cv is checked too.
    sd = (math.sqrt(sum((x - mean) * (x - mean) for x in xs) / (len(xs) - 1))
          if len(xs) > 1 else 0.0)
    cv = sd / mean if mean else None
    if not math.isfinite(sd) or (cv is not None and not math.isfinite(cv)):
        return None
    return {"median": round(_quantile(xs, 0.5), 6), "q1": round(_quantile(xs, 0.25), 6),
            "q3": round(_quantile(xs, 0.75), 6), "min": round(min(xs), 6),
            "max": round(max(xs), 6), "cv": round(cv, 6) if cv is not None else None,
            "n": len(xs)}


def settled_from(values: Sequence, tolerance: float) -> int | None:
    """The first index from which every later value lies within ``tolerance`` (a fraction) of the
    mean of the last quarter (§13.5), or None when that is unknown: no values, a missing value in
    the last quarter (the sustained level itself is unknown), or a missing value the walk back
    from the end reaches before a value outside the tolerance (whether it was inside is
    unknown). A missing interval is never evidence of settling."""
    xs = [None if _num(v) is None else float(v) for v in values]
    if not xs:
        return None
    tail = xs[-max(1, math.ceil(len(xs) / 4)):]
    if any(x is None for x in tail):
        return None
    ref = sum(tail) / len(tail)
    first = len(xs)
    for i in range(len(xs) - 1, -1, -1):
        x = xs[i]
        if x is None:
            return None
        if abs(x - ref) > abs(ref) * tolerance:
            break
        first = i
    return first if first < len(xs) else None


def initial_sustained(per_launch_us: Sequence) -> dict | None:
    """Initial against sustained (§8.1): the first interval's time per launch, the last
    interval's, the mean of the last quarter of the intervals (the sustained level), and the
    sustained level's change from the first interval in percent."""
    xs = [float(x) for x in per_launch_us if _num(x) is not None]
    if not xs:
        return None
    tail = xs[-max(1, math.ceil(len(xs) / 4)):]
    sustained = sum(tail) / len(tail)
    first = xs[0]
    return {"first_interval_us": round(first, 6), "last_interval_us": round(xs[-1], 6),
            "last_quarter_us": round(sustained, 6),
            "sustained_change_pct": round((sustained - first) / first * 100.0, 4)
            if first else None}


# ── the pre phase's settle rule (§13.5) ──────────────────────────────


def power_slope(points: Sequence) -> float | None:
    """The least-squares slope of ``(t, watts)`` in W/s, or None with fewer than two times."""
    pts = [(float(t), float(w)) for t, w in points]
    if len(pts) < 2:
        return None
    mt = sum(t for t, _ in pts) / len(pts)
    mw = sum(w for _, w in pts) / len(pts)
    den = sum((t - mt) ** 2 for t, _ in pts)
    if den <= 0:
        return None
    return sum((t - mt) * (w - mw) for t, w in pts) / den


def settle_rule() -> dict:
    """The settle rule a result was judged by, for its pre phase's settle record: its name
    (:data:`SETTLE_RULE`) and its constants (:data:`SETTLE`). A reader groups runs by it and never
    pools two rules' settle flags."""
    return {"name": SETTLE_RULE, "constants": dict(SETTLE)}


def _driver_time_weighted(samples: Sequence, t0: float, t1: float) -> tuple | None:
    """The driver samples' time-weighted mean power over [t0, t1] -> ``(mean_w, n, cover)``, or
    None when no sample overlaps the span. Each sample ``(t, watts)`` is placed on the stretch
    since the sample before it, so its window ends at its stamp, as §7.4 places a sample, and the
    window is the sample's own spacing (the first sample's is the nominal period). That weights a
    sample by the time it stands for in either of the board's cadences: 20 ms while the GPU is
    active and about 1 s once it has idled. ``n`` counts the samples whose windows overlap the
    span, and ``cover`` is the share of the span those windows cover."""
    if not t1 > t0:
        return None
    acc = covered = 0.0
    n = 0
    prev = None
    for t, watts in sorted((float(t), float(w)) for t, w in samples):
        lo = t - DRIVER_PERIOD_S if prev is None else prev
        prev = t
        a, b = max(lo, t0), min(t, t1)
        if b > a:
            acc += (b - a) * watts
            covered += b - a
            n += 1
    if not n:
        return None
    return acc / covered, n, covered / (t1 - t0)


def baseline_from(series: Series, t0: float, t1: float) -> dict | None:
    """The board's idle baseline from [t0, t1], a span with no GPU work (§13.5 as amended for
    M5): the driver samples' power, time-weighted (:func:`_driver_time_weighted`), because a take
    spans both of the board's sample cadences and a plain mean gives the one idle-cadence sample
    the weight of one 20 ms sample; and the mean of the temperature reads in the span.
    ``{power_w, n, cover, temp_c, temp_n, t0, t1}``, or None without a driver sample in the
    span."""
    got = _driver_time_weighted(series.driver, t0, t1)
    if got is None:
        return None
    mean_w, n, cover = got
    temps = [float(r["temp_c"]) for r in series.polled
             if r.get("temp_c") is not None and t0 <= _mid(r) <= t1]
    return {"power_w": round(mean_w, 3), "n": n, "cover": round(cover, 4),
            "temp_c": round(sum(temps) / len(temps), 3) if temps else None,
            "temp_n": len(temps), "t0": _r(t0), "t1": _r(t1)}


def settle_check(series: Series, t_end: float, baseline: Mapping | None, *,
                 since: float | None = None, now: float | None = None) -> dict:
    """Whether the pre phase settled, by the rule of :data:`SETTLE_RULE` (§13.5 as amended for
    M5), judged at ``now`` (default ``t_end``).

    Power is judged over the window ending at ``t_end``, the newest drained driver sample. In the
    active cadence (the newest sample spacing at most ``idle_cadence_s``) the last 300 ms hold at
    least 12 samples, their mean lies within max(10 W, 10 % of the baseline) of the baseline,
    and their least-squares slope is under 20 W/s in magnitude. In the idle cadence the newest
    two samples, at least 300 ms apart, meet the same band, and the slope between them is under
    20 W/s. The temperature has settled when the newest four temperature reads stamped from
    ``since`` (pre's start) to ``now`` span at most 1 C. Its distance from the baseline is no
    criterion: it is reported as ``temp_excess_c``, the newest read less the baseline's
    temperature, and an excess over 3 C labels the run ``warm``, which does not make it
    unsettled.

    -> ``{settled, cadence, cadence_ms, band, mean_w, slope_w_per_s, n, temp_c, temp_reads,
    temp_span_c, temp_excess_c, warm, distance, why, rule}``. ``settled`` is True when power and
    temperature both hold, and False when the power fails or the temperature is still moving,
    even when the other can't be judged. It is None, with the reason, when nothing that can be
    judged fails: no baseline, too few driver samples (or, in the idle cadence, the newest two
    under 300 ms apart), or fewer than four temperature reads while the power holds. In the idle
    cadence each of the two samples must lie in the band. Freshness is the caller's to judge,
    because only the caller knows the present time (``kernelbox._session_phased._settle_now``)."""
    now = t_end if now is None else now
    drv = sorted((float(t), float(w)) for t, w in series.driver if t <= t_end)
    cadence = max(drv[-1][0] - drv[-2][0], DRIVER_PERIOD_S) if len(drv) >= 2 else None
    idle = cadence is not None and cadence > SETTLE["idle_cadence_s"] + TIME_TOL_S
    pts = drv[-2:] if idle else [(t, w) for t, w in drv if t >= t_end - SETTLE["window_s"]]
    reads = sorted((_mid(r), float(r["temp_c"])) for r in series.polled
                   if _num(r.get("temp_c")) is not None and _mid(r) <= now
                   and (since is None or _mid(r) >= since))
    k = int(SETTLE["temp_reads"])
    newest = [v for _t, v in reads[-k:]]
    temp = newest[-1] if newest else None
    span = max(newest) - min(newest) if newest else None
    mean_w = sum(w for _t, w in pts) / len(pts) if pts else None
    slope = power_slope(pts)
    out = {"settled": None,
           "cadence": None if cadence is None else ("idle" if idle else "active"),
           "cadence_ms": _r(None if cadence is None else cadence * 1e3, 3),
           "band": None, "mean_w": _r(mean_w, 3), "slope_w_per_s": _r(slope, 3),
           "n": len(pts), "temp_c": temp, "temp_reads": newest, "temp_span_c": _r(span, 3),
           "temp_excess_c": None, "warm": None, "distance": {}, "why": None,
           "rule": settle_rule()}
    if not baseline or _num(baseline.get("power_w")) is None:
        out["why"] = "no idle baseline to settle against"
        return out
    base = float(baseline["power_w"])
    half = max(SETTLE["power_w"], SETTLE["power_frac"] * base)
    out["band"] = {"power_w": [round(base - half, 3), round(base + half, 3)]}
    btemp = _num(baseline.get("temp_c"))
    if temp is not None and btemp is not None:
        out["temp_excess_c"] = round(temp - float(btemp), 3)
        out["warm"] = temp - float(btemp) > SETTLE["temp_c"]
    else:
        out["warm_why"] = ("no temperature read in pre" if temp is None
                           else "the idle baseline has no temperature")
    # power: None when it cannot be judged, else whether it holds
    power, power_why = None, None
    if idle and pts[-1][0] - pts[0][0] < SETTLE["window_s"] - TIME_TOL_S:
        power_why = (f"the board updates its power reading every {cadence * 1e3:.0f} ms now (its "
                     f"idle cadence), and its newest two driver samples are "
                     f"{(pts[-1][0] - pts[0][0]) * 1e3:.0f} ms apart, under the "
                     f"{SETTLE['window_s'] * 1e3:g} ms the rule needs")
    elif not idle and len(pts) < SETTLE["min_samples"]:
        power_why = (f"{len(pts)} driver samples in the last {SETTLE['window_s'] * 1e3:g} ms, "
                     f"under the {SETTLE['min_samples']} the rule needs")
    else:
        fails = []
        if idle:
            # in the idle cadence each of the newest two samples meets the band, not only their
            # mean: 112 and 96 W would pass a band of [90, 110] W on the mean
            far = max(abs(w - base) for _t, w in pts)
            if far > half:
                out["distance"]["power_w"] = round(far - half, 3)
                fails.append(f"power samples {', '.join(f'{w:.1f}' for _t, w in pts)} W are not "
                             f"all inside {out['band']['power_w']}")
        elif abs(mean_w - base) > half:
            out["distance"]["power_w"] = round(abs(mean_w - base) - half, 3)
            fails.append(f"mean power {mean_w:.1f} W is outside {out['band']['power_w']}")
        if slope is not None and abs(slope) >= SETTLE["slope_w_per_s"]:
            out["distance"]["slope_w_per_s"] = round(abs(slope) - SETTLE["slope_w_per_s"], 3)
            fails.append(f"power slope {slope:.1f} W/s is not under "
                         f"{SETTLE['slope_w_per_s']:g}")
        power, power_why = not fails, "; ".join(fails) or None
    # temperature: None with fewer than four reads in pre, else whether it stopped moving
    still = None
    if len(newest) < k:
        temp_why = ("no temperature read in pre so far" if not newest else
                    f"{len(newest)} temperature reads in pre so far, under the {k} the rule "
                    "needs")
    elif span > SETTLE["temp_span_c"]:
        still = False
        out["distance"]["temp_span_c"] = round(span - SETTLE["temp_span_c"], 3)
        temp_why = (f"the temperature is still moving: its newest {k} reads "
                    f"({', '.join(f'{v:g}' for v in newest)} C) span {span:g} C, over the "
                    f"{SETTLE['temp_span_c']:g} C the rule allows")
    else:
        still, temp_why = True, None
    if power is False or still is False:
        # a window that fails either is unsettled, even when the other can't be judged, so a
        # still-moving temperature is never hidden behind too few power samples
        out["settled"] = False
    elif power is None:
        out["settled"] = None                   # nothing judges the power, so unknown
    else:
        out["settled"] = still                  # None until four reads are in
    out["why"] = "; ".join(w for w in (power_why, temp_why) if w) or None
    return out


# ── %globaltimer against the host clock (§7.2) ───────────────────────


#: a bracketed read whose bracket is wider than this many times the median bracket is left out
#: of the clock fit: its midpoint may sit anywhere in it, and one such read (a lazy module load
#: inside a marker) pulls the line
WIDE_BRACKET = 4.0


def fit_clock(reads: Sequence) -> dict | None:
    """Fit host time to a GPU clock from bracketed reads ``(host_lo_ns, host_hi_ns, gpu_ns)``:
    each GPU value was read at a host time inside its bracket, taken as the bracket's midpoint.
    ``{offset_ns, drift_ppm, residual_us, max_residual_us, reads, dropped, bracket_us, gpu0_ns,
    host0_ns, slope}``: host = host0 + slope * (gpu - gpu0); ``offset_ns`` is host minus GPU at
    the first read kept. A read whose bracket passes WIDE_BRACKET times the median is dropped
    (counted in ``dropped``). None with fewer than two reads or no
    spread in GPU time."""
    pts = [((int(lo) + int(hi)) / 2.0, int(gt), int(hi) - int(lo))
           for lo, hi, gt in reads if hi >= lo and gt]
    if len(pts) < 2:
        return None
    all_widths = sorted(w for _h, _g, w in pts)
    limit = WIDE_BRACKET * max(all_widths[len(all_widths) // 2], 1)
    kept = [p for p in pts if p[2] <= limit]
    dropped = len(pts) - len(kept)
    if len(kept) >= 2:
        pts = kept
    else:
        dropped = 0
    g0, h0 = pts[0][1], pts[0][0]
    xs = [g - g0 for _h, g, _w in pts]
    ys = [h - h0 for h, _g, _w in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    icpt = my - slope * mx
    res = [y - (icpt + slope * x) for x, y in zip(xs, ys)]
    widths = sorted(w for _h, _g, w in pts)
    return {"offset_ns": round(h0 + icpt - g0), "drift_ppm": round((slope - 1.0) * 1e6, 4),
            "residual_us": round(math.sqrt(sum(r * r for r in res) / len(res)) / 1e3, 4),
            "max_residual_us": round(max(abs(r) for r in res) / 1e3, 4), "reads": len(pts),
            "dropped": dropped,
            "bracket_us": {"p50": round(_quantile(widths, 0.5) / 1e3, 4),
                           "p90": round(_quantile(widths, 0.9) / 1e3, 4)},
            "gpu0_ns": g0, "host0_ns": round(h0 + icpt), "slope": slope}


def map_clock(fit: Mapping, gpu_ns) -> float:
    """A GPU clock value as host nanoseconds through :func:`fit_clock`'s fit."""
    return float(fit["host0_ns"]) + float(fit["slope"]) * (float(gpu_ns) - float(fit["gpu0_ns"]))
