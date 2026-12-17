"""Phased timing statistics, boundary clock mapping, and result block assembly."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

from ._worker_proto import PhasedReplyError

#: a %globaltimer fit whose slope is further than this from the host clock's is rejected.
GT_DRIFT_MAX_PPM = 100.0
#: a fit whose hidden-step bound passes this share of an interval is flagged clock_fit_unverified
GT_STEP_BOUND_SHARE = 0.10
TRAILING_SPACING_US = 50.0
# the reasons a phased result keeps quiet about, as the unphased power block does
_QUIET = ("gpu_idle", "applications_clocks", "display_clocks")


def _facade(name, default):
    mod = sys.modules.get("kernelbox._session_phased")
    return getattr(mod, name, default) if mod is not None else default


class PhasedRefused(ValueError):
    """A phased item the server will not run; the message says why. Nothing was timed."""


def phased_counts(settings, pilot_s, *, spec, trailing_us=TRAILING_SPACING_US) -> dict:
    """N, M and K from the pilot's GPU time per launch (§3, §6.4) -> ``{launches_per_interval,
    intervals, trailing_every, predicted_measured_ms, predicted_total_ms,
    launch_exceeds_interval}``. Raises :class:`PhasedRefused`, naming the pilot's time, when
    the predicted measured phase passes this server's cap on ``measure_ms`` or the predicted
    phases pass its cap on all four."""
    t_ms = float(pilot_s) * 1e3
    if not t_ms > 0:
        raise PhasedRefused(f"the pilot measured {t_ms!r} ms per launch, so no interval can be "
                            "sized from it")
    interval, measure = settings["interval_ms"], settings["measure_ms"]
    exceeds = False
    slack = 0.0
    if interval > 0:
        n = max(1, math.ceil(interval / t_ms))
        exceeds = t_ms > interval
        achieved = n * t_ms
        m = max(1, math.floor(measure / achieved + 0.5))
        if measure / achieved >= 0.5:
            # rounding to the nearest interval adds at most half of one, which the caps allow
            slack = achieved / 2.0
    else:
        m, n = 1, max(1, math.floor(measure / t_ms))
    predicted = m * n * t_ms
    keys, limits = spec["keys"], spec["limits"]
    cap = keys["measure_ms"]["max"]
    if predicted > cap + slack:
        raise PhasedRefused(
            f"the pilot measured {t_ms * 1e3:.3f} us per launch, so the measured phase would "
            f"last {predicted:.1f} ms ({m} x {n} launches), over this server's cap of {cap} ms "
            "on measure_ms: nothing was timed")
    total = settings["pre_ms"] + settings["idle_ms"] + predicted + settings["post_ms"]
    total_cap = limits.get("max_total_ms")
    if total_cap is not None and total > total_cap + slack:
        raise PhasedRefused(
            f"the pilot measured {t_ms * 1e3:.3f} us per launch, so the phases would last "
            f"{total:.1f} ms (pre + idle + the {predicted:.1f} ms measured phase + post), over "
            f"this server's cap of {total_cap} ms: nothing was timed")
    k = max(1, round(float(trailing_us) / (t_ms * 1e3)))
    return {"launches_per_interval": n, "intervals": m, "trailing_every": k,
            "predicted_measured_ms": round(predicted, 6), "predicted_total_ms": round(total, 6),
            "launch_exceeds_interval": exceeds}


def _quantile(xs, q):
    s = sorted(xs)
    pos = (len(s) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def usable_fit(fit) -> tuple:
    """``(fit, why)``: the %globaltimer fit, or None with the reason it is rejected (a drift past
    GT_DRIFT_MAX_PPM, the sign of a step between the marker clusters)."""
    max_ppm = _facade("GT_DRIFT_MAX_PPM", GT_DRIFT_MAX_PPM)
    if fit is None or abs(float(fit["drift_ppm"])) <= max_ppm:
        return fit, None
    return None, (f"the globaltimer fit's drift of {fit['drift_ppm']:g} ppm is past the "
                  f"{max_ppm:g} ppm two disciplined clocks can differ by, which a step "
                  "of %globaltimer between the opening and closing markers would give, so times "
                  "are placed from host times")


def gt_step_bound_us(markers_open, markers_close) -> float | None:
    """The largest step of %globaltimer between the opening and closing marker clusters that the
    drift limit lets through: GT_DRIFT_MAX_PPM times the span between the clusters, in us."""
    if not markers_open or not markers_close:
        return None
    last_open = max((m["launch_before_ns"] + m["sync_after_ns"]) / 2 for m in markers_open)
    first_close = min((m["launch_before_ns"] + m["sync_after_ns"]) / 2 for m in markers_close)
    if first_close <= last_open:
        return None
    max_ppm = _facade("GT_DRIFT_MAX_PPM", GT_DRIFT_MAX_PPM)
    return round(max_ppm * 1e-6 * (first_close - last_open) / 1e3, 3)


def event_timer(device_name=None, gpu_type=None) -> dict:
    """The CUDA event timer's completion tick on this GPU (us), from the GPU catalog's measured
    ``event_timer.isolated_launch_quantum_us`` -> ``{tick_us, visible_us, chain_divides_tick,
    src}``, with ``tick_us`` None and the reason when the catalog has none."""
    who = device_name or gpu_type or "this GPU"
    try:
        from kerneltools.gpu_catalog import device_facts
        facts = device_facts(device_name=device_name, gpu_type=gpu_type) or {}
    except Exception as exc:                            # noqa: BLE001 — advisory
        return {"tick_us": None, "visible_us": None, "chain_divides_tick": None,
                "src": f"the GPU catalog could not be read ({type(exc).__name__}: {exc})"[:200]}
    t = facts.get("event_timer") or {}
    v = (t.get("value") or {}) if isinstance(t, dict) else {}

    def num(x):
        ok = isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0
        return float(x) if ok else None
    tick, visible = num(v.get("isolated_launch_quantum_us")), num(v.get("resolution_us"))
    divides = v.get("chain_divides_tick")
    divides = divides if isinstance(divides, bool) else None
    if tick is None:
        return {"tick_us": None, "visible_us": visible, "chain_divides_tick": divides,
                "src": f"the GPU catalog has no measured event completion tick "
                       f"(event_timer.isolated_launch_quantum_us) for {who}"}
    return {"tick_us": tick, "visible_us": visible, "chain_divides_tick": divides,
            "src": f"the event completion tick, the GPU catalog's measured "
                   f"event_timer.isolated_launch_quantum_us for {who}, plus the float32 step of "
                   "cuEventElapsedTime's milliseconds at each interval's length; the catalog: "
                   + str(t.get("source") or "no source given")[:200]}


def globaltimer_step(device_name=None, gpu_type=None) -> dict:
    """The %globaltimer step for this GPU, from the GPU catalog's measured
    ``globaltimer_step_ns`` (M5b) -> ``{step_us, src}``."""
    who = device_name or gpu_type or "this GPU"
    try:
        from kerneltools.gpu_catalog import device_facts
        facts = device_facts(device_name=device_name, gpu_type=gpu_type) or {}
    except Exception as exc:                            # noqa: BLE001 — advisory
        return {"step_us": None,
                "src": f"the GPU catalog could not be read ({type(exc).__name__}: {exc})"[:200]}
    f = facts.get("globaltimer_step_ns") or {}
    v = f.get("value") if isinstance(f, dict) else None
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not v > 0:
        return {"step_us": None,
                "src": f"the GPU catalog has no measured %globaltimer step (globaltimer_step_ns) "
                       f"for {who}"}
    return {"step_us": round(float(v) / 1e3, 6),
            "src": f"the %globaltimer step, the GPU catalog's measured globaltimer_step_ns for "
                   f"{who}; a side marker's latency jitter is not in it; the catalog: "
                   + str(f.get("source") or "no source given")[:200]}


def float_step_us(ms) -> float:
    """The step of a 32-bit float holding ``ms`` milliseconds, in us."""
    ms = float(ms)
    if not ms > 0:
        return 0.0
    return math.ldexp(1.0, math.frexp(ms)[1] - 24) * 1e3


def interval_resolution_us(tick_us, gpu_ms):
    """An interval's timing resolution (§6.4): the event completion tick plus the float step of
    its elapsed time, or None without a tick."""
    if tick_us is None or gpu_ms is None:
        return None
    return round(float(tick_us) + float_step_us(gpu_ms), 6)


def start_event_time(final, fit, *, idle_record=None, no_fit_why=None) -> dict:
    """Where the start event (boundary 0) ran on the host's monotonic clock, as measured ->
    ``{ns, half_us, mode, basis}``."""
    from kerneltools.phased_stats import map_clock
    b = final["boundaries"]
    rec = final.get("start_record") or {}
    rs = b[0].get("issued_ns") if b else None
    re_ = rec.get("end_ns")
    bracket = (rs, re_) if rs is not None and re_ and re_ >= rs else None
    idle = bool(final.get("idle", idle_record is not None))
    idle_end = None
    if idle and fit is not None and idle_record and idle_record.get("ok") \
            and idle_record.get("end_ns"):
        idle_end = map_clock(fit, int(idle_record["end_ns"]))
    pending = rec.get("idle_pending")
    if idle and idle_end is not None and bracket is None:
        return {"ns": idle_end, "half_us": None, "mode": "idle_end",
                "basis": "globaltimer fit, anchored at the idle kernel's end, which the start "
                         "event follows in the stream (the start event's record has no bracket)"}
    if idle and idle_end is not None:
        lo, hi = max(idle_end, bracket[0]), max(idle_end, bracket[1])
        if hi - lo <= 0.0:
            return {"ns": idle_end, "half_us": 0.0, "mode": "idle_end",
                    "basis": "globaltimer fit, anchored at the idle kernel's end, which the "
                             "start event followed in the stream (the kernel was still running "
                             "when the start event's record call returned)"}
        return {"ns": (lo + hi) / 2.0, "half_us": round((hi - lo) / 2e3, 3), "mode": "record",
                "basis": "the start event's record bracket: the idle kernel had ended before "
                         "that record call returned (it was "
                         + ("still running" if pending else "finished")
                         + " at the query before it), so the start event ran as it reached the "
                         "GPU, inside the call; boundaries follow by event time, scaled by the "
                         "globaltimer fit's drift"}
    if bracket is not None and (not idle or pending is False):
        scale = (" scaled by the globaltimer fit's drift" if fit is not None
                 else ", with no drift correction (" + (no_fit_why or "no calibration markers")
                 + ")")
        return {"ns": (bracket[0] + bracket[1]) / 2.0,
                "half_us": round((bracket[1] - bracket[0]) / 2e3, 3), "mode": "record",
                "basis": "the start event's record bracket (" + (
                    "the idle kernel had finished at the query before it"
                    if idle else "no idle kernel, so it ran as it reached the GPU")
                + "), plus event times" + scale}
    if final.get("anchor_issued_ns") and b and b[0].get("anchor_ms") is not None:
        slope = float(fit["slope"]) if fit is not None else 1.0
        return {"ns": int(final["anchor_issued_ns"]) + float(b[0]["anchor_ms"]) * 1e6 * slope,
                "half_us": None, "mode": "anchor",
                "basis": "the anchor event's host record time (recorded on an idle GPU, so it "
                         "completed within microseconds), plus event times"
                         + (" scaled by the globaltimer fit's drift" if fit is not None
                            else ", with no drift correction ("
                            + (no_fit_why or "no calibration markers") + ")")}
    return {"ns": None, "half_us": None, "mode": None,
            "basis": "host poll times: the worker's first sight of each completed event, late "
                     "by up to its poll spacing"}


def side_marker_times(final) -> list:
    """Each boundary's side-marker %globaltimer (ns), from a FINAL with side markers."""
    side = final.get("side") or []
    b = final["boundaries"]
    if len(side) != len(b):
        raise PhasedReplyError(f"PHASED FINAL has {len(side)} side markers for {len(b)} "
                               "boundaries")
    gts = [int(m["globaltimer_ns"]) for m in side]
    for k, g in enumerate(gts):
        if not g:
            raise PhasedReplyError(f"boundary {k}'s side marker wrote no %globaltimer, so its "
                                   "intervals cannot be timed")
        if k and g < gts[k - 1]:
            raise PhasedReplyError(f"boundary {k}'s side marker read {g} ns, before boundary "
                                   f"{k - 1}'s {gts[k - 1]} ns, on one in-order stream")
    return gts


def _late_markers(final) -> list:
    """The boundaries whose side marker may have run late."""
    return [k for k, m in enumerate(final.get("side") or [])
            if m.get("late") and (k or final.get("idle"))]


def phased_intervals(final, fit, origin_s, *, idle_record=None, no_fit_why=None,
                     tick_us=None, step_us=None) -> tuple:
    """The measured phase's intervals on the host axis (s after the start of setup) ->
    ``(intervals, basis, edges)``."""
    if final.get("boundary") == "side_marker":
        return _side_intervals(final, fit, origin_s, idle_record=idle_record,
                               no_fit_why=no_fit_why, step_us=step_us)
    b = final["boundaries"]
    st = start_event_time(final, fit, idle_record=idle_record, no_fit_why=no_fit_why)
    basis = st["basis"]
    if st["half_us"]:
        basis += f" (+-{st['half_us']:g} us)"
    slope = float(fit["slope"]) if fit is not None else 1.0
    b0 = b[0].get("anchor_ms") if b else None

    def at(j):
        bj = b[j]
        if st["ns"] is not None and bj.get("anchor_ms") is not None and b0 is not None:
            return (st["ns"] + (float(bj["anchor_ms"]) - float(b0)) * 1e6 * slope) / 1e9 \
                - origin_s
        return int(bj["seen_ns"]) / 1e9 - origin_s
    edges = {j: at(j) for j in range(len(b))}
    n = final["launches_per_interval"]
    intervals = [{"i": j - 1, "launches": n, "gpu_ms": float(b[j]["interval_ms"]),
                  "t0": edges[j - 1], "t1": edges[j],
                  "resolution_us": interval_resolution_us(tick_us, b[j]["interval_ms"])}
                 for j in range(1, len(b))]
    return intervals, basis, edges


def _side_intervals(final, fit, origin_s, *, idle_record=None, no_fit_why=None,
                    step_us=None) -> tuple:
    """:func:`phased_intervals` under side markers."""
    from kerneltools.phased_stats import map_clock
    b = final["boundaries"]
    gts = side_marker_times(final)
    late = set(_late_markers(final))
    behind = ("a marker runs a short latency after its boundary passes "
              "(measured.side_markers.latency_us), so each edge is late by about that much, and "
              "the durations, their differences, are not")
    if fit is not None:
        edges = {j: map_clock(fit, gts[j]) / 1e9 - origin_s for j in range(len(b))}
        basis = ("globaltimer fit: each boundary at its side-stream marker's %globaltimer, mapped "
                 "through the fit; " + behind)
    else:
        st = start_event_time(final, None, idle_record=idle_record, no_fit_why=no_fit_why)
        if st["mode"] == "record":
            base_ns = st["ns"]
            basis = (f"boundary 0 where the start event ran, the middle of its record bracket "
                     f"(+-{st['half_us']:g} us; "
                     + ("the idle kernel had finished at the query before it"
                        if final.get("idle") else
                        "no idle kernel, so it ran as it reached the GPU") + ")")
        else:
            base_ns = int(b[0]["seen_ns"])
            basis = ("boundary 0 at the host poll time of the start event's completion, late by "
                     "up to the poll spacing")
        basis += (", then each boundary by its side marker's %globaltimer since marker 0, with no "
                  "drift correction (" + (no_fit_why or "no calibration markers") + "); " + behind)
        edges = {j: (base_ns + (gts[j] - gts[0])) / 1e9 - origin_s for j in range(len(b))}
    n = final["launches_per_interval"]
    intervals = []
    for j in range(1, len(b)):
        iv = {"i": j - 1, "launches": n, "gpu_ms": (gts[j] - gts[j - 1]) / 1e6,
              "t0": edges[j - 1], "t1": edges[j], "resolution_us": step_us}
        if j - 1 in late or j in late:
            iv["flags"] = ["marker_late"]
        intervals.append(iv)
    return intervals, basis, edges


def side_marker_block(final, idle_record, step) -> dict | None:
    """``measured.side_markers``: what the side-marker boundary timer shows, or None."""
    if final.get("boundary") != "side_marker":
        return None
    gts = side_marker_times(final)
    side = final["side"]
    rec = idle_record or {}
    latency, why = None, None
    if not final.get("idle"):
        why = ("no idle kernel: the start event completed on an idle GPU, so marker 0 has no "
               "end of GPU work to be measured from")
    elif not rec.get("ok") or not rec.get("end_ns"):
        why = "the idle kernel's record was refused" + (f" ({rec['why']})" if rec.get("why")
                                                       else "")
    elif final.get("start_gap"):
        why = "a start gap: the idle kernel ended before the first launch was queued"
    elif not (final.get("start_record") or {}).get("idle_pending"):
        why = "the idle kernel had ended before the start event was recorded"
    elif side[0].get("late"):
        why = "the start event had completed before marker 0 was issued"
    else:
        latency = round((gts[0] - int(rec["end_ns"])) / 1e3, 3)
    late = _late_markers(final)
    return {
        "resolution_us": step["step_us"], "resolution_src": step["src"],
        "latency_us": latency,
        "latency_basis": ("marker 0's %globaltimer less the idle kernel's own last end, from its "
                          "record: the start event's completion behind the idle kernel, the side "
                          "stream's wait and the marker's launch") if latency is not None
        else None,
        "latency_why": why,
        "boundary_0": ("issued right after the first launch call, behind the running idle "
                       "kernel, so unless it is late it runs as the start event completes at "
                       "that kernel's end" if final.get("idle") else
                       "issued right after the start event's record, on an idle GPU and before "
                       "the first launch call: it runs a launch latency after the start event "
                       "completed, and interval 0 holds the lead-in from there"),
        "late": late,
        "late_why": ("their boundary event had already completed when the marker was issued, so "
                     "the marker marks when it was issued, not when the boundary passed, and the "
                     "intervals next to it carry the flag marker_late") if late else None,
        "gt_span_ns": gts[-1] - gts[0],
        "globaltimer_ns": gts}


def phased_classic(intervals, *, launches_total, gpu_ms_total, resolution_src=None,
                   chain_divides_tick=None, kind="cuda-events") -> dict:
    """The classic statistics of a phased item (§8.2)."""
    from ._bench_format import _format_bench_result
    res = [iv["resolution_us"] for iv in intervals if iv.get("resolution_us") is not None]
    resolution_us = max(res) if res else None
    per = [iv["gpu_ms"] / iv["launches"] for iv in intervals if iv["launches"]]
    out = _format_bench_result(list(per), label="Phased intervals: ")
    mean = gpu_ms_total / launches_total
    out.update({"mean_ms": mean, "mean_us": mean * 1e3, "iters": 1,
                "variance_ms2": 0.0, "variance_us2": 0.0, "stddev_ms": 0.0, "stddev_us": 0.0,
                "mean_ci95_ms": 0.0, "mean_ci95_us": 0.0,
                "launches_per_sample": int(launches_total),
                "timer": {"kind": kind, "resolution_us": resolution_us,
                          "resolution_src": resolution_src,
                          "per_launch_resolution_us": (
                              resolution_us / intervals[0]["launches"]
                              if resolution_us and intervals and (
                                  chain_divides_tick is not False
                                  or intervals[0]["launches"] == 1)
                              else None)}})
    return out


def _host_s(ns, origin_s):
    return None if ns is None else round(int(ns) / 1e9 - origin_s, 9)


def _idle_end_ns(fit, idle_record):
    """The idle kernel's end on the host's monotonic clock, or None when unavailable."""
    from kerneltools.phased_stats import map_clock
    if fit is None or not idle_record or not idle_record.get("ok") \
            or not idle_record.get("end_ns"):
        return None
    return map_clock(fit, int(idle_record["end_ns"]))


def window_cleared(final, fit, idle_record) -> str | None:
    """Why the worker's window is no possible start gap, or None."""
    pg = final.get("possible_start_gap")
    query = (final.get("start_record") or {}).get("query_ns")
    if not final.get("idle") or not pg or query is None or pg.get("host_ns") != query:
        return None
    idle_end = _idle_end_ns(fit, idle_record)
    if idle_end is None:
        return None
    err = fit_point_err_ns(fit, final) or 0.0
    end = int(pg["host_ns"]) + int(pg["call_ns"])
    if idle_end - err < end:
        return None
    return (f"the idle kernel ended {(idle_end - end) / 1e3:.3f} us after the window, "
            f"+-{err / 1e3:.3f} us (its own %globaltimer record through the fit), so its end "
            "event reached the stream while it still ran")


def fit_point_err_ns(fit, final) -> float | None:
    """How far a single %globaltimer value mapped through ``fit`` may lie from where it ran, ns."""
    from kerneltools.phased_stats import WIDE_BRACKET
    if fit is None:
        return None
    marks = list(final.get("markers_open") or []) + list(final.get("markers_close") or [])
    widths = sorted(int(m["sync_after_ns"]) - int(m["launch_before_ns"]) for m in marks
                    if int(m["sync_after_ns"]) >= int(m["launch_before_ns"]))
    kept = ([w for w in widths if w <= WIDE_BRACKET * max(widths[len(widths) // 2], 1)]
            if widths else [])
    step = gt_step_bound_us(final.get("markers_open"), final.get("markers_close")) or 0.0
    return (float(fit["max_residual_us"]) + step) * 1e3 + (max(kept) / 2.0 if kept else 0.0)


def start_gap_bound_us(final, fit, idle_record, *, no_fit_why=None) -> tuple:
    """``(bound_us, why, min_us)`` of a proven start gap."""
    if not final.get("start_gap"):
        return None, None, None
    b = final["boundaries"]
    ns = final.get("start_gap_bound_ns")
    rs = b[0].get("issued_ns") if b else None
    if ns is None or rs is None:
        return None, "unknown: the worker gave no first launch call's return", None
    idle = bool(final.get("idle", idle_record is not None))
    if idle:
        idle_end = _idle_end_ns(fit, idle_record)
        if idle_end is None:
            rec = idle_record or {}
            if fit is not None:
                why = ("the idle kernel's record was refused"
                       + (f" ({rec['why']})" if rec.get("why") else "")
                       + ", so nothing places its end, where the GPU last had work")
            else:
                why = ("no globaltimer fit places the idle kernel's end, where the GPU last had "
                       "work" + (f" ({no_fit_why})" if no_fit_why else ""))
            return None, "unknown: " + why, None
        err = fit_point_err_ns(fit, final) or 0.0
        earliest, latest = idle_end - err, idle_end + err
        start = ("the idle kernel's end, mapped from its own %globaltimer record through the "
                 f"fit, +-{err / 1e3:.3f} us (the fit's largest residual, half its widest marker "
                 "bracket and the hidden-step bound)")
    else:
        st = start_event_time(final, fit, idle_record=idle_record, no_fit_why=no_fit_why)
        if st["ns"] is None:
            return None, "unknown: " + st["basis"], None
        half = (st["half_us"] or 0.0) * 1e3
        earliest, latest = st["ns"] - half, st["ns"] + half
        start = "where the start event ran (" + st["mode"] + ", the edges of its bracket)"
    q = final.get("start_gap_query_ns")
    low = None if q is None else round(max(0.0, int(q) - latest) / 1e3, 3)
    high = round(max(0.0, int(rs) + int(ns) - earliest) / 1e3, 3)
    if low is not None:
        high = max(high, low)
    return high, (
        "an upper bound on the GPU's dry time, from " + start + " to the first launch call's "
        "return; start_gap_min_us, a lower bound, reaches the query that proved the gap"), low


def _starvation(final, origin_s, *, gap_bound=(None, None, None), window_clear=None) -> dict:
    c = final["counters"]
    k = final["trailing_every"]
    drains = [_host_s(t, origin_s) for t in final["drain_ns"]]
    min_lead = c.get("min_lead")
    shallow = min_lead is not None and min_lead <= k
    pilot_us = (final.get("pilot_ns") or 0) / 1e3
    blind = (shallow and min_lead == k and c.get("max_lead") == k
             and (c.get("lead_checks") or 0) > 1)
    possible = [{"t": _host_s(p["host_ns"], origin_s), "call_us": round(p["call_ns"] / 1e3, 3)}
                for p in final["possible_drains"]]
    idle = bool(final.get("idle"))
    start_dry = idle and bool(final.get("start_gap"))
    pgap = None if window_clear else final.get("possible_start_gap")
    start_maybe = idle and bool(pgap) and not start_dry
    gapped = bool(c.get("drains")) or start_dry
    why = []
    if c.get("possible_drains"):
        why.append(f"{c['possible_drains']} possible drains")
    if start_maybe:
        why.append("a possible start gap behind the idle kernel")
    if shallow and blind:
        why.append(f"the trailing spacing ({k} launches, about {k * pilot_us:.0f} us) exceeds "
                   "the queue's time, so the lead check is blind: every check read exactly K, "
                   "and a long call finds no pending trailing event to prove the GPU busy")
    elif shallow:
        why.append(f"the minimum lead of {min_lead} launches is at most K = {k}: the GPU caught "
                   "up with the newest trailing event, within K launches of running dry")
    possibly = (bool(c.get("possible_drains")) or shallow or start_maybe) and not gapped
    return {"k": k, "query_mode": final["query_mode"],
            "queries": c.get("queries"), "drains": drains, "drain_count": c.get("drains"),
            "long_call_us": round(final["long_call_ns"] / 1e3, 3),
            "possible_drains": possible, "possible_drain_count": c.get("possible_drains"),
            "checks": c.get("lead_checks"), "min_lead": min_lead,
            "min_lead_us": (None if min_lead is None or not pilot_us
                            else round(min_lead * pilot_us, 3)),
            "min_lead_shallow": shallow, "max_lead": c.get("max_lead"), "lead_blind": blind,
            "long_calls_busy": c.get("long_calls_busy"),
            "launch_calls": c.get("launch_calls"),
            "longest_call_us": (None if c.get("longest_call_ns") is None
                                else round(c["longest_call_ns"] / 1e3, 3)),
            "prestart_calls": c.get("prestart_calls"),
            "longest_prestart_call_us": (None if c.get("longest_prestart_call_ns") is None
                                         else round(c["longest_prestart_call_ns"] / 1e3, 3)),
            "trailing_records": c.get("trailing_records"),
            "trailing_skipped": c.get("trailing_skipped"),
            "records": c.get("records"),
            "longest_record_gap_us": (None if c.get("longest_record_gap_ns") is None
                                      else round(c["longest_record_gap_ns"] / 1e3, 3)),
            "parent_longest_record_gap_us": round(
                (final.get("parent") or {}).get("longest_record_gap_ns", 0) / 1e3, 3),
            "gapped": gapped,
            "possibly_gapped": possibly,
            "possibly_gapped_why": why if possibly else [],
            "start_gap": bool(final.get("start_gap")),
            "start_gap_bound_us": gap_bound[0],
            "start_gap_bound_src": gap_bound[1],
            "start_gap_min_us": gap_bound[2] if len(gap_bound) > 2 else None,
            "possible_start_gap": (None if not pgap else {
                "t": _host_s(pgap["host_ns"], origin_s),
                "call_us": round(pgap["call_ns"] / 1e3, 3)}),
            "possible_start_gap_cleared": (None if not window_clear else {
                "t": _host_s(final["possible_start_gap"]["host_ns"], origin_s),
                "call_us": round(final["possible_start_gap"]["call_ns"] / 1e3, 3),
                "why": window_clear}),
            "note": "a sample, not a proof (§6.4): a drain inside a launch call shorter than the "
                    "long-call threshold is not seen"}


def _counter_window(series, a, b):
    """The energy counter's joules between the edges labelled ``a`` and ``b``."""
    rows = {e["edge"]: e for e in series.energy if e.get("mj") is not None}
    if a not in rows or b not in rows:
        return None
    ra, rb = rows[a], rows[b]
    span_ms = ((rb["t"] + rb["t_after"]) - (ra["t"] + ra["t_after"])) / 2 * 1e3
    return {"j": round((rb["mj"] - ra["mj"]) / 1e3, 6), "ms": round(span_ms, 3)}


def _counter_word(window, what):
    """A phase's ``counter`` argument for phase_summary."""
    from .power_sampler import MIN_ENERGY_WINDOW_MS
    if window is None:
        return {"j": None, "why": "the energy counter was not read at both edges"}
    if what is not None:
        return {"j": None, "why": what + f" ({window['j']:g} J over {window['ms']:g} ms)"}
    if window["ms"] < MIN_ENERGY_WINDOW_MS:
        return {"j": None, "why": f"the counter window is {window['ms']:g} ms, under the "
                                  f"{MIN_ENERGY_WINDOW_MS:g} ms its refresh needs"}
    return {"j": window["j"], "why": None}


def _checksum(fps):
    """A short digest of the outputs' fingerprints, or None without them."""
    if fps is None:
        return None
    return hashlib.sha256(json.dumps(fps, default=repr).encode()).hexdigest()[:16]


def _phase(name, t0, t1, summary, **extra) -> dict:
    out = {"name": name, "t0": None if t0 is None else round(t0, 6),
           "t1": None if t1 is None else round(t1, 6)}
    if t0 is not None and t1 is not None:
        out["ms"] = round((t1 - t0) * 1e3, 3)
    out.update(extra)
    out["summary"] = summary
    return out


def _clocks_locked(series, pre, measured) -> dict:
    """Whether the SM clock is locked, inferred (§8.1) from clock and power movement."""
    from kerneltools.phased_stats import SensorModel, driver_window
    sm = [r["sm_mhz"] for r in series.polled if r.get("sm_mhz") is not None]
    if not sm or pre is None or measured is None or not series.driver:
        return {"v": None, "basis": "not judged: no SM clock or power readings"}
    if len(set(sm)) > 1:
        return {"v": False, "basis": "inferred: the SM clock moved during the item"}
    model = SensorModel(w_ms=(series.driver_spacing_s() or 0.02) * 1e3)
    a = driver_window(series.driver, *pre, model=model)
    b = driver_window(series.driver, *measured, model=model)
    if a and b and abs(b["mean_w"] - a["mean_w"]) > 0.2 * max(a["mean_w"], 1.0):
        return {"v": True, "basis": "inferred: the SM clock did not move while the power "
                                    f"changed from {a['mean_w']:.0f} to {b['mean_w']:.0f} W"}
    return {"v": None, "basis": "not judged: the SM clock did not move, and neither did the "
                                "load enough to tell"}


def _phased_block(*, settings, final, series, body, fit, basis, intervals, edges, idle_rec,
                  origin, times, pilot, counts, settle, baseline, loads, sampler, pool_info,
                  edge_overlap=False, raw_fit=None, fit_rejected=None, timer=None,
                  session, data, first, end, hooks, step=None) -> tuple:
    """The ``benchmark.phased`` block of Appendix A.2 and the flat ``power`` block (§8.1)."""
    from kerneltools.phased_stats import (
        initial_sustained, interval_spread, interval_table, map_clock, phase_counters,
        phase_summary, reading_at, settled_from)

    from .power_sampler import REASON_BITS
    m = final["intervals"]
    n_per = final["launches_per_interval"]
    launches = m * n_per
    table = interval_table(series, intervals, bit_names=REASON_BITS)
    gpu_ms = sum(iv["gpu_ms"] for iv in intervals)
    base_w = baseline.get("power_w") if baseline else None
    base_src = baseline.get("src") if baseline else None

    def ax(span):
        return (span[0] - origin, span[1] - origin)
    setup, pre, post, td = (ax(times[k]) for k in ("setup", "pre", "post", "teardown"))
    meas = (edges[0], edges[m])
    idle_span = None
    if idle_rec is not None and fit is not None and idle_rec.get("origin_ns") \
            and idle_rec.get("end_ns"):
        idle_span = (map_clock(fit, idle_rec["origin_ns"]) / 1e9 - origin,
                     map_clock(fit, idle_rec["end_ns"]) / 1e9 - origin)
    elif idle_rec is not None and idle_rec.get("origin_ns") and idle_rec.get("end_ns"):
        idle_span = (edges[0] - (int(idle_rec["end_ns"]) - int(idle_rec["origin_ns"])) / 1e9,
                     edges[0])
    w_pre = _counter_window(series, "start", "pre_end")
    w_run = _counter_window(series, "pre_end", "final")
    w_post = _counter_window(series, "final", "post_end")
    both = "the counter window spans setup and pre"
    run = "the counter window spans idle and measured, so their split comes from the driver"

    def summary(span, counter=None, **kw):
        return phase_summary(series, span[0], span[1], bit_names=REASON_BITS,
                             counter=counter, baseline_w=base_w, baseline_src=base_src, **kw)
    run_span = ("idle and measured" if final["idle"] else
                ("the host gap, " if "host_gap_ms" in hooks.hooks else "")
                + "the calibration markers, the final drain and the measured phase")
    c_setup = phase_counters(series, "start", "pre_end", shared_by="setup and pre",
                             report_window=False)
    c_pre = phase_counters(series, "start", "pre_end", shared_by="setup and pre")
    c_idle = phase_counters(series, "pre_end", "final", shared_by=run_span, report_window=False)
    c_meas = phase_counters(series, "pre_end", "final", shared_by=run_span)
    c_post = phase_counters(series, "final", "post_end")
    c_td = {"ms": None, "window": None,
            "why": "no clocks-event counter is read at teardown's edges"}
    phases = [_phase("setup", *setup, summary(setup, _counter_word(w_pre, both),
                                              counters=c_setup),
                     **{k: times[k] for k in ("baseline_s", "warmups_run") if k in times})]
    pre_extra = {"settled": settle.get("settled"), "warm": settle.get("warm"), "settle": settle}
    if settle.get("band") is not None:
        pre_extra["band"] = {**settle["band"], "baseline_src": base_src}
    phases.append(_phase("pre", *pre, summary(pre, _counter_word(w_pre, both), counters=c_pre),
                         **pre_extra))
    if final["idle"]:
        rec = dict(idle_rec or {})
        ev_ms = final["boundaries"][0]["interval_ms"]
        no_ev = ({} if ev_ms is not None else {"event_ms_why": (
            "the start event is timing-disabled under side markers"
            if final.get("boundary") == "side_marker" else "the worker gave no event time")})
        phases.append(_phase(
            "idle", *(idle_span or (None, None)),
            summary(idle_span, _counter_word(w_run, run), counters=c_idle) if idle_span
            else None,
            requested_ms=settings["idle_ms"], achieved_ms=rec.get("achieved_ms"),
            mode=rec.get("mode") or hooks.dev.get("idle_mode", "idle"),
            gpu={"origin_ns": rec.get("origin_ns"), "end_ns": rec.get("end_ns")},
            record_ok=rec.get("ok"), **({"record_why": rec["why"]} if rec.get("why") else {}),
            event_ms=None if ev_ms is None else float(ev_ms), **no_ev))
    phases.append(_phase("measured", *meas,
                         summary(meas, _counter_word(w_run, run), launches=launches,
                                 gpu_s=gpu_ms / 1e3, counters=c_meas),
                         gpu_ms=round(gpu_ms, 6)))
    phases.append(_phase("post", *post, summary(post, _counter_word(w_post, None),
                                                counters=c_post)))
    phases.append(_phase("teardown", *td, summary(td, counters=c_td)))
    per_us = [iv["gpu_ms"] * 1e3 / iv["launches"] for iv in intervals]
    rows = [dict(zip(table["columns"], r)) for r in table["rows"]]
    starv = _starvation(final, origin, gap_bound=start_gap_bound_us(final, fit, idle_rec,
                                                                   no_fit_why=fit_rejected),
                        window_clear=window_cleared(final, fit, idle_rec))
    flags = []
    if starv["gapped"]:
        flags.append("gapped")
    if starv["possibly_gapped"]:
        flags.append("possibly_gapped")
    if starv["start_gap"] and final["idle"]:
        flags.append("start_gap")
    if starv["possible_start_gap"] and final["idle"]:
        flags.append("possible_start_gap")
    if hooks.disturbs():
        flags.append("dev_hook")
    if settle.get("settled") is False:
        flags.append("unsettled")
    if baseline is not None and baseline.get("settled") is False:
        flags.append("baseline_unsettled")
    if fit_rejected:
        flags.append("clock_fit_rejected")
    side_block = side_marker_block(final, idle_rec, step or {
        "step_us": None, "src": "no %globaltimer step was given"})
    if side_block is not None and side_block["late"]:
        flags.append("side_marker_late")
    step_bound = gt_step_bound_us(final["markers_open"], final["markers_close"])
    start_half_us = start_event_time(final, fit, idle_record=idle_rec)["half_us"]
    span_ms = settings["interval_ms"] or gpu_ms
    bound_share = _facade("GT_STEP_BOUND_SHARE", GT_STEP_BOUND_SHARE)
    if fit is not None and step_bound is not None and step_bound > bound_share * span_ms * 1e3:
        flags.append("clock_fit_unverified")
    if counts["launch_exceeds_interval"]:
        flags.append("launch_exceeds_interval")
    if not pilot["reached"]:
        flags.append("pilot_short")
    if edge_overlap:
        flags.append("edge_overlap")
    from ._worker_pool import pool_overlap
    overlap = pool_overlap(pool_info, ["setup", "pre", "idle", "measured", "post"])
    if overlap:
        flags.append("pool_overlap")
    measured = {
        "launches": launches, "intervals": m, "launches_per_interval": n_per,
        "pilot_us": round(pilot["t_s"] * 1e6, 6), "pilot": {
            "chains": pilot["chains"], "target_ms": pilot["target_ms"]},
        "predicted_ms": counts["predicted_measured_ms"],
        "achieved_ms": round((meas[1] - meas[0]) * 1e3, 6), "gpu_ms": round(gpu_ms, 6),
        "per_launch_us": round(gpu_ms * 1e3 / launches, 6),
        "interval_per_launch_us": interval_spread(per_us),
        **(initial_sustained(per_us) or {}),
        "settled_from": {
            "per_launch_us": settled_from(per_us, 0.01),
            "power_w": settled_from([r["power_w"] for r in rows], 0.03),
            "sm_mhz": settled_from([r["sm_mhz_mean"] for r in rows], 0.01),
            "rule": "the first interval from which every later one lies within 1 % (time, SM "
                    "clock) or 3 % (power) of the last quarter's mean (§13.5)"},
        "launch_exceeds_interval": counts["launch_exceeds_interval"],
        "event_timer": timer,
        "boundary": final.get("boundary", "event"),
        **({"side_markers": side_block} if side_block is not None else {}),
        "flags": flags,
    }
    unix = (body or {}).get("clock_maps", {}).get("unix") or []
    offs = sorted(u["offset_s"] for u in unix)
    widths = sorted((r["t_after"] - r["t"]) * 1e6 for r in series.polled)
    shown = raw_fit if raw_fit is not None else fit
    alignment = {
        "basis": basis,
        "gt_offset_ns": None if shown is None else shown["offset_ns"],
        "gt_drift_ppm": None if shown is None else shown["drift_ppm"],
        "gt_residual_us": None if shown is None else shown["residual_us"],
        "gt_max_residual_us": None if shown is None else shown["max_residual_us"],
        "gt_reads": 0 if shown is None else shown["reads"] + shown.get("dropped", 0),
        "gt_dropped": 0 if shown is None else shown.get("dropped", 0),
        "gt_fit_rejected": fit_rejected,
        "gt_step_bound_us": step_bound,
        "edge_err_us": (None if fit is None else round(
            fit_point_err_ns(fit, final) / 1e3, 3) if side_block is not None else round(
            float(fit["max_residual_us"]) + (step_bound or 0.0) + (start_half_us or 0.0), 3)),
        "start_event_half_us": start_half_us,
        "unix_offset_s": offs[len(offs) // 2] if offs else None,
        "unix_offset_err_us": max((u["err_us"] for u in unix), default=None),
        "brackets_us": {
            "poll": ({"p50": round(_quantile(widths, 0.5), 3),
                      "p90": round(_quantile(widths, 0.9), 3)} if widths else None),
            "marker": None if shown is None else shown["bracket_us"]},
        "sensors": {"TOTAL_POWER_SAMPLES": table["driver_model"]},
        "poll_resolution_ms": table["poll_resolution_ms"],
    }
    cond = sampler.conditions() if sampler is not None else {}
    procs = cond.pop("compute_processes", None)
    cond.pop("errors", None)
    phase_start = {}
    for name, span in (("pre", pre), ("idle", idle_span), ("measured", meas), ("post", post)):
        if span is not None:
            phase_start[name] = {"pstate": reading_at(series, "pstate", span[0]),
                                 "temp_c": reading_at(series, "temp_c", span[0])}
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    worker = getattr(getattr(session, "_worker_proc", None), "pid", None)
    conditions = {
        **cond, "cpu_count": os.cpu_count(), "affinity": affinity,
        "clocks_locked": _clocks_locked(series, pre, meas),
        "phase_start": phase_start, "mps": None, "power_smoothing": None,
        "workload_profile": None,
        "other_processes": procs,
        "own_pids": {"evaluator": os.getpid(), "worker": worker},
        **_shared(procs, worker),
        "pool_overlap": overlap, "pool": pool_info,
        "baseline": None if baseline is None else {
            k: baseline.get(k) for k in ("power_w", "temp_c", "n", "settled", "reused",
                                         "age_s", "waited_s", "lowered_from_w",
                                         "lowered_from_c", "src")},
        "modules": loads["modules"],
    }
    data_block = {**(data or {}), "l2_start": "warm", "checksum_first": first,
                  "checksum_end": end,
                  "checksum_match": None if first is None or end is None else first == end}
    block = {"settings": dict(settings), "phases": phases, "measured": measured,
             "intervals": {k: table[k] for k in ("columns", "column_meta", "rows")},
             "starvation": starv, "alignment": alignment, "conditions": conditions,
             "data": data_block, "raw": None, "dev": hooks.block()}
    flat = _flat_power(phases, series, meas, gpu_ms)
    return block, flat


def _shared(procs, worker) -> dict:
    """``conditions.shared`` and its note (§8.1)."""
    pids = None if procs is None else {p.get("pid") for p in procs}
    own = {os.getpid(), worker} - {None}
    why = "NVML's compute processes are read once, at the start of setup"
    if pids is None:
        return {"shared": None, "shared_note": f"{why}, and that read failed"}
    if worker is not None and worker in pids and pids <= own:
        return {"shared": False, "shared_note": f"{why}: NVML listed this item's own worker "
                                                "and no other process"}
    if not pids:
        return {"shared": None, "shared_note": (
            f"{why}: NVML listed none, although this item's worker holds a context, so NVML "
            "cannot see this pid namespace's processes, and the board's other users are unknown")}
    return {"shared": None, "shared_note": (
        f"{why}: NVML listed processes this item cannot match to its own pids (they may be the "
        "host's pids for this container's processes, or a worker pool's reserve workers), so "
        "they are reported and not judged")}


def _flat_power(phases, series, meas, gpu_ms) -> dict:
    """``benchmark.power`` for a phased item (§8.1)."""
    from .power_sampler import REASON_BITS
    s = next(p for p in phases if p["name"] == "measured")["summary"]
    span_ms = (meas[1] - meas[0]) * 1e3
    out: dict = {"counter": "TOTAL_POWER_SAMPLES"}
    mean = s["power"]["mean_w"]
    spacing = series.driver_spacing_s()
    out["n"] = mean["n"] if mean else 0
    if spacing is not None:
        out["interval_ms"] = round(spacing * 1e3, 3)
    out["window_ms"] = round(span_ms, 3)
    if span_ms > 0:
        out["busy"] = round(min(1.0, gpu_ms / span_ms), 3)
    notes = ["a phased item: this block describes the measured phase; its energy is "
             "benchmark.phased's measured summary, from the driver buffer, because the energy "
             "counter is read only outside the measured phase"]
    if mean:
        out["mean_w"] = round(mean["v"], 1)
        out["max_w"] = round(s["power"]["max_w"], 1)
    else:
        notes.extend(s.get("notes") or [])
    loud = [name for _bit, name in REASON_BITS
            if name not in _QUIET and name in (s["throttle"]["shares"] or {})]
    if loud:
        out["throttle"] = loud
    elif s["throttle"]["shares"] is None:
        notes.append("no clocks-event reason was polled during the measured phase, so whether "
                     "it throttled is unknown")
    out["note"] = "; ".join(notes)
    return out


def _sm_clock_of(series, edges) -> dict:
    """``sm_clock_mhz`` for a phased item (§8.1)."""
    if not edges:
        return {"before": None, "after": None, "unavailable": "no measured phase"}
    t0, t1 = edges[0], edges[max(edges)]
    rows = [((r["t"] + r["t_after"]) / 2, r["sm_mhz"]) for r in series.polled
            if r.get("sm_mhz") is not None]
    before = [v for t, v in rows if t <= t0]
    after = [v for t, v in rows if t >= t1]
    out = {"before": before[-1] if before else None, "after": after[0] if after else None}
    if out["before"] is None and out["after"] is None:
        out["unavailable"] = "no SM clock reading around the measured phase"
    return out


def _raw_extra(block, final, fit, origin) -> dict:
    """The sequencer's parts of the ``bench_power_raw@2`` body (Appendix A.3)."""
    from .power_sampler import MAX_TRAILING

    def us(t):
        return None if t is None else int(round(t * 1e6))
    rows = final["trailing"]["rows"]
    stride = max(1, math.ceil(len(rows) / MAX_TRAILING))
    kept = rows[::stride]
    return {
        "phases": [{"name": p["name"], "t0_us": us(p["t0"]), "t1_us": us(p["t1"])}
                   for p in block["phases"]],
        "boundaries": [{"index": b["index"], "interval_ms": b["interval_ms"],
                        "anchor_ms": b.get("anchor_ms"),
                        "seen_us": us(int(b["seen_ns"]) / 1e9 - origin),
                        **({"globaltimer_ns": final["side"][i]["globaltimer_ns"],
                            "marker_late": final["side"][i]["late"]} if final.get("side")
                           else {})}
                       for i, b in enumerate(final["boundaries"])],
        "gt_fit": None if fit is None else {k: fit[k] for k in fit if k != "slope"},
        "gt_reads": [{"host_lo_us": us(int(mk["launch_before_ns"]) / 1e9 - origin),
                      "host_hi_us": us(int(mk["sync_after_ns"]) / 1e9 - origin),
                      "globaltimer_ns": mk["globaltimer_ns"]}
                     for mk in final["markers_open"] + final["markers_close"]],
        "trailing": {"columns": ["launches_complete", "t_us"], "stride": stride,
                     "worker_stride": final["trailing"]["stride"], "rows_total": len(rows),
                     "rows": [[r[0], us(int(r[1]) / 1e9 - origin)] for r in kept]},
    }
