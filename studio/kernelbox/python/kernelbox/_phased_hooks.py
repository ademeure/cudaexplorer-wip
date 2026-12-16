"""Phased timing settle/baseline sampling and dev test hooks."""
from __future__ import annotations

import os
import time

from kerneltools.phased_stats import SETTLE as _SETTLE

from ._phased_stats import PhasedRefused, _facade
from ._run_bench_spec import DEV_KEYS

#: the pre phase applies the settle rule this often
SETTLE_CHECK_S = 0.1
#: after the pre_end edge read timed out, how much longer the measured request waits for it
EDGE_WAIT_S = 2.0
#: the idle baseline waits up to this long for a quiet board, then takes this long (§13.5)
BASELINE_WAIT_S = _SETTLE["baseline_wait_s"]
BASELINE_TAKE_S = _SETTLE["baseline_take_s"]
# the idle baseline the first phased item in this process measured, per board (§13.5)
_BASELINES: dict = {}
#: a newest spacing between drained driver samples over this means slow telemetry mode
SLOW_CADENCE_S = _SETTLE["idle_cadence_s"]
#: the quiet test in slow mode fits the slope over the newest this many samples
QUIET_SLOW_SAMPLES = 3


def _newest_driver_t(series, now):
    """The settle window ends at the newest driver sample drained so far."""
    return max((t for t, _w in series.driver), default=now)


def _cadence_s(series, now):
    """The board's present driver-sample spacing (s), or None with fewer than two."""
    from kerneltools.phased_stats import DRIVER_PERIOD_S
    ts = sorted(t for t, _w in series.driver if t <= now)
    if len(ts) < 2:
        return None
    return max(ts[-1] - ts[-2], DRIVER_PERIOD_S)


def _fresh_allowed_s(series, now):
    """How old the newest drained driver sample may be (s) and still be fresh."""
    from kerneltools.phased_stats import SETTLE
    return (_cadence_s(series, now) or 0.0) + SETTLE["fresh_s"]


def _stale_s(series, now):
    """Age of the newest drained driver sample when past cadence tolerance, else None."""
    if not series.driver:
        return None
    age = now - _newest_driver_t(series, now)
    return age if age > _fresh_allowed_s(series, now) else None


def _settle_now(series, now, baseline, since=None) -> dict:
    """The settle rule over the window ending at the newest drained driver sample."""
    from kerneltools.phased_stats import settle_check
    check = settle_check(series, _newest_driver_t(series, now), baseline, since=since, now=now)
    age = _stale_s(series, now)
    if age is not None and baseline and baseline.get("power_w") is not None:
        allowed = _fresh_allowed_s(series, now)
        cadence = _cadence_s(series, now)
        check["settled"] = None
        check["distance"]["age_ms"] = round((age - allowed) * 1e3, 3)
        stale = (f"the newest driver sample is {age * 1e3:.0f} ms old, past the "
                 f"{allowed * 1e3:.0f} ms the board's present cadence of "
                 f"{(cadence or 0.0) * 1e3:.0f} ms allows: the samples slowed or stopped, so the "
                 "settle is unknown")
        check["why"] = "; ".join(w for w in (stale, check["why"]) if w)
    return check


def _quiet(series, now):
    """The baseline's quiet test (§13.5: power slope under 20 W/s) -> ``(quiet, points)``."""
    from kerneltools.phased_stats import SETTLE, power_slope
    end = _newest_driver_t(series, now)
    cadence = _cadence_s(series, now)
    slow_cadence = _facade("SLOW_CADENCE_S", SLOW_CADENCE_S)
    quiet_slow = _facade("QUIET_SLOW_SAMPLES", QUIET_SLOW_SAMPLES)
    if cadence is not None and cadence > slow_cadence:
        pts = sorted((t, w) for t, w in series.driver if t <= end)[-quiet_slow:]
        need = quiet_slow
    else:
        pts = [(t, w) for t, w in series.driver if end - SETTLE["window_s"] <= t <= end]
        need = SETTLE["min_samples"]
    slope = power_slope(pts)
    ok = (len(pts) >= need and slope is not None and abs(slope) < SETTLE["slope_w_per_s"]
          and _stale_s(series, now) is None)
    return ok, pts


def _phased_baseline(sampler, origin, clock, sleep, key):
    """The board's idle baseline (§13.5), measured once per process and board."""
    from kerneltools.phased_stats import SETTLE, baseline_from

    from .power_sampler import PRE_DRAIN_S
    baselines = _facade("_BASELINES", _BASELINES)
    hit = None if key is None else baselines.get(key)
    if hit is not None:
        if hit.get("power_w") is None:
            return None
        return {**hit, "reused": True, "age_s": round(clock() - hit["t_mono"], 3)}
    if not getattr(sampler, "has_driver", True):
        if key is not None:
            baselines[key] = {"power_w": None, "why": "the board has no driver sample buffer"}
        return None
    sampler.mark("baseline")
    wait_s = _facade("BASELINE_WAIT_S", BASELINE_WAIT_S)
    take_s = _facade("BASELINE_TAKE_S", BASELINE_TAKE_S)
    settle_check_s = _facade("SETTLE_CHECK_S", SETTLE_CHECK_S)
    slow_cadence = _facade("SLOW_CADENCE_S", SLOW_CADENCE_S)
    quiet_slow = _facade("QUIET_SLOW_SAMPLES", QUIET_SLOW_SAMPLES)
    t0 = clock()
    quiet, quiet_cadence = False, None
    while clock() - t0 < wait_s:
        sleep(settle_check_s)
        if clock() - t0 < SETTLE["window_s"]:
            continue
        series = sampler.series()
        if _quiet(series, clock() - origin)[0]:
            quiet = True
            quiet_cadence = _cadence_s(series, clock() - origin)
            break
    ta = clock()
    sleep(take_s)
    tb = clock()
    sleep(PRE_DRAIN_S * 1.5)
    got = baseline_from(sampler.series(), ta - origin, tb - origin)
    if got is None:
        if key is not None:
            baselines[key] = {"power_w": None,
                              "why": "the board gave no driver samples in the baseline's take"}
        return None
    waited = round(ta - t0, 3)
    out = {**got, "settled": quiet, "t_mono": tb, "waited_s": waited,
           "src": (("measured once in this process: " if key is not None else
                    "measured for this item alone, because the board's UUID is unknown: ")
                   + f"{take_s:g} s of driver samples (their power time-weighted) and "
                   "temperature reads with no GPU work and KernelBox's contexts open, after "
                   + (f"{waited:g} s of waiting for a quiet board" if quiet else
                      f"waiting the whole {wait_s:g} s for a quiet board, which never came")
                   + (f" (judged on the newest {quiet_slow} driver samples, because the "
                      f"board was in its idle cadence of {quiet_cadence * 1e3:.0f} ms)"
                      if quiet and quiet_cadence and quiet_cadence > slow_cadence else ""))}
    if key is not None:
        baselines[key] = out
    return {**out, "reused": False, "age_s": 0.0}


def _edge_still_busy(sampler, clock, sleep) -> bool:
    """After a timed-out edge read, wait up to EDGE_WAIT_S for completion."""
    end = clock() + _facade("EDGE_WAIT_S", EDGE_WAIT_S)
    while sampler.edge_busy() and clock() < end:
        sleep(0.01)
    return sampler.edge_busy()


def _lowered_baseline(check, series, now, baseline, key, clock):
    """A lower baseline from a pre window that held quiet below the baseline, or None."""
    from kerneltools.phased_stats import SETTLE, TIME_TOL_S, baseline_from
    baselines = _facade("_BASELINES", _BASELINES)
    pband = (check.get("band") or {}).get("power_w")
    slope, mean_w, temp = check.get("slope_w_per_s"), check.get("mean_w"), check.get("temp_c")
    idle = check.get("cadence") == "idle"
    if (pband is None or mean_w is None or slope is None
            or abs(slope) >= SETTLE["slope_w_per_s"]
            or check.get("n", 0) < (2 if idle else SETTLE["min_samples"])
            or _stale_s(series, now) is not None):
        return None
    btemp = baseline.get("temp_c")
    low_w = mean_w < pband[0]
    low_c = temp is not None and btemp is not None and temp < float(btemp) - SETTLE["temp_c"]
    if not (low_w or low_c):
        return None
    end = _newest_driver_t(series, now)
    start = end - SETTLE["window_s"]
    if idle:
        ts = sorted(float(t) for t, _w in series.driver if t <= end)
        if len(ts) < 2 or end - ts[-2] < SETTLE["window_s"] - TIME_TOL_S:
            return None
        start = ts[-2]
    got = baseline_from(series, start, end)
    if got is None:
        return None
    old_w, old_c = float(baseline["power_w"]), baseline.get("temp_c")
    low_w = low_w and got["power_w"] < pband[0]
    low_c = (low_c and got.get("temp_c") is not None
             and got["temp_c"] < float(old_c) - SETTLE["temp_c"])
    if not (low_w or low_c):
        return None
    out = {**got, "settled": True, "t_mono": clock(), "waited_s": 0.0}
    axes = []
    if low_w:
        out["lowered_from_w"] = old_w
        axes.append(f"{got['power_w']:g} W, below the band of the earlier baseline's {old_w:g} W")
    else:
        out.update(power_w=old_w, n=baseline.get("n", got["n"]))
    if low_c:
        out["lowered_from_c"] = old_c
        axes.append(f"{got['temp_c']:g} C, more than {SETTLE['temp_c']:g} C below the earlier "
                    f"baseline's {old_c:g} C")
    else:
        out.update(temp_c=old_c, temp_n=baseline.get("temp_n", got.get("temp_n")))
    span = (f"the {(end - start) * 1e3:.0f} ms between its newest two driver samples (the board's "
            "idle cadence, where that stretch's power is the newer sample's reading)" if idle else
            f"its last {SETTLE['window_s'] * 1e3:g} ms")
    out["src"] = (f"lowered in a later item's pre phase: {span} held quiet at "
                  f"{' and '.join(axes)}, and the lowest quiet reading on each axis is the "
                  "closest to idle")
    if key is not None:
        baselines[key] = out
    return {**out, "reused": False, "age_s": 0.0}


def _phased_pre(sampler, pre_ms, baseline, origin, clock, sleep, key=None) -> dict:
    """The pre phase (§3, §13.5): wait up to ``pre_ms``, ending early once settled."""
    from kerneltools.phased_stats import SETTLE, settle_rule
    if pre_ms <= 0:
        return {"settled": None, "why": "pre_ms is 0: no pre phase", "rule": settle_rule()}
    t0 = clock()
    since = t0 - origin
    end = t0 + pre_ms / 1e3
    if sampler is None or baseline is None:
        sleep(pre_ms / 1e3)
        return {"settled": None,
                "why": ("benchmark.power is false, so nothing watched the settle" if sampler is None
                        else "no idle baseline (the board gave no driver samples)")
                + "; pre waited its whole length", "rule": settle_rule()}
    settle_check_s = _facade("SETTLE_CHECK_S", SETTLE_CHECK_S)
    check, lowered = None, None
    while True:
        now = clock()
        if now - t0 >= SETTLE["window_s"]:
            series = sampler.series()
            check = _settle_now(series, now - origin, baseline, since)
            low = (None if lowered is not None else
                   _lowered_baseline(check, series, now - origin, baseline, key, clock))
            if low is not None:
                lowered = baseline = low
                check = _settle_now(series, now - origin, baseline, since)
            if check["settled"]:
                break
        if now >= end:
            break
        sleep(min(settle_check_s, end - now))
    if check is None:
        check = _settle_now(sampler.series(), clock() - origin, baseline, since)
    if lowered is not None:
        check["lowered"] = lowered
    return check


class _DevHooks:
    """The dev-only test hooks of one phased item (``benchmark.phased_dev``)."""

    def __init__(self, dev, *, session, pool, origin):
        self.dev = dev
        self.session = session
        self.pool = pool
        self.origin = origin
        self.hooks: dict = {}
        self.pilot_ns = 0
        self._stop = dict(dev["sigstop"]) if "sigstop" in dev else None
        self._refill = dict(dev["force_refill"]) if "force_refill" in dev else None
        self._refill_info = None

    def used(self) -> list:
        return [k for k in DEV_KEYS if k in self.dev]

    def disturbs(self) -> bool:
        from ._run_bench_spec import DEV_HOOKS
        return any(k in self.dev for k in DEV_HOOKS)

    def _axis(self, ns):
        return None if ns is None else round(int(ns) / 1e9 - self.origin, 9)

    def apply_counts(self, counts, settings, pilot_s, *, spec) -> dict:
        """``counts`` with the pilot's N and M replaced by ``phased_dev.counts``."""
        want = self.dev.get("counts")
        if want is None:
            return counts
        n, m = int(want["launches_per_interval"]), int(want["intervals"])
        predicted_ms = m * n * float(pilot_s) * 1e3
        cap = spec["keys"]["measure_ms"]["max"]
        if predicted_ms > cap:
            raise PhasedRefused(
                f"phased_dev.counts asks {m} x {n} launches, which the pilot's "
                f"{float(pilot_s) * 1e6:.3f} us per launch makes {predicted_ms:.1f} ms, over this "
                f"server's cap of {cap} ms on measure_ms: nothing was timed")
        self.hooks["counts"] = {"asked": dict(want), "pilot": {
            "launches_per_interval": counts["launches_per_interval"],
            "intervals": counts["intervals"]}}
        return {**counts, "launches_per_interval": n, "intervals": m,
                "predicted_measured_ms": round(predicted_ms, 6),
                "launch_exceeds_interval": (settings["interval_ms"] > 0
                                            and float(pilot_s) * 1e3 > settings["interval_ms"])}

    def stall_kwargs(self, counts, pilot_s) -> dict | None:
        """The worker's stall arguments placed in the measured phase."""
        spec = self.dev.get("stall")
        if spec is None:
            return None
        n, m, k = (counts["launches_per_interval"], counts["intervals"],
                   counts["trailing_every"])
        want_iv = int(spec.get("interval", 1))
        iv = min(want_iv, m - 1)
        at = iv * n + (max(1, round(float(spec.get("at", 0.5)) * n)) if n > 1 else 0)
        at = min(at, m * n - 1)
        if k > 1 and at % k == 0 and at + 1 < min((iv + 1) * n, m * n):
            at += 1
        wait_ns = spec.get("wait_ns")
        if wait_ns is None:
            wait_ns = max(self.pilot_ns // 2, 5000)
        kw = {"at_launch": at, "stall_ns": int(spec["ns"]), "mode": spec.get("mode", "before"),
              "lead_x": int(spec.get("lead_x", 0)), "max_ns": int(spec.get("max_ns", 0)),
              "wait_ns": int(wait_ns)}
        self.hooks["stall"] = {
            "asked": dict(spec), "interval": at // n if n else iv, "clamped": iv != want_iv,
            "at_launch": at,
            "wait_ns": kw["wait_ns"],
            "after_boundary_event": at % n == 0,
            "after_trailing_event": k == 1 or at % k == 0}
        return kw

    def host_gap(self, clock, sleep) -> None:
        """``phased_dev.host_gap_ms``: parent idle gap before the measured request."""
        ms = self.dev.get("host_gap_ms")
        if not ms:
            return
        t0 = clock()
        sleep(int(ms) / 1e3)
        t1 = clock()
        self.hooks["host_gap_ms"] = {
            "asked": int(ms), "t0": round(t0 - self.origin, 6), "t1": round(t1 - self.origin, 6),
            "ms": round((t1 - t0) * 1e3, 3),
            "start_gap": "expected: the GPU idled through the gap with no kernel, so the measured "
                         "phase begins on an idle GPU, and the start gap of §6.4 that follows "
                         "excludes nothing, as with any idle_ms 0 run"}

    def hold_s(self) -> float:
        """How long a SIGSTOP may hold the worker, which its own deadline must allow."""
        if self._stop is None:
            return 0.0
        return max(int(self._stop["ns"]), int(self._stop.get("max_ns", 0))) / 1e9

    def on_progress(self, rec) -> None:
        """Fire ``force_refill`` and ``sigstop`` on PROGRESS boundary completion."""
        try:
            top = max((b["index"] for b in rec["boundaries"]), default=-1)
            if self._refill is not None and top >= int(self._refill.get("interval", 1)):
                spec, self._refill = self._refill, None
                self._fire_refill(spec, top, rec)
            if self._stop is not None and top >= int(self._stop.get("interval", 1)):
                spec, self._stop = self._stop, None
                self._fire_stop(spec, top, rec)
        except Exception as exc:                       # noqa: BLE001 — echoed, never raised
            self.hooks.setdefault("errors", []).append(f"{type(exc).__name__}: {exc}"[:300])

    def _fire_refill(self, spec, top, rec) -> None:
        echo = {"asked": dict(spec), "fired": False, "boundary": top,
                "record_t": self._axis(rec["host_ns"])}
        self.hooks["force_refill"] = echo
        if self.pool is None or not hasattr(self.pool, "force_refill"):
            echo["error"] = "this evaluator has no worker pool that can refill"
            return
        info = self._refill_info = self.pool.force_refill()
        echo["fired"] = not (info.get("error") and info.get("t1") is not None)

    def _fire_stop(self, spec, top, rec) -> None:
        import signal
        c = rec["counters"]
        lead = None
        if c.get("lead_checks"):
            lead = int(c["launches_issued"]) - int(c["launches_complete"])
        want = int(spec["ns"])
        if spec.get("lead_x") and lead and lead > 0:
            want = min(max(want, int(spec["lead_x"]) * lead * max(self.pilot_ns, 0)),
                       int(spec.get("max_ns") or want))
        echo = {"asked": dict(spec), "fired": False, "boundary": top, "lead": lead,
                "asked_ns": want, "record_t": self._axis(rec["host_ns"])}
        self.hooks["sigstop"] = echo
        proc = getattr(self.session, "_worker_proc", None)
        pid = getattr(proc, "pid", None)
        if not isinstance(pid, int) or pid <= 1 or pid == os.getpid() or proc.poll() is not None:
            echo["error"] = f"no live worker process to stop (pid {pid!r})"
            return
        echo["pid"] = pid
        t0 = time.monotonic_ns()
        os.kill(pid, signal.SIGSTOP)
        try:
            time.sleep(want / 1e9)
        finally:
            os.kill(pid, signal.SIGCONT)
            t1 = time.monotonic_ns()
        echo.update({"fired": True, "stop_t": self._axis(t0), "ns": t1 - t0})

    def finish(self, final) -> None:
        """Fill in worker stall echo and refill end state."""
        if "stall" in self.hooks:
            got = final.get("stall") or {}
            self.hooks["stall"].update({
                "fired": bool(got.get("fired")), "launch": got.get("launch"),
                "t": self._axis(got.get("t0_ns")), "ns": got.get("ns"),
                "asked_ns": got.get("asked_ns"), "prev_call_ns": got.get("prev_call_ns"),
                "lead": got.get("lead")})
        for key, spec in (("sigstop", self._stop), ("force_refill", self._refill)):
            if spec is not None:
                self.hooks[key] = {"asked": dict(spec), "fired": False,
                                   "why": "no PROGRESS record showed its boundary complete"}
        info = self._refill_info
        if info is not None:
            self.hooks["force_refill"].update({
                "t0": round(info["t0"] - self.origin, 6),
                "t1": None if info.get("t1") is None else round(info["t1"] - self.origin, 6),
                "prealloc": info.get("prealloc"), "error": info.get("error")})
            if info.get("t1") is None:
                self.hooks["force_refill"]["note"] = "still running when the measured phase ended"

    def read_back(self, readback) -> None:
        """``phased_dev.readback``: capture an output's compressed bytes."""
        import base64
        import zlib

        from ._run_bench_spec import DEV_MAX_READBACK_BYTES
        spec = self.dev.get("readback")
        if spec is None:
            return
        echo = {"asked": dict(spec)}
        self.hooks["readback"] = echo
        if readback is None:
            echo["error"] = "this evaluator passed no output reader"
            return
        cap = int(spec.get("max_bytes", DEV_MAX_READBACK_BYTES))
        try:
            raw, size = readback(int(spec["output"]), cap)
            raw = bytes(raw)[:cap]
        except Exception as exc:                       # noqa: BLE001 — echoed
            echo["error"] = f"{type(exc).__name__}: {exc}"[:300]
            return
        echo.update({"output": int(spec["output"]), "bytes": len(raw),
                     "output_bytes": int(size), "truncated": int(size) > len(raw),
                     "encoding": "zlib+b64",
                     "data": base64.b64encode(zlib.compress(raw, 6)).decode("ascii")})

    def block(self) -> dict | None:
        """The result's ``phased.dev`` summary."""
        if not self.dev:
            return None
        knobs = {k: v for k, v in self.dev.items() if k not in self.hooks}
        return {"knobs": knobs, "hooks": self.hooks, "used": self.used(),
                "disturbs_measured": self.disturbs()}
