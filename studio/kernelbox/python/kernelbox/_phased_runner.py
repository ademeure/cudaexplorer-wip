"""Phased timing phase sequencer: pilot, module loading, and benchmark_phased."""
from __future__ import annotations

import contextlib
import time

from ._kernel_time import count_phased_gpu_ms
from ._phased_hooks import _DevHooks, _edge_still_busy, _phased_baseline, _phased_pre
from ._phased_stats import (
    PhasedRefused, TRAILING_SPACING_US, _checksum, _facade, _phased_block, _raw_extra,
    _sm_clock_of, phased_classic, phased_counts, phased_intervals, usable_fit,
)
from ._worker_ipc import _fnv1a

#: the pilot's chain lasts at least this long, or a quarter of interval_ms (§3)
PILOT_MIN_MS = 5.0
#: the pilot doubles its chain at most this many times
PILOT_MAX_DOUBLINGS = 26
#: how long setup waits for the worker pool's spawns, preallocations and reaps in flight (§6.3)
POOL_WAIT_S = 30.0
PHASED_DEFAULT_MARKERS = 8


def _phased_pilot(session, steps, interval_ms, *, trailing_us) -> dict:
    """The pilot (§3): double chain length until target duration is reached."""
    target = max(_facade("PILOT_MIN_MS", PILOT_MIN_MS), interval_ms / 4.0)
    max_doublings = _facade("PILOT_MAX_DOUBLINGS", PILOT_MAX_DOUBLINGS)
    n, t_s, chains, reached = 1, 0.0, [], False
    for _ in range(max_doublings + 1):
        k = 1 if not t_s else max(1, round(trailing_us / (t_s * 1e6)))
        final = session._phased_run(steps, launches_per_interval=n, intervals=1,
                                    trailing_every=k, pilot_s=t_s, markers=0)
        ms = float(final["boundaries"][1]["interval_ms"])
        count_phased_gpu_ms(session, ms)
        chains.append({"launches": n, "gpu_ms": round(ms, 6)})
        t_s = ms / 1e3 / n
        if ms >= target or (interval_ms > 0 and ms / n > interval_ms):
            reached = True
            break
        n *= 2
    return {"t_s": t_s, "chains": chains, "target_ms": target, "reached": reached}


def _phased_load_modules(session, steps, idle_cubin, extra_cubin=None) -> dict:
    """LOAD every module the plan launches, plus idle and optional extra modules."""
    from kerneltools import gpu_state
    by_cubin: dict = {}
    for step in steps:
        session._select_kernel(step["kernel_index"])
        cubin = bytes(session._cubin)
        names = by_cubin.setdefault(_fnv1a(cubin), (cubin, []))[1]
        if session.func_name not in names:
            names.append(session.func_name)
    modules = []
    for cubin, names in by_cubin.values():
        try:
            got = session._phased_load(cubin, names)
        except ValueError as exc:
            raise PhasedRefused(f"{exc}: nothing was timed") from None
        modules.append({"cubin_hash": f"{got['cubin_hash']:016x}", "states": got["states"],
                        "load_ms": got["load_ms"]})
    idle_hash = None
    if idle_cubin is not None:
        got = session._phased_load(idle_cubin, [gpu_state.STATE_KERNEL])
        idle_hash = got["cubin_hash"]
        modules.append({"cubin_hash": f"{idle_hash:016x}", "states": got["states"],
                        "load_ms": got["load_ms"], "role": "idle"})
    if extra_cubin is not None:
        cubin, names = extra_cubin
        got = session._phased_load(cubin, names)
        modules.append({"cubin_hash": f"{got['cubin_hash']:016x}", "states": got["states"],
                        "load_ms": got["load_ms"], "role": "extra (dev arm, never launched)"})
    return {"modules": modules, "idle_hash": idle_hash}


def benchmark_phased(session, steps, inputs=(), *, settings, spec, n=None, warmup=10,
                     output_vars=None, check=None, reset_outputs=None, sampler=None,
                     sampler_status=None, idle_cubin=None, extra_cubin=None, num_sms=None,
                     dev=None, pool=None, fingerprint=None, first_fps=None, data=None,
                     raw=False, profile=None, timer=None, readback=None, clock=time.monotonic,
                     sleep=time.sleep, globaltimer=None) -> dict:
    """Time one phased item (§3): setup, pre, idle, measured intervals, post, teardown."""
    from kerneltools import gpu_state
    from kerneltools.phased import MAX_PHASE_MS, SCHEMA
    from kerneltools.phased_stats import Series, fit_clock, series_from_raw

    dev = dict(dev or {})
    cap_ms = (spec.get("limits") or {}).get(MAX_PHASE_MS)
    if sampler is not None:
        try:
            sampler.start()
        except Exception as exc:                       # noqa: BLE001 — power is advisory
            sampler_status = {"unavailable": f"the sampler did not start: "
                                             f"{type(exc).__name__}: {exc}"[:300]}
            sampler = None
    origin = sampler.t0 if sampler is not None else clock()
    hooks = _DevHooks(dev, session=session, pool=pool, origin=origin)
    times: dict = {}
    pool_info = None
    stack = contextlib.ExitStack()
    try:
        # ── setup ──
        if pool is not None and hasattr(pool, "hold_refills"):
            pool_info = stack.enter_context(pool.hold_refills(wait_s=_facade("POOL_WAIT_S", POOL_WAIT_S)))
        (launch_once,) = session._prepare_bench_launchers(
            [steps], inputs, warmup=0, n=n, output_vars=output_vars, profile=profile,
            reset_outputs=reset_outputs)
        normalized = launch_once.steps
        baseline, key = None, None
        if sampler is not None:
            key = sampler.conditions().get("uuid") or None
        if sampler is not None and cap_ms is None:
            t_b = clock()
            baseline = _facade("_phased_baseline", _phased_baseline)(
                sampler, origin, clock, sleep, key)
            times["baseline_s"] = round(clock() - t_b, 3)
        loads = _facade("_phased_load_modules", _phased_load_modules)(
            session, normalized, idle_cubin, extra_cubin if dev.get("extra_module") else None)
        warmups = max(0, int(warmup))
        t_w = clock() if cap_ms is not None else None
        for i in range(warmups):
            if reset_outputs is not None:
                reset_outputs()
            launch_once()
            session.sync()
            if cap_ms is not None and i + 1 < warmups and clock() - t_w >= cap_ms / 1e3:
                times["warmups_run"] = i + 1
                break
        trailing_us = float(dev.get("trailing_us", _facade("TRAILING_SPACING_US", TRAILING_SPACING_US)))
        pilot = _facade("_phased_pilot", _phased_pilot)(
            session, normalized, settings["interval_ms"], trailing_us=trailing_us)
        gap_ms = int(dev.get("host_gap_ms") or 0)
        counts = _facade("phased_counts", phased_counts)(
            {**settings, "idle_ms": settings["idle_ms"] + gap_ms},
            pilot["t_s"], spec=spec, trailing_us=trailing_us)
        hooks.pilot_ns = round(pilot["t_s"] * 1e9)
        counts = hooks.apply_counts(counts, settings, pilot["t_s"], spec=spec)
        stall = hooks.stall_kwargs(counts, pilot["t_s"])
        idle = None
        if settings["idle_ms"]:
            if loads["idle_hash"] is None:
                raise PhasedRefused("idle_ms asks for the idle kernel, and it was not built: "
                                    "nothing was timed")
            idle = session._phased_idle_step(loads["idle_hash"], dev.get("idle_mode", "idle"),
                                             settings["idle_ms"], num_sms=num_sms,
                                             max_ms=spec["keys"]["idle_ms"]["max"])
        times["setup"] = (origin, clock())
        # ── pre ──
        if sampler is not None:
            sampler.mark("pre")
        t_pre0 = clock()
        settle = _facade("_phased_pre", _phased_pre)(
            sampler, settings["pre_ms"], baseline, origin, clock, sleep, key=key)
        baseline = settle.pop("lowered", baseline)
        edge_overlap = False
        if sampler is not None and not sampler.edge("pre_end"):
            edge_overlap = _facade("_edge_still_busy", _edge_still_busy)(sampler, clock, sleep)
        times["pre"] = (t_pre0, clock())
        # ── idle and measured ──
        session.sync()
        if sampler is not None:
            sampler.mark("run")
        hooks.host_gap(clock, sleep)
        markers = int(dev.get("markers", _facade("PHASED_DEFAULT_MARKERS", PHASED_DEFAULT_MARKERS)))
        final = session._phased_run(
            normalized, launches_per_interval=counts["launches_per_interval"],
            intervals=counts["intervals"], trailing_every=counts["trailing_every"],
            pilot_s=pilot["t_s"], markers=markers, idle=idle,
            sampled_queries=bool(dev.get("sampled_queries")),
            on_progress=hooks.on_progress if ("sigstop" in dev or "force_refill" in dev)
            else None,
            stall=stall, hold_s=hooks.hold_s(), boundary=dev.get("boundary", "event"))
        hooks.finish(final)
        if sampler is not None:
            sampler.edge("final")
        # ── post ──
        if sampler is not None:
            sampler.mark("post")
        t_post0 = clock()
        if settings["post_ms"]:
            sleep(settings["post_ms"] / 1e3)
        if sampler is not None:
            sampler.edge("post_end")
        times["post"] = (t_post0, clock())
        stack.close()
        # ── teardown ──
        if sampler is not None:
            sampler.mark("teardown")
        t_td0 = clock()
        end_fps = fingerprint() if fingerprint is not None else None
        hooks.read_back(readback)
        if check is not None:
            check["prepare"]()
            session.start_timing()
            launch_once()
            check["ms"] = session.end_timing(sync=True)
        times["teardown"] = (t_td0, clock())
    finally:
        stack.close()
        if sampler is not None:
            with contextlib.suppress(Exception):   # advisory: a sampler that fails to stop
                sampler.stop()

    body = sampler.phased_body() if sampler is not None else None
    series = series_from_raw(body) if body is not None else Series()
    marks = final["markers_open"] + final["markers_close"]
    raw_fit = fit_clock([(m["launch_before_ns"], m["sync_after_ns"], m["globaltimer_ns"])
                         for m in marks])
    fit, fit_rejected = usable_fit(raw_fit)
    idle_rec = gpu_state.decode_record(final["idle_record"]) if final["idle"] else None
    timer = timer or {"tick_us": None, "visible_us": None,
                      "src": "no event-timer facts were given"}
    step = globaltimer or {"step_us": None, "src": "no %globaltimer step was given"}
    side = final.get("boundary") == "side_marker"
    intervals, basis, edges = phased_intervals(final, fit, origin, idle_record=idle_rec,
                                               no_fit_why=fit_rejected,
                                               tick_us=timer["tick_us"],
                                               step_us=step["step_us"])
    block, flat = _phased_block(
        settings=settings, final=final, series=series, body=body, fit=fit, basis=basis,
        raw_fit=raw_fit, fit_rejected=fit_rejected, timer=timer,
        intervals=intervals, edges=edges, idle_rec=idle_rec, origin=origin, times=times,
        pilot=pilot, counts=counts, settle=settle, baseline=baseline, loads=loads,
        edge_overlap=edge_overlap, step=step,
        sampler=sampler, pool_info=pool_info, session=session, data=data,
        first=_checksum(first_fps), end=_checksum(end_fps), hooks=hooks)
    block["schema"] = SCHEMA
    gpu_ms_total = block["measured"]["gpu_ms"]
    count_phased_gpu_ms(session, gpu_ms_total)
    out = phased_classic(intervals, launches_total=block["measured"]["launches"],
                         gpu_ms_total=gpu_ms_total,
                         resolution_src=step["src"] if side else timer["src"],
                         chain_divides_tick=None if side else timer.get("chain_divides_tick"),
                         kind="globaltimer-markers" if side else "cuda-events")
    out["l2_start"] = "warm"
    out["l2_mode"] = "none"
    out["l2_between_launches"] = ("the L2 and the outputs the launch before it left; the "
                                  "first measured launch follows setup's warm-up and pilot")
    if check is not None and "ms" in check:
        out["check_launch_us"] = check["ms"] * 1000.0
    out["phased"] = block
    if sampler is None:
        out["power"] = dict(sampler_status or {"unavailable": "no sampler"})
    else:
        if raw:
            flat["raw"] = sampler.phased_raw(extra=_raw_extra(block, final, fit, origin))
        out["power"] = flat
    out["sm_clock_mhz"] = _sm_clock_of(series, edges)
    return out
