"""Reading ``kbox run`` results: the fail-closed echo checks, the printed
summary, and the pooled-round verdicts and guards of a remote A/B."""
from __future__ import annotations

from typing import TYPE_CHECKING

from rsi_core.wire import decode_bytes
from kerneltools.ab_verdict import (
    bench_verify_failure, event_quantum_us, gpu_facts, pool_rounds, timer_summary,
)
# The echo check lives in run_echoes (no KernelBox client import); summaries keep reading it here.
from kerneltools.run_echoes import BENCH_FIELDS, check_echoes
from kerneltools.power import arm_clock_mhz, clock_rule, finite_number, round_clock_mhz

from ._remote_launch import (
    CLOCK_GUARD_FRAC, ELEM_BYTES, RemoteRunError, WORKER_DEFAULT_EVAL_TIMEOUT_S,
    redact,
)

if TYPE_CHECKING:
    from .remote_run import Remote


# ── reading a result ──────────────────────────────────────────────────


def ran(result: dict) -> bool:
    """Did the item launch and read its outputs back?"""
    return (result.get("mode") != "gpu_run_cubin_error"
            and isinstance(result.get("outputs"), list)
            and bool(result["outputs"]))


def item_error(result: dict, item: dict, env: dict) -> str:
    """One redacted line for a failed item, leading with the verdict, so a
    watchdog kill never reads as a hang."""
    err = str(result.get("error") or bench_verify_failure(result) or "the item failed without an error text")
    etype = str(result.get("error_type") or "")
    if "Timeout" in etype or "timed out" in err.lower():
        sent = item.get("eval_timeout_s")
        cap = env.get("eval_timeout_cap_s")
        limit = (f"{cap:g} s (the server's cap for background callers)"
                 if cap is not None else f"{sent:g} s (eval_timeout_s)"
                 if sent is not None else
                 f"{WORKER_DEFAULT_EVAL_TIMEOUT_S:g} s (the worker default; "
                 "raise it with --eval-timeout)")
        return redact(f"killed by the per-launch watchdog after {limit}: {err}")
    return redact(err)


def gpu_of(result: dict) -> dict:
    g = result.get("gpu")
    return g if isinstance(g, dict) else {}


def head_values(entry: dict, elem: str, limit: int):
    """The first elements of an output's inline bytes, or None when none came
    back or they are a slice past byte 0."""
    if not limit or entry.get("encoding") != "zlib+b64" or not entry.get("data") \
            or entry.get("return_offset"):
        return None
    import numpy as np
    from kerneltools import seed_patterns as sp
    raw = decode_bytes(entry["data"], encoding=entry["encoding"])
    eb = ELEM_BYTES[elem]
    arr = np.frombuffer(raw[: (len(raw) // eb) * eb][: limit * eb],
                        dtype=sp.ELEMS[elem][0])
    if elem == "bf16":
        arr = (arr.astype(np.uint32) << 16).view(np.float32)
    return [float(x) if arr.dtype.kind == "f" else int(x) for x in arr]


def _fmt_value(v) -> str:
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def fmt_time(ms: float) -> str:
    """Microsecond resolution: an edit moves 0.05 us."""
    if ms < 1.0:
        return f"{ms * 1000.0:.3f}us"
    if ms < 1000.0:
        return f"{ms:.4f}ms"
    return f"{ms / 1000.0:.3f}s"


TIMINGS_WITHHELD = ("an output failed its --expect: a 'faster' kernel with "
                    "wrong outputs is not faster")


def timer_step_ms(result: dict) -> float | None:
    """The timer step per launch in ms (the board's catalog tick over the
    launches per sample), or None: the ``quantum_ms`` the verdicts take."""
    b = result.get("benchmark") if isinstance(result, dict) else None
    if not isinstance(b, dict):
        return None
    q = timer_summary(b, gpu_facts(gpu_of(result))).get("quantum_us")
    return q / 1e3 if q else None


def apply_dither(sb: dict, b: dict, reference: dict, facts: dict | None,
                 twin: dict | None = None) -> None:
    """Turn a dithered item's times into the kernel's per launch: its robust
    mean less the reference item's. The raw numbers and the phase guard go
    under ``sb["dither"]``. With the null ``twin``, the launch's own gap and
    the kernel alone are split out too."""
    from kernelbox import phase_dither as pd
    raw = {k: sb[k] for k in ("median_us", "min_us", "mean_us", "mean_ci95_us",
                              "max_us", "iters") if k in sb}
    rb = reference.get("benchmark") if ran(reference) else None
    q = event_quantum_us(facts)
    if not isinstance(rb, dict) or not rb.get("iters"):
        sb["dither"] = {"raw": raw, "error": "the reference item (the dither "
                        "alone) did not run: these times are the dither's plus "
                        "the kernel's" + (": " + str(reference.get("error"))
                                          if reference.get("error") else "")}
        return
    tb = (twin.get("benchmark") if isinstance(twin, dict) and ran(twin) else None)
    tb = tb if isinstance(tb, dict) and tb.get("iters") else None
    pl = pd.per_launch(b, rb, tick_ms=q / 1e3 if q else None, twin_bench=tb)
    guard, row = pl["guard"], pl["row"]
    d = {"raw": raw, "reference_us": (pl["reference_ms"] or 0.0) * 1e3,
         "reference_se_us": (pl["reference_se_ms"] or 0.0) * 1e3,
         "guard": guard, "estimate": pl["estimate"]}
    for k in ("median", "min", "mean", "mean_ci95", "max"):
        sb[k + "_us"] = row[k + "_us"]
    sb["iters"] = row["iters"]
    # sub-tick only with a passing phase guard; else the times sit on the tick
    sb["dithered"] = pl["dithered"]
    d["outliers_dropped"] = row.get("outliers_dropped", 0)
    ko = pl["kernel_only"]
    if ko:
        sb["kernel_only_us"] = ko["kernel_only_us"]
        sb["launch_gap_us"] = ko["gap_us"]
        d["launch_gap_se_us"] = ko["gap_se_us"]
        d["kernel_only_se_us"] = ko["se_us"]
    elif twin is not None:
        d["twin_error"] = (twin["not_built"] if twin.get("not_built") else
                           "the null twin (the launch with no work) did not run"
                           + (": " + str(twin.get("error")) if twin.get("error") else "")
                           if tb is None else
                           "the phase guard did not pass" if not sb["dithered"] else
                           "the null twin's timing was not clean (far outliers, or its "
                           "samples did not spread)")
    sb["dither"] = d


def summary_headline(sb: dict, b: dict, dithered_item: bool) -> str:
    """The headline's words (``_bench_format.bench_headline``): the dithered
    time when the dither held, else the raw item's, with the guard's reason."""
    from kernelbox._bench_format import (DITHER_IN_SAMPLE, DITHER_SUBTRACTED,
                                         DITHER_UNSPREAD, bench_headline)
    timer = b.get("timer")
    start = b.get("l2_start")
    if start is None and b.get("l2_mode"):
        # a server that predates the l2_start echo
        from rsi_core.l2_policy import resolve_l2
        try:
            start = resolve_l2({"l2_mode": b["l2_mode"]})[0]
        except ValueError:
            start = None
    kw = dict(launches=b.get("launches_per_sample") or 1, l2_start=start,
              timer_kind=timer.get("kind") if isinstance(timer, dict) else None)
    d = sb.get("dither")
    if isinstance(d, dict) and not d.get("error"):
        if sb.get("dithered"):
            return bench_headline(dither=DITHER_SUBTRACTED, **kw)
        why = (d.get("guard") or {}).get("why")
        return bench_headline(dither=DITHER_UNSPREAD, guard_why=(
            str(why) if why else None), **kw)
    if isinstance(b.get("headline"), str) and b["headline"]:
        return b["headline"]
    # an older server: the same line built from its echoes
    return bench_headline(dither=DITHER_IN_SAMPLE if dithered_item else None,
                          **kw)


def summarize(env: dict, item: dict, launch: dict, remote: "Remote", *,
              kernel: str, head: int, nbytes: int | None = None,
              reference: dict | None = None,
              dither_note: str | None = None, twin: dict | None = None) -> dict:
    """The compact result of one ``kbox run`` item, echoes checked. A failed
    expected compare withholds the benchmark from the summary and ``env``.
    With a dither ``reference`` (and null ``twin``) the times are the
    kernel's per launch (:func:`apply_dither`)."""
    r = env["results"][0]
    g = gpu_of(r)
    s = {"ok": False, "status": "failed", "kernel": kernel,
         "boundary": remote.name,
         "priority": ("background" if remote.priority_sent else
                      "token class" if remote.priority == "none" else
                      "token class (the server takes no priority hint)"),
         "whole_step": bool(remote.whole_step_sent),
         "gpu": {k: g.get(k) for k in ("uuid", "device_name", "sm_arch",
                                       "num_sms", "l2_bytes")},
         # the launch as described: a dithered item's first step is the dither
         "launch": {k: launch["plan"]["steps"][0][k]
                    for k in ("grid", "block", "smem")},
         "queue_wait_s": env.get("queue_wait_s"),
         "duration_s": env.get("duration_s"),
         "submission_id": env.get("submission_id")}
    if g.get("note"):
        # the server's word that the board is not the asked type's
        s["gpu"]["note"] = g["note"]
    if env.get("eval_timeout_cap_s") is not None:
        s["eval_timeout_cap_s"] = env["eval_timeout_cap_s"]
    if not ran(r):
        s["error"] = item_error(r, item, env)
        return s
    check_echoes(r, item, launch["meta"])
    m = r.get("math")
    if isinstance(m, dict) and isinstance(m.get("flags"), list):
        # the worker's flags, with this CLI's own way to turn fast math off
        from rsi_core.mathmode import math_mode
        s["math"] = math_mode(m["flags"], opt_out="--no-fast-math")
    compares = (r.get("compare") or {}).get("outputs") or []
    outs = []
    for i, (m, e) in enumerate(zip(launch["meta"], r["outputs"])):
        o = {"name": m["name"], "elem": m["elem"], "count": m["count"],
             "sha256": e.get("sha256"),
             "head": head_values(e, m["elem"],
                                 m["read_back"] if m.get("read_back") is not None
                                 else head)}
        c = compares[i] if i < len(compares) else None
        if isinstance(c, dict):
            o["expected"] = {k: c.get(k) for k in (
                "ok", "max_abs", "max_rel", "failed_elements", "atol", "rtol")}
        outs.append(o)
    s["outputs"] = outs
    if r.get("warnings"):
        # the server's word that a step zeroed seeded outputs
        s["warnings"] = [str(w) for w in r["warnings"]]
    facts = gpu_facts(g)
    if facts:
        s["gpu"]["facts"] = facts
    mismatch = r.get("ok") is not True
    if mismatch:
        verify_fail = bench_verify_failure(r)
        b = r.pop("benchmark", None)
        if b is not None:
            r["benchmark_withheld"] = True
            s["timings_withheld"] = verify_fail or TIMINGS_WITHHELD
            if isinstance(b, dict) and b.get("verify") is not None:
                r["benchmark_verify"] = b["verify"]     # kept for --json
    elif isinstance(r.get("benchmark"), dict):
        b = r["benchmark"]                 # its ms fields passed check_echoes
        s["benchmark"] = {k + "_us": b[k + "_ms"] * 1e3 for k in (
            "median", "min", "mean", "mean_ci95", "max")}
        s["benchmark"].update(iters=b["iters"], l2_mode=b.get("l2_mode"))
        s["benchmark"].update(timer_summary(b, facts))
        if reference is not None:
            apply_dither(s["benchmark"], b, reference, facts, twin=twin)
        elif dither_note:
            s["benchmark"]["not_dithered"] = dither_note
        s["benchmark"]["headline"] = summary_headline(s["benchmark"], b,
                                                      reference is not None)
        # power numbers, or why there are none (None: an older server)
        s["benchmark"]["power"] = b.get("power")
        if nbytes is not None:
            # a roof is the work's, not the launch gap
            sb = s["benchmark"]
            ko = sb.get("kernel_only_us")
            alone = isinstance(ko, (int, float)) and ko > 0
            sb["roof"] = roof_of(nbytes, (ko if alone else sb["median_us"]) / 1e6, facts)
            if alone:
                sb["roof"]["time"] = "kernel alone"
    s["ok"] = not mismatch
    s["status"] = "mismatch" if mismatch else "ok"
    return s


def roof_of(nbytes: int, seconds: float, facts: dict | None) -> dict:
    """``--bytes``: GB/s and percent of the copy roof and DRAM peak."""
    from kerneltools.gpu_catalog import roof_report
    wrapped = ({k: {"value": v} for k, v in facts.items()} if facts else None)
    return roof_report(int(nbytes), seconds, wrapped)


def math_line(rec: dict) -> str:
    """``math: fast-math (--use_fast_math) · opt out: --no-fast-math`` for a build's math
    record (rsi_core.mathmode.math_mode)."""
    label = {"fast": "fast-math", "ieee": "IEEE", "mixed": "mixed-math"}[rec["mode"]]
    line = f"math: {label} ({' '.join(rec['flags']) or 'no math flags'})"
    return line + (f" · opt out: {rec['opt_out']}" if rec.get("opt_out") else "")


def render(s: dict) -> list:
    g = s["gpu"]
    gpu = (f"{g.get('device_name') or '?'} ({g.get('sm_arch') or '?'}, "
           f"{g.get('num_sms') or '?'} SMs) {g.get('uuid') or 'uuid ?'}")
    lines = [f"{s['status'].upper() if s['status'] != 'ok' else 'ok'}: "
             f"{s['kernel']} on {s['boundary']} · {gpu}"]
    ln = s["launch"]
    lines.append("launch: grid %s · block %s · smem %d · %s line · queue "
                 "%.2f s · server %.2f s" % (
                     ",".join(map(str, ln["grid"])),
                     ",".join(map(str, ln["block"])), ln["smem"],
                     s["priority"], s.get("queue_wait_s") or 0.0,
                     s.get("duration_s") or 0.0))
    if g.get("note"):
        lines.append(f"gpu note: {g['note']}")
    if s.get("math"):
        lines.append(math_line(s["math"]))
    if s.get("error"):
        lines.append(f"error: {s['error']}")
    for o in s.get("outputs") or []:
        line = (f"out {o['name']} {o['elem']}[{o['count']}] "
                f"sha256 {(o['sha256'] or '?')[:16]}")
        if o["head"] is not None:
            line += " [" + ", ".join(_fmt_value(v) for v in o["head"]) + (
                ", ...]" if len(o["head"]) < o["count"] else "]")
        ex = o.get("expected")
        if ex:
            line += (" · expected %s (max_abs %s, max_rel %s, %s bad)" % (
                "PASS" if ex["ok"] else "FAIL", _fmt_value(ex["max_abs"]),
                _fmt_value(ex["max_rel"]), ex["failed_elements"]))
        lines.append(line)
    for w in s.get("warnings") or []:
        lines.append("WARNING: " + w)
    if s.get("timings_withheld"):
        lines.append("timings withheld: %s" % s["timings_withheld"])
    b = s.get("benchmark")
    if b:
        if b.get("dithered"):
            d = b["dither"]
            lines.append("bench: per launch %s ± %s (ci95; phase-dithered mean, "
                         "the dither alone subtracted) · %d samples%s · l2 %s" % (
                             fmt_time(b["mean_us"] / 1e3),
                             fmt_time(b["mean_ci95_us"] / 1e3), b["iters"],
                             " (%d far outlier%s dropped)" % (
                                 d["outliers_dropped"],
                                 "s" if d["outliers_dropped"] > 1 else "")
                             if d.get("outliers_dropped") else "",
                             b.get("l2_mode")))
            if b.get("kernel_only_us") is not None:
                lines.append("split: kernel alone %s ± %s + launch gap %s ± %s (the "
                             "gap: the same launch with no work, its null twin, less "
                             "the dither alone); compare kernels across launch "
                             "configs, and against a roof, on the kernel alone" % (
                                 fmt_time(b["kernel_only_us"] / 1e3),
                                 fmt_time(1.96 * d.get("kernel_only_se_us", 0.0) / 1e3),
                                 fmt_time(b["launch_gap_us"] / 1e3),
                                 fmt_time(1.96 * d.get("launch_gap_se_us", 0.0) / 1e3)))
            elif d.get("twin_error"):
                lines.append("split: launch gap not measured (%s): the time per "
                             "launch includes the launch's own (~0.7 us plain, ~2 us "
                             "cooperative)" % d["twin_error"])
        else:
            lines.append("bench: median %s · min %s · mean %s ± %s (ci95) · %d "
                         "samples · l2 %s" % (
                             fmt_time(b["median_us"] / 1e3),
                             fmt_time(b["min_us"] / 1e3),
                             fmt_time(b["mean_us"] / 1e3),
                             fmt_time(b["mean_ci95_us"] / 1e3),
                             b["iters"], b.get("l2_mode")))
            if (b.get("dither") or {}).get("error"):
                lines.append("dither: %s" % b["dither"]["error"])
        lines.append("timer: " + timer_line(b))
        if b.get("headline"):
            lines.append("headline: " + b["headline"])
        lines.append("power: " + power_line(b.get("power")))
        if b.get("l2_note"):
            lines.append("WARNING: " + b["l2_note"])
        roof = b.get("roof")
        if roof:
            parts = ["%.0f GB/s" % roof["achieved_gbps"]]
            if "pct_of_copy_roof" in roof:
                parts.append("%.1f%% of the %g GB/s copy roof"
                             % (roof["pct_of_copy_roof"], roof["copy_roof_gbps"]))
            if "pct_of_dram_peak" in roof:
                parts.append("%.1f%% of the %g GB/s DRAM peak"
                             % (roof["pct_of_dram_peak"], roof["dram_peak_gbps"]))
            if len(parts) == 1:
                parts.append("no roof known for this GPU (kbox_help('machine'))")
            lines.append("roof: %s bytes%s -> %s%s" % (
                roof["bytes"], " in the kernel alone" if roof.get("time") else "",
                " · ".join(parts),
                " · WARNING: " + roof["over_roof"] if roof.get("over_roof") else ""))
    if s.get("eval_timeout_cap_s") is not None:
        lines.append(f"watchdog: the server capped eval_timeout_s to "
                     f"{s['eval_timeout_cap_s']:g} s per launch (background "
                     "caller)")
    if s.get("schedule"):
        # the verdict store's word (information: the cubin runs anyway)
        lines.append(f"schedule: {s['schedule']['line']}")
    return lines


def timer_line(b: dict) -> str:
    """How a benchmark was timed and what it can resolve."""
    n = b.get("launches_per_sample")
    q = b.get("quantum_us")
    if n is None:
        head = ("one launch per event pair (this server predates "
                "benchmark.launches)")
    elif n == 1:
        head = "one launch per event pair"
        if b.get("l2_start") in ("full-clean", "full-dirty"):
            head += " (%s: a chain would start only its first launch there)" % (
                b["l2_start"])
    else:
        head = "%d back-to-back launches per event pair, stats per launch" % n
    dg = (b.get("dither") or {}).get("guard") or {}
    fallback = dg.get("fallback")
    if b.get("dither") and not b.get("dithered") and fallback != "medians" \
            and not b["dither"].get("error"):
        head += (" · phase-dithered, but the samples did not spread (%s): these "
                 "per-launch times sit on the %s tick like an undithered one" % (
                     dg.get("why") or "the phase guard failed",
                     fmt_time(q / 1e3) if q else "timer's"))
    elif fallback == "medians":
        head += (" · phase-dithered, but judged on medians (the spin alone, %s, "
                 "subtracted), which sit on the %s tick: %s" % (
                     fmt_time((b["dither"].get("reference_us") or 0.0) / 1e3),
                     fmt_time(q / 1e3) if q else "timer's",
                     b["dither"]["guard"].get("why")))
    elif b.get("dithered"):
        d = b.get("dither") or {}
        g = d.get("guard") or {}
        head += (" · phase-dithered: a %s spin runs first inside the pair, "
                 "so each sample ends on a new phase of the %s tick and the "
                 "mean resolves below it; the spin alone (%s) is subtracted, "
                 "so this is the kernel's time per launch as in a stream "
                 "(its run plus the gap between two launches)" % (
                     "1-3 tick", fmt_time(q / 1e3) if q else "timer's",
                     fmt_time(d.get("reference_us", 0.0) / 1e3)))
        if g.get("ok") is False:
            head += " · WARNING: " + str(g.get("why"))
        elif g.get("ok") is None and g.get("why"):
            head += " · phase not checked (%s)" % g["why"]
    elif q is not None:
        head += " · timer step %s per launch" % fmt_time(q / 1e3)
        if b.get("not_dithered"):
            head += " (not dithered: %s)" % b["not_dithered"]
        if (n or 1) == 1 and q >= 1.0:
            head += (" (a difference under one step reads as 0 or 1 step: "
                     + ("--l2-start warm chains launches for a warm-L2 time; "
                        "ktime or NCU time the kernel alone)" if n == 1 else
                        "a server with benchmark.launches chains launches)"))
    elif b.get("quantum_unknown"):
        head += " · timer step unknown (%s)" % b["quantum_unknown"]
    if b.get("l2_between_launches"):
        head += (" · l2_start applies to each sample's first launch; "
                 "launches 2..N start from the L2 the one before left")
    v = b.get("verified")
    cu = b.get("check_launch_us")
    head += (" · checked: the launch after the timed ones reproduced the "
             "outputs" + (" (it took %s, one launch per event pair%s)"
                          % (fmt_time(cu / 1e3), ", the dither included"
                             if b.get("dither") or b.get("dither_ran") else "")
                          if cu is not None else "")
             if v is True else
             " · not checked (%s)" % (b.get("verify_skipped") or "verify off")
             if v is None and "verified" in b else
             " · not checked (this server predates benchmark.verify)"
             if "verified" not in b else "")
    if v is True and b.get("verify_warning"):
        head += " · WARNING: " + str(b["verify_warning"])
    clk = b.get("sm_clock_mhz")
    if isinstance(clk, dict) and clk.get("after") is not None:
        head += " · sm clock %s->%s MHz" % (clk.get("before"), clk.get("after"))
    elif isinstance(clk, dict) and clk.get("unavailable"):
        head += " · sm clock unavailable (%s)" % clk["unavailable"]
    return head


# ── pooled timing rounds (the remote A/B) ────────────────────────────


DEFAULT_MIN_SPEEDUP = 1.01


def promote_verdict(stats_a: list, stats_b: list, *,
                    min_speedup: float = DEFAULT_MIN_SPEEDUP,
                    quantum_ms: float | None = None,
                    guards: dict | None = None,
                    checked: bool | None = None,
                    dither: dict | None = None) -> dict:
    """Should a climb keep candidate B over baseline A? CompileIQ's validator
    (docs/COMPILEIQ.md "Evidence") on fresh rounds, never the ones that
    selected B: a climb keeping the best of many verdicts keeps noise.

    One sample per round (each arm's round median). B is promoted only when
    the lower end of the 99% Student-t interval of the paired log speedup
    exceeds ``min_speedup``, over at least 4 rounds. Blocked when the timer
    step ``quantum_ms`` cannot resolve the minimum effect, a guard flagged,
    ``checked`` is false, or every ratio is equal (zero spread bounds
    nothing). With ``quantum_ms`` each ratio moves one step per arm toward
    the baseline first: the step's error is systematic, so rounds do not
    average it out. A ``dither`` guard with ``ok`` true spreads samples over
    the tick's phase, so the plain bound applies; ``ok`` false falls back to
    the step rule, and blocks without a known step.

    Returns ``{promote, speedup, speedup_ci99, lower_bound, min_speedup,
    rounds, method, why}`` (+ ``lower_bound_timer_adjusted``, ``blocked``)."""
    from kernelbox.compileiq import holdout_summary
    if not isinstance(min_speedup, (int, float)) or not min_speedup >= 1.0:
        raise ValueError("min_speedup must be a number >= 1.0")
    pairs = [(float(a["median_ms"]), float(b["median_ms"]))
             for a, b in zip(stats_a, stats_b)]
    out = {"promote": False, "min_speedup": float(min_speedup),
           "rounds": len(pairs)}
    if len(pairs) < 4 or any(a <= 0 or b <= 0 for a, b in pairs):
        out["why"] = ("needs at least 4 fresh rounds with positive medians "
                      f"(got {len(pairs)}): rerun with --rounds 4 or more")
        return out
    h = holdout_summary(pairs, float(min_speedup))
    out.update(speedup=h["speedup"], speedup_ci99=h["speedup_ci99"],
               lower_bound=h["speedup_ci99"][0], method=h["method"],
               baseline_ms=h["baseline_us"], candidate_ms=h["candidate_us"])
    blocked = []
    lower = h["speedup_ci99"][0]
    dithered = isinstance(dither, dict) and dither.get("ok") is True
    if dithered:
        out["dithered"] = True
    elif isinstance(dither, dict):
        out["dither_fallback"] = dither.get("why") or "the phase guard did not pass"
        if not quantum_ms:
            blocked.append("the phase-dithered samples could not be trusted and "
                           "this board's timer step is unknown, so no step can be "
                           "taken from the bound")
    if quantum_ms and not dithered:
        effect_ms = (1.0 - 1.0 / float(min_speedup)) * h["baseline_us"]
        out["min_effect_ms"] = effect_ms
        if quantum_ms > effect_ms:
            blocked.append("the timer step per launch (%s) is larger than the "
                           "minimum effect (%s at %.3gx): time more launches "
                           "per sample" % (fmt_time(quantum_ms),
                                           fmt_time(effect_ms), min_speedup))
        # move every paired round one step toward the baseline
        if all(a > quantum_ms for a, _ in pairs):
            lower = holdout_summary(
                [(a - quantum_ms, b + quantum_ms) for a, b in pairs],
                float(min_speedup))["speedup_ci99"][0]
        else:
            lower = 0.0
        out["lower_bound_timer_adjusted"] = lower
    # the mean-time ratio must show the minimum too: a geometric mean of
    # ratios rewards a candidate whose rounds swing while its mean is slower
    am = sum(a for a, _ in pairs) / sum(b for _, b in pairs)
    out["mean_ratio"] = am
    if am <= float(min_speedup):
        blocked.append("the arms' mean times over the rounds are %.4gx apart, "
                       "not above the minimum %.4gx" % (am, min_speedup))
    if len({round(a / b, 12) for a, b in pairs}) == 1:
        blocked.append("every round's ratio is the same (%.4fx): the medians "
                       "sit on the timer's step, so their spread bounds "
                       "nothing; time more launches per sample"
                       % (pairs[0][0] / pairs[0][1]))
    if checked is False:
        blocked.append("the timed launches were not checked (a kernel that "
                       "skips work after its first launch would read as "
                       "fast): use a server with benchmark.verify, and keep "
                       "verify on")
    for name, g in (guards or {}).items():
        if isinstance(g, dict) and g.get("flagged"):
            blocked.append("%s guard: %s" % (name, g.get("why") or "flagged"))
    if blocked:
        if out.get("dither_fallback"):
            blocked.append("not dithered: " + out["dither_fallback"])
        out["why"] = "; ".join(blocked)
        out["blocked"] = blocked
        return out
    passed = lower > float(min_speedup)
    out["promote"] = passed
    out["why"] = ("the 99%% lower bound %.4fx%s %s the minimum %.4gx"
                  % (lower, " (phase-dithered rounds)" if dithered else
                     " (less one timer step per arm)" if quantum_ms else "",
                     "clears" if passed else "does not clear", min_speedup))
    if out.get("dither_fallback"):
        out["why"] += "; not dithered: " + out["dither_fallback"]
    return out


# arm_clock_mhz and round_clock_mhz (imported above) are kerneltools.power's: one SM clock per
# round, the mean of its finite NVML samples around the timed launches, and an arm's median


def clock_guard(stats_a: list, stats_b: list, *,
                frac: float = CLOCK_GUARD_FRAC) -> dict:
    """Flag arms whose SM clocks differ by more than ``frac``: both the median
    paired gap and the gap between arm medians must exceed it. A clock that
    moves under both arms alike (an L4 power cap: 2.46% paired gap, arm
    medians 1988/1991 MHz) or arms that trade clocks each round leave the
    comparison fair. ``available`` false without per-item clocks. The rule is
    kerneltools.power.clock_rule over the rounds as they pair by position; this
    shapes its numbers into kbox's reply."""
    r = clock_rule(stats_a, stats_b, frac=frac)
    if not r["available"]:
        return {"available": False, "flagged": False,
                "why": "the server samples no clock per timed item "
                       "(capability run_cubin_bench_clock)"}
    out = {"available": True, "baseline_mhz": r["a_mhz"], "patched_mhz": r["b_mhz"],
           "diff_frac": r["diff_frac"], "max_diff_frac": r["max_diff_frac"],
           "arm_diff_frac": r["arm_diff_frac"], "limit_frac": frac, "flagged": r["flagged"]}
    if out["flagged"]:
        out["why"] = ("the arms' SM clocks differ by %.1f%% in the median "
                      "round (arm medians %.0f vs %.0f MHz), over %.0f%%"
                      % (100 * r["diff_frac"], r["a_mhz"], r["b_mhz"], 100 * frac))
    return out


def contention_guard(before: dict | None, after: dict | None, *,
                     submission_id: str | None, call_s: float,
                     since_end_s: float, envelope: dict | None = None) -> dict:
    """Flag timed rounds that may have shared the GPU: from the reply, an
    undrained co-tenant lease or yields/preempts between items; from
    ``gpu_queue`` reads before and after, a row running at both, or (with
    more than one slot) another holder whose ``running_ms`` reaches past the
    call's end. Rows are told apart by ``submission_id``; ``mine`` is
    unreliable on a shared token."""
    env = envelope if isinstance(envelope, dict) else None
    reads = isinstance(before, dict) and isinstance(after, dict)
    if env is None and not reads:
        return {"available": False, "flagged": False,
                "why": "gpu_queue could not be read before and after the call"}
    hits = []
    if env is not None:
        if env.get("lease_undrained"):
            hits.append("the co-tenant's GPU lease had not drained when the "
                        "batch started (lease_undrained %s)"
                        % env.get("lease_undrained"))
        for key, what in (("yields", "yielded to other work"),
                          ("preempts", "was preempted")):
            n = env.get(key)
            if isinstance(n, int) and not isinstance(n, bool) and n > 0:
                hits.append("the batch %s %d time(s) between its items"
                            % (what, n))
    out = {"available": True, "call_s": call_s}
    if reads:
        def others(q):
            return [e for e in q.get("entries") or () if isinstance(e, dict)
                    and e.get("state") == "running"
                    and (submission_id is None
                         or e.get("submission_id") != submission_id)]
        conc = (after.get("queue") or {}).get("concurrency")
        conc = conc if isinstance(conc, int) and not isinstance(conc, bool) \
            else None
        out["gpu_slots"] = conc
        ids_before = {e.get("id") for e in others(before)}
        for e in others(after):
            if e.get("id") in ids_before:
                hits.append("%s (%s) ran across the whole call"
                            % (e.get("tool"), e.get("submission_id") or e.get("id")))
            elif conc is None or conc > 1:
                ran_ms = e.get("running_ms")
                if isinstance(ran_ms, (int, float)) \
                        and ran_ms / 1e3 > since_end_s + 0.05:
                    hits.append("%s (%s, %s) was running %.1f s before the "
                                "reading, on a server with %s GPU slots"
                                % (e.get("tool"), e.get("actor"),
                                   e.get("submission_id") or e.get("id"),
                                   ran_ms / 1e3, conc or "an unknown number of"))
        hidden = after.get("hidden")
        if isinstance(hidden, int) and not isinstance(hidden, bool) and hidden:
            out["hidden_rows"] = hidden
    else:
        out["queue"] = "gpu_queue could not be read before and after the call"
    out.update(flagged=bool(hits), holders=hits)
    if hits:
        out["why"] = "; ".join(hits)
    return out


# kerneltools.power owns the rule; the old name stays bound, and remote_run re-exports it
_num = finite_number


def power_line(p) -> str:
    """One line for ``benchmark.power``: the numbers, or why there are none."""
    if p is None:
        return "not sampled (this server predates benchmark.power)"
    if not isinstance(p, dict):
        return f"unreadable ({p!r:.80})"
    if "off" in p:
        return f"off ({p['off']})"
    if "unavailable" in p:
        return f"unavailable ({p['unavailable']})"
    parts = []
    mean, top = _num(p.get("mean_w")), _num(p.get("max_w"))
    if mean is not None:
        parts.append("mean %.1f W" % mean + (", max %.1f W" % top if top is not None else ""))
    n = p.get("n")
    reads = "%s %s reading%s" % (n, p.get("counter") or "?", "" if n == 1 else "s")
    if _num(p.get("interval_ms")) is not None:
        reads += " every %.3g ms" % _num(p["interval_ms"])
    if _num(p.get("window_ms")) is not None:
        reads += " over %.1f ms" % _num(p["window_ms"])
    parts.append(reads)
    e_mj, e_w = _num(p.get("energy_mj")), _num(p.get("energy_mean_w"))
    if e_mj is not None:
        parts.append("energy %.3g J" % (e_mj / 1e3)
                     + (" (%.1f W over the window)" % e_w if e_w is not None else ""))
    elif e_w is not None:
        parts.append("energy counter %.1f W over the window" % e_w)
    if _num(p.get("busy")) is not None:
        parts.append("timed launches %.0f%% of the window" % (100 * _num(p["busy"])))
    if isinstance(p.get("throttle"), list) and p["throttle"]:
        parts.append("throttled: " + ", ".join(map(str, p["throttle"])))
    line = " · ".join(parts)
    if p.get("note"):
        line += " · note: " + str(p["note"])
    raw = p.get("raw")
    if isinstance(raw, dict):
        art = raw.get("artifact") if isinstance(raw.get("artifact"), dict) else None
        line += (" · raw: artifact %s item %s" % (art.get("id"), raw.get("item"))
                 if art and art.get("id") else
                 " · raw: %s" % (raw.get("unavailable") or raw.get("store_error")
                                 or "inline"))
    return line
