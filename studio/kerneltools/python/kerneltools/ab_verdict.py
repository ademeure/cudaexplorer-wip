"""The A/B timing verdict kbox judges by and the facts it reads. KernelBox's client
(``kernelbox.remote_run`` re-exports every name), its MCP server (``mcp/vs_reference.py``) and
KernelScope's timing verdict (``lineinfo_split/serve/timing_verdict.py``) all judge with these
functions."""
from __future__ import annotations

import math

from kerneltools.power import finite_number


def bench_verify_failure(result: dict) -> str | None:
    """One line when the server's post-timing check launch disagreed, else None."""
    check = timed_launch_check(result)
    return check["why"] if check["ok"] is False else None


def _failed_check_reason(v: dict) -> str:
    outputs = v.get("outputs")
    if not isinstance(outputs, (list, tuple)):
        outputs = ()
    bad = [r for r in outputs if isinstance(r, dict) and r.get("ok") is False]
    def one(r):
        against = r.get("against")
        if against == "first_launch_bytes":
            return "%s wrong words vs the first launch" % r.get("wrong_words")
        if against == "first_launch_fingerprint":
            return "differs from the first launch"
        if against == "expected":
            return "%s elements off its expected" % r.get("failed_elements")
        return r.get("why") or "not judged"
    rw = v.get("rewrite") if isinstance(v.get("rewrite"), dict) else {}
    if not bad and rw.get("ok") is False:
        if rw.get("unwritten"):
            line = ("a launch from the outputs the timed launches leave did not "
                    "write %s of %s sampled elements the first launch wrote: the "
                    "timed launches skipped work, so the timings are withheld"
                    % (rw.get("unwritten"), rw.get("reset_elements")))
        else:
            line = ("read-write outputs %s, put back to their start state with "
                    "the other outputs as the timed launches left them, were "
                    "left there by a launch: the timed launches skipped work, "
                    "so the timings are withheld" % rw.get("read_write"))
        return line + ("; " + str(v["hint"]) if v.get("hint") else "")
    what = ", ".join("output %s: %s" % (r.get("output"), one(r))
                     for r in bad) or "an output"
    line = ("the checked launch after the timed launches did not reproduce "
            "the outputs (%s): the timed launches may have skipped the work, "
            "so the timings are withheld" % what)
    if v.get("hint"):
        line += "; " + str(v["hint"])
    return line


def timed_launch_check(result: dict) -> dict:
    """Were one result's timed launches checked (``benchmark.verify``), and did the check
    pass? The server's extra launch from the start state catches a kernel that keeps
    ``__device__`` state and skips its work after launch 1. Returns ``{"checked", "ok",
    "why", "check_launch_us"}``: checked and ok (outputs reproduced, or vary run to run
    with a ``warning``); checked, not ok (timings withheld, ``why`` names outputs); not
    checked (``why``: an older server, verify off, or an unrestorable output), whose
    timings a climb must not promote on. Not caught: skipping work only when outputs
    already hold the answer, inside a chain."""
    b = result.get("benchmark") if isinstance(result, dict) else None
    v = b.get("verify") if isinstance(b, dict) else None
    if not isinstance(v, dict) and isinstance(result, dict):
        v = result.get("benchmark_verify")     # summarize() moved it here
    if not isinstance(v, dict):
        why = ("the result carries no benchmark" if not isinstance(b, dict)
               else "this server predates the check (no benchmark.verify)")
        return {"checked": False, "ok": None, "why": why,
                "check_launch_us": None}
    us = finite_number(v.get("check_launch_us"))
    if type(v.get("ok")) is not bool:
        # skipped: no check ran; unchecked: it ran but cannot vouch (a
        # chain on plan-written seeds).
        return {"checked": False, "ok": None,
                "why": str(v.get("skipped") or v.get("unchecked")
                           or "the check did not run"),
                "check_launch_us": us}
    if v["ok"] is True and v.get("rewrite_unchecked"):
        # The check passed, but the state the timed launches leave could not be probed.
        return {"checked": False, "ok": None,
                "why": str(v["rewrite_unchecked"]), "check_launch_us": us}
    if v["ok"] is True:
        out = {"checked": True, "ok": True, "why": None, "check_launch_us": us}
        if v.get("warning"):
            out["warning"] = str(v["warning"])
        return out
    return {"checked": True, "ok": False,
            "why": _failed_check_reason(v),
            "check_launch_us": us}


def gpu_facts(gpu: dict) -> dict | None:
    """The board's device facts: the result's ``gpu.facts``, else this checkout's catalog
    matched by ``gpu.device_name`` (never by arch: editions share one). No board name, no facts."""
    f = gpu.get("facts")
    if isinstance(f, dict) and f:
        return dict(f)
    dev = gpu.get("device_name")
    if not isinstance(dev, str) or not dev.strip():
        return None
    try:
        from kerneltools.gpu_catalog import device_facts
        facts = device_facts(device_name=dev,
                             gpu_type=gpu.get("gpu_type_requested"))
    except Exception:
        facts = None
    return ({k: v["value"] for k, v in facts.items() if k != "device_name"}
            if facts else None)


def event_quantum_us(facts: dict | None):
    """The GPU's completion tick for one launch per event pair (us), or None."""
    t = (facts or {}).get("event_timer")
    q = t.get("isolated_launch_quantum_us") if isinstance(t, dict) else None
    return float(q) if isinstance(q, (int, float)) and q > 0 else None


def isolated_overhead_us(facts: dict | None):
    """The most one launch per event pair adds to the kernel's time (us): a null kernel's time
    plus one completion tick. None when the catalog lacks either."""
    t = (facts or {}).get("event_timer")
    t = t if isinstance(t, dict) else {}
    vals = [t.get("null_kernel_isolated_us"), t.get("isolated_launch_quantum_us")]
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
           for v in vals):
        return float(vals[0]) + float(vals[1])
    return None


def timer_summary(b: dict, facts: dict | None) -> dict:
    """How a benchmark was timed: launches per sample, the per-launch timer step, the check
    launch and clock samples. The step is the board's completion tick over launches per
    sample; a board without a known tick gets none (``quantum_unknown``: event resolution is
    not the step), nor does a chain on a GPU where chains do not divide the tick
    (``chain_divides_tick: false``)."""
    n = b.get("launches_per_sample")
    out = {"launches_per_sample": n}
    if b.get("l2_start") is not None:
        out["l2_start"] = b["l2_start"]
    if b.get("l2_prep") is not None:
        out["l2_prep"] = b["l2_prep"]     # which prep made the time
    q = event_quantum_us(facts)
    res = (b.get("timer") or {}).get("resolution_us")
    if isinstance(res, (int, float)):
        out["event_resolution_us"] = res
    per = n if isinstance(n, int) and not isinstance(n, bool) and n >= 1 else 1
    t = (facts or {}).get("event_timer")
    if q is not None and per > 1 and isinstance(t, dict) \
            and t.get("chain_divides_tick") is False:
        out["quantum_unknown"] = (
            "a chain of launches does not divide this GPU's completion tick on "
            "every board (the GPU catalog's event_timer, kbox_help('machine')): "
            f"the step per launch of {per} chained launches is unknown")
    elif q is not None:
        out["quantum_us"] = q / per
        out["quantum_source"] = (
            "the GPU's completion tick / launches per sample" if n is not None
            else "the GPU's completion tick (the server times one launch "
                 "per event pair)")
    else:
        out["quantum_unknown"] = ("this GPU's completion tick is not in the "
                                  "GPU catalog (kbox_help('machine'))")
    if b.get("l2_between_launches"):
        out["l2_between_launches"] = b["l2_between_launches"]
    if isinstance(b.get("verify"), dict):
        check = timed_launch_check({"benchmark": b})
        out["verified"] = check["ok"]
        if not check["checked"]:
            out["verify_skipped"] = check["why"]
        if check["check_launch_us"] is not None:
            out["check_launch_us"] = check["check_launch_us"]
        if check.get("warning"):
            out["verify_warning"] = check["warning"]
    clk = b.get("sm_clock_mhz")
    if isinstance(clk, dict):
        out["sm_clock_mhz"] = clk
    if b.get("l2_note"):
        # The server's word that the time reads high or is not a DRAM figure.
        out["l2_note"] = str(b["l2_note"])
    return out


def median_of(sorted_values):
    """The true median of a sorted list (the old upper-middle pick misreported even counts)."""
    n = len(sorted_values)
    mid = n // 2
    if n % 2:
        return sorted_values[mid]
    return (sorted_values[mid - 1] + sorted_values[mid]) / 2.0


def pool_rounds(stats: list) -> dict:
    """Pool one arm's rounds: mean, variance and ci95 pool exactly; the
    median is the median of round medians."""
    ns = [int(s["iters"]) for s in stats]
    n = sum(ns)
    mean = sum(k * s["mean_ms"] for k, s in zip(ns, stats)) / n
    ss = sum((k - 1) * s["variance_ms2"] + k * (s["mean_ms"] - mean) ** 2
             for k, s in zip(ns, stats))
    var = ss / (n - 1) if n > 1 else 0.0
    out = {"median_ms": median_of(sorted(s["median_ms"] for s in stats)),
           "min_ms": min(s["min_ms"] for s in stats),
           "max_ms": max(s["max_ms"] for s in stats),
           "mean_ms": mean, "variance_ms2": var,
           "mean_ci95_ms": 1.96 * math.sqrt(var / n) if n else 0.0,
           "iters": n, "rounds": len(stats)}
    for k in ("median", "min", "max", "mean", "mean_ci95"):
        out[k + "_us"] = out[k + "_ms"] * 1000.0
    return out


# Two-sided 95% Student t critical values by degrees of freedom.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
        7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131,
        20: 2.086, 30: 2.042}


def t95(df: int) -> float:
    """The 95% two-sided t value at the nearest tabled df below (wider, never narrower)."""
    if df < 1:
        raise ValueError("t95 needs df >= 1")
    if df > 30:
        return 1.96
    return _T95[max(k for k in _T95 if k <= df)]


def paired_noise(stats_a: list, stats_b: list):
    """The noise an A-B mean difference must beat, ``(half_width_ms, method)``. Rounds run A
    and B back to back, so common drift cancels: with 2+ rounds the larger of the t95
    half-width of per-round differences and the iterations' ci95 in quadrature over the rounds;
    with one, the summed ci95s."""
    k = len(stats_a)
    if k < 2:
        return (stats_a[0]["mean_ci95_ms"]
                + stats_b[0]["mean_ci95_ms"]), "summed ci95"
    d = [a["mean_ms"] - b["mean_ms"] for a, b in zip(stats_a, stats_b)]
    md = sum(d) / k
    sd = math.sqrt(sum((x - md) ** 2 for x in d) / (k - 1))
    paired = t95(k - 1) * sd / math.sqrt(k)
    within = math.sqrt(sum(a["mean_ci95_ms"] ** 2 + b["mean_ci95_ms"] ** 2
                           for a, b in zip(stats_a, stats_b))) / k
    if paired >= within:
        return paired, "paired rounds, t95"
    return within, "per-iteration ci95"


def paired_verdict(stats_a: list, stats_b: list, *,
                   quantum_ms: float | None = None,
                   dithered: bool = False) -> dict:
    """The remote A/B verdict from interleaved rounds (A baseline, B patched).

    The difference is the mean of per-round A-B mean differences (every round counts once; an
    iteration-weighted pool mixes arms in different proportions). ``call`` is PARITY within the
    noise, FASTER or SLOWER outside it, INCONCLUSIVE with no noise estimate (one round of one
    launch, or zero noise against a nonzero difference). Also ``speedup_median``,
    ``delta_median_ms``, ``delta_mean_ms``, ``noise_ms``, ``within_noise``. The noise is never
    below ``quantum_ms``, the per-launch timer step: a difference inside one step is PARITY
    with ``within_quantum``. ``dithered`` rounds already carry the step's error in their
    spread, so there is no floor."""
    k = len(stats_a)
    delta = sum(a["mean_ms"] - b["mean_ms"] for a, b in zip(stats_a, stats_b)) / k
    ratios = sorted(a["median_ms"] / b["median_ms"] for a, b in zip(stats_a, stats_b)
                    if b["median_ms"])
    v = {"speedup_median": median_of(ratios) if ratios else None,
         "delta_median_ms": median_of(sorted(a["median_ms"] - b["median_ms"]
                                              for a, b in zip(stats_a, stats_b))),
         "delta_mean_ms": delta, "rounds": k,
         "round_speedups": [a["median_ms"] / b["median_ms"] if b["median_ms"] else None
                            for a, b in zip(stats_a, stats_b)]}
    if k == 1 and min(int(stats_a[0]["iters"]), int(stats_b[0]["iters"])) < 2:
        v.update(call="INCONCLUSIVE", noise_ms=None, noise_method=None,
                 within_noise=None,
                 inconclusive="one round timed a single launch of a cubin, which "
                              "gives no variance estimate: rerun with --rounds 4 "
                              "(2 at least), or a --benchtime that fits several "
                              "launches per round")
        return v
    noise, method = paired_noise(stats_a, stats_b)
    if dithered:
        v["dithered"] = True
        if quantum_ms:
            v["quantum_ms"] = quantum_ms
    elif quantum_ms:
        v["quantum_ms"] = quantum_ms
        v["within_quantum"] = abs(delta) <= quantum_ms
        if quantum_ms > noise:
            noise, method = quantum_ms, "the timer step per launch"
    v.update(noise_ms=noise, noise_method=method)
    if noise == 0.0 and delta != 0.0:
        v.update(call="INCONCLUSIVE", within_noise=None,
                 inconclusive="every timing sample agreed exactly, so the noise "
                              "estimate is zero and a difference of a timer tick "
                              "cannot be judged: rerun with more --rounds or a "
                              "longer --benchtime")
        return v
    within = abs(delta) <= noise
    v.update(within_noise=within,
             call="PARITY" if within else "FASTER" if delta > 0 else "SLOWER")
    return v
