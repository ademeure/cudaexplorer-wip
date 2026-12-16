from __future__ import annotations
import pytest
from kernelbox import one_off_run
from kernelbox import phase_dither as pd
from kernelbox._bench_format import (DITHER_IN_SAMPLE, DITHER_SUBTRACTED,
                                     DITHER_UNSPREAD, bench_headline)


def test_the_default_is_one_cold_undithered_launch():
    h = bench_headline(launches=1, l2_start="full-clean",
                       timer_kind="cuda-events")
    assert h.startswith("median_ms: the median of one launch per sample;")
    assert "the L2 fully cleaned before each sample" in h
    assert "timed by a CUDA event pair" in h and "not dithered" in h
    assert "first call" in h and "same settings" in h


def test_a_warm_chain_is_per_launch_and_steady():
    h = bench_headline(launches=8, l2_start="warm", timer_kind="cuda-events")
    assert "per launch" in h and "8 back-to-back launches" in h
    assert "steady-state" in h and "first call" not in h

    h = bench_headline(launches=8, l2_start="full-clean")
    assert "only its first launch starts there" in h


def test_the_dithered_figures_say_what_they_hold():
    raw = bench_headline(dither=DITHER_IN_SAMPLE, l2_start="full-clean")
    assert "includes it" in raw and "not a kernel's time" in raw
    est = bench_headline(dither=DITHER_SUBTRACTED, l2_start="full-clean")
    assert est.startswith("per launch: the mean of phase-dithered samples")
    assert "quote it for a kernel's time" in est

    flat = bench_headline(dither=DITHER_UNSPREAD, l2_start="full-clean")
    assert "phase guard did not pass" in flat and "per launch" not in flat
    assert "on the tick" in flat


def test_a_failed_guard_says_the_reason_it_gave():
    from kernelbox import remote_run as rr
    why = ("no clean reference: judged on medians, with the timer step")
    sb = {"dithered": False,
          "dither": {"raw": {}, "guard": {"ok": False, "why": why,
                                          "fallback": "medians"}}}
    b = {"launches_per_sample": 1, "l2_start": "full-clean",
         "timer": {"kind": "cuda-events"}}
    h = rr.summary_headline(sb, b, True)
    assert why in h and "did not spread" not in h
    assert "per launch" not in h and "same settings" in h

    spread = "the samples spanned 0.2 ticks"
    sb["dither"]["guard"] = {"ok": False, "why": spread}
    h = rr.summary_headline(sb, b, True)
    assert spread in h


def test_the_worker_stamps_what_ran():
    """The worker reads the kernels the run launched (the session's names
    of the resolved steps), never the item's unresolved plan."""
    bench = {"launches_per_sample": 1, "l2_start": "full-clean",
             "timer": {"kind": "cuda-events"}}
    h = one_off_run._bench_headline_of(bench, ["gelu"])
    assert h == bench_headline(launches=1, l2_start="full-clean",
                               timer_kind="cuda-events")

    h = one_off_run._bench_headline_of(bench, [pd.DITHER_KERNEL, "gelu"])
    assert "includes it" in h and "steps" not in h
    two = one_off_run._bench_headline_of(bench, ["gelu", "gelu"])
    assert two.startswith("median_ms per plan (2 steps): ")


def test_the_launched_names_come_from_the_session_entries():
    """A resolved step names its kernel by a session handle (the real
    resolve_plan) or an index; either reads the session's entry name."""
    from types import SimpleNamespace
    names = ["a", "b", pd.DITHER_KERNEL]
    session = SimpleNamespace(_entry_func_name=lambda i: names[i])
    resolved = [{"kernel": SimpleNamespace(_index=2)}, {"kernel_index": 0},
                {"kernel": 1}]
    assert one_off_run._launched_kernel_names(session, resolved) == [
        pd.DITHER_KERNEL, "a", "b"]


_PRO = {"event_timer": {"isolated_launch_quantum_us": 2.05,
                        "null_kernel_isolated_us": 2.88,
                        "chained_launch_overhead_us": 0.85}}


def test_several_steps_say_per_plan_next_to_the_number():
    from kernelbox._bench_format import plan_steps
    one = bench_headline(launches=1, l2_start="full-clean", steps=4)
    assert one.startswith("median_ms per plan (4 steps): the median of one ")
    two = bench_headline(launches=2, l2_start="warm", steps=4)
    assert two.startswith("median_ms per plan (4 steps): ")
    assert "per launch" not in two and "2 back-to-back" in two
    assert plan_steps(one) == plan_steps(two) == 4

    assert plan_steps("median_ms: the median of one launch per sample (one "
                      "launch runs the plan's 3 steps); ...") == 3
    assert plan_steps(bench_headline(launches=1, l2_start="full-clean")) is None
    assert plan_steps(None) is None


def test_the_launch_overhead_bound_comes_from_the_catalog():
    from kernelbox import remote_run as rr
    assert rr.isolated_overhead_us(_PRO) == pytest.approx(2.88 + 2.05)
    assert rr.isolated_overhead_us({"event_timer": {"null_kernel_isolated_us": 2.88}}) is None
    assert rr.isolated_overhead_us(None) is None


def test_a_long_kernel_is_fine_to_quote_as_its_time():
    h = bench_headline(launches=1, l2_start="full-clean",
                       timer_kind="cuda-events", median_us=600.0, overhead_us=4.93)
    assert "fine to quote as the kernel's time" in h, h
    assert "not as a kernel's time" not in h
    assert "4.93 us" in h
    short = bench_headline(launches=1, l2_start="full-clean",
                           timer_kind="cuda-events", median_us=50.0, overhead_us=4.93)
    assert "first call" in short and "not as a kernel's time" in short
    assert "9.9 %" in short, short

    assert bench_headline(launches=1, l2_start="full-clean", median_us=1e6) == \
        bench_headline(launches=1, l2_start="full-clean")


def test_the_router_restates_the_worker_headline_from_the_facts():
    """The worker stamps the headline before it knows its facts; the
    router judges the overhead from the result's gpu facts (no new field,
    no gate). A board with no fact keeps the worker's words."""
    from kernelbox.mcp.tools import run as mcp_run
    worker = bench_headline(launches=1, l2_start="full-clean",
                            timer_kind="cuda-events")

    def item(med, facts):
        return {"ok": True, "gpu": {"device_name": "x", "facts": facts},
                "benchmark": {"median_us": med, "median_ms": med / 1e3,
                              "headline": worker}}
    results = [item(600.0, _PRO), item(50.0, _PRO), item(600.0, {})]
    mcp_run._restate_headlines(results)
    assert "fine to quote as the kernel's time" in results[0]["benchmark"]["headline"]
    assert results[1]["benchmark"]["headline"] == bench_headline(
        launches=1, l2_start="full-clean", timer_kind="cuda-events",
        median_us=50.0, overhead_us=4.93)
    assert results[2]["benchmark"]["headline"] == worker
