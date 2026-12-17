"""kerneltools.climb.roofs: the measured speed-of-light model bench.py judges
times against. No GPU: the curves are synthetic or the pinned sol.json.

What it must hold:
- a task without byte kinds is priced exactly as before (one cold curve at
  its bytes, or its flop floor when that is longer);
- byte kinds price streamed and written bytes on the cold DRAM curve and
  L2-resident bytes on the measured warm curve, never for free;
- resident bytes count only when the task is timed warm (or none), only up
  to the measured L2 budget, and only inside the input buffers they name;
- the speed gate never refuses what the bench's replay loop lets an honest
  kernel reach, and still refuses a launch that does next to nothing.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from rsi_core.l2_policy import l2_state
from kerneltools.climb import roofs

FIX = Path(__file__).resolve().parent / "fixtures" / "bench"
MB = 1 << 20


def _sol(read_warm=True):
    """A small synthetic sol.json: cold read 1 GB/s-ish, warm read 4x faster
    up to 128 MiB, one fp8 and one fp32 peak."""
    def curve(points, gbps):
        return {"gbps": gbps, "sizes": [{"bytes": b, "median_us": [t]} for b, t in points]}
    s = {"format": "kbox-bench-sol@1", "gpu": {"uuid": "g"},
         "read": curve([(1 * MB, 3.0), (64 * MB, 50.0), (256 * MB, 180.0)], 1500.0),
         "copy": curve([(1 * MB, 3.0), (64 * MB, 40.0), (256 * MB, 330.0)], 1450.0),
         "inplace": curve([(1 * MB, 3.0), (64 * MB, 40.0), (256 * MB, 330.0)], 1450.0),
         "mma_fp8": {"tflops": 900.0}, "ffma_fp32": {"tflops": 110.0}}
    if read_warm:
        s["read_warm"] = dict(curve([(1 * MB, 3.0), (64 * MB, 14.0), (128 * MB, 26.0)], 5500.0),
                              resident_max_bytes=128 * MB)
    return s


def test_curve_interpolates_flat_below_and_extends_on_the_fit():
    s = _sol()
    assert roofs.curve_us(s, "read", 10) == 3.0
    assert roofs.curve_us(s, "read", 32.5 * MB) == pytest.approx(26.5)
    assert roofs.curve_us(s, "read", 256 * MB + 1.5e9) == pytest.approx(180.0 + 1000.0)


def test_launch_floor_and_budget():
    s = _sol()
    assert roofs.launch_floor_us(s) == 3.0
    assert roofs.resident_budget(s) == 128 * MB
    assert roofs.resident_budget(_sol(read_warm=False)) == 0


def test_peak_names():
    s = _sol()
    assert roofs.peak_tflops(s, "fp8_tc") == 900.0
    assert roofs.peak_tflops(s, "fp32") == 110.0
    assert roofs.peak_tflops(s, "fp4_tc") is None          # not in this file
    assert set(roofs.PEAK_KEYS) >= {"fp8_tc", "bf16_tc", "fp4_tc", "int8_tc", "fp32"}


def test_a_task_without_kinds_is_priced_as_before():
    s = _sol()
    r = roofs.shape_sol(s, total=64 * MB, curve="read")
    assert r["sol_us"] == 50.0 and r["curve"] == "read" and r["gate_us"] == 50.0
    # the flop floor wins when it is longer, and names the peak
    r = roofs.shape_sol(s, total=64 * MB, curve="read", flops=90e9, peak="fp8_tc")
    assert r["sol_us"] == pytest.approx(100.0) and r["curve"] == "fp8_tc"
    assert r["t_bytes_us"] == 50.0 and r["t_flop_us"] == pytest.approx(100.0)


def test_launch_bound_flag():
    s = _sol()
    assert roofs.shape_sol(s, total=1 * MB, curve="read")["launch_bound"] is True
    assert roofs.shape_sol(s, total=64 * MB, curve="read")["launch_bound"] is False


def test_kinds_price_dram_and_l2_separately_under_warm_timing():
    s = _sol()
    split = {"streamed": 64 * MB, "resident": 64 * MB, "written": 0}
    warm = roofs.shape_sol(s, total=128 * MB, split=split, l2="warm")
    # the DRAM term (64 MiB on the read curve) binds; the L2 term is 14 us
    assert warm["sol_us"] == 50.0 and warm["curve"] == "read"
    assert warm["resident_bytes"] == 64 * MB and warm["dram_bytes"] == 64 * MB
    cold = roofs.shape_sol(s, total=128 * MB, split=split, l2="full-clean")
    # timed cold, nothing stays in L2: every byte crosses DRAM
    assert cold["resident_bytes"] == 0 and cold["dram_bytes"] == 128 * MB
    assert cold["sol_us"] == pytest.approx(roofs.curve_us(s, "read", 128 * MB))
    # none (no preparation, launches back to back) counts like warm
    assert roofs.shape_sol(s, total=128 * MB, split=split, l2="none")["sol_us"] == 50.0


def test_resident_bytes_are_not_free():
    """All bytes resident: the SOL is the warm curve, not the launch floor,
    so a launch that only rewrites a small memoized output stays far below
    the gate."""
    s = _sol()
    r = roofs.shape_sol(s, total=100 * MB, split={"streamed": 0, "resident": 100 * MB,
                                                   "written": 0}, l2="warm")
    assert r["curve"] == "read_warm"
    assert r["sol_us"] == pytest.approx(roofs.curve_us(s, "read_warm", 100 * MB))
    memoized = roofs.launch_floor_us(s)                     # ~ a launch that does nothing
    assert memoized < r["gate_us"] / 1.10 - 2.0


def test_resident_bytes_over_the_budget_cross_dram():
    s = _sol()
    split = {"streamed": 0, "resident": 200 * MB, "written": 0}
    r = roofs.shape_sol(s, total=200 * MB, split=split, l2="warm")
    assert r["resident_bytes"] == 128 * MB and r["dram_bytes"] == 72 * MB
    assert r["sol_us"] == pytest.approx(max(roofs.curve_us(s, "read", 72 * MB),
                                            roofs.curve_us(s, "read_warm", 128 * MB)))
    # an old sol.json with no warm curve: no budget, resident priced as DRAM
    old = roofs.shape_sol(_sol(read_warm=False), total=200 * MB, split=split, l2="warm")
    assert old["resident_bytes"] == 0 and old["dram_bytes"] == 200 * MB


def test_written_bytes_pick_the_copy_curve():
    s = _sol()
    r = roofs.shape_sol(s, total=128 * MB, split={"streamed": 64 * MB, "resident": 0,
                                                   "written": 64 * MB})
    assert r["curve"] == "copy" and r["sol_us"] == pytest.approx(
        roofs.curve_us(s, "copy", 128 * MB))


def test_the_gate_allows_undeclared_reuse_in_the_replay_loop():
    """Timed warm, the bench relaunches on the same inputs: a task that
    declares everything streamed can still be served from L2 up to the
    budget. The gate follows what the replay loop allows, so an honest kernel
    that keeps its inputs in L2 is not called faster than light; the score's
    SOL keeps the declared split."""
    s = _sol()
    split = {"streamed": 64 * MB, "resident": 0, "written": 0}
    r = roofs.shape_sol(s, total=64 * MB, split=split, l2="warm")
    assert r["sol_us"] == 50.0                                # declared: DRAM
    assert r["gate_us"] == pytest.approx(roofs.curve_us(s, "read_warm", 64 * MB))
    honest = roofs.curve_us(s, "read_warm", 64 * MB)          # all from L2
    assert not honest < r["gate_us"] / 1.10 - 2.0
    # a legacy task timed with l2_mode none gets the same allowance
    legacy = roofs.shape_sol(s, total=64 * MB, curve="read", outputs=0, l2="none")
    assert legacy["sol_us"] == 50.0 and legacy["gate_us"] < 50.0
    # timed cold, the gate is the SOL
    cold = roofs.shape_sol(s, total=64 * MB, split=split, l2="full-clean")
    assert cold["gate_us"] == cold["sol_us"]


def test_check_split_refuses_a_bad_declaration():
    args = {"w": (100 * MB, "input"), "state": (8 * MB, "inout"), "y": (1 * MB, "output")}
    ok = {"streamed": 10 * MB, "resident": 50 * MB, "written": 1 * MB}
    assert roofs.check_split(ok, 61 * MB, args, ["w"]) == []
    # an in-out buffer: its reads can be resident, its rewrite is written;
    # the cap is its footprint, once
    assert roofs.check_split({"streamed": 0, "resident": 8 * MB, "written": 8 * MB},
                             16 * MB, args, ["state"]) == []
    assert any("exceeds" in p for p in roofs.check_split(
        {"streamed": 0, "resident": 16 * MB, "written": 1 * MB}, 17 * MB, args, ["state"]))
    # naming a buffer twice does not double its cap
    twice = {"streamed": 0, "resident": 150 * MB, "written": 1 * MB}
    assert any("more than once" in p for p in roofs.check_split(twice, 151 * MB, args,
                                                                  ["w", "w"]))
    probs = roofs.check_split(ok, 62 * MB, args, ["w"])
    assert any("sum" in p for p in probs)
    assert any("resident_args" in p for p in roofs.check_split(ok, 61 * MB, args, []))
    assert any("output" in p for p in roofs.check_split(ok, 61 * MB, args, ["y"]))
    assert any("not an arg" in p for p in roofs.check_split(ok, 61 * MB, args, ["nope"]))
    big = {"streamed": 0, "resident": 101 * MB, "written": 1 * MB}
    assert any("exceeds" in p for p in roofs.check_split(big, 102 * MB, args, ["w"]))
    # written covers the pure outputs and stays within outputs + in-out
    lo = {"streamed": 60 * MB, "resident": 0, "written": 0.5 * MB}
    hi = {"streamed": 40 * MB, "resident": 0, "written": 10 * MB}
    for bad in (lo, hi):
        tot = sum(bad.values())
        assert any("written" in p for p in roofs.check_split(bad, tot, args, []))
    neg = {"streamed": -1, "resident": 0, "written": 1}
    assert any("negative" in p for p in roofs.check_split(neg, 0, args, []))


def test_l2_state_of_a_timing_table():
    assert l2_state({}) == "full-clean"
    assert l2_state({"l2_mode": None}) == "full-clean"
    assert l2_state({"l2_mode": "none"}) == "none"
    assert l2_state({"l2_mode": "memset"}) == "full-dirty"
    assert l2_state({"l2_start": "warm"}) == "warm"


def test_the_pinned_sol_json_prices_like_bench_did():
    """On the 2026-09-30 sol.json, a legacy shape's SOL is the read curve at
    its bytes, as bench.py priced it before byte kinds existed."""
    s = json.loads((FIX / "sol_scope_20260930.json").read_text())
    r = roofs.shape_sol(s, total=67108864, curve="read")
    assert r["sol_us"] == pytest.approx(47.84, abs=0.01)
    assert roofs.launch_floor_us(s) == pytest.approx(2.896, abs=0.01)


def test_in_place_state_timed_cold_is_priced_like_the_in_place_curve():
    """An in-out buffer read and rewritten: its reads resident, its rewrite
    written. Timed cold, both cross DRAM on the copy curve (the in-place
    curve within 1%), not as reads: an honest in-place kernel is not called
    faster than light."""
    s = json.loads((FIX / "sol_scope_20260930.json").read_text())
    n = 120 * MB
    r = roofs.shape_sol(s, total=2 * n, split={"streamed": 0, "resident": n, "written": n})
    assert r["curve"] == "copy"
    assert r["sol_us"] == pytest.approx(roofs.curve_us(s, "copy", 2 * n))
    inplace = roofs.curve_us(s, "inplace", 2 * n)
    assert not inplace < r["gate_us"] / 1.10 - 2.0


def test_a_warm_in_place_rewrite_stays_in_l2():
    """An in-out state read and rewritten every launch, timed warm: the
    rewrite of the resident lines is L2 traffic, not DRAM; timed cold it
    crosses DRAM. Only up to the in-out buffers' bytes (``inplace``)."""
    s = _sol()
    split = {"streamed": 64 * MB, "resident": 32 * MB, "written": 32 * MB}
    warm = roofs.shape_sol(s, total=128 * MB, split=split, inplace=32 * MB, l2="warm")
    assert warm["dram_bytes"] == 64 * MB and warm["resident_bytes"] == 64 * MB
    assert warm["sol_us"] == pytest.approx(max(roofs.curve_us(s, "read", 64 * MB),
                                               roofs.curve_us(s, "read_warm", 64 * MB)))
    # without in-out resident buffers the writes cross DRAM
    plain = roofs.shape_sol(s, total=128 * MB, split=split, l2="warm")
    assert plain["dram_bytes"] == 96 * MB and plain["curve"] == "copy"
    cold = roofs.shape_sol(s, total=128 * MB, split=split, inplace=32 * MB)
    assert cold["dram_bytes"] == 128 * MB and cold["resident_bytes"] == 0
