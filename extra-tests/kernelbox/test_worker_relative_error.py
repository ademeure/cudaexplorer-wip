"""The GPU worker's whole-buffer compare (_run_returns.compare_tensors) and the repeat tolerance
compute relative error by the rule the studio uses: |got - want| / |want| in float64 over nonzero
references, a subnormal reference by its real value, and differences from a zero reference counted
in zero_ref_diffs. The studio's window compare must reach the same numbers, so a passing buffer
never turns "unverified" because the two sides disagree. Torch on the CPU is enough:
uv run --with torch tests/extra.py extra-tests/kernelbox/test_worker_relative_error.py"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kernelbox._run_returns import compare_tensors  # noqa: E402
from kernelbox._run_repeat import _ToleranceJudge  # noqa: E402
from lineinfo_split import acceptance  # noqa: E402
from lineinfo_split.serve.run import verdict  # noqa: E402

INF, NAN = float("inf"), float("nan")


def worker(ref, out, dtype=torch.float32, tol=1e-5):
    return compare_tensors(torch, torch.tensor(out, dtype=dtype), torch.tensor(ref, dtype=dtype),
                           atol=tol, rtol=tol)


def test_a_subnormal_reference_keeps_its_real_value():
    w = worker([1e-38], [2e-38])
    assert 0.99 < w["max_rel"] < 1.01 and w["zero_ref_diffs"] == 0, w
    # float64 too, far below float32's range
    w = worker([1e-310], [2e-310], dtype=torch.float64)
    assert 0.99 < w["max_rel"] < 1.01, w


def test_a_zero_reference_difference_is_counted_apart():
    w = worker([0.0, 2.0], [1e-3, 2.0])
    assert w["max_rel"] == 0.0 and w["zero_ref_diffs"] == 1 and w["max_rel_index"] is None, w
    w = worker([0, 4], [1, 5], dtype=torch.int32, tol=0.0)
    assert w["max_rel"] == 0.25 and w["zero_ref_diffs"] == 1, w


def test_equal_zeros_and_nonfinite_references():
    w = worker([0.0, INF, -INF, NAN], [0.0, INF, -INF, NAN])
    assert w["max_rel"] == 0.0 and w["zero_ref_diffs"] == 0 and w["ok"] is True, w
    w = worker([INF, NAN, 1.0], [1.0, 1.0, INF])
    # non-finite mismatches fail and are counted as unbounded, never as a zero-reference share
    assert w["ok"] is False and w["unbounded"] == 3 and w["zero_ref_diffs"] == 0, w


def repeat_tolerance(ref, out):
    """The repeat tolerance block for one run of one float32 output against ``ref``."""
    as_u8 = lambda v: torch.tensor(v, dtype=torch.float32).view(torch.uint8)
    judge = _ToleranceJudge(torch, 1, [0], [as_u8(ref)], [torch.float32], 1e-5, 1e-5)
    judge.judge(0, [as_u8(out)])
    return judge.report(judge.readback())


def test_the_repeat_tolerance_uses_the_real_reference():
    assert 0.99 < repeat_tolerance([1e-38], [2e-38])["max_rel"]["0"] < 1.01
    # a difference from a zero reference is an infinite share, capped for JSON
    assert repeat_tolerance([0.0, 1.0], [1e-3, 1.0])["max_rel"]["0"] == 1.7976931348623157e308
    t = repeat_tolerance([0.0, INF, NAN, 2.0], [0.0, INF, NAN, 2.0])
    assert t["max_rel"]["0"] == 0.0 and t["ok"] is True, t



def test_a_share_that_overflows_reads_as_the_largest_double():
    # 1e-6 / 5e-324 overflows float64: both sides report the largest double, so the reply stays
    # strict JSON and the window's share equals the worker's
    w = worker([5e-324, 1.0], [1e-6, 1.0], dtype=torch.float64)
    assert w["max_rel"] == 1.7976931348623157e308 and w["ok"] is True, w
    json.dumps(w, allow_nan=False)
    assert verdict._rel(1e-6, 5e-324) == w["max_rel"]
    assert verdict._float_pairs([5e-324, 1.0], [1e-6, 1.0], 2, 1e-5, 1e-5)[6] == w["max_rel"]


def test_a_worker_judged_expected_output_keeps_the_zero_reference_count():
    w = worker([0.0, 1.0], [1e-6, 1.0])
    rr = SimpleNamespace(mcp_result={"compare": {"pass": w["ok"], "outputs": [w]}}, outputs=[])
    ev = verdict.expected_verdict(rr, [{"name": "y"}], [{"kind": "buffer", "elem": "f32", "count": 2}],
                                  {0: {"atol": 1e-5, "rtol": 1e-5}})
    y = ev["outputs"]["y"]
    assert y["pass"] is True and y["max_rel"] == 0.0 and y["zero_ref_diffs"] == 1, ev

CASES = {
    "subnormal": ([1e-38, 1.0, 1.0, 1.0], [2e-38, 1.0, 1.0, 1.0]),
    "zero_ref": ([0.0, 1.0, 1.0, 1.0], [1e-6, 1.0, 1.0, 1.0]),
    "smallest_subnormal": ([1e-45, 3.0, 1.0, 1.0], [3e-45, 3.0, 1.0, 1.0]),
    "nonfinite_matched": ([INF, NAN, 0.0, 1.0], [INF, NAN, 0.0, 1.0 + 2 ** -20]),
}


def studio_row(ref, out, w, window):
    """The studio's row with the worker's whole-buffer verdict, reading back ``window`` elements."""
    as_f32 = lambda v: [float(x) for x in np.asarray(v, np.float32)]
    meta = [{"name": "y", "kind": "buffer", "elem": "f32", "count": len(ref), "role": "output"}]
    side = lambda v: {"values": as_f32(v)[:window], "elem": "f32", "count": len(ref)}
    return verdict.compare_outputs(SimpleNamespace(outputs=[side(ref)]),
                                   SimpleNamespace(outputs=[side(out)], whole_compare={0: w}),
                                   meta, {0: {"atol": 1e-5, "rtol": 1e-5}})[0]


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_worker_and_the_studio_agree(case):
    ref, out = CASES[case]
    w = worker(ref, out)
    full = studio_row(ref, out, {}, len(ref))
    # the same numbers from every element on both sides
    assert full["max_rel_diff"] == w["max_rel"], (full, w)
    assert full.get("zero_ref_diffs", 0) == w["zero_ref_diffs"]
    # a window with the worker's whole verdict keeps it: no disagreement makes it unverified
    for window in (1, 2):
        row = studio_row(ref, out, w, window)
        assert "whole_unavailable" not in row and row["whole_by"] == "kernelbox", row
        assert row["within_tol"] is w["ok"] and row["max_rel_diff"] == w["max_rel"]
        assert row.get("zero_ref_diffs", 0) == w["zero_ref_diffs"]
    # one verdict for a max_rel pin on both rows
    for limit in (1e-3, 10.0):
        pin = {"tolerance": {"max_rel": limit}}
        assert (acceptance.evaluate([full], predicate=pin)["pass"]
                == acceptance.evaluate([row], predicate=pin)["pass"])


def test_a_max_rel_pin_fails_both_tiny_and_zero_reference_cases():
    for case in ("subnormal", "zero_ref"):
        ref, out = CASES[case]
        row = studio_row(ref, out, worker(ref, out), 1)
        assert acceptance.evaluate([row], predicate={"tolerance": {"max_rel": 1e-3}})["pass"] is False
