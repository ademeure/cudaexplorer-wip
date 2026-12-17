"""The studio's relative error follows one rule with KernelBox's compare_tensors and report.py:
|out - ref| / |ref| over nonzero references, by the reference's real value (a subnormal one too),
and differences from a zero reference counted apart in zero_ref_diffs. A max_rel limit needs both,
so it never passes [1e-38] against [2e-38] or a nonzero result against a zero reference."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from lineinfo_split import acceptance
from lineinfo_split.serve.run import verdict

INF, NAN = float("inf"), float("nan")


def f32(values):
    """The values as a float32 buffer reads back: Python floats of float32 numbers."""
    return [float(v) for v in np.asarray(values, dtype=np.float32)]


def window_row(ref, out, *, count=None, whole=None, tol=1e-5, elem="f32"):
    """compare_outputs' row for one buffer, side 0 the reference."""
    count = count or len(ref)
    meta = [{"name": "y", "kind": "buffer", "elem": elem, "count": count, "role": "output"}]
    side = lambda v: {"values": v, "elem": elem, "count": count}
    rr1 = SimpleNamespace(outputs=[side(out)], whole_compare={0: whole} if whole else {})
    return verdict.compare_outputs(SimpleNamespace(outputs=[side(ref)]), rr1, meta,
                                   {0: {"atol": tol, "rtol": tol}})[0]


def max_rel_pin(row, limit):
    return acceptance.evaluate([row], predicate={"tolerance": {"max_rel": limit}})


def test_a_subnormal_reference_keeps_its_real_value():
    ref, out = f32([1e-38]), f32([2e-38])
    row = window_row(ref, out)
    assert row["max_rel_diff"] == abs(out[0] - ref[0]) / ref[0]
    assert 0.99 < row["max_rel_diff"] < 1.01, row
    assert row["first_diffs"][0]["rel"] == row["max_rel_diff"]
    assert max_rel_pin(row, 1e-3)["pass"] is False


def test_a_zero_reference_difference_fails_a_max_rel_limit():
    row = window_row([0.0, 1.0], [1e-3, 1.0])
    assert row["max_rel_diff"] == 0.0 and row["zero_ref_diffs"] == 1, row
    assert row["first_diffs"][0]["rel"] is None
    v = max_rel_pin(row, 10.0)
    assert v["pass"] is False and any("zero_ref_diffs" in r for r in v["reasons"]), v
    json.dumps(row, allow_nan=False)


def test_equal_zeros_and_matched_nonfinite_values_pass():
    row = window_row([0.0, INF, -INF, NAN, 2.0], [0.0, INF, -INF, NAN, 2.0])
    assert row["identical"] is True and "zero_ref_diffs" not in row
    assert max_rel_pin(row, 0.0)["pass"] is True


def test_nonfinite_mismatches_are_infinite_errors():
    for ref, out in (([INF], [1.0]), ([NAN], [1.0]), ([1.0], [INF]), ([INF], [-INF])):
        row = window_row(ref, out)
        assert row["max_rel_diff"] == INF and "zero_ref_diffs" not in row, (ref, out, row)
        assert max_rel_pin(row, 1e30)["pass"] is False


def test_integer_buffers_follow_the_same_rule():
    row = window_row([0, 4], [1, 5], elem="i32", tol=0.0)
    assert row["zero_ref_diffs"] == 1 and row["max_rel_diff"] == 0.25, row
    assert max_rel_pin(row, 1.0)["pass"] is False
    assert max_rel_pin(window_row([2, 4], [3, 5], elem="i32", tol=0.0), 0.5)["pass"] is True


def test_the_numpy_pairs_and_the_python_loop_agree():
    ref = f32([0.0, 1e-38, 1e-45, 3.0, 0.0, INF, NAN])
    out = f32([0.5, 2e-38, 3e-45, 3.0, 0.0, INF, 1.0])
    fast = verdict._float_pairs(ref, out, len(ref), 1e-5, 1e-5, True)
    # a stored record with one integer value takes the loop
    loop = window_row([0] + ref[1:], out)
    assert fast[6] == loop["max_rel_diff"] and fast[7] == loop["zero_ref_diffs"] == 1


def whole_verdict(ref, out, **over):
    """A worker verdict (compare_tensors' fields) for a buffer whose window the studio also read."""
    r, o = np.asarray(ref, np.float64), np.asarray(out, np.float64)
    d = np.abs(o - r)
    nz = r != 0
    w = {"ok": True, "exact": False, "atol": 1e-5, "rtol": 1e-5, "max_abs": float(d.max()),
         "max_rel": float((d[nz] / np.abs(r[nz])).max(initial=0.0)),
         "zero_ref_diffs": int(np.count_nonzero(~nz & (d > 0))),
         "failed_elements": 0, "n_diff": int(np.count_nonzero(d)),
         "bits_diff": int(np.count_nonzero(d)), "unbounded": 0, "nonfinite_mismatch": 0,
         "first": [], "worst": [], "numel": len(ref), "dtype_class": "float",
         "nan": {"actual": 0, "expected": 0, "mismatch": 0},
         "inf": {"actual": 0, "expected": 0, "mismatch": 0}}
    w.update(over)
    return w


def test_a_passing_buffer_stays_verified_with_a_zero_reference_in_the_window():
    # the window holds the zero reference; the worker judged all 4 elements by the same rule
    ref, out = [0.0, 1.0, 1.0, 1.0], [1e-6, 1.0, 1.0, 1.0]
    row = window_row(ref[:2], out[:2], count=4, whole=whole_verdict(ref, out))
    assert "whole_unavailable" not in row and row["whole_by"] == "kernelbox", row
    assert row["within_tol"] is True and row["zero_ref_diffs"] == 1


def test_a_worker_that_misses_a_zero_reference_difference_is_refused():
    ref, out = [0.0, 1.0, 1.0, 1.0], [1e-6, 1.0, 1.0, 1.0]
    row = window_row(ref[:2], out[:2], count=4, whole=whole_verdict(ref, out, zero_ref_diffs=0))
    assert "smaller than the known differences" in row["whole_unavailable"], row


def test_a_saved_row_without_the_count_still_reads():
    row = {"param": 0, "name": "y", "role": "output", "elem": "f32", "read_back": 1, "count": 1,
           "identical": False, "compared": "full", "max_abs_diff": 1e-6, "max_rel_diff": 1e-6,
           "atol": 1e-5, "rtol": 1e-5, "n_diff": 1, "n_bad": 0, "within_tol": True,
           "first_diffs": [{"idx": 0, "ref": 1.0, "out": 1.000001, "abs": 1e-6, "rel": 1e-6}]}
    assert max_rel_pin(row, 1e-5)["pass"] is True
    assert max_rel_pin(row, 1e-7)["pass"] is False


def test_worker_first_and_worst_rows_use_the_rule():
    rows = verdict._first_diffs_from_worker([
        {"index": 0, "got": 2e-38, "want": 1e-38, "abs_diff": 1e-38},
        {"index": 1, "got": 1.0, "want": 0.0, "abs_diff": 1.0},
        {"index": 2, "got": 0.0, "want": 0.0, "abs_diff": 0.0}])
    assert [r["rel"] for r in rows] == [1.0, None, 0.0]



def test_an_older_worker_without_the_count_keeps_the_buffer_verified():
    # it divided by max(|ref|, 1e-30): 0.01 here, where the real share is 1
    ref, out = [1e-32, 1.0, 1.0, 1.0], [2e-32, 1.0, 1.0, 1.0]
    w = whole_verdict(ref, out, max_rel=0.01)
    del w["zero_ref_diffs"]
    row = window_row(ref[:2], out[:2], count=4, whole=w)
    assert "whole_unavailable" not in row and row["within_tol"] is True, row
    # the larger, real share stands, so a max_rel pin still fails
    assert row["max_rel_diff"] == 1.0
    assert max_rel_pin(row, 0.1)["pass"] is False


def test_a_sweep_judged_the_other_way_round_keeps_the_buffer_verified():
    from lineinfo_split.serve import sweep_ops
    ref, out = [0.0, 1.0, 1.0, 1.0], [1e-6, 1.0, 1.0, 1.0]
    # the worker judged the reference against the candidate: candidate 1e-6 was its reference
    swapped = sweep_ops._got_first(whole_verdict(out, ref))
    assert "zero_ref_diffs" not in swapped and swapped["max_rel"] == float("inf")
    row = window_row(ref[:2], out[:2], count=4, whole=swapped)
    assert "whole_unavailable" not in row and row["within_tol"] is True, row
    assert row["zero_ref_diffs"] == 1 and max_rel_pin(row, 10.0)["pass"] is False
    # a candidate 0 against a nonzero reference: a true share of 1, never a zero-reference count
    swapped = sweep_ops._got_first(whole_verdict([1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 5.0]))
    assert "zero_ref_diffs" not in swapped and swapped["max_rel"] == float("inf")
