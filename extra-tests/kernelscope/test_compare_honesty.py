"""KernelScope's numerical comparisons show only agreement that is there: integers compare exactly, zero
elements and partial readbacks are never a pass, and a zero reference never reads as a relative error of 0."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from lineinfo_split import h5x
from lineinfo_split.inline_sass import accept
from lineinfo_split.ktime import output_gate
from lineinfo_split.serve import run_outcome
from lineinfo_split.serve.run import verdict

BIG = 2 ** 53


# inline-SASS acceptance (numeric_accept, jitter_accept, reference_accept)

def test_inline_compare_keeps_integers_exact():
    for ref, new in (([BIG + 1], [BIG]), (["9007199254740993"], ["9007199254740992"]), ([BIG + 1], [float(BIG)])):
        c = accept.compare_values(ref, new, tol=0.0)
        assert c["equal"] is False and c["mismatches"] == 1, (ref, new, c)
        assert c["max_abs_diff"] == 1.0 and c["first_mismatch"]["reference"] == BIG + 1, c
    assert accept.compare_values([BIG + 1], ["9007199254740993"], tol=0.0)["equal"] is True


def test_inline_compare_is_strict_json_and_judges_overflow():
    c = accept.compare_values([float("nan"), 1e-310], [1.0, 1.0], tol=2.0)
    json.dumps(c, allow_nan=False)
    assert c["max_rel_diff"] == "Infinity" and c["first_mismatch"]["reference"] == "NaN", c
    # 1e308 against -1e308 differs by 2e308, which float64 overflows: never within a relative 1.8
    assert accept.compare_values([1e308], [-1e308], tol=1.8)["equal"] is False
    assert accept.compare_values([1e308], [-1e308], tol=2.5)["equal"] is True


def test_inline_compare_keeps_numpy_integers_exact():
    assert accept.compare_values([np.uint64(BIG + 1)], [np.uint64(BIG)], tol=0.0)["equal"] is False
    assert accept.compare_values([np.int64(BIG + 1)], [np.float32(2 ** 60)], tol=0.0)["equal"] is False
    assert accept.compare_values([np.int64(7)], [7], tol=0.0)["equal"] is True


def test_register_proof_compares_the_delta_exactly(monkeypatch):
    def run(base, perturbed, delta=BIG):
        rr = lambda v: SimpleNamespace(outputs=[{"values": v, "elem": "u64", "read_back": 1, "count": 1}],
                                       cubin_sha256=None, mcp_result=None)
        monkeypatch.setattr(accept, "_dispatch", lambda items, **kw: ([rr(base), rr(perturbed)], "gpu"))
        spec = [{"kind": "buffer", "elem": "u64", "count": 1, "read_back": 1}]
        return accept.register_proof(b"a", b"b", "k", arch="sm_90", launch={}, args_spec=spec, out_index=0,
                                     expected_delta=delta, tol=0.0)
    assert run([0], [BIG + 1])["ok"] is False
    assert run([0], [BIG])["ok"] is True
    # float readbacks are exact rationals too, so the expected integer's low bit still counts
    assert run([0.0], [float(BIG)], delta=BIG + 1)["ok"] is False
    assert run([0.0], [float(BIG)], delta=BIG)["ok"] is True


def test_inline_compare_keeps_numpy_scalars_exact():
    assert accept.compare_values([np.float32(2 ** 24)], [2 ** 24 + 1])["equal"] is False
    assert accept.compare_values([np.uint64(BIG + 1)], [float(BIG)])["equal"] is False
    assert accept.compare_values([BIG + 1], [np.float64(BIG)])["equal"] is False


def test_h5_diff_mixed_bounds_at_2_52():
    d = _diff([2 ** 52 + 1], [-(2.0 ** 52)], np.int64, np.float64, atol=2.0 ** 53, rtol=0.0)
    assert d["allclose"] is False, d
    assert _diff([2 ** 52], [2 ** 52 - 1], np.int64, np.int64, atol=1.0, rtol=0.0)["allclose"] is True
    d = _diff([2 ** 64 - 64], [2.0 ** 64], np.uint64, np.float64)
    assert d["max_abs"] == 64, d


def test_inline_compare_of_nothing_is_not_equal():
    c = accept.compare_values([], [], tol=0.0)
    assert c["equal"] is False and c["count"] == 0 and "0 values" in c["reason"], c


def test_inline_compare_counts_a_zero_reference_difference():
    c = accept.compare_values([0.0, 1.0], [5e-3, 1.0], tol=1e-2)
    assert c["equal"] is True and c["max_rel_diff"] == 0.0 and c["zero_ref_diffs"] == 1, c
    json.dumps(c, allow_nan=False)
    # unchanged where every reference is nonzero
    c = accept.compare_values([1.0, 2.0], [1.0, 2.0 + 2e-9], tol=1e-6)
    assert c["equal"] is True and 0 < c["max_rel_diff"] < 1e-8, c
    assert accept.compare_values([1.0], [1.0 + 1e-12], tol=0.0)["equal"] is False


def _side(values, count):
    return SimpleNamespace(outputs=[{"values": values, "elem": "f32", "read_back": len(values), "count": count}])


def test_inline_compare_of_a_readback_prefix_is_unverified():
    spec = [{"kind": "buffer", "elem": "f32", "count": 1000, "read_back": 4}]
    outs, equal = accept._compare_outputs(_side([1.0] * 4, 1000), _side([1.0] * 4, 1000), [0], 0.0, "", spec)
    assert equal is False and outs[0]["unverified_beyond_window"] is True and outs[0]["buffer_count"] == 1000
    why = accept._mismatch_reason(outs, "the patched cubin's readback")
    assert "not compared whole" in why and "4 of its 1,000" in why and "differs" not in why, why
    # without the spec, the output's own count says the same
    assert accept._compare_outputs(_side([1.0] * 4, 1000), _side([1.0] * 4, 1000), [0], 0.0, "")[1] is False
    # a whole readback is unchanged, and a difference inside a prefix still reads as a difference
    whole = [{"kind": "buffer", "elem": "f32", "count": 4, "read_back": 4}]
    assert accept._compare_outputs(_side([1.0] * 4, 4), _side([1.0] * 4, 4), [0], 0.0, "", whole)[1] is True
    outs, _ = accept._compare_outputs(_side([1.0] * 4, 1000), _side([1.0, 2.0, 1.0, 1.0], 1000), [0], 0.0, "", spec)
    assert "unverified_beyond_window" not in outs[0]
    assert accept._mismatch_reason(outs, "it") == "it differs from the reference on args_spec[0] at index 1"


# h5x diff_arrays and accuracy_detail (H5 Explorer, h5_diff, h5_accuracy, case_compare)

def test_h5_diff_of_two_empty_arrays_is_not_compared():
    d = h5x.diff_arrays(np.zeros(0, np.float32), np.zeros(0, np.float32))
    assert d["allclose"] is False and d["identical"] is False and d["not_compared"], d
    assert run_outcome.diff_reading(d)["word"] == "not compared"
    one = h5x.diff_arrays(np.ones(1, np.float32), np.ones(1, np.float32))
    assert one["allclose"] is True and run_outcome.diff_reading(one)["word"] == "identical"


def _diff(a, b, da, db, **kw):
    return h5x.diff_arrays(np.array(a, da), np.array(b, db), dtype_a=np.dtype(da).name, dtype_b=np.dtype(db).name, **kw)


def test_h5_diff_compares_integers_against_floats_exactly():
    d = _diff([BIG + 1], [BIG], np.int64, np.float64, atol=0.0, rtol=0.0)
    assert d["allclose"] is False and d["failed_elements"] == 1 and d["max_abs"] == 1, d
    assert "max_abs_approximate" not in d and d["exact"] == 0, d
    d = _diff([5, 7], [5.0, 7.5], np.int64, np.float64, atol=0.0, rtol=0.0)
    assert d["failed_elements"] == 1 and d["max_abs"] == 0.5 and "max_abs_approximate" not in d, d
    assert _diff([2 ** 64 - 1], [2.0 ** 64], np.uint64, np.float64, atol=0.0, rtol=0.0)["allclose"] is False
    # below 2**53 float64 holds both exactly, so the tolerance judges them as usual
    d = _diff([2 ** 52 + 1], [2.0 ** 52 + 2], np.int64, np.float64, atol=1.0, rtol=0.0)
    assert d["allclose"] is True and "max_abs_approximate" not in d, d
    # a fraction beside an integer past 2**53 has no exact float64 difference, and says so
    assert _diff([BIG + 2], [0.5], np.int64, np.float64)["max_abs_approximate"] is True


def test_h5_diff_magnitudes_agree_past_2_53():
    d = _diff([BIG + 1], [BIG + 2], np.int64, np.int64)
    assert d["max_abs"] == 1 and d["mean_abs"] == 1.0, d
    d = _diff([2 ** 60 + 64], [2.0 ** 60], np.int64, np.float64)
    assert d["max_abs"] == 64 and d["mean_abs"] == 64.0, d
    d = _diff([2 ** 64 - 1, 5], [-1, 6], np.uint64, np.int64, atol=0.0, rtol=0.0)
    assert d["max_abs"] == 2 ** 64 and d["failed_elements"] == 2, d


def test_h5_diff_judges_an_overflowing_difference_at_half_scale():
    d = _diff([1e308], [-1e308], np.float64, np.float64, atol=0.0, rtol=1.8)
    assert d["allclose"] is False and d["failed_elements"] == 1, d
    assert _diff([1e308], [-1e308], np.float64, np.float64, atol=0.0, rtol=2.5)["allclose"] is True


def test_h5_diff_counts_differences_from_a_zero_reference():
    d = h5x.diff_arrays(np.array([0.5, 1.0]), np.array([0.0, 1.0]), dtype_a="float64", dtype_b="float64", atol=1.0)
    assert d["max_rel"] == 0.0 and d["zero_ref_diffs"] == 1, d
    d = h5x.diff_arrays(np.array([0.5]), np.array([0.0]), dtype_a="float64", dtype_b="float64", atol=1.0)
    assert d["max_rel"] is None and d["zero_ref_diffs"] == 1, d
    d = h5x.diff_arrays(np.array([0.0, 2.0]), np.array([0.0, 1.0]), dtype_a="float64", dtype_b="float64")
    assert d["zero_ref_diffs"] == 0 and d["max_rel"] == 1.0, d


def test_h5_accuracy_detail_keeps_integer_differences_past_2_53(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = str(tmp_path / "ints.h5")
    with h5py.File(path, "w") as f:
        f["a"] = np.array([BIG + 1, 3], np.int64)
        f["b"] = np.array([BIG, 3], np.int64)
        f["f"] = np.array([BIG, 3.0], np.float64)
        f["c"] = np.array([BIG + 1, 3], np.int64)
        f["d"] = np.array([BIG + 2, 3], np.int64)
        f["g"] = np.array([2 ** 60 + 64, 1], np.int64)
        f["h"] = np.array([2.0 ** 60, 1.0], np.float64)
    for other in ("b", "f"):
        d = h5x.accuracy_detail(path, "a", None, other)
        assert d["scatter"]["err"][0] == -1.0 and d["scatter"]["err"][1] == 0.0, d["scatter"]
        assert max(v for row in d["heat"]["values"] for v in row if v is not None) == 1.0, d["heat"]
    # the error map and the diff give one magnitude
    for x, y, want in (("c", "d", 1.0), ("g", "h", -64.0)):
        assert h5x.accuracy_detail(path, x, None, y)["scatter"]["err"][0] == want
        assert h5x.diff_datasets(path, x, None, y)["max_abs"] == abs(want)


# a run's host-judged expected values

def _host(got, want, elem="f32", atol=1e-5, rtol=1e-5):
    dt = {"f32": np.float32, "i32": np.int32}[elem]
    rr = SimpleNamespace(outputs=[{"values": got, "elem": elem, "read_back": len(got), "count": len(got)}])
    ex = {"bytes": np.array(want, dt).tobytes(), "atol": atol, "rtol": rtol}
    return verdict.host_expected_verdict(rr, 0, {"elem": elem, "count": len(got)}, ex)


def test_host_expected_verdict_rel_agrees_with_its_first_diffs():
    v = _host([1e-6, 1.0], [0.0, 1.0])
    assert v["pass"] is True and v["max_rel"] == 0.0 and v["zero_ref_diffs"] == 1, v
    assert v["first_diffs"][0]["rel"] is None, v
    json.dumps(v, allow_nan=False)          # a passing run's reply must stay strict JSON
    # a tiny nonzero reference keeps its true share
    tiny = float(np.float32(1e-38))
    v = _host([2 * tiny], [tiny], atol=1.0)
    assert v["max_rel"] == pytest.approx(1.0) and v["first_diffs"][0]["rel"] == pytest.approx(1.0), v
    v = _host([1, 5], [0, 5], elem="i32", atol=5)
    assert v["pass"] is True and v["zero_ref_diffs"] == 1 and v["first_diffs"][0]["rel"] is None, v
    json.dumps(v, allow_nan=False)
    assert _host([2.0], [1.0], atol=0.0, rtol=0.0)["max_rel"] == 1.0


def test_expected_verdict_is_strict_json():
    meta = [{"name": "y"}]
    spec = [{"kind": "buffer", "elem": "f64", "count": 2}]
    expected = {0: {"host": True, "bytes": np.array([1e-310, 2.0]).tobytes(), "atol": 2.0, "rtol": 0.0}}
    for got in ([1.0, 2.0], [float("nan"), float("inf")]):
        rr = SimpleNamespace(outputs=[{"values": got, "elem": "f64", "read_back": 2, "count": 2}])
        ev = verdict.expected_verdict(rr, meta, spec, expected)
        json.dumps(ev, allow_nan=False)
    assert verdict.expected_verdict(SimpleNamespace(outputs=[{"values": [1.0, 2.0], "elem": "f64", "read_back": 2,
                                                              "count": 2}]), meta, spec, expected)["pass"] is True


def test_an_empty_expected_verdict_compared_nothing():
    assert run_outcome._expected_state({"pass": True, "numel": 0, "n_diff": 0, "max_abs": 0}) == "unknown"
    assert run_outcome._expected_state({"pass": True, "numel": 3}) == "pass"


def test_worst_passing_counts_zero_reference_differences():
    o = run_outcome._worst_passing({"state": "pass"}, [
        ({"name": "y", "max_abs": 1e-6, "max_rel": 0.0, "zero_ref_diffs": 1}, "expected", None)])
    assert o["worst_passing"]["rel"] is None and o["worst_passing"]["zero_ref_diffs"] == 1, o
    from lineinfo_split.serve.run import records
    assert "zero_ref_diffs" in records._CHECK_KEYS


# the timing gate's output check

def test_output_gate_counts_a_zero_reference_in_max_rel():
    d = output_gate.compare_values([0.0, 1.0], [1.0, 1.5])
    assert d["max_rel"] == math.inf and "max rel inf" in output_gate._diff_words(d), d
    assert output_gate.compare_values([2.0], [3.0])["max_rel"] == 0.5


# a trace comparison's per-metric differences (comparison.py imports libclang, so it runs in a child with a stub)

_METRIC = """
import sys
from unittest import mock
try:
    import clang.cindex  # noqa: F401
except ImportError:
    sys.modules["clang"] = mock.MagicMock()
    sys.modules["clang.cindex"] = sys.modules["clang"].cindex
from lineinfo_split import comparison
def series(sid, v):
    return {"id": sid, "instances": [{"warp": 0, "iter": 0, "occ": 0, "seq": 1, "type": "u64", "lanes": [[0, v]]}]}
m = comparison._metric(0, series("a", 2**53 + 1), series("b", 2**53))
print(m["different"], m["max_abs"])
f = series("b", float(2**53))
f["instances"][0]["type"] = "f64"
m = comparison._metric(0, series("a", 2**53 + 1), f)
print(m["different"], m["max_abs"])
# a cell set aside as not comparable leaves the agreement partial, never "equal"
two = lambda sid, v: {"id": sid, "instances": [series(sid, v)["instances"][0],
                                              dict(series(sid, v)["instances"][0], seq=2, iter=1)]}
real = comparison.comparable
comparison.comparable = lambda x, y, enc: x.get("seq") != 2
m = comparison._metric(0, two("a", 5), two("b", 5))
comparison.comparable = real
print(m["relation"], m.get("set_aside"), "set aside" in comparison._metric_brief(m))
"""


def test_trace_metric_keeps_integer_differences_past_2_53():
    out = subprocess.run([sys.executable, "-c", _METRIC], capture_output=True, text=True, timeout=60,
                         env=dict(os.environ))
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split() == ["1", "1.0", "1", "1.0", "equal-where-comparable", "1", "True"], out.stdout


def test_h5_diff_judges_only_exactly_held_differences():
    # 2**53 + 1 - 1.75 is 2**53 - 0.75, which float64 rounds onto the tolerance
    d = _diff([2 ** 53 + 1], [1.75], np.int64, np.float64, atol=2.0 ** 53 - 1, rtol=0.0)
    assert d["allclose"] is False, d
    # a difference of exactly 2**53 is held exactly, so it meets an equal tolerance
    d = _diff([2 ** 52 + 1], [1 - 2.0 ** 52], np.int64, np.float64, atol=2.0 ** 53, rtol=0.0)
    assert d["allclose"] is True, d
    assert _diff([1], [2.0 ** 64], np.int64, np.float64)["max_abs_approximate"] is True


def test_h5_diff_past_the_exact_python_limit_marks_the_difference_approximate(monkeypatch):
    monkeypatch.setattr(h5x, "_EXACT_PY_MAX", 0)
    # 2**52 + 1 against 2**52 - 0.5 differ by exactly 1.5. Past the limit the difference
    # shown is approximate, but the verdict is still exact.
    d = _diff([2 ** 52 + 1], [2.0 ** 52 - 0.5], np.int64, np.float64, atol=2.0, rtol=0.0)
    assert d["allclose"] is True and d["max_abs_approximate"] is True, d
    monkeypatch.setattr(h5x, "_EXACT_PY_MAX", 100_000)
    d = _diff([2 ** 52 + 1], [2.0 ** 52 - 0.5], np.int64, np.float64, atol=2.0, rtol=0.0)
    assert d["allclose"] is True and d["max_abs"] == 1.5, d


@pytest.mark.parametrize("ref, new, tol", [
    ([2 ** 52], [-0.25], 1.0),
    ([2 ** 54 - 1], [2 ** 54 - 1 + 2 ** 34], 2.0 ** -20),
])
def test_a_pair_at_the_tolerance_is_settled_exactly(ref, new, tol):
    assert accept.compare_values(ref, new, tol=tol)["mismatches"] == 1


def test_a_nonfinite_mismatch_shows_an_unbounded_error():
    c = accept.compare_values([0.0, 1.0], [float("inf"), float("nan")], tol=0.0)
    assert c["mismatches"] == 2 and c["zero_ref_diffs"] == 1
    assert c["max_abs_diff"] != 0 and c["max_rel_diff"] != 0


@pytest.mark.parametrize("a, b, atol, rtol, close", [
    (np.array([-0.25]), np.array([2 ** 52], dtype=np.int64), 0.0, 1.0, False),
    (np.array([2 ** 53 + 1], dtype=np.int64), np.array([2 ** 53], dtype=np.int64), 0.0, 1e-5, True),
    (np.array([2 ** 53 + 1], dtype=np.int64), np.array([2 ** 53], dtype=np.int64), 1.0, 0.0, True),
])
def test_diff_arrays_settles_the_tolerance_boundary_exactly(a, b, atol, rtol, close):
    d = h5x.diff_arrays(a, b, dtype_a=str(a.dtype), dtype_b=str(b.dtype), atol=atol, rtol=rtol)
    assert d["allclose"] is close


def test_diff_arrays_never_passes_an_infinity_against_a_finite_reference():
    a, b = np.array([np.inf]), np.array([1e308])
    assert h5x.diff_arrays(a, b, dtype_a="float64", dtype_b="float64", atol=0.0, rtol=2.0)["allclose"] is False


@pytest.mark.parametrize("pad", [99_999, 100_000])
def test_equal_padding_does_not_change_a_large_integer_verdict(pad):
    a = np.zeros(pad + 1, dtype=np.int64)
    b = np.zeros(pad + 1, dtype=np.int64)
    a[0], b[0] = 2 ** 53 + 1, 2 ** 53
    d = h5x.diff_arrays(a, b, dtype_a="int64", dtype_b="int64", atol=0.0, rtol=1e-5)
    assert d["allclose"] is True and d["failed_elements"] == 0
