"""KernelBox's own comparisons (_verify, verify_nan_aware, dump_diff, error.py) show no agreement
that is not there: no value is rounded before the subtraction, and zero elements are no pass.
These need torch and skip without it."""
import math

import pytest

torch = pytest.importorskip("torch")
h5py = pytest.importorskip("h5py")

from kernelbox import _h5_diff  # noqa: E402
from kernelbox._verify import _verify  # noqa: E402
from kernelbox.case_validators import verify_nan_aware  # noqa: E402
from kernelbox.error import compute_errors, error_summary, ulp_error  # noqa: E402


def verify(out, exp, atol=0.0, rtol=0.0):
    covered = []
    ok, msg = _verify(out, exp, None, atol=atol, rtol=rtol, coverage=covered)
    return ok, msg, covered


@pytest.mark.parametrize("out, exp", [
    (torch.tensor([2], dtype=torch.int32), torch.tensor([2.5])),
    (torch.tensor([16777216.0]), torch.tensor([2 ** 24 + 1])),
    (torch.tensor([2 ** 24 + 1]), torch.tensor([2 ** 24])),
    (torch.tensor([2 ** 53 + 1]), torch.tensor([2 ** 53])),
    (torch.tensor([2 ** 53 + 1]), torch.tensor([float(2 ** 53)], dtype=torch.float64)),
    (torch.tensor([1.0], dtype=torch.float64), torch.tensor([1.0 + 1e-12], dtype=torch.float64)),
    (torch.tensor([True]), torch.tensor([0.5])),
])
def test_verify_sees_differences_a_narrowing_cast_hid(out, exp):
    ok, msg, _ = verify(out, exp)
    assert not ok and "FAIL" in msg


@pytest.mark.parametrize("out, exp", [
    (torch.tensor([2 ** 60]), torch.tensor([float(2 ** 60)], dtype=torch.float64)),
    (torch.tensor([3], dtype=torch.int32), torch.tensor([3.0])),
    (torch.tensor([float("nan"), float("inf")]), torch.tensor([float("nan"), float("inf")])),
    (torch.arange(4.0), torch.arange(4.0).reshape(2, 2)),
])
def test_verify_passes_what_agrees(out, exp):
    ok, msg, covered = verify(out, exp)
    assert ok and "PASS" in msg and covered == [True]


def test_a_plain_number_expected_keeps_its_value():
    # It used to become a tensor of the output's dtype: 2.5 truncated to 2 and passed.
    ok, _, _ = verify({"y": torch.tensor([2], dtype=torch.int32)}, {"y": 2.5})
    assert not ok
    ok, _, _ = verify({"y": torch.tensor([0.1], dtype=torch.float64)}, {"y": 0.1})
    assert ok


def test_verify_reports_a_nan_mismatch_truthfully():
    ok, msg, _ = verify(torch.tensor([float("nan")]), torch.tensor([1.0]), 1e-5, 1e-5)
    assert not ok and "err=nan" in msg and "1/1 elements" in msg


def test_zero_elements_are_not_compared():
    ok, msg, covered = verify(torch.empty(0), torch.empty(0))
    assert ok and "not compared (0 elements)" in msg and covered == [False]


def test_a_missing_dict_output_fails_plainly():
    ok, msg, _ = verify({"a": torch.ones(1)}, {"a": torch.ones(1), "b": torch.ones(1)})
    assert not ok and "no 'b' output" in msg


def test_verify_nan_aware_compares_without_narrowing_and_names_a_prefix():
    ok, _ = verify_nan_aware([torch.tensor([2 ** 24 + 1])], [torch.tensor([2 ** 24])], 0, 0)
    assert not ok
    ok, _ = verify_nan_aware([torch.tensor([1.0], dtype=torch.float64)],
                             [torch.tensor([1.0 + 1e-12], dtype=torch.float64)], 0, 0)
    assert not ok
    ok, msg = verify_nan_aware([torch.tensor([1.0, 2.0, 999.0])], [torch.tensor([1.0, 2.0])], 0, 0)
    assert ok and "first 2 of 3" in msg


def test_dump_diff_keeps_dtypes_shapes_and_counts_honest(tmp_path):
    groups = _h5_diff._build_diff(
        [torch.tensor([2 ** 53]), torch.ones(3), torch.tensor([1e-20, 0.0])],
        [torch.tensor([2 ** 53 + 1]), torch.ones(1), torch.tensor([2e-20, 1.0])],
        ["i64", "short", "tiny"], atol=0, rtol=0)
    meta = {name: m for name, _t, m in groups}
    assert meta["i64"]["max_abserr"] == 1.0 and meta["i64"]["n_failing"] == 1
    assert "shape mismatch" in meta["short"]["error"]
    assert meta["tiny"]["max_relerr"] == pytest.approx(1.0)
    assert meta["tiny"]["n_zero_ref_diff"] == 1
    with pytest.raises(ValueError, match="1 actual outputs for 2 expected"):
        _h5_diff._build_diff([torch.ones(2), torch.ones(2)], [torch.ones(2)], None)

    path = tmp_path / "diff.h5"
    _h5_diff.dump_diff(str(path), [torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0])],
                       [torch.tensor([1.0, float("nan")]), torch.tensor([1.0, 2.0])],
                       names=["nan_out", "good"], mode="min")
    with h5py.File(path) as f:
        assert list(f) == ["nan_out"]
        assert f["nan_out"].attrs["max_abserr"] == math.inf

    path = tmp_path / "native.h5"
    _h5_diff.dump_diff(str(path), [torch.tensor([2 ** 53], dtype=torch.int64)],
                       [torch.tensor([2 ** 53 + 1], dtype=torch.int64)])
    with h5py.File(path) as f:
        assert f["output_0/actual"][0] == 2 ** 53 + 1


def test_error_summary_marks_empty_and_zero_reference():
    s = error_summary(*compute_errors(torch.empty(0), torch.empty(0)))
    assert s["n_total"] == 0 and math.isnan(s["max_abs"])
    s = error_summary(*compute_errors(torch.tensor([1e-300, 1.0], dtype=torch.float64),
                                      torch.tensor([0.0, 1.0], dtype=torch.float64)))
    assert s["n_zero_ref"] == 1 and s["max_rel"] == math.inf


def test_ulp_error_uses_the_wider_grid_and_infinities():
    one = torch.tensor([1.0], dtype=torch.float64)
    assert ulp_error(one, torch.tensor([1.0 + 1e-12], dtype=torch.float64))[0] > 0
    assert ulp_error(torch.tensor([float("inf")]), torch.tensor([3.4028234663852886e38]))[0] \
        == math.inf
    assert ulp_error(torch.tensor([1.0]), torch.tensor([1.0]))[0] == 0
    with pytest.raises(ValueError, match="floating"):
        ulp_error(torch.tensor([2 ** 24 + 1]), torch.tensor([2 ** 24]))


@pytest.mark.parametrize("out, exp, atol, rtol", [
    (torch.tensor([2 ** 53]), torch.tensor([float("inf")]), 1e-5, 1e-5),
    # The difference is exactly 2**44; the tolerance is 2**44 - 2**-16.
    (torch.tensor([2 ** 60 - 1 + 2 ** 44]), torch.tensor([2 ** 60 - 1]), 0.0, 2.0 ** -16),
])
def test_exact_integer_path_never_rounds_into_a_pass(out, exp, atol, rtol):
    ok, _, _ = verify(out, exp, atol, rtol)
    assert not ok


def test_a_list_that_float64_would_round_is_refused():
    ok, msg, _ = verify({"y": torch.tensor([2.0 ** 53, 1.0], dtype=torch.float64)},
                        {"y": [2 ** 53 + 1, 1.0]})
    assert not ok and "2**53" in msg


def test_narrow_float_output_passes_as_the_rounded_reference_and_says_so():
    x = torch.linspace(-3, 3, 64)
    ok, msg, _ = verify(x.bfloat16(), x, 1e-5, 1e-5)
    assert ok and "rounded to bfloat16" in msg
    ok, _, _ = verify((x + 0.1).bfloat16(), x, 1e-5, 1e-5)
    assert not ok


def test_other_layouts_of_one_count_compare_in_flat_order_and_say_so():
    ok, msg, _ = verify(torch.arange(24.0).reshape(6, 4), torch.arange(24.0).reshape(2, 3, 4))
    assert ok and "flat order" in msg


def test_float8_and_complex_do_not_crash_or_pass_silently():
    a = torch.tensor([1.0, 2.0]).to(torch.float8_e4m3fn)
    assert verify(a, a)[0]
    ok, msg = verify_nan_aware(torch.tensor([1 + 2j]), torch.tensor([1 + 3j]), 0, 0)
    assert not ok and "complex" in msg
    meta = _h5_diff._build_diff([torch.tensor([1 + 3j])], [torch.tensor([1 + 2j])], None)[0][2]
    assert "complex" in meta["error"]


def test_verify_nan_aware_names_the_failing_element():
    ok, msg = verify_nan_aware([torch.tensor([101.0, 0.01])], [torch.tensor([100.0, 0.0])],
                               0, 0.02)
    assert not ok and "@1" in msg


def test_dump_keeps_broadcast_expected_and_slash_names_readable():
    (name, tensors, meta), = _h5_diff._build_diff([torch.tensor(0.0)], [torch.zeros(4, 4)],
                                                  ["block/y"])
    assert name == "block_y" and tensors["expected"].shape == (4, 4)
    assert meta["n_failing"] == 0 and "broadcast" in meta["note"]


def test_relative_error_does_not_overflow_into_a_zero_reference():
    meta = _h5_diff._build_diff([torch.tensor([1e-35, 1.0])], [torch.tensor([1e10, 1.0])],
                                None)[0][2]
    assert meta["max_relerr"] > 1e44 and meta["n_zero_ref_diff"] == 0
    s = error_summary(*compute_errors(torch.tensor([1e10, 1.0]), torch.tensor([1e-35, 1.0])))
    assert s["n_zero_ref"] == 0 and s["max_rel"] > 1e44


@pytest.mark.parametrize("out, exp", [
    (torch.tensor([math.inf], dtype=torch.float16), torch.tensor([70000.0])),
    (torch.tensor([-math.inf]), torch.tensor([-1e50], dtype=torch.float64)),
])
def test_an_overflowing_rounding_never_passes_and_the_diff_agrees(out, exp):
    ok, _, _ = verify(out, exp)
    assert not ok
    meta = _h5_diff._build_diff([exp], [out], None, atol=0.0, rtol=0.0)[0][2]
    assert meta["n_failing"] == 1 and meta["n_nonfinite_mismatch"] == 1


def test_the_diff_counts_a_rounded_reference_as_passing_like_the_verdict():
    x = torch.linspace(-3, 3, 64)
    meta = _h5_diff._build_diff([x], [x.bfloat16()], None, atol=1e-5, rtol=1e-5)[0][2]
    assert meta["n_failing"] == 0


def test_two_finite_float32_values_whose_difference_overflows_are_no_nonfinite_mismatch():
    out, exp = torch.tensor([3e38]), torch.tensor([-3e38])
    assert not verify(out, exp)[0]
    meta = _h5_diff._build_diff([exp], [out], None, atol=0.0, rtol=0.0)[0][2]
    assert meta["n_failing"] == 1 and meta["n_nonfinite_mismatch"] == 0
    assert meta["max_relerr"] == 2.0 and math.isfinite(meta["mean_abserr"])


def test_a_tiny_nonzero_reference_is_no_zero_reference():
    a = torch.tensor([1.0], dtype=torch.float64)
    e = torch.tensor([1e-320], dtype=torch.float64)
    assert error_summary(*compute_errors(a, e), expected=e)["n_zero_ref"] == 0
    z = torch.tensor([0.0], dtype=torch.float64)
    assert error_summary(*compute_errors(a, z), expected=z)["n_zero_ref"] == 1


def test_a_float32_pair_just_outside_the_default_tolerance_fails_in_verdict_and_diff():
    out, exp = torch.tensor([-1.004e-10]), torch.tensor([1e-5])
    assert not verify(out, exp, 1e-5, 1e-5)[0]
    meta = _h5_diff._build_diff([exp], [out], None, atol=1e-5, rtol=1e-5)[0][2]
    assert meta["n_failing"] == 1


def test_error_summary_calls_an_overflowing_finite_difference_no_nonfinite_mismatch():
    s = error_summary(*compute_errors(torch.tensor([3e38]), torch.tensor([-3e38])))
    assert s["n_nan_mm"] == 0 and s["max_rel"] == 2.0
