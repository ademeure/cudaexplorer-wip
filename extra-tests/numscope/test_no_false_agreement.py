"""NumScope shows no agreement that is not there: integers float64 would round are refused, an
empty exact output is no match, a verdict says dtype-inherent only when it can tell, and the
binary heatmap marks exact cells."""
import numpy as np
import pytest

from numscope.binary import profile_binary
from numscope.html import _html_accuracy_report_payload
from numscope.metrics import compare_arrays, compare_exact
from numscope.report import profile_arrays, profile_candidates


def test_integer_truth_past_2_53_is_refused_on_the_float_path():
    with pytest.raises(ValueError, match="2\\*\\*53"):
        compare_arrays(np.array([float(2 ** 53)]), np.array([2 ** 53 + 1], np.int64), "float64")
    with pytest.raises(ValueError, match="2\\*\\*53"):
        profile_arrays(np.array([float(2 ** 53)]), np.array([2 ** 53 + 1], np.int64), "float64")
    # Integers that float64 holds exactly still compare, and an input axis is no compared value.
    s = compare_arrays(np.array([float(2 ** 60), 3.0]), np.array([2 ** 60, 3], np.int64), "float64")
    assert s.ulp_stats()["max"] == 0
    rep = profile_arrays(np.array([1.0, 2.0]), np.array([1.0, 2.0]), "float64",
                         input_axes={"id": np.array([2 ** 53 + 1, 2 ** 53 + 3], np.int64)})
    assert rep.candidate.ulp_stats()["max"] == 0


def test_empty_exact_output_is_no_match():
    assert compare_exact(np.array([], np.int32), np.array([], np.int32)).headline() \
        == "no comparable elements"


def _spurious_nan_report():
    xs = np.linspace(-2, 2, 64)

    def bad_exp(x):
        y = np.exp(np.asarray(x, dtype=np.float32)).astype(np.float64)
        y[::7] = np.nan
        return y
    return profile_candidates("exp", {"bad": bad_exp}, "float32", inputs=xs, truth=np.exp(xs))


def test_without_an_excess_series_pathologies_are_not_called_dtype_inherent():
    rep = _spurious_nan_report()
    assert "dtype-inherent" not in rep.verdict()
    assert "spurious_nan" in rep.verdict()
    assert rep.defect_count() == 10
    assert _html_accuracy_report_payload(rep, {"series": {}})["defects"] == 10


def test_binary_heatmap_marks_exact_cells_apart_from_small_errors():
    a, b = np.array([1.0, 2.0]), np.array([1.0, 3.0])
    A, B = np.meshgrid(a, b, indexing="xy")
    truth = (A * B).reshape(-1)
    cand = truth.copy()
    cand[1] = np.nextafter(np.float32(2.0), np.float32(3.0))
    hm = profile_binary("mul", cand, "float32", truth=truth, a_axis=a, b_axis=b).heatmap()
    assert hm["exact"] == [[True, False], [True, True]]
    assert hm["ulp"][0][0] is None and hm["ulp"][0][1] == 0.0


def test_every_compared_value_path_refuses_rounded_integers():
    a, b = np.array([float(2 ** 53)]), np.array([2 ** 53 + 1], np.int64)
    with pytest.raises(ValueError, match="2\\*\\*53"):
        profile_binary("mul", a, "float64", truth=b, a_axis=[1.0], b_axis=[1.0])
    with pytest.raises(ValueError, match="2\\*\\*53"):
        profile_candidates("exp", {"bad": a}, "float64", inputs=[0.0], truth=b)
    with pytest.raises(ValueError, match="2\\*\\*53"):
        compare_arrays(a, np.array([2 ** 53 + 1], object), "float64")
    with pytest.raises(ValueError, match="2\\*\\*53"):
        compare_arrays(np.array([float(2 ** 53), 1.0]), [2 ** 53 + 1, 1.0], "float64")


def test_a_candidate_named_like_the_excess_series_is_no_excess_series():
    rep = profile_candidates("exp", {"bad": np.array([np.nan]),
                                     "excess (vs round-to-nearest)": np.array([1.0])},
                             "float32", inputs=np.array([0.0]), truth=np.array([1.0]))
    assert rep.defect_count() == 1 and "dtype-inherent" not in rep.verdict()


def test_render_claims_no_accuracy_from_absent_pathologies():
    text = profile_arrays(np.array([2.0]), np.array([1.0]), "float32").render()
    assert "matches dtype's correct behavior" not in text
