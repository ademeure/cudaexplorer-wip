"""The run_cubin numscope collector names each output by its own index and never compares
integers with floats."""
import numpy as np
import pytest

from kernelbox._numscope_hook import NumscopeCollector

pytest.importorskip("numscope")


def test_html_report_names_outputs_by_their_own_index():
    ns = NumscopeCollector({"html": True})
    ns.analyze("case", [np.array([1.0, 2.0]), np.array([5.0, 6.0])],
               [None, np.array([5.0, 6.0])], True)
    assert [k for k in ns._html_case["outputs"]] == ["out1"]


def test_a_count_mismatch_is_an_error_not_a_truncation():
    ns = NumscopeCollector(True)
    ns.analyze("case", [np.array([1.0]), np.array([2.0])], [np.array([1.0])], True)
    assert "pair by position" in ns.cases[0]["error"]


def test_mixed_integer_and_float_outputs_are_not_compared():
    out = NumscopeCollector._output_summary(np.array([2 ** 53 + 1], np.int64),
                                            np.array([float(2 ** 53)]))
    assert "headline" not in out and "not compared" in out["skipped"]


def test_bitwise_identity_needs_elements_of_one_kind():
    ns = NumscopeCollector({"bitwise": True, "html": True})
    ns.analyze("case", [np.array([1065353216], np.int32), np.array([1.0], np.float32)],
               [np.array([1.0], np.float32), np.array([1.0], np.float32)], False)
    bitwise = ns.cases[0]["bitwise"]
    assert "skipped" in bitwise[0] and bitwise[1]["identical"]
    assert list(ns._html_case["outputs"]) == ["out1"]
    empty = NumscopeCollector({"bitwise": True})
    empty.analyze("case", [np.zeros(0, np.float32)], [np.zeros(0, np.float32)], True)
    assert "skipped" in empty.cases[0]["bitwise"][0]
