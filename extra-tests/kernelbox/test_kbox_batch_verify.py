#!/usr/bin/env python3
"""Hermetic tests for `kbox_batch._verify` — the NaN-aware tensor
comparator used by registry-mode batch tests.

NaN/inf mismatches fail at ANY tolerance. (The historical
``_NAN_TOLERANCE_THRESHOLD`` carve-out — atol >= 1e20 tolerated NaN
mismatches — was removed 2026-06-12: the regenerated registry
eliminated every >=1e20 budget, so the carve-out was dead code that
silently diverged from the deployed comparator.) The comparator also
echoes input values on failure. A known bug is that
kbox_batch used to compare `result` against `expected` without
wrapping `expected` in a list, silently iterating tensor elements —
fixed in source; pin the current behaviour so it doesn't regress.
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch")  # the CPU suite has no torch; a KernelBox environment does

@pytest.fixture
def _verify():
    import importlib
    return importlib.import_module("kernelbox.batch_cli")._verify


# ── Positive match cases ──────────────────────────────────────

def test_identical_tensors_pass(_verify):
    import torch
    ok, msg = _verify(torch.tensor([1.0, 2.0, 3.0]),
                       torch.tensor([1.0, 2.0, 3.0]),
                       atol=1e-5)
    assert ok, msg


def test_tensors_within_atol_pass(_verify):
    import torch
    ok, _ = _verify(torch.tensor([1.0, 2.0, 3.0]),
                     torch.tensor([1.0, 2.0, 3.0 + 1e-7]),
                     atol=1e-5)
    assert ok


def test_tensors_within_rtol_pass(_verify):
    import torch
    ok, msg = _verify(
        torch.tensor([1.0e9 + 1024.0]),
        torch.tensor([1.0e9]),
        atol=1e-5,
        rtol=1e-5,
    )
    assert ok, msg


def test_single_tensor_wraps_to_list(_verify):
    """A single tensor argument must be treated as a 1-element
    list — otherwise `zip` iterates elements and comparisons go
    off the rails."""
    import torch
    ok, _ = _verify(torch.zeros(4), torch.zeros(4), atol=1e-5)
    assert ok


def test_matching_nans_at_same_positions_pass(_verify):
    """Both sides have NaN at the same position → not a NaN
    mismatch, and the finite-diff path checks only the non-NaN
    positions. Pin this so kernels that legitimately produce NaN
    (div-by-zero) pass when the reference matches."""
    import torch
    r = torch.tensor([1.0, float("nan"), 3.0])
    e = torch.tensor([1.0, float("nan"), 3.0])
    ok, _ = _verify(r, e, atol=1e-5)
    assert ok


# ── Negative cases ────────────────────────────────────────────

def test_out_of_tolerance_fails_with_index_and_values(_verify):
    import torch
    r = torch.tensor([1.0, 99.0, 3.0])
    e = torch.tensor([1.0, 2.0, 3.0])
    ok, msg = _verify(r, e, atol=1e-5)
    assert not ok
    assert "@1" in msg  # fail index
    assert "got=9.900000e+01" in msg
    assert "exp=2.000000e+00" in msg
    assert "rtol=" in msg


def test_nan_mismatch_at_low_atol_fails(_verify):
    """NaN on one side only is a real error at normal tolerances."""
    import torch
    r = torch.tensor([1.0, float("nan"), 3.0])
    e = torch.tensor([1.0, 2.0, 3.0])
    ok, msg = _verify(r, e, atol=1e-5)
    assert not ok
    assert "NaN@1" in msg


def test_output_count_mismatch_reports_numbers(_verify):
    import torch
    ok, msg = _verify([torch.zeros(4)],
                       [torch.zeros(4), torch.ones(4)], atol=1e-5)
    assert not ok
    assert "count mismatch" in msg
    assert "1 vs 2" in msg


def test_shape_mismatch_reports_both_shapes(_verify):
    import torch
    r = torch.zeros(4)
    e = torch.zeros(8)
    ok, msg = _verify(r, e, atol=1e-5)
    assert not ok
    # Shape mismatch is reported before numeric comparison.
    assert "shape" in msg
    assert "(4,)" in msg
    assert "(8,)" in msg


# ── NaN/inf mismatches fail unconditionally ───────────────────

def test_nan_mismatch_fails_even_at_extreme_atol(_verify):
    """2026-06-12: the `_NAN_TOLERANCE_THRESHOLD` carve-out is GONE.
    NaN mismatches fail at any tolerance. A
    >=1e20 atol previously made the check fully vacuous (finite
    garbage passed the atol, NaN layouts passed the carve-out)."""
    import torch
    r = torch.tensor([1.0, float("nan"), 3.0])
    e = torch.tensor([1.0, 2.0, 3.0])
    for atol in (1e19, 1e20, 1e30):
        ok, msg = _verify(r, e, atol=atol)
        assert not ok
        assert "NaN@1" in msg


def test_inf_mismatch_fails_even_at_extreme_atol(_verify):
    import torch
    r = torch.tensor([float("inf"), 2.0])
    e = torch.tensor([1.0, 2.0])
    for atol in (1e20, 1e30):
        ok, msg = _verify(r, e, atol=atol)
        assert not ok
        assert "Inf@0" in msg


# ── Input echoing on failure ──────────────────────────────────

def test_failure_message_includes_input_values_when_provided(_verify):
    """When `inputs` is passed and a tensor at the failing index
    exists, its value is appended to the message. Pin — agents
    use this to understand WHICH input triggered the failure
    without having to re-run with printf instrumentation."""
    import torch
    r = torch.tensor([1.0, 99.0, 3.0])
    e = torch.tensor([1.0, 2.0, 3.0])
    inp = torch.tensor([10.0, 20.0, 30.0])
    ok, msg = _verify(r, e, atol=1e-5, inputs=[inp])
    assert not ok
    assert "in0=2.000000e+01" in msg  # input value at position 1


def test_failure_message_inputs_none_omitted_cleanly(_verify):
    """Not passing inputs must not crash; failure message still
    carries got/exp + position."""
    import torch
    r = torch.tensor([99.0])
    e = torch.tensor([0.0])
    ok, msg = _verify(r, e, atol=1e-5)
    assert not ok
    assert "inputs=" not in msg


# ── Dtype normalization ───────────────────────────────────────

def test_result_dtype_upcast_to_expected_for_comparison(_verify):
    """If result is fp16 and expected is fp32, comparator casts
    result UP to fp32 before comparing. Pin this so a mixed-dtype
    kernel (legitimate, common) isn't rejected for the dtype
    difference alone."""
    import torch
    r = torch.tensor([1.0, 2.0], dtype=torch.float16)
    e = torch.tensor([1.0, 2.0], dtype=torch.float32)
    ok, _ = _verify(r, e, atol=1e-3)  # fp16 worst-case tolerance
    assert ok


# ── Skip-list semantics for non-tensor values ──────────────────

def test_non_tensor_entries_skipped(_verify):
    """If `expected` contains a non-tensor value (e.g. a tolerance
    dict slid into the list by accident), the comparator skips
    rather than crashes. Pin current lenient behaviour — a
    stricter check would break recipes that rely on heterogeneous
    expected lists."""
    import torch
    r = [torch.zeros(4)]
    e = [torch.zeros(4)]
    # Add a non-tensor to both — verifier skips via isinstance check.
    r.append({"note": "not a tensor"})
    e.append({"note": "not a tensor"})
    ok, _ = _verify(r, e, atol=1e-5)
    assert ok
