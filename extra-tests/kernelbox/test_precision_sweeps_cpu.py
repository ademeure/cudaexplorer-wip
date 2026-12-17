"""CPU integration coverage for the compound precision sweeps."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")  # the CPU suite has no torch; a KernelBox environment does
SCRIPTS = Path(__file__).resolve().parents[2] / "studio" / "kernelbox" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


import error_budget
import sweep_backward
import sweep_precision


def test_real_compound_sweeps_and_budget_run_on_cpu():
    kwargs = {"variances": [1.0], "hidden_dims": [8], "batch": 2,
              "device": "cpu"}
    forward = sweep_precision.sweep("rmsnorm", **kwargs)
    backward = sweep_backward.sweep_backward("rmsnorm", **kwargs)
    budget = error_budget.check_budget("rmsnorm", "f32", "fwd", **kwargs)
    assert len(forward) == len(backward) == 1
    assert "error" not in forward[0] and "error" not in backward[0]
    assert backward[0]["n_nan_mm"] == 0
    assert budget[0] is True


def test_forward_sweep_preserves_sub_float32_error(monkeypatch):
    monkeypatch.setitem(sweep_precision.COMPOUND_OPS, "sub_f32_delta", {
        "fn": lambda x: x + 2.0 ** -25,
        "make": lambda batch, dim, std, device="cuda": (
            torch.ones(batch, dim, device=device),),
    })
    row = sweep_precision.sweep(
        "sub_f32_delta", variances=[1.0], hidden_dims=[1], batch=1,
        device="cpu")[0]
    assert row["rms_abs"] == 2.0 ** -25


def test_backward_sweep_preserves_sub_float32_error(monkeypatch):
    monkeypatch.setitem(sweep_backward.BACKWARD_OPS, "sub_f32_delta", {
        "fn": lambda x: x * (1.0 + 2.0 ** -25),
        "make": lambda batch, dim, std, device="cuda": (
            torch.ones(batch, dim, device=device),),
    })
    row = sweep_backward.sweep_backward(
        "sub_f32_delta", variances=[1.0], hidden_dims=[1], batch=1,
        device="cpu")[0]
    assert row["grad_rms"] == 2.0 ** -25


def test_error_budget_preserves_sub_float32_error(monkeypatch):
    monkeypatch.setitem(error_budget.OPS, "sub_f32_delta", {
        "fn": lambda x: x + 2.0 ** -25,
        "make": lambda batch, dim, std, device="cuda": (
            torch.ones(batch, dim, device=device),),
    })
    monkeypatch.setitem(
        error_budget.BUDGETS, ("sub_f32_delta", "f32", "fwd"), 1.0)
    passed, rms, _ = error_budget.check_budget(
        "sub_f32_delta", "f32", "fwd", variances=[1.0], hidden_dims=[1],
        batch=1, device="cpu")
    assert passed is True
    assert rms == 2.0 ** -25


def test_error_budget_fails_on_one_hard_mismatch(monkeypatch):
    def inject_inf_in_test_dtype(x):
        out = x.clone()
        if x.dtype != torch.float64:
            out.reshape(-1)[0] = float("inf")
        return out

    monkeypatch.setitem(error_budget.OPS, "hard_mismatch", {
        "fn": inject_inf_in_test_dtype,
        "make": lambda batch, dim, std, device="cuda": (
            torch.ones(batch, dim, device=device),),
    })
    monkeypatch.setitem(
        error_budget.BUDGETS, ("hard_mismatch", "f32", "fwd"), 1.0)
    passed, rms, _ = error_budget.check_budget(
        "hard_mismatch", "f32", "fwd", variances=[1.0], hidden_dims=[2],
        batch=1, device="cpu")
    assert passed is False
    assert math.isinf(rms)


def test_relative_budget_fails_on_one_hard_mismatch(monkeypatch):
    def fused(x):
        out = x.clone()
        out.reshape(-1)[0] = float("inf")
        return out

    monkeypatch.setitem(error_budget.FUSION_OPS, "hard_mismatch", {
        "unfused": lambda x: x,
        "fused": fused,
        "make": lambda batch, dim, std, device="cuda": (
            torch.ones(batch, dim, device=device),),
    })
    monkeypatch.setitem(
        error_budget.RELATIVE_BUDGETS,
        ("hard_mismatch", "f32", "fwd"), 2.0)
    result = error_budget.check_relative_budget(
        "hard_mismatch", "f32", "fwd", variances=[1.0], hidden_dims=[2],
        batch=1, device="cpu")
    assert result[0] is False
    assert math.isinf(result[1]) and math.isinf(result[3])


def test_budget_fusion_variants_preserve_storage_dtype_and_real_gradients():
    # Inspect the actual tensors consumed by the budget comparer, including
    # the output cast that distinguishes register math from storage precision.
    for name in ("gelu_rmsnorm", "silu_rmsnorm", "gelu_layernorm"):
        spec = error_budget.FUSION_OPS[name]
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            for mode in ("fused", "unfused"):
                torch.manual_seed(42)
                inputs = tuple(t.to(dtype) for t in spec["make"](2, 8, 1.0, "cpu"))
                inputs[0].requires_grad_(True)
                output = spec[mode](*inputs)
                assert output.dtype == dtype, (name, mode, dtype)
                assert output.shape == (2, 8)
                output.backward(torch.ones_like(output))
                gradient = inputs[0].grad
                assert gradient is not None and gradient.shape == (2, 8)
                assert gradient.dtype == dtype
                assert torch.isfinite(output).all() and torch.isfinite(gradient).all()
