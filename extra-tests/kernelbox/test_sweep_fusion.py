"""CPU coverage for the fusion-precision sweep."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")  # the CPU suite has no torch; a KernelBox environment does
SCRIPTS = Path(__file__).resolve().parents[2] / "studio" / "kernelbox" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


import sweep_fusion  # noqa: E402


def test_every_fusion_pair_runs_on_cpu():
    for name in sweep_fusion.FUSION_PAIRS:
        rows = sweep_fusion.sweep_fusion(
            name,
            device="cpu",
            variances=[1.0],
            hidden_dims=[8],
            batch=2,
        )
        assert len(rows) == 1
        assert "error" not in rows[0], (name, rows[0].get("error"))
        assert all(rows[0][f"{mode}_n_nan_mm"] == 0
                   for mode in sweep_fusion.MODES)


def test_auto_device_falls_back_to_cpu_without_cuda(monkeypatch):
    monkeypatch.setattr(sweep_fusion.torch.cuda, "is_available", lambda: False)
    rows = sweep_fusion.sweep_fusion(
        "gelu_rmsnorm",
        device="auto",
        variances=[1.0],
        hidden_dims=[8],
        batch=2,
    )
    assert len(rows) == 1 and "error" not in rows[0]


def test_sweep_preserves_sub_float32_error_against_f64(monkeypatch):
    """The sweep must not round its f64 reference to f32 before comparison."""
    monkeypatch.setitem(sweep_fusion.FUSION_PAIRS, "sub_f32_delta", {
        "unfused": lambda x: x + 2.0 ** -25,
        "make": lambda batch, dim, std, device: (
            torch.ones(batch, dim, device=device),),
    })
    rows = sweep_fusion.sweep_fusion(
        "sub_f32_delta",
        dtype_name="f32",
        device="cpu",
        variances=[1.0],
        hidden_dims=[1],
        batch=1,
        modes=["unfused"],
    )
    assert rows[0]["unfused_rms"] == 2.0 ** -25


def test_sweep_fusion_retains_hard_mismatch_count(monkeypatch):
    def fused(x):
        out = x.clone()
        out.reshape(-1)[0] = float("inf")
        return out

    monkeypatch.setitem(sweep_fusion.FUSION_PAIRS, "hard_mismatch", {
        "unfused": lambda x: x,
        "fused": fused,
        "make": lambda batch, dim, std, device: (
            torch.ones(batch, dim, device=device),),
    })
    row = sweep_fusion.sweep_fusion(
        "hard_mismatch", device="cpu", variances=[1.0], hidden_dims=[2],
        batch=1, modes=["fused"])[0]
    assert row["fused_n_nan_mm"] == 1
