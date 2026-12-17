"""Tests for torch_graph._tensor_compare.compare_tensors and its use in the
emitted verification harnesses.

Regression context, from capturing a large mixture-of-experts model:
- the per-site harness snippets crashed with "copy_kernel not implemented for
  'Float4_e2m1fn_x2'" on packed-fp4 intermediates, and
- counted ANY tensor containing a NaN or Inf as a match (vacuous pass for
  -inf-masked attention states).
"""
import subprocess
import sys

import pytest
import torch

from torch_graph._tensor_compare import compare_tensors


def test_finite_match_and_mismatch():
    a = torch.tensor([1.0, 2.0, 3.0])
    ok, diff = compare_tensors(a, a.clone(), 1e-5, 1e-4)
    assert ok and diff == 0.0
    b = a + 1.0
    ok, diff = compare_tensors(a, b, 1e-5, 1e-4)
    assert not ok and diff == pytest.approx(1.0)


def test_shape_mismatch():
    ok, diff = compare_tensors(torch.zeros(3), torch.zeros(4), 1e-5, 1e-4)
    assert not ok and diff == float("inf")


def test_nan_positions_must_match():
    ref = torch.tensor([1.0, float("nan"), 3.0])
    assert compare_tensors(ref, ref.clone(), 1e-5, 1e-4)[0]
    act = torch.tensor([1.0, 2.0, 3.0])  # NaN replaced by a number
    assert not compare_tensors(ref, act, 1e-5, 1e-4)[0]
    act2 = torch.tensor([float("nan"), 1.0, 3.0])  # NaN moved
    assert not compare_tensors(ref, act2, 1e-5, 1e-4)[0]


def test_inf_sign_must_match():
    ref = torch.tensor([float("-inf"), 1.0])
    assert compare_tensors(ref, ref.clone(), 1e-5, 1e-4)[0]
    flipped = torch.tensor([float("inf"), 1.0])
    assert not compare_tensors(ref, flipped, 1e-5, 1e-4)[0]


def test_masked_tensor_finite_part_still_checked():
    """The old behavior passed ANY tensor containing -inf; the finite part
    must actually be compared."""
    ref = torch.tensor([float("-inf"), 1.0, 2.0])
    act = torch.tensor([float("-inf"), 1.0, 5.0])
    ok, diff = compare_tensors(ref, act, 1e-5, 1e-4)
    assert not ok and diff == pytest.approx(3.0)


def test_empty_and_all_nonfinite():
    assert compare_tensors(torch.zeros(0), torch.zeros(0), 1e-5, 1e-4)[0]
    allnan = torch.full((4,), float("nan"))
    assert compare_tensors(allnan, allnan.clone(), 1e-5, 1e-4)[0]


def test_fp4_packed_byte_exact():
    if not hasattr(torch, "float4_e2m1fn_x2"):
        pytest.skip("torch build lacks float4_e2m1fn_x2")
    raw = torch.arange(16, dtype=torch.uint8)
    a = raw.clone().view(torch.float4_e2m1fn_x2)
    b = raw.clone().view(torch.float4_e2m1fn_x2)
    ok, diff = compare_tensors(a, b, 1e-5, 1e-4)
    assert ok and diff == 0.0
    raw2 = raw.clone()
    raw2[3] ^= 0xFF
    c = raw2.view(torch.float4_e2m1fn_x2)
    ok, diff = compare_tensors(a, c, 1e-5, 1e-4)
    assert not ok and diff == float("inf")


class _Fp4Dequant(torch.nn.Module):
    """Minimal stand-in for a packed-fp4 weight path (DSV4 routed experts):
    the fp4 buffer flows through the graph, so recorded intermediates carry
    the un-floatable dtype."""

    _LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])

    def __init__(self):
        super().__init__()
        raw = torch.arange(32, dtype=torch.uint8).reshape(4, 8)
        self.register_buffer("w4", raw.view(torch.float4_e2m1fn_x2))

    def forward(self, x):
        b = self.w4.view(torch.uint8)
        lut = self._LUT.to(x.device)
        vals = torch.stack([lut[(b & 0x0F).long()], lut[(b >> 4).long()]],
                           dim=-1).flatten(-2)
        return x @ vals.t()


@pytest.mark.skipif(not hasattr(torch, "float4_e2m1fn_x2"),
                    reason="torch build lacks float4_e2m1fn_x2")
def test_export_harness_survives_fp4_intermediates(tmp_path):
    from torch_graph.export import capture_aten_graphs, export_aten_program

    model = _Fp4Dequant()
    x = torch.randn(2, 16)
    _, capture = capture_aten_graphs(model, x, run_backward=False,
                                     record_real_tensors=True)
    out_py = tmp_path / "fp4_dequant.py"
    export_aten_program(capture, str(out_py), skip_weight_stubs=False)
    r = subprocess.run([sys.executable, str(out_py), "--cpu"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "FAIL" not in r.stdout
    assert "match" in r.stdout


class _InfMask(torch.nn.Module):
    """Produces a -inf-masked intermediate (attention-mask shaped flow)."""

    def forward(self, x):
        mask = torch.where(torch.arange(x.shape[-1]) < 2,
                           torch.tensor(float("-inf")), torch.tensor(0.0))
        return (x + mask).softmax(dim=-1)


def test_export_harness_verifies_inf_masked_intermediates(tmp_path):
    from torch_graph.export import capture_aten_graphs, export_aten_program

    model = _InfMask()
    x = torch.randn(3, 8)
    _, capture = capture_aten_graphs(model, x, run_backward=False,
                                     record_real_tensors=True)
    out_py = tmp_path / "inf_mask.py"
    export_aten_program(capture, str(out_py), skip_weight_stubs=False)
    r = subprocess.run([sys.executable, str(out_py), "--cpu"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "FAIL" not in r.stdout
