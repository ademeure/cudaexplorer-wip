"""Tests for ``torch_graph.auto`` — the zero-modification graph extractor.

`torch_graph.auto` is the ``python -m torch_graph`` CLI entry point. It
exposes ``extract_model`` (Level 1 — model + inputs), ``extract_from_script``
(Level 2 — point at a script), and ``extract_from_module`` (Level 3 —
instantiate a class). Plus the ``_infer_example_inputs`` heuristic.

These tests pin the public surface and exercise the heuristic.

CPU-only and avoid the auto_install patch side effect.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from torch_graph.auto import (
    ExtractedModel,
    _infer_example_inputs,
    extract_model,
)


@pytest.fixture(autouse=True)
def _reset_dynamo():
    """Each test gets a clean dynamo state."""
    try:
        import torch_graph.auto_install as _ai
        _ai.unpatch()
        _ai._installed.clear()
    except Exception:
        pass
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(8, 4)

    def forward(self, x):
        return self.fc(x).relu()


def test_extract_model_returns_extracted_model(tmp_path):
    """The simplest invocation yields an ExtractedModel with the
    forward output, the live model, the captured graphs, and the
    export path."""
    model = _TinyModel()
    x = torch.randn(2, 8)
    result = extract_model(model, x, output_dir=str(tmp_path), name="tiny")
    assert isinstance(result, ExtractedModel)
    assert result.model is model
    assert result.example_inputs == (x,)
    assert result.model_name == "tiny"
    assert result.export_path is not None
    assert result.export_path.endswith("tiny_aten.py")
    assert len(result.capture.forward_graphs) >= 1


def test_extract_model_default_name_lowercases_class():
    """``name=None`` derives from ``model.__class__.__name__.lower()``."""
    model = _TinyModel()
    x = torch.randn(2, 8)
    result = extract_model(model, x, output_dir=None)
    assert result.model_name == "_tinymodel"


def test_extract_model_no_export_when_output_dir_is_none():
    model = _TinyModel()
    x = torch.randn(2, 8)
    result = extract_model(model, x, output_dir=None)
    assert result.export_path is None


def test_extract_model_writes_aten_py_file(tmp_path):
    model = _TinyModel()
    x = torch.randn(2, 8)
    result = extract_model(model, x, output_dir=str(tmp_path), name="t")
    p = tmp_path / "t_aten.py"
    assert p.exists()
    text = p.read_text()
    assert "def forward(" in text
    assert "aten" in text


def test_extract_model_repr_includes_param_count():
    model = _TinyModel()
    x = torch.randn(2, 8)
    result = extract_model(model, x, output_dir=None)
    r = repr(result)
    assert "_TinyModel" in r or "_tinymodel" in r
    # Param count: fc has (8*4 + 4) = 36 params
    assert "36" in r


def test_infer_inputs_default_for_no_args():
    """Heuristic falls back to a (1, 16) float for parameterless forwards."""
    class M(nn.Module):
        def forward(self):
            return torch.zeros(1)
    inputs = _infer_example_inputs(M())
    assert len(inputs) == 1
    assert inputs[0].shape == (1, 16)


def test_infer_inputs_uses_linear_in_features():
    """A Linear(in=8, out=4) model gets a (1, 8) float input."""
    inputs = _infer_example_inputs(_TinyModel())
    assert len(inputs) == 1
    assert inputs[0].shape == (1, 8)
    assert inputs[0].dtype == torch.float32


def test_infer_inputs_recognizes_idx_token_names():
    """Param named 'idx' / 'token' / 'input_id' gets a long tensor
    sized to the first Embedding layer's vocab."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(50, 4)
        def forward(self, idx):
            return self.emb(idx)
    inputs = _infer_example_inputs(M())
    assert len(inputs) == 1
    assert inputs[0].dtype == torch.long
    assert inputs[0].max().item() < 50


def test_infer_inputs_uses_conv2d_in_channels():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 3, padding=1)
        def forward(self, x):
            return self.conv(x)
    inputs = _infer_example_inputs(M())
    assert len(inputs) == 1
    assert inputs[0].shape == (1, 3, 32, 32)


def test_infer_inputs_drops_label_param():
    """Parameter named 'label' gets ``None`` (often optional in
    training-style forwards) and is then filtered out."""
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 4)
        def forward(self, x, label=None):
            return self.fc(x)
    inputs = _infer_example_inputs(M())
    # Only the x input survives the None filter.
    assert len(inputs) == 1
    assert inputs[0].shape == (1, 8)


def test_infer_inputs_recognizes_mask_param():
    class M(nn.Module):
        def forward(self, x, mask):
            return x * mask
    inputs = _infer_example_inputs(M())
    # Two inputs: a float for x, a bool for mask
    assert len(inputs) == 2
    assert inputs[1].dtype == torch.bool
