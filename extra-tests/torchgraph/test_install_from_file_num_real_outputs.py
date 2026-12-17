import copy
import json
import sys

import pytest
import torch
import torch.nn as nn

from torch_graph.export import capture_aten_graphs, export_aten_program


class TwoOutputModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(5, 6)

    def forward(self, x):
        y = self.proj(x)
        return y[:, :2], y[:, 2:]


@pytest.fixture
def isolated_auto_install(tmp_path):
    already_loaded = "torch_graph.auto_install" in sys.modules
    compile_before = torch.compile
    import torch_graph.auto_install as ai

    was_patched = (
        already_loaded
        and ai._real_torch_compile is not None
        and compile_before is not ai._real_torch_compile
    )
    prev_config = ai._config

    def _reset_state():
        try:
            torch.compiler.reset()
        except Exception:
            pass
        try:
            torch._dynamo.reset()
        except Exception:
            pass
        ai._installed.clear()
        ai._optimizer_captured.clear()
        ai._registered_optimizers.clear()

    ai.unpatch()
    _reset_state()
    ai._config = ai.AutoInstallConfig()
    ai.configure(cache_dir=str(tmp_path / "cache"), verbose=False)
    try:
        yield ai
    finally:
        ai.unpatch()
        ai._config = prev_config
        _reset_state()
        if was_patched:
            ai.patch()


def test_manual_export_roundtrip_uses_sidecar_num_real_outputs(
    isolated_auto_install, tmp_path
):
    torch.manual_seed(0)
    model = TwoOutputModule()
    model2 = copy.deepcopy(model)
    x = torch.randn(4, 5)

    expected = model(x)
    _, capture = capture_aten_graphs(model, x)
    path = tmp_path / "m_aten.py"
    export_aten_program(capture, str(path), skip_weight_stubs=False)

    meta = json.loads(path.with_suffix(".meta").read_text())
    assert meta["num_real_outputs"] == 2

    isolated_auto_install.install_from_file(model2, path)
    actual = model2(x)

    assert isinstance(actual, tuple)
    assert len(actual) == 2
    assert actual[0].shape == expected[0].shape
    assert actual[1].shape == expected[1].shape
    assert torch.allclose(actual[0], expected[0], atol=1e-6, rtol=1e-6)
    assert torch.allclose(actual[1], expected[1], atol=1e-6, rtol=1e-6)
