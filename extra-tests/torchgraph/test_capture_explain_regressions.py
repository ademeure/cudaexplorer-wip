"""Regression tests for TorchGraph capture, explain/extract, and IR uniquification."""

# ── capture ──
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(8, 16)
        self.head1 = nn.Linear(16, 4)
        self.head2 = nn.Linear(16, 4)

    def forward(self, x):
        h = F.relu(self.shared(x))
        return self.head1(h), self.head2(h)


@pytest.fixture
def isolated_ai(tmp_path, capture_state):
    ai = capture_state
    ai._config = ai.AutoInstallConfig(cache_dir=str(tmp_path / "cache"), verbose=False,
        force_recapture=True, capture_optimizer=False, replay_optimizer=False, verify_steps=0)
    return ai


def test_programmatic_capture_does_not_patch_auto_install():
    repo_root = Path(__file__).resolve().parents[2] / "torchgraph"
    code = textwrap.dedent(
        """
        import sys
        import torch
        import torch.nn as nn
        from torch_graph.export import capture_aten_graphs

        orig = torch.compile
        _, cap = capture_aten_graphs(
            nn.Linear(4, 2), torch.randn(2, 4), run_backward=False)
        assert cap.forward_graphs
        assert 'torch_graph.auto_install' not in sys.modules
        assert torch.compile is orig
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout


def test_inputs_only_backward_dump_does_not_import_auto_install():
    repo_root = Path(__file__).resolve().parents[2] / "torchgraph"
    code = textwrap.dedent(
        """
        import sys
        import tempfile
        import torch
        import torch.nn as nn
        import torch_graph.op_dump as op_dump

        assert 'torch_graph.auto_install' not in sys.modules
        orig_compile = torch.compile

        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(4, 3)

            def forward(self, x):
                return self.fc(x).relu()

        _, capture = op_dump.capture_aten_graphs(
            TinyModel(),
            torch.randn(2, 4),
            run_backward=True,
            loss_fn=lambda out: out.sum(),
            record_real_tensors=True,
        )
        assert capture.backward_graphs

        with tempfile.NamedTemporaryFile(suffix=".pt") as f:
            groups = op_dump.dump_grouped_tensors(
                capture,
                f.name,
                group_by="line",
                which="forward",
                inputs_only=True,
                replay_scripts=False,
                stats=False,
            )
        assert groups
        assert 'torch_graph.auto_install' not in sys.modules
        assert torch.compile is orig_compile
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout


def test_capture_inductor_debug_uses_loaded_real_compile(monkeypatch, tmp_path):
    from torch_graph import triton as triton_mod

    calls = []

    def fake_real_compile(fn, **kwargs):
        calls.append(kwargs)
        return fn

    def patched_compile(*args, **kwargs):
        raise AssertionError("patched torch.compile should not be used")

    monkeypatch.setitem(
        sys.modules,
        "torch_graph.auto_install",
        types.SimpleNamespace(_real_torch_compile=fake_real_compile),
    )
    monkeypatch.setattr(torch, "compile", patched_compile)
    monkeypatch.setattr(
        triton_mod,
        "_find_and_parse_debug_artifacts_split",
        lambda cache_dir: (triton_mod.TritonCapture(), None),
    )

    import torch._inductor.codecache as codecache

    monkeypatch.setattr(codecache, "cache_dir", lambda: str(tmp_path / "inductor"))

    out, fw_cap, bw_cap = triton_mod.capture_inductor_debug(
        lambda x: x + 1,
        torch.tensor([1.0]),
    )

    assert torch.equal(out, torch.tensor([2.0]))
    assert isinstance(fw_cap, triton_mod.TritonCapture)
    assert bw_cap is None
    assert calls == [{"backend": "inductor"}]


def test_verify_against_model_uses_loaded_real_compile(monkeypatch):
    from torch_graph.tensor_dump import verify_against_model

    calls = []

    def fake_real_compile(model, **kwargs):
        calls.append(kwargs)
        return model

    def patched_compile(*args, **kwargs):
        raise AssertionError("patched torch.compile should not be used")

    monkeypatch.setitem(
        sys.modules,
        "torch_graph.auto_install",
        types.SimpleNamespace(_real_torch_compile=fake_real_compile),
    )
    monkeypatch.setattr(torch, "compile", patched_compile)

    model = nn.Linear(4, 2)
    result = verify_against_model(
        model,
        torch.randn(3, 4),
        run_backward=False,
        verbose=False,
    )

    assert result["forward"]
    assert calls == [{"backend": "aot_eager"}]


def test_capture_optimizer_aten_uses_real_compile_under_patch(isolated_ai):
    ai = isolated_ai
    from torch_graph.export import capture_optimizer_aten

    model = nn.Linear(2, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = model(torch.randn(3, 2)).sum()
    loss.backward()

    ai.patch()
    try:
        cap = capture_optimizer_aten(opt)
    finally:
        ai.unpatch()

    assert cap.forward_graphs


def test_install_from_file_reads_meta_num_real_outputs(isolated_ai, tmp_path):
    ai = isolated_ai
    cache_dir = tmp_path / "cache"
    x = torch.randn(2, 8)

    model = MultiHeadModel()
    eager = tuple(t.detach().clone() for t in model(x))

    ai.configure(cache_dir=str(cache_dir), num_real_outputs=2)
    ai.patch()
    try:
        compiled = torch.compile(model)
        out = compiled(x)
        assert isinstance(out, tuple) and len(out) == 2
    finally:
        ai.unpatch()

    cache_files = sorted(cache_dir.glob("*.py"))
    assert len(cache_files) == 1

    ai._config = ai.AutoInstallConfig()
    ai.configure(cache_dir=str(cache_dir), verbose=False, num_real_outputs=1)

    fresh = MultiHeadModel()
    fresh.load_state_dict(model.state_dict())
    ai.install_from_file(fresh, cache_files[0])
    actual = fresh(x)

    assert isinstance(actual, tuple)
    assert len(actual) == 2
    assert torch.allclose(actual[0], eager[0], atol=1e-6, rtol=1e-6)
    assert torch.allclose(actual[1], eager[1], atol=1e-6, rtol=1e-6)


def test_multi_fragment_auto_install_error_is_explicit(isolated_ai):
    ai = isolated_ai

    class BreakModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Linear(4, 4)
            self.b = nn.Linear(4, 2)

        def forward(self, x):
            y = self.a(x)
            torch._dynamo.graph_break()
            return self.b(torch.relu(y))

    model = BreakModel()
    ai.patch()
    try:
        compiled = torch.compile(model)
        with pytest.raises(RuntimeError, match="fragments"):
            compiled(torch.randn(2, 4))
    finally:
        ai.unpatch()


def test_non_tuple_forward_backward_initializes_non_tensor_saved():
    from torch_graph.install import build_aten_forward

    class Wrapped(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(2, 2)

        def forward(self, x):
            return self.lin(x)

    def forward(lin_weight, lin_bias, x):
        return torch.ops.aten.addmm.default(
            lin_bias, x, torch.ops.aten.t.default(lin_weight))

    def backward(g):
        return (None, None, None)

    model = Wrapped()
    aten_mod = types.SimpleNamespace(forward=forward, backward=backward)
    aten_forward = build_aten_forward(
        model,
        aten_mod,
        param_paths=["lin.weight", "lin.bias"],
        validate=False,
    )

    out = aten_forward(torch.randn(3, 2))
    out.sum().backward()

# ── explain and extract ──
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from torch_graph.explain import explain
from torch_graph.extract import extract_function


@pytest.fixture(autouse=True)
def _reset_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 4)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def test_explain_verify_summary():
    torch.manual_seed(42)
    model = SimpleMLP()
    x = torch.randn(2, 8)

    result = explain(model, x, verify=True, verbose=False)

    assert "Verification forward" in result.summary()


def test_explain_does_not_mutate_model():
    class BatchNormModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = nn.BatchNorm1d(8)
            self.fc = nn.Linear(8, 4)

        def forward(self, x):
            return self.fc(self.bn(x))

    torch.manual_seed(42)
    model = BatchNormModel()
    model.train()
    x = torch.randn(4, 8)

    running_mean = model.bn.running_mean.clone()
    assert all(p.grad is None for p in model.parameters())

    explain(model, x, verbose=False)

    assert torch.equal(model.bn.running_mean, running_mean)
    assert all(p.grad is None for p in model.parameters())


def test_extract_function_pt_path(tmp_path):
    def tiny_fn(x):
        return x.sin() + 1

    output_dir = tmp_path / "my.pydir"
    result = extract_function(
        tiny_fn,
        torch.randn(2, 3),
        output_dir=str(output_dir),
        prefix="tiny",
    )

    py_files = [Path(f) for f in result["files"] if f.endswith(".py")]
    assert len(py_files) == 1

    expected_pt = py_files[0].with_suffix(".pt")
    assert expected_pt.exists()
    assert expected_pt in {Path(f) for f in result["files"] if f.endswith(".pt")}
    assert expected_pt.parent == output_dir

# ── IR uniquification ──
from torch_graph.uniquify import uniquify_ir


def _block_nodes(tail_args):
    return [
        {
            "name": "blocks_0_fc",
            "target": "mm.default",
            "args": [{"node": "x"}],
            "kwargs": {},
            "module_stack": [{"path": "self.blocks.0", "type": "Blk"}],
            "python": "blocks_0_fc = ...",
        },
        {
            "name": "blocks_0_relu",
            "target": "relu.default",
            "args": [{"node": "blocks_0_fc"}],
            "kwargs": {},
            "module_stack": [{"path": "self.blocks.0", "type": "Blk"}],
            "python": "blocks_0_relu = ...",
        },
        {
            "name": "blocks_1_fc",
            "target": "mm.default",
            "args": [{"node": "blocks_0_relu"}],
            "kwargs": {},
            "module_stack": [{"path": "self.blocks.1", "type": "Blk"}],
            "python": "blocks_1_fc = ...",
        },
        {
            "name": "blocks_1_relu",
            "target": "relu.default",
            "args": [{"node": "blocks_1_fc"}],
            "kwargs": {},
            "module_stack": [{"path": "self.blocks.1", "type": "Blk"}],
            "python": "blocks_1_relu = ...",
        },
        {
            "name": "tail_add",
            "target": "add.Tensor",
            "args": tail_args,
            "kwargs": {},
            "python": "tail_add = ...",
        },
    ]


def test_arity_mismatched_escaping_intermediate_does_not_group():
    nodes = _block_nodes([
        {"node": "blocks_0_fc"},
        {"node": "blocks_1_relu"},
    ])
    ir_graph = {
        "nodes": nodes,
        "placeholders": [],
        "returns": [{"node": "tail_add"}],
    }

    result = uniquify_ir(ir_graph, strategy="module")

    assert all(g.template_key != "self.blocks.*" for g in result.groups)


def test_homogeneous_escaping_outputs_still_group():
    nodes = _block_nodes([
        {"node": "blocks_1_relu"},
    ])
    ir_graph = {
        "nodes": nodes,
        "placeholders": [],
        "returns": [{"node": "tail_add"}],
    }

    result = uniquify_ir(ir_graph, strategy="module")

    groups = [g for g in result.groups if g.template_key == "self.blocks.*"]
    assert len(groups) == 1
    assert [inst.instance_id for inst in groups[0].instances] == ["0", "1"]
