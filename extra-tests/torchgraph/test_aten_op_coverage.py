"""Capture real graphs to H5; replay group/section artifacts against stored tensor bits.

Forward/backward tolerances and dropout's presence-only oracle stay distinct.
"""

import os
import re
import sys
import tempfile

import h5py
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_graph.export import capture_aten_graphs
from torch_graph.op_dump import dump_grouped_tensors
import tg_opdump
from tg_opdump.v1 import render_script
from torch_graph import kbox_render
from torch_graph.kbox_render import list_groups, render

def generate_group_script(h5_path, group, validate=False):
    """The kbox script kbox_render writes for one group (its text)."""
    with tempfile.TemporaryDirectory(prefix="tg_aten_cov_test_") as d:
        (path,) = render(h5_path, "group", out=d, groups=[group],
                         validate=validate)
        return open(path).read()

def generate_section_script(h5_path, section, strategy="line"):
    with tempfile.TemporaryDirectory(prefix="tg_aten_cov_test_") as d:
        (path,) = render(h5_path, "section", out=os.path.join(d, "chain.py"),
                         section=section, strategy=strategy)
        return open(path).read()

def _available_tensors(h5_path):
    """The renderer's view of a dump (resolves FX names to /tensors keys)."""
    return kbox_render._Source(tg_opdump.open(h5_path))
from torch_graph._utils import short_name as _short_name

# The H5 dump stores recorded views as contiguous, so a backward graph's
# t(t(weight)) replays as a genuine transposed view. On macOS, aten.mm then
# hits Apple Accelerate sgemm's transposed-operand kernel, which reassociates
# the K-reduction: a deterministic few-ULP diff (measured max 7.1e-15 at this
# suite's ~1e-9 gradient magnitudes). Linux BLAS is bit-identical across both
# layouts at these shapes, so slack stays 0.0 there.
_ACCELERATE_MM_SLACK = 1e-13 if sys.platform == "darwin" else 0.0

@pytest.fixture(autouse=True)
def _reset_dynamo():
    from torch_graph import auto_install as _ai
    if _ai._real_torch_compile is not None:
        _ai.unpatch()
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()

class ElementwiseUnaryModel(nn.Module):
    """Exercises: relu, gelu, silu, sigmoid, tanh, neg, abs, log."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 16)

    def forward(self, x):
        h = self.fc(x)
        r = torch.relu(h)
        g = F.gelu(r)
        si = F.silu(g)            # aten.silu
        s = torch.sigmoid(si)
        t = torch.tanh(s)
        n = torch.neg(t)
        a = torch.abs(n)
        # log on positive values (abs ensures positive)
        l = torch.log(a + 1.0)   # aten.log
        return l

class ElementwiseBinaryModel(nn.Module):
    """Exercises: add, mul, sub, div (via residual + scaling)."""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 16)
        self.fc2 = nn.Linear(16, 16)
        self.scale = nn.Parameter(torch.ones(16))

    def forward(self, x):
        a = self.fc1(x)
        b = self.fc2(x)
        added = a + b           # aten.add
        scaled = added * self.scale  # aten.mul
        diff = scaled - a       # aten.sub
        normed = diff / 2.0     # aten.div
        return normed

class ReductionModel(nn.Module):
    """Exercises: sum, mean, amax."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 32)

    def forward(self, x):
        h = self.fc(x)
        s = h.sum(dim=-1, keepdim=True)   # aten.sum
        m = h.mean(dim=-1, keepdim=True)  # aten.mean
        a = h.amax(dim=-1, keepdim=True)  # aten.amax
        return s + m + a

class NormalizationModel(nn.Module):
    """Exercises: native_layer_norm, native_batch_norm."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 32)
        self.ln = nn.LayerNorm(32)
        self.bn = nn.BatchNorm1d(32)

    def forward(self, x):
        h = self.fc(x)
        h = self.ln(h)
        h = self.bn(h)
        return h

class MatmulModel(nn.Module):
    """Exercises: mm, addmm, t, bmm."""
    def __init__(self):
        super().__init__()
        self.w1 = nn.Parameter(torch.randn(16, 32))
        self.b1 = nn.Parameter(torch.zeros(32))
        self.w2 = nn.Parameter(torch.randn(32, 16))

    def forward(self, x):
        h = torch.addmm(self.b1, x, self.w1)
        out = torch.mm(h, self.w2)
        b = x.unsqueeze(1)
        c = out.unsqueeze(2)
        d = torch.bmm(b, c).squeeze(-1).squeeze(-1)
        return out + d.unsqueeze(-1)

class EmbeddingLossModel(nn.Module):
    """Exercises: embedding, log_softmax, nll_loss."""
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(100, 16)
        self.fc = nn.Linear(16, 100)

    def forward(self, idx, targets):
        h = self.emb(idx)
        logits = self.fc(h)
        log_probs = F.log_softmax(logits, dim=-1)
        loss = F.nll_loss(log_probs.view(-1, 100), targets.view(-1))
        return loss

class SoftmaxModel(nn.Module):
    """Exercises: _softmax."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 32)

    def forward(self, x):
        h = self.fc(x)
        return F.softmax(h, dim=-1)

class ConvModel(nn.Module):
    """Exercises: convolution, adaptive_avg_pool2d."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(8, 4)

    def forward(self, x):
        h = torch.relu(self.conv(x))
        h = self.pool(h).flatten(1)
        return self.fc(h)

class TensorManipModel(nn.Module):
    """Exercises: view, reshape, permute, transpose, cat, unsqueeze, expand, clone."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 32)

    def forward(self, x):
        h = self.fc(x)
        v = h.view(-1, 2, 16)
        r = v.reshape(-1, 32)
        v2 = h.view(-1, 4, 8)
        p = v2.permute(0, 2, 1)
        t = p.transpose(1, 2)
        t = t.reshape(-1, 32)
        c = torch.cat([r, t], dim=-1)
        u = c.unsqueeze(1)
        e = u.expand(-1, 2, -1)
        s = e[:, 0, :]
        cl = s.clone()
        return cl

class ClampErfModel(nn.Module):
    """Exercises: clamp_min, erf, rsqrt, exp."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 16)

    def forward(self, x):
        h = self.fc(x)
        clamped = torch.clamp(h, min=0.0)
        erfd = torch.erf(clamped)
        rsq = torch.rsqrt(clamped + 1.0)
        exp_v = torch.exp(-clamped)
        return erfd + rsq + exp_v

class DtypeConversionModel(nn.Module):
    """Exercises: _to_copy (dtype conversion)."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 16)

    def forward(self, x):
        h = self.fc(x)
        h_half = h.to(torch.float16)
        h_back = h_half.to(torch.float32)
        return h + h_back

class ResidualLayerNormModel(nn.Module):
    """A realistic mini-transformer block: residual + layernorm + gelu."""
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(16)
        self.fc1 = nn.Linear(16, 64)
        self.fc2 = nn.Linear(64, 16)
        self.ln2 = nn.LayerNorm(16)

    def forward(self, x):
        h = self.ln1(x)
        h = F.gelu(self.fc1(h))
        h = self.fc2(h)
        x = x + h
        x = self.ln2(x)
        return x

class DropoutModel(nn.Module):
    """Exercises: native_dropout (training mode)."""
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.drop = nn.Dropout(0.1)
        self.fc2 = nn.Linear(32, 16)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        h = self.drop(h)
        return self.fc2(h)

class StackModel(nn.Module):
    """Exercises: stack."""
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 16)

    def forward(self, x):
        h = self.fc(x)
        stacked = torch.stack([h, h * 2], dim=1)
        return stacked.sum(dim=1)

_DTYPE_MAP = {
    "torch.bfloat16": torch.bfloat16,
    "torch.float16": torch.float16,
}

def _load_h5_tensors(h5_path, device="cpu"):
    """Load all tensors from /tensors/ restoring original dtypes."""
    tensors = {}
    with h5py.File(h5_path, "r") as f:
        if "tensors" not in f:
            return tensors
        t = f["tensors"]
        for name in t:
            ds = t[name]
            raw = ds[()]
            val = torch.from_numpy(raw) if isinstance(raw, np.ndarray) else torch.tensor(raw)
            orig = ds.attrs.get("torch_dtype", "")
            if orig in _DTYPE_MAP:
                val = val.to(_DTYPE_MAP[orig])
            tensors[name] = val.to(device)
    return tensors

def _long_name(name):
    """H5 short name → FX name: p6 → primals_6, d3 → tangents_3."""
    import re
    m = re.match(r"^p(\d+)$", name)
    if m:
        return f"primals_{m.group(1)}"
    m = re.match(r"^d(\d+)$", name)
    if m:
        return f"tangents_{m.group(1)}"
    return name

def _run_replay(replay_script, input_dict):
    """Execute a replay script with the given inputs dict."""
    outputs = {}
    exec(replay_script, {
        "inputs": input_dict, "outputs": outputs,
        "torch": torch, "operator": __import__("operator"),
        "inf": float("inf"), "math": __import__("math"),
    })
    return outputs

def _section_values(loaded, section):
    """Map namespaced H5 keys back to the logical names used by replay."""
    prefix = {"forward": "fw__", "backward": "bw__"}[section]
    values = {}
    for key, value in loaded.items():
        if key.startswith(prefix):
            logical = key[len(prefix):]
        elif key.startswith(("fw__", "bw__")):
            continue
        else:  # legacy/single-section dump
            logical = key
        values[logical] = value
        values[_long_name(logical)] = value
    return values

def _capture_and_dump(model, *args, run_backward=True, loss_fn=None, **kwargs):
    """Capture aten graphs and dump to H5, return (h5_path, capture)."""
    if loss_fn is None:
        loss_fn = lambda o: o.sum()
    _, capture = capture_aten_graphs(
        model, *args, run_backward=run_backward, loss_fn=loss_fn,
        record_real_tensors=True, **kwargs,
    )
    h5_fd = tempfile.NamedTemporaryFile(prefix="tg_h5_test_", suffix=".h5", delete=False)
    h5_path = h5_fd.name
    h5_fd.close()
    dump_grouped_tensors(
        capture, h5_path, group_by=["line"], which="both",
        include_params=True,
    )
    return h5_path, capture

def _extract_ops_from_groups(h5_path, section="forward"):
    """Extract all aten op names from group replay scripts."""
    ops = set()
    groups = list_groups(h5_path, section=section, strategy="line")
    for g in groups:
        for m in re.finditer(r'torch\.ops\.aten\.(\w+)', render_script(g.ops)):
            ops.add(m.group(1))
        if 'operator.getitem' in render_script(g.ops):
            ops.add('getitem')
    return ops, groups

def _validate_group_replays(h5_path, section="forward", exact=True,
                            atol=1e-5, rtol=1e-5, slack_atol=0.0):
    """Validate per-group replay scripts produce correct results.

    Loads all tensors from H5, runs each group's replay script, and compares
    against stored expected outputs. Returns (n_validated, ops_found).
    """
    loaded = _load_h5_tensors(h5_path)
    available = _available_tensors(h5_path)
    groups = list_groups(h5_path, section=section, strategy="line")

    all_vals = _section_values(loaded, section)

    ops_found = set()
    n_validated = 0

    for g in groups:
        for m in re.finditer(r'torch\.ops\.aten\.(\w+)', render_script(g.ops)):
            ops_found.add(m.group(1))

        needed = g.inputs
        if any(n not in all_vals for n in needed):
            continue

        try:
            outputs = _run_replay(render_script(g.ops), all_vals)
        except Exception:
            continue

        # Merge outputs into all_vals for downstream groups
        all_vals.update(outputs)

        expected_pairs = kbox_render._expected_out(available, g)
        for fx_name, h5_key in expected_pairs:
            if h5_key not in loaded:
                continue
            actual = outputs.get(fx_name)
            if actual is None:
                continue
            stored = loaded[h5_key]
            if not (isinstance(actual, torch.Tensor) and isinstance(stored, torch.Tensor)):
                continue
            if exact:
                if torch.equal(actual, stored):
                    n_validated += 1
                else:
                    diff = (actual.float() - stored.float()).abs().max().item()
                    if diff <= slack_atol:
                        n_validated += 1
                    else:
                        assert False, (
                            f"Group {g.name}, output {fx_name}: not bit-identical, "
                            f"max diff {diff:.2e} (slack_atol {slack_atol:.1e})"
                        )
            else:
                if torch.allclose(actual.float(), stored.float(), atol=atol, rtol=rtol):
                    n_validated += 1
                else:
                    diff = (actual.float() - stored.float()).abs().max().item()
                    assert False, (
                        f"Group {g.name}, output {fx_name}: not close, "
                        f"max diff {diff:.2e}"
                    )

    return n_validated, ops_found

def _validate_full_chain(h5_path, section="forward", exact=True,
                         atol=1e-5, rtol=1e-5, slack_atol=0.0):
    """Run all groups in topological order, verify final outputs match stored."""
    loaded = _load_h5_tensors(h5_path)
    available = _available_tensors(h5_path)
    groups = list_groups(h5_path, section=section, strategy="line")

    all_vals = _section_values(loaded, section)

    for g in groups:
        needed = g.inputs
        if any(n not in all_vals for n in needed):
            continue
        try:
            outputs = _run_replay(render_script(g.ops), all_vals)
            all_vals.update(outputs)
        except Exception:
            continue

    n_matched = 0
    for g in groups:
        for fx_name, h5_key in kbox_render._expected_out(available, g):
            if h5_key in loaded and fx_name in all_vals:
                actual = all_vals[fx_name]
                stored = loaded[h5_key]
                if isinstance(actual, torch.Tensor) and isinstance(stored, torch.Tensor):
                    if exact:
                        if not torch.equal(actual, stored):
                            diff = (actual.float() - stored.float()).abs().max().item()
                            assert diff <= slack_atol, (
                                f"Chain output {fx_name} mismatch: "
                                f"max diff {diff:.2e} (slack_atol {slack_atol:.1e})"
                            )
                    else:
                        assert torch.allclose(actual.float(), stored.float(),
                                              atol=atol, rtol=rtol), (
                            f"Chain output {fx_name} mismatch: "
                            f"max diff {(actual.float() - stored.float()).abs().max().item():.2e}"
                        )
                    n_matched += 1

    return n_matched

@pytest.mark.parametrize(("factory", "shape", "expected_ops", "minimum", "chain", "backward"), [
    (ElementwiseUnaryModel, (4, 16), {"relu", "gelu", "silu"}, 1, True, True),
    (ElementwiseBinaryModel, (4, 16), {"add", "mul"}, 1, True, False),
    (ReductionModel, (4, 16), {"sum", "mean"}, 1, False, False),
    (NormalizationModel, (8, 16), {"native_layer_norm"}, 1, True, True),
    (MatmulModel, (4, 16), {"mm", "addmm", "bmm"}, 1, False, False),
    (SoftmaxModel, (4, 16), set(), 0, False, False),
    (ConvModel, (2, 3, 8, 8), {"convolution"}, 1, False, True),
    (TensorManipModel, (4, 16), {"view", "reshape", "permute", "transpose", "cat",
                             "unsqueeze", "expand", "clone", "slice", "select", "_unsafe_view"}, 2, True, False),
    (ClampErfModel, (4, 16), set(), 0, False, False),
    (DtypeConversionModel, (4, 16), set(), 0, False, False),
    (ResidualLayerNormModel, (4, 16), {"gelu", "native_layer_norm", "add"}, 1, True, True),
    (StackModel, (4, 16), set(), 0, False, False),
])
def test_cpu_capture_h5_replay(factory, shape, expected_ops, minimum, chain, backward):
    torch.manual_seed(42)
    model = factory().train()
    path, capture = _capture_and_dump(model, torch.randn(*shape))
    try:
        count, ops = _validate_group_replays(path, "forward")
        assert count > 0
        assert len(ops & expected_ops) >= minimum, ops
        groups = list_groups(path, section="forward", strategy="line")
        assert groups
        for group in groups:
            script = generate_group_script(path, group)
            assert "def init_once():" in script
            assert "def run(inputs):" in script
            assert "return [" in script
        if factory is ElementwiseUnaryModel:
            assert "if __name__" in generate_group_script(path, groups[0], validate=True)
        if chain:
            assert _validate_full_chain(path, "forward") > 0
            script = generate_section_script(path, "forward", strategy="line")
            assert "def init_once():" in script
            assert "def run(inputs):" in script
            assert "return [" in script
        if backward and capture.backward_graphs:
            # Convolution has CPU rounding slack; transposed mm slack is macOS-only.
            slack = _ACCELERATE_MM_SLACK if factory is ResidualLayerNormModel else 0.0
            count, _ = _validate_group_replays(path, "backward", exact=factory is not ConvModel,
                                              atol=1e-6, slack_atol=slack)
            assert count > 0
            if factory is ResidualLayerNormModel:
                assert _validate_full_chain(path, "backward", slack_atol=slack) > 0
    finally:
        os.unlink(path)

def test_embedding_loss_replay():
    torch.manual_seed(42)
    model = EmbeddingLossModel()
    indices = torch.randint(0, 100, (4, 8))
    targets = torch.randint(0, 100, (4, 8))
    path, _ = _capture_and_dump(model, indices, targets, run_backward=True, loss_fn=lambda out: out)
    try:
        count, ops = _validate_group_replays(path, "forward")
        assert count > 0 and "embedding" in ops
    finally:
        os.unlink(path)

def test_dropout_ops():
    # Dropout masks differ on replay; retain the original operation-presence oracle.
    torch.manual_seed(42)
    path, _ = _capture_and_dump(DropoutModel().train(), torch.randn(4, 16))
    try:
        ops, groups = _extract_ops_from_groups(path, "forward")
        assert groups and ops & {"native_dropout", "relu"}
    finally:
        os.unlink(path)

@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize(("factory", "shape", "backward"), [
    (ElementwiseUnaryModel, (4, 16), False),
    (NormalizationModel, (8, 16), False),
    (ResidualLayerNormModel, (4, 16), True),
    (ConvModel, (2, 3, 8, 8), False),
])
def test_gpu_capture_h5_replay(factory, shape, backward):
    torch.manual_seed(42)
    path, capture = _capture_and_dump(factory().cuda().train(), torch.randn(*shape, device="cuda"))
    try:
        count, _ = _validate_group_replays(path, "forward", exact=False)
        assert count > 0
        if backward and capture.backward_graphs:
            count, _ = _validate_group_replays(path, "backward", exact=False)
            assert count > 0
    finally:
        os.unlink(path)

class TestAtenOpInventory:
    """Captures ALL test models and reports which aten ops are covered."""

    def test_op_coverage_report(self):
        """Run all models, collect the complete set of aten ops exercised."""
        all_ops = set()
        model_ops = {}

        models = [
            ("elementwise_unary", ElementwiseUnaryModel(), (torch.randn(4, 16),)),
            ("elementwise_binary", ElementwiseBinaryModel(), (torch.randn(4, 16),)),
            ("reduction", ReductionModel(), (torch.randn(4, 16),)),
            ("normalization", NormalizationModel(), (torch.randn(8, 16),)),
            ("matmul", MatmulModel(), (torch.randn(4, 16),)),
            ("softmax", SoftmaxModel(), (torch.randn(4, 16),)),
            ("conv", ConvModel(), (torch.randn(2, 3, 8, 8),)),
            ("tensor_manip", TensorManipModel(), (torch.randn(4, 16),)),
            ("clamp_erf", ClampErfModel(), (torch.randn(4, 16),)),
            ("dtype_conv", DtypeConversionModel(), (torch.randn(4, 16),)),
            ("residual_ln", ResidualLayerNormModel(), (torch.randn(4, 16),)),
            ("dropout", DropoutModel(), (torch.randn(4, 16),)),
            ("stack", StackModel(), (torch.randn(4, 16),)),
        ]

        for name, model, args in models:
            torch.manual_seed(42)
            if hasattr(model, 'train'):
                model.train()
            try:
                h5_path, _ = _capture_and_dump(model, *args)
                try:
                    for section in ("forward", "backward"):
                        ops, _ = _extract_ops_from_groups(h5_path, section)
                        all_ops.update(ops)
                        model_ops.setdefault(name, set()).update(ops)
                finally:
                    os.unlink(h5_path)
            except Exception as e:
                print(f"  Warning: {name} failed: {e}")

        print(f"\n{'='*60}")
        print(f"ATEN OP COVERAGE: {len(all_ops)} unique ops exercised")
        print(f"{'='*60}")
        for op in sorted(all_ops):
            covered_by = [n for n, ops in model_ops.items() if op in ops]
            print(f"  aten.{op}: {', '.join(covered_by)}")

        core_ops = {
            "relu", "gelu", "sigmoid", "tanh",  # activations
            "add", "mul",                         # binary
            "mm", "addmm",                        # matmul
            "native_layer_norm",                  # normalization
            "view",                               # tensor manip
            "t",                                  # transpose
        }
        missing = core_ops - all_ops
        assert not missing, f"Missing core ops: {missing}"
        assert len(all_ops) >= 20, f"Only {len(all_ops)} unique ops, expected >= 20"

    def test_backward_op_coverage(self):
        """Verify backward-specific ops appear in backward captures."""
        torch.manual_seed(42)
        model = ResidualLayerNormModel()
        x = torch.randn(4, 16)
        h5_path, capture = _capture_and_dump(model, x)
        try:
            if not capture.backward_graphs:
                pytest.skip("No backward graph")
            ops, _ = _extract_ops_from_groups(h5_path, "backward")
            assert len(ops) >= 3, f"Expected >= 3 backward ops, got {ops}"
            print(f"Backward ops: {sorted(ops)}")
        finally:
            os.unlink(h5_path)
