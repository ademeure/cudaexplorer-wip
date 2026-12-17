#!/usr/bin/env python3

import copy
import os
import shutil
import sys
import tempfile
import traceback

import pytest

import torch
import torch.nn as nn
import torch.nn.functional as F

# Import before any torch.compile call; tests unpatch/repatch for isolation.
import torch_graph.auto_install as ai
import torch_graph._ai_keys as _ai_keys

CACHE_DIR: str | None = None
RESULTS = []

def setup_test(test_name, cache_dir=None, **config_overrides):
    global CACHE_DIR

    if cache_dir is None:
        cache_dir = tempfile.mkdtemp(prefix=f"torch_graph_{test_name}_")
    cache_dir = os.fspath(cache_dir)

    if os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    CACHE_DIR = cache_dir

    try:
        torch.compiler.reset()
    except Exception:
        pass
    ai._installed.clear()
    ai._optimizer_captured.clear()
    ai._registered_optimizers.clear()

    config = {"cache_dir": cache_dir, "verbose": False, "dynamic": False}
    config.update(config_overrides)
    ai._config = ai.AutoInstallConfig(**config)

    ai.unpatch()
    ai.patch()

    print(f"\n{'='*60}")
    print(f"TEST: {test_name}")
    print(f"{'='*60}")

def record_result(name, passed, error=None):
    RESULTS.append((name, passed, error))
    if passed:
        print(f"  PASS: {name}")
    else:
        print(f"  FAIL: {name}")
        if error:
            print(f"    Error: {error}")

def run_test(name, fn, **config_overrides):
    setup_test(name, **config_overrides)
    try:
        fn()
        record_result(name, True)
    except Exception as e:
        traceback.print_exc()
        record_result(name, False, str(e))

@pytest.fixture(autouse=True)
def _pytest_setup(request, tmp_path):
    setup_test(request.node.name, cache_dir=tmp_path / ".torch_graph_cache")

def _only_cache_py() -> str:
    py_files = sorted(
        name for name in os.listdir(CACHE_DIR)
        if name.endswith(".py")
    )
    assert len(py_files) == 1, py_files
    return os.path.join(CACHE_DIR, py_files[0])

class SingleLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)
    def forward(self, x):
        return self.fc(x)

class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(16, 4)
    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))

class MLPWithBatchNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.bn = nn.BatchNorm1d(16)
        self.fc2 = nn.Linear(16, 4)
    def forward(self, x):
        return self.fc2(F.relu(self.bn(self.fc1(x))))

class ConvModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, 3, padding=1)
        self.conv2 = nn.Conv2d(4, 8, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(8, 2)
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)

class ModelWithKwargs(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, 16)
        self.fc = nn.Linear(16, 32)
    def forward(self, idx, targets=None):
        x = self.embed(idx)
        logits = self.fc(x)
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, 32), targets.view(-1))
            return loss
        return logits

class MultiHeadModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(8, 16)
        self.head1 = nn.Linear(16, 4)
        self.head2 = nn.Linear(16, 4)
    def forward(self, x):
        h = F.relu(self.shared(x))
        return self.head1(h), self.head2(h)

class ModelWithDropout(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.drop = nn.Dropout(0.1)
        self.fc2 = nn.Linear(16, 4)
    def forward(self, x):
        return self.fc2(self.drop(F.relu(self.fc1(x))))

class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ln = nn.LayerNorm(dim)
    def forward(self, x):
        return self.ln(x + self.fc2(F.relu(self.fc1(x))))

class ResNet(nn.Module):
    def __init__(self, dim=16, n_blocks=3):
        super().__init__()
        self.embed = nn.Linear(8, dim)
        self.blocks = nn.ModuleList([ResidualBlock(dim) for _ in range(n_blocks)])
        self.head = nn.Linear(dim, 4)
    def forward(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = block(x)
        return self.head(x)

class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(8, 32)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=32, nhead=4, dim_feedforward=64,
            dropout=0.0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.head = nn.Linear(32, 4)
    def forward(self, x):
        x = self.embed(x)
        x = self.encoder(x)
        return self.head(x.mean(dim=1))

def check_model(factory, shape, gradients=(), *, seed=None, training=True, tolerance=1e-5):
    if seed is not None:
        torch.manual_seed(seed)
    model = factory().train(training)
    value = torch.randn(*shape)
    initial = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    reference = model(value).clone()
    installed = factory().train(training)
    installed.load_state_dict(initial)
    output = torch.compile(installed)(value)
    difference = (reference - output).abs().max().item()
    assert difference < tolerance, f"Forward mismatch: {difference}"
    if gradients:
        output.sum().backward()
        parameters = dict(installed.named_parameters())
        for name in gradients:
            assert parameters[name].grad is not None, name

def test_single_linear():
    check_model(SingleLinear, (2, 4), ('fc.weight', 'fc.bias'))

def test_tiny_mlp():
    check_model(TinyMLP, (2, 8), ('fc1.weight',))

def test_top_level_sequential():
    # p_0_weight must bind to 0.weight, not become a user input.
    check_model(lambda: nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)),
                (2, 8), ('0.weight', '2.bias'))

def test_batchnorm():
    # The reference mutates running statistics; both models start from the snapshot.
    check_model(MLPWithBatchNorm, (4, 8), ('fc1.weight',), seed=42, tolerance=1e-4)

def test_conv_model():
    check_model(ConvModel, (2, 1, 8, 8), ('conv1.weight',))

def test_model_with_kwargs():
    torch.manual_seed(42)
    model = ModelWithKwargs()
    idx = torch.randint(0, 32, (2, 4))
    targets = torch.randint(0, 32, (2, 4))

    ref_loss = model(idx, targets=targets).clone()

    model2 = ModelWithKwargs()
    model2.load_state_dict(model.state_dict())
    compiled = torch.compile(model2)
    loss = compiled(idx, targets=targets)

    diff = (ref_loss - loss).abs().item()
    assert diff < 1e-5, f"Loss mismatch: {diff}"

    loss.backward()
    assert model2.embed.weight.grad is not None

def test_multi_output():
    model = MultiHeadModel()
    x = torch.randn(2, 8)
    ref1, ref2 = model(x)
    ref1 = ref1.clone()
    ref2 = ref2.clone()

    model2 = MultiHeadModel()
    model2.load_state_dict(model.state_dict())
    # multi-output needs num_real_outputs=2
    ai.configure(num_real_outputs=2)
    compiled = torch.compile(model2)
    out1, out2 = compiled(x)

    diff1 = (ref1 - out1).abs().max().item()
    diff2 = (ref2 - out2).abs().max().item()
    assert diff1 < 1e-5, f"Head 1 mismatch: {diff1}"
    assert diff2 < 1e-5, f"Head 2 mismatch: {diff2}"

def test_dropout():
    torch.manual_seed(42)
    model = ModelWithDropout()
    model.train()
    x = torch.randn(2, 8)

    model2 = ModelWithDropout()
    model2.load_state_dict(model.state_dict())
    model2.train()
    compiled = torch.compile(model2)
    # With dropout, outputs won't match exactly, but should be reasonable
    out = compiled(x)
    assert out.shape == (2, 4), f"Wrong shape: {out.shape}"

    out.sum().backward()
    assert model2.fc1.weight.grad is not None

def test_residual_network():
    check_model(lambda: ResNet(dim=16, n_blocks=3), (2, 8),
                ('embed.weight', 'blocks.0.fc1.weight'), tolerance=1e-4)

def test_transformer():
    check_model(TinyTransformer, (2, 5, 8), seed=42, training=False, tolerance=1e-4)

@pytest.mark.gpu
def test_flex_attention_no_name_collision():
    """Test that flex_attention codegen doesn't produce self-assignment collision.

    flex_attention is a HigherOrderOperator without __qualname__, which used to
    cause callable_to_str to return bare 'flex_attention', colliding with the
    FX node name and generating: `var = var(...)` (overwrites function ref).
    """
    try:
        from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    except ImportError:
        pytest.skip("flex_attention not available")

    # PyTorch has no flex_attention CPU backward, and this test needs
    # aot_autograd backward to succeed. Skip off-CUDA.
    if not torch.cuda.is_available():
        pytest.skip("flex_attention requires CUDA for backward (PyTorch limitation)")

    class FlexAttnModel(nn.Module):
        def __init__(self, d=64, n_heads=4):
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = d // n_heads
            self.c_q = nn.Linear(d, d, bias=False)
            self.c_k = nn.Linear(d, d, bias=False)
            self.c_v = nn.Linear(d, d, bias=False)

        def forward(self, x):
            B, T, C = x.shape
            q = self.c_q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.c_k(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.c_v(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
            block_mask = create_block_mask(
                lambda b, h, qi, ki: (qi >= ki) & (qi - ki <= 16),
                B, self.n_heads, T, T, device=x.device,
            )
            return flex_attention(q, k, v, block_mask=block_mask).transpose(1, 2).contiguous().view(B, T, C)

    import re
    from torch_graph.export import capture_aten_graphs, export_graph_to_python

    setup_test("flex_attention_no_name_collision")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FlexAttnModel().to(device).to(torch.bfloat16)
    x = torch.randn(2, 32, 64, device=device, dtype=torch.bfloat16)

    _, capture = capture_aten_graphs(model, x)
    code = export_graph_to_python(
        capture.forward_graphs[0].graph_module, fn_name="forward", named_intermediates=True
    )

    # Check for `name = name(` pattern (same var on both sides of assignment)
    collision_re = re.compile(r'^\s*(\w+)\s*(?::\s*\'[^\']+\'\s*)?\s*=\s*\1\(', re.MULTILINE)
    collisions = collision_re.findall(code)
    assert not collisions, f"Variable name collision detected: {collisions}"

    assert "torch.ops.higher_order.flex_attention" in code

def test_training_loop():
    torch.manual_seed(42)
    model = TinyMLP()
    x = torch.randn(4, 8)
    target = torch.randn(4, 4)

    model_ref = TinyMLP()
    model_ref.load_state_dict(model.state_dict())
    opt_ref = torch.optim.SGD(model_ref.parameters(), lr=0.01)
    for _ in range(5):
        opt_ref.zero_grad()
        loss = F.mse_loss(model_ref(x), target)
        loss.backward()
        opt_ref.step()
    ref_loss = loss.item()
    ref_state = {k: v.clone() for k, v in model_ref.state_dict().items()}

    model2 = TinyMLP()
    model2.load_state_dict(model.state_dict())
    compiled = torch.compile(model2)
    opt = torch.optim.SGD(model2.parameters(), lr=0.01)
    for _ in range(5):
        opt.zero_grad()
        loss = F.mse_loss(compiled(x), target)
        loss.backward()
        opt.step()
    ai_loss = loss.item()

    loss_diff = abs(ref_loss - ai_loss)
    assert loss_diff < 1e-4, f"Loss diverged: ref={ref_loss:.6f} ai={ai_loss:.6f} diff={loss_diff:.2e}"

    max_param_diff = 0
    for key in ref_state:
        diff = (model2.state_dict()[key] - ref_state[key]).abs().max().item()
        max_param_diff = max(max_param_diff, diff)
    assert max_param_diff < 1e-4, f"Param divergence: {max_param_diff:.2e}"

def test_cache_reload():
    model = TinyMLP()
    x = torch.randn(2, 8)

    # First compile: captures and saves
    model1 = TinyMLP()
    model1.load_state_dict(model.state_dict())
    compiled1 = torch.compile(model1)
    out1 = compiled1(x).clone()
    out1.sum().backward()
    grad1 = model1.fc1.weight.grad.clone()

    # Second compile: should load from cache
    ai._installed.clear()
    model2 = TinyMLP()
    model2.load_state_dict(model.state_dict())
    compiled2 = torch.compile(model2)
    out2 = compiled2(x).clone()
    out2.sum().backward()
    grad2 = model2.fc1.weight.grad.clone()

    diff = (out1 - out2).abs().max().item()
    assert diff < 1e-5, f"Output mismatch on cache reload: {diff}"

    grad_diff = (grad1 - grad2).abs().max().item()
    assert grad_diff < 1e-5, f"Gradient mismatch on cache reload: {grad_diff}"

def test_force_recapture():
    model = TinyMLP()
    x = torch.randn(2, 8)

    model1 = TinyMLP()
    model1.load_state_dict(model.state_dict())
    compiled1 = torch.compile(model1)
    compiled1(x)

    cache_files = os.listdir(CACHE_DIR)
    assert any(f.endswith('.py') for f in cache_files), "No cache file created"

    py_file = [f for f in cache_files if f.endswith('.py')][0]
    mtime1 = os.path.getmtime(os.path.join(CACHE_DIR, py_file))

    import time
    # Bump past 1s so the comparison is robust on filesystems with
    # 1-second mtime resolution (NFS, some Docker overlay drivers).
    time.sleep(1.05)
    ai.configure(force_recapture=True)
    ai._installed.clear()
    model2 = TinyMLP()
    model2.load_state_dict(model.state_dict())
    compiled2 = torch.compile(model2)
    compiled2(x)

    mtime2 = os.path.getmtime(os.path.join(CACHE_DIR, py_file))
    assert mtime2 > mtime1, "Cache file not updated despite force_recapture"

def test_force_recapture_eval_variant():
    model = TinyMLP().eval()
    x = torch.randn(2, 8)

    compiled1 = torch.compile(model)
    compiled1(x)

    py_file = [
        f for f in os.listdir(CACHE_DIR)
        if f.endswith("_eval_aten.py")
    ][0]
    cache_path = os.path.join(CACHE_DIR, py_file)
    mtime1 = os.path.getmtime(cache_path)

    import time
    # Bump past 1s so the comparison is robust on filesystems with
    # 1-second mtime resolution (NFS, some Docker overlay drivers).
    time.sleep(1.05)
    ai.configure(force_recapture=True)
    ai._installed.clear()

    model2 = TinyMLP().eval()
    model2.load_state_dict(model.state_dict())
    compiled2 = torch.compile(model2)
    compiled2(x)

    mtime2 = os.path.getmtime(cache_path)
    assert mtime2 > mtime1, "Eval cache file not updated despite force_recapture"

def test_h5_dump_creates_file():
    ai.configure(dump_h5=True)

    model = SingleLinear()
    x = torch.randn(2, 4)

    compiled = torch.compile(model)
    compiled(x)

    h5_files = [f for f in os.listdir(CACHE_DIR) if f.endswith('.h5')]
    assert len(h5_files) == 1, f"Expected 1 H5 file, found: {h5_files}"

    import h5py
    h5_path = os.path.join(CACHE_DIR, h5_files[0])
    with h5py.File(h5_path, "r") as f:
        assert "tensors" in f, f"Missing /tensors group. Keys: {list(f.keys())}"
        tensor_keys = list(f["tensors"].keys())
        assert len(tensor_keys) > 0, "No tensors stored in /tensors/"

def test_user_modified_model_backward_changes_gradients():
    torch.manual_seed(42)
    x = torch.randn(2, 4)

    ref_model = SingleLinear()
    ref_state = {k: v.clone() for k, v in ref_model.state_dict().items()}
    ref_out = ref_model(x).clone()
    ref_out.sum().backward()
    ref_weight_grad = ref_model.fc.weight.grad.clone()
    ref_bias_grad = ref_model.fc.bias.grad.clone()

    captured_model = SingleLinear()
    captured_model.load_state_dict(ref_state)
    compiled = torch.compile(captured_model)
    compiled(x)

    cache_file = _only_cache_py()
    with open(cache_file) as f:
        code = f.read()
    # Find the backward return line (LAST return statement with 3 values)
    import re as _re
    # (if the last match were the forward's, the unchanged-output assert below fails)
    all_returns = list(_re.finditer(r"^(    return \((\w+), (\w+), (\w+),\)\n)", code, _re.MULTILINE))
    bw_return = all_returns[-1]  # backward is the last one
    old = bw_return.group(0)
    v1, v2, v3 = bw_return.group(2), bw_return.group(3), bw_return.group(4)
    new = f"    return ({v1} * 2.0, {v2} * 2.0, {v3},)\n"
    with open(cache_file, "w") as f:
        f.write(code.replace(old, new, 1))

    ai._installed.clear()

    edited_model = SingleLinear()
    edited_model.load_state_dict(ref_state)
    compiled_edited = torch.compile(edited_model)
    out = compiled_edited(x)
    out.sum().backward()

    assert torch.allclose(out, ref_out, atol=1e-6)
    assert torch.allclose(
        edited_model.fc.weight.grad,
        ref_weight_grad * 2.0,
        atol=1e-6,
    )
    assert torch.allclose(
        edited_model.fc.bias.grad,
        ref_bias_grad * 2.0,
        atol=1e-6,
    )

def test_user_modified_optimizer_function_changes_updates():

    def make_step_fn():
        @torch.compile(dynamic=False, fullgraph=True)
        def step_fn(param, grad, lr):
            param.add_(grad, alpha=-lr)
            return None

        return step_fn

    grad = torch.tensor([0.1, 0.2])
    lr = 0.5
    initial = torch.tensor([1.0, 2.0])

    baseline_param = initial.clone()
    make_step_fn()(baseline_param, grad, lr)
    assert torch.allclose(baseline_param, torch.tensor([0.95, 1.9]))

    cache_file = _only_cache_py()
    with open(cache_file) as f:
        code = f.read()
    # param.add_(grad, alpha=-lr) decomposes differently per torch version:
    # 2.11 emits a separate mul feeding an add, 2.12 keeps a fused add with
    # alpha. Edit whichever form is in the file; both double the step.
    candidates = [
        ('aten.mul.Tensor(input__2_1, -0.5)', 'aten.mul.Tensor(input__2_1, -1.0)'),
        # Anchor on the op call: the file also embeds source comments.
        ('aten.add.Tensor(input__2, input__2_1, alpha=-0.5)',
         'aten.add.Tensor(input__2, input__2_1, alpha=-1.0)'),
        ('alpha=-0.5', 'alpha=-1.0'),
    ]
    for old, new in candidates:
        if old in code:
            break
    else:
        raise AssertionError(f"no editable update op found in {cache_file}")
    with open(cache_file, "w") as f:
        f.write(code.replace(old, new, 1))

    ai._installed.clear()

    edited_param = initial.clone()
    make_step_fn()(edited_param, grad, lr)

    assert torch.allclose(edited_param, torch.tensor([0.9, 1.8]), atol=1e-6)

    entry = next(iter(ai._installed.values()))
    assert entry.source == "loaded_from_disk"

def test_nested_compiled():
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 8)
        def forward(self, x):
            return F.relu(self.fc(x))

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 4)
        def forward(self, x):
            return self.fc(x)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.compile(Encoder())
            self.decoder = torch.compile(Decoder())
        def forward(self, x):
            return self.decoder(self.encoder(x))

    model = Model()
    x = torch.randn(2, 8)
    out = model(x)
    assert out.shape == (2, 4)

    out.sum().backward()
    assert model.encoder.fc.weight.grad is not None
    assert model.decoder.fc.weight.grad is not None

def test_compiled_function():
    @torch.compile
    def my_fn(a, b, lr):
        return a - lr * b

    p = torch.randn(4)
    g = torch.randn(4)
    result = my_fn(p, g, 0.01)
    expected = p - 0.01 * g
    diff = (result - expected).abs().max().item()
    assert diff < 1e-6, f"Function mismatch: {diff}"

def test_function_cache_key_includes_source_location(tmp_path):
    source = "def same(x):\n    return x + 1\n"
    functions = []
    for name in ("first.py", "second.py"):
        path = tmp_path / name
        path.write_text(source)
        namespace = {"__name__": "same_module"}
        exec(compile(source, str(path), "exec"), namespace)
        functions.append(namespace["same"])

    assert _ai_keys._fn_cache_key(functions[0]) != _ai_keys._fn_cache_key(functions[1])

def test_compiled_function_decorator_with_args():
    @torch.compile(fullgraph=True)
    def my_fn(a, b):
        return a + b

    result = my_fn(torch.ones(4), torch.ones(4))
    expected = torch.ones(4) * 2
    diff = (result - expected).abs().max().item()
    assert diff < 1e-6, f"Decorator with args mismatch: {diff}"

def test_compiled_function_static_shape_variants():
    @torch.compile(dynamic=False, fullgraph=True)
    def branch_fn(x):
        if x.size(-2) > x.size(-1):
            return x.sum(dim=-1)
        return x.sum(dim=-2)

    tall = torch.randn(3, 2)
    tall_out = branch_fn(tall)
    assert torch.equal(tall_out, tall.sum(dim=-1))

    wide = torch.randn(2, 3)
    wide_out = branch_fn(wide)
    assert torch.equal(wide_out, wide.sum(dim=-2))

    cache_files = [
        name for name in os.listdir(CACHE_DIR)
        if name.endswith("_aten.py")
    ]
    assert len(cache_files) == 2, cache_files

    entry = next(iter(ai._installed.values()))
    assert entry.source != "unwrapped"

def test_proxy_attribute_forwarding():
    model = TinyMLP()
    compiled = torch.compile(model)

    assert list(compiled.parameters()) is not None
    assert compiled.fc1.weight.shape == (16, 8)

    compiled.train()
    assert model.training
    compiled.eval()
    assert not model.training

def test_status():
    model = SingleLinear()
    compiled = torch.compile(model)
    x = torch.randn(2, 4)
    compiled(x)

    s = ai.status()
    assert "aten replacement" in s
    assert "SingleLinear" in s

def test_install_from_file():
    model = TinyMLP()
    x = torch.randn(2, 8)

    model1 = TinyMLP()
    model1.load_state_dict(model.state_dict())
    compiled = torch.compile(model1)
    ref_out = compiled(x).clone()

    py_files = [f for f in os.listdir(CACHE_DIR) if f.endswith('.py')]
    assert py_files, "No cache file created"
    cache_file = os.path.join(CACHE_DIR, py_files[0])

    model2 = TinyMLP()
    model2.load_state_dict(model.state_dict())
    ai.install_from_file(model2, cache_file)
    out = model2(x)

    diff = (ref_out - out).abs().max().item()
    assert diff < 1e-5, f"install_from_file mismatch: {diff}"

def test_inference_only():
    model = TinyMLP()
    x = torch.randn(2, 8)
    ref = model(x).clone()

    model2 = TinyMLP()
    model2.load_state_dict(model.state_dict())
    ai.configure(capture_backward=False)
    compiled = torch.compile(model2)
    out = compiled(x)

    diff = (ref - out).abs().max().item()
    assert diff < 1e-5, f"Inference mismatch: {diff}"

def test_larger_batch():
    model = TinyMLP()
    x = torch.randn(32, 8)
    ref = model(x).clone()

    model2 = TinyMLP()
    model2.load_state_dict(model.state_dict())
    compiled = torch.compile(model2)
    out = compiled(x)

    diff = (ref - out).abs().max().item()
    assert diff < 1e-5, f"Larger batch mismatch: {diff}"

def _nanochat_setup():
    REPO_DIR = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "outputs", "repos", "nanochat"
    )
    if not os.path.exists(os.path.join(REPO_DIR, "nanochat", "gpt.py")):
        return None

    # nanochat uses Flash Attention 3 which requires CUDA
    if not torch.cuda.is_available():
        return None

    if REPO_DIR not in sys.path:
        sys.path.insert(0, REPO_DIR)

    from nanochat.gpt import GPT, GPTConfig

    # Use a fixed vocab size (GPT-2 base + special tokens, padded)
    vocab_size = 50304
    device = torch.device("cuda")

    DEPTH = 2
    HEAD_DIM = 64
    base_dim = DEPTH * 32
    model_dim = ((base_dim + HEAD_DIM - 1) // HEAD_DIM) * HEAD_DIM
    num_heads = model_dim // HEAD_DIM

    config = GPTConfig(
        n_layer=DEPTH, n_head=num_heads, n_kv_head=num_heads,
        n_embd=model_dim, vocab_size=vocab_size, sequence_len=16,
        window_pattern="S" * DEPTH,
    )

    torch.manual_seed(42)
    with torch.device("cpu"):
        model = GPT(config, pad_vocab_size_to=64)
    model.init_weights()
    model.train()
    model = model.to(device)

    return model, vocab_size, config, device

@pytest.mark.gpu
def test_nanochat():
    """Test with nanochat GPT model — the primary real-world use case.

    This mimics what base_train.py does: build model, torch.compile(model),
    then forward+backward. auto_install intercepts torch.compile transparently.
    """
    setup = _nanochat_setup()
    if setup is None:
        pytest.skip("nanochat repo not found or CUDA not available")
    model, vocab_size, config, device = setup

    from nanochat.gpt import GPT

    idx = torch.randint(0, vocab_size, (2, 16), device=device)
    targets = torch.randint(0, vocab_size, (2, 16), device=device)

    ref_loss = model(idx, targets=targets).item()

    model2 = GPT(config, pad_vocab_size_to=64)
    model2.load_state_dict(model.state_dict())
    model2.train()
    model2 = model2.to(device)

    compiled = torch.compile(model2, dynamic=False)
    loss = compiled(idx, targets=targets)
    ai_loss = loss.item()

    diff = abs(ref_loss - ai_loss)
    assert diff == 0, f"Nanochat loss not bit-identical: ref={ref_loss:.6f} ai={ai_loss:.6f} diff={diff:.2e}"

    loss.backward()
    has_grad = any(p.grad is not None for p in model2.parameters())
    assert has_grad, "No gradients after backward"

@pytest.mark.gpu
def test_nanochat_training_loop():
    """Test nanochat training loop: compile + MuonAdamW + multiple steps.

    Uses nanochat's own optimizer, exactly as base_train.py would.
    """
    setup = _nanochat_setup()
    if setup is None:
        pytest.skip("nanochat repo not found or CUDA not available")
    model, vocab_size, config, device = setup

    from nanochat.optim import MuonAdamW

    param_groups = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        param_groups.append({
            "params": [p], "kind": "adamw",
            "lr": 1e-3, "betas": (0.8, 0.95), "eps": 1e-8, "weight_decay": 0.0,
        })
    optimizer = MuonAdamW(param_groups)

    compiled = torch.compile(model, dynamic=False)

    losses = []
    for step in range(5):
        idx = torch.randint(0, vocab_size, (2, 16), device=device)
        targets = torch.randint(0, vocab_size, (2, 16), device=device)
        optimizer.zero_grad()
        loss = compiled(idx, targets=targets)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0] + 1.0, \
        f"Training unstable: losses went from {losses[0]:.4f} to {losses[-1]:.4f}"

@pytest.mark.gpu
def test_nanochat_optimizer_detected_as_inner_compiled():
    """MuonAdamW is detected as using inner @torch.compile functions.

    Since MuonAdamW uses @torch.compile on adamw_step_fused etc., the
    optimizer should be detected as using inner compiled fns and NOT
    captured monolithically.
    """
    setup = _nanochat_setup()
    if setup is None:
        pytest.skip("nanochat repo not found or CUDA not available")
    model, vocab_size, config, device = setup

    from nanochat.optim import MuonAdamW

    setup_test("nanochat_optimizer_detected_as_inner_compiled")

    param_groups = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        param_groups.append({
            "params": [p], "kind": "adamw",
            "lr": 1e-3, "betas": (0.8, 0.95), "eps": 1e-8, "weight_decay": 0.0,
        })
    optimizer = MuonAdamW(param_groups)

    compiled = torch.compile(model, dynamic=False)
    idx = torch.randint(0, vocab_size, (2, 16), device=device)
    targets = torch.randint(0, vocab_size, (2, 16), device=device)

    loss = compiled(idx, targets=targets)
    loss.backward()
    optimizer.step()

    opt_entry = ai._optimizer_captured.get(id(optimizer))
    assert opt_entry is not None, "Optimizer should have been captured"
    assert opt_entry.get("uses_inner_compiled"), \
        f"MuonAdamW should use inner compiled fns, got: {opt_entry}"

    inner_fn_names = [
        e.name for e in ai._installed.values()
        if e.kind == "function"
    ]
    assert len(inner_fn_names) > 0, \
        f"Expected inner compiled functions to be installed, got none"

@pytest.mark.gpu
def test_nanochat_optimizer_replay_inner_fns():
    """MuonAdamW inner compiled functions are captured individually and replay works.

    Verifies that adamw_step_fused (and muon_step_fused if present) are
    individually captured via _CompiledFnProxy, and that training loss
    over 5 steps matches eager within tolerance.
    """
    setup = _nanochat_setup()
    if setup is None:
        pytest.skip("nanochat repo not found or CUDA not available")
    model, vocab_size, config, device = setup

    from nanochat.gpt import GPT
    from nanochat.optim import MuonAdamW

    # Reference: fully eager
    torch.manual_seed(42)
    ref_model = GPT(config, pad_vocab_size_to=64)
    ref_model.load_state_dict(model.state_dict())
    ref_model.train()
    ref_model = ref_model.to(device)

    ref_param_groups = []
    for name, p in ref_model.named_parameters():
        if not p.requires_grad:
            continue
        ref_param_groups.append({
            "params": [p], "kind": "adamw",
            "lr": 1e-3, "betas": (0.8, 0.95), "eps": 1e-8, "weight_decay": 0.0,
        })
    ref_optimizer = MuonAdamW(ref_param_groups)

    ref_losses = []
    for step in range(5):
        torch.manual_seed(100 + step)
        idx = torch.randint(0, vocab_size, (2, 16), device=device)
        targets = torch.randint(0, vocab_size, (2, 16), device=device)
        ref_optimizer.zero_grad()
        loss = ref_model(idx, targets=targets)
        loss.backward()
        ref_optimizer.step()
        ref_losses.append(loss.item())

    # Auto-install with inner fn capture
    setup_test("nanochat_optimizer_replay_inner_fns")

    torch.manual_seed(42)
    test_model = GPT(config, pad_vocab_size_to=64)
    test_model.load_state_dict(model.state_dict())
    test_model.train()
    test_model = test_model.to(device)

    test_param_groups = []
    for name, p in test_model.named_parameters():
        if not p.requires_grad:
            continue
        test_param_groups.append({
            "params": [p], "kind": "adamw",
            "lr": 1e-3, "betas": (0.8, 0.95), "eps": 1e-8, "weight_decay": 0.0,
        })
    test_optimizer = MuonAdamW(test_param_groups)

    compiled = torch.compile(test_model, dynamic=False)

    test_losses = []
    for step in range(5):
        torch.manual_seed(100 + step)
        idx = torch.randint(0, vocab_size, (2, 16), device=device)
        targets = torch.randint(0, vocab_size, (2, 16), device=device)
        test_optimizer.zero_grad()
        loss = compiled(idx, targets=targets)
        loss.backward()
        test_optimizer.step()
        test_losses.append(loss.item())

    opt_entry = ai._optimizer_captured.get(id(test_optimizer))
    assert opt_entry is not None, "Optimizer should have been captured"
    assert opt_entry.get("uses_inner_compiled"), \
        f"MuonAdamW should be detected as using inner compiled fns, got: {opt_entry}"

    inner_fn_names = [
        e.name for e in ai._installed.values()
        if e.kind == "function"
    ]
    assert any("adam" in n.lower() or "fused" in n.lower() for n in inner_fn_names), \
        f"Expected inner compiled function names to contain 'adam' or 'fused', got: {inner_fn_names}"

    for step, (r, a) in enumerate(zip(ref_losses, test_losses)):
        assert abs(r - a) < 1e-4, \
            f"Step {step}: ref={r:.6f} auto={a:.6f} diff={abs(r-a):.2e}"

@pytest.mark.gpu
def test_inner_fn_full_replay():
    """Full inner fn replay: MuonAdamW.step() is NEVER called after step 1.

    With replay_optimizer=True, the inner fn replay plan completely replaces
    the optimizer's outer loop.  Step counters, scalar tensor fills, and
    aten graph calls are all managed by _run_inner_replay.
    """
    setup = _nanochat_setup()
    if setup is None:
        pytest.skip("nanochat repo not found or CUDA not available")
    model, vocab_size, config, device = setup

    from nanochat.gpt import GPT
    from nanochat.optim import MuonAdamW

    # Reference: fully eager
    torch.manual_seed(42)
    ref_model = GPT(config, pad_vocab_size_to=64)
    ref_model.load_state_dict(model.state_dict())
    ref_model.train()
    ref_model = ref_model.to(device)

    ref_param_groups = []
    for name, p in ref_model.named_parameters():
        if not p.requires_grad:
            continue
        ref_param_groups.append({
            "params": [p], "kind": "adamw",
            "lr": 1e-3, "betas": (0.8, 0.95), "eps": 1e-8, "weight_decay": 0.0,
        })
    ref_optimizer = MuonAdamW(ref_param_groups)

    ref_losses = []
    for step in range(5):
        torch.manual_seed(100 + step)
        idx = torch.randint(0, vocab_size, (2, 16), device=device)
        targets = torch.randint(0, vocab_size, (2, 16), device=device)
        ref_optimizer.zero_grad()
        loss = ref_model(idx, targets=targets)
        loss.backward()
        ref_optimizer.step()
        ref_losses.append(loss.item())

    # Auto-install with inner fn FULL replay
    setup_test("inner_fn_full_replay")
    ai.configure(replay_optimizer=True)  # Enable full replay

    torch.manual_seed(42)
    test_model = GPT(config, pad_vocab_size_to=64)
    test_model.load_state_dict(model.state_dict())
    test_model.train()
    test_model = test_model.to(device)

    test_param_groups = []
    for name, p in test_model.named_parameters():
        if not p.requires_grad:
            continue
        test_param_groups.append({
            "params": [p], "kind": "adamw",
            "lr": 1e-3, "betas": (0.8, 0.95), "eps": 1e-8, "weight_decay": 0.0,
        })
    test_optimizer = MuonAdamW(test_param_groups)

    compiled = torch.compile(test_model, dynamic=False)

    test_losses = []
    for step in range(5):
        torch.manual_seed(100 + step)
        idx = torch.randint(0, vocab_size, (2, 16), device=device)
        targets = torch.randint(0, vocab_size, (2, 16), device=device)
        test_optimizer.zero_grad()
        loss = compiled(idx, targets=targets)
        loss.backward()
        test_optimizer.step()
        test_losses.append(loss.item())

    opt_entry = ai._optimizer_captured.get(id(test_optimizer))
    assert opt_entry is not None, "Optimizer should have been captured"
    assert opt_entry.get("uses_inner_compiled"), \
        "Should be detected as inner compiled"
    inner_replay = opt_entry.get("inner_replay")
    assert inner_replay is not None, \
        "Inner replay plan should have been built (replay_optimizer=True)"
    assert len(inner_replay.calls) > 0, \
        f"Replay plan should have calls, got {len(inner_replay.calls)}"
    assert len(inner_replay.step_attr_names) > 0, \
        f"Replay plan should detect step attrs, got {inner_replay.step_attr_names}"

    # The outer loop does step 1; _run_inner_replay does steps 2-5.
    for group in test_optimizer.param_groups:
        for param in group["params"]:
            state = test_optimizer.state.get(param, {})
            if "step" in state:
                assert state["step"] == 5, \
                    f"Expected step=5 after 5 training steps, got {state['step']}"

    for step, (r, a) in enumerate(zip(ref_losses, test_losses)):
        assert abs(r - a) < 1e-4, \
            f"Step {step}: ref={r:.6f} auto={a:.6f} diff={abs(r-a):.2e}"

def test_auto_optimizer_capture():
    torch.manual_seed(42)
    model = TinyMLP()
    x = torch.randn(4, 8)
    target = torch.randn(4, 4)

    compiled = torch.compile(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    # First forward triggers model capture
    loss = F.mse_loss(compiled(x), target)
    loss.backward()

    optimizer.step()

    assert id(optimizer) in ai._optimizer_captured, "Optimizer was not auto-captured"
    entry = ai._optimizer_captured[id(optimizer)]
    assert entry["source"] == "captured"
    assert entry["cache_path"] is not None

    import os
    assert os.path.exists(entry["cache_path"]), \
        f"Optimizer cache file not found: {entry['cache_path']}"

    # Subsequent step should run eagerly (not re-capture)
    optimizer.zero_grad()
    loss = F.mse_loss(compiled(x), target)
    loss.backward()
    optimizer.step()  # should not re-capture

def test_auto_optimizer_capture_disabled():
    ai.configure(capture_optimizer=False)

    torch.manual_seed(42)
    model = TinyMLP()
    x = torch.randn(4, 8)
    target = torch.randn(4, 4)

    compiled = torch.compile(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    loss = F.mse_loss(compiled(x), target)
    loss.backward()
    optimizer.step()

    assert id(optimizer) not in ai._optimizer_captured, \
        "Optimizer was captured despite capture_optimizer=False"

def test_auto_optimizer_training_matches_eager():
    torch.manual_seed(42)
    model = TinyMLP()
    x = torch.randn(4, 8)
    target = torch.randn(4, 4)

    # Reference: fully eager
    ref_model = TinyMLP()
    ref_model.load_state_dict(model.state_dict())
    ref_opt = torch.optim.SGD(ref_model.parameters(), lr=0.01)
    for _ in range(5):
        ref_opt.zero_grad()
        loss = F.mse_loss(ref_model(x), target)
        loss.backward()
        ref_opt.step()
    ref_state = {k: v.clone() for k, v in ref_model.state_dict().items()}

    # Auto-install: model compiled, optimizer auto-captured
    model2 = TinyMLP()
    model2.load_state_dict(model.state_dict())
    compiled = torch.compile(model2)
    opt2 = torch.optim.SGD(model2.parameters(), lr=0.01)
    for _ in range(5):
        opt2.zero_grad()
        loss = F.mse_loss(compiled(x), target)
        loss.backward()
        opt2.step()

    max_diff = 0
    for key in ref_state:
        diff = (model2.state_dict()[key] - ref_state[key]).abs().max().item()
        max_diff = max(max_diff, diff)
    assert max_diff < 1e-4, f"Param divergence: {max_diff:.2e}"

def test_auto_optimizer_capture_uses_distinct_cache_keys_for_distinct_layouts():
    class WiderMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(8, 8)
            self.fc2 = nn.Linear(8, 4)

        def forward(self, x):
            return self.fc2(F.relu(self.fc1(x)))

    x = torch.randn(4, 8)
    target = torch.randn(4, 4)

    model1 = TinyMLP()
    compiled1 = torch.compile(model1)
    opt1 = torch.optim.SGD(model1.parameters(), lr=0.01)
    loss1 = F.mse_loss(compiled1(x), target)
    loss1.backward()
    opt1.step()

    model2 = WiderMLP()
    compiled2 = torch.compile(model2)
    opt2 = torch.optim.SGD(model2.parameters(), lr=0.01)
    loss2 = F.mse_loss(compiled2(x), target)
    loss2.backward()
    opt2.step()

    entry1 = ai._optimizer_captured[id(opt1)]
    entry2 = ai._optimizer_captured[id(opt2)]
    assert entry1["source"] == "captured"
    assert entry2["source"] == "captured"
    assert entry1["cache_path"] != entry2["cache_path"]

def test_registered_optimizer_preserves_first_step_return_value():
    class DummyOptimizer:
        def __init__(self):
            self.calls = []

        def step(self, do_adam=False):
            self.calls.append(do_adam)
            return "VALUE"

    opt = DummyOptimizer()
    ai.register_optimizer(opt, step_fn=lambda _orig=opt.step: _orig(do_adam=True))

    result = opt.step()

    assert result == "VALUE"
    assert opt.calls == [True]
    assert ai._optimizer_captured[id(opt)]["source"] == "failed"

def test_registered_optimizer_preserves_custom_step_after_capture():
    class DummyOptimizer:
        def __init__(self):
            self.calls = []

        def step(self, do_adam=False):
            self.calls.append(do_adam)
            return "VALUE"

    opt = DummyOptimizer()
    ai.register_optimizer(opt, step_fn=lambda _orig=opt.step: _orig(do_adam=True))

    first = opt.step()
    second = opt.step()

    assert first == "VALUE"
    assert second == "VALUE"
    assert opt.calls == [True, True]
    assert ai._optimizer_captured[id(opt)]["source"] == "failed"

def test_registered_optimizer_forwards_step_args_on_first_capture():
    class DummyOptimizer:
        def __init__(self):
            self.calls = []

        def step(self, flag):
            self.calls.append(flag)
            return flag

    opt = DummyOptimizer()
    ai.register_optimizer(opt)

    result = opt.step("VALUE")

    assert result == "VALUE"
    assert opt.calls == ["VALUE"]
    assert ai._optimizer_captured[id(opt)]["source"] == "failed"

class StepOnlyOptimizer:
    """A registered optimizer with no param_groups: its cache key hashes the step's source text.
    Module level, so its __qualname__ (also in the key) does not depend on a test's name."""

    def step(self):
        return None

def test_registered_optimizer_cache_key_is_stable(monkeypatch):
    # The step source hashed is register_optimizer's own _run_registered_step closure, which
    # register_optimizer hands to _do_optimizer_capture as step_fn.
    seen = {}

    def fake_capture(optimizer, step_fn=None, **kwargs):
        seen["step_fn"] = step_fn

    monkeypatch.setattr(ai, "_do_optimizer_capture", fake_capture)
    opt = StepOnlyOptimizer()
    ai.register_optimizer(opt)
    opt.step()

    # the key before auto_install's optimizer code moved to _ai_optimizer; a change orphans users'
    # cached and hand-edited optimizer files
    assert ai._optimizer_cache_key(opt, step_fn=seen["step_fn"]) == "optimizer_StepOnlyOptimizer_b49a3a946c75"

def test_optimizer_gc_callback_runs_no_import(monkeypatch):
    # An optimizer that lives until exit is freed after imports are gone (sys.meta_path is None),
    # so its weakref callback must not import anything.
    import builtins
    import gc

    opt = StepOnlyOptimizer()
    ai.register_optimizer(opt)
    opt_id = id(opt)
    assert opt_id in ai._optimizer_refs
    gc.collect()

    def no_import(*args, **kwargs):
        raise ImportError("imports are gone, as at interpreter exit")

    unraisable = []
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", no_import)
        del opt
        gc.collect()

    assert not unraisable, [repr(u.exc_value) for u in unraisable]
    assert opt_id not in ai._optimizer_refs
    assert opt_id not in ai._registered_optimizers

class ViewBatchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(8, 16)
        self.fc2 = nn.Linear(4, 2)
    def forward(self, x):
        h = self.fc1(x)
        B = x.shape[0]
        h = h.view(B, 4, 4)
        h = h.sum(dim=-1)
        return self.fc2(h)

@pytest.fixture()
def _dynamic_setup(request, tmp_path):
    setup_test(
        request.node.name,
        cache_dir=tmp_path / ".torch_graph_cache",
        dynamic=True,
    )

def test_dynamic_batch_forward(_dynamic_setup):
    torch.manual_seed(42)
    model = ViewBatchModel()
    ref_state = {k: v.clone() for k, v in model.state_dict().items()}

    compiled = torch.compile(model)
    out = compiled(torch.randn(2, 8))
    assert out.shape == (2, 2)

    for bs in [1, 3, 4, 8]:
        torch.manual_seed(100 + bs)
        x = torch.randn(bs, 8)
        ref_model = ViewBatchModel()
        ref_model.load_state_dict(ref_state)
        ref_out = ref_model(x)
        inst_out = compiled(x)
        diff = (ref_out - inst_out).abs().max().item()
        assert diff == 0.0, f"batch={bs}: fwd diff={diff}"

def test_dynamic_batch_backward(_dynamic_setup):
    torch.manual_seed(42)
    model = ViewBatchModel()
    ref_state = {k: v.clone() for k, v in model.state_dict().items()}

    compiled = torch.compile(model)
    out = compiled(torch.randn(2, 8))
    out.sum().backward()

    for bs in [1, 3, 4, 8]:
        torch.manual_seed(200 + bs)
        x = torch.randn(bs, 8)

        ref_model = ViewBatchModel()
        ref_model.load_state_dict(ref_state)
        ref_out = ref_model(x)
        ref_out.sum().backward()

        model.zero_grad()
        inst_out = compiled(x)
        inst_out.sum().backward()

        fwd_diff = (ref_out - inst_out).abs().max().item()
        assert fwd_diff == 0.0, f"batch={bs}: fwd diff={fwd_diff}"

        for name, rp in ref_model.named_parameters():
            ip = dict(model.named_parameters())[name]
            grad_diff = (rp.grad - ip.grad).abs().max().item()
            assert grad_diff == 0.0, f"batch={bs} {name}: grad diff={grad_diff}"

def test_dynamic_cache_reload(_dynamic_setup):
    torch.manual_seed(42)
    model = ViewBatchModel()
    ref_state = {k: v.clone() for k, v in model.state_dict().items()}

    compiled = torch.compile(model)
    out = compiled(torch.randn(2, 8))
    out.sum().backward()

    # Create a fresh model, should load from cache
    model2 = ViewBatchModel()
    model2.load_state_dict(ref_state)
    ai._installed.clear()

    compiled2 = torch.compile(model2)
    for bs in [1, 4, 8]:
        torch.manual_seed(300 + bs)
        x = torch.randn(bs, 8)

        ref_model = ViewBatchModel()
        ref_model.load_state_dict(ref_state)
        ref_out = ref_model(x)
        ref_out.sum().backward()

        model2.zero_grad()
        inst_out = compiled2(x)
        inst_out.sum().backward()

        fwd_diff = (ref_out - inst_out).abs().max().item()
        assert fwd_diff == 0.0, f"batch={bs}: fwd diff={fwd_diff}"

        for name, rp in ref_model.named_parameters():
            ip = dict(model2.named_parameters())[name]
            grad_diff = (rp.grad - ip.grad).abs().max().item()
            assert grad_diff == 0.0, f"batch={bs} {name}: grad diff={grad_diff}"

def test_dynamic_training_loop(_dynamic_setup):
    torch.manual_seed(42)
    model = ViewBatchModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    compiled = torch.compile(model)

    losses = []
    for step in range(5):
        bs = [2, 4, 1, 8, 3][step]
        x = torch.randn(bs, 8)
        target = torch.randn(bs, 2)
        optimizer.zero_grad()
        out = compiled(x)
        loss = F.mse_loss(out, target)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert all(l < 100 for l in losses), f"Training produced unreasonable losses: {losses}"

class MultiDimModel(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d))
        self.bias = nn.Parameter(torch.randn(d))
    def forward(self, x):
        # x: (B, T, D) — element-wise ops avoid view/reshape of symbolic dims
        h = x * self.weight + self.bias
        return h.sum(dim=1)  # (B, D)

class SeqModel(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.scale = nn.Parameter(torch.randn(d) * 0.1)
        self.bias = nn.Parameter(torch.zeros(d))
    def forward(self, x):
        # x: (B, T, D) — softmax over seq dim, then weighted sum
        h = x * self.scale + self.bias
        w = torch.softmax(h.sum(dim=-1, keepdim=True), dim=1)  # (B, T, 1)
        return (h * w).sum(dim=1)  # (B, D)

def test_dynamic_multiple_symbolic_dims(_dynamic_setup):
    torch.manual_seed(42)
    model = MultiDimModel(d=8)
    ref_state = {k: v.clone() for k, v in model.state_dict().items()}

    compiled = torch.compile(model)
    out = compiled(torch.randn(2, 4, 8))
    assert out.shape == (2, 8)

    for b, t in [(1, 3), (3, 6), (4, 2), (2, 8)]:
        x = torch.randn(b, t, 8)
        ref_model = MultiDimModel(d=8)
        ref_model.load_state_dict(ref_state)
        ref_out = ref_model(x)
        inst_out = compiled(x)
        diff = (ref_out - inst_out).abs().max().item()
        assert diff == 0.0, f"(B={b}, T={t}): fwd diff={diff}"

def test_dynamic_seq_len_forward(_dynamic_setup):
    torch.manual_seed(42)
    model = SeqModel(d=8)
    ref_state = {k: v.clone() for k, v in model.state_dict().items()}

    compiled = torch.compile(model)
    out = compiled(torch.randn(2, 4, 8))
    assert out.shape == (2, 8)

    for t in [3, 6, 8]:
        torch.manual_seed(100 + t)
        x = torch.randn(2, t, 8)

        ref_model = SeqModel(d=8)
        ref_model.load_state_dict(ref_state)
        ref_out = ref_model(x)
        inst_out = compiled(x)

        diff = (ref_out - inst_out).abs().max().item()
        assert diff == 0.0, f"T={t}: fwd diff={diff}"

def test_dynamic_optimizer_replay(_dynamic_setup):
    setup_test("dynamic_optimizer_replay",
               dynamic=True, replay_optimizer=True)

    torch.manual_seed(42)
    model = ViewBatchModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    compiled = torch.compile(model)

    losses = []
    for step in range(5):
        bs = [2, 4, 1, 8, 3][step]
        x = torch.randn(bs, 8)
        target = torch.randn(bs, 2)
        optimizer.zero_grad()
        out = compiled(x)
        loss = F.mse_loss(out, target)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert all(l < 100 for l in losses), f"Training produced unreasonable losses: {losses}"
    assert len(losses) == 5

def check_optimizer_replay(kind, optimizer, rate, loss_tolerance):
    setup_test("optimizer_replay_" + kind, replay_optimizer=True)

    torch.manual_seed(42)
    model = TinyMLP()
    x = torch.randn(4, 8)
    target = torch.randn(4, 4)

    ref_model = TinyMLP()
    ref_model.load_state_dict(model.state_dict())
    ref_opt = optimizer(ref_model.parameters(), lr=rate)
    ref_losses = []
    for _ in range(5):
        ref_opt.zero_grad()
        loss = F.mse_loss(ref_model(x), target)
        loss.backward()
        ref_opt.step()
        ref_losses.append(loss.item())
    ref_state = {k: v.clone() for k, v in ref_model.state_dict().items()}

    model2 = TinyMLP()
    model2.load_state_dict(model.state_dict())
    compiled = torch.compile(model2)
    opt2 = optimizer(model2.parameters(), lr=rate)
    replay_losses = []
    for _ in range(5):
        opt2.zero_grad()
        loss = F.mse_loss(compiled(x), target)
        loss.backward()
        opt2.step()
        replay_losses.append(loss.item())

    entry = ai._optimizer_captured[id(opt2)]
    assert entry["replay"] is not None, "Replay info should be set"

    for step, (r, a) in enumerate(zip(ref_losses, replay_losses)):
        assert abs(r - a) < loss_tolerance, f"Step {step}: ref={r:.6f} replay={a:.6f}"

    max_diff = 0
    for key in ref_state:
        diff = (model2.state_dict()[key] - ref_state[key]).abs().max().item()
        max_diff = max(max_diff, diff)
    assert max_diff < 1e-4, f"Param divergence: {max_diff:.2e}"

def test_optimizer_replay_sgd():
    check_optimizer_replay("sgd", torch.optim.SGD, 0.01, 1e-5)

def test_optimizer_replay_adamw():
    check_optimizer_replay("adamw", torch.optim.AdamW, 1e-3, 5e-5)

def test_optimizer_replay_slot_info_stored_in_meta():
    setup_test("optimizer_replay_meta", replay_optimizer=True)

    torch.manual_seed(42)
    model = TinyMLP()
    x = torch.randn(4, 8)
    target = torch.randn(4, 4)

    compiled = torch.compile(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    loss = F.mse_loss(compiled(x), target)
    loss.backward()
    optimizer.step()

    entry = ai._optimizer_captured[id(optimizer)]
    from pathlib import Path
    import json
    meta_path = Path(entry["cache_path"]).with_suffix(".meta")
    assert meta_path.exists(), f"Meta file not found: {meta_path}"
    with open(meta_path) as f:
        meta = json.load(f)

    assert "slot_info" in meta, "slot_info missing from meta"
    assert "mutated_slot_indices" in meta, "mutated_slot_indices missing from meta"
    assert len(meta["slot_info"]) > 0, "slot_info is empty"
    assert len(meta["mutated_slot_indices"]) > 0, "mutated_slot_indices is empty"

    roles = {info["role"] for info in meta["slot_info"]}
    assert "param" in roles, "No param slots found"
    assert "grad" in roles, "No grad slots found"

def test_corrupt_cache_file_triggers_recapture():
    setup_test("corrupt_cache_recovery")

    torch.manual_seed(42)
    model = TinyMLP()
    compiled = torch.compile(model)
    x = torch.randn(4, 8)

    # First call: captures to disk
    out1 = compiled(x)
    assert out1.shape == (4, 4)

    # Corrupt the cached file
    import glob
    files = glob.glob(os.path.join(CACHE_DIR, "*train_aten.py"))
    assert files, "No cached aten file found"
    with open(files[0], "w") as f:
        f.write("def forward(: BROKEN SYNTAX\n")

    # Second call: should recover via re-capture
    torch._dynamo.reset()
    ai.unpatch()
    ai.patch()
    setup_test("corrupt_cache_recovery")

    model2 = TinyMLP()
    compiled2 = torch.compile(model2)
    out2 = compiled2(x)
    assert out2.shape == (4, 4), "Recovery from corrupt cache failed"

def test_edited_forward_return_count_raises_error():
    setup_test("return_count_validation")

    torch.manual_seed(42)
    model = TinyMLP()
    compiled = torch.compile(model)
    x = torch.randn(4, 8)

    loss = compiled(x).sum()
    loss.backward()

    # Modify the cached file: add extra return value
    import glob
    files = glob.glob(os.path.join(CACHE_DIR, "*train_aten.py"))
    assert files, "No cached aten file found"
    with open(files[0]) as f:
        code = f.read()
    code = code.replace("return (", "return (torch.zeros(1), ")
    with open(files[0], "w") as f:
        f.write(code)

    # New proxy loads the user-modified file on first call
    ai._installed.clear()
    model2 = TinyMLP()
    compiled2 = torch.compile(model2)
    with pytest.raises(RuntimeError, match="Did you edit the forward return statement"):
        compiled2(x).sum()

if __name__ == "__main__":
    run_test("single_linear", test_single_linear)
    run_test("tiny_mlp", test_tiny_mlp)
    run_test("batchnorm", test_batchnorm)
    run_test("conv_model", test_conv_model)
    run_test("model_with_kwargs", test_model_with_kwargs)
    run_test("multi_output", test_multi_output, num_real_outputs=2)
    run_test("dropout", test_dropout)
    run_test("residual_network", test_residual_network)
    run_test("transformer", test_transformer)

    run_test("training_loop", test_training_loop)
    run_test("cache_reload", test_cache_reload)
    run_test("force_recapture", test_force_recapture)
    run_test("nested_compiled", test_nested_compiled)
    run_test("compiled_function", test_compiled_function)
    run_test("compiled_function_decorator_args", test_compiled_function_decorator_with_args)
    run_test("proxy_attribute_forwarding", test_proxy_attribute_forwarding)
    run_test("status", test_status)
    run_test("install_from_file", test_install_from_file)
    run_test("inference_only", test_inference_only, capture_backward=False)
    run_test("larger_batch", test_larger_batch)

    run_test("dynamic_batch_forward", test_dynamic_batch_forward, dynamic=True)
    run_test("dynamic_batch_backward", test_dynamic_batch_backward, dynamic=True)
    run_test("dynamic_cache_reload", test_dynamic_cache_reload, dynamic=True)
    run_test("dynamic_training_loop", test_dynamic_training_loop, dynamic=True)

    run_test("nanochat", test_nanochat)
    run_test("nanochat_training_loop", test_nanochat_training_loop)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    passed = sum(1 for _, p, _ in RESULTS if p)
    failed = sum(1 for _, p, _ in RESULTS if not p)
    print(f"\n{passed}/{passed+failed} tests passed")
    if failed:
        print(f"\nFailed tests:")
        for name, p, err in RESULTS:
            if not p:
                print(f"  - {name}: {err}")
        sys.exit(1)
    else:
        print("\nAll tests passed!")

    if os.path.exists(CACHE_DIR):
        shutil.rmtree(CACHE_DIR)
