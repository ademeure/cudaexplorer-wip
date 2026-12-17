"""CPU regression tests for capture and IR fixes."""
from __future__ import annotations

# ===========================================================================
# capture
# ===========================================================================

import os
import shutil
import tempfile

import pytest

import torch
import torch.nn as nn

import torch_graph.auto_install as ai


@pytest.fixture
def fresh_capture(tmp_path, capture_state):
    cache = str(tmp_path / "cache")
    ai.configure(cache_dir=cache, verbose=False, dynamic=ai.AutoInstallConfig().dynamic)
    ai.patch()
    return cache


class _BranchyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(4, 4)

    def forward(self, x, mode="add"):
        y = self.l(x)
        return y + 1 if mode == "add" else y - 1


def test_variant_key_distinguishes_kwarg_values_and_dtype():
    """Under dynamic=True (the default) the model variant key must
    include non-tensor VALUES and tensor dtype — only shapes stay dynamic."""
    x = torch.randn(2, 4)
    k_add = ai._variant_key((x,), {"mode": "add"}, False, dynamic=True)
    k_mul = ai._variant_key((x,), {"mode": "mul"}, False, dynamic=True)
    assert k_add != k_mul
    k_f32 = ai._variant_key((x,), {}, False, dynamic=True)
    k_f64 = ai._variant_key((x.double(),), {}, False, dynamic=True)
    assert k_f32 != k_f64
    # Shapes must NOT split variants under dynamic.
    k_a = ai._variant_key((torch.randn(2, 4),), {}, False, dynamic=True)
    k_b = ai._variant_key((torch.randn(8, 4),), {}, False, dynamic=True)
    assert k_a == k_b


def test_two_branch_dispatch_replays_correct_graph(fresh_capture):
    """End to end: two values of a str kwarg produce the two distinct
    branch results through the compiled path (capture AND replay calls)."""
    m = _BranchyModel().train()
    c = torch.compile(m)
    x = torch.randn(2, 4)
    # Each variant: first call captures, second call replays.
    for _ in range(2):
        r_add = c(x, mode="add")
        r_mul = c(x, mode="mul")
        assert torch.allclose(r_add, m(x, mode="add"), atol=1e-6), \
            "mode='add' result diverged"
        assert torch.allclose(r_mul, m(x, mode="mul"), atol=1e-6), \
            "mode='mul' result diverged (wrong-variant replay or kwarg " \
            "routed into a tensor slot)"


class _DefaultsModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(4, 4)

    def forward(self, x, scale=1.0, targets=None):
        y = self.l(x) * scale
        if targets is not None:
            y = y + targets
        return y


def test_omitted_default_before_tensor_kwarg(fresh_capture):
    """Calling compiled(x, targets=t) with `scale` omitted must route `targets`
    to its original position, not shift it into the scale slot."""
    m = _DefaultsModel().train()
    c = torch.compile(m)
    x = torch.randn(2, 4)
    t = torch.randn(2, 4)
    for _ in range(2):   # capture, then replay
        got = c(x, targets=t)
        assert torch.allclose(got, m(x, targets=t), atol=1e-6)


class _BNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm1d(4)
        self.l = nn.Linear(4, 4)

    def forward(self, x):
        return self.l(self.bn(x))


def test_missing_meta_recaptures_not_silent_wrong(fresh_capture):
    """Deleting the .meta beside a managed cache must NOT load the
    cached graph with defaulted mutation metadata (BatchNorm running stats
    silently wrong) — it must recapture (or otherwise produce correct
    results)."""
    m = _BNModel().train()
    c = torch.compile(m)
    x = torch.randn(8, 4)
    c(x)  # capture
    # Sever the metadata.
    metas = [f for f in os.listdir(fresh_capture) if f.endswith(".meta")]
    assert metas, "expected a .meta sidecar after capture"
    for f in metas:
        os.unlink(os.path.join(fresh_capture, f))
    # Fresh session over the same cache dir.
    ai._installed.clear()
    try:
        torch.compiler.reset()
    except Exception:
        pass
    m2 = _BNModel().train()
    ref = _BNModel().train()
    ref.load_state_dict(m2.state_dict())
    c2 = torch.compile(m2)
    y = c2(x)
    expected = ref(x)
    assert torch.allclose(y, expected, atol=1e-5)
    # The mutation: running stats must advance identically.
    assert torch.allclose(m2.bn.running_mean, ref.bn.running_mean, atol=1e-5), \
        "running_mean diverged — cache loaded with num_mutations=0"


def test_compiled_function_tensor_kwarg(fresh_capture):
    """@torch.compile function with a keyword-only tensor arg must
    replay correctly (not crash / not drop the kwarg)."""
    @torch.compile
    def f(x, *, y):
        return x + 2 * y

    a, b = torch.randn(3), torch.randn(3)
    for _ in range(2):   # capture, then replay
        got = f(a, y=b)
        assert torch.allclose(got, a + 2 * b, atol=1e-6)


# Escaped-cache graph outputs.
#
# A tensor made inside forward and stored into a MODULE-LEVEL cache dict
# escapes the traced region: dynamo lifts it into an extra graph output with
# no tangent. The structural mutation formula (n_fw - n_tangents -
# n_bw_saved) then overcounts by one, which copies the loss into a read-only
# buffer and returns the bool mask as the loss. So the exact aot input_info
# count must win, and the backward saved-slice must trim the extra user
# output from the FRONT (saved tensors are aot's trailing block).

_escape_cache: dict = {}


def _cached_mask_attend(q, k, v, w):
    t = q.size(2)
    key = (t, w)
    if key not in _escape_cache:
        ix = torch.arange(t, device=q.device)
        _escape_cache[key] = (ix <= ix.unsqueeze(1)) & (ix.unsqueeze(1) - ix <= w)
    return nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=_escape_cache[key])


class _MaskCacheModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Embedding(64, 16)
        self.qkv = nn.Linear(16, 48, bias=False)
        self.lm_head = nn.Linear(16, 64, bias=False)
        self.register_buffer("cos", torch.randn(1, 320, 8), persistent=False)
        self.register_buffer("sin", torch.randn(1, 320, 8), persistent=False)

    def forward(self, idx, targets=None, reduction="mean"):
        b, t = idx.size()
        x = self.wte(idx)
        x = x * self.cos[:, :t, :1] + self.sin[:, :t, :1]
        q, k, v = (self.qkv(x).view(b, t, 3, 1, 16)
                   .permute(2, 0, 3, 1, 4).unbind(0))
        y = _cached_mask_attend(q, k, v, 16).transpose(1, 2).reshape(b, t, 16)
        logits = self.lm_head(y).float()
        if targets is not None:
            return nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1),
                ignore_index=-1, reduction=reduction)
        return logits


def test_escaped_cache_output_not_counted_as_mutation(fresh_capture):
    """An escaped module-level cache tensor must not shift the output layout:
    the loss stays scalar+differentiable, gradients match eager, and no
    read-only buffer is corrupted by mutation copy-back."""
    _escape_cache.clear()
    torch.manual_seed(0)
    model = _MaskCacheModel().train()
    import copy
    ref = copy.deepcopy(model)

    g = torch.Generator().manual_seed(7)
    x = torch.randint(0, 64, (2, 32), generator=g)
    t = torch.randint(0, 64, (2, 32), generator=g)

    ref.zero_grad()
    ref_loss = ref(x, targets=t)
    ref_loss.backward()

    _escape_cache.clear()  # capture must trace the cache STORE (the escape)
    compiled = torch.compile(model, dynamic=False)
    for step in range(2):  # capture, then replay
        model.zero_grad()
        loss = compiled(x, targets=t)
        assert loss.numel() == 1, (
            f"step {step}: expected scalar loss, got shape {tuple(loss.shape)} "
            f"dtype {loss.dtype} — escaped cache output returned as loss")
        assert loss.requires_grad, f"step {step}: loss lost its grad_fn"
        loss.backward()
        assert abs(float(loss.detach()) - float(ref_loss.detach())) < 1e-5
        for name, p in model.named_parameters():
            ref_g = ref.get_parameter(name).grad
            assert torch.allclose(p.grad, ref_g, atol=1e-5), (
                f"step {step}: grad mismatch for {name} — backward saved "
                "tensors mis-wired by the extra user output")
    assert torch.equal(model.cos, ref.cos) and torch.equal(model.sin, ref.sin), \
        "read-only rotary buffers corrupted by mutation copy-back"

# ===========================================================================
# IR
# ===========================================================================

import json
import types

import pytest

import torch
import torch.nn as nn
import torch.nn.functional as F

def test_save_ir_json_serializes_symints_as_strings(tmp_path):
    from torch.fx.experimental.proxy_tensor import make_fx

    from torch_graph.ir_json import save_ir_json

    def f(x):
        return x * 2

    gm = make_fx(f, tracing_mode="symbolic")(torch.randn(5))
    # Sanity: the traced graph really carries symbolic shapes.
    ph = next(n for n in gm.graph.nodes if n.op == "placeholder")
    sym = ph.meta["val"].shape[0]
    assert isinstance(sym, torch.SymInt)

    out = save_ir_json(gm, tmp_path / "ir.json")
    payload = json.loads(out.read_text())

    shapes = [
        p["meta"]["shape"]
        for p in payload.get("placeholders", [])
        if p.get("meta") and p["meta"].get("shape")
    ]
    assert shapes, "expected at least one placeholder with a shape"
    sym_str = str(sym)
    flat = [d for s in shapes for d in s]
    # int(SymInt) here would bake the hint (5) and concretize globally.
    assert sym_str in flat, f"expected symbolic dim {sym_str!r} in {flat}"
    assert 5 not in flat

def test_save_ir_json_default_does_not_int_symfloat(tmp_path):
    """int(SymFloat) silently truncated fractional values into the IR."""
    from torch.fx.experimental.proxy_tensor import make_fx

    from torch_graph.ir_json import save_ir_json

    def f(x):
        return x * 2.5

    gm = make_fx(f, tracing_mode="symbolic")(torch.randn(4))
    out = save_ir_json(gm, tmp_path / "ir.json")
    json.loads(out.read_text())  # must be valid strict JSON

def test_backward_users_annotated_per_fragment_pair(tmp_path):
    from torch_graph.export import AtenCapture
    from torch_graph.ir_json import save_ir_json

    # Two forward fragments define "mm"; backwards pair in reverse order.
    capture = AtenCapture(
        forward_graphs=[types.SimpleNamespace(graph_module=torch.fx.symbolic_trace(
            lambda primals_1: torch.mm(primals_1, primals_1))) for _ in range(2)],
        backward_graphs=[types.SimpleNamespace(graph_module=torch.fx.symbolic_trace(
            lambda mm: mm)) for _ in range(2)],
    )
    result = json.loads(save_ir_json(capture, tmp_path / "links.json").read_text())
    fw0_mm, fw1_mm = [next(n for n in f["nodes"] if n["name"] == "mm")
                      for f in result["forward"]["fragments"]]
    # A union lookup would attach both backwards to one forward fragment.
    assert fw1_mm.get("backward_users") == [{"fragment": 0, "name": "mm"}]
    assert fw0_mm.get("backward_users") == [{"fragment": 1, "name": "mm"}]

def test_backward_users_single_fragment_keeps_bare_names(tmp_path):
    from torch_graph.export import AtenCapture
    from torch_graph.ir_json import save_ir_json

    capture = AtenCapture(
        forward_graphs=[types.SimpleNamespace(graph_module=torch.fx.symbolic_trace(
            lambda primals_1: torch.mm(primals_1, primals_1)))],
        backward_graphs=[types.SimpleNamespace(graph_module=torch.fx.symbolic_trace(lambda mm: mm))],
    )
    result = json.loads(save_ir_json(capture, tmp_path / "links.json").read_text())
    fw_mm = next(n for n in result["forward"]["nodes"] if n["name"] == "mm")
    assert fw_mm.get("backward_users") == ["mm"]  # legacy shape preserved

def test_tensor_constructor_nonfinite_values_executable():
    from torch_graph.internal_ir import tensor_to_constructor

    t = torch.tensor([0.0, float("-inf"), float("inf"), float("nan")])
    line = tensor_to_constructor(t, "c0")
    assert 'float("-inf")' in line and 'float("nan")' in line
    ns: dict = {"torch": torch}
    exec(line, ns)  # bare inf/nan would NameError here
    assert torch.allclose(ns["c0"], t, equal_nan=True)

def test_tensor_constructor_nonfinite_scalar_executable():
    from torch_graph.internal_ir import tensor_to_constructor

    t = torch.tensor(float("-inf"))
    line = tensor_to_constructor(t, "c0")
    ns: dict = {"torch": torch}
    exec(line, ns)
    assert ns["c0"].item() == float("-inf")

def test_value_to_ir_nan_round_trip_and_strict_json():
    from torch_graph.internal_ir import ir_value_to_python, value_to_ir

    ir = value_to_ir(float("nan"))
    assert ir == {"kind": "float", "value": "nan"}
    assert ir_value_to_python(ir) == 'float("nan")'
    # Strict JSON: no bare NaN token.
    text = json.dumps(ir)
    assert "NaN" not in text
    json.loads(text)

def test_tensor_constructor_complex_nonfinite_executable():
    """The non-finite literal fix once covered float only —
    repr(complex(inf, nan)) is '(inf+nanj)', the same NameError class for
    complex64/128 constants."""
    from torch_graph.internal_ir import tensor_to_constructor

    # 0-dim (.item() path)
    t = torch.tensor(complex(float("inf"), float("nan")),
                     dtype=torch.complex64)
    line = tensor_to_constructor(t, "c0")
    ns: dict = {"torch": torch}
    exec(line, ns)  # '(inf+nanj)' would NameError here
    assert ns["c0"].real.item() == float("inf")
    assert torch.isnan(ns["c0"].imag)

    # list (.tolist() path)
    tl = torch.tensor([complex(1.0, float("inf")), 0j, complex(2.0, -3.0)],
                      dtype=torch.complex64)
    line = tensor_to_constructor(tl, "c1")
    exec(line, ns)
    assert torch.equal(torch.view_as_real(ns["c1"]), torch.view_as_real(tl))

def test_value_to_ir_complex_nonfinite_round_trip_and_strict_json():
    from torch_graph.internal_ir import ir_value_to_python, value_to_ir

    ir = value_to_ir(complex(float("-inf"), float("nan")))
    assert ir == {"kind": "complex", "real": "-inf", "imag": "nan"}
    code = ir_value_to_python(ir)
    v = eval(code)  # noqa: S307 — generated-code executability is the point
    assert v.real == float("-inf") and v.imag != v.imag
    # Strict JSON: no bare Infinity/NaN tokens.
    text = json.dumps(ir)
    assert "Infinity" not in text and "NaN" not in text
    json.loads(text)
    # Finite complex round-trips through the same kind.
    ir = value_to_ir(complex(1.5, -2.0))
    assert eval(ir_value_to_python(ir)) == complex(1.5, -2.0)

def test_get_attr_large_constant_inlined_not_weights_ref():
    from torch_graph.internal_ir import _get_attr_tensor_to_python

    big = torch.ones(2048)  # > the old 1000 inline threshold
    line = _get_attr_tensor_to_python(big, "_tensor_constant0")
    assert "weights[" not in line
    assert "torch.tensor" in line
    ns: dict = {"torch": torch}
    exec(line, ns)
    assert torch.equal(ns["_tensor_constant0"], big)

def test_get_attr_oversize_constant_raises_loud_not_weights_ref():
    from torch_graph.internal_ir import (
        _GET_ATTR_INLINE_LIMIT,
        _get_attr_tensor_to_python,
    )

    huge = torch.ones(_GET_ATTR_INLINE_LIMIT + 1)
    line = _get_attr_tensor_to_python(huge, "_tensor_constant0")
    assert "= weights[" not in line  # the undefined-reference form
    assert line.startswith("raise RuntimeError")
    with pytest.raises(RuntimeError, match="get_attr tensor constant"):
        exec(line, {"torch": torch})

def test_fx_get_attr_path_uses_loud_constant_rendering():
    import torch.fx as fx

    from torch_graph.internal_ir import fx_node_to_python

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = torch.arange(1500, dtype=torch.float32)

        def forward(self, x):
            return x + self.c

    gm = fx.symbolic_trace(M())
    ga = next(n for n in gm.graph.nodes if n.op == "get_attr")
    line = fx_node_to_python(ga, gm)
    assert "weights[" not in line
    assert "torch.tensor" in line

def _ui(position, name, call_index, dense_index=None):
    d = {"position": position, "name": name, "annotation": None,
         "call_index": call_index}
    if dense_index is not None:
        d["dense_index"] = dense_index
    return d

def test_validate_sample_inputs_accepts_exact_tensor_list():
    from torch_graph.standalone import _validate_sample_inputs

    info = [_ui(3, "x", 0), _ui(5, "targets", 2)]
    _validate_sample_inputs((torch.randn(2), torch.randn(2)), info)
    _validate_sample_inputs(None, info)  # None = no saved inputs

def test_validate_sample_inputs_rejects_extra_unlifted_tensor():
    """THE FB-1 regression scenario: forward(x, attention_mask, target)
    where attention_mask is unused — the graph lifts 2 tensors but the
    caller passes all 3; pre-fix the dense rank silently fed
    attention_mask into the targets placeholder."""
    from torch_graph.standalone import _validate_sample_inputs

    info = [_ui(0, "x", 0), _ui(2, "targets", 2)]
    with pytest.raises(RuntimeError, match="exactly the 2 tensor"):
        _validate_sample_inputs(
            (torch.randn(2), torch.randn(2), torch.randn(2)), info)

def test_validate_sample_inputs_rejects_non_tensor_entries():
    from torch_graph.standalone import _validate_sample_inputs

    info = [_ui(0, "x", 0), _ui(2, "targets", 2)]
    with pytest.raises(RuntimeError, match="2 are tensors"):
        _validate_sample_inputs((torch.randn(2), 1.0, torch.randn(2)), info)

def test_build_user_insert_dense_branch_pinned():
    """Pin the 4c1e25f dense-index machinery: with an omitted non-tensor
    default (x@call 0, targets@call 2 → dense 0, 1), the generated script
    must index the DENSE saved list, not the call position."""
    from torch_graph.standalone import _build_user_insert

    info = [_ui(3, "x", 0, dense_index=0),
            _ui(5, "targets", 2, dense_index=1)]
    code = _build_user_insert(info, has_sample_inputs=True)
    assert "fw_in[3] = data[0]" in code
    assert "fw_in[5] = data[1]" in code  # call_index 2 would over-shoot
    # Without saved sample inputs, data is generated in primal order.
    code = _build_user_insert(info, has_sample_inputs=False)
    assert "fw_in[3] = data[0]" in code
    assert "fw_in[5] = data[1]" in code

class _Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))

class _Nested(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.blocks = nn.ModuleList([_Block(dim) for _ in range(3)])

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x

def test_uniquify_both_nested_module_groups_labeled_module():
    from torch_graph.export import capture_aten_graphs
    from torch_graph.internal_ir import graph_to_ir
    from torch_graph.uniquify import uniquify_ir

    model = _Nested()
    _, cap = capture_aten_graphs(model, torch.randn(4, 8))
    gm = cap.forward_graphs[0].graph_module
    ir = graph_to_ir(gm)
    uir = uniquify_ir(ir, strategy="both_nested")
    module_groups = [
        g for g in uir.groups if g.template_key.startswith("self.")
    ]
    assert module_groups, "expected at least one module-derived group"
    for g in module_groups:
        assert g.group_type == "module", (
            f"{g.template_key}: module-derived group mislabeled "
            f"{g.group_type!r}")

def test_extract_function_restores_closure_cells(tmp_path):
    from torch_graph.extract import extract_function

    w = torch.randn(4, 4)

    def fn(x):
        return x @ w

    x = torch.randn(2, 4)
    # device="meta" forces a real .to() copy on CPU-only machines; capture
    # on meta tensors fails, but the closure cell must STILL be restored
    # The moved copy must not permanently replace the caller's tensor.
    try:
        extract_function(fn, x, output_dir=str(tmp_path), device="meta",
                         run_backward=False)
    except Exception:
        pass
    assert fn.__closure__[0].cell_contents is w

def test_extract_function_restores_cells_when_move_loop_fails(tmp_path):
    """The cell-moving loop once ran outside the restore
    try/finally — a .to() raising on closure tensor N (e.g. CUDA OOM on
    the second of two tensors) left cells 1..N-1 permanently pointing at
    the moved copies, the caller-state corruption the restore exists to
    prevent, surviving on the error path."""
    from torch_graph.extract import extract_function

    class _ExplodingTensor(torch.Tensor):
        def to(self, *args, **kwargs):  # noqa: D102
            raise RuntimeError("simulated mid-loop OOM")

    def make():
        a_good = torch.randn(4, 4)
        # 'z' sorts after 'a' in co_freevars, so a_good moves FIRST and
        # z_bad's .to() then fails mid-loop.
        z_bad = torch.Tensor._make_subclass(
            _ExplodingTensor, torch.randn(4, 4))

        def fn(x):
            return (x @ a_good) + z_bad.sum()

        return fn, a_good

    fn, a_good = make()
    idx = fn.__code__.co_freevars.index("a_good")
    with pytest.raises(RuntimeError, match="simulated mid-loop OOM"):
        extract_function(fn, torch.randn(2, 4), output_dir=str(tmp_path),
                         device="meta", run_backward=False)
    # The already-moved cell must be restored despite the mid-loop failure.
    assert fn.__closure__[idx].cell_contents is a_good

def test_custom_ops_emit_raises_loudly_for_nonliteral_args():
    """A bare no-arg `_custom_op_fn()` call once silently succeeded
    (and registered the ops with DEFAULT configuration) whenever the
    registration function's parameters all carry defaults — the hasattr
    namespace check still passed and only a source comment hinted at the
    dropped args. The emitter must produce a NotImplementedError stub
    instead of the wrong call."""
    from io import StringIO

    from torch_graph.custom_ops import OpProvider, emit_custom_op_imports

    prov = OpProvider(
        namespace="rvw0611_ns", example_op="my_op",
        module_name="some.module", func_name="register_ops",
        func_qualname="some.module.register_ops",
        func_args=None,
        func_args_note="<MyConfig object at 0x10c2f3d90>, device(type='cuda')",
    )
    buf = StringIO()
    emit_custom_op_imports(buf, [prov])
    out = buf.getvalue()
    # NO call of any arity may be emitted for the non-serializable case.
    assert "_custom_op_fn()" not in out
    assert "raise NotImplementedError(" in out
    assert "TODO" in out and "MyConfig object" in out
    # The generated module must be valid Python (the repr-embedded message
    # must not break quoting)...
    compile(out, "<generated>", "exec")
    # ...and the raise must name the namespace + original args so the user
    # can reconstruct the call.
    raise_line = next(
        line for line in out.splitlines()
        if "raise NotImplementedError(" in line)
    assert "rvw0611_ns" in raise_line
    assert "MyConfig object" in raise_line

def test_custom_ops_emit_serializable_args_still_call():
    """Control: literal-round-trippable args keep emitting the real call."""
    from io import StringIO

    from torch_graph.custom_ops import OpProvider, emit_custom_op_imports

    prov = OpProvider(
        namespace="rvw0611_ok", example_op="my_op",
        module_name="some.module", func_name="register_ops",
        func_qualname="some.module.register_ops",
        func_args="3, 'alpha'",
        func_args_note=None,
    )
    buf = StringIO()
    emit_custom_op_imports(buf, [prov])
    out = buf.getvalue()
    assert "_custom_op_fn(3, 'alpha')" in out
    assert "raise NotImplementedError(" not in out

def test_custom_ops_tracker_validates_repr_literals():
    from importlib.machinery import ExtensionFileLoader
    import torch.library

    from torch_graph.custom_ops import op_registrations, track_custom_ops

    orig_create = ExtensionFileLoader.create_module
    orig_lib_init = torch.library.Library.__init__
    orig_load = torch.ops.load_library

    class _Cfg:
        pass

    libs = []

    def _register_bad(cfg, scale):
        libs.append(torch.library.Library("rvw0611_bad", "DEF"))

    def _register_good(n, name):
        libs.append(torch.library.Library("rvw0611_good", "DEF"))

    with track_custom_ops():
        try:
            _register_bad(_Cfg(), 2.0)
            _register_good(3, "alpha")
            bad = op_registrations.get("rvw0611_bad")
            good = op_registrations.get("rvw0611_good")
            assert bad is not None and good is not None
            assert bad.func_args is None  # non-literal repr → dropped
            assert bad.func_args_note and "_Cfg object" in bad.func_args_note
            assert good.func_args == "3, 'alpha'"
            assert good.func_args_note is None
        finally:
            op_registrations.pop("rvw0611_bad", None)
            op_registrations.pop("rvw0611_good", None)
            del libs

    assert ExtensionFileLoader.create_module is orig_create
    assert torch.library.Library.__init__ is orig_lib_init
    assert torch.ops.load_library is orig_load

@pytest.mark.parametrize("early_imports", [
    "import torch; from torch_graph import capture_aten_graphs, export_aten_program",
    "import torch; import torch_graph",
    "import torch_graph; import torch",
])
def test_custom_ops_registered_after_import_outside_a_scope_are_exported(tmp_path, early_imports):
    """A library registered after torch_graph is imported but before the capture, outside any
    track_custom_ops() scope, is recorded as it was on main, and the export imports it, whether
    torch was imported before torch_graph or after it."""
    import subprocess
    import sys
    import textwrap
    from pathlib import Path

    (tmp_path / "tg_late_ext.py").write_text(textwrap.dedent("""
        import torch
        lib = torch.library.Library("tg_late_ext", "DEF")
        lib.define("twice(Tensor x) -> Tensor")
        lib.impl("twice", lambda x: x * 2, "CompositeExplicitAutograd")
        lib.impl("twice", lambda x: torch.empty_like(x), "Meta")
    """), encoding="utf-8")
    capture = textwrap.dedent(f"""
        import sys
        {early_imports}
        import torch
        import tg_late_ext
        from torch_graph import capture_aten_graphs, export_aten_program

        def fn(x):
            return torch.ops.tg_late_ext.twice(x) + 1

        _, cap = capture_aten_graphs(fn, torch.randn(3), run_backward=False)
        export_aten_program(cap, sys.argv[1], include_test_harness=False, skip_weight_stubs=False)
    """)
    load = textwrap.dedent("""
        import importlib.util, sys
        spec = importlib.util.spec_from_file_location("late_aten", sys.argv[1])
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert "tg_late_ext" in sys.modules
        print("OK")
    """)
    unit = str(Path(__file__).resolve().parents[2] / "torchgraph")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(tmp_path), unit, env.get("PYTHONPATH")]))
    out = tmp_path / "late_aten.py"
    for code in (capture, load):
        proc = subprocess.run([sys.executable, "-c", code, str(out)], cwd=tmp_path, env=env,
                              capture_output=True, text=True, timeout=600)
        assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    assert "import tg_late_ext" in out.read_text(encoding="utf-8")

def _group(index, module_path):
    return types.SimpleNamespace(index=index, module_path=module_path)

def test_instance_labels_disambiguate_sibling_instances():
    from torch_graph.kbox_render import _instance_labels

    groups = [
        _group(0, "self.blocks.0.ln_1"),
        _group(1, "self.blocks.0.ln_2"),
    ]
    labels = _instance_labels(groups)
    assert len(set(labels)) == 2
    assert labels == ["blocks_0_ln_1", "blocks_0_ln_2"]

def test_instance_labels_numeric_suffix_for_identical_paths():
    from torch_graph.kbox_render import _instance_labels

    groups = [
        _group(0, "self.blocks.0.ln_1"),
        _group(1, "self.blocks.0.ln_1"),
        _group(2, "self.blocks.1.ln_1"),
    ]
    labels = _instance_labels(groups)
    assert len(set(labels)) == 3

def test_instance_labels_no_collision_passthrough():
    from torch_graph.kbox_render import _instance_labels, _instance_label

    groups = [_group(0, "self.blocks.0"), _group(1, "self.blocks.1")]
    labels = _instance_labels(groups)
    assert labels == [_instance_label(g) for g in groups]

