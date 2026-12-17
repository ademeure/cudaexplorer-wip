"""Unit tests for internal_ir helpers added in the OpOverload/HOP serialization fix."""

from __future__ import annotations

import ast

import pytest
import torch
import torch.nn as nn
from torch.fx import symbolic_trace

from torch_graph.internal_ir import (
    _callable_to_str_exact,
    _graphmodule_to_python,
    _is_torch_callable,
    ir_value_to_python,
    value_to_ir,
)

@pytest.mark.parametrize("op,expected", [
    (torch.ops.aten.mm.default, "aten.mm.default"),
    (torch.ops.aten.add.Tensor, "aten.add.Tensor"),
    (torch.ops.aten.add.Scalar, "aten.add.Scalar"),
    (torch.ops.aten.mm, "aten.mm.default"),
])
def test_callable_to_str_exact(op, expected):
    # .default must resolve to an OpOverload rather than an OverloadPacket.
    text = _callable_to_str_exact(op)
    assert text == expected
    result = eval(text, {"aten": torch.ops.aten})
    assert isinstance(result, torch._ops.OpOverload)
    assert result is (torch.ops.aten.mm.default if op is torch.ops.aten.mm else op)

def test_higher_order_op_fallback():
    hop = torch.ops.higher_order.auto_functionalized_v2
    assert eval(_callable_to_str_exact(hop)) is hop

@pytest.mark.parametrize("op", [
    torch.ops.aten.mm.default,
    torch.ops.higher_order.auto_functionalized_v2,
])
def test_value_to_ir_callable_roundtrip(op):
    ir = value_to_ir(op)
    assert ir["kind"] == "torch_callable"
    text = ir_value_to_python(ir)
    ast.parse(text, mode="eval")
    assert eval(text, {"aten": torch.ops.aten, "torch": torch}) is op

def test_non_torch_value_uses_python_repr():
    ir = value_to_ir(42)
    assert ir["kind"] == "int"
    assert ir_value_to_python(ir) == "42"

@pytest.mark.parametrize("value,expected", [
    (torch.ops.aten.mm.default, True),
    (torch.ops.aten.mm, True),
    (torch.ops.higher_order.auto_functionalized_v2, True),
    (torch.randn(3), False),
    (42, False),
])
def test_is_torch_callable(value, expected):
    assert bool(_is_torch_callable(value)) is expected

class _AddOneMod(nn.Module):
    def forward(self, x):
        return x + 1.0

class _MulTwoMod(nn.Module):
    def forward(self, x):
        return x * 2.0

class _ScoreModStyle(nn.Module):
    """Simulates a flex_attention score_mod: pure function of a few inputs."""
    def forward(self, score, b, h, q_idx, kv_idx):
        return score * 2.0

class _IdentityMod(nn.Module):
    def forward(self, x):
        return x

@pytest.mark.parametrize("model,name,args,expected", [
    (_AddOneMod(), "add_one_fn", (torch.tensor([1.0, 2.0, 3.0]),),
     torch.tensor([2.0, 3.0, 4.0])),
    (_MulTwoMod(), "mul_two", (torch.tensor([1.0, 2.0, 3.0]),),
     torch.tensor([2.0, 4.0, 6.0])),
    (_ScoreModStyle(), "score_mod", (torch.tensor(1.0), torch.tensor(0),
     torch.tensor(0), torch.tensor(0), torch.tensor(0)), torch.tensor(2.0)),
    (_IdentityMod(), "identity", (torch.tensor([1.0, 2.0]),),
     torch.tensor([1.0, 2.0])),
])
def test_graphmodule_to_python(model, name, args, expected):
    import operator
    code = _graphmodule_to_python(symbolic_trace(model), name)
    ast.parse(code)
    assert code.startswith(f"def {name}(")
    assert "return" in code
    namespace = {"torch": torch, "operator": operator}
    exec(code, namespace)
    result = namespace[name](*args)
    if name == "identity":
        assert torch.equal(result, expected)
    else:
        assert torch.allclose(result, expected)

class _WithBuffer(nn.Module):
    def __init__(self, values):
        super().__init__()
        self.register_buffer("scale", torch.tensor(values))

    def forward(self, x):
        return x * self.scale

class TestGraphmoduleGetAttr:
    """Cover the risky get_attr paths.

    symbolic_trace usually turns Parameters into get_attr nodes, so a tiny
    module with a buffer or parameter is enough to exercise the tensor-
    constant branch.  For the unresolved branch we manually construct a
    get_attr node pointing to a nonexistent target.
    """

    def test_tensor_constant_get_attr_inlines_as_constructor(self):
        gm = symbolic_trace(_WithBuffer([3.0, 4.0]))
        code = _graphmodule_to_python(gm, "with_buffer")
        ast.parse(code)
    # The buffer values must be inlined, so the function runs with no state.
        import operator as _operator
        ns: dict = {"torch": torch, "operator": _operator}
        exec(code, ns)
        f = ns["with_buffer"]
        result = f(torch.tensor([1.0, 1.0]))
        assert torch.allclose(result, torch.tensor([3.0, 4.0]))

    def test_unresolved_get_attr_raises_at_runtime(self):
    # Rewrite a real GraphModule's get_attr target to something that does not
    # exist. The serializer must raise loudly or emit a RuntimeError stub.
    # It must NOT silently emit `name = None`.
        gm = symbolic_trace(_WithBuffer([2.0]))
    # Point the get_attr node at a missing attribute: a corrupted graph.
        for node in gm.graph.nodes:
            if node.op == "get_attr":
                node.target = "does_not_exist"
                break
        gm.recompile()

        code = _graphmodule_to_python(gm, "with_bad_attr")
        ast.parse(code)
    # Fail loudly (raise / RuntimeError) or inline an explained None fallback.
        assert "RuntimeError" in code or "raise " in code, (
            f"Expected loud failure for unresolved get_attr, got:\n{code}"
        )

    def test_scalar_constant_get_attr_serialized(self):
    # A module-level int read as get_attr goes through value_to_ir, not dropped.
        import torch.fx as fx

        graph = fx.Graph()
        x = graph.placeholder("x")
        k = graph.get_attr("k_scalar")
        out = graph.call_function(torch.add, (x, k))
        graph.output(out)

        class WithScalar(nn.Module):
            def __init__(self):
                super().__init__()
                self.k_scalar = 5  # int attribute, not a tensor

        gm = fx.GraphModule(WithScalar(), graph)
    # Resolving `5` through the val path may fail. What matters is that the
    # code holds an integer literal or raises: never a silent `None`.
        code = _graphmodule_to_python(gm, "with_scalar")
        ast.parse(code)
        lines = [ln.strip() for ln in code.split("\n")]
        has_none_assign = any(
            ln.startswith("k_scalar = None") and "RuntimeError" not in ln
            for ln in lines
        )
        assert not has_none_assign, f"Silent None emission detected:\n{code}"
