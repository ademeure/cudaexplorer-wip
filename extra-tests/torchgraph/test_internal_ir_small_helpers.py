from types import SimpleNamespace
import pytest
import torch
from torch_graph.internal_ir import target_to_str, tensor_meta, placeholder_annotation


class Named:
    def name(self):
        return "aten.my_op"


class Plain:
    def __str__(self):
        return "plain_repr"


class Raising(Plain):
    def __str__(self):
        return "RaisingName-fallback"

    def name(self):
        raise RuntimeError("unregistered op")


@pytest.mark.parametrize(("target", "expected"), [
    (torch.add, "add"), (Named(), "aten.my_op"),
    (Raising(), "RaisingName-fallback"), (Plain(), "plain_repr"),
    ("already_a_string", "already_a_string"),
])
def test_target_name(target, expected):
    assert target_to_str(target) == expected


@pytest.mark.parametrize("value", [42, None, [1, 2, 3], "string"])
def test_non_tensor_facts(value):
    assert tensor_meta(value) is None
    assert placeholder_annotation(SimpleNamespace(meta={"val": value})) == ""


@pytest.mark.parametrize(("shape", "dtype", "annotation"), [
    ((4, 8), torch.float32, "float32[4, 8]"),
    ((), torch.float32, "float32[]"),
    ((1,), torch.float32, "float32[1]"),
    ((2, 3), torch.float32, "float32[2, 3]"),
    ((4,), torch.float32, "float32[4]"),
    ((16,), torch.bfloat16, "bfloat16[16]"),
    ((32,), torch.int64, "int64[32]"),
    ((2, 4, 8), torch.float32, "float32[2, 4, 8]"),
])
def test_tensor_facts(shape, dtype, annotation):
    value = torch.zeros(shape, dtype=dtype)
    assert tensor_meta(value) == {"shape": list(shape), "dtype": str(dtype), "device": "cpu"}
    assert placeholder_annotation(SimpleNamespace(meta={"val": value})) == annotation
