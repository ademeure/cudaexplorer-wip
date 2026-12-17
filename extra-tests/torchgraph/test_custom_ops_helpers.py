import pytest
from torch_graph.custom_ops import BUILTIN_OP_NAMESPACES, _detect_new_namespaces


def test_builtin_namespaces_are_immutable():
    assert isinstance(BUILTIN_OP_NAMESPACES, frozenset)
    assert {"aten", "prim", "prims", "inductor", "_inductor_test",
            "c10d_functional", "_c10d_functional", "quantized", "_quantized"} <= BUILTIN_OP_NAMESPACES
    assert not {"my_custom_kernel", "flash_attention"} & BUILTIN_OP_NAMESPACES


# Registration reports only newly added, nonbuiltin, separator-qualified namespaces.
@pytest.mark.parametrize(("before", "after", "expected"), [
    ({"aten::add", "aten::mul"}, {"aten::add", "aten::mul"}, set()),
    (set(), {"aten::new_op"}, set()),
    (set(), {"mycustom::my_op"}, {"mycustom"}),
    ({"aten::add"}, {"aten::add", "ns_a::op1", "ns_b::op2"}, {"ns_a", "ns_b"}),
    (set(), {"ns_a::op1", "ns_a::op2", "ns_a::op3"}, {"ns_a"}),
    (set(), {"no_separator", "ns::op"}, {"ns"}),
    (set(), {"aten::new_aten_op", "prims::fresh_prim", "inductor::internal", "user_ns::user_op"}, {"user_ns"}),
    ({"preexisting_ns::op"}, {"preexisting_ns::op", "new_ns::new_op"}, {"new_ns"}),
    ({"removed_ns::op", "ns::x"}, {"ns::x"}, set()),
])
def test_namespace_diff(before, after, expected):
    assert _detect_new_namespaces(before, after) == expected
