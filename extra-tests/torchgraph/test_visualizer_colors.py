import pytest
from torch_graph.visualizer import _semantic_op_color


# Order is routing: mm_view belongs to matmul before the shape category.
@pytest.mark.parametrize(("ops", "color"), [
    (["aten::mm.default", "aten::linear", "aten::matmul", "aten::bmm.default"], "#FF6B6B"),
    (["aten::relu", "aten::gelu", "aten::sigmoid", "aten::silu"], "#9ECE6A"),
    (["aten::layer_norm", "aten::batch_norm", "aten::group_norm"], "#E0AF68"),
    (["aten::add.Tensor", "aten::mul.Tensor", "aten::where.self"], "#BB9AF7"),
    (["aten::softmax", "aten::dropout", "aten::scaled_dot_product_attention"], "#F7768E"),
    (["aten::embedding"], "#43D9AD"),
    (["aten::sum.dim_IntList", "aten::mean", "aten::amax"], "#FF9E64"),
    (["aten::view", "aten::reshape", "aten::permute", "operator.getitem"], "#636DA6"),
    (["aten::something_brand_new_op_xyz", "not_a_real_op"], "#8B8B8B"),
    (["aten::RELU"], "#9ECE6A"),
    (["ATEN::MM", "aten::bmm", "mm_view"], "#FF6B6B"),
])
def test_color(ops, color):
    for op in ops:
        assert _semantic_op_color(op) == color, op

