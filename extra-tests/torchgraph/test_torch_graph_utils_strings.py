import pytest
from torch_graph._utils import clean_self_path, parse_stack_trace, short_name


@pytest.mark.parametrize(("path", "keep", "expected"), [
    ("L['self'].transformer", True, "self.transformer"),
    ("L['self'].transformer.h.0", True, "self.transformer.h.0"),
    ("L['self']", True, "self"),
    ("L['self']._modules['layers']._modules['0']", True, "self.layers.0"),
    ("L['fn'].weight", True, "fn.weight"),
    ("self.foo.bar", True, "self.foo.bar"),
    ("L['self']._modules['a']._modules['b']", True, "self.a.b"),
    ("L['self'].transformer", False, "transformer"),
    ("L['self']", False, ""),
    ("L['self']._modules['layers']._modules['0']", False, "layers.0"),
])
def test_clean_path(path, keep, expected):
    assert clean_self_path(path, keep_self=keep) == expected


@pytest.mark.parametrize(("name", "expected"), [
    ("primals_5", "p5"), ("primals_0", "p0"),
    ("tangents_3", "d3"), ("tangents_42", "d42"),
    ("primals_10", "p10"), ("tangents_999", "d999"),
    ("arg0", "arg0"), ("some_internal_var", "some_internal_var"),
    ("primalsX", "primalsX"), ("", ""),
    ("primal_1", "primal_1"), ("tangent_1", "tangent_1"),
])
def test_short_name(name, expected):
    assert short_name(name) == expected


@pytest.mark.parametrize("carets", ["", "\n    ^^^^^^^^^^", "\n        ~~~~^^^~~~~"])
def test_a_caret_line_is_not_the_code(carets):
    """torch 2.14 keeps Python 3.11's caret line under the code in a node's stack_trace, and the
    parser took it as the code, so backward ops lost their source lines."""
    trace = '  File "/w/model.py", line 12, in forward\n    ha = self.a(x)' + carets
    assert parse_stack_trace(trace) == ("/w/model.py", 12, "ha = self.a(x)", "forward")
