import pytest
from torch_graph.uniquify import (
    _normalize_template_key, _extract_instance_idx, _instance_disambiguator,
)


# Template grouping uses the rightmost index; instance identity uses the first.
@pytest.mark.parametrize(("path", "template", "instance"), [
    ("self.layers.0", "self.layers.*", "0"),
    ("self.layers.0.attn", "self.layers.*.attn", "0"),
    ("self.0.1.2", "self.0.1.*", "0"),
    ("layers.0.0.weight", "layers.0.*.weight", "0"),
    ("self.attn.weight", "self.attn.weight", None),
    ("", "", None),
    ("self.layer0.attn", "self.layer0.attn", None),
    ("0", "*", "0"),
    ("layers.1.2.3", "layers.1.2.*", "1"),
    ("self.layers.42", "self.layers.*", "42"),
    ("self.layer0", "self.layer0", None),
    ("layers.0.1.attn", "layers.0.*.attn", "0"),
])
def test_template_and_instance(path, template, instance):
    assert _normalize_template_key(path) == template
    assert _extract_instance_idx(path) == instance


# Disambiguation takes the top stack entry and strips only a literal self. prefix.
@pytest.mark.parametrize(("paths", "expected"), [
    ([], ""), (["self.layers.0"], "layers.0"),
    (["layers.0"], "layers.0"),
    (["self.layers.0", "self.layers.0.attn"], "layers.0"),
    (["self_wrapper.x"], "self_wrapper.x"),
])
def test_disambiguator(paths, expected):
    assert _instance_disambiguator([{"path": path} for path in paths]) == expected
