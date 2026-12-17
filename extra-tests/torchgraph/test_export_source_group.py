"""Source annotations prefer module grouping and direct source-function lookup."""
from types import SimpleNamespace

import pytest

from torch_graph._export_naming import _group_key, _lookup_source_trace
from torch_graph.export import SourceTrace


@pytest.mark.parametrize("meta,expected", [
    ({"nn_module_stack": {"self": ("encoder.layers.0.attn", object)},
      "source_fn_stack": [("forward",)]}, "encoder.layers.0.attn"),
    ({"source_fn_stack": [("forward",)]}, "::forward"),
    ({}, ""),
    ({"nn_module_stack": {}, "source_fn_stack": [("forward",)]}, "::forward"),
    ({"nn_module_stack": {"self": ("layers.0", object)},
      "source_fn_stack": [("forward_a",)]}, "layers.0"),
    ({"nn_module_stack": {"self": ("layers.0", object)},
      "source_fn_stack": [("forward_b",)]}, "layers.0"),
])
def test_group_key(meta, expected):
    # :: prevents source functions colliding with module names; module wins.
    assert _group_key(SimpleNamespace(meta=meta)) == expected


@pytest.mark.parametrize("module_path,source_fn,map_kind,expected", [
    ("x", "f", "none", None),
    ("x", "f", "empty", None),
    ("any.path", "forward", "direct", "source"),
    ("L['self'].encoder.layers.0", "", "encoder", "module"),
    ("L['self'].attn", "", "attn", "attention"),
    ("encoder.layers", "forward", "other", None),
    ("encoder.layers", "", "blank", None),
    ("encoder.layers.0", "forward", "both", "source"),
    ("", "", "blank", None),
])
def test_lookup_source_trace(module_path, source_fn, map_kind, expected):
    traces = {
        "source": SourceTrace("", 0, "", "forward", "", ""),
        "module": SourceTrace("", 0, "", "", "encoder.layers", ""),
        "attention": SourceTrace("", 0, "", "", "attn", ""),
        "other": SourceTrace("", 0, "", "other_fn", "other", ""),
        "blank": SourceTrace("", 0, "", "x", "", ""),
    }
    maps = {
        "none": None,
        "empty": {},
        "direct": {"forward": traces["source"]},
        "encoder": {"x": traces["module"]},
        "attn": {"other": traces["attention"]},
        "other": {"other_fn": traces["other"]},
        "blank": {"x": traces["blank"]},
        "both": {"forward": traces["source"], "mod": traces["module"]},
    }
    # Empty value paths must not match everything; direct lookup wins over scan.
    result = _lookup_source_trace(module_path, source_fn, maps[map_kind])
    assert result is (traces[expected] if expected is not None else None)
