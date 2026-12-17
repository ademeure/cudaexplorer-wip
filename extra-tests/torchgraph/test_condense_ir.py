"""Tests for ``torch_graph.condense_ir``.

`condense_ir` is a pure JSON→JSON post-processor that turns a full
``capture_to_ir_json`` bundle into a minimal DAG view. The functions
under test (`condense_section`, `condense_ir_json`, `_extract_inputs`,
`_condense_source`) had no direct tests before this file.

Tests are CPU-only and torch-free.
"""

from __future__ import annotations

import pytest

from torch_graph.condense_ir import (
    _condense_source,
    _extract_inputs,
    condense_ir_json,
    condense_section,
)


def test_extract_inputs_finds_node_refs_in_args():
    node = {"args": [{"node": "x"}, {"node": "y"}, 5]}
    assert _extract_inputs(node) == ["x", "y"]


def test_extract_inputs_finds_node_refs_in_kwargs():
    node = {"args": [], "kwargs": {"a": {"node": "x"}, "b": 1}}
    assert _extract_inputs(node) == ["x"]


def test_extract_inputs_walks_nested_structures():
    node = {"args": [[{"node": "a"}, {"node": "b"}], {"foo": {"node": "c"}}]}
    assert _extract_inputs(node) == ["a", "b", "c"]


def test_extract_inputs_returns_empty_for_no_refs():
    assert _extract_inputs({"args": [1, 2, 3], "kwargs": {"a": "str"}}) == []


def test_extract_inputs_handles_missing_args_and_kwargs():
    """Nodes without args/kwargs keys (placeholders, output) shouldn't crash."""
    assert _extract_inputs({}) == []
    assert _extract_inputs({"name": "x"}) == []


def test_condense_source_empty_returns_none():
    assert _condense_source(None) is None
    assert _condense_source({}) is None


def test_condense_source_emits_file_line():
    src = {"file": "model.py", "line_number": 42}
    out = _condense_source(src)
    assert out == "model.py:42"


def _section_with_one_op():
    return {
        "placeholders": [
            {"name": "x", "fx_op": "placeholder",
             "args": [], "kwargs": {}, "meta": {"shape": [4, 8]}},
        ],
        "nodes": [
            {"name": "relu_1",
             "fx_op": "call_function",
             "target": "torch.relu",
             "args": [{"node": "x"}],
             "kwargs": {},
             "meta": {"shape": [4, 8]}},
        ],
    }


def test_condense_section_minimal_no_fold():
    nodes, fold_map = condense_section(_section_with_one_op())
    assert fold_map == {}
    assert len(nodes) == 2
    assert nodes[0]["op"] == "placeholder"
    assert nodes[0]["name"] == "x"
    assert nodes[1]["op"] == "torch.relu"
    assert nodes[1]["inputs"] == ["x"]


def test_condense_section_includes_shape_by_default():
    nodes, _ = condense_section(_section_with_one_op())
    assert nodes[0].get("shape") == [4, 8]
    assert nodes[1].get("shape") == [4, 8]


def test_condense_section_excludes_shape_when_disabled():
    nodes, _ = condense_section(_section_with_one_op(), include_shape=False)
    assert "shape" not in nodes[0]
    assert "shape" not in nodes[1]


def test_condense_section_strips_source_when_disabled():
    section = _section_with_one_op()
    section["nodes"][0]["source"] = {"file": "m.py", "line_number": 1,
                                     "module_path": "self.fc"}
    nodes_with, _ = condense_section(section, include_source=True,
                                     include_module_path=True)
    assert nodes_with[1].get("source") == "m.py:1"
    assert nodes_with[1].get("module_path") == "self.fc"

    nodes_without, _ = condense_section(
        section, include_source=False, include_module_path=False)
    assert "source" not in nodes_without[1]
    assert "module_path" not in nodes_without[1]


def test_condense_section_fold_preserves_surviving_source_lines():
    """Folding alias ops must not lose file:line on the surviving nodes.

    A collapsed group might drop source line numbers; this pins the actual
    behavior: folded nodes vanish whole
    (source included, by design), survivors keep their full ``file:line``.
    """
    section = {
        "placeholders": [
            {"name": "x", "fx_op": "placeholder", "args": [], "kwargs": {}},
        ],
        "nodes": [
            {"name": "view_1", "fx_op": "call_function",
             "target": "view.default",
             "args": [{"node": "x"}], "kwargs": {},
             "source": {"file": "m.py", "line_number": 7}},
            {"name": "relu_1", "fx_op": "call_function",
             "target": "relu.default",
             "args": [{"node": "view_1"}], "kwargs": {},
             "source": {"file": "m.py", "line_number": 8}},
        ],
    }
    nodes, fold_map = condense_section(section, fold=True)
    assert fold_map == {"view_1": ["x"]}
    names = [n["name"] for n in nodes]
    assert "view_1" not in names
    relu = next(n for n in nodes if n["name"] == "relu_1")
    assert relu["inputs"] == ["x"]
    assert relu["source"] == "m.py:8"


def test_condense_section_fold_diamond_no_dangling_refs():
    section = {
        "placeholders": [
            {"name": "x", "fx_op": "placeholder", "args": [], "kwargs": {}},
        ],
        "nodes": [
            {"name": "c", "fx_op": "call_function",
             "target": "view.default",
             "args": [{"node": "x"}], "kwargs": {}},
            # Foldable consuming the same foldable twice.
            {"name": "d", "fx_op": "call_function",
             "target": "slice.Tensor",
             "args": [{"node": "c"}, {"node": "c"}], "kwargs": {}},
            {"name": "m", "fx_op": "call_function",
             "target": "mul.Tensor",
             "args": [{"node": "d"}], "kwargs": {}},
        ],
    }
    nodes, fold_map = condense_section(section, fold=True)
    surviving = {n["name"] for n in nodes}
    assert "c" not in surviving and "d" not in surviving
    # No surviving node and no fold_map value may reference a removed node.
    for n in nodes:
        for inp in n.get("inputs", []):
            assert inp in surviving, f"dangling ref {inp!r}"
    for sources in fold_map.values():
        for s in sources:
            assert s not in fold_map, f"fold_map source {s!r} is itself folded"
    m = next(n for n in nodes if n["name"] == "m")
    assert m["inputs"] == ["x"]


def test_condense_ir_json_emits_schema_field():
    out = condense_ir_json({})
    assert out.get("schema") == "torch_graph.condensed_ir/v1"


def test_condense_ir_json_processes_each_present_section():
    bundle = {
        "forward": _section_with_one_op(),
        "backward": _section_with_one_op(),
        # 'optimizer' intentionally missing
    }
    out = condense_ir_json(bundle)
    assert "forward" in out and len(out["forward"]) == 2
    assert "backward" in out and len(out["backward"]) == 2
    assert "optimizer" not in out


def test_condense_ir_json_skips_missing_sections():
    """Empty bundle should produce just the schema field."""
    out = condense_ir_json({})
    assert list(out.keys()) == ["schema"]


def test_condense_ir_json_fold_preserves_fragment_qualified_refs():
    bundle = {
        "forward": {
            "placeholders": [
                {"name": "x", "fx_op": "placeholder", "args": [], "kwargs": {}},
            ],
            "nodes": [
                {"name": "fw", "fx_op": "call_function",
                 "target": "relu.default",
                 "args": [{"node": "x"}], "kwargs": {},
                 "backward_users": [
                     {"fragment": 0, "name": "bw_view"},
                     "bw_view",
                 ]},
            ],
        },
        "backward": {
            "placeholders": [
                {"name": "bw_src", "fx_op": "placeholder",
                 "args": [], "kwargs": {}},
            ],
            "nodes": [
                {"name": "bw_view", "fx_op": "call_function",
                 "target": "view.default",
                 "args": [{"node": "bw_src"}], "kwargs": {}},
            ],
        },
    }
    out = condense_ir_json(bundle, fold=True)
    fw = next(n for n in out["forward"] if n["name"] == "fw")
    assert fw["backward_users"] == [
        {"fragment": 0, "name": "bw_view"},
        "bw_src",
    ]



def test_condensed_scalar_shape_is_distinct_from_unknown():
    section = {"nodes": [{"name": "scalar", "target": "sum.default", "meta": {"shape": []}},
                         {"name": "unknown", "target": "custom.default", "meta": {}}]}
    nodes, _ = condense_section(section)
    assert nodes[0]["shape"] == []
    assert "shape" not in nodes[1]
