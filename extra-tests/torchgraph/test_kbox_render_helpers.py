#!/usr/bin/env python3
"""Hermetic tests for kbox_render's helpers: stride/tensor-line display,
the captured-layout guard, name resolution in namespaced dumps, and unique
group detection over op records.

The regex helpers these replaced (kbox_gen's replay-text parsers) are gone:
the renderer prints from records and parses no Python text.
"""
from __future__ import annotations

import pytest

from tg_opdump import Group, Op


@pytest.fixture
def kg():
    from torch_graph import kbox_render as _kr
    return _kr


def test_bare_nonfinite_detection_for_generated_replay_import(kg):
    assert kg._needs_nonfinite("masked_fill(x, -inf)")
    assert kg._needs_nonfinite("nan_to_num(x, nan)")
    assert not kg._needs_nonfinite("masked_fill(x, float('-infinity'))")
    assert not kg._needs_nonfinite("torch.ops.aten.nan_to_num.default(x)")
    assert kg._needs_math("math.sqrt(x)") and not kg._needs_math("mathx.y")


class _Keys:
    """A _Source stand-in with only the resolver's inputs."""

    def __init__(self, keys, prefixes):
        self.keys, self.prefixes = set(keys), prefixes


def _resolve(kg, keys, prefixes, name, section=None):
    return kg._Source.resolve(_Keys(keys, prefixes), name, section)


def test_resolve_sectionless_prefix_hostility_is_ambiguous(kg):
    # ``bw__x`` can mean a raw logical name or backward storage for ``x``.
    p = {"forward": "fw__", "backward": "bw__"}
    assert _resolve(kg, {"bw__x", "fw__bw__x"}, p, "bw__x") is None
    assert _resolve(kg, {"bw__x", "fw__bw__x"}, p, "bw__x",
                    "forward") == "fw__bw__x"


def test_resolve_declared_new_and_legacy_schemas(kg):
    p = {"forward": "fw__", "backward": "bw__"}
    keys = {"bw__x", "fw__bw__x"}
    assert _resolve(kg, keys, p, "bw__x") is None
    assert _resolve(kg, keys, p, "bw__x", "forward") == "fw__bw__x"
    assert _resolve(kg, keys, p, "bw__x", "backward") is None
    legacy = {"bw__x", "x"}
    assert _resolve(kg, legacy, {}, "bw__x", "forward") == "bw__x"
    assert _resolve(kg, legacy, {}, "x", "backward") == "x"


@pytest.mark.parametrize("meta,fragment,suffix", [
    ({"strides": [512, 32, 1], "is_contiguous": True}, "strides=(512,32,1)", "C"),
    ({"strides": [1, 512], "is_contiguous": False}, "strides=(1,512)", "NC"),
    ({}, "", ""),
    ({"strides": []}, "", ""),
    ({"strides": [1]}, "strides=(1)", "C"),
    ({"strides": [1], "is_contiguous": True}, "(1)", "C"),
])
def test_format_stride(kg, meta, fragment, suffix):
    result = kg._format_stride(meta)
    if not fragment:
        assert result == ""
    else:
        assert fragment in result
        assert result.endswith(suffix)
        # Display syntax uses (1), not Python's singleton-tuple comma.
        assert "(1,)" not in result


def test_format_tensor_line_basic(kg):
    """Standard output with name, dtype, shape, and optional
    stride/size info."""
    meta = {"shape": [2, 3, 4], "dtype": "float32", "bytes": 96}
    line = kg._format_tensor_line("my_tensor", meta)
    assert "my_tensor" in line
    assert "float32" in line
    assert "2x3x4" in line


def test_format_tensor_line_scalar_shape(kg):
    """Empty shape → 'scalar' label."""
    meta = {"shape": [], "dtype": "float32", "bytes": 4}
    line = kg._format_tensor_line("s", meta)
    assert "scalar" in line


def test_format_tensor_line_long_name_not_truncated_beyond_limit(kg):
    """A name longer than max_name still renders; max_name is an
    alignment hint, not a hard cap (pin current behaviour)."""
    meta = {"shape": [1], "dtype": "float32", "bytes": 4}
    long_name = "x" * 40
    line = kg._format_tensor_line(long_name, meta, max_name=10)
    assert long_name in line


# The H5 round trip contiguifies everything, so the guard must fire on the
# CAPTURED layout attrs (op_dump's strides/is_contiguous), not the loaded
# tensor.

@pytest.mark.parametrize("shape,strides,contiguous,expected", [
    ([2, 3], [1, 2], False, (1, 2)),
    ([2, 3], [3, 1], True, None),
    ([2, 3], [0, 1], False, (0, 1)),
])
def test_serializable_guard_captured_layout(kg, shape, strides, contiguous, expected):
    import torch
    tensor = torch.zeros(2, 3)
    assert tensor.is_contiguous()
    assert kg._captured_layout("x", tensor, "some_key", captured={
        "is_contiguous": contiguous, "shape": shape, "strides": strides}) == expected


@pytest.mark.parametrize("tensor_kind,expected", [
    ("contiguous", None),
    ("transposed", (1, 4)),
    ("broadcast", (0, 1)),
])
def test_serializable_guard_live_layout(kg, tensor_kind, expected):
    import torch
    tensors = {"contiguous": torch.zeros(2, 3), "transposed": torch.zeros(4, 4).t(),
               "broadcast": torch.zeros(3).expand(2, 3)}
    assert kg._captured_layout("x", tensors[tensor_kind], "some_key") == expected


@pytest.mark.parametrize("shape,strides,message", [
    ([2, 3], [-1, 2], "Cannot serialize"),
    ([3, 2], [1, 3], r"captured shape=\[3, 2\]"),
    ([2, 3], [1, 1], "cannot be reconstructed safely"),
    ([2, 3], [10**12, 1], "cannot be reconstructed safely"),
    ([2, 3], [4.9, 1.0], "cannot be reconstructed safely"),
])
def test_serializable_guard_refuses_invalid_layout(kg, shape, strides, message):
    import torch
    with pytest.raises(ValueError, match=message):
        kg._captured_layout("x", torch.zeros(2, 3), "some_key", captured={
            "is_contiguous": False, "shape": shape, "strides": strides})


# Group.index restarts per section; rendering consumes the matched set by
# list POSITION. A which="both" dump (forward + backward) made positions and
# indices diverge.

def _op(out, call, arg):
    return Op(name=out, call=f"torch.ops.aten.{call}.Tensor",
              args=({"ref": arg}, {"ref": arg}), outputs=(out,))


def _mk_group(marker, index, section, *ops, module_type="",
              source_file="f.py", source_line=1):
    return Group(name=f"g{marker}", ops=tuple(ops), section=section,
                 strategy="line", index=index, module_type=module_type,
                 source_file=source_file, source_line=source_line)


def test_detect_unique_groups_returns_positions_not_indices(kg):
    groups = [
        _mk_group(0, 7, "forward", _op("y_1", "add", "x_1")),   # pos 0, idx 7
        _mk_group(1, 0, "backward", _op("z_1", "mul", "x_1")),  # pos 1, idx 0
        _mk_group(2, 9, "backward", _op("y_1", "add", "x_1")),  # pos 2, idx 9
    ]
    _unique, matched = kg.detect_unique_groups(groups)
    # The duplicated pair sits at POSITIONS {0, 2}. Read as Group.index
    # values {7, 9}, the caller would skip or duplicate scripts.
    assert matched == {0, 2}


def test_detect_unique_groups_names_distinguish_forward_and_backward(kg):
    kw = dict(module_type="Linear", source_file="model.py", source_line=22)
    groups = [
        _mk_group(0, 0, "forward", _op("y_1", "add", "x_1"), **kw),
        _mk_group(1, 1, "forward", _op("y_2", "add", "x_2"), **kw),
        _mk_group(2, 0, "backward", _op("y_3", "mul", "x_3"), **kw),
        _mk_group(3, 1, "backward", _op("y_4", "mul", "x_4"), **kw),
    ]
    unique, _matched = kg.detect_unique_groups(groups)
    names = [u.fn_name for u in unique]
    assert len(names) == len(set(names)) == 2
    assert any("_forward_" in name for name in names)
    assert any("_backward_" in name for name in names)


def test_detect_unique_groups_keeps_unique_base_name(kg):
    groups = [
        _mk_group(0, 0, "forward", _op("y_1", "add", "x_1"),
                  module_type="Linear"),
        _mk_group(1, 1, "forward", _op("y_2", "add", "x_2"),
                  module_type="Linear"),
    ]
    unique, _matched = kg.detect_unique_groups(groups)
    assert [u.fn_name for u in unique] == ["linear"]


def test_detect_unique_groups_names_distinguish_same_line_same_section(kg):
    kw = dict(module_type="Linear", source_file="model.py", source_line=22)
    groups = []
    for op_index, op in enumerate(("add", "mul", "sub")):
        for instance in range(2):
            m = op_index * 2 + instance
            groups.append(_mk_group(m, m, "forward",
                                    _op(f"y_{m}", op, f"x_{m}"), **kw))
    unique, _matched = kg.detect_unique_groups(groups)
    names = [u.fn_name for u in unique]
    assert len(names) == len(set(names)) == 3
    rev, _matched = kg.detect_unique_groups(list(reversed(groups)))
    assert {u.signature: u.fn_name for u in rev} == \
        {u.signature: u.fn_name for u in unique}


def test_render_consumes_matched_positions_not_indices(kg, monkeypatch,
                                                       tmp_path):
    """render('unique') skips exactly the groups detect_unique_groups
    matched (by POSITION), even when a matched position collides with an
    unmatched group's Group.index."""
    import tg_opdump

    groups = [
        _mk_group(0, 7, "forward", _op("y_1", "add", "x_1")),
        _mk_group(1, 0, "backward", _op("z_1", "mul", "x_1")),
        _mk_group(2, 9, "backward", _op("y_1", "add", "x_1")),
    ]
    monkeypatch.setattr(kg, "list_groups", lambda *a, **k: groups)
    monkeypatch.setattr(kg, "_Source", lambda d: None)
    standalone = []
    monkeypatch.setattr(kg, "_render_group",
                        lambda src, g, path, validate: standalone.append(g.name))
    monkeypatch.setattr(kg, "_render_unique", lambda *a, **k: None)
    kg.render(tg_opdump.Dump("fake.h5", None, 2), "unique", out=str(tmp_path))
    # Only the unmatched group (position 1) renders standalone: no skips,
    # and no duplicates from reading positions as indices.
    assert standalone == ["g1"]
