"""Target-kernel overlay: an optional, MANUAL, overlapping op grouping.

Module and line groups partition the graph; target kernels do not — one op
may belong to several kernels. The viewer gets the mapping as node names and
resolves them per graph, so an unknown name is ignored, not an error.
"""
import json
import re

import pytest
import torch
import torch.nn as nn
from torch.fx import symbolic_trace

from torch_graph.visualizer import GraphVisualizer, _normalize_target_kernels


class TinyModel(nn.Module):
    def forward(self, x):
        a = torch.relu(x)
        b = torch.sigmoid(a)
        return a + b


def _viz():
    return GraphVisualizer(symbolic_trace(TinyModel()))


def _embedded_mapping(html):
    """Read back the TARGET_KERNELS literal the page embeds."""
    match = re.search(r"const TARGET_KERNELS = (.*?);\n", html)
    assert match, "TARGET_KERNELS is not embedded"
    return json.loads(match.group(1))


def test_html_embeds_mapping_and_selector_markup():
    html = _viz().to_html(target_kernels={
        "kernel_a": ["relu", "add"],
        "kernel_b": ["sigmoid", "add"],
    })

    assert _embedded_mapping(html) == {
        "kernel_a": ["relu", "add"],
        "kernel_b": ["sigmoid", "add"],
    }
    # selector markup + the handlers that drive it
    assert '<div id="target-kernels"></div>' in html
    assert "function toggleTargetKernel(" in html
    assert "function clearTargetKernels(" in html
    assert "Target kernels" in html
    # membership drives dimming and the shared-op ring
    assert "targetUnion" in html
    assert "targetOverlap" in html


def test_absent_argument_changes_nothing_but_the_null_constant():
    viz = _viz()
    plain = viz.to_html()
    with_arg = viz.to_html(target_kernels={"kernel_a": ["relu"]})

    assert "const TARGET_KERNELS = null;" in plain
    assert 'id="target-kernels"' not in plain
    assert "kernel_a" not in plain

    # the only differences are the data constant and the selector container
    stripped = with_arg.replace(
        '    <div id="target-kernels"></div>\n', "")
    stripped = re.sub(r"const TARGET_KERNELS = .*?;\n",
                      "const TARGET_KERNELS = null;\n", stripped)
    assert stripped == plain


def test_empty_mapping_is_treated_as_absent():
    html = _viz().to_html(target_kernels={})
    assert "const TARGET_KERNELS = null;" in html
    assert 'id="target-kernels"' not in html


def test_unknown_node_names_are_kept_but_warned_about(caplog):
    with caplog.at_level("WARNING", logger="torch_graph.visualizer"):
        html = _viz().to_html(target_kernels={"kernel_a": ["relu", "ghost"]})

    # the page keeps the raw mapping; the viewer ignores names it cannot resolve
    assert _embedded_mapping(html) == {"kernel_a": ["relu", "ghost"]}
    assert any("target-kernel node name" in rec.message
               for rec in caplog.records)


def test_save_html_forwards_target_kernels(tmp_path):
    out = tmp_path / "graph.html"
    path = _viz().save_html(str(out), target_kernels={"kernel_a": ["relu"]})

    assert path == out
    html = out.read_text()
    assert _embedded_mapping(html) == {"kernel_a": ["relu"]}
    assert '<div id="target-kernels"></div>' in html


def test_overlapping_kernels_are_kept_verbatim():
    """Overlap is the point: 'add' belongs to both kernels."""
    mapping = {"kernel_a": ["relu", "add"], "kernel_b": ["add"]}
    embedded = _embedded_mapping(_viz().to_html(target_kernels=mapping))
    assert embedded["kernel_a"].count("add") == 1
    assert embedded["kernel_b"] == ["add"]


def test_normalize_rejects_bad_shapes():
    with pytest.raises(TypeError):
        _normalize_target_kernels(["kernel_a"])
    with pytest.raises(TypeError):
        _normalize_target_kernels({"kernel_a": "relu"})
    assert _normalize_target_kernels({"kernel_a": ("relu",)}) == {
        "kernel_a": ["relu"]}
