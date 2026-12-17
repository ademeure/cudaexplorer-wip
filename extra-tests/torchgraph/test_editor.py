"""Tests for ``torch_graph.editor.GraphEditor``.

GraphEditor is the documented public API for mutable FX-graph edits with
undo. Per ``docs/SPEC_TORCH_GRAPH.md`` it is a Stable /
Experimental surface, and this file is its direct test.

These tests exercise the editor on simple FX graphs constructed via
``GraphCapture`` so the test surface stays close to how real users will
hit the editor (after ``capture_aten_graphs``). They are pure-CPU,
device-agnostic, and avoid any aten/CUDA dependencies — every operation
under test is a Python-callable that doesn't dispatch to a CUDA kernel.

The ``add_logging`` test deliberately documents a known bug
(``editor.add_logging`` produces a dead node) — it asserts the *current broken
behaviour* and is marked ``xfail(strict=True)`` so the day someone
fixes the bug, the test fires and we update it.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from torch_graph.capture import GraphCapture
from torch_graph.editor import GraphEditor


@pytest.fixture(autouse=True)
def _reset_dynamo():
    """Each test gets a clean dynamo state — torch.compile uses a global
    cache keyed on backend identity, and our backend changes per test.

    Also unpatches torch_graph.auto_install if a sibling test file
    (notably tests/test_auto_install.py) left it patched. The editor
    tests use ``torch.compile(..., backend=capture.backend)`` directly
    and need the unpatched torch.compile to dispatch to that backend
    instead of auto_install's cache-or-capture path.
    """
    try:
        import torch_graph.auto_install as _ai
        _ai.unpatch()
        _ai._installed.clear()
    except Exception:
        pass
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _capture(model: nn.Module, *args) -> tuple:
    """Run the model under GraphCapture and return its first captured graph.

    Returns (CapturedGraph, list_of_inputs, ref_output).
    """
    capture = GraphCapture()
    compiled = torch.compile(model, backend=capture.backend, dynamic=False)
    output = compiled(*args)
    assert capture.graphs, "GraphCapture produced no graphs"
    return capture.graphs[0], list(args), output


def _run_gm(gm, *args):
    """Run a GraphModule and unwrap a single-element tuple if FX wrapped it.

    The captured FX graph's output is ``return (out,)`` (a 1-tuple);
    the dynamo-wrapped version unwraps for single-output models, but
    invoking ``editor.compile()`` returns the bare GraphModule whose
    output stays tuple-shaped.
    """
    out = gm(*args)
    if isinstance(out, tuple) and len(out) == 1:
        return out[0]
    return out


class _ReluModel(nn.Module):
    """``relu(x + 1.0)`` — single op for ``replace_op`` / ``replace_all_ops``."""
    def forward(self, x):
        return torch.relu(x + 1.0)


class _TwoReluModel(nn.Module):
    """``relu(x + 1) + relu(x - 1)`` — two relus, for ``replace_all_ops``."""
    def forward(self, x):
        return torch.relu(x + 1.0) + torch.relu(x - 1.0)


def test_editor_constructs_from_captured_graph():
    cg, inputs, _ = _capture(_ReluModel(), torch.randn(4))
    editor = GraphEditor(cg)
    assert editor.gm is not None
    assert editor.gm is not cg.graph_module, (
        "Editor must deep-copy the source GraphModule so undo is meaningful")
    # GraphCapture clones inputs; pin shape/identity-of-clone rather
    # than tensor equality (== on tensors returns a tensor).
    assert editor.example_inputs is not None
    assert len(editor.example_inputs) == len(inputs)
    for cap, orig in zip(editor.example_inputs, inputs):
        assert cap.shape == orig.shape
        assert torch.equal(cap, orig)


def test_editor_constructs_from_graphmodule():
    cg, _, _ = _capture(_ReluModel(), torch.randn(4))
    editor = GraphEditor(cg.graph_module)
    assert editor.example_inputs is None


def test_compile_returns_runnable_graphmodule():
    cg, inputs, ref_output = _capture(_ReluModel(), torch.randn(4))
    editor = GraphEditor(cg)
    new_gm = editor.compile()
    out = _run_gm(new_gm, *inputs)
    assert torch.allclose(out, ref_output), (
        f"Identity recompile changed output: {out} vs {ref_output}")


def _find_node_by_target(gm, target):
    return [n for n in gm.graph.nodes if n.target is target]


def test_replace_op_swaps_target():
    x = torch.randn(4)
    cg, _, ref_relu_output = _capture(_ReluModel(), x)
    editor = GraphEditor(cg)
    relu_nodes = _find_node_by_target(editor.gm, torch.relu)
    assert relu_nodes, "Expected one relu node in the captured graph"
    editor.replace_op(relu_nodes[0].name, torch.tanh)
    new_gm = editor.compile()
    out = _run_gm(new_gm, x)
    expected = torch.tanh(x + 1.0)
    assert torch.allclose(out, expected, atol=1e-6), (
        "After replacing relu→tanh, output should match torch.tanh(x+1)")


def test_replace_all_ops_replaces_every_match():
    x = torch.randn(4)
    cg, _, _ = _capture(_TwoReluModel(), x)
    editor = GraphEditor(cg)
    relu_nodes_before = _find_node_by_target(editor.gm, torch.relu)
    assert len(relu_nodes_before) == 2, "Expected two relu nodes"
    replaced = editor.replace_all_ops(torch.relu, torch.sigmoid)
    assert len(replaced) == 2
    relu_nodes_after = _find_node_by_target(editor.gm, torch.relu)
    sigmoid_nodes_after = _find_node_by_target(editor.gm, torch.sigmoid)
    assert relu_nodes_after == [] and len(sigmoid_nodes_after) == 2


def test_insert_after_adds_node_with_users():
    x = torch.randn(4)
    cg, _, _ = _capture(_ReluModel(), x)
    editor = GraphEditor(cg)
    relu_node = _find_node_by_target(editor.gm, torch.relu)[0]
    n_nodes_before = len(list(editor.gm.graph.nodes))
    new_node = editor.insert_after(relu_node.name, torch.neg)
    n_nodes_after = len(list(editor.gm.graph.nodes))
    assert n_nodes_after == n_nodes_before + 1
    assert new_node.target is torch.neg
    # Zero users by default — the contract.
    assert len(new_node.users) == 0


def test_insert_before_adds_node_upstream():
    x = torch.randn(4)
    cg, _, _ = _capture(_ReluModel(), x)
    editor = GraphEditor(cg)
    relu_node = _find_node_by_target(editor.gm, torch.relu)[0]
    new_node = editor.insert_before(relu_node.name, torch.neg)
    nodes = list(editor.gm.graph.nodes)
    assert nodes.index(new_node) < nodes.index(relu_node)


def test_rewire_changes_input_source():
    x = torch.randn(4)
    cg, _, _ = _capture(_TwoReluModel(), x)
    editor = GraphEditor(cg)
    relu_nodes = _find_node_by_target(editor.gm, torch.relu)
    assert len(relu_nodes) == 2
    # Rewire the SECOND relu to share the FIRST relu's input.
    target = relu_nodes[1]
    new_input = relu_nodes[0].args[0]
    editor.rewire(target.name, 0, new_input.name)
    assert relu_nodes[0].args[0] is relu_nodes[1].args[0]


def test_remove_node_rewires_users_to_first_input():
    x = torch.randn(4)
    cg, _, _ = _capture(_ReluModel(), x)
    editor = GraphEditor(cg)
    # Remove the relu — its users (output) should now read from the add.
    relu_node = _find_node_by_target(editor.gm, torch.relu)[0]
    add_input = relu_node.args[0]  # the (x + 1.0) node
    ok = editor.remove_node(relu_node.name)
    assert ok
    assert relu_node not in list(editor.gm.graph.nodes)
    new_gm = editor.compile()
    out = _run_gm(new_gm, x)
    assert torch.allclose(out, x + 1.0), (
        "After removing relu, output should be the bare add result")


def test_undo_restores_previous_graphmodule():
    x = torch.randn(4)
    cg, _, ref_output = _capture(_ReluModel(), x)
    editor = GraphEditor(cg)
    relu_node = _find_node_by_target(editor.gm, torch.relu)[0]
    editor.replace_op(relu_node.name, torch.tanh)
    out_after_edit = _run_gm(editor.compile(), x)
    assert not torch.allclose(out_after_edit, ref_output)
    assert editor.undo() is True
    out_after_undo = _run_gm(editor.compile(), x)
    assert torch.allclose(out_after_undo, ref_output, atol=1e-6)


def test_undo_when_history_empty_returns_false():
    cg, _, _ = _capture(_ReluModel(), torch.randn(4))
    editor = GraphEditor(cg)
    assert editor.undo() is False


def test_add_logging_actually_runs_when_executed():
    captured = []

    original_print = print

    def _fake_print(*args, **kwargs):
        captured.append(args)
        return original_print(*args, **kwargs)

    cg, _, _ = _capture(_ReluModel(), torch.randn(4))
    editor = GraphEditor(cg)
    relu_node = _find_node_by_target(editor.gm, torch.relu)[0]
    editor.add_logging(relu_node.name)
    new_gm = editor.compile()

    import builtins
    builtins.print = _fake_print
    try:
        new_gm(torch.randn(4))
    finally:
        builtins.print = original_print

    log_lines = [a for a in captured if a and "GRAPH LOG" in str(a[0])]
    assert log_lines, (
        "add_logging should produce at least one [GRAPH LOG] line; "
        "see test docstring for the retracted-bug story")
