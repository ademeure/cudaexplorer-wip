"""Tests for multi-fragment IR JSON support (W5 / schema v2).

Pre-fix `capture_to_ir_json` silently emitted `forward_graphs[0]`
and `backward_graphs[0]`, dropping fragments past index 0. Post-fix
it emits `fragments: [...]` arrays per section, with a backward-
compat shortcut for the single-fragment case (legacy flat keys
also present so v1 readers stay green).

These tests synthesize an `AtenCapture` directly (no real
torch.compile) so they're fast, deterministic, and CPU-only.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from torch_graph.export import AtenCapture
from torch_graph.ir_json import _all_nodes, capture_to_ir_json


@torch._dynamo.disable
def _make_graph_module(model_cls):
    """Build a fresh GraphModule via FX symbolic_trace."""
    return torch.fx.symbolic_trace(model_cls())


class _TinyAdd(nn.Module):
    def forward(self, x):
        return x + 1.0


class _TinyMul(nn.Module):
    def forward(self, x):
        return x * 2.0


def _make_capture(*forward_modules, with_backward=False):
    """Construct an AtenCapture with explicit fragment count."""
    capture = AtenCapture()
    for i, mod in enumerate(forward_modules):
        gm = _make_graph_module(mod)
        from torch_graph.export import AtenGraph
        capture.forward_graphs.append(
            AtenGraph(graph_module=gm, example_inputs=[torch.randn(2)],
                     kind="forward", graph_id=i))
    if with_backward:
        # Mirror the forward count so corresponds_to_forward is testable.
        for i, mod in enumerate(forward_modules):
            gm = _make_graph_module(mod)
            from torch_graph.export import AtenGraph
            capture.backward_graphs.append(
                AtenGraph(graph_module=gm, example_inputs=[torch.randn(2)],
                         kind="backward", graph_id=100 + i))
    return capture


def test_single_fragment_emits_v2_schema():
    cap = _make_capture(_TinyAdd)
    ir = capture_to_ir_json(cap, annotate=False, include_unique_groups=False)
    assert ir["schema"] == "torch_graph.ir_json_bundle/v2"
    assert ir["num_fragments"] == 1


def test_single_fragment_has_both_fragments_array_and_flat_keys():
    """N==1 backward-compat shortcut: legacy flat keys are present
    AS WELL AS the new fragments array. v1 consumers see no change."""
    cap = _make_capture(_TinyAdd)
    ir = capture_to_ir_json(cap, annotate=False, include_unique_groups=False)
    fw = ir["forward"]
    assert "fragments" in fw
    assert len(fw["fragments"]) == 1
    assert fw["fragments"][0]["fragment_idx"] == 0
    assert "placeholders" in fw
    assert "nodes" in fw
    assert fw["placeholders"] == fw["fragments"][0]["placeholders"]
    assert fw["nodes"] == fw["fragments"][0]["nodes"]


def test_single_fragment_legacy_consumer_can_read_flat_keys():
    """A v1 consumer that does ``ir["forward"]["nodes"]`` still works."""
    cap = _make_capture(_TinyAdd)
    ir = capture_to_ir_json(cap, annotate=False, include_unique_groups=False)
    nodes = ir["forward"]["nodes"]
    assert isinstance(nodes, list)
    assert any(n.get("target", "").endswith("add") or "add" in n.get("name", "")
               for n in nodes)


def test_multi_fragment_emits_all_fragments():
    cap = _make_capture(_TinyAdd, _TinyMul)
    ir = capture_to_ir_json(cap, annotate=False, include_unique_groups=False)
    assert ir["num_fragments"] == 2
    fw = ir["forward"]
    assert "fragments" in fw
    assert len(fw["fragments"]) == 2
    assert fw["fragments"][0]["fragment_idx"] == 0
    assert fw["fragments"][1]["fragment_idx"] == 1


def test_multi_fragment_omits_flat_keys():
    """N>1 captures DO NOT have the legacy flat keys — old readers
    that index ``ir["forward"]["nodes"]`` should KeyError loudly,
    not silently see fragment 0."""
    cap = _make_capture(_TinyAdd, _TinyMul)
    ir = capture_to_ir_json(cap, annotate=False, include_unique_groups=False)
    fw = ir["forward"]
    assert "placeholders" not in fw
    assert "nodes" not in fw
    assert "returns" not in fw


def test_multi_fragment_fragments_are_distinct():
    cap = _make_capture(_TinyAdd, _TinyMul)
    ir = capture_to_ir_json(cap, annotate=False, include_unique_groups=False)
    frags = ir["forward"]["fragments"]
    # The two fragments should have different op signatures.
    targets_0 = {n.get("target") for n in frags[0]["nodes"]}
    targets_1 = {n.get("target") for n in frags[1]["nodes"]}
    # _TinyAdd uses ``add``; _TinyMul uses ``mul``.
    add_in_0 = any("add" in (t or "") for t in targets_0)
    mul_in_1 = any("mul" in (t or "") for t in targets_1)
    assert add_in_0, f"fragment 0 should contain add: {targets_0}"
    assert mul_in_1, f"fragment 1 should contain mul: {targets_1}"


def test_multi_fragment_backward_corresponds_to_forward_in_reverse():
    """By convention backward[i] corresponds to forward[n_fw-1-i]."""
    cap = _make_capture(_TinyAdd, _TinyMul, with_backward=True)
    ir = capture_to_ir_json(cap, annotate=False, include_unique_groups=False)
    bw_frags = ir["backward"]["fragments"]
    assert len(bw_frags) == 2
    # backward[0] corresponds to forward[n_fw-1] = forward[1]
    assert bw_frags[0]["corresponds_to_forward"] == 1
    assert bw_frags[1]["corresponds_to_forward"] == 0


def test_all_nodes_walks_v2_fragments_when_no_flat_keys():
    """When the section has only ``fragments`` (no flat
    placeholders/nodes), _all_nodes walks every fragment."""
    cap = _make_capture(_TinyAdd, _TinyMul)
    ir = capture_to_ir_json(cap, annotate=False, include_unique_groups=False)
    fw_all = _all_nodes(ir["forward"])
    # Expect placeholders + nodes from both fragments combined.
    f0 = ir["forward"]["fragments"][0]
    f1 = ir["forward"]["fragments"][1]
    expected = (
        len(f0["placeholders"]) + len(f0["nodes"])
        + len(f1["placeholders"]) + len(f1["nodes"])
    )
    assert len(fw_all) == expected


def test_all_nodes_uses_flat_keys_when_present():
    """Single-fragment shortcut: if flat keys exist, use them
    instead of walking fragments (avoids double-counting)."""
    cap = _make_capture(_TinyAdd)
    ir = capture_to_ir_json(cap, annotate=False, include_unique_groups=False)
    fw_all = _all_nodes(ir["forward"])
    expected = (
        len(ir["forward"]["placeholders"]) + len(ir["forward"]["nodes"])
    )
    assert len(fw_all) == expected


def test_visualizer_warns_on_multi_fragment_capture(caplog):
    """GraphVisualizer.to_json on a multi-fragment capture must emit
    a single loud warning so users see why later-fragment nodes
    don't carry cross-graph annotations. Pre-fix this was silent —
    backward links to fragment 1+ just disappeared."""
    import logging
    from torch_graph.visualizer import GraphVisualizer

    cap = _make_capture(_TinyAdd, _TinyMul, with_backward=True)
    fw_gm = cap.forward_graphs[0].graph_module
    viz = GraphVisualizer(fw_gm)

    with caplog.at_level(logging.WARNING, logger="torch_graph"):
        viz.to_json(backward_source=cap)
    msgs = [r.getMessage() for r in caplog.records
            if "fragment" in r.getMessage().lower()]
    assert any("forward + " in m and "backward fragments" in m for m in msgs), (
        f"expected a multi-fragment warning, got: {msgs}")


def test_visualizer_quiet_on_single_fragment_capture(caplog):
    """No warning for single-fragment captures (the common case)."""
    import logging
    from torch_graph.visualizer import GraphVisualizer

    cap = _make_capture(_TinyAdd, with_backward=True)
    fw_gm = cap.forward_graphs[0].graph_module
    viz = GraphVisualizer(fw_gm)

    with caplog.at_level(logging.WARNING, logger="torch_graph"):
        viz.to_json(backward_source=cap)
    msgs = [r.getMessage() for r in caplog.records
            if "fragment" in r.getMessage().lower()]
    assert msgs == [], (
        f"single-fragment captures should not warn; got: {msgs}")
