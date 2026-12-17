"""Saved IR uses captured ownership when only some forward fragments need gradients."""

import json
from types import SimpleNamespace

import pytest
import torch
from torch.fx import symbolic_trace
from torch.utils._pytree import tree_flatten

from torch_graph.export import AtenCapture, capture_aten_graphs, export_aten_program
from torch_graph.ir_json import capture_to_ir_json, ir_graph_to_python, save_ir_json


class Model(torch.nn.Module):
    def __init__(self, topology):
        super().__init__()
        self.topology = topology
        self.weight = torch.nn.Parameter(torch.tensor([[1., 2.], [3., 4.]]))

    def forward(self, x):
        if self.topology in ("1/1", "2/2"):
            y = x @ self.weight
            if self.topology == "1/1":
                return y
            torch._dynamo.graph_break()
            return y.sin()
        hidden = x.detach().sin()
        torch._dynamo.graph_break()
        y = hidden @ self.weight
        if self.topology == "2/1":
            return y
        torch._dynamo.graph_break()
        return y, y.detach().cos()


@pytest.mark.parametrize("topology, owners", [("1/1", [0]), ("2/2", [1, 0]), ("2/1", [1]), ("3/1", [1])])
def test_saved_owned_fragments_execute(tmp_path, topology, owners):
    torch.compiler.reset()
    x = torch.tensor([[1., 2.], [3., 4.]], requires_grad=True)
    model = Model(topology)
    hidden = x.detach() if topology in ("1/1", "2/2") else x.detach().sin()
    y = hidden @ model.weight.detach()
    output, capture = capture_aten_graphs(
        model, x, record_real_tensors=True,
        loss_fn=lambda value: (value[0] if isinstance(value, tuple) else value).sum())
    expected_output = y.sin() if topology == "2/2" else y
    torch.testing.assert_close(output[0] if topology == "3/1" else output, expected_output)
    if topology == "3/1":
        torch.testing.assert_close(output[1], y.cos())
    tangent = y.cos() if topology == "2/2" else torch.ones_like(y)
    weight_grad = hidden.t() @ tangent
    torch.testing.assert_close(model.weight.grad, weight_grad)
    fw_expected = [y] if topology == "1/1" else ([y, y.sin()] if topology == "2/2" else [hidden, y])
    if topology == "3/1":
        fw_expected.append(y.cos())
    path = save_ir_json(capture, tmp_path / "owned.json")
    bundle = json.loads(path.read_text())
    export_aten_program(capture, str(tmp_path / "owned.py"))
    stored = torch.load(tmp_path / "owned.pt", weights_only=False)
    assert len(bundle["forward"]["fragments"]) == len(fw_expected)
    assert [fragment["corresponds_to_forward"] for fragment in bundle["backward"]["fragments"]] == owners
    for phase in ("forward", "backward"):
        for index, fragment in enumerate(bundle[phase]["fragments"]):
            if len(fw_expected) == 1:
                inputs = stored["_backward_inputs"] if phase == "backward" else [stored[node["name"]] for node in fragment["placeholders"]]
            else:
                inputs = stored[f"_frag_{index}_{'fw' if phase == 'forward' else 'bw'}_inputs"]
            namespace = {"torch": torch, "aten": torch.ops.aten, "operator": __import__("operator")}
            exec(ir_graph_to_python(fragment), namespace)
            values, _ = tree_flatten(namespace[fragment["fn_name"]](*inputs))
            tensors = [value for value in values if isinstance(value, torch.Tensor)]
            prefix = f"_frag_{index}_{'fw' if phase == 'forward' else 'bw'}" if len(fw_expected) > 1 else "_" + phase
            references, _ = tree_flatten(stored[prefix + "_output"])
            references = [value for value in references if isinstance(value, torch.Tensor)]
            assert len(tensors) == len(references)
            for actual, reference in zip(tensors, references):
                torch.testing.assert_close(actual, reference)
            if phase == "forward":
                torch.testing.assert_close(tensors[0], fw_expected[index])
                continue
            expected = ([tangent] if topology == "2/2" and owners[index] == 1 else
                        [weight_grad, tangent @ model.weight.detach().t()] if topology in ("1/1", "2/2") else
                        [weight_grad])
            assert len(tensors) == len(expected)
            for actual, reference in zip(tensors, expected):
                torch.testing.assert_close(actual, reference)
            paired = bundle["forward"]["fragments"][owners[index]]
            fw_nodes = {node["name"]: node for node in paired["placeholders"] + paired["nodes"]}
            for node in fragment["placeholders"]:
                if "tangent" not in node["name"]:
                    entry = {"fragment": index, "name": node["name"]} if len(fw_expected) > 1 else node["name"]
                    assert entry in fw_nodes[node["name"]]["backward_users"]
            if owners[index] == 0 or topology in ("2/1", "3/1"):
                grad = next(node for node in fragment["nodes"] if node.get("grad_of_param") == "weight")
                assert fw_nodes[grad["grad_of"]]["param_name"] == "weight"
                assert fw_nodes[grad["grad_of"]]["display_name"] == "self.weight"
    for index, fragment in enumerate(bundle["forward"]["fragments"]):
        if index not in owners:
            assert all("backward_users" not in node and "backward_grads" not in node
                       for node in fragment["placeholders"] + fragment["nodes"])


def _manual_capture(forward_count=2, backward_count=2):
    gm = symbolic_trace(lambda x: -x)
    graph = lambda: SimpleNamespace(graph_module=gm)
    return AtenCapture(forward_graphs=[graph() for _ in range(forward_count)],
                       backward_graphs=[graph() for _ in range(backward_count)])


@pytest.mark.parametrize("constructor", [AtenCapture, SimpleNamespace])
@pytest.mark.parametrize("counts, owners", [((1, 1), [0]), ((2, 2), [1, 0]), ((3, 1), [2])])
def test_manual_graph_lists_keep_reverse_policy(constructor, counts, owners):
    source = _manual_capture(*counts)
    if constructor is SimpleNamespace:
        source = SimpleNamespace(**vars(source))
        del source._forward_records
        del source._backward_records
    bundle = capture_to_ir_json(source, annotate=False, include_unique_groups=False)
    assert [fragment["corresponds_to_forward"] for fragment in bundle["backward"]["fragments"]] == owners


@pytest.mark.parametrize("fault", ["none", "negative", "range", "bool", "graph", "stale", "cleared_live"])
def test_unknown_ownership_refuses(fault):
    capture = _manual_capture(1, 1)
    record = SimpleNamespace(graph=capture.backward_graphs[0], forward_index=0)
    capture._backward_records = [record]
    if fault in ("none", "negative", "range", "bool"):
        record.forward_index = {"none": None, "negative": -1, "range": 1, "bool": True}[fault]
    elif fault == "graph":
        record.graph = object()
    elif fault == "stale":
        capture.backward_graphs.append(capture.backward_graphs[0])
    else:
        capture._backward_records = []
        capture._forward_records = [SimpleNamespace(graph=capture.forward_graphs[0], primal_names=[])]
    with pytest.raises(ValueError, match="ownership|capture records"):
        capture_to_ir_json(capture, annotate=False, include_unique_groups=False)
