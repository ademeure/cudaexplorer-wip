"""Export uniquify groups count compute nodes that have no IR entry, as the old FX-node grouping did.

Such a node never joins a helper body, but it still starts its instance (instance order, so the
template instance), registers its instance (group order), sets the module type and the depth limit,
and belongs to its instance, so the dead-local plan places it at the instance's call site."""

import torch
import torch.fx as fx

from torch_graph._export_naming import _detect_unique_groups


class Outer(torch.nn.Module):
    pass


class Inner(torch.nn.Module):
    pass


def _graph(specs):
    """One call_function node per (name, module path, module type, function), in graph order, each
    reading the placeholder x and returned by the output node."""
    graph = fx.Graph()
    x = graph.placeholder("x")
    nodes = []
    for name, path, mod_type, fn in specs:
        node = graph.create_node("call_function", fn, (x,), {}, name=name)
        node.meta["nn_module_stack"] = {path: (path, mod_type)}
        nodes.append(node)
    graph.output(tuple(nodes))
    return nodes


def _ir(name, target):
    return {"name": name, "target": target, "args": [{"node": "x"}], "kwargs": {},
            "python": f"{name} = {target}(x)"}


def _detect(nodes, ir_names, **kwargs):
    ir = {n.name: _ir(n.name, f"aten.{n.target.__name__}.default") for n in nodes if n.name in ir_names}
    return _detect_unique_groups(nodes, ir, {}, None, False, **kwargs)


def test_node_without_ir_starts_its_instance_and_sets_module_type():
    # lead0 has no IR entry and is the first node of layers.0, so layers.0 comes first and is the
    # template, and its module type names the helper.
    nodes = _graph([
        ("lead0", "layers.0", Outer, torch.relu),
        ("relu1", "layers.1", Inner, torch.relu),
        ("relu0", "layers.0", Inner, torch.relu),
    ])
    groups = _detect(nodes, {"relu1", "relu0"})

    assert len(groups) == 1
    group = groups[0]
    assert [inst.instance_id for inst in group.instances] == ["0", "1"]
    assert [n["name"] for n in group.body_nodes] == ["relu0"]
    assert group.module_type == "Outer"
    assert group.fn_name == "outer"
    assert group.all_node_names == {"relu0", "relu1"}
    inst0, inst1 = group.instances
    assert inst0.first_node == "relu0" and inst1.first_node == "relu1"
    # The dead-local plan gives every node of an instance its call site (relu0's position), so
    # lead0 must be in the instance's node names.
    assert set(inst0.node_names) == {"relu0", "lead0"}
    assert inst1.node_names == ["relu1"]


def test_node_without_ir_sets_group_order():
    # lead2 registers layers.2 before layers.0, so the neg bucket (2, 3) is grouped before the relu
    # bucket (0, 1).
    nodes = _graph([
        ("lead2", "layers.2", Inner, torch.relu),
        ("relu0", "layers.0", Inner, torch.relu),
        ("relu1", "layers.1", Inner, torch.relu),
        ("neg2", "layers.2", Inner, torch.neg),
        ("neg3", "layers.3", Inner, torch.neg),
    ])
    groups = _detect(nodes, {"relu0", "relu1", "neg2", "neg3"})

    assert [[inst.instance_id for inst in g.instances] for g in groups] == [["2", "3"], ["0", "1"]]
    assert [g.body_nodes[0]["name"] for g in groups] == ["neg2", "relu0"]
    assert [g.fn_name for g in groups] == ["inner_0", "inner_1"]


def test_node_without_ir_sets_depth_limit():
    # lead sits at depth 1 (a.*), the groupable nodes at depth 2 (net.blocks.*). The depth limit
    # counts from the shallowest template, lead's, so max_depth=1 leaves net.blocks.* out.
    nodes = _graph([
        ("lead", "a.0", Outer, torch.relu),
        ("relu0", "net.blocks.0", Inner, torch.relu),
        ("relu1", "net.blocks.1", Inner, torch.relu),
    ])
    assert _detect(nodes, {"relu0", "relu1"}, max_depth=1) == []
    groups = _detect(nodes, {"relu0", "relu1"}, max_depth=2)
    assert [g.template_key for g in groups] == ["net.blocks.*"]
