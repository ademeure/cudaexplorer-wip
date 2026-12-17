"""Module grouping must split by real structure, wrapper prefixes or not.

A capture wrapper (``inner.``) plus HF's ``model.`` used to push every real
module path past the 3-segment grouping rule, collapsing all nodes into one
giant group. Depth is now measured after the shared path prefix.
"""
import torch
import torch.fx as fx

from torch_graph.visualizer import GraphVisualizer


class _Tiny(torch.nn.Module):
    def forward(self, x):
        a = x + 1
        b = a * 2
        c = b - 3
        d = c / 4
        return d


def _gm_with_stacks(paths):
    """symbolic-trace _Tiny and give its 4 compute nodes these module paths."""
    gm = fx.symbolic_trace(_Tiny())
    compute = [n for n in gm.graph.nodes if n.op == "call_function"]
    assert len(compute) == len(paths)
    for node, chain in zip(compute, paths):
        node.meta["nn_module_stack"] = {
            f"l{i}": (fqn, f"mod.Type{i}") for i, fqn in enumerate(chain)
        }
    return gm


def _group_names(gm):
    data = GraphVisualizer(gm)._build_graph_data(gm)
    return sorted(g["name"] for g in data["groups"])


def test_wrapped_hf_layers_split_into_subblocks():
    paths = [
        ["inner", "inner.model", "inner.model.layers.20",
         "inner.model.layers.20.attn", "inner.model.layers.20.attn.q_proj"],
        ["inner", "inner.model", "inner.model.layers.20",
         "inner.model.layers.20.mlp"],
        ["inner", "inner.model", "inner.model.layers.21",
         "inner.model.layers.21.attn"],
        ["inner", "inner.model", "inner.model.layers.21",
         "inner.model.layers.21.mlp", "inner.model.layers.21.mlp.gate"],
    ]
    names = _group_names(_gm_with_stacks(paths))
    # common prefix inner.model strips; groups land at layer sub-blocks,
    # NOT one giant "inner.model" group
    assert len(names) == 4
    assert any("layers.20.attn" in n for n in names)
    assert any("layers.21.mlp" in n for n in names)
    assert not any(n.startswith("inner.model (") for n in names)


def test_unwrapped_shallow_model_unchanged():
    # nanoGPT-style: no shared prefix (wte at root) -> old behavior
    paths = [
        ["wte"],
        ["blocks.0", "blocks.0.attn", "blocks.0.attn.c_attn"],
        ["blocks.0", "blocks.0.mlp"],
        ["blocks.1", "blocks.1.attn"],
    ]
    names = _group_names(_gm_with_stacks(paths))
    assert any(n.startswith("wte") for n in names)
    assert any(n.startswith("blocks.0.attn ") for n in names)
    assert any(n.startswith("blocks.1.attn") for n in names)


def test_node_at_common_module_still_grouped():
    paths = [
        ["inner", "inner.model"],  # e.g. final norm at model level
        ["inner", "inner.model", "inner.model.layers.20",
         "inner.model.layers.20.attn"],
        ["inner", "inner.model", "inner.model.layers.20",
         "inner.model.layers.20.mlp"],
        ["inner", "inner.model", "inner.model.layers.20",
         "inner.model.layers.20.mlp"],
    ]
    names = _group_names(_gm_with_stacks(paths))
    assert any(n.startswith("inner.model (") for n in names)
    assert any("layers.20.attn" in n for n in names)
