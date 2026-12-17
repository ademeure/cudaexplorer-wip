"""Deep inspection of captured FX graphs (node tables, op breakdowns, shapes, dependencies,
subgraphs), used by explain.py."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import torch
from torch.fx import Graph, GraphModule, Node

from torch_graph.capture import CapturedGraph
from torch_graph.internal_ir import GraphRecord

_SEG_RE = re.compile(r"[.:]+")


@dataclass
class NodeInfo:
    """Structured info about a single FX node."""

    name: str
    op: str
    target: str
    args_summary: str
    kwargs_summary: str
    num_users: int
    meta: dict[str, Any]


class GraphInspector:
    """Inspect and analyze captured FX graphs."""

    def __init__(self, captured: CapturedGraph | GraphModule):
        # Accept CapturedGraph, AtenGraph, or raw GraphModule
        if hasattr(captured, "graph_module"):
            self.gm = captured.graph_module
            self.captured = captured
        else:
            self.gm = captured
            self.captured = None
        self.graph = self.gm.graph
        self._cached_nodes: list[NodeInfo] | None = None

    def nodes(self) -> list[NodeInfo]:
        """Structured info for every node (cached after first call)."""
        if self._cached_nodes is not None:
            return self._cached_nodes
        result = []
        for record in GraphRecord.from_module(self.gm).nodes:
            node = record.fx
            args_str = ", ".join(_summarize_arg(a) for a in node.args)
            kwargs_str = ", ".join(f"{k}={_summarize_arg(v)}" for k, v in node.kwargs.items())
            result.append(NodeInfo(
                name=record.name, op=record.op, target=record.target,
                args_summary=args_str, kwargs_summary=kwargs_str,
                num_users=len(record.users), meta=record.inspector_meta(),
            ))
        self._cached_nodes = result
        return result

    def op_counts(self) -> dict[str, int]:
        """Count occurrences of each operation type."""
        counter = Counter()
        for node in GraphRecord.from_module(self.gm).nodes:
            if node.op in ("call_function", "call_method", "call_module"):
                counter[node.target] += 1
        return dict(counter.most_common())

    def op_categories(self) -> dict[str, list[str]]:
        """Categorize ops into families by token match, so 'exp' does not match 'expand'."""
        categories: dict[str, list[str]] = {
            "arithmetic": [], "activation": [], "normalization": [],
            "linear_algebra": [], "reduction": [], "view/reshape": [],
            "attention": [], "other": [],
        }
        # Priority-ordered keyword map: first match wins
        kw_map = [
            ({"attention", "scaled_dot_product"}, "attention"),
            ({"relu", "gelu", "silu", "sigmoid", "tanh", "softmax", "dropout"}, "activation"),
            ({"layer_norm", "batch_norm", "group_norm", "norm"}, "normalization"),
            ({"mm", "bmm", "matmul", "linear", "addmm",
              "conv", "conv1d", "conv2d", "conv3d", "convolution"}, "linear_algebra"),
            ({"sum", "mean", "max", "min", "amax", "var", "std"}, "reduction"),
            ({"view", "reshape", "permute", "transpose", "expand",
              "contiguous", "unsqueeze", "squeeze", "slice", "select"}, "view/reshape"),
            ({"add", "sub", "mul", "div", "pow", "neg", "negate",
              "exp", "log", "sqrt", "rsqrt"}, "arithmetic"),
        ]

        for node in GraphRecord.from_module(self.gm).nodes:
            if node.op not in ("call_function", "call_method", "call_module"):
                continue
            name = node.target.lower()
            # Build token set: "aten.native_layer_norm.default" → {"aten", "native_layer_norm",
            # "native", "layer", "norm", "default"} so "exp" matches "exp" but NOT "expand".
            segments = _SEG_RE.split(name)
            tokens = {tok for seg in segments for tok in [seg] + seg.split("_")}
            cat = next((c for kw, c in kw_map if kw & tokens), "other")
            categories[cat].append(node.name)

        return {k: v for k, v in categories.items() if v}

    def shapes_table(self) -> list[dict[str, Any]]:
        """Shape info for all tensor-valued nodes."""
        return [row for node in GraphRecord.from_module(self.gm).nodes for row in node.shape_rows()]

    def dependency_chain(self, node_name: str) -> list[str]:
        """All transitive dependencies of a node, in topological order."""
        node = _find_node(self.graph, node_name)
        visited = set()
        order = []

        def _trace(n: Node):
            if n.name in visited:
                return
            visited.add(n.name)
            for inp in n.all_input_nodes:
                _trace(inp)
            order.append(n.name)

        _trace(node)
        return order

    def users_of(self, node_name: str) -> list[str]:
        """Immediate downstream consumers of a node."""
        node = _find_node(self.graph, node_name)
        return [u.name for u in node.users]

    def find_nodes(self, pattern: str) -> list[NodeInfo]:
        """Nodes whose name or target contains the pattern (case-insensitive)."""
        pattern_lower = pattern.lower()
        return [
            ni for ni in self.nodes()
            if pattern_lower in ni.name.lower() or pattern_lower in ni.target.lower()
        ]

    def print_table(self) -> str:
        """Formatted table string of all nodes."""
        nodes = self.nodes()
        if not nodes:
            return "(empty graph)"

        lines = []
        lines.append(f"{'Name':<30} {'Op':<16} {'Target':<40} {'Users':<6} {'Shape'}")
        lines.append("-" * 120)
        for n in nodes:
            shape = ""
            if "shape" in n.meta:
                shape = str(n.meta["shape"])
            lines.append(
                f"{n.name:<30} {n.op:<16} {n.target:<40} {n.num_users:<6} {shape}"
            )
        return "\n".join(lines)


def _find_node(graph: Graph, name: str) -> Node:
    for node in graph.nodes:
        if node.name == name:
            return node
    raise KeyError(f"Node '{name}' not found in graph")


def _summarize_arg(arg) -> str:
    if isinstance(arg, Node):
        return f"%{arg.name}"
    if isinstance(arg, (list, tuple)):
        inner = ", ".join(_summarize_arg(a) for a in arg)
        return f"[{inner}]" if isinstance(arg, list) else f"({inner})"
    return repr(arg)
