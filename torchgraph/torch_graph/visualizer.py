"""Visualize FX graphs as interactive HTML and JSON."""

from __future__ import annotations

import html as html_module
import json
import logging
import re
from pathlib import Path
from typing import Any

import torch
from torch.fx import GraphModule, Node

from torch_graph.viewer_render import render_viewer_template
from torch_graph.export import _build_primal_map
from torch_graph.internal_ir import GraphRecord, NodeRecord, SourceFacts
logger = logging.getLogger(__name__)

from torch_graph.capture import CapturedGraph


def _json_for_script(value: Any) -> str:
    return json.dumps(value).replace("<", "\\u003c")


# Color scheme - base op types used for non-call_function nodes
OP_COLORS = {
    "placeholder": "#43D9AD",   # teal - inputs
    "get_attr": "#E99B45",      # amber - attributes
    "call_function": "#7AA2F7", # blue - default function calls
    "call_method": "#BB9AF7",   # lavender - method calls
    "call_module": "#F7768E",   # coral - module calls
    "output": "#565F89",        # muted slate - output
}

_OP_CATEGORY_KEYWORDS: list[tuple[list[str], str, str]] = [
    (["mm", "linear", "matmul", "bmm", "addmm", "convolution"],
     "#FF6B6B", "matmul"),                                      # strong red
    (["relu", "gelu", "sigmoid", "tanh", "silu", "hardswish", "leaky_relu"],
     "#9ECE6A", "activation"),                                  # green
    (["layer_norm", "batch_norm", "group_norm", "instance_norm"],
     "#E0AF68", "norm"),                                        # gold
    (["add.", "mul.", "div.", "sub.", "neg", "pow.", "rsub", "where"],
     "#BB9AF7", "elementwise"),                                 # purple
    (["softmax", "dropout", "scaled_dot"],
     "#F7768E", "attention"),                                   # coral
    (["embedding"],
     "#43D9AD", "embedding"),                                   # teal
    (["sum", "mean", "amax", "amin", "max.", "min."],
     "#FF9E64", "reduction"),                                   # orange
    (["view", "reshape", "permute", "transpose", "contiguous",
      "t.", "expand", "slice", "unsqueeze", "squeeze", "clone",
      "getitem", "split", "cat", "select", "narrow"],
     "#636DA6", "shape"),                                       # dim indigo
]


_MM_RE = re.compile(r"(?:^|[.:_])mm(?:$|[._])")
_TRANSPOSE_T_RE = re.compile(r"(?:^|[.:])t(?:\.|$)")


def _semantic_op_color(target_str: str) -> str:
    low = target_str.lower()
    for keywords, color, _cat in _OP_CATEGORY_KEYWORDS:
        for k in keywords:
            if k == "mm":
                if _MM_RE.search(low):
                    return color
            elif k == "t.":
                if _TRANSPOSE_T_RE.search(low):
                    return color
            elif k in low:
                return color
    return "#8B8B8B"  # grey fallback for uncategorised ops


def _normalize_target_kernels(target_kernels: Any) -> dict[str, list[str]]:
    """Target kernels are manual groups that may overlap, unlike module or line groups; key order
    is the chip order."""
    if not isinstance(target_kernels, dict):
        raise TypeError(
            "target_kernels must be a dict of {kernel name: [node name, ...]}"
        )
    out: dict[str, list[str]] = {}
    for name, node_names in target_kernels.items():
        if isinstance(node_names, str) or not isinstance(
                node_names, (list, tuple, set)):
            raise TypeError(
                f"target_kernels[{name!r}] must be a list of node names"
            )
        out[str(name)] = [str(n) for n in node_names]
    return out


class GraphVisualizer:
    """FX graph visualizer."""

    def __init__(self, source: CapturedGraph | GraphModule):
        if hasattr(source, "graph_module"):
            self.gm = source.graph_module
        else:
            self.gm = source
        self.graph = self.gm.graph

    def _node_label(self, node: Node, verbose: bool = False) -> str:
        record = node if isinstance(node, NodeRecord) else NodeRecord.from_node(node)
        target = record.target
        if node.op == "placeholder":
            label = f"INPUT: {node.name}"
        elif node.op == "output":
            label = "OUTPUT"
        elif node.op == "get_attr":
            label = f"attr: {target}"
        else:
            label = target

        if verbose and record.tensor is not None:
            label += f"\n{record.tensor['shape']}"

        return label


    @staticmethod
    def _strip_self_prefix(s: str) -> str:
        if s.startswith("L['self']."):
            return s[10:]
        if s == "L['self']":
            return ""
        return s

    @classmethod
    def _stack_fqns(cls, node: Node) -> list[tuple]:
        return [(fqn, kind) for path, kind, *rest in SourceFacts.from_node(node).valid_modules
                if (fqn := cls._strip_self_prefix(str(path)))]

    def _common_module_prefix(self, nodes) -> tuple:
        """Wrapper modules (a capture wrapper's inner, HF's model) push the real structure past the
        3-segment grouping rule; measuring depth after the shared prefix keeps groups
        meaningful."""
        common = None
        for node in nodes:
            fqns = self._stack_fqns(node)
            if not fqns:
                continue
            parts = fqns[-1][0].split(".")
            if common is None:
                common = parts
            else:
                i = 0
                while i < len(common) and i < len(parts) and common[i] == parts[i]:
                    i += 1
                common = common[:i]
            if not common:
                break
        return tuple(common or ())

    def _extract_source_group(self, node: Node, strip_prefix: tuple = ()) -> str:
        """The deepest module path with <= 3 segments after strip_prefix, so blocks.0.attn.c_attn
        rolls up into blocks.0.attn."""
        fqns = self._stack_fqns(node)
        if fqns:
            best_fqn = ""
            best_type = ""
            for fqn, mod_type in fqns:
                parts = fqn.split(".")
                rel_len = len(parts)
                k = len(strip_prefix)
                if k and parts[:k] == list(strip_prefix):
                    rel_len = len(parts) - k
                if rel_len > 3:
                    continue
                if isinstance(mod_type, type):
                    best_type = mod_type.__name__
                elif isinstance(mod_type, str):
                    best_type = mod_type.rsplit(".", 1)[-1]
                else:
                    best_type = type(mod_type).__name__
                best_fqn = fqn
            if best_fqn:
                return f"{best_fqn} ({best_type})" if best_type else best_fqn

        trace = SourceFacts.from_node(node).stack_trace
        if trace:
            for line in reversed(trace.split("\n")):
                low = line.lower()
                if ", in " in line and not ("site-packages/torch/" in low or "/torch/_" in low or "/torch/nn/" in low):
                    if (i := line.find(", code: ")) != -1:
                        code = line[i + 8:].strip()
                        if code and code != "forward":
                            return code
        return ""

    def _extract_source_info(self, node: Node, source_map: dict | None = None) -> dict:
        return SourceFacts.from_node(node).viewer_info(source_map)

    def _build_graph_data(self, gm, source_map: dict | None = None,
                           tensor_stats: dict[str, dict] | None = None,
                           kernel_map: dict[str, str] | None = None,
                           kernel_details: dict | None = None,
                           primal_map: dict[str, str] | None = None,
                           kernel_timings: dict[str, dict] | None = None,
                           source_timings: dict[str, dict] | None = None) -> dict:
        nodes_data = []
        edges_data = []
        groups_data = []
        node_idx = {}

        records = GraphRecord.from_module(gm)
        param_nodes = list(records.placeholders)
        compute_nodes = [node for node in records.nodes if node.op != "placeholder"]

        strip_prefix = self._common_module_prefix(compute_nodes)
        source_groups: dict[str, list[str]] = {}
        for node in compute_nodes:
            group = self._extract_source_group(node, strip_prefix)
            if group:
                source_groups.setdefault(group, []).append(node.name)

        all_nodes = param_nodes + compute_nodes
        for i, node in enumerate(all_nodes):
            node_idx[node.name] = i
            target = self._node_label(node, verbose=True)

            meta = node.viewer_json()["meta"]
            if "shape" in meta:
                meta["shape"] = str(meta["shape"])

            source_line = self._extract_source_group(node, strip_prefix)
            source_info = self._extract_source_info(node, source_map=source_map)

            if node.op == "call_function":
                color = _semantic_op_color(target)
            else:
                color = OP_COLORS.get(node.op, "#999")

            nd = {
                "id": i,
                "name": node.name,
                "op": node.op,
                "target": target,
                "color": color,
                "meta": meta,
                "isParam": node.op == "placeholder",
                "sourceGroup": source_line,
                "sourceInfo": source_info,
            }
            if primal_map and node.name in primal_map:
                nd["displayName"] = primal_map[node.name]
            if kernel_map and node.name in kernel_map:
                nd["kernelGroup"] = kernel_map[node.name]
            if tensor_stats and node.name in tensor_stats:
                nd["stats"] = tensor_stats[node.name]
            if source_timings and source_info.get("sourceFile") and source_info.get("sourceLine"):
                src_key = f"{source_info['sourceFile']}:{source_info['sourceLine']}"
                st = source_timings.get(src_key)
                if st:
                    nd["srcTimingUs"] = st.get("duration_us", 0.0)
            nodes_data.append(nd)

        by_name = {node.name: node for node in all_nodes}
        for node in all_nodes:
            edges_data.extend({"source": node_idx[name], "target": node_idx[node.name],
                               "isParamEdge": by_name[name].op == "placeholder"}
                              for name in node.inputs if name in node_idx)

        # Ungrouped compute nodes join the nearest preceding group: backward residual ops lack
        # fwd_nn_module_stack but belong to the preceding block.
        if source_groups:
            node_to_group: dict[str, str] = {}
            for gname, nnames in source_groups.items():
                for nn in nnames:
                    node_to_group[nn] = gname
            last_group = None
            for node in compute_nodes:
                if node.name in node_to_group:
                    last_group = node_to_group[node.name]
                elif last_group is not None:
                    source_groups[last_group].append(node.name)

        for group_name, node_names in source_groups.items():
            groups_data.append({
                "name": group_name,
                "nodes": [node_idx[n] for n in node_names if n in node_idx],
            })

        line_groups_map: dict[str, list[str]] = {}
        line_groups_code: dict[str, str] = {}
        for node in compute_nodes:
            si = nodes_data[node_idx[node.name]]["sourceInfo"]
            sf = si.get("sourceFile")
            sl = si.get("sourceLine")
            if sf and sl:
                short_file = sf.rsplit("/", 1)[-1]
                key = f"{short_file}:{sl}"
                line_groups_map.setdefault(key, []).append(node.name)
                if key not in line_groups_code and si.get("sourceCode"):
                    line_groups_code[key] = si["sourceCode"]
        line_groups_data = []
        for key, node_names in line_groups_map.items():
            line_groups_data.append({
                "name": key,
                "code": line_groups_code.get(key, ""),
                "nodes": [node_idx[n] for n in node_names if n in node_idx],
            })
        def _line_sort_key(g):
            name = g["name"]
            parts = name.rsplit(":", 1)
            if len(parts) == 2:
                try:
                    return (parts[0], int(parts[1]))
                except ValueError:
                    pass
            return (name, 0)
        line_groups_data.sort(key=_line_sort_key)

        kernel_groups_data = []
        if kernel_map:
            kg_map: dict[str, list[str]] = {}
            for node in compute_nodes:
                kname = kernel_map.get(node.name)
                if kname:
                    kg_map.setdefault(kname, []).append(node.name)
            for kname, node_names in kg_map.items():
                kinfo: dict[str, Any] = {
                    "name": kname,
                    "nodes": [node_idx[n] for n in node_names if n in node_idx],
                }
                base_name = kname.rsplit("#", 1)[0] if "#" in kname else kname
                if kernel_details and base_name in kernel_details:
                    kd = kernel_details[base_name]
                    kinfo["type"] = kd.kernel_type if hasattr(kd, "kernel_type") else "triton"
                    kinfo["atenOps"] = kd.fused_aten_ops if hasattr(kd, "fused_aten_ops") else []
                    kinfo["sourceCode"] = kd.source_code if hasattr(kd, "source_code") else ""
                if kernel_timings:
                    kt = kernel_timings.get(kname) or kernel_timings.get(base_name)
                    if kt:
                        kinfo["timingUs"] = kt.get("duration_us", 0.0)
                        if "call_count" in kt:
                            kinfo["callCount"] = kt["call_count"]
                kernel_groups_data.append(kinfo)

        return {
            "nodes": nodes_data,
            "edges": edges_data,
            "groups": groups_data,
            "lineGroups": line_groups_data,
            "kernelGroups": kernel_groups_data,
            "code": gm.code,
            "numParams": len(param_nodes),
            "numCompute": len(compute_nodes),
        }

    def _annotate_graph_data(
        self, fw_data, bw_data, opt_data, bw_gm, opt_gm,
        backward_source, optimizer_source,
    ) -> None:
        capture = backward_source if hasattr(backward_source, "primal_names") else None
        fw_nodes = fw_data["nodes"]
        if backward_source and bw_gm is not None:
            self._annotate_backward_users(
                fw_nodes, self.gm, bw_gm, source=backward_source,
                num_real_outputs=self._count_user_tensor_outputs(backward_source),
            )
        if capture is not None:
            self._annotate_forward_param_nodes(fw_nodes, self.gm, capture)
        # backward[0] pairs with the last forward fragment. The viewer shows
        # forward[0], so multi-fragment grad targets cannot be zipped here.
        if bw_data is not None and len(getattr(backward_source, "forward_graphs", None) or []) <= 1:
            self._annotate_backward_grad_targets(
                fw_nodes, bw_data["nodes"], bw_gm, self.gm, capture=capture,
            )
        if opt_data is not None:
            self._annotate_optimizer_links(
                fw_nodes, bw_data["nodes"] if bw_data is not None else None,
                opt_data["nodes"], self.gm, opt_gm, capture, optimizer_source,
            )

    @staticmethod
    def _graph_specific_value(value: Any, graph_name: str) -> Any:
        if isinstance(value, dict) and any(
            key in value for key in ("forward", "backward", "optimizer")
        ):
            return value.get(graph_name)
        return value

    def to_html(self, title: str = "FX Graph Viewer", tensor_stats: dict[str, dict] | None = None,
                 source_map: dict | None = None, backward_source=None,
                 bw_tensor_stats: dict[str, dict] | None = None,
                 optimizer_source: Any | None = None,
                 opt_tensor_stats: dict[str, dict] | None = None,
                 kernel_map: dict[str, str] | None = None,
                 kernel_details: dict | None = None,
                 h5web: bool = False,
                 embed_h5: str | dict[str, str] | None = None,
                 primal_map: dict[str, str] | None = None,
                 kernel_timings: dict | None = None,
                 source_timings: dict | None = None,
                 target_kernels: dict[str, list[str]] | None = None,
                 primary_graph: str = "forward") -> str:
        """Generate a self-contained interactive HTML visualization; target_kernels adds a {kernel:
        [node, ...]} overlay."""
        if primary_graph not in {"forward", "backward", "optimizer"}:
            raise ValueError(
                "primary_graph must be 'forward', 'backward', or 'optimizer'"
            )
        if primary_graph != "forward" and (
            backward_source is not None or optimizer_source is not None
        ):
            raise ValueError(
                "secondary graphs are only supported when primary_graph='forward'"
            )
        # Multi-fragment captures get one loud warning (later fragments carry no cross-graph links).
        self._warn_if_multi_fragment(backward_source, where="to_html")
        fw_data = self._build_graph_data(
            self.gm, source_map=source_map, tensor_stats=tensor_stats,
            kernel_map=self._graph_specific_value(kernel_map, primary_graph),
            kernel_details=self._graph_specific_value(kernel_details, primary_graph),
            primal_map=primal_map,
            kernel_timings=self._graph_specific_value(kernel_timings, primary_graph),
            source_timings=self._graph_specific_value(source_timings, primary_graph),
        )

        bw_data = None
        bw_gm = self._unwrap_backward_graph(backward_source)
        if bw_gm is not None:
            bw_data = self._build_graph_data(
                bw_gm,
                source_map=source_map,
                tensor_stats=bw_tensor_stats,
                kernel_map=self._graph_specific_value(kernel_map, "backward"),
                kernel_details=self._graph_specific_value(kernel_details, "backward"),
                kernel_timings=self._graph_specific_value(kernel_timings, "backward"),
                source_timings=self._graph_specific_value(source_timings, "backward"),
            )

        opt_source = optimizer_source
        if opt_source is None and hasattr(backward_source, "optimizer_capture"):
            opt_source = backward_source
        opt_gm = self._unwrap_optimizer_graph(opt_source)
        opt_data = None
        if opt_gm is not None:
            opt_source_map = getattr(getattr(opt_source, "optimizer_capture", opt_source), "source_map", None)
            opt_data = self._build_graph_data(
                opt_gm,
                source_map=opt_source_map or source_map,
                tensor_stats=opt_tensor_stats,
                kernel_map=self._graph_specific_value(kernel_map, "optimizer"),
                kernel_details=self._graph_specific_value(kernel_details, "optimizer"),
                kernel_timings=self._graph_specific_value(kernel_timings, "optimizer"),
                source_timings=self._graph_specific_value(source_timings, "optimizer"),
            )

        if backward_source is not None or opt_source is not None:
            self._annotate_graph_data(
                fw_data, bw_data, opt_data, bw_gm, opt_gm,
                backward_source, opt_source,
            )
            if bw_data is None and opt_data is None:
                # The legacy flat HTML view validates capture metadata but
                # exposes parameter identity only in a combined graph view.
                for node in fw_data["nodes"]:
                    for key in ("param_display", "param_name", "param_kind"):
                        node.pop(key, None)

        target_kernels_json = "null"
        target_kernels_panel = ""
        if target_kernels:
            normalized = _normalize_target_kernels(target_kernels)
            known = {node["name"] for node in fw_data["nodes"]}
            unknown = sum(1 for names in normalized.values()
                          for name in names if name not in known)
            if unknown:
                logger.warning(
                    "GraphVisualizer.to_html: %d target-kernel node name(s) "
                    "are not in the %s graph; the viewer ignores them.",
                    unknown, primary_graph,
                )
            target_kernels_json = _json_for_script(normalized)
            target_kernels_panel = '    <div id="target-kernels"></div>\n'

        h5web_enabled = h5web or (embed_h5 is not None)
        embedded_h5_json = "null"
        h5_node_maps_json = _json_for_script({})

        if embed_h5:
            graph_names = [primary_graph]
            if bw_data is not None and "backward" not in graph_names:
                graph_names.append("backward")
            if opt_data is not None and "optimizer" not in graph_names:
                graph_names.append("optimizer")

            embedded_h5: dict[str, Any] = {}
            h5_node_maps: dict[str, dict[str, str] | str] = {}
            # A file shared by several tabs is embedded once; the others hold {"ref": <first tab>}.
            # One path for every tab is read once, whatever happens to the file meanwhile. A path
            # per tab is keyed on the file's identity, because two paths can name one file and one
            # path text can name two files.
            seen_h5: dict[tuple[int, int] | None, str] = {}
            for graph_name in graph_names:
                if isinstance(embed_h5, dict):
                    h5_path = embed_h5.get(graph_name)
                    if not h5_path:
                        continue
                    st = Path(h5_path).stat()
                    file_id = (st.st_dev, st.st_ino)
                else:
                    h5_path, file_id = embed_h5, None
                canon = seen_h5.get(file_id)
                if canon is None:
                    seen_h5[file_id] = graph_name
                    payload, node_map = _encode_h5_payload(h5_path)
                    embedded_h5[graph_name] = payload
                    h5_node_maps[graph_name] = node_map
                else:
                    embedded_h5[graph_name] = {"ref": canon}
                    h5_node_maps[graph_name] = canon
            embedded_h5_json = _json_for_script(embedded_h5)
            h5_node_maps_json = _json_for_script(h5_node_maps)

        # Embedding H5 also inlines the h5web bundle, so the HTML needs no CDN.
        h5web_bundle_js, h5web_bundle_css = "", ""
        if embed_h5:
            h5web_bundle_js, h5web_bundle_css = _load_h5web_bundle()

        return render_viewer_template(_load_html_template(), {
            "title": html_module.escape(title),
            "primary_graph": primary_graph,
            "fw_data_json": _json_for_script(fw_data),
            "bw_data_json": _json_for_script(bw_data),
            "opt_data_json": _json_for_script(opt_data),
            "target_kernels_json": target_kernels_json,
            "target_kernels_panel": target_kernels_panel,
            "h5web_enabled": "true" if h5web_enabled else "false",
            "embedded_h5_json": embedded_h5_json,
            "h5_node_maps_json": h5_node_maps_json,
            "h5web_bundle_js": h5web_bundle_js,
            "h5web_bundle_css": h5web_bundle_css,
        })

    def save_html(self, path: str, title: str = "FX Graph Viewer", tensor_stats: dict[str, dict] | None = None,
                   source_map: dict | None = None, backward_source=None,
                   bw_tensor_stats: dict[str, dict] | None = None,
                   optimizer_source: Any | None = None,
                   opt_tensor_stats: dict[str, dict] | None = None,
                   kernel_map: dict[str, str] | None = None,
                   kernel_details: dict | None = None,
                   h5web: bool = False,
                   embed_h5: str | dict[str, str] | None = None,
                   primal_map: dict[str, str] | None = None,
                   kernel_timings: dict | None = None,
                   source_timings: dict | None = None,
                   target_kernels: dict[str, list[str]] | None = None,
                   primary_graph: str = "forward") -> Path:
        """Save interactive HTML visualization."""
        p = Path(path)
        p.write_text(self.to_html(title=title, tensor_stats=tensor_stats, source_map=source_map,
                                   backward_source=backward_source, bw_tensor_stats=bw_tensor_stats,
                                   optimizer_source=optimizer_source, opt_tensor_stats=opt_tensor_stats,
                                   kernel_map=kernel_map, kernel_details=kernel_details,
                                   h5web=h5web, embed_h5=embed_h5, primal_map=primal_map,
                                   kernel_timings=kernel_timings,
                                   source_timings=source_timings,
                                   target_kernels=target_kernels,
                                   primary_graph=primary_graph), encoding="utf-8")
        return p


    @classmethod
    def _append_backward_user(
        cls,
        fw_nodes_by_name: dict[str, dict[str, Any]],
        fw_node: Node,
        bw_placeholder: Node,
    ) -> None:
        if fw_node.name not in fw_nodes_by_name:
            return
        entry = fw_nodes_by_name[fw_node.name]
        users = entry.setdefault("backward_users", [])
        if bw_placeholder.name not in users:
            users.append(bw_placeholder.name)

    @staticmethod
    def _tensor_shape(node: Node) -> list[int] | None:
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor):
            return list(val.shape)
        if isinstance(val, (tuple, list)):
            for item in val:
                if isinstance(item, torch.Tensor):
                    return list(item.shape)
        return None

    @classmethod
    def _assert_link_shape_compatible(cls, fw_node: Node, bw_placeholder: Node) -> None:
        fw_shape = cls._tensor_shape(fw_node)
        bw_shape = cls._tensor_shape(bw_placeholder)
        if fw_shape is None or bw_shape is None:
            return
        if fw_shape != bw_shape:
            raise ValueError(
                "Forward/backward link shape mismatch: "
                f"{fw_node.name} {fw_shape} -> {bw_placeholder.name} {bw_shape}"
            )

    @classmethod
    def _assert_grad_shape_compatible(cls, bw_node: Node, fw_placeholder: Node) -> None:
        bw_shape = cls._tensor_shape(bw_node)
        fw_shape = cls._tensor_shape(fw_placeholder)
        if bw_shape is None or fw_shape is None:
            return
        if bw_shape != fw_shape:
            raise ValueError(
                "Backward grad shape mismatch: "
                f"{bw_node.name} {bw_shape} -> {fw_placeholder.name} {fw_shape}"
            )

    @classmethod
    def _assert_optimizer_param_shape_compatible(cls, opt_node: Node, fw_placeholder: Node) -> None:
        opt_shape = cls._tensor_shape(opt_node)
        fw_shape = cls._tensor_shape(fw_placeholder)
        if opt_shape is None or fw_shape is None:
            return
        if opt_shape != fw_shape:
            raise ValueError(
                "Forward/optimizer link shape mismatch: "
                f"{fw_placeholder.name} {fw_shape} <-> {opt_node.name} {opt_shape}"
            )

    @staticmethod
    def _unwrap_backward_graph(source: Any) -> GraphModule | None:
        """backward_graphs[0], which pairs with the LAST forward fragment (backward fragments are
        stored reversed); cross-fragment links are not drawn (_warn_if_multi_fragment)."""
        if source is None:
            return None
        if hasattr(source, "backward_graphs"):
            graphs = getattr(source, "backward_graphs", None) or []
            if graphs:
                first = graphs[0]
                return first.graph_module if hasattr(first, "graph_module") else first
            return None
        return source.graph_module if hasattr(source, "graph_module") else source

    @staticmethod
    def _unwrap_optimizer_graph(source: Any) -> GraphModule | None:
        if source is None:
            return None
        if hasattr(source, "optimizer_capture"):
            opt_cap = getattr(source, "optimizer_capture", None)
            if opt_cap is not None and getattr(opt_cap, "forward_graphs", None):
                first = opt_cap.forward_graphs[0]
                return first.graph_module if hasattr(first, "graph_module") else first
            return None
        if hasattr(source, "forward_graphs"):
            graphs = getattr(source, "forward_graphs", None) or []
            if graphs:
                first = graphs[0]
                return first.graph_module if hasattr(first, "graph_module") else first
            return None
        return source.graph_module if hasattr(source, "graph_module") else source

    @staticmethod
    def _warn_if_multi_fragment(source: Any, *, where: str) -> None:
        """Cross-graph links exist only between forward[0] and backward[0], so later fragments lose
        backward_users / grad_of; say so once."""
        if source is None:
            return
        n_fw = len(getattr(source, "forward_graphs", None) or [])
        n_bw = len(getattr(source, "backward_graphs", None) or [])
        if n_fw > 1 or n_bw > 1:
            logging.getLogger("torch_graph").warning(
                "GraphVisualizer.%s: capture has %d forward + %d backward "
                "fragments. Only fragment 0 of each gets cross-graph "
                "annotations (backward_users, grad_of, optimizer_role); "
                "later fragments' nodes still render but without those "
                "links.",
                where, n_fw, n_bw,
            )

    @staticmethod
    def _get_optimizer_slot_info(source: Any) -> list[dict[str, Any]]:
        if source is None:
            return []
        if hasattr(source, "optimizer_capture"):
            opt_cap = getattr(source, "optimizer_capture", None)
            if opt_cap is not None:
                return (getattr(opt_cap, "optimizer_slot_info", None) or [[]])[0]
            return []
        return (getattr(source, "optimizer_slot_info", None) or [[]])[0]

    @classmethod
    def _append_unique(cls, entry: dict[str, Any], key: str, value: str) -> None:
        items = entry.setdefault(key, [])
        if value not in items:
            items.append(value)

    @staticmethod
    def _count_tensor_outputs(output: Any) -> int | None:
        if output is None:
            return None
        if isinstance(output, torch.Tensor):
            return 1
        if isinstance(output, (tuple, list)):
            return sum(1 for x in output if isinstance(x, torch.Tensor))
        return 0

    @staticmethod
    def _tensor_values_match(lhs: Any, rhs: Any) -> bool:
        if not isinstance(lhs, torch.Tensor) or not isinstance(rhs, torch.Tensor):
            return False
        if lhs.shape != rhs.shape or lhs.dtype != rhs.dtype:
            return False
        try:
            return torch.equal(lhs, rhs)
        except Exception:
            return False

    @classmethod
    def _match_user_output_indices(
        cls,
        fw_outputs: list[Any],
        full_output: Any,
        user_output: Any,
    ) -> list[int] | None:
        if full_output is None or user_output is None:
            return None

        if isinstance(full_output, torch.Tensor):
            full_values = [full_output]
        elif isinstance(full_output, (tuple, list)):
            full_values = list(full_output)
        else:
            return None

        if isinstance(user_output, torch.Tensor):
            user_values = [user_output]
        elif isinstance(user_output, (tuple, list)):
            user_values = [value for value in user_output if isinstance(value, torch.Tensor)]
        else:
            return None

        if not user_values:
            return []

        matches: list[int] = []
        used: set[int] = set()
        for user_value in user_values:
            matched_idx = None
            for idx, full_value in enumerate(full_values[: len(fw_outputs)]):
                if idx in used:
                    continue
                if cls._tensor_values_match(user_value, full_value):
                    matched_idx = idx
                    break
            if matched_idx is None:
                return None
            used.add(matched_idx)
            matches.append(matched_idx)
        return matches

    @classmethod
    def _count_user_tensor_outputs(cls, source: Any | None) -> int | None:
        if source is None:
            return None
        if hasattr(source, "_num_real_outputs"):
            value = getattr(source, "_num_real_outputs", None)
            if isinstance(value, int):
                return value
        user_output = getattr(source, "forward_user_output", None)
        count = cls._count_tensor_outputs(user_output)
        if count is not None:
            return count
        return cls._count_tensor_outputs(getattr(source, "forward_real_output", None))

    @classmethod
    def _match_saved_output_nodes(
        cls,
        fw_outputs: list[Any],
        bw_saved: list[Node],
        source: Any | None,
        *,
        reserved_indices: set[int] | None = None,
    ) -> dict[str, Node]:
        if source is None:
            return {}
        full_output = getattr(source, "forward_real_output", None)
        bw_inputs = getattr(source, "backward_real_inputs", None)
        if not isinstance(full_output, (tuple, list)) or not isinstance(bw_inputs, list):
            return {}

        reserved = set(reserved_indices or [])
        matches: dict[str, Node] = {}
        for bw_ph, bw_value in zip(bw_saved, bw_inputs[: len(bw_saved)]):
            if not isinstance(bw_value, torch.Tensor):
                continue
            for idx, fw_arg in enumerate(fw_outputs[: len(full_output)]):
                if idx in reserved or not isinstance(fw_arg, Node):
                    continue
                fw_value = full_output[idx]
                if cls._tensor_values_match(fw_value, bw_value):
                    matches[bw_ph.name] = fw_arg
                    reserved.add(idx)
                    break
        return matches

    @staticmethod
    def _output_args(gm: GraphModule) -> list[Any]:
        out_node = next((n for n in gm.graph.nodes if n.op == "output"), None)
        if out_node is None or not out_node.args:
            return []
        out_args = out_node.args[0]
        if isinstance(out_args, (tuple, list)):
            return list(out_args)
        return [out_args]

    @staticmethod
    def _is_tensor_output(node: Node) -> bool:
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor):
            return True
        if isinstance(val, (tuple, list)):
            return any(isinstance(v, torch.Tensor) for v in val)
        # Metadata is often absent in unit tests; saved outputs are tensors in
        # the common case, so default to tensor-like rather than dropping links.
        return True

    @classmethod
    def _annotate_backward_users(
        cls,
        fw_nodes: list[dict[str, Any]],
        fw_gm: GraphModule,
        bw_gm: GraphModule,
        *,
        source: Any | None = None,
        num_real_outputs: int | None = None,
    ) -> None:
        fw_nodes_by_name = {node["name"]: node for node in fw_nodes}
        fw_outputs = cls._output_args(fw_gm)
        bw_placeholders = [node for node in bw_gm.graph.nodes if node.op == "placeholder"]
        if not fw_outputs or not bw_placeholders:
            return

        tangent_placeholders = [p for p in bw_placeholders if "tangent" in p.name]
        if tangent_placeholders:
            bw_saved = [p for p in bw_placeholders if "tangent" not in p.name]
            bw_grad_inputs = tangent_placeholders
        else:
            if num_real_outputs is None:
                n_grad_inputs = sum(1 for p in bw_placeholders if "tangent" in p.name)
            else:
                n_grad_inputs = num_real_outputs
            n_saved = len(bw_placeholders) - n_grad_inputs
            if n_saved < 0:
                return
            bw_saved = bw_placeholders[:n_saved]
            bw_grad_inputs = bw_placeholders[n_saved:]

        user_output_indices = cls._match_user_output_indices(
            fw_outputs,
            getattr(source, "forward_real_output", None),
            getattr(source, "forward_user_output", None),
        )
        used_fw_names: set[str] = set()
        used_bw_names: set[str] = set()

        fw_output_nodes = [arg for arg in fw_outputs if isinstance(arg, Node)]
        fw_output_nodes_by_name = {node.name: node for node in fw_output_nodes}

        for bw_ph in bw_saved:
            fw_node = fw_output_nodes_by_name.get(bw_ph.name)
            if fw_node is None:
                continue
            try:
                cls._assert_link_shape_compatible(fw_node, bw_ph)
            except ValueError:
                continue
            cls._append_backward_user(fw_nodes_by_name, fw_node, bw_ph)
            used_fw_names.add(fw_node.name)
            used_bw_names.add(bw_ph.name)

        user_output_index_set = set(user_output_indices or [])
        value_matched_saved = cls._match_saved_output_nodes(
            fw_outputs,
            bw_saved,
            source,
            reserved_indices=user_output_index_set,
        )
        for bw_ph in bw_saved:
            if bw_ph.name in used_bw_names:
                continue
            fw_node = value_matched_saved.get(bw_ph.name)
            if fw_node is None:
                continue
            try:
                cls._assert_link_shape_compatible(fw_node, bw_ph)
            except ValueError:
                continue
            cls._append_backward_user(fw_nodes_by_name, fw_node, bw_ph)
            used_fw_names.add(fw_node.name)
            used_bw_names.add(bw_ph.name)

        if user_output_indices is not None:
            real_outputs = [
                fw_outputs[idx]
                for idx in user_output_indices
                if idx < len(fw_outputs)
            ]
        else:
            n_grad_inputs = num_real_outputs if num_real_outputs is not None else len(bw_grad_inputs)
            n_saved = len(bw_saved)
            n_mutations = max(0, len(fw_outputs) - n_grad_inputs - n_saved)
            real_outputs = fw_outputs[n_mutations:n_mutations + n_grad_inputs]

        real_output_nodes = []
        for arg in real_outputs:
            if not isinstance(arg, Node):
                continue
            if arg.name in used_fw_names:
                continue
            real_output_nodes.append(arg)
            used_fw_names.add(arg.name)

        remaining_saved_nodes = [
            arg
            for idx, arg in enumerate(fw_outputs)
            if isinstance(arg, Node)
            and arg.name not in used_fw_names
            and idx not in user_output_index_set
        ]
        remaining_saved_placeholders = [
            bw_ph for bw_ph in bw_saved
            if bw_ph.name not in used_bw_names
        ]

        non_tensor_saved = [node for node in remaining_saved_nodes if not cls._is_tensor_output(node)]
        tensor_saved = [node for node in remaining_saved_nodes if cls._is_tensor_output(node)]
        split_at = len(non_tensor_saved)
        bw_saved_non_tensor = remaining_saved_placeholders[:split_at]
        bw_saved_tensor = remaining_saved_placeholders[split_at:]

        for fw_node, bw_ph in zip(non_tensor_saved, bw_saved_non_tensor):
            try:
                cls._assert_link_shape_compatible(fw_node, bw_ph)
            except ValueError:
                continue
            cls._append_backward_user(fw_nodes_by_name, fw_node, bw_ph)
        for fw_node, bw_ph in zip(tensor_saved, bw_saved_tensor):
            try:
                cls._assert_link_shape_compatible(fw_node, bw_ph)
            except ValueError:
                continue
            cls._append_backward_user(fw_nodes_by_name, fw_node, bw_ph)

        for fw_node, bw_ph in zip(real_output_nodes, bw_grad_inputs):
            try:
                cls._assert_link_shape_compatible(fw_node, bw_ph)
            except ValueError:
                continue
            cls._append_backward_user(fw_nodes_by_name, fw_node, bw_ph)

    _output_nodes = _output_args

    @classmethod
    def _annotate_backward_grad_targets(
        cls,
        fw_nodes: list[dict[str, Any]],
        bw_nodes: list[dict[str, Any]],
        bw_gm: GraphModule,
        fw_gm: GraphModule,
        capture: Any | None = None,
    ) -> None:
        fw_placeholders = [node for node in fw_gm.graph.nodes if node.op == "placeholder"]
        bw_returns = cls._output_nodes(bw_gm)
        if not fw_placeholders or not bw_returns:
            return

        fw_nodes_by_name = {node["name"]: node for node in fw_nodes}
        bw_nodes_by_name = {node["name"]: node for node in bw_nodes}
        primal_map = _build_primal_map(fw_gm, capture) if capture is not None else {}
        raw_primal_names = list(getattr(capture, "primal_names", []) or [])
        param_names = set(getattr(capture, "param_names", []) or [])
        buffer_names = set(getattr(capture, "buffer_names", []) or [])

        for idx, ret in enumerate(bw_returns):
            if idx >= len(fw_placeholders):
                break
            if not isinstance(ret, Node):
                continue
            fw_ph = fw_placeholders[idx]
            cls._assert_grad_shape_compatible(ret, fw_ph)
            entry = bw_nodes_by_name.get(ret.name)
            if entry is None:
                continue
            entry["grad_of"] = fw_ph.name
            if fw_ph.name in primal_map:
                entry["grad_of_display"] = primal_map[fw_ph.name]
            if idx < len(raw_primal_names) and raw_primal_names[idx] is not None:
                raw_name = raw_primal_names[idx]
                entry["grad_of_param"] = raw_name
                if raw_name in param_names:
                    entry["grad_of_kind"] = "parameter"
                elif raw_name in buffer_names:
                    entry["grad_of_kind"] = "buffer"
                else:
                    entry["grad_of_kind"] = "input"
                fw_entry = fw_nodes_by_name.get(fw_ph.name)
                if fw_entry is not None:
                    cls._append_unique(fw_entry, "backward_grads", ret.name)

    @classmethod
    def _annotate_forward_param_nodes(
        cls,
        fw_nodes: list[dict[str, Any]],
        fw_gm: GraphModule,
        capture: Any | None,
    ) -> None:
        if capture is None:
            return
        fw_placeholders = [node for node in fw_gm.graph.nodes if node.op == "placeholder"]
        fw_nodes_by_name = {node["name"]: node for node in fw_nodes}
        primal_map = _build_primal_map(fw_gm, capture)
        raw_primal_names = list(getattr(capture, "primal_names", []) or [])
        param_names = set(getattr(capture, "param_names", []) or [])
        buffer_names = set(getattr(capture, "buffer_names", []) or [])

        for idx, fw_ph in enumerate(fw_placeholders):
            entry = fw_nodes_by_name.get(fw_ph.name)
            if entry is None:
                continue
            if fw_ph.name in primal_map:
                entry["param_display"] = primal_map[fw_ph.name]
            if idx >= len(raw_primal_names) or raw_primal_names[idx] is None:
                continue
            raw_name = raw_primal_names[idx]
            entry["param_name"] = raw_name
            if raw_name in param_names:
                entry["param_kind"] = "parameter"
            elif raw_name in buffer_names:
                entry["param_kind"] = "buffer"
            else:
                entry["param_kind"] = "input"

    @classmethod
    def _annotate_optimizer_links(
        cls,
        fw_nodes: list[dict[str, Any]],
        bw_nodes: list[dict[str, Any]] | None,
        opt_nodes: list[dict[str, Any]],
        fw_gm: GraphModule,
        opt_gm: GraphModule,
        capture: Any | None,
        optimizer_source: Any | None,
    ) -> None:
        slot_info = cls._get_optimizer_slot_info(optimizer_source)
        opt_placeholders = [node for node in opt_gm.graph.nodes if node.op == "placeholder"]
        fw_placeholders = [node for node in fw_gm.graph.nodes if node.op == "placeholder"]
        fw_nodes_by_name = {node["name"]: node for node in fw_nodes}
        bw_nodes_by_name = {node["name"]: node for node in (bw_nodes or [])}
        opt_nodes_by_name = {node["name"]: node for node in opt_nodes}
        primal_map = _build_primal_map(fw_gm, capture) if capture is not None else {}

        raw_to_fw_placeholder: dict[str, Node] = {}
        raw_primal_names = list(getattr(capture, "primal_names", []) or [])
        for idx, fw_ph in enumerate(fw_placeholders):
            if idx < len(raw_primal_names) and raw_primal_names[idx] is not None:
                raw_to_fw_placeholder[raw_primal_names[idx]] = fw_ph

        raw_to_bw_grad: dict[str, str] = {}
        for node in bw_nodes or []:
            raw_name = node.get("grad_of_param")
            if raw_name:
                raw_to_bw_grad[raw_name] = node["name"]

        for idx, opt_ph in enumerate(opt_placeholders):
            if idx >= len(slot_info):
                continue
            info = slot_info[idx]
            entry = opt_nodes_by_name.get(opt_ph.name)
            if entry is None:
                continue
            role = info.get("role")
            if role:
                entry["optimizer_role"] = role
            if info.get("state_key") is not None:
                entry["optimizer_state_key"] = info["state_key"]
            raw_name = info.get("param_name")
            if not raw_name:
                continue

            entry["param_name"] = raw_name
            fw_ph = raw_to_fw_placeholder.get(raw_name)
            if fw_ph is not None:
                entry["forward_param"] = fw_ph.name
                if fw_ph.name in primal_map:
                    entry["param_display"] = primal_map[fw_ph.name]
                fw_entry = fw_nodes_by_name.get(fw_ph.name)
                if fw_entry is not None:
                    if role == "param":
                        cls._append_unique(fw_entry, "optimizer_users", opt_ph.name)
                    elif role == "grad":
                        cls._append_unique(fw_entry, "optimizer_grad_users", opt_ph.name)
                    elif role == "state":
                        cls._append_unique(fw_entry, "optimizer_state_users", opt_ph.name)
                if role in {"param", "grad"}:
                    cls._assert_optimizer_param_shape_compatible(opt_ph, fw_ph)

            bw_grad = raw_to_bw_grad.get(raw_name)
            if bw_grad:
                entry["backward_grad"] = bw_grad
                bw_entry = bw_nodes_by_name.get(bw_grad)
                if bw_entry is not None:
                    if role == "grad":
                        cls._append_unique(bw_entry, "optimizer_users", opt_ph.name)
                    elif role == "param":
                        cls._append_unique(bw_entry, "optimizer_param_users", opt_ph.name)
                    elif role == "state":
                        cls._append_unique(bw_entry, "optimizer_state_users", opt_ph.name)

    @classmethod
    def _graph_to_json(
        cls,
        gm: GraphModule,
    ) -> dict[str, Any]:
        records = GraphRecord.from_module(gm)
        return {"nodes": [node.viewer_json() for node in records.nodes], "code": gm.code}

    def to_json(
        self,
        backward_source: CapturedGraph | GraphModule | None = None,
        optimizer_source: Any | None = None,
    ) -> dict:
        """Export graph JSON, or a combined forward/backward/optimizer JSON when requested."""
        self._warn_if_multi_fragment(backward_source, where="to_json")
        fw_data = self._graph_to_json(self.gm)
        bw_gm = self._unwrap_backward_graph(backward_source)
        bw_data = self._graph_to_json(bw_gm) if bw_gm is not None else None
        opt_source = optimizer_source
        if opt_source is None and hasattr(backward_source, "optimizer_capture"):
            opt_source = backward_source
        opt_gm = self._unwrap_optimizer_graph(opt_source)
        opt_data = self._graph_to_json(opt_gm) if opt_gm is not None else None
        self._annotate_graph_data(
            fw_data, bw_data, opt_data, bw_gm, opt_gm,
            backward_source, opt_source,
        )

        if bw_data is None and opt_data is None:
            return fw_data

        result = {"forward": fw_data}
        if bw_data is not None:
            result["backward"] = bw_data
        if opt_data is not None:
            result["optimizer"] = opt_data
        return result

    def save_json(
        self,
        path: str,
        backward_source: CapturedGraph | GraphModule | None = None,
        optimizer_source: Any | None = None,
    ) -> Path:
        """Save graph as JSON."""
        p = Path(path)
        p.write_text(json.dumps(
            self.to_json(
                backward_source=backward_source,
                optimizer_source=optimizer_source,
            ),
            indent=2,
        ), encoding="utf-8")
        return p



def _encode_h5_payload(h5_path: str) -> tuple[dict[str, Any], dict[str, str]]:
    """(gzipped b64 payload dict, node -> H5 path map) from the dump's tg_opdump records: node ->
    /tensors/<name>, section:node -> its group link."""
    import base64
    import gzip

    # Gzip before base64: HDF5 metadata is repetitive and the 33% base64 expansion shrinks too. The
    # viewer inflates with DecompressionStream; plain-string embeds from older files still work.
    raw = Path(h5_path).read_bytes()
    gz = gzip.compress(raw, compresslevel=6)
    b64 = base64.b64encode(gz).decode("ascii")
    payload: dict[str, Any] = {"gzip": True, "data": b64}

    node_map: dict[str, str] = {}
    try:
        import tg_opdump

        with tg_opdump.open(h5_path) as d:
            prefixes = d.namespace_prefixes or {"forward": "fw__", "backward": "bw__"}
            for tname in d.tensor_keys:
                node_map[tname] = f"/tensors/{tname}"
                original = d.info(tname).attrs.get("original_name", "")
                if original:
                    for sec_name, pref in prefixes.items():
                        if pref and tname.startswith(pref):
                            node_map[f"{sec_name}:{original}"] = f"/tensors/{tname}"
                            break

            # The records carry the browse link names, so nothing walks the tree; the first link of a tensor wins.
            for sec in d.sections:
                for g in sorted(d.records.get(sec, ()), key=lambda g: g.name):
                    containers = [(g.name, g.links)] + sorted(
                        (f"{g.name}/{op.key}", op.links)
                        for op in g.ops if op.key is not None)
                    for cpath, links in containers:
                        for item in sorted(links):
                            if not item.startswith(("output::", "input::")):
                                continue
                            orig = d.info(links[item]).attrs.get(
                                "original_name", "")
                            if orig and f"{sec}:{orig}" not in node_map:
                                node_map[f"{sec}:{orig}"] = \
                                    f"/{sec}/{cpath}/{item}"
    except Exception as e:
        logger.warning("Failed to parse HDF5 file %s: %s. Tensor links will be unavailable.", h5_path, e)

    return payload, node_map


def _encode_h5(h5_path: str) -> tuple[str, dict[str, str]]:
    """_encode_h5_payload with the payload as JSON text."""
    payload, node_map = _encode_h5_payload(h5_path)
    return json.dumps(payload), node_map



_h5web_bundle_cache: tuple[str, str] | None = None


def _load_h5web_bundle() -> tuple[str, str]:
    global _h5web_bundle_cache
    if _h5web_bundle_cache is None:
        bundle_dir = Path(__file__).parent / "h5web_bundle"
        js_path = bundle_dir / "h5web_bundle.js"
        css_path = bundle_dir / "h5web_styles.css"
        if not js_path.exists():
            import warnings
            warnings.warn(
                f"h5web bundle not found at {js_path}. "
                "Run: cd torch_graph/h5web_bundle && npm install && npx esbuild entry.js "
                "--bundle --format=iife --outfile=h5web_bundle.js --loader:.wasm=binary "
                '--define:process.env.NODE_ENV="\'production\'" --minify'
            )
            _h5web_bundle_cache = ("", "")
            return _h5web_bundle_cache
        notices_path = bundle_dir / "h5web.txt"
        if not notices_path.exists():
            # The bundle is third-party code, embedded only together with its notices; without
            # them the page loads H5Web from a CDN when it is opened.
            _h5web_bundle_cache = ("", "")
            return _h5web_bundle_cache
        js_content = js_path.read_text(encoding="utf-8")
        css_content = css_path.read_text(encoding="utf-8") if css_path.exists() else ""
        notices = html_module.escape(notices_path.read_text(encoding="utf-8"))
        js_tag = (f"<script>{js_content}</script>\n"
                  '<details id="third-party-notices" hidden><summary>Third-party notices for the '
                  "embedded H5Web viewer</summary><p>This file includes H5Web and its dependencies, "
                  f"which are distributed under the licences below.</p><pre>{notices}</pre></details>")
        css_tag = f"<style>{css_content}</style>" if css_content else ""
        _h5web_bundle_cache = (js_tag, css_tag)
    return _h5web_bundle_cache



_html_template_cache: str | None = None


def _load_html_template() -> str:
    global _html_template_cache
    if _html_template_cache is None:
        template_path = Path(__file__).parent / "viewer_template.html"
        _html_template_cache = template_path.read_text(encoding="utf-8")
    return _html_template_cache
