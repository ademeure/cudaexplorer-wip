"""Lossless JSON IR for FX/AOT graphs."""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

import torch

from torch_graph.export import _build_primal_map
from torch_graph.internal_ir import graph_to_ir, ir_graph_to_python

logger = logging.getLogger(__name__)


def _capture_records(capture, phase, graphs):
    records = getattr(capture, phase + "_records", None)
    if not records:
        if getattr(capture, "_" + phase + "_records", None) or (
            phase == "backward" and graphs and (getattr(capture, "forward_records", None)
                                                or getattr(capture, "_forward_records", None))
        ):
            raise ValueError(f"Incoherent {phase} capture records")
        return None
    if len(records) != len(graphs) or any(
        getattr(record, "graph", None) is not graph for record, graph in zip(records, graphs)
    ):
        raise ValueError(f"Incoherent {phase} capture records")
    return records


def _backward_owners(capture, forward, backward):
    records = _capture_records(capture, "backward", backward)
    # Graph-list-only manual captures retain their documented reverse ordering.
    owners = ([len(forward) - 1 - i for i in range(len(backward))] if records is None
              else [getattr(record, "forward_index", None) for record in records])
    if any(type(index) is not int or not 0 <= index < len(forward) for index in owners):
        raise ValueError("Unknown backward forward ownership")
    return owners


def _all_nodes(ir_section: dict[str, Any]) -> list[dict[str, Any]]:
    """Placeholders + nodes; a multi-fragment v2 section (fragments, no flat keys) walks every
    fragment."""
    if "placeholders" in ir_section or "nodes" in ir_section:
        return ir_section.get("placeholders", []) + ir_section.get("nodes", [])
    out: list[dict[str, Any]] = []
    for frag in ir_section.get("fragments", []) or []:
        out.extend(frag.get("placeholders", []))
        out.extend(frag.get("nodes", []))
    return out


def _section_fragments(ir_section: dict[str, Any]) -> list[dict[str, Any]]:
    """A section's fragments (v1/flat is one). Per-fragment-pair annotation needs them: aot reuses
    node names across fragments."""
    frags = ir_section.get("fragments")
    if frags:
        return list(frags)
    if "placeholders" in ir_section or "nodes" in ir_section:
        return [ir_section]
    return []


def _annotate_backward_users_by_name(
    fw_all: list[dict[str, Any]],
    bw_phs: list[dict[str, Any]],
    bw_fragment_idx: int | None = None,
) -> None:
    """Link forward nodes to backward placeholders by name, which aot_autograd keeps identical
    within one fragment pair (never a cross-fragment union). Tangents link to the forward output
    they differentiate."""
    fw_by_name = {n["name"]: n for n in fw_all}
    for bw_ph in bw_phs:
        name = bw_ph["name"]
        if "tangent" in name:
            continue
        fw_node = fw_by_name.get(name)
        if fw_node is None:
            continue
        users = fw_node.setdefault("backward_users", [])
        entry: Any = (
            name if bw_fragment_idx is None
            else {"fragment": bw_fragment_idx, "name": name}
        )
        if entry not in users:
            users.append(entry)


def _annotate_cross_graph_links(result: dict[str, Any], capture: Any, forward_views) -> None:
    from torch_graph.visualizer import GraphVisualizer as GV

    fw_section = result.get("forward")
    bw_section = result.get("backward")
    opt_section = result.get("optimizer")
    fw_frags = _section_fragments(fw_section) if fw_section else []
    bw_frags = _section_fragments(bw_section) if bw_section else []
    if not fw_frags:
        return
    for i, fragment in enumerate(fw_frags):
        try:
            GV._annotate_forward_param_nodes(
                _all_nodes(fragment), capture.forward_graphs[i].graph_module, forward_views[i])
        except Exception as error:
            logger.debug(f"Forward param annotation failed: {error}")

    multi = len(fw_frags) > 1 or len(bw_frags) > 1
    for i, backward in enumerate(bw_frags):
        paired = backward["corresponds_to_forward"]
        fw_nodes = _all_nodes(fw_frags[paired])
        bw_nodes = _all_nodes(backward)
        try:
            _annotate_backward_users_by_name(
                fw_nodes, backward.get("placeholders", []), bw_fragment_idx=i if multi else None)
        except Exception as error:
            logger.debug(f"Backward users annotation failed: {error}")
        try:
            GV._annotate_backward_grad_targets(
                fw_nodes, bw_nodes, capture.backward_graphs[i].graph_module,
                capture.forward_graphs[paired].graph_module, capture=forward_views[paired])
            if multi:
                for node in fw_nodes:
                    if "backward_grads" in node:
                        node["backward_grads"] = [
                            {"fragment": i, "name": name} if isinstance(name, str) else name
                            for name in node["backward_grads"]]
        except Exception as error:
            logger.debug(f"Backward grad targets annotation failed: {error}")

    if opt_section:
        opt_cap = getattr(capture, "optimizer_capture", None)
        if opt_cap and getattr(opt_cap, "forward_graphs", None):
            try:
                GV._annotate_optimizer_links(
                    _all_nodes(fw_section), _all_nodes(bw_section) if bw_section else [],
                    _all_nodes(opt_section), capture.forward_graphs[0].graph_module,
                    opt_cap.forward_graphs[0].graph_module, capture, opt_cap)
            except Exception as error:
                logger.debug(f"Optimizer link annotation failed: {error}")


def graph_to_ir_json(
    graph_module,
    *,
    fn_name: str = "forward",
    capture: Any | None = None,
    source_map: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize a graph as lossless JSON IR."""
    primal_map = _build_primal_map(graph_module, capture) if capture is not None else None
    result = graph_to_ir(
        graph_module,
        fn_name=fn_name,
        placeholder_display_names=primal_map,
        source_map=source_map,
        source_json_fields=True,
    )
    result["schema"] = "torch_graph.ir_json/v1"
    return result


def _unique_groups_to_json(
    capture: Any,
    source_map: dict[str, Any] | None,
    ir_graph: dict[str, Any],
) -> list[dict[str, Any]] | None:
    fg = getattr(capture, "forward_graphs", None)
    if not fg:
        return None
    try:
        from torch_graph._export_naming import _build_primal_map, _unique_groups_from_ir

        gm = fg[0].graph_module
        groups_out = _unique_groups_from_ir(
            gm, ir_graph, primal_map=_build_primal_map(gm, capture),
            source_map=source_map,
        )
        if not groups_out:
            return None
        return [
            {
                "fn_name": g.fn_name,
                "template_key": g.template_key,
                "module_type": g.module_type,
                "num_instances": len(g.instances),
                "instance_indices": [inst.instance_id for inst in g.instances],
                "num_params": len(g.params),
                "num_returns": len(g.returns),
                "params": [{"name": p["name"], "annotation": p.get("annotation", "")} for p in g.params],
                "returns": [{"name": r["name"], "annotation": r.get("annotation", "")} for r in g.returns],
            }
            for g in groups_out
        ]
    except Exception as e:
        logger.debug(f"Unique group extraction for IR JSON failed: {e}")
        return None


def capture_to_ir_json(
    capture: Any,
    *,
    annotate: bool = True,
    include_unique_groups: bool = True,
) -> dict[str, Any]:
    """Serialize a capture as lossless IR JSON (ir_json_bundle/v2), with cross-graph annotations
    and unique groups by default. Single-fragment sections also carry the v1 flat keys; multi-
    fragment ones omit them so old readers fail loudly."""
    result: dict[str, Any] = {"schema": "torch_graph.ir_json_bundle/v2"}
    source_map = getattr(capture, "source_map", None)

    fw_graphs = list(getattr(capture, "forward_graphs", None) or [])
    bw_graphs = list(getattr(capture, "backward_graphs", None) or [])
    n_fw = len(fw_graphs)
    owners = _backward_owners(capture, fw_graphs, bw_graphs)
    records = _capture_records(capture, "forward", fw_graphs)
    forward_views = []
    for i in range(n_fw):
        view = copy.copy(capture) if records is not None else capture
        if records is not None:
            view.primal_names = records[i].primal_names
        forward_views.append(view)
    result["num_fragments"] = n_fw
    opt_cap = getattr(capture, "optimizer_capture", None)
    opt_graphs = list(getattr(opt_cap, "forward_graphs", None) or [])

    for section_name, graphs, owner, fn_name in (
        ("forward", fw_graphs, capture, "forward"),
        ("backward", bw_graphs, capture, "backward"),
        ("optimizer", opt_graphs, opt_cap, "optimizer_step"),
    ):
        if not graphs:
            continue
        fragments = []
        for i, graph in enumerate(graphs):
            fragment = graph_to_ir_json(
                graph.graph_module,
                fn_name=fn_name,
                capture=forward_views[i] if section_name == "forward" else None,
                source_map=getattr(owner, "source_map", None),
            )
            fragment["fragment_idx"] = i
            fragment["graph_id"] = getattr(graph, "graph_id", i)
            if section_name == "backward":
                fragment["corresponds_to_forward"] = owners[i]
            fragments.append(fragment)
        section = {"fragments": fragments}
        slot_info = getattr(opt_cap, "optimizer_slot_info", None) if section_name == "optimizer" else None
        if slot_info:
            section["slot_info"] = slot_info
        # The single-fragment shortcut aliases node dicts so annotations apply
        # to both views. Never expose a flat view of a multi-fragment section.
        if len(fragments) == 1:
            section.update({
                key: value for key, value in fragments[0].items()
                if key not in {"fragment_idx", "graph_id", "corresponds_to_forward"}
            })
            if slot_info:
                section["slot_info"] = slot_info[0]
        result[section_name] = section

    if annotate and "forward" in result:
        try:
            _annotate_cross_graph_links(result, capture, forward_views)
        except Exception as e:
            logger.debug(f"Cross-graph annotation failed: {e}")

    if include_unique_groups:
        fragments = result.get("forward", {}).get("fragments", [])
        ug = _unique_groups_to_json(capture, source_map, fragments[0]) if fragments else None
        if ug:
            result["unique_groups"] = ug

    return result


def save_ir_json(source: Any, path: str | Path, *, annotate: bool = True) -> Path:
    """Save a graph or capture as lossless IR JSON."""
    output_path = Path(path)
    if hasattr(source, "forward_graphs"):
        payload = capture_to_ir_json(source, annotate=annotate)
    elif hasattr(source, "graph_module"):
        payload = graph_to_ir_json(source.graph_module)
    else:
        payload = graph_to_ir_json(source)

    def _default(obj):
        # Dynamic shapes: never int() a SymInt here, which concretizes related symbols globally and would
        # shape-specialize a later export; serialize the expression as a string.
        if isinstance(obj, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            return str(obj)
        try:
            return int(obj)
        except Exception:
            raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    output_path.write_text(json.dumps(payload, indent=2, default=_default))
    return output_path


__all__ = [
    "capture_to_ir_json",
    "graph_to_ir_json",
    "ir_graph_to_python",
    "save_ir_json",
]
