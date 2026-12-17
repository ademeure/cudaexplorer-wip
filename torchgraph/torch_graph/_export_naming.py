"""Source annotation, primal naming and repeated-module detection for the exporter."""

from __future__ import annotations

import keyword
import os
import re

import torch
from torch.fx import GraphModule, Node

from torch_graph._capture_types import AtenCapture, SourceTrace
from torch_graph._utils import (
    clean_self_path as _clean_self_path,
    param_slot_identifier as _param_slot_identifier,
    parse_stack_trace as _parse_stack_trace,
)
from torch_graph.internal_ir import (
    extract_source_group as _extract_source_group,
    lookup_source_trace as _lookup_source_trace,
)
from torch_graph.uniquify import (
    GroupInstance,
    UniqueGroup,
    _disambiguate_fn_names,
    _match_template_groups,
    _normalize_template_key,
)


def _extract_source_traces_from_graph(gm: GraphModule) -> dict[str, SourceTrace]:
    source_map: dict[str, SourceTrace] = {}

    for node in gm.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue

        st = node.meta.get("stack_trace", "")
        src_fn = node.meta.get("source_fn_stack", [])
        nn_mod = node.meta.get("nn_module_stack", {})

        if not st:
            continue

        key = ""
        if src_fn:
            for item in src_fn:
                if isinstance(item, tuple) and len(item) >= 1:
                    key = item[0]

        if not key:
            key = node.name

        file, line_no, code, fn_name = _parse_stack_trace(st)

        module_path = ""
        module_type = ""
        if nn_mod:
            for _, v in nn_mod.items():
                if isinstance(v, tuple) and len(v) >= 2:
                    module_path = _clean_self_path(v[0])
                    module_type = v[1].__name__ if hasattr(v[1], "__name__") else str(v[1])

        source_map[key] = SourceTrace(
            file=file,
            line=line_no,
            code=code,
            fn_name=fn_name,
            module_path=module_path,
            module_type=module_type,
        )

    return source_map


def _build_primal_map(
    graph_module: GraphModule,
    capture: AtenCapture | None = None,
    frag_primal_names: list[str | None] | None = None,
) -> dict[str, str]:
    primal_map = {}
    graph = graph_module.graph
    placeholders = [n for n in graph.nodes if n.op == "placeholder"]

    if frag_primal_names:
        _map_primals_by_order(primal_map, placeholders, capture,
                              override_names=frag_primal_names)
    elif capture and capture.primal_names:
        _map_primals_by_order(primal_map, placeholders, capture)
    elif capture and (capture.param_names or capture.buffer_names):
        _match_primals_to_params(primal_map, placeholders, capture)
    else:
        _infer_primals_from_consumers(primal_map, placeholders)

    return primal_map


def _map_primals_by_order(
    primal_map: dict[str, str],
    placeholders: list[Node],
    capture: AtenCapture | None,
    override_names: list[str | None] | None = None,
) -> None:
    names = override_names if override_names is not None else (capture.primal_names if capture else [])
    n_names = len(names)
    input_idx = 0
    for i, ph in enumerate(placeholders):
        if i < n_names and names[i] is not None:
            primal_map[ph.name] = f"self.{names[i]}"
        else:
            val = ph.meta.get("val")
            if val is not None and hasattr(val, "shape"):
                shape = list(val.shape)
                primal_map[ph.name] = f"input {shape}"
            else:
                primal_map[ph.name] = f"input_{input_idx}"
            input_idx += 1


def _match_primals_to_params(
    primal_map: dict[str, str],
    placeholders: list[Node],
    capture: AtenCapture,
) -> None:
    known = []
    for name, shape in zip(capture.param_names, capture.param_shapes):
        known.append((f"self.{name}", tuple(shape)))
    for name, shape in zip(capture.buffer_names, capture.buffer_shapes):
        known.append((f"(buffer) self.{name}", tuple(shape)))

    matched_known = set()

    for ph in placeholders:
        val = ph.meta.get("val")
        if val is None or not hasattr(val, "shape"):
            primal_map[ph.name] = "input"
            continue

        ph_shape = tuple(val.shape)
        candidates = [(i, name) for i, (name, shape) in enumerate(known)
                      if shape == ph_shape and i not in matched_known]

        if len(candidates) == 1:
            idx, param_name = candidates[0]
            matched_known.add(idx)
            primal_map[ph.name] = param_name
        elif len(candidates) == 0:
            primal_map[ph.name] = f"input {list(ph_shape)}"

    # Second pass: for ambiguous shapes, use consumer metadata to disambiguate
    for ph in placeholders:
        if ph.name in primal_map:
            continue

        val = ph.meta.get("val")
        ph_shape = tuple(val.shape) if hasattr(val, "shape") else ()
        candidates = [(i, name) for i, (name, shape) in enumerate(known)
                      if shape == ph_shape and i not in matched_known]

        if not candidates:
            primal_map[ph.name] = f"input {list(ph_shape)}"
            continue

        consumer_module = ""
        for user in ph.users:
            nn_mod = user.meta.get("nn_module_stack", {})
            if nn_mod:
                for _, v in nn_mod.items():
                    if isinstance(v, tuple) and len(v) >= 2:
                        consumer_module = _clean_self_path(v[0], keep_self=False)
                break

        best = None
        for idx, param_name in candidates:
            clean = param_name.replace("self.", "")
            if consumer_module and consumer_module in clean:
                best = (idx, param_name)
                break

        if best:
            matched_known.add(best[0])
            primal_map[ph.name] = best[1]
        else:
            idx, param_name = candidates[0]
            matched_known.add(idx)
            primal_map[ph.name] = param_name


def _infer_primals_from_consumers(
    primal_map: dict[str, str],
    placeholders: list[Node],
) -> None:
    for ph in placeholders:
        val = ph.meta.get("val")
        shape = list(val.shape) if hasattr(val, "shape") else []

        module_path = ""
        for user in ph.users:
            nn_mod = user.meta.get("nn_module_stack", {})
            if nn_mod:
                for _, v in nn_mod.items():
                    if isinstance(v, tuple) and len(v) >= 2:
                        module_path = v[0]
                break

        if module_path:
            clean_path = _clean_self_path(module_path)
            primal_map[ph.name] = clean_path
        else:
            primal_map[ph.name] = f"input {shape}"




def _group_key(node: Node) -> str:
    mod_path, mod_type, src_fn = _extract_source_group(node)
    if mod_path:
        return mod_path
    if src_fn:
        return f"::{src_fn}"
    return ""


def _format_group_header(
    mod_path: str,
    mod_type: str,
    src_fn: str,
    source_trace: SourceTrace | None = None,
    is_backward: bool = False,
    common_source_dir: str | None = None,
) -> list[str]:
    lines = []

    if mod_path:
        clean = _clean_self_path(mod_path)
    else:
        clean = ""

    if clean and mod_type:
        label = f"{clean} ({mod_type})"
    elif clean:
        label = clean
    elif src_fn:
        label = src_fn
    else:
        return []

    if is_backward:
        mod_short = clean.rsplit(".", 1)[-1] if clean else src_fn
        if mod_type:
            label = f"grad of {clean} ({mod_type}) → d_loss/d_{mod_short}"
        else:
            label = f"grad of {label}"

    lines.append(label)

    if source_trace:
        if source_trace.file and source_trace.line:
            fpath = _shorten_source_path(source_trace.file, common_source_dir)
            lines.append(f"{fpath}:{source_trace.line}")
        if source_trace.code:
            lines.append(source_trace.code)

    return lines


def _shorten_source_path(path: str, common_source_dir: str | None = None) -> str:
    if "/dist-packages/" in path:
        parts = path.split("/")
        try:
            idx = parts.index("dist-packages")
        except ValueError:
            idx = -1
        if idx > 0:
            start = max(1, idx - 1)
            return "/".join(parts[start:])
    if not path or not common_source_dir:
        return path
    try:
        rel = os.path.relpath(path, common_source_dir)
    except ValueError:
        return path
    if rel == os.curdir or rel.split(os.sep, 1)[0] == os.pardir:   # "..x" is a name
        return path
    return rel.replace(os.sep, "/")


def _format_compact_source_comments(
    source_trace: SourceTrace | None,
    common_source_dir: str | None = None,
) -> list[str]:
    if source_trace is None:
        return []

    lines = []
    if source_trace.file and source_trace.line:
        lines.append(f"{_shorten_source_path(source_trace.file, common_source_dir)}:{source_trace.line}")
    if source_trace.code:
        lines.append(source_trace.code)
    return lines


def _is_symbolic_dim(dim) -> bool:
    try:
        from torch.fx.experimental.symbolic_shapes import is_concrete_int
        return not is_concrete_int(dim)
    except ImportError:
        return isinstance(dim, torch.SymInt)


def _graph_has_symbolic_shapes(graph_module: GraphModule) -> bool:
    for node in graph_module.graph.nodes:
        val = node.meta.get("val")
        if val is not None and isinstance(val, torch.Tensor) and hasattr(val, "shape"):
            for dim in val.shape:
                if _is_symbolic_dim(dim):
                    return True
    return False


def _get_symbolic_dim_names(graph_module: GraphModule) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for node in graph_module.graph.nodes:
        val = node.meta.get("val")
        if val is not None and isinstance(val, torch.Tensor) and hasattr(val, "shape"):
            for dim in val.shape:
                if _is_symbolic_dim(dim):
                    s = str(dim)
                    if s not in seen:
                        seen.add(s)
                        result.append(s)
    return sorted(result)


def _module_path_to_short(mod_path: str) -> str:
    clean = _clean_self_path(mod_path, keep_self=False)
    parts = clean.split(".")
    skip = {"transformer", "model", "encoder", "decoder", "backbone", "module", "layers", "self"}
    while parts and parts[0].lower() in skip:
        parts = parts[1:]
    if not parts:
        return ""
    collapsed: list[str] = []
    for p in parts:
        if p.isdigit() and collapsed:
            collapsed[-1] = collapsed[-1] + p
        else:
            collapsed.append(p)
    collapsed = collapsed[-3:]
    return "_".join(collapsed)


def _derive_named_intermediate(node: Node, source_map: dict[str, SourceTrace] | None = None) -> str | None:
    mod_path, mod_type, src_fn = _extract_source_group(node)

    target = node.target
    if hasattr(target, "name") and callable(target.name):
        try:
            raw = target.name()
            if "::" in raw:
                op_short = raw.split("::")[-1].split(".")[0]
            else:
                op_short = raw.split(".")[-1]
        except Exception:
            op_short = str(target).split(".")[-1]
    elif hasattr(target, "__name__"):
        op_short = target.__name__
    else:
        op_short = str(target).split(".")[-1]

    is_backward = "fwd_nn_module_stack" in node.meta and "nn_module_stack" not in node.meta
    prefix = "grad_" if is_backward else ""

    name = None
    if mod_path:
        mod_short = _module_path_to_short(mod_path)
        if mod_short:
            name = f"{prefix}{mod_short}_{op_short}"
        else:
            clean = _clean_self_path(mod_path, keep_self=False)
            parts = clean.split(".")
            mod_short = parts[-1] if parts else ""
            if mod_short:
                name = f"{prefix}{mod_short}_{op_short}"
    elif src_fn:
        name = f"{prefix}{src_fn}_{op_short}"

    # Module names can carry arbitrary characters (torchvision RegNet uses
    # "block1-0"; nn.ModuleDict accepts any key), so sanitize everything —
    # otherwise the exported script is a SyntaxError.
    if name and not name.isidentifier():
        name = re.sub(r"[^0-9a-zA-Z_]", "_", name)
    if name and (name[0].isdigit() or keyword.iskeyword(name)):
        name = f"l{name}"

    return name


def _sanitize_primal_names(
    graph_nodes,
    primal_map: dict[str, str],
    used_names: set[str] | None = None,
) -> dict[str, str]:
    remap = {}
    used = set(used_names) if used_names else set()
    for node in graph_nodes:
        if node.op != "placeholder" or node.name not in primal_map:
            continue
        human = primal_map[node.name]
        sanitized = _param_slot_identifier(human)
        if sanitized.startswith("input"):
            sanitized = re.sub(r'_+$', '', sanitized)
            if sanitized == "input":
                sanitized = node.name
        base = sanitized
        counter = 0
        while sanitized in used:
            counter += 1
            sanitized = f"{base}_{counter}"
        remap[node.name] = sanitized
        used.add(sanitized)
    return remap


def _module_call_suffix(key: object) -> str:
    """The ``@N`` key suffix is the only thing telling two calls of one module apart; dropping it
    merges them (UnboundLocalError)."""
    if isinstance(key, str):
        head, sep, tail = key.rpartition("@")
        if sep and tail.isdigit():
            return "@" + tail
    return ""


def _compute_node_top_module(node: Node) -> tuple[str, str, str] | None:
    nn_mod = node.meta.get("nn_module_stack") or node.meta.get("fwd_nn_module_stack", {})
    if not nn_mod:
        return None

    best = None
    for _k, v in nn_mod.items():
        if not (isinstance(v, tuple) and len(v) >= 2):
            continue
        raw_path = v[0] + _module_call_suffix(_k)
        mod_type_obj = v[1]
        mod_type = mod_type_obj.__name__ if hasattr(mod_type_obj, "__name__") else str(mod_type_obj)
        clean = _clean_self_path(raw_path)
        parts = clean.split(".")
        for i, p in enumerate(parts):
            if p.isdigit() and i >= 2:
                top_path = ".".join(parts[:i + 1])
                instance_idx = p
                return (top_path, instance_idx, mod_type)
            if p.isdigit() and i >= 1:
                top_path = ".".join(parts[:i + 1])
                instance_idx = p
                best = (top_path, instance_idx, mod_type)
    return best


def _compute_all_module_levels(node: Node) -> list[tuple[str, str, str]]:
    """Every (path, instance, type) level at and below the first numerically indexed module."""
    nn_mod = node.meta.get("nn_module_stack") or node.meta.get("fwd_nn_module_stack", {})
    if not nn_mod:
        return []

    results: list[tuple[str, str, str]] = []
    base_idx: str | None = None
    base_depth: int | None = None

    for _k, v in nn_mod.items():
        if not (isinstance(v, tuple) and len(v) >= 2):
            continue
        raw_path = v[0] + _module_call_suffix(_k)
        mod_type_obj = v[1]
        mod_type = mod_type_obj.__name__ if hasattr(mod_type_obj, "__name__") else str(mod_type_obj)
        clean = _clean_self_path(raw_path)
        parts = clean.split(".")

        if base_idx is None:
            for i, p in enumerate(parts):
                if p.isdigit() and i >= 1:
                    base_idx = p
                    base_depth = i
                    results.append((clean, base_idx, mod_type))
                    break
        else:
            # A sub-module counts only under the same numerically indexed parent.
            if len(parts) > base_depth and parts[base_depth] == base_idx:
                results.append((clean, base_idx, mod_type))

    return results


def _build_body_annotations(
    tmpl_ir_nodes: list[dict],
    fx_by_name: dict[str, Node],
    source_map: dict | None,
) -> dict[str, list[str]]:
    body_annotations: dict[str, list[str]] = {}
    group_key = None
    for ir_node in tmpl_ir_nodes:
        if not ir_node.get("python"):
            continue
        node = fx_by_name.get(ir_node["name"])
        if node is None:
            continue
        mod_path, source_type, src_fn = _extract_source_group(node)
        trace = _lookup_source_trace(mod_path, src_fn, source_map) if source_map else None
        compact = []
        key = None
        if mod_path:
            key = ("module", _group_key(node))
        elif trace:
            compact = _format_compact_source_comments(trace, None)
            key = ("source", _shorten_source_path(trace.file, None) if trace.file else "",
                   trace.line, trace.code)
        elif src_fn:
            key = ("source_fn", src_fn)
        if key and key != group_key:
            group_key = key
            headers = compact or _format_group_header(
                mod_path, source_type, src_fn, trace,
                is_backward=False, common_source_dir=None)
            if headers:
                body_annotations[node.name] = [""] + [f"    # {line}" for line in headers]
    return body_annotations


def _detect_unique_groups(
    compute_nodes: list[Node],
    ir_nodes_by_name: dict[str, dict],
    name_remap: dict[str, str],
    source_map: dict | None,
    is_backward: bool,
    *,
    max_depth: int = -1,
    min_ops: int = 0,
    strategy: str = "module",
) -> list[UniqueGroup]:
    """Group structurally identical repeated module instances, shallowest first (deepest first for
    both_nested)."""
    if not compute_nodes:
        return []
    is_nested = strategy == "both_nested"

    all_templates: dict[str, dict[str, list[dict]]] = {}  # template -> {idx -> [ir_nodes]}
    all_types: dict[str, str] = {}  # template -> module_type
    # template -> {idx -> [names]} of compute nodes with no IR entry. They join no body, but as in
    # the old FX-node grouping they register their instance (group order), can start it (instance
    # order, so the template), set the module type and the depth limit, and take their instance's
    # call site in the dead-local plan.
    no_ir_names: dict[str, dict[str, list[str]]] = {}

    for node in compute_nodes:
        ir_node = ir_nodes_by_name.get(node.name)
        for top_path, instance_idx, mod_type in _compute_all_module_levels(node):
            template = _normalize_template_key(top_path)
            inst_ir = all_templates.setdefault(template, {}).setdefault(instance_idx, [])
            if node.name in ir_nodes_by_name:
                inst_ir.append(ir_node)
            else:
                no_ir_names.setdefault(template, {}).setdefault(instance_idx, []).append(node.name)
            if template not in all_types:
                all_types[template] = mod_type

    if not all_templates:
        return []

    if is_nested:
        # both_nested: deepest first (extract leaf functions), then shallowest
        sorted_templates = sorted(all_templates.keys(), key=lambda t: (-t.count("."), t))
    else:
        # Normal: shallowest first so top-level groups are tried first
        sorted_templates = sorted(all_templates.keys(), key=lambda t: (t.count("."), t))

    min_depth = min(t.count(".") for t in all_templates)
    depth_limit = (min_depth + max_depth - 1) if max_depth > 0 else None

    # Precompute loop-invariant graph lookups once instead of per-group.
    node_pos = {node.name: i for i, node in enumerate(compute_nodes)}
    usage = {node.name: {user.name for user in node.users} for node in compute_nodes}
    fx_by_name = {node.name: node for node in compute_nodes}
    ir_by_name = dict(ir_nodes_by_name)

    from torch_graph.internal_ir import placeholder_annotation, tensor_meta
    for node in compute_nodes[0].graph.nodes:
        if node.op == "placeholder":
            annotation = placeholder_annotation(node)
            meta = tensor_meta(node.meta.get("val"))
            if meta:
                annotation = f"{meta['dtype'].split('.')[-1]}[{', '.join(str(s) for s in meta['shape'])}]"
            ir_by_name[node.name] = {"annotation": annotation}

    groups: list[UniqueGroup] = []
    extracted_nodes: set[str] = set()  # nodes already in a group — skip at other levels
    _match_template_groups(
        all_templates, all_types, "module",
        None if is_nested else depth_limit,
        usage=usage,
        node_positions=node_pos,
        ir_by_name=ir_by_name,
        ir_returns=[],
        name_remap=name_remap,
        extracted=extracted_nodes,
        groups=groups,
        min_ops=min_ops,
        keys=sorted_templates,
        body_annotations_fn=lambda tmpl_ir: _build_body_annotations(tmpl_ir, fx_by_name, source_map),
        # Stride comments belong to the exporter; serialized-IR callers retain their policy.
        stride_comments=True,
        no_ir_names=no_ir_names,
    )
    _disambiguate_fn_names(groups)
    return groups


def _generate_unique_fn_def(group: UniqueGroup) -> str:
    lines: list[str] = []

    params_parts: list[str] = []
    for p in group.params:
        ann = f": '{p['annotation']}'" if p.get("annotation") else ""
        params_parts.append(f"    {p['name']}{ann},")

    if group.returns:
        ret_anns = []
        for r in group.returns:
            if r.get("annotation"):
                ret_anns.append(f"'{r['annotation']}'")
            else:
                ret_anns.append("...")
        ret_annotation = f" -> tuple[{', '.join(ret_anns)}]"
    else:
        ret_annotation = ""

    lines.append(f"def {group.fn_name}(")
    lines.extend(params_parts)
    lines.append(f"){ret_annotation}:")

    lines.append(group.body_code)

    return "\n".join(lines)


def _generate_call_site(
    group: UniqueGroup,
    instance: GroupInstance,
    name_remap: dict[str, str],
) -> list[str]:
    lines: list[str] = []

    inp_map = instance.input_map
    out_map = instance.output_map

    if group.returns:
        out_names = list(out_map.values())
        if len(out_names) <= 3:
            lhs = f"({', '.join(out_names)},)"
            lines.append(f"    {lhs} = {group.fn_name}(")
        else:
            lines.append("    (")
            for name in out_names:
                lines.append(f"        {name},")
            lines.append(f"    ) = {group.fn_name}(")
    else:
        lines.append(f"    {group.fn_name}(")

    for p in group.params:
        param_name = p["name"]
        actual = inp_map.get(param_name, param_name)
        lines.append(f"        {param_name}={actual},")
    lines.append("    )")

    return lines


def _graph_name_remap(graph, named_intermediates, primal_map, source_map):
    name_remap: dict[str, str] = {}
    # Reserve every node name, not just placeholders: a derived name equal to another node's raw
    # name makes two capture keys share one local, so the verifier checks the wrong tensor.
    reserved: set[str] = {"_tg_record", "globals", "locals"}
    reserved.update(node.name for node in graph.nodes)
    if named_intermediates:
        used_names: set[str] = set(reserved)
        for node in graph.nodes:
            if node.op in ("placeholder", "output"):
                continue
            derived = _derive_named_intermediate(node, source_map)
            if derived:
                base = derived
                candidate = base
                counter = 0
                # a node may keep its own raw name; it may not take another's
                while candidate in used_names and candidate != node.name:
                    counter += 1
                    candidate = f"{base}_{counter}"
                name_remap[node.name] = candidate
                used_names.add(candidate)

    if primal_map:
        primal_remap = _sanitize_primal_names(
            graph.nodes, primal_map, set(name_remap.values()) | reserved)
        name_remap.update(primal_remap)

    return name_remap


def _unique_groups_from_ir(graph_module, ir_graph, primal_map=None, source_map=None):
    graph = graph_module.graph
    name_remap = _graph_name_remap(graph, True, primal_map, source_map)
    compute_nodes = [node for node in graph.nodes if node.op not in ("placeholder", "output")]
    return _detect_unique_groups(
        compute_nodes, {node["name"]: node for node in ir_graph["nodes"]},
        name_remap, source_map, False,
    )
