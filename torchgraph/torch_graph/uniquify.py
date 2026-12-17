"""Uniquification over serialized IR dicts (no live graph or H5): repeated module-tree or source-line
groups become one shared function."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field



@dataclass
class GroupInstance:
    """One concrete occurrence of a UniqueGroup."""

    instance_id: str
    input_map: dict[str, str]   # generic_param → actual_node_name
    output_map: dict[str, str]  # generic_return → actual_node_name
    first_node: str             # name of first node (for call site ordering)
    # Every node of the instance. The exporter adds its compute nodes that have no IR entry.
    node_names: list[str] = field(default_factory=list)


@dataclass
class UniqueGroup:
    """A set of structurally identical node sequences detected in the IR."""

    fn_name: str                # snake_case function name
    template_key: str           # e.g. "self.layers.*" or "model.py:74"
    group_type: str             # "module" or "source_line"
    module_type: str            # e.g. "Block" (for module groups)
    instances: list[GroupInstance]  # in graph order; the first is the template
    params: list[dict]          # [{"name": ..., "annotation": ...}, ...]
    returns: list[dict]         # [{"name": ..., "annotation": ...}, ...]
    body_nodes: list[dict]      # IR nodes with genericized names (the template)
    body_code: str              # generated Python for the function body
    all_node_names: set[str] = field(default_factory=set)


@dataclass
class UniqueIR:
    """Result of uniquification: groups + metadata for codegen."""

    groups: list[UniqueGroup]
    grouped_nodes: set[str]     # node names consumed by groups
    call_sites: dict[str, tuple[UniqueGroup, GroupInstance]]  # first_node → (group, inst)



def build_structural_signature(ir_nodes: list[dict]) -> tuple:
    """A hashable signature of a node group: internal refs as ("@", idx), external as ("ext", pos),
    literals as ("lit", v). Equal signatures can share one function."""
    external_index: dict[str, int] = {}
    name_to_idx = {n["name"]: i for i, n in enumerate(ir_nodes)}

    def _normalize_value(v: dict) -> tuple:
        if "node" in v:
            ref = v["node"]
            if ref in name_to_idx:
                return ("@", name_to_idx[ref])
            idx = external_index.get(ref)
            if idx is None:
                idx = len(external_index)
                external_index[ref] = idx
            return ("ext", idx)
        kind = v.get("kind", "")
        if kind in ("list", "tuple"):
            return (kind, tuple(_normalize_value(item) for item in v.get("items", [])))
        if kind == "dict":
            return (kind, tuple(
                (_normalize_value(item["key"]), _normalize_value(item["value"]))
                for item in v.get("items", [])
            ))
        if kind == "slice":
            return ("slice", _normalize_value(v["start"]), _normalize_value(v["stop"]), _normalize_value(v["step"]))
        return ("lit", v.get("value"))

    sig_parts = []
    for ir_node in ir_nodes:
        target = ir_node["target"]
        args_sig = tuple(_normalize_value(a) for a in ir_node.get("args", []))
        kwargs_sig = tuple(
            (k, _normalize_value(v))
            for k, v in sorted(ir_node.get("kwargs", {}).items())
        )
        sig_parts.append((target, args_sig, kwargs_sig))

    return (tuple(sig_parts), len(external_index))



def _normalize_template_key(path: str) -> str:
    parts = path.split(".")
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].isdigit():
            parts[i] = "*"
            break
    return ".".join(parts)


def _extract_instance_idx(path: str) -> str | None:
    for part in path.split("."):
        if part.isdigit():
            return part
    return None


def _instance_disambiguator(module_stack: list[dict]) -> str:
    if not module_stack:
        return ""
    top = module_stack[0]["path"]
    if top.startswith("self."):
        top = top[5:]
    return top



def _group_by_module(
    ir_nodes: list[dict],
) -> tuple[dict[str, dict[str, list[dict]]], dict[str, str]]:
    templates: dict[str, dict[str, list[dict]]] = {}
    template_types: dict[str, str] = {}

    for node in ir_nodes:
        for entry in node.get("module_stack", []):
            path = entry["path"]
            mod_type = entry["type"]
            idx = _extract_instance_idx(path)
            if idx is None:
                continue
            template = _normalize_template_key(path)
            templates.setdefault(template, {}).setdefault(idx, []).append(node)
            if template not in template_types:
                template_types[template] = mod_type

    return templates, template_types


def _group_by_source_line(
    ir_nodes: list[dict],
) -> tuple[dict[str, dict[str, list[dict]]], dict[str, str]]:
    templates: dict[str, dict[str, list[dict]]] = {}
    template_types: dict[str, str] = {}

    for node in ir_nodes:
        src = node.get("source", {})
        mod_stack = node.get("module_stack", [])

        file = src.get("file", "")
        # IR JSON writes line_number; line is the legacy in-memory field.
        line = src.get("line_number", src.get("line", 0))
        mod_path = src.get("module_path", "")
        mod_type = src.get("module_type", "")

        if not file or not line:
            if not mod_path:
                continue
            file = mod_path
            line = 0

        short_file = file.rsplit("/", 1)[-1]
        disambig = _instance_disambiguator(mod_stack)
        idx = _extract_instance_idx(disambig) or "0"

        if disambig:
            key = f"{short_file}:{line}@{disambig}"
        else:
            key = f"{short_file}:{line}"

        templates.setdefault(key, {}).setdefault(idx, []).append(node)
        if key not in template_types:
            template_types[key] = mod_type or short_file

    return templates, template_types



def _build_usage_map(ir_nodes: list[dict]) -> dict[str, set[str]]:
    usage: dict[str, set[str]] = defaultdict(set)

    def _collect_refs(v: dict, consumer: str):
        if "node" in v:
            usage[v["node"]].add(consumer)
            return
        kind = v.get("kind", "")
        if kind in ("list", "tuple"):
            for item in v.get("items", []):
                _collect_refs(item, consumer)
        elif kind == "dict":
            for item in v.get("items", []):
                _collect_refs(item["key"], consumer)
                _collect_refs(item["value"], consumer)
        elif kind == "slice":
            _collect_refs(v["start"], consumer)
            _collect_refs(v["stop"], consumer)
            _collect_refs(v["step"], consumer)

    for node in ir_nodes:
        name = node["name"]
        for arg in node.get("args", []):
            _collect_refs(arg, name)
        for _, kv in node.get("kwargs", {}).items():
            _collect_refs(kv, name)

    return dict(usage)


def _collect_external_refs(
    v: dict, group_names: set[str], ext_list: list[str], ext_seen: set[str],
) -> None:
    if "node" in v:
        ref = v["node"]
        if ref not in group_names and ref not in ext_seen:
            ext_seen.add(ref)
            ext_list.append(ref)
        return
    kind = v.get("kind", "")
    if kind in ("list", "tuple"):
        for item in v.get("items", []):
            _collect_external_refs(item, group_names, ext_list, ext_seen)
    elif kind == "dict":
        for item in v.get("items", []):
            _collect_external_refs(item["key"], group_names, ext_list, ext_seen)
            _collect_external_refs(item["value"], group_names, ext_list, ext_seen)
    elif kind == "slice":
        _collect_external_refs(v["start"], group_names, ext_list, ext_seen)
        _collect_external_refs(v["stop"], group_names, ext_list, ext_seen)
        _collect_external_refs(v["step"], group_names, ext_list, ext_seen)


def _collect_external_inputs(nodes: list[dict], group_names: set[str]) -> list[str]:
    ext_list: list[str] = []
    ext_seen: set[str] = set()
    for ir_node in nodes:
        for arg in ir_node.get("args", []):
            _collect_external_refs(arg, group_names, ext_list, ext_seen)
        for _, kwarg_v in ir_node.get("kwargs", {}).items():
            _collect_external_refs(kwarg_v, group_names, ext_list, ext_seen)
    return ext_list


def _collect_group_outputs(
    nodes: list[dict],
    group_names: set[str],
    usage: dict[str, set[str]],
    ir_returns: list[dict],
) -> list[str]:
    outputs: list[str] = []
    out_seen: set[str] = set()
    for node in nodes:
        name = node["name"]
        consumers = usage.get(name, set())
        if any(c not in group_names for c in consumers) and name not in out_seen:
            out_seen.add(name)
            outputs.append(name)

    def _check_returns(val) -> None:
        if isinstance(val, dict):
            if "node" in val:
                rname = val["node"]
                if rname in group_names and rname not in out_seen:
                    out_seen.add(rname)
                    outputs.append(rname)
            elif "items" in val:
                for item in val["items"]:
                    _check_returns(item)

    for ret in ir_returns:
        _check_returns(ret)
    return outputs


def _dedup_name(candidate: str, used: set[str]) -> str:
    base = candidate
    counter = 0
    while candidate in used:
        counter += 1
        candidate = f"{base}_{counter}"
    used.add(candidate)
    return candidate


def _annotation_from_meta(ir_node: dict | None) -> str:
    if ir_node and ir_node.get("meta"):
        meta = ir_node["meta"]
        if meta.get("shape") and meta.get("dtype"):
            dtype_name = meta["dtype"].split(".")[-1]
            dims = ", ".join(str(s) for s in meta["shape"])
            return f"{dtype_name}[{dims}]"
    return ""


def _build_group(
    template: str,
    group_type: str,
    mod_type: str,
    instance_nodes: dict[str, list[dict]],  # {instance_idx: [ir_nodes]}
    instance_order: list[str],
    usage: dict[str, set[str]],
    ir_by_name: dict[str, dict],
    ir_returns: list[dict],
    name_remap: dict[str, str],
    *, body_annotations: dict[str, list[str]] | None = None,
    body_annotations_fn: Callable[[list[dict]], dict[str, list[str]]] | None = None,
    stride_comments: bool = False,
) -> UniqueGroup | None:
    if not instance_order:
        return None

    tmpl_idx = instance_order[0]
    tmpl_nodes = instance_nodes[tmpl_idx]
    tmpl_names = {n["name"] for n in tmpl_nodes}
    # Before any check can return None, so a failing annotator raises for every candidate group.
    if body_annotations is None and body_annotations_fn is not None:
        body_annotations = body_annotations_fn(tmpl_nodes)

    external_inputs_ordered = _collect_external_inputs(tmpl_nodes, tmpl_names)
    tmpl_outputs = _collect_group_outputs(tmpl_nodes, tmpl_names, usage, ir_returns)

    if not tmpl_outputs and not external_inputs_ordered:
        return None

    input_name_map: dict[str, dict[str, str]] = {}
    output_name_map: dict[str, dict[str, str]] = {}

    for idx in instance_order:
        inst_nodes = instance_nodes[idx]
        inst_names = {n["name"] for n in inst_nodes}

        inst_ext = _collect_external_inputs(inst_nodes, inst_names)

        inp_map = {}
        for i, tmpl_ext in enumerate(external_inputs_ordered):
            local = name_remap.get(tmpl_ext, tmpl_ext)
            if i < len(inst_ext):
                inp_map[local] = name_remap.get(inst_ext[i], inst_ext[i])
        input_name_map[idx] = inp_map

        inst_outputs = _collect_group_outputs(inst_nodes, inst_names, usage, ir_returns)

        out_map = {}
        for i, tmpl_out in enumerate(tmpl_outputs):
            local = name_remap.get(tmpl_out, tmpl_out)
            if i < len(inst_outputs):
                out_map[local] = name_remap.get(inst_outputs[i], inst_outputs[i])
        output_name_map[idx] = out_map

    # The signature does not encode external consumers, so matching instances can escape different
    # nodes (a skip connection); a shared function would mis-unpack its return.
    for idx in instance_order:
        if (
            len(input_name_map[idx]) != len(external_inputs_ordered)
            or len(output_name_map[idx]) != len(tmpl_outputs)
        ):
            return None

    raw_base = template.replace(".*", "")
    if raw_base.startswith("self."):
        raw_base = raw_base[5:]
    template_base = raw_base.replace(".", "_")
    instance_prefix = f"{template_base}_{tmpl_idx}_"

    def _genericize(name: str) -> str:
        if name.startswith(instance_prefix):
            stripped = name[len(instance_prefix):]
            if stripped and not stripped[0].isdigit():
                return stripped
        return name

    generic_params: dict[str, str] = {}
    param_defs: list[dict] = []
    used: set[str] = set()

    for ext_name in external_inputs_ordered:
        local = name_remap.get(ext_name, ext_name)
        generic = _dedup_name(_genericize(local), used)
        generic_params[local] = generic

        record = ir_by_name.get(ext_name)
        annotation = record.get("annotation", _annotation_from_meta(record)) if record else ""
        param_defs.append({"name": generic, "annotation": annotation})

    generic_outputs: dict[str, str] = {}
    return_defs: list[dict] = []
    for out_name in tmpl_outputs:
        local = name_remap.get(out_name, out_name)
        generic_out = _dedup_name(_genericize(local), used)
        generic_outputs[local] = generic_out

        annotation = _annotation_from_meta(ir_by_name.get(out_name))
        return_defs.append({"name": generic_out, "annotation": annotation})

    fn_name = re.sub(r'(?<!^)(?=[A-Z])', '_', mod_type).lower()
    fn_name = re.sub(r'[^a-zA-Z0-9_]', '_', fn_name).strip('_')
    if not fn_name or fn_name[0].isdigit():
        fn_name = f"layer_{fn_name}"

    local_remap: dict[str, str] = {}
    for ext_name in external_inputs_ordered:
        orig = name_remap.get(ext_name, ext_name)
        local_remap[ext_name] = generic_params.get(orig, orig)
    for node in tmpl_nodes:
        orig = name_remap.get(node["name"], node["name"])
        local_remap[node["name"]] = _genericize(orig)

    local_remap_re = None
    if local_remap:
        sorted_names = sorted(local_remap.keys(), key=len, reverse=True)
        pattern = r'(?<![.])\b(?:' + '|'.join(re.escape(n) for n in sorted_names) + r')\b'
        local_remap_re = re.compile(pattern)

    body_lines: list[str] = []
    for node in tmpl_nodes:
        line = node.get("python", "")
        if not line:
            continue
        if body_annotations:
            body_lines.extend(body_annotations.get(node["name"], []))
        if local_remap_re is not None:
            line = local_remap_re.sub(lambda m: local_remap.get(m.group(0), m.group(0)), line)
        if stride_comments:
            line += node.get("stride_comment", "")
        for sub in line.split("\n"):
            body_lines.append(f"    {sub}")

    if tmpl_outputs:
        ret_names = []
        for n in tmpl_outputs:
            orig = name_remap.get(n, n)
            ret_names.append(generic_outputs.get(orig, _genericize(orig)))
        body_lines.append(f"    return ({', '.join(ret_names)},)")

    body_code = "\n".join(body_lines)

    generic_input_map: dict[str, dict[str, str]] = {}
    for idx in instance_order:
        new_map = {}
        for orig_key, actual in input_name_map[idx].items():
            gk = generic_params.get(orig_key, orig_key)
            new_map[gk] = actual
        generic_input_map[idx] = new_map

    generic_output_map: dict[str, dict[str, str]] = {}
    for idx in instance_order:
        new_map = {}
        for orig_key, actual in output_name_map[idx].items():
            gk = generic_outputs.get(orig_key, orig_key)
            new_map[gk] = actual
        generic_output_map[idx] = new_map

    all_names: set[str] = set()
    instances: list[GroupInstance] = []
    for idx in instance_order:
        nodes = instance_nodes[idx]
        names = [n["name"] for n in nodes]
        all_names.update(names)
        instances.append(GroupInstance(
            instance_id=idx,
            input_map=generic_input_map[idx],
            output_map=generic_output_map[idx],
            first_node=names[0] if names else "",
            node_names=names,
        ))

    return UniqueGroup(
        fn_name=fn_name,
        template_key=template,
        group_type=group_type,
        module_type=mod_type,
        instances=instances,
        params=param_defs,
        returns=return_defs,
        body_nodes=tmpl_nodes,
        body_code=body_code,
        all_node_names=all_names,
    )


def _disambiguate_fn_names(groups: list[UniqueGroup]) -> None:
    name_indices: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        name_indices.setdefault(g.fn_name, []).append(i)
    for name, indices in name_indices.items():
        if len(indices) <= 1:
            continue
        for j, idx in enumerate(indices):
            groups[idx].fn_name = f"{name}_{j}"



def _match_template_groups(
    tmpls: dict[str, dict[str, list[dict]]],
    t_types: dict[str, str],
    g_type: str,
    d_limit: int | None,
    *,
    usage: dict[str, set[str]],
    node_positions: dict[str, int],
    ir_by_name: dict[str, dict],
    ir_returns: list[dict],
    name_remap: dict[str, str],
    extracted: set[str],
    groups: list[UniqueGroup],
    min_ops: int = 0,
    keys: list[str] | None = None,
    body_annotations_fn: Callable[[list[dict]], dict[str, list[str]]] | None = None,
    stride_comments: bool = False,
    no_ir_names: dict[str, dict[str, list[str]]] | None = None,
) -> None:
    """Group the matching instances of each template in ``keys`` order. ``no_ir_names`` (template ->
    instance -> names, graph order) lists an instance's graph nodes that have no IR entry. They never
    join a body or get extracted, but they can start the instance, which sets the instance order and
    so the template, and they belong to the instance's ``node_names``."""
    s_keys = keys if keys is not None else sorted(tmpls.keys(), key=lambda t: (t.count("."), t))
    for key in s_keys:
        if d_limit is not None and key.count(".") > d_limit:
            continue

        raw_instances = tmpls[key]
        filtered: dict[str, list[dict]] = {}
        for idx, nodes in raw_instances.items():
            remaining = [n for n in nodes if n["name"] not in extracted]
            if remaining:
                filtered[idx] = remaining

        if len(filtered) < 2:
            continue

        no_ir = no_ir_names.get(key, {}) if no_ir_names else {}

        def _first_pos(idx: str) -> int:
            # The instance's first remaining node in graph order, counting nodes without IR.
            names = [filtered[idx][0]["name"], *no_ir.get(idx, [])[:1]]
            return min(node_positions.get(name, 0) for name in names)

        instance_sigs = {
            idx: build_structural_signature(nodes)
            for idx, nodes in filtered.items()
        }

        # Bucket instances by signature (allows partial matching)
        sig_buckets: dict[tuple, list[str]] = defaultdict(list)
        for idx, sig in instance_sigs.items():
            sig_buckets[sig].append(idx)

        for _sig, matching in sig_buckets.items():
            if len(matching) < 2:
                continue
            if min_ops > 0 and len(filtered.get(matching[0], [])) < min_ops:
                continue

            instance_order = sorted(matching, key=_first_pos)

            subset = {idx: filtered[idx] for idx in matching}
            group = _build_group(
                key, g_type, t_types[key],
                subset, instance_order,
                usage, ir_by_name, ir_returns, name_remap,
                body_annotations_fn=body_annotations_fn,
                stride_comments=stride_comments,
            )
            if group is not None:
                for inst in group.instances:
                    inst.node_names += no_ir.get(inst.instance_id, [])
                groups.append(group)
                extracted.update(group.all_node_names)


def uniquify_ir(
    ir_graph: dict,
    *,
    strategy: str = "module",
    depth: int = -1,
    min_ops: int = 0,
    name_remap: dict[str, str] | None = None,
) -> UniqueIR:
    """Detect and extract repeated patterns from an IR graph dict (graph_to_ir output); strategy is
    module, source_line, both_fallback or both_nested."""
    ir_nodes = ir_graph.get("nodes", [])
    ir_returns = ir_graph.get("returns", [])
    if name_remap is None:
        name_remap = {}

    # Loop-invariant lookups over the (never-mutated) full node list.
    usage = _build_usage_map(ir_nodes)
    node_positions = {n["name"]: i for i, n in enumerate(ir_nodes)}
    ir_by_name = {n["name"]: n for n in ir_nodes}

    is_nested = strategy == "both_nested"
    is_fallback = strategy in ("both", "both_fallback")

    if strategy == "module":
        templates, template_types = _group_by_module(ir_nodes)
    elif strategy == "source_line":
        templates, template_types = _group_by_source_line(ir_nodes)
    elif is_fallback or is_nested:
        templates, template_types = _group_by_module(ir_nodes)
    else:
        raise ValueError(
            f"Unknown strategy: {strategy!r}. "
            "Use 'module', 'source_line', 'both_fallback', or 'both_nested'."
        )

    group_type = "module" if (is_fallback or is_nested) else strategy

    sorted_keys = sorted(templates.keys(), key=lambda t: (t.count("."), t))

    if depth > 0 and sorted_keys:
        base_depth = sorted_keys[0].count(".")
        depth_limit = base_depth + depth - 1
    else:
        depth_limit = None

    groups: list[UniqueGroup] = []
    extracted: set[str] = set()

    def _process_templates(tmpls, t_types, g_type, d_limit, keys=None):
        _match_template_groups(
            tmpls, t_types, g_type, d_limit,
            usage=usage, node_positions=node_positions, ir_by_name=ir_by_name,
            ir_returns=ir_returns, name_remap=name_remap, extracted=extracted,
            groups=groups, min_ops=min_ops, keys=keys,
        )

    if is_nested:
        # both_nested: leaf functions first (the deepest module templates, e.g. self.layers.*.mlp, shared
        # across top-level variants), then top-level module functions from the leftovers.
        leaf_keys = sorted(templates.keys(), key=lambda t: (t.count("."), t), reverse=True)

        if sorted_keys:
            top_depth = sorted_keys[0].count(".")
        else:
            top_depth = 0

        # Leaves come from _group_by_module, so they are module groups; depth_limit restricts the top only.
        _process_templates(
            templates, template_types, "module", None,
            keys=[k for k in leaf_keys if k.count(".") > top_depth],
        )

        sl_templates, sl_types = _group_by_source_line(
            [n for n in ir_nodes if n["name"] not in extracted])
        if sl_templates:
            _process_templates(sl_templates, sl_types, "source_line", None)

        _process_templates(templates, template_types, "module", depth_limit)
    else:
        _process_templates(templates, template_types, group_type, depth_limit)

    if is_fallback:
        ungrouped = [n for n in ir_nodes if n["name"] not in extracted]
        if ungrouped:
            sl_templates, sl_types = _group_by_source_line(ungrouped)
            _process_templates(sl_templates, sl_types, "source_line", None)

    _disambiguate_fn_names(groups)

    call_sites: dict[str, tuple[UniqueGroup, GroupInstance]] = {}
    for group in groups:
        for inst in group.instances:
            if inst.first_node:
                call_sites[inst.first_node] = (group, inst)

    return UniqueIR(
        groups=groups,
        grouped_nodes=extracted,
        call_sites=call_sites,
    )
