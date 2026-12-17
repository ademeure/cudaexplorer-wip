"""Per-operation-group tensor dumps: every tensor a group of aten ops touches (one source line's ops,
a module, ...) in one HDF5 or .pt file, shared tensors hard-linked rather than copied. The H5 file
is torchgraph-opdump@2 (docs/OPDUMP_FORMAT.md): the op records live in /_meta/records, read
through tg_opdump; the link trees are for browsing only."""

from __future__ import annotations

import ast
import fnmatch
import logging
import os
import re
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
from torch.fx import GraphModule, Node

from torch_graph.internal_ir import SourceFacts
from tg_opdump import read as _opdump_read, v1 as _opdump_v1
from torch_graph._utils import (
    RecordingInterpreter as _RecordInterp,
    clean_self_path as _clean_self_path,
    short_name as _short_name,
)
logger = logging.getLogger(__name__)

from torch_graph._export_naming import _extract_source_group, _group_key
from torch_graph._op_dump_write import (  # noqa: F401  (_torch_to_numpy, _get_h5_compression: tests)
    _get_h5_compression, _torch_to_numpy, _write_h5_multi, _write_pt_multi, _write_scripts_dir,
)
from torch_graph.export import AtenCapture, _build_primal_map, capture_aten_graphs


@dataclass
class OpInfo:
    """Per-operation input/output breakdown within a group."""
    name: str
    target: str
    input_names: list[str] = field(default_factory=list)
    output_names: list[str] = field(default_factory=list)
    replay_script: str = ""     # v1 text; set only when replay_scripts=True
    source_file: str = ""
    source_line: int = 0
    source_code: str = ""
    module_path: str = ""
    module_type: str = ""


@dataclass
class OpGroup:
    """A group of aten operations with their collective inputs/outputs."""
    name: str
    node_names: list[str] = field(default_factory=list)
    all_node_names: list[str] = field(default_factory=list)
    external_inputs: list[str] = field(default_factory=list)
    external_outputs: list[str] = field(default_factory=list)
    ops: list[OpInfo] = field(default_factory=list)
    replay_script: str = ""     # v1 text; set only when replay_scripts=True
    # The replayable ops (tg_opdump.Op records, browse fields unset): one per
    # call node of all_node_names, including views hidden from ``ops``.
    record_ops: list = field(default_factory=list)
    module_path: str = ""
    module_type: str = ""
    source_file: str = ""
    source_line: int = 0
    source_code: str = ""
    kernel_code: str = ""
    kernel_type: str = ""


def _get_node_target_str(node: Node) -> str:
    if hasattr(node.target, "name") and callable(node.target.name):
        return node.target.name()
    if hasattr(node.target, "__name__"):
        return node.target.__name__
    return str(node.target)


# The canonical plumbing set lives in internal_ir.
from torch_graph.internal_ir import _VIEW_TARGETS


def _is_view_op(node: Node) -> bool:
    if node.op not in ("call_function", "call_method", "call_module"):
        return False
    target = _get_node_target_str(node).lower()
    if "::" in target:
        target = target.split("::")[-1]
    target = target.split(".")[0]
    return target in _VIEW_TARGETS


def _extract_source_info_for_node(node: Node, source_map: dict | None = None) -> dict:
    return SourceFacts.from_node(node).opdump_info(source_map)


def _get_op_category(node: Node) -> str | None:
    if node.op not in ("call_function", "call_method", "call_module"):
        return None

    name = _get_node_target_str(node).lower()

    activation_kw = {"relu", "gelu", "silu", "sigmoid", "tanh", "softmax", "dropout"}
    norm_kw = {"layer_norm", "batch_norm", "group_norm", "norm"}
    linalg_kw = {"mm", "bmm", "matmul", "linear", "addmm", "conv"}
    reduction_kw = {"sum", "mean", "max", "min", "amax", "var", "std"}
    view_kw = {"view", "reshape", "permute", "transpose", "expand", "contiguous",
               "unsqueeze", "squeeze", "slice", "select"}
    attention_kw = {"attention", "scaled_dot_product"}
    arith_kw = {"add", "sub", "mul", "div", "pow", "neg", "exp", "log", "sqrt", "rsqrt"}

    for keywords, cat in [
        (attention_kw, "attention"),
        (activation_kw, "activation"),
        (norm_kw, "normalization"),
        (linalg_kw, "linear_algebra"),
        (reduction_kw, "reduction"),
        (view_kw, "view_reshape"),
        (arith_kw, "arithmetic"),
    ]:
        if any(kw in name for kw in keywords):
            return cat
    return "other"


def _build_tensor_meta(
    gm: GraphModule,
    source_map: dict | None = None,
    capture: AtenCapture | None = None,
) -> dict[str, dict]:
    primal_map = _build_primal_map(gm, capture) if capture else {}
    meta: dict[str, dict] = {}

    for node in gm.graph.nodes:
        info: dict[str, Any] = {"name": node.name, "op": node.op}

        val = node.meta.get("val")
        if val is not None:
            t = val
            if isinstance(val, (tuple, list)):
                t = next((v for v in val if isinstance(v, torch.Tensor)), None)
            if isinstance(t, torch.Tensor):
                info["shape"] = list(t.shape)
                info["dtype"] = str(t.dtype)
                info["device"] = str(t.device)
                if t.dim() > 0:
                    info["strides"] = list(t.stride())
                    info["is_contiguous"] = t.is_contiguous()
                else:
                    info["strides"] = []
                    info["is_contiguous"] = True

        if node.name in primal_map:
            info["human_name"] = primal_map[node.name]

        si = _extract_source_info_for_node(node, source_map)
        if "file" in si:
            info["source_file"] = si["file"]
        if "line" in si:
            info["source_line"] = si["line"]
        if "code" in si:
            info["source_code"] = si["code"]

        mod_path, mod_type, src_fn = _extract_source_group(node)
        if mod_path:
            info["module_path"] = _clean_self_path(mod_path)
        if mod_type:
            info["module_type"] = mod_type

        if node.op in ("call_function", "call_method", "call_module"):
            info["target"] = _get_node_target_str(node)
            cat = _get_op_category(node)
            if cat:
                info["category"] = cat

        meta[node.name] = info

    return meta


def _parse_assignment_targets(code: str) -> list[str] | None:
    import ast
    code = code.strip()
    if "=" not in code or code.startswith("return "):
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    if not tree.body or not isinstance(tree.body[0], ast.Assign):
        return None
    assign = tree.body[0]
    if len(assign.targets) != 1:
        return None
    target = assign.targets[0]
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names = []
        for elt in target.elts:
            if isinstance(elt, ast.Name):
                names.append(elt.id)
            else:
                return None
        return names if names else None
    return None


def _build_human_aliases(
    gm: GraphModule, source_map: dict | None = None,
) -> dict[str, str]:
    """FX node -> the source name it was assigned to: tuple unpacking (``q, k, v = ...``) and the
    value a simple assignment hands to the next source line."""
    from collections import defaultdict

    aliases: dict[str, str] = {}

    line_nodes: dict[tuple[str, int], list[Node]] = defaultdict(list)
    line_code: dict[tuple[str, int], str] = {}
    node_line: dict[str, tuple[str, int]] = {}

    for node in gm.graph.nodes:
        if node.op not in ("call_function", "call_method", "call_module"):
            continue
        si = _extract_source_info_for_node(node, source_map)
        f, ln, code = si.get("file", ""), si.get("line", 0), si.get("code", "")
        if f and ln:
            key = (f, ln)
            line_nodes[key].append(node)
            if key not in line_code and code:
                line_code[key] = code
            node_line[node.name] = key

    for key, nodes in line_nodes.items():
        code = line_code.get(key, "")
        if not code:
            continue
        targets = _parse_assignment_targets(code)
        if targets is None:
            continue

        if len(targets) > 1:
            parent_groups: dict[str, list[tuple[int, Node]]] = defaultdict(list)
            for n in nodes:
                ts = _get_node_target_str(n).lower()
                if "getitem" in ts and len(n.args) >= 2 and isinstance(n.args[1], int):
                    parent = n.args[0]
                    if hasattr(parent, "name"):
                        parent_groups[parent.name].append((n.args[1], n))

            for _parent, items in parent_groups.items():
                items.sort(key=lambda x: x[0])
                indices = [i for i, _ in items]
                if indices == list(range(len(targets))):
                    for (idx, node), name in zip(items, targets):
                        aliases[node.name] = name
        else:
            name = targets[0]
            external = []
            for n in nodes:
                consumed_externally = False
                for user in n.users:
                    ukey = node_line.get(user.name)
                    if ukey is None or ukey != key:
                        consumed_externally = True
                        break
                if consumed_externally or not n.users:
                    external.append(n)

            if not external:
                continue

            # Prefer non-getitem nodes; fall back to getitem(0) for tuple-returning ops
            best = []
            for n in external:
                ts = _get_node_target_str(n).lower()
                if "getitem" not in ts:
                    best.append(n)
            if not best:
                for n in external:
                    if len(n.args) >= 2 and isinstance(n.args[1], int) and n.args[1] == 0:
                        best.append(n)
            if not best:
                best = external

            for n in best:
                aliases[n.name] = name

    return aliases


def select_nodes(
    gm: GraphModule,
    *,
    nodes: list[str] | None = None,
    pattern: str | list[str] | None = None,
    module: str | list[str] | None = None,
    category: str | None = None,
    lines: str | None = None,
    source_map: dict | None = None,
) -> set[str]:
    """Select a subset of compute nodes by composable selectors (intersection)."""
    compute_nodes = [
        n for n in gm.graph.nodes
        if n.op in ("call_function", "call_method", "call_module")
    ]

    sets: list[set[str]] = []

    if nodes is not None:
        sets.append(set(nodes))

    if pattern is not None:
        patterns = [pattern] if isinstance(pattern, str) else pattern
        matched = set()
        for n in compute_nodes:
            if any(fnmatch.fnmatch(n.name, p) for p in patterns):
                matched.add(n.name)
        sets.append(matched)

    if module is not None:
        # str = one substring; list = any-of (e.g. two decoder layers)
        modules = [module] if isinstance(module, str) else list(module)
        matched = set()
        for n in compute_nodes:
            mod_path, _, _ = _extract_source_group(n)
            clean = _clean_self_path(mod_path)
            if any(m in clean for m in modules):
                matched.add(n.name)
        sets.append(matched)

    if category is not None:
        matched = set()
        for n in compute_nodes:
            cat = _get_op_category(n)
            if cat == category:
                matched.add(n.name)
        sets.append(matched)

    if lines is not None:
        matched = set()
        # "file.py:40-50,55,100-120": the file prefix is everything before the last ":" that precedes
        # digits.
        m = re.match(r"(.+):(.+)$", lines)
        if m:
            file_pattern = m.group(1)
            specs = m.group(2)
            line_set: set[int] = set()
            for spec in specs.split(","):
                spec = spec.strip()
                rm = re.match(r"(\d+)-(\d+)$", spec)
                if rm:
                    for ln in range(int(rm.group(1)), int(rm.group(2)) + 1):
                        line_set.add(ln)
                elif spec.isdigit():
                    line_set.add(int(spec))
            for n in compute_nodes:
                si = _extract_source_info_for_node(n, source_map)
                sf = si.get("file", "")
                sl = si.get("line", 0)
                if sf and sl:
                    short_file = sf.rsplit("/", 1)[-1]
                    if (file_pattern in sf or file_pattern in short_file) and sl in line_set:
                        matched.add(n.name)
        sets.append(matched)

    if not sets:
        return {n.name for n in compute_nodes}

    result = sets[0]
    for s in sets[1:]:
        result &= s
    return result


def expand_closure(gm: GraphModule, node_names: set[str]) -> set[str]:
    """Expand a set of node names to include all upstream dependencies."""
    name_to_node = {n.name: n for n in gm.graph.nodes}
    expanded = set(node_names)
    visited: set[str] = set()

    def _walk(n: Node):
        if n.name in visited:
            return
        visited.add(n.name)
        if n.op in ("call_function", "call_method", "call_module"):
            expanded.add(n.name)
        for inp in n.all_input_nodes:
            _walk(inp)

    for name in list(node_names):
        if name in name_to_node:
            _walk(name_to_node[name])

    return expanded


def _arg_to_record(arg):
    if isinstance(arg, Node):
        return {"ref": arg.name}
    if isinstance(arg, list):
        return [_arg_to_record(a) for a in arg]
    if isinstance(arg, tuple):
        return {"tuple": [_arg_to_record(a) for a in arg]}
    if isinstance(arg, torch.dtype):
        return {"dtype": str(arg).removeprefix("torch.")}
    if isinstance(arg, torch.device):
        return {"device": str(arg)}
    if isinstance(arg, torch.memory_format):
        return {"memory_format": str(arg).removeprefix("torch.")}
    if isinstance(arg, torch.layout):
        return {"layout": str(arg).removeprefix("torch.")}
    if arg is None or isinstance(arg, bool):
        return arg
    if isinstance(arg, int):
        return int(arg)
    if isinstance(arg, float):
        v = float(arg)
        if v != v:
            return {"float": "nan"}
        if v in (float("inf"), float("-inf")):
            return {"float": "inf" if v > 0 else "-inf"}
        return v
    if isinstance(arg, str):
        return str(arg)
    return {"repr": repr(arg)}


def _call_of(node: Node) -> str:
    target = node.target
    if isinstance(target, (torch._ops.OpOverload, torch._ops.OpOverloadPacket)):
        return f"torch.ops.{target}"        # any namespace: aten, prims, ...
    if getattr(target, "__module__", None) == "_operator":
        return f"operator.{target.__name__}"
    if hasattr(target, "__module__") and hasattr(target, "__qualname__"):
        mod = target.__module__ or ""
        if mod.startswith("torch"):
            return f"{mod}.{target.__qualname__}"
    if hasattr(target, "__name__"):
        return target.__name__
    return str(target)


def _build_record_ops(
    gm: GraphModule,
    all_node_names: list[str],
    name_to_node: dict[str, Node] | None = None,
) -> list:
    if name_to_node is None:
        name_to_node = {n.name: n for n in gm.graph.nodes}
    ops = []
    for nname in all_node_names:
        node = name_to_node.get(nname)
        if node is None or node.op not in (
                "call_function", "call_method", "call_module"):
            continue
        ops.append(_opdump_read.Op(
            name=node.name, call=_call_of(node),
            args=tuple(_arg_to_record(a) for a in node.args),
            kwargs={k: _arg_to_record(v) for k, v in node.kwargs.items()},
            outputs=(node.name,)))
    return ops


def _build_triton_call_map_for_graph(gm: GraphModule, tc) -> dict[str, str]:
    """FX node -> ``kernel#invocation``, so each call of one kernel becomes its own group."""
    from torch_graph.triton import _map_graph_kernels

    # The last definition of a duplicated kernel name wins here (build_kernel_node_map keeps the first).
    kernel_defs = {k.name: k for k in tc.kernels}
    node_to_call, _ = _map_graph_kernels(gm, tc, kernel_defs, indexed=True)
    return node_to_call


def _build_triton_call_map(capture: AtenCapture) -> dict[str, str]:
    tc = capture.triton_capture
    if tc is None or not capture.forward_graphs:
        return {}
    return _build_triton_call_map_for_graph(
        capture.forward_graphs[0].graph_module, tc)


def _build_backward_triton_call_map(capture: AtenCapture) -> dict[str, str]:
    tc = getattr(capture, "backward_triton_capture", None)
    if tc is None or not capture.backward_graphs:
        return {}
    return _build_triton_call_map_for_graph(
        capture.backward_graphs[0].graph_module, tc)


def build_op_groups(
    gm: GraphModule,
    node_names: set[str],
    group_by: str = "line",
    source_map: dict | None = None,
    hide_views: bool = False,
    kernel_map: dict[str, str] | None = None,
) -> list[OpGroup]:
    """Build OpGroups from selected nodes using the chosen grouping strategy."""
    selected_set = set(node_names)

    # hide_views + group_by="op": drop view nodes before grouping, or each
    # becomes its own empty group. Other keys filter views inside the group.
    name_to_node_all = {n.name: n for n in gm.graph.nodes}
    if hide_views and group_by == "op":
        selected_set = {
            name for name in selected_set
            if name in name_to_node_all and not _is_view_op(name_to_node_all[name])
        }

    groups_map: OrderedDict[str, list[Node]] = OrderedDict()
    key_code: dict[str, str] = {}

    for node in gm.graph.nodes:
        if node.name not in selected_set:
            continue

        si = _extract_source_info_for_node(node, source_map)
        code = si.get("code", "")

        if group_by == "line":
            sf = si.get("file", "")
            sl = si.get("line", 0)
            if sf and sl:
                short_file = sf.rsplit("/", 1)[-1]
                # The same source line in different module instances (blocks.0 vs blocks.1) needs a prefix.
                mod_path, _, _ = _extract_source_group(node)
                mod_prefix = _clean_self_path(mod_path, keep_self=False)
                disambig = ""
                if mod_prefix:
                    parts = mod_prefix.split(".")
                    acc = []
                    for p in parts:
                        acc.append(p)
                        if p.isdigit():
                            break
                    disambig = ".".join(acc)
                if disambig:
                    key = f"{short_file}:{sl}@{disambig}"
                else:
                    key = f"{short_file}:{sl}"
            else:
                key = _group_key(node) or node.name
        elif group_by == "module":
            mod_path, mod_type, _ = _extract_source_group(node)
            clean = _clean_self_path(mod_path)
            key = clean if clean else node.name
        elif group_by == "op":
            key = node.name
        elif group_by == "all":
            key = "all"
        elif group_by == "triton":
            if kernel_map and node.name in kernel_map:
                key = kernel_map[node.name]
            else:
                key = "_unmapped"
        else:
            raise ValueError(f"Unknown group_by: {group_by!r}. Use 'line', 'module', 'op', 'triton', or 'all'.")

        groups_map.setdefault(key, []).append(node)
        if key not in key_code and code:
            key_code[key] = code

    result = []
    display_idx = 0
    for key, group_nodes in groups_map.items():
        all_group_node_names = [n.name for n in group_nodes]
        group_node_names = list(all_group_node_names)
        group_set = set(group_node_names)

        ops = []
        for n in group_nodes:
            target_str = _get_node_target_str(n)
            op_inputs = [inp.name for inp in n.all_input_nodes]
            op_outputs = [n.name]
            op_si = _extract_source_info_for_node(n, source_map)
            mod_path, mod_type, _ = _extract_source_group(n)
            clean_mod = _clean_self_path(mod_path)
            ops.append(OpInfo(
                name=n.name,
                target=target_str,
                input_names=op_inputs,
                output_names=op_outputs,
                source_file=op_si.get("file", ""),
                source_line=op_si.get("line", 0),
                source_code=op_si.get("code", ""),
                module_path=clean_mod,
                module_type=mod_type,
            ))

        if hide_views:
            name_to_node_local = {n.name: n for n in group_nodes}
            hidden = {n.name for n in group_nodes if _is_view_op(n)}
            ops = [op for op in ops if op.name not in hidden]
            # An input produced by a hidden op traces back through the chain to its real source.
            def _trace_through_hidden(node_name):
                visited = set()
                stack = [node_name]
                sources = []
                while stack:
                    cur = stack.pop()
                    if cur in visited:
                        continue
                    visited.add(cur)
                    if cur not in hidden:
                        sources.append(cur)
                    elif cur in name_to_node_local:
                        for inp in name_to_node_local[cur].all_input_nodes:
                            stack.append(inp.name)
                    else:
                        sources.append(cur)
                return sources

            for op in ops:
                op.input_names = list(dict.fromkeys(
                    src
                    for iname in op.input_names
                    for src in _trace_through_hidden(iname)
                ))

            visible_nodes = [n for n in group_nodes if n.name not in hidden]
            visible_set = {n.name for n in visible_nodes}
            ops_by_name: dict[str, OpInfo] = {}
            for o in ops:
                ops_by_name.setdefault(o.name, o)  # the first op of a name wins

            ext_inputs = OrderedDict()
            for n in visible_nodes:
                matching_op = ops_by_name.get(n.name)
                if matching_op:
                    for iname in matching_op.input_names:
                        if iname not in visible_set and iname not in ext_inputs:
                            ext_inputs[iname] = True

            reaches_memo: dict[str, bool] = {}

            def _reaches_outside(uname: str, active: set[str] | None = None) -> bool:
                if uname in reaches_memo:
                    return reaches_memo[uname]
                if active is None:
                    active = set()
                if uname in active:
                    return False
                active.add(uname)
                try:
                    if uname not in name_to_node_local:
                        res = True
                    else:
                        u = name_to_node_local[uname]
                        if not u.users:
                            res = True
                        else:
                            res = any(
                                uu.name not in group_set
                                or (uu.name in hidden and _reaches_outside(uu.name, active))
                                for uu in u.users
                            )
                finally:
                    active.remove(uname)
                reaches_memo[uname] = res
                return res

            ext_outputs = OrderedDict()
            for n in group_nodes:
                if n.name in hidden:
                    continue
                is_ext = len(n.users) == 0
                for user in n.users:
                    if user.name not in group_set:
                        is_ext = True
                        break
                    # Also count as external if the only in-group consumers are hidden
                    if user.name in hidden and _reaches_outside(user.name):
                        is_ext = True
                        break
                if is_ext:
                    ext_outputs[n.name] = True

            group_node_names = [n.name for n in visible_nodes]
        else:
            ext_inputs = OrderedDict()
            for n in group_nodes:
                for inp in n.all_input_nodes:
                    if inp.name not in group_set and inp.name not in ext_inputs:
                        ext_inputs[inp.name] = True

            ext_outputs = OrderedDict()
            for n in group_nodes:
                is_ext = len(n.users) == 0
                for user in n.users:
                    if user.name not in group_set:
                        is_ext = True
                        break
                if is_ext:
                    ext_outputs[n.name] = True

        if hide_views and not ops and not ext_inputs and not ext_outputs:
            continue

        first = group_nodes[0]
        if hide_views:
            for n in group_nodes:
                if not _is_view_op(n):
                    first = n
                    break
        mod_path, mod_type, _ = _extract_source_group(first)
        clean_mod = _clean_self_path(mod_path)
        si_first = _extract_source_info_for_node(first, source_map)
        source_code = key_code.get(key, si_first.get("code", ""))

        group_display = _build_group_display_name(display_idx, key, group_by, source_code,
                                                   clean_mod, mod_type, first)

        result.append(OpGroup(
            name=group_display,
            node_names=group_node_names,
            all_node_names=all_group_node_names,
            external_inputs=list(ext_inputs.keys()),
            external_outputs=list(ext_outputs.keys()),
            ops=ops,
            module_path=clean_mod,
            module_type=mod_type,
            source_file=si_first.get("file", ""),
            source_line=si_first.get("line", 0),
            source_code=source_code,
        ))
        display_idx += 1

    return result


def _build_group_display_name(
    idx: int, key: str, group_by: str, source_code: str,
    module_path: str, module_type: str, first_node: Node,
) -> str:
    if group_by == "line":
        # Format: 003_model.py:22 [blocks.0] | qkv = self.c_attn(x)
        display_key = key
        disambig_part = ""
        if "@" in key:
            base_key, disambig = key.split("@", 1)
            display_key = base_key
            disambig_part = f" [{disambig}]"
        if source_code:
            code = source_code.strip()
            if len(code) > 200:
                code = code[:197] + "..."
            return f"{idx:03d}_{display_key}{disambig_part} | {code}"
        return f"{idx:03d}_{display_key}{disambig_part}"
    if group_by == "module":
        type_suffix = f" ({module_type})" if module_type else ""
        return f"{idx:03d}_{module_path}{type_suffix}" if module_path else f"{idx:03d}_{key}"
    if group_by == "op":
        return f"{idx:03d}_{first_node.name}"
    if group_by == "all":
        return f"{idx:03d}_all"
    if group_by == "triton":
        display = key.rsplit("#", 1)[0] if "#" in key else key
        return f"{idx:03d}_{display}"
    return f"{idx:03d}_{key}"


def _collect_inputs_only(
    gm: GraphModule,
    capture: AtenCapture | None,
    kind: str = "forward",
) -> dict[str, torch.Tensor]:
    """Placeholders plus the first forward output: in AOT the rest of the output tuple is saved-
    for-backward activations."""
    tensors: dict[str, torch.Tensor] = {}

    if kind == "forward" and capture:
        if capture.forward_real_inputs and capture.forward_graphs:
            fg = capture.forward_graphs[0]
            phs = [n for n in fg.graph_module.graph.nodes if n.op == "placeholder"]
            for ph, t in zip(phs, capture.forward_real_inputs):
                if isinstance(t, torch.Tensor):
                    tensors[ph.name] = t

        if capture.forward_real_output is not None:
            fg = capture.forward_graphs[0]
            out_nodes = [n for n in fg.graph_module.graph.nodes if n.op == "output"]
            if out_nodes:
                out_node = out_nodes[0]
                out_args = out_node.args[0] if out_node.args else ()
                if not isinstance(out_args, (tuple, list)):
                    out_args = (out_args,)

                # AOT forward layout is (buffer_mutations..., real_outputs..., saved...), so the first real output
                # sits at num_mutations; out_args[0] of a BatchNorm would be a mutated-buffer node.
                num_mutations = getattr(capture, "_num_mutations", None)
                if num_mutations is None:
                    # The leading-placeholder heuristic misses BatchNorm's computed mutations (add/copy_), so use the
                    # fw/bw accounting whenever a backward graph exists.
                    bw_gm = (
                        capture.backward_graphs[0].graph_module
                        if getattr(capture, "backward_graphs", None)
                        else None
                    )
                    if bw_gm is not None:
                        from torch_graph._aot_mutation import _compute_num_mutations
                        num_mutations = _compute_num_mutations(
                            fg.graph_module, bw_gm
                        )
                    else:
                        ph_names = {
                            n.name for n in fg.graph_module.graph.nodes
                            if n.op == "placeholder"
                        }
                        num_mutations = 0
                        for arg in out_args:
                            if hasattr(arg, "name") and arg.name in ph_names:
                                num_mutations += 1
                            else:
                                break

                first_arg = (
                    out_args[num_mutations]
                    if num_mutations < len(out_args) else None
                )

                real_out = capture.forward_real_output
                if isinstance(real_out, (tuple, list)):
                    first_val = (
                        real_out[num_mutations]
                        if num_mutations < len(real_out) else None
                    )
                else:
                    first_val = real_out

                if (first_arg is not None and hasattr(first_arg, 'name')
                        and isinstance(first_val, torch.Tensor)):
                    tensors[first_arg.name] = first_val

    elif kind == "backward" and capture:
        pass

    n_ph = sum(1 for n in gm.graph.nodes if n.op == "placeholder")
    n_out = len(tensors) - n_ph if len(tensors) > n_ph else 0
    logger.info(f"  inputs_only: {n_ph} placeholders + {n_out} output(s) = {len(tensors)} tensors")
    return tensors


def _collect_tensors(
    gm: GraphModule,
    groups: list[OpGroup],
    capture: AtenCapture | None = None,
    kind: str = "forward",
) -> dict[str, torch.Tensor]:
    """Recorded tensors from the capture, else a fresh interpreter run; kind keeps forward and
    backward names apart."""
    needed: set[str] = set()
    for g in groups:
        needed.update(g.external_inputs)
        needed.update(g.external_outputs)
        for op in g.ops:
            needed.update(op.input_names)
            needed.update(op.output_names)

    recorded: dict[str, torch.Tensor] = {}
    if kind == "forward":
        if capture and capture.forward_intermediates:
            recorded.update(capture.forward_intermediates)
        if capture and capture.forward_real_inputs and capture.forward_graphs:
            fg = capture.forward_graphs[0]
            phs = [n for n in fg.graph_module.graph.nodes if n.op == "placeholder"]
            for ph, t in zip(phs, capture.forward_real_inputs):
                if isinstance(t, torch.Tensor):
                    recorded.setdefault(ph.name, t)
    elif kind == "backward":
        if capture and capture.backward_intermediates:
            recorded.update(capture.backward_intermediates)
        if capture and capture.backward_real_inputs and capture.backward_graphs:
            bg = capture.backward_graphs[0]
            phs = [n for n in bg.graph_module.graph.nodes if n.op == "placeholder"]
            for ph, t in zip(phs, capture.backward_real_inputs):
                if isinstance(t, torch.Tensor):
                    recorded.setdefault(ph.name, t)

    if needed.issubset(recorded.keys()):
        return {k: recorded[k] for k in needed if k in recorded}

    # Re-run the interpreter for missing values (views skipped during recording); never overwrite a
    # value recorded from the real execution.
    graphs = (capture.forward_graphs if kind == "forward"
              else capture.backward_graphs) if capture else []
    real_inputs = (capture.forward_real_inputs if kind == "forward"
                   else capture.backward_real_inputs) if capture else None
    if graphs:
        ag = graphs[0]
        try:
            if real_inputs:
                inputs = list(real_inputs)
            else:
                from torch_graph.tensor_dump import _materialize_inputs
                inputs = _materialize_inputs(ag.example_inputs)
            interp = _RecordInterp(ag.graph_module, skip_views=False)
            interp.run(*inputs)
            for k, v in interp.recorded.items():
                recorded.setdefault(k, v)
        except Exception as e:
            logger.warning("Tensor collection via interpreter failed: %s: %s", type(e).__name__, e)

    return {k: recorded[k] for k in needed if k in recorded}


def dump_grouped_tensors(
    capture: AtenCapture,
    path: str,
    *,
    group_by: str | list[str] = "line",
    which: str = "forward",
    include_params: bool = True,
    stats: bool = True,
    replay_scripts: bool = False,
    scripts_dir: str | None = None,
    inputs_only: bool = False,
    nodes: list[str] | None = None,
    pattern: str | None = None,
    module: str | list[str] | None = None,
    category: str | None = None,
    lines: str | None = None,
    closure: bool = False,
    hide_views: bool = False,
) -> list[OpGroup]:
    """Dump tensors grouped by operation sets to .h5 or .pt; every grouping in group_by shares one
    tensor store. replay_scripts=True also writes the v1 replay_script attributes for old
    readers."""
    _skipped = getattr(capture, "recording_skipped", None)
    if _skipped:
        logging.getLogger(__name__).warning(
            "capture is missing %d values that TORCH_GRAPH_RECORD_LIMIT_BYTES"
            " dropped; their datasets are absent from this dump.",
            len(_skipped))
    strategies = [group_by] if isinstance(group_by, str) else list(group_by)

    graphs_to_process = []
    if which in ("forward", "both") and capture.forward_graphs:
        graphs_to_process.append(("forward", capture.forward_graphs[0]))
    if which in ("backward", "both") and capture.backward_graphs:
        graphs_to_process.append(("backward", capture.backward_graphs[0]))

    both = which == "both" and len(graphs_to_process) > 1

    # section label -> groups: the strategy, or "kind/strategy" when both graphs are dumped.
    sections: dict[str, list[OpGroup]] = {}
    all_tensors: dict[str, torch.Tensor] = {}
    all_primal_map: dict[str, str] = {}
    all_tensor_meta: dict[str, dict] = {}
    # A forward+backward dump prefixes every root tensor with its kind: FX names the two graphs
    # independently, so one name can carry different metadata.
    tensor_keys: dict[str, dict[str, str]] = {}
    graph_code = ""
    graph_codes: dict[str, str] = {}

    for kind, ag in graphs_to_process:
        gm = ag.graph_module
        graph_code = gm.code
        graph_codes[kind] = graph_code
        src_map = capture.source_map if capture else None

        # primal_names describes forward placeholders only; applied to a backward graph it would
        # mislabel saved tensors and tangents as parameters.
        tensor_meta = _build_tensor_meta(
            gm, src_map, capture if kind == "forward" else None)

        # Source assignments name forward activations, not same-trace gradients.
        aliases = (
            _build_human_aliases(gm, src_map) if kind == "forward" else {})
        for node_name, alias in aliases.items():
            if node_name in tensor_meta:
                tensor_meta[node_name]["alias"] = alias

        selected = select_nodes(
            gm, nodes=nodes, pattern=pattern, module=module,
            category=category, lines=lines, source_map=src_map,
        )

        if not selected:
            continue

        if closure:
            selected = expand_closure(gm, selected)

        k_call_map: dict[str, str] | None = None
        k_details: dict[str, Any] | None = None
        if "triton" in strategies:
            if kind == "forward" and capture.triton_capture is not None:
                tc = capture.triton_capture
                k_details = {k.name: k for k in tc.kernels}
                k_call_map = _build_triton_call_map(capture)
            elif kind == "backward" and getattr(capture, "backward_triton_capture", None) is not None:
                tc = capture.backward_triton_capture
                k_details = {k.name: k for k in tc.kernels}
                k_call_map = _build_backward_triton_call_map(capture)

        name_to_node = {n.name: n for n in gm.graph.nodes}
        all_groups_flat: list[OpGroup] = []
        for strategy in strategies:
            groups = build_op_groups(gm, selected, group_by=strategy, source_map=src_map,
                                     hide_views=hide_views,
                                     kernel_map=k_call_map if strategy == "triton" else None)
            if strategy == "triton" and k_details:
                for grp in groups:
                    call_key = k_call_map.get(grp.all_node_names[0], "") if grp.all_node_names and k_call_map else ""
                    base_kernel = call_key.rsplit("#", 1)[0] if "#" in call_key else call_key
                    kdef = k_details.get(base_kernel)
                    if kdef:
                        grp.kernel_code = kdef.source_code
                        grp.kernel_type = kdef.kernel_type

            for grp in groups:
                grp.record_ops = _build_record_ops(gm, grp.all_node_names, name_to_node=name_to_node)
                if replay_scripts:
                    grp.replay_script = _opdump_v1.render_script(
                        grp.record_ops)
                    by_name = {r.name: r for r in grp.record_ops}
                    for op in grp.ops:
                        if op.name in by_name:
                            op.replay_script = _opdump_v1.render_line(
                                by_name[op.name], set())

            if both or inputs_only:
                label = f"{kind}/{strategy}"
            else:
                label = strategy if len(strategies) > 1 else "groups"
            sections[label] = sections.get(label, []) + groups
            all_groups_flat.extend(groups)

        if inputs_only:
            tensors = _collect_inputs_only(gm, capture, kind=kind)
        else:
            tensors = _collect_tensors(gm, all_groups_flat, capture, kind=kind)

        if not include_params:
            param_names = set()
            phs = [n for n in gm.graph.nodes if n.op == "placeholder"]
            primal_map = (
                _build_primal_map(gm, capture) if kind == "forward" else {})
            for ph in phs:
                if ph.name in primal_map:
                    human = primal_map[ph.name]
                    if human.startswith("self.") and not human.startswith("input"):
                        param_names.add(ph.name)
            tensors = {k: v for k, v in tensors.items() if k not in param_names}

        kind_keys: dict[str, str] = {}
        for tname, tval in tensors.items():
            storage_name = (
                ("fw__" if kind == "forward" else "bw__")
                + _short_name(tname)
                if both else tname
            )
            kind_keys[tname] = storage_name
            all_tensors[storage_name] = tval
            info = dict(tensor_meta.get(tname, {}))
            info["original_name"] = tname
            all_tensor_meta[storage_name] = info
        tensor_keys[kind] = kind_keys

        primal_map = (
            _build_primal_map(gm, capture) if kind == "forward" else {})
        for pname, human_name in primal_map.items():
            storage_name = (
                ("fw__" if kind == "forward" else "bw__")
                + _short_name(pname)
                if both else pname
            )
            all_primal_map[storage_name] = human_name

    total_groups = sum(len(v) for v in sections.values())
    if total_groups == 0:
        logger.warning("No matching nodes found.")
        return []

    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    ext = path_obj.suffix.lower()

    if ext in (".h5", ".hdf5"):
        try:
            _write_h5_multi(str(path), sections, all_tensors,
                           all_primal_map, all_tensor_meta, stats=stats,
                           graph_code=graph_code,
                           graph_codes=graph_codes if both else None,
                           tensor_keys=tensor_keys if both else None)
        except ImportError:
            logger.warning("h5py not installed. Falling back to .pt format.")
            path = str(path_obj.with_suffix(".pt"))
            _write_pt_multi(path, sections, all_tensors,
                           all_primal_map, all_tensor_meta, stats=stats,
                           graph_code=graph_code,
                           graph_codes=graph_codes if both else None)
    else:
        _write_pt_multi(str(path), sections, all_tensors,
                       all_primal_map, all_tensor_meta, stats=stats,
                       graph_code=graph_code,
                       graph_codes=graph_codes if both else None)

    if scripts_dir:
        n_scripts = _write_scripts_dir(scripts_dir, sections)
        logger.info(f"Wrote {n_scripts} replay scripts -> {scripts_dir}/")

    n_tensors = len(all_tensors)
    parts = []
    for label, gs in sections.items():
        n_ops = sum(len(g.ops) for g in gs)
        parts.append(f"{label}: {len(gs)} groups ({n_ops} ops)")
    summary = ", ".join(parts)
    logger.info(f"Dumped {n_tensors} tensors [{summary}] -> {path}")

    all_flat = []
    for gs in sections.values():
        all_flat.extend(gs)
    return all_flat


def dump_model_ops(
    model: torch.nn.Module,
    *args,
    path: str = "model_ops.pt",
    group_by: str | list[str] = "line",
    which: str = "forward",
    include_params: bool = True,
    stats: bool = True,
    replay_scripts: bool = False,
    run_backward: bool = False,
    loss_fn: Callable | None = None,
    record_real_tensors: bool = True,
    nodes: list[str] | None = None,
    pattern: str | None = None,
    module: str | list[str] | None = None,
    category: str | None = None,
    lines: str | None = None,
    closure: bool = False,
    hide_views: bool = False,
    **kwargs,
) -> list[OpGroup]:
    """Convenience: capture aten graphs from a model and dump grouped tensors in one call."""
    output, capture = capture_aten_graphs(
        model, *args,
        run_backward=run_backward,
        loss_fn=loss_fn,
        record_real_tensors=record_real_tensors,
        **kwargs,
    )

    return dump_grouped_tensors(
        capture, path,
        group_by=group_by,
        which=which,
        include_params=include_params,
        stats=stats,
        replay_scripts=replay_scripts,
        nodes=nodes,
        pattern=pattern,
        module=module,
        category=category,
        lines=lines,
        closure=closure,
        hide_views=hide_views,
    )


def dump_cli(args=None):
    """CLI entry point for the dump subcommand."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="torch_graph dump",
        description="Dump tensors grouped by operation sets from a PyTorch model.",
    )
    parser.add_argument("script", help="Python script defining the model (or recipe)")
    parser.add_argument("-o", "--output", default="model_ops.h5",
                        help="Output path (.h5 or .pt, default: model_ops.h5)")
    parser.add_argument("--group-by", default="line",
                        help="Grouping strategy: line, module, op, triton, all. "
                             "Comma-separated for multiple (e.g., 'line,module')")
    parser.add_argument("--which", default="forward",
                        choices=["forward", "backward", "both"],
                        help="Which graph(s) to dump (default: forward)")
    parser.add_argument("--backward", action="store_true",
                        help="Capture backward pass (implies --which both)")
    parser.add_argument("--triton", action="store_true",
                        help="Capture Triton kernel mapping (required for --group-by triton)")

    parser.add_argument("--no-params", action="store_true", help="Exclude parameter tensors")
    parser.add_argument("--no-stats", action="store_true", help="Skip tensor statistics")
    parser.add_argument("--v1-replay-attrs", action="store_true",
                        help="Also write the v1 replay_script text attributes")
    parser.add_argument("--hide-views", action="store_true",
                        help="Omit view/reshape/getitem plumbing ops from output")
    parser.add_argument("--scripts-dir",
                        help="Also write standalone .py replay scripts to this directory")

    parser.add_argument("--nodes", help="Comma-separated node names")
    parser.add_argument("--pattern", help="Glob pattern on node names (e.g., 'attn*')")
    parser.add_argument("--module", help="nn.Module path substring (e.g., 'blocks.0.attn')")
    parser.add_argument("--category", help="Op category (e.g., 'linear_algebra')")
    parser.add_argument("--lines", help="Source line range (e.g., 'model.py:40-50')")
    parser.add_argument("--closure", action="store_true",
                        help="Expand selection to include all upstream dependencies")
    parser.add_argument("--setup-fn", default="setup",
                        help="Name of the setup function for recipe files (default: setup)")

    parsed = parser.parse_args(args)
    if not os.path.isfile(parsed.script):
        # the same one line `install` and `kbox` print, not a traceback
        print(f"Error: {parsed.script} not found", file=sys.stderr)
        sys.exit(1)

    gb_parts = [s.strip() for s in parsed.group_by.split(",")]
    valid = {"line", "module", "op", "all", "triton"}
    for gb in gb_parts:
        if gb not in valid:
            parser.error(f"Invalid group-by: {gb!r}. Choose from: {', '.join(sorted(valid))}")
    group_by_arg = gb_parts[0] if len(gb_parts) == 1 else gb_parts

    need_triton = parsed.triton or "triton" in gb_parts
    need_backward = parsed.backward
    which = "both" if need_backward else parsed.which

    # Detect if this is a recipe file (defines setup_fn) via static AST inspection
    # so the script is only executed once.
    capture = None
    _is_recipe = False
    try:
        tree = ast.parse(Path(parsed.script).read_text(encoding="utf-8"), filename=parsed.script)
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == parsed.setup_fn:
                _is_recipe = True
                break
            if isinstance(stmt, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == parsed.setup_fn for t in stmt.targets
            ):
                _is_recipe = True
                break
            if (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id == parsed.setup_fn
            ):
                _is_recipe = True
                break
            if isinstance(stmt, ast.ImportFrom) and any(
                (alias.asname or alias.name) == parsed.setup_fn for alias in stmt.names
            ):
                _is_recipe = True
                break
    except Exception as e:
        logger.debug("Recipe detection failed (%s: %s), treating as plain script", type(e).__name__, e)

    if _is_recipe:
        from torch_graph.extract import load_recipe, extract_training_step
        print(f"Loading recipe from {parsed.script} ({parsed.setup_fn})...")
        recipe = load_recipe(parsed.script, setup_fn=parsed.setup_fn)
        result = extract_training_step(
            model=recipe["model"],
            sample_args=recipe.get("sample_args", ()),
            loss_fn=recipe.get("loss_fn"),
            optimizer=recipe.get("optimizer"),
            get_batch=recipe.get("get_batch"),
            step_fn=recipe.get("step_fn"),
            steps=[0],
            record_real_tensors=True,
            triton=need_triton,
        )
        capture = result["capture"]
    else:
        from torch_graph.auto import extract_from_script
        print(f"Extracting model from {parsed.script}...")
        results = extract_from_script(
            parsed.script,
            output_dir=None,
            run_backward=need_backward,
            record_real_tensors=True,
            triton=need_triton,
            max_models=1,
        )
        if results:
            capture = results[0].capture

    if capture is None:
        # Exit 0, as main did: wrappers that dump many scripts treat a model-free script as done.
        print("No models found in script.")
        return
    node_list = parsed.nodes.split(",") if parsed.nodes else None

    groups = dump_grouped_tensors(
        capture, parsed.output,
        group_by=group_by_arg,
        which=which,
        include_params=not parsed.no_params,
        stats=not parsed.no_stats,
        replay_scripts=parsed.v1_replay_attrs,
        scripts_dir=parsed.scripts_dir,
        nodes=node_list,
        pattern=parsed.pattern,
        module=parsed.module,
        category=parsed.category,
        lines=parsed.lines,
        closure=parsed.closure,
        hide_views=parsed.hide_views,
    )

    if groups:
        print("\nGroups summary:")
        for g in groups:
            n_in = len(g.external_inputs)
            n_out = len(g.external_outputs)
            n_ops = len(g.ops)
            print(f"  {g.name}: {n_ops} ops, {n_in} inputs, {n_out} outputs")
