"""FX graph to Python source: the function body, the shared header and op browsing."""

from __future__ import annotations

import os
import re
from collections import Counter, OrderedDict
from io import StringIO
from pathlib import Path

import torch
from torch.fx import GraphModule

from torch_graph._capture_types import SourceTrace
from torch_graph._export_naming import (
    _clean_self_path,
    _compute_node_top_module,
    _detect_unique_groups,
    _extract_source_group,
    _format_compact_source_comments,
    _format_group_header,
    _generate_call_site,
    _generate_unique_fn_def,
    _graph_name_remap,
    _group_key,
    _lookup_source_trace,
    _shorten_source_path,
)
from torch_graph.uniquify import GroupInstance, UniqueGroup
from torch_graph._utils import RecordingInterpreter as _RecordInterp
from torch_graph.custom_ops import emit_custom_op_imports as _emit_custom_op_imports
from torch_graph.internal_ir import (
    callable_to_str as _ir_callable_to_str,
    fx_node_to_python as _ir_fx_node_to_python,
    graph_to_ir as _build_graph_ir,
    ir_graph_return_to_python as _ir_graph_return_to_python,
    ir_return_to_python as _ir_return_to_python,
)


def _collect_triton_kernels(*graph_modules: GraphModule) -> tuple[dict[int, dict], bool]:
    import inspect
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

    kernels: dict[int, dict] = {}
    has_tma = False
    for gm in graph_modules:
        for node in gm.graph.nodes:
            if node.op != "call_function":
                continue
            if getattr(node.target, "__name__", "") != "triton_kernel_wrapper_functional":
                continue

            if node.kwargs.get("tma_descriptor_metadata"):
                has_tma = True

            kernel_idx = node.kwargs.get("kernel_idx", 0)
            if kernel_idx in kernels:
                cai = node.kwargs.get("constant_args_idx", 0)
                if cai not in kernels[kernel_idx]["const_args_by_idx"]:
                    try:
                        kernels[kernel_idx]["const_args_by_idx"][cai] = kernel_side_table.get_constant_args(cai)
                    except Exception:
                        pass
                continue

            kernel_name = f"_triton_kernel_{kernel_idx}"
            source = None
            try:
                kernel_obj = kernel_side_table.get_kernel(kernel_idx)
                kernel_fn = kernel_obj.fn
                kernel_name = getattr(kernel_fn, "__name__", kernel_name)
                try:
                    source = inspect.getsource(kernel_fn)
                except (OSError, TypeError):
                    # kernel_fn is likely a JITFunction, not a raw function
                    if hasattr(kernel_fn, "fn"):
                        try:
                            source = inspect.getsource(kernel_fn.fn)
                        except (OSError, TypeError):
                            pass
                    if source is None and hasattr(kernel_fn, "raw_src"):
                        raw = kernel_fn.raw_src
                        if isinstance(raw, list):
                            source = "".join(raw)
                        elif isinstance(raw, str):
                            source = raw
                    if source is None and hasattr(kernel_fn, "src"):
                        source = "@triton.jit\n" + kernel_fn.src
            except Exception:
                pass

            const_args_by_idx: dict[int, dict] = {}
            cai = node.kwargs.get("constant_args_idx", 0)
            try:
                const_args_by_idx[cai] = kernel_side_table.get_constant_args(cai)
            except Exception:
                pass

            kernels[kernel_idx] = {
                "name": kernel_name,
                "source": source,
                "const_args_by_idx": const_args_by_idx,
            }

    return kernels, has_tma


def _emit_triton_kernels(buf, triton_kernels: dict[int, dict],
                         needs_tma: bool = False) -> None:
    if not triton_kernels:
        return

    buf.write("import triton\n")
    buf.write("import triton.language as tl\n")
    if needs_tma:
        buf.write("from triton.tools.tensor_descriptor import TensorDescriptor\n")
    buf.write("\n")

    emitted_names: set[str] = set()
    for kid in sorted(triton_kernels):
        kinfo = triton_kernels[kid]
        name = kinfo["name"]
        source = kinfo["source"]
        if name in emitted_names:
            continue
        emitted_names.add(name)

        if source:
            import textwrap
            source = textwrap.dedent(source)
            buf.write(f"# ── Triton kernel: {name} ──\n")
            buf.write(source)
            if not source.endswith("\n"):
                buf.write("\n")
            buf.write("\n")
        else:
            buf.write(f"# WARNING: Could not extract source for Triton kernel '{name}' (kernel_idx={kid})\n")
            buf.write(f"# You will need to define {name} manually.\n\n")


def _emit_standard_header(buf, op_providers=None, triton_kernels=None,
                           needs_tma: bool = False) -> None:
    buf.write("import operator\n")
    buf.write("import os\n")
    buf.write("import torch\n")
    # A fresh replay process lacks AOT primitives (prims.fma on CPU) until aot_autograd is imported.
    buf.write("import torch._functorch.aot_autograd  # register AOT primitives\n")
    buf.write("aten = torch.ops.aten  # shorthand for low-level ops\n\n")
    if op_providers:
        _emit_custom_op_imports(buf, op_providers)
    if triton_kernels:
        _emit_triton_kernels(buf, triton_kernels, needs_tma=needs_tma)
    buf.write("# Device: defaults to CUDA if available, use --cpu to force CPU\n")
    buf.write("import argparse as _argparse\n")
    buf.write('_dev_parser = _argparse.ArgumentParser(add_help=False)\n')
    buf.write('_dev_parser.add_argument("--cpu", action="store_true", help="Force CPU execution")\n')
    buf.write('_dev_parser.add_argument("--atol", type=float, default=None, help="Absolute tolerance for verification")\n')
    buf.write('_dev_parser.add_argument("--rtol", type=float, default=None, help="Relative tolerance for verification")\n')
    buf.write('_dev_args, _ = _dev_parser.parse_known_args('
              'None if __name__ == "__main__" else [])\n')
    # TORCH_GRAPH_DEVICE wins: an imported artifact ignores argv.
    buf.write('_device = os.environ.get("TORCH_GRAPH_DEVICE") or ("cpu" if _dev_args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))\n')


_SINGLE_ASSIGN_RE = re.compile(r"^(\w+)(?:\s*:\s*'[^']*')?\s*=\s")

# How many dead locals to accumulate before emitting a checkpoint + `del`.
# Cosmetic: trades this many already-dead tensors against 3 extra lines.
_DEL_BATCH = 24


def export_graph_to_python(
    graph_module: GraphModule,
    fn_name: str = "forward",
    inline_threshold: int = 1000,
    primal_map: dict[str, str] | None = None,
    annotate_sources: bool = True,
    source_map: dict[str, SourceTrace] | None = None,
    is_backward: bool = False,
    named_intermediates: bool = False,
    dynamic_dims_comment: str | None = None,
    kernel_map: dict[str, str] | None = None,
    uniquify: bool = False,
    uniquify_depth: int = -1,
    uniquify_min_ops: int = 0,
    uniquify_strategy: str = "module",
    _unique_fn_defs: list[str] | None = None,
    _unique_groups: list | None = None,
    _name_remap_out: dict | None = None,
    record_locals_hook: bool = False,
    free_dead_locals: bool = False,
) -> str:
    """Export an FX GraphModule as a standalone Python function. free_dead_locals emits ``del``
    after each local's last read (with a verification checkpoint first when record_locals_hook
    is set)."""
    buf = StringIO()
    graph = graph_module.graph
    ir_graph = _build_graph_ir(graph_module, fn_name=fn_name, placeholder_display_names=primal_map, source_map=source_map)
    ir_nodes_by_name = {node["name"]: node for node in ir_graph["nodes"]}

    name_remap = _graph_name_remap(graph, named_intermediates, primal_map, source_map)

    if _name_remap_out is not None:
        _name_remap_out.update(name_remap)

    def remap(name: str) -> str:
        return name_remap.get(name, name)

    placeholders = [
        (remap(entry["name"]), f": '{entry['annotation']}'" if entry.get("annotation") else "")
        for entry in ir_graph["placeholders"]
    ]

    if len(placeholders) <= 3:
        params = ", ".join(f"{name}{ann}" for name, ann in placeholders)
        buf.write(f"def {fn_name}({params}):\n")
    else:
        buf.write(f"def {fn_name}(\n")
        for i, (name, ann) in enumerate(placeholders):
            buf.write(f"    {name}{ann},\n")
        buf.write("):\n")

    if dynamic_dims_comment:
        buf.write(f"    # {dynamic_dims_comment}\n")

    compute_nodes = [n for n in graph.nodes if n.op not in ("placeholder", "output")]
    common_source_dir = None
    if source_map:
        source_dirs = []
        for node in compute_nodes:
            mod_path, _, src_fn = _extract_source_group(node)
            trace = _lookup_source_trace(mod_path, src_fn, source_map)
            if trace and trace.file:
                if "/dist-packages/" in trace.file:
                    continue
                source_dirs.append(os.path.dirname(trace.file))
        if source_dirs:
            try:
                common_source_dir = os.path.commonpath(source_dirs)
            except ValueError:
                common_source_dir = None

    _remap_re = None
    if name_remap:
        # Sort by length descending so longer names match first (e.g. primals_10 before primals_1)
        sorted_names = sorted(name_remap.keys(), key=len, reverse=True)
        # (?<![.]) keeps node 't' from matching inside 'aten.t.default'.
        pattern = r'(?<![.])\b(?:' + '|'.join(re.escape(n) for n in sorted_names) + r')\b'
        _remap_re = re.compile(pattern)

    kernel_op_counts: dict[str, int] = {}
    if kernel_map:
        kernel_op_counts = Counter(
            kernel_map[n.name] for n in compute_nodes if n.name in kernel_map
        )

    unique_groups: list[UniqueGroup] = []
    unique_skip_nodes: set[str] = set()      # nodes to skip (emitted via call site)
    unique_call_at: dict[str, tuple[UniqueGroup, GroupInstance]] = {}  # node.name -> (group, inst)
    if uniquify:
        unique_groups = _detect_unique_groups(
            compute_nodes, ir_nodes_by_name, name_remap, source_map, is_backward,
            max_depth=uniquify_depth, min_ops=uniquify_min_ops,
            strategy=uniquify_strategy,
        )
        for group in unique_groups:
            if _unique_fn_defs is not None:
                _unique_fn_defs.append(_generate_unique_fn_def(group))
            if _unique_groups is not None:
                _unique_groups.append(group)
            for inst in group.instances:
                if inst.first_node:
                    unique_call_at[inst.first_node] = (group, inst)
            unique_skip_nodes.update(group.all_node_names)

    # Dead-local plan: del each local after its last FX reader. Placeholders, outputs, non-plain
    # bindings and locals read where we cannot place them stay live; a wrong plan raises NameError.
    del_batches: dict[int, list[str]] = {}
    if free_dead_locals:
        import bisect

        nodes_by_name = {n.name: n for n in graph.nodes}
        node_index = {n.name: i for i, n in enumerate(compute_nodes)}

        # indices whose iteration writes a line (mirrors the emit loop below)
        emits: set[int] = set()
        for i, n in enumerate(compute_nodes):
            if n.name in unique_skip_nodes:
                if n.name in unique_call_at:
                    emits.add(i)
                continue
            irn = ir_nodes_by_name.get(n.name)
            if irn is not None and irn.get("python"):
                emits.add(i)

        # where each node's value materialises and the local it binds; nodes
        # inside a uniquified helper materialise at their call site
        emit_pos: dict[str, int] = {}
        local_of: dict[str, str] = {}
        for group in unique_groups:
            for inst in group.instances:
                site = node_index.get(inst.first_node) if inst.first_node else None
                if site is None:
                    continue
                # output_map holds remapped names, not raw FX names.
                outs = set(inst.output_map.values())
                # node_names also holds the instance's nodes with no IR entry; they take the site too.
                for nname in inst.node_names:
                    emit_pos[nname] = site
                    if remap(nname) in outs:
                        local_of[nname] = remap(nname)
        for i, n in enumerate(compute_nodes):
            if n.name in emit_pos:
                continue
            emit_pos[n.name] = i
            irn = ir_nodes_by_name.get(n.name)
            if irn is None or not irn.get("python"):
                continue
            gen = remap(n.name)
            head = irn["python"].split("\n", 1)[0]
            if _remap_re is not None:
                head = _remap_re.sub(lambda m: name_remap[m.group(0)], head)
            # A single plain target, optionally annotated.  Tuple unpacks,
            # in-place statements and multi-line emissions are left alone.
            m = _SINGLE_ASSIGN_RE.match(head)
            if m is not None and m.group(1) == gen:
                local_of[n.name] = gen

        deaths: dict[int, list[str]] = {}
        for name, gen in local_of.items():
            fx = nodes_by_name.get(name)
            if fx is None:
                continue
            pos, keep = emit_pos[name], False
            for u in fx.users:
                ui = emit_pos.get(u.name)
                if u.op == "output" or ui is None:
                    keep = True   # returned, or read somewhere we can't place
                    break
                pos = max(pos, ui)
            if not keep:
                deaths.setdefault(pos, []).append(gen)

        ordered = sorted(emits)
        pend: list[str] = []
        seen: set[str] = set()
        for pos in sorted(deaths):
            j = bisect.bisect_left(ordered, pos)
            if j >= len(ordered):
                continue          # nothing emits after this — leave it live
            for gen in sorted(deaths[pos]):
                if gen not in seen:   # name_remap collisions would double-del
                    seen.add(gen)
                    pend.append(gen)
            if len(pend) >= _DEL_BATCH:
                del_batches.setdefault(ordered[j], []).extend(pend)
                pend = []
        # a sub-batch tail is left live; the trailing checkpoint covers it

    _del_header_written = [False]

    def _emit_dels(idx: int) -> None:
        names = del_batches.get(idx)
        if not names:
            return
        if not _del_header_written[0]:
            _del_header_written[0] = True
            buf.write("\n    # Intermediates below are handed to the verification hook at their\n")
            buf.write("    # last use and then released, so running this function costs the live\n")
            buf.write("    # set rather than every tensor the graph produces. Removing a `del`\n")
            buf.write("    # line is always safe; adding a later read of a freed name is not.\n")
        if record_locals_hook:
            tup = ", ".join(repr(n) for n in names)
            buf.write("    if globals().get('_tg_record') is not None:\n")
            buf.write(f"        globals()['_tg_record'](locals(), ({tup},))\n")
        buf.write(f"    del {', '.join(names)}\n")

    current_group_key = None
    current_kernel = None
    current_top_module = None

    for _ni, node in enumerate(compute_nodes):
        if node.name in unique_skip_nodes:
            if node.name in unique_call_at:
                group, inst = unique_call_at[node.name]
                info = _compute_node_top_module(node)
                if info:
                    top_path = info[0]
                    if top_path != current_top_module:
                        current_top_module = top_path
                        buf.write(f"\n    # {'═' * 64}\n")
                        buf.write(f"    # {top_path} ({group.module_type})\n")
                        buf.write(f"    # {'═' * 64}\n")
                call_lines = _generate_call_site(group, inst, name_remap)
                for cl in call_lines:
                    buf.write(f"{cl}\n")
                _emit_dels(_ni)
            continue

        ir_node = ir_nodes_by_name.get(node.name)
        if ir_node is None:
            continue
        line = ir_node["python"]
        if not line:
            continue

        if _remap_re is not None:
            line = _remap_re.sub(lambda m: name_remap[m.group(0)], line)

        if kernel_map and node.op not in ("output",):
            node_kernel = kernel_map.get(node.name)
            if node_kernel and node_kernel != current_kernel:
                current_kernel = node_kernel
                n_ops = kernel_op_counts.get(node_kernel, 0)
                ktype = "cuBLAS" if "extern" in node_kernel else "triton"
                label = f"Kernel: {node_kernel} ({ktype}, {n_ops} ops)"
                buf.write(f"\n    # ══ {label} {'═' * max(1, 56 - len(label))}\n")

        if annotate_sources and node.op not in ("output",):
            mod_path, mod_type, src_fn = _extract_source_group(node)
            trace = _lookup_source_trace(mod_path, src_fn, source_map)

            compact_lines = []
            annotation_key = None

            if mod_path:
                annotation_key = ("module", _group_key(node))
            elif trace:
                compact_lines = _format_compact_source_comments(trace, common_source_dir)
                annotation_key = (
                    "source",
                    _shorten_source_path(trace.file, common_source_dir),
                    trace.line,
                    trace.code,
                )
            elif src_fn:
                annotation_key = ("source_fn", src_fn)

            if annotation_key and annotation_key != current_group_key:
                current_group_key = annotation_key

                if mod_path:
                    clean = _clean_self_path(mod_path)
                    # Top-level: first nn.Module boundary with numeric index (e.g. self.transformer.h.0)
                    parts = clean.split(".")
                    top = clean
                    for i, p in enumerate(parts):
                        if p.isdigit() and i >= 2:
                            top = ".".join(parts[:i + 1])
                            break
                    else:
                        # No numeric index — use depth-2 path (e.g. self.transformer.wte)
                        top = ".".join(parts[:min(3, len(parts))])
                    if top != current_top_module:
                        current_top_module = top
                        buf.write(f"\n    # {'═' * 64}\n")
                        buf.write(f"    # {top}\n")
                        buf.write(f"    # {'═' * 64}\n")

                if compact_lines:
                    buf.write("\n")
                    for cl in compact_lines:
                        buf.write(f"    # {cl}\n")
                else:
                    header_lines = _format_group_header(
                        mod_path,
                        mod_type,
                        src_fn,
                        trace,
                        is_backward=is_backward,
                        common_source_dir=common_source_dir,
                    )
                    if header_lines:
                        buf.write("\n")
                        for hl in header_lines:
                            buf.write(f"    # {hl}\n")

        line += ir_node.get("stride_comment", "")
        for sub in line.split("\n"):
            buf.write(f"    {sub}\n")
        _emit_dels(_ni)

    if record_locals_hook:
        # Generated names are the capture-time node names (modulo name_remap in the .pt meta), so this
        # verifies the exported code itself; re-running the GM pickle is unsound because its re-trace
        # renames nodes and constant-folds. names=None flushes everything still live.
        buf.write("    if globals().get('_tg_record') is not None:\n")
        buf.write("        globals()['_tg_record'](locals(), None)\n")
    # A flat single output returns bare, as FX-unwrapped exports always have;
    # wider or nested containers keep their identity.
    returns = ir_graph.get("returns", [])
    if len(returns) == 1 and returns[0].get("kind") not in {"tuple", "list", "dict"}:
        return_line = _ir_return_to_python(returns)
    else:
        return_line = _ir_graph_return_to_python(ir_graph)
    if _remap_re is not None:
        return_line = _remap_re.sub(lambda m: name_remap[m.group(0)], return_line)
    buf.write(f"    {return_line}\n")

    return buf.getvalue()


def trace_tensors_from_graph(
    graph_module: GraphModule,
    *args,
    names: list[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Run a GraphModule and return every intermediate tensor (or only ``names``)."""
    interp = _RecordInterp(graph_module)
    interp.run(*args)
    recorded = interp.recorded
    if names is not None:
        recorded = {k: v for k, v in recorded.items() if k in names}
    return recorded


def extract_subgraph(
    graph_module: GraphModule,
    node_names: list[str],
    output_path: str | None = None,
) -> str:
    """Extract a subset of ops into a standalone function."""
    graph = graph_module.graph
    name_to_node = {n.name: n for n in graph.nodes}

    target_nodes = []
    for name in node_names:
        if name not in name_to_node:
            raise ValueError(f"Node '{name}' not found in graph. "
                             f"Available: {list(name_to_node.keys())[:20]}...")
        target_nodes.append(name_to_node[name])

    target_set = set(node_names)

    required_inputs = OrderedDict()
    for node in target_nodes:
        for inp in node.all_input_nodes:
            if inp.name not in target_set:
                if inp.name not in required_inputs:
                    val = inp.meta.get("val")
                    shape = list(val.shape) if hasattr(val, "shape") else []
                    dtype = val.dtype if hasattr(val, "dtype") else torch.float32
                    required_inputs[inp.name] = (shape, dtype)

    outputs = []
    for node in target_nodes:
        is_output = len(node.users) == 0
        for user in node.users:
            if user.name not in target_set:
                is_output = True
                break
        if is_output:
            outputs.append(node.name)

    buf = StringIO()
    buf.write("import operator\n")
    buf.write("import torch\n")
    buf.write("aten = torch.ops.aten\n\n")

    buf.write("# Required input tensors\n")
    for inp_name, (shape, dtype) in required_inputs.items():
        ctor = "torch.randn" if dtype.is_floating_point else "torch.zeros"
        buf.write(f"{inp_name} = {ctor}({shape}, dtype={dtype})\n")
    buf.write("\n")

    params = ", ".join(required_inputs.keys())
    buf.write(f"def extracted({params}):\n")

    all_graph_nodes = list(graph.nodes)
    for node in all_graph_nodes:
        if node.name not in target_set:
            continue
        line = _ir_fx_node_to_python(node)
        if not line:
            continue
        line = re.sub(r"%(\w+)", r"\1", line)
        buf.write(f"    {line}\n")

    if outputs:
        buf.write(f"    return ({', '.join(outputs)},)\n")
    buf.write("\n")

    buf.write("# Run it:\n")
    buf.write(f"result = extracted({params})\n")
    buf.write("if isinstance(result, tuple):\n")
    buf.write("    for i, t in enumerate(result):\n")
    buf.write("        if isinstance(t, torch.Tensor):\n")
    buf.write("            print(f'  [{i}] shape={t.shape}, dtype={t.dtype}')\n")
    buf.write("elif isinstance(result, torch.Tensor):\n")
    buf.write("    print(f'  shape={result.shape}, dtype={result.dtype}')\n")

    code = buf.getvalue()

    if output_path:
        Path(output_path).write_text(code)

    return code


def list_ops(graph_module: GraphModule) -> list[dict]:
    """List all operations in a graph with their metadata."""
    ops = []
    for node in graph_module.graph.nodes:
        if node.op in ("placeholder", "output"):
            continue

        target = _ir_callable_to_str(node.target) if node.op == "call_function" else str(node.target)
        shape = ""
        if "val" in node.meta:
            val = node.meta["val"]
            if isinstance(val, torch.Tensor):
                shape = str(list(val.shape))

        mod_path, mod_type, src_fn = _extract_source_group(node)
        group = _format_group_header(mod_path, mod_type, src_fn)

        ops.append({
            "name": node.name,
            "op_type": node.op,
            "target": target,
            "shape": shape,
            "inputs": [inp.name for inp in node.all_input_nodes],
            "group": group,
        })
    return ops
