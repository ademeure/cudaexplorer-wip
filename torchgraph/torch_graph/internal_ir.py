"""Shared canonical IR for FX/AOT graphs: the source of truth for executable Python and lossless IR
JSON. Viewer JSON stays a separate, lossy projection."""

from __future__ import annotations

from typing import Any
from dataclasses import dataclass
from functools import cached_property
import re

import torch
from torch.fx import GraphModule, Node


def target_to_str(target: Any) -> str:
    """Normalize a node target to a stable string."""
    if hasattr(target, "__name__"):
        return target.__name__
    if hasattr(target, "name"):
        try:
            return target.name()
        except Exception:
            pass
    return str(target)


def tensor_meta(val: Any) -> dict[str, Any] | None:
    """Extract compact tensor metadata when available."""
    if isinstance(val, torch.Tensor):
        return {
            "shape": list(val.shape),
            "dtype": str(val.dtype),
            "device": str(val.device),
        }
    return None


# Plumbing ops (reshape/index/alias, no compute); op_dump imports this set.
_VIEW_TARGETS = frozenset({
    "view", "reshape", "permute", "transpose", "expand", "contiguous",
    "unsqueeze", "squeeze", "slice", "select", "split", "unbind", "chunk",
    "narrow", "as_strided", "alias", "detach", "clone", "t", "flatten",
    "getitem",
})


def _is_view_node(node: Node) -> bool:
    if node.op not in ("call_function", "call_method"):
        return False
    parts = callable_to_str(node.target).lower().split(".")
    op_name = parts[1] if len(parts) >= 2 and parts[0] == "aten" else parts[-1]
    return op_name in _VIEW_TARGETS


def _stride_comment(node: Node) -> str:
    val = node.meta.get("val")
    view = _is_view_node(node)

    def _fmt(t: torch.Tensor) -> str:
        return f"strides={tuple(t.stride())}, contiguous={t.is_contiguous()}"

    if isinstance(val, torch.Tensor):
        return f"  # {_fmt(val)}, view={view}"
    if isinstance(val, (tuple, list)):
        parts = [f"out{i}: {_fmt(v)}" for i, v in enumerate(val) if isinstance(v, torch.Tensor)]
        if parts:
            return "  # " + "; ".join(parts) + f", view={view}"
    return f"  # view={view}" if view else ""


def placeholder_annotation(node: Node) -> str:
    """Return the exported placeholder type annotation string."""
    meta = tensor_meta(node.meta.get("val"))
    if not meta:
        return ""
    dims = ", ".join(str(s) for s in meta["shape"])
    dtype_name = meta["dtype"].split(".")[-1]
    return f"{dtype_name}[{dims}]"


def _nonfinite_token(value: float) -> str | None:
    """repr() of inf/nan is a bare name (NameError in generated code) and json.dumps emits non-
    standard tokens, so IR encodes them as strings."""
    if value != value:
        return "nan"
    if value == float("inf"):
        return "inf"
    if value == float("-inf"):
        return "-inf"
    return None


def _float_to_ir(value: float):
    token = _nonfinite_token(value)
    return value if token is None else token


def _float_literal(value) -> str:
    if isinstance(value, str):  # "nan" / "inf" / "-inf" token
        return f'float("{value}")'
    if isinstance(value, float):
        token = _nonfinite_token(value)
        if token is not None:
            return f'float("{token}")'
    return repr(value)


def value_to_ir(value: Any) -> dict[str, Any]:
    """Serialize a node arg/kwarg/return value."""
    if isinstance(value, Node):
        return {"node": value.name}
    if value is None:
        return {"kind": "none", "value": None}
    if isinstance(value, bool):
        return {"kind": "bool", "value": value}
    if isinstance(value, int):
        return {"kind": "int", "value": value}
    if isinstance(value, float):
        return {"kind": "float", "value": _float_to_ir(value)}
    if isinstance(value, complex):
        return {
            "kind": "complex",
            "real": _float_to_ir(value.real),
            "imag": _float_to_ir(value.imag),
        }
    if isinstance(value, str):
        return {"kind": "str", "value": value}
    if isinstance(value, slice):
        return {
            "kind": "slice",
            "start": value_to_ir(value.start),
            "stop": value_to_ir(value.stop),
            "step": value_to_ir(value.step),
        }
    if isinstance(value, tuple):
        return {"kind": "tuple", "items": [value_to_ir(v) for v in value]}
    if isinstance(value, list):
        return {"kind": "list", "items": [value_to_ir(v) for v in value]}
    if isinstance(value, dict):
        return {
            "kind": "dict",
            "items": [
                {"key": value_to_ir(k), "value": value_to_ir(v)}
                for k, v in value.items()
            ],
        }
    if isinstance(value, torch.dtype):
        return {"kind": "torch_dtype", "value": str(value)}
    if isinstance(value, torch.device):
        return {"kind": "torch_device", "value": str(value)}
    if isinstance(value, torch.layout):
        return {"kind": "torch_layout", "value": str(value)}
    if isinstance(value, torch.memory_format):
        return {"kind": "torch_memory_format", "value": str(value)}
    if isinstance(value, torch.Tensor):
        # AOT/Dynamo lifts tensor constants to placeholders/get_attr slots
        # before they reach aten node args. This fallback covers manually
        # built or non-AOT FX graphs and keeps the repr-based limitation.
        return {
            "kind": "tensor_literal",
            "meta": tensor_meta(value),
            "python": repr(value),
        }
    # A torch op as an argument (auto_functionalized_v2's first) keeps its exact overload.
    if _is_torch_callable(value):
        return {
            "kind": "torch_callable",
            "python": _callable_to_str_exact(value),
        }
    return {
        "kind": "python_repr",
        "python": repr(value),
    }


def ir_value_to_python(value: dict[str, Any]) -> str:
    """Convert an IR value back to Python source."""
    if "node" in value:
        return value["node"]
    kind = value["kind"]
    if kind == "none":
        return "None"
    if kind in {"bool", "int", "str"}:
        return repr(value["value"])
    if kind == "float":
        return _float_literal(value["value"])
    if kind == "complex":
        return f"complex({_float_literal(value['real'])}, {_float_literal(value['imag'])})"
    if kind == "slice":
        start = ir_value_to_python(value["start"])
        stop = ir_value_to_python(value["stop"])
        step = ir_value_to_python(value["step"])
        return f"slice({start}, {stop}, {step})"
    if kind == "tuple":
        items = ", ".join(ir_value_to_python(v) for v in value["items"])
        if len(value["items"]) == 1:
            return f"({items},)"
        return f"({items})"
    if kind == "list":
        return "[" + ", ".join(ir_value_to_python(v) for v in value["items"]) + "]"
    if kind == "dict":
        return "{" + ", ".join(
            f"{ir_value_to_python(item['key'])}: {ir_value_to_python(item['value'])}"
            for item in value["items"]
        ) + "}"
    if kind == "torch_dtype":
        return value["value"]
    if kind == "torch_device":
        return f"torch.device({value['value']!r})"
    if kind in {"torch_layout", "torch_memory_format"}:
        return value["value"]
    if kind in {"python_repr", "tensor_literal", "torch_callable"}:
        return value["python"]
    raise ValueError(f"Unsupported IR value kind: {kind}")


def graph_output_ir(gm: GraphModule) -> list[dict[str, Any]]:
    """Legacy flat return projection from the canonical whole expression."""
    output = next((node for node in gm.graph.nodes if node.op == "output"), None)
    return NodeRecord.from_node(output).return_values if output is not None else []


def _render_tensor_data(data: Any) -> str:
    """A round-trippable literal: non-finite values as float("inf") etc., since bare inf/nan
    NameError at import."""
    if isinstance(data, list):
        return "[" + ", ".join(_render_tensor_data(d) for d in data) + "]"
    if isinstance(data, float):
        return _float_literal(data)
    if isinstance(data, complex):
        # repr(complex(inf, nan)) is '(inf+nanj)': route each part through the float rendering.
        return (f"complex({_render_tensor_data(data.real)}, "
                f"{_render_tensor_data(data.imag)})")
    return repr(data)


def tensor_to_constructor(
    tensor: torch.Tensor,
    name: str,
    threshold: int = 1000,
    comment: str = "",
) -> str:
    """Convert a tensor to a Python constructor string."""
    from torch_graph._utils import is_fake

    suffix = f"  # {comment}" if comment else ""

    def _device_kwarg(t: torch.Tensor) -> str:
        if str(t.device) != "cpu":
            return f", device='{t.device}'"
        return ""

    def _stub() -> str:
        shape = list(tensor.shape)
        ctor = "torch.randn" if tensor.dtype.is_floating_point else "torch.zeros"
        dev = _device_kwarg(tensor)
        return f"{name} = {ctor}({shape}, dtype={tensor.dtype}{dev}){suffix or f'  # shape={shape}'}"

    if is_fake(tensor):
        return _stub()

    try:
        _ = tensor.untyped_storage()
    except Exception:
        return _stub()

    if tensor.numel() <= threshold:
        try:
            dev = _device_kwarg(tensor)
            if tensor.ndim == 0:
                item = _render_tensor_data(tensor.item())
                return f"{name} = torch.tensor({item}, dtype={tensor.dtype}{dev}){suffix}"
            data = _render_tensor_data(tensor.detach().cpu().tolist())
            return f"{name} = torch.tensor({data}, dtype={tensor.dtype}{dev}){suffix}"
        except Exception:
            return _stub()

    shape = list(tensor.shape)
    return f'{name} = weights["{name}"]{suffix or f"  # shape={shape}, dtype={tensor.dtype}"}'


# get_attr constants are never saved to the weights .pt, so weights["..."] would fail far from the
# cause: inline well past the 1000-element default, and raise loudly above this limit.
_GET_ATTR_INLINE_LIMIT = 65536


def _get_attr_tensor_to_python(val: torch.Tensor, name: str) -> str:
    """get_attr constants have no weights-file backing: inline up to _GET_ATTR_INLINE_LIMIT or fail
    loudly."""
    from torch_graph._utils import is_fake

    if is_fake(val):
        # Fake tensors render as stubs. Don't touch numel(): a symbolic SymInt comparison adds guards.
        return tensor_to_constructor(val, name)
    try:
        numel = int(val.numel())
    except Exception:
        return tensor_to_constructor(val, name)
    if numel <= _GET_ATTR_INLINE_LIMIT:
        return tensor_to_constructor(val, name, threshold=_GET_ATTR_INLINE_LIMIT)
    msg = (
        f"get_attr tensor constant {name!r} has {numel} elements - too large "
        f"to inline, and get_attr constants are never saved to the weights "
        f"file (a weights[...] reference would fail at replay with an "
        f"unrelated NameError/KeyError). Reduce the constant size, or extend "
        f"save_step_data to persist get_attr constants."
    )
    return f"raise RuntimeError({msg!r})"


def _is_torch_callable(value: Any) -> bool:
    """OpOverload, OpOverloadPacket and HigherOrderOperator, whose repr() is not valid Python."""
    try:
        from torch._ops import OpOverload, OpOverloadPacket, HigherOrderOperator
        if isinstance(value, (OpOverload, OpOverloadPacket, HigherOrderOperator)):
            return True
    except ImportError:
        pass
    module = getattr(value, "__module__", "") or ""
    if module.startswith("torch.") and repr(value).startswith("<"):
        if hasattr(value, "name") and callable(getattr(value, "name", None)):
            return True
    return False


def _callable_to_str_exact(target: Any) -> str:
    """A torch op as a value (auto_functionalized_v2's first arg) keeps its exact overload,
    .default included; a packet resolves to .default."""
    try:
        from torch._ops import OpOverload, OpOverloadPacket
    except ImportError:
        return callable_to_str(target)

    if isinstance(target, OpOverload):
        try:
            name = target.name()  # e.g. "aten::mm" or "flash_attn_3::_flash_attn_backward"
            overload = getattr(target, "_overloadname", None)
            if "::" in name:
                namespace, op_name = name.split("::", 1)
                # op_name may include the overload ("add.Tensor") or omit "default" ("mm").
                if overload and "." not in op_name:
                    op_name = f"{op_name}.{overload}"
                prefix = f"{namespace}." if namespace == "aten" else f"torch.ops.{namespace}."
                return f"{prefix}{op_name}"
        except Exception:
            pass
    elif isinstance(target, OpOverloadPacket):
        # Prefer .default; else the packet path itself.
        default_overload = getattr(target, "default", None)
        if isinstance(default_overload, OpOverload):
            return _callable_to_str_exact(default_overload)
        try:
            qname = target._qualified_op_name  # e.g. "aten::add"
            if "::" in qname:
                namespace, op_name = qname.split("::", 1)
                prefix = f"{namespace}." if namespace == "aten" else f"torch.ops.{namespace}."
                return f"{prefix}{op_name}"
        except Exception:
            pass

    return callable_to_str(target)


def callable_to_str(target: Any) -> str:
    """Convert a callable target to its fully-qualified string."""
    module = getattr(target, "__module__", None)
    qualname = getattr(target, "__qualname__", None)

    if "torch.ops" in str(target) or (
        hasattr(target, "name") and callable(getattr(target, "name", None))
    ):
        try:
            name = target.name()
            if "::" in name:
                namespace, remainder = name.split("::", 1)
                op_parts = remainder.split(".")
                prefix = f"{namespace}." if namespace == "aten" else f"torch.ops.{namespace}."
                if len(op_parts) == 1:
                    return f"{prefix}{op_parts[0]}"
                if op_parts[-1] == "default":
                    return f"{prefix}{'.'.join(op_parts[:-1])}"
                return f"{prefix}{'.'.join(op_parts)}"
            # Module-qualified, so a HOP name (flex_attention) cannot collide with an FX node name.
            if module and module.startswith("torch."):
                return f"{module}.{name}"
            return f"torch.ops.{name}"
        except Exception:
            pass

    if module and qualname:
        if module == "_operator":
            return f"operator.{qualname}"
        if module == "torch":
            name = getattr(target, "__name__", "")
            # Builtins expose an internal class qualname but live on torch.
            if name and getattr(torch, name, None) is target:
                return f"torch.{name}"
            return f"torch.{qualname}"
        if module.startswith("torch."):
            return f"{module}.{qualname}"

    text = str(target)
    if "aten." in text:
        return f"torch.ops.{text.split('torch.ops.')[-1]}" if "torch.ops." in text else text
    return text


def _is_triton_wrapper(node: Node) -> bool:
    return (node.op == "call_function"
            and getattr(node.target, "__name__", "") == "triton_kernel_wrapper_functional")


def _triton_node_to_python(node: Node) -> str:
    """Clones, TMA descriptors, the kernel launch, then a dict so getitem nodes resolve outputs."""
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

    kernel_idx = node.kwargs.get("kernel_idx", 0)
    constant_args_idx = node.kwargs.get("constant_args_idx", 0)
    grid = node.kwargs.get("grid", [(1, 1, 1)])
    tensor_kwargs = node.kwargs.get("kwargs", {})
    tensors_to_clone = node.kwargs.get("tensors_to_clone", [])
    tma_metadata = node.kwargs.get("tma_descriptor_metadata", {})

    try:
        kernel_obj = kernel_side_table.get_kernel(kernel_idx)
        kernel_name = getattr(kernel_obj.fn, "__name__", f"_triton_kernel_{kernel_idx}")
    except Exception:
        kernel_name = f"_triton_kernel_{kernel_idx}"

    try:
        const_args = kernel_side_table.get_constant_args(constant_args_idx)
    except Exception:
        const_args = {}

    lines = []

    clone_map = {}
    for arg_name in tensors_to_clone:
        tensor_node = tensor_kwargs.get(arg_name)
        if tensor_node is not None:
            src = tensor_node.name if isinstance(tensor_node, Node) else str(tensor_node)
            clone_name = f"_{node.name}_{arg_name}"
            lines.append(f"{clone_name} = {src}.clone()")
            clone_map[arg_name] = clone_name

    tma_var_map = {}  # arg_name -> TMA variable name
    for arg_name, meta in tma_metadata.items():
        # meta format: ('stable', (block_shape,))
        if isinstance(meta, tuple) and len(meta) >= 2:
            block_shape = meta[1]
            if isinstance(block_shape, tuple) and len(block_shape) >= 1:
                block_shape = list(block_shape[0])
            else:
                block_shape = list(block_shape)
        else:
            continue

        if arg_name in clone_map:
            tensor_src = clone_map[arg_name]
        else:
            tensor_node = tensor_kwargs.get(arg_name)
            if isinstance(tensor_node, Node):
                tensor_src = tensor_node.name
            else:
                continue

        tma_var = f"_{node.name}_{arg_name}_tma"
        lines.append(f"{tma_var} = TensorDescriptor.from_tensor({tensor_src}, {block_shape})")
        tma_var_map[arg_name] = tma_var

    call_args = []
    for arg_name, tensor_node in tensor_kwargs.items():
        if arg_name in tma_var_map:
            call_args.append(f"{arg_name}={tma_var_map[arg_name]}")
        elif arg_name in clone_map:
            call_args.append(f"{arg_name}={clone_map[arg_name]}")
        elif isinstance(tensor_node, Node):
            call_args.append(f"{arg_name}={tensor_node.name}")
        else:
            call_args.append(f"{arg_name}={ir_value_to_python(value_to_ir(tensor_node))}")

    for arg_name, val in const_args.items():
        call_args.append(f"{arg_name}={val!r}")

    if len(grid) == 1 and isinstance(grid[0], (tuple, list)):
        grid_str = repr(tuple(grid[0]))
    else:
        grid_str = repr(tuple(grid))

    lines.append(f"{kernel_name}[{grid_str}]({', '.join(call_args)})")

    dict_items = []
    for arg_name, tensor_node in tensor_kwargs.items():
        if arg_name in clone_map:
            dict_items.append(f"'{arg_name}': {clone_map[arg_name]}")
        elif isinstance(tensor_node, Node):
            dict_items.append(f"'{arg_name}': {tensor_node.name}")
    lines.append(f"{node.name} = {{{', '.join(dict_items)}}}")

    return "\n".join(lines)


def _graphmodule_to_python(gm: GraphModule, name: str) -> str:
    ir = graph_to_ir(gm, fn_name=name, subgraph=True)
    # A subgraph with no explicit return is an identity on its last input.
    if not any(node.op == "output" for node in gm.graph.nodes) and ir["placeholders"]:
        ir["returns"] = [{"node": ir["placeholders"][-1]["name"]}]
    return ir_graph_to_python(ir).rstrip("\n")


def fx_node_to_python(node: Node, graph_module: GraphModule | None = None, *, subgraph: bool = False) -> str:
    """Convert a single FX node to a Python statement."""
    record = node if isinstance(node, NodeRecord) else NodeRecord.from_node(node)
    node = record.fx
    if node.op == "placeholder":
        return ""

    if node.op == "output":
        return ir_return_value_to_python(record.return_value) if record.return_value is not None else "return None"

    if subgraph and node.op not in {"call_function", "call_method", "get_attr"}:
        msg = f"unsupported subgraph node op {node.op!r} target={node.target!r}"
        return f"raise RuntimeError({msg!r})"

    if node.op == "get_attr":
        val = node.meta.get("val")
        if graph_module is not None:
            try:
                val = graph_module
                for part in node.target.split("."):
                    val = getattr(val, part)
            except Exception:
                val = node.meta.get("val")
        if val is None and not subgraph:
            val = node.meta.get("val")
        if isinstance(val, torch.Tensor):
            return _get_attr_tensor_to_python(val, node.name)
        if isinstance(val, GraphModule):
            return _graphmodule_to_python(val, node.name)
        if subgraph and val is not None:
            try:
                return f"{node.name} = {ir_value_to_python(value_to_ir(val))}"
            except Exception as error:
                return f"raise RuntimeError({f'unserializable get_attr {node.target!r}: {type(val).__name__} ({error})'!r})"
        if subgraph:
            return f"raise RuntimeError({f'unresolved get_attr {node.target!r} in subgraph {subgraph if isinstance(subgraph, str) else graph_module._get_name()!r}'!r})"
        return (
            f"raise RuntimeError("
            f"'unresolved get_attr {node.target!r} for node {node.name!r}: "
            f"target attribute is not a Tensor, GraphModule, or recognised "
            f"meta type — code generation cannot continue. Add a handler in "
            f"internal_ir._fx_node_to_python or supply meta[\"val\"].')"
        )

    if _is_triton_wrapper(node):
        return _triton_node_to_python(node)

    target_str = callable_to_str(node.target) if node.op == "call_function" else str(node.target)
    args_strs = [ir_value_to_python(arg) for arg in record.args]
    kwargs_strs = [f"{k}={ir_value_to_python(v)}" for k, v in record.kwargs.items()]
    all_args = ", ".join(args_strs + kwargs_strs)

    meta = None if subgraph else record.tensor
    type_annotation = ""
    if meta:
        type_annotation = f": '{meta['dtype'].split('.')[-1]}[{', '.join(str(s) for s in meta['shape'])}]'"

    if node.op == "call_method":
        if args_strs:
            obj = args_strs[0]
            rest = ", ".join(args_strs[1:] + kwargs_strs)
            return f"{node.name}{type_annotation} = {obj}.{target_str}({rest})"
        if subgraph:
            return f"raise RuntimeError({f'call_method {node.target!r} has no receiver'!r})"
        return f"{node.name}{type_annotation} = {target_str}({all_args})"

    return f"{node.name}{type_annotation} = {target_str}({all_args})"


def extract_source_group(node: Node) -> tuple[str, str, str]:
    """Last valid module/function stack entries, with backward fallbacks."""
    return SourceFacts.from_node(node).group


def lookup_source_trace(mod_path, src_fn, source_map):
    """Exact function identity first, then the first matching module path."""
    from torch_graph._utils import clean_self_path
    if not source_map:
        return None
    if src_fn:
        trace = source_map.get(src_fn)
        if trace is not None:
            return trace
    if mod_path:
        clean_path = clean_self_path(mod_path)
        return next((trace for trace in source_map.values()
                     if trace.module_path and trace.module_path in clean_path), None)
    return None


_STACK_TRACE_RE = re.compile(r'\s*File "([^"]+)", line (\d+), in (\w+)')


_PYTORCH_INTERNAL_PATH_PARTS = (
    "site-packages/torch/",
    "dist-packages/torch/",
    "/torch/_",
    "/torch/nn/",
    "/torch/fx/",
    "/torch/autograd/",
    "/torch/optim/",
    "/torch/utils/",
    "/torch/amp/",
    "/torch/cuda/",
)


@dataclass(frozen=True)
class SourceFacts:
    """Neutral source facts; consumers choose their existing presentation policy."""
    modules: tuple
    functions: tuple
    stack_trace: str

    @classmethod
    def from_node(cls, node):
        if isinstance(node, NodeRecord):
            return node.source
        meta = node.meta
        modules = meta.get("nn_module_stack") or meta.get("fwd_nn_module_stack", {})
        functions = meta.get("source_fn_stack") or meta.get("fwd_source_fn_stack", [])
        return cls(tuple(modules.values()) if modules else (), tuple(functions), meta.get("stack_trace", ""))

    @cached_property
    def valid_modules(self):
        return tuple(entry for entry in self.modules if isinstance(entry, tuple) and len(entry) >= 2)

    @cached_property
    def group(self):
        module = self.valid_modules[-1] if self.valid_modules else ("", "")
        valid_functions = [entry for entry in self.functions if isinstance(entry, tuple) and entry]
        function = valid_functions[-1][0] if valid_functions else ""
        kind = module[1].__name__ if hasattr(module[1], "__name__") else str(module[1])
        return module[0], kind, function

    def stack_location(self, *, policy="viewer"):
        if not self.stack_trace:
            return {}
        lines = self.stack_trace.strip().split("\n")
        for i in range(len(lines) - 1, -1, -1):
            line = lines[i]
            low = line.lower().replace("\\", "/")
            internal = any(part in low for part in _PYTORCH_INTERNAL_PATH_PARTS)
            if not internal and policy == "opdump":
                internal = "/torch_graph/" in low
            if internal:
                continue
            match = _STACK_TRACE_RE.match(line)
            if match:
                result = {"file": match[1], "line": int(match[2]), "fn_name": match[3]}
                code = lines[i + 1].strip() if i + 1 < len(lines) else ""
                if code and not code.startswith("File "):
                    result["code"] = code
                return result
        return {}

    def ir_source(self, source_map=None, *, json_fields=False):
        from torch_graph._utils import clean_self_path
        path, kind, function = self.group
        trace = lookup_source_trace(path, function, source_map)
        if trace is not None and json_fields:
            return {"code": trace.code, "file": trace.file, "line_number": trace.line,
                    "fn_name": trace.fn_name, "module_path": trace.module_path, "module_type": trace.module_type}
        path = clean_self_path(path) if path else ""
        if not path and not (trace and trace.file):
            return None
        result = {}
        if path:
            result["module_path"] = path
        if kind:
            result["module_type"] = kind
        if trace is not None:
            result.update({key: getattr(trace, key) for key in ("file", "line", "code") if getattr(trace, key)})
        return result

    def module_hierarchy(self):
        from torch_graph._utils import clean_self_path
        result, numeric = [], False
        for path, kind, *rest in self.valid_modules:
            clean = clean_self_path(path)
            numeric = numeric or any(part.isdigit() for part in clean.split(".")[1:])
            if numeric:
                result.append({"path": clean, "type": kind.__name__ if hasattr(kind, "__name__") else str(kind)})
        return result

    def opdump_info(self, source_map=None):
        location = self.stack_location(policy="opdump")
        info = {key: location[key] for key in ("file", "line", "code") if key in location}
        if "file" not in info and source_map:
            functions = [entry for entry in self.functions if isinstance(entry, tuple) and entry]
            key = str(functions[-1][0]) if functions else ""
            if key and key in source_map:
                trace = source_map[key]
                info.update({field: getattr(trace, field) for field in ("file", "line", "code") if getattr(trace, field)})
        return info

    def viewer_info(self, source_map=None):
        from torch_graph._utils import clean_self_path
        info, source_fn = {}, ""
        for entries, path_key, type_key in (
            (self.modules, "modulePath", "moduleType"),
            (self.functions, "sourceFn", "sourceFnType"),
        ):
            last = entries[-1] if entries else None
            if isinstance(last, tuple) and len(last) >= 2:
                info[path_key] = str(last[0])
                if isinstance(last[1], (type, str)):
                    info[type_key] = last[1].__name__ if isinstance(last[1], type) else last[1].rsplit(".", 1)[-1]
                if path_key == "sourceFn":
                    source_fn = str(last[0])
        location = self.stack_location()
        info.update({out: location[key] for key, out in (
            ("file", "sourceFile"), ("line", "sourceLine"),
            ("fn_name", "sourceFnName"), ("code", "sourceCode"),
        ) if key in location})
        if "sourceFile" not in info and source_map and source_fn:
            trace = source_map.get(source_fn)
            if not trace:
                for path, kind, *rest in self.valid_modules:
                    clean = clean_self_path(str(path))
                    trace = next((value for value in source_map.values()
                                  if value.module_path and clean and value.module_path in clean), None)
                    if trace:
                        break
            if trace:
                info.update({out: getattr(trace, key) for key, out in (
                    ("file", "sourceFile"), ("line", "sourceLine"), ("code", "sourceCode"),
                ) if getattr(trace, key)})
        return info


def _serialize_module_stack(node):
    return SourceFacts.from_node(node).module_hierarchy()


def _serialize_source_info(node, source_map=None, *, json_fields=False):
    return SourceFacts.from_node(node).ir_source(source_map, json_fields=json_fields)


@dataclass(frozen=True)
class NodeRecord:
    """One graph-owned node record, projected into executable and viewer formats."""
    fx: Node
    target: str
    tensor: dict | None
    source: SourceFacts
    inputs: tuple[str, ...]
    users: tuple[str, ...]

    @classmethod
    def from_node(cls, node):
        return cls(node, target_to_str(node.target), tensor_meta(node.meta.get("val")),
                   SourceFacts.from_node(node), tuple(n.name for n in node.all_input_nodes),
                   tuple(n.name for n in node.users))

    @property
    def name(self):
        return self.fx.name

    @property
    def op(self):
        return self.fx.op

    @cached_property
    def args(self):
        return [value_to_ir(arg) for arg in self.fx.args]

    @cached_property
    def kwargs(self):
        return {key: value_to_ir(value) for key, value in self.fx.kwargs.items()}

    @cached_property
    def return_value(self):
        return self.args[0] if self.args else None

    @cached_property
    def return_values(self):
        value = self.return_value
        if value is None:
            return []
        return value["items"] if value.get("kind") in {"tuple", "list"} else [value]

    def viewer_json(self):
        return {"name": self.name, "op": self.target if self.op in {"call_function", "call_method", "call_module"} else self.op,
                "fx_op": self.op, "target": self.target, "inputs": list(self.inputs), "users": list(self.users),
                "meta": {key: self.tensor[key] for key in ("shape", "dtype")} if self.tensor is not None else {}}

    def inspector_meta(self):
        meta = {key: self.tensor[key] for key in ("shape", "dtype")} if self.tensor is not None else {}
        value = self.fx.meta.get("val")
        if isinstance(value, (tuple, list)):
            meta.update(val_type=type(value).__name__, val_len=len(value))
        if "stack_trace" in self.fx.meta:
            meta["stack_trace"] = self.source.stack_trace[:200]
        return meta

    def shape_rows(self):
        value = self.fx.meta.get("val")
        values = [(self.name, value)] if isinstance(value, torch.Tensor) else (
            [(f"{self.name}[{i}]", tensor) for i, tensor in enumerate(value)]
            if isinstance(value, (tuple, list)) else [])
        return [{"name": name, "op": self.op, "shape": list(tensor.shape),
                 "dtype": str(tensor.dtype), "numel": tensor.numel()}
                for name, tensor in values if isinstance(tensor, torch.Tensor)]


@dataclass(frozen=True)
class GraphRecord:
    module: GraphModule
    nodes: tuple[NodeRecord, ...]

    @classmethod
    def from_module(cls, module):
        return cls(module, tuple(NodeRecord.from_node(node) for node in module.graph.nodes))

    @cached_property
    def output(self):
        return next((node for node in self.nodes if node.op == "output"), None)

    @cached_property
    def placeholders(self):
        return tuple(node for node in self.nodes if node.op == "placeholder")

    @cached_property
    def operations(self):
        return tuple(node for node in self.nodes if node.op not in {"placeholder", "output"})


def graph_to_ir(
    graph_module: GraphModule,
    *,
    fn_name: str = "forward",
    placeholder_display_names: dict[str, str] | None = None,
    source_map: dict | None = None,
    source_json_fields: bool = False,
    subgraph: bool = False,
) -> dict[str, Any]:
    """Serialize a graph as the canonical internal IR (with source annotations when source_map is
    given)."""
    placeholders = []
    nodes = []
    records = GraphRecord.from_module(graph_module)
    for record in records.nodes:
        node = record.fx
        if node.op == "placeholder":
            entry = {
                "name": node.name,
                "fx_op": node.op,
                "target": record.target,
                "annotation": "" if subgraph else placeholder_annotation(node),
                "meta": record.tensor or {},
            }
            if placeholder_display_names and node.name in placeholder_display_names:
                entry["display_name"] = placeholder_display_names[node.name]
            placeholders.append(entry)
            continue
        if node.op == "output":
            continue

        node_dict = {
            "name": node.name,
            "fx_op": node.op,
            "target": record.target,
            "args": record.args,
            "kwargs": record.kwargs,
            "meta": record.tensor or {},
            "python": fx_node_to_python(record, graph_module, subgraph=fn_name if subgraph else False),
            "stride_comment": _stride_comment(node),
        }

        mod_stack = record.source.module_hierarchy()
        if mod_stack:
            node_dict["module_stack"] = mod_stack

        src_info = record.source.ir_source(source_map, json_fields=source_json_fields)
        if src_info:
            node_dict["source"] = src_info

        nodes.append(node_dict)

    result = {
        "fn_name": fn_name,
        "placeholders": placeholders,
        "nodes": nodes,
        "returns": records.output.return_values if records.output is not None else [],
    }
    # Keep the legacy flat field, but preserve container identity when needed.
    if records.output is not None:
        value = records.output.return_value
        if value is not None and value.get("kind") in {"tuple", "list"}:
            result["return_value"] = value
    return result


def ir_return_to_python(returns: list[dict[str, Any]]) -> str:
    """Convert serialized graph returns back to a Python return statement."""
    if not returns:
        return "return None"
    if len(returns) == 1:
        return f"return {ir_value_to_python(returns[0])}"
    return "return (" + ", ".join(ir_value_to_python(v) for v in returns) + ",)"


def ir_return_value_to_python(value):
    """Render a whole return expression without losing its outer container."""
    if value.get("kind") == "tuple" and value["items"]:
        return "return (" + ", ".join(ir_value_to_python(item) for item in value["items"]) + ",)"
    return "return " + ir_value_to_python(value)


def ir_graph_return_to_python(graph):
    """Authoritative return statement, with support for legacy flat IR."""
    if "return_value" in graph:
        return ir_return_value_to_python(graph["return_value"])
    return ir_return_to_python(graph.get("returns", []))


def ir_graph_to_python(ir_graph: dict[str, Any]) -> str:
    """Rebuild a standalone Python function from an IR graph dict."""
    lines = []
    fn_name = ir_graph.get("fn_name", "forward")
    placeholders = ir_graph.get("placeholders", [])
    if len(placeholders) <= 3:
        params = ", ".join(
            f"{p['name']}: '{p['annotation']}'" if p.get("annotation") else p["name"]
            for p in placeholders
        )
        lines.append(f"def {fn_name}({params}):")
    else:
        lines.append(f"def {fn_name}(")
        for placeholder in placeholders:
            annotation = f": '{placeholder['annotation']}'" if placeholder.get("annotation") else ""
            lines.append(f"    {placeholder['name']}{annotation},")
        lines.append("):")

    for node in ir_graph.get("nodes", []):
        for sub in node["python"].split("\n"):
            lines.append(f"    {sub}")
    lines.append(f"    {ir_graph_return_to_python(ir_graph)}")
    return "\n".join(lines) + "\n"
