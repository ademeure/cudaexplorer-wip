#!/usr/bin/env python3
"""Audit behavior-changing ATen call variants covered by the registry.

The CUDA reference registry is fixture-driven: each op entry currently
validates one concrete aten call. This audit compares that fixture against the
PyTorch aten schema and flags arguments that represent real semantic variant
axes: optional tensors, bool/enums, reduction modes, output masks, dimension
choices, and layout/window hyperparameters.

It is intentionally conservative. A reported gap means "the fixture fixes a
behavior-changing axis and the registry has not declared semantic variants that
cover it"; it does not mean every value can or should be enumerated in one task.
Some axes require separate output contracts or shape families.
"""
from __future__ import annotations

import argparse
import ast
import inspect
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

_ROOT = Path(__file__).resolve().parents[1]
# torchgraph/ sits beside studio/ at the repository root: this checkout's torch_graph, KernelBox
# and the kerneltools library KernelBox imports come first when the layout has them (else an
# installed copy). A root already on sys.path moves to the front, because another checkout
# listed before it would otherwise answer the import.
_STUDIO = _ROOT.parent / "studio"
_KBOX_PY = _STUDIO / "kernelbox" / "python"
_KT_PY = _STUDIO / "kerneltools" / "python"
for _p in (_ROOT, _KT_PY, _KBOX_PY):
    if _p.is_dir():
        sys.path[:] = [e for e in sys.path if e != str(_p)]
        sys.path.insert(0, str(_p))

from kernelbox.raw_aten import RawAtenResolver
from torch_graph.cuda_ref_kernels.registry import OPS


_NO_DEFAULT = object()

_BOOL_ARG_NAMES = {
    "align_corners",
    "ceil_mode",
    "include_self",
    "keepdim",
    "return_indices",
    "sparse_grad",
    "train",
    "training",
    "transposed",
    "unbiased",
}

_OUTPUT_MASK_ARG_NAMES = {
    "output_mask",
}

_INDEX_LIST_ARG_NAMES = {
    "indices",
}

_TENSOR_LIST_ARG_NAMES = {
    "self",
    "src",
    "tensors",
}

_ENUM_ARG_NAMES = {
    "mode",
    "reduce",
    "reduction",
}

_AXIS_ARG_NAMES = {
    "axis",
    "dim",
    "dim0",
    "dim1",
    "dim2",
    "dims",
}

_SHAPE_POLICY_ARG_NAMES = {
    "C",
    "HxW",
    "N",
    "bias_sizes",
    "diagonal",
    "dilation",
    "end",
    "end_dim",
    "group",
    "groups",
    "index",
    "input_sizes",
    "k",
    "kernel_size",
    "length",
    "m",
    "n",
    "num_weights",
    "normalized_shape",
    "offset",
    "output_size",
    "output_padding",
    "pad",
    "padding",
    "padding_idx",
    "repeats",
    "shape",
    "shifts",
    "size",
    "split_size",
    "split_sizes",
    "start",
    "start_dim",
    "step",
    "steps",
    "stride",
}

_CONTINUOUS_NUMERIC_ARGS = {
    "alpha",
    "beta",
    "dropout_p",
    "eps",
    "exponent",
    "fill_value",
    "input_scale",
    "max",
    "max_val",
    "min",
    "min_val",
    "momentum",
    "negative_slope",
    "ord",
    "other",
    "p",
    "s",
    "scale",
    "scalar",
    "threshold",
    "value",
}

_OPTIONAL_NUMERIC_ARGS = {
    "divisor_override",
    "max",
    "min",
    "nan",
    "neginf",
    "posinf",
    "scale_factors",
    "storage_offset",
}

_INTEGER_MODE_ARG_STATES = {
    "compute_mode": ["absent", "mode_0", "mode_1", "mode_2"],
    "ignore_index": ["active", "inactive"],
    "interpolation_mode": ["bilinear", "nearest", "bicubic"],
    "normalization": ["backward", "ortho", "forward"],
    "padding_mode": ["zeros", "border", "reflection"],
}

_NUMERIC_MODE_ARG_STATES = {
    "correction": ["0", "1"],
}

_REDUCTION_ENUM_VALUES = {
    "approximate": ["none", "tanh"],
    "reduction": ["none", "mean", "sum"],
    "reduce": ["sum", "prod", "mean", "amax", "amin"],
}

_OUTPUT_CONTRACT_ARGS = {
    "dim",
    "dims",
    "keepdim",
    "normalized_shape",
    "output_mask",
    "reduction",
}

_IGNORED_SCHEMA_ARGS = {
    # Allocation/device plumbing is outside the FP32 CUDA value-contract audit.
    "device",
    "dtype",
    "generator",
    "input_dtype",
    "layout",
    "memory_format",
    "names",
    "pin_memory",
}

_OUTPUT_ALIAS_ARG_NAMES = {
    "buffer",
    "grad_input",
    "indices",
    "out",
    "output",
    "values",
}

_DTYPE_DEVICE_LAYOUT_ARGS = {
    "device",
    "dtype",
    "input_dtype",
    "layout",
    "memory_format",
    "out_dtype",
    "pin_memory",
}

_VALUE_CONTRACT_OVERLOADS_WITH_DTYPE_ARGS = {
    ("linspace", "Tensor_Tensor"),
    ("linspace", "Tensor_Scalar"),
    ("linspace", "Scalar_Tensor"),
    ("view", "dtype"),
}

_VALUE_CONTRACT_NO_TENSOR_OVERLOADS = {
    ("arange", "default"),
    ("arange", "start"),
    ("eye", "default"),
}

_MANUAL_FIXTURES = {
    # Registry fixtures for these ops are written through higher-level torch
    # helpers or simple algebra, so the AST extractor cannot see the behavior
    # changing aten schema directly. Keep this map small and schema-shaped:
    # values are fixture calls used only for audit/binding, not for validation.
    "_fft_r2c": "torch.ops.aten._fft_r2c.default(t.x, [0], 0, True)",
    "add_scalar": "torch.ops.aten.add.Scalar(t.x, d['scalar'], d['alpha'])",
    "alias": "torch.ops.aten.alias.default(t.x)",
    "amax": "torch.ops.aten.amax.default(t.x, [-1])",
    "amin": "torch.ops.aten.amin.default(t.x, [-1])",
    "bitwise_and": "torch.ops.aten.bitwise_and.Tensor(t.a, t.b)",
    "bitwise_or": "torch.ops.aten.bitwise_or.Tensor(t.a, t.b)",
    "bitwise_xor": "torch.ops.aten.bitwise_xor.Tensor(t.a, t.b)",
    "clamp_min": "torch.ops.aten.clamp_min.default(t.x, d['scalar'])",
    "contiguous": "torch.ops.aten.contiguous.default(t.x)",
    "detach": "torch.ops.aten.detach.default(t.x)",
    "div_scalar": "torch.ops.aten.div.Scalar(t.x, d['scalar'])",
    "empty": "torch.ops.aten.empty.memory_format([d['n']], dtype=torch.float32, device='cuda')",
    "empty_strided": "torch.ops.aten.empty_strided.default([d['n']], [1], dtype=torch.float32, device='cuda')",
    "eq_scalar": "torch.ops.aten.eq.Scalar(t.x, d['scalar'])",
    "fmod_scalar": "torch.ops.aten.fmod.Scalar(t.x, d['scalar'])",
    "ge_scalar": "torch.ops.aten.ge.Scalar(t.x, d['scalar'])",
    "gt_scalar": "torch.ops.aten.gt.Scalar(t.x, d['scalar'])",
    "isfinite": "torch.ops.aten.isfinite.default(t.x)",
    "le_scalar": "torch.ops.aten.le.Scalar(t.x, d['scalar'])",
    "lt_scalar": "torch.ops.aten.lt.Scalar(t.x, d['scalar'])",
    "_local_scalar_dense": "torch.ops.aten._local_scalar_dense.default(t.x)",
    "mul_scalar": "torch.ops.aten.mul.Scalar(t.x, d['scalar'])",
    "native_dropout": "torch.ops.aten.native_dropout.default(t.x, 0.5, True)",
    "ne_scalar": "torch.ops.aten.ne.Scalar(t.x, d['scalar'])",
    "pow_tensor_scalar": "torch.ops.aten.pow.Tensor_Scalar(t.x, d['scalar'])",
    "prod": "torch.ops.aten.prod.dim_int(t.x, -1)",
    "rand": "torch.ops.aten.rand.default([d['n']], dtype=torch.float32, device='cuda')",
    "randn": "torch.ops.aten.randn.default([d['n']], dtype=torch.float32, device='cuda')",
    "randperm": "torch.ops.aten.randperm.default(d['n'], dtype=torch.float32, device='cuda')",
    "round": "torch.ops.aten.round.default(t.x)",
    "rsub": "torch.ops.aten.rsub.Scalar(t.x, d['scalar'], d['alpha'])",
    "scalar_tensor": "torch.ops.aten.scalar_tensor.default(d['value'], device='cuda')",
    "scaled_dot_product_attention": (
        "torch.ops.aten.scaled_dot_product_attention.default(t.Q, t.K, t.V)"
    ),
    "sub_scalar": "torch.ops.aten.sub.Scalar(t.x, d['scalar'], d['alpha'])",
    "ones": "torch.ops.aten.ones.default([d['n']], dtype=torch.float32, device='cuda')",
    "zeros": "torch.ops.aten.zeros.default([d['n']], dtype=torch.float32, device='cuda')",
}

_TORCH_FUNCTION_TARGETS = {
    "arange": ("arange", "start_step"),
    "empty": ("empty", "memory_format"),
    "empty_strided": ("empty_strided", "default"),
    "eye": ("eye", "m"),
    "full": ("full", "default"),
    "full_like": ("full_like", "default"),
    "linspace": ("linspace", "default"),
    "nan_to_num": ("nan_to_num", "default"),
    "ones": ("ones", "default"),
    "rand": ("rand", "default"),
    "randn": ("randn", "default"),
    "randperm": ("randperm", "default"),
    "scalar_tensor": ("scalar_tensor", "default"),
    "stack": ("stack", "default"),
    "zeros": ("zeros", "default"),
}


def _get_attr_path(node: ast.AST | None) -> list[str] | None:
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        base = _get_attr_path(node.value)
        return None if base is None else base + [node.attr]
    return None


def _fixture_call(fixture: str | None) -> ast.Call | None:
    if not fixture:
        return None
    try:
        tree = ast.parse(fixture.strip(), mode="eval")
    except SyntaxError:
        return None
    return tree.body if isinstance(tree.body, ast.Call) else None


def _target_from_path(path: list[str] | None) -> tuple[str, str] | None:
    if not path:
        return None
    if len(path) >= 4 and path[:3] == ["torch", "ops", "aten"]:
        return path[3], path[4] if len(path) >= 5 else "default"
    if len(path) >= 4 and path[:3] == ["torch", "nn", "functional"]:
        if path[3] == "scaled_dot_product_attention":
            return "scaled_dot_product_attention", "default"
    if len(path) == 2 and path[0] == "torch":
        return _TORCH_FUNCTION_TARGETS.get(path[1])
    return None


def _aten_target(call: ast.Call | None) -> tuple[str, str] | None:
    if call is None:
        return None
    return _target_from_path(_get_attr_path(call.func))


def _call_score(call: ast.Call) -> int:
    path = _get_attr_path(call.func)
    if not path:
        return -1
    if len(path) >= 4 and path[:3] == ["torch", "ops", "aten"]:
        return 100 + len(path)
    if len(path) >= 4 and path[:3] == ["torch", "nn", "functional"]:
        return 80
    if len(path) == 2 and path[0] == "torch" and path[1] in _TORCH_FUNCTION_TARGETS:
        return 60
    return -1


def _best_schema_call(tree: ast.AST) -> ast.Call | None:
    calls = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call) and _aten_target(node) is not None]
    if not calls:
        return None
    return max(calls, key=_call_score)


def _source_fixture(source: str) -> str | None:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        try:
            tree = ast.parse(source.strip(), mode="eval")
        except SyntaxError:
            return None
    call = _best_schema_call(tree)
    if call is None:
        return None
    try:
        return ast.unparse(call)
    except (ValueError, TypeError, AttributeError):
        return None


def _fixture_from_expected_source(op_name: str, op_entry: dict[str, Any]) -> str | None:
    manual = _MANUAL_FIXTURES.get(op_name)
    if manual:
        return manual
    fn = op_entry.get("expected_fn")
    sources: list[str] = []
    for obj in (fn, *(getattr(fn, "__defaults__", None) or ())):
        if obj is None:
            continue
        schema = getattr(obj, "_schema", None)
        if schema is not None and hasattr(obj, "overloadpacket"):
            op = str(getattr(obj.overloadpacket, "__name__", ""))
            overload = str(getattr(obj, "_overloadname", "") or "default")
            if op:
                return f"torch.ops.aten.{op}.{overload}(...)"
        try:
            sources.append(inspect.getsource(obj))
        except (OSError, TypeError):
            continue
    for source in sources:
        fixture = _source_fixture(source)
        if fixture is not None:
            return fixture
    return None


def _schema(op_name: str, overload: str):
    try:
        return getattr(getattr(torch.ops.aten, op_name), overload)._schema
    except (AttributeError, RuntimeError):
        return None


def _overload_attr(overload: str) -> str:
    return "default" if overload in {"", "default"} else overload


def _display_overload(overload: str) -> str:
    return "default" if overload == "" else overload


def _default_value(arg):
    try:
        if arg.has_default_value():
            return arg.default_value
    except Exception:
        return _NO_DEFAULT
    return _NO_DEFAULT


def _literal_or_expr(node: ast.AST) -> Any:
    try:
        value = ast.literal_eval(node)
        return value
    except (ValueError, SyntaxError):
        pass
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.List):
        return [_literal_or_expr(item) for item in node.elts]
    if isinstance(node, ast.Tuple):
        return [_literal_or_expr(item) for item in node.elts]
    source = _registry_lookup(node)
    if source is not None:
        return source
    path = _get_attr_path(node)
    if path and path[0] == "t" and len(path) == 2:
        return {"tensor": path[1]}
    try:
        return {"expression": ast.unparse(node)}
    except (ValueError, TypeError, AttributeError):
        return {"expression": "<unparseable>"}


def _registry_lookup(node: ast.AST) -> dict[str, str] | None:
    if not isinstance(node, ast.Subscript):
        return None
    source = _get_attr_path(node.value)
    if source != ["d"]:
        return None
    key = node.slice
    if isinstance(key, ast.Constant) and isinstance(key.value, str):
        return {"source": f"registry_context.{key.value}"}
    return None


def _type_text(arg) -> str:
    return str(arg.type)


def _is_tensor_type(arg) -> bool:
    return _type_text(arg) in {"Tensor", "Tensor?", "Optional[Tensor]"}


def _is_optional_tensor_type(arg) -> bool:
    return _type_text(arg) in {"Tensor?", "Optional[Tensor]"}


def _is_bool_type(arg) -> bool:
    text = _type_text(arg)
    return text in {"bool", "bool?", "Optional[bool]"} or arg.name in _BOOL_ARG_NAMES


def _is_bool_list_type(arg) -> bool:
    text = _type_text(arg)
    return text in {"List[bool]", "bool[]", "bool[3]"} or arg.name in _OUTPUT_MASK_ARG_NAMES


def _required_output_mask_states(current: Any) -> list[str]:
    if isinstance(current, (list, tuple)) and current:
        n = len(current)
        if n <= 6:
            return [
                "mask_" + format(value, f"0{n}b")
                for value in range(2 ** n)
            ]
    return ["valid_bool_combinations"]


def _is_string_type(arg) -> bool:
    return _type_text(arg) in {"str", "str?", "Optional[str]"}


def _is_optional_value_type(arg) -> bool:
    text = _type_text(arg)
    return text.endswith("?") or text.startswith("Optional[")


def _is_optional_tensor_list_type(arg) -> bool:
    return _type_text(arg) in {
        "List[Optional[Tensor]]",
        "Tensor?[]",
    }


def _is_tensor_list_type(arg) -> bool:
    return _type_text(arg) in {
        "List[Tensor]",
        "Tensor[]",
    }


def _schema_has_tensor_value_arg(schema) -> bool:
    return any(
        "Tensor" in str(arg.type) and "Dict[" not in str(arg.type)
        and not _is_output_alias_arg(arg)
        for arg in schema.arguments
    )


def _schema_has_tensor_return(schema) -> bool:
    # A Tensor inside a Dict[...] (e.g. copy.Dict_Tensor) is a container element,
    # not a tensor return contract.
    return any(
        "Tensor" in str(ret.type) and "Dict[" not in str(ret.type)
        for ret in schema.returns
    )


def _is_output_alias_overload(overload: str, schema) -> bool:
    return any(_is_output_alias_arg(arg) for arg in schema.arguments)


def _is_output_alias_arg(arg) -> bool:
    if "Tensor" not in str(arg.type):
        return False
    alias_info = getattr(arg, "alias_info", None)
    return bool(
        arg.kwarg_only
        and alias_info is not None
        and getattr(alias_info, "is_write", False)
    )


def _is_container_overload(schema) -> bool:
    """TorchScript Dict/typevar container overloads (e.g. copy.Dict_Tensor:
    ``Dict(Tensor, t) -> Dict(Tensor, t)``) are not Core-Aten tensor value
    contracts — the embedded ``Tensor`` is a Dict key type, not a tensor the
    CUDA registry would implement. Bucket them as container, not a gap."""
    parts = ([str(arg.type) for arg in schema.arguments]
             + [str(ret.type) for ret in schema.returns])
    return any(part.startswith("Dict[") or "Dict[" in part for part in parts)


def _is_inplace_overload(overload: str, schema) -> bool:
    return overload.endswith("_") or str(getattr(schema, "name", "")).endswith("_")


def _is_named_tensor_overload(overload: str, schema) -> bool:
    if "Dimname" in overload or "using_names" in overload:
        return True
    return any(
        "str" in str(arg.type) and arg.name in {
            "dim",
            "end_dim",
            "names",
            "out_dim",
            "start_dim",
        }
        for arg in schema.arguments
    )


def _has_dtype_device_layout_args(schema) -> bool:
    return any(arg.name in _DTYPE_DEVICE_LAYOUT_ARGS for arg in schema.arguments)


def _overload_category(op_name: str, overload: str, schema,
                       supported: set[str]) -> str:
    if overload in supported:
        return "represented"
    if _is_inplace_overload(overload, schema):
        return "inplace_alias"
    if _is_output_alias_overload(overload, schema):
        return "out_alias"
    if (
        op_name, _display_overload(overload)
    ) in _VALUE_CONTRACT_NO_TENSOR_OVERLOADS:
        return "value_contract_unrepresented"
    if _is_named_tensor_overload(overload, schema):
        return "named_tensor"
    if _is_container_overload(schema):
        return "python_container_only"
    if not _schema_has_tensor_value_arg(schema):
        return "scalar_python_only"
    if not _schema_has_tensor_return(schema):
        return "python_container_only"
    # If the default overload itself is missing, that is usually a semantic
    # shape/reduction difference (for example sum.dim_IntList vs sum.default),
    # not merely dtype plumbing.
    if (
        op_name, _display_overload(overload)
    ) in _VALUE_CONTRACT_OVERLOADS_WITH_DTYPE_ARGS:
        return "value_contract_unrepresented"
    if _display_overload(overload) != "default" and _has_dtype_device_layout_args(schema):
        return "dtype_device_layout"
    return "value_contract_unrepresented"


def _overload_scope(op_reports: list[dict[str, Any]]) -> dict[str, Any]:
    supported_by_aten: dict[str, set[str]] = defaultdict(set)
    registry_by_overload: dict[tuple[str, str], list[str]] = defaultdict(list)
    for item in op_reports:
        aten = item.get("aten")
        if not isinstance(aten, str) or "." not in aten:
            continue
        op_name, overload = aten.rsplit(".", 1)
        overload = "" if overload == "default" else overload
        supported_by_aten[op_name].add(overload)
        registry_by_overload[(op_name, overload)].append(str(item.get("op")))
    for registry_name, op_entry in OPS.items():
        fixture_report = next(
            (item for item in op_reports if item.get("op") == registry_name),
            None,
        )
        if fixture_report is None:
            continue
        aten = fixture_report.get("aten")
        if not isinstance(aten, str) or "." not in aten:
            continue
        op_name, _ = aten.rsplit(".", 1)
        for raw in op_entry.get("semantic_variants") or ():
            if not isinstance(raw, dict):
                continue
            overload = raw.get("aten_overload")
            if overload is None:
                continue
            normalized = "" if str(overload) == "default" else str(overload)
            supported_by_aten[op_name].add(normalized)
            registry_by_overload[(op_name, normalized)].append(registry_name)

    records = []
    for op_name, supported in sorted(supported_by_aten.items()):
        packet = getattr(torch.ops.aten, op_name, None)
        if packet is None:
            continue
        for overload in getattr(packet, "_overload_names", []) or []:
            try:
                schema = getattr(packet, _overload_attr(overload))._schema
            except (AttributeError, RuntimeError):
                continue
            category = _overload_category(op_name, overload, schema, supported)
            if category == "represented":
                continue
            records.append({
                "aten": op_name,
                "overload": _display_overload(overload),
                "category": category,
                "schema": str(schema),
                "represented_overloads": [
                    _display_overload(item) for item in sorted(supported)
                ],
                "represented_registry_ops": sorted(
                    {
                        op
                        for key, ops in registry_by_overload.items()
                        if key[0] == op_name
                        for op in ops
                    }
                ),
            })
    category_counts = Counter(record["category"] for record in records)
    value_gaps = [
        record for record in records
        if record["category"] == "value_contract_unrepresented"
    ]
    return {
        "summary": {
            "category_counts": dict(sorted(category_counts.items())),
            "value_contract_unrepresented_count": len(value_gaps),
        },
        "records": records,
        "value_contract_unrepresented": value_gaps,
    }


def _bound_schema_arguments(call: ast.Call, schema) -> list[tuple[Any, ast.AST | None, bool]]:
    kwargs = {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}
    out: list[tuple[Any, ast.AST | None, bool]] = []
    for pos, arg in enumerate(schema.arguments):
        if arg.name in _IGNORED_SCHEMA_ARGS:
            continue
        if not arg.kwarg_only and pos < len(call.args):
            out.append((arg, call.args[pos], False))
        elif arg.name in kwargs:
            out.append((arg, kwargs[arg.name], False))
        else:
            default = _default_value(arg)
            if default is _NO_DEFAULT:
                continue
            out.append((arg, None, True))
    return out


def _semantic_variant_index(op_entry: dict[str, Any]) -> dict[str, set[str]]:
    states: dict[str, set[str]] = defaultdict(set)
    for raw in op_entry.get("semantic_variants") or ():
        if not isinstance(raw, dict):
            continue
        for key, value in dict(raw.get("argument_variants") or {}).items():
            states[str(key)].add(str(value))
    return states


def _semantic_variant_tags(op_entry: dict[str, Any]) -> list[str]:
    return [
        str(raw.get("tag") or f"variant_{idx}")
        for idx, raw in enumerate(op_entry.get("semantic_variants") or ())
        if isinstance(raw, dict)
    ]


_REGISTRY_EXPR_RE = re.compile(r"""d\[['"]([^'"]+)['"]\]""")


def _registry_context_sources(value: Any) -> set[str]:
    if isinstance(value, dict):
        src = str(value.get("source", ""))
        expr = str(value.get("expression", ""))
        out: set[str] = set()
        if src.startswith("registry_context."):
            out.add(src.split(".", 1)[1])
        out.update(_REGISTRY_EXPR_RE.findall(expr))
        return out
    if isinstance(value, list):
        out: set[str] = set()
        for item in value:
            out.update(_registry_context_sources(item))
        return out
    return set()


def _coverage_for_axis(
    axis: dict[str, Any],
    states_by_arg: dict[str, set[str]],
    op_entry: dict[str, Any],
) -> str:
    name = axis["name"]
    states = states_by_arg.get(name, set())
    category = axis["category"]
    required = set(axis.get("required_states") or ())
    if required and required <= states:
        return "covered"
    if states:
        return "partial"
    if category == "continuous_numeric":
        if _is_registry_parameterized(axis.get("current"), op_entry):
            return "parameterized_single_family"
        return "missing"
    if category in {"continuous_numeric", "shape_policy", "axis_policy"}:
        value = axis.get("current")
        if _is_registry_parameterized(value, op_entry):
            return "parameterized_single_family"
    return "missing"


def _registry_has_half_input(op_entry: dict[str, Any]) -> bool:
    for spec in op_entry.get("tensors") or ():
        dtype = str(getattr(spec, "dtype", "")).lower()
        if dtype in {"float16", "half", "torch.float16"}:
            return True
    for variant in op_entry.get("semantic_variants") or ():
        if not isinstance(variant, dict):
            continue
        values = dict(variant.get("argument_variants") or {}).values()
        if any(str(value).lower() in {"float16", "half", "torch.float16"}
               for value in values):
            return True
    return False


def _is_registry_parameterized(value: Any, op_entry: dict[str, Any]) -> bool:
    if isinstance(value, dict):
        sources = _registry_context_sources(value)
        if not sources:
            return False
        fixed_params = set(dict(op_entry.get("params") or {}))
        return not sources <= fixed_params
    if isinstance(value, list):
        return any(_is_registry_parameterized(item, op_entry) for item in value)
    return False


def _axis_output_contract(name: str, category: str) -> str:
    if name in _OUTPUT_CONTRACT_ARGS or category in {"output_mask", "axis_policy"}:
        return "may_change_output_shape_or_count"
    return "same_output_contract"


def _axis_from_arg(arg, node: ast.AST | None, from_default: bool) -> dict[str, Any] | None:
    if _is_tensor_type(arg) and not _is_optional_tensor_type(arg):
        return None

    name = arg.name
    current = None if node is None else _literal_or_expr(node)
    if from_default:
        current = _default_value(arg)

    if _is_optional_tensor_type(arg):
        current_state = "absent" if current is None else "present"
        axis = {
            "name": name,
            "category": "optional_tensor",
            "type": _type_text(arg),
            "current": current_state,
            "required_states": ["present", "absent"],
        }
    elif name in _INDEX_LIST_ARG_NAMES and _is_optional_tensor_list_type(arg):
        axis = {
            "name": name,
            "category": "index_tensor_list",
            "type": _type_text(arg),
            "current": current,
            "required_states": [
                "first_dim_tensor",
                "second_dim_tensor_with_none",
                "paired_tensor_indices",
            ],
        }
    elif name in _TENSOR_LIST_ARG_NAMES and _is_tensor_list_type(arg):
        required = (
            ["three_tensors"]
            if name in {"self", "src"}
            else ["two_tensors", "three_tensors"]
        )
        axis = {
            "name": name,
            "category": "tensor_list",
            "type": _type_text(arg),
            "current": current,
            "required_states": required,
        }
    elif _is_bool_list_type(arg):
        axis = {
            "name": name,
            "category": "output_mask" if name in _OUTPUT_MASK_ARG_NAMES else "bool_list",
            "type": _type_text(arg),
            "current": current,
            "required_states": (
                _required_output_mask_states(current)
                if name in _OUTPUT_MASK_ARG_NAMES
                else ["valid_bool_combinations"]
            ),
        }
    elif _is_bool_type(arg):
        required = ["true", "false"]
        if _type_text(arg) in {"bool?", "Optional[bool]"}:
            required.append("none")
        axis = {
            "name": name,
            "category": "bool_mode",
            "type": _type_text(arg),
            "current": current,
            "required_states": required,
        }
    elif name in _ENUM_ARG_NAMES or _is_string_type(arg):
        axis = {
            "name": name,
            "category": "enum_mode",
            "type": _type_text(arg),
            "current": current,
            "required_states": _REDUCTION_ENUM_VALUES.get(name, ["valid_modes"]),
        }
    elif name in _AXIS_ARG_NAMES:
        axis = {
            "name": name,
            "category": "axis_policy",
            "type": _type_text(arg),
            "current": current,
            "required_states": ["all_valid_axes", "negative_axis_aliases"],
        }
    elif name in _SHAPE_POLICY_ARG_NAMES:
        axis = {
            "name": name,
            "category": "shape_policy",
            "type": _type_text(arg),
            "current": current,
            "required_states": ["representative_legal_values"],
        }
    elif name in _OPTIONAL_NUMERIC_ARGS and _is_optional_value_type(arg):
        current_state = "absent" if current is None else "present"
        axis = {
            "name": name,
            "category": "optional_numeric",
            "type": _type_text(arg),
            "current": current_state,
            "required_states": ["present", "absent"],
        }
    elif name in _INTEGER_MODE_ARG_STATES:
        axis = {
            "name": name,
            "category": "integer_mode",
            "type": _type_text(arg),
            "current": current,
            "required_states": _INTEGER_MODE_ARG_STATES[name],
        }
    elif name in _NUMERIC_MODE_ARG_STATES:
        axis = {
            "name": name,
            "category": "numeric_mode",
            "type": _type_text(arg),
            "current": current,
            "required_states": _NUMERIC_MODE_ARG_STATES[name],
        }
    elif name in _CONTINUOUS_NUMERIC_ARGS:
        axis = {
            "name": name,
            "category": "continuous_numeric",
            "type": _type_text(arg),
            "current": current,
            "required_states": ["parameterized_numeric_values"],
        }
    else:
        return None

    axis["output_contract"] = _axis_output_contract(name, axis["category"])
    return axis


def audit_op(name: str, op_entry: dict[str, Any], resolver: RawAtenResolver | None = None) -> dict[str, Any]:
    resolver = resolver or RawAtenResolver()
    fixture = _MANUAL_FIXTURES.get(name)
    fixture_source = "manual_schema_fixture" if fixture is not None else None
    if fixture is None:
        fixture = resolver.fixture(name)
        fixture_source = "raw_aten_resolver" if fixture is not None else None
    if fixture is None:
        fixture = _fixture_from_expected_source(name, op_entry)
        if fixture is not None:
            fixture_source = "expected_source"
    call = _fixture_call(fixture)
    target = _aten_target(call)
    semantic_tags = _semantic_variant_tags(op_entry)
    states_by_arg = _semantic_variant_index(op_entry)

    result: dict[str, Any] = {
        "op": name,
        "fixture": fixture,
        "fixture_source": fixture_source,
        "semantic_variants": semantic_tags,
        "axes": [],
    }
    if target is None or call is None:
        result["status"] = "unresolved_fixture"
        return result

    target_op, overload = target
    result["aten"] = f"{target_op}.{overload}"
    schema = _schema(target_op, overload)
    if schema is None:
        result["status"] = "schema_unavailable"
        return result

    for arg, node, from_default in _bound_schema_arguments(call, schema):
        axis = _axis_from_arg(arg, node, from_default)
        if axis is None:
            continue
        if target_op == "_embedding_bag" and axis["name"] == "mode":
            axis["required_states"] = ["sum", "mean", "max"]
        if name == "_fft_r2c" and axis["name"] == "dim":
            axis["required_states"] = ["all_valid_axes"]
            axis["platform_gate"] = (
                "CUDA aten._fft_r2c.default in PyTorch 2.11 accepts dim=[0] "
                "for the 1-D registry fixture but throws an internal assert "
                "for the equivalent negative alias dim=[-1]."
            )
        if (
            name == "_native_batch_norm_legit_no_stats"
            and axis["name"] == "training"
        ):
            axis["coverage"] = "legal_single_value"
            axis["legal_gate"] = (
                "aten._native_batch_norm_legit.no_stats is only legal with "
                "training=True; PyTorch raises when training=False because "
                "running stats are absent."
            )
            result["axes"].append(axis)
            continue
        if axis["name"] == "half_to_float" and not _registry_has_half_input(op_entry):
            axis["coverage"] = "dtype_gated_single_value"
            axis["dtype_gate"] = (
                "half_to_float=True is only a legal aten call for Half inputs; "
                "the CUDA reference registry entry is fp32"
            )
        else:
            axis["coverage"] = _coverage_for_axis(axis, states_by_arg, op_entry)
        if axis["coverage"] in {"covered", "partial"}:
            axis["covered_states"] = sorted(states_by_arg.get(axis["name"], set()))
        result["axes"].append(axis)

    if not result["axes"] and semantic_tags:
        result["status"] = "explicit_variants_no_schema_axes"
    elif not result["axes"]:
        result["status"] = "no_behavior_variant_axes_detected"
    elif all(
        axis["coverage"] in {
            "covered",
            "dtype_gated_single_value",
            "legal_single_value",
        }
        for axis in result["axes"]
    ):
        result["status"] = "covered"
    elif any(axis["coverage"] in {"missing", "partial"} for axis in result["axes"]):
        result["status"] = "gaps"
    else:
        result["status"] = "parameterized_single_family"
    return result


def build_report(*, ops: list[str] | None = None) -> dict[str, Any]:
    resolver = RawAtenResolver()
    selected = sorted(OPS)
    if ops:
        wanted = set(ops)
        selected = [name for name in selected if name in wanted]
    op_reports = [audit_op(name, OPS[name], resolver) for name in selected]
    status_counts = Counter(item["status"] for item in op_reports)
    axis_counts = Counter(
        axis["category"]
        for item in op_reports
        for axis in item.get("axes", [])
    )
    coverage_counts = Counter(
        axis["coverage"]
        for item in op_reports
        for axis in item.get("axes", [])
    )
    gap_ops = [
        item["op"] for item in op_reports
        if item["status"] == "gaps"
    ]
    overload_scope = _overload_scope(op_reports)
    return {
        "generated_by": "scripts/audit_aten_variants.py",
        "registry_op_count": len(selected),
        "summary": {
            "status_counts": dict(sorted(status_counts.items())),
            "axis_counts": dict(sorted(axis_counts.items())),
            "coverage_counts": dict(sorted(coverage_counts.items())),
            "gap_op_count": len(gap_ops),
            "gap_ops": gap_ops,
            "overload_scope": overload_scope["summary"],
        },
        "overload_scope": overload_scope,
        "ops": op_reports,
    }


def _axis_label(axis: dict[str, Any]) -> str:
    current = json.dumps(axis.get("current"), sort_keys=True, separators=(",", ":"))
    return (
        f"`{axis['name']}` ({axis['category']}, current={current}, "
        f"{axis['coverage']})"
    )


def write_markdown(report: dict[str, Any], path: str | Path) -> None:
    lines = [
        "# ATen Variant Coverage Audit",
        "",
        "Generated by `scripts/audit_aten_variants.py` from the CUDA reference "
        "registry fixtures and PyTorch aten schemas.",
        "",
        "This is an audit, not a support claim. `missing` means a behavior-"
        "changing schema axis is fixed by the current fixture and is not yet "
        "covered by declared registry `semantic_variants`.",
        "",
        "`parameterized_single_family` means the fixture pulls the value from "
        "fuzzed registry dimensions or derived expressions, so the axis varies "
        "inside one shape family. Fixed `params` values do not qualify; if they "
        "change behavior they must be covered by explicit `semantic_variants`. "
        "`legal_single_value` and `dtype_gated_single_value` mean the alternate "
        "schema state is not a legal call for this overload or this FP32 "
        "registry dtype, so it is not a missing FP32 CUDA variant. "
        "`explicit_variants_no_schema_axes` means the registry declares "
        "semantic variants for overload/broadcast/value-contract cases that "
        "do not appear as behavior-changing axes on the resolved fixture "
        "schema. "
        "`unresolved_fixture` means the fixture could not be "
        "reduced to a direct `torch.ops.aten.*` call by the AST extractor; it "
        "is an audit limitation, not proof that the op has no variants.",
        "",
        "Prefer runtime flags in the reference registry when the variant keeps "
        "the same output contract, and reserve separate compile-specialized "
        "paths for variants that change arity, layout, shape family, dtype, or "
        "performance-critical code generation.",
        "",
        "Remaining unrepresented overload categories are boundary buckets, not "
        "silent support claims: tests assert that scalar/Python-only overloads "
        "do not consume or return tensors, Python-container-only overloads do "
        "not return tensors, named-tensor overloads add name metadata while any "
        "non-name behavior axes are already covered, and `out` aliases do not "
        "hide uncovered behavior axes beyond writable output storage.",
        "",
        "## Summary",
        "",
    ]
    summary = report["summary"]
    lines.append(f"- Registry ops audited: {report['registry_op_count']}")
    lines.append(f"- Ops with variant gaps: {summary['gap_op_count']}")
    lines.append(
        "- Status counts: "
        + ", ".join(f"`{k}`={v}" for k, v in summary["status_counts"].items())
    )
    lines.append(
        "- Axis coverage: "
        + ", ".join(f"`{k}`={v}" for k, v in summary["coverage_counts"].items())
    )
    overload_summary = summary.get("overload_scope") or {}
    if overload_summary:
        category_counts = overload_summary.get("category_counts") or {}
        lines.append(
            "- Unrepresented value-contract overloads: "
            f"{overload_summary.get('value_contract_unrepresented_count', 0)}"
        )
        lines.append(
            "- Unrepresented overload categories: "
            + ", ".join(f"`{k}`={v}" for k, v in category_counts.items())
        )
    lines.append("")
    lines.append("## Gap Ops")
    lines.append("")
    lines.append("| Op | ATen fixture | Missing or partial axes |")
    lines.append("| --- | --- | --- |")
    for item in report["ops"]:
        axes = [
            axis for axis in item.get("axes", [])
            if axis.get("coverage") in {"missing", "partial"}
        ]
        if not axes:
            continue
        axis_text = "<br>".join(_axis_label(axis) for axis in axes)
        lines.append(
            f"| `{item['op']}` | `{item.get('aten', '?')}` | {axis_text} |"
        )
    value_overloads = (
        report.get("overload_scope", {})
        .get("value_contract_unrepresented", [])
    )
    lines.append("")
    lines.append("## Unrepresented Value-Contract Overloads")
    lines.append("")
    lines.append(
        "These are tensor-valued aten overloads sharing an op name with a "
        "registry entry but not represented by that entry's resolved overload. "
        "`out` aliases, in-place aliases, Python scalar-only overloads, named-"
        "tensor overloads, and dtype/device/layout-only overloads are counted "
        "separately in JSON."
    )
    lines.append("")
    lines.append("| ATen overload | Represented registry ops | Schema |")
    lines.append("| --- | --- | --- |")
    for record in value_overloads:
        ops = ", ".join(f"`{op}`" for op in record["represented_registry_ops"])
        lines.append(
            f"| `{record['aten']}.{record['overload']}` | "
            f"{ops or '-'} | `{record['schema']}` |"
        )
    Path(path).write_text("\n".join(lines) + "\n")


def _parse_ops(raw: str) -> list[str] | None:
    if not raw:
        return None
    return [part.strip().removeprefix("aten_") for part in raw.split(",") if part.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit behavior-changing ATen variants covered by the registry."
    )
    parser.add_argument("--ops", default="", help="Comma-separated op names to audit.")
    parser.add_argument("--json", default="", help="Write full JSON report here.")
    parser.add_argument("--md", default="", help="Write Markdown summary here.")
    parser.add_argument(
        "--fail-on-gaps", action="store_true",
        help="Exit nonzero if any missing or partial variant axes remain."
    )
    args = parser.parse_args(argv)

    report = build_report(ops=_parse_ops(args.ops))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if args.md:
        write_markdown(report, args.md)

    summary = report["summary"]
    print(
        "ATen variant audit: "
        f"{report['registry_op_count']} ops, "
        f"{summary['gap_op_count']} ops with gaps"
    )
    print("status_counts:", summary["status_counts"])
    print("coverage_counts:", summary["coverage_counts"])
    if args.fail_on_gaps and summary["gap_op_count"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
