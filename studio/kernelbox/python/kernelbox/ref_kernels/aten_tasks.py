from __future__ import annotations

import ast
import os
import re
import sys
import types
from pathlib import Path

# Task-module names (the task itself is aten_<op>), not imports: the torch_graph.cuda_ref_kernels
# spelling is the declared Modal task vocabulary (docs/PUBLIC_API.md) stored tasks name.
# load_module registers each generated module under its name; nothing imports through it.
PUBLIC_PREFIX = "torch_graph.cuda_ref_kernels._aten_task_public:"
HIDDEN_PREFIX = "torch_graph.cuda_ref_kernels._aten_task_hidden:"
_TASK_RE = re.compile(r"^aten_[A-Za-z0-9_]+$")


def is_aten_task_name(name: str) -> bool:
    return bool(_TASK_RE.fullmatch(name))


def task_spec(task_cls, name: str):
    if not is_aten_task_name(name):
        raise KeyError(name)
    op_name = name.removeprefix("aten_")
    return task_cls(
        name=name,
        title=f"ATen {op_name}",
        public_module=f"{PUBLIC_PREFIX}{op_name}",
        hidden_module=f"{HIDDEN_PREFIX}{op_name}",
        kernel_type="cuda",
        # The reference kernels are public in registry.py, so include_reference leaks nothing.
        open_reference=True,
    )


def listed_task_specs(task_cls) -> list:
    return [task_spec(task_cls, f"aten_{op_name}") for op_name in _known_ops()]


def module_source(module_name: str) -> str:
    if module_name.startswith(PUBLIC_PREFIX):
        return _public_source(module_name.removeprefix(PUBLIC_PREFIX))
    if module_name.startswith(HIDDEN_PREFIX):
        return _hidden_source(module_name.removeprefix(HIDDEN_PREFIX))
    raise KeyError(module_name)


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw.strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    return value


def _env_int_list(name: str) -> list[int] | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    import json

    text = raw.strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = [part.strip() for part in text.split(",") if part.strip()]
    if isinstance(parsed, int):
        parsed = [parsed]
    if not isinstance(parsed, (list, tuple)):
        raise ValueError(
            f"{name} must be a JSON int/list or comma-separated ints")
    try:
        return [int(item) for item in parsed]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} contains a non-integer value: {raw!r}") from exc


def _env_shapes(name: str) -> list[tuple[int, ...]] | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    import json

    text = raw.strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = [
            [part.strip() for part in group.split(",") if part.strip()]
            for group in text.split(";")
            if group.strip()
        ]
    if isinstance(parsed, (list, tuple)) and all(
            isinstance(item, int) for item in parsed):
        parsed = [parsed]
    if not isinstance(parsed, (list, tuple)):
        raise ValueError(
            f"{name} must be a JSON shape/list-of-shapes or "
            "semicolon-separated comma lists")
    shapes = []
    try:
        for shape in parsed:
            if not isinstance(shape, (list, tuple)):
                raise TypeError
            shapes.append(tuple(int(dim) for dim in shape))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} contains an invalid shape: {raw!r}") from exc
    if not shapes:
        raise ValueError(f"{name} must contain at least one shape")
    return shapes


def load_module(module_name: str):
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached

    source = module_source(module_name)
    module = types.ModuleType(module_name)
    module.__file__ = f"<{module_name}>"
    sys.modules[module_name] = module
    try:
        exec(compile(source, module.__file__, "exec"), module.__dict__)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    return module


def _public_source(op_name: str) -> str:
    return f'''\
task_name = "aten_{op_name}"
title = "ATen {op_name}"
description = "Reference ATen CUDA kernel task for {op_name}."
ranked_by = "time_ms"
'''


def _hidden_source(op_name: str) -> str:
    depth_override = os.environ.get("KBOX_ATEN_VALIDATE_DEPTH", "")
    if depth_override and depth_override not in {"shallow", "adversarial", "deep"}:
        raise ValueError(
            "KBOX_ATEN_VALIDATE_DEPTH must be 'shallow', 'adversarial', "
            "or 'deep'")
    requested_depth_expr = repr(depth_override)
    forced_seeds = _env_int_list("KBOX_ATEN_VALIDATE_SEEDS")
    random_seed_count = _env_int("KBOX_ATEN_VALIDATE_RANDOM_SEED_COUNT")
    fuzz_shapes = _env_shapes("KBOX_ATEN_VALIDATE_FUZZ_SHAPES")
    bench_shapes = _env_shapes("KBOX_ATEN_VALIDATE_BENCH_SHAPES")
    auto_fuzz_seeds = _env_int("KBOX_ATEN_VALIDATE_AUTO_FUZZ_SEEDS")
    debug_case_config = any(
        value is not None
        for value in (
            forced_seeds, random_seed_count, fuzz_shapes,
            bench_shapes, auto_fuzz_seeds,
        )
    )
    # Exec'd with no package context (Modal workers too): absolute imports of KernelBox's own
    # registry, which ships wherever KernelBox does. The torch_graph.cuda_ref_kernels alias
    # resolves to the same modules but needs the torchgraph package installed.
    return f'''\
import torch

from kernelbox.ref_kernels.registry import OPS
from kernelbox.ref_kernels.registry_dsl import (
    TensorArgs,
    dims_with_derived,
    runtime_dims_from_inputs,
    shape_cases,
)

OP_NAME = {op_name!r}
_op = OPS[OP_NAME]
_dims = dict(_op.get("dims", {{"n": 1024}}))
_dim_specs = dict(_op.get("dim_specs", {{}}))
_params = dict(_op.get("params", {{}}))
_derived = dict(_op.get("derived", {{}}))
_context_exprs = {{**_params, **_derived}}
_constraints = tuple(_op.get("constraints", ()))
_case_size_exprs = tuple(_op.get("case_size_exprs", ()))
_case_max_elements = int(_op.get("case_max_elements") or 2_000_000)
input_specs = tuple(_op.get("tensors", ()))
_bf16_input_mask = tuple(
    getattr(spec, "dtype", "float32") == "float32"
    for spec in input_specs
)
_tensor_names = tuple(_op.get("tensor_names", tuple(
    getattr(spec, "name", f"input{{i}}") for i, spec in enumerate(input_specs)
)))
_dim_keys = tuple(_dims.keys())
_base_shape = tuple(int(_dims[key]) for key in _dim_keys)
_current_shape_dims = None
_depth_order = {{"shallow": 0, "adversarial": 1, "deep": 2}}
_op_depth = str(_op.get("depth", "deep"))
_requested_depth = {requested_depth_expr}
_forced_seeds = {forced_seeds!r}
_random_seed_count_override = {random_seed_count!r}
_fuzz_shapes_override = {fuzz_shapes!r}
_bench_shapes_override = {bench_shapes!r}
_auto_fuzz_seeds_override = {auto_fuzz_seeds!r}
_semantic_variants = tuple(_op.get("semantic_variants") or ())
_current_variant = None

seeds = list(_forced_seeds) if _forced_seeds is not None else [0, 1, 2, 3]
if _forced_seeds is not None:
    forced_seeds = tuple(int(seed) for seed in _forced_seeds)
    random_seed_count = 0
else:
    random_seed_count = 2
if _random_seed_count_override is not None:
    random_seed_count = int(_random_seed_count_override)
fuzz_shapes = shape_cases(
    _dims, _dim_specs, derived=_context_exprs, regime="debug",
    constraints=_constraints, case_size_exprs=_case_size_exprs,
    max_case_elements=_case_max_elements)
bench_shapes = shape_cases(
    _dims, _dim_specs, derived=_context_exprs, regime="perf",
    constraints=_constraints, case_size_exprs=_case_size_exprs,
    max_case_elements=_case_max_elements)
if _fuzz_shapes_override is not None:
    fuzz_shapes = [tuple(int(value) for value in shape)
                   for shape in _fuzz_shapes_override]
if _bench_shapes_override is not None:
    bench_shapes = [tuple(int(value) for value in shape)
                    for shape in _bench_shapes_override]


def _variant_tag(spec, idx):
    return str(spec.get("tag") or f"variant_{{idx}}")


def _variant_by_tag(raw_tag=None):
    if not _semantic_variants:
        return None
    if raw_tag is None:
        return _semantic_variants[0]
    wanted = str(raw_tag)
    for idx, spec in enumerate(_semantic_variants):
        if _variant_tag(spec, idx) == wanted:
            return spec
    valid = [_variant_tag(spec, idx)
             for idx, spec in enumerate(_semantic_variants)]
    raise ValueError(
        f"unknown semantic variant {{wanted!r}} for {{OP_NAME}}; "
        f"valid variants are {{valid}}")


def _set_current_variant(raw_tag=None):
    global _current_variant
    _current_variant = _variant_by_tag(raw_tag)
    return _current_variant


def _variant_context(spec=None):
    spec = _current_variant if spec is None else spec
    if not spec:
        return {{}}
    ctx = {{str(k): v for k, v in dict(spec.get("context") or {{}}).items()}}
    # Dtype-dependent context values (e.g. nan_to_num's absent posinf/neginf
    # default = finfo max/lowest, FLT_MAX at fp32 but DBL_MAX at f64): a
    # variant may declare a per-precision "context_by_precision" overlay
    # ({{"f64": {{...}}, "bf16": {{...}}}}) replacing the fp32 values when
    # validation runs under a precision override. No overlay -> unchanged.
    by_precision = dict(spec.get("context_by_precision") or {{}})
    overlay = by_precision.get(_precision_key()) if by_precision else None
    if overlay:
        ctx.update({{str(k): v for k, v in dict(overlay).items()}})
    return ctx


def _variant_exact_cases():
    if not _semantic_variants:
        return []
    shapes = list(fuzz_shapes[:3] or [_base_shape])
    max_cases = max(128, 2 * len(_semantic_variants))
    out = []

    def append_case(shape, idx, spec, seed):
        tag = _variant_tag(spec, idx)
        out.append({{
            "kind": "seed",
            "shape": list(shape),
            "seed": int(seed),
            "variant": tag,
            "label": f"variant={{tag}} shape={{list(shape)}} seed={{seed}}",
        }})

    # First pass: every declared semantic variant gets both the special-value
    # seed and a random seed. Extra shapes are useful, but not at the cost of
    # dropping later variants from validation.
    first_shape = shapes[0]
    for idx, spec in enumerate(_semantic_variants):
        for seed in (0, 1):
            append_case(first_shape, idx, spec, seed)

    for shape in shapes[1:]:
        for idx, spec in enumerate(_semantic_variants):
            for seed in (0, 1):
                if len(out) >= max_cases:
                    return out
                append_case(shape, idx, spec, seed)
    return out


if _semantic_variants:
    exact_cases = _variant_exact_cases()

depth = _requested_depth or _op_depth
if _requested_depth and _op_depth in _depth_order:
    if _depth_order[_requested_depth] > _depth_order[_op_depth]:
        depth = _op_depth
auto_fuzz_seeds = int(_op.get("auto_fuzz_seeds", 2))
if _auto_fuzz_seeds_override is not None:
    auto_fuzz_seeds = int(_auto_fuzz_seeds_override)
debug_case_config = {debug_case_config!r}
atol = float(_op.get("atol", 1e-4))
rtol = float(_op.get("rtol", 1e-4))
fuzz_atol = float(_op.get("fuzz_atol", atol))
fuzz_rtol = float(_op.get("fuzz_rtol", rtol))
reference_kernel_source = _op.get("kernel")
reference_defines = _op.get("defines")
reference_plan = _op.get("plan")
_reference_outputs_fn = _op.get("outputs")
reference_outputs = (
    _reference_outputs_fn(dict(_dims))
    if callable(_reference_outputs_fn) else 1
)


def _shape_to_dims(shape):
    return {{key: int(value) for key, value in zip(_dim_keys, shape)}}


def _precision_key():
    overrides = globals().get("_validation_overrides", {{}})
    precision = str(overrides.get(
        "precision", overrides.get("tensor_precision", "fp32"))).lower()
    if precision in ("f64", "fp64", "float64"):
        return "f64"
    if precision in ("bf16", "bfloat16"):
        return "bf16"
    return "fp32"


def _bf16_enabled():
    return _precision_key() == "bf16"


def _bf16_inputs(value):
    if isinstance(value, torch.Tensor):
        return value.to(torch.bfloat16) if value.dtype == torch.float32 else value
    if isinstance(value, list):
        return [_bf16_inputs(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_bf16_inputs(item) for item in value)
    return value


def _f64_enabled():
    return _precision_key() == "f64"


def _f64_inputs(value):
    # Upcast f32 problem inputs to f64 so an f64 kernel is validated against an
    # f64 reference (the reference op runs on whatever dtype inputs it gets).
    # Recurses into list/tuple (what registry inputs() return); a dict/other
    # container would pass through unchanged, which is fine today as no registry
    # input nests tensors in a dict (the _bf16_inputs sibling has the same scope).
    if isinstance(value, torch.Tensor):
        return value.double() if value.dtype == torch.float32 else value
    if isinstance(value, list):
        return [_f64_inputs(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_f64_inputs(item) for item in value)
    return value


def _bf16_input_for_reference(value, idx):
    if not isinstance(value, torch.Tensor):
        return value
    is_fp32_problem_input = (
        bool(_bf16_input_mask[idx]) if idx < len(_bf16_input_mask)
        else value.dtype == torch.float32
    )
    if is_fp32_problem_input and value.dtype == torch.bfloat16:
        return value.float()
    return value


def _bf16_reference_inputs(input_tensors):
    return [
        _bf16_input_for_reference(item, idx)
        for idx, item in enumerate(list(input_tensors))
    ]


def _bf16_reference_outputs(value):
    if (isinstance(value, tuple) and len(value) == 2
            and isinstance(value[1], dict)):
        return (_bf16_reference_outputs(value[0]), value[1])
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.float32:
            return value.to(torch.bfloat16).to(torch.float32)
        return value
    if isinstance(value, list):
        return [_bf16_reference_outputs(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_bf16_reference_outputs(item) for item in value)
    return value


def inputs(shape, seed, case=None):
    global _current_shape_dims
    _current_shape_dims = _shape_to_dims(shape)
    raw_variant = (
        case.get("variant")
        if isinstance(case, dict) and case.get("variant") is not None
        else None
    )
    variant = _set_current_variant(raw_variant)
    variant_inputs_fn = (
        variant.get("inputs_fn") if isinstance(variant, dict) else None
    )
    input_dims = dict(_current_shape_dims)
    input_dims.update(_variant_context(variant))
    if callable(variant_inputs_fn):
        out = variant_inputs_fn(input_dims, int(seed))
    else:
        out = _op["inputs"](input_dims, int(seed))
    if _f64_enabled():
        return _f64_inputs(out)
    return _bf16_inputs(out) if _bf16_enabled() else out


def _active_dims(input_tensors):
    if _current_shape_dims is not None:
        dims = dict(_current_shape_dims)
    else:
        dims = runtime_dims_from_inputs(
            _op.get("tensors", ()),
            list(input_tensors),
            _dims,
            _context_exprs,
            include_defaults=bool(_op.get("explicit_dims", False)),
            include_derived=False,
        )
    dims.update(_params)
    dims.update(_variant_context())
    dims = dims_with_derived(dims, _derived)
    return dims


def expected(input_tensors):
    ref_inputs = (
        _bf16_reference_inputs(input_tensors)
        if _bf16_enabled() else input_tensors
    )
    # Variant transport is the module-global _current_variant set by inputs()
    # for the current exact-case (the deployed evaluator calls expected() with
    # no case arg, so we cannot thread it explicitly without a redeploy). The
    # old code silently fell back to _semantic_variants[0] when unset, which
    # would grade a kernel against the WRONG variant's reference. For a
    # variant-bearing op, a missing active variant is a real harness bug, so
    # RAISE loudly instead. Non-variant ops legitimately have _current_variant
    # is None and fall through to the base aten reference below.
    variant = _current_variant
    if variant is None and _semantic_variants:
        raise RuntimeError(
            f"{{OP_NAME}}: expected() has no active variant for a "
            "variant-bearing op; inputs() must run first for each exact-case "
            "(prevents silently grading against the wrong variant)")
    expected_fn = (
        variant.get("expected_fn")
        if isinstance(variant, dict) and callable(variant.get("expected_fn"))
        else _op.get("expected_fn")
    )
    tensor_names = tuple(
        variant.get("tensor_names")
        if isinstance(variant, dict) and variant.get("tensor_names")
        else _tensor_names
    )
    if expected_fn is None:
        result = _op["aten"](ref_inputs)
        return _bf16_reference_outputs(result) if _bf16_enabled() else result
    result = expected_fn(
        TensorArgs(tensor_names, list(ref_inputs)),
        _active_dims(ref_inputs),
    )
    return _bf16_reference_outputs(result) if _bf16_enabled() else result


def launch_context(input_tensors):
    return _active_dims(input_tensors)
'''


def _known_ops() -> list[str]:
    try:
        from .registry import OPS
        return sorted(OPS)
    except Exception:
        pass
    # A process without torch (the Modal MCP image) cannot import the registry, so it reads the op
    # names from the source of registry.py and of every module whose register() registry.py calls.
    ref_dir = Path(__file__).parent
    try:
        registry = ast.parse((ref_dir / "registry.py").read_text())
        trees = [registry, *(ast.parse((ref_dir / f"{module}.py").read_text())
                             for module in _registering_modules(registry))]
    except (OSError, SyntaxError):
        return []
    return sorted(set().union(*(_registered_op_names(tree) for tree in trees)))


def _registering_modules(registry: ast.Module) -> list[str]:
    """The modules registry.py takes its ops from, named by its ``<module>.register(...)`` calls."""
    return [node.func.value.id for node in ast.walk(registry)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "register" and isinstance(node.func.value, ast.Name)]


def _registered_op_names(tree: ast.Module) -> set[str]:
    """The names that the ``op(...)`` calls in ``tree`` register: a literal first argument, or a
    variable of a ``for`` loop over literal rows, written inline or assigned to a name first."""
    rows_by_name = {node.targets[0].id: node.value for node in ast.walk(tree)
                    if isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and isinstance(node.value, (ast.List, ast.Tuple))}
    names = {call.args[0].value for call in _op_calls(tree)
             if isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str)}
    for loop in (node for node in ast.walk(tree) if isinstance(node, ast.For)):
        rows = rows_by_name.get(loop.iter.id) if isinstance(loop.iter, ast.Name) else loop.iter
        if not isinstance(rows, (ast.List, ast.Tuple)):
            continue
        unpacked = isinstance(loop.target, ast.Tuple)
        targets = [getattr(t, "id", None) for t in (loop.target.elts if unpacked else [loop.target])]
        for call in _op_calls(loop):
            first = call.args[0]
            if not (isinstance(first, ast.Name) and first.id in targets):
                continue
            position = targets.index(first.id)
            for row in rows.elts:
                if unpacked:
                    if not isinstance(row, (ast.Tuple, ast.List)) or len(row.elts) <= position:
                        continue
                    row = row.elts[position]
                if isinstance(row, ast.Constant) and isinstance(row.value, str):
                    names.add(row.value)
    return names


def _op_calls(node: ast.AST) -> list[ast.Call]:
    return [call for call in ast.walk(node)
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id == "op" and call.args]
