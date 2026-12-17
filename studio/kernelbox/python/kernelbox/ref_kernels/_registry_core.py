"""Shared DSL builders, kernel templates, and dispatch helpers for ATen reference ops."""
import sys

import torch
import numpy as np
from kernelbox.test_inputs import special_values

from .registry_dsl import (
    bounded,
    bool_,
    bool_out,
    c,
    define_literal,
    dim,
    divides,
    f32,
    f32_pos,
    f32_unit,
    f32_out,
    f32_scalar,
    finite,
    i32,
    i32_out,
    i64,
    i64_out,
    index,
    launch,
    ge,
    le,
    lt,
    make_entry as _dsl_entry,
    offsets,
    path,
    perf_multiple_of,
    size,
    stable,
    u32,
    unique_index,
    window_indices,
    out,
)
from ._assets import load_kernel
from ._variant_builders import (
    _as_dict,
    _axis_variants,
    _bcast_kernel,
    _bcast_op as _vb_bcast_op,
    _broadcast_indices,
    _mask_tag,
    _merge_semantic_variant,
    _merge_specialization,
    _optional_tensor_variants,
    _overload_variants,
    _tag_variants,
    _tf,
    _variant_product,
    _vspec,
)



def make_op_registrar(ops: dict):
    """Return an ``op(...)`` registration callable bound to ``ops``."""
    def op(name, *, kernel=None, paths=None, tensors=None, expected=None,
           dims=None, params=None, derived=None,
           constraints=None, outputs=None, plan=None, dispatch=None,
           atol=1e-5, fuzz_atol=None, rtol=None, fuzz_rtol=None,
           grid=None, block=None, depth=None, auto_fuzz_seeds=2,
           case_max_elements=None, semantic_variants=None,
           input_fn=None, aten_fn=None, output_fn=None, runtime_params=()):
        """Register an ATen op through the declarative registry DSL."""
        if tensors is None or expected is None:
            raise TypeError("op() requires tensors=... and expected=...")
        entry = _dsl_entry(
            kernel=kernel, paths=paths, tensors=tensors, expected=expected,
            dims=dims, params=params, derived=derived, constraints=constraints,
            outputs=outputs, plan=plan, dispatch=dispatch,
            atol=atol, fuzz_atol=fuzz_atol, rtol=rtol,
            fuzz_rtol=fuzz_rtol,
            auto_fuzz_seeds=auto_fuzz_seeds,
            case_max_elements=case_max_elements,
            semantic_variants=semantic_variants)
        if paths is not None and getattr(paths, "broadcast_specs", None):
            entry["broadcast_specs"] = tuple(paths.broadcast_specs)
            entry["broadcast_shape_inputs"] = tuple(paths.broadcast_shape_inputs)
        if entry["dispatch"] is None:
            entry["dispatch"] = _PlanDispatch(entry) if entry["plan"] else _auto
        if grid is not None:
            entry["grid"] = _grid_fn(grid)
        if block is not None:
            entry["block"] = block
        for key, callback in (("inputs", input_fn), ("aten", aten_fn), ("outputs", output_fn)):
            if callback is not None:
                entry[key] = callback
        if runtime_params:
            entry["plan"]["vars"] = {
                key: value for key, value in entry["plan"].get("vars", {}).items()
                if key not in runtime_params}
        if depth is not None:
            entry["depth"] = depth
        ops[name] = entry
        return entry
    return op


def make_opt_variants(ops: dict):
    """Return an optional-tensor variant helper bound to ``ops``."""
    def _opt_variants(*args, **kwargs):
        return _optional_tensor_variants(*args, ops=ops, **kwargs)
    return _opt_variants

def _auto(inputs, kernel, dims):
    """Standard dispatch: kernel(*inputs)."""
    return [kernel(*inputs)]

_STABLE_ROUNDOFF = stable(amax=50_000.0)

_STABLE_SENSITIVE = _STABLE_ROUNDOFF  # alias: kept distinct in name only;

_STABLE_ATTENTION = stable(amax=10.0)

_STABLE_CONVOLUTION_BACKWARD = stable(amax=100.0)

def _stable_f32(name, shape=None, **kwargs):
    """Float tensor whose generated values avoid useless cancellation ranges."""
    stable_spec = kwargs.pop("stable", _STABLE_ROUNDOFF)
    return f32(name, shape, stable=stable_spec, **kwargs)

def _sensitive_f32(name, shape=None, **kwargs):
    return _stable_f32(name, shape, stable=_STABLE_SENSITIVE, **kwargs)

def _grid_fn(grid):
    if isinstance(grid, (list, tuple)):
        dims = tuple(grid)
        return lambda d: tuple(item(d) if callable(item) else item
                               for item in dims)
    return grid

def _plan_output_vars(plan, context):
    """Plan vars with caller-provided runtime/variant context taking priority."""
    output_vars = dict(plan.get("vars") or {})
    for key in context:
        output_vars.pop(key, None)
    return output_vars

def _plan_with_output_vars(plan, output_vars):
    plan_copy = dict(plan)
    if output_vars:
        plan_copy["vars"] = output_vars
    else:
        plan_copy.pop("vars", None)
    return plan_copy

def _plan_dispatch(plan):
    """Compatibility wrapper for tests that exercise a raw launch plan."""
    return _PlanDispatch({"plan": plan})

class _PlanDispatch:
    """Launch from the current entry, including call-time plan overrides."""

    def __init__(self, entry):
        self.entry = entry

    def __call__(self, inputs, kernel, dims):
        from kernelbox.launch_plan import resolve_plan

        entry = self.entry
        plan = entry["plan"]
        input_list = list(inputs)
        extra_context = dict(dims or {})
        extra_context.update(
            _broadcast_context_from_inputs(entry, input_list, extra_context))
        output_vars = _plan_output_vars(plan, extra_context)
        ni, out_specs, n, _, _, _, _ = kernel._resolve_inputs_and_outputs(
            input_list,
            output_context=extra_context,
            output_vars=output_vars,
        )
        kernel._ensure_persistent_layout(
            list(ni), out_specs, n, scratch_mib=kernel._user_scratch_mib)
        dispatch_plan = _plan_with_output_vars(plan, output_vars)
        steps = resolve_plan(
            dispatch_plan, kernel, list(ni), out_specs, n,
            extra_context=extra_context)
        result = kernel.run_steps(
            steps, *ni, output_context=extra_context,
            output_vars=output_vars)
        return list(result) if isinstance(result, tuple) else [result]

def _shape_tuple(value):
    return tuple(int(dim) for dim in getattr(value, "shape", ()))

def _broadcast_full_shape(shapes):
    if not shapes:
        return None
    return tuple(int(dim) for dim in torch.broadcast_shapes(*shapes))

def _mode_for_broadcast_shape(shape, out_shape):
    if len(out_shape) != 2:
        return None
    rows, cols = out_shape
    if shape == (rows, cols):
        return 0
    if shape in ((cols,), (1, cols)):
        return 1
    if shape == (rows, 1):
        return 2
    if shape in ((), (1,), (1, 1)):
        return 3
    return None

def _broadcast_context_from_inputs(entry, inputs, context):
    specs = tuple(entry.get("broadcast_specs") or ())
    if not specs:
        return {}
    names = tuple(entry.get("tensor_names") or ())
    by_name = {name: idx for idx, name in enumerate(names)}
    shape_inputs = tuple(entry.get("broadcast_shape_inputs") or ())
    shapes = [
        _shape_tuple(inputs[by_name[name]])
        for name in shape_inputs
        if name in by_name and by_name[name] < len(inputs)
    ]
    try:
        out_shape = _broadcast_full_shape(shapes)
    except RuntimeError:
        return {}
    if out_shape is None:
        return {}
    if len(out_shape) == 2:
        out = {}
        if "d0" not in context:
            out["d0"] = int(out_shape[0])
        if "d1" not in context:
            out["d1"] = int(out_shape[1])
    else:
        out = {}
    for key, name in specs:
        idx = by_name.get(name)
        if idx is None or idx >= len(inputs):
            continue
        mode = _mode_for_broadcast_shape(_shape_tuple(inputs[idx]), out_shape)
        if mode is not None:
            out[str(key)] = mode
    return out

def _unary_scalar(cuda_expr):
    return (f'extern "C" __global__ void k(const float *in0, float *out0, float s, unsigned int n) {{\n'
            f'    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
            f'    if (i < n) {{ float x = in0[i]; out0[i] = {cuda_expr}; }}\n'
            f'}}')

class _BroadcastPaths(list):
    def __init__(self, items, *, broadcast_specs, shape_inputs):
        super().__init__(items)
        self.broadcast_specs = tuple(broadcast_specs)
        self.broadcast_shape_inputs = tuple(shape_inputs)

_BCAST_STATES = ("same_shape", "broadcast_last_dim",
                 "broadcast_first_dim_keepdim", "broadcast_scalar_tensor")

_BCAST_MODE_BY_STATE = {
    "same_shape": 0,
    "broadcast_last_dim": 1,
    "broadcast_last_dim_keepdim": 1,
    "broadcast_first_dim_keepdim": 2,
    "broadcast_scalar_tensor": 3,
    "broadcast_scalar_keepdim": 3,
    "broadcast_all_keepdim": 3,
}

_BCAST_SHAPE_BY_STATE = {
    "same_shape": ("d0", "d1"),
    "broadcast_last_dim": ("d1",),
    "broadcast_last_dim_keepdim": (1, "d1"),
    "broadcast_first_dim_keepdim": ("d0", 1),
    "broadcast_scalar_tensor": (),
    "broadcast_scalar_keepdim": (1,),
    "broadcast_all_keepdim": (1, 1),
}

_BCAST_EXTRA_STATES = (
    ("last_dim", "broadcast_last_dim"),
    ("last_dim_keepdim", "broadcast_last_dim_keepdim"),
    ("first_dim", "broadcast_first_dim_keepdim"),
    ("all_keepdim", "broadcast_all_keepdim"),
    ("scalar_keepdim", "broadcast_scalar_keepdim"),
    ("scalar_tensor", "broadcast_scalar_tensor"),
)

def _bcast_case(tag, a_state, b_state):
    return (
        tag,
        _BCAST_MODE_BY_STATE[a_state],
        _BCAST_MODE_BY_STATE[b_state],
        a_state,
        b_state,
    )

_BCAST_CASES = (
    (_bcast_case("same_shape", "same_shape", "same_shape"),) +
    tuple(_bcast_case(f"self_{tag}", state, "same_shape")
          for tag, state in _BCAST_EXTRA_STATES) +
    tuple(_bcast_case(f"other_{tag}", "same_shape", state)
          for tag, state in _BCAST_EXTRA_STATES) +
    (_bcast_case("outer_broadcast", "broadcast_first_dim_keepdim",
                 "broadcast_last_dim"),)
)

def _bcast3_case(tag, states):
    return (
        tag,
        tuple(_BCAST_MODE_BY_STATE[state] for state in states),
        tuple(states),
    )

_BCAST3_CASES = (
    (_bcast3_case("same_shape", ("same_shape",) * 3),) +
    tuple(
        _bcast3_case(
            f"arg{arg}_{tag}",
            tuple(state if idx == arg else "same_shape" for idx in range(3)))
        for arg in range(3)
        for tag, state in _BCAST_EXTRA_STATES
    ) +
    (_bcast3_case(
        "outer_broadcast",
        ("broadcast_last_dim", "broadcast_first_dim_keepdim", "same_shape")),)
)

def _broadcast_direct_when(*context_keys):
    return " and ".join(f"{key} == 0" for key in context_keys)

def _broadcast_mode_params(*context_keys):
    return tuple(u32(key) for key in context_keys) + (u32("d0"), u32("d1"))

def _input_param_names(params):
    names = []
    for item in params:
        if getattr(item, "kind", None) == "output":
            break
        if isinstance(item, str):
            names.append(item)
    return tuple(names)

def _broadcast_paths(same_source, broadcast_source, *, same_params,
                     broadcast_prefix_params=None,
                     context_keys=("BCAST_A", "BCAST_B"),
                     broadcast_inputs=None):
    """Two-path broadcast launch: direct same-shape, indexed otherwise."""
    prefix = tuple(same_params if broadcast_prefix_params is None else broadcast_prefix_params)
    input_names = _input_param_names(tuple(same_params))
    if broadcast_inputs is None:
        broadcast_inputs = input_names if len(input_names) == len(context_keys) else ()
    items = [
        path("same_shape", same_source, launch=launch(*same_params, u32("total")),
             when=_broadcast_direct_when(*context_keys)),
        path("broadcast", broadcast_source,
             launch=launch(*prefix, *_broadcast_mode_params(*context_keys), threads="d0 * d1"),
             otherwise=True),
    ]
    return _BroadcastPaths(
        items, broadcast_specs=tuple(zip(context_keys, broadcast_inputs)), shape_inputs=input_names)

def _broadcast_shape(state, d):
    if not isinstance(state, str):
        state = _BCAST_STATES[int(state)]
    return tuple(d[item] if isinstance(item, str) else item for item in _BCAST_SHAPE_BY_STATE[state])

def _tensor_for_shape(spec, shape, seed):
    dtype = str(getattr(spec, "dtype", "float32"))
    if dtype == "int64":
        g = torch.Generator(device="cuda").manual_seed(int(seed))
        return torch.randint(-8, 9, shape, device="cuda", generator=g, dtype=torch.int64)
    if dtype == "bool":
        n = int(np.prod(shape, dtype=np.int64)) if shape else 1
        return ((torch.arange(n, device="cuda") + int(seed)) % 2 == 0).reshape(shape)
    x = _small_cuda_randn(shape, seed)
    legal = getattr(spec, "legal", None)
    if getattr(legal, "min", None) is not None and float(legal.min) >= 0.0:
        x = x.abs() + max(float(legal.min), 0.25)
    if getattr(legal, "max", None) is not None:
        x = x.clamp(max=float(legal.max))
    return x

def _broadcast_tensor(spec, mode, d, seed):
    return _tensor_for_shape(spec, _broadcast_shape(mode, d), seed)

def _broadcast_inputs(a_spec, b_spec, a_state, b_state):
    return lambda d, seed: [_broadcast_tensor(a_spec, a_state, d, seed + 101),
                            _broadcast_tensor(b_spec, b_state, d, seed + 211)]

def _broadcast_specialization(*modes):
    return "same_shape_direct" if not any(int(m) for m in modes) else "runtime_broadcast_indexing"

def _broadcast_variants(a_spec, b_spec, *, arg_names=("self", "other"), context_keys=("BCAST_A", "BCAST_B")):
    return tuple({
        "tag": tag, "context": dict(zip(context_keys, (am, bm))),
        "argument_variants": {arg_names[0]: a_state, arg_names[1]: b_state},
        "broadcast_states": dict(zip(context_keys, (a_state, b_state))),
        **({"inputs_fn": _broadcast_inputs(a_spec, b_spec, a_state, b_state)} if am or bm else {}),
        "specialization": _broadcast_specialization(am, bm),
    } for tag, am, bm, a_state, b_state in _BCAST_CASES)

def _broadcast3_inputs(specs, states):
    return lambda d, seed: [_broadcast_tensor(s, st, d, seed + 97 * (i + 1)) for i, (s, st) in enumerate(zip(specs, states))]

def _broadcast3_variants(specs, arg_names, context_keys):
    return tuple({
        "tag": tag, "context": dict(zip(context_keys, modes)),
        "argument_variants": dict(zip(arg_names, states)),
        "broadcast_states": dict(zip(context_keys, states)),
        **({"inputs_fn": _broadcast3_inputs(specs, states)} if any(modes) else {}),
        "specialization": _broadcast_specialization(*modes),
    } for tag, modes, states in _BCAST3_CASES)

def _bcast_op(tensors, paths, context_keys=("BCAST_A", "BCAST_B"), **kwargs):
    def _bcast_fn(t_list, arg_names, keys):
        return (
            _broadcast3_variants(t_list, arg_names, keys)
            if len(t_list) == 3
            else _broadcast_variants(*t_list, arg_names=arg_names, context_keys=keys)
        )
    return _vb_bcast_op(tensors, paths, context_keys, bcast_fn=_bcast_fn, **kwargs)

def _out_dtype_float32_variants(variants, expected_fn):
    return _tag_variants(
        variants, suffix="_out_dtype_float32", overload="dtype",
        arg_variants={"out_dtype": "float32"}, expected_fn=expected_fn,
        spec=lambda v: _merge_specialization(
            v.get("specialization"), "runtime_flags" if v.get("context") else "same_kernel_fixture"),
    )

def _with_absent_out_dtype(variants):
    return _tag_variants(variants, arg_variants={"out_dtype": "absent"})

def _binary_param_paths(prefix, cuda_expr, c_params, launch_params, input_names, context_keys):
    c_param_list = "".join(f", {item}" for item in c_params)
    same_shape = (
        f'{prefix}extern "C" __global__ void k(\n'
        f'    const float *in0, const float *in1, float *out0{c_param_list}, unsigned int n\n'
        f') {{\n    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
        f'    if (i < n) {{ float a = in0[i], b = in1[i]; out0[i] = {cuda_expr}; }}\n}}'
    )
    broadcast = _bcast_kernel(
        (f"const float *in0, const float *in1, float *out0{c_param_list},",
         "unsigned int am, unsigned int bm, unsigned int rows, unsigned int cols"),
        ("am", "bm"),
        f"float a = in0[ai], b = in1[bi];\nout0[i] = {cuda_expr};",
        prefix=prefix,
    )
    return _broadcast_paths(same_shape, broadcast, same_params=(*tuple(input_names), out(0), *tuple(launch_params)),
                            context_keys=tuple(context_keys))

def _ternary_value_broadcast(cuda_expr):
    return _bcast_kernel(
        ("const float *in0, const float *in1, const float *in2,",
         "float *out0, float value, unsigned int m0, unsigned int m1,",
         "unsigned int m2, unsigned int rows, unsigned int cols"),
        ("m0", "m1", "m2"),
        f"float a = in0[i0], b = in1[i1], c = in2[i2];\nout0[i] = {cuda_expr};",
        idx_vars=("i0", "i1", "i2"),
    )

def _ternary_value_paths(cuda_expr):
    same_shape = (
        'extern "C" __global__ void k(\n'
        '    const float *in0, const float *in1, const float *in2,\n'
        '    float *out0, float value, unsigned int n\n'
        ') {\n    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
        f'    if (i < n) {{\n        float a = in0[i], b = in1[i], c = in2[i];\n        out0[i] = {cuda_expr};\n    }}\n}}'
    )
    return _broadcast_paths(same_shape, _ternary_value_broadcast(cuda_expr),
                            same_params=("x", "t1", "t2", out(0), f32_scalar("value")),
                            context_keys=("BCAST_A", "BCAST_B", "BCAST_C"))

_DIV_FLOOR_HELPER = load_kernel("base", "div_floor_helper")

def _context_arg_variants(context_key, schema_arg, tagged_values, *, state="parameterized_numeric_values"):
    return _vspec(
        context_key, {schema_arg: state},
        tuple((f"{schema_arg}_{tag}", value) for tag, value in tagged_values),
    )

def _axis_bool_variants(context_axis, context_bool, bool_arg="keepdim"):
    return _axis_variants(context_axis, context_bool=context_bool, bool_arg=bool_arg)

def _axis_only_variants(context_axis):
    return _axis_variants(context_axis)

def _axis_from_variant_tag(tag):
    return -1 if tag.startswith("dim_neg1") else int(tag.split("_")[1])

_IDENTITY_COPY_KERNEL = load_kernel("base", "identity_copy")

_FILL_INPUT_SHAPE_KERNEL = load_kernel("base", "fill_input_shape")

def _layout_expected(aten_op, argument):
    return lambda t, d: [aten_op(t.x, argument(d) if callable(argument) else argument).contiguous().flatten()]

_SOFTMAX_KERNEL_TEMPLATE = load_kernel("base", "softmax_template")

_SOFTMAX_HALF_KERNEL_TEMPLATE = (
    "#include <cuda_fp16.h>\n"
    + _SOFTMAX_KERNEL_TEMPLATE.replace("const float *input", "const __half *input")
    .replace("input[pos]", "__half2float(input[pos])")
)

def _softmax_half_inputs(d, seed):
    shape = (int(d["d0"]), int(d["d1"]))
    if int(seed) == 0:
        return [special_values(shape[0] * shape[1], dtype=torch.float16).reshape(shape)]
    return [_small_cuda_randn(shape, int(seed)).to(torch.float16)]

def _softmax_variants(op_fn):
    out = []
    for item in _axis_only_variants("SOFTMAX_AXIS"):
        ax = _axis_from_variant_tag(item["tag"])
        out.append({
            **item, "context": {**dict(item.get("context") or {}), "SOFTMAX_HALF_TO_FLOAT": 0},
            "argument_variants": {**dict(item.get("argument_variants") or {}), "half_to_float": "false", "self": "float32"},
            "expected_fn": lambda t, d, ax=ax: [op_fn(t.x, ax, False).flatten()],
        })
        out.append({
            **item, "tag": f"half_to_float_{item['tag']}",
            "context": {**dict(item.get("context") or {}), "SOFTMAX_HALF_TO_FLOAT": 1},
            "argument_variants": {**dict(item.get("argument_variants") or {}), "half_to_float": "true", "self": "float16"},
            "inputs_fn": _softmax_half_inputs,
            "expected_fn": lambda t, d, ax=ax: [op_fn(t.x, ax, True).flatten()],
        })
    return tuple(out)

_FILL_KERNEL = load_kernel("base", "fill")

_ARANGE_KERNEL = load_kernel("base", "arange")

_CREATION_SIZE_VARIANTS = _vspec(
    "n", {"size": "representative_legal_values"},
    (("small", 17), ("default", 1024), ("medium", 1536)), spec="shape_family")

def _small_cuda_randn(shape, seed, offset=0):
    g = torch.Generator(device="cuda").manual_seed(int(seed) + int(offset))
    return torch.randn(shape, device="cuda", generator=g) * 0.25

def _rand_index(shape, high, seed, offset=0):
    g = torch.Generator(device="cuda").manual_seed(int(seed) + int(offset))
    return torch.randint(0, int(high), shape, device="cuda", generator=g, dtype=torch.int64)

_AFFINE_TAGS = {
    (True, True): "weight_bias", (True, False): "weight_only",
    (False, True): "bias_only", (False, False): "no_affine",
}

def _avg_pool_modes(prefix, divisor_val=7, *, inputs_fn=None, expected_fn=None):
    return _vspec(
        (f"{prefix}_CEIL_MODE", f"{prefix}_COUNT_INCLUDE_PAD", f"{prefix}_DIVISOR_OVERRIDE"),
        lambda cm, cip, div: {"ceil_mode": _tf(cm), "count_include_pad": _tf(cip),
                              "divisor_override": "present" if div else "absent"},
        [(f"ceil_{_tf(cm)}_count_include_pad_{_tf(cip)}_divisor_{'override' if div else 'none'}",
          int(cm), int(cip), div)
         for cm in (False, True) for cip in (False, True) for div in (0, divisor_val)],
        inputs=None if inputs_fn is None else (lambda cm, cip, div: inputs_fn(bool(cm), bool(cip), div)),
        expected=None if expected_fn is None else (lambda cm, cip, div: expected_fn(bool(cm), bool(cip), div)),
    )

_POOL2D_SHAPE_VARIANTS = _vspec(
    ("kH", "kW", "sH", "sW", "pH", "pW"),
    {"kernel_size": "representative_legal_values", "stride": "representative_legal_values",
     "padding": "representative_legal_values"},
    (("square_stride2_no_pad", 2, 2, 2, 2, 0, 0), ("asymmetric_kernel_stride", 2, 3, 1, 2, 0, 0),
     ("padded_stride1", 3, 3, 1, 1, 1, 1), ("asymmetric_padding", 3, 3, 2, 2, 0, 1)),
    spec="shape_family",
)

_FUSED_RMS_NORM_SHAPE_VARIANTS = _vspec(
    ("B", "T", "C"), {"normalized_shape": "representative_legal_values"},
    (("small_hidden", 2, 8, 32), ("default_hidden", 4, 32, 128), ("wide_hidden", 2, 16, 192)),
    spec="shape_family",
)

_BATCH_NORM_KERNEL = load_kernel("base", "batch_norm")

def _batch_norm_step(has_weight, has_bias, has_stats, training, *, save_outputs, when=None):
    next_idx = 1
    weight_idx = next_idx if has_weight else 0
    next_idx += int(has_weight)
    bias_idx = next_idx if has_bias else 0
    next_idx += int(has_bias)
    mean_idx, var_idx = (next_idx, next_idx + 1) if has_stats else (0, 0)
    step = {
        "kernel": 0, "threads": "total", "block": 256,
        "params": [
            {"ptr": "input", "idx": 0}, {"ptr": "input", "idx": weight_idx},
            {"ptr": "input", "idx": bias_idx}, {"ptr": "input", "idx": mean_idx},
            {"ptr": "input", "idx": var_idx}, {"ptr": "output", "idx": 0},
            {"ptr": "output", "idx": 1 if save_outputs else 0},
            {"ptr": "output", "idx": 2 if save_outputs else 0},
            {"scalar": "uint32", "expr": "N"}, {"scalar": "uint32", "expr": "C"},
            {"scalar": "uint32", "expr": "HW"}, {"scalar": "uint32", "expr": "total"},
            {"scalar": "float32", "expr": "momentum"}, {"scalar": "float32", "expr": "eps"},
            {"scalar": "int32", "expr": int(has_weight)}, {"scalar": "int32", "expr": int(has_bias)},
            {"scalar": "int32", "expr": int(has_stats)}, {"scalar": "int32", "expr": int(training)},
            {"scalar": "int32", "expr": int(save_outputs)},
        ],
    }
    if when is not None:
        step["when"] = when
    return step

_BATCH_NORM_NUMERIC_VARIANTS = _vspec(
    ("momentum", "eps"),
    {"momentum": "parameterized_numeric_values", "eps": "parameterized_numeric_values"},
    (("default_stats", 0.1, 1e-5), ("high_momentum_large_eps", 0.9, 1e-3)),
)

def _slice_window_variants(rows, end_arg="end"):
    return _vspec(("start", "length"), {"start": "representative_legal_values", end_arg: "representative_legal_values"},
                  rows, spec="shape_family")

_SELECT_INDEX_VARIANTS = _vspec("idx", {"index": "representative_legal_values"}, (("first", 0), ("middle", 5), ("late", 17)))

UNSUPPORTED_SUBMIT_PLAN = {}
