"""Unary, binary, reduction, layout, and conditional ATen reference ops."""
import torch
from ._assets import load_kernel
from .registry_dsl import (
    bool_,
    bounded,
    dim,
    divides,
    f32,
    f32_out,
    f32_pos,
    f32_scalar,
    f32_unit,
    finite,
    i32,
    i32_out,
    i64_out,
    launch,
    out,
    perf_multiple_of,
    u32,
)
from ._variant_builders import (
    _axis_variants,
    _bcast_kernel,
    _merge_specialization,
    _overload_variants,
    _tag_variants,
    _tf,
    _variant_product,
    _vspec,
)
from ._registry_core import (
    _BCAST_CASES,
    _DIV_FLOOR_HELPER,
    _FILL_INPUT_SHAPE_KERNEL,
    _IDENTITY_COPY_KERNEL,
    _bcast_op,
    _binary_param_paths,
    _broadcast3_inputs,
    _broadcast3_variants,
    _broadcast_paths,
    _broadcast_specialization,
    _broadcast_tensor,
    _broadcast_variants,
    _context_arg_variants,
    _layout_expected,
    _out_dtype_float32_variants,
    _small_cuda_randn,
    _stable_f32,
    _unary_scalar,
    _with_absent_out_dtype,
)


# Triple-quoted kernel templates live at module level, not inside register(), because indenting one
# changes the kernel text, and a reference kernel's text feeds cache keys and goldens.
def _red_kernel(identity, accumulate, reduce, finalize):
    return f'''extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int rows, unsigned int cols, unsigned int axis, unsigned int outN
) {{
    __shared__ float sdata[256];
    unsigned int out_idx = blockIdx.x, tid = threadIdx.x;
    if (axis > 1 && out_idx > 0) return;
    if (out_idx >= outN) return;
    unsigned int count = axis > 1 ? rows * cols : axis == 0 ? rows : cols;
    float v = {identity};
    for (unsigned int j = tid; j < count; j += blockDim.x) {{
        float x = axis > 1 ? input[j] : axis == 0 ? input[j * cols + out_idx] : input[out_idx * cols + j];
        {accumulate}
    }}
    sdata[tid] = v; __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {{
        if (tid < s) {{ {reduce} }} __syncthreads();
    }}
    if (tid == 0) output[out_idx] = {finalize};
}}'''


def register(OPS, _BASE_PLANS, op):
    def _unary(cuda_expr):
        return (f'extern "C" __global__ void k(const float *in0, float *out0, unsigned int n) {{\n'
                f'    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
                f'    if (i < n) {{ float x = in0[i]; out0[i] = {cuda_expr}; }}\n'
                f'}}')

    _UNARY_SPECS = [
        ("relu", "(x < 0.0f ? 0.0f : x)", torch.ops.aten.relu.default, f32("x"), {}),
        ("gelu", "(x * 0.5f * (1.0f + erff(x * 0.7071067811865476f)))", torch.ops.aten.gelu.default, f32("x"), {}),
        ("silu", "(x / (1.0f + expf(-x)))", torch.ops.aten.silu.default, f32("x"), {}),
        ("sigmoid", "(1.0f / (1.0f + expf(-x)))", torch.ops.aten.sigmoid.default, f32("x"), {}),
        ("tanh", "tanhf(x)", torch.ops.aten.tanh.default, f32("x"), {"atol": 1e-6}),
        ("abs", "fabsf(x)", torch.ops.aten.abs.default, f32("x"), {}),
        ("neg", "(-x)", torch.ops.aten.neg.default, f32("x"), {}),
        ("exp", "expf(x)", torch.ops.aten.exp.default, f32("x"), {}),
        ("log", "logf(x)", torch.ops.aten.log.default, f32_pos("x"), {}),
        ("sqrt", "sqrtf(x)", torch.ops.aten.sqrt.default, f32_pos("x"), {"atol": 1e-6}),
        ("rsqrt", "rsqrtf(x)", torch.ops.aten.rsqrt.default, f32_pos("x"), {"atol": 1e-4}),
        ("sin", "sinf(x)", torch.ops.aten.sin.default, f32("x"), {}),
        ("cos", "cosf(x)", torch.ops.aten.cos.default, f32("x"), {}),
        ("ceil", "ceilf(x)", torch.ops.aten.ceil.default, f32("x"), {}),
        ("floor", "floorf(x)", torch.ops.aten.floor.default, f32("x"), {}),
        ("round", "nearbyintf(x)", torch.ops.aten.round.default, f32("x"), {}),
        ("trunc", "truncf(x)", torch.ops.aten.trunc.default, f32("x"), {}),
        ("sign", "((x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f))", torch.ops.aten.sign.default, f32("x"), {}),
        ("reciprocal", "(1.0f / x)", torch.ops.aten.reciprocal.default, f32("x", legal=finite()), {}),
        ("erf", "erff(x)", torch.ops.aten.erf.default, f32("x"), {}),
        ("exp2", "exp2f(x)", torch.ops.aten.exp2.default, f32("x"), {}),
        ("expm1", "expm1f(x)", torch.ops.aten.expm1.default, f32("x"), {}),
        ("log2", "log2f(x)", torch.ops.aten.log2.default, f32_pos("x"), {}),
        ("log10", "log10f(x)", torch.ops.aten.log10.default, f32_pos("x"), {}),
        ("log1p", "log1pf(x)", torch.ops.aten.log1p.default, f32("x", legal=finite(min=-0.999, max=16.0)), {}),
        ("tan", "tanf(x)", torch.ops.aten.tan.default, f32("x"), {"atol": 1e-4}),
        ("asin", "asinf(x)", torch.ops.aten.asin.default, f32_unit("x"), {}),
        ("acos", "acosf(x)", torch.ops.aten.acos.default, f32_unit("x"), {}),
        ("atan", "atanf(x)", torch.ops.aten.atan.default, f32("x"), {}),
        ("sinh", "sinhf(x)", torch.ops.aten.sinh.default, f32("x"), {"atol": 1e-4}),
        ("cosh", "coshf(x)", torch.ops.aten.cosh.default, f32("x"), {"atol": 1e-4}),
        ("asinh", "asinhf(x)", torch.ops.aten.asinh.default, f32("x"), {}),
        ("acosh", "acoshf(x)", torch.ops.aten.acosh.default, f32_pos("x"), {}),
        ("atanh", "atanhf(x)", torch.ops.aten.atanh.default, f32_unit("x"), {}),
        ("erfc", "erfcf(x)", torch.ops.aten.erfc.default, f32("x"), {}),
        ("frac", "(x - truncf(x))", torch.ops.aten.frac.default, f32("x"), {}),
        ("sgn", "((x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f))", torch.ops.aten.sgn.default, f32("x"), {}),
        ("relu6", "(x < 0.0f ? 0.0f : (x > 6.0f ? 6.0f : x))", lambda x: torch.ops.aten.hardtanh.default(x, 0.0, 6.0), f32("x"), {}),
        # hardswish/hardsigmoid mirror ATen's CUDA kernels EXACTLY: ATen computes
        # `min(max(x + 3, 0), 6) * one_sixth` where `one_sixth(1.0f / 6.0f)` is an
        # F32-ROUNDED constant widened to opmath_t — so torch's f64 output is
        # `… * 0.16666667163372039794921875`, ~2.98e-8 relative ABOVE true x/6
        # (e.g. f64 hardsigmoid(4.0) = 1.0000000298…, no final clamp). Dividing by
        # 6 matched within f32 budgets but trips the tightened f64 gate; the
        # literal below IS double(1.0f/6.0f) and is exact at BOTH precisions (the
        # f-suffixed parse round-trips to the same f32, and _to_f64 strips the
        # suffix without changing the digits). The ternary clamp keeps
        # std::min/std::max NaN semantics (NaN PROPAGATES — fminf/fmaxf would
        # absorb it, diverging from the aten reference at NaN inputs).
        ("hardswish", "(x * (x + 3.0f < 0.0f ? 0.0f : (x + 3.0f > 6.0f ? 6.0f : x + 3.0f)) * 0.16666667163372039794921875f)", torch.ops.aten.hardswish.default, f32("x"), {}),
        ("hardsigmoid", "((x + 3.0f < 0.0f ? 0.0f : (x + 3.0f > 6.0f ? 6.0f : x + 3.0f)) * 0.16666667163372039794921875f)", torch.ops.aten.hardsigmoid.default, f32("x"), {}),
        ("hardtanh", "(x < -1.0f ? -1.0f : (x > 1.0f ? 1.0f : x))", torch.ops.aten.hardtanh.default, f32("x"), {}),
        ("softplus", "((x > 20.0f) ? x : log1pf(expf(x)))", torch.ops.aten.softplus.default, f32("x"), {"atol": 1e-4}),
        ("mish", "(x * tanhf((x > 20.0f) ? x : log1pf(expf(x))))", torch.ops.aten.mish.default, f32("x"), {"atol": 1e-4}),
        ("elu", "((x > 0.0f) ? x : expm1f(x))", torch.ops.aten.elu.default, f32("x"), {}),
        ("leaky_relu", "((x > 0.0f) ? x : 0.01f * x)", lambda x: torch.ops.aten.leaky_relu.default(x, 0.01), f32("x"), {"atol": 1e-6}),
        ("log_sigmoid", "(x < 0.0f ? x - log1pf(expf(x)) : -log1pf(expf(-x)))", lambda x: torch.ops.aten.log_sigmoid_forward.default(x)[0], f32("x"), {}),
        ("logical_not", "((x == 0.0f) ? 1.0f : 0.0f)", lambda x: torch.ops.aten.logical_not.default(x).float(), f32("x"), {}),
        # ``bitwise_not`` on float is undefined in aten; the registry tests
        # the bool case (where ``bitwise_not`` == ``logical_not``). Cast to
        # bool inside the lambda so we exercise the actual op name rather
        # than aliasing it to logical_not. Pre-fix the lambda called
        # ``logical_not`` directly, so bitwise_not was effectively a
        # duplicate of the row above (BUG 9 in docs/BUGS_TORCH_GRAPH.md).
        ("bitwise_not", "((x == 0.0f) ? 1.0f : 0.0f)", lambda x: torch.ops.aten.bitwise_not.default(x.bool()).float(), f32("x"), {}),
        ("isnan", "(isnan(x) ? 1.0f : 0.0f)", lambda x: torch.ops.aten.isnan.default(x).float(), f32("x"), {}),
        ("isinf", "(isinf(x) ? 1.0f : 0.0f)", lambda x: torch.ops.aten.isinf.default(x).float(), f32("x"), {}),
        ("isfinite", "(isfinite(x) ? 1.0f : 0.0f)", lambda x: torch.isfinite(x).float(), f32("x"), {}),
        ("_to_copy", "x", torch.ops.aten._to_copy.default, f32("x"), {}),
    ]

    _UNARY_FINAL = {
        "round": {
            "kernel": load_kernel("base", "round"),
            "params": {"ROUND_DECIMALS": 0, "ROUND_HAS_DECIMALS": 0},
            "expected": lambda t, d: [torch.ops.aten.round.default(t.x)],
            "plan": launch("x", out(0), i32("ROUND_DECIMALS"), u32("ROUND_HAS_DECIMALS"), u32("n")),
            "semantic_variants": _overload_variants(
                lambda ov: (
                    (lambda t, d: [torch.ops.aten.round.decimals(t.x, decimals=int(d["ROUND_DECIMALS"]))])
                    if ov == "decimals" else (lambda t, d: [torch.ops.aten.round.default(t.x)])
                ),
                (
                    ("default", None, {"ROUND_DECIMALS": 0, "ROUND_HAS_DECIMALS": 0}, {"decimals": "absent"}),
                    ("decimals_positive", "decimals", {"ROUND_DECIMALS": 2, "ROUND_HAS_DECIMALS": 1}, {"decimals": "positive"}),
                    ("decimals_negative", "decimals", {"ROUND_DECIMALS": -1, "ROUND_HAS_DECIMALS": 1}, {"decimals": "negative"}),
                ),
            ),
        },
        "gelu": {
            "kernel": load_kernel("base", "gelu"),
            "params": {"GELU_APPROXIMATE": 0},
            "plan": launch("x", out(0), u32("GELU_APPROXIMATE"), u32("n")),
            "semantic_variants": _vspec(
                ("GELU_APPROXIMATE",),
                lambda mode: {"approximate": "tanh" if mode else "none"},
                (("approximate_none", 0), ("approximate_tanh", 1)),
                expected=lambda mode: (lambda t, d, n=("tanh" if mode else "none"): [
                    torch.ops.aten.gelu.default(t.x, approximate=n)]),
            ),
        },
        "_to_copy": {
            "semantic_variants": _vspec(
                (),
                lambda val: {"non_blocking": _tf(val)},
                (("non_blocking_false", False), ("non_blocking_true", True)),
                spec="forward_noop_flags",
                expected=lambda val: (lambda t, d, val=val: [
                    torch.ops.aten._to_copy.default(t.x, non_blocking=val)]),
            ),
        },
        "relu6": {"expected": (
            lambda t, d: [torch.ops.aten.relu6.default(t.x)]
        )},
    }

    for _name, _source, _expected, _keys, _cases in (
        ("softplus", load_kernel("base", "softplus"),
         lambda t, d: [torch.ops.aten.softplus.default(t.x, d["beta"], d["threshold"])],
         ("beta", "threshold"), (("default", 1.0, 20.0), ("low_beta_threshold", 0.5, 10.0))),
        ("elu", load_kernel("base", "elu"),
         lambda t, d: [torch.ops.aten.elu.default(t.x, d["alpha"], d["scale"], d["input_scale"])],
         ("alpha", "scale", "input_scale"), (("default", 1.0, 1.0, 1.0), ("scaled", 0.75, 1.25, 0.5))),
        ("leaky_relu", load_kernel("base", "leaky_relu"),
         lambda t, d: [torch.ops.aten.leaky_relu.default(t.x, d["negative_slope"])],
         ("negative_slope",), (("negative_slope_default", 0.01), ("negative_slope_large", 0.2))),
        ("hardtanh", load_kernel("base", "hardtanh"),
         lambda t, d: [torch.ops.aten.hardtanh.default(t.x, d["min_val"], d["max_val"])],
         ("min_val", "max_val"), (("default", -1.0, 1.0), ("asymmetric", -0.25, 2.0))),
    ):
        _UNARY_FINAL[_name] = {
            "kernel": _source,
            "params": dict(zip(_keys, _cases[0][1:])),
            "expected": _expected,
            "plan": launch("x", out(0), *(f32_scalar(key) for key in _keys), u32("n")),
            "semantic_variants": _vspec(
                _keys, dict.fromkeys(_keys, "parameterized_numeric_values"), _cases,
                expected=lambda *_: _expected,
            ),
        }

    for _name, _expr, _fn, _tensor, _kwargs in _UNARY_SPECS:
        _final = _UNARY_FINAL.get(_name, {})
        op(_name, tensors=[_tensor], **{
            "kernel": _final.get("kernel") or _unary(_expr),
            "expected": lambda t, d, _fn=_fn: [_fn(t.x)],
            **_kwargs, **_final,
        })

    def _binary(cuda_expr):
        return (f'extern "C" __global__ void k(const float *in0, const float *in1, float *out0, unsigned int n) {{\n'
                f'    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
                f'    if (i < n) {{ float a = in0[i], b = in1[i]; out0[i] = {cuda_expr}; }}\n'
                f'}}')

    def _f32_2d_like(spec):
        return f32(spec.name, ("d0", "d1"), legal=spec.legal, perf=spec.perf, stable=spec.stable)

    def _binary_broadcast(cuda_expr, *, c_type="float", out_type="float"):
        return _bcast_kernel(
            (f"const {c_type} *in0, const {c_type} *in1, {out_type} *out0,",
             "unsigned int am, unsigned int bm, unsigned int rows, unsigned int cols"),
            ("am", "bm"),
            f"{c_type} a = in0[ai], b = in1[bi];\nout0[i] = {cuda_expr};",
        )

    def _binary_paths(cuda_expr, *, c_type="float", out_type="float"):
        same_shape = _binary(cuda_expr) if c_type == "float" and out_type == "float" else (
            f'extern "C" __global__ void k(\n    const {c_type} *in0, const {c_type} *in1, {out_type} *out0, unsigned int n\n) {{\n'
            f'    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
            f'    if (i < n) {{ {c_type} a = in0[i], b = in1[i]; out0[i] = {cuda_expr}; }}\n}}'
        )
        return _broadcast_paths(same_shape, _binary_broadcast(cuda_expr, c_type=c_type, out_type=out_type),
                                same_params=("a", "b", out(0)))

    def _binary_named_paths(cuda_expr, input_names, context_keys):
        return _broadcast_paths(_binary(cuda_expr), _binary_broadcast(cuda_expr),
                                same_params=(*tuple(input_names), out(0)), context_keys=tuple(context_keys))

    def _binary_alpha_paths(cuda_expr):
        return _binary_param_paths("", cuda_expr, ("float alpha",), (f32_scalar("alpha"),),
                                   ("a", "b"), ("BCAST_A", "BCAST_B"))

    def _alpha_broadcast_variants(aten):
        alpha_variants = _vspec(
            "alpha", {"alpha": "parameterized_numeric_values"},
            (("alpha_default", 1.0), ("alpha_half", 0.5)),
            expected=lambda _: (lambda t, d, aten=aten: [aten(t.a, t.b, alpha=d["alpha"])]),
        )
        return lambda a, b: _variant_product(alpha_variants, _broadcast_variants(a, b))

    _BINARY_SPECS = [
        ("mul", "(a * b)", torch.ops.aten.mul.Tensor, f32("a"), f32("b"), {}),
        ("maximum", "(a != a || b != b ? (0.0f/0.0f) : (a > b ? a : b))", torch.ops.aten.maximum.default, f32("a"), f32("b"), {}),
        ("minimum", "(a != a || b != b ? (0.0f/0.0f) : (a < b ? a : b))", torch.ops.aten.minimum.default, f32("a"), f32("b"), {}),
        ("eq", "(a == b ? 1.0f : 0.0f)", lambda a, b: torch.ops.aten.eq.Tensor(a, b).float(), f32("a"), f32("b"), {}),
        ("ne", "(a != b ? 1.0f : 0.0f)", lambda a, b: torch.ops.aten.ne.Tensor(a, b).float(), f32("a"), f32("b"), {}),
        ("gt", "(a > b ? 1.0f : 0.0f)", lambda a, b: torch.ops.aten.gt.Tensor(a, b).float(), f32("a"), f32("b"), {}),
        ("lt", "(a < b ? 1.0f : 0.0f)", lambda a, b: torch.ops.aten.lt.Tensor(a, b).float(), f32("a"), f32("b"), {}),
    ]

    for _name, _expr, _fn, _a, _b, _kwargs in _BINARY_SPECS:
        op(_name, **_bcast_op((_f32_2d_like(_a), _f32_2d_like(_b)), _binary_paths(_expr)),
           expected=lambda t, d, _fn=_fn: [_fn(t.a, t.b)], **_kwargs)

    for _name, _expr, _aten in (
        ("add", "a + alpha * b", torch.ops.aten.add.Tensor),
        ("sub", "a - alpha * b", torch.ops.aten.sub.Tensor),
    ):
        _a2, _b2 = f32("a", ("d0", "d1")), f32("b", ("d0", "d1"))
        op(_name, **_bcast_op((_a2, _b2), _binary_alpha_paths(_expr), params={"alpha": 1.0},
                              variants=_alpha_broadcast_variants(_aten)(_a2, _b2)),
           expected=lambda t, d, _aten=_aten: [_aten(t.a, t.b, alpha=d["alpha"])])

    _DIV_SAME_SHAPE_KERNEL = _DIV_FLOOR_HELPER + load_kernel("base", "div_same_shape")

    _DIV_BROADCAST_KERNEL = _bcast_kernel(
        ("const float *a, const float *b, float *out,",
         "unsigned int mode, unsigned int am, unsigned int bm,",
         "unsigned int rows, unsigned int cols"),
        ("am", "bm"),
        "float lhs = a[ai], rhs = b[bi];\nfloat q = lhs / rhs;\n"
        "out[i] = mode == 1u ? truncf(q) : mode == 2u ? _aten_floor_div(lhs, rhs) : q;",
        prefix=_DIV_FLOOR_HELPER,
    )

    def _div_expected(overload):
        def _expected(t, d):
            mode = {0: None, 1: "trunc", 2: "floor"}[int(d["DIV_ROUNDING_MODE"])]
            if overload == "Scalar_mode":
                return [torch.ops.aten.div.Scalar_mode(t.x, d["scalar"], rounding_mode=mode)]
            return [torch.ops.aten.div.Tensor_mode(t.a, t.b, rounding_mode=mode)]
        return _expected

    def _div_rounding_variants(overload):
        return _overload_variants(
            lambda ov: _div_expected(ov),
            tuple((f"rounding_{tag}", overload, {"DIV_ROUNDING_MODE": mode}, {"rounding_mode": state})
                  for tag, mode, state in (("none", 0, "none"), ("trunc", 1, "trunc"), ("floor", 2, "floor"))),
        )

    _div_a, _div_b = f32("a", ("d0", "d1")), f32_pos("b", ("d0", "d1"))

    op("div", **_bcast_op(
           (_div_a, _div_b),
           _broadcast_paths(_DIV_SAME_SHAPE_KERNEL, _DIV_BROADCAST_KERNEL,
                            same_params=("a", "b", out(0), u32("DIV_ROUNDING_MODE"))),
           params={"DIV_ROUNDING_MODE": 0},
           variants=_variant_product(_div_rounding_variants("Tensor_mode"), _broadcast_variants(_div_a, _div_b))),
       expected=lambda t, d: [torch.ops.aten.div.Tensor(t.a, t.b)])

    _MM_VARIANTS = _with_absent_out_dtype(({"tag": "default_overload", "specialization": "same_kernel_fixture"},))

    op("mm", kernel=load_kernel("base", "mm"),
       dims={
           "M": dim(64, perf_multiple_of(256), min=1, perf_min=1024, perf_max=16384),
           "K": dim(64, perf_multiple_of(256), min=1, perf_min=1024, perf_max=16384),
           "N": dim(64, perf_multiple_of(256), min=1, perf_min=1024, perf_max=16384),
       },
       tensors=[_stable_f32("A", ("M", "K")), _stable_f32("B", ("K", "N"))],
       outputs=[f32_out("C", ("M", "N"))],
       expected=lambda t, d: [torch.ops.aten.mm.default(t.A, t.B)],
       atol=1e-2, rtol=1e-2, fuzz_atol=8192.0, fuzz_rtol=5e-2,
       plan=launch("A", "B", out("C"), u32("M"), u32("K"), u32("N"), threads=["N", "M"], block=[16, 16]),
       semantic_variants=_MM_VARIANTS + _out_dtype_float32_variants(
           _MM_VARIANTS, lambda t, d: [torch.ops.aten.mm.dtype(t.A, t.B, torch.float32)]))

    def _axis2d_context_value(axis):
        return 1 if int(axis) < 0 else int(axis)

    op("sum", kernel=load_kernel("base", "sum"),
       dims={"d0": 32, "d1": 64},
       params={"SUM_AXIS": 1, "SUM_KEEPDIM": 0},
       derived={"out_max": "d0 + d1"},
       tensors=[_stable_f32("x", ("d0", "d1"))],
       outputs=[f32_out("out0", "out_max")],
       expected=lambda t, d: [torch.ops.aten.sum.dim_IntList(t.x, [-1]).flatten()],
       atol=1e-2, rtol=1e-2, fuzz_rtol=1e-2,
       plan=_BASE_PLANS.plan("sum"),
       semantic_variants=_axis_variants(
           "SUM_AXIS",
           lambda ax, kd: (lambda t, d, ax=ax, kd=kd: [torch.ops.aten.sum.dim_IntList(t.x, [ax], kd).flatten()]),
           context_bool="SUM_KEEPDIM",
       ) + ({
           "tag": "default_reduce_all",
           "context": {"SUM_AXIS": 2, "SUM_KEEPDIM": 0},
           "aten_overload": "default",
           "argument_variants": {"dim": "absent", "keepdim": "absent"},
           "expected_fn": lambda t, d: [torch.ops.aten.sum.default(t.x).flatten()],
           "specialization": "runtime_flags",
       },))

    op("linalg_vector_norm", kernel=load_kernel("base", "linalg_vector_norm"),
       dims={"B": 8, "M": 32, "N": 128},
       params={"ord": 2.0},
       tensors=[_stable_f32("x", ("B", "M", "N"))],
       outputs=[f32_out("out0", ("B", 1, 1))],
       expected=lambda t, d: [torch.ops.aten.linalg_vector_norm.default(t.x, d["ord"], [-2, -1], True)],
       atol=1e-2, rtol=1e-2, fuzz_rtol=1e-2,
       plan=launch("x", out(0), f32_scalar("ord"), u32("B"), u32("M"), u32("N"), grid=["B"]),
       semantic_variants=_vspec(
           "ord",
           lambda _o, dim_state, kd, _da: {"dim": dim_state, "keepdim": _tf(kd), "ord": "parameterized_numeric_values"},
           [(f"dim_{tag}_keepdim_{_tf(kd)}_ord_{ot}", ov, ds, kd, da)
            for tag, ds, da in (("1_2", "all_valid_axes", [1, 2]), ("neg2_neg1", "negative_axis_aliases", [-2, -1]))
            for kd in (False, True) for ot, ov in (("1", 1.0), ("2", 2.0), ("3", 3.0))],
           spec="same_kernel_fixture",
           expected=lambda _o, _ds, kd, da: (
               lambda t, d, da=da, kd=kd: [torch.ops.aten.linalg_vector_norm.default(t.x, d["ord"], da, kd).flatten()]),
       ))

    _MORE_BINARY_SPECS = [
        ("atan2", "atan2f(a, b)", torch.ops.aten.atan2.default, f32("a"), f32("b"), {}),
        ("fmod", "fmodf(a, b)", torch.ops.aten.fmod.Tensor, f32("a"), f32_pos("b"), {}),
        ("hypot", "hypotf(a, b)", torch.ops.aten.hypot.default, f32("a"), f32("b"), {}),
        ("ge", "(a >= b ? 1.0f : 0.0f)", lambda a, b: torch.ops.aten.ge.Tensor(a, b).float(), f32("a"), f32("b"), {}),
        ("le", "(a <= b ? 1.0f : 0.0f)", lambda a, b: torch.ops.aten.le.Tensor(a, b).float(), f32("a"), f32("b"), {}),
        ("logical_and", "((a != 0.0f && b != 0.0f) ? 1.0f : 0.0f)", lambda a, b: torch.ops.aten.logical_and.default(a, b).float(), f32("a"), f32("b"), {}),
        ("logical_or", "((a != 0.0f || b != 0.0f) ? 1.0f : 0.0f)", lambda a, b: torch.ops.aten.logical_or.default(a, b).float(), f32("a"), f32("b"), {}),
        ("logical_xor", "(((a != 0.0f) != (b != 0.0f)) ? 1.0f : 0.0f)", lambda a, b: torch.ops.aten.logical_xor.default(a, b).float(), f32("a"), f32("b"), {}),
    ]

    for _name, _expr, _fn, _a, _b, _kwargs in _MORE_BINARY_SPECS:
        op(_name, **_bcast_op((_f32_2d_like(_a), _f32_2d_like(_b)), _binary_paths(_expr)),
           expected=lambda t, d, _fn=_fn: [_fn(t.a, t.b)], **_kwargs)

    _POW_BROADCAST_KERNEL = _bcast_kernel(
        ("const float *a, const float *b, float *out,",
         "float base_scalar, unsigned int base_is_scalar,",
         "unsigned int am, unsigned int bm, unsigned int rows, unsigned int cols"),
        ("am", "bm"),
        "float base = base_is_scalar ? base_scalar : a[ai];\nout[i] = powf(base, b[bi]);",
    )

    _pow_a, _pow_b = f32_pos("a", ("d0", "d1")), f32_pos("b", ("d0", "d1"))

    _POW_TENSOR_VARIANTS = _tag_variants(
        _broadcast_variants(_pow_a, _pow_b, arg_names=("self", "exponent")),
        context={"POW_BASE_IS_SCALAR": 0},
        expected_fn=lambda t, d: [torch.ops.aten.pow.Tensor_Tensor(t.a, t.b)],
    )

    op("pow", **_bcast_op(
           (_pow_a, _pow_b),
           _broadcast_paths(load_kernel("base", "pow_same_shape"), _POW_BROADCAST_KERNEL,
                            same_params=("a", "b", out(0), f32_scalar("POW_BASE_SCALAR"), u32("POW_BASE_IS_SCALAR"))),
           params={"POW_BASE_SCALAR": 2.0, "POW_BASE_IS_SCALAR": 0},
           variants=_POW_TENSOR_VARIANTS + ({
               "tag": "scalar_base",
               "context": {"POW_BASE_SCALAR": 2.0, "POW_BASE_IS_SCALAR": 1, "BCAST_A": 0, "BCAST_B": 0},
               "aten_overload": "Scalar",
               "argument_variants": {"self": "scalar", "exponent": "same_shape"},
               "expected_fn": lambda t, d: [torch.ops.aten.pow.Scalar(d["POW_BASE_SCALAR"], t.b)],
               "specialization": "runtime_flags",
           },)),
       expected=lambda t, d: [torch.ops.aten.pow.Tensor_Tensor(t.a, t.b)],
       atol=1e-4)

    _COPYSIGN_BROADCAST_KERNEL = _bcast_kernel(
        ("const float *a, const float *b, float *out,",
         "float other_scalar, unsigned int other_is_scalar,",
         "unsigned int am, unsigned int bm, unsigned int rows, unsigned int cols"),
        ("am", "bm"),
        "float rhs = other_is_scalar ? other_scalar : b[bi];\nout[i] = copysignf(a[ai], rhs);",
    )

    _copysign_a, _copysign_b = f32("a", ("d0", "d1")), f32("b", ("d0", "d1"))

    _COPYSIGN_TENSOR_VARIANTS = _tag_variants(
        _broadcast_variants(_copysign_a, _copysign_b),
        overload="Tensor", context={"COPYSIGN_OTHER_IS_SCALAR": 0},
        expected_fn=lambda t, d: [torch.ops.aten.copysign.Tensor(t.a, t.b)],
    )

    op("copysign", **_bcast_op(
           (_copysign_a, _copysign_b),
           _broadcast_paths(load_kernel("base", "copysign_same_shape"), _COPYSIGN_BROADCAST_KERNEL,
                            same_params=("a", "b", out(0), f32_scalar("COPYSIGN_OTHER_SCALAR"), u32("COPYSIGN_OTHER_IS_SCALAR"))),
           params={"COPYSIGN_OTHER_SCALAR": -1.0, "COPYSIGN_OTHER_IS_SCALAR": 0},
           variants=_COPYSIGN_TENSOR_VARIANTS + _vspec(
               lambda val, ov: {"COPYSIGN_OTHER_SCALAR": val, "COPYSIGN_OTHER_IS_SCALAR": int(ov == "Scalar"),
                                "BCAST_A": 0, "BCAST_B": 0},
               lambda _v, _o: {"self": "same_shape", "other": "parameterized_numeric_values"},
               (("scalar_other_negative", -1.0, "Scalar"), ("scalar_other_positive", 1.0, "Scalar")),
               overload=lambda _v, ov: ov,
               expected=lambda _v, _o: (lambda t, d: [torch.ops.aten.copysign.Scalar(t.a, d["COPYSIGN_OTHER_SCALAR"])]),
           )),
       expected=lambda t, d: [torch.ops.aten.copysign.Tensor(t.a, t.b)])

    _SCALAR_ALPHA_KERNELS = {
        "add_scalar": load_kernel("base", "add_scalar"),
        "sub_scalar": load_kernel("base", "sub_scalar"),
    }

    _SCALAR_FINAL = {
        name: {
            "kernel": _SCALAR_ALPHA_KERNELS[name],
            "params": {"scalar": 2.0, "alpha": 1.0},
            "expected": lambda t, d, _aten=_aten: [_aten(t.x, d["scalar"], alpha=d["alpha"])],
            "plan": launch("x", out(0), f32_scalar("scalar"), f32_scalar("alpha"), u32("n")),
            "semantic_variants": _variant_product(
                _context_arg_variants("alpha", "alpha", (("default", 1.0), ("half", 0.5))),
                _context_arg_variants("scalar", "other", (("default", 2.0), ("small", 0.5))),
            ),
        }
        for name, _aten in (("add_scalar", torch.ops.aten.add.Scalar), ("sub_scalar", torch.ops.aten.sub.Scalar))
    }

    _DIV_SCALAR_KERNEL = _DIV_FLOOR_HELPER + load_kernel("base", "div_scalar")

    _SCALAR_FINAL["div_scalar"] = {
        "kernel": _DIV_SCALAR_KERNEL,
        "params": {"scalar": 2.0, "DIV_ROUNDING_MODE": 0},
        "expected": _div_expected("Scalar_mode"),
        "plan": launch("x", out(0), f32_scalar("scalar"), u32("DIV_ROUNDING_MODE"), u32("n")),
        "semantic_variants": _variant_product(
            _context_arg_variants("scalar", "other", (("default", 2.0), ("alternate", 0.5))),
            _div_rounding_variants("Scalar_mode"),
        ),
    }

    _SCALAR_SPECS = [
        ("add_scalar", "(x + s)", 2.0, lambda x, s: torch.ops.aten.add.Scalar(x, s), {}),
        ("sub_scalar", "(x - s)", 2.0, lambda x, s: torch.ops.aten.sub.Scalar(x, s), {}),
        ("mul_scalar", "(x * s)", 2.0, lambda x, s: torch.ops.aten.mul.Scalar(x, s), {}),
        ("div_scalar", "(x / s)", 2.0, lambda x, s: torch.ops.aten.div.Scalar(x, s), {}),
        ("eq_scalar", "(x == s ? 1.0f : 0.0f)", 0.0, lambda x, s: torch.ops.aten.eq.Scalar(x, s).float(), {}),
        ("gt_scalar", "(x > s ? 1.0f : 0.0f)", 0.0, lambda x, s: torch.ops.aten.gt.Scalar(x, s).float(), {}),
    ]

    for _name, _expr, _value, _fn, _kwargs in _SCALAR_SPECS:
        _final = _SCALAR_FINAL.get(_name, {})
        op(_name, tensors=["x"], **{
            "kernel": _final.get("kernel") or _unary_scalar(_expr),
            "params": {"scalar": _value},
            "expected": lambda t, d, _fn=_fn: [_fn(t.x, d["scalar"])],
            "plan": launch("x", out(0), f32_scalar("scalar"), u32("n")),
            "semantic_variants": _context_arg_variants("scalar", "other", (("default", _value), ("alternate", 0.5))),
            **_kwargs, **_final,
        })

    _RSUB_BROADCAST_KERNEL = _bcast_kernel(
        ("const float *self, const float *other, float *out,",
         "float scalar, float alpha, unsigned int other_is_scalar,",
         "unsigned int am, unsigned int bm, unsigned int rows, unsigned int cols"),
        ("am", "bm"),
        "float rhs = other_is_scalar ? scalar : other[bi];\nout[i] = rhs - alpha * self[ai];",
    )

    _rsub_x, _rsub_other = f32("x", ("d0", "d1")), f32("other", ("d0", "d1"))

    _RSUB_ALPHA_VARIANTS = _context_arg_variants("alpha", "alpha", (("default", 1.0), ("half", 0.5)))

    _RSUB_TENSOR_VARIANTS = _tag_variants(
        _variant_product(_RSUB_ALPHA_VARIANTS, _broadcast_variants(_rsub_x, _rsub_other)),
        context={"RSUB_OTHER_IS_SCALAR": 0}, overload="Tensor",
        expected_fn=lambda t, d: [torch.ops.aten.rsub.Tensor(t.x, t.other, alpha=d["alpha"])],
    )

    _RSUB_SCALAR_VARIANTS = _vspec(
        ("scalar", "alpha", "RSUB_OTHER_IS_SCALAR", "BCAST_A", "BCAST_B"),
        {"other": "parameterized_numeric_values", "alpha": "parameterized_numeric_values"},
        [(f"scalar_{st}_alpha_{at}", s, a, 1, 0, 0)
         for st, s in (("default", 1.0), ("small", 0.5)) for at, a in (("default", 1.0), ("half", 0.5))],
        overload="Scalar",
        expected=lambda *_: (lambda t, d: [torch.ops.aten.rsub.Scalar(t.x, d["scalar"], alpha=d["alpha"])]),
    )

    op("rsub", **_bcast_op(
           (_rsub_x, _rsub_other),
           _broadcast_paths(load_kernel("base", "rsub_same_shape"), _RSUB_BROADCAST_KERNEL,
                            same_params=("x", "other", out(0), f32_scalar("scalar"), f32_scalar("alpha"), u32("RSUB_OTHER_IS_SCALAR"))),
           params={"scalar": 1.0, "alpha": 1.0, "RSUB_OTHER_IS_SCALAR": 1},
           variants=_RSUB_TENSOR_VARIANTS + _RSUB_SCALAR_VARIANTS),
       expected=lambda t, d: [torch.ops.aten.rsub.Scalar(t.x, d["scalar"], alpha=d["alpha"])])

    _CLAMP_MIN_BROADCAST_KERNEL = _bcast_kernel(
        ("const float *input, const float *min_tensor, float *output,",
         "float min_scalar, unsigned int min_is_tensor,",
         "unsigned int xm, unsigned int mm, unsigned int rows, unsigned int cols"),
        ("xm", "mm"),
        "float mn = min_is_tensor ? min_tensor[mi] : min_scalar;\nfloat x = input[xi];\noutput[i] = x < mn ? mn : x;",
        idx_vars=("xi", "mi"),
    )

    _clamp_min_x = f32("x", ("d0", "d1"))

    _clamp_min_bound = f32("min_tensor", ("d0", "d1"), legal=bounded(0.5, 2.0))

    _CLAMP_MIN_TENSOR_VARIANTS = _tag_variants(
        _broadcast_variants(_clamp_min_x, _clamp_min_bound, arg_names=("self", "min"),
                            context_keys=("CLAMP_MIN_X_BCAST", "CLAMP_MIN_BOUND_BCAST")),
        overload="Tensor", context={"CLAMP_MIN_IS_TENSOR": 1},
        expected_fn=lambda t, d: [torch.ops.aten.clamp_min.Tensor(t.x, t.min_tensor)],
    )

    _CLAMP_MIN_SCALAR_VARIANTS = _vspec(
        ("scalar", "CLAMP_MIN_IS_TENSOR", "CLAMP_MIN_X_BCAST", "CLAMP_MIN_BOUND_BCAST"),
        {"self": "same_shape", "min": "parameterized_numeric_values"},
        (("scalar_default", 1e-10, 0, 0, 0), ("scalar_alternate", 0.5, 0, 0, 0)),
        expected=lambda *_: (lambda t, d: [torch.ops.aten.clamp_min.default(t.x, d["scalar"])]),
    )

    op("clamp_min", **_bcast_op(
           (_clamp_min_x, _clamp_min_bound),
           _broadcast_paths(load_kernel("base", "clamp_min"), _CLAMP_MIN_BROADCAST_KERNEL,
                            same_params=("x", "min_tensor", out(0), f32_scalar("scalar"), u32("CLAMP_MIN_IS_TENSOR")),
                            context_keys=("CLAMP_MIN_X_BCAST", "CLAMP_MIN_BOUND_BCAST")),
           context_keys=("CLAMP_MIN_X_BCAST", "CLAMP_MIN_BOUND_BCAST"),
           params={"scalar": 1e-10, "CLAMP_MIN_IS_TENSOR": 0},
           variants=_CLAMP_MIN_SCALAR_VARIANTS + _CLAMP_MIN_TENSOR_VARIANTS),
       expected=lambda t, d: [torch.ops.aten.clamp_min.default(t.x, d["scalar"])])

    _threshold_bwd_grad, _threshold_bwd_self = f32("grad", ("d0", "d1")), f32("self", ("d0", "d1"))

    op("threshold_backward", **_bcast_op(
           (_threshold_bwd_grad, _threshold_bwd_self),
           _binary_param_paths("", "(b > threshold || b != b ? a : 0.0f)", ("float threshold",),
                               (f32_scalar("threshold"),), ("grad", "self"),
                               ("THRESHOLD_BWD_GRAD_BCAST", "THRESHOLD_BWD_SELF_BCAST")),
           context_keys=("THRESHOLD_BWD_GRAD_BCAST", "THRESHOLD_BWD_SELF_BCAST"),
           arg_names=("grad_output", "self"), params={"threshold": 0.0},
           extra_variants=_context_arg_variants("threshold", "threshold", (("zero", 0.0), ("positive", 0.5)))),
       expected=lambda t, d: [torch.ops.aten.threshold_backward.default(t.grad, t.self, d["threshold"])])

    _gelu_bwd_grad, _gelu_bwd_self = f32("grad", ("d0", "d1")), f32("self", ("d0", "d1"))

    op("gelu_backward", **_bcast_op(
           (_gelu_bwd_grad, _gelu_bwd_self),
           _binary_param_paths(load_kernel("base", "gelu_bwd_prefix"), "a * _gelu_grad(b, GELU_BWD_APPROXIMATE)",
                               ("unsigned int GELU_BWD_APPROXIMATE",), (u32("GELU_BWD_APPROXIMATE"),),
                               ("grad", "self"), ("GELU_BWD_GRAD_BCAST", "GELU_BWD_SELF_BCAST")),
           context_keys=("GELU_BWD_GRAD_BCAST", "GELU_BWD_SELF_BCAST"),
           arg_names=("grad_output", "self"), params={"GELU_BWD_APPROXIMATE": 0},
           extra_variants=_vspec(
               "GELU_BWD_APPROXIMATE",
               lambda mode: {"approximate": "tanh" if mode else "none"},
               (("approximate_none", 0), ("approximate_tanh", 1)),
               expected=lambda mode: (lambda t, d, n=("tanh" if mode else "none"): [
                   torch.ops.aten.gelu_backward.default(t.grad, t.self, approximate=n)]),
           )),
       expected=lambda t, d: [torch.ops.aten.gelu_backward.default(t.grad, t.self)],
       atol=1e-4)

    _silu_bwd_grad, _silu_bwd_self = f32("grad", ("d0", "d1")), f32("self", ("d0", "d1"))

    op("silu_backward", **_bcast_op(
           (_silu_bwd_grad, _silu_bwd_self),
           _binary_named_paths(
               "(a * (1.0f / (1.0f + expf(-b))) * (1.0f + b * (1.0f - 1.0f / (1.0f + expf(-b)))))",
               ("grad", "self"), ("SILU_BWD_GRAD_BCAST", "SILU_BWD_SELF_BCAST")),
           context_keys=("SILU_BWD_GRAD_BCAST", "SILU_BWD_SELF_BCAST"),
           arg_names=("grad_output", "self")),
       expected=lambda t, d: [torch.ops.aten.silu_backward.default(t.grad, t.self)],
       atol=1e-4)

    _sigmoid_bwd_grad = f32("grad", ("d0", "d1"))

    _sigmoid_bwd_output = f32("output", ("d0", "d1"), legal=bounded(0.0, 1.0))

    op("sigmoid_backward", **_bcast_op(
           (_sigmoid_bwd_grad, _sigmoid_bwd_output),
           _binary_named_paths("(a * b * (1.0f - b))", ("grad", "output"),
                               ("SIGMOID_BWD_GRAD_BCAST", "SIGMOID_BWD_OUTPUT_BCAST")),
           context_keys=("SIGMOID_BWD_GRAD_BCAST", "SIGMOID_BWD_OUTPUT_BCAST"),
           arg_names=("grad_output", "output")),
       expected=lambda t, d: [torch.ops.aten.sigmoid_backward.default(t.grad, t.output)])

    _tanh_bwd_grad, _tanh_bwd_output = f32("grad", ("d0", "d1")), f32("output", ("d0", "d1"))

    op("tanh_backward", **_bcast_op(
           (_tanh_bwd_grad, _tanh_bwd_output),
           _binary_named_paths("(a * (1.0f - b * b))", ("grad", "output"),
                               ("TANH_BWD_GRAD_BCAST", "TANH_BWD_OUTPUT_BCAST")),
           context_keys=("TANH_BWD_GRAD_BCAST", "TANH_BWD_OUTPUT_BCAST"),
           arg_names=("grad_output", "output")),
       expected=lambda t, d: [torch.ops.aten.tanh_backward.default(t.grad, t.output)])

    _REMAINDER_BROADCAST_KERNEL = _bcast_kernel(
        ("const float *in0, const float *in1, float *out0,",
         "float lhs_scalar, unsigned int lhs_is_scalar,",
         "unsigned int am, unsigned int bm, unsigned int rows, unsigned int cols"),
        ("am", "bm"),
        "float a = lhs_is_scalar ? lhs_scalar : in0[ai];\nfloat b = in1[bi];\n"
        "float r = fmodf(a, b);\nif (r != 0.0f && ((r < 0.0f) != (b < 0.0f))) r += b;\nout0[i] = r;",
    )

    _remainder_a, _remainder_b = f32("a", ("d0", "d1")), f32_pos("b", ("d0", "d1"))

    _REMAINDER_TENSOR_VARIANTS = _tag_variants(
        _broadcast_variants(_remainder_a, _remainder_b),
        context={"REMAINDER_LHS_IS_SCALAR": 0},
        expected_fn=lambda t, d: [torch.ops.aten.remainder.Tensor(t.a, t.b)],
    )

    op("remainder", **_bcast_op(
           (_remainder_a, _remainder_b),
           _broadcast_paths(load_kernel("base", "remainder_same_shape"), _REMAINDER_BROADCAST_KERNEL,
                            same_params=("a", "b", out(0), f32_scalar("REMAINDER_LHS_SCALAR"), u32("REMAINDER_LHS_IS_SCALAR"))),
           params={"REMAINDER_LHS_SCALAR": 5.0, "REMAINDER_LHS_IS_SCALAR": 0},
           variants=_REMAINDER_TENSOR_VARIANTS + ({
               "tag": "scalar_lhs",
               "context": {"REMAINDER_LHS_SCALAR": 5.0, "REMAINDER_LHS_IS_SCALAR": 1, "BCAST_A": 0, "BCAST_B": 0},
               "aten_overload": "Scalar_Tensor",
               "argument_variants": {"self": "scalar", "other": "same_shape"},
               "expected_fn": lambda t, d: [torch.ops.aten.remainder.Scalar_Tensor(d["REMAINDER_LHS_SCALAR"], t.b)],
               "specialization": "runtime_flags",
           },)),
       expected=lambda t, d: [torch.ops.aten.remainder.Tensor(t.a, t.b)],
       atol=1e-4)

    _REDUCTION_SPECS = [
        ("mean", _red_kernel("0.0f", "v += x;", "sdata[tid] += sdata[tid+s];", "sdata[0] / (float)count"),
         lambda x: torch.ops.aten.mean.dim(x, [-1]), _stable_f32("x", ("d0", "d1")),
         {"atol": 1e-3, "rtol": 1e-2, "fuzz_rtol": 1e-2},
         lambda ax, kd: (lambda t, d, ax=ax, kd=kd: [torch.ops.aten.mean.dim(t.x, [ax], kd).flatten()]),
         lambda t, d: [torch.ops.aten.mean.default(t.x).flatten()]),
        ("amax", _red_kernel("__int_as_float(0xff800000)", "{ float r = x; v = (r != r) ? r : (r > v ? r : v); }", "{ float r = sdata[tid+s]; sdata[tid] = (r != r) ? r : (r > sdata[tid] ? r : sdata[tid]); }", "sdata[0]"),
         lambda x: torch.ops.aten.amax.default(x, [-1]), f32("x", ("d0", "d1")), {},
         lambda ax, kd: (lambda t, d, ax=ax, kd=kd: [torch.ops.aten.amax.default(t.x, [ax], kd).flatten()]), None),
        ("amin", _red_kernel("__int_as_float(0x7f800000)", "{ float r = x; v = (r != r) ? r : (r < v ? r : v); }", "{ float r = sdata[tid+s]; sdata[tid] = (r != r) ? r : (r < sdata[tid] ? r : (sdata[tid])); }", "sdata[0]"),
         lambda x: torch.ops.aten.amin.default(x, [-1]), f32("x", ("d0", "d1")), {},
         lambda ax, kd: (lambda t, d, ax=ax, kd=kd: [torch.ops.aten.amin.default(t.x, [ax], kd).flatten()]), None),
        ("prod", _red_kernel("1.0f", "v *= x;", "sdata[tid] *= sdata[tid+s];", "sdata[0]"),
         lambda x: torch.ops.aten.prod.dim_int(x, -1), f32_pos("x", ("d0", "d1")), {"dims": {"d0": 8, "d1": 16}, "atol": 1e-2},
         lambda ax, kd: (lambda t, d, ax=ax, kd=kd: [torch.ops.aten.prod.dim_int(t.x, ax, kd).flatten()]),
         lambda t, d: [torch.ops.aten.prod.default(t.x).flatten()]),
    ]

    for _name, _kernel, _fn, _tensor, _kwargs, _dim_exp, _all_exp in _REDUCTION_SPECS:
        _variants = _axis_variants("RED_AXIS", _dim_exp, context_bool="RED_KEEPDIM")
        if _all_exp is not None:
            _variants += ({
                "tag": "default_reduce_all",
                "context": {"RED_AXIS": 2, "RED_KEEPDIM": 0},
                "aten_overload": "default",
                "argument_variants": {"dim": "absent", "keepdim": "absent"},
                "expected_fn": _all_exp,
                "specialization": "runtime_flags",
            },)
        op(_name, kernel=_kernel,
           dims=_kwargs.pop("dims", {"d0": 32, "d1": 64}),
           params={"RED_AXIS": 1, "RED_KEEPDIM": 0},
           derived={"outN": "d1 if RED_AXIS == 0 else d0"},
           tensors=[_tensor], outputs=[f32_out("out0", "d0")],
           expected=lambda t, d, _fn=_fn: [_fn(t.x)],
           plan=launch("x", out(0), u32("d0"), u32("d1"), u32("RED_AXIS"), u32("outN"), grid=["outN"]),
           **_kwargs, output_fn=lambda d: ["float32;n=outN"], semantic_variants=_variants)

    for _name, _fn in [
        ("clone", torch.ops.aten.clone.default),
        ("contiguous", lambda x: x.contiguous()),
    ]:
        op(_name, kernel=_IDENTITY_COPY_KERNEL, tensors=["x"],
           expected=lambda t, d, _fn=_fn: [_fn(t.x)])

    op("copy", kernel=load_kernel("base", "copy"), tensors=["self_arg", "src"],
       expected=lambda t, d: [torch.ops.aten.copy.default(t.self_arg, t.src)],
       plan=launch("self_arg", "src", out(0), u32("n")),
       semantic_variants=_vspec(
           (), lambda v: {"non_blocking": _tf(v)},
           (("non_blocking_false", False), ("non_blocking_true", True)),
           spec="forward_noop_flags",
           expected=lambda v: (lambda t, d, v=v: [torch.ops.aten.copy.default(t.self_arg, t.src, v)]),
       ))

    op("fill", kernel=_FILL_INPUT_SHAPE_KERNEL,
       params={"value": 3.14}, tensors=["x"],
       expected=lambda t, d: [torch.ops.aten.fill.Scalar(t.x, d["value"])],
       plan=launch("x", out(0), f32_scalar("value"), u32("n")),
       semantic_variants=_context_arg_variants("value", "value", (("pi", 3.14), ("negative", -2.0))) + ({
           "tag": "value_tensor", "aten_overload": "Tensor", "context": {"value": 4.0},
           "argument_variants": {"value": "tensor_0d"},
           "expected_fn": (lambda t, d: [torch.ops.aten.fill.Tensor(
               t.x, torch.tensor(float(d["value"]), device=t.x.device))]),
           "specialization": "same_kernel_fixture",
       },))

    def _layout_variants(name):
        packet = getattr(torch.ops.aten, name).default
        if name == "unsqueeze":
            return _axis_variants("UNSQUEEZE_AXIS", lambda ax: _layout_expected(packet, ax),
                                  spec="metadata_only_layout", keep_context=False)
        arg_name = "size" if name == "view" else "shape"
        return _vspec(
            (), {arg_name: "representative_legal_values"},
            (("flat", lambda d: [d["n"]]), ("rank2", lambda d: [1, d["n"]]), ("infer", lambda d: [-1])),
            spec="shape_family", expected=lambda size_fn: _layout_expected(packet, size_fn),
        )

    for _name, _fn in [
        ("view", lambda x: torch.ops.aten.view.default(x, [x.numel()]).contiguous()),
        ("reshape", lambda x: torch.ops.aten.reshape.default(x, [x.numel()]).contiguous()),
        ("unsqueeze", lambda x: torch.ops.aten.unsqueeze.default(x, 0).contiguous().flatten()),
    ]:
        op(_name, kernel=_IDENTITY_COPY_KERNEL, tensors=["x"],
           expected=lambda t, d, _fn=_fn: [_fn(t.x)],
           semantic_variants=_layout_variants(_name))

    op("view_dtype", kernel=load_kernel("base", "view_dtype_i32"),
       tensors=["x"], outputs=[i32_out("out0", "n")],
       expected=lambda t, d: [torch.ops.aten.view.dtype(t.x, torch.int32).contiguous().flatten()],
       plan=launch("x", out(0), u32("n")),
       semantic_variants=({
           "tag": "float32_storage_as_int32", "aten_overload": "dtype",
           "argument_variants": {"dtype": "int32_same_itemsize"}, "specialization": "metadata_only_layout",
       },))

    _squeeze_dim1_inputs = lambda d, seed: [_small_cuda_randn((d["n"], 1), seed, offset=811)]

    _squeeze_all_inputs = lambda d, seed: [_small_cuda_randn((1, d["n"], 1), seed, offset=823)]

    op("squeeze", kernel=_IDENTITY_COPY_KERNEL,
       tensors=[f32("x", (1, "n"))], outputs=[f32_out("out0", "n")],
       expected=lambda t, d: [torch.ops.aten.squeeze.dim(t.x, 0).contiguous()],
       plan=launch("x", out(0), u32("n"), threads="n"),
       semantic_variants=_axis_variants(
           "SQUEEZE_AXIS",
           lambda ax: (lambda t, d, ax=ax: [torch.ops.aten.squeeze.dim(t.x, ax).contiguous()]),
           inputs_by_axis=lambda ax: _squeeze_dim1_inputs if ax != 0 else None,
           spec="shape_family+metadata_only_layout", keep_context=False,
       ) + _vspec(
           (), lambda ov, arg, _: {"dim": arg},
           (
               ("all_singletons_default", "default", "absent",
                lambda t, d: [torch.ops.aten.squeeze.default(t.x).contiguous().flatten()]),
               ("dims_0_2", "dims", "multiple_axes",
                lambda t, d: [torch.ops.aten.squeeze.dims(t.x, [0, 2]).contiguous().flatten()]),
           ),
           spec="shape_family", overload=lambda ov, *_: ov,
           inputs=lambda *_: _squeeze_all_inputs, expected=lambda ov, arg, fn: fn,
       ))

    op("flatten", kernel=_IDENTITY_COPY_KERNEL,
       dims={"d0": 32, "d1": 256}, tensors=[f32("x", ("d0", "d1"))], outputs=[f32_out("out0", ("d0", "d1"))],
       expected=lambda t, d: [torch.ops.aten.flatten.using_ints(t.x, 0, 1).contiguous()],
       plan=launch("x", out(0), u32("d0 * d1"), threads="d0 * d1"),
       semantic_variants=_vspec(
           (), {"start_dim": "representative_legal_values", "end_dim": "representative_legal_values"},
           (("all", 0, 1), ("last_only", 1, 1), ("negative_alias", -2, -1)),
           spec="same_kernel_fixture",
           expected=lambda s, e: (lambda t, d, s=s, e=e: [torch.ops.aten.flatten.using_ints(t.x, s, e).contiguous()]),
       ))

    op("unbind", kernel=load_kernel("base", "unbind4"),
       dims={"U": dim(4, values=(4,), perf_values=(4,)), "N": dim(4, values=(4,), perf_values=(4,))},
       params={"UNBIND_AXIS": 0}, derived={"total": "U * N"},
       tensors=[f32("x", ("U", "N"))],
       outputs=[f32_out("out0", "N"), f32_out("out1", "N"), f32_out("out2", "N"), f32_out("out3", "N")],
       expected=lambda t, d: list(torch.ops.aten.unbind.int(t.x, 0)),
       plan=_BASE_PLANS.plan("unbind"),
       semantic_variants=_axis_variants(
           "UNBIND_AXIS", lambda ax: (lambda t, d, ax=ax: list(torch.ops.aten.unbind.int(t.x, ax)))))

    _TRANSPOSE_KERNEL = load_kernel("base", "transpose")

    op("transpose", kernel=_TRANSPOSE_KERNEL,
       dims={"d0": 32, "d1": 64}, params={"TRANSPOSE_IDENTITY": 0},
       tensors=[f32("x", ("d0", "d1"))], outputs=[f32_out("out0", ("d0", "d1"))],
       expected=lambda t, d: [torch.ops.aten.transpose.int(t.x, 0, 1).contiguous().flatten()],
       plan=launch("x", out(0), u32("d0"), u32("d1"), i32("TRANSPOSE_IDENTITY"), threads=["d1", "d0"], block=[16, 16]),
       semantic_variants=_vspec(
           ("TRANSPOSE_IDENTITY",),
           lambda _id, _d0, _d1, ds: {"dim0": ds, "dim1": ds},
           (("swap_positive_axes", 0, 0, 1, "all_valid_axes"),
            ("swap_negative_axes", 0, -2, -1, "negative_axis_aliases"),
            ("same_axis_noop", 1, 0, 0, "all_valid_axes")),
           expected=lambda _id, d0, d1, _ds: (lambda t, d, d0=d0, d1=d1: [
               torch.ops.aten.transpose.int(t.x, d0, d1).contiguous().flatten()]),
       ))

    op("t", kernel=_TRANSPOSE_KERNEL,
       dims={"d0": 32, "d1": 64}, params={"TRANSPOSE_IDENTITY": 0},
       tensors=[f32("x", ("d0", "d1"))], outputs=[f32_out("out0", ("d0", "d1"))],
       expected=lambda t, d: [torch.ops.aten.t.default(t.x).contiguous().flatten()],
       plan=launch("x", out(0), u32("d0"), u32("d1"), i32("TRANSPOSE_IDENTITY"), threads=["d1", "d0"], block=[16, 16]))

    _WHERE_BROADCAST_KERNEL = _bcast_kernel(
        ("const bool *cond, const float *x, const float *y, float *out,",
         "float x_scalar, float y_scalar, unsigned int x_is_scalar,",
         "unsigned int y_is_scalar, unsigned int cm, unsigned int xm,",
         "unsigned int ym, unsigned int rows, unsigned int cols"),
        ("cm", "xm", "ym"),
        ("float xv = x_is_scalar ? x_scalar : x[xi];",
         "float yv = y_is_scalar ? y_scalar : y[yi];",
         "out[i] = cond[ci] ? xv : yv;"),
        idx_vars=("ci", "xi", "yi"),
    )

    _WHERE_ATEN = {
        "ScalarOther": torch.ops.aten.where.ScalarOther,
        "ScalarSelf": torch.ops.aten.where.ScalarSelf,
        "Scalar": torch.ops.aten.where.Scalar,
        "self": torch.ops.aten.where.self,
    }

    def _where_expected(overload, x_is_scalar, y_is_scalar):
        fn = _WHERE_ATEN[overload]
        return lambda t, d: [fn(
            t.cond,
            d["WHERE_X_SCALAR"] if x_is_scalar else t.x,
            d["WHERE_Y_SCALAR"] if y_is_scalar else t.y,
        )]

    _where_cond = bool_("cond", ("d0", "d1"))

    _where_x = f32("x", ("d0", "d1"))

    _where_y = f32("y", ("d0", "d1"))

    _WHERE_TENSOR_VARIANTS = _tag_variants(
        _broadcast3_variants((_where_cond, _where_x, _where_y), ("condition", "self", "other"),
                             ("WHERE_COND_BCAST", "WHERE_X_BCAST", "WHERE_Y_BCAST")),
        overload="self", context={"WHERE_X_IS_SCALAR": 0, "WHERE_Y_IS_SCALAR": 0},
        expected_fn=_where_expected("self", False, False),
    )

    def _where_one_tensor_scalar_variants(base_tag, overload, x_s, y_s):
        fn = _where_expected(overload, x_s, y_s)
        def _tag(t):
            return base_tag if t == "same_shape" else f"{base_tag}_{t.replace('self_', 'condition_').replace('other_', 'tensor_').replace('outer_broadcast', 'condition_tensor_outer_broadcast')}"
        return _vspec(
            lambda cm, tm, cs, ts: {
                "WHERE_X_IS_SCALAR": int(x_s), "WHERE_Y_IS_SCALAR": int(y_s),
                "WHERE_COND_BCAST": cm, "WHERE_X_BCAST": 0 if x_s else tm, "WHERE_Y_BCAST": 0 if y_s else tm},
            lambda cm, tm, cs, ts: {
                "condition": cs, "self": "scalar" if x_s else ts, "other": "scalar" if y_s else ts},
            [(_tag(t), cm, tm, cs, ts) for t, cm, tm, cs, ts in _BCAST_CASES],
            overload=overload,
            spec=lambda cm, tm, *_: _merge_specialization("runtime_flags", _broadcast_specialization(cm, tm)),
            inputs=lambda cm, tm, cs, ts: (
                (lambda d, seed, cs=cs, ts=ts: [
                    _broadcast_tensor(_where_cond, cs, d, seed + 97),
                    _broadcast_tensor(_where_x, "same_shape" if x_s else ts, d, seed + 211),
                    _broadcast_tensor(_where_y, "same_shape" if y_s else ts, d, seed + 307),
                ]) if (cm or tm) else None),
            expected=lambda *_: fn,
        )

    _WHERE_SCALAR_VARIANTS = (
        _where_one_tensor_scalar_variants("tensor_scalar", "ScalarOther", False, True)
        + _where_one_tensor_scalar_variants("scalar_tensor", "ScalarSelf", True, False)
        + _vspec(
            ("WHERE_X_IS_SCALAR", "WHERE_Y_IS_SCALAR", "WHERE_COND_BCAST", "WHERE_X_BCAST", "WHERE_Y_BCAST"),
            {"condition": "same_shape", "self": "scalar", "other": "scalar"},
            (("scalar_scalar", 1, 1, 0, 0, 0),), overload="Scalar",
            expected=lambda *_: _where_expected("Scalar", True, True))
    )

    op("where",
       **_bcast_op(
           [_where_cond, _where_x, _where_y],
           _broadcast_paths(
               load_kernel("base", "where_same_shape"), _WHERE_BROADCAST_KERNEL,
               same_params=("cond", "x", "y", out(0), f32_scalar("WHERE_X_SCALAR"),
                            f32_scalar("WHERE_Y_SCALAR"), u32("WHERE_X_IS_SCALAR"), u32("WHERE_Y_IS_SCALAR")),
               context_keys=("WHERE_COND_BCAST", "WHERE_X_BCAST", "WHERE_Y_BCAST")),
           context_keys=("WHERE_COND_BCAST", "WHERE_X_BCAST", "WHERE_Y_BCAST"),
           params={"WHERE_X_SCALAR": 0.25, "WHERE_Y_SCALAR": -0.75, "WHERE_X_IS_SCALAR": 0, "WHERE_Y_IS_SCALAR": 0},
           variants=_WHERE_TENSOR_VARIANTS + _WHERE_SCALAR_VARIANTS),
       expected=lambda t, d: [torch.ops.aten.where.self(t.cond, t.x, t.y)])

    def _where_default_inputs(d, seed):
        rows, cols, period = int(d["rows"]), int(d["cols"]), int(d["where_period"])
        mask = ((torch.arange(rows * cols, device="cuda") + int(seed) % period) % period) == 0
        return [mask.reshape(rows, cols)]

    op("where_default", kernel=load_kernel("base", "where_default"),
       dims={"rows": dim(8, min=1), "cols": dim(10, min=1), "where_period": dim(5, values=(5,), perf_values=(5,))},
       derived={"total": "rows * cols", "nnz": "total // where_period"},
       tensors=[bool_("condition", ("rows", "cols"))],
       outputs=[i64_out("out0", "nnz"), i64_out("out1", "nnz")],
       expected=lambda t, d: list(torch.ops.aten.where.default(t.condition)),
       constraints=[divides("where_period", "rows * cols")],
       plan=launch("condition", out(0), out(1), u32("rows"), u32("cols"), u32("total"), threads=1),
       input_fn=_where_default_inputs,
       aten_fn=lambda inp: list(torch.ops.aten.where.default(inp[0])))

    _CLAMP_BROADCAST_KERNEL = _bcast_kernel(
        ("const float *in0, const float *min_tensor, const float *max_tensor,",
         "float *out0, float lo, float hi, int has_min, int has_max,",
         "int min_is_tensor, int max_is_tensor, unsigned int xm,",
         "unsigned int minm, unsigned int maxm, unsigned int rows, unsigned int cols"),
        ("xm", "minm", "maxm"),
        ("float x = in0[xi];",
         "if (has_min) {",
         "    float mn = min_is_tensor ? min_tensor[mi] : lo;",
         "    if (x < mn) x = mn;",
         "}",
         "if (has_max) {",
         "    float mx = max_is_tensor ? max_tensor[ma] : hi;",
         "    if (x > mx) x = mx;",
         "}",
         "out0[i] = x;"),
        idx_vars=("xi", "mi", "ma"),
    )

    def _clamp_expected(has_min, has_max, *, min_is_tensor=False, max_is_tensor=False, overload="default"):
        fn = torch.ops.aten.clamp.Tensor if overload == "Tensor" else torch.ops.aten.clamp.default
        return lambda t, d: [fn(
            t.x,
            t.min_tensor if min_is_tensor else (d["lo"] if has_min else None),
            t.max_tensor if max_is_tensor else (d["hi"] if has_max else None),
        )]

    _clamp_x = f32("x", ("d0", "d1"))

    _clamp_min = f32("min_tensor", ("d0", "d1"), legal=bounded(-2.0, -0.5))

    _clamp_max = f32("max_tensor", ("d0", "d1"), legal=bounded(0.5, 2.0))

    _CLAMP_SCALAR_VARIANTS = _vspec(
        lambda hm, hx, mt, xt: {
            "CLAMP_HAS_MIN": int(hm), "CLAMP_HAS_MAX": int(hx),
            "CLAMP_MIN_IS_TENSOR": int(mt), "CLAMP_MAX_IS_TENSOR": int(xt),
            "CLAMP_X_BCAST": 0, "CLAMP_MIN_BCAST": 0, "CLAMP_MAX_BCAST": 0},
        lambda hm, hx, mt, xt: {
            "self": "same_shape",
            "min": "same_shape" if mt else ("present" if hm else "absent"),
            "max": "same_shape" if xt else ("present" if hx else "absent")},
        (("min_and_max", True, True, False, False),
         ("min_only", True, False, False, False),
         ("max_only", False, True, False, False)),
        expected=lambda hm, hx, mt, xt: _clamp_expected(hm, hx, min_is_tensor=mt, max_is_tensor=xt),
    )

    _CLAMP_TENSOR_BOTH_VARIANTS = _tag_variants(
        _broadcast3_variants((_clamp_x, _clamp_min, _clamp_max), ("self", "min", "max"),
                             ("CLAMP_X_BCAST", "CLAMP_MIN_BCAST", "CLAMP_MAX_BCAST")),
        prefix="tensor_min_and_max_", overload="Tensor",
        context={"CLAMP_HAS_MIN": 1, "CLAMP_HAS_MAX": 1, "CLAMP_MIN_IS_TENSOR": 1, "CLAMP_MAX_IS_TENSOR": 1},
        expected_fn=_clamp_expected(True, True, min_is_tensor=True, max_is_tensor=True, overload="Tensor"),
    )

    def _state_for_bcast(context, states, key):
        return states[key] if states and key in states else int(dict(context or {}).get(key, 0))

    def _clamp_one_tensor_variants(is_min):
        tag_prefix = "tensor_min_only_" if is_min else "tensor_max_only_"
        arg_name = "min" if is_min else "max"
        absent_name = "max" if is_min else "min"
        key = "CLAMP_MIN_BCAST" if is_min else "CLAMP_MAX_BCAST"
        absent_key = "CLAMP_MAX_BCAST" if is_min else "CLAMP_MIN_BCAST"
        extra_ctx = {
            "CLAMP_HAS_MIN": int(is_min), "CLAMP_HAS_MAX": int(not is_min),
            "CLAMP_MIN_IS_TENSOR": int(is_min), "CLAMP_MAX_IS_TENSOR": int(not is_min),
            absent_key: 0,
        }
        exp = _clamp_expected(is_min, not is_min, min_is_tensor=is_min, max_is_tensor=not is_min, overload="Tensor")
        out = []
        for item in _broadcast_variants(_clamp_x, _clamp_min if is_min else _clamp_max,
                                        arg_names=("self", arg_name), context_keys=("CLAMP_X_BCAST", key)):
            ctx = {**dict(item.get("context") or {}), **extra_ctx}
            states = item.get("broadcast_states")
            sx, st = _state_for_bcast(ctx, states, "CLAMP_X_BCAST"), _state_for_bcast(ctx, states, key)
            out.append({
                **item, "tag": f"{tag_prefix}{item['tag']}", "context": ctx,
                "argument_variants": {**dict(item.get("argument_variants") or {}), absent_name: "absent"},
                "inputs_fn": _broadcast3_inputs((_clamp_x, _clamp_min, _clamp_max),
                                                (sx, st if is_min else 0, 0 if is_min else st)),
                "aten_overload": "Tensor", "expected_fn": exp,
            })
        return tuple(out)

    op("clamp",
       **_bcast_op(
           [_clamp_x, _clamp_min, _clamp_max],
           _broadcast_paths(
               load_kernel("base", "clamp"), _CLAMP_BROADCAST_KERNEL,
               same_params=("x", "min_tensor", "max_tensor", out(0), f32_scalar("lo"), f32_scalar("hi"),
                            i32("CLAMP_HAS_MIN"), i32("CLAMP_HAS_MAX"),
                            i32("CLAMP_MIN_IS_TENSOR"), i32("CLAMP_MAX_IS_TENSOR")),
               context_keys=("CLAMP_X_BCAST", "CLAMP_MIN_BCAST", "CLAMP_MAX_BCAST")),
           context_keys=("CLAMP_X_BCAST", "CLAMP_MIN_BCAST", "CLAMP_MAX_BCAST"),
           params={"lo": -1.0, "hi": 1.0, "CLAMP_HAS_MIN": 1, "CLAMP_HAS_MAX": 1,
                   "CLAMP_MIN_IS_TENSOR": 0, "CLAMP_MAX_IS_TENSOR": 0},
           variants=_CLAMP_SCALAR_VARIANTS + _CLAMP_TENSOR_BOTH_VARIANTS + _clamp_one_tensor_variants(True) + _clamp_one_tensor_variants(False)),
       expected=lambda t, d: [torch.ops.aten.clamp.default(t.x, d["lo"], d["hi"])])

    _masked_fill_x = f32("x", ("d0", "d1"))

    _masked_fill_mask = bool_("mask", ("d0", "d1"))

    _masked_fill_value_tensor = f32("value_tensor", ())

    _MASKED_FILL_MASK_VARIANTS = tuple(
        {"tag": tag, "context": {"MASKED_FILL_MASK_BCAST": mode},
         "argument_variants": {"self": "same_shape", "mask": state},
         "broadcast_states": {"MASKED_FILL_MASK_BCAST": state},
         **({"inputs_fn": (lambda d, seed, state=state: [
             _broadcast_tensor(_masked_fill_x, 0, d, seed + 101),
             _broadcast_tensor(_masked_fill_mask, state, d, seed + 211),
             _broadcast_tensor(_masked_fill_value_tensor, 3, d, seed + 307),
         ])} if mode else {}),
         "specialization": _broadcast_specialization(mode)}
        for tag, state, mode in (
            ("same_shape", "same_shape", 0), ("mask_last_dim", "broadcast_last_dim", 1),
            ("mask_last_dim_keepdim", "broadcast_last_dim_keepdim", 1),
            ("mask_first_dim", "broadcast_first_dim_keepdim", 2),
            ("mask_all_keepdim", "broadcast_all_keepdim", 3),
            ("mask_scalar_keepdim", "broadcast_scalar_keepdim", 3),
            ("mask_scalar_tensor", "broadcast_scalar_tensor", 3),
        )
    )

    _MASKED_FILL_VALUE_VARIANTS = _vspec(
        lambda ov, v, vs: {"value": v, "MASKED_FILL_VALUE_IS_TENSOR": int(ov == "Tensor")},
        lambda ov, v, vs: {"value": vs},
        (("scalar_large_negative", "Scalar", -1e9, "parameterized_numeric_values"),
         ("scalar_small_positive", "Scalar", 0.25, "parameterized_numeric_values"),
         ("tensor_value", "Tensor", -1e9, "tensor")),
        overload=lambda ov, *_: ov,
        expected=lambda ov, *_: (
            (lambda t, d: [torch.ops.aten.masked_fill.Tensor(t.x, t.mask, t.value_tensor)])
            if ov == "Tensor" else (lambda t, d: [torch.ops.aten.masked_fill.Scalar(t.x, t.mask, d["value"])])),
    )

    op("masked_fill",
       **_bcast_op(
           [_masked_fill_x, _masked_fill_mask, _masked_fill_value_tensor],
           _broadcast_paths(
               load_kernel("base", "masked_fill_same_shape"), load_kernel("base", "masked_fill_broadcast"),
               same_params=("x", "mask", "value_tensor", out(0), f32_scalar("value"), u32("MASKED_FILL_VALUE_IS_TENSOR")),
               context_keys=("MASKED_FILL_MASK_BCAST",), broadcast_inputs=("mask",)),
           context_keys=("MASKED_FILL_MASK_BCAST",),
           params={"value": -1e9, "MASKED_FILL_VALUE_IS_TENSOR": 0},
           variants=_variant_product(_MASKED_FILL_VALUE_VARIANTS, _MASKED_FILL_MASK_VARIANTS)),
       expected=lambda t, d: [torch.ops.aten.masked_fill.Scalar(t.x, t.mask, d["value"])])

    _LERP_BROADCAST_KERNEL = _bcast_kernel(
        ("const float *in0, const float *in1, const float *in2,",
         "float *out0, float weight_scalar, unsigned int weight_is_scalar,",
         "unsigned int am, unsigned int bm, unsigned int wm,",
         "unsigned int rows, unsigned int cols"),
        ("am", "bm", "wm"),
        ("float av = in0[ai], bv = in1[bi];",
         "float weight = weight_is_scalar ? weight_scalar : in2[wi];",
         "float d = bv - av;",
         "out0[i] = (fabsf(weight) < 0.5f) ? __fmaf_rn(weight, d, av)",
         "                                 : __fmaf_rn(-(1.0f - weight), d, bv);"),
        idx_vars=("ai", "bi", "wi"),
    )

    _lerp_a, _lerp_b = f32("a", ("d0", "d1")), f32("b", ("d0", "d1"))

    _lerp_w = f32("w", ("d0", "d1"), legal=finite())

    _LERP_SCALAR_VARIANTS = tuple(
        {"tag": f"scalar_weight_{value_tag}_{tag}",
         "context": {"LERP_WEIGHT_SCALAR": value, "LERP_WEIGHT_IS_SCALAR": 1,
                     "LERP_A_BCAST": am, "LERP_B_BCAST": bm, "LERP_W_BCAST": 0},
         "aten_overload": "Scalar",
         "argument_variants": {"self": a_state, "end": b_state, "weight": "parameterized_numeric_values"},
         "broadcast_states": {"LERP_A_BCAST": a_state, "LERP_B_BCAST": b_state, "LERP_W_BCAST": "same_shape"},
         **({"inputs_fn": (lambda d, seed, a_s=a_state, b_s=b_state: [
             _broadcast_tensor(_lerp_a, a_s, d, seed + 101),
             _broadcast_tensor(_lerp_b, b_s, d, seed + 211),
             _broadcast_tensor(_lerp_w, 0, d, seed + 307),
         ])} if am or bm else {}),
         "expected_fn": lambda t, d: [torch.ops.aten.lerp.Scalar(t.a, t.b, d["LERP_WEIGHT_SCALAR"])],
         "specialization": _merge_specialization("runtime_flags", _broadcast_specialization(am, bm))}
        for value_tag, value in (("quarter", 0.25), ("three_quarters", 0.75))
        for tag, am, bm, a_state, b_state in _BCAST_CASES
    )

    _LERP_TENSOR_VARIANTS = _tag_variants(
        _broadcast3_variants((_lerp_a, _lerp_b, _lerp_w), ("self", "end", "weight"),
                             ("LERP_A_BCAST", "LERP_B_BCAST", "LERP_W_BCAST")),
        prefix="tensor_weight_", overload="Tensor",
        context={"LERP_WEIGHT_SCALAR": 0.25, "LERP_WEIGHT_IS_SCALAR": 0},
        expected_fn=lambda t, d: [torch.ops.aten.lerp.Tensor(t.a, t.b, t.w)],
    )

    op("lerp",
       **_bcast_op(
           [_lerp_a, _lerp_b, _lerp_w],
           _broadcast_paths(
               load_kernel("base", "lerp_same_shape"), _LERP_BROADCAST_KERNEL,
               same_params=("a", "b", "w", out(0), f32_scalar("LERP_WEIGHT_SCALAR"), u32("LERP_WEIGHT_IS_SCALAR")),
               context_keys=("LERP_A_BCAST", "LERP_B_BCAST", "LERP_W_BCAST")),
           context_keys=("LERP_A_BCAST", "LERP_B_BCAST", "LERP_W_BCAST"),
           params={"LERP_WEIGHT_SCALAR": 0.25, "LERP_WEIGHT_IS_SCALAR": 0},
           variants=_LERP_TENSOR_VARIANTS + _LERP_SCALAR_VARIANTS),
       expected=lambda t, d: [torch.ops.aten.lerp.Tensor(t.a, t.b, t.w)])
