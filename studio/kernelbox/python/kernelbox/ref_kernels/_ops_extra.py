"""Remaining forward, backward, inline-fixed, and extra DSL ATen reference ops."""
import sys
import torch
import numpy as np
from ._assets import load_kernel
from .registry_dsl import (
    bool_,
    bounded,
    c,
    dim,
    divides,
    f32,
    f32_out,
    f32_pos,
    f32_scalar,
    finite,
    ge,
    i32,
    i64,
    index,
    launch,
    le,
    lt,
    offsets,
    out,
    path,
    u32,
    unique_index,
    window_indices,
)
from ._variant_builders import (
    _axis_variants,
    _bcast_kernel,
    _broadcast_indices,
    _mask_tag,
    _tag_variants,
    _tf,
    _variant_product,
    _vspec,
)
from ._registry_core import (
    _AFFINE_TAGS,
    _ARANGE_KERNEL,
    _BATCH_NORM_KERNEL,
    _BATCH_NORM_NUMERIC_VARIANTS,
    _CREATION_SIZE_VARIANTS,
    _FILL_INPUT_SHAPE_KERNEL,
    _FILL_KERNEL,
    _FUSED_RMS_NORM_SHAPE_VARIANTS,
    _POOL2D_SHAPE_VARIANTS,
    _SELECT_INDEX_VARIANTS,
    _SOFTMAX_HALF_KERNEL_TEMPLATE,
    _SOFTMAX_KERNEL_TEMPLATE,
    _STABLE_CONVOLUTION_BACKWARD,
    _avg_pool_modes,
    _axis_from_variant_tag,
    _axis_only_variants,
    _batch_norm_step,
    _bcast_op,
    _binary_param_paths,
    _broadcast3_variants,
    _broadcast_paths,
    _broadcast_specialization,
    _broadcast_tensor,
    _broadcast_variants,
    _context_arg_variants,
    _layout_expected,
    _out_dtype_float32_variants,
    _rand_index,
    _sensitive_f32,
    _slice_window_variants,
    _small_cuda_randn,
    _softmax_variants,
    _stable_f32,
    _tensor_for_shape,
    _ternary_value_paths,
    _unary_scalar,
    _with_absent_out_dtype,
    make_opt_variants,
)


# Triple-quoted kernel templates live at module level, not inside register(), because indenting one
# changes the kernel text, and a reference kernel's text feeds cache keys and goldens.
_MSE_BWD_BROADCAST_KERNEL = f'''extern "C" __global__ void k(
    const float *grad, const float *input, const float *target, float *grad_input,
    int reduction, unsigned int gm, unsigned int xm, unsigned int tm,
    unsigned int rows, unsigned int cols
) {{
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = rows * cols;
    if (i >= total) return;
    unsigned int input_n =
        xm == 1u ? cols : xm == 2u ? rows : xm == 3u ? 1u : total;
    float scale = reduction == 1 ? 2.0f / (float)input_n : 2.0f;
    {_broadcast_indices(("gm", "xm", "tm"), ("gi", "xi", "ti"))}
    grad_input[i] = grad[gi] * scale * (input[xi] - target[ti]);
}}'''


def register(OPS, _BASE_PLANS, op):
    _opt_variants = make_opt_variants(OPS)

    _SOFTMAX_PLAN = _BASE_PLANS.plan("softmax")

    _CUMULATIVE_PLAN = _BASE_PLANS.plan("cumulative")

    op("remainder_scalar", kernel=load_kernel("base", "remainder_scalar"), params={"scalar": 2.0},
       tensors=[f32("x")], expected=lambda t, d: [torch.ops.aten.remainder.Scalar(t.x, d["scalar"])],
       atol=1e-4, plan=launch("x", out(0), f32_scalar("scalar"), u32("n")),
       semantic_variants=_context_arg_variants("scalar", "other", (("default", 2.0), ("alternate", 0.5))))

    _MORE_SCALAR_SPECS = [
        ("fmod_scalar", "fmodf(x, s)", 2.0, lambda x, s: torch.ops.aten.fmod.Scalar(x, s), f32("x"), {}),
        ("pow_tensor_scalar", "powf(x, s)", 2.0, lambda x, s: torch.ops.aten.pow.Tensor_Scalar(x, s), f32_pos("x"), {"atol": 1e-4}),
        ("ge_scalar", "(x >= s ? 1.0f : 0.0f)", 0.0, lambda x, s: torch.ops.aten.ge.Scalar(x, s).float(), f32("x"), {}),
        ("le_scalar", "(x <= s ? 1.0f : 0.0f)", 0.0, lambda x, s: torch.ops.aten.le.Scalar(x, s).float(), f32("x"), {}),
        ("lt_scalar", "(x < s ? 1.0f : 0.0f)", 0.0, lambda x, s: torch.ops.aten.lt.Scalar(x, s).float(), f32("x"), {}),
        ("ne_scalar", "(x != s ? 1.0f : 0.0f)", 0.0, lambda x, s: torch.ops.aten.ne.Scalar(x, s).float(), f32("x"), {}),
    ]

    for _name, _expr, _value, _fn, _tensor, _kwargs in _MORE_SCALAR_SPECS:
        op(_name, kernel=_unary_scalar(_expr), params={"scalar": _value}, tensors=[_tensor],
           expected=lambda t, d, _fn=_fn: [_fn(t.x, d["scalar"])],
           plan=launch("x", out(0), f32_scalar("scalar"), u32("n")), **_kwargs,
           semantic_variants=_context_arg_variants(
               "scalar", "exponent" if _name == "pow_tensor_scalar" else "other",
               (("default", _value), ("alternate", 0.5))))

    _VAR_CORRECTION_VARIANTS = tuple(
        {**item, "tag": f"{item['tag']}_keepdim_{_tf(kd)}_correction_{ctag}",
         "context": {**dict(item.get("context") or {}), "VAR_CORRECTION": corr},
         "argument_variants": {**item["argument_variants"], "keepdim": _tf(kd), "correction": ctag},
         "expected_fn": (lambda t, d, ax=_axis_from_variant_tag(item["tag"]), kd=kd, corr=corr: [
             torch.ops.aten.var.correction(t.x, [ax], correction=corr, keepdim=kd).flatten()])}
        for item in _axis_only_variants("VAR_AXIS") for kd in (False, True) for ctag, corr in (("1", 1.0), ("0", 0.0))
    )

    _VAR_DIM_VARIANTS = tuple(
        {**item, "tag": f"dim_overload_{item['tag']}_keepdim_{_tf(kd)}_unbiased_{_tf(ub)}",
         "context": {**dict(item.get("context") or {}), "VAR_CORRECTION": 1.0 if ub else 0.0},
         "aten_overload": "dim",
         "argument_variants": {**item["argument_variants"], "keepdim": _tf(kd), "unbiased": _tf(ub)},
         "expected_fn": (lambda t, d, ax=_axis_from_variant_tag(item["tag"]), kd=kd, ub=ub: [
             torch.ops.aten.var.dim(t.x, [ax], ub, kd).flatten()])}
        for item in _axis_only_variants("VAR_AXIS") for kd in (False, True) for ub in (True, False)
    )

    _VAR_DEFAULT_VARIANTS = _vspec(
        ("VAR_AXIS", "VAR_CORRECTION"), lambda axis_val, corr, ub: {"dim": "absent", "unbiased": _tf(ub)},
        (("default_reduce_all_unbiased_true", 2, 1.0, True), ("default_reduce_all_unbiased_false", 2, 0.0, False)),
        overload="default",
        expected=lambda axis_val, corr, ub: (lambda t, d, ub=ub: [torch.ops.aten.var.default(t.x, ub).flatten()]),
    )

    op("var", kernel=load_kernel("base", "var"), dims={"d0": 32, "d1": 64},
       params={"VAR_AXIS": 1, "VAR_CORRECTION": 1.0}, derived={"out_max": "d0 + d1"},
       tensors=[_sensitive_f32("x", ("d0", "d1"))], outputs=[f32_out("out0", "out_max")],
       expected=lambda t, d: [torch.ops.aten.var.correction(t.x, [-1], correction=d.get("VAR_CORRECTION", 1.0)).flatten()],
       atol=1e-3, fuzz_rtol=1e-3, plan=_BASE_PLANS.plan("var"),
       semantic_variants=_VAR_CORRECTION_VARIANTS + _VAR_DIM_VARIANTS + _VAR_DEFAULT_VARIANTS)

    _ARGMAX_KERNEL = load_kernel("base", "argmax")

    _ARG_REDUCE_PLAN = _BASE_PLANS.plan("arg_reduce")

    def _arg_reduce_variants(op_fn, is_min):
        return _axis_variants(
            "ARG_AXIS", lambda ax, kd: (lambda t, d, ax=ax, kd=kd: [op_fn(t.x, ax, kd).float().flatten()]),
            context_bool="ARG_KEEPDIM", bool_arg="keepdim", extra_context={"ARG_IS_MIN": is_min},
        )

    op("argmax", kernel=_ARGMAX_KERNEL, dims={"d0": 32, "d1": 64},
       params={"ARG_AXIS": 1, "ARG_KEEPDIM": 0, "ARG_IS_MIN": 0}, derived={"out_max": "d0 + d1"},
       tensors=[f32("x", ("d0", "d1"), legal=finite())], outputs=[f32_out("out0", "out_max")],
       expected=lambda t, d: [torch.ops.aten.argmax.default(t.x, -1).float().flatten()],
       plan=_ARG_REDUCE_PLAN, semantic_variants=_arg_reduce_variants(torch.ops.aten.argmax.default, 0))

    op("argmin", kernel=_ARGMAX_KERNEL, dims={"d0": 32, "d1": 64},
       params={"ARG_AXIS": 1, "ARG_KEEPDIM": 0, "ARG_IS_MIN": 1}, derived={"out_max": "d0 + d1"},
       tensors=[f32("x", ("d0", "d1"), legal=finite())], outputs=[f32_out("out0", "out_max")],
       expected=lambda t, d: [torch.ops.aten.argmin.default(t.x, -1).float().flatten()],
       plan=_ARG_REDUCE_PLAN, semantic_variants=_arg_reduce_variants(torch.ops.aten.argmin.default, 1))

    op("cumprod", kernel=load_kernel("base", "cumprod"),
       dims={"d0": 32, "d1": dim(128, min=1, perf_max=1024)}, params={"CUM_AXIS": 1}, derived={"out_max": "d0 + d1"},
       tensors=[f32_pos("x", ("d0", "d1"))], outputs=[f32_out("out0", ("d0", "d1"))],
       expected=lambda t, d: [torch.ops.aten.cumprod.default(t.x, -1).flatten()],
       atol=1e-3, fuzz_rtol=1e-3, plan=_CUMULATIVE_PLAN,
       semantic_variants=_axis_variants("CUM_AXIS", lambda ax: (lambda t, d, ax=ax: [torch.ops.aten.cumprod.default(t.x, ax).flatten()])))

    op("any", kernel=load_kernel("base", "any"), dims={"d0": 32, "d1": 64},
       params={"ANY_AXIS": 1, "ANY_KEEPDIM": 0}, derived={"out_max": "d0 + d1"},
       tensors=[f32("x", ("d0", "d1"))], outputs=[f32_out("out0", "out_max")],
       expected=lambda t, d: [torch.ops.aten.any.dim(t.x, -1).float().flatten()],
       plan=_BASE_PLANS.plan("any"),
       semantic_variants=(
           _axis_variants("ANY_AXIS", lambda ax, kd: (lambda t, d, ax=ax, kd=kd: [torch.ops.aten.any.dim(t.x, ax, kd).float().flatten()]),
                          context_bool="ANY_KEEPDIM", bool_arg="keepdim")
           + _vspec(("ANY_AXIS", "ANY_KEEPDIM"), lambda ax, kd, ov, kd_st: {"dim": "absent", "keepdim": kd_st},
                    (("default_reduce_all", 2, 0, "default", "absent"),
                     ("dims_none_reduce_all", 2, 0, "dims", "false"),
                     ("dims_none_keepdim_true", 2, 1, "dims", "true")),
                    overload=lambda ax, kd, ov, kd_st: ov,
                    expected=lambda ax, kd, ov, kd_st: (
                        (lambda t, d: [torch.ops.aten.any.default(t.x).float().flatten()])
                        if ov == "default" else
                        (lambda t, d, b=bool(kd): [torch.ops.aten.any.dims(t.x, None, b).float().flatten()])
                    ))
       ))

    op("topk", kernel=load_kernel("base", "topk"),
       dims={"d0": 32, "d1": 128, "k": dim(16, min=1, perf_max=512)},
       params={"TOPK_AXIS": 1, "TOPK_LARGEST": 1, "TOPK_SORTED": 1}, derived={"out_max": "d0 * d1"},
       tensors=[f32("x", ("d0", "d1"))], outputs=[f32_out("out0", "out_max")],
       expected=lambda t, d: [torch.ops.aten.topk.default(t.x, d["k"], -1, True, True)[0].flatten()],
       constraints=[le("k", "d0"), le("k", "d1")], plan=_BASE_PLANS.plan("topk"),
       semantic_variants=_variant_product(
           _vspec(("d0", "d1", "k"), {"k": "representative_legal_values"},
                  (("one", 8, 16, 1), ("small", 16, 32, 7), ("default", 32, 128, 16)), spec="shape_family"),
           _vspec(lambda ax, lg, so: {"TOPK_AXIS": 1 if ax < 0 else ax, "TOPK_LARGEST": int(lg),
                                      "TOPK_SORTED": int(so), **({} if so else {"k": 1})},
                  lambda ax, lg, so: {"dim": "negative_axis_aliases" if ax < 0 else "all_valid_axes",
                                      "largest": _tf(lg), "sorted": _tf(so)},
                  [(f"dim_{'neg1' if ax < 0 else ax}_largest_{_tf(lg)}_sorted_{_tf(so)}", ax, lg, so)
                   for ax in (0, 1, -1) for lg in (False, True) for so in (False, True)],
                  expected=lambda ax, lg, so: (lambda t, d, ax=ax, lg=lg, so=so: [
                      torch.ops.aten.topk.default(t.x, d["k"], ax, lg, so)[0].flatten()])),
       ))

    _LOG_SOFTMAX_KERNEL = _SOFTMAX_KERNEL_TEMPLATE.replace("float inv = 1.0f / sdata[0];\n    ", "").replace(
        "SOFTMAX_WRITE_VALUE", "output[pos] = (input[pos] - row_max) - logf(sdata[0]);")

    _LOG_SOFTMAX_HALF_KERNEL = _SOFTMAX_HALF_KERNEL_TEMPLATE.replace("float inv = 1.0f / sdata[0];\n    ", "").replace(
        "SOFTMAX_WRITE_VALUE", "output[pos] = (__half2float(input[pos]) - row_max) - logf(sdata[0]);")

    op("_log_softmax", paths=[
           path("fp32_input", _LOG_SOFTMAX_KERNEL, plan=_SOFTMAX_PLAN, when="SOFTMAX_HALF_TO_FLOAT == 0"),
           path("half_to_float", _LOG_SOFTMAX_HALF_KERNEL, plan=_SOFTMAX_PLAN, otherwise=True),
       ],
       dims={"d0": 32, "d1": 256}, params={"SOFTMAX_AXIS": 1, "SOFTMAX_HALF_TO_FLOAT": 0},
       derived={"out_max": "d0 + d1"}, tensors=[f32("x", ("d0", "d1"))], outputs=[f32_out("out0", ("d0", "d1"))],
       expected=lambda t, d: [torch.ops.aten._log_softmax.default(t.x, -1, False).flatten()],
       semantic_variants=_softmax_variants(torch.ops.aten._log_softmax.default))

    _GROUP_NORM_SHAPE_VARIANTS = _vspec(
        ("N", "C", "H", "W", "G"),
        {"N": "representative_legal_values", "C": "representative_legal_values",
         "HxW": "representative_legal_values", "group": "representative_legal_values"},
        (("default_groups", 8, 32, 16, 32, 8), ("small_groups", 2, 16, 4, 5, 4),
         ("single_group", 2, 24, 5, 6, 1), ("per_channel_group", 3, 8, 3, 7, 8)),
        spec="shape_family",
    )

    op("native_group_norm", kernel=load_kernel("base", "group_norm"),
       dims={"N": 8, "C": 32, "H": 16, "W": 32, "G": 8}, params={"eps": 1e-5},
       derived={"HW": "H * W", "total": "N * C * HW"},
       tensors=[_sensitive_f32("x", ("N", "C", "H", "W")), _sensitive_f32("weight", "C"), _sensitive_f32("bias", "C")],
       outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.native_group_norm.default(
           t.x, t.weight, t.bias, d["N"], d["C"], d["HW"], d["G"], d["eps"])[0].flatten()],
       atol=1e-4, fuzz_rtol=1e-3, constraints=[divides("G", "C")], plan=_BASE_PLANS.plan("group_norm"),
       semantic_variants=_variant_product(
           _GROUP_NORM_SHAPE_VARIANTS,
           _opt_variants(
               "native_group_norm", ("x",), (("weight", "GN_HAS_WEIGHT", "weight"), ("bias", "GN_HAS_BIAS", "bias")),
               lambda t, d, hw, hb: [torch.ops.aten.native_group_norm.default(
                   t.x, t.weight if hw else None, t.bias if hb else None, d["N"], d["C"], d["HW"], d["G"], d["eps"])[0].flatten()],
               flag_combos=((True, True), (True, False), (False, True), (False, False)),
               tag_fn=lambda flags, *_: _AFFINE_TAGS[flags]),
           _context_arg_variants("eps", "eps", (("default", 1e-5), ("large", 1e-3))),
       ))

    def _scaled_ternary_variants(x, t1, t2):
        return _variant_product(
            _context_arg_variants("value", "value", (("half", 0.5), ("negative_quarter", -0.25))),
            _broadcast3_variants((x, t1, t2), ("self", "tensor1", "tensor2"), ("BCAST_A", "BCAST_B", "BCAST_C")),
        )

    _addcmul_x, _addcmul_t1, _addcmul_t2 = f32("x", ("d0", "d1")), f32("t1", ("d0", "d1")), f32("t2", ("d0", "d1"))

    op("addcmul", **_bcast_op(
           [_addcmul_x, _addcmul_t1, _addcmul_t2], _ternary_value_paths("a + value * (b * c)"),
           context_keys=("BCAST_A", "BCAST_B", "BCAST_C"), params={"value": 0.5},
           variants=_scaled_ternary_variants(_addcmul_x, _addcmul_t1, _addcmul_t2)),
       expected=lambda t, d: [torch.ops.aten.addcmul.default(t.x, t.t1, t.t2, value=d["value"])])

    _addcdiv_x, _addcdiv_t1, _addcdiv_t2 = f32("x", ("d0", "d1")), f32("t1", ("d0", "d1")), f32_pos("t2", ("d0", "d1"))

    op("addcdiv", **_bcast_op(
           [_addcdiv_x, _addcdiv_t1, _addcdiv_t2], _ternary_value_paths("a + value * (b / c)"),
           context_keys=("BCAST_A", "BCAST_B", "BCAST_C"), params={"value": 0.5},
           variants=_scaled_ternary_variants(_addcdiv_x, _addcdiv_t1, _addcdiv_t2)),
       atol=1e-4, expected=lambda t, d: [torch.ops.aten.addcdiv.default(t.x, t.t1, t.t2, value=d["value"])])

    _baddbmm_self, _baddbmm_A, _baddbmm_B = _stable_f32("self", ("d0", "d1", "d3")), _stable_f32("A", ("d0", "d1", "d2")), _stable_f32("B", ("d0", "d2", "d3"))

    def _baddbmm_self_inputs(shape):
        return lambda d, seed: [
            _tensor_for_shape(_baddbmm_self, tuple(d[x] if isinstance(x, str) else x for x in shape), seed + 101),
            _tensor_for_shape(_baddbmm_A, (d["d0"], d["d1"], d["d2"]), seed + 211),
            _tensor_for_shape(_baddbmm_B, (d["d0"], d["d2"], d["d3"]), seed + 307),
        ]

    _BADDBMM_DEFAULT_VARIANTS = _with_absent_out_dtype(_variant_product(
        _vspec(("beta", "alpha"), {"beta": "parameterized_numeric_values", "alpha": "parameterized_numeric_values"},
               (("default", 1.0, 1.0), ("scaled", 0.5, 1.25), ("beta_zero", 0.0, 1.25))),
        _vspec(("BADDBMM_SELF_BATCH_BCAST", "BADDBMM_SELF_ROWS_BCAST", "BADDBMM_SELF_COLS_BCAST"),
               lambda bb, rb, cb, sh, st: {"self": st},
               (("same_shape", 0, 0, 0, ("d0", "d1", "d3"), "same_shape"),
                ("batch_keepdim", 1, 0, 0, (1, "d1", "d3"), "broadcast_batch_keepdim"),
                ("rows_keepdim", 0, 1, 0, ("d0", 1, "d3"), "broadcast_rows_keepdim"),
                ("cols_keepdim", 0, 0, 1, ("d0", "d1", 1), "broadcast_cols_keepdim"),
                ("batch_rows_keepdim", 1, 1, 0, (1, 1, "d3"), "broadcast_batch_rows_keepdim"),
                ("batch_cols_keepdim", 1, 0, 1, (1, "d1", 1), "broadcast_batch_cols_keepdim"),
                ("rows_cols_keepdim", 0, 1, 1, ("d0", 1, 1), "broadcast_rows_cols_keepdim"),
                ("matrix", 1, 0, 0, ("d1", "d3"), "broadcast_matrix"),
                ("columns", 1, 1, 0, ("d3",), "broadcast_columns"),
                ("columns_keepdim", 1, 1, 0, (1, "d3"), "broadcast_columns_keepdim"),
                ("rows_keepdim_squeezed", 1, 0, 1, ("d1", 1), "broadcast_rows_keepdim_squeezed"),
                ("all_keepdim", 1, 1, 1, (1, 1, 1), "broadcast_all_keepdim"),
                ("scalar", 1, 1, 1, (), "broadcast_scalar_tensor")),
               spec=lambda bb, rb, cb, *_: _broadcast_specialization(bb, rb, cb),
               inputs=lambda bb, rb, cb, sh, st: _baddbmm_self_inputs(sh) if (bb or rb or cb) else None),
    ))

    op("baddbmm", paths=[
           path("same_shape", load_kernel("base", "baddbmm_same"),
                launch=launch("self", "A", "B", out("C"), f32_scalar("beta"), f32_scalar("alpha"),
                              u32("d0"), u32("d1"), u32("d2"), u32("d3"), threads=["d3", "d1", "d0"], block=[16, 16]),
                when="BADDBMM_SELF_BATCH_BCAST == 0 and BADDBMM_SELF_ROWS_BCAST == 0 and BADDBMM_SELF_COLS_BCAST == 0"),
           path("addend_broadcast", load_kernel("base", "baddbmm_broadcast"),
                launch=launch("self", "A", "B", out("C"), f32_scalar("beta"), f32_scalar("alpha"),
                              u32("BADDBMM_SELF_BATCH_BCAST"), u32("BADDBMM_SELF_ROWS_BCAST"), u32("BADDBMM_SELF_COLS_BCAST"),
                              u32("d0"), u32("d1"), u32("d2"), u32("d3"), threads=["d3", "d1", "d0"], block=[16, 16]),
                otherwise=True),
       ],
       dims={"d0": 8, "d1": 64, "d2": 128, "d3": 64},
       params={"beta": 1.0, "alpha": 1.0, "BADDBMM_SELF_BATCH_BCAST": 0, "BADDBMM_SELF_ROWS_BCAST": 0, "BADDBMM_SELF_COLS_BCAST": 0},
       tensors=[_baddbmm_self, _baddbmm_A, _baddbmm_B], outputs=[f32_out("C", ("d0", "d1", "d3"))],
       expected=lambda t, d: [torch.ops.aten.baddbmm.default(t.self, t.A, t.B, beta=d["beta"], alpha=d["alpha"]).flatten()],
       atol=1e-2, rtol=1e-2, fuzz_atol=4096.0, fuzz_rtol=5e-2,
       semantic_variants=_BADDBMM_DEFAULT_VARIANTS + _out_dtype_float32_variants(
           _BADDBMM_DEFAULT_VARIANTS,
           lambda t, d: [torch.ops.aten.baddbmm.dtype(t.self, t.A, t.B, torch.float32, beta=d["beta"], alpha=d["alpha"]).flatten()]))

    def _linear_inputs_hook(raw, flags, extra, d, seed):
        r, x = extra[3], raw[0]
        if r == 1:
            x = x.reshape(int(d["d1"]))
        elif r == 3:
            b = 2 if int(d["d0"]) % 2 == 0 else 1
            x = x.reshape(b, int(d["d0"]) // b, int(d["d1"]))
        elif r == 4:
            o0 = 2 if int(d["d0"]) % 2 == 0 else 1
            o1 = 2 if (int(d["d0"]) // o0) % 2 == 0 else 1
            x = x.reshape(o0, o1, int(d["d0"]) // (o0 * o1), int(d["d1"]))
        return [x, raw[1], raw[2]]

    op("linear", kernel=load_kernel("base", "linear"), dims={"d0": 256, "d1": 256, "d2": 256},
       tensors=[_stable_f32("x", ("d0", "d1")), _stable_f32("weight", ("d2", "d1")), _stable_f32("bias", "d2")],
       outputs=[f32_out("out0", ("d0", "d2"))],
       expected=lambda t, d: [torch.ops.aten.linear.default(t.x, t.weight, t.bias).flatten()],
       atol=1e-2, rtol=1e-2, fuzz_atol=8192.0, fuzz_rtol=5e-2, plan=_BASE_PLANS.plan("linear"),
       semantic_variants=_opt_variants(
           "linear", ("x", "weight"), (("bias", "LINEAR_HAS_BIAS", "bias"),),
           lambda t, d, hb, _r: [torch.ops.aten.linear.default(t.x, t.weight, t.bias if hb else None).flatten()],
           flag_combos=((True,), (False,)),
           extra_flags=tuple((f"rank{r}", {"d0": 1} if r == 1 else {}, {"input": f"rank_{r}"}, r) for r in (1, 2, 3, 4)),
           tag_fn=lambda f, ex, _: f"{'bias_present' if f[0] else 'bias_absent'}_{ex[0]}",
           inputs_hook=_linear_inputs_hook, spec="runtime_flags+shape_family",
       ))

    def _linspace_tensor_endpoint_expected(overload):
        def _expected(_t, d):
            steps = int(d["n"])
            start = torch.tensor(float(d["start"]), device="cuda")
            end = torch.tensor(float(d["end"]), device="cuda")
            if overload == "Tensor_Tensor":
                return [torch.ops.aten.linspace.Tensor_Tensor(start, end, steps, device=start.device)]
            if overload == "Tensor_Scalar":
                return [torch.ops.aten.linspace.Tensor_Scalar(start, d["end"], steps, device=start.device)]
            return [torch.ops.aten.linspace.Scalar_Tensor(d["start"], end, steps, device=end.device)]
        return _expected

    op("linspace", kernel=_ARANGE_KERNEL, dims={"n": 100}, params={"start": 0.0, "end": 1.0},
       derived={"step": "(end - start) / (n - 1)"}, tensors=[], outputs=[f32_out("out0", "n")],
       expected=lambda t, d: [torch.linspace(d["start"], d["end"], d["n"], device="cuda")],
       constraints=[ge("n", "2")], plan=launch(out(0), f32_scalar("start"), f32_scalar("step"), u32("n")),
       semantic_variants=_variant_product(
           _vspec("n", {"steps": "representative_legal_values"}, (("short", 7), ("default", 100), ("long", 257)), spec="shape_family"),
           _vspec(("start", "end"), {"start": "representative_legal_values", "end": "representative_legal_values"},
                  (("unit", 0.0, 1.0), ("symmetric", -2.0, 2.0), ("descending", 4.0, -4.0))),
           _vspec((), lambda ov, ep: {"endpoint_overload": ep},
                  (("scalar_scalar", "default", "Scalar_Scalar"), ("tensor_tensor", "Tensor_Tensor", "Tensor_Tensor"),
                   ("tensor_scalar", "Tensor_Scalar", "Tensor_Scalar"), ("scalar_tensor", "Scalar_Tensor", "Scalar_Tensor")),
                  overload=lambda ov, ep: ov,
                  expected=lambda ov, ep: None if ov == "default" else _linspace_tensor_endpoint_expected(ov)),
       ))

    op("roll", kernel=load_kernel("base", "roll"), dims={"n": 1024, "shift": dim(10, min=0)}, tensors=["x"],
       expected=lambda t, d: [torch.ops.aten.roll.default(t.x, [d["shift"]]).contiguous()],
       plan=launch("x", out(0), u32("n"), i32("shift")),
       semantic_variants=_variant_product(
           _vspec("shift", {"shifts": "representative_legal_values"}, (("zero", 0), ("small", 3), ("wrap", 1033))),
           _vspec((), lambda ds, da: {"dims": ds},
                  (("dims_flattened", "flattened_all_dims", None), ("dims_0", "all_valid_axes", [0]),
                   ("dims_neg1", "negative_axis_aliases", [-1])),
                  spec="same_kernel_fixture",
                  expected=lambda ds, da: (lambda t, d, da=da: [
                      (torch.ops.aten.roll.default(t.x, [d["shift"]]) if da is None
                       else torch.ops.aten.roll.default(t.x, [d["shift"]], da)).contiguous()])),
       ))

    op("permute", kernel=load_kernel("base", "permute"), dims={"d0": 16, "d1": 32, "d2": 64},
       params={"PERM0": 2, "PERM1": 0, "PERM2": 1}, derived={"total": "d0 * d1 * d2"},
       tensors=[f32("x", ("d0", "d1", "d2"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.permute.default(t.x, [2, 0, 1]).contiguous().flatten()],
       plan=_BASE_PLANS.plan("permute"),
       semantic_variants=_vspec(
           ("PERM0", "PERM1", "PERM2"), lambda c0, c1, c2, da, st: {"dims": st},
           (("dims_201", 2, 0, 1, [2, 0, 1], "all_valid_axes"),
            ("dims_021", 0, 2, 1, [0, 2, 1], "all_valid_axes"),
            ("dims_neg101", 2, 0, 1, [-1, 0, 1], "negative_axis_aliases")),
           expected=lambda c0, c1, c2, da, st: (lambda t, d, da=da: [torch.ops.aten.permute.default(t.x, da).contiguous().flatten()]),
       ))

    _index_add_dim1_inputs = lambda d, seed: [
        _small_cuda_randn((d["d0"], d["d1"]), seed),
        _rand_index((d["d2"],), d["d1"], seed, offset=307),
        _small_cuda_randn((d["d0"], d["d2"]), seed, offset=313),
    ]

    op("index_add", kernel=load_kernel("base", "index_add"), dims={"d0": 64, "d1": 128, "d2": 16},
       derived={"total": "d0 * d1"},
       tensors=[_stable_f32("self", ("d0", "d1")), i64("idx", "d2", legal=index("d0")), _stable_f32("src", ("d2", "d1"))],
       outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.index_add.default(t.self, 0, t.idx, t.src, alpha=d["alpha"]).flatten()],
       atol=1e-3, rtol=1e-2, fuzz_atol=2e-2, fuzz_rtol=5e-2, params={"INDEX_ADD_AXIS": 0, "alpha": 1.0},
       constraints=[le("d2", "d0"), le("d2", "d1")], plan=_BASE_PLANS.plan("index_add"),
       semantic_variants=tuple(
           {**item, "tag": f"{item['tag']}_alpha_{atag}", "context": {**item["context"], "alpha": a},
            "argument_variants": {**item["argument_variants"], "alpha": "parameterized_numeric_values"},
            **({"inputs_fn": _index_add_dim1_inputs} if item["tag"] != "dim_0" else {}),
            "expected_fn": (lambda t, d, ax=_axis_from_variant_tag(item["tag"]): [
                torch.ops.aten.index_add.default(t.self, ax, t.idx, t.src, alpha=d["alpha"]).flatten()])}
           for item in _axis_only_variants("INDEX_ADD_AXIS") for atag, a in (("one", 1.0), ("half", 0.5))
       ))

    def _scatter_dim0_inputs(d, seed):
        rows = torch.arange(d["d2"], device="cuda", dtype=torch.int64).view(-1, 1)
        cols = torch.arange(d["d1"], device="cuda", dtype=torch.int64).view(1, -1)
        return [_small_cuda_randn((d["d0"], d["d1"]), seed),
                (rows + cols * (int(seed) * 13 + 1)) % int(d["d0"]),
                _small_cuda_randn((d["d2"], d["d1"]), seed, offset=401)]

    def _scatter_expected(axis, overload="src", reduce=None):
        def _expected(t, d):
            if overload == "value":
                return [torch.ops.aten.scatter.value(t.self, axis, t.idx, d["SCATTER_VALUE"]).flatten()]
            if overload == "reduce":
                return [torch.ops.aten.scatter.reduce(t.self, axis, t.idx, t.src, reduce=reduce).flatten()]
            if overload == "value_reduce":
                return [torch.ops.aten.scatter.value_reduce(t.self, axis, t.idx, d["SCATTER_VALUE"], reduce=reduce).flatten()]
            return [torch.ops.aten.scatter.src(t.self, axis, t.idx, t.src).flatten()]
        return _expected

    _SCATTER_OVERLOAD_VARIANTS = (
        ("src", "src", 0, 0.25, 0, 0, None), ("value", "value", 1, 0.25, 0, 0, None),
        ("reduce_add", "reduce", 0, 0.25, 1, 0, "add"), ("reduce_multiply", "reduce", 0, 1.25, 1, 1, "multiply"),
        ("value_reduce_add", "value_reduce", 1, 0.25, 1, 0, "add"),
        ("value_reduce_multiply", "value_reduce", 1, 1.25, 1, 1, "multiply"),
    )

    op("scatter", kernel=load_kernel("base", "scatter"), dims={"d0": 64, "d1": 128, "d2": 32},
       derived={"total": "d0 * d1"},
       tensors=[f32("self", ("d0", "d1")), i64("idx", ("d0", "d2"), legal=unique_index("d1")), f32("src", ("d0", "d2"))],
       outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.scatter.src(t.self, 1, t.idx, t.src).flatten()],
       params={"SCATTER_AXIS": 1, "SCATTER_SOURCE_MODE": 0, "SCATTER_VALUE": 0.25, "SCATTER_REDUCE_ENABLED": 0, "SCATTER_REDUCE_MODE": 0},
       constraints=[le("d2", "d0"), le("d2", "d1")], plan=_BASE_PLANS.plan("scatter"),
       semantic_variants=tuple(
           {**item, "tag": f"{item['tag']}_{tag}",
            "context": {**item["context"], "SCATTER_SOURCE_MODE": sm, "SCATTER_VALUE": sv,
                        "SCATTER_REDUCE_ENABLED": re_, "SCATTER_REDUCE_MODE": rm},
            "aten_overload": ov,
            "argument_variants": {**item["argument_variants"], **({"value": "scalar"} if sm else {"src": "tensor"}),
                                  **({"reduce": red} if red is not None else {})},
            **({"inputs_fn": _scatter_dim0_inputs} if item["tag"] == "dim_0" else {}),
            "expected_fn": _scatter_expected(_axis_from_variant_tag(item["tag"]), ov, red)}
           for item in _axis_only_variants("SCATTER_AXIS")
           for tag, ov, sm, sv, re_, rm, red in _SCATTER_OVERLOAD_VARIANTS
       ))

    op("stack", kernel=load_kernel("base", "stack"), params={"STACK_AXIS": 0, "STACK_INPUT_COUNT": 2},
       derived={"total": "STACK_INPUT_COUNT * n"}, tensors=["a", "b", "c"], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.stack.default([t.a, t.b], 0).flatten()], plan=_BASE_PLANS.plan("stack"),
       semantic_variants=tuple(
           {"tag": f"{item['tag']}_{it}", "context": {**item["context"], "STACK_INPUT_COUNT": ic},
            "argument_variants": {**item["argument_variants"], "tensors": it},
            "tensor_names": ("a", "b") if ic == 2 else ("a", "b", "c"),
            "expected_fn": (lambda t, d, ax=_axis_from_variant_tag(item["tag"]), ic=ic: [
                torch.ops.aten.stack.default([t.a, t.b] if ic == 2 else [t.a, t.b, t.c], ax).flatten()]),
            "specialization": "shape_family"}
           for item in _axis_only_variants("STACK_AXIS") for it, ic in (("two_tensors", 2), ("three_tensors", 3))
       ))

    _SPLIT_KERNEL = load_kernel("base", "split")

    op("split", kernel=_SPLIT_KERNEL, dims={"d0": 64, "d1": 128, "chunk": dim(16, min=1)},
       params={"SPLIT_AXIS": 0}, derived={"out_max": "chunk * (d0 + d1)"},
       tensors=[f32("x", ("d0", "d1"))], outputs=[f32_out("out0", "out_max")],
       expected=lambda t, d: [torch.ops.aten.split.Tensor(t.x, d["chunk"], 0)[0].contiguous().flatten()],
       constraints=[le("chunk", "d0"), le("chunk", "d1")], plan=_BASE_PLANS.plan("split"),
       semantic_variants=_variant_product(
           _vspec("chunk", {"split_size": "representative_legal_values"},
                  (("small", 4), ("default", 16), ("uneven", 30)), spec="shape_family"),
           _axis_variants("SPLIT_AXIS", lambda ax: (lambda t, d, ax=ax: [
               torch.ops.aten.split.Tensor(t.x, d["chunk"], ax)[0].contiguous().flatten()])),
       ))

    op("split_list", kernel=load_kernel("base", "split_list"),
       dims={"rows": dim(16, values=(16,), perf_values=(16,)), "cols": dim(64, values=(64,), perf_values=(64,)),
             "s0": dim(4, values=(4,), perf_values=(4,)), "s1": dim(4, values=(4,), perf_values=(4,)),
             "s2": dim(8, values=(8, 56), perf_values=(8,))},
       params={"SPLIT_LIST_AXIS": 0}, derived={"total": "rows * cols"},
       tensors=[f32("x", ("rows", "cols"))],
       outputs=[f32_out("out0", "total"), f32_out("out1", "total"), f32_out("out2", "total")],
       expected=lambda t, d: [item.contiguous().flatten() for item in torch.ops.aten.split.default(t.x, [d["s0"], d["s1"], d["s2"]], 0)],
       plan=_BASE_PLANS.plan("split_list"),
       semantic_variants=_vspec(
           lambda ov, ax_ctx, ax_exp, ast, sz, st: {"SPLIT_LIST_AXIS": ax_ctx, "s0": sz[0], "s1": sz[1], "s2": sz[2]},
           lambda ov, ax_ctx, ax_exp, ast, sz, st: {"dim": ast, "split_size" if ov == "sizes" else "split_sizes": "representative_legal_values"},
           [(f"{ov}_{t}_sizes_{st}", ov, ax_ctx, -1 if t == "dim_neg1" else ax_ctx, ast, sz, st)
            for ov in ("default", "sizes")
            for t, ax_ctx, ast, sz, st in (
                ("dim_0", 0, "all_valid_axes", (4, 4, 8), "rows"),
                ("dim_1", 1, "all_valid_axes", (4, 4, 56), "cols"),
                ("dim_neg1", 1, "negative_axis_aliases", (4, 4, 56), "cols"),
            )],
           overload=lambda ov, *_: ov,
           expected=lambda ov, ax_ctx, ax_exp, ast, sz, st: (
               lambda t, d, ov=ov, ax=ax_exp, sz=list(sz): [
                   item.contiguous().flatten()
                   for item in (torch.ops.aten.split.sizes if ov == "sizes" else torch.ops.aten.split.default)(t.x, sz, ax)
               ]),
       ))

    op("diagonal", kernel=load_kernel("base", "diagonal"), dims={"d0": 64, "d1": 96},
       params={"DIAG_OFFSET": 0, "DIAG_DIM1": 0, "DIAG_DIM2": 1},
       derived={"DIAG_DIM1_SIZE": "d0 if DIAG_DIM1 == 0 else d1", "DIAG_DIM2_SIZE": "d0 if DIAG_DIM2 == 0 else d1",
                "DIAG_LEN": "max(0, min(DIAG_DIM1_SIZE, DIAG_DIM2_SIZE - DIAG_OFFSET) if DIAG_OFFSET >= 0 else min(DIAG_DIM1_SIZE + DIAG_OFFSET, DIAG_DIM2_SIZE))"},
       tensors=[f32("x", ("d0", "d1"))], outputs=[f32_out("out0", "DIAG_LEN")],
       expected=lambda t, d: [torch.ops.aten.diagonal.default(t.x).contiguous()],
       plan=launch("x", out(0), u32("d0"), u32("d1"), u32("DIAG_LEN"), i32("DIAG_OFFSET"), i32("DIAG_DIM1"), i32("DIAG_DIM2"), threads="DIAG_LEN"),
       semantic_variants=_vspec(
           ("DIAG_OFFSET", "DIAG_DIM1", "DIAG_DIM2"),
           lambda off, kd1, kd2, ed1, ed2, st: {"offset": "representative_legal_values", "dim1": st, "dim2": st},
           (("main_positive_dims", 0, 0, 1, 0, 1, "all_valid_axes"),
            ("positive_offset", 40, 0, 1, 0, 1, "all_valid_axes"),
            ("negative_offset", -7, 0, 1, 0, 1, "all_valid_axes"),
            ("swapped_dims_positive_offset", 3, 1, 0, 1, 0, "all_valid_axes"),
            ("negative_dim_aliases", 0, 0, 1, -2, -1, "negative_axis_aliases")),
           spec="shape_family",
           expected=lambda off, kd1, kd2, ed1, ed2, st: (
               lambda t, d, off=off, ed1=ed1, ed2=ed2: [torch.ops.aten.diagonal.default(t.x, off, ed1, ed2).contiguous()]),
       ))

    _NLL_IGNORE_INDEX = -100

    _nll_reduction_tag = lambda value: ("none", "mean", "sum")[int(value)]

    def _nll_target_with_optional_ignore(target, has_ignore):
        if not has_ignore:
            return target
        target = target.clone()
        flat = target.flatten()
        if flat.numel():
            flat[1::4] = _NLL_IGNORE_INDEX
            if flat.numel() == 1:
                flat[0] = _NLL_IGNORE_INDEX
        return target

    _NLL_EXTRA_FLAGS = tuple(
        (f"reduction_{_nll_reduction_tag(red)}_{'ignore' if hi else 'no_ignore'}",
         {"NLL_REDUCTION": red, "NLL_IGNORE_INDEX": _NLL_IGNORE_INDEX},
         {"reduction": _nll_reduction_tag(red), "ignore_index": "active" if hi else "inactive"},
         red, hi)
        for red in (0, 1, 2) for hi in (False, True)
    )

    def _nll_inputs_hook(raw, flags, extra, d, seed):
        return [raw[0], _nll_target_with_optional_ignore(raw[1], extra[4]), raw[2]]

    op("nll_loss_forward", kernel=load_kernel("base", "nll"), dims={"N": 64, "C": 128},
       params={"NLL_HAS_WEIGHT": 1, "NLL_REDUCTION": 1, "NLL_IGNORE_INDEX": _NLL_IGNORE_INDEX},
       tensors=[_stable_f32("log_probs", ("N", "C"), legal=finite()), i64("target", "N", legal=index("C")),
                _stable_f32("weight", "C", legal=finite(min=0.0))],
       outputs=[f32_out("out", "N"), f32_out("total_weight", 1)],
       expected=lambda t, d: list(torch.ops.aten.nll_loss_forward.default(t.log_probs, t.target, None, 1, _NLL_IGNORE_INDEX)),
       atol=1e-3, rtol=1e-2, fuzz_rtol=1e-2, plan=_BASE_PLANS.plan("nll_forward"),
       semantic_variants=_opt_variants(
           "nll_loss_forward", ("log_probs", "target"), (("weight", "NLL_HAS_WEIGHT", "weight"),),
           lambda t, d, hw, red, _hi: list(torch.ops.aten.nll_loss_forward.default(
               t.log_probs, t.target, t.weight if hw else None, red, _NLL_IGNORE_INDEX)),
           flag_combos=((False,), (True,)), extra_flags=_NLL_EXTRA_FLAGS,
           tag_fn=lambda f, ex, _: f"{'weight' if f[0] else 'no_weight'}_{ex[0]}",
           inputs_hook=_nll_inputs_hook,
       ))

    def _max_pool_modes(prefix, dil_keys, expected_fn, *, inputs_fn=None):
        return _vspec(
            lambda dtag, dil, dst, cm: {**{k: v for k, v in zip(dil_keys, dil)}, f"{prefix}_CEIL_MODE": int(cm)},
            lambda dtag, dil, dst, cm: {"dilation": dst, "ceil_mode": _tf(cm)},
            [(f"dilation_{dtag}_ceil_{_tf(cm)}", dtag, dil, dst, cm)
             for dtag, dil, dst in (("unit", (1,) * len(dil_keys), "default_unit"),
                                    ("wide", (2,) * len(dil_keys), "representative_legal_values"))
             for cm in (False, True)],
            inputs=None if inputs_fn is None else (lambda dtag, dil, dst, cm: inputs_fn(cm, dil)),
            expected=lambda dtag, dil, dst, cm: expected_fn(cm, dil),
        )

    _MAX_POOL2D_KERNEL = load_kernel("base", "max_pool2d")

    _MAX_POOL2D_PLAN = _BASE_PLANS.plan("max_pool2d")

    _MAX_POOL2D_VARIANTS = _variant_product(
        _POOL2D_SHAPE_VARIANTS,
        _max_pool_modes(
            "MAX_POOL2D", ("MAX_POOL2D_DH", "MAX_POOL2D_DW"),
            lambda cm, dil: (lambda t, d, cm=cm, dil=list(dil): [
                torch.ops.aten.max_pool2d_with_indices.default(
                    t.x, [d["kH"], d["kW"]], [d["sH"], d["sW"]], [d["pH"], d["pW"]], dil, cm)[0].flatten()]),
        ),
    )

    op("max_pool2d", kernel=_MAX_POOL2D_KERNEL,
       dims={"N": 8, "C": 32, "H": 32, "W": 64, "kH": dim(2, min=1), "kW": dim(2, min=1),
             "sH": dim(2, min=1), "sW": dim(2, min=1), "pH": dim(0, min=0), "pW": dim(0, min=0)},
       params={"MAX_POOL2D_DH": 1, "MAX_POOL2D_DW": 1, "MAX_POOL2D_CEIL_MODE": 0},
       derived={"outH": "H + (2 * pH)", "outW": "W + (2 * pW)", "total": "N * C * outH * outW"},
       tensors=[f32("x", ("N", "C", "H", "W"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.max_pool2d_with_indices.default(
           t.x, [d["kH"], d["kW"]], [d["sH"], d["sW"]], [d["pH"], d["pW"]],
           [d["MAX_POOL2D_DH"], d["MAX_POOL2D_DW"]], bool(d.get("MAX_POOL2D_CEIL_MODE", 0)))[0].flatten()],
       constraints=[le("((kH - 1) * MAX_POOL2D_DH) + 1", "H + 2 * pH"),
                    le("((kW - 1) * MAX_POOL2D_DW) + 1", "W + 2 * pW"),
                    le("2 * pH", "kH"), le("2 * pW", "kW")],
       plan=_MAX_POOL2D_PLAN, semantic_variants=_MAX_POOL2D_VARIANTS)

    _ADAPTIVE_AVG_POOL2D_KERNEL = load_kernel("base", "adaptive_avg_pool2d")

    _ADAPTIVE_POOL2D_OUTPUT_VARIANTS = _vspec(
        ("oH", "oW"), {"output_size": "representative_legal_values"},
        (("small_square", 4, 4), ("rectangular", 8, 16), ("asymmetric", 5, 13)), spec="shape_family")

    op("adaptive_avg_pool2d", kernel=_ADAPTIVE_AVG_POOL2D_KERNEL,
       dims={"N": 8, "C": 32, "H": 32, "W": 64, "oH": 8, "oW": 16}, derived={"total": "N * C * oH * oW"},
       tensors=[_stable_f32("x", ("N", "C", "H", "W"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.adaptive_avg_pool2d.default(t.x, [d["oH"], d["oW"]]).flatten()],
       atol=1e-3, rtol=1e-2, fuzz_rtol=1e-2,
       plan=launch("x", out(0), u32("N"), u32("C"), u32("H"), u32("W"), u32("oH"), u32("oW"), threads="total"),
       semantic_variants=_ADAPTIVE_POOL2D_OUTPUT_VARIANTS)

    op("_adaptive_avg_pool3d", kernel=load_kernel("base", "adaptive_avg_pool3d"),
       dims={"N": 4, "C": 16, "D": 16, "H": 16, "W": 32, "oD": 4, "oH": 4, "oW": 8},
       derived={"total": "N * C * oD * oH * oW"},
       tensors=[f32("x", ("N", "C", "D", "H", "W"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten._adaptive_avg_pool3d.default(t.x, [d["oD"], d["oH"], d["oW"]]).flatten()],
       plan=launch("x", out(0), u32("N"), u32("C"), u32("D"), u32("H"), u32("W"), u32("oD"), u32("oH"), u32("oW"), threads="total"),
       semantic_variants=_vspec(
           ("oD", "oH", "oW"), {"output_size": "representative_legal_values"},
           (("small_cube", 2, 4, 4), ("rectangular", 4, 4, 8), ("asymmetric", 3, 5, 7)), spec="shape_family"))

    op("as_strided", kernel=load_kernel("base", "as_strided"),
       dims={"R": dim(16, values=(16,)), "C": dim(32, values=(32,))},
       params={"AS_SIZE0": 16, "AS_SIZE1": 32, "AS_STRIDE0": 32, "AS_STRIDE1": 1, "AS_STORAGE_OFFSET": 0},
       derived={"AS_TOTAL": "AS_SIZE0 * AS_SIZE1"},
       tensors=[f32("x", ("R", "C"))], outputs=[f32_out("out0", "AS_TOTAL")],
       expected=lambda t, d: [torch.ops.aten.as_strided.default(
           t.x, [d["AS_SIZE0"], d["AS_SIZE1"]], [d["AS_STRIDE0"], d["AS_STRIDE1"]]).contiguous().flatten()],
       plan=_BASE_PLANS.plan("as_strided"),
       semantic_variants=_vspec(
           ("AS_SIZE0", "AS_SIZE1", "AS_STRIDE0", "AS_STRIDE1", "AS_STORAGE_OFFSET"),
           lambda s0, s1, st0, st1, off: {"size": "representative_legal_values", "stride": "representative_legal_values",
                                          "storage_offset": "present" if off else "absent"},
           (("contiguous_2d", 16, 32, 32, 1, 0), ("transpose_view", 32, 16, 1, 32, 0),
            ("strided_columns", 16, 16, 32, 2, 0), ("offset_contiguous_2d", 15, 30, 32, 1, 17)),
           spec="shape_family",
           expected=lambda s0, s1, st0, st1, off: (lambda t, d, off=off: [
               torch.ops.aten.as_strided.default(
                   t.x, [d["AS_SIZE0"], d["AS_SIZE1"]], [d["AS_STRIDE0"], d["AS_STRIDE1"]],
                   *([d["AS_STORAGE_OFFSET"]] if off else [])).contiguous().flatten()]),
       ))

    op("split_with_sizes", kernel=_SPLIT_KERNEL,
       dims={"rows": dim(16, values=(16,), perf_values=(16,)), "cols": dim(64, values=(64,), perf_values=(64,)),
             "s0": dim(4, values=(4,), perf_values=(4,)), "s1": dim(4, values=(4,), perf_values=(4,)),
             "s2": dim(8, values=(8,), perf_values=(8,))},
       params={"SPLIT_WITH_SIZES_AXIS": 0}, derived={"out_max": "s0 * (rows + cols)"},
       tensors=[f32("x", ("rows", "cols"))], outputs=[f32_out("out0", "out_max")],
       expected=lambda t, d: [torch.ops.aten.split_with_sizes.default(t.x, [d["s0"], d["s1"], d["s2"]], d["SPLIT_WITH_SIZES_AXIS"])[0].contiguous().flatten()],
       plan=_BASE_PLANS.plan("split_with_sizes"),
       semantic_variants=_vspec(
           "SPLIT_WITH_SIZES_AXIS", lambda ax_ctx, ax_exp, ast, sz: {"dim": ast, "split_sizes": "representative_legal_values"},
           (("dim_0_sizes_rows", 0, 0, "all_valid_axes", [4, 4, 8]),
            ("dim_1_sizes_cols", 1, 1, "all_valid_axes", [4, 4, 56]),
            ("dim_neg1_sizes_cols", 1, -1, "negative_axis_aliases", [4, 4, 56])),
           expected=lambda ax_ctx, ax_exp, ast, sz: (lambda t, d, ax=ax_exp, sz=sz: [
               torch.ops.aten.split_with_sizes.default(t.x, sz, ax)[0].contiguous().flatten()]),
       ))

    _select_scatter_axis1_inputs = lambda d, seed: [_small_cuda_randn((d["rows"], d["cols"]), seed),
                                                    _small_cuda_randn((d["rows"],), seed, offset=211)]

    op("select_scatter", kernel=load_kernel("base", "select_scatter"),
       dims={"rows": 8, "cols": 128, "pos": 3}, params={"SELECT_SCATTER_AXIS": 0}, derived={"total": "rows * cols"},
       tensors=[f32("self", ("rows", "cols")), f32("src", "cols")], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.select_scatter.default(t.self, t.src, 0, d["pos"]).flatten()],
       constraints=[lt("pos", "rows"), lt("pos", "cols")], plan=_BASE_PLANS.plan("select_scatter"),
       semantic_variants=_variant_product(
           _vspec("pos", {"index": "representative_legal_values"}, (("first", 0), ("middle", 3), ("late", 7))),
           _axis_variants("SELECT_SCATTER_AXIS", lambda ax: (lambda t, d, ax=ax: [
               torch.ops.aten.select_scatter.default(t.self, t.src, ax, d["pos"]).flatten()]),
                          inputs_by_axis=lambda ax: _select_scatter_axis1_inputs if ax != 0 else None),
       ))

    _slice_scatter_inputs = lambda ax: (lambda d, seed: [
        _small_cuda_randn((d["rows"], d["cols"]), seed),
        _small_cuda_randn((d["length"], d["cols"]) if ax == 0 else (d["rows"], d["length"]), seed, offset=211),
    ])

    op("slice_scatter", kernel=load_kernel("base", "slice_scatter"),
       dims={"rows": 16, "cols": 128, "start": 2, "length": 4},
       params={"SLICE_SCATTER_AXIS": 0, "SLICE_SCATTER_STEP": 1},
       derived={"end": "start + length * SLICE_SCATTER_STEP", "total": "rows * cols"},
       tensors=[f32("self", ("rows", "cols")), f32("src", ("length", "cols"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.slice_scatter.default(t.self, t.src, 0, d["start"], d["end"], d["SLICE_SCATTER_STEP"]).flatten()],
       constraints=[lt("start", "end"), le("end", "rows"), le("end", "cols")], plan=_BASE_PLANS.plan("slice_scatter"),
       semantic_variants=_variant_product(
           _slice_window_variants((("from_zero", 0, 4), ("middle", 2, 4), ("late", 7, 4))),
           tuple(
               {**item, "tag": f"{item['tag']}_step_{step}", "context": {**item["context"], "SLICE_SCATTER_STEP": step},
                "argument_variants": {**item["argument_variants"], "step": "representative_legal_values"},
                "inputs_fn": _slice_scatter_inputs(_axis_from_variant_tag(item["tag"])),
                "expected_fn": (lambda t, d, ax=_axis_from_variant_tag(item["tag"]): [
                    torch.ops.aten.slice_scatter.default(t.self, t.src, ax, d["start"], d["end"], d["SLICE_SCATTER_STEP"]).flatten()])}
               for item in _axis_only_variants("SLICE_SCATTER_AXIS") for step in (1, 2)),
       ))

    def _index_indices(d, pattern):
        row_idx = torch.tensor([d["i0"], d["i1"], d["i2"]], device="cuda")
        col_idx = torch.tensor([d["j0"], d["j1"], d["j2"]], device="cuda")
        return [row_idx] if pattern == 0 else ([None, col_idx] if pattern == 1 else [row_idx, col_idx])

    _INDEX_OVERLOADS = {
        0: (("tensor", "Tensor"), ("hacked_twin", "Tensor_hacked_twin")),
        1: (("tensor", "Tensor"),),
        2: (("tensor", "Tensor"), ("hacked_twin", "Tensor_hacked_twin")),
    }

    op("index", kernel=load_kernel("base", "index_rows"),
       dims={"rows": 32, "cols": 32, "i0": 0, "i1": 5, "i2": 10, "j0": 1, "j1": 7, "j2": 11},
       params={"INDEX_PATTERN": 0},
       derived={"total": "(3 * cols) if INDEX_PATTERN == 0 else ((rows * 3) if INDEX_PATTERN == 1 else 3)"},
       tensors=[f32("x", ("rows", "cols"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.index.Tensor(t.x, [torch.tensor([d["i0"], d["i1"], d["i2"]], device="cuda")]).flatten()],
       constraints=[lt("i0", "rows"), lt("i1", "rows"), lt("i2", "rows"), lt("j0", "cols"), lt("j1", "cols"), lt("j2", "cols")],
       plan=launch("x", out(0), u32("rows"), u32("cols"), u32("i0"), u32("i1"), u32("i2"), u32("j0"), u32("j1"), u32("j2"), u32("INDEX_PATTERN"), threads="total"),
       semantic_variants=_vspec(
           "INDEX_PATTERN", lambda pat, st, ov: {"indices": st},
           [(tag if ov == "Tensor" else f"{tag}_{ov_tag}", pat, st, ov)
            for tag, pat, st in (("first_dim_tensor", 0, "first_dim_tensor"),
                                 ("second_dim_tensor_with_none", 1, "second_dim_tensor_with_none"),
                                 ("paired_tensor_indices", 2, "paired_tensor_indices"))
            for ov_tag, ov in _INDEX_OVERLOADS[pat]],
           spec="shape_family", overload=lambda pat, st, ov: ov,
           expected=lambda pat, st, ov: (lambda t, d, pat=pat, ov=ov: [
               getattr(torch.ops.aten.index, ov)(t.x, _index_indices(d, pat)).flatten()]),
       ))

    _INDEX_PUT_VALUE_CASES = {
        0: (("values_exact", 0, (3, "cols"), "exact_shape"), ("values_last_dim", 1, ("cols",), "broadcast_last_dim"),
            ("values_last_dim_keepdim", 1, (1, "cols"), "broadcast_last_dim_keepdim"),
            ("values_first_dim_keepdim", 2, (3, 1), "broadcast_first_dim_keepdim"),
            ("values_scalar", 3, (), "broadcast_scalar_tensor")),
        1: (("values_exact", 0, ("rows", 3), "exact_shape"), ("values_last_dim", 1, (3,), "broadcast_last_dim"),
            ("values_last_dim_keepdim", 1, (1, 3), "broadcast_last_dim_keepdim"),
            ("values_first_dim_keepdim", 2, ("rows", 1), "broadcast_first_dim_keepdim"),
            ("values_scalar", 3, (), "broadcast_scalar_tensor")),
        2: (("values_exact", 0, (3,), "exact_shape"), ("values_scalar_keepdim", 3, (1,), "broadcast_scalar_keepdim"),
            ("values_scalar", 3, (), "broadcast_scalar_tensor")),
    }

    _INDEX_PUT_OVERLOADS = {
        0: (("default", "default"), ("hacked_twin", "hacked_twin")),
        1: (("default", "default"),),
        2: (("default", "default"), ("hacked_twin", "hacked_twin")),
    }

    _shape_from_dims = lambda shape, d: tuple(d[x] if isinstance(x, str) else x for x in shape)

    op("index_put", kernel=load_kernel("base", "index_put_rows"),
       dims={"rows": 32, "cols": 32, "i0": 0, "i1": 5, "i2": 10, "j0": 1, "j1": 7, "j2": 11},
       params={"INDEX_PUT_PATTERN": 0, "INDEX_PUT_VALUE_MODE": 0, "INDEX_PUT_ACCUMULATE": 0},
       derived={"total": "rows * cols"},
       tensors=[f32("x", ("rows", "cols")), f32("values", (3, "cols"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.index_put.default(
           t.x, [torch.tensor([d["i0"], d["i1"], d["i2"]], device="cuda")],
           t.values, bool(d.get("INDEX_PUT_ACCUMULATE", 0))).flatten()],
       constraints=[lt("i0", "rows"), lt("i1", "rows"), lt("i2", "rows"), lt("j0", "cols"), lt("j1", "cols"), lt("j2", "cols"),
                    c("i0 != i1"), c("i0 != i2"), c("i1 != i2"), c("j0 != j1"), c("j0 != j2"), c("j1 != j2")],
       plan=launch("x", "values", out(0), u32("rows"), u32("cols"), u32("i0"), u32("i1"), u32("i2"),
                   u32("j0"), u32("j1"), u32("j2"), u32("INDEX_PUT_PATTERN"), u32("INDEX_PUT_VALUE_MODE"),
                   i32("INDEX_PUT_ACCUMULATE"), threads="total"),
       semantic_variants=_vspec(
           ("INDEX_PUT_PATTERN", "INDEX_PUT_VALUE_MODE", "INDEX_PUT_ACCUMULATE"),
           lambda p, vm, acc, ist, vst, n, vsh, ov: {"indices": ist, "values": vst, "accumulate": n},
           [(f"{pt}_{vt}_accumulate_{n}" if ov == "default" else f"{pt}_{vt}_accumulate_{n}_{ot}",
             p, vm, int(val), ist, vst, n, vsh, ov)
            for pt, p, ist in (("first_dim_tensor", 0, "first_dim_tensor"),
                               ("second_dim_tensor_with_none", 1, "second_dim_tensor_with_none"),
                               ("paired_tensor_indices", 2, "paired_tensor_indices"))
            for vt, vm, vsh, vst in _INDEX_PUT_VALUE_CASES[p]
            for n, val in (("false", False), ("true", True))
            for ot, ov in _INDEX_PUT_OVERLOADS[p]],
           spec="runtime_flags+shape_family", overload=lambda p, vm, acc, ist, vst, n, vsh, ov: ov,
           inputs=lambda p, vm, acc, ist, vst, n, vsh, ov: (lambda d, seed, vsh=vsh: [
               _small_cuda_randn((d["rows"], d["cols"]), seed),
               _small_cuda_randn(_shape_from_dims(vsh, d), seed, offset=29)]),
           expected=lambda p, vm, acc, ist, vst, n, vsh, ov: (lambda t, d, p=p, acc=bool(acc), ov=ov: [
               getattr(torch.ops.aten.index_put, ov)(t.x, _index_indices(d, p), t.values, acc).flatten()]),
       ))

    op("nonzero", kernel=load_kernel("base", "nonzero_1d"), dims={}, tensors=[f32("x", 1024)], outputs=[f32_out("out0", 100)],
       expected=lambda t, d: [torch.ops.aten.nonzero.default((t.x[:100] > 0).float()).float().flatten()],
       plan=launch("x", out(0), u32("n"), u32(100), grid=[1], block=1))

    _masked_scatter_self, _masked_scatter_mask, _masked_scatter_source = f32("self", ("d0", "d1")), bool_("mask", ("d0", "d1")), f32("source", ("total",))

    op("masked_scatter", kernel=load_kernel("base", "masked_scatter"), dims={"d0": 8, "d1": 16},
       derived={"total": "d0*d1"}, params={"MASKED_SCATTER_MASK_BCAST": 0},
       tensors=[_masked_scatter_self, _masked_scatter_mask, _masked_scatter_source],
       outputs=[f32_out("out0", ("d0", "d1"))],
       expected=lambda t, d: [torch.ops.aten.masked_scatter.default(t.self, t.mask, t.source).flatten()],
       plan=launch("self", "mask", "source", out(0), u32("MASKED_SCATTER_MASK_BCAST"), u32("d0"), u32("d1"), threads="total"),
       semantic_variants=tuple(
           {"tag": tag, "context": {"MASKED_SCATTER_MASK_BCAST": mm}, "argument_variants": {"mask": ms},
            "broadcast_states": {"MASKED_SCATTER_MASK_BCAST": ms},
            "inputs_fn": (lambda d, seed, ms=ms: [
                _tensor_for_shape(_masked_scatter_self, (d["d0"], d["d1"]), seed + 101),
                _broadcast_tensor(_masked_scatter_mask, ms, d, seed + 211),
                _tensor_for_shape(_masked_scatter_source, (d["d0"] * d["d1"],), seed + 307)]),
            "specialization": _broadcast_specialization(mm)}
           for tag, ms, mm in (
               ("same_shape", "same_shape", 0), ("mask_last_dim", "broadcast_last_dim", 1),
               ("mask_last_dim_keepdim", "broadcast_last_dim_keepdim", 1),
               ("mask_first_dim", "broadcast_first_dim_keepdim", 2), ("mask_all_keepdim", "broadcast_all_keepdim", 3),
               ("mask_scalar_keepdim", "broadcast_scalar_keepdim", 3), ("mask_scalar_tensor", "broadcast_scalar_tensor", 3),
           )
       ))

    def _embedding_dense_bwd_inputs(has_padding):
        def _inputs(d, seed):
            grad, indices = OPS["embedding_dense_backward"]["inputs"](d, seed)
            repeated = torch.arange(d["grad_rows"], device=indices.device, dtype=indices.dtype) % max(1, min(8, d["num_weights"]))
            if has_padding and repeated.numel():
                repeated[::5] = 0
            return [grad, repeated]
        return _inputs

    op("embedding_dense_backward", kernel=load_kernel("base", "embedding_dense_bwd"),
       dims={"grad_rows": 32, "num_weights": 100, "cols": 32},
       params={"EMBED_BWD_PADDING_IDX": -1, "EMBED_BWD_SCALE_FREQ": 0}, derived={"total": "num_weights * cols"},
       tensors=[f32("grad", ("grad_rows", "cols")), i64("indices", "grad_rows", legal=index("num_weights"))],
       outputs=[f32_out("out0", ("num_weights", "cols"))],
       expected=lambda t, d: [torch.ops.aten.embedding_dense_backward.default(
           t.grad, t.indices, d["num_weights"], d["EMBED_BWD_PADDING_IDX"], bool(d["EMBED_BWD_SCALE_FREQ"])).flatten()],
       plan=_BASE_PLANS.plan("embedding_dense_bwd"),
       semantic_variants=_variant_product(
           _vspec("num_weights", {"num_weights": "representative_legal_values"},
                  (("small_vocab", 16), ("default_vocab", 100), ("larger_vocab", 257)), spec="shape_family"),
           _vspec(("EMBED_BWD_PADDING_IDX", "EMBED_BWD_SCALE_FREQ"),
                  lambda pidx, sf, pst, sg: {"padding_idx": pst, "scale_grad_by_freq": _tf(sg)},
                  [(f"padding_{ptag}_scale_grad_by_freq_{_tf(sg)}", pidx, int(sg), pst, sg)
                   for ptag, pidx, pst in (("none", -1, "default_no_padding"), ("zero", 0, "representative_legal_values"))
                   for sg in (False, True)],
                  inputs=lambda pidx, *_: _embedding_dense_bwd_inputs(pidx == 0),
                  expected=lambda pidx, sf, pst, sg: (lambda t, d, pidx=pidx, sg=sg: [
                      torch.ops.aten.embedding_dense_backward.default(t.grad, t.indices, d["num_weights"], pidx, sg).flatten()])),
       ))

    def _batch_norm_legit_variants(name):
        can_train = name == "_native_batch_norm_legit"
        extra = (("eval", {"BN_TRAINING": 0}, {"training": "false"}, False),
                 ("train", {"BN_TRAINING": 1}, {"training": "true"}, True)) if can_train else (("", {"BN_TRAINING": 0}, {}, False),)
        fn = (torch.ops.aten._native_batch_norm_legit.default if can_train
              else torch.ops.aten._native_batch_norm_legit_no_training.default)
        def _call(t, d, hw, hb, tr):
            args = (t.x, t.weight if hw else None, t.bias if hb else None, t.mean.clone(), t.var.clone())
            res = fn(*args, bool(tr), d["momentum"], d["eps"]) if can_train else fn(*args, d["momentum"], d["eps"])
            return [res[0].flatten()]
        return _variant_product(
            _opt_variants(
                "native_batch_norm", ("x",), (("weight", "BN_HAS_WEIGHT", "weight"), ("bias", "BN_HAS_BIAS", "bias")),
                _call, tail_names=("mean", "var"), extra_flags=extra, extra_first=True,
                tag_fn=lambda f, ex, _: ((f"{ex[0]}_" if can_train else "")
                                         + f"{'weight' if f[0] else 'no_weight'}_{'bias' if f[1] else 'no_bias'}")),
            _BATCH_NORM_NUMERIC_VARIANTS,
        )

    for _name, _aten_fn in [
        ("_native_batch_norm_legit", lambda t, d: [torch.ops.aten._native_batch_norm_legit.default(
            t.x, t.weight, t.bias, t.mean, t.var, False, d["momentum"], d["eps"])[0].flatten()]),
        ("_native_batch_norm_legit_no_training", lambda t, d: [torch.ops.aten._native_batch_norm_legit_no_training.default(
            t.x, t.weight, t.bias, t.mean, t.var, d["momentum"], d["eps"])[0].flatten()]),
    ]:
        op(_name, kernel=_BATCH_NORM_KERNEL, dims={"N": 8, "C": 32, "H": 16, "W": 32},
           params={"momentum": 0.1, "eps": 1e-5}, derived={"HW": "H * W", "total": "N * C * HW"},
           tensors=[f32("x", ("N", "C", "H", "W")), f32("weight", "C"), f32("bias", "C"), f32("mean", "C"), f32_pos("var", "C")],
           outputs=[f32_out("out0", "total")], expected=_aten_fn, atol=1e-4, fuzz_rtol=1e-3,
           plan={"steps": [
               _batch_norm_step(hw, hb, True, tr, save_outputs=False,
                                when=f"BN_TRAINING == {int(tr)} and BN_HAS_WEIGHT == {int(hw)} and BN_HAS_BIAS == {int(hb)}")
               for tr in ((False, True) if _name == "_native_batch_norm_legit" else (False,))
               for hw in (False, True) for hb in (False, True)]},
           semantic_variants=_batch_norm_legit_variants(_name))

    op("_native_batch_norm_legit_no_stats", kernel=_BATCH_NORM_KERNEL,
       dims={"N": 8, "C": 32, "H": 16, "W": 32}, params={"momentum": 0.1, "eps": 1e-5},
       derived={"HW": "H * W", "total": "N * C * HW"},
       tensors=[_sensitive_f32("x", ("N", "C", "H", "W")), _sensitive_f32("weight", "C"), _sensitive_f32("bias", "C")],
       outputs=[f32_out("out", "total"), f32_out("save_mean", "C"), f32_out("save_rstd", "C")],
       expected=lambda t, d: [item.flatten() if idx == 0 else item for idx, item in enumerate(
           torch.ops.aten._native_batch_norm_legit.no_stats(t.x, t.weight, t.bias, True, d["momentum"], d["eps"]))],
       atol=1e-3, fuzz_rtol=1e-3,
       plan={"steps": [
           _batch_norm_step(hw, hb, False, True, save_outputs=True,
                            when=f"BN_HAS_WEIGHT == {int(hw)} and BN_HAS_BIAS == {int(hb)}")
           for hw in (False, True) for hb in (False, True)]},
       semantic_variants=_variant_product(
           _opt_variants(
               "native_batch_norm", ("x",),
               (("weight", "BN_HAS_WEIGHT", "weight"), ("bias", "BN_HAS_BIAS", "bias")),
               lambda t, d, hw, hb: (lambda res: [res[0].flatten(), res[1], res[2]])(
                   torch.ops.aten._native_batch_norm_legit.no_stats(
                       t.x, t.weight if hw else None, t.bias if hb else None, True, d["momentum"], d["eps"])),
               extra_flags=(("", {}, {"training": "true"}),), overload="no_stats",
               tag_fn=lambda f, *_: f"{'weight' if f[0] else 'no_weight'}_{'bias' if f[1] else 'no_bias'}"),
           _BATCH_NORM_NUMERIC_VARIANTS,
       ))

    _MASK3_ALL = (
        (False, False, False), (False, False, True), (False, True, False), (False, True, True),
        (True, False, False), (True, False, True), (True, True, False), (True, True, True),
    )

    def _convolution_backward_inputs(dilation, transposed, output_padding, groups):
        def _inputs(d, seed):
            eff_h = ((d["kH"] - 1) * dilation[0]) + 1
            eff_w = ((d["kW"] - 1) * dilation[1]) + 1
            if transposed:
                oh = ((d["H"] - 1) * d["stride"] - (2 * d["pad"]) + eff_h + output_padding)
                ow = ((d["W"] - 1) * d["stride"] - (2 * d["pad"]) + eff_w + output_padding)
                ws = (d["Ci"], d["Co"] // groups, d["kH"], d["kW"])
            else:
                oh = ((d["H"] + (2 * d["pad"]) - eff_h) // d["stride"]) + 1
                ow = ((d["W"] + (2 * d["pad"]) - eff_w) // d["stride"]) + 1
                ws = (d["Co"], d["Ci"] // groups, d["kH"], d["kW"])
            return [_small_cuda_randn((d["N"], d["Co"], oh, ow), seed, offset=401),
                    _small_cuda_randn((d["N"], d["Ci"], d["H"], d["W"]), seed, offset=419),
                    _small_cuda_randn(ws, seed, offset=443)]
        return _inputs

    op("convolution_backward",
       kernel=[load_kernel("base", "conv2d_bwd_input"), load_kernel("base", "conv2d_bwd_weight"), load_kernel("base", "conv2d_bwd_bias")],
       dims={"N": dim(1, values=(1,)), "Ci": dim(8, values=(8,)), "H": dim(16, values=(16,)), "W": dim(16, values=(16,)),
             "Co": dim(8, values=(8,)), "kH": dim(3, values=(3,)), "kW": dim(3, values=(3,)),
             "pad": dim(1, values=(1,)), "stride": dim(2, values=(2,))},
       params={"CONV_BWD_DH": 1, "CONV_BWD_DW": 1, "CONV_BWD_TRANSPOSED": 0, "CONV_BWD_OUTPUT_PADDING": 0,
               "CONV_BWD_GROUPS": 1, "CONV_BWD_MASK_INPUT": 1, "CONV_BWD_MASK_WEIGHT": 1, "CONV_BWD_MASK_BIAS": 1},
       derived={"effH": "((kH - 1) * CONV_BWD_DH) + 1", "effW": "((kW - 1) * CONV_BWD_DW) + 1",
                "outH": "(((H - 1) * stride - (2 * pad) + effH + CONV_BWD_OUTPUT_PADDING) if CONV_BWD_TRANSPOSED else (((H + (2 * pad) - effH) // stride) + 1))",
                "outW": "(((W - 1) * stride - (2 * pad) + effW + CONV_BWD_OUTPUT_PADDING) if CONV_BWD_TRANSPOSED else (((W + (2 * pad) - effW) // stride) + 1))",
                "total_input": "N * Ci * H * W", "total_weight": "Ci * (Co // CONV_BWD_GROUPS) * kH * kW"},
       tensors=[_stable_f32("grad_out", ("N", "Co", "outH", "outW"), legal=finite(), stable=_STABLE_CONVOLUTION_BACKWARD),
                _stable_f32("input", ("N", "Ci", "H", "W"), legal=finite(), stable=_STABLE_CONVOLUTION_BACKWARD),
                _stable_f32("weight", ("Co", "Ci", "kH", "kW"), legal=finite(), stable=_STABLE_CONVOLUTION_BACKWARD)],
       outputs=[f32_out("grad_input", ("N", "Ci", "H", "W")), f32_out("grad_weight", "total_weight"), f32_out("grad_bias", "Co")],
       expected=lambda t, d: list(torch.ops.aten.convolution_backward.default(
           t.grad_out, t.input, t.weight, [d["Co"]], [d["stride"], d["stride"]], [d["pad"], d["pad"]],
           [d["CONV_BWD_DH"], d["CONV_BWD_DW"]], bool(d["CONV_BWD_TRANSPOSED"]),
           [d["CONV_BWD_OUTPUT_PADDING"], d["CONV_BWD_OUTPUT_PADDING"]], d["CONV_BWD_GROUPS"],
           [bool(d["CONV_BWD_MASK_INPUT"]), bool(d["CONV_BWD_MASK_WEIGHT"]), bool(d["CONV_BWD_MASK_BIAS"])])),
       constraints=[le("effH", "H + 2 * pad"), le("effW", "W + 2 * pad"),
                    divides("CONV_BWD_GROUPS", "Ci"), divides("CONV_BWD_GROUPS", "Co"), "CONV_BWD_OUTPUT_PADDING < stride"],
       atol=1e-2, rtol=1e-2, fuzz_rtol=1e-2, plan=_BASE_PLANS.plan("conv2d_bwd"),
       semantic_variants=_variant_product(
           _vspec("pad", {"padding": "representative_legal_values"}, (("pad_0", 0), ("pad_1", 1), ("pad_2", 2)), spec="shape_family"),
           _vspec(
               lambda dl, ds, tr, opad, os, gr, gs, mask: {
                   "CONV_BWD_DH": dl[0], "CONV_BWD_DW": dl[1], "CONV_BWD_TRANSPOSED": int(tr),
                   "CONV_BWD_OUTPUT_PADDING": opad, "CONV_BWD_GROUPS": gr,
                   "CONV_BWD_MASK_INPUT": int(mask[0]), "CONV_BWD_MASK_WEIGHT": int(mask[1]), "CONV_BWD_MASK_BIAS": int(mask[2])},
               lambda dl, ds, tr, opad, os, gr, gs, mask: {
                   "bias_sizes": "representative_legal_values", "stride": "representative_legal_values",
                   "dilation": ds, "transposed": _tf(tr), "output_padding": os, "groups": gs, "output_mask": _mask_tag(mask)},
               [(f"{tag}_{_mask_tag(mask)}", dl, ds, tr, opad, os, gr, gs, mask)
                for tag, dl, ds, tr, opad, os, gr, gs, masks in (
                    ("regular", (1, 1), "default_unit", False, 0, "default_zero", 1, "default_one", _MASK3_ALL),
                    ("dilated", (2, 2), "representative_legal_values", False, 0, "default_zero", 1, "default_one", ((True, True, True),)),
                    ("grouped", (1, 1), "default_unit", False, 0, "default_zero", 2, "representative_legal_values", ((True, True, True),)),
                    ("transposed", (1, 1), "default_unit", True, 1, "representative_legal_values", 1, "default_one", ((True, True, True),)))
                for mask in masks],
               inputs=lambda dl, ds, tr, opad, os, gr, gs, mask: _convolution_backward_inputs(dl, tr, opad, gr),
               expected=lambda dl, ds, tr, opad, os, gr, gs, mask: (lambda t, d, dl=list(dl), tr=tr, opad=opad, gr=gr, mask=list(mask): list(
                   torch.ops.aten.convolution_backward.default(
                       t.grad_out, t.input, t.weight, [d["Co"]], [d["stride"], d["stride"]], [d["pad"], d["pad"]],
                       dl, tr, [opad, opad], gr, mask))),
           ),
       ))

    _POOL3D_SHAPE_VARIANTS = _vspec(
        ("KD", "KH", "KW", "SD", "SH", "SW", "PD", "PH", "PW"),
        {"kernel_size": "representative_legal_values", "stride": "representative_legal_values", "padding": "representative_legal_values"},
        (("cube_stride2_no_pad", 2, 2, 2, 2, 2, 2, 0, 0, 0), ("asymmetric_kernel_stride", 2, 3, 2, 1, 2, 2, 0, 0, 0),
         ("padded_stride1", 3, 3, 3, 1, 1, 1, 1, 1, 1), ("asymmetric_padding", 3, 3, 3, 2, 2, 2, 0, 1, 1)),
        spec="shape_family",
    )

    op("avg_pool3d", kernel=load_kernel("base", "avg_pool3d"),
       dims={"N": 4, "C": 16, "D": 16, "H": 16, "W": 32,
             "KD": dim(2, min=1), "KH": dim(2, min=1), "KW": dim(2, min=1),
             "SD": dim(2, min=1), "SH": dim(2, min=1), "SW": dim(2, min=1),
             "PD": dim(0, min=0), "PH": dim(0, min=0), "PW": dim(0, min=0)},
       params={"AVG_POOL3D_CEIL_MODE": 0, "AVG_POOL3D_COUNT_INCLUDE_PAD": 1, "AVG_POOL3D_DIVISOR_OVERRIDE": 0},
       derived={"OD": "((D + (2 * PD) - KD + SD - 1) // SD) + 1",
                "OH": "((H + (2 * PH) - KH + SH - 1) // SH) + 1",
                "OW": "((W + (2 * PW) - KW + SW - 1) // SW) + 1", "total": "N * C * OD * OH * OW"},
       tensors=[f32("x", ("N", "C", "D", "H", "W"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.avg_pool3d.default(
           t.x, [d["KD"], d["KH"], d["KW"]], [d["SD"], d["SH"], d["SW"]], [d["PD"], d["PH"], d["PW"]],
           bool(d.get("AVG_POOL3D_CEIL_MODE", 0)), bool(d.get("AVG_POOL3D_COUNT_INCLUDE_PAD", 1)),
           None if int(d.get("AVG_POOL3D_DIVISOR_OVERRIDE", 0)) <= 0 else int(d["AVG_POOL3D_DIVISOR_OVERRIDE"])).flatten()],
       constraints=[le("KD", "D + 2 * PD"), le("KH", "H + 2 * PH"), le("KW", "W + 2 * PW"),
                    le("2 * PD", "KD"), le("2 * PH", "KH"), le("2 * PW", "KW")],
       plan=_BASE_PLANS.plan("avg_pool3d"),
       semantic_variants=_variant_product(_POOL3D_SHAPE_VARIANTS, _avg_pool_modes("AVG_POOL3D", 11)))

    op("max_pool3d_with_indices", kernel=load_kernel("base", "max_pool3d"),
       dims={"N": 4, "C": 16, "D": 16, "H": 16, "W": 32,
             "KD": dim(2, min=1), "KH": dim(2, min=1), "KW": dim(2, min=1),
             "SD": dim(2, min=1), "SH": dim(2, min=1), "SW": dim(2, min=1),
             "PD": dim(0, min=0), "PH": dim(0, min=0), "PW": dim(0, min=0)},
       params={"MAX_POOL3D_DD": 1, "MAX_POOL3D_DH": 1, "MAX_POOL3D_DW": 1, "MAX_POOL3D_CEIL_MODE": 0},
       derived={"OD": "D + (2 * PD)", "OH": "H + (2 * PH)", "OW": "W + (2 * PW)", "total": "N * C * OD * OH * OW"},
       tensors=[f32("x", ("N", "C", "D", "H", "W"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.max_pool3d_with_indices.default(
           t.x, [d["KD"], d["KH"], d["KW"]], [d["SD"], d["SH"], d["SW"]], [d["PD"], d["PH"], d["PW"]],
           [d["MAX_POOL3D_DD"], d["MAX_POOL3D_DH"], d["MAX_POOL3D_DW"]], bool(d.get("MAX_POOL3D_CEIL_MODE", 0)))[0].flatten()],
       constraints=[le("((KD - 1) * MAX_POOL3D_DD) + 1", "D + 2 * PD"), le("((KH - 1) * MAX_POOL3D_DH) + 1", "H + 2 * PH"),
                    le("((KW - 1) * MAX_POOL3D_DW) + 1", "W + 2 * PW"), le("2 * PD", "KD"), le("2 * PH", "KH"), le("2 * PW", "KW")],
       plan=_BASE_PLANS.plan("max_pool3d"),
       semantic_variants=_variant_product(
           _POOL3D_SHAPE_VARIANTS,
           _max_pool_modes(
               "MAX_POOL3D", ("MAX_POOL3D_DD", "MAX_POOL3D_DH", "MAX_POOL3D_DW"),
               lambda cm, dil: (lambda t, d, cm=cm, dil=list(dil): [
                   torch.ops.aten.max_pool3d_with_indices.default(
                       t.x, [d["KD"], d["KH"], d["KW"]], [d["SD"], d["SH"], d["SW"]],
                       [d["PD"], d["PH"], d["PW"]], dil, cm)[0].flatten()])),
       ))

    _PAD1D_VARIANTS = _vspec(("padL", "padR"), {"padding": "representative_legal_values"},
                             (("no_pad", 0, 0), ("symmetric", 2, 2), ("asymmetric", 1, 3)), spec="shape_family")

    _PAD2D_VARIANTS = _vspec(("padL", "padR", "padT", "padB"), {"padding": "representative_legal_values"},
                             (("no_pad", 0, 0, 0, 0), ("symmetric", 2, 2, 2, 2), ("asymmetric", 1, 3, 2, 0)), spec="shape_family")

    _PAD3D_VARIANTS = _vspec(("padL", "padR", "padT", "padB", "padF", "padK"), {"padding": "representative_legal_values"},
                             (("no_pad", 0, 0, 0, 0, 0, 0), ("symmetric", 1, 1, 1, 1, 1, 1), ("asymmetric", 1, 2, 0, 1, 2, 0)), spec="shape_family")

    op("reflection_pad1d", kernel=load_kernel("base", "reflection_pad1d"),
       dims={"N": 8, "C": 32, "L": 128, "padL": dim(3, min=0), "padR": dim(3, min=0)},
       derived={"outL": "L + padL + padR", "total": "N * C * outL"},
       tensors=[f32("x", ("N", "C", "L"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.reflection_pad1d.default(t.x, [d["padL"], d["padR"]]).flatten()],
       constraints=[lt("padL", "L"), lt("padR", "L")],
       plan=launch("x", out(0), u32("N"), u32("C"), u32("L"), u32("outL"), u32("padL"), threads="total"),
       semantic_variants=_PAD1D_VARIANTS)

    op("reflection_pad2d", kernel=load_kernel("base", "reflection_pad2d"),
       dims={"N": 8, "C": 32, "H": 32, "W": 64, "padL": dim(2, min=0), "padR": dim(2, min=0), "padT": dim(2, min=0), "padB": dim(2, min=0)},
       derived={"outH": "H + padT + padB", "outW": "W + padL + padR", "total": "N * C * outH * outW"},
       tensors=[f32("x", ("N", "C", "H", "W"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.reflection_pad2d.default(t.x, [d["padL"], d["padR"], d["padT"], d["padB"]]).flatten()],
       constraints=[lt("padL", "W"), lt("padR", "W"), lt("padT", "H"), lt("padB", "H")],
       plan=launch("x", out(0), u32("N"), u32("C"), u32("H"), u32("W"), u32("outH"), u32("outW"), u32("padT"), u32("padL"), threads="total"),
       semantic_variants=_PAD2D_VARIANTS)

    op("reflection_pad3d", kernel=load_kernel("base", "reflection_pad3d"),
       dims={"N": 4, "C": 16, "D": 16, "H": 16, "W": 32,
             "padL": dim(1, min=0), "padR": dim(1, min=0), "padT": dim(1, min=0), "padB": dim(1, min=0), "padF": dim(1, min=0), "padK": dim(1, min=0)},
       derived={"outD": "D + padF + padK", "outH": "H + padT + padB", "outW": "W + padL + padR", "total": "N * C * outD * outH * outW"},
       tensors=[f32("x", ("N", "C", "D", "H", "W"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.reflection_pad3d.default(t.x, [d["padL"], d["padR"], d["padT"], d["padB"], d["padF"], d["padK"]]).flatten()],
       constraints=[lt("padF", "D"), lt("padK", "D"), lt("padT", "H"), lt("padB", "H"), lt("padL", "W"), lt("padR", "W")],
       plan=launch("x", out(0), u32("N"), u32("C"), u32("D"), u32("H"), u32("W"), u32("outD"), u32("outH"), u32("outW"), u32("padL"), u32("padT"), u32("padF"), threads="total"),
       semantic_variants=_PAD3D_VARIANTS)

    op("replication_pad2d", kernel=load_kernel("base", "replication_pad2d"),
       dims={"N": 8, "C": 32, "H": 32, "W": 64, "padL": dim(2, min=0), "padR": dim(2, min=0), "padT": dim(2, min=0), "padB": dim(2, min=0)},
       derived={"outH": "H + padT + padB", "outW": "W + padL + padR", "total": "N * C * outH * outW"},
       tensors=[f32("x", ("N", "C", "H", "W"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.replication_pad2d.default(t.x, [d["padL"], d["padR"], d["padT"], d["padB"]]).flatten()],
       plan=launch("x", out(0), u32("N"), u32("C"), u32("H"), u32("W"), u32("outH"), u32("outW"), u32("padT"), u32("padL"), threads="total"),
       semantic_variants=_PAD2D_VARIANTS)

    op("replication_pad3d", kernel=load_kernel("base", "replication_pad3d"),
       dims={"N": 4, "C": 16, "D": 16, "H": 16, "W": 32,
             "padL": dim(1, min=0), "padR": dim(1, min=0), "padT": dim(1, min=0), "padB": dim(1, min=0), "padF": dim(1, min=0), "padK": dim(1, min=0)},
       derived={"outD": "D + padF + padK", "outH": "H + padT + padB", "outW": "W + padL + padR", "total": "N * C * outD * outH * outW"},
       tensors=[f32("x", ("N", "C", "D", "H", "W"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.replication_pad3d.default(t.x, [d["padL"], d["padR"], d["padT"], d["padB"], d["padF"], d["padK"]]).flatten()],
       plan=launch("x", out(0), u32("N"), u32("C"), u32("D"), u32("H"), u32("W"), u32("outD"), u32("outH"), u32("outW"), u32("padL"), u32("padT"), u32("padF"), threads="total"),
       semantic_variants=_PAD3D_VARIANTS)

    def _upsample_scales_av(use_scale, overload):
        return {
            "output_size": "absent" if use_scale else "representative_legal_values",
            **({"scale_factors": "present" if use_scale else "absent"} if overload == "vec"
               else {"scales_h": "present" if use_scale else "absent", "scales_w": "present" if use_scale else "absent"}),
        }

    def _upsample_nearest2d_expected(use_scale, overload):
        sh_k, sw_k = "UPSAMPLE_NEAREST2D_SCALE_H", "UPSAMPLE_NEAREST2D_SCALE_W"
        if overload == "default":
            return lambda t, d: [torch.ops.aten.upsample_nearest2d.default(
                t.x, [d["oH"], d["oW"]],
                float(d[sh_k]) if use_scale else None, float(d[sw_k]) if use_scale else None).flatten()]
        if use_scale:
            return lambda t, d: [torch.ops.aten.upsample_nearest2d.vec(t.x, None, [float(d[sh_k]), float(d[sw_k])]).flatten()]
        return lambda t, d: [torch.ops.aten.upsample_nearest2d.vec(t.x, [d["oH"], d["oW"]], None).flatten()]

    op("upsample_nearest2d", kernel=load_kernel("base", "upsample_nearest2d"),
       dims={"N": 4, "C": 16, "iH": 16, "iW": 32, "oH": 32, "oW": 64},
       params={"UPSAMPLE_NEAREST2D_USE_SCALE_FACTORS": 0, "UPSAMPLE_NEAREST2D_SCALE_H": 2.0, "UPSAMPLE_NEAREST2D_SCALE_W": 2.0},
       derived={"total": "N * C * oH * oW"},
       # Spatial input must be >= 2: size-fuzz otherwise emits 1x1 inputs, which the
       # downsample variant (scale 0.75) maps to a 0-size output that aten rejects.
       constraints=[ge("iH", "2"), ge("iW", "2")],
       tensors=[f32("x", ("N", "C", "iH", "iW"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.upsample_nearest2d.vec(t.x, [d["oH"], d["oW"]], None).flatten()],
       plan=launch("x", out(0), u32("N"), u32("C"), u32("iH"), u32("iW"), u32("oH"), u32("oW"),
                   i32("UPSAMPLE_NEAREST2D_USE_SCALE_FACTORS"),
                   f32_scalar("UPSAMPLE_NEAREST2D_SCALE_H"), f32_scalar("UPSAMPLE_NEAREST2D_SCALE_W"), threads="total"),
       semantic_variants=_vspec(
           lambda us, sh, sw, oh, ow, ov: {
               "UPSAMPLE_NEAREST2D_USE_SCALE_FACTORS": int(us),
               "UPSAMPLE_NEAREST2D_SCALE_H": sh, "UPSAMPLE_NEAREST2D_SCALE_W": sw, "oH": oh, "oW": ow},
           lambda us, sh, sw, oh, ow, ov: _upsample_scales_av(us, ov),
           [(tag if ov == "vec" else f"{tag}_default_overload", us, sh, sw, oh, ow, ov)
            for tag, us, sh, sw, oh, ow in (
                ("output_size", False, 2.0, 2.0, 32, 64),
                ("scale_factors_fractional", True, 2.25, 1.75, 36, 56),
                ("scale_factors_downsample", True, 0.75, 0.75, 12, 24))
            for ov in ("vec", "default")],
           overload=lambda us, sh, sw, oh, ow, ov: "default" if ov == "default" else None,
           expected=lambda us, sh, sw, oh, ow, ov: _upsample_nearest2d_expected(us, ov),
       ))

    def _upsample_bilinear2d_expected(ac, use_scale, overload):
        sh_k, sw_k = "UPSAMPLE_BILINEAR2D_SCALE_H", "UPSAMPLE_BILINEAR2D_SCALE_W"
        if overload == "default":
            return lambda t, d: [torch.ops.aten.upsample_bilinear2d.default(
                t.x, [d["oH"], d["oW"]], ac,
                float(d[sh_k]) if use_scale else None, float(d[sw_k]) if use_scale else None).flatten()]
        if use_scale:
            return lambda t, d: [torch.ops.aten.upsample_bilinear2d.vec(t.x, None, ac, [float(d[sh_k]), float(d[sw_k])]).flatten()]
        return lambda t, d: [torch.ops.aten.upsample_bilinear2d.vec(t.x, [d["oH"], d["oW"]], ac, None).flatten()]

    op("upsample_bilinear2d", kernel=load_kernel("base", "upsample_bilinear2d"),
       dims={"N": 4, "C": 16, "iH": 16, "iW": 32, "oH": 32, "oW": 64},
       params={"UPSAMPLE_BILINEAR2D_ALIGN_CORNERS": 0, "UPSAMPLE_BILINEAR2D_USE_SCALE_FACTORS": 0,
               "UPSAMPLE_BILINEAR2D_SCALE_H": 2.0, "UPSAMPLE_BILINEAR2D_SCALE_W": 2.0},
       derived={"total": "N * C * oH * oW"},
       # See upsample_nearest2d: keep spatial input >= 2 so the downsample variant
       # never produces a 0-size output that aten rejects.
       constraints=[ge("iH", "2"), ge("iW", "2")],
       tensors=[f32("x", ("N", "C", "iH", "iW"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.upsample_bilinear2d.vec(
           t.x, [d["oH"], d["oW"]], bool(d.get("UPSAMPLE_BILINEAR2D_ALIGN_CORNERS", 0)), None).flatten()],
       atol=1e-3, rtol=1e-2, fuzz_rtol=1e-2,
       plan=launch("x", out(0), u32("N"), u32("C"), u32("iH"), u32("iW"), u32("oH"), u32("oW"),
                   i32("UPSAMPLE_BILINEAR2D_ALIGN_CORNERS"), i32("UPSAMPLE_BILINEAR2D_USE_SCALE_FACTORS"),
                   f32_scalar("UPSAMPLE_BILINEAR2D_SCALE_H"), f32_scalar("UPSAMPLE_BILINEAR2D_SCALE_W"), threads="total"),
       semantic_variants=_vspec(
           lambda ac, us, sh, sw, oh, ow, ov: {
               "UPSAMPLE_BILINEAR2D_ALIGN_CORNERS": int(ac),
               "UPSAMPLE_BILINEAR2D_USE_SCALE_FACTORS": int(us),
               "UPSAMPLE_BILINEAR2D_SCALE_H": sh, "UPSAMPLE_BILINEAR2D_SCALE_W": sw, "oH": oh, "oW": ow},
           lambda ac, us, sh, sw, oh, ow, ov: {"align_corners": _tf(ac), **_upsample_scales_av(us, ov)},
           [(f"{st}_align_corners_{_tf(ac)}" if ov == "vec" else f"{st}_align_corners_{_tf(ac)}_default_overload",
             ac, us, sh, sw, oh, ow, ov)
            for ac in (False, True)
            for st, us, sh, sw, oh, ow in (("output_size", False, 2.0, 2.0, 32, 64),
                                           ("scale_factors_fractional", True, 2.25, 1.75, 36, 56))
            for ov in ("vec", "default")],
           overload=lambda ac, us, sh, sw, oh, ow, ov: "default" if ov == "default" else None,
           expected=lambda ac, us, sh, sw, oh, ow, ov: _upsample_bilinear2d_expected(ac, us, ov),
       ))

    _BITWISE_BROADCAST_KERNEL = _bcast_kernel(
        ("const long *a, const long *b, long *out, long scalar_value,",
         "unsigned int lhs_is_scalar, unsigned int rhs_is_scalar,",
         "unsigned int am, unsigned int bm, unsigned int rows, unsigned int cols"),
        ("am", "bm"),
        ("long lhs = lhs_is_scalar ? scalar_value : a[ai];",
         "long rhs = rhs_is_scalar ? scalar_value : b[bi];",
         "out[i] = BITWISE_EXPR;"),
    )

    def _bitwise_variants(name, lhs, rhs):
        pkt = getattr(torch.ops.aten, name)
        def _exp(ov):
            return (lambda t, d: [pkt.Scalar(t.a, int(d["BITWISE_SCALAR"]))]) if ov == "Scalar" else (
                (lambda t, d: [pkt.Scalar_Tensor(int(d["BITWISE_SCALAR"]), t.b)]) if ov == "Scalar_Tensor" else
                (lambda t, d: [pkt.Tensor(t.a, t.b)]))
        return _tag_variants(
            _broadcast_variants(lhs, rhs), overload="Tensor",
            context={"BITWISE_LHS_IS_SCALAR": 0, "BITWISE_RHS_IS_SCALAR": 0}, expected_fn=_exp("Tensor"),
        ) + _vspec(
            ("BITWISE_SCALAR", "BITWISE_LHS_IS_SCALAR", "BITWISE_RHS_IS_SCALAR", "BCAST_A", "BCAST_B"),
            lambda sc, ls, rs, ba, bb, ov, av: av,
            (("tensor_scalar", 3, 0, 1, 0, 0, "Scalar", {"self": "tensor", "other": "scalar"}),
             ("scalar_tensor", 3, 1, 0, 0, 0, "Scalar_Tensor", {"self": "scalar", "other": "tensor"})),
            overload=lambda sc, ls, rs, ba, bb, ov, av: ov,
            expected=lambda sc, ls, rs, ba, bb, ov, av: _exp(ov),
        )

    _bitwise_lhs, _bitwise_rhs = i64("a", ("d0", "d1")), i64("b", ("d0", "d1"))

    _BITWISE_SAME_SHAPE_KERNEL = load_kernel("base", "bitwise_same_shape")

    for _bw, _op in [("bitwise_and", "&"), ("bitwise_or", "|"), ("bitwise_xor", "^")]:
        _expr = f"lhs {_op} rhs"
        op(_bw,
           **_bcast_op(
               [_bitwise_lhs, _bitwise_rhs],
               _broadcast_paths(_BITWISE_SAME_SHAPE_KERNEL.replace("BITWISE_EXPR", _expr),
                                _BITWISE_BROADCAST_KERNEL.replace("BITWISE_EXPR", _expr),
                                same_params=("a", "b", out(0), {"scalar": "int64", "expr": "BITWISE_SCALAR"},
                                             u32("BITWISE_LHS_IS_SCALAR"), u32("BITWISE_RHS_IS_SCALAR"))),
               params={"BITWISE_SCALAR": 3, "BITWISE_LHS_IS_SCALAR": 0, "BITWISE_RHS_IS_SCALAR": 0},
               out_dtype="int64", variants=_bitwise_variants(_bw, _bitwise_lhs, _bitwise_rhs)),
           expected=lambda t, d, _name=_bw: [getattr(torch.ops.aten, f"{_name}").Tensor(t.a, t.b)])

    op("_pdist_forward", kernel=load_kernel("base", "pdist"), dims={"N": 32, "D": 64},
       params={"p": 2.0}, derived={"total": "(N * (N - 1)) // 2"},
       tensors=[f32("x", ("N", "D"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten._pdist_forward.default(t.x, d["p"]).flatten()],
       atol=1e-4, plan=launch("x", out(0), f32_scalar("p"), u32("N"), u32("D"), threads="total"),
       semantic_variants=_vspec("p", {"p": "parameterized_numeric_values"}, (("p_1", 1.0), ("p_2", 2.0), ("p_3", 3.0))))

    op("avg_pool1d", kernel=load_kernel("base", "avg_pool1d"),
       dims={"N": 8, "C": 32, "L": 128, "kL": dim(3, min=1), "stride": dim(1, min=1), "pad": dim(1, min=0)},
       derived={"outL": "((L + (2 * pad) - kL + stride - 1) // stride) + 1", "total": "N * C * outL"},
       tensors=[f32("x", ("N", "C", "L"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.avg_pool1d.default(
           t.x, [d["kL"]], [d["stride"]], [d["pad"]],
           bool(d.get("AVG_POOL1D_CEIL_MODE", 0)), bool(d.get("AVG_POOL1D_COUNT_INCLUDE_PAD", 1))).flatten()],
       constraints=[le("kL", "L + 2 * pad"), le("2 * pad", "kL")],
       plan=launch("x", out(0), u32("N"), u32("C"), u32("L"), u32("kL"), u32("stride"), u32("pad"), u32("outL"),
                   i32("AVG_POOL1D_CEIL_MODE"), i32("AVG_POOL1D_COUNT_INCLUDE_PAD"), threads="total"),
       semantic_variants=_variant_product(
           _vspec(("kL", "stride", "pad"),
                  {"kernel_size": "representative_legal_values", "stride": "representative_legal_values", "padding": "representative_legal_values"},
                  (("small_kernel_stride1", 2, 1, 0), ("tail_stride2_no_pad", 3, 2, 0),
                   ("padded_stride1", 3, 1, 1), ("wide_stride3", 4, 3, 0)), spec="shape_family"),
           _vspec(("AVG_POOL1D_CEIL_MODE", "AVG_POOL1D_COUNT_INCLUDE_PAD"),
                  lambda cm, cip: {"ceil_mode": _tf(cm), "count_include_pad": _tf(cip)},
                  [(f"ceil_{_tf(cm)}_count_include_pad_{_tf(cip)}", int(cm), int(cip))
                   for cm in (False, True) for cip in (False, True)]),
       ))

    op("full_like", kernel=_FILL_INPUT_SHAPE_KERNEL, params={"value": 3.14}, tensors=["x"],
       expected=lambda t, d: [torch.full_like(t.x, d["value"])],
       plan=launch("x", out(0), f32_scalar("value"), u32("n")),
       semantic_variants=_context_arg_variants("value", "fill_value", (("pi", 3.14), ("negative", -2.0))))

    _SCATTER_ADD_KERNEL = load_kernel("base", "scatter_add")

    def _scatter_reduce_plan(axis_name, mode_name, include_self_name="1"):
        return {"vars": {"total": "d0 * d1"}, "steps": [{
            "kernel": 0, "block": 256, "grid": ["total"],
            "params": [{"ptr": "input", "idx": 0}, {"ptr": "input", "idx": 1}, {"ptr": "input", "idx": 2},
                       {"ptr": "output", "idx": 0}, {"scalar": "uint32", "expr": "d0"},
                       {"scalar": "uint32", "expr": "d1"}, {"scalar": "uint32", "expr": "d2"},
                       {"scalar": "uint32", "expr": "total"}, {"scalar": "uint32", "expr": axis_name},
                       {"scalar": "uint32", "expr": mode_name}, {"scalar": "uint32", "expr": include_self_name}],
        }]}

    op("scatter_add", kernel=_SCATTER_ADD_KERNEL, dims={"d0": 8, "d1": 32, "d2": 16}, derived={"total": "d0 * d1"},
       tensors=[_stable_f32("self", ("d0", "d1")), i64("idx", ("d0", "d2"), legal=index("d1")), _stable_f32("src", ("d0", "d2"))],
       outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.scatter_add.default(t.self, 1, t.idx, t.src).flatten()],
       atol=1e-3, rtol=1e-2, fuzz_atol=2e-2, fuzz_rtol=5e-2,
       params={"SCATTER_ADD_AXIS": 1, "SCATTER_ADD_MODE": 0},
       plan=_scatter_reduce_plan("SCATTER_ADD_AXIS", "SCATTER_ADD_MODE"),
       semantic_variants=_axis_variants(
           "SCATTER_ADD_AXIS", lambda ax: (lambda t, d, ax=ax: [torch.ops.aten.scatter_add.default(t.self, ax, t.idx, t.src).flatten()]),
           inputs_by_axis=lambda ax: _scatter_dim0_inputs if ax == 0 else None))

    _SCATTER_REDUCE_MODES = {"sum": 0, "prod": 1, "mean": 2, "amax": 3, "amin": 4}

    op("scatter_reduce", kernel=_SCATTER_ADD_KERNEL, dims={"d0": 8, "d1": 32, "d2": 16}, derived={"total": "d0 * d1"},
       tensors=[_stable_f32("self", ("d0", "d1")), i64("idx", ("d0", "d2"), legal=index("d1")), _stable_f32("src", ("d0", "d2"))],
       outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.scatter_reduce.two(t.self, 1, t.idx, t.src, "sum").flatten()],
       atol=1e-3, rtol=1e-2, fuzz_atol=2e-2, fuzz_rtol=5e-2,
       params={"SCATTER_REDUCE_AXIS": 1, "SCATTER_REDUCE_MODE": 0, "SCATTER_REDUCE_INCLUDE_SELF": 1},
       plan=_scatter_reduce_plan("SCATTER_REDUCE_AXIS", "SCATTER_REDUCE_MODE", "SCATTER_REDUCE_INCLUDE_SELF"),
       semantic_variants=tuple(
           {**item, "tag": f"{item['tag']}_reduce_{red}_include_self_{_tf(inc)}",
            "context": {**item["context"], "SCATTER_REDUCE_MODE": mode, "SCATTER_REDUCE_INCLUDE_SELF": int(inc)},
            "argument_variants": {**item["argument_variants"], "reduce": red, "include_self": _tf(inc)},
            **({"inputs_fn": _scatter_dim0_inputs} if item["tag"] == "dim_0" else {}),
            "expected_fn": (lambda t, d, ax=_axis_from_variant_tag(item["tag"]), red=red, inc=inc: [
                torch.ops.aten.scatter_reduce.two(t.self, ax, t.idx, t.src, red, include_self=inc).flatten()])}
           for item in _axis_only_variants("SCATTER_REDUCE_AXIS")
           for red, mode in _SCATTER_REDUCE_MODES.items() for inc in (False, True)
       ))

    def _max_pool2d_backward_inputs(ceil_mode, dilation):
        def _inputs(d, seed):
            x = _small_cuda_randn((d["N"], d["C"], d["H"], d["W"]), seed, offset=41)
            _, indices = torch.ops.aten.max_pool2d_with_indices.default(
                x, [d["kH"], d["kW"]], [d["sH"], d["sW"]], [d["pH"], d["pW"]], list(dilation), ceil_mode)
            return [_small_cuda_randn(tuple(indices.shape), seed, offset=83), indices]
        return _inputs

    op("max_pool2d_with_indices_backward", kernel=load_kernel("base", "maxpool_bwd"),
       dims={"N": 8, "C": 32, "H": 32, "W": 64, "kH": dim(2, min=1), "kW": dim(2, min=1),
             "sH": dim(2, min=1), "sW": dim(2, min=1), "pH": dim(0, min=0, max=1), "pW": dim(0, min=0, max=1)},
       params={"MAX_POOL2D_BWD_DH": 1, "MAX_POOL2D_BWD_DW": 1, "MAX_POOL2D_BWD_CEIL_MODE": 0},
       derived={"effH": "((kH - 1) * MAX_POOL2D_BWD_DH) + 1", "effW": "((kW - 1) * MAX_POOL2D_BWD_DW) + 1",
                "rawOutH": "((H + (2 * pH) - effH + (MAX_POOL2D_BWD_CEIL_MODE * (sH - 1))) // sH) + 1",
                "rawOutW": "((W + (2 * pW) - effW + (MAX_POOL2D_BWD_CEIL_MODE * (sW - 1))) // sW) + 1",
                "outH": "max(1, rawOutH - (1 if ((rawOutH - 1) * sH >= H + pH) else 0))",
                "outW": "max(1, rawOutW - (1 if ((rawOutW - 1) * sW >= W + pW) else 0))",
                "total_in": "N * C * H * W", "total_out": "N * C * outH * outW", "threads_n": "max(total_in, total_out)"},
       tensors=[f32("grad_out", ("N", "C", "outH", "outW")),
                i64("indices", ("N", "C", "outH", "outW"),
                    legal=window_indices(("H", "W"), ("kH", "kW"), stride=("sH", "sW"), padding=("pH", "pW")))],
       outputs=[f32_out("grad_in", "total_in")],
       expected=lambda t, d: [torch.ops.aten.max_pool2d_with_indices_backward.default(
           t.grad_out, torch.empty(d["N"], d["C"], d["H"], d["W"], device="cuda", dtype=t.grad_out.dtype),
           [d["kH"], d["kW"]], [d["sH"], d["sW"]], [d["pH"], d["pW"]],
           [d["MAX_POOL2D_BWD_DH"], d["MAX_POOL2D_BWD_DW"]], bool(d.get("MAX_POOL2D_BWD_CEIL_MODE", 0)), t.indices).flatten()],
       constraints=[le("effH", "H + 2 * pH"), le("effW", "W + 2 * pW"), le("2 * pH", "kH"), le("2 * pW", "kW")],
       plan=_BASE_PLANS.plan("maxpool_bwd"),
       semantic_variants=_variant_product(
           _POOL2D_SHAPE_VARIANTS,
           _max_pool_modes(
               "MAX_POOL2D_BWD", ("MAX_POOL2D_BWD_DH", "MAX_POOL2D_BWD_DW"),
               lambda cm, dil: (lambda t, d, cm=cm, dil=list(dil): [
                   torch.ops.aten.max_pool2d_with_indices_backward.default(
                       t.grad_out, torch.empty(d["N"], d["C"], d["H"], d["W"], device="cuda", dtype=t.grad_out.dtype),
                       [d["kH"], d["kW"]], [d["sH"], d["sW"]], [d["pH"], d["pW"]], dil, cm, t.indices).flatten()]),
               inputs_fn=_max_pool2d_backward_inputs),
       ))

    def _expected_rand(n, seed=42):
        i = np.arange(int(n), dtype=np.uint32)
        s = ((i + np.uint32(1)) * np.uint32(1103515245) + np.uint32(seed) * np.uint32(12345)) * np.uint32(1103515245) + np.uint32(12345)
        return torch.tensor((s >> np.uint32(8)).astype(np.float32) / np.float32(16777216.0), device="cuda")

    def _expected_randn(n, seed=42):
        i = np.arange(int(n), dtype=np.uint32)
        s1 = ((np.uint32(2) * i + np.uint32(1)) * np.uint32(1103515245) + np.uint32(seed) * np.uint32(12345)) * np.uint32(1103515245) + np.uint32(12345)
        s2 = ((np.uint32(2) * i + np.uint32(2)) * np.uint32(1103515245) + np.uint32(seed) * np.uint32(12345)) * np.uint32(1103515245) + np.uint32(12345)
        u1 = ((s1 >> np.uint32(8)).astype(np.float32) + np.float32(1.0)) / np.float32(16777217.0)
        u2 = (s2 >> np.uint32(8)).astype(np.float32) / np.float32(16777216.0)
        return torch.tensor((np.sqrt(np.float32(-2.0) * np.log(u1)) * np.cos(np.float32(6.2831853) * u2)).astype(np.float32), device="cuda")

    def _expected_randperm(n, seed=42):
        n = int(n)
        if n <= 0:
            return torch.empty((0,), device="cuda")
        stride = (int(seed) % n) | 1
        while np.gcd(stride, n) != 1:
            stride += 2
            if stride >= n:
                stride = 1
        return torch.tensor(((np.arange(n, dtype=np.uint64) * stride + int(seed) % n) % n).astype(np.float32), device="cuda")

    op("_unsafe_view", kernel=load_kernel("base", "view_copy"),
       dims={"R": dim(16, values=(16,)), "C": dim(32, values=(32,))}, derived={"total": "R * C"},
       tensors=[f32("x", ("R", "C"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten._unsafe_view.default(t.x, [d["R"], d["C"]]).contiguous().flatten()],
       plan=launch("x", out(0), u32("total"), threads="total"),
       semantic_variants=_vspec(
           (), {"size": "representative_legal_values"},
           (("flat", lambda d: [d["R"] * d["C"]]), ("matrix", lambda d: [d["R"], d["C"]]),
            ("transposed_shape", lambda d: [d["C"], d["R"]])),
           spec="shape_family", expected=lambda fn: _layout_expected(torch.ops.aten._unsafe_view.default, fn),
       ))

    op("_adaptive_avg_pool2d", kernel=_ADAPTIVE_AVG_POOL2D_KERNEL,
       dims={"N": 8, "C": 32, "H": 32, "W": 64, "oH": 8, "oW": 16}, derived={"total": "N * C * oH * oW"},
       tensors=[_stable_f32("x", ("N", "C", "H", "W"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten._adaptive_avg_pool2d.default(t.x, [d["oH"], d["oW"]]).flatten()],
       atol=1e-3, rtol=1e-2, fuzz_rtol=1e-2,
       plan=launch("x", out(0), u32("N"), u32("C"), u32("H"), u32("W"), u32("oH"), u32("oW"), threads="total"),
       semantic_variants=_ADAPTIVE_POOL2D_OUTPUT_VARIANTS)

    op("_fft_r2c", kernel=load_kernel("base", "fft_r2c_interleaved"), dims={"n": 64},
       params={"FFT_ONESIDED": 1, "FFT_NORMALIZATION": 0},
       derived={"outN": "((n // 2) + 1) if FFT_ONESIDED else n", "total": "outN * 2"},
       tensors=[_sensitive_f32("x", legal=finite())], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.stack([torch.fft.rfft(t.x).real, torch.fft.rfft(t.x).imag], dim=-1).flatten()],
       atol=1e-1, rtol=1e-2, fuzz_atol=2.5e-1, fuzz_rtol=3e-2, depth="adversarial", case_max_elements=4096,
       plan=launch("x", out(0), u32("n"), u32("outN"), i32("FFT_NORMALIZATION"), threads="outN"),
       semantic_variants=_vspec(
           ("FFT_ONESIDED", "FFT_NORMALIZATION"),
           lambda os, norm, ax, nt: {"dim": "negative_axis_aliases" if ax < 0 else "all_valid_axes",
                                     "onesided": _tf(os), "normalization": nt},
           [(f"dim_{ax}_onesided_{_tf(os)}_norm_{nt}", int(os), norm, ax, nt)
            for ax in (0,) for os in (True, False) for nt, norm in (("backward", 0), ("ortho", 1), ("forward", 2))],
           expected=lambda os, norm, ax, nt: (lambda t, d, ax=ax, os=bool(os), norm=norm: (
               lambda out: [torch.stack([out.real, out.imag], dim=-1).flatten()])(
                   torch.ops.aten._fft_r2c.default(t.x, [ax], norm, os))),
       ))

    op("_local_scalar_dense", kernel=load_kernel("base", "local_scalar"), dims={}, tensors=[f32("x", 1)],
       outputs=[f32_out("out0", 1)], expected=lambda t, d: [t.x[:1].clone()],
       plan=launch("x", out(0), u32(1), grid=[1], block=1))

    _EMPTY_STRIDED_STRIDE_VARIANTS = _vspec(
        (), {"stride": "representative_legal_values"}, (("stride_contiguous", 1), ("stride_gapped", 2)),
        spec="metadata_only_layout", expected=lambda _: (lambda t, d: [torch.full((d["n"],), d["value"], device="cuda")]))

    for _name in ["empty", "empty_strided"]:
        op(_name, kernel=_FILL_KERNEL, params={"value": 0.0}, tensors=[], outputs=[f32_out("out0", "n")],
           expected=lambda t, d: [torch.full((d["n"],), d["value"], device="cuda")],
           plan=launch(out(0), f32_scalar("value"), u32("n")),
           semantic_variants=(_variant_product(_CREATION_SIZE_VARIANTS, _EMPTY_STRIDED_STRIDE_VARIANTS)
                              if _name == "empty_strided" else _CREATION_SIZE_VARIANTS))

    _RANDOM_GENERATOR_VARIANTS = _vspec(
        "RNG_SEED", lambda seed, ov, gs, ss: {"generator": gs, "rng_seed": ss},
        (("default_rng", 42, "default", "absent", "default"),
         ("generator_seed_42", 42, "generator", "present", "representative_legal_values"),
         ("generator_seed_123", 123, "generator", "present", "representative_legal_values")),
        overload=lambda seed, ov, gs, ss: ov,
    )

    _RANDOM_SIZE_VARIANTS = _vspec(
        "n", {"size": "representative_legal_values"}, (("small", 17), ("default", 64), ("medium", 257)), spec="shape_family")

    def _random_creation_variants(fn):
        return _tag_variants(_variant_product(_RANDOM_SIZE_VARIANTS, _RANDOM_GENERATOR_VARIANTS),
                             expected_fn=lambda t, d: [fn(d["n"], d["RNG_SEED"])])

    op("rand", kernel=load_kernel("base", "rand"), dims={"n": 64}, params={"RNG_SEED": 42},
       tensors=[], outputs=[f32_out("out0", "n")], expected=lambda t, d: [_expected_rand(d["n"], d["RNG_SEED"])],
       plan=launch(out(0), u32("n"), u32("RNG_SEED")), semantic_variants=_random_creation_variants(_expected_rand))

    op("randn", kernel=load_kernel("base", "randn"), dims={"n": 64}, params={"RNG_SEED": 42},
       tensors=[], outputs=[f32_out("out0", "n")], expected=lambda t, d: [_expected_randn(d["n"], d["RNG_SEED"])],
       plan=launch(out(0), u32("n"), u32("RNG_SEED")), semantic_variants=_random_creation_variants(_expected_randn))

    op("randperm", kernel=load_kernel("base", "randperm"), dims={"n": 64}, params={"RNG_SEED": 42},
       tensors=[], outputs=[f32_out("out0", "n")], expected=lambda t, d: [_expected_randperm(d["n"], d["RNG_SEED"])],
       plan=launch(out(0), u32("n"), u32("RNG_SEED")),
       semantic_variants=_tag_variants(
           _variant_product(
               _vspec("n", {"n": "representative_legal_values"}, (("small", 17), ("default", 64), ("medium", 257)), spec="shape_family"),
               _RANDOM_GENERATOR_VARIANTS),
           arg_variants={"n": "representative_legal_values"},
           expected_fn=lambda t, d: [_expected_randperm(d["n"], d["RNG_SEED"])]))

    op("scalar_tensor", kernel=_FILL_KERNEL, dims={}, params={"value": 3.14}, tensors=[], outputs=[f32_out("out0", 1)],
       expected=lambda t, d: [torch.tensor([d["value"]], device="cuda")],
       plan=launch(out(0), f32_scalar("value"), u32(1)),
       semantic_variants=_context_arg_variants("value", "s", (("pi", 3.14), ("negative", -2.0))))

    op("max_pool2d_with_indices", kernel=_MAX_POOL2D_KERNEL,
       dims={"N": 8, "C": 32, "H": 32, "W": 64, "kH": dim(2, min=1), "kW": dim(2, min=1),
             "sH": dim(2, min=1), "sW": dim(2, min=1), "pH": dim(0, min=0), "pW": dim(0, min=0)},
       params={"MAX_POOL2D_DH": 1, "MAX_POOL2D_DW": 1, "MAX_POOL2D_CEIL_MODE": 0},
       derived={"outH": "H + (2 * pH)", "outW": "W + (2 * pW)", "total": "N * C * outH * outW"},
       tensors=[f32("x", ("N", "C", "H", "W"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.max_pool2d_with_indices.default(
           t.x, [d["kH"], d["kW"]], [d["sH"], d["sW"]], [d["pH"], d["pW"]],
           [d["MAX_POOL2D_DH"], d["MAX_POOL2D_DW"]], bool(d.get("MAX_POOL2D_CEIL_MODE", 0)))[0].flatten()],
       constraints=[le("((kH - 1) * MAX_POOL2D_DH) + 1", "H + 2 * pH"), le("((kW - 1) * MAX_POOL2D_DW) + 1", "W + 2 * pW"),
                    le("2 * pH", "kH"), le("2 * pW", "kW")],
       plan=_MAX_POOL2D_PLAN, semantic_variants=_MAX_POOL2D_VARIANTS)

    _cdist_x1, _cdist_x2 = _stable_f32("x1", ("B", "M", "D")), _stable_f32("x2", ("B", "N", "D"))

    op("_cdist_forward", paths=[
           path("same_shape", load_kernel("base", "cdist"),
                launch=launch("x1", "x2", out(0), f32_scalar("p"), u32("B"), u32("M"), u32("N"), u32("D"), threads="total"),
                when="CDIST_X1_BATCH_BCAST == 0 and CDIST_X2_BATCH_BCAST == 0"),
           path("batch_broadcast", load_kernel("base", "cdist_batch_broadcast"),
                launch=launch("x1", "x2", out(0), f32_scalar("p"), u32("CDIST_X1_BATCH_BCAST"), u32("CDIST_X2_BATCH_BCAST"),
                              u32("B"), u32("M"), u32("N"), u32("D"), threads="total"),
                otherwise=True),
       ],
       dims={"B": 4, "M": 32, "N": 32, "D": 64},
       params={"p": 2.0, "CDIST_X1_BATCH_BCAST": 0, "CDIST_X2_BATCH_BCAST": 0},
       derived={"total": "B * M * N"}, tensors=[_cdist_x1, _cdist_x2], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten._cdist_forward.default(t.x1, t.x2, d["p"], None).flatten()],
       atol=3e-3, rtol=1e-2, fuzz_atol=4.0, fuzz_rtol=2e-2,
       semantic_variants=_variant_product(
           _vspec("p", lambda pv, mt, cm: {"p": "parameterized_numeric_values", "compute_mode": mt},
                  [(f"p_{pt}_compute_{mt}", pv, mt, cm)
                   for pt, pv in (("1", 1.0), ("2", 2.0), ("3", 3.0))
                   for mt, cm in (("absent", None), ("mode_0", 0), ("mode_1", 1), ("mode_2", 2))],
                  expected=lambda pv, mt, cm: (lambda t, d, cm=cm: [torch.ops.aten._cdist_forward.default(t.x1, t.x2, d["p"], cm).flatten()])),
           _vspec(("CDIST_X1_BATCH_BCAST", "CDIST_X2_BATCH_BCAST"),
                  lambda b1, b2: {"x1": "broadcast_batch_keepdim" if b1 else "batch_full",
                                  "x2": "broadcast_batch_keepdim" if b2 else "batch_full"},
                  (("batch_full", 0, 0), ("x1_batch_keepdim", 1, 0), ("x2_batch_keepdim", 0, 1)),
                  spec=lambda b1, b2: _broadcast_specialization(b1, b2),
                  inputs=lambda b1, b2: (lambda d, seed, b1=b1, b2=b2: [
                      _tensor_for_shape(_cdist_x1, (1 if b1 else d["B"], d["M"], d["D"]), seed + 101),
                      _tensor_for_shape(_cdist_x2, (1 if b2 else d["B"], d["N"], d["D"]), seed + 211),
                  ]) if (b1 or b2) else None),
       ))

    def _embedding_bag_inputs(*, has_per_sample_weights, include_last_offset, padding_idx):
        def _inputs(d, seed):
            weight = _small_cuda_randn((d["V"], d["D"]), seed, offset=191)
            indices = ((torch.arange(d["I"], device="cuda", dtype=torch.int64) * (int(seed) + 3)) + 1) % d["V"]
            if padding_idx >= 0:
                indices[::7] = int(padding_idx)
            offsets = torch.clamp(torch.arange(d["B"], device="cuda", dtype=torch.int64) * max(1, d["I"] // d["B"]), max=d["I"] - 1)
            if include_last_offset:
                offsets = torch.cat([offsets, torch.tensor([d["I"]], device="cuda", dtype=torch.int64)])
            return [weight, indices, offsets, *([_small_cuda_randn((d["I"],), seed, offset=223)] if has_per_sample_weights else [])]
        return _inputs

    op("_embedding_bag", kernel=load_kernel("base", "embedding_bag"),
       dims={"V": dim(1024, values=(1024,)), "D": dim(128, values=(128,)), "I": dim(256, values=(256,)), "B": dim(32, values=(32,))},
       params={"EMB_BAG_MODE": 0, "EMB_BAG_HAS_PSW": 0, "EMB_BAG_INCLUDE_LAST_OFFSET": 0, "EMB_BAG_PADDING_IDX": -1},
       derived={"total": "B * D"},
       tensors=[_stable_f32("weight", ("V", "D"), legal=finite()), i64("indices", "I", legal=index("V")), i64("offsets", "B", legal=offsets("I"))],
       outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten._embedding_bag.default(t.weight, t.indices, t.offsets, False, 0, False, None, False, -1)[0].flatten()],
       atol=1e-4, plan=_BASE_PLANS.plan("embedding_bag"),
       semantic_variants=_vspec(
           ("EMB_BAG_MODE", "EMB_BAG_HAS_PSW", "EMB_BAG_INCLUDE_LAST_OFFSET", "EMB_BAG_PADDING_IDX"),
           lambda mode, psw, ilo, pidx, sg, sp, _spec: {
               "scale_grad_by_freq": _tf(sg), "mode": ("sum", "mean", "max")[mode], "sparse": _tf(sp),
               "per_sample_weights": "present" if psw else "absent", "include_last_offset": _tf(ilo),
               "padding_idx": "representative_legal_values" if pidx >= 0 else "default_no_padding"},
           (("sum_default", 0, 0, 0, -1, False, False, "runtime_flags"),
            ("mean_include_last", 1, 0, 1, -1, False, False, "runtime_flags"),
            ("max_padding", 2, 0, 0, 0, False, False, "runtime_flags"),
            ("sum_per_sample_weights", 0, 1, 0, -1, False, False, "runtime_flags"),
            ("sum_scale_sparse", 0, 0, 0, -1, True, True, "forward_noop_flags")),
           spec=lambda mode, psw, ilo, pidx, sg, sp, spec_val: spec_val,
           inputs=lambda mode, psw, ilo, pidx, *_: _embedding_bag_inputs(has_per_sample_weights=bool(psw), include_last_offset=bool(ilo), padding_idx=pidx),
           tensor_names=lambda mode, psw, *_: ("weight", "indices", "offsets", "per_sample_weights") if psw else ("weight", "indices", "offsets"),
           expected=lambda mode, psw, ilo, pidx, sg, sp, _spec: (lambda t, d, mode=mode, psw=bool(psw), ilo=bool(ilo), pidx=pidx, sg=sg, sp=sp: [
               torch.ops.aten._embedding_bag.default(t.weight, t.indices, t.offsets, sg, mode, sp,
                                                    t.per_sample_weights if psw else None, ilo, pidx)[0].flatten()]),
       ))

    op("adaptive_avg_pool1d", kernel=load_kernel("base", "adaptive_avg_pool1d"),
       dims={"N": 8, "C": 32, "L": 128, "oL": 32}, derived={"total": "N * C * oL"},
       tensors=[_stable_f32("x", ("N", "C", "L"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.adaptive_avg_pool1d.default(t.x, [d["oL"]]).flatten()],
       atol=1e-3, rtol=1e-2, fuzz_rtol=1e-2,
       plan=launch("x", out(0), u32("N"), u32("C"), u32("L"), u32("oL"), threads="total"),
       semantic_variants=_vspec("oL", {"output_size": "representative_legal_values"},
                                (("small", 8), ("medium", 32), ("asymmetric", 17)), spec="shape_family"))

    op("col2im", kernel=load_kernel("base", "col2im"),
       dims={"N": 4, "C": 16, "H": dim(16, min=4), "W": dim(16, min=4),
             "kH": dim(1, min=1), "kW": dim(1, min=1), "dH": dim(1, min=1), "dW": dim(1, min=1),
             "pH": dim(0, min=0, max=1), "pW": dim(0, min=0, max=1), "sH": dim(1, min=1), "sW": dim(1, min=1)},
       derived={"effH": "((kH - 1) * dH) + 1", "effW": "((kW - 1) * dW) + 1",
                "outH": "((H + (2 * pH) - effH) // sH) + 1", "outW": "((W + (2 * pW) - effW) // sW) + 1",
                "colC": "C * kH * kW", "colL": "outH * outW", "total": "N * C * H * W"},
       tensors=[_stable_f32("col", ("N", "colC", "colL"), legal=finite())], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.col2im.default(
           t.col, [d["H"], d["W"]], [d["kH"], d["kW"]], [d["dH"], d["dW"]], [d["pH"], d["pW"]], [d["sH"], d["sW"]]).flatten()],
       atol=1e-4, constraints=[le("effH", "H + 2 * pH"), le("effW", "W + 2 * pW")], plan=_BASE_PLANS.plan("col2im"),
       semantic_variants=_variant_product(
           _vspec(("H", "W"), {"output_size": "representative_legal_values"},
                  (("small_square", 8, 8), ("default_square", 16, 16), ("rectangular", 17, 23)), spec="shape_family"),
           _vspec(("kH", "kW", "dH", "dW", "pH", "pW", "sH", "sW"),
                  {"kernel_size": "representative_legal_values", "dilation": "representative_legal_values",
                   "padding": "representative_legal_values", "stride": "representative_legal_values"},
                  (("unit_window", 1, 1, 1, 1, 0, 0, 1, 1), ("strided_window", 2, 2, 1, 1, 0, 0, 2, 2),
                   ("padded_window", 3, 3, 1, 1, 1, 1, 2, 2), ("dilated_window", 2, 2, 2, 2, 0, 0, 1, 1)), spec="shape_family"),
       ))

    def _grid_sampler_inputs(padding_mode):
        def _inputs(d, seed):
            x = _small_cuda_randn((d["N"], d["C"], d["H"], d["W"]), seed, offset=1701)
            g = torch.Generator(device="cuda").manual_seed(int(seed) + 1723)
            # Use out-of-range coordinates so padding-mode variants validate real behavior.
            extent = 1.35 if int(padding_mode) else 1.20
            grid = torch.rand((d["N"], d["oH"], d["oW"], 2), device="cuda", generator=g, dtype=torch.float32) * (2.0 * extent) - extent
            return [x, grid]
        return _inputs

    op("grid_sampler_2d", kernel=load_kernel("base", "grid_sampler_2d"),
       dims={"N": 4, "C": 16, "H": 32, "W": 32, "oH": 32, "oW": 32},
       params={"GRID_INTERPOLATION_MODE": 0, "GRID_PADDING_MODE": 0, "GRID_ALIGN_CORNERS": 0},
       derived={"total": "N * C * oH * oW"},
       tensors=[f32("x", ("N", "C", "H", "W")), f32("grid", ("N", "oH", "oW", 2), legal=bounded(-0.5, 0.5))],
       outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.grid_sampler_2d.default(
           t.x, t.grid, int(d.get("GRID_INTERPOLATION_MODE", 0)), int(d.get("GRID_PADDING_MODE", 0)),
           bool(d.get("GRID_ALIGN_CORNERS", 0))).flatten()],
       atol=1e-3, rtol=1e-2, fuzz_atol=16.0, fuzz_rtol=1e-1,
       plan=launch("x", "grid", out(0), u32("N"), u32("C"), u32("H"), u32("W"), u32("oH"), u32("oW"),
                   i32("GRID_INTERPOLATION_MODE"), i32("GRID_PADDING_MODE"), i32("GRID_ALIGN_CORNERS"), threads="total"),
       semantic_variants=_vspec(
           ("GRID_INTERPOLATION_MODE", "GRID_PADDING_MODE", "GRID_ALIGN_CORNERS"),
           lambda im, pm, ac, iname, pname, aval: {"interpolation_mode": iname, "padding_mode": pname, "align_corners": _tf(aval)},
           [(f"{iname}_{pname}_align_corners_{_tf(aval)}", im, pm, int(aval), iname, pname, aval)
            for iname, im in (("bilinear", 0), ("nearest", 1), ("bicubic", 2))
            for pname, pm in (("zeros", 0), ("border", 1), ("reflection", 2)) for aval in (False, True)],
           inputs=lambda im, pm, *_: _grid_sampler_inputs(pm),
           expected=lambda im, pm, ac, iname, pname, aval: (lambda t, d, im=im, pm=pm, aval=aval: [
               torch.ops.aten.grid_sampler_2d.default(t.x, t.grid, im, pm, aval).flatten()]),
       ))

    def _avg_pool2d_backward_inputs(ceil_mode, count_include_pad, divisor_override):
        def _inputs(d, seed):
            x = _small_cuda_randn((d["N"], d["C"], d["H"], d["W"]), seed, offset=47)
            y = torch.ops.aten.avg_pool2d.default(
                x, [d["kH"], d["kW"]], [d["sH"], d["sW"]], [d["pH"], d["pW"]],
                ceil_mode, count_include_pad, None if divisor_override <= 0 else divisor_override)
            return [_small_cuda_randn(tuple(y.shape), seed, offset=89)]
        return _inputs

    op("avg_pool2d_backward", kernel=load_kernel("base", "avg_pool2d_bwd"),
       dims={"N": 8, "C": 32, "H": 32, "W": 64, "kH": dim(2, min=1), "kW": dim(2, min=1),
             "sH": dim(2, min=1), "sW": dim(2, min=1), "pH": dim(0, min=0, max=1), "pW": dim(0, min=0, max=1)},
       params={"AVG_POOL2D_BWD_CEIL_MODE": 0, "AVG_POOL2D_BWD_COUNT_INCLUDE_PAD": 1, "AVG_POOL2D_BWD_DIVISOR_OVERRIDE": 0},
       derived={"rawOutH": "((H + (2 * pH) - kH + (AVG_POOL2D_BWD_CEIL_MODE * (sH - 1))) // sH) + 1",
                "rawOutW": "((W + (2 * pW) - kW + (AVG_POOL2D_BWD_CEIL_MODE * (sW - 1))) // sW) + 1",
                "outH": "max(1, rawOutH - (1 if (AVG_POOL2D_BWD_CEIL_MODE and ((rawOutH - 1) * sH >= H + pH)) else 0))",
                "outW": "max(1, rawOutW - (1 if (AVG_POOL2D_BWD_CEIL_MODE and ((rawOutW - 1) * sW >= W + pW)) else 0))",
                "total": "N * C * H * W", "grad_total": "N * C * outH * outW"},
       tensors=[f32("grad", ("N", "C", "outH", "outW"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.avg_pool2d_backward.default(
           t.grad, torch.empty(d["N"], d["C"], d["H"], d["W"], device="cuda", dtype=t.grad.dtype),
           [d["kH"], d["kW"]], [d["sH"], d["sW"]], [d["pH"], d["pW"]],
           bool(d.get("AVG_POOL2D_BWD_CEIL_MODE", 0)), bool(d.get("AVG_POOL2D_BWD_COUNT_INCLUDE_PAD", 1)),
           None if int(d.get("AVG_POOL2D_BWD_DIVISOR_OVERRIDE", 0)) <= 0 else int(d["AVG_POOL2D_BWD_DIVISOR_OVERRIDE"])).flatten()],
       atol=1e-4, constraints=[le("kH", "H + 2 * pH"), le("kW", "W + 2 * pW"), le("2 * pH", "kH"), le("2 * pW", "kW")],
       plan=_BASE_PLANS.plan("avg_pool2d_bwd"),
       semantic_variants=_variant_product(
           _POOL2D_SHAPE_VARIANTS,
           _avg_pool_modes(
               "AVG_POOL2D_BWD", 7, inputs_fn=_avg_pool2d_backward_inputs,
               expected_fn=lambda cm, cip, div: (lambda t, d, cm=cm, cip=cip, div=div: [
                   torch.ops.aten.avg_pool2d_backward.default(
                       t.grad, torch.empty(d["N"], d["C"], d["H"], d["W"], device="cuda", dtype=t.grad.dtype),
                       [d["kH"], d["kW"]], [d["sH"], d["sW"]], [d["pH"], d["pW"]], cm, cip,
                       None if div <= 0 else div).flatten()])),
       ))

    op("_adaptive_avg_pool2d_backward", kernel=load_kernel("base", "adaptive_avg_pool2d_bwd"),
       dims={"N": 8, "C": 32, "H": 32, "W": 64}, derived={"outH": 1, "outW": 1, "total": "N * C * H * W"},
       tensors=[f32("grad", ("N", "C", "outH", "outW"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten._adaptive_avg_pool2d_backward.default(
           t.grad, torch.empty(d["N"], d["C"], d["H"], d["W"], device="cuda", dtype=t.grad.dtype)).flatten()],
       atol=1e-4, plan=launch("grad", out(0), u32("N"), u32("C"), u32("H"), u32("W"), u32("outH"), u32("outW"), threads="total"))

    _slice_backward_dim1_inputs = lambda d, seed: [_small_cuda_randn((d["d0"], d["length"]), seed, offset=601)]

    _BWD_INPUT_SIZE_VARIANTS = _vspec(
        ("d0", "d1"), {"input_sizes": "representative_legal_values"},
        (("default_rect", 32, 64), ("square", 24, 24), ("wide", 40, 25)), spec="shape_family")

    op("slice_backward", kernel=load_kernel("base", "slice_bwd"),
       dims={"d0": 32, "d1": 64, "start": dim(4, min=0), "length": dim(8, min=1, max=8)},
       params={"SLICE_BWD_AXIS": 0, "SLICE_BWD_STEP": 1}, derived={"stop": "start + length * SLICE_BWD_STEP", "total_in": "d0 * d1"},
       tensors=[f32("grad", ("length", "d1"))], outputs=[f32_out("out0", "total_in")],
       expected=lambda t, d: [torch.ops.aten.slice_backward.default(t.grad, [d["d0"], d["d1"]], 0, d["start"], d["stop"], d["SLICE_BWD_STEP"]).flatten()],
       constraints=[le("start + length * SLICE_BWD_STEP", "d0"), le("start + length * SLICE_BWD_STEP", "d1")],
       plan=_BASE_PLANS.plan("slice_bwd"),
       semantic_variants=_variant_product(
           _BWD_INPUT_SIZE_VARIANTS,
           _slice_window_variants((("from_zero", 0, 8), ("middle", 4, 8), ("late", 13, 5))),
           tuple(
               {**item, "tag": f"{item['tag']}_step_{step}", "context": {**item["context"], "SLICE_BWD_STEP": step},
                "argument_variants": {**item["argument_variants"], "step": "representative_legal_values"},
                **({"inputs_fn": _slice_backward_dim1_inputs} if item["tag"] != "dim_0" else {}),
                "expected_fn": (lambda t, d, ax=_axis_from_variant_tag(item["tag"]): [
                    torch.ops.aten.slice_backward.default(t.grad, [d["d0"], d["d1"]], ax, d["start"], d["stop"], d["SLICE_BWD_STEP"]).flatten()])}
               for item in _axis_only_variants("SLICE_BWD_AXIS") for step in (1, 2)),
       ))

    _select_backward_dim1_inputs = lambda d, seed: [_small_cuda_randn((d["d0"],), seed, offset=701)]

    op("select_backward", kernel=load_kernel("base", "select_bwd"),
       dims={"d0": 32, "d1": 64, "idx": dim(5, min=0)}, params={"SELECT_BWD_AXIS": 0}, derived={"total": "d0 * d1"},
       tensors=[f32("grad", "d1")], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.select_backward.default(t.grad, [d["d0"], d["d1"]], 0, d["idx"]).flatten()],
       constraints=[lt("idx", "d0"), lt("idx", "d1")], plan=_BASE_PLANS.plan("select_bwd"),
       semantic_variants=_variant_product(
           _BWD_INPUT_SIZE_VARIANTS, _SELECT_INDEX_VARIANTS,
           _axis_variants("SELECT_BWD_AXIS", lambda ax: (lambda t, d, ax=ax: [
               torch.ops.aten.select_backward.default(t.grad, [d["d0"], d["d1"]], ax, d["idx"]).flatten()]),
                          inputs_by_axis=lambda ax: _select_backward_dim1_inputs if ax != 0 else None),
       ))

    def _nll_total_weight(target, weight, grad_output, reduction):
        if reduction == 0:
            return torch.zeros((), device=target.device, dtype=grad_output.dtype)
        keep = target != _NLL_IGNORE_INDEX
        if weight is None:
            return keep.sum().to(device=target.device, dtype=grad_output.dtype)
        return weight[target[keep]].sum() if torch.any(keep) else torch.zeros((), device=target.device, dtype=weight.dtype)

    op("nll_loss_backward", kernel=load_kernel("base", "nll_bwd"), dims={"N": 64, "C": 128},
       params={"NLL_BWD_HAS_WEIGHT": 1, "NLL_BWD_REDUCTION": 1, "NLL_IGNORE_INDEX": _NLL_IGNORE_INDEX},
       derived={"total": "N * C"},
       tensors=[_stable_f32("grad_output", "N", legal=finite()), i64("target", "N", legal=index("C")),
                _stable_f32("weight", "C", legal=finite(min=0.0))],
       outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.nll_loss_backward.default(
           t.grad_output.flatten()[0], torch.empty(d["N"], d["C"], device=t.target.device, dtype=t.grad_output.dtype),
           t.target, None, 1, _NLL_IGNORE_INDEX,
           torch.tensor(float(d["N"]), device=t.target.device, dtype=t.grad_output.dtype)).flatten()],
       plan=_BASE_PLANS.plan("nll_backward"),
       semantic_variants=_opt_variants(
           "nll_loss_backward", ("grad_output", "target"), (("weight", "NLL_BWD_HAS_WEIGHT", "weight"),),
           lambda t, d, hw, red, _hi: [torch.ops.aten.nll_loss_backward.default(
               t.grad_output if red == 0 else t.grad_output.flatten()[0],
               torch.empty(d["N"], d["C"], device=t.target.device, dtype=t.grad_output.dtype),
               t.target, t.weight if hw else None, red, _NLL_IGNORE_INDEX,
               _nll_total_weight(t.target, t.weight if hw else None, t.grad_output, red)).flatten()],
           flag_combos=((False,), (True,)),
           extra_flags=tuple((et, {"NLL_BWD_REDUCTION": red, "NLL_IGNORE_INDEX": _NLL_IGNORE_INDEX}, av, red, hi)
                             for et, _, av, red, hi in _NLL_EXTRA_FLAGS),
           tag_fn=lambda f, ex, _: f"{'weight' if f[0] else 'no_weight'}_{ex[0]}",
           inputs_hook=_nll_inputs_hook,
       ))

    op("_log_softmax_backward_data", kernel=load_kernel("base", "log_softmax_bwd"), dims={"d0": 8, "d1": 64},
       params={"LOG_SOFTMAX_AXIS": 1}, derived={"total": "d0 * d1", "out_max": "d0 + d1"},
       tensors=[_sensitive_f32("grad", ("d0", "d1")), f32("output", ("d0", "d1"), legal=bounded(-10.0, 0.0))],
       outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten._log_softmax_backward_data.default(t.grad, t.output, -1, t.grad.dtype).flatten()],
       atol=1e-3, rtol=1e-2, fuzz_atol=1e-1, fuzz_rtol=1e-1, plan=_BASE_PLANS.plan("log_softmax_bwd"),
       semantic_variants=_axis_variants("LOG_SOFTMAX_AXIS", lambda ax: (lambda t, d, ax=ax: [
           torch.ops.aten._log_softmax_backward_data.default(t.grad, t.output, ax, t.grad.dtype).flatten()])))

    def _nan_to_num_f64_defaults(has_posinf, has_neginf):
        """Return f64 posinf/neginf overlay using stdlib DBL_MAX for torch-free import."""
        overlay = {k: v for k, v, missing in (("posinf", sys.float_info.max, not has_posinf),
                                              ("neginf", -sys.float_info.max, not has_neginf)) if missing}
        return {"f64": overlay} if overlay else None

    op("nan_to_num", kernel=load_kernel("base", "nan_to_num"),
       params={"nan": 0.0, "posinf": 3.4028235e38, "neginf": -3.4028235e38}, tensors=["x"],
       expected=lambda t, d: [torch.nan_to_num(t.x, nan=d["nan"], posinf=d["posinf"], neginf=d["neginf"])],
       plan=launch("x", out(0), f32_scalar("nan"), f32_scalar("posinf"), f32_scalar("neginf"), u32("n")),
       semantic_variants=tuple(
           {"tag": tag, "context": ctx,
            **({"context_by_precision": bp} if bp else {}),
            "argument_variants": {"nan": "present" if hn else "absent", "posinf": "present" if hp else "absent", "neginf": "present" if hni else "absent"},
            "expected_fn": (lambda t, d, hn=hn, hp=hp, hni=hni: [
                torch.nan_to_num(t.x, nan=(d["nan"] if hn else None), posinf=(d["posinf"] if hp else None), neginf=(d["neginf"] if hni else None))]),
            "specialization": "runtime_flags"}
           for tag, hn, hp, hni, ctx in (
               ("defaults_absent", False, False, False, {"nan": 0.0, "posinf": 3.4028235e38, "neginf": -3.4028235e38}),
               ("custom_all", True, True, True, {"nan": -7.0, "posinf": 123.0, "neginf": -456.0}),
               ("custom_nan_only", True, False, False, {"nan": 5.0, "posinf": 3.4028235e38, "neginf": -3.4028235e38}))
           for bp in (_nan_to_num_f64_defaults(hp, hni),)
       ))

    op("native_dropout_backward", kernel=load_kernel("base", "dropout_bwd"), params={"scale": 2.0},
       tensors=["grad", bool_("mask")],
       expected=lambda t, d: [torch.ops.aten.native_dropout_backward.default(t.grad, t.mask, d["scale"])],
       plan=launch("grad", "mask", out(0), f32_scalar("scale"), u32("n")),
       semantic_variants=_context_arg_variants("scale", "scale", (("two", 2.0), ("one", 1.0))))

    _mse_bwd_grad, _mse_bwd_x, _mse_bwd_target = f32("grad", ("d0", "d1")), f32("x", ("d0", "d1")), f32("target", ("d0", "d1"))

    op("mse_loss_backward", paths=[
           path("same_shape", load_kernel("base", "mse_bwd"),
                launch=launch("grad", "x", "target", out(0), u32("total"), i32("MSE_BWD_REDUCTION"), threads="total"),
                when="MSE_BWD_GRAD_BCAST == 0 and MSE_BWD_X_BCAST == 0 and MSE_BWD_TARGET_BCAST == 0"),
           path("broadcast", _MSE_BWD_BROADCAST_KERNEL,
                launch=launch("grad", "x", "target", out(0), i32("MSE_BWD_REDUCTION"),
                              u32("MSE_BWD_GRAD_BCAST"), u32("MSE_BWD_X_BCAST"), u32("MSE_BWD_TARGET_BCAST"),
                              u32("d0"), u32("d1"), threads="total"),
                otherwise=True),
       ],
       dims={"d0": 32, "d1": 64}, derived={"total": "d0*d1"},
       params={"MSE_BWD_REDUCTION": 1, "MSE_BWD_GRAD_BCAST": 0, "MSE_BWD_X_BCAST": 0, "MSE_BWD_TARGET_BCAST": 0},
       tensors=[_mse_bwd_grad, _mse_bwd_x, _mse_bwd_target], outputs=[f32_out("out0", ("d0", "d1"))],
       expected=lambda t, d: [torch.ops.aten.mse_loss_backward.default(t.grad, t.x, t.target, 1)],
       semantic_variants=_variant_product(
           _vspec("MSE_BWD_REDUCTION", lambda v: {"reduction": ("none", "mean", "sum")[v]},
                  (("reduction_none", 0), ("reduction_mean", 1), ("reduction_sum", 2)),
                  expected=lambda v: (lambda t, d, v=v: [torch.ops.aten.mse_loss_backward.default(t.grad, t.x, t.target, v)])),
           _broadcast3_variants((_mse_bwd_grad, _mse_bwd_x, _mse_bwd_target),
                                ("grad_output", "self", "target"),
                                ("MSE_BWD_GRAD_BCAST", "MSE_BWD_X_BCAST", "MSE_BWD_TARGET_BCAST")),
       ))

    _leaky_relu_bwd_grad, _leaky_relu_bwd_self = f32("grad", ("d0", "d1")), f32("self", ("d0", "d1"))

    op("leaky_relu_backward",
       **_bcast_op(
           [_leaky_relu_bwd_grad, _leaky_relu_bwd_self],
           _binary_param_paths("", "(b > 0.0f ? a : a * negative_slope)", ("float negative_slope",),
                               (f32_scalar("negative_slope"),), ("grad", "self"),
                               ("LEAKY_RELU_BWD_GRAD_BCAST", "LEAKY_RELU_BWD_SELF_BCAST")),
           context_keys=("LEAKY_RELU_BWD_GRAD_BCAST", "LEAKY_RELU_BWD_SELF_BCAST"),
           params={"negative_slope": 0.01}, arg_names=("grad_output", "self"),
           extra_variants=_variant_product(
               _vspec((), lambda v: {"self_is_result": _tf(v)}, (("self_is_result_false", False), ("self_is_result_true", True)),
                      expected=lambda v: (lambda t, d, v=v: [torch.ops.aten.leaky_relu_backward.default(t.grad, t.self, d["negative_slope"], v)])),
               _context_arg_variants("negative_slope", "negative_slope", (("default", 0.01), ("large", 0.2))))),
       expected=lambda t, d: [torch.ops.aten.leaky_relu_backward.default(t.grad, t.self, d["negative_slope"], False)])

    _hardtanh_bwd_grad, _hardtanh_bwd_self = f32("grad", ("d0", "d1")), f32("self", ("d0", "d1"))

    op("hardtanh_backward",
       **_bcast_op(
           [_hardtanh_bwd_grad, _hardtanh_bwd_self],
           _binary_param_paths("", "((b <= min_val || b >= max_val) ? 0.0f : a)",
                               ("float min_val", "float max_val"), (f32_scalar("min_val"), f32_scalar("max_val")),
                               ("grad", "self"), ("HARDTANH_BWD_GRAD_BCAST", "HARDTANH_BWD_SELF_BCAST")),
           context_keys=("HARDTANH_BWD_GRAD_BCAST", "HARDTANH_BWD_SELF_BCAST"),
           params={"min_val": -1.0, "max_val": 1.0}, arg_names=("grad_output", "self"),
           extra_variants=_vspec(("min_val", "max_val"), {"min_val": "parameterized_numeric_values", "max_val": "parameterized_numeric_values"},
                                 (("default", -1.0, 1.0), ("asymmetric", -0.25, 2.0)))),
       expected=lambda t, d: [torch.ops.aten.hardtanh_backward.default(t.grad, t.self, d["min_val"], d["max_val"])])

    _LN_BWD_MASKS = {
        (True, True): _MASK3_ALL,
        (True, False): ((False, False, False), (False, True, False), (True, False, False), (True, True, False)),
        (False, True): ((False, False, False), (False, False, True), (True, False, False), (True, False, True)),
        (False, False): ((False, False, False), (True, False, False)),
    }

    op("native_layer_norm_backward", kernel=load_kernel("base", "layer_norm_bwd"),
       dims={"d0": 8, "d1": 64}, derived={"total": "d0 * d1"},
       tensors=[f32("grad", ("d0", "d1")), f32("x", ("d0", "d1")), f32("mean", "d0"),
                f32("rstd", "d0", legal=finite(min=1e-5, amax=100.0)), f32("weight", "d1"), f32("bias", "d1")],
       outputs=[f32_out("grad_input", ("d0", "d1")), f32_out("grad_weight", "d1"), f32_out("grad_bias", "d1")],
       expected=lambda t, d: list(torch.ops.aten.native_layer_norm_backward.default(
           t.grad, t.x, [d["d1"]], t.mean, t.rstd, t.weight, t.bias, [True, True, True])),
       atol=1e-2, fuzz_rtol=1e-3, plan=_BASE_PLANS.plan("layer_norm_bwd"),
       semantic_variants=_variant_product(
           _vspec(("d0", "d1"), {"normalized_shape": "representative_legal_values"},
                  (("small_hidden", 3, 17), ("default_hidden", 8, 64), ("wide_hidden", 4, 128)), spec="shape_family"),
           _opt_variants(
               "native_layer_norm_backward", ("grad", "x", "mean", "rstd"),
               (("weight", "LN_BWD_HAS_WEIGHT", "weight"), ("bias", None, "bias")),
               lambda t, d, hw, hb, *, mask: list(torch.ops.aten.native_layer_norm_backward.default(
                   t.grad, t.x, [d["d1"]], t.mean, t.rstd, t.weight if hw else None, t.bias if hb else None, list(mask))),
               flag_combos=((True, True), (True, False), (False, True), (False, False)),
               masks=(("LN_BWD_MASK_INPUT", "LN_BWD_MASK_WEIGHT", "LN_BWD_MASK_BIAS"), lambda f: _LN_BWD_MASKS[f])),
       ))

    op("_fused_rms_norm_backward", kernel=load_kernel("base", "fused_rms_norm_bwd"),
       dims={"B": 4, "T": 32, "C": 128}, derived={"rms_rows": "B * T", "total": "B * T * C"},
       tensors=[_sensitive_f32("grad", ("B", "T", "C"), legal=finite()),
                _sensitive_f32("x", ("B", "T", "C"), legal=finite()),
                f32("rstd", ("B", "T", 1), legal=finite(min=1e-5, amax=100.0)), _sensitive_f32("weight", "C")],
       outputs=[f32_out("grad_input", ("B", "T", "C")), f32_out("grad_weight", "C")],
       expected=lambda t, d: list(torch.ops.aten._fused_rms_norm_backward.default(
           t.grad, t.x, [d["C"]], t.rstd, t.weight, [True, True])),
       atol=1e-2, rtol=1e-2, fuzz_atol=4.0, fuzz_rtol=5e-2, plan=_BASE_PLANS.plan("fused_rms_norm_bwd"),
       semantic_variants=_variant_product(
           _FUSED_RMS_NORM_SHAPE_VARIANTS,
           _opt_variants(
               "_fused_rms_norm_backward", ("grad", "x", "rstd"), (("weight", "RMS_BWD_HAS_WEIGHT", "weight"),),
               lambda t, d, hw, *, mask: list(torch.ops.aten._fused_rms_norm_backward.default(
                   t.grad, t.x, [d["C"]], t.rstd, t.weight if hw else None, list(mask))),
               flag_combos=((True,), (False,)),
               masks=(("RMS_BWD_MASK_INPUT", "RMS_BWD_MASK_WEIGHT"),
                      lambda f: ((False, False), (False, True), (True, False), (True, True)) if f[0] else ((False, False), (True, False)))),
       ))

    op("native_group_norm_backward",
       kernel=[load_kernel("base", "group_norm_bwd_input"), load_kernel("base", "group_norm_bwd_param")],
       dims={"N": 8, "C": 32, "H": 16, "W": 32, "G": 8},
       derived={"HW": "H * W", "total": "N * C * HW", "groups": "N * G"},
       tensors=[f32("grad", ("N", "C", "H", "W")), f32("x", ("N", "C", "H", "W")),
                f32("mean", ("N", "G")), f32("rstd", ("N", "G")), f32("weight", "C")],
       outputs=[f32_out("grad_input", "total"), f32_out("grad_weight", "C"), f32_out("grad_bias", "C")],
       expected=lambda t, d: list(torch.ops.aten.native_group_norm_backward.default(
           t.grad, t.x, t.mean, t.rstd, t.weight, d["N"], d["C"], d["HW"], d["G"], [True, True, True])),
       atol=1e-2, fuzz_rtol=1e-3, depth="adversarial", constraints=[divides("G", "C")], plan=_BASE_PLANS.plan("group_norm_bwd"),
       semantic_variants=_variant_product(
           _GROUP_NORM_SHAPE_VARIANTS,
           _opt_variants(
               "native_group_norm_backward", ("grad", "x", "mean", "rstd"), (("weight", "GN_BWD_HAS_WEIGHT", "weight"),),
               lambda t, d, hw, *, mask: list(torch.ops.aten.native_group_norm_backward.default(
                   t.grad, t.x, t.mean, t.rstd, t.weight if hw else None, d["N"], d["C"], d["HW"], d["G"], list(mask))),
               flag_combos=((True,), (False,)),
               masks=(("GN_BWD_MASK_INPUT", "GN_BWD_MASK_WEIGHT", "GN_BWD_MASK_BIAS"),
                      lambda f: _MASK3_ALL if f[0] else ((False, False, False), (True, False, False)))),
       ))
