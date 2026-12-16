"""Embedding, normalization, creation, conv, attention, and loss ATen reference ops."""
import torch
from ._assets import load_kernel
from .registry_dsl import (
    bool_,
    bool_out,
    c,
    dim,
    divides,
    f32,
    f32_out,
    f32_scalar,
    finite,
    i32,
    i64,
    index,
    launch,
    le,
    lt,
    out,
    path,
    stable,
    u32,
)
from ._variant_builders import (
    _axis_variants,
    _broadcast_indices,
    _merge_specialization,
    _optional_tensor_variants,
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
    _FILL_KERNEL,
    _FUSED_RMS_NORM_SHAPE_VARIANTS,
    _IDENTITY_COPY_KERNEL,
    _POOL2D_SHAPE_VARIANTS,
    _SELECT_INDEX_VARIANTS,
    _SOFTMAX_HALF_KERNEL_TEMPLATE,
    _SOFTMAX_KERNEL_TEMPLATE,
    _STABLE_ATTENTION,
    _avg_pool_modes,
    _axis_bool_variants,
    _axis_from_variant_tag,
    _axis_only_variants,
    _batch_norm_step,
    _broadcast_specialization,
    _broadcast_variants,
    _context_arg_variants,
    _out_dtype_float32_variants,
    _rand_index,
    _sensitive_f32,
    _slice_window_variants,
    _small_cuda_randn,
    _softmax_variants,
    _stable_f32,
    _tensor_for_shape,
    _with_absent_out_dtype,
)


# Triple-quoted kernel templates live at module level, not inside register(), because indenting one
# changes the kernel text, and a reference kernel's text feeds cache keys and goldens.
_MSE_BROADCAST_KERNEL = f'''extern "C" __global__ void k(
    const float *input, const float *target, float *output, int reduction,
    unsigned int xm, unsigned int tm, unsigned int rows, unsigned int cols
) {{
    unsigned int total = rows * cols;
    if (reduction == 0) {{
        unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < total) {{
            {_broadcast_indices(("xm", "tm"), ("xi", "ti"))}
            float d = input[xi] - target[ti];
            output[i] = d * d;
        }}
        return;
    }}
    __shared__ float sdata[256];
    unsigned int tid = threadIdx.x;
    float v = 0.0f;
    for (unsigned int i = tid; i < total; i += blockDim.x) {{
        {_broadcast_indices(("xm", "tm"), ("xi", "ti"))}
        float d = input[xi] - target[ti];
        v += d * d;
    }}
    sdata[tid] = v; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {{
        if (tid < s) sdata[tid] += sdata[tid+s]; __syncthreads();
    }}
    if (tid == 0) output[0] = reduction == 1 ? sdata[0] / (float)total : sdata[0];
}}'''


def register(OPS, _BASE_PLANS, op):
    op("embedding", kernel=load_kernel("base", "embedding"),
       dims={"d0": 100, "d1": 64, "d2": 32},  # vocab, embed_dim, seq_len
       tensors=[f32("weight", ("d0", "d1")), i64("indices", "d2", legal=index("d0"))],
       outputs=[f32_out("out0", ("d2", "d1"))],
       expected=lambda t, d: [torch.ops.aten.embedding.default(t.weight, t.indices).flatten()],
       plan=launch("weight", "indices", out(0), u32("d2"), u32("d1"), threads="d2 * d1"),
       semantic_variants=_vspec(
           (), lambda pidx, pstate, sg, sp: {"padding_idx": pstate, "scale_grad_by_freq": _tf(sg), "sparse": _tf(sp)},
           [(f"padding_{ptag}_scale_grad_by_freq_{_tf(sg)}_sparse_{_tf(sp)}", pidx, pstate, sg, sp)
            for ptag, pidx, pstate in (("none", -1, "default_no_padding"), ("zero", 0, "representative_legal_values"))
            for sg in (False, True) for sp in (False, True)],
           spec="same_kernel_fixture",
           expected=lambda pidx, pstate, sg, sp: (
               lambda t, d, pidx=pidx, sg=sg, sp=sp: [
                   torch.ops.aten.embedding.default(t.weight, t.indices, pidx, sg, sp).flatten()]),
       ))

    _SOFTMAX_KERNEL = _SOFTMAX_KERNEL_TEMPLATE.replace("SOFTMAX_WRITE_VALUE", "output[pos] *= inv;")

    _SOFTMAX_HALF_KERNEL = _SOFTMAX_HALF_KERNEL_TEMPLATE.replace("SOFTMAX_WRITE_VALUE", "output[pos] *= inv;")

    _SOFTMAX_PLAN = _BASE_PLANS.plan("softmax")

    op("_softmax", paths=[
           path("fp32_input", _SOFTMAX_KERNEL, plan=_SOFTMAX_PLAN, when="SOFTMAX_HALF_TO_FLOAT == 0"),
           path("half_to_float", _SOFTMAX_HALF_KERNEL, plan=_SOFTMAX_PLAN, otherwise=True),
       ],
       dims={"d0": 32, "d1": 256},
       params={"SOFTMAX_AXIS": 1, "SOFTMAX_HALF_TO_FLOAT": 0},
       derived={"out_max": "d0 + d1"},
       tensors=[f32("x", ("d0", "d1"))],
       outputs=[f32_out("out0", ("d0", "d1"))],
       expected=lambda t, d: [torch.ops.aten._softmax.default(t.x, -1, False).flatten()],
       semantic_variants=_softmax_variants(torch.ops.aten._softmax.default))

    _FULL_VALUE_VARIANTS = _context_arg_variants("value", "fill_value", (("pi", 3.14), ("negative", -2.0)))

    for _name, _value in (("zeros", 0.0), ("ones", 1.0), ("full", 3.14)):
        op(_name, kernel=_FILL_KERNEL, params={"value": _value}, tensors=[], outputs=[f32_out("out0", "n")],
           expected=(
               lambda t, d: [torch.full((d["n"],), d["value"], device="cuda")]
           ),
           plan=launch(out(0), f32_scalar("value"), u32("n")),
           semantic_variants=(_variant_product(_CREATION_SIZE_VARIANTS, _FULL_VALUE_VARIANTS)
                              if _name == "full" else _CREATION_SIZE_VARIANTS))

    _ARANGE_ENDPOINT_VARIANTS = _vspec(
        "n", {"end": "representative_legal_values"},
        (("short", 17), ("default", 100), ("long", 257)), spec="shape_family")

    _ARANGE_START_VARIANTS = _vspec(
        "start", {"start": "representative_legal_values"},
        (("zero", 0.0), ("negative", -5.0), ("positive", 5.0)))

    _ARANGE_STEP_VARIANTS = _vspec(
        ("start", "step"), {"start": "representative_legal_values", "step": "representative_legal_values"},
        (("default", 0.0, 1.0), ("offset_stride2", -5.0, 2.0), ("descending", 5.0, -1.0)))

    def _arange_expected(overload):
        if overload == "default":
            return lambda t, d: [torch.ops.aten.arange.default(d["n"], dtype=torch.float32, device="cuda")]
        if overload == "start":
            return lambda t, d: [torch.ops.aten.arange.start(d["start"], d["start"] + d["n"], dtype=torch.float32, device="cuda")]
        return lambda t, d: [torch.ops.aten.arange.start_step(d["start"], d["start"] + d["step"] * d["n"], d["step"], dtype=torch.float32, device="cuda")]

    op("arange", kernel=_ARANGE_KERNEL, dims={"n": 100}, params={"start": 0.0, "step": 1.0},
       tensors=[], outputs=[f32_out("out0", "n")],
       expected=lambda t, d: [torch.arange(d["start"], d["start"] + d["step"] * d["n"], d["step"], dtype=torch.float32, device="cuda")],
       plan=launch(out(0), f32_scalar("start"), f32_scalar("step"), u32("n")),
       semantic_variants=(
           _tag_variants(
               _ARANGE_ENDPOINT_VARIANTS, suffix="_end_only", context={"start": 0.0, "step": 1.0},
               arg_variants={"overload": "end_only", "start": "absent", "step": "absent"},
               overload="default", expected_fn=_arange_expected("default"), spec="runtime_flags+shape_family")
           + _tag_variants(
               _variant_product(_ARANGE_ENDPOINT_VARIANTS, _ARANGE_START_VARIANTS),
               suffix="_start_end", context={"step": 1.0},
               arg_variants={"overload": "start_end", "step": "absent"},
               overload="start", expected_fn=_arange_expected("start"),
               spec=lambda item: _merge_specialization(item.get("specialization"), "runtime_flags"))
           + _tag_variants(
               _variant_product(_ARANGE_ENDPOINT_VARIANTS, _ARANGE_STEP_VARIANTS),
               suffix="_start_end_step", arg_variants={"overload": "start_end_step"},
               overload="start_step", expected_fn=_arange_expected("start_step"))
       ))

    op("eye", kernel=load_kernel("base", "eye"), dims={"d0": 16, "d1": 16},
       tensors=[], outputs=[f32_out("out0", ("d0", "d1"))],
       expected=lambda t, d: [torch.ops.aten.eye.m(d["d0"], d["d1"], device="cuda").flatten()],
       plan=launch(out(0), u32("d0"), u32("d1"), threads="d0 * d1"),
       semantic_variants=(
           _vspec(("d0", "d1"), {"n": "representative_legal_values", "m": "absent"},
                  (("default_small", 7, 7), ("default_default", 16, 16), ("default_medium", 31, 31)),
                  spec="shape_family", overload="default",
                  expected=lambda *_: (lambda t, d: [torch.ops.aten.eye.default(d["d0"], device="cuda").flatten()]))
           + _vspec(("d0", "d1"), {"n": "representative_legal_values", "m": "representative_legal_values"},
                    (("m_square", 16, 16), ("m_wide", 7, 13), ("m_tall", 31, 7)),
                    spec="shape_family", overload="m",
                    expected=lambda *_: (lambda t, d: [torch.ops.aten.eye.m(d["d0"], d["d1"], device="cuda").flatten()]))
       ))

    op("alias", kernel=_IDENTITY_COPY_KERNEL, tensors=["x"], expected=lambda t, d: [t.x])

    op("detach", kernel=_IDENTITY_COPY_KERNEL, tensors=["x"], expected=lambda t, d: [t.x.detach()])

    op("_foreach_copy", kernel=load_kernel("base", "foreach_copy3"),
       dims={"n0": 1024, "n1": 256, "n2": 128}, derived={"total": "n0 + n1 + n2"},
       tensors=[f32("dst0", "n0"), f32("dst1", "n1"), f32("dst2", "n2"),
                f32("src0", "n0"), f32("src1", "n1"), f32("src2", "n2")],
       outputs=[f32_out("out0", "n0"), f32_out("out1", "n1"), f32_out("out2", "n2")],
       expected=lambda t, d: list(torch.ops.aten._foreach_copy([t.dst0, t.dst1, t.dst2], [t.src0, t.src1, t.src2])),
       plan=launch("dst0", "dst1", "dst2", "src0", "src1", "src2",
                   out("out0"), out("out1"), out("out2"), u32("n0"), u32("n1"), u32("n2"), u32("total"), threads="total"),
       semantic_variants=_vspec(
           (), lambda v: {"self": "three_tensors", "src": "three_tensors", "non_blocking": _tf(v)},
           (("non_blocking_false", False), ("non_blocking_true", True)), spec="forward_noop_flags",
           expected=lambda v: (lambda t, d, v=v: list(torch.ops.aten._foreach_copy(
               [t.dst0, t.dst1, t.dst2], [t.src0, t.src1, t.src2], v))),
       ))

    _BMM_VARIANTS = _with_absent_out_dtype(({"tag": "default_overload", "specialization": "same_kernel_fixture"},))

    op("bmm", kernel=load_kernel("base", "bmm"), dims={"d0": 2, "d1": 32, "d2": 32, "d3": 32},
       tensors=[_stable_f32("A", ("d0", "d1", "d2")), _stable_f32("B", ("d0", "d2", "d3"))],
       outputs=[f32_out("C", ("d0", "d1", "d3"))],
       expected=lambda t, d: [torch.ops.aten.bmm.default(t.A, t.B).flatten()],
       atol=1e-2, rtol=1e-2, fuzz_atol=4096.0, fuzz_rtol=5e-2,
       plan=launch("A", "B", out("C"), u32("d0"), u32("d1"), u32("d2"), u32("d3"),
                   threads=["d3", "d1", "d0"], block=[16, 16]),
       semantic_variants=_BMM_VARIANTS + _out_dtype_float32_variants(
           _BMM_VARIANTS, lambda t, d: [torch.ops.aten.bmm.dtype(t.A, t.B, torch.float32).flatten()]))

    _addmm_bias, _addmm_A, _addmm_B = _stable_f32("bias", "d2"), _stable_f32("A", ("d0", "d1")), _stable_f32("B", ("d1", "d2"))

    def _addmm_bias_inputs(shape):
        return lambda d, seed: [
            _tensor_for_shape(_addmm_bias, tuple(d[x] if isinstance(x, str) else x for x in shape), seed + 101),
            _tensor_for_shape(_addmm_A, (d["d0"], d["d1"]), seed + 211),
            _tensor_for_shape(_addmm_B, (d["d1"], d["d2"]), seed + 307),
        ]

    _ADDMM_DEFAULT_VARIANTS = _with_absent_out_dtype(_variant_product(
        _vspec(("beta", "alpha"), {"beta": "parameterized_numeric_values", "alpha": "parameterized_numeric_values"},
               (("default", 1.0, 1.0), ("scaled", 0.5, 1.25), ("beta_zero", 0.0, 1.25))),
        _vspec(("ADDMM_BIAS_ROWS_BCAST", "ADDMM_BIAS_COLS_BCAST"), lambda rb, cb, sh, st: {"self": st},
               (("same_shape", 0, 0, ("d0", "d2"), "same_shape"),
                ("columns", 1, 0, ("d2",), "broadcast_columns"),
                ("columns_keepdim", 1, 0, (1, "d2"), "broadcast_columns_keepdim"),
                ("rows_keepdim", 0, 1, ("d0", 1), "broadcast_rows_keepdim"),
                ("all_keepdim", 1, 1, (1, 1), "broadcast_all_keepdim"),
                ("scalar", 1, 1, (), "broadcast_scalar_tensor")),
               spec=lambda rb, cb, *_: _broadcast_specialization(rb, cb),
               inputs=lambda rb, cb, sh, st: _addmm_bias_inputs(sh) if tuple(sh) != ("d2",) else None),
    ))

    op("addmm", paths=[
           path("same_shape", load_kernel("base", "addmm_same"),
                launch=launch("bias", "A", "B", out("C"), f32_scalar("beta"), f32_scalar("alpha"),
                              u32("d0"), u32("d1"), u32("d2"), threads=["d2", "d0"], block=[16, 16]),
                when="ADDMM_BIAS_ROWS_BCAST == 0 and ADDMM_BIAS_COLS_BCAST == 0"),
           path("addend_broadcast", load_kernel("base", "addmm_broadcast"),
                launch=launch("bias", "A", "B", out("C"), f32_scalar("beta"), f32_scalar("alpha"),
                              u32("ADDMM_BIAS_ROWS_BCAST"), u32("ADDMM_BIAS_COLS_BCAST"),
                              u32("d0"), u32("d1"), u32("d2"), threads=["d2", "d0"], block=[16, 16]),
                otherwise=True),
       ],
       dims={"d0": 256, "d1": 256, "d2": 256},
       params={"beta": 1.0, "alpha": 1.0, "ADDMM_BIAS_ROWS_BCAST": 1, "ADDMM_BIAS_COLS_BCAST": 0},
       tensors=[_addmm_bias, _addmm_A, _addmm_B], outputs=[f32_out("C", ("d0", "d2"))],
       expected=lambda t, d: [torch.ops.aten.addmm.default(t.bias, t.A, t.B, beta=d["beta"], alpha=d["alpha"]).flatten()],
       atol=1e-2, rtol=1e-2, fuzz_atol=8192.0, fuzz_rtol=5e-2,
       semantic_variants=_ADDMM_DEFAULT_VARIANTS + _out_dtype_float32_variants(
           _ADDMM_DEFAULT_VARIANTS,
           lambda t, d: [torch.ops.aten.addmm.dtype(t.bias, t.A, t.B, torch.float32, beta=d["beta"], alpha=d["alpha"]).flatten()]))

    op("dot", kernel=load_kernel("base", "dot"), dims={"n": 256},
       tensors=[_stable_f32("a"), _stable_f32("b")], outputs=[f32_out("out0", 1)],
       expected=lambda t, d: [torch.ops.aten.dot.default(t.a, t.b).unsqueeze(0)],
       atol=1e-2, rtol=1e-2, fuzz_rtol=1e-2, plan=launch("a", "b", out(0), u32("n"), grid=[1]))

    op("mv", kernel=load_kernel("base", "mv"), dims={"d0": 64, "d1": 32},
       tensors=[_stable_f32("A", ("d0", "d1")), _stable_f32("x", "d1")], outputs=[f32_out("y", "d0")],
       expected=lambda t, d: [torch.ops.aten.mv.default(t.A, t.x)],
       atol=1e-2, rtol=1e-2, fuzz_atol=16384.0, fuzz_rtol=5e-2,
       plan=launch("A", "x", out("y"), u32("d0"), u32("d1"), threads="d0"))

    op("outer", kernel=load_kernel("base", "outer"), dims={"d0": 64, "d1": 48},
       tensors=[f32("a", "d0"), f32("b", "d1")], outputs=[f32_out("out0", ("d0", "d1"))],
       expected=lambda t, d: [torch.ops.aten.outer.default(t.a, t.b).flatten()],
       plan=launch("a", "b", out(0), u32("d0"), u32("d1"), threads=["d1", "d0"], block=[16, 16]))

    _gather_dim0_inputs = lambda d, seed: [_small_cuda_randn((d["d0"], d["d1"]), seed), _rand_index((d["d0"], d["d2"]), d["d0"], seed, offset=101)]

    op("gather", kernel=load_kernel("base", "gather"), dims={"d0": 32, "d1": 128, "d2": 64},
       tensors=[f32("x", ("d0", "d1")), i64("idx", ("d0", "d2"), legal=index("d1"))],
       outputs=[f32_out("out0", ("d0", "d2"))],
       expected=lambda t, d: [torch.ops.aten.gather.default(t.x, 1, t.idx).flatten()],
       params={"GATHER_AXIS": 1}, plan=_BASE_PLANS.plan("gather"),
       semantic_variants=tuple(
           {**item, "tag": f"{item['tag']}_sparse_grad_{_tf(sg)}",
            "argument_variants": {**item["argument_variants"], "sparse_grad": _tf(sg)},
            **({"inputs_fn": _gather_dim0_inputs} if item["tag"] == "dim_0" else {}),
            "expected_fn": (lambda t, d, ax=_axis_from_variant_tag(item["tag"]), sg=sg: [
                torch.ops.aten.gather.default(t.x, ax, t.idx, sparse_grad=sg).flatten()])}
           for item in _axis_only_variants("GATHER_AXIS") for sg in (False, True)
       ))

    _index_select_dim1_inputs = lambda d, seed: [_small_cuda_randn((d["d0"], d["d1"]), seed), _rand_index((d["d2"],), d["d1"], seed, offset=211)]

    op("index_select", kernel=load_kernel("base", "index_select"), dims={"d0": 32, "d1": 64, "d2": 5},
       derived={"out_max": "d2 * (d0 + d1)"},
       tensors=[f32("x", ("d0", "d1")), i64("idx", "d2", legal=index("d0"))],
       outputs=[f32_out("out0", "out_max")],
       expected=lambda t, d: [torch.ops.aten.index_select.default(t.x, 0, t.idx).flatten()],
       params={"INDEX_SELECT_AXIS": 0}, constraints=[le("d2", "d0"), le("d2", "d1")],
       plan=_BASE_PLANS.plan("index_select"),
       semantic_variants=_axis_variants(
           "INDEX_SELECT_AXIS",
           lambda ax: (lambda t, d, ax=ax: [torch.ops.aten.index_select.default(t.x, ax, t.idx).flatten()]),
           inputs_by_axis=lambda ax: _index_select_dim1_inputs if ax != 0 else None,
       ))

    _TRI_DIAG_VARIANTS = _vspec("diagonal", {"diagonal": "representative_legal_values"},
                                (("diagonal_minus1", -1), ("diagonal_zero", 0), ("diagonal_plus2", 2)))

    op("tril", kernel=load_kernel("base", "tril"),
       dims={"d0": 64, "d1": 64}, params={"diagonal": 0},
       tensors=[f32("x", ("d0", "d1"))], outputs=[f32_out("out0", ("d0", "d1"))],
       expected=lambda t, d: [torch.ops.aten.tril.default(t.x, d["diagonal"]).flatten()],
       plan=launch("x", out(0), u32("d0"), u32("d1"), i32("diagonal"), threads="d0 * d1"),
       semantic_variants=_TRI_DIAG_VARIANTS)

    op("triu", kernel=load_kernel("base", "triu"),
       dims={"d0": 64, "d1": 64}, params={"diagonal": 0},
       tensors=[f32("x", ("d0", "d1"))], outputs=[f32_out("out0", ("d0", "d1"))],
       expected=lambda t, d: [torch.ops.aten.triu.default(t.x, d["diagonal"]).flatten()],
       plan=launch("x", out(0), u32("d0"), u32("d1"), i32("diagonal"), threads="d0 * d1"),
       semantic_variants=_TRI_DIAG_VARIANTS)

    op("flip", kernel=load_kernel("base", "flip"), dims={"d0": 32, "d1": 128},
       params={"FLIP_ROWS": 0, "FLIP_COLS": 1},
       tensors=[f32("x", ("d0", "d1"))], outputs=[f32_out("out0", ("d0", "d1"))],
       expected=lambda t, d: [torch.ops.aten.flip.default(t.x, [-1]).contiguous().flatten()],
       plan=_BASE_PLANS.plan("flip"),
       semantic_variants=_vspec(
           ("FLIP_ROWS", "FLIP_COLS"), lambda r, c, ax, dims: {"dims": ax},
           (("dims_0", 1, 0, "all_valid_axes", [0]), ("dims_1", 0, 1, "all_valid_axes", [1]),
            ("dims_neg1", 0, 1, "negative_axis_aliases", [-1]), ("dims_0_1", 1, 1, "all_valid_axes", [0, 1])),
           expected=lambda r, c, ax, dims: (lambda t, d, dims=dims: [
               torch.ops.aten.flip.default(t.x, dims).contiguous().flatten()]),
       ))

    _CUMULATIVE_PLAN = _BASE_PLANS.plan("cumulative")

    op("cumsum", kernel=load_kernel("base", "cumsum"), dims={"d0": 32, "d1": 256},
       params={"CUM_AXIS": 1}, derived={"out_max": "d0 + d1"},
       tensors=[_stable_f32("x", ("d0", "d1"))], outputs=[f32_out("out0", ("d0", "d1"))],
       expected=lambda t, d: [torch.ops.aten.cumsum.default(t.x, -1).flatten()],
       atol=1e-3, rtol=1e-2, fuzz_atol=1.0, fuzz_rtol=1e-1, plan=_CUMULATIVE_PLAN,
       semantic_variants=_axis_variants("CUM_AXIS", lambda ax: (lambda t, d, ax=ax: [torch.ops.aten.cumsum.default(t.x, ax).flatten()])))

    op("sort", kernel=load_kernel("base", "sort"), dims={"d0": 32, "d1": 128},
       params={"SORT_AXIS": 1, "SORT_DESCENDING": 0}, derived={"out_max": "d0 + d1"},
       tensors=[f32("x", ("d0", "d1"), legal=finite())], outputs=[f32_out("out0", ("d0", "d1"))],
       expected=lambda t, d: [torch.ops.aten.sort.default(t.x, -1)[0].flatten()],
       plan=_BASE_PLANS.plan("sort"),
       semantic_variants=tuple(
           {**item,
            "tag": item["tag"] if stable is None else f"{item['tag']}_stable_{_tf(stable)}",
            **({"aten_overload": "stable"} if stable is not None else {}),
            "argument_variants": {**item["argument_variants"], **({"stable": _tf(stable)} if stable is not None else {})},
            "expected_fn": (
                (lambda t, d, ax=_axis_from_variant_tag(item["tag"]), desc=(item["context"]["SORT_DESCENDING"] == 1), st=stable: [
                    torch.ops.aten.sort.stable(t.x, stable=st, dim=ax, descending=desc)[0].flatten()])
                if stable is not None else
                (lambda t, d, ax=_axis_from_variant_tag(item["tag"]), desc=(item["context"]["SORT_DESCENDING"] == 1): [
                    torch.ops.aten.sort.default(t.x, ax, desc)[0].flatten()])
            )}
           for item in _axis_bool_variants("SORT_AXIS", "SORT_DESCENDING", "descending")
           for stable in (None, False, True)
       ))

    def _opt_variants(*args, **kwargs):
        return _optional_tensor_variants(*args, ops=OPS, **kwargs)

    def _convolution_inputs(has_bias, transposed, groups):
        def _inputs(d, seed):
            x = _small_cuda_randn((d["N"], d["C"], d["H"], d["W"]), seed, offset=301)
            w_shape = (d["C"], d["Co"] // groups, d["kH"], d["kW"]) if transposed else (d["Co"], d["C"] // groups, d["kH"], d["kW"])
            out = [x, _small_cuda_randn(w_shape, seed, offset=337)]
            if has_bias:
                out.append(_small_cuda_randn((d["Co"],), seed, offset=353))
            return out
        return _inputs

    _CONV_MODE_VARIANTS = _vspec(
        lambda hb, dl, ds, tr, opad, os, gr, gs: {
            "CONV_DH": dl[0], "CONV_DW": dl[1], "CONV_TRANSPOSED": int(tr),
            "CONV_OUTPUT_PADDING": opad, "CONV_GROUPS": gr, "CONV_HAS_BIAS": int(hb)},
        lambda hb, dl, ds, tr, opad, os, gr, gs: {
            "bias": "present" if hb else "absent", "dilation": ds, "transposed": _tf(tr),
            "output_padding": os, "groups": gs},
        (("regular_bias", True, (1, 1), "default_unit", False, 0, "default_zero", 1, "default_one"),
         ("regular_no_bias", False, (1, 1), "default_unit", False, 0, "default_zero", 1, "default_one"),
         ("regular_dilated", True, (2, 2), "representative_legal_values", False, 0, "default_zero", 1, "default_one"),
         ("regular_grouped", True, (1, 1), "default_unit", False, 0, "default_zero", 2, "representative_legal_values"),
         ("transposed", True, (1, 1), "default_unit", True, 0, "default_zero", 1, "default_one"),
         ("transposed_output_padding", True, (1, 1), "default_unit", True, 1, "representative_legal_values", 1, "default_one")),
        inputs=lambda hb, dl, ds, tr, opad, os, gr, gs: _convolution_inputs(hb, tr, gr),
        tensor_names=lambda hb, *_: ("x", "weight", "bias") if hb else ("x", "weight"),
        expected=lambda hb, dl, ds, tr, opad, os, gr, gs: (
            lambda t, d, hb=hb, dl=list(dl), tr=tr, opad=opad, gr=gr: [
                torch.ops.aten.convolution.default(
                    t.x, t.weight, t.bias if hb else None, [d["strideH"], d["strideW"]],
                    [d["padH"], d["padW"]], dl, tr, [opad, opad], gr).flatten()]),
    )

    _CONV_SHAPE_VARIANTS = _vspec(
        ("strideH", "strideW", "padH", "padW"),
        {"stride": "representative_legal_values", "padding": "representative_legal_values"},
        (("symmetric_shape", 2, 2, 1, 1), ("asymmetric_stride", 2, 3, 1, 1), ("asymmetric_padding", 2, 2, 0, 2)),
        spec="shape_family",
    )

    op("convolution", kernel=load_kernel("base", "conv2d"),
       dims={"N": dim(1, values=(1,)), "C": dim(8, values=(8,)),
             "H": dim(16, values=(16,)), "W": dim(16, values=(16,)), "Co": dim(8, values=(8,)),
             "kH": dim(3, values=(3,)), "kW": dim(3, values=(3,)),
             "padH": dim(1, values=(1,)), "padW": dim(1, values=(1,)),
             "strideH": dim(2, values=(2,)), "strideW": dim(2, values=(2,))},
       params={"CONV_DH": 1, "CONV_DW": 1, "CONV_TRANSPOSED": 0, "CONV_OUTPUT_PADDING": 0, "CONV_GROUPS": 1, "CONV_HAS_BIAS": 1},
       derived={"effH": "((kH - 1) * CONV_DH) + 1", "effW": "((kW - 1) * CONV_DW) + 1",
                "outH": "(((H - 1) * strideH - (2 * padH) + effH + CONV_OUTPUT_PADDING) if CONV_TRANSPOSED else (((H + (2 * padH) - effH) // strideH) + 1))",
                "outW": "(((W - 1) * strideW - (2 * padW) + effW + CONV_OUTPUT_PADDING) if CONV_TRANSPOSED else (((W + (2 * padW) - effW) // strideW) + 1))",
                "total": "N * Co * outH * outW"},
       tensors=[_stable_f32("x", ("N", "C", "H", "W"), legal=finite()),
                _stable_f32("weight", ("Co", "C", "kH", "kW"), legal=finite()),
                _stable_f32("bias", "Co", legal=finite())],
       outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.convolution.default(
           t.x, t.weight, t.bias, [d["strideH"], d["strideW"]], [d["padH"], d["padW"]],
           [d["CONV_DH"], d["CONV_DW"]], bool(d["CONV_TRANSPOSED"]),
           [d["CONV_OUTPUT_PADDING"], d["CONV_OUTPUT_PADDING"]], d["CONV_GROUPS"]).flatten()],
       constraints=[le("effH", "H + 2 * padH"), le("effW", "W + 2 * padW"),
                    divides("CONV_GROUPS", "C"), divides("CONV_GROUPS", "Co"),
                    "CONV_OUTPUT_PADDING < strideH", "CONV_OUTPUT_PADDING < strideW"],
       atol=1e-3, fuzz_rtol=1e-3, plan=_BASE_PLANS.plan("conv2d"),
       semantic_variants=_variant_product(_CONV_SHAPE_VARIANTS, _CONV_MODE_VARIANTS))

    op("avg_pool2d", kernel=load_kernel("base", "avg_pool2d"),
       dims={"N": 8, "C": 32, "H": 32, "W": 64, "kH": dim(2, min=1), "kW": dim(2, min=1),
             "sH": dim(2, min=1), "sW": dim(2, min=1), "pH": dim(0, min=0), "pW": dim(0, min=0)},
       params={"AVG_POOL2D_DIVISOR_OVERRIDE": 0},
       derived={"outH": "((H + (2 * pH) - kH + sH - 1) // sH) + 1",
                "outW": "((W + (2 * pW) - kW + sW - 1) // sW) + 1", "total": "N * C * outH * outW"},
       tensors=[f32("x", ("N", "C", "H", "W"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.avg_pool2d.default(
           t.x, [d["kH"], d["kW"]], [d["sH"], d["sW"]], [d["pH"], d["pW"]],
           bool(d.get("AVG_POOL2D_CEIL_MODE", 0)), bool(d.get("AVG_POOL2D_COUNT_INCLUDE_PAD", 1)),
           None if int(d.get("AVG_POOL2D_DIVISOR_OVERRIDE", 0)) <= 0 else int(d["AVG_POOL2D_DIVISOR_OVERRIDE"])).flatten()],
       constraints=[le("kH", "H + 2 * pH"), le("kW", "W + 2 * pW"), le("2 * pH", "kH"), le("2 * pW", "kW")],
       plan=launch("x", out(0), u32("N"), u32("C"), u32("H"), u32("W"),
                   u32("kH"), u32("kW"), u32("sH"), u32("sW"), u32("pH"), u32("pW"),
                   u32("outH"), u32("outW"), i32("AVG_POOL2D_CEIL_MODE"),
                   i32("AVG_POOL2D_COUNT_INCLUDE_PAD"), i32("AVG_POOL2D_DIVISOR_OVERRIDE"), threads="total"),
       semantic_variants=_variant_product(_POOL2D_SHAPE_VARIANTS, _avg_pool_modes("AVG_POOL2D", 7)))

    def _ln_inputs_hook(raw, flags, extra, d, seed):
        if extra[3]:
            return [raw[0], _small_cuda_randn((d["d0"], d["d1"]), seed, offset=131),
                    _small_cuda_randn((d["d0"], d["d1"]), seed, offset=157)]
        return raw

    op("native_layer_norm", kernel=load_kernel("base", "layer_norm"),
       dims={"d0": 32, "d1": 256}, params={"eps": 1e-5, "LN_NORMALIZE_ALL": 0},
       tensors=[_sensitive_f32("x", ("d0", "d1")), _sensitive_f32("weight", "d1"), _sensitive_f32("bias", "d1")],
       outputs=[f32_out("out0", ("d0", "d1"))],
       expected=lambda t, d: [torch.ops.aten.native_layer_norm.default(
           t.x, [t.x.shape[-1]], t.weight, t.bias, d["eps"])[0].flatten()],
       atol=1e-3, rtol=1e-3, fuzz_atol=2e-3, plan=_BASE_PLANS.plan("layer_norm"),
       semantic_variants=_variant_product(
           _opt_variants(
               "native_layer_norm", ("x",),
               (("weight", "LN_HAS_WEIGHT", "weight"), ("bias", "LN_HAS_BIAS", "bias")),
               lambda t, d, hw, hb, norm_all: [torch.ops.aten.native_layer_norm.default(
                   t.x, [d["d0"], d["d1"]] if norm_all else [d["d1"]],
                   t.weight if hw else None, t.bias if hb else None, d["eps"])[0].flatten()],
               flag_combos=((True, True), (True, False), (False, True), (False, False)),
               extra_flags=(
                   ("last_dim", {"LN_NORMALIZE_ALL": 0}, {"normalized_shape": "trailing_single_axis"}, False),
                   ("all_dims", {"LN_NORMALIZE_ALL": 1}, {"normalized_shape": "representative_legal_values"}, True),
               ),
               tag_fn=lambda flags, extra, _: f"{_AFFINE_TAGS[flags]}_{extra[0]}",
               inputs_hook=_ln_inputs_hook),
           _context_arg_variants("eps", "eps", (("default", 1e-5), ("large", 1e-3))),
       ))

    op("_fused_rms_norm", kernel=load_kernel("base", "fused_rms_norm"),
       dims={"B": 4, "T": 32, "C": 128}, params={"eps": 1.1920928955078125e-7},
       derived={"rms_rows": "B * T"},
       tensors=[_sensitive_f32("x", ("B", "T", "C")), _sensitive_f32("weight", "C")],
       outputs=[f32_out("y", ("B", "T", "C")), f32_out("rstd", ("B", "T", 1))],
       expected=lambda t, d: list(torch.ops.aten._fused_rms_norm.default(t.x, [d["C"]], t.weight, d["eps"])),
       atol=1e-3, rtol=1e-3, fuzz_atol=2e-3, fuzz_rtol=2e-3, plan=_BASE_PLANS.plan("fused_rms_norm"),
       semantic_variants=_variant_product(
           _FUSED_RMS_NORM_SHAPE_VARIANTS,
           _opt_variants(
               "_fused_rms_norm", ("x",), (("weight", "RMS_HAS_WEIGHT", "weight"),),
               lambda t, d, hw: list(torch.ops.aten._fused_rms_norm.default(
                   t.x, [d["C"]], t.weight if hw else None, d["eps"])),
               flag_combos=((True,), (False,)),
               tag_fn=lambda flags, *_: "weight_present" if flags[0] else "weight_absent"),
           _context_arg_variants("eps", "eps", (("default", 1.1920928955078125e-7), ("large", 1e-4))),
       ))

    _BATCH_NORM_VARIANT_SPECS = tuple(
        (training, has_stats, has_weight, has_bias)
        for training, stat_options in ((False, (True,)), (True, (False, True)))
        for has_stats in stat_options
        for has_weight in (False, True)
        for has_bias in (False, True)
    )

    op("native_batch_norm", kernel=_BATCH_NORM_KERNEL,
       dims={"N": 8, "C": 32, "H": 16, "W": 32}, params={"momentum": 0.1, "eps": 1e-5},
       derived={"HW": "H * W", "total": "N * C * HW"},
       tensors=[_sensitive_f32("x", ("N", "C", "H", "W")), _sensitive_f32("weight", "C"),
                _sensitive_f32("bias", "C"), _sensitive_f32("mean", "C"),
                _sensitive_f32("var", "C", legal=finite(min=0.0))],
       outputs=[f32_out("out", "total"), f32_out("save_mean", "C"), f32_out("save_rstd", "C")],
       expected=lambda t, d: list(torch.ops.aten.native_batch_norm.default(
           t.x, t.weight, t.bias, t.mean, t.var, False, d["momentum"], d["eps"])),
       atol=1e-3, fuzz_rtol=1e-3,
       plan={"steps": [
           _batch_norm_step(
               hw, hb, hs, tr, save_outputs=True,
               when=f"BN_TRAINING == {int(tr)} and BN_HAS_RUNNING_STATS == {int(hs)} and BN_HAS_WEIGHT == {int(hw)} and BN_HAS_BIAS == {int(hb)}")
           for tr, hs, hw, hb in _BATCH_NORM_VARIANT_SPECS
       ]},
       semantic_variants=_variant_product(
           _opt_variants(
               "native_batch_norm", ("x",),
               (("weight", "BN_HAS_WEIGHT", "weight"), ("bias", "BN_HAS_BIAS", "bias"),
                (("mean", "var"), "BN_HAS_RUNNING_STATS", ("running_mean", "running_var"))),
               lambda t, d, hw, hb, hs, tr: list(torch.ops.aten.native_batch_norm.default(
                   t.x, t.weight if hw else None, t.bias if hb else None,
                   t.mean.clone() if hs else None, t.var.clone() if hs else None,
                   tr, d["momentum"], d["eps"])),
               flag_combos=[(hw, hb, hs) for hs in (False, True) for hw in (False, True) for hb in (False, True)],
               extra_flags=(("eval", {"BN_TRAINING": 0}, {"training": "false"}, False),
                            ("train", {"BN_TRAINING": 1}, {"training": "true"}, True)),
               extra_first=True,
               filter_fn=lambda flags, extra: extra[3] or flags[2],
               tag_fn=lambda f, ex, _: (
                   f"{ex[0]}{'_stats' if f[2] else '_no_stats'}"
                   f"{'_weight' if f[0] else '_no_weight'}{'_bias' if f[1] else '_no_bias'}")),
           _BATCH_NORM_NUMERIC_VARIANTS,
       ))

    _cat_dim1_inputs = lambda d, seed: [
        _small_cuda_randn((d["d0"], d["d1"]), seed),
        _small_cuda_randn((d["d0"], d["d2"]), seed, offset=503),
        _small_cuda_randn((d["d0"], d["d3"]), seed, offset=907),
    ]

    op("cat", kernel=load_kernel("base", "cat"), dims={"d0": 32, "d1": 64, "d2": 128, "d3": 16},
       params={"CAT_AXIS": 0, "CAT_INPUT_COUNT": 2},
       derived={"total": "((d0 + d1 + (d3 if CAT_INPUT_COUNT == 3 else 0)) * d2) if CAT_AXIS == 0 else (d0 * (d1 + d2 + (d3 if CAT_INPUT_COUNT == 3 else 0)))"},
       tensors=[f32("a", ("d0", "d2")), f32("b", ("d1", "d2")), f32("c", ("d3", "d2"))],
       outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.cat.default([t.a, t.b], 0).flatten()],
       plan=_BASE_PLANS.plan("cat"),
       semantic_variants=tuple(
           {**item, "tag": f"{item['tag']}_{input_tag}",
            "context": {**item["context"], "CAT_INPUT_COUNT": ic},
            "argument_variants": {**item["argument_variants"], "tensors": input_tag},
            **({"inputs_fn": _cat_dim1_inputs} if item["tag"] != "dim_0" else {}),
            "tensor_names": ("a", "b") if ic == 2 else ("a", "b", "c"),
            "expected_fn": (lambda t, d, ax=_axis_from_variant_tag(item["tag"]), ic=ic: [
                torch.ops.aten.cat.default([t.a, t.b] if ic == 2 else [t.a, t.b, t.c], ax).flatten()]),
            "specialization": "shape_family"}
           for item in _axis_only_variants("CAT_AXIS")
           for input_tag, ic in (("two_tensors", 2), ("three_tensors", 3))
       ))

    op("slice", kernel=load_kernel("base", "slice"),
       dims={"d0": 32, "d1": 64, "start": dim(4, min=0), "length": dim(8, min=1, max=8)},
       params={"SLICE_AXIS": 0, "SLICE_STEP": 1},
       derived={"stop": "start + length * SLICE_STEP", "out_max": "length * (d0 + d1)"},
       tensors=[f32("x", ("d0", "d1"))], outputs=[f32_out("out0", "out_max")],
       expected=lambda t, d: [torch.ops.aten.slice.Tensor(t.x, 0, d["start"], d["stop"], d["SLICE_STEP"]).contiguous().flatten()],
       constraints=[le("start + length * SLICE_STEP", "d0"), le("start + length * SLICE_STEP", "d1")],
       plan=_BASE_PLANS.plan("slice"),
       semantic_variants=_variant_product(
           _slice_window_variants((("from_zero", 0, 5), ("middle", 4, 8), ("late", 17, 7))),
           tuple(
               {**item, "tag": f"{item['tag']}_step_{step}", "context": {**item["context"], "SLICE_STEP": step},
                "argument_variants": {**item["argument_variants"], "step": "representative_legal_values"},
                "expected_fn": (lambda t, d, ax=_axis_from_variant_tag(item["tag"]): [
                    torch.ops.aten.slice.Tensor(t.x, ax, d["start"], d["stop"], d["SLICE_STEP"]).contiguous().flatten()])}
               for item in _axis_only_variants("SLICE_AXIS") for step in (1, 2)),
       ))

    op("select", kernel=load_kernel("base", "select"),
       dims={"d0": 32, "d1": 64, "idx": dim(5, min=0)}, params={"SELECT_AXIS": 0},
       derived={"out_max": "d0 + d1"}, tensors=[f32("x", ("d0", "d1"))], outputs=[f32_out("out0", "out_max")],
       expected=lambda t, d: [torch.ops.aten.select.int(t.x, 0, d["idx"]).contiguous()],
       constraints=[lt("idx", "d0"), lt("idx", "d1")], plan=_BASE_PLANS.plan("select"),
       semantic_variants=_variant_product(
           _SELECT_INDEX_VARIANTS,
           _axis_variants("SELECT_AXIS", lambda ax: (lambda t, d, ax=ax: [torch.ops.aten.select.int(t.x, ax, d["idx"]).contiguous()])),
       ))

    _narrow_tensor_start_inputs = lambda d, seed: [_small_cuda_randn((d["d0"], d["d1"]), seed),
                                                  torch.tensor(int(d["start"]), device="cuda", dtype=torch.int64)]

    op("narrow", kernel=load_kernel("base", "narrow"),
       dims={"d0": 32, "d1": 64, "start": dim(4, min=0), "length": dim(10, min=1)},
       params={"NARROW_AXIS": 0}, derived={"out_max": "length * (d0 + d1)"},
       tensors=[f32("x", ("d0", "d1")), i64("start_tensor", ())], outputs=[f32_out("out0", "out_max")],
       expected=lambda t, d: [torch.ops.aten.narrow.default(t.x, 0, d["start"], d["length"]).contiguous().flatten()],
       constraints=[le("start + length", "d0"), le("start + length", "d1")], plan=_BASE_PLANS.plan("narrow"),
       semantic_variants=_variant_product(
           _slice_window_variants((("from_zero", 0, 5), ("middle", 4, 10), ("late", 17, 7)), end_arg="length"),
           _axis_variants("NARROW_AXIS", lambda ax: (lambda t, d, ax=ax: [
               torch.ops.aten.narrow.default(t.x, ax, d["start"], d["length"]).contiguous().flatten()]))
           + _vspec(
               "NARROW_AXIS", lambda ax_val, arg_st, ax: {"dim": arg_st, "start": "zero_dim_int_tensor"},
               (("tensor_start_dim_0", 0, "all_valid_axes", 0),
                ("tensor_start_dim_1", 1, "all_valid_axes", 1),
                ("tensor_start_dim_neg1", 1, "negative_axis_aliases", -1)),
               overload="Tensor", inputs=lambda *_: _narrow_tensor_start_inputs,
               expected=lambda ax_val, arg_st, ax: (lambda t, d, ax=ax: [
                   torch.ops.aten.narrow.Tensor(t.x, ax, t.start_tensor, d["length"]).contiguous().flatten()]),
           ),
       ))

    op("expand", kernel=load_kernel("base", "expand"),
       dims={"d0": 1, "d1": 128, "d2": 64}, derived={"total": "d2 * d1"},
       tensors=[f32("x", ("d0", "d1"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.expand.default(t.x, [d["d2"], t.x.shape[1]]).contiguous().flatten()],
       constraints=[c("((d0 == 1) + (d0 == d2)) >= 1")],
       plan=launch("x", out(0), u32("d0"), u32("d1"), u32("d2"), u32("d1"), threads="total"),
       semantic_variants=_variant_product(
           _vspec(("d0", "d1", "d2"), {"size": "representative_legal_values"},
                  (("broadcast_rows", 1, 128, 64), ("same_rows", 32, 128, 32), ("small_output", 1, 37, 8)), spec="shape_family"),
           _vspec((), lambda v: {"implicit": _tf(v)}, (("implicit_false", False), ("implicit_true", True)),
                  expected=lambda v: (lambda t, d, v=v: [
                      torch.ops.aten.expand.default(t.x, [d["d2"], t.x.shape[1]], implicit=v).contiguous().flatten()])),
       ))

    op("repeat", kernel=load_kernel("base", "repeat"), dims={"d0": 32, "d1": 64, "rr": 3, "rc": 2},
       derived={"total": "d0 * rr * d1 * rc"}, tensors=[f32("x", ("d0", "d1"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.repeat.default(t.x, [d["rr"], d["rc"]]).contiguous().flatten()],
       plan=launch("x", out(0), u32("d0"), u32("d1"), u32("rr"), u32("rc"), threads="total"),
       semantic_variants=_vspec(
           ("rr", "rc"), {"repeats": "representative_legal_values"},
           (("identity", 1, 1), ("rows_only", 3, 1), ("cols_only", 1, 2), ("both_axes", 3, 2), ("asymmetric", 2, 5)),
           spec="shape_family",
       ))

    op("constant_pad_nd", kernel=load_kernel("base", "constant_pad"),
       dims={"N": 8, "H": 32, "W": 64, "padL": dim(1, min=0), "padR": dim(1, min=0),
             "padT": dim(1, min=0), "padB": dim(1, min=0)},
       params={"value": 0.0},
       derived={"outH": "H + padT + padB", "outW": "W + padL + padR", "total": "N * outH * outW"},
       tensors=[f32("x", ("N", "H", "W"))], outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.ops.aten.constant_pad_nd.default(
           t.x, [d["padL"], d["padR"], d["padT"], d["padB"]], d["value"]).flatten()],
       plan=launch("x", out(0), u32("H"), u32("W"), u32("outH"), u32("outW"),
                   u32("padT"), u32("padL"), f32_scalar("value"), u32("total"), threads="total"),
       semantic_variants=_variant_product(
           _vspec(("padL", "padR", "padT", "padB"), {"pad": "representative_legal_values"},
                  (("no_pad", 0, 0, 0, 0), ("symmetric_pad", 1, 1, 1, 1), ("asymmetric_pad", 0, 2, 1, 3)), spec="shape_family"),
           _context_arg_variants("value", "value", (("zero", 0.0), ("negative", -3.0))),
       ),
       runtime_params=("value",))

    _mse_x, _mse_target = f32("x", ("d0", "d1")), f32("target", ("d0", "d1"))

    op("mse_loss", paths=[
           path("same_shape", load_kernel("base", "mse"),
                launch=launch("x", "target", out(0), u32("total"), i32("MSE_REDUCTION"),
                              grid="1 if MSE_REDUCTION != 0 else ((total + 255) // 256)"),
                when="MSE_X_BCAST == 0 and MSE_TARGET_BCAST == 0"),
           path("broadcast", _MSE_BROADCAST_KERNEL,
                launch=launch("x", "target", out(0), i32("MSE_REDUCTION"),
                              u32("MSE_X_BCAST"), u32("MSE_TARGET_BCAST"), u32("d0"), u32("d1"),
                              grid="1 if MSE_REDUCTION != 0 else ((total + 255) // 256)"),
                otherwise=True),
       ],
       dims={"d0": 32, "d1": 64}, derived={"total": "d0*d1"},
       params={"MSE_REDUCTION": 1, "MSE_X_BCAST": 0, "MSE_TARGET_BCAST": 0},
       tensors=[_mse_x, _mse_target], outputs=[f32_out("out0", ("d0", "d1"))],
       expected=lambda t, d: [torch.ops.aten.mse_loss.default(t.x, t.target, 1).unsqueeze(0)],
       atol=1e-4, fuzz_rtol=1e-3,
       semantic_variants=_variant_product(
           _vspec("MSE_REDUCTION", lambda v: {"reduction": ("none", "mean", "sum")[v]},
                  (("reduction_none", 0), ("reduction_mean", 1), ("reduction_sum", 2)),
                  expected=lambda v: (lambda t, d, v=v: [torch.ops.aten.mse_loss.default(t.x, t.target, v)])),
           _broadcast_variants(_mse_x, _mse_target, arg_names=("self", "target"),
                               context_keys=("MSE_X_BCAST", "MSE_TARGET_BCAST")),
       ))

    def _sdpa_step(has_mask, is_causal, scale_value=None, enable_gqa=False, has_dropout_mask=False):
        scale_expr = "SDPA_SCALE" if scale_value is not None else "-1.0"
        dmask_idx = 4 if has_mask and has_dropout_mask else (3 if has_dropout_mask else 0)
        return {
            "kernel": 0, "block": 256, "threads": "total",
            "when": (
                f"SDPA_HAS_MASK == {int(has_mask)} and SDPA_IS_CAUSAL == {int(is_causal)} and "
                f"SDPA_USE_CUSTOM_SCALE == {int(scale_value is not None)} and "
                f"SDPA_ENABLE_GQA == {int(enable_gqa)} and SDPA_HAS_DROPOUT_MASK == {int(has_dropout_mask)}"
            ),
            "params": [
                {"ptr": "input", "idx": 0}, {"ptr": "input", "idx": 1}, {"ptr": "input", "idx": 2},
                {"ptr": "input", "idx": 3 if has_mask else 0}, {"ptr": "input", "idx": dmask_idx},
                {"ptr": "output", "idx": 0},
                {"scalar": "uint32", "expr": "B"}, {"scalar": "uint32", "expr": "H"},
                {"scalar": "uint32", "expr": "S"}, {"scalar": "uint32", "expr": "D"},
                {"scalar": "int32", "expr": int(has_mask)}, {"scalar": "int32", "expr": int(is_causal)},
                {"scalar": "float32", "expr": scale_expr}, {"scalar": "int32", "expr": int(enable_gqa)},
                {"scalar": "float32", "expr": "SDPA_DROPOUT_P"}, {"scalar": "int32", "expr": int(has_dropout_mask)},
            ],
        }

    def _sdpa_expected(has_mask, is_causal, scale_value=None, enable_gqa=False, dropout_p=0.0, has_dropout_mask=False):
        def _expected(t, d):
            mask = t.M if has_mask else None
            p = float(d.get("SDPA_DROPOUT_P", dropout_p))
            if p >= 1.0:
                return [torch.zeros_like(t.Q).flatten()]
            if p > 0.0:
                scale = scale_value if scale_value is not None else (float(d["D"]) ** -0.5)
                scores = torch.matmul(t.Q, t.K.transpose(-2, -1)) * scale
                if mask is not None:
                    scores = scores + mask
                if is_causal:
                    causal = torch.ones(d["S"], d["S"], dtype=torch.bool, device=t.Q.device).tril()
                    scores = scores.masked_fill(~causal, float("-inf"))
                weights = torch.softmax(scores, dim=-1)
                if not has_dropout_mask:
                    raise RuntimeError("SDPA dropout fixture requires Dmask input")
                return [torch.matmul(weights * t.Dmask.to(weights.dtype) / (1.0 - p), t.V).flatten()]
            return [torch.nn.functional.scaled_dot_product_attention(
                t.Q, t.K, t.V, attn_mask=mask, is_causal=is_causal,
                dropout_p=p, scale=scale_value, enable_gqa=enable_gqa).flatten()]
        return _expected

    def _sdpa_inputs(has_mask, dropout_p=0.0, has_dropout_mask=False):
        def _inputs(d, seed):
            out = list(OPS["scaled_dot_product_attention"]["inputs"](d, seed))
            if has_mask:
                rows = torch.arange(d["S"], device="cuda").view(d["S"], 1)
                cols = torch.arange(d["S"], device="cuda").view(1, d["S"])
                out.append(torch.where((rows * 13 + cols * 7 + int(seed)) % 5 == 0,
                                       torch.full((d["S"], d["S"]), -3.0, device="cuda"),
                                       torch.zeros((d["S"], d["S"]), device="cuda")))
            if has_dropout_mask:
                if dropout_p <= 0.0:
                    out.append(torch.ones((d["B"], d["H"], d["S"], d["S"]), dtype=torch.bool, device="cuda"))
                else:
                    thresh = int(round((1.0 - float(dropout_p)) * 10_000))
                    flat = torch.arange(d["B"] * d["H"] * d["S"] * d["S"], device="cuda")
                    out.append(((flat * 1103515245 + int(seed) * 12345 + 67890) % 10_000 < thresh).view(d["B"], d["H"], d["S"], d["S"]))
            return out
        return _inputs

    op("scaled_dot_product_attention", kernel=load_kernel("base", "sdpa"),
       dims={"B": 4, "H": 8, "S": 64, "D": 64},
       params={"SDPA_HAS_MASK": 0, "SDPA_IS_CAUSAL": 0, "SDPA_USE_CUSTOM_SCALE": 0,
               "SDPA_SCALE": 0.125, "SDPA_ENABLE_GQA": 0, "SDPA_DROPOUT_P": 0.0, "SDPA_HAS_DROPOUT_MASK": 0},
       derived={"total": "B * H * S * D"},
       tensors=[_stable_f32("Q", ("B", "H", "S", "D"), legal=finite(), stable=_STABLE_ATTENTION),
                _stable_f32("K", ("B", "H", "S", "D"), legal=finite(), stable=_STABLE_ATTENTION),
                _stable_f32("V", ("B", "H", "S", "D"), legal=finite(), stable=_STABLE_ATTENTION)],
       outputs=[f32_out("out0", "total")],
       expected=lambda t, d: [torch.nn.functional.scaled_dot_product_attention(t.Q, t.K, t.V).flatten()],
       atol=2e-2, rtol=5e-3, fuzz_atol=2e-2, fuzz_rtol=5e-3,
       plan={"steps": [
           _sdpa_step(False, False), _sdpa_step(False, True), _sdpa_step(True, False),
           _sdpa_step(False, False, scale_value=0.125),
           _sdpa_step(False, False, enable_gqa=True),
           _sdpa_step(False, False, has_dropout_mask=True),
       ]},
       semantic_variants=_vspec(
           lambda hm, ic, sc, gqa, dp, hdm: {
               "SDPA_HAS_MASK": int(hm), "SDPA_IS_CAUSAL": int(ic),
               "SDPA_USE_CUSTOM_SCALE": int(sc is not None), "SDPA_ENABLE_GQA": int(gqa),
               "SDPA_DROPOUT_P": dp, "SDPA_HAS_DROPOUT_MASK": int(hdm),
               **({"SDPA_SCALE": sc} if sc is not None else {})},
           lambda hm, ic, sc, gqa, dp, hdm: {
               "attn_mask": "present" if hm else "absent", "is_causal": _tf(ic),
               **({"scale": "parameterized_numeric_values"} if sc is not None else {}),
               "enable_gqa": _tf(gqa),
               "dropout_p": "parameterized_numeric_values" if dp != 0.0 else "zero"},
           (("no_mask", False, False, None, False, 0.0, False),
            ("causal", False, True, None, False, 0.0, False),
            ("mask", True, False, None, False, 0.0, False),
            ("custom_scale", False, False, 0.125, False, 0.0, False),
            ("enable_gqa", False, False, None, True, 0.0, False),
            ("dropout_p025", False, False, None, False, 0.25, True),
            ("dropout_p1", False, False, None, False, 1.0, False)),
           inputs=lambda hm, ic, sc, gqa, dp, hdm: _sdpa_inputs(hm, dp, hdm),
           tensor_names=lambda hm, ic, sc, gqa, dp, hdm: ("Q", "K", "V") + (("M",) if hm else ()) + (("Dmask",) if hdm else ()),
           expected=lambda hm, ic, sc, gqa, dp, hdm: _sdpa_expected(hm, ic, sc, gqa, dp, hdm),
       ))

    def _native_dropout_expected(train):
        if train is False:
            return lambda t, d: [t.x.clone(), torch.ones_like(t.mask)]
        return lambda t, d: [t.x * t.mask * d["scale"], t.mask.clone()]

    op("native_dropout", kernel=load_kernel("base", "dropout"),
       params={"p": 0.5, "DROP_TRAIN": 1}, derived={"scale": "1.0 / (1.0 - p)"},
       tensors=["x", bool_("mask")], outputs=[f32_out("out0", "n"), bool_out("mask", "n")],
       expected=_native_dropout_expected(True),
       plan=launch("x", "mask", out(0), out(1), f32_scalar("scale"), u32("DROP_TRAIN"), u32("n")),
       semantic_variants=_vspec(
           lambda tt, tr, p: {"p": p, "DROP_TRAIN": 0 if tr is False else 1},
           lambda tt, tr, p: {"p": "parameterized_numeric_values", "train": tt},
           (("train_true", "true", True, 0.25), ("train_false", "false", False, 0.5), ("train_none", "none", None, 0.75)),
           expected=lambda tt, tr, p: _native_dropout_expected(tr),
       ))
