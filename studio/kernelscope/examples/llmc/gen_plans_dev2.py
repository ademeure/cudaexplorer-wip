"""Plans for the llm.c dev/cuda files fused_residual_forward .. trimat_forward and nccl_all_reduce."""
from gen_plans_core import DevFile, first_block, sms_dims, zero


def dev_fused_residual_forward():
    d = DevFile("fused_residual_forward.cu")
    rnd = d.rnd
    bref, bnote = first_block(d)
    sizes = f"main() ({d.span('int B = 8;', 'int C = 768;')})"
    call = d.span("fused_residual_forward(kernel_num, d_residual",
                  "B*T, C, block_size);")

    def base(p):
        p.dim("B", 8, d.at("int B = 8;"))
        p.dim("T", 1024, d.at("int T = 1024;"))
        p.dim("C", 768, d.at("int C = 768;"))
        p.dim("N", "B*T", f"{call} main() passes N = B*T")
        p.dim("block_size", 32, f"{bref} block_sizes[0]")
        return p

    def half(buf, n, e, ref):
        return (f"{buf}, cudaMalloc'd as {n} floats ({ref}) and used as "
                f"bf16: {e} elements")

    mean = (zero("2*N"), half("d_mean", "B*T", "2*B*T",
                              d.at("cudaMalloc(&d_mean, B * T * sizeof(float))")))
    rstd = (zero("2*N"), half("d_rstd", "B*T", "2*B*T",
                              d.at("cudaMalloc(&d_rstd, B * T * sizeof(float))")))
    weight = (rnd("2*C", 3),
              f"make_random_float(C) ({d.at('float* weight = make_random_float(C);')}) into "
              + half("d_weight", "C", "2*C", d.at("cudaMalloc(&d_weight, C * sizeof(float))"))
              + ", the first C filled")
    bias = (rnd("2*C", 4),
            f"make_random_float(C) ({d.at('float* bias = make_random_float(C);')}) into "
            + half("d_bias", "C", "2*C", d.at("cudaMalloc(&d_bias, C * sizeof(float))"))
            + ", the first C filled")
    residual = (zero("B*T*C"), d.at("cudaMemset(d_residual, 0"))
    normed = (zero("B*T*C"), f"d_normed ({d.at('cudaMalloc(&d_normed')})")
    inp1 = (rnd("B*T*C", 1), d.at("float* inp1 = make_random_float(B * T * C);"))
    inp2 = (rnd("B*T*C", 2), d.at("float* inp2 = make_random_float(B * T * C);"))

    def fused_args(p):
        p.arg("residual", *residual)
        p.arg("normed", *normed)
        p.arg("mean", *mean)
        p.arg("rstd", *rstd)
        p.arg("inp1", *inp1)
        p.arg("inp2", *inp2)
        p.arg("weight", *weight)
        p.arg("bias", *bias)
        p.arg("N", "N")
        p.arg("C", "C")

    f1 = "void fused_residual_forward1("
    p = base(d.plan("residual_forward_kernel1",
                    launch=f"fused_residual_forward1 ({d.at('residual_forward_kernel1<<<')})",
                    block_note=bnote, sizes=sizes))
    p.grid("ceil_div(N*C, block_size)",
           d.at("const int grid_size_resid = ceil_div(N * C, block_size);"))
    p.block("block_size", bref)
    p.arg("out", *residual)
    p.arg("inp1", *inp1)
    p.arg("inp2", *inp2)
    p.arg("N", "N*C", f"{d.at('residual_forward_kernel1<<<')} the launch passes N*C")

    p = base(d.plan("layernorm_forward_kernel1",
                    launch=f"fused_residual_forward1 ({d.at('layernorm_forward_kernel1<<<')})",
                    block_note=bnote, sizes=sizes))
    p.grid("ceil_div(N, block_size)",
           d.at("const int grid_size_ln = ceil_div(N, block_size);", after=f1))
    p.block("block_size", bref)
    p.arg("out", *normed)
    p.arg("mean", *mean)
    p.arg("rstd", *rstd)
    p.arg("inp", rnd("B*T*C", 101),
          f"residual, residual_forward_kernel1's output "
          f"({d.at('residual_forward_kernel1<<<')}); a randn stand-in")
    p.arg("weight", *weight)
    p.arg("bias", *bias)
    p.arg("N", "N")
    p.arg("C", "C")

    fn = "^void fused_residual_forward2("
    p = base(d.plan("fused_residual_forward2",
                    launch=f"fused_residual_forward2 ({d.span(fn, 'cudaCheck')})",
                    block_note=bnote, sizes=sizes))
    p.grid("ceil_div(N, block_size)",
           d.at("const int grid_size = ceil_div(N, (int)(block_size));", after=fn))
    p.block("block_size", bref)
    fused_args(p)

    for kern, host in (("fused_residual_forward3", "fused_residual_forward3"),
                       ("fused_residual_forward_kernel4", "fused_residual_forward4"),
                       ("fused_residual_forward_kernel5", "fused_residual_forward5")):
        fn = f"^void {host}("
        p = base(d.plan(kern, launch=f"{host} ({d.at(f'{kern}<<<', after=fn)})",
                        block_note=bnote, sizes=sizes))
        p.dim("block_y", "block_size/32", d.at("int block_y = block_size / 32;", after=fn))
        p.grid("ceil_div(N, block_y)",
               d.at("const int grid_size = ceil_div(N, block_y);", after=fn))
        p.block("32, block_y", d.at(f"{kern}<<<", after=fn))
        if kern.endswith("5"):
            p.smem("(2 + block_y)*C*2",
                   f"{d.at('size_t smem = (2 + block_y) * C * sizeof(floatX);', after=fn)} "
                   "sizeof(floatX) = 2")
        fused_args(p)

    fn = "void fused_residual_forward6("
    p = base(d.plan("fused_residual_forward_kernel6",
                    launch=f"fused_residual_forward6 "
                           f"({d.at('fused_residual_forward_kernel6<<<', after=fn)})",
                    block_note=bnote, sizes=sizes))
    p.dim("warps_per_token", "max(1, C/8/32)",
          f"{d.at('int warps_per_token = max(1, C / Packed128<floatX>::size / 32);')} "
          "Packed128<bf16>::size = 8")
    p.dim("total_warps", "block_size/32", d.at("int total_warps = block_size / 32;", after=fn))
    p.dim("block_z", "max(1, total_warps/warps_per_token)",
          d.at("int block_z = max(1, total_warps / warps_per_token);"))
    p.dim("block_y", "max(1, total_warps/block_z)",
          d.at("int block_y = max(1, total_warps / block_z);"))
    p.grid("64*num_sms",
           f"{d.at('const int num_blocks = max(1, cuda_threads_per_SM * cuda_num_SMs / block_size);')} "
           "2048 threads per SM / 32 on a B300")
    p.block("32, block_y, block_z", d.at("fused_residual_forward_kernel6<<<", after=fn))
    p.smem("(2 + block_z)*C*2 + 64*4*block_z",
           d.at("size_t smem = (2 + block_z) * C * sizeof(floatX) + 64 * sizeof(float) * block_z;"))
    fused_args(p)


def _elementwise(fname, kernels, bufs, dispatch):
    """gelu/residual elementwise kernels: one N = B*T*C launch per kernel."""
    d = DevFile(fname)
    bref, bnote = first_block(d)
    sizes = f"main() ({d.span('int B = 8;', 'int C = 768;')})"
    for kern, host, per in kernels:
        fn = f"^void {host}("
        p = d.plan(kern, launch=f"{host} ({d.span(fn, f'{kern}<<<')})",
                   block_note=bnote, sizes=sizes)
        p.dim("B", 8, d.at("int B = 8;"))
        p.dim("T", 1024, d.at("int T = 1024;"))
        p.dim("C", 768, d.at("int C = 768;"))
        p.dim("N", "B*T*C", f"{d.at(dispatch.format(host=host))} passes B * T * C")
        p.dim("block_size", 32, f"{bref} block_sizes[0]")
        if per == 1:
            p.grid("ceil_div(N, block_size)",
                   d.at("const int grid_size = ceil_div(N, block_size);", after=fn))
        else:
            gl = d.s.line("const int grid_size = ceil_div(N,", after=fn)
            p.grid("ceil_div(N, block_size*8)",
                   f"{d.s.rel}:{gl} x128::size = 8 at bf16")
        p.block("block_size", bref)
        for name, val, why in bufs(d):
            p.arg(name, val, why)
        p.arg("N", "N")


def dev_gelu_forward():
    def bufs(d):
        return [("out", zero("N"), f"d_out ({d.at('cudaMalloc(&d_out')})"),
                ("inp", d.rnd("N", 1), d.at("float* inp = make_random_float(B * T * C);"))]
    _elementwise("gelu_forward.cu",
                 [("gelu_forward_kernel1", "gelu_forward1", 1),
                  ("gelu_forward_kernel2", "gelu_forward2", 8)],
                 bufs, "{host}(out, inp, B * T * C, block_size);")


def dev_gelu_backward():
    def bufs(d):
        return [("dinp", zero("N"), f"d_dinp ({d.at('cudaMalloc(&d_dinp')})"),
                ("inp", d.rnd("N", 1), d.at("float* inp = make_random_float(B * T * C);")),
                ("dout", d.rnd("N", 2), d.at("float* dout = make_random_float(B * T * C);"))]
    _elementwise("gelu_backward.cu",
                 [("gelu_backward1", "gelu_backward1", 1),
                  ("gelu_backward2", "gelu_backward2", 8)],
                 bufs, "{host}(dinp, inp, dout, B * T * C, block_size);")


def dev_residual_forward():
    def bufs(d):
        return [("out", zero("N"), f"d_out ({d.at('cudaMalloc(&d_out')})"),
                ("inp1", d.rnd("N", 1), d.at("float* inp1 = make_random_float(B * T * C);")),
                ("inp2", d.rnd("N", 2), d.at("float* inp2 = make_random_float(B * T * C);"))]
    _elementwise("residual_forward.cu",
                 [("residual_forward_kernel1", "residual_forward1", 1),
                  ("residual_forward_kernel2", "residual_forward2", 8)],
                 bufs, "residual_forward(kernel_num, d_out, d_inp1, d_inp2, B * T * C, block_size);")


def dev_global_norm():
    d = DevFile("global_norm.cu")
    bref, bnote = first_block(d)
    sizes = f"main() ({d.span('int C = 768;', 'size_t num_params =')})"
    scaled = (f"main() also scales every value by 1e-3 "
              f"({d.at('inp[i] *= 1e-3;')}), which a recipe cannot")

    def base(p):
        p.dim("C", 768, d.at("int C = 768;"))
        p.dim("L", 12, d.at("int L = 12;"))
        p.dim("num_params", "(C*4*C + C*C)*2*L",
              d.at("size_t num_params = (size_t)(C * 4*C + C*C) * 2 * L;"))
        return p

    data = (d.rnd("num_params", 1),
            f"{d.at('float* inp = make_random_float(num_params);')}; {scaled}")
    out = (zero(1024), f"{d.at('cudaMalloc(&d_out,  1024 * sizeof(float))')} "
                       "1024 floats, the first one memset to 0")
    for k in (1, 2, 3):
        fn = f"void global_norm{k}("
        p = base(d.plan(f"norm_kernel{k}", ("__nv_bfloat16",),
                        launch=f"global_norm{k} ({d.span(fn, 'cudaCheck')})",
                        block_note=bnote, sizes=sizes))
        p.grid("64*num_sms",
               f"{d.at('const int grid_size =', after=fn)} "
               "threads per SM x SMs / block_size: 2048/32 per SM on a B300")
        p.block("block_size", bref)
        p.dim("block_size", 32, f"{bref} block_sizes[0]")
        p.arg("out", *out)
        p.arg("data", *data)
        p.arg("count", "num_params")

    fn = "void global_norm4("
    assert_ref = d.at("assert(grid_size < 1024);")
    p = base(d.plan("norm_kernel4", ("__nv_bfloat16",),
                    launch=f"global_norm4 ({d.at('norm_kernel4<<<')})",
                    block_note=f"512: the first block_sizes[] entry ({bref}) that "
                               f"passes assert(grid_size < 1024) ({assert_ref}) "
                               "on a B300: 148 SMs x 2048 / block_size is 2368 "
                               "at 32 (raised to 128), 1184 at 256, 592 at 512",
                    sizes=sizes))
    p.grid("4*num_sms", f"{d.at('const int grid_size =', after=fn)} 2048/512 per SM")
    p.block([512, 1, 1], "see block: above")
    p.arg("out", *out)
    p.arg("data", *data)
    p.arg("count", "num_params")

    p = base(d.plan("global_norm_aggregate_kernel",
                    launch=f"global_norm4 ({d.at('global_norm_aggregate_kernel<<<1, 1024>>>')})",
                    block_note="1024, fixed by the launcher", sizes=sizes))
    sms_dims(p, d.common)
    p.grid([1, 1, 1], d.at("global_norm_aggregate_kernel<<<1, 1024>>>"))
    p.block([1024, 1, 1], d.at("global_norm_aggregate_kernel<<<1, 1024>>>"))
    p.arg("out", d.rnd(1024, 101),
          "norm_kernel4's per-block sums in d_out; a randn stand-in")
    p.arg("count", "threads_per_SM*SMs/512",
          "norm_kernel4's grid_size at block 512 (see its plan): 592 on a B300")


def dev_layernorm_backward():
    d = DevFile("layernorm_backward.cu")
    rnd = d.rnd
    bref, bnote = first_block(d)
    sizes = f"main() ({d.span('int B = 8;', 'int C = 1600;')})"
    cref = d.at("int C = 1600;")
    k9_assert = d.at("assert(C % (32 * x128::size) == 0",
                     after="void layernorm_backward9(")

    def base(p, C=1600, sms=False, bs=32):
        p.dim("B", 8, d.at("int B = 8;"))
        p.dim("T", 1024, d.at("int T = 1024;"))
        if C == 1600:
            p.dim("C", 1600, cref)
        else:
            p.dim("C", C, f"not main()'s 1600 ({cref}); see the note above")
        p.dim("block_size", bs, f"{bref} block_sizes[{[32, 64].index(bs)}]")
        if sms:
            sms_dims(p, d.common)
        return p

    fw = "layernorm_forward_cpu(out, mean, rstd, inp, weight, bias, B, T, C);"
    grads = {
        "dinp": (zero("B*T*C"), d.at("cudaMemset(d_dinp, 0")),
        "dweight": (zero("C"), d.at("cudaMemset(d_dweight, 0")),
        "dbias": (zero("C"), d.at("cudaMemset(d_dbias, 0")),
        "dout": (rnd("B*T*C", 4), d.at("float *dout = make_random_float(B * T * C);")),
        "inp": (rnd("B*T*C", 1), d.at("float* inp = make_random_float(B * T * C);")),
        "weight": (rnd("C", 2), d.at("float* weight = make_random_float(C);")),
        "mean": (rnd("B*T", 101), f"the CPU forward's mean ({d.at(fw)}); a randn stand-in"),
        "rstd": (rnd("B*T", 102), f"the CPU forward's rstd ({d.at(fw)}); a randn stand-in"),
    }
    scratch = (zero("32*SMs*(2*C + 1)"),
               d.at("cudaMalloc(&d_scratch, (1024/32) * cuda_num_SMs * (2 * C + 1) * sizeof(float))"))

    def args(p, names, extra=()):
        for n in names:
            if n == "scratch":
                p.arg("scratch", *scratch)
            elif n in grads:
                p.arg(n, *grads[n])
            else:
                p.arg(n, n)

    std = ("dinp", "dweight", "dbias", "dout", "inp", "weight", "mean",
           "rstd", "B", "T", "C")
    stdS = ("dinp", "dweight", "dbias", "scratch", "dout", "inp", "weight",
            "mean", "rstd", "B", "T", "C")
    bf4 = ("__nv_bfloat16",) * 4

    fn = "void layernorm_backward1("
    p = base(d.plan("layernorm_backward_kernel1",
                    launch=f"layernorm_backward1 ({d.span(fn, 'layernorm_backward_kernel1<<<')})",
                    block_note=bnote, sizes=sizes,
                    notes=["main() never launches kernel 1 here: its case is "
                           "compiled only without ENABLE_BF16",
                           f"({d.at('#if !defined(ENABLE_BF16) && !defined(ENABLE_FP16)')}), "
                           f"and the file defines it ({d.at('#define ENABLE_BF16')}). "
                           "The plan follows",
                           "layernorm_backward1 with float buffers of main()'s "
                           "sizes."]))
    p.grid("ceil_div(B*T, block_size)",
           d.span("const int N = B * T;", "const int grid_size = ceil_div(N, block_size);",
                  after=fn))
    p.block("block_size", bref)
    args(p, std)

    fn = "void layernorm_backward2("
    k2 = d.at("layernorm_backward_kernel2<<<")
    p = base(d.plan("layernorm_backward_kernel2", bf4,
                    launch=f"layernorm_backward2 ({k2})", block_note=bnote, sizes=sizes))
    p.grid("ceil_div(32*B*T, block_size)",
           d.at("const int grid_size = ceil_div(32*N, block_size);", after=fn))
    p.block("block_size", bref)
    p.smem("2*C*4", d.at("size_t shared_mem_size = 2 * C * sizeof(float);", after=fn))
    args(p, std)
    p.arg("dweight_tmp", zero("C"), d.at("cudaMemset(dweight_tmp, 0"))
    p.arg("dbias_tmp", zero("C"), d.at("cudaMemset(dbias_tmp, 0"))

    cp = d.at("copy_to_dweight_dbias<<<1, 512>>>")
    p = base(d.plan("copy_to_dweight_dbias", ("__nv_bfloat16",),
                    launch=f"layernorm_backward2 ({cp})",
                    block_note="512, fixed by the launcher", sizes=sizes,
                    notes=["The launch passes (C, dweight, dbias, dweight_tmp, "
                           "dbias_tmp) to parameters named",
                           "(C, dbias, dweight, dbias_tmp, dweight_tmp): each "
                           "parameter below says what it gets."]))
    p.grid([1, 1, 1], cp)
    p.block([512, 1, 1], cp)
    p.arg("C", "C")
    p.arg("dbias", zero("C"), f"gets dweight ({grads['dweight'][1]})")
    p.arg("dweight", zero("C"), f"gets dbias ({grads['dbias'][1]})")
    p.arg("dbias_tmp", rnd("C", 103),
          f"gets dweight_tmp, kernel 2's float sums ({k2}); a randn stand-in")
    p.arg("dweight_tmp", rnd("C", 104),
          f"gets dbias_tmp, kernel 2's float sums ({k2}); a randn stand-in")

    for k in (3, 4):
        fn = f"void layernorm_backward{k}("
        p = base(d.plan(f"layernorm_backward_kernel{k}", bf4,
                        launch=f"layernorm_backward{k} ({d.at(f'layernorm_backward_kernel{k}<<<')})",
                        block_note=bnote, sizes=sizes))
        p.grid("32*num_sms",
               f"{d.at('const int grid_size = (1024/block_size) * cuda_num_SMs;', after=fn)} "
               "(1024/32) per SM")
        p.block("block_size", bref)
        p.smem("2*C*4", d.at("size_t shared_mem_size = 2 * C * sizeof(float);", after=fn))
        args(p, std)

    for k in (5, 6, 7, 8, 9, 10):
        fn = f"void layernorm_backward{k}("
        C = 768 if k == 9 else 1600
        notes = []
        if k == 9:
            notes = [f"C = 768, not main()'s 1600: layernorm_backward9 asserts "
                     f"C % (32 * x128::size) == 0",
                     f"({k9_assert}), 256 at bf16, so main() cannot run kernel "
                     "9 at 1600 either. 768 is",
                     "GPT-2 124M's C, the size train_gpt2 runs."]
        bs, block_note = 32, bnote
        if k == 10:
            # Measured: CUDA_ERROR_ILLEGAL_ADDRESS at block 32 on a B300; 16 more bytes of
            # shared memory runs.
            smem10 = d.at("size_t shared_mem_size = (2 * rounded_C + 2 * (block_size - 32) "
                          "* f128::size) * sizeof(float);", after=fn)
            flag = d.at("unsigned int *tmp_flag = (unsigned int*)(shared + 2*rounded_C);",
                        after="layernorm_backward_kernel10(floatX*")
            bs = 64
            block_note = f"64, not block_sizes[0] = 32 ({bref}); see the note below"
            notes = ["Block 64: at block 32 the launcher's shared memory, 2*rounded_C "
                     f"floats ({smem10}),",
                     "ends exactly where the kernel keeps its last-block flag, "
                     f"shared[2*rounded_C] ({flag}),",
                     "so main()'s first launch writes past it: CUDA_ERROR_ILLEGAL_ADDRESS "
                     "on a B300. 64 is",
                     "block_sizes[1]; its 2*(64 - 32)*f128::size extra floats hold "
                     "the flag."]
        targs = bf4 if k in (5, 6) else None
        launch = d.at(f"layernorm_backward_kernel{k}<<<")
        p = base(d.plan(f"layernorm_backward_kernel{k}", targs,
                        launch=f"layernorm_backward{k} ({launch})",
                        block_note=block_note, sizes=sizes, notes=notes),
                 C=C, sms=True, bs=bs)
        if k == 5:
            p.grid("SMs", d.at("const int grid_size = 1 * cuda_num_SMs;"))
        else:
            p.grid(f"{1024 // bs}*SMs",
                   f"{d.at('const int grid_size = (1024/block_size) * cuda_num_SMs;', after=fn)} "
                   f"(1024/{bs}) per SM; SMs, not num_sms, because scratch is sized by it")
        p.block("block_size", bref)
        if k in (5, 6, 7, 8):
            p.smem("(2*C + 1)*4",
                   d.at("size_t shared_mem_size = (2 * C + 1) * sizeof(float);", after=fn))
        elif k == 9:
            p.smem("(2*C + 2*block_size + 1)*4",
                   d.at("size_t shared_mem_size = (2 * C + 2 * block_size + 1) * sizeof(float);", after=fn))
        else:
            p.dim("rounded_C", "ceil_div(C, 256)*256",
                  f"{d.at('size_t rounded_C = ceil_div(C, (32 * x128::size)) * (32 * x128::size);', after=fn)} "
                  "32 * x128::size = 256 at bf16")
            p.smem("(2*rounded_C + 2*(block_size - 32)*4)*4",
                   f"{d.at('size_t shared_mem_size = (2 * rounded_C + 2 * (block_size - 32) * f128::size) * sizeof(float);', after=fn)} "
                   "f128::size = 4")
        args(p, stdS)


def dev_layernorm_forward():
    d = DevFile("layernorm_forward.cu")
    rnd = d.rnd
    bref, bnote = first_block(d)
    sizes = f"main() ({d.span('int B = 8;', 'int C = 768;')})"

    def base(p):
        p.dim("B", 8, d.at("int B = 8;"))
        p.dim("T", 1024, d.at("int T = 1024;"))
        p.dim("C", 768, d.at("int C = 768;"))
        p.dim("N", "B*T", d.at("const int N = B * T;", after="void layernorm_forward1("))
        p.dim("block_size", 32, f"{bref} block_sizes[0]")
        return p

    bufs = {
        "out": (zero("B*T*C"), f"d_out ({d.at('cudaMalloc(&d_out')})"),
        "mean": (zero("B*T"), f"d_mean ({d.at('cudaMalloc(&d_mean')})"),
        "rstd": (zero("B*T"), f"d_rstd ({d.at('cudaMalloc(&d_rstd')})"),
        "inp": (rnd("B*T*C", 1), d.at("float* inp = make_random_float(B * T * C);")),
        "weight": (rnd("C", 2), d.at("float* weight = make_random_float(C);")),
        "bias": (rnd("C", 3), d.at("float* bias = make_random_float(C);")),
    }
    mean_in = (rnd("B*T", 101), f"mean_kernel's output ({d.at('mean_kernel<<<')}); "
                                "a randn stand-in")
    rstd_in = (rnd("B*T", 102), f"rstd_kernel's output ({d.at('rstd_kernel<<<')}); "
                                "a randn stand-in")

    def args(p, names, over=None):
        over = over or {}
        for n in names:
            if n in over:
                p.arg(n, *over[n])
            elif n in bufs:
                p.arg(n, *bufs[n])
            else:
                p.arg(n, n)

    std = ("out", "mean", "rstd", "inp", "weight", "bias", "N", "C")
    grids = {1: ("ceil_div(N, block_size)", "const int grid_size = ceil_div(N, block_size);"),
             3: ("ceil_div(N*32, block_size)", "const int grid_size = ceil_div(N * 32, block_size);"),
             4: ("ceil_div(N*32, block_size)", "const int grid_size = ceil_div(N * 32, block_size);"),
             5: ("N", "const int grid_size = N;")}
    for k, (g, needle) in grids.items():
        fn = f"void layernorm_forward{k}("
        p = base(d.plan(f"layernorm_forward_kernel{k}",
                        launch=f"layernorm_forward{k} ({d.span(fn, 'cudaCheck')})",
                        block_note=bnote, sizes=sizes))
        p.grid(g, d.at(needle, after=fn))
        p.block("block_size", bref)
        args(p, std)

    fn = "void layernorm_forward2("
    for kern, names in (("mean_kernel", ("mean", "inp", "N", "C", "block_size")),
                        ("rstd_kernel", ("rstd", "inp", "mean", "N", "C", "block_size"))):
        lr = d.at(f"{kern}<<<")
        p = base(d.plan(kern, launch=f"layernorm_forward2 ({lr})",
                        block_note=bnote, sizes=sizes))
        p.grid("N", lr)
        p.block("block_size", bref)
        p.smem("block_size*4", f"{lr} block_size * sizeof(float)")
        args(p, names, {"mean": mean_in} if kern == "rstd_kernel" else None)

    lr = d.at("normalization_kernel<<<")
    p = base(d.plan("normalization_kernel", launch=f"layernorm_forward2 ({lr})",
                    block_note=f"256: block_size2, fixed by the launcher "
                               f"({d.at('const int block_size2 = 256;')})",
                    sizes=sizes))
    p.grid("ceil_div(B*T*C, 256)", d.at("const int grid_size = ceil_div(B * T * C, block_size2);"))
    p.block([256, 1, 1], d.at("const int block_size2 = 256;"))
    args(p, ("out", "inp", "mean", "rstd", "weight", "bias", "B", "T", "C"),
         {"mean": mean_in, "rstd": rstd_in})

    fn = "void layernorm_forward6("
    lr = d.at("layernorm_forward_kernel6<<<")
    p = base(d.plan("layernorm_forward_kernel6", launch=f"layernorm_forward6 ({lr})",
                    block_note=bnote, sizes=sizes))
    p.dim("block_y", "block_size/32", f"{d.at('int block_y = block_size / WARP_SIZE;')} WARP_SIZE = 32")
    p.grid("ceil_div(N, block_y)", d.at("const int grid_size = ceil_div(N, block_y);", after=fn))
    p.block("32, block_y", lr)
    p.smem("(2 + block_y)*C*4", d.at("size_t smem = (2 + block_y) * C * sizeof(float);"))
    args(p, std)


def dev_matmul_backward():
    d = DevFile("matmul_backward.cu")
    sizes = f"main() ({d.span('int B = 8;', 'int OC = 768 * 4;')})"

    def base(p):
        p.dim("B", 8, d.at("int B = 8;"))
        p.dim("T", 1024, d.at("int T = 1024;"))
        p.dim("OC", 3072, f"{d.at('int OC = 768 * 4;')} 768 * 4")
        return p

    def args(p):
        p.arg("dbias", zero("OC"),
              f"{d.at('float* dbias = make_zeros_float(OC);')} zeros, copied in")
        p.arg("dout", d.rnd("B*T*OC", 1), d.at("float* dout = make_random_float(B * T * OC);"))
        for n in ("B", "T", "OC"):
            p.arg(n, n)

    bs = d.at("const int block_size=512;")
    lr = d.at("matmul_backward_bias_kernel_faster<<<")
    p = base(d.plan("matmul_backward_bias_kernel_faster",
                    launch=f"matmul_backward1 ({lr})",
                    block_note=f"512, fixed by the launcher ({bs})", sizes=sizes))
    p.grid("OC", d.at("dim3 grid_dim(OC);"))
    p.block([512, 1, 1], bs)
    p.smem("512*4", d.at("size_t shared_mem_size = block_size * sizeof(float);"))
    args(p)

    naive = d.at("// matmul_backward_bias_kernel<<<grid_size, block_size>>>(dbias, dout, B, T, OC);")
    bs = d.at("// const int block_size=128;")
    p = base(d.plan("matmul_backward_bias_kernel_naive",
                    launch=f"none live: matmul_backward1's naive call is commented "
                           f"out ({naive}); the plan follows that comment",
                    block_note=f"128, from the same comment ({bs})", sizes=sizes))
    p.grid("ceil_div(OC, 128)",
           f"{d.at('// const int grid_size=(OC + block_size - 1) / block_size;')} "
           "(OC + 127) / 128")
    p.block([128, 1, 1], bs)
    args(p)


def dev_matmul_backward_bias():
    d = DevFile("matmul_backward_bias.cu")
    rnd = d.rnd
    bref, bnote = first_block(d)
    sizes = f"main() ({d.span('int B = 8;', 'int OC = 768 * 4;')})"

    def base(p, sms=False, bs=32, bs_why=None):
        p.dim("B", 8, d.at("int B = 8;"))
        p.dim("T", 1024, d.at("int T = 1024;"))
        p.dim("OC", 3072, f"{d.at('int OC = 768 * 4;')} 768 * 4")
        p.dim("block_size", bs, bs_why or f"{bref} block_sizes[0]")
        if sms:
            sms_dims(p, d.common)
        return p

    dbias = (zero("OC"), f"d_dbias: {d.at('float* dbias = make_zeros_float(OC);')} "
                         "zeros, converted to floatX")
    dout = (rnd("B*T*OC", 1), d.at("float* dout = make_random_float(B * T * OC);"))
    buf_ref = d.at("cudaMalloc(&dbias_buffer, OC * sizeof(float) * 32)")
    tag = (0, "std::bool_constant<...>{}: an empty tag, one byte of padding")

    def args(p, db, *extra):
        p.arg("dbias", *db)
        p.arg("dout", *dout)
        for n in ("B", "T", "OC"):
            p.arg(n, n)
        for name, v in extra:
            p.arg(name, *v)

    fn = "void matmul_backward_bias1("
    lr = d.at("matmul_backward_bias_kernel1<<<")
    p = base(d.plan("matmul_backward_bias_kernel1", launch=f"matmul_backward_bias1 ({lr})",
                    block_note=f"{bnote}; largestPowerOfTwoLessOrEqual(32) is 32 "
                               f"({d.at('block_size = largestPowerOfTwoLessOrEqual(block_size);')})",
                    sizes=sizes))
    p.grid("OC", d.at("dim3 grid_dim(OC);", after=fn))
    p.block("block_size", bref)
    p.smem("block_size*4", d.at("size_t shared_mem_size = block_size * sizeof(float);", after=fn))
    args(p, dbias)

    lr = d.at("matmul_backward_bias_kernel2<<<")
    p = base(d.plan("matmul_backward_bias_kernel2", launch=f"matmul_backward_bias2 ({lr})",
                    block_note=bnote, sizes=sizes))
    p.grid("ceil_div(OC*32, block_size)", d.at("const int grid_size = ceil_div(OC * 32, block_size);"))
    p.block("block_size", bref)
    args(p, dbias)

    lr = d.at("matmul_backward_bias_kernel3<<<")
    p = base(d.plan("matmul_backward_bias_kernel3", launch=f"matmul_backward_bias3 ({lr})",
                    block_note=bnote, sizes=sizes))
    p.grid("OC", lr)
    p.block("block_size", bref)
    args(p, dbias)

    lr = d.at("matmul_backward_bias_kernel4<<<")
    p = base(d.plan("matmul_backward_bias_kernel4", launch=f"matmul_backward_bias4 ({lr})",
                    block_note=bnote, sizes=sizes))
    p.grid("OC/32", d.at("const int grid_size = OC / 32;"))
    p.block("block_size", bref)
    p.smem("block_size*4", f"{lr} block_size * sizeof(float)")
    args(p, dbias)

    fn = "void matmul_backward_bias7("
    raise7 = d.at("block_size = 256;", after=fn)
    lr = d.at("matmul_backward_bias_kernel7<<<")
    p = base(d.plan("matmul_backward_bias_kernel7", launch=f"matmul_backward_bias7 ({lr})",
                    block_note=f"256: the launcher raises block_sizes[0] = 32 to 256 ({raise7})",
                    sizes=sizes),
             sms=True, bs=256, bs_why=f"{raise7} raised from 32")
    p.grid("ceil_div(OC, 256), max(1, threads_per_SM*SMs/(block_size*ceil_div(OC, 256)))",
           f"{d.span('const int grid_size_x = ceil_div(OC, OC_per_warp);', 'const int grid_size_y =', after=fn)} "
           "OC_per_warp = 32 * x128::size = 256")
    p.block("32, block_size/32",
            d.span("const int block_size_x = 32;", "const int block_size_y = block_size / block_size_x;",
                   after=fn))
    p.smem(1024, f"{lr} OC_per_warp * sizeof(float)")
    args(p, (zero("OC*32"), f"dbias_buffer ({buf_ref}), OC floats memset "
                            f"({d.at('cudaMemset(dbias_buffer, 0, OC * sizeof(float))', after=fn)})"),
         ("block_size", ("block_size", "the raised 256")))

    lr = d.at("cast_and_add_kernel<<<ceil_div(OC, 256), 256, 0>>>", after=fn)
    p = base(d.plan("cast_and_add_kernel", launch=f"matmul_backward_bias7 ({lr})",
                    block_note="256, fixed by the launcher", sizes=sizes))
    p.grid("ceil_div(OC, 256)", lr)
    p.block([256, 1, 1], lr)
    p.arg("dst", *dbias)
    p.arg("src", rnd("OC*32", 101),
          f"dbias_buffer ({buf_ref}) after kernel 7 or 8; a randn stand-in")
    p.arg("n", "OC")

    for k in (8, 9):
        fn = f"void matmul_backward_bias{k}("
        one = d.at("if(grid_size_y == 1) {", after=fn)
        blk = d.at("dim3 block_dim = {4, 8, (unsigned)block_size/32};", after=fn)
        gx = "ceil_div(OC, 64)"
        gxy = d.span("const int grid_size_x = ceil_div(OC, OC_per_warp);",
                     "const int grid_size_y =", after=fn)
        # the aux-buffer instantiation: main()'s path at OC = 3072
        lr = d.at(f"matmul_backward_bias_kernel{k}<<<dim3(grid_size_x, grid_size_y), block_dim>>>(dbias_buffer",
                  after=fn)
        if k == 8:
            p = base(d.plan(f"matmul_backward_bias_kernel{k}", ("float", "true"),
                            launch=f"matmul_backward_bias{k} ({lr})",
                            block_note=bnote, sizes=sizes), sms=True)
            buf = (zero("OC*32"), f"dbias_buffer ({buf_ref}), OC floats memset "
                                  f"({d.at('cudaMemset(dbias_buffer, 0, OC * sizeof(float))', after=fn)})")
        else:
            p = base(d.plan(f"matmul_backward_bias_kernel{k}", ("float", "true"),
                            launch=f"matmul_backward_bias{k} ({lr})",
                            block_note=f"256, not block_sizes[0] = 32 ({bref}); "
                                       "see the note below",
                            sizes=sizes,
                            notes=["Kernel 9 writes grid_size_y rows of OC floats "
                                   "into dbias_buffer, which holds",
                                   f"32 rows ({buf_ref}). At block 32 a B300's "
                                   "grid_size_y is 148 * 2048 / (32 * 48)",
                                   "= 197, so main() itself writes past the "
                                   "buffer; 256 is the first block_sizes[] entry",
                                   "whose grid_size_y (24) fits."]),
                     sms=True, bs=256, bs_why=f"block_sizes[] entry ({bref}); see block: above")
            buf = (zero("OC*32"), f"dbias_buffer ({buf_ref}); kernel 9 overwrites it, no memset")
        p.grid(f"{gx}, max(1, threads_per_SM*SMs/(block_size*{gx}))",
               f"{gxy} OC_per_warp = 8 * x128::size = 64")
        p.block("4, 8, block_size/32", blk)
        args(p, buf, ("p5", tag))

        # the direct instantiation: the grid_size_y == 1 branch
        lr = d.at(f"matmul_backward_bias_kernel{k}<<<dim3(grid_size_x, grid_size_y), block_dim>>>(dbias,",
                  after=fn)
        p = base(d.plan(f"matmul_backward_bias_kernel{k}", ("__nv_bfloat16", "false"),
                        launch=f"matmul_backward_bias{k} ({lr}), the grid_size_y == 1 "
                               f"branch ({one})",
                        block_note=bnote, sizes=sizes,
                        notes=["main() never takes this branch on a B300 at OC = "
                               "3072 (grid_size_y is 197 at",
                               "block 32 and 6 at 1024); the plan launches the "
                               "branch's own grid, y = 1."]))
        p.grid(f"{gx}, 1", f"{gxy} with grid_size_y = 1 ({one})")
        p.block("4, 8, block_size/32", blk)
        args(p, dbias, ("p5", tag))

    fn = "void matmul_backward_bias9("
    lr = d.at("reduce_add_sum_kernel<<<", after=fn)
    p = base(d.plan("reduce_add_sum_kernel", launch=f"matmul_backward_bias9 ({lr})",
                    block_note="256, fixed by the launcher", sizes=sizes),
             sms=True, bs=256,
             bs_why="matmul_backward_bias_kernel9<float, true>'s block (see its plan)")
    p.grid("ceil_div(OC, 256*4)", f"{lr} f128::size = 4")
    p.block([256, 1, 1], lr)
    p.arg("dst", *dbias)
    p.arg("src", rnd("OC*32", 102),
          f"dbias_buffer ({buf_ref}) after kernel 9; a randn stand-in")
    p.arg("n", "OC")
    p.arg("m", "max(1, threads_per_SM*SMs/(block_size*ceil_div(OC, 64)))",
          f"grid_size_y of the kernel 9 launch it follows "
          f"({d.at('const int grid_size_y =', after=fn)}): 24 at block 256")


def dev_matmul_forward():
    d = DevFile("matmul_forward.cu")
    rnd = d.rnd
    sizes = f"main() ({d.span('int B = 32;', 'int OC = 768 * 4;')})"
    sq = d.at("int sqrt_block_sizes[] = {4, 8, 16, 32};")

    def base(p):
        p.dim("B", 32, d.at("int B = 32;"))
        p.dim("T", 1024, d.at("int T = 1024;"))
        p.dim("C", 768, d.at("int C = 768;"))
        p.dim("OC", 3072, f"{d.at('int OC = 768 * 4;')} 768 * 4")
        p.dim("sqrt_block_size", 4, f"{sq} sqrt_block_sizes[0]")
        return p

    out = (zero("B*T*OC"), f"d_out ({d.at('cudaMalloc(&d_out')})")
    inp = (rnd("B*T*C", 1), d.at("float* inp = make_random_float(B * T * C);"))
    weight = (rnd("OC*C", 2), d.at("float* weight = make_random_float(OC * C);"))
    bias = (rnd("OC", 3), d.at("float* bias = make_random_float(OC);"))

    fn = "void matmul_forward1("
    lr = d.at("matmul_forward_kernel1<<<")
    p = base(d.plan("matmul_forward_kernel1", launch=f"matmul_forward1 ({lr})",
                    block_note=f"4 x 4: sqrt_block_sizes[0] ({sq}); main() checks "
                               "every entry in turn", sizes=sizes))
    p.grid("ceil_div(B*T, sqrt_block_size), ceil_div(OC, sqrt_block_size)",
           d.at("dim3 gridDim(ceil_div(B * T, sqrt_block_size), ceil_div(OC, sqrt_block_size));"))
    p.block("sqrt_block_size, sqrt_block_size",
            d.at("dim3 blockDim(sqrt_block_size, sqrt_block_size);", after=fn))
    p.arg("out", *out)
    p.arg("inp", *inp)
    p.arg("weight", *weight)
    p.arg("bias", *bias)
    p.arg("BT", "B*T", f"{lr} the launch passes B*T")
    p.arg("C", "C")
    p.arg("OC", "OC")

    fn = "void matmul_forward2("
    lr = d.at("add_bias<<<")
    bs = d.at("int block_size = sqrt_block_size * sqrt_block_size;", after=fn)
    p = base(d.plan("add_bias", launch=f"matmul_forward2 ({lr})",
                    block_note=f"16: sqrt_block_size^2 ({bs}) at sqrt_block_sizes[0] "
                               f"= 4 ({sq})", sizes=sizes))
    p.grid("ceil_div(OC*B*T, sqrt_block_size*sqrt_block_size)",
           d.at("int grid_size = ceil_div(OC * B * T, block_size);", after=fn))
    p.block("sqrt_block_size*sqrt_block_size", bs)
    p.arg("out", rnd("B*T*OC", 101),
          f"cuBLAS's inp @ weight^T "
          f"({d.at('cublasSgemm(cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, OC, B*T, C')}); "
          "a randn stand-in")
    p.arg("bias", *bias)
    for n in ("B", "T", "OC"):
        p.arg(n, n)

    fn = "void matmul_forward4("
    lr = d.at("matmul_forward_kernel4<<<")
    forced = d.at("sqrt_block_size = 16;", after=fn)
    p = base(d.plan("matmul_forward_kernel4", launch=f"matmul_forward4 ({lr})",
                    block_note=f"16 x 16, forced by the launcher ({forced})", sizes=sizes))
    p.grid("ceil_div(B*T, 8*16), ceil_div(OC, 8*16)",
           d.at("dim3 gridDim(ceil_div(B * T, 8*sqrt_block_size), ceil_div(OC, 8*sqrt_block_size));"))
    p.block([16, 16, 1], d.at("dim3 blockDim(sqrt_block_size, sqrt_block_size);", after=fn))
    p.arg("out", *out)
    p.arg("inp", *inp)
    p.arg("weight", *weight)
    p.arg("bias", *bias)
    p.arg("C", "C")
    p.arg("OC", "OC")


def dev_permute():
    d = DevFile("permute.cu")
    lr = d.at("permute_kernel<<<gridSize, blockSize>>>")
    bs = d.at("dim3 blockSize(256);")
    p = d.plan("permute_kernel", launch=f"main() ({lr})",
               block_note=f"256, fixed by main() ({bs})",
               sizes=f"main() ({d.span('int dim_1 = 24;', 'int dim_4 = 32;')})")
    for i, v in ((1, 24), (2, 42), (3, 20), (4, 32)):
        p.dim(f"dim_{i}", v, d.at(f"int dim_{i} = {v};"))
    p.grid("ceil_div(dim_1*dim_2*dim_3*dim_4, 256)",
           d.span("int totalThreads = dim_1 * dim_2 * dim_3 * dim_4;",
                  "int gridSize = (totalThreads + blockSize.x - 1) / blockSize.x;"))
    p.block([256, 1, 1], bs)
    p.arg("matrix", d.rnd("dim_1*dim_2*dim_3*dim_4", 1),
          d.at("float* matrix = make_random_float(dim_1 * dim_2 * dim_3 * dim_4);"))
    p.arg("out_matrix", zero("dim_1*dim_2*dim_3*dim_4"),
          f"d_permuted_matrix ({d.at('cudaMalloc(&d_permuted_matrix,')})")
    for i in (1, 2, 3, 4):
        p.arg(f"dim{i}", f"dim_{i}")


def dev_softmax_forward():
    d = DevFile("softmax_forward.cu")
    bref, bnote = first_block(d)
    sizes = f"main() ({d.span('int B = 8;', 'int V = 50257;')})"
    call = d.at("softmax_forward(kernel_num, d_out, d_inp, B * T, V, block_size);")
    notes = ["B = 4: main()'s 8 halved until the buffers fit the run's 2 GiB "
             "cap (inp and out",
             "are B*T*V floats each: 3.3 GB at B = 8)."]

    def base(p, bs=32, bs_why=None):
        p.dim("B", 4, f"{d.at('int B = 8;')} is 8; see the note above")
        p.dim("T", 1024, d.at("int T = 1024;"))
        p.dim("V", 50257, d.at("int V = 50257;"))
        p.dim("N", "B*T", f"{call} main() passes B * T rows of V")
        p.dim("block_size", bs, bs_why or f"{bref} block_sizes[0]")
        return p

    outl = d.span("const int* outliers = make_random_int(B * T * 3, V);",
                  "inp[j * V + outliers[j*3 + k]] *= 20;")
    kernels = [
        ("softmax_forward_kernel1", "softmax_forward1", "ceil_div(N, block_size)",
         "const int grid_size = ceil_div(N, block_size);", None),
        ("softmax_forward_kernel2", "softmax_forward2", "N", "int grid_size = N;",
         ("block_size*4", "size_t shared_mem_size = block_size * sizeof(float);")),
        ("softmax_forward_kernel3", "softmax_forward3", "N", "int grid_size = N;",
         ("block_size*4", "size_t shared_mem_size = block_size * sizeof(float);")),
        ("softmax_forward_kernel4", "softmax_forward4", "N", "int grid_size = N;",
         ("block_size/32*4", "size_t shared_mem_size = block_size / 32 * sizeof(float);")),
        ("softmax_forward_online_kernel1", "softmax_forward_online1",
         "ceil_div(N, block_size)", "const int grid_size = ceil_div(N, block_size);", None),
        ("softmax_forward_online_kernel2", "softmax_forward_online2",
         "ceil_div(N*32, block_size)", "const int grid_size = ceil_div(N * 32, block_size);", None),
        ("softmax_forward_kernel7", "softmax_forward7", "N", "int grid_size = N;",
         ("2*block_size/32*4", "size_t shared_mem_size = 2 * block_size / 32 * sizeof(float);")),
        ("softmax_forward_online_kernel8", "softmax_forward_online8",
         "ceil_div(N*32, block_size)", "const int grid_size = ceil_div(N * 32, block_size);", None),
    ]
    for kern, host, grid, gneedle, smem in kernels:
        fn = f"void {host}("
        lr = d.at(f"{kern}", after=fn)
        if kern == "softmax_forward_kernel3":
            forced = d.at("block_size = 32; // awkward", after=fn)
            p = base(d.plan(kern, launch=f"{host} ({lr})",
                            block_note=f"32, forced by the launcher ({forced})",
                            sizes=sizes, notes=notes),
                     bs_why=forced)
        else:
            p = base(d.plan(kern, launch=f"{host} ({lr})", block_note=bnote,
                            sizes=sizes, notes=notes))
        p.grid(grid, d.at(gneedle, after=fn))
        p.block("block_size", bref if kern != "softmax_forward_kernel3" else
                d.at("block_size = 32; // awkward", after=fn))
        if smem:
            p.smem(smem[0], d.at(smem[1], after=fn))
        p.arg("out", zero("B*T*V"), f"d_out ({d.at('cudaMalloc(&d_out')})")
        p.arg("inp", d.rnd("B*T*V", 1),
              f"{d.at('float* inp = make_random_float(B * T * V);')}; main() then "
              f"scales 3 entries per row by 20 ({outl}), which a recipe cannot")
        p.arg("N", "N")
        p.arg("C", "V", "the launch passes V as C")


def dev_trimat_forward():
    d = DevFile("trimat_forward.cu")
    sizes = f"main() ({d.span('int B = 8;', 'int NH = 12;')})"

    def base(p):
        p.dim("B", 8, d.at("int B = 8;"))
        p.dim("T", 1024, d.at("int T = 1024;"))
        p.dim("C", 768, d.at("int C = 768;"))
        p.dim("NH", 12, d.at("int NH = 12;"))
        return p

    inp = (d.rnd("B*T*3*C", 1), d.at("float* inp = make_random_float(B * T * 3 * C);"))
    lr = d.at("trimul_global<matmul_tri><<<")
    sig = "(float*, int, float const*, int, float const*, int, int, int, float)"
    for k, fn_name in ((1, "matmul_tri_naive"), (2, "matmul_tri_registers"),
                       (3, "matmul_tri3"), (4, "matmul_tri4")):
        call = d.at(f"trimul_launcher<{fn_name}>(out, inp, B, T, C, NH);")
        p = base(d.plan("trimul_global", (f"&({fn_name}{sig})",),
                        launch=f"trimul_launcher<{fn_name}> ({lr}), kernel {k} "
                               f"({call})",
                        block_note="16 x 16, fixed by trimul_launcher", sizes=sizes))
        p.grid("T/128, T/128, NH*B", lr)
        p.block([16, 16, 1], lr)
        p.arg("out", zero("B*NH*T*T"), f"d_out ({d.at('cudaMalloc(&d_out')})")
        p.arg("inp", *inp)
        for n in ("T", "C", "NH"):
            p.arg(n, n)

    fn = "void trimul_cublas("
    lr = d.at("permute_kernel<<<num_blocks, 256>>>")
    p = base(d.plan("permute_kernel", launch=f"trimul_cublas, the cuBLAS reference "
                                             f"main() times as kernel 0 ({lr})",
                    block_note="256, fixed by the launcher", sizes=sizes))
    p.dim("HS", "C/NH", d.at("int HS = C / NH; // head size", after=fn))
    p.grid("ceil_div(B*NH*T*HS, 256)",
           d.span("int total_threads = B * NH * T * HS;",
                  "int num_blocks = ceil_div(total_threads, 256);", after=fn))
    p.block([256, 1, 1], lr)
    qkvr = d.at("cudaMalloc(&d_qkvr")
    for i, nm in enumerate("qkv"):
        p.arg(nm, zero("B*T*C"),
              f"slice {i} of d_qkvr "
              f"({d.at(f'{nm} = d_qkvr + {i} * B * T * C;', after=fn)}; {qkvr})")
    p.arg("inp", *inp)
    for n in ("B", "T", "NH", "HS"):
        p.arg(n, n)


# nccl_all_reduce needs MPI and NCCL headers to build, so no inventory lists its kernel; the
# plan carries the signature itself.
NCCL_SET_VECTOR = {"symbol": "_Z10set_vectorPfif",
                   "params": [["data", "float*"], ["N", "int"],
                              ["value", "float"]]}


def dev_nccl_all_reduce():
    d = DevFile("nccl_all_reduce.cu")
    lr = d.at("set_vector<<<n_blocks, threads_per_block>>>(")
    tpb = d.at("const size_t threads_per_block = 1024;")
    p = d.plan("set_vector", launch=f"main() ({lr})",
               block_note=f"1024, fixed by main() ({tpb})",
               sizes=f"main() ({d.at('const size_t all_reduce_buffer_size = 32 * 1024 * 1024;')})",
               notes=["The target builds only where mpi.h and nccl.h exist "
                      f"({d.span('#include <mpi.h>', '#include <nccl.h>')});",
                      "install_plans.py skips it on a serve that cannot build it."])
    p.dim("N", "32*1024*1024", d.at("const size_t all_reduce_buffer_size = 32 * 1024 * 1024;"))
    p.grid("ceil_div(N, 1024)",
           f"{d.at('int n_blocks = cdiv(all_reduce_buffer_size, threads_per_block);')} "
           "cdiv = ceil_div")
    p.block([1024, 1, 1], tpb)
    p.arg("data", zero("N"), f"all_reduce_buffer ({d.at('cudaMalloc(&all_reduce_buffer,')})")
    p.arg("N", "N")
    p.arg("value", 1.0, f"{d.at('(float)(multi_gpu_config.process_rank + 1)')} at rank 0")
