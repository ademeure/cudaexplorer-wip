"""Plans for the llm.c dev/cuda files adamw .. encoder_forward."""
from gen_plans_core import DevFile, bits, f32, first_block, rand, seq, zero


def dev_adamw():
    d = DevFile("adamw.cu")
    rnd = d.rnd
    beta1, beta2, t = f32(0.9), f32(0.999), 10
    c1 = f32(1.0 - f32(beta1 ** t))
    c2 = f32(1.0 - f32(beta2 ** t))
    a0 = "void adamw(int kernel_num,"
    defaults = d.at("float learning_rate=1e-3, float beta1=0.9", after=a0)
    for k, disp in ((1, "adamw_dispatch1"), (2, "adamw_dispatch2")):
        p = d.plan(f"adamw_kernel{k}",
                   launch=f"{disp} "
                          f"({d.span(f'void {disp}(', 'cudaCheck', )})",
                   block_note="512, fixed by the launcher",
                   sizes=f"main() "
                         f"({d.span('const long num_parameters', 'const float weight_decay')})")
        a = f"void {disp}("
        p.grid("ceil_div(num_parameters, 512)",
               d.at("ceil_div(num_parameters, (long) block_size)", after=a))
        p.block([512, 1, 1], d.at("unsigned int block_size = 512;", after=a))
        p.dim("num_parameters", 1048576,
              d.at("const long num_parameters = 1048576;"))
        p.arg("params_memory", rnd("num_parameters", 1),
              d.at("float* params_memory = make_random_float(num_parameters)"))
        p.arg("grads_memory", rnd("num_parameters", 2),
              d.at("float* grads_memory = make_random_float(num_parameters)"))
        p.arg("m_memory", rnd("num_parameters", 3),
              d.at("float* m_memory = make_random_float(num_parameters)"))
        p.arg("v_memory", rand("num_parameters", d.seed, 4),
              d.at("make_random_float_01(num_parameters)")
              + " make_random_float_01: uniform [0, 1), as `rand`")
        p.arg("num_parameters", "num_parameters")
        p.arg("learning_rate", 1e-3,
              f"{defaults} default; main()'s correctness call "
              f"({d.at('adamw(kernel_num, d_params_memory')}) passes none")
        p.arg("beta1", 0.9, f"{defaults} default")
        p.arg("beta2", 0.999, f"{defaults} default")
        p.arg("beta1_correction", c1,
              f"{d.at('float beta1_correction = 1.0f - powf(beta1, t);')} "
              f"at t = 10 ({d.at('const int t = 10;')})")
        p.arg("beta2_correction", c2,
              f"{d.at('float beta2_correction = 1.0f - powf(beta2, t);')} "
              "at t = 10")
        p.arg("eps", 1e-8, f"{defaults} default")
        p.arg("weight_decay", 0.0, f"{defaults} default")


def dev_attention_backward():
    d = DevFile("attention_backward.cu")
    rnd = d.rnd
    sizes = f"main() ({d.span('int B = 4;', 'int NH = 12;')})"
    bs_ref = d.at("const int block_size = 256;")
    bs_note = (f"256: main() runs its CPU check with `const int block_size "
               f"= 256` ({bs_ref}) before it sweeps block_sizes[]")
    fwd = "void attention_forward("
    bwd = "void attention_backward1("

    def base(p, T=1024):
        p.dim("B", 4, d.at("int B = 4;"))
        p.dim("T", T, d.at("int T = 1024;", after="int main(")
              + ("" if T == 1024 else " is 1024; see the note above"))
        p.dim("C", 768, d.at("int C = 768;", after="int main("))
        p.dim("NH", 12, d.at("int NH = 12;", after="int main("))
        p.dim("HS", "C/NH", d.at("int HS = C / NH; // head size", after=fwd))
        p.dim("block_size", 256, bs_ref)
        return p

    # buffers of main(): the only random draws are inp (1) and dout (2)
    inp = (rnd("B*T*3*C", 1), d.at("float* inp = make_random_float(B * T * 3 * C);"))
    dout = (rnd("B*T*C", 2), d.at("float* dout = make_random_float(B * T * C);"))

    p = base(d.plan("permute_kernel", launch=f"attention_forward "
                    f"({d.at('permute_kernel<<<num_blocks, block_size>>>(q, k, v, inp')})",
                    block_note=bs_note, sizes=sizes))
    p.grid("ceil_div(B*NH*T*HS, block_size)",
           d.span("int total_threads = B * NH * T * HS;",
                  "int num_blocks = ceil_div(total_threads, block_size);",
                  after=fwd))
    p.block("block_size", bs_ref)
    for i, nm in enumerate("qkv"):
        p.arg(nm, zero("B*T*C"), f"{d.at(f'{nm} = qkvr + {i} * B * T * C;', after=fwd)} "
                                 f"slice {i} of d_qkvr ({d.at('cudaMalloc(&d_qkvr')})")
    p.arg("inp", *inp)
    p.arg("B", "B")
    p.arg("N", "T", "the launch passes T as N")
    p.arg("NH", "NH")
    p.arg("d", "HS")

    p = base(d.plan("unpermute_kernel", launch=f"attention_forward "
                    f"({d.at('unpermute_kernel<<<num_blocks, block_size>>>(vaccum, out')})",
                    block_note=bs_note, sizes=sizes))
    p.grid("ceil_div(B*T*C, block_size)",
           d.at("num_blocks = ceil_div(B * T * C, block_size);", after=fwd))
    p.block("block_size", bs_ref)
    p.arg("inp", rnd("B*T*C", 101),
          f"vaccum: the cuBLAS att @ v at "
          f"{d.at('vaccum, HS, T * HS,', after=fwd)}; a randn stand-in")
    p.arg("out", zero("B*T*C"), d.at("cudaCheck(cudaMalloc(&d_out, B * T * C * sizeof(float)));"))
    p.arg("B", "B")
    p.arg("N", "T")
    p.arg("NH", "NH")
    p.arg("d", "HS")

    p = base(d.plan("softmax_forward_kernel5", launch=f"attention_forward "
                    f"({d.at('softmax_forward_kernel5<<<grid_size, softmax_block_size>>>')})",
                    block_note="256, fixed by the launcher", sizes=sizes))
    p.grid("ceil_div(B*NH*T*32, 256)",
           d.at("int grid_size = ceil_div(B * NH * T * 32, softmax_block_size);"))
    p.block([256, 1, 1], d.at("int softmax_block_size = 256;"))
    p.arg("out", zero("B*NH*T*T"), f"att: d_att ({d.at('cudaMalloc(&d_att,')})")
    p.arg("inv_temperature", 0.125,
          f"{d.at('float scale = 1.0 / sqrtf(HS);')} 1/sqrt(HS), HS = 64")
    p.arg("inp", rnd("B*NH*T*T", 102),
          f"preatt: the cuBLAS q @ k^T at {d.at('preatt, T, T * T,', after=fwd)}; "
          "a randn stand-in")
    p.arg("N", "B*NH", "the launch passes B * NH")
    p.arg("T", "T")

    p = base(d.plan("unpermute_kernel_backward", launch=f"attention_backward1 "
                    f"({d.at('unpermute_kernel_backward<<<num_blocks, block_size>>>')})",
                    block_note=bs_note, sizes=sizes))
    p.grid("ceil_div(B*T*C, block_size)",
           d.at("int num_blocks = ceil_div(B * T * C, block_size);", after=bwd))
    p.block("block_size", bs_ref)
    p.arg("dinp", zero("B*T*C"),
          f"dvaccum: {d.at('cudaMemset(d_dvaccum, 0')}")
    p.arg("dout", *dout)
    p.arg("B", "B")
    p.arg("N", "T")
    p.arg("NH", "NH")
    p.arg("d", "HS")

    datt = (rnd("B*NH*T*T", 103),
            f"the cuBLAS backward into datt at "
            f"{d.at('datt, T, T * T,', after=bwd)}; a randn stand-in")
    att = (rnd("B*NH*T*T", 104),
           "softmax_forward_kernel5's output att "
           f"({d.at('softmax_forward_kernel5<<<grid_size, softmax_block_size>>>')}); "
           "a randn stand-in")
    dpre = (zero("B*NH*T*T"), d.at("cudaMemset(d_dpreatt, 0"))
    grids = {1: ("ceil_div(T, block_size), B*NH", "void launch_softmax_1("),
             2: ("ceil_div(T, block_size), B*NH", "void launch_softmax_2("),
             3: ("ceil_div(32*T, block_size), B*NH", "void launch_softmax_3("),
             4: ("ceil_div(32/8*T, block_size), B*NH", "void launch_softmax_4("),
             5: ("ceil_div(32/8*T, block_size), B*NH", "void launch_softmax_5(")}
    # Kernel 1 at main()'s T = 1024 runs past the boundary's 2 s per-launch watchdog on a B300.
    # Work grows as T^2: T = 256 runs and SASS-traces (measured); its CUDA trace still does not.
    slow_t = {1: (256, [
        "T = 256: at main()'s T = 1024 this naive kernel runs past the 2 s "
        "per-launch watchdog",
        "of the agent GPU boundary on a B300, even at B = 1: each thread "
        "walks the rest of its",
        "softmax rows, T^2 work. At T = 512 it runs, but its SASS trace's "
        "instrumented run does",
        "not. The file has no smaller size of its own."])}
    for k, (g, fn) in grids.items():
        name = f"softmax_autoregressive_backward_kernel{k}"
        tk, notes = slow_t.get(k, (1024, ()))
        p = base(d.plan(name, launch=f"{fn[5:-1]} ({d.span(fn, '}', )})",
                        block_note=bs_note, sizes=sizes, notes=notes), T=tk)
        p.grid(g, d.at(f"{name}<<<dim3(num_blocks, B*NH), block_size>>>"))
        p.block("block_size", f"{d.at('softmax_autoregressive_backward(dpreatt, datt, att, B, T, C, NH, block_size);')} "
                              "passes attention_backward1's block_size")
        p.arg("dpreatt", *dpre)
        p.arg("datt", *datt)
        p.arg("att", *att)
        p.arg("B", "B")
        p.arg("T", "T")
        p.arg("C", "C")
        p.arg("NH", "NH")

    for k, fn in ((6, "void launch_softmax_6("), (7, "void launch_softmax_7("),
                  (8, "void launch_softmax_8(")):
        name = f"softmax_autoregressive_backward_kernel{k}"
        for bs in (32, 64, 128, 256, 512, 1024):
            p = base(d.plan(name, (str(bs),),
                            launch=f"{fn[5:-1]} ({d.span(fn, 'dispatch_launch(launch, block_size);', )})",
                            block_note=f"{bs}, the template argument "
                                       f"(dispatch_launch, {d.span('void dispatch_launch(', 'default:')})",
                            sizes=sizes))
            lr = d.at(f"{name}<", after=fn)
            p.grid("T/4, B*NH" if k == 8 else "T, B*NH", lr)
            p.block([bs, 1, 1], f"{lr} the block is BlockSize")
            p.arg("dpreatt", *dpre)
            p.arg("datt", *datt)
            p.arg("att", *att)
            p.arg("B", "B")
            p.arg("T", "T")
            p.arg("C", "C")
            if k == 6:
                p.arg("NH", "NH")
            else:
                p.arg("scale", 0.125,
                      f"{d.at('float scale = 1.0f / sqrtf(hs);', after=fn)} "
                      "1/sqrt(C/NH)")

    p = base(d.plan("permute_kernel_backward", launch=f"attention_backward1 "
                    f"({d.at('permute_kernel_backward<<<num_blocks, block_size>>>(dinp, dq')})",
                    block_note=bs_note, sizes=sizes))
    p.grid("ceil_div(B*NH*T*HS, block_size)",
           d.at("num_blocks = ceil_div(B * NH * T * HS, block_size);", after=bwd))
    p.block("block_size", bs_ref)
    p.arg("dinp", zero("B*T*3*C"), d.at("cudaMemset(d_dinp, 0"))
    for i, nm in enumerate(("dq", "dk", "dv")):
        p.arg(nm, rnd("B*T*C", 105 + i),
              f"slice {i} of d_dqkvr ({d.at(f'{nm} = dqkvr + {i} * B * T * C;', after=bwd)}), "
              "filled by cuBLAS; a randn stand-in")
    p.arg("B", "B")
    p.arg("N", "T")
    p.arg("NH", "NH")
    p.arg("d", "HS")


def dev_attention_forward():
    d = DevFile("attention_forward.cu")
    rnd = d.rnd
    sizes = f"main() ({d.span('int B = 8;', 'int NH = 12;')})"
    bref, bnote = first_block(d)
    f1, f2, f3 = ("void attention_forward1(", "void attention_forward2(",
                  "void attention_forward3(")
    f4, f5 = "void attention_forward4(", "void attention_forward5("

    def base(p):
        p.dim("B", 8, d.at("int B = 8;"))
        p.dim("T", 1024, d.at("int T = 1024;"))
        p.dim("C", 768, d.at("int C = 768;"))
        p.dim("NH", 12, d.at("int NH = 12;"))
        p.dim("HS", "C/NH", d.at("int HS = C / NH; // head size", after=f3))
        p.dim("block_size", 32, f"{bref} block_sizes[0]")
        return p

    inp = (rnd("B*T*3*C", 1),
           d.at("float* inp = make_random_float(B * T * 3 * C);"))
    preatt_out = (zero("B*NH*T*T"), f"d_preatt ({d.at('cudaMalloc(&d_preatt')})")
    att_out = (zero("B*NH*T*T"), f"d_att ({d.at('cudaMalloc(&d_att')})")
    out_out = (zero("B*T*C"), f"d_out ({d.at('cudaMalloc(&d_out,')})")

    # -- version 1: three naive kernels
    p = base(d.plan("attention_query_key_kernel1", launch=f"attention_forward1 "
                    f"({d.at('attention_query_key_kernel1<<<')})",
                    block_note=bnote, sizes=sizes))
    p.grid("ceil_div(B*NH*T*T, block_size)",
           d.span("int total_threads = B * NH * T * T;",
                  "int num_blocks = ceil_div(total_threads, block_size);",
                  after=f1))
    p.block("block_size", bref)
    p.arg("preatt", *preatt_out)
    p.arg("inp", *inp)
    for n in ("B", "T", "C", "NH"):
        p.arg(n, n)

    p = base(d.plan("attention_softmax_kernel1", launch=f"attention_forward1 "
                    f"({d.at('attention_softmax_kernel1<<<')})",
                    block_note=bnote, sizes=sizes))
    p.grid("ceil_div(B*T*NH, block_size)",
           d.span("total_threads = B * T * NH;",
                  "num_blocks = ceil_div(total_threads, block_size);",
                  after=f1))
    p.block("block_size", bref)
    p.arg("att", *att_out)
    p.arg("preatt", rnd("B*NH*T*T", 101),
          "attention_query_key_kernel1's output "
          f"({d.at('attention_query_key_kernel1<<<')}); a randn stand-in")
    for n in ("B", "T", "NH"):
        p.arg(n, n)

    p = base(d.plan("attention_value_kernel1", launch=f"attention_forward1 "
                    f"({d.at('attention_value_kernel1<<<')})",
                    block_note=bnote, sizes=sizes))
    p.grid("ceil_div(B*T*NH, block_size)",
           d.span("total_threads = B * T * NH;",
                  "num_blocks = ceil_div(total_threads, block_size);",
                  after=f1))
    p.block("block_size", bref)
    p.arg("out", *out_out)
    p.arg("att", rnd("B*NH*T*T", 102),
          "attention_softmax_kernel1's output "
          f"({d.at('attention_softmax_kernel1<<<')}); a randn stand-in")
    p.arg("inp", *inp)
    for n in ("B", "T", "C", "NH"):
        p.arg(n, n)

    # -- version 2: the flash-attention kernel
    p = base(d.plan("attention_forward_kernel2", launch=f"attention_forward2 "
                    f"({d.at('attention_forward_kernel2<<<grid_dim, block_dim, sram_size>>>(')})",
                    block_note=f"32: Br, hard-coded ({d.at('const int Br = 32;')})",
                    sizes=sizes))
    p.dim("Bc", 32, d.at("const int Bc = 32;"))
    p.dim("Br", 32, d.at("const int Br = 32;"))
    p.grid("B, NH", d.at("dim3 grid_dim(B, nh);"))
    p.block([32, 1, 1], d.at("dim3 block_dim(Br);"))
    p.smem("(2*Bc*HS + Br*HS + Bc*Br)*4",
           f"{d.span('const int sram_size =', '(Bc * Br * sizeof(float));')} "
           "Kj, Vj, Qi and S tiles in floats")
    for i, nm in enumerate("QKV"):
        p.arg(nm, rnd("B*T*C", 103 + i),
              f"{nm.lower()}: cudaMalloc'd at "
              f"{d.at(f'cudaMalloc(&{nm.lower()}, B * T * C * sizeof(float))')} "
              "and filled by permute_kernel; a randn stand-in")
    p.arg("N", "T", d.at("const int N = T;"))
    p.arg("d", "HS", d.at("const int d = C / NH;"))
    p.arg("Tc", "ceil_div(T, Bc)", d.at("const int Tc = ceil((float) N / Bc);"))
    p.arg("Tr", "ceil_div(T, Br)", d.at("const int Tr = ceil((float) N / Br);"))
    p.arg("Bc", "Bc")
    p.arg("Br", "Br")
    p.arg("softmax_scale", 0.125,
          f"{d.at('const float softmax_scale = 1.0 / sqrt(d);')} 1/sqrt(64)")
    p.arg("l", zero("B*NH*T"), d.at("cudaMemset(l, 0,"))
    p.arg("m", bits("B*NH*T", 0xF0F0F0F0),
          f"{d.at('cudaMemset(m, -10000.0f,')} cudaMemset keeps the low byte "
          "of -10000, 0xF0")
    p.arg("O", *out_out)

    # -- versions 3 and 4: permute, cuBLAS, softmax, cuBLAS, unpermute
    p = base(d.plan("permute_kernel", launch=f"attention_forward3 "
                    f"({d.at('permute_kernel<<<num_blocks, block_size>>>(q, k, v, inp, B, T, NH, HS);', after=f3)})",
                    block_note=bnote, sizes=sizes))
    p.grid("ceil_div(B*NH*T*HS, block_size)",
           d.span("int total_threads = B * NH * T * HS;",
                  "int num_blocks = ceil_div(total_threads, block_size);",
                  after=f3))
    p.block("block_size", bref)
    for i, nm in enumerate("qkv"):
        p.arg(nm, zero("B*T*C"),
              f"slice {i} of d_qkvr "
              f"({d.at(f'{nm} = qkvr + {i} * B * T * C;', after=f3)})")
    p.arg("inp", *inp)
    p.arg("B", "B")
    p.arg("N", "T", "the launch passes T as N")
    p.arg("NH", "NH")
    p.arg("d", "HS")

    p = base(d.plan("unpermute_kernel", launch=f"attention_forward3 "
                    f"({d.at('unpermute_kernel<<<num_blocks, block_size>>>(vaccum, out', after=f3)})",
                    block_note=bnote, sizes=sizes))
    p.grid("ceil_div(B*T*C, block_size)",
           d.at("num_blocks = ceil_div(B * T * C, block_size);", after=f3))
    p.block("block_size", bref)
    p.arg("inp", rnd("B*T*C", 106),
          f"vaccum: the cuBLAS att @ v "
          f"({d.at('vaccum, HS, T * HS,', after=f3)}); a randn stand-in")
    p.arg("out", *out_out)
    p.arg("B", "B")
    p.arg("N", "T")
    p.arg("NH", "NH")
    p.arg("d", "HS")

    preatt_in = (rnd("B*NH*T*T", 101),
                 f"preatt: the cuBLAS q @ k^T "
                 f"({d.at('preatt, T, T * T,', after=f3)}); a randn stand-in")
    p = base(d.plan("scale_kernel", launch=f"attention_forward3 "
                    f"({d.at('scale_kernel<<<num_blocks, block_size>>>')})",
                    block_note=bnote, sizes=sizes))
    p.grid("ceil_div(B*NH*T*T, block_size)",
           d.span("total_threads = B * NH * T * T;",
                  "num_blocks = ceil_div(total_threads, block_size);",
                  after=f3))
    p.block("block_size", bref)
    p.arg("inp", *preatt_in)
    p.arg("scale", 0.125,
          f"{d.at('float scale = 1.0f / sqrtf(HS);', after=f3)} 1/sqrt(64)")
    for n in ("B", "NH", "T"):
        p.arg(n, n)

    p = base(d.plan("softmax_forward_kernel4", launch=f"attention_forward3 "
                    f"({d.at('softmax_forward_kernel4<<<grid_size, softmax_block_size, shared_mem_size>>>')})",
                    block_note="256, fixed by the launcher", sizes=sizes))
    p.grid("B*NH*T", d.at("int grid_size = B * NH * T;"))
    p.block([256, 1, 1], d.at("int softmax_block_size = 256;", after=f3))
    p.smem("2*256/32*4", d.at("size_t shared_mem_size = 2 * softmax_block_size / 32 * sizeof(float);"))
    p.arg("out", *att_out)
    p.arg("inp", rnd("B*NH*T*T", 101),
          "preatt after scale_kernel "
          f"({d.at('scale_kernel<<<num_blocks, block_size>>>')}); a randn stand-in")
    p.arg("N", "B*NH*T", "the launch passes B * NH * T rows")
    p.arg("C", "T", "of T columns")

    p = base(d.plan("softmax_forward_kernel5", launch=f"attention_forward4 "
                    f"({d.at('softmax_forward_kernel5<<<grid_size, softmax_block_size>>>')})",
                    block_note="256, fixed by the launcher", sizes=sizes))
    p.grid("ceil_div(B*NH*T*32, 256)",
           d.at("int grid_size = ceil_div(B * NH * T * 32, softmax_block_size);", after=f4))
    p.block([256, 1, 1], d.at("int softmax_block_size = 256;", after=f4))
    p.arg("out", *att_out)
    p.arg("inv_temperature", 0.125,
          f"{d.at('float scale = 1.0 / sqrtf(HS);', after=f4)} 1/sqrt(64)")
    p.arg("inp", rnd("B*NH*T*T", 101),
          f"preatt: the cuBLAS q @ k^T ({d.at('preatt, T, T * T,', after=f4)}); "
          "a randn stand-in")
    p.arg("N", "B*NH", "the launch passes B * NH")
    p.arg("T", "T")

    # -- no host code launches the fused kernel
    p = base(d.plan("attention_forward_fused1",
                    launch="none: no host code in the file launches it; the "
                           "grid follows the kernel's own indexing",
                    block_note=bnote, sizes=sizes))
    p.grid("ceil_div(T, block_size/32), NH, B",
           f"{d.span('int t = blockIdx.x * warp.meta_group_size()', 'int b = blockIdx.z;')} "
           "a warp per (t, h = y, b = z)")
    p.block("block_size", bref)
    p.arg("out", *out_out)
    p.arg("preatt", *preatt_out)
    p.arg("att", *att_out)
    p.arg("inp", *inp)
    for n in ("B", "T", "C", "NH"):
        p.arg(n, n)

    # -- version 5: the same pipeline with bf16 intermediates
    p = base(d.plan("softmax_forward_kernel5_lowp", launch=f"attention_forward5 "
                    f"({d.at('softmax_forward_kernel5_lowp<<<')})",
                    block_note="256, fixed by the launcher", sizes=sizes))
    p.grid("ceil_div(B*NH*T*32, 256)",
           d.at("int grid_size = ceil_div(B * NH * T * 32, softmax_block_size);", after=f5))
    p.block([256, 1, 1], d.at("int softmax_block_size = 256;", after=f5))
    p.arg("out", zero("B*NH*T*T"), "att, the float d_att viewed as floatX "
                                   f"({d.at('(floatX*)preatt, (floatX*)att,', after='void attention_forward(int kernel_num,')})")
    p.arg("inv_temperature", 0.125,
          f"{d.at('float scale = 1.0f / sqrtf(HS);', after=f5)} 1/sqrt(64)")
    p.arg("inp", rnd("B*NH*T*T", 107),
          f"preatt: the bf16 cuBLAS q @ k^T ({d.at('preatt, CUBLAS_LOWP, T, T * T,')}); "
          "a randn stand-in")
    p.arg("N", "B*NH")
    p.arg("T", "T")

    p = base(d.plan("permute_kernel_lowp", launch=f"attention_forward5 "
                    f"({d.at('permute_kernel_lowp<<<', after=f5)})",
                    block_note=bnote, sizes=sizes))
    p.grid("ceil_div(B*NH*T*HS, block_size)",
           d.span("int total_threads = B * NH * T * HS;",
                  "int num_blocks = ceil_div(total_threads, block_size);",
                  after=f5))
    p.block("block_size", bref)
    for i, nm in enumerate("qkv"):
        p.arg(nm, zero("B*T*C"),
              f"slice {i} of qkvr as floatX "
              f"({d.at(f'{nm} = qkvr + {i} * B * T * C;', after=f5)})")
    p.arg("inp", *inp)
    p.arg("B", "B")
    p.arg("N", "T")
    p.arg("NH", "NH")
    p.arg("d", "HS")

    p = base(d.plan("unpermute_kernel_lowp", launch=f"attention_forward5 "
                    f"({d.at('unpermute_kernel_lowp<<<')})",
                    block_note=bnote, sizes=sizes))
    p.grid("ceil_div(B*T*C, block_size)",
           d.at("num_blocks = ceil_div(B * T * C, block_size);", after=f5))
    p.block("block_size", bref)
    p.arg("inp", rnd("B*T*C", 108),
          f"vaccum: the bf16 cuBLAS att @ v "
          f"({d.at('vaccum, CUBLAS_LOWP, HS, T * HS,')}); a randn stand-in")
    p.arg("out", *out_out)
    p.arg("B", "B")
    p.arg("N", "T")
    p.arg("NH", "NH")
    p.arg("d", "HS")


def dev_classifier_fused():
    d = DevFile("classifier_fused.cu")
    rnd = d.rnd
    bref, bnote = first_block(d)
    sizes = f"main() ({d.span('int64_t B = 8;', 'int64_t P = (V + 63) & ~63;')})"
    logits_why = (f"{d.at('float* logits = make_random_float(B * T * V);')} "
                  f"into rows of P ({d.at('cudaMemcpy2D(d_logits')}); main() "
                  "also scales 3 logits per row by 20, which a recipe cannot")
    for k in (1, 2, 3, 4, 5):
        targs = ("true", "false") if k == 5 else None
        fn = f"void fused_classifier{k}("
        launch = d.at(f"fused_classifier_kernel{k}<", after=fn)
        bk = 4 if k in (1, 5) else 2
        if k in (1, 5):
            notes = ["B = 4: main()'s 8 halved until the buffers fit the "
                     "run's 2 GiB cap (logits",
                     "and dlogits are B*T*P floats each: 3.3 GB at B = 8)."]
        else:
            notes = ["B = 2: main()'s 8 halved until the buffers fit the "
                     "run's 2 GiB cap (logits,",
                     "dlogits and probs are B*T*P floats each: 4.9 GB at "
                     "B = 8)."]
        p = d.plan(f"fused_classifier_kernel{k}", targs,
                   launch=f"fused_classifier{k} ({d.span(fn, 'cudaCheck')})",
                   block_note=bnote, sizes=sizes, notes=notes)
        p.dim("B", bk, f"{d.at('int64_t B = 8;')} is 8; see the note above")
        p.dim("T", 1024, d.at("int64_t T = 1024;"))
        p.dim("V", 50257, d.at("int64_t V = 50257;"))
        p.dim("P", "(V + 63)/64*64", f"{d.at('int64_t P = (V + 63) & ~63;')} "
                                     "(V + 63) & ~63")
        p.dim("block_size", 32, f"{bref} block_sizes[0]")
        if k == 1:
            p.grid("B*T/(block_size/32)",
                   d.span("const int rows_per_block = block_size / 32;",
                          "const int grid_size = N / rows_per_block;"))
        else:
            p.grid("B*T", d.at("const int grid_size = N;", after=fn))
        p.block("block_size", launch)
        p.arg("dlogits", zero("B*T*P"), f"d_dlogits ({d.at('cudaMalloc(&d_dlogits, B * T * P')})")
        p.arg("losses", zero("B*T"), f"d_losses ({d.at('cudaMalloc(&d_losses')})")
        if k == 5:
            p.arg("probs", zero(1),
                  f"the launcher passes NULL ({launch}); WriteProbs = false "
                  "never reads or writes it, so one element stands in")
        elif k != 1:
            p.arg("probs", zero("B*T*P"),
                  f"the launcher passes NULL ({launch}); a plan buffer "
                  "cannot be NULL, and a real one makes the kernel store "
                  "probs[idx * P + i], so it is B*T*P like dlogits")
        p.arg("logits", rnd("B*T*P", 1), logits_why)
        p.arg("dlosses", rnd("B*T", 3), d.at("float* dlosses = make_random_float(B * T);"))
        p.arg("targets", seq("B*T", 50257),
              f"{d.at('int* targets = make_random_int(B * T, V);')} token ids "
              "0, 1, 2, ... wrapping at V")
        for n in ("B", "T", "V", "P"):
            p.arg(n, n)


def dev_crossentropy_forward():
    d = DevFile("crossentropy_forward.cu")
    bref, bnote = first_block(d)
    p = d.plan("crossentropy_forward_kernel1",
               launch=f"crossentropy_forward1 ({d.span('void crossentropy_forward1(', 'cudaCheck')})",
               block_note=bnote, sizes=f"main() ({d.span('int B = 8;', 'int V = 50257;')})")
    p.dim("B", 8, d.at("int B = 8;"))
    p.dim("T", 1024, d.at("int T = 1024;"))
    p.dim("V", 50257, d.at("int V = 50257;"))
    p.dim("block_size", 32, f"{bref} block_sizes[0]")
    p.grid("ceil_div(B*T, block_size)",
           d.span("const int N = B * T;", "const int grid_size = ceil_div(N, block_size);"))
    p.block("block_size", bref)
    p.arg("losses", zero("B*T"), f"d_out ({d.at('cudaMalloc(&d_out')})")
    p.arg("probs", d.rnd("B*T*V", 1),
          f"{d.at('float* probs = make_random_float_01(B * T * V);')} draws "
          "uniform [0, 1); `rand` ships its values and stops at 64 Mi, this is "
          "411 M, so randn: -logf of a negative draw is NaN")
    p.arg("targets", seq("B*T", 50257),
          f"{d.at('int* targets = make_random_int(B * T, V);')} token ids "
          "0, 1, 2, ... wrapping at V")
    for n in ("B", "T", "V"):
        p.arg(n, n)


def dev_crossentropy_softmax_backward():
    d = DevFile("crossentropy_softmax_backward.cu")
    bref, bnote = first_block(d)
    p = d.plan("crossentropy_softmax_backward_kernel1",
               launch=f"crossentropy_softmax_backward1 "
                      f"({d.span('void crossentropy_softmax_backward1(', 'cudaCheck')})",
               block_note=bnote,
               sizes=f"main() ({d.span('int B = 8;', 'int V = 50257;')})",
               notes=["B = 4, not main()'s 8: probs and dlogits are B*T*V "
                      "floats each, 3.3 GB at B = 8, over the run's 2 GiB cap."])
    p.dim("B", 4, f"{d.at('int B = 8;')} is 8; see the note above")
    p.dim("T", 1024, d.at("int T = 1024;"))
    p.dim("V", 50257, d.at("int V = 50257;"))
    p.dim("block_size", 32, f"{bref} block_sizes[0]")
    p.grid("ceil_div(B*T*V, block_size)",
           d.span("const int N = B * T * V;",
                  "const int grid_size = ceil_div(N, block_size);"))
    p.block("block_size", bref)
    p.arg("dlogits", zero("B*T*V"), d.at("cudaMemset(d_dlogits, 0"))
    p.arg("dlosses", d.rnd("B*T", 3), d.at("float* dlosses = make_random_float(B * T);"))
    p.arg("probs", d.rnd("B*T*V", 1),
          f"{d.at('float* probs = make_random_float_01(B * T * V);')} draws "
          "uniform [0, 1); `rand` stops at 64 Mi values, so randn")
    p.arg("targets", seq("B*T", 50257),
          f"{d.at('int* targets = make_random_int(B * T, V);')} token ids "
          "0, 1, 2, ... wrapping at V")
    for n in ("B", "T", "V"):
        p.arg(n, n)


def dev_encoder_backward():
    d = DevFile("encoder_backward.cu")
    bref, bnote = first_block(d)
    sizes = f"main() ({d.span('int B = 8;', 'int V = 50257;')})"
    for k, (grid, gref) in {
            1: ("ceil_div(B*T*C, block_size)",
                d.span("const int N = B * T * C;",
                       "const int grid_size = ceil_div(N, block_size);",
                       after="void encoder_backward1(")),
            2: ("ceil_div(C, block_size)",
                d.at("const int grid_size = ceil_div(C, block_size);"))}.items():
        fn = f"void encoder_backward{k}("
        p = d.plan(f"encoder_backward_kernel{k}",
                   launch=f"encoder_backward{k} ({d.span(fn, 'cudaCheck')})",
                   block_note=bnote, sizes=sizes)
        p.dim("B", 8, d.at("int B = 8;"))
        p.dim("T", 1024, d.at("int T = 1024;"))
        p.dim("C", 768, d.at("int C = 768;"))
        p.dim("V", 50257, d.at("int V = 50257;"))
        p.dim("block_size", 32, f"{bref} block_sizes[0]")
        p.grid(grid, gref)
        p.block("block_size", bref)
        p.arg("dwte", zero("V*C"), d.at("cudaMemset(d_dwte, 0"))
        p.arg("dwpe", zero("T*C"), d.at("cudaMemset(d_dwpe, 0"))
        p.arg("dout", d.rnd("B*T*C", 1), d.at("float* dout = make_random_float(B * T * C);"))
        p.arg("inp", seq("B*T", 50257),
              f"{d.at('int* inp = make_random_int(B * T, V);')} token ids "
              "0, 1, 2, ... wrapping at V")
        for n in ("B", "T", "C"):
            p.arg(n, n)


def dev_encoder_forward():
    d = DevFile("encoder_forward.cu")
    bref, bnote = first_block(d)
    sizes = f"main() ({d.span('int B = 8;', 'int V = 50257;')})"
    grids = {
        1: ("ceil_div(B*T, block_size)",
            d.span("const int N = B * T;",
                   "const int grid_size = ceil_div(N, block_size);",
                   after="void encoder_forward1(")),
        2: ("ceil_div(B*T*C, block_size)",
            d.span("const int N = B * T * C;",
                   "const int grid_size = ceil_div(N, block_size);",
                   after="void encoder_forward2(")),
        3: ("ceil_div(B*T*C, block_size*8)",
            f"{d.at('const int grid_size = ceil_div(N, (int)(block_size * x128::size));')} "
            "x128::size = 8 at bf16")}
    for k, (grid, gref) in grids.items():
        fn = f"void encoder_forward{k}("
        p = d.plan(f"encoder_forward_kernel{k}",
                   launch=f"encoder_forward{k} ({d.span(fn, 'cudaCheck')})",
                   block_note=bnote, sizes=sizes)
        p.dim("B", 8, d.at("int B = 8;"))
        p.dim("T", 1024, d.at("int T = 1024;"))
        p.dim("C", 768, d.at("int C = 768;"))
        p.dim("V", 50257, d.at("int V = 50257;"))
        p.dim("block_size", 32, f"{bref} block_sizes[0]")
        p.grid(grid, gref)
        p.block("block_size", bref)
        p.arg("out", zero("B*T*C"), f"d_out ({d.at('cudaMalloc(&d_out')})")
        p.arg("inp", seq("B*T", 50257),
              f"{d.at('int* inp = make_random_int(B * T, V);')} token ids "
              "0, 1, 2, ... wrapping at V")
        p.arg("wte", d.rnd("V*C", 2), d.at("float* wte = make_random_float(V * C);"))
        p.arg("wpe", d.rnd("T*C", 3), d.at("float* wpe = make_random_float(T * C);"))
        for n in ("B", "T", "C"):
            p.arg(n, n)
