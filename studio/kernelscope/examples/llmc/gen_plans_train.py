"""Plans for train_gpt2.cu and the llmc/*.cuh launchers it calls."""
from gen_plans_core import (
    B300_SMS, B300_THREADS_PER_SM, DEV_HEAD, TRAIN, const, f32, plan, randn, seq, src, zero)


_MASK64 = (1 << 64) - 1


def random_u32(state):
    """llmc/sampler.h random_u32 (xorshift*): (value, new state)."""
    state ^= state >> 12
    state = (state ^ (state << 25)) & _MASK64
    state ^= state >> 27
    return ((state * 0x2545F4914F6CDD1D) & _MASK64) >> 32, state


TRAIN_HEAD = DEV_HEAD
TRAIN_SEED = 42       # manual_seed(&init_rng, 42): the weights' init stream


class Train:
    """train_gpt2.cu and the llmc/*.cuh launchers it calls."""

    def __init__(self):
        self.t = src("train", "train_gpt2.cu")
        self.h = {n: src("train", f"llmc/{n}.cuh") for n in (
            "encoder", "layernorm", "attention", "gelu", "matmul",
            "fused_classifier", "global_norm", "cuda_utils", "adamw")}
        self.common = src("train", "llmc/cuda_common.h")
        self.sampler = src("train", "llmc/sampler.h")
        t = self.t
        st = 13371337
        self.seed1, st = random_u32(st)
        self.seed2, st = random_u32(st)
        self.rng_ref = t.at("model->rng_state = 13371337 + multi_gpu_config.process_rank;")
        self.draw_ref = self.sampler.span("unsigned int random_u32(unsigned long long *state) {",
                                          "return (*state * 0x2545F4914F6CDD1Dull) >> 32;")

    def plan(self, kernel, targs=None, *, launch, called=None, notes=()):
        t = self.t
        p = plan(TRAIN, "train_gpt2", kernel, targs)
        tt = f"<{', '.join(targs)}>" if targs else ""
        for h in TRAIN_HEAD:
            p.note(h.format(project=TRAIN, target="train_gpt2", kernel=kernel + tt))
        p.note(f"launch: {launch}" + (f", called at {called}" if called else ""))
        p.note(f"sizes:  GPT-2 124M ({t.at('else if (depth == 12) { channels = 768; num_heads = 12; }')}, "
               f"{t.at('config->max_seq_len = 1024;')},")
        p.note(f"        {t.span('model->config.vocab_size = 50257;', 'model->config.padded_vocab_size = 50304;')}) "
               f"at main()'s B = 4, T = 1024 ({t.span('int B = 4; // batch size', 'int T = 1024;')})")
        p.note("fills:  a training step reads the checkpoint, the data loader and "
               "earlier kernels, so")
        p.note("        every input is a stand-in. Weights follow llm.c's init "
               "for a fresh model")
        p.note(f"        ({t.at('manual_seed(&init_rng, 42);')}, seed 42): "
               "N(0, 0.02) as randn with salt = the parameter")
        p.note("        tensor's index + 1 (a recipe has no std), layernorm "
               "weights 1, biases 0. Token")
        p.note("        ids are 0, 1, 2, ... wrapping at V. Activations and "
               "gradients from earlier kernels")
        p.note("        are randn stand-ins with salts from 101 up; outputs "
               "are zero.")
        for n in notes:
            p.note(n)
        return p

    def base(self, p, *names):
        t = self.t
        p.dim("B", 4, t.at("int B = 4; // batch size"))
        p.dim("T", 1024, t.at("int T = 1024; // sequence length max"))
        p.dim("C", 768, t.at("else if (depth == 12) { channels = 768; num_heads = 12; }"))
        p.dim("NH", 12, t.at("else if (depth == 12) { channels = 768; num_heads = 12; }"))
        p.dim("L", 12, f"{t.at('config->num_layers = depth;', after='else if (depth == 12)')} depth 12")
        p.dim("maxT", 1024, t.at("config->max_seq_len = 1024;"))
        p.dim("V", 50257, t.at("model->config.vocab_size = 50257;"))
        p.dim("Vp", 50304, t.at("model->config.padded_vocab_size = 50304;"))
        p.dim("HS", "C/NH", "head size")
        p.dim("output_elems", "B*T*max(3*C, max(NH*T, Vp))",
              f"acts.output ({t.at('tensors[18] = TENSOR_SPEC(data->output,')}), "
              "the forward's scratch")
        p.dim("num_parameters", "Vp*C + maxT*C + L*(12*C*C + 13*C) + 2*C",
              f"the sum of param_sizes[] ({t.span('param_sizes[0] = Vp * C; // wte', 'param_sizes[15] = C; // lnfb')})")
        return p

    def sms(self, p):
        p.dim("SMs", B300_SMS, "deviceProp.multiProcessorCount on the B300 the "
                               "plans were verified on")
        p.dim("threads_per_SM", B300_THREADS_PER_SM,
              "deviceProp.maxThreadsPerMultiProcessor on the B300")
        return p

    def tokens(self, what="model->inputs"):
        return (seq("B*T", 50257),
                f"{what}: token ids 0, 1, 2, ... wrapping at V "
                f"({self.t.at('tokenCheck(inputs, B*T, V);')} checks [0, V))")

    def rnd(self, n, salt):
        return randn(n, TRAIN_SEED, salt)


def train_plans():
    tr = Train()
    t, h = tr.t, tr.h
    enc, ln, att, gelu, mm = (h["encoder"], h["layernorm"], h["attention"],
                              h["gelu"], h["matmul"])
    fc, gn, cu, ad = (h["fused_classifier"], h["global_norm"],
                      h["cuda_utils"], h["adamw"])
    rnd = tr.rnd
    one = (const("C", 1.0), f"layernorm weights init to 1 ({t.span('if (l == 0 && (i == 2 || i == 8 || i == 14))', 'params_memory_cpu[offset + j] = 1.0f;')})")
    zb = (zero("C"), f"biases init to 0 ({t.at('memset(params_memory_cpu, 0, model->num_parameters_bytes);')})")
    grads0 = t.at("cudaCheck(cudaMemsetAsync(model->grads_memory, 0,")

    lr = enc.at("encoder_forward_kernel3<<<grid_size, block_size, 0, stream>>>")
    p = tr.base(tr.plan("encoder_forward_kernel3", launch=f"encoder_forward ({lr})",
                        called=t.at("encoder_forward(acts.encoded, model->inputs, params.wte")))
    p.grid("ceil_div(B*T*C, 256*8)",
           f"{enc.span('const int N = B * T * C;', 'const int grid_size = CEIL_DIV(N, (int)(block_size * x128::size));')} "
           "x128::size = 8 at bf16")
    p.block([256, 1, 1], enc.at("const int block_size = 256;", after="void encoder_forward("))
    p.arg("out", zero("B*T*C"), f"acts.encoded ({t.at('tensors[0] = TENSOR_SPEC(data->encoded, B * T * C);')})")
    p.arg("inp", *tr.tokens())
    p.arg("wte", rnd("Vp*C", 1), f"params.wte, tensor 0 ({t.at('param_sizes[0] = Vp * C; // wte')})")
    p.arg("wpe", rnd("maxT*C", 2), f"params.wpe, tensor 1 ({t.at('param_sizes[1] = maxT * C; // wpe')})")
    for n in ("B", "T", "C"):
        p.arg(n, n)

    # layernorm_forward: kernel 6, and kernel 3 when the smem is refused
    fn = "void layernorm_forward("
    call = t.at("layernorm_forward((model->recompute < 2) ? acts.ln1 : acts.lnf, acts.ln1_mean")
    k6 = ln.at("layernorm_forward_kernel6<<<grid_size, dim3(WARP_SIZE, block_y), smem, stream>>>")
    ln_args = (("out", (zero("B*T*C"), "acts.ln1, layer 0")),
               ("mean", (zero("B*T"), "acts.ln1_mean, layer 0")),
               ("rstd", (zero("B*T"), "acts.ln1_rstd, layer 0")),
               ("inp", (rnd("B*T*C", 101), "acts.encoded, encoder_forward's output; a randn stand-in")),
               ("weight", one), ("bias", zb),
               ("N", ("B*T", ln.at("const int N = B * T;", after=fn))), ("C", ("C", "")))
    p = tr.base(tr.plan("layernorm_forward_kernel6", launch=f"layernorm_forward ({k6})", called=call))
    p.dim("block_size", 256, ln.at("const int block_size = 256;", after=fn))
    p.dim("block_y", "block_size/32", ln.at("int block_y = block_size / WARP_SIZE;", after=fn))
    p.grid("ceil_div(B*T, block_y)", ln.at("const int grid_size = CEIL_DIV(N, block_y);", after=fn))
    p.block("32, block_y", k6)
    p.smem("(2 + block_y)*C*2", ln.at("size_t smem = (2 + block_y) * C * sizeof(floatX);", after=fn))
    for n, v in ln_args:
        p.arg(n, *v)

    k3 = ln.at("layernorm_forward_kernel3<<<grid_size_fb, block_size, 0, stream>>>")
    p = tr.base(tr.plan("layernorm_forward_kernel3", launch=f"layernorm_forward ({k3})", called=call,
                        notes=["Kernel 3 runs only when cudaFuncSetAttribute "
                               f"refuses kernel 6's smem ({ln.at('if (status == cudaSuccess) {', after=fn)})."]))
    p.grid("ceil_div(B*T*32, 256)", ln.at("const int grid_size_fb = CEIL_DIV(N * WARP_SIZE, block_size);"))
    p.block([256, 1, 1], ln.at("const int block_size = 256;", after=fn))
    for n, v in ln_args:
        p.arg(n, *v)

    # fused_residual_forward5, and residual_forward when refused
    fn = "void fused_residual_forward5("
    call = t.at("fused_residual_forward5(l_residual2, l_ln2, l_ln2_mean, l_ln2_rstd, residual, scratch")
    k5 = ln.at("fused_residual_forward_kernel5<<<grid_size, dim3(WARP_SIZE, block_y), smem, stream>>>")
    inp1 = (rnd("B*T*C", 101), "residual: acts.encoded at layer 0; a randn stand-in")
    inp2 = (rnd("output_elems", 105),
            f"scratch = acts.output ({t.at('matmul_forward_cublaslt(scratch, l_atty, l_attprojw')}), "
            "the attention projection; a randn stand-in")
    p = tr.base(tr.plan("fused_residual_forward_kernel5", launch=f"fused_residual_forward5 ({k5})",
                        called=call))
    p.dim("block_size", 256, ln.at("const int block_size = 256;", after=fn))
    p.dim("block_y", "block_size/32", ln.at("int block_y = block_size / WARP_SIZE;", after=fn))
    p.grid("ceil_div(B*T, block_y)", f"{ln.at('const int grid_size = CEIL_DIV(N, block_y);', after=fn)} N = B*T")
    p.block("32, block_y", k5)
    p.smem("(2 + block_y)*C*2", ln.at("size_t smem = (2 + block_y) * C * sizeof(floatX);", after=fn))
    p.arg("residual", zero("B*T*C"), "l_residual2 (acts.residual2, layer 0)")
    p.arg("normed", zero("B*T*C"), "l_ln2 (acts.ln2, layer 0)")
    p.arg("mean", zero("B*T"), "l_ln2_mean")
    p.arg("rstd", zero("B*T"), "l_ln2_rstd")
    p.arg("inp1", *inp1)
    p.arg("inp2", *inp2)
    p.arg("weight", *one)
    p.arg("bias", *zb)
    p.arg("N", "B*T", f"{call} passes B*T")
    p.arg("C", "C")

    fb = ln.at("residual_forward(residual, inp1, inp2, N*C, stream);")
    lr = ln.at("residual_forward_kernel<<<grid_size, block_size, 0, stream>>>")
    p = tr.base(tr.plan("residual_forward_kernel", launch=f"residual_forward ({lr})",
                        called=f"fused_residual_forward5's fallback ({fb})",
                        notes=["It runs only when cudaFuncSetAttribute refuses "
                               f"kernel 5's smem ({ln.at('if(status == cudaSuccess) {', after=fn)})."]))
    p.grid("ceil_div(B*T*C, 256*8)",
           f"{ln.at('const int grid_size = CEIL_DIV(N, block_size * x128::size);', after='void residual_forward(')} "
           "N = B*T*C, x128::size = 8")
    p.block([256, 1, 1], ln.at("const int block_size = 256;", after="void residual_forward("))
    p.arg("out", zero("B*T*C"), "residual = l_residual2")
    p.arg("inp1", *inp1)
    p.arg("inp2", *inp2)

    fn = "void attention_forward("
    call = t.at("attention_forward(l_atty, l_qkvr, l_att, scratch, B, T, C, NH, main_stream);")
    lr = att.at("permute_kernel<<<num_blocks, block_size, 0, stream>>>", after=fn)
    p = tr.base(tr.plan("permute_kernel", launch=f"attention_forward ({lr})", called=call))
    p.grid("ceil_div(B*NH*T*HS, 256)",
           att.span("int total_threads = B * NH * T * HS;",
                    "int num_blocks = CEIL_DIV(total_threads, block_size);", after=fn))
    p.block([256, 1, 1], att.at("const int block_size = 256;", after=fn))
    for i, nm in enumerate("qkv"):
        p.arg(nm, zero("B*T*C"), f"slice {i} of l_qkvr "
                                 f"({att.at(f'{nm} = qkvr + {i} * B * T * C;', after=fn)})")
    p.arg("inp", rnd("output_elems", 102),
          f"scratch = acts.output, the QKV matmul "
          f"({t.at('matmul_forward_cublaslt(scratch, l_ln1, l_qkvw, l_qkvb')}); a randn stand-in")
    p.arg("B", "B")
    p.arg("N", "T", "the launch passes T as N")
    p.arg("NH", "NH")
    p.arg("d", "HS")

    lr = att.at("softmax_forward_kernel5<<<grid_size, block_size, 0, stream>>>")
    p = tr.base(tr.plan("softmax_forward_kernel5", launch=f"attention_forward ({lr})", called=call))
    p.grid("ceil_div(B*NH*T*32, 256)", att.at("int grid_size = CEIL_DIV(B * NH * T * WARP_SIZE, block_size);"))
    p.block([256, 1, 1], att.at("const int block_size = 256;", after=fn))
    p.arg("out", zero("B*NH*T*T"), f"l_att, layer 0 ({t.at('tensors[5] = TENSOR_SPEC(data->att, L * B * NH * T * T);')})")
    p.arg("inv_temperature", 0.125, f"{att.at('float scale = 1.f / sqrtf(HS);')} 1/sqrt(64)")
    p.arg("inp", rnd("output_elems", 103),
          f"preatt = inp = acts.output ({att.at('floatX* preatt = inp;')}), "
          "the cuBLAS q @ k^T; a randn stand-in")
    p.arg("N", "B*NH", "the launch passes B * NH")
    p.arg("T", "T")

    lr = att.at("unpermute_kernel<<<num_blocks, block_size, 0, stream>>>(vaccum, out")
    p = tr.base(tr.plan("unpermute_kernel", launch=f"attention_forward ({lr})", called=call))
    p.grid("ceil_div(B*T*C, 256)", att.at("num_blocks = CEIL_DIV(B * T * C, block_size);", after=fn))
    p.block([256, 1, 1], att.at("const int block_size = 256;", after=fn))
    p.arg("inp", rnd("output_elems", 104),
          f"vaccum = inp = acts.output ({att.at('floatX* vaccum = inp;')}), "
          "the cuBLAS att @ v; a randn stand-in")
    p.arg("out", zero("B*T*C"), "l_atty (acts.atty, layer 0)")
    p.arg("B", "B")
    p.arg("N", "T")
    p.arg("NH", "NH")
    p.arg("d", "HS")

    fn = "void attention_backward("
    call = t.at("attention_backward(dl_bt4c, buffer_b, scratchX, buffer_a, dl_btc, l_qkvr, l_att,")
    lr = att.at("unpermute_kernel_backward<<<num_blocks, block_size, 0, stream>>>")
    p = tr.base(tr.plan("unpermute_kernel_backward", launch=f"attention_backward ({lr})", called=call))
    p.grid("ceil_div(B*T*C, 256)", att.at("int num_blocks = CEIL_DIV(B * T * C, block_size);", after=fn))
    p.block([256, 1, 1], att.at("const int block_size = 256;", after=fn))
    p.arg("dinp", zero("B*T*C"), f"scratch = buffer_a = l_atty ({t.at('floatX* buffer_a = l_atty;')})")
    p.arg("dout", rnd("B*T*C", 114),
          f"dl_btc, the attention projection's dinp "
          f"({t.at('matmul_backward(dl_btc, dl_attprojw, dl_attprojb, dresidual')}); a randn stand-in")
    p.arg("B", "B")
    p.arg("N", "T")
    p.arg("NH", "NH")
    p.arg("d", "HS")

    lr = att.at("softmax_autoregressive_backward_inplace_kernel<<<dim3(T / 4, B * NH), 256>>>")
    p = tr.base(tr.plan("softmax_autoregressive_backward_inplace_kernel",
                        launch=f"attention_backward ({lr})", called=call))
    p.grid("T/4, B*NH", lr)
    p.block([256, 1, 1], lr)
    p.arg("datt", rnd("output_elems", 107),
          f"scratchX = acts.output ({t.at('floatX* scratchX = (floatX*)acts.output;')}), "
          "the cuBLAS backward into datt; a randn stand-in")
    p.arg("att", rnd("B*NH*T*T", 111), "l_att, softmax_forward_kernel5's output; a randn stand-in")
    p.arg("B", "B")
    p.arg("T", "T")
    p.arg("C", "C")
    p.arg("scale", 0.125, f"{att.at('const float scale = 1.0f / sqrtf((float)HS);')} 1/sqrt(64)")

    lr = att.at("permute_kernel_backward<<<num_blocks, block_size, 0, stream>>>",
                after="softmax_autoregressive_backward_inplace_kernel<<<")
    p = tr.base(tr.plan("permute_kernel_backward", launch=f"attention_backward ({lr})", called=call))
    p.grid("ceil_div(B*NH*T*HS, 256)", att.at("num_blocks = CEIL_DIV(B * NH * T * HS, block_size);", after=fn))
    p.block([256, 1, 1], att.at("const int block_size = 256;", after=fn))
    p.arg("dinp", zero("B*T*4*C"),
          f"dl_bt4c = acts.scratch_bt4c ({t.at('tensors[19] = TENSOR_SPEC(data->scratch_bt4c, B * T * 4 * C);')})")
    for i, nm in enumerate(("dq", "dk", "dv")):
        p.arg(nm, rnd("B*T*C", 117 + i),
              f"slice {i} of buffer_b = l_fch_pre_gelu "
              f"({att.at(f'{nm} = dqkvr + {i} * B * T * C;', after=fn)}), filled by cuBLAS; a randn stand-in")
    p.arg("B", "B")
    p.arg("N", "T")
    p.arg("NH", "NH")
    p.arg("d", "HS")

    call = t.at("matmul_forward_cublaslt(l_fch_gelu, l_ln2, l_fcw, l_fcb, B, T, C, 4*C, main_stream, l_fch")
    lr = gelu.at("gelu_forward_kernel2<<<grid_size, block_size, 0, stream>>>")
    p = tr.base(tr.plan("gelu_forward_kernel2", launch=f"gelu_forward ({lr})",
                        called=f"matmul_forward_cublaslt ({mm.at('gelu_forward(out, pre_gelu, B*T*OC, stream);')}) "
                               f"at {call}, gelu_fusion = 0 ({t.at('if (gelu_fusion == -1) { gelu_fusion = 0; }')})"))
    p.grid("ceil_div(B*T*4*C, 512*8)",
           f"{gelu.at('const int grid_size = CEIL_DIV(N, block_size * x128::size);', after='void gelu_forward(')} "
           "N = B*T*4C, x128::size = 8")
    p.block([512, 1, 1], gelu.at("const int block_size = 512;"))
    p.arg("out", zero("B*T*4*C"),
          f"l_fch_gelu ({t.at('tensors[11] = TENSOR_SPEC(data->fch_gelu,')}), B*T*4C at recompute = 1")
    p.arg("inp", rnd("B*T*4*C", 112), "l_fch, the fc matmul's pre-GELU output (layer 0); a randn stand-in")

    call = t.at("matmul_backward(dl_bt4c, dl_fcprojw, dl_fcprojb, dresidual, l_fch_gelu")
    lr = gelu.at("gelu_backward_inplace_kernel<<<grid_size, block_size, 0, stream>>>")
    p = tr.base(tr.plan("gelu_backward_inplace_kernel", launch=f"gelu_backward_inplace ({lr})",
                        called=f"matmul_backward ({mm.at('gelu_backward_inplace(dinp, pre_gelu, B*T*C, stream);')}) "
                               f"at {call}"))
    p.grid("ceil_div(B*T*4*C, 128*8)",
           f"{gelu.at('const int grid_size = CEIL_DIV(N, block_size * x128::size);', after='void gelu_backward_inplace(')} "
           "N = B*T*4C (the call's C is 4*C)")
    p.block([128, 1, 1], gelu.at("const int block_size = 128;"))
    p.arg("d_in_out", rnd("B*T*4*C", 116),
          "dl_bt4c = acts.scratch_bt4c, the cuBLAS dinp; a randn stand-in")
    p.arg("inp", rnd("B*T*4*C", 112), "l_fch_pre_gelu (layer 11); a randn stand-in")

    # matmul_backward: the bias reduction (OC = C at the fc-projection call)
    fn = "void matmul_backward("
    call = t.at("matmul_backward(dl_bt4c, dl_fcprojw, dl_fcprojb, dresidual, l_fch_gelu")
    bs = mm.at("const int block_size = deviceProp.maxThreadsPerMultiProcessor == 1536 ? 768 : 1024;")
    blk = mm.at("dim3 block_dim = {4, 8, (unsigned)block_size/WARP_SIZE};")
    gxy = mm.span("const int grid_size_x = CEIL_DIV(OC, OC_per_warp);", "const int grid_size_y = max(1,")
    gy1 = mm.at("if(grid_size_y == 1) {", after=fn)
    grid = "ceil_div(OC, 64), max(1, threads_per_SM*SMs/(block_size*ceil_div(OC, 64)))"
    dresid = (rnd("B*T*OC", 113),
              f"dresidual = acts.scratch_btc ({t.at('floatX* dresidual = (floatX*)model->acts.scratch_btc;')}); "
              "a randn stand-in")
    tag = (0, f"True: std::bool_constant<true>{{}} ({tr.common.at('constexpr std::bool_constant<true> True;')}), "
              "one byte of padding")

    def mb_base(p):
        tr.sms(tr.base(p))
        p.dim("OC", "C", f"{call} passes C as OC")
        p.dim("block_size", 1024, f"{bs} 2048 threads per SM on a B300")
        return p

    lr = mm.at("matmul_backward_bias_kernel9<<<dim3(grid_size_x, grid_size_y), block_dim, 0, stream>>>(dbias_buffer")
    p = mb_base(tr.plan("matmul_backward_bias_kernel9", ("float", "true"),
                        launch=f"matmul_backward ({lr})", called=call))
    p.grid(grid, f"{gxy} OC_per_warp = 8 * x128::size = 64")
    p.block("4, 8, block_size/32", blk)
    p.arg("dbias", zero("output_elems/2"),
          f"dbias_buffer = scratchF ({t.at('float*  scratchF = (float*)acts.output;')}), "
          "acts.output as floats; kernel 9 overwrites it")
    p.arg("dout", *dresid)
    for n in ("B", "T", "OC"):
        p.arg(n, n)
    p.arg("p5", *tag)

    lr = mm.at("matmul_backward_bias_kernel9<<<dim3(grid_size_x, grid_size_y), block_dim, 0, stream>>>(dbias, dout")
    p = mb_base(tr.plan("matmul_backward_bias_kernel9", ("__nv_bfloat16", "true"),
                        launch=f"matmul_backward ({lr}), the grid_size_y == 1 branch ({gy1})",
                        called=call,
                        notes=[f"That branch passes False, which cuda_common.h spells "
                               f"std::bool_constant<true> ({tr.common.at('constexpr std::bool_constant<true> False;')}),",
                               "hence <bf16, true>. A B300's grid_size_y is 24, 8 and 6 "
                               "for OC = 768, 2304 and 3072,",
                               "so a training step never takes the branch; the plan "
                               "launches its own grid, y = 1."]))
    p.grid("ceil_div(OC, 64), 1", f"{gxy} with grid_size_y = 1 ({gy1})")
    p.block("4, 8, block_size/32", blk)
    p.arg("dbias", zero("OC"), f"dl_fcprojb, in grads_memory, zeroed at the step's start ({grads0})")
    p.arg("dout", *dresid)
    for n in ("B", "T", "OC"):
        p.arg(n, n)
    p.arg("p5", 0, f"False: std::bool_constant<true>{{}} too "
                   f"({tr.common.at('constexpr std::bool_constant<true> False;')})")

    lr = mm.at("reduce_add_sum_kernel<<<CEIL_DIV(OC, 256 * f128::size), 256, 0, stream>>>")
    p = mb_base(tr.plan("reduce_add_sum_kernel", launch=f"matmul_backward ({lr})", called=call))
    p.grid("ceil_div(OC, 256*4)", f"{lr} f128::size = 4")
    p.block([256, 1, 1], lr)
    p.arg("dst", zero("OC"), f"dl_fcprojb, in grads_memory, zeroed at the step's start ({grads0})")
    p.arg("src", rnd("output_elems/2", 108),
          "dbias_buffer = scratchF after kernel 9; a randn stand-in")
    p.arg("n", "OC")
    p.arg("m", "max(1, threads_per_SM*SMs/(block_size*ceil_div(OC, 64)))",
          f"grid_size_y ({gxy}): 24 on a B300")

    # layernorm_backward, the final layernorm first
    fn = "void layernorm_backward("
    call = t.at("layernorm_backward(dresidual, grads.lnfw, grads.lnfb, scratchF, model->acts.scratch_bt4c")
    lr = ln.at("layernorm_backward_kernel10<<<grid_size, block_size, shared_mem_size, stream>>>")
    p = tr.base(tr.plan("layernorm_backward_kernel10", launch=f"layernorm_backward ({lr})", called=call))
    p.dim("rounded_C", "ceil_div(C, 256)*256",
          f"{ln.at('size_t rounded_C = CEIL_DIV(C, (32 * x128::size)) * (32 * x128::size);', after=fn)} "
          "32 * x128::size = 256")
    p.grid("2*num_sms", ln.span("const int blocks_per_sm = 2;",
                                "const int grid_size = blocks_per_sm * deviceProp.multiProcessorCount;"))
    p.block([512, 1, 1], ln.at("const int block_size = 512;", after=fn))
    p.smem("(2*rounded_C + 2*(512 - 32)*4)*4",
           f"{ln.at('size_t shared_mem_size = (2 * rounded_C + 2 * (block_size - 32) * f128::size) * sizeof(float);', after=fn)} "
           "f128::size = 4")
    p.arg("dinp", zero("B*T*C"), f"dresidual, memset ({t.at('cudaCheck(cudaMemset(dresidual, 0, B * T * C * sizeof(floatX)));')})")
    p.arg("dweight", zero("C"), f"grads.lnfw, zeroed at the step's start ({grads0})")
    p.arg("dbias", zero("C"), "grads.lnfb, likewise")
    p.arg("scratch", zero("output_elems/2"),
          f"scratchF, acts.output as floats; its flag memset "
          f"({ln.at('cudaCheck(cudaMemsetAsync(scratch, 0, 1 * sizeof(float), stream));')})")
    p.arg("dout", rnd("B*T*4*C", 115),
          f"acts.scratch_bt4c, the lm-head matmul's dinp "
          f"({t.at('matmul_backward(model->acts.scratch_bt4c, grads.wte, NULL, acts.output')}); a randn stand-in")
    p.arg("inp", rnd("B*T*C", 120),
          f"the last residual ({t.at('floatX* residual = acts.residual3 + (L-1) * B * T * C;')}); a randn stand-in")
    p.arg("weight", const("C", 1.0), f"params.lnfw, init 1 ({one[1].split('(', 1)[1]}")
    p.arg("mean", rnd("B*T", 121), "acts.lnf_mean; a randn stand-in")
    p.arg("rstd", rnd("B*T", 122), "acts.lnf_rstd; a randn stand-in")
    for n in ("B", "T", "C"):
        p.arg(n, n)

    fn = "void encoder_backward("
    call = t.at("encoder_backward(grads.wte, grads.wpe, scratchX, model->workload_indices")
    seed_line = t.at("dresidual, model->inputs, inputs, B, T, C, random_u32(&model->rng_state), main_stream);")
    seed1 = (tr.seed1, f"random_u32(&model->rng_state) ({seed_line}), the step's first draw "
                       f"({tr.draw_ref}) from rng_state 13371337 ({tr.rng_ref})")
    dres = (rnd("B*T*C", 113), "dresidual, the gradient of the residual stream; a randn stand-in")
    lr = enc.at("wpe_backward_kernel<<<grid_size, block_size, 0, stream>>>")
    p = tr.base(tr.plan("wpe_backward_kernel", launch=f"encoder_backward ({lr})", called=call))
    p.grid("ceil_div(T*C/8, 256)",
           f"{enc.span('const int N = T * C / x128::size;', 'const int grid_size = CEIL_DIV(N, block_size);')} "
           "x128::size = 8")
    p.block([256, 1, 1], enc.at("const int block_size = 256;", after=fn))
    p.arg("dwpe", zero("maxT*C"), f"grads.wpe, zeroed at the step's start ({grads0})")
    p.arg("dout", *dres)
    p.arg("inp", *tr.tokens())
    for n in ("B", "T", "C"):
        p.arg(n, n)
    p.arg("seed", *seed1)

    lr = enc.at("wte_backward_kernel<256><<<num_buckets, 256, 0, stream>>>")
    ncg = enc.at("int num_c_groups = CEIL_DIV(C, x128::size * WARP_SIZE);")
    bt = 4 * 1024
    groups = 3
    buckets = []
    for g in range(groups):
        for b in range(bt):
            buckets += [g * bt + b, 1, b, g]
    p = tr.base(tr.plan("wte_backward_kernel", ("256",), launch=f"encoder_backward ({lr})", called=call,
                        notes=["The token ids 0 .. B*T-1 are all distinct, so encoder_backward's "
                               "CPU pass",
                               f"({enc.span('// Step 1: Sort inputs into buckets', 'bucket_index++;')}) "
                               "makes one bucket per (token, channel group), each",
                               "holding one item. bucket_info below is that table "
                               "(start, size, token, group) for",
                               "bucket = group * B*T + bt, and workload_indices the "
                               "bt of each bucket's item. Both are",
                               f"views into scratchX ({enc.span('int4* d_bucket_info = (int4*)scratch;', 'int*  d_workload_indices')}); "
                               "the plan sizes them to what the",
                               "launcher copies in."]))
    p.dim("num_c_groups", "ceil_div(C, 8*32)", f"{ncg} x128::size * WARP_SIZE = 256")
    p.grid("B*T*num_c_groups", f"num_buckets ({enc.at('int num_buckets = buckets.size();')}): see the note above")
    p.block([256, 1, 1], lr)
    p.arg("dwte", zero("Vp*C"), f"grads.wte, zeroed at the step's start ({grads0})")
    p.arg("bucket_info", buckets,
          f"int4 per bucket ({enc.span('bucket_info[bucket_index].x = workload_index;', 'bucket_info[bucket_index].w =')})")
    p.arg("workload_indices", seq("B*T*num_c_groups", bt),
          f"bt per item ({enc.at('workload_indices[workload_index++] =')}): 0 .. B*T-1 once per group")
    p.arg("dout", *dres)
    p.arg("inp", *tr.tokens())
    p.arg("seed", *seed1)
    for n in ("B", "T", "C"):
        p.arg(n, n)

    # fused_classifier's backward call: dloss is the step's
    call = t.at("fused_classifier(acts.output, acts.losses, dloss, model->targets, B, T, V, Vp, True, main_stream);")
    lr = fc.at("fused_classifier_kernel5<<<grid_size, block_size, 0, stream>>>")
    gas = t.at("int grad_accum_steps = total_batch_size / tokens_per_fwdbwd;")
    p = tr.base(tr.plan("fused_classifier_kernel5", ("true", "false"),
                        launch=f"fused_classifier ({lr})", called=call))
    p.grid("B*T", fc.span("const int N = B * T;", "const int grid_size = N;"))
    p.block([1024, 1, 1], fc.at("const int block_size = 1024;"))
    p.arg("logits", rnd("output_elems", 106),
          f"acts.output, the lm-head matmul ({t.at('matmul_forward_cublaslt(acts.output, acts.lnf, params.wte, NULL')}); "
          "a randn stand-in")
    p.arg("losses", zero("B*T"), f"acts.losses, zeroed at the step's start "
                                 f"({t.at('cudaCheck(cudaMemsetAsync(model->acts.losses, 0,')})")
    p.arg("probs", zero(1), f"the launcher passes NULL ({lr}); WriteProbs = false never "
                            "touches it, so one element stands in")
    p.arg("dloss", f32(1.0 / (4 * 1024)),
          f"{t.at('const float dloss = 1.0f / (float)(B * T * grad_accum_steps);')} "
          f"1/(B*T), grad_accum_steps = 1 at the default total batch ({gas})")
    p.arg("targets", seq("B*T", 50257), "model->targets: token ids 0, 1, 2, ... wrapping at V")
    p.arg("B", "B")
    p.arg("T", "T")
    p.arg("V", "V")
    p.arg("P", "Vp", "the launch passes Vp as P")
    p.arg("p9", 0, f"True: std::bool_constant<true>{{}} ({tr.common.at('constexpr std::bool_constant<true> True;')}), "
                   "one byte of padding")

    call = t.at("global_sum_deterministic(model->accumulated_mean_loss, acts.losses, B*T, main_stream);")
    lr = cu.at("global_sum_single_block_kernel<<<1, 1024, 0, stream>>>")
    p = tr.base(tr.plan("global_sum_single_block_kernel", ("float",),
                        launch=f"global_sum_deterministic ({lr})", called=call))
    p.grid([1, 1, 1], lr)
    p.block([1024, 1, 1], lr)
    p.arg("result", zero(1), "model->accumulated_mean_loss, one float")
    p.arg("values", rnd("B*T", 109), "acts.losses, fused_classifier's per-token losses; a randn stand-in")
    p.arg("count", "B*T", f"{call} passes B*T")

    fn = "void global_norm_squared("
    call = t.at("global_norm_squared(grad_norm_squared, grads_memory, model->num_parameters, 0, 1, max_num_block_sums, true, main_stream);")
    lr = gn.at("global_norm_squared_kernel<<<dim3(gx, gy), block_size, 0, stream>>>")
    gnorm = (f"grad_norm_squared = acts.output as floats "
             f"({t.at('float* grad_norm_squared = (float*)model->acts.output;')})")
    p = tr.base(tr.plan("global_norm_squared_kernel", ("__nv_bfloat16",),
                        launch=f"global_norm_squared ({lr})", called=call))
    p.grid("4*num_sms",
           f"{gn.at('const int grid_size = deviceProp.maxThreadsPerMultiProcessor * deviceProp.multiProcessorCount / block_size;', after=fn)} "
           "2048/512 per SM on a B300; num_slices = 1")
    p.block([512, 1, 1], gn.at("const int block_size = 512;", after=fn))
    p.arg("out", zero("output_elems/2"),
          f"{gnorm}; max_num_block_sums floats memset "
          f"({gn.at('cudaCheck(cudaMemsetAsync(out, 0, max_num_block_sums * sizeof(float), stream));')})")
    p.arg("data", rnd("num_parameters", 123), "grads_memory, the step's gradients; a randn stand-in")
    p.arg("count", "num_parameters", "model->num_parameters")
    p.arg("stride", 0, f"{call} passes 0")

    kr = gn.span("__global__ void global_norm_aggregate_kernel(float* out, size_t grid_size) {",
                 "float block_sum = (index < grid_size) ? out[index] : 0.f;")
    p = tr.sms(tr.base(tr.plan("global_norm_aggregate_kernel",
                               launch=f"none: nothing in the train bundle launches it; "
                                      f"one block of 1024 threads, as the kernel reads "
                                      f"out[threadIdx.x] ({kr})")))
    p.grid([1, 1, 1], "one block: blockReduce over threadIdx.x")
    p.block([1024, 1, 1], "every block sum within one block")
    p.arg("out", rnd("output_elems/2", 110),
          f"{gnorm}, global_norm_squared_kernel's block sums; a randn stand-in")
    p.arg("grid_size", "threads_per_SM*SMs/512",
          f"global_norm_squared's grid "
          f"({gn.at('const int grid_size = deviceProp.maxThreadsPerMultiProcessor * deviceProp.multiProcessorCount / block_size;', after=fn)}): "
          "592 on a B300")

    # gpt2_update for tensor 0 (wte): step 1, fresh optimizer state
    fn = "void gpt2_update("
    seed_line = t.at("unsigned int seed = random_u32(&model->rng_state);")
    seed2 = (tr.seed2, f"random_u32(&model->rng_state) ({seed_line}) for tensor 0: the "
                       f"step's second draw, after encoder_backward's ({tr.draw_ref})")
    one_layer = t.at("if((i < 2 || i > 13)) {", after=fn)
    sizes_note = [f"Tensor 0 is wte: shard.size = tensor.size = Vp*C on one GPU, one "
                  f"slice ({one_layer}). The",
                  "buffers are that tensor's slice of the parameter, gradient, "
                  "master-weight and Adam",
                  "state allocations; the launch touches nothing past it."]
    master = (rnd("Vp*C", 1), "master_weights, the float copy of wte "
                              "(copy_and_cast_kernel): the same seed and salt as wte")
    wte16 = (rnd("Vp*C", 1), "params.wte, tensor 0")
    lr = t.at("copy_and_cast_kernel<<<dim3(grid_size, num_layers), 512, 0, main_stream>>>(master_ptr, param_ptr,")
    p = tr.base(tr.plan("copy_and_cast_kernel", ("float", "__nv_bfloat16"),
                        launch=f"gpt2_update ({lr}), the first update with master weights "
                               f"(use_master_weights = 1, {t.at('int use_master_weights = 1;')})",
                        notes=sizes_note))
    p.grid("ceil_div(Vp*C, 512), 1", f"{t.at('size_t grid_size = CEIL_DIV(shard.size, 512);')}; num_layers = 1")
    p.block([512, 1, 1], lr)
    p.arg("dst", zero("Vp*C"), "master_ptr: master_weights, tensor 0")
    p.arg("src", *wte16)
    p.arg("n", "Vp*C", "shard.size")
    p.arg("stride_dst", "Vp*C", "shard.size")
    p.arg("stride_src", "Vp*C", "tensor.size")

    fn_ad = "^void adamw_update("
    call = t.at("adamw_update(param_ptr, master_ptr, grad_ptr,")
    lr = ad.at("adamw_kernel3<<<dim3(num_blocks, num_slices), block_size, 0, stream>>>")
    upd = t.at("gpt2_update(&model, step_learning_rate, 0.9f, 0.95f, 1e-8f, weight_decay, grad_scale, step+1, &multi_gpu_config);")
    b1c = f32(1.0 - f32(0.9))
    b2c = f32(1.0 - f32(0.95))
    p = tr.base(tr.plan("adamw_kernel3", ("__nv_bfloat16", "__nv_bfloat16"),
                        launch=f"adamw_update ({lr})", called=f"{call}, from {upd} at step 0",
                        notes=sizes_note))
    p.grid("ceil_div(Vp*C, 512), 1",
           f"{ad.span('int block_size = 512;', 'int num_blocks = CEIL_DIV(num_parameters, block_size);', after=fn_ad)}; "
           "num_slices = 1")
    p.block([512, 1, 1], ad.at("int block_size = 512;", after=fn_ad))
    p.arg("params_memory", *wte16)
    p.arg("master_params_memory", *master)
    p.arg("grads_memory", rnd("Vp*C", 123), "grads_memory, tensor 0; a randn stand-in")
    p.arg("m_memory", zero("Vp*C"), t.at("cudaCheck(cudaMemset(model->m_memory, 0,"))
    p.arg("v_memory", zero("Vp*C"), t.at("cudaCheck(cudaMemset(model->v_memory, 0,"))
    p.arg("num_parameters", "Vp*C", "shard.size")
    p.arg("w_stride", "Vp*C", "tensor.size")
    p.arg("g_stride", "Vp*C", "tensor.size")
    p.arg("s_stride", "Vp*C", "shard.size")
    p.arg("learning_rate", 3e-4,
          f"{t.at('float learning_rate = 3e-4f;')}; the cosine schedule keeps it "
          f"at step 0 ({src('train', 'llmc/schedulers.h').span('float min_lr = scheduler->learning_rate * scheduler->final_learning_rate_frac;', 'lr = min_lr + coeff * (scheduler->learning_rate - min_lr);', after='float get_learning_rate_cosine(')})")
    p.arg("beta1", 0.9, upd)
    p.arg("beta2", 0.95, upd)
    p.arg("beta1_correction", b1c,
          f"{ad.at('float beta1_correction = 1.0f - powf(beta1, t);')} at t = step+1 = 1")
    p.arg("beta2_correction", b2c,
          f"{ad.at('float beta2_correction = 1.0f - powf(beta2, t);')} at t = 1")
    p.arg("eps", 1e-8, upd)
    p.arg("weight_decay", 0.0, f"{t.at('float weight_decay = 0.0f;')} (wte is decayed, by 0)")
    p.arg("grad_scale", 1.0,
          f"{t.span('float grad_clip = 1.0f;', 'float grad_scale = (grad_norm > grad_clip)')}: "
          "1 while the gradient norm is at most 1")
    p.arg("seed", *seed2)

    call = t.at("init_from_master(param_ptr, master_ptr, shard.size, tensor.size, shard.size, num_layers, seed, main_stream);")
    lr = ad.at("init_from_master_kernel<<<dim3(num_blocks, num_slices), block_size, 0, stream>>>")
    p = tr.base(tr.plan("init_from_master_kernel", ("__nv_bfloat16",),
                        launch=f"init_from_master ({lr})",
                        called=f"{call}, when a run resumes from master weights",
                        notes=sizes_note + ["seed is gpt2_update's tensor-0 draw of a "
                                            "fresh run; a resumed run restores its own "
                                            "rng_state."]))
    p.grid("ceil_div(Vp*C, 512), 1",
           f"{ad.span('int block_size = 512; // must match', 'int num_blocks = CEIL_DIV(num_parameters, block_size);')}; "
           "num_slices = 1")
    p.block([512, 1, 1], ad.at("int block_size = 512; // must match"))
    p.arg("params_memory", zero("Vp*C"), "params.wte, tensor 0: overwritten from master")
    p.arg("master_params_memory", *master)
    p.arg("num_parameters", "Vp*C", "shard.size")
    p.arg("w_stride", "Vp*C", "tensor.size")
    p.arg("s_stride", "Vp*C", "shard.size")
    p.arg("seed", *seed2)
