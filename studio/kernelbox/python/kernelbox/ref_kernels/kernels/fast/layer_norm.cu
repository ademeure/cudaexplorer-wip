
extern "C" __global__ void k(
    const float *input, const float *weight, const float *bias,
    float *output, unsigned int rows, unsigned int cols, float eps,
    int has_w, int has_b
) {
    // Register-resident layer_norm: load input row into per-thread regs,
    // compute (sum, sumsq) via warp+block reduce, then normalize in-place
    // and store. Input row read once, weight/bias streamed (cached in L2
    // since size ≤ 128 KB for cols ≤ 16384), output written once. Total
    // DRAM traffic: 1R(input) + 1W(output) ≈ 2 passes.
    __shared__ float s_sum[32], s_sq[32];
    unsigned int row = blockIdx.x, tid = threadIdx.x, bdim = blockDim.x;
    if (row >= rows) return;
    const float *ri = input + row * cols;
    float *ro = output + row * cols;

    int cpt = (cols + bdim - 1) / bdim;  // ceil: cols need not divide bdim
    float reg[MAX_ELEMS];

    float ls = 0.0f, lsq = 0.0f;
    #pragma unroll MAX_ELEMS
    for (int k = 0; k < MAX_ELEMS; k++) {
        if (k < cpt && k * bdim + tid < cols) {
            float x = ri[k * bdim + tid];
            reg[k] = x;
            asm("add.rn.f32 %0, %0, %1;" : "+f"(ls)  : "f"(x));
            asm("fma.rn.f32 %0, %1, %1, %0;" : "+f"(lsq) : "f"(x));
        }
    }

    // Combined block reduce over (sum, sumsq).
    unsigned int lane = tid & 31, warp = tid >> 5, nw = bdim >> 5;
    WARP_RED_SUM(ls);
    WARP_RED_SUM(lsq);
    if (nw > 1) {
        if (lane == 0) { s_sum[warp] = ls; s_sq[warp] = lsq; }
        __syncthreads();
        if (warp == 0) {
            float v1 = (lane < nw) ? s_sum[lane] : 0.0f;
            float v2 = (lane < nw) ? s_sq[lane]  : 0.0f;
            WARP_RED_SUM(v1);
            WARP_RED_SUM(v2);
            if (lane == 0) { s_sum[0] = v1; s_sq[0] = v2; }
        }
        __syncthreads();
        ls  = s_sum[0];
        lsq = s_sq[0];
    }

    float inv_cols, mean, m2, var_, vpe, rstd;
    asm("rcp.approx.f32 %0, %1;" : "=f"(inv_cols) : "f"((float)cols));
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(mean) : "f"(ls),  "f"(inv_cols));
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(m2)   : "f"(mean),"f"(mean));
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(var_) : "f"(lsq), "f"(inv_cols));
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(var_) : "f"(var_),"f"(m2));
    asm("add.rn.f32 %0, %1, %2;" : "=f"(vpe)  : "f"(var_),"f"(eps));
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(rstd) : "f"(vpe));

    #pragma unroll MAX_ELEMS
    for (int k = 0; k < MAX_ELEMS; k++) {
        if (k < cpt && k * bdim + tid < cols) {
            unsigned int idx = k * bdim + tid;
            float w = has_w ? weight[idx] : 1.0f, b = has_b ? bias[idx] : 0.0f;
            float d, y;
            asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(reg[k]), "f"(mean));
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(d), "f"(rstd));
            asm("mul.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(d), "f"(w));
            asm("add.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(d), "f"(b));
            ro[idx] = y;
        }
    }
}
