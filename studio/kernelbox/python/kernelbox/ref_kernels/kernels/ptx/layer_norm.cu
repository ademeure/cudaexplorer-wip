extern "C" __global__ void k(
    const float *input, const float *weight, const float *bias,
    float *output, unsigned int rows, unsigned int cols, float eps,
    int has_w, int has_b
) {
    __shared__ float s_sum[256], s_sq[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    const float *ri = input + row * cols;
    float *ro = output + row * cols;
    float ls = 0.0f, lsq = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float v;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(ri + j));
        asm("add.rn.f32 %0, %0, %1;" : "+f"(ls) : "f"(v));
        asm("fma.rn.f32 %0, %1, %1, %0;" : "+f"(lsq) : "f"(v));
    }
    s_sum[tid] = ls; s_sq[tid] = lsq; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            float u1, u2;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(u1) : "f"(s_sum[tid]), "f"(s_sum[tid+s]));
            asm("add.rn.f32 %0, %1, %2;" : "=f"(u2) : "f"(s_sq[tid]),  "f"(s_sq[tid+s]));
            s_sum[tid] = u1; s_sq[tid] = u2;
        }
        __syncthreads();
    }
    float inv_cols;
    asm("div.rn.f32 %0, 0f3F800000, %1;" : "=f"(inv_cols) : "f"((float)cols));
    float mean, m2, var_, vpe, rstd;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(mean) : "f"(s_sum[0]), "f"(inv_cols));
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(m2)   : "f"(mean), "f"(mean));
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(var_) : "f"(s_sq[0]), "f"(inv_cols));
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(var_) : "f"(var_), "f"(m2));
    asm("add.rn.f32 %0, %1, %2;" : "=f"(vpe)  : "f"(var_), "f"(eps));
    rstd = rsqrtf(vpe);
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float x, d, dn, dnw, r;
        float w = 1.0f, b = 0.0f;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(ri + j));
        if (has_w) asm volatile("ld.global.b32 %0, [%1];" : "=f"(w) : "l"(weight + j));
        if (has_b) asm volatile("ld.global.b32 %0, [%1];" : "=f"(b) : "l"(bias + j));
        asm("sub.rn.f32 %0, %1, %2;" : "=f"(d)   : "f"(x), "f"(mean));
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(dn)  : "f"(d), "f"(rstd));
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(dnw) : "f"(dn), "f"(w));
        asm("add.rn.f32 %0, %1, %2;" : "=f"(r)   : "f"(dnw), "f"(b));
        asm volatile("st.global.b32 [%0], %1;" :: "l"(ro + j), "f"(r));
    }
}
