extern "C" __global__ void k(
    const float *input, const float *weight, const float *bias,
    const float *mean, const float *var, float *output,
    unsigned int N, unsigned int C, unsigned int HW, float eps
) {
    unsigned int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx >= N * C * HW) return;
    // HW is a multiple of 32 from Tier 1 alignment → all 4 of our elements
    // sit inside the same channel.
    unsigned int c = (idx / HW) % C;
    // Load per-channel stats once, share across the 4 elements.
    float m, v, w, b;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(m) : "l"(mean + c));
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(var + c));
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(w) : "l"(weight + c));
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(b) : "l"(bias + c));
    // f64 reciprocal sqrt for precision (matches Tier 1)
    double vd = (double)v + (double)eps;
    double rstd;
    asm("rsqrt.approx.f64 %0, %1;" : "=d"(rstd) : "d"(vd));
    float x0, x1, x2, x3;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(x0), "=f"(x1), "=f"(x2), "=f"(x3) : "l"(input + idx));
    float r0, r1, r2, r3;
    #define BN_ONE(xn, rn) do {         double normed = ((double)xn - (double)m) * rstd;         double out = normed * (double)w + (double)b;         rn = (float)out;     } while(0)
    BN_ONE(x0, r0);
    BN_ONE(x1, r1);
    BN_ONE(x2, r2);
    BN_ONE(x3, r3);
    #undef BN_ONE
    asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(output + idx), "f"(r0), "f"(r1), "f"(r2), "f"(r3));
}
