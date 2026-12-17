extern "C" __global__ void k(
    const float *Q, const float *K, const float *V, float *output,
    unsigned int B, unsigned int H, unsigned int S, unsigned int D
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = B * H * S * D;
    if (idx >= total) return;
    unsigned int d = idx % D, s = (idx / D) % S;
    unsigned int h = (idx / (D * S)) % H, b = idx / (D * S * H);
    float scale;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(scale) : "f"((float)D));
    const float *Qrow = Q + b*H*S*D + h*S*D + s*D;
    const float *Kbase = K + b*H*S*D + h*S*D;
    const float *Vbase = V + b*H*S*D + h*S*D;
    // Phase 1: row max over j in [0,S) — non-NaN-prop max.f32
    float max_qk;
    asm("mov.b32 %0, 0xff800000;" : "=f"(max_qk));
    for (unsigned int j = 0; j < S; j++) {
        const float *Krow = Kbase + j*D;
        float qk = 0.0f;
        for (unsigned int kk = 0; kk < D; kk += 4) {
            float q0, q1, q2, q3, k0, k1, k2, k3;
            asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(q0), "=f"(q1), "=f"(q2), "=f"(q3) : "l"(Qrow + kk));
            asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(k0), "=f"(k1), "=f"(k2), "=f"(k3) : "l"(Krow + kk));
            asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(qk) : "f"(q0), "f"(k0));
            asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(qk) : "f"(q1), "f"(k1));
            asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(qk) : "f"(q2), "f"(k2));
            asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(qk) : "f"(q3), "f"(k3));
        }
        asm("mul.rn.f32 %0, %0, %1;" : "+f"(qk) : "f"(scale));
        asm("max.f32 %0, %0, %1;" : "+f"(max_qk) : "f"(qk));
    }
    // Phase 2: softmax weighted sum, again with vec-loaded K and same loop.
    float sum_exp = 0.0f, weighted_v = 0.0f;
    for (unsigned int j = 0; j < S; j++) {
        const float *Krow = Kbase + j*D;
        float qk = 0.0f;
        for (unsigned int kk = 0; kk < D; kk += 4) {
            float q0, q1, q2, q3, k0, k1, k2, k3;
            asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(q0), "=f"(q1), "=f"(q2), "=f"(q3) : "l"(Qrow + kk));
            asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(k0), "=f"(k1), "=f"(k2), "=f"(k3) : "l"(Krow + kk));
            asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(qk) : "f"(q0), "f"(k0));
            asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(qk) : "f"(q1), "f"(k1));
            asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(qk) : "f"(q2), "f"(k2));
            asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(qk) : "f"(q3), "f"(k3));
        }
        asm("mul.rn.f32 %0, %0, %1;" : "+f"(qk) : "f"(scale));
        float dd, w;
        asm("sub.rn.f32 %0, %1, %2;" : "=f"(dd) : "f"(qk), "f"(max_qk));
        asm("mul.f32 %0, %0, 0f3FB8AA3B;" : "+f"(dd));
        asm("ex2.approx.f32 %0, %1;" : "=f"(w) : "f"(dd));
        asm("add.rn.f32 %0, %0, %1;" : "+f"(sum_exp) : "f"(w));
        float vj;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(vj) : "l"(Vbase + j*D + d));
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(weighted_v) : "f"(w), "f"(vj));
    }
    float out;
    if (sum_exp == 0.0f) { out = 0.0f; }
    else { asm("div.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(weighted_v), "f"(sum_exp)); }
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + idx), "f"(out));
}
