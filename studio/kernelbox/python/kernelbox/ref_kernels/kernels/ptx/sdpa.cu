extern "C" __global__ void k(
    const float *Q, const float *K, const float *V, float *output,
    unsigned int B, unsigned int H, unsigned int S, unsigned int D
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = B * H * S * D;
    unsigned int d = idx % D, s = (idx / D) % S;
    unsigned int h = (idx / (D * S)) % H, b = idx / (D * S * H);
    float scale = rsqrtf((float)D);
    float max_qk;
    asm("mov.b32 %0, 0xff800000;" : "=f"(max_qk));
    for (unsigned int j = 0; j < S; j++) {
        float qk = 0.0f;
        for (unsigned int kk = 0; kk < D; kk++) {
            float q_, k_;
            asm volatile("ld.global.b32 %0, [%1];" : "=f"(q_) : "l"(Q + b*H*S*D + h*S*D + s*D + kk));
            asm volatile("ld.global.b32 %0, [%1];" : "=f"(k_) : "l"(K + b*H*S*D + h*S*D + j*D + kk));
            asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(qk) : "f"(q_), "f"(k_));
        }
        asm("mul.rn.f32 %0, %0, %1;" : "+f"(qk) : "f"(scale));
        asm("max.f32 %0, %0, %1;" : "+f"(max_qk) : "f"(qk));
    }
    float sum_exp = 0.0f, weighted_v = 0.0f;
    for (unsigned int j = 0; j < S; j++) {
        float qk = 0.0f;
        for (unsigned int kk = 0; kk < D; kk++) {
            float q_, k_;
            asm volatile("ld.global.b32 %0, [%1];" : "=f"(q_) : "l"(Q + b*H*S*D + h*S*D + s*D + kk));
            asm volatile("ld.global.b32 %0, [%1];" : "=f"(k_) : "l"(K + b*H*S*D + h*S*D + j*D + kk));
            asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(qk) : "f"(q_), "f"(k_));
        }
        asm("mul.rn.f32 %0, %0, %1;" : "+f"(qk) : "f"(scale));
        float dd;
        asm("sub.rn.f32 %0, %1, %2;" : "=f"(dd) : "f"(qk), "f"(max_qk));
        float w = expf(dd);
        asm("add.rn.f32 %0, %0, %1;" : "+f"(sum_exp) : "f"(w));
        float vj;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(vj) : "l"(V + b*H*S*D + h*S*D + j*D + d));
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(weighted_v) : "f"(w), "f"(vj));
    }
    float out;
    if (sum_exp == 0.0f) { out = 0.0f; }
    else { asm("div.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(weighted_v), "f"(sum_exp)); }
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + idx), "f"(out));
}
