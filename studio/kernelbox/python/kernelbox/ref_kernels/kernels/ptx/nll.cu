extern "C" __global__ void k(
    const float *log_probs, const long *target, float *output,
    unsigned int N, unsigned int C
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    float sum = 0.0f;
    for (unsigned int i = 0; i < N; i++) {
        long t;
        asm volatile("ld.global.b64 %0, [%1];" : "=l"(t) : "l"(target + i));
        float v;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(log_probs + i * C + t));
        asm("sub.rn.f32 %0, %0, %1;" : "+f"(sum) : "f"(v));
    }
    float out;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(sum), "f"((float)N));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output), "f"(out));
}
