extern "C" __global__ void k(
    const float *input, const bool *mask, float *output, bool *mask_out,
    float scale, unsigned int train, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x, rv;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(input + i));
    if (train == 0u) {
        rv = x;
        mask_out[i] = true;
    } else {
        bool keep = mask[i];
        float m = keep ? 1.0f : 0.0f;
        float t;
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(t) : "f"(x), "f"(m));
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(rv) : "f"(t), "f"(scale));
        mask_out[i] = keep;
    }
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + i), "f"(rv));
}
