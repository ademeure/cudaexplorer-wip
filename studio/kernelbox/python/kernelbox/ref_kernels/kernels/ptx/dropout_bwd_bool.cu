extern "C" __global__ void k(
    const float *grad_output, const bool *mask, float *grad_input, float scale, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x, t, rv, m = mask[i] ? 1.0f : 0.0f;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(grad_output + i));
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(t) : "f"(x), "f"(m));
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(rv) : "f"(t), "f"(scale));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(grad_input + i), "f"(rv));
}
