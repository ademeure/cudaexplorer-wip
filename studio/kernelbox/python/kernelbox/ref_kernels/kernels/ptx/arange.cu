extern "C" __global__ void k(float *out0, float start, float step, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    float idx_f = (float)i;
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(idx_f), "f"(step), "f"(start));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(out0 + i), "f"(r));
}
