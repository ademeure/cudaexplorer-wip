extern "C" __global__ void k(const float *in0, float *out0, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v;
    asm("mov.b32 %0, 0f4048F5C3;" : "=f"(v));  // 3.14f
    asm volatile("st.global.b32 [%0], %1;" :: "l"(out0 + i), "f"(v));
}
