extern "C" __global__ void k(
    const float *input, float *output, unsigned int n, unsigned int cols
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(input + i*cols + i));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + i), "f"(v));
}
