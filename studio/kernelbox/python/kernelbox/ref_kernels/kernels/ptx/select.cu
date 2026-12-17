extern "C" __global__ void k(
    const float *input, float *output, unsigned int cols, unsigned int index
) {
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    float v;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(input + index * cols + c));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + c), "f"(v));
}
