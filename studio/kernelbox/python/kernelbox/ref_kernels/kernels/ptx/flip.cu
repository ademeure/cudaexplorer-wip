extern "C" __global__ void k(
    const float *input, float *output, unsigned int rows, unsigned int cols
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int r = idx / cols, c = idx % cols;
    float x;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(input + idx));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + r*cols + (cols - 1 - c)), "f"(x));
}
