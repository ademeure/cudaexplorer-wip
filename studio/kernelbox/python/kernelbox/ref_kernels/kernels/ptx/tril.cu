extern "C" __global__ void k(
    const float *input, float *output, unsigned int rows, unsigned int cols, int diagonal
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int r = idx / cols, c = idx % cols;
    float x;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(input + idx));
    float v = ((int)c <= (int)r + diagonal) ? x : 0.0f;
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + idx), "f"(v));
}
