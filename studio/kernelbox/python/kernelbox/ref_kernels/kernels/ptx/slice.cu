extern "C" __global__ void k(
    const float *input, float *output, unsigned int cols, unsigned int start, unsigned int out_rows
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int r = idx / cols, c = idx % cols;
    float v;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(input + (start + r)*cols + c));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + idx), "f"(v));
}
