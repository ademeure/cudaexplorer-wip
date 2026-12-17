extern "C" __global__ void k(
    const float *input, const long *index, float *output,
    unsigned int rows, unsigned int in_cols, unsigned int out_cols
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int r = idx / out_cols, c = idx % out_cols;
    long col;
    asm volatile("ld.global.b64 %0, [%1];" : "=l"(col) : "l"(index + r * out_cols + c));
    float v;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(input + r * in_cols + col));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + idx), "f"(v));
}
