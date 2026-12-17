extern "C" __global__ void k(
    const float *input, const long *index, float *output,
    unsigned int n_idx, unsigned int cols
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int r = idx / cols, c = idx % cols;
    long row;
    asm volatile("ld.global.b64 %0, [%1];" : "=l"(row) : "l"(index + r));
    float v;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(input + row * cols + c));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + idx), "f"(v));
}
