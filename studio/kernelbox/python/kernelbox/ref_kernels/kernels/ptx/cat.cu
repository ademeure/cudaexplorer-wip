extern "C" __global__ void k(
    const float *a, const float *b, float *out,
    unsigned int a_rows, unsigned int b_rows, unsigned int cols
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = (a_rows + b_rows) * cols;
    unsigned int r = idx / cols, c = idx % cols;
    float v;
    if (r < a_rows) asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(a + r*cols + c));
    else asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(b + (r-a_rows)*cols + c));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(out + idx), "f"(v));
}
