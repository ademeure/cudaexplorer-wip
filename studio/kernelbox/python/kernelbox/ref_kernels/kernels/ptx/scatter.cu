extern "C" __global__ void k(
    const float *self, const long *index, const float *src, float *out,
    unsigned int rows, unsigned int self_cols, unsigned int src_cols, unsigned int total
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        float v;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(self + idx));
        asm volatile("st.global.b32 [%0], %1;" :: "l"(out + idx), "f"(v));
    }
    if (idx < rows * src_cols) {
        unsigned int r = idx / src_cols, c = idx % src_cols;
        long col;
        asm volatile("ld.global.b64 %0, [%1];" : "=l"(col) : "l"(index + idx));
        float v;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(src + idx));
        asm volatile("st.global.b32 [%0], %1;" :: "l"(out + r * self_cols + col), "f"(v));
    }
}
