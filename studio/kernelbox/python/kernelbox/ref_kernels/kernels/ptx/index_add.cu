extern "C" __global__ void k(
    const float *self, const long *index, const float *source, float *out,
    unsigned int self_rows, unsigned int cols, unsigned int n_idx
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = self_rows * cols;
    if (idx < total) {
        float v;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(self + idx));
        asm volatile("st.global.b32 [%0], %1;" :: "l"(out + idx), "f"(v));
    }
    if (idx < n_idx * cols) {
        unsigned int r = idx / cols, c = idx % cols;
        long row;
        asm volatile("ld.global.b64 %0, [%1];" : "=l"(row) : "l"(index + r));
        float v;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(source + idx));
        float discard;
        asm volatile("atom.global.add.f32 %0, [%1], %2;"
            : "=f"(discard) : "l"(out + row * cols + c), "f"(v));
    }
}
