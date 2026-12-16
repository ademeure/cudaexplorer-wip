extern "C" __global__ void k(
    const float *grad_out, float *grad_in,
    unsigned int total_in, unsigned int total_out,
    unsigned int cols, unsigned int start
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_in) {
        unsigned int row = idx / cols, c = idx % cols;
        unsigned int rel = row - start;
        unsigned int src = rel * cols + c;
        float v;
        if (row >= start && src < total_out) {
            asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(grad_out + src));
        } else {
            v = 0.0f;
        }
        asm volatile("st.global.b32 [%0], %1;" :: "l"(grad_in + idx), "f"(v));
    }
}
