extern "C" __global__ void k(
    const float *grad_out, float *grad_in,
    unsigned int total_in, unsigned int cols, unsigned int index
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_in) {
        float zero = 0.0f;
        asm volatile("st.global.b32 [%0], %1;" :: "l"(grad_in + idx), "f"(zero));
    }
    __syncthreads();
    if (idx < cols) {
        float v;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(grad_out + idx));
        asm volatile("st.global.b32 [%0], %1;" :: "l"(grad_in + index * cols + idx), "f"(v));
    }
}
