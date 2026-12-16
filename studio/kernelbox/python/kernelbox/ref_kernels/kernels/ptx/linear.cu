extern "C" __global__ void k(
    const float *x, const float *w, const float *bias, float *out,
    unsigned int M, unsigned int K, unsigned int N, int has_bias
) {
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;  // legal dims need no alignment
    float sum = 0.0f;
    if (has_bias) asm volatile("ld.global.b32 %0, [%1];" : "=f"(sum) : "l"(bias + col));
    for (unsigned int k = 0; k < K; k++) {
        float a, b;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(a) : "l"(x + row*K + k));
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(b) : "l"(w + col*K + k));
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(sum) : "f"(a), "f"(b));
    }
    asm volatile("st.global.b32 [%0], %1;" :: "l"(out + row*N + col), "f"(sum));
}
