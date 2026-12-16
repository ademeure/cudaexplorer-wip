extern "C" __global__ void k(
    const float *x, float *out, unsigned int N, unsigned int D
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int num_pairs = N * (N - 1) / 2;
    unsigned int i = 0, remaining = idx;
    for (i = 0; i < N; i++) {
        unsigned int row_size = N - 1 - i;
        if (remaining < row_size) break;
        remaining -= row_size;
    }
    unsigned int j = i + 1 + remaining;
    float sum = 0.0f;
    for (unsigned int d = 0; d < D; d++) {
        float a, b, diff;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(a) : "l"(x + i*D + d));
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(b) : "l"(x + j*D + d));
        asm("sub.rn.f32 %0, %1, %2;" : "=f"(diff) : "f"(a), "f"(b));
        asm("fma.rn.f32 %0, %1, %1, %0;" : "+f"(sum) : "f"(diff));
    }
    float r;
    asm("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(sum));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(out + idx), "f"(r));
}
