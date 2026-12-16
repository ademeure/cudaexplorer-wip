extern "C" __global__ void k(
    const float *A, const float *x, float *y, unsigned int M, unsigned int K
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    const float *Arow = A + row * K;
    float sum = 0.0f;
    for (unsigned int k = 0; k < K; k += 4) {
        float a0, a1, a2, a3, x0, x1, x2, x3;
        asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(a0), "=f"(a1), "=f"(a2), "=f"(a3) : "l"(Arow + k));
        asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(x0), "=f"(x1), "=f"(x2), "=f"(x3) : "l"(x + k));
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(sum) : "f"(a0), "f"(x0));
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(sum) : "f"(a1), "f"(x1));
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(sum) : "f"(a2), "f"(x2));
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(sum) : "f"(a3), "f"(x3));
    }
    asm volatile("st.global.b32 [%0], %1;" :: "l"(y + row), "f"(sum));
}
