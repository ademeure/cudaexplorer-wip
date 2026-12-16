extern "C" __global__ void k(
    const float *A, const float *x, float *y, unsigned int M, unsigned int K
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;  // legal M needs no alignment; A-row reads/y writes must not spill
    float sum = 0.0f;
    for (unsigned int k = 0; k < K; k++) {
        float ar, xr;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(ar) : "l"(A + row*K + k));
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(xr) : "l"(x + k));
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(sum) : "f"(ar), "f"(xr));
    }
    asm volatile("st.global.b32 [%0], %1;" :: "l"(y + row), "f"(sum));
}
