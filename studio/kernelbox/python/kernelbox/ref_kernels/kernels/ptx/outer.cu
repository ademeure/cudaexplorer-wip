extern "C" __global__ void k(
    const float *a, const float *b, float *out, unsigned int M, unsigned int N
) {
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;  // legal dims need no alignment
    float x, y, r;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(a + row));
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(y) : "l"(b + col));
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(x), "f"(y));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(out + row*N + col), "f"(r));
}
