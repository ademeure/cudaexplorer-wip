extern "C" __global__ void k(
    const float *a, const float *b, float *out, unsigned int L
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    float va, vb;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(va) : "l"(a + i));
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(vb) : "l"(b + i));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(out + i), "f"(va));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(out + L + i), "f"(vb));
}
