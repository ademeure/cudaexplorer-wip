extern "C" __global__ void k(
    const float *a, const float *b, float *out, unsigned int n
) {
    __shared__ float sd[256];
    unsigned int tid = threadIdx.x;
    float v = 0.0f;
    for (unsigned int i = tid * 4; i < n; i += blockDim.x * 4) {
        float a0, a1, a2, a3, b0, b1, b2, b3;
        asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(a0), "=f"(a1), "=f"(a2), "=f"(a3) : "l"(a + i));
        asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(b0), "=f"(b1), "=f"(b2), "=f"(b3) : "l"(b + i));
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(v) : "f"(a0), "f"(b0));
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(v) : "f"(a1), "f"(b1));
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(v) : "f"(a2), "f"(b2));
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(v) : "f"(a3), "f"(b3));
    }
    sd[tid] = v; __syncthreads();
    for (unsigned int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (tid < k) { float u; asm("add.rn.f32 %0, %1, %2;" : "=f"(u) : "f"(sd[tid]), "f"(sd[tid+k])); sd[tid] = u; }
        __syncthreads();
    }
    if (tid == 0) asm volatile("st.global.b32 [%0], %1;" :: "l"(out), "f"(sd[0]));
}
