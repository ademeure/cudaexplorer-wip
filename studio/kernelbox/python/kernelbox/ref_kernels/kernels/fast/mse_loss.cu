extern "C" __global__ void k(
    const float *input, const float *target, float *output, unsigned int n
) {
    __shared__ float sd[256];
    unsigned int tid = threadIdx.x;
    float v = 0.0f;
    for (unsigned int i = tid * 4; i < n; i += blockDim.x * 4) {
        float a0, a1, a2, a3, b0, b1, b2, b3;
        asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(a0), "=f"(a1), "=f"(a2), "=f"(a3) : "l"(input + i));
        asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(b0), "=f"(b1), "=f"(b2), "=f"(b3) : "l"(target + i));
        float d;
        asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a0), "f"(b0));
        asm("fma.rn.f32 %0, %1, %1, %0;" : "+f"(v) : "f"(d));
        asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a1), "f"(b1));
        asm("fma.rn.f32 %0, %1, %1, %0;" : "+f"(v) : "f"(d));
        asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a2), "f"(b2));
        asm("fma.rn.f32 %0, %1, %1, %0;" : "+f"(v) : "f"(d));
        asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a3), "f"(b3));
        asm("fma.rn.f32 %0, %1, %1, %0;" : "+f"(v) : "f"(d));
    }
    sd[tid] = v; __syncthreads();
    for (unsigned int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (tid < k) { float u; asm("add.rn.f32 %0, %1, %2;" : "=f"(u) : "f"(sd[tid]), "f"(sd[tid+k])); sd[tid] = u; }
        __syncthreads();
    }
    if (tid == 0) {
        float r, inv_n;
        asm("rcp.approx.f32 %0, %1;" : "=f"(inv_n) : "f"((float)n));
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(sd[0]), "f"(inv_n));
        asm volatile("st.global.b32 [%0], %1;" :: "l"(output), "f"(r));
    }
}
