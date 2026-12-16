extern "C" __global__ void k(
    const float *input, const float *target, float *output, unsigned int n
) {
    __shared__ float sdata[256];
    unsigned int tid = threadIdx.x;
    float v = 0.0f;
    for (unsigned int i = tid; i < n; i += blockDim.x) {
        float a, b, d;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(a) : "l"(input + i));
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(b) : "l"(target + i));
        asm("sub.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
        asm("fma.rn.f32 %0, %1, %1, %0;" : "+f"(v) : "f"(d));
    }
    sdata[tid] = v; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            float u;
            asm("add.rn.f32 %0, %1, %2;" : "=f"(u) : "f"(sdata[tid]), "f"(sdata[tid+s]));
            sdata[tid] = u;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float r;
        asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(sdata[0]), "f"((float)n));
        asm volatile("st.global.b32 [%0], %1;" :: "l"(output), "f"(r));
    }
}
