extern "C" __global__ void k(
    const float *a, const float *b, float *out, unsigned int n
) {
    __shared__ float sdata[256];
    unsigned int tid = threadIdx.x;
    float v = 0.0f;
    for (unsigned int i = tid; i < n; i += blockDim.x) {
        float x, y;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(a + i));
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(y) : "l"(b + i));
        asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(v) : "f"(x), "f"(y));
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
    if (tid == 0) asm volatile("st.global.b32 [%0], %1;" :: "l"(out), "f"(sdata[0]));
}
