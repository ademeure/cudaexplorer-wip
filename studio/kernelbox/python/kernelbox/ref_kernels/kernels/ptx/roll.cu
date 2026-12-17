extern "C" __global__ void k(
    const float *input, float *output, unsigned int n, int shift
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    int src = ((int)i - shift % (int)n + (int)n) % (int)n;
    float v;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(input + src));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + i), "f"(v));
}
