extern "C" __global__ void k(
    const float *input, float *out, unsigned int offset, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(input + offset + i));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(out + i), "f"(v));
}
