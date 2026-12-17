extern "C" __global__ void k(
    const float *input, const bool *mask, float *out, float value, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x, rv;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(input + i));
    rv = mask[i] ? value : x;
    asm volatile("st.global.b32 [%0], %1;" :: "l"(out + i), "f"(rv));
}
