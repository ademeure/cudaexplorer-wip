extern "C" __global__ void k(const float *in0, float *out0, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    float x;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(in0 + i));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(out0 + i), "f"(x));
}
