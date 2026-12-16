extern "C" __global__ void k(float *out0, float value, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    asm volatile("st.global.b32 [%0], %1;" :: "l"(out0 + i), "f"(value));
}
