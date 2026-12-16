extern "C" __global__ void k(float *out0, unsigned int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (idx / n == idx % n) ? 1.0f : 0.0f;
    asm volatile("st.global.b32 [%0], %1;" :: "l"(out0 + idx), "f"(v));
}
