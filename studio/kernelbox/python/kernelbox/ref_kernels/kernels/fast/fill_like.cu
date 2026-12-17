extern "C" __global__ void k(const float *in0, float *out0, float value, unsigned int n) {
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= n) return;
    asm volatile("st.global.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(out0 + i), "f"(value), "f"(value), "f"(value), "f"(value));
}
