extern "C" __global__ void k(
    const float *in0, float *out0, unsigned int rows, unsigned int cols
) {
    unsigned int r = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    float x;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(in0 + r*cols + c));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(out0 + c*rows + r), "f"(x));
}
