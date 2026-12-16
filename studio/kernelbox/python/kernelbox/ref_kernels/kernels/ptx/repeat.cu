extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int R, unsigned int C, unsigned int rr, unsigned int rc
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int out_rows = R * rr, out_cols = C * rc;
    unsigned int r = idx / out_cols, c = idx % out_cols;
    float v;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(input + (r % R)*C + (c % C)));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + idx), "f"(v));
}
