extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int in_rows, unsigned int in_cols, unsigned int out_rows, unsigned int out_cols
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int r = idx / out_cols, c = idx % out_cols;
    unsigned int ir = (in_rows == 1 ? 0 : r);
    unsigned int ic = (in_cols == 1 ? 0 : c);
    float v;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(input + ir*in_cols + ic));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + idx), "f"(v));
}
