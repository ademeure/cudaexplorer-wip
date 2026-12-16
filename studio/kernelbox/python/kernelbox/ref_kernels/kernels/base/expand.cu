extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int in_rows, unsigned int in_cols, unsigned int out_rows, unsigned int out_cols
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= out_rows * out_cols) return;
    unsigned int r = idx / out_cols, c = idx % out_cols;
    output[idx] = input[(in_rows == 1 ? 0 : r) * in_cols + (in_cols == 1 ? 0 : c)];
}
