extern "C" __global__ void k(
    const float *input, const long *index, float *output,
    unsigned int rows, unsigned int in_cols, unsigned int out_cols,
    unsigned int axis
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * out_cols) return;
    unsigned int r = idx / out_cols, c = idx % out_cols;
    long src = index[idx];
    output[idx] = axis == 1 ? input[r * in_cols + src] : input[src * in_cols + c];
}
