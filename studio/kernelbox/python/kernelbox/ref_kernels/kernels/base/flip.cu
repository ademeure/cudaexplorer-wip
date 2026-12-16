extern "C" __global__ void k(
    const float *input, float *output, unsigned int rows, unsigned int cols,
    unsigned int flip_rows, unsigned int flip_cols
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    unsigned int r = idx / cols, c = idx % cols;
    unsigned int out_r = flip_rows ? (rows - 1 - r) : r;
    unsigned int out_c = flip_cols ? (cols - 1 - c) : c;
    output[out_r * cols + out_c] = input[idx];
}
