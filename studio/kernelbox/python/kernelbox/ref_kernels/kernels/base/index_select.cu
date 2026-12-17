extern "C" __global__ void k(
    const float *input, const long *index, float *output,
    unsigned int rows, unsigned int cols, unsigned int n_idx, unsigned int axis
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = axis == 0 ? n_idx * cols : rows * n_idx;
    if (idx >= total) return;
    if (axis == 0) {
        unsigned int r = idx / cols, c = idx % cols;
        output[idx] = input[index[r] * cols + c];
    } else {
        unsigned int r = idx / n_idx, k = idx % n_idx;
        output[idx] = input[r * cols + index[k]];
    }
}
