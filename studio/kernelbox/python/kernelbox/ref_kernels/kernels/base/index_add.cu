extern "C" __global__ void k(
    const float *self, const long *index, const float *source, float *out,
    unsigned int self_rows, unsigned int cols, unsigned int n_idx,
    float alpha, unsigned int axis
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = self_rows * cols;
    if (idx >= total) return;
    unsigned int row = idx / cols, c = idx % cols;
    float acc = self[idx];
    if (axis == 0) {
        for (unsigned int r = 0; r < n_idx; ++r) {
            if ((unsigned int)index[r] == row) acc += alpha * source[r * cols + c];
        }
    } else {
        for (unsigned int k = 0; k < n_idx; ++k) {
            if ((unsigned int)index[k] == c) acc += alpha * source[row * n_idx + k];
        }
    }
    out[idx] = acc;
}
