extern "C" __global__ void k(
    float *out0, unsigned int rows, unsigned int cols
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * cols) return;
    unsigned int row = idx / cols;
    unsigned int col = idx - row * cols;
    out0[idx] = (row == col) ? 1.0f : 0.0f;
}
