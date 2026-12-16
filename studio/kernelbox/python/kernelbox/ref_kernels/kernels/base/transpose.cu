extern "C" __global__ void k(
    const float *in0, float *out0, unsigned int rows, unsigned int cols,
    int identity
) {
    unsigned int r = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows && c < cols) {
        if (identity) {
            out0[r * cols + c] = in0[r * cols + c];
        } else {
            out0[c * rows + r] = in0[r * cols + c];
        }
    }
}
