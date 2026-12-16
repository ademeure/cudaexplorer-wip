extern "C" __global__ void k(
    const float *self, const float *src, float *out,
    unsigned int rows, unsigned int cols, unsigned int pos, unsigned int axis
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = rows * cols;
    if (idx >= total) return;
    unsigned int r = idx / cols, c = idx - r * cols;
    if (axis == 0) {
        out[idx] = (r == pos) ? src[c] : self[idx];
    } else {
        out[idx] = (c == pos) ? src[r] : self[idx];
    }
}
