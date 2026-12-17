extern "C" __global__ void k(
    const float *self, const float *src, float *out,
    unsigned int rows, unsigned int cols, unsigned int start, unsigned int end,
    unsigned int length, unsigned int step, unsigned int axis
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = rows * cols;
    if (idx >= total) return;
    unsigned int r = idx / cols, c = idx - r * cols;
    if (axis == 0) {
        bool inside = (r >= start && r < end && ((r - start) % step) == 0);
        unsigned int src_r = (r - start) / step;
        out[idx] = inside ? src[src_r * cols + c] : self[idx];
    } else {
        bool inside = (c >= start && c < end && ((c - start) % step) == 0);
        unsigned int src_c = (c - start) / step;
        out[idx] = inside ? src[r * length + src_c] : self[idx];
    }
}
