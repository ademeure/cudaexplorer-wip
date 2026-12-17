extern "C" __global__ void k(
    const float *x, float *out,
    unsigned int rows, unsigned int cols,
    unsigned int i0, unsigned int i1, unsigned int i2,
    unsigned int j0, unsigned int j1, unsigned int j2,
    unsigned int pattern
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = pattern == 0u ? 3u * cols : (pattern == 1u ? rows * 3u : 3u);
    if (idx >= total) return;
    if (pattern == 0u) {
        unsigned int r = idx / cols, c = idx - r * cols;
        unsigned int src = (r == 0u) ? i0 : ((r == 1u) ? i1 : i2);
        out[idx] = x[src * cols + c];
    } else if (pattern == 1u) {
        unsigned int r = idx / 3u, k = idx - r * 3u;
        unsigned int src = (k == 0u) ? j0 : ((k == 1u) ? j1 : j2);
        out[idx] = x[r * cols + src];
    } else {
        unsigned int r = (idx == 0u) ? i0 : ((idx == 1u) ? i1 : i2);
        unsigned int c = (idx == 0u) ? j0 : ((idx == 1u) ? j1 : j2);
        out[idx] = x[r * cols + c];
    }
}
