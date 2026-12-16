extern "C" __global__ void k(
    const float *self, const long *index, const float *src, float *out,
    unsigned int rows, unsigned int self_cols, unsigned int src_extent,
    unsigned int total, unsigned int axis, unsigned int source_mode,
    float scalar_value, unsigned int reduce_enabled, unsigned int reduce_mode
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned int r = idx / self_cols, col = idx % self_cols;
    float v = self[idx];
    if (axis == 1) {
        for (unsigned int c = 0; c < src_extent; ++c) {
            unsigned int src_idx = r * src_extent + c;
            if ((unsigned int)index[src_idx] == col) {
                float incoming = source_mode ? scalar_value : src[src_idx];
                if (reduce_enabled) {
                    if (reduce_mode == 1u) v *= incoming;
                    else v += incoming;
                } else {
                    v = incoming;
                }
            }
        }
    } else {
        for (unsigned int rr = 0; rr < src_extent; ++rr) {
            unsigned int src_idx = rr * self_cols + col;
            if ((unsigned int)index[src_idx] == r) {
                float incoming = source_mode ? scalar_value : src[src_idx];
                if (reduce_enabled) {
                    if (reduce_mode == 1u) v *= incoming;
                    else v += incoming;
                } else {
                    v = incoming;
                }
            }
        }
    }
    out[idx] = v;
}
