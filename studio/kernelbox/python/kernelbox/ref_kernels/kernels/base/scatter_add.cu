extern "C" __global__ void k(
    const float *self, const long *index, const float *src, float *out,
    unsigned int rows, unsigned int self_cols, unsigned int src_extent,
    unsigned int total, unsigned int axis, unsigned int reduce_mode,
    unsigned int include_self
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned int r = idx / self_cols, col = idx % self_cols;
    float acc;
    if (include_self) acc = self[idx];
    else if (reduce_mode == 1u) acc = 1.0f;
    else if (reduce_mode == 3u) acc = __int_as_float(0xff800000);
    else if (reduce_mode == 4u) acc = __int_as_float(0x7f800000);
    else acc = 0.0f;
    unsigned int count = include_self ? 1u : 0u;
    bool hit = false;
    if (axis == 1) {
        for (unsigned int c = 0; c < src_extent; ++c) {
            unsigned int src_idx = r * src_extent + c;
            if ((unsigned int)index[src_idx] == col) {
                float v = src[src_idx];
                hit = true;
                if (reduce_mode == 1u) acc *= v;
                else if (reduce_mode == 3u) {
                    if (v != v) acc = v;
                    else if (!(acc != acc) && v > acc) acc = v;
                } else if (reduce_mode == 4u) {
                    if (v != v) acc = v;
                    else if (!(acc != acc) && v < acc) acc = v;
                }
                else { acc += v; count++; }
            }
        }
    } else {
        for (unsigned int rr = 0; rr < src_extent; ++rr) {
            unsigned int src_idx = rr * self_cols + col;
            if ((unsigned int)index[src_idx] == r) {
                float v = src[src_idx];
                hit = true;
                if (reduce_mode == 1u) acc *= v;
                else if (reduce_mode == 3u) {
                    if (v != v) acc = v;
                    else if (!(acc != acc) && v > acc) acc = v;
                } else if (reduce_mode == 4u) {
                    if (v != v) acc = v;
                    else if (!(acc != acc) && v < acc) acc = v;
                }
                else { acc += v; count++; }
            }
        }
    }
    if (!include_self && !hit) acc = self[idx];
    else if (reduce_mode == 2u) acc /= (float)count;
    out[idx] = acc;
}
