extern "C" __global__ void k(
    const float *x, const float *values, float *out,
    unsigned int rows, unsigned int cols, unsigned int i0, unsigned int i1, unsigned int i2,
    unsigned int j0, unsigned int j1, unsigned int j2,
    unsigned int pattern, unsigned int value_mode, int accumulate
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = rows * cols;
    if (idx >= total) return;
    unsigned int r = idx / cols, c = idx - r * cols;
    float replacement = 0.0f;
    bool hit = false;
    if (pattern == 0u) {
        unsigned int slot = 3u;
        if (r == i0) slot = 0u;
        else if (r == i1) slot = 1u;
        else if (r == i2) slot = 2u;
        if (slot < 3u) {
            unsigned int vi =
                value_mode == 1u ? c :
                value_mode == 2u ? slot :
                value_mode == 3u ? 0u :
                slot * cols + c;
            replacement = values[vi];
            hit = true;
        }
    } else if (pattern == 1u) {
        unsigned int slot = 3u;
        if (c == j0) slot = 0u;
        else if (c == j1) slot = 1u;
        else if (c == j2) slot = 2u;
        if (slot < 3u) {
            unsigned int vi =
                value_mode == 1u ? slot :
                value_mode == 2u ? r :
                value_mode == 3u ? 0u :
                r * 3u + slot;
            replacement = values[vi];
            hit = true;
        }
    } else {
        unsigned int slot = 3u;
        if (r == i0 && c == j0) slot = 0u;
        else if (r == i1 && c == j1) slot = 1u;
        else if (r == i2 && c == j2) slot = 2u;
        if (slot < 3u) {
            replacement = values[value_mode == 3u ? 0u : slot];
            hit = true;
        }
    }
    out[idx] = hit ? (accumulate ? x[idx] + replacement : replacement) : x[idx];
}
