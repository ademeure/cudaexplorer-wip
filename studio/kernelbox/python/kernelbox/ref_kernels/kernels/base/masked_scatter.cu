extern "C" __global__ void k(
    const float *self, const bool *mask, const float *source, float *out,
    unsigned int mask_mode, unsigned int rows, unsigned int cols
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = rows * cols;
    if (idx >= total) return;
    unsigned int row = idx / cols, col = idx - row * cols;
    unsigned int mask_idx =
        mask_mode == 1u ? col :
        mask_mode == 2u ? row :
        mask_mode == 3u ? 0u : idx;
    if (!mask[mask_idx]) {
        out[idx] = self[idx];
        return;
    }
    unsigned int src = 0;
    for (unsigned int i = 0; i < idx; ++i) {
        unsigned int r = i / cols, c = i - r * cols;
        unsigned int mi =
            mask_mode == 1u ? c :
            mask_mode == 2u ? r :
            mask_mode == 3u ? 0u : i;
        if (mask[mi]) ++src;
    }
    out[idx] = source[src];
}
