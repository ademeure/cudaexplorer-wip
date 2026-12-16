extern "C" __global__ void k(
    const float *weight, const long *indices, const long *offsets,
    const float *per_sample_weights, float *output,
    unsigned int num_bags, unsigned int embed_dim, unsigned int num_indices,
    unsigned int mode, int has_per_sample_weights, int include_last_offset,
    int padding_idx
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = num_bags * embed_dim;
    if (idx >= total) return;
    unsigned int d = idx % embed_dim;
    unsigned int bag = idx / embed_dim;
    unsigned int start = offsets[bag];
    unsigned int end = (include_last_offset || bag + 1 < num_bags)
        ? offsets[bag + 1]
        : num_indices;
    float sum = 0.0f;
    float max_val = -3.4028234663852886e38f;
    unsigned int count = 0;
    for (unsigned int i = start; i < end; i++) {
        long src = indices[i];
        if (padding_idx >= 0 && src == (long)padding_idx) continue;
        float val = weight[src * embed_dim + d];
        if (has_per_sample_weights) val *= per_sample_weights[i];
        sum += val;
        if (val > max_val || count == 0) max_val = val;
        count++;
    }
    if (mode == 1u) {
        output[idx] = count ? sum / (float)count : 0.0f;
    } else if (mode == 2u) {
        output[idx] = count ? max_val : 0.0f;
    } else {
        output[idx] = sum;
    }
}
