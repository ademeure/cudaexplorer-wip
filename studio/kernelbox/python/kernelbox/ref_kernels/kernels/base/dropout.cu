extern "C" __global__ void k(
    const float *input, const bool *mask, float *output, bool *mask_out,
    float scale, unsigned int train, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (train == 0u) {
        output[i] = input[i];
        mask_out[i] = true;
    } else {
        bool keep = mask[i];
        output[i] = input[i] * (keep ? scale : 0.0f);
        mask_out[i] = keep;
    }
}
