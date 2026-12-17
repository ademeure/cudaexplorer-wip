extern "C" __global__ void k(
    const float *input, const bool *mask, const float *value_tensor,
    float *out, float value, unsigned int value_is_tensor, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float fill = value_is_tensor ? value_tensor[0] : value;
        out[i] = mask[i] ? fill : input[i];
    }
}
