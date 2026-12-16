extern "C" __global__ void k(
    const float *input, const bool *mask, const float *value_tensor,
    float *out, float value, unsigned int value_is_tensor,
    unsigned int mm, unsigned int rows, unsigned int cols
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    unsigned int row = i / cols, col = i - row * cols;
    unsigned int mi = mm==1u ? col : mm==2u ? row : mm==3u ? 0u : i;
    float fill = value_is_tensor ? value_tensor[0] : value;
    out[i] = mask[mi] ? fill : input[i];
}
