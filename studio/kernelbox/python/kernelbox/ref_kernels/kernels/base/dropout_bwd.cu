extern "C" __global__ void k(
    const float *grad_output, const bool *mask, float *grad_input, float scale, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float m = mask[i] ? 1.0f : 0.0f;
        grad_input[i] = grad_output[i] * m * scale;
    }
}
