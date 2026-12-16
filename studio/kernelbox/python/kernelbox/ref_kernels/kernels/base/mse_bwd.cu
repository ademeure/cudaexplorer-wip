extern "C" __global__ void k(
    const float *grad, const float *input, const float *target, float *grad_input,
    unsigned int n, int reduction
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    float scale = reduction == 1 ? 2.0f / (float)n : 2.0f;
    if (i < n) grad_input[i] = grad[i] * scale * (input[i] - target[i]);
}
