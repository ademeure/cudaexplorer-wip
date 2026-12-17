extern "C" __global__ void k(
    const float *input, float *output, float negative_slope, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = input[i];
        output[i] = x > 0.0f ? x : negative_slope * x;
    }
}
