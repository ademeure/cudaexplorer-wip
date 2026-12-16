extern "C" __global__ void k(
    const float *input, float *output,
    int decimals, unsigned int has_decimals, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = input[i];
    if (has_decimals == 0u) {
        output[i] = nearbyintf(x);
    } else {
        float scale = powf(10.0f, (float)decimals);
        output[i] = nearbyintf(x * scale) / scale;
    }
}
