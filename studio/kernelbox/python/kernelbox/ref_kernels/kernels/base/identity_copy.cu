extern "C" __global__ void k(
    const float *input, float *output, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = input[i];
    output[i] = x;
}
