extern "C" __global__ void k(
    const float *input, float *output, unsigned int n, int shift
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int src = ((int)i - shift % (int)n + (int)n) % (int)n;
    output[i] = input[src];
}
