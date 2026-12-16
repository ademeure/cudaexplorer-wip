extern "C" __global__ void k(
    const float *input, float *output,
    float beta, float threshold, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = input[i], bx = beta * x;
    output[i] = bx > threshold ? x : log1pf(expf(bx)) / beta;
}
