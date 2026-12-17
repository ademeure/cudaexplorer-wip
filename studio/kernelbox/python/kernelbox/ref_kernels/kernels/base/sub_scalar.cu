extern "C" __global__ void k(
    const float *input, float *output, float scalar, float alpha, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = input[i] - alpha * scalar;
}
