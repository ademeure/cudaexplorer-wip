extern "C" __global__ void k(
    const float *input, int *output, unsigned int n
) {
    const int *bits = reinterpret_cast<const int *>(input);
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = bits[i];
}
