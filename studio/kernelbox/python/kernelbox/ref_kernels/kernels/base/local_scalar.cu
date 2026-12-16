extern "C" __global__ void k(
    const float *input, float *output, unsigned int n
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) output[0] = input[0];
}
