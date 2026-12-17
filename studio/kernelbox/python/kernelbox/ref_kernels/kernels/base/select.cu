extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int rows, unsigned int cols, unsigned int index, unsigned int axis
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = axis == 0 ? cols : rows;
    if (i >= total) return;
    output[i] = axis == 0 ? input[index * cols + i] : input[i * cols + index];
}
