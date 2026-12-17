extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int rows, unsigned int cols, unsigned int start,
    unsigned int length, unsigned int step, unsigned int axis
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = axis == 0 ? length * cols : rows * length;
    if (idx >= total) return;
    if (axis == 0) {
        unsigned int r = idx / cols, c = idx % cols;
        output[idx] = input[(start + r * step) * cols + c];
    } else {
        unsigned int r = idx / length, c = idx % length;
        output[idx] = input[r * cols + start + c * step];
    }
}
