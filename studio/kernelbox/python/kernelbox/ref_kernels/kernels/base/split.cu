extern "C" __global__ void k(
    const float *input, float *out,
    unsigned int rows, unsigned int cols, unsigned int chunk,
    unsigned int axis, unsigned int out_max
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= out_max) return;
    unsigned int n = axis == 0 ? chunk * cols : rows * chunk;
    if (i >= n) return;
    if (axis == 0) {
        out[i] = input[i];
    } else {
        unsigned int r = i / chunk, c = i - r * chunk;
        out[i] = input[r * cols + c];
    }
}
