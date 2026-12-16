extern "C" __global__ void k(
    const float *input, float *out0, float *out1, float *out2,
    unsigned int rows, unsigned int cols,
    unsigned int s0, unsigned int s1, unsigned int s2,
    unsigned int axis, unsigned int total
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    if (axis == 0) {
        unsigned int cols0 = cols;
        unsigned int n0 = s0 * cols0, n1 = s1 * cols0, n2 = s2 * cols0;
        if (i < n0) out0[i] = input[i];
        if (i < n1) out1[i] = input[s0 * cols0 + i];
        if (i < n2) out2[i] = input[(s0 + s1) * cols0 + i];
    } else {
        if (i < rows * s0) {
            unsigned int r = i / s0, c = i - r * s0;
            out0[i] = input[r * cols + c];
        }
        if (i < rows * s1) {
            unsigned int r = i / s1, c = i - r * s1;
            out1[i] = input[r * cols + s0 + c];
        }
        if (i < rows * s2) {
            unsigned int r = i / s2, c = i - r * s2;
            out2[i] = input[r * cols + s0 + s1 + c];
        }
    }
}
