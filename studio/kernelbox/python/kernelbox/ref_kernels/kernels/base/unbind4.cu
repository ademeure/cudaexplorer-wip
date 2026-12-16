extern "C" __global__ void k(
    const float *input, float *out0, float *out1, float *out2, float *out3,
    unsigned int rows, unsigned int cols, unsigned int total, unsigned int axis
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned int r = idx / cols, c = idx - r * cols;
    float x = input[idx];
    if (axis == 0) {
        if (r == 0) out0[c] = x;
        else if (r == 1) out1[c] = x;
        else if (r == 2) out2[c] = x;
        else if (r == 3) out3[c] = x;
    } else {
        if (c == 0) out0[r] = x;
        else if (c == 1) out1[r] = x;
        else if (c == 2) out2[r] = x;
        else if (c == 3) out3[r] = x;
    }
}
