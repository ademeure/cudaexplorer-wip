extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int rows, unsigned int cols, unsigned int axis
) {
    unsigned int out_idx = blockIdx.x;
    if (axis == 1) {
        if (out_idx >= rows) return;
        const float *ri = input + out_idx * cols;
        float *ro = output + out_idx * cols;
        float acc = 0.0f;
        for (unsigned int j = 0; j < cols; j++) {
            acc += ri[j];
            ro[j] = acc;
        }
    } else {
        if (out_idx >= cols) return;
        float acc = 0.0f;
        for (unsigned int r = 0; r < rows; r++) {
            acc += input[r * cols + out_idx];
            output[r * cols + out_idx] = acc;
        }
    }
}
