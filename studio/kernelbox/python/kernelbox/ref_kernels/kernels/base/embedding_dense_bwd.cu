extern "C" __global__ void k(
    const float *grad, const long *indices, float *out,
    unsigned int grad_rows, unsigned int num_weights, unsigned int cols,
    int padding_idx, int scale_grad_by_freq
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = num_weights * cols;
    if (idx >= total) return;
    unsigned int r = idx / cols, c = idx - r * cols;
    if ((int)r == padding_idx) {
        out[idx] = 0.0f;
        return;
    }
    float acc = 0.0f;
    unsigned int freq = 0;
    if (scale_grad_by_freq) {
        for (unsigned int i = 0; i < grad_rows; i++)
            if ((unsigned int)indices[i] == r) freq++;
    }
    for (unsigned int i = 0; i < grad_rows; i++) {
        if ((unsigned int)indices[i] == r) {
            float v = grad[i * cols + c];
            acc += scale_grad_by_freq && freq ? v / (float)freq : v;
        }
    }
    out[idx] = acc;
}
