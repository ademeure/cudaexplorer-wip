extern "C" __global__ void k(
    const float *grad_out, const float *input, const float *mean, const float *rstd,
    const float *weight, float *grad_input, float *grad_weight, float *grad_bias,
    unsigned int rows, unsigned int cols, unsigned int total,
    int has_weight, int do_grad_input, int do_grad_weight, int do_grad_bias
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    if (!do_grad_input && !do_grad_weight && !do_grad_bias) return;
    unsigned int row = idx / cols;
    unsigned int j = idx - row * cols;
    float m = mean[row];
    float rs = rstd[row];
    float xhat = (input[idx] - m) * rs;
    if (do_grad_input) {
        float gamma = has_weight ? weight[j] : 1.0f;
        float dxh = grad_out[idx] * gamma;
        float sum_dxhat = 0.0f;
        float sum_dxhat_xhat = 0.0f;
        unsigned int base = row * cols;
        for (unsigned int k = 0; k < cols; ++k) {
            float gamma_k = has_weight ? weight[k] : 1.0f;
            float xhat_k = (input[base + k] - m) * rs;
            float dxh_k = grad_out[base + k] * gamma_k;
            sum_dxhat += dxh_k;
            sum_dxhat_xhat += dxh_k * xhat_k;
        }
        float inv_cols = 1.0f / (float)cols;
        grad_input[idx] = rs * inv_cols * ((float)cols * dxh - sum_dxhat - xhat * sum_dxhat_xhat);
    }
    if (do_grad_weight) {
        atomicAdd(&grad_weight[j], grad_out[idx] * xhat);
    }
    if (do_grad_bias) {
        atomicAdd(&grad_bias[j], grad_out[idx]);
    }
}
