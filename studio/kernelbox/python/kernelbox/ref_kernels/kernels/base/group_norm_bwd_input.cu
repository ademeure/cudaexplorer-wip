extern "C" __global__ void k(
    const float *grad_out, const float *input, const float *mean, const float *rstd,
    const float *weight, float *grad_input,
    unsigned int N, unsigned int C, unsigned int HW, unsigned int G,
    unsigned int total, int has_weight, int do_grad_input
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    if (!do_grad_input) return;
    unsigned int hw = idx % HW;
    unsigned int c = (idx / HW) % C;
    unsigned int n = idx / (C * HW);
    unsigned int D = C / G;
    unsigned int g = c / D;
    unsigned int ng = n * G + g;
    float m = mean[ng];
    float rs = rstd[ng];

    float sum_ds = 0.0f;
    float sum_db = 0.0f;
    for (unsigned int cc = 0; cc < D; ++cc) {
        unsigned int c_abs = g * D + cc;
        unsigned int base = (n * C + c_abs) * HW;
        float ds = 0.0f;
        float db = 0.0f;
        for (unsigned int hwi = 0; hwi < HW; ++hwi) {
            unsigned int j = base + hwi;
            float dy = grad_out[j];
            ds += dy * input[j];
            db += dy;
        }
        float gamma = has_weight ? weight[c_abs] : 1.0f;
        sum_ds += ds * gamma;
        sum_db += db * gamma;
    }

    float inv_M = 1.0f / (float)(D * HW);
    float c2 = (sum_db * m - sum_ds) * rs * rs * rs * inv_M;
    float c3 = -c2 * m - sum_db * rs * inv_M;
    float gamma = has_weight ? weight[c] : 1.0f;
    float c1 = rs * gamma;
    grad_input[idx] = c1 * grad_out[idx] + c2 * input[(n * C + c) * HW + hw] + c3;
}
