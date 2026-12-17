extern "C" __global__ void k(
    const float *grad_out, const float *input, const float *rstd, const float *weight,
    float *grad_input, float *grad_weight, unsigned int rows, unsigned int cols,
    unsigned int total, int has_weight, int do_grad_input, int do_grad_weight
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned int row = idx / cols;
    unsigned int j = idx - row * cols;
    unsigned int base = row * cols;
    float rs = rstd[row];
    float dot = 0.0f;
    for (unsigned int k = 0; k < cols; ++k) {
        float gamma = has_weight ? weight[k] : 1.0f;
        dot += grad_out[base + k] * gamma * input[base + k];
    }
    float x = input[idx];
    float g = grad_out[idx];
    float gamma = has_weight ? weight[j] : 1.0f;
    if (do_grad_input) {
        float coeff = (rs * rs * rs) * dot / (float)cols;
        float correction = x * coeff;
        if (isinf(coeff) && isfinite(x)
            && fabsf(x) <= __uint_as_float(0x00000001U)) {
            correction = __uint_as_float(0x7fc00000U);
        }
        grad_input[idx] = rs * g * gamma - correction;
    }
    if (do_grad_weight) {
        atomicAdd(&grad_weight[j], g * x * rs);
    }
}
