extern "C" __global__ void k(
    const float *input, const float *weight, const float *bias,
    float *running_mean, float *running_var,
    float *output, float *save_mean, float *save_rstd,
    unsigned int N, unsigned int C, unsigned int HW, unsigned int total,
    float momentum, float eps,
    int has_weight, int has_bias, int has_running_stats, int training,
    int save_aux
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned int c = (idx / HW) % C;
    unsigned int count = N * HW;
    float mean = 0.0f;
    float var = 0.0f;
    if (training) {
        for (unsigned int n = 0; n < N; ++n) {
            unsigned int base = (n * C + c) * HW;
            for (unsigned int hw = 0; hw < HW; ++hw) mean += input[base + hw];
        }
        mean /= (float)count;
        for (unsigned int n = 0; n < N; ++n) {
            unsigned int base = (n * C + c) * HW;
            for (unsigned int hw = 0; hw < HW; ++hw) {
                float centered = input[base + hw] - mean;
                var += centered * centered;
            }
        }
        var /= (float)count;
        if (var < 0.0f) var = 0.0f;
    } else {
        mean = running_mean[c];
        var = running_var[c];
    }
    float rstd = rsqrtf(var + eps);
    float gamma = has_weight ? weight[c] : 1.0f;
    float beta = has_bias ? bias[c] : 0.0f;
    output[idx] = (input[idx] - mean) * rstd * gamma + beta;
    if (save_aux) {
        save_mean[c] = mean;
        save_rstd[c] = rstd;
    }

    if (idx < C && training && has_running_stats) {
        unsigned int sc = idx;
        float sm = 0.0f;
        float sv = 0.0f;
        for (unsigned int n = 0; n < N; ++n) {
            unsigned int base = (n * C + sc) * HW;
            for (unsigned int hw = 0; hw < HW; ++hw) sm += input[base + hw];
        }
        sm /= (float)count;
        for (unsigned int n = 0; n < N; ++n) {
            unsigned int base = (n * C + sc) * HW;
            for (unsigned int hw = 0; hw < HW; ++hw) {
                float centered = input[base + hw] - sm;
                sv += centered * centered;
            }
        }
        sv /= (float)count;
        if (sv < 0.0f) sv = 0.0f;
        float unbiased = count > 1 ? sv * ((float)count / (float)(count - 1)) : sv;
        running_mean[sc] = (1.0f - momentum) * running_mean[sc] + momentum * sm;
        running_var[sc] = (1.0f - momentum) * running_var[sc] + momentum * unbiased;
    }
}
