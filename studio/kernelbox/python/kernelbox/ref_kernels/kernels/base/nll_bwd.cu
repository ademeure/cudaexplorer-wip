extern "C" __global__ void k(
    const float *grad_output, const long *target, const float *weight,
    float *grad_input,
    unsigned int N, unsigned int C, int has_weight, int reduction,
    int ignore_index
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C) return;
    unsigned int n = idx / C, c = idx % C;
    long raw_cls = target[n];
    if (raw_cls == (long)ignore_index || c != (unsigned int)raw_cls) {
        grad_input[idx] = 0.0f;
        return;
    }
    float w = has_weight ? weight[c] : 1.0f;
    float go = reduction == 0 ? grad_output[n] : grad_output[0];
    if (reduction == 1) {
        float total_weight = 0.0f;
        for (unsigned int i = 0; i < N; i++) {
            long cls = target[i];
            if (cls != (long)ignore_index) {
                total_weight += has_weight ? weight[(unsigned int)cls] : 1.0f;
            }
        }
        grad_input[idx] = -go * w / total_weight;
    } else {
        grad_input[idx] = -go * w;
    }
}
