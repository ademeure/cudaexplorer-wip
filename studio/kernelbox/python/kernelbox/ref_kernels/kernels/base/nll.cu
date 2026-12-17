extern "C" __global__ void k(
    const float *log_probs, const long *target, const float *weight,
    float *output, float *total_weight,
    unsigned int N, unsigned int C, int has_weight, int reduction,
    int ignore_index
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    float sum = 0.0f;
    float tw = 0.0f;
    for (unsigned int i = 0; i < N; i++) {
        long raw_cls = target[i];
        if (raw_cls == (long)ignore_index) {
            if (reduction == 0) output[i] = 0.0f;
            continue;
        }
        unsigned int cls = (unsigned int)raw_cls;
        float w = has_weight ? weight[cls] : 1.0f;
        float loss = -log_probs[i * C + cls] * w;
        if (reduction == 0) output[i] = loss;
        sum += loss;
        tw += w;
    }
    if (reduction == 1) output[0] = sum / tw;
    else if (reduction == 2) output[0] = sum;
    total_weight[0] = reduction == 0 ? 0.0f : tw;
}
