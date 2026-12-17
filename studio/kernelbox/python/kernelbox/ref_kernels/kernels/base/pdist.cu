extern "C" __global__ void k(
    const float *x, float *out, float p, unsigned int N, unsigned int D
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int num_pairs = N * (N - 1) / 2;
    if (idx >= num_pairs) return;
    unsigned int i = 0, remaining = idx;
    for (i = 0; i < N; i++) {
        unsigned int row_size = N - 1 - i;
        if (remaining < row_size) break;
        remaining -= row_size;
    }
    unsigned int j = i + 1 + remaining;
    float sum = 0.0f;
    for (unsigned int d = 0; d < D; d++) {
        float diff = fabsf(x[i*D + d] - x[j*D + d]);
        if (p == 1.0f) sum += diff;
        else if (p == 2.0f) sum += diff * diff;
        else sum += powf(diff, p);
    }
    if (p == 1.0f) out[idx] = sum;
    else if (p == 2.0f) out[idx] = sqrtf(sum);
    else out[idx] = powf(sum, 1.0f / p);
}
