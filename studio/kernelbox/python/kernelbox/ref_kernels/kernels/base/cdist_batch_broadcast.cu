extern "C" __global__ void k(
    const float *x1, const float *x2, float *out,
    float p, unsigned int x1_batch_bcast, unsigned int x2_batch_bcast,
    unsigned int B, unsigned int M, unsigned int N, unsigned int D
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = B * M * N;
    if (idx >= total) return;
    unsigned int n = idx % N, m = (idx / N) % M, b = idx / (N * M);
    unsigned int b1 = x1_batch_bcast ? 0u : b;
    unsigned int b2 = x2_batch_bcast ? 0u : b;
    float sum = 0.0f;
    for (unsigned int d = 0; d < D; d++) {
        float a = x1[b1*M*D + m*D + d];
        float bval = x2[b2*N*D + n*D + d];
        float diff = fabsf(a - bval);
        if (p == 1.0f) sum += diff;
        else if (p == 2.0f) sum += diff * diff;
        else sum += powf(diff, p);
    }
    if (p == 1.0f) out[idx] = sum;
    else if (p == 2.0f) out[idx] = sqrtf(sum);
    else out[idx] = powf(sum, 1.0f / p);
}
