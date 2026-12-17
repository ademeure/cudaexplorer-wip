extern "C" __global__ void k(
    const float *x, const float *w, const float *bias, float *out,
    unsigned int M, unsigned int K, unsigned int N, int has_bias
) {
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = has_bias ? bias[col] : 0.0f;
        for (unsigned int k = 0; k < K; k++) sum += x[row*K+k] * w[col*K+k];
        out[row*N+col] = sum;
    }
}
