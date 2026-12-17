extern "C" __global__ void k(
    const float *bias, const float *A, const float *B, float *C,
    float beta, float alpha, unsigned int M, unsigned int K, unsigned int N
) {
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (unsigned int k = 0; k < K; k++)
            sum += A[row * K + k] * B[k * N + col];
        unsigned int idx = row * N + col;
        // aten: beta == 0 ignores `self` entirely (NaN/Inf in it must
        // not propagate through 0 * self).
        C[idx] = beta == 0.0f ? alpha * sum : beta * bias[idx] + alpha * sum;
    }
}
