extern "C" __global__ void k(
    const float *bias, const float *A, const float *B, float *C,
    float beta, float alpha, unsigned int bias_rows_bcast,
    unsigned int bias_cols_bcast,
    unsigned int M, unsigned int K, unsigned int N
) {
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (unsigned int k = 0; k < K; k++)
            sum += A[row * K + k] * B[k * N + col];
        unsigned int idx = row * N + col;
        unsigned int bias_rows = bias_rows_bcast ? 1u : M;
        unsigned int bias_cols = bias_cols_bcast ? 1u : N;
        unsigned int bias_idx =
            (bias_rows == 1u ? 0u : row) * bias_cols +
            (bias_cols == 1u ? 0u : col);
        // aten: beta == 0 ignores `self` (no 0*NaN/Inf propagation).
        C[idx] = beta == 0.0f ? alpha * sum
                              : beta * bias[bias_idx] + alpha * sum;
    }
}
