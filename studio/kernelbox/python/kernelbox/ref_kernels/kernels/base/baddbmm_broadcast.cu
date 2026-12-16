extern "C" __global__ void k(
    const float *self, const float *A, const float *B, float *C,
    float beta, float alpha, unsigned int self_batch_bcast,
    unsigned int self_rows_bcast, unsigned int self_cols_bcast,
    unsigned int batch, unsigned int M, unsigned int K, unsigned int N
) {
    unsigned int b = blockIdx.z;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < batch && row < M && col < N) {
        float sum = 0.0f;
        for (unsigned int k = 0; k < K; k++)
            sum += A[b*M*K + row*K + k] * B[b*K*N + k*N + col];
        unsigned int idx = b*M*N + row*N + col;
        unsigned int self_batches = self_batch_bcast ? 1u : batch;
        unsigned int self_rows = self_rows_bcast ? 1u : M;
        unsigned int self_cols = self_cols_bcast ? 1u : N;
        unsigned int self_idx =
            ((self_batches == 1u ? 0u : b) * self_rows +
             (self_rows == 1u ? 0u : row)) * self_cols +
            (self_cols == 1u ? 0u : col);
        // aten: beta == 0 ignores `self` (no 0*NaN/Inf propagation).
        C[idx] = beta == 0.0f ? alpha * sum
                              : beta * self[self_idx] + alpha * sum;
    }
}
