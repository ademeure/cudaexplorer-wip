extern "C" __global__ void k(
    const float *A, const float *x, float *y, unsigned int M, unsigned int K
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M) {
        float sum = 0.0f;
        for (unsigned int k = 0; k < K; k++) sum += A[row*K + k] * x[k];
        y[row] = sum;
    }
}
