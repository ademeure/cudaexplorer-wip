extern "C" __global__ void k(
    const float *a, const float *b, float *out, unsigned int M, unsigned int N
) {
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < M && col < N) out[row * N + col] = a[row] * b[col];
}
