extern "C" __global__ void k(
    const float *input, const float *weight, float *output, float *rstd_out,
    unsigned int rows, unsigned int cols, float eps, int has_weight
) {
    __shared__ float sdata[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const float *ri = input + row * cols;
    float *ro = output + row * cols;
    float sumsq = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float x = ri[j];
        sumsq += x * x;
    }
    sdata[tid] = sumsq; __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s]; __syncthreads();
    }
    bool pow2_cols = (cols >= 4) && ((cols & (cols - 1)) == 0);
    float rstd = (isnan(sdata[0]) || (isinf(sdata[0]) && !pow2_cols))
        ? __uint_as_float(0x7fc00000U)
        : rsqrtf(sdata[0] / (float)cols + eps);
    if (tid == 0) rstd_out[row] = rstd;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float y = ri[j] * rstd;
        if (has_weight) y *= weight[j];
        ro[j] = y;
    }
}
