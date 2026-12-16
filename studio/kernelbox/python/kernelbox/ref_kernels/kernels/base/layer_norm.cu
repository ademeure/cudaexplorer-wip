
extern "C" __global__ void k(
    const float *input,
    const float *weight,
    const float *bias,
    float *output, unsigned int rows, unsigned int cols, float eps,
    int has_weight, int has_bias
) {
    __shared__ float s_sum[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const float *ri = input + row * cols;
    float *ro = output + row * cols;
    float ls = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) ls += ri[j];
    s_sum[tid] = ls; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid+s]; __syncthreads();
    }
    float mean = s_sum[0] / (float)cols;
    float lvar = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float d = ri[j] - mean;
        lvar += d * d;
    }
    s_sum[tid] = lvar; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid+s]; __syncthreads();
    }
    float var = s_sum[0] / (float)cols;
    float rstd = rsqrtf(var + eps);
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float y = (ri[j] - mean) * rstd;
        if (has_weight) y *= weight[j];
        if (has_bias) y += bias[j];
        ro[j] = y;
    }
}
