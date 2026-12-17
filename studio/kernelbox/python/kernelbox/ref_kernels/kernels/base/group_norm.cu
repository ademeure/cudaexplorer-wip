extern "C" __global__ void k(
    const float *input, const float *weight, const float *bias, float *output,
    unsigned int N, unsigned int C, unsigned int HW, unsigned int G, float eps,
    int has_weight, int has_bias
) {
    unsigned int ng = blockIdx.x;
    unsigned int n = ng / G, g = ng % G;
    unsigned int tid = threadIdx.x;
    unsigned int CpG = C / G;
    unsigned int group_size = CpG * HW;
    __shared__ float s_sum[256], s_sq[256];
    float ls = 0.0f;
    for (unsigned int i = tid; i < group_size; i += blockDim.x) {
        unsigned int c = g * CpG + i / HW;
        unsigned int hw = i % HW;
        ls += input[n*C*HW + c*HW + hw];
    }
    s_sum[tid] = ls; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid+s]; __syncthreads();
    }
    float mean = s_sum[0] / (float)group_size;
    __syncthreads();
    float lsq = 0.0f;
    for (unsigned int i = tid; i < group_size; i += blockDim.x) {
        unsigned int c = g * CpG + i / HW;
        unsigned int hw = i % HW;
        float d = input[n*C*HW + c*HW + hw] - mean; lsq += d*d;
    }
    s_sq[tid] = lsq; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) s_sq[tid] += s_sq[tid+s]; __syncthreads();
    }
    float rstd = rsqrtf(s_sq[0] / (float)group_size + eps);
    for (unsigned int i = tid; i < group_size; i += blockDim.x) {
        unsigned int c = g * CpG + i / HW;
        unsigned int hw = i % HW;
        unsigned int idx = n*C*HW + c*HW + hw;
        float gamma = has_weight ? weight[c] : 1.0f;
        float beta = has_bias ? bias[c] : 0.0f;
        float scale = rstd * gamma;
        float shift = beta - mean * scale;
        output[idx] = input[idx] * scale + shift;
    }
}
