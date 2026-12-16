#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             const __nv_bfloat16 *weight,
                             const __nv_bfloat16 *bias,
                             __nv_bfloat16 *output,
                             unsigned int N, unsigned int C,
                             unsigned int HW, unsigned int G,
                             float eps) {
    __shared__ float sm[256];
    unsigned int ng = blockIdx.x;
    unsigned int tid = threadIdx.x;
    if (ng >= N * G) return;
    unsigned int n = ng / G;
    unsigned int g = ng - n * G;
    unsigned int CpG = C / G;
    unsigned int group_size = CpG * HW;
    float sum = 0.0f;
    for (unsigned int i = tid; i < group_size; i += blockDim.x) {
        unsigned int c = g * CpG + i / HW;
        unsigned int hw = i - (i / HW) * HW;
        unsigned int idx = n*C*HW + c*HW + hw;
        sum += __bfloat162float(input[idx]);
    }
    sm[tid] = sum;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float mean = sm[0] / (float)group_size;
    float ssq = 0.0f;
    for (unsigned int i = tid; i < group_size; i += blockDim.x) {
        unsigned int c = g * CpG + i / HW;
        unsigned int hw = i - (i / HW) * HW;
        unsigned int idx = n*C*HW + c*HW + hw;
        float d = __bfloat162float(input[idx]) - mean;
        ssq = fmaf(d, d, ssq);
    }
    sm[tid] = ssq;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float rstd = rsqrtf(sm[0] / (float)group_size + eps);
    for (unsigned int i = tid; i < group_size; i += blockDim.x) {
        unsigned int c = g * CpG + i / HW;
        unsigned int hw = i - (i / HW) * HW;
        unsigned int idx = n*C*HW + c*HW + hw;
        float y = (__bfloat162float(input[idx]) - mean) * rstd;
        y = fmaf(y, __bfloat162float(weight[c]), __bfloat162float(bias[c]));
        output[idx] = __float2bfloat16_rn(y);
    }
}
