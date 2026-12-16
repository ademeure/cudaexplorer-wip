#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             const __nv_bfloat16 *weight,
                             const __nv_bfloat16 *bias,
                             __nv_bfloat16 *output,
                             unsigned int rows, unsigned int cols,
                             float eps) {
    __shared__ float sm[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * cols;
    __nv_bfloat16 *ro = output + row * cols;
    float sum = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        sum += __bfloat162float(ri[j]);
    }
    sm[tid] = sum;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float mean = sm[0] / (float)cols;
    float ssq = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float d = __bfloat162float(ri[j]) - mean;
        ssq = fmaf(d, d, ssq);
    }
    sm[tid] = ssq;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float rstd = rsqrtf(sm[0] / (float)cols + eps);
    float shift = -mean * rstd;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float y = fmaf(__bfloat162float(ri[j]), rstd, shift);
        y = fmaf(y, __bfloat162float(weight[j]), __bfloat162float(bias[j]));
        ro[j] = __float2bfloat16_rn(y);
    }
}
