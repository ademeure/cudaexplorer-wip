#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *grad_out,
                             const __nv_bfloat16 *input,
                             const __nv_bfloat16 *mean,
                             const __nv_bfloat16 *rstd,
                             const __nv_bfloat16 *weight,
                             __nv_bfloat16 *grad_input,
                             unsigned int cols) {
    __shared__ float sm_sum[256];
    __shared__ float sm_xhat[256];
    __shared__ float sm_a;
    __shared__ float sm_b;
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int base = row * cols;
    float m = __bfloat162float(mean[row]);
    float rs = __bfloat162float(rstd[row]);
    float sum_dxhat = 0.0f;
    float sum_dxhat_xhat = 0.0f;
    for (unsigned int k = tid; k < cols; k += blockDim.x) {
        float xhat_k = (__bfloat162float(input[base + k]) - m) * rs;
        float dxh_k = __bfloat162float(grad_out[base + k]) * __bfloat162float(weight[k]);
        sum_dxhat += dxh_k;
        sum_dxhat_xhat += dxh_k * xhat_k;
    }
    sm_sum[tid] = sum_dxhat;
    sm_xhat[tid] = sum_dxhat_xhat;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            sm_sum[tid] += sm_sum[tid + s];
            sm_xhat[tid] += sm_xhat[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        sm_a = sm_sum[0];
        sm_b = sm_xhat[0];
    }
    __syncthreads();
    float a = sm_a;
    float b = sm_b;
    for (unsigned int k = tid; k < cols; k += blockDim.x) {
        float xhat = (__bfloat162float(input[base + k]) - m) * rs;
        float dxh = __bfloat162float(grad_out[base + k]) * __bfloat162float(weight[k]);
        float out = rs * ((float)cols * dxh - a - xhat * b) / (float)cols;
        grad_input[base + k] = __float2bfloat16_rn(out);
    }
}
