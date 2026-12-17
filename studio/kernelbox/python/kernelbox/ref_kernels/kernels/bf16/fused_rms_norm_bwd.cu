#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *grad_out,
                             const __nv_bfloat16 *input,
                             const __nv_bfloat16 *rstd,
                             __nv_bfloat16 *grad_input,
                             unsigned int cols) {
    __shared__ float sm[256];
    __shared__ float sm_coeff;
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int base = row * cols;
    float rs = __bfloat162float(rstd[row]);
    float dot = 0.0f;
    for (unsigned int k = tid; k < cols; k += blockDim.x) {
        dot += __bfloat162float(grad_out[base + k]) * __bfloat162float(input[base + k]);
    }
    sm[tid] = dot;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        sm_coeff = (rs * rs * rs) * sm[0] / (float)cols;
    }
    __syncthreads();
    float coeff = sm_coeff;
    for (unsigned int k = tid; k < cols; k += blockDim.x) {
        float x = __bfloat162float(input[base + k]);
        float g = __bfloat162float(grad_out[base + k]);
        grad_input[base + k] = __float2bfloat16_rn(rs * g - x * coeff);
    }
}
