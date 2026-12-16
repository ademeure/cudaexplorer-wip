#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             __nv_bfloat16 *output,
                             unsigned int rows, unsigned int cols) {
    __shared__ float sm[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * cols;
    __nv_bfloat16 *ro = output + row * cols;
    float m = __int_as_float(0xff800000);
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        m = fmaxf(m, __bfloat162float(ri[j]));
    }
    sm[tid] = m;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] = fmaxf(sm[tid], sm[tid + s]);
        __syncthreads();
    }
    float row_max = sm[0];
    float sum = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        sum += expf(__bfloat162float(ri[j]) - row_max);
    }
    sm[tid] = sum;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float log_sum = logf(sm[0]);
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        ro[j] = __float2bfloat16_rn((__bfloat162float(ri[j]) - row_max) - log_sum);
    }
}
