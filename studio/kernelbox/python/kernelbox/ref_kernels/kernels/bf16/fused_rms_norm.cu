#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             __nv_bfloat16 *output,
                             float *rstd_out,
                             unsigned int rows, unsigned int cols,
                             float eps) {
    __shared__ float sm[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * cols;
    __nv_bfloat16 *ro = output + row * cols;
    float ssq = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float x = __bfloat162float(ri[j]);
        ssq = fmaf(x, x, ssq);
    }
    sm[tid] = ssq;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float rstd = rsqrtf(sm[0] / (float)cols + eps);
    if (tid == 0) rstd_out[row] = rstd;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        ro[j] = __float2bfloat16_rn(__bfloat162float(ri[j]) * rstd);
    }
}
