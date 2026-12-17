#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *grad_out,
                             const __nv_bfloat16 *input,
                             const __nv_bfloat16 *mean,
                             const __nv_bfloat16 *rstd,
                             const __nv_bfloat16 *weight,
                             __nv_bfloat16 *grad_input) {
    __shared__ float sm_ds[THREADS_STATIC];
    __shared__ float sm_db[THREADS_STATIC];
    __shared__ float sm_c2;
    __shared__ float sm_c3;
    unsigned int ng = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int n = ng / G_STATIC;
    unsigned int g = ng - n * G_STATIC;
    float sum_ds = 0.0f;
    float sum_db = 0.0f;
#pragma unroll
    for (unsigned int i = tid; i < D_STATIC * HW_STATIC; i += THREADS_STATIC) {
        unsigned int cc = i / HW_STATIC;
        unsigned int hw = i - cc * HW_STATIC;
        unsigned int c_abs = g * D_STATIC + cc;
        unsigned int j = (n * C_STATIC + c_abs) * HW_STATIC + hw;
        float gamma = __bfloat162float(weight[c_abs]);
        float dy = __bfloat162float(grad_out[j]);
        sum_ds = fmaf(dy * gamma, __bfloat162float(input[j]), sum_ds);
        sum_db = fmaf(dy, gamma, sum_db);
    }
    sm_ds[tid] = sum_ds;
    sm_db[tid] = sum_db;
    __syncthreads();
#pragma unroll
    for (unsigned int s = THREADS_STATIC >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            sm_ds[tid] += sm_ds[tid + s];
            sm_db[tid] += sm_db[tid + s];
        }
        __syncthreads();
    }
    float rs = __bfloat162float(rstd[ng]);
    if (tid == 0) {
        float m = __bfloat162float(mean[ng]);
        float inv_M = 1.0f / (float)(D_STATIC * HW_STATIC);
        float c2 = (sm_db[0] * m - sm_ds[0]) * rs * rs * rs * inv_M;
        sm_c2 = c2;
        sm_c3 = -c2 * m - sm_db[0] * rs * inv_M;
    }
    __syncthreads();
    float c2 = sm_c2;
    float c3 = sm_c3;
#pragma unroll
    for (unsigned int i = tid; i < D_STATIC * HW_STATIC; i += THREADS_STATIC) {
        unsigned int cc = i / HW_STATIC;
        unsigned int hw = i - cc * HW_STATIC;
        unsigned int c_abs = g * D_STATIC + cc;
        unsigned int j = (n * C_STATIC + c_abs) * HW_STATIC + hw;
        float c1 = rs * __bfloat162float(weight[c_abs]);
        float out = fmaf(c1, __bfloat162float(grad_out[j]),
                         fmaf(c2, __bfloat162float(input[j]), c3));
        grad_input[j] = __float2bfloat16_rn(out);
    }
}
