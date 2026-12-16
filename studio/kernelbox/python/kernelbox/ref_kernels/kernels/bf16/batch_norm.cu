#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             const __nv_bfloat16 *weight,
                             const __nv_bfloat16 *bias,
                             const __nv_bfloat16 *mean,
                             const __nv_bfloat16 *var,
                             __nv_bfloat16 *output,
                             unsigned int N, unsigned int C,
                             unsigned int HW, float eps) {
    unsigned int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    unsigned int total = N * C * HW;
    #pragma unroll
    for (int kk = 0; kk < 8; kk++) {
        unsigned int j = idx + (unsigned int)kk;
        if (j < total) {
            unsigned int c = (j / HW) % C;
            float rstd = rsqrtf(__bfloat162float(var[c]) + eps);
            float y = (__bfloat162float(input[j]) - __bfloat162float(mean[c])) * rstd;
            y = fmaf(y, __bfloat162float(weight[c]), __bfloat162float(bias[c]));
            output[j] = __float2bfloat16_rn(y);
        }
    }
}
