#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             const __nv_bfloat16 *target,
                             __nv_bfloat16 *grad_input,
                             float scale,
                             unsigned int n) {
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    #pragma unroll
    for (int kk = 0; kk < 8; kk++) {
        unsigned int j = i + (unsigned int)kk;
        if (j < n) {
            float a = __bfloat162float(input[j]);
            float b = __bfloat162float(target[j]);
            grad_input[j] = __float2bfloat16_rn(scale * (a - b));
        }
    }
}
