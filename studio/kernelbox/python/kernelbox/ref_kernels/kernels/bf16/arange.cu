#include <cuda_bf16.h>
extern "C" __global__ void k(__nv_bfloat16 *out0, unsigned int n) {
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= n) return;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        unsigned int j = i + (unsigned int)k;
        if (j < n) out0[j] = __float2bfloat16_rn((float)j);
    }
}
