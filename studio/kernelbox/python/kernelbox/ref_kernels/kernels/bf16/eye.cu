#include <cuda_bf16.h>
extern "C" __global__ void k(__nv_bfloat16 *out0, unsigned int d0) {
    unsigned int total = d0 * d0;
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= total) return;
    __nv_bfloat16 zero = __float2bfloat16(0.0f);
    __nv_bfloat16 one = __float2bfloat16(1.0f);
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        unsigned int idx = i + (unsigned int)k;
        if (idx < total) out0[idx] = ((idx / d0) == (idx % d0)) ? one : zero;
    }
}
