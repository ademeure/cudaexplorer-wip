#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *a, const __nv_bfloat16 *b,
                             __nv_bfloat16 *out, unsigned int d0, unsigned int d1) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = d0 * d1;
    if (idx >= total) return;
    unsigned int r = idx / d1, c = idx - r * d1;
    float x = __bfloat162float(a[r]);
    float y = __bfloat162float(b[c]);
    out[idx] = __float2bfloat16_rn(x * y);
}
