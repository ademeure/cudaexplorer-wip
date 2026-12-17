#include <cuda_bf16.h>
extern "C" __global__ void k(__nv_bfloat16 *out0, unsigned int n, unsigned int seed) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int s = (i + 1u) * 1103515245u + seed * 12345u;
    s = s * 1103515245u + 12345u;
    out0[i] = __float2bfloat16_rn((float)(s >> 8) / 16777216.0f);
}
