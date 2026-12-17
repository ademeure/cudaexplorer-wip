#include <cuda_bf16.h>
extern "C" __global__ void k(__nv_bfloat16 *out0, unsigned int n, unsigned int seed) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int s1 = (2u * i + 1u) * 1103515245u + seed * 12345u;
    s1 = s1 * 1103515245u + 12345u;
    unsigned int s2 = (2u * i + 2u) * 1103515245u + seed * 12345u;
    s2 = s2 * 1103515245u + 12345u;
    float u1 = ((float)(s1 >> 8) + 1.0f) / 16777217.0f;
    float u2 = (float)(s2 >> 8) / 16777216.0f;
    out0[i] = __float2bfloat16_rn(sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2));
}
