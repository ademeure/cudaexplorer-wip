#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int N, unsigned int C,
                             unsigned int L, unsigned int outL) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * outL;
    if (idx >= total) return;
    unsigned int ol = idx % outL;
    unsigned int c = (idx / outL) % C;
    unsigned int n = idx / (outL * C);
    unsigned int l0 = ol * L / outL;
    unsigned int l1 = ((ol + 1) * L + outL - 1) / outL;
    float sum = 0.0f;
    #pragma unroll 4
    for (unsigned int l = l0; l < l1; ++l) {
        sum += __bfloat162float(input[n*C*L + c*L + l]);
    }
    output[idx] = __float2bfloat16_rn(sum / (float)(l1 - l0));
}
