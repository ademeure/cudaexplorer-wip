#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int N, unsigned int C, unsigned int L,
                             unsigned int kL, unsigned int stride, unsigned int pad,
                             unsigned int outL) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * outL;
    if (idx >= total) return;
    unsigned int ol = idx % outL;
    unsigned int c = (idx / outL) % C;
    unsigned int n = idx / (outL * C);
    float sum = 0.0f;
    for (unsigned int k0 = 0; k0 < kL; k0++) {
        int il = (int)(ol * stride + k0) - (int)pad;
        if (il >= 0 && il < (int)L) sum += __bfloat162float(input[n*C*L + c*L + (unsigned int)il]);
    }
    output[idx] = __float2bfloat16_rn(sum / (float)kL);
}
