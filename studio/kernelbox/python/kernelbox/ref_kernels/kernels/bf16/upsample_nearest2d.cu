#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int N, unsigned int C, unsigned int iH, unsigned int iW,
                             unsigned int oH, unsigned int oW) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * oH * oW;
    if (idx >= total) return;
    unsigned int ow = idx % oW;
    unsigned int oh = (idx / oW) % oH;
    unsigned int c = (idx / (oW * oH)) % C;
    unsigned int n = idx / (oW * oH * C);
    unsigned int ih = oh * iH / oH;
    unsigned int iw = ow * iW / oW;
    output[idx] = input[n*C*iH*iW + c*iH*iW + ih*iW + iw];
}
