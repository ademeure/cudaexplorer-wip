#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int H, unsigned int W,
                             unsigned int outH, unsigned int outW,
                             unsigned int padTop, unsigned int padLeft,
                             float value, unsigned int total) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned int ow = idx % outW, oh = (idx / outW) % outH;
    unsigned int n = idx / (outH * outW);
    int ih = (int)oh - (int)padTop, iw = (int)ow - (int)padLeft;
    output[idx] = (ih >= 0 && ih < (int)H && iw >= 0 && iw < (int)W)
        ? input[n * H * W + ih * W + iw] : __float2bfloat16_rn(value);
}
