#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int N, unsigned int C, unsigned int H, unsigned int W,
                             unsigned int kH, unsigned int kW, unsigned int strideH, unsigned int strideW,
                             unsigned int padH, unsigned int padW, unsigned int outH, unsigned int outW) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * outH * outW;
    if (idx >= total) return;
    unsigned int ow = idx % outW, oh = (idx / outW) % outH;
    unsigned int c = (idx / (outW * outH)) % C;
    unsigned int n = idx / (outW * outH * C);
    float sum = 0.0f;
    for (unsigned int kh = 0; kh < kH; kh++)
        for (unsigned int kw = 0; kw < kW; kw++) {
            int ih = (int)(oh * strideH + kh) - (int)padH;
            int iw = (int)(ow * strideW + kw) - (int)padW;
            if (ih >= 0 && ih < (int)H && iw >= 0 && iw < (int)W)
                sum += __bfloat162float(input[n*C*H*W + c*H*W + (unsigned int)ih*W + (unsigned int)iw]);
        }
    output[idx] = __float2bfloat16_rn(sum / (float)(kH * kW));
}
