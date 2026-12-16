#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             const __nv_bfloat16 *weight,
                             const __nv_bfloat16 *bias,
                             __nv_bfloat16 *output,
                             unsigned int N, unsigned int C_in,
                             unsigned int H, unsigned int W,
                             unsigned int C_out,
                             unsigned int kH, unsigned int kW,
                             unsigned int padH, unsigned int padW,
                             unsigned int strideH, unsigned int strideW,
                             unsigned int outH, unsigned int outW) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C_out * outH * outW;
    if (idx >= total) return;
    unsigned int ow = idx % outW;
    unsigned int oh = (idx / outW) % outH;
    unsigned int oc = (idx / (outW * outH)) % C_out;
    unsigned int n = idx / (outW * outH * C_out);
    float sum = __bfloat162float(bias[oc]);
    for (unsigned int ic = 0; ic < C_in; ic++) {
        for (unsigned int kh = 0; kh < kH; kh++) {
            for (unsigned int kw = 0; kw < kW; kw++) {
                int ih = (int)(oh * strideH + kh) - (int)padH;
                int iw = (int)(ow * strideW + kw) - (int)padW;
                if (ih >= 0 && ih < (int)H && iw >= 0 && iw < (int)W) {
                    float x = __bfloat162float(input[n*C_in*H*W + ic*H*W + (unsigned int)ih*W + (unsigned int)iw]);
                    float w = __bfloat162float(weight[oc*C_in*kH*kW + ic*kH*kW + kh*kW + kw]);
                    sum = fmaf(x, w, sum);
                }
            }
        }
    }
    output[idx] = __float2bfloat16_rn(sum);
}
