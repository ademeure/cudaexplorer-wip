#include <cuda_bf16.h>
#ifndef KH
#define KH 2
#endif
#ifndef KW
#define KW 2
#endif
#ifndef SH
#define SH 2
#endif
#ifndef SW
#define SW 2
#endif
#ifndef PH
#define PH 0
#endif
#ifndef PW
#define PW 0
#endif
#ifndef OUT_H
#define OUT_H 1
#endif
#ifndef OUT_W
#define OUT_W 1
#endif
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int N, unsigned int C, unsigned int H, unsigned int W) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * OUT_H * OUT_W;
    if (idx >= total) return;
    unsigned int ow = idx % OUT_W, oh = (idx / OUT_W) % OUT_H;
    unsigned int c = (idx / (OUT_W * OUT_H)) % C;
    unsigned int n = idx / (OUT_W * OUT_H * C);
    float sum = 0.0f;
    #pragma unroll
    for (unsigned int kh = 0; kh < KH; kh++) {
        #pragma unroll
        for (unsigned int kw = 0; kw < KW; kw++) {
            int ih = (int)(oh * SH + kh) - (int)PH;
            int iw = (int)(ow * SW + kw) - (int)PW;
            if (ih >= 0 && ih < (int)H && iw >= 0 && iw < (int)W)
                sum += __bfloat162float(input[n*C*H*W + c*H*W + (unsigned int)ih*W + (unsigned int)iw]);
        }
    }
    output[idx] = __float2bfloat16_rn(sum / (float)(KH * KW));
}
