#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int N, unsigned int C, unsigned int H, unsigned int W,
                             unsigned int outH, unsigned int outW) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * outH * outW;
    if (idx >= total) return;
    unsigned int ow = idx % outW, oh = (idx / outW) % outH;
    unsigned int c = (idx / (outW * outH)) % C;
    unsigned int n = idx / (outW * outH * C);
    unsigned int h0 = oh * H / outH, h1 = ((oh + 1) * H + outH - 1) / outH;
    unsigned int w0 = ow * W / outW, w1 = ((ow + 1) * W + outW - 1) / outW;
    float sum = 0.0f; unsigned int count = 0;
    for (unsigned int h = h0; h < h1; h++)
        for (unsigned int w = w0; w < w1; w++) { sum += __bfloat162float(input[n*C*H*W + c*H*W + h*W + w]); count++; }
    output[idx] = __float2bfloat16_rn(sum / (float)count);
}
