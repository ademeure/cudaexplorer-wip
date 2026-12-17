#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int N, unsigned int C, unsigned int D,
                             unsigned int H, unsigned int W,
                             unsigned int oD, unsigned int oH, unsigned int oW) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * oD * oH * oW;
    if (idx >= total) return;
    unsigned int ow = idx % oW, oh = (idx / oW) % oH, od = (idx / (oW * oH)) % oD;
    unsigned int c = (idx / (oW * oH * oD)) % C;
    unsigned int n = idx / (oW * oH * oD * C);
    unsigned int d0 = od * D / oD, d1 = ((od + 1) * D + oD - 1) / oD;
    unsigned int h0 = oh * H / oH, h1 = ((oh + 1) * H + oH - 1) / oH;
    unsigned int w0 = ow * W / oW, w1 = ((ow + 1) * W + oW - 1) / oW;
    float sum = 0.0f; unsigned int count = 0;
    for (unsigned int d = d0; d < d1; d++)
        for (unsigned int h = h0; h < h1; h++)
            for (unsigned int w = w0; w < w1; w++) {
                sum += __bfloat162float(input[n*C*D*H*W + c*D*H*W + d*H*W + h*W + w]);
                count++;
            }
    output[idx] = __float2bfloat16_rn(sum / (float)count);
}
