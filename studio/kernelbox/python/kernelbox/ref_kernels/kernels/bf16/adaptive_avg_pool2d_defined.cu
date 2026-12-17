#include <cuda_bf16.h>
#ifndef TILE_H
#define TILE_H 1
#endif
#ifndef TILE_W
#define TILE_W 1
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
    unsigned int base = n*C*H*W + c*H*W + (oh * TILE_H) * W + (ow * TILE_W);
    float sum = 0.0f;
    #pragma unroll
    for (unsigned int dh = 0; dh < TILE_H; dh++) {
        #pragma unroll
        for (unsigned int dw = 0; dw < TILE_W; dw++) {
            sum += __bfloat162float(input[base + dh * W + dw]);
        }
    }
    output[idx] = __float2bfloat16_rn(sum / (float)(TILE_H * TILE_W));
}
