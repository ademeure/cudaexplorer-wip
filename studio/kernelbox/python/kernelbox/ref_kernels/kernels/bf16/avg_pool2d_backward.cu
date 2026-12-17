#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *grad_output,
                             __nv_bfloat16 *grad_input,
                             unsigned int N, unsigned int C, unsigned int H, unsigned int W,
                             unsigned int outH, unsigned int outW) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * H * W;
    if (idx >= total) return;
    unsigned int iw = idx % W;
    unsigned int ih = (idx / W) % H;
    unsigned int c = (idx / (W * H)) % C;
    unsigned int n = idx / (W * H * C);
    if (ih >= outH * 2 || iw >= outW * 2) {
        grad_input[idx] = __float2bfloat16(0.0f);
    } else {
        unsigned int oh = ih >> 1;
        unsigned int ow = iw >> 1;
        float g = __bfloat162float(grad_output[n*C*outH*outW + c*outH*outW + oh*outW + ow]);
        grad_input[idx] = __float2bfloat16_rn(g * 0.25f);
    }
}
