#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *grad_out,
                             const __nv_bfloat16 *weight,
                             __nv_bfloat16 *grad_in,
                             unsigned int N, unsigned int Ci,
                             unsigned int H, unsigned int W,
                             unsigned int Co,
                             unsigned int kH, unsigned int kW,
                             unsigned int pad,
                             unsigned int outH, unsigned int outW) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * Ci * H * W;
    if (idx >= total) return;
    unsigned int w = idx % W;
    unsigned int h = (idx / W) % H;
    unsigned int c = (idx / (H * W)) % Ci;
    unsigned int n = idx / (Ci * H * W);
    float sum = 0.0f;
    for (unsigned int co = 0; co < Co; co++) {
        for (unsigned int kh = 0; kh < kH; kh++) {
            for (unsigned int kw = 0; kw < kW; kw++) {
                int oh = (int)h + (int)pad - (int)kh;
                int ow = (int)w + (int)pad - (int)kw;
                if (oh >= 0 && oh < (int)outH && ow >= 0 && ow < (int)outW) {
                    float go = __bfloat162float(grad_out[n*Co*outH*outW + co*outH*outW + (unsigned int)oh*outW + (unsigned int)ow]);
                    float wt = __bfloat162float(weight[co*Ci*kH*kW + c*kH*kW + kh*kW + kw]);
                    sum = fmaf(go, wt, sum);
                }
            }
        }
    }
    grad_in[idx] = __float2bfloat16_rn(sum);
}
