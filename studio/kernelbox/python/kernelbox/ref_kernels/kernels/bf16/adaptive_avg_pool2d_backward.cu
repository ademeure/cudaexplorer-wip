#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *grad_output,
                             __nv_bfloat16 *grad_input,
                             unsigned int N, unsigned int C,
                             unsigned int H, unsigned int W,
                             unsigned int outH, unsigned int outW) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * H * W;
    if (idx >= total) return;
    unsigned int iw = idx % W, ih = (idx / W) % H;
    unsigned int c = (idx / (W * H)) % C;
    unsigned int n = idx / (W * H * C);
    float sum = 0.0f;
    for (unsigned int oh = 0; oh < outH; oh++) {
        unsigned int h_start = oh * H / outH, h_end = ((oh + 1) * H + outH - 1) / outH;
        if (ih < h_start || ih >= h_end) continue;
        for (unsigned int ow = 0; ow < outW; ow++) {
            unsigned int w_start = ow * W / outW, w_end = ((ow + 1) * W + outW - 1) / outW;
            if (iw < w_start || iw >= w_end) continue;
            unsigned int count = (h_end - h_start) * (w_end - w_start);
            sum += __bfloat162float(grad_output[n*C*outH*outW + c*outH*outW + oh*outW + ow]) / (float)count;
        }
    }
    grad_input[idx] = __float2bfloat16_rn(sum);
}
