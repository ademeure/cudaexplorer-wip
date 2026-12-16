#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *grad_output,
                             const long *indices,
                             __nv_bfloat16 *grad_input,
                             unsigned int total_out,
                             unsigned int C,
                             unsigned int H,
                             unsigned int W,
                             unsigned int outH,
                             unsigned int outW,
                             unsigned int kH,
                             unsigned int kW) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_out) return;
    unsigned int ow = idx % outW;
    unsigned int oh = (idx / outW) % outH;
    unsigned int c = (idx / (outH * outW)) % C;
    unsigned int n = idx / (C * outH * outW);
    unsigned int base = (n * C + c) * H * W + (oh * kH) * W + ow * kW;
    __nv_bfloat16 z = __float2bfloat16(0.0f);
    for (unsigned int dh = 0; dh < kH; ++dh) {
        unsigned int row_base = base + dh * W;
        for (unsigned int dw = 0; dw < kW; ++dw) {
            grad_input[row_base + dw] = z;
        }
    }
    unsigned int spatial = (unsigned int)indices[idx];
    grad_input[(n * C + c) * H * W + spatial] = grad_output[idx];
}
