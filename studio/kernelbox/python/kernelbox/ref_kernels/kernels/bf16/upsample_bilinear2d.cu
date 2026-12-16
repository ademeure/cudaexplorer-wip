#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int N, unsigned int C, unsigned int iH, unsigned int iW,
                             unsigned int oH, unsigned int oW) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * oH * oW;
    if (idx >= total) return;
    unsigned int ow = idx % oW;
    unsigned int oh = (idx / oW) % oH;
    unsigned int c = (idx / (oW * oH)) % C;
    unsigned int n = idx / (oW * oH * C);
    float h_scale = (float)iH / (float)oH;
    float w_scale = (float)iW / (float)oW;
    float h = ((float)oh + 0.5f) * h_scale - 0.5f;
    float w = ((float)ow + 0.5f) * w_scale - 0.5f;
    if (h < 0.0f) h = 0.0f;
    if (w < 0.0f) w = 0.0f;
    int h0 = (int)floorf(h), w0 = (int)floorf(w);
    float hf = h - (float)h0, wf = w - (float)w0;
    int h1 = h0 + 1, w1 = w0 + 1;
    if (h0 < 0) h0 = 0; if (h0 >= (int)iH) h0 = (int)iH - 1;
    if (h1 < 0) h1 = 0; if (h1 >= (int)iH) h1 = (int)iH - 1;
    if (w0 < 0) w0 = 0; if (w0 >= (int)iW) w0 = (int)iW - 1;
    if (w1 < 0) w1 = 0; if (w1 >= (int)iW) w1 = (int)iW - 1;
    unsigned int base = n*C*iH*iW + c*iH*iW;
    float top = (1.0f - wf) * __bfloat162float(input[base + (unsigned int)h0*iW + (unsigned int)w0])
              + wf * __bfloat162float(input[base + (unsigned int)h0*iW + (unsigned int)w1]);
    float bottom = (1.0f - wf) * __bfloat162float(input[base + (unsigned int)h1*iW + (unsigned int)w0])
                 + wf * __bfloat162float(input[base + (unsigned int)h1*iW + (unsigned int)w1]);
    output[idx] = __float2bfloat16_rn((1.0f - hf) * top + hf * bottom);
}
