#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int N, unsigned int C, unsigned int D,
                             unsigned int H, unsigned int W,
                             unsigned int oD, unsigned int oH, unsigned int oW,
                             unsigned int pad) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * oD * oH * oW;
    if (idx >= total) return;
    unsigned int ow = idx % oW, oh = (idx / oW) % oH, od = (idx / (oW * oH)) % oD;
    unsigned int c = (idx / (oW * oH * oD)) % C;
    unsigned int n = idx / (oW * oH * oD * C);
    int id = (int)od - (int)pad, ih = (int)oh - (int)pad, iw = (int)ow - (int)pad;
    if (id < 0) id = -id; if (id >= (int)D) id = 2 * (int)D - id - 2;
    if (ih < 0) ih = -ih; if (ih >= (int)H) ih = 2 * (int)H - ih - 2;
    if (iw < 0) iw = -iw; if (iw >= (int)W) iw = 2 * (int)W - iw - 2;
    output[idx] = input[n*C*D*H*W + c*D*H*W + (unsigned int)id*H*W + (unsigned int)ih*W + (unsigned int)iw];
}
