#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int N, unsigned int C,
                             unsigned int D, unsigned int H, unsigned int W,
                             unsigned int KD, unsigned int KH, unsigned int KW,
                             unsigned int SD, unsigned int SH, unsigned int SW,
                             unsigned int OD, unsigned int OH, unsigned int OW) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * OD * OH * OW;
    if (idx >= total) return;
    unsigned int ow = idx % OW, oh = (idx / OW) % OH, od = (idx / (OW * OH)) % OD;
    unsigned int c = (idx / (OW * OH * OD)) % C;
    unsigned int n = idx / (OW * OH * OD * C);
    float best = __int_as_float(0xff800000);
    for (unsigned int kd = 0; kd < KD; kd++) {
        for (unsigned int kh = 0; kh < KH; kh++) {
            for (unsigned int kw = 0; kw < KW; kw++) {
                unsigned int id = od * SD + kd;
                unsigned int ih = oh * SH + kh;
                unsigned int iw = ow * SW + kw;
                float v = __bfloat162float(input[n*C*D*H*W + c*D*H*W + id*H*W + ih*W + iw]);
                best = fmaxf(best, v);
            }
        }
    }
    output[idx] = __float2bfloat16_rn(best);
}
