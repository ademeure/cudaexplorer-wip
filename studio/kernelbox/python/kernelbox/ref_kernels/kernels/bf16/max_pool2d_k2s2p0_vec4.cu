#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             __nv_bfloat16 *output,
                             unsigned int N, unsigned int C,
                             unsigned int H, unsigned int W) {
    unsigned int outH = H >> 1;
    unsigned int outW = W >> 1;
    unsigned int ow_groups = (outW + 3u) >> 2;
    unsigned int unit = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total_units = N * C * outH * ow_groups;
    if (unit >= total_units) return;
    unsigned int og = unit % ow_groups;
    unsigned int oh = (unit / ow_groups) % outH;
    unsigned int c = (unit / (ow_groups * outH)) % C;
    unsigned int n = unit / (ow_groups * outH * C);
    unsigned int ow = og << 2;
    unsigned int iw = ow << 1;
    unsigned int base = n*C*H*W + c*H*W + (oh << 1) * W + iw;
    unsigned int out_base = n*C*outH*outW + c*outH*outW + oh*outW + ow;
    if (ow + 3u < outW) {
        unsigned int a0, a1, a2, a3, b0, b1, b2, b3;
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "l"(input + base));
        asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                     : "l"(input + base + W));
        __nv_bfloat162 ap0 = *(__nv_bfloat162*)&a0, ap1 = *(__nv_bfloat162*)&a1;
        __nv_bfloat162 ap2 = *(__nv_bfloat162*)&a2, ap3 = *(__nv_bfloat162*)&a3;
        __nv_bfloat162 bp0 = *(__nv_bfloat162*)&b0, bp1 = *(__nv_bfloat162*)&b1;
        __nv_bfloat162 bp2 = *(__nv_bfloat162*)&b2, bp3 = *(__nv_bfloat162*)&b3;
        float v0 = fmaxf(fmaxf(__low2float(ap0), __high2float(ap0)), fmaxf(__low2float(bp0), __high2float(bp0)));
        float v1 = fmaxf(fmaxf(__low2float(ap1), __high2float(ap1)), fmaxf(__low2float(bp1), __high2float(bp1)));
        float v2 = fmaxf(fmaxf(__low2float(ap2), __high2float(ap2)), fmaxf(__low2float(bp2), __high2float(bp2)));
        float v3 = fmaxf(fmaxf(__low2float(ap3), __high2float(ap3)), fmaxf(__low2float(bp3), __high2float(bp3)));
        __nv_bfloat162 q0 = __floats2bfloat162_rn(v0, v1);
        __nv_bfloat162 q1 = __floats2bfloat162_rn(v2, v3);
        unsigned int o0 = *(unsigned int*)&q0, o1 = *(unsigned int*)&q1;
        asm volatile("st.global.v2.b32 [%0], {%1,%2};" :: "l"(output + out_base), "r"(o0), "r"(o1));
    } else {
        for (unsigned int k = 0; k < 4u && ow + k < outW; k++) {
            unsigned int ib = base + (k << 1);
            float best = fmaxf(
                fmaxf(__bfloat162float(input[ib]), __bfloat162float(input[ib + 1])),
                fmaxf(__bfloat162float(input[ib + W]), __bfloat162float(input[ib + W + 1])));
            output[out_base + k] = __float2bfloat16_rn(best);
        }
    }
}
