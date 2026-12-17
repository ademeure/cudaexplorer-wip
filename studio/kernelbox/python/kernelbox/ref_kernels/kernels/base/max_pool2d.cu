extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int N, unsigned int C, unsigned int H, unsigned int W,
    unsigned int kH, unsigned int kW, unsigned int strideH, unsigned int strideW,
    unsigned int padH, unsigned int padW, unsigned int dilationH, unsigned int dilationW,
    unsigned int outH_max, unsigned int outW_max, int ceil_mode
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int effH = (kH - 1u) * dilationH + 1u;
    unsigned int effW = (kW - 1u) * dilationW + 1u;
    unsigned int floorH = ((H + (2u * padH) - effH) / strideH) + 1u;
    unsigned int floorW = ((W + (2u * padW) - effW) / strideW) + 1u;
    unsigned int ceilH = ((H + (2u * padH) - effH + strideH - 1u) / strideH) + 1u;
    unsigned int ceilW = ((W + (2u * padW) - effW + strideW - 1u) / strideW) + 1u;
    if (ceilH > 0u && (ceilH - 1u) * strideH >= H + padH) ceilH--;
    if (ceilW > 0u && (ceilW - 1u) * strideW >= W + padW) ceilW--;
    unsigned int outH = ceil_mode ? ceilH : floorH;
    unsigned int outW = ceil_mode ? ceilW : floorW;
    unsigned int total = N * C * outH * outW;
    if (idx >= total) return;
    unsigned int ow = idx % outW, oh = (idx / outW) % outH;
    unsigned int c = (idx / (outW * outH)) % C;
    unsigned int n = idx / (outW * outH * C);
    float best = __int_as_float(0xff800000);
    for (unsigned int kh = 0; kh < kH; kh++)
        for (unsigned int kw = 0; kw < kW; kw++) {
            int ih = (int)(oh*strideH + kh*dilationH) - (int)padH;
            int iw = (int)(ow*strideW + kw*dilationW) - (int)padW;
            if (ih >= 0 && ih < (int)H && iw >= 0 && iw < (int)W) {
                float v = input[n*C*H*W + c*H*W + ih*W + iw];
                if (v > best || v != v) best = v;
            }
        }
    output[idx] = best;
}
