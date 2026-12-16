extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int N, unsigned int C, unsigned int H, unsigned int W,
    unsigned int kH, unsigned int kW, unsigned int strideH, unsigned int strideW,
    unsigned int padH, unsigned int padW, unsigned int outH_max, unsigned int outW_max,
    int ceil_mode, int count_include_pad, int divisor_override
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int floorH = ((H + (2u * padH) - kH) / strideH) + 1u;
    unsigned int floorW = ((W + (2u * padW) - kW) / strideW) + 1u;
    unsigned int ceilH = ((H + (2u * padH) - kH + strideH - 1u) / strideH) + 1u;
    unsigned int ceilW = ((W + (2u * padW) - kW + strideW - 1u) / strideW) + 1u;
    if (ceilH > 0u && (ceilH - 1u) * strideH >= H + padH) ceilH--;
    if (ceilW > 0u && (ceilW - 1u) * strideW >= W + padW) ceilW--;
    unsigned int outH = ceil_mode ? ceilH : floorH;
    unsigned int outW = ceil_mode ? ceilW : floorW;
    unsigned int total = N * C * outH * outW;
    if (idx >= total) return;
    unsigned int ow = idx % outW, oh = (idx / outW) % outH;
    unsigned int c = (idx / (outW * outH)) % C;
    unsigned int n = idx / (outW * outH * C);
    int rawH = (int)(oh * strideH) - (int)padH;
    int rawW = (int)(ow * strideW) - (int)padW;
    int poolHEnd = rawH + (int)kH;
    int poolWEnd = rawW + (int)kW;
    int countHEnd = poolHEnd < (int)(H + padH) ? poolHEnd : (int)(H + padH);
    int countWEnd = poolWEnd < (int)(W + padW) ? poolWEnd : (int)(W + padW);
    unsigned int padded_count = (unsigned int)(countHEnd - rawH)
                              * (unsigned int)(countWEnd - rawW);
    float sum = 0.0f;
    unsigned int count = 0;
    for (unsigned int kh = 0; kh < kH; kh++)
        for (unsigned int kw = 0; kw < kW; kw++) {
            int ih = rawH + (int)kh, iw = rawW + (int)kw;
            if (ih >= 0 && ih < (int)H && iw >= 0 && iw < (int)W) {
                sum += input[n*C*H*W + c*H*W + ih*W + iw];
                count++;
            }
        }
    unsigned int denom = divisor_override > 0
        ? (unsigned int)divisor_override
        : (count_include_pad ? padded_count : count);
    output[idx] = denom ? sum / (float)denom : 0.0f;
}
