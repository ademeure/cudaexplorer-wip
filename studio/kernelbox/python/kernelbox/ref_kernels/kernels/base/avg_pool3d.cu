extern "C" __global__ void aten_avg_pool3d(
    const float *input, float *output,
    unsigned int N, unsigned int C, unsigned int D, unsigned int H, unsigned int W,
    unsigned int KD, unsigned int KH, unsigned int KW,
    unsigned int SD, unsigned int SH, unsigned int SW,
    unsigned int PD, unsigned int PH, unsigned int PW,
    unsigned int OD_max, unsigned int OH_max, unsigned int OW_max,
    int ceil_mode, int count_include_pad, int divisor_override
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int floorD = ((D + (2u * PD) - KD) / SD) + 1u;
    unsigned int floorH = ((H + (2u * PH) - KH) / SH) + 1u;
    unsigned int floorW = ((W + (2u * PW) - KW) / SW) + 1u;
    unsigned int ceilD = ((D + (2u * PD) - KD + SD - 1u) / SD) + 1u;
    unsigned int ceilH = ((H + (2u * PH) - KH + SH - 1u) / SH) + 1u;
    unsigned int ceilW = ((W + (2u * PW) - KW + SW - 1u) / SW) + 1u;
    if (ceilD > 0u && (ceilD - 1u) * SD >= D + PD) ceilD--;
    if (ceilH > 0u && (ceilH - 1u) * SH >= H + PH) ceilH--;
    if (ceilW > 0u && (ceilW - 1u) * SW >= W + PW) ceilW--;
    unsigned int OD = ceil_mode ? ceilD : floorD;
    unsigned int OH = ceil_mode ? ceilH : floorH;
    unsigned int OW = ceil_mode ? ceilW : floorW;
    unsigned int total = N * C * OD * OH * OW;
    if (idx >= total) return;
    unsigned int ow = idx % OW; unsigned int oh = (idx / OW) % OH;
    unsigned int od = (idx / (OW * OH)) % OD;
    unsigned int c = (idx / (OW * OH * OD)) % C;
    unsigned int n = idx / (OW * OH * OD * C);
    int rawD = (int)(od * SD) - (int)PD;
    int rawH = (int)(oh * SH) - (int)PH;
    int rawW = (int)(ow * SW) - (int)PW;
    int poolDEnd = rawD + (int)KD;
    int poolHEnd = rawH + (int)KH;
    int poolWEnd = rawW + (int)KW;
    int countDEnd = poolDEnd < (int)(D + PD) ? poolDEnd : (int)(D + PD);
    int countHEnd = poolHEnd < (int)(H + PH) ? poolHEnd : (int)(H + PH);
    int countWEnd = poolWEnd < (int)(W + PW) ? poolWEnd : (int)(W + PW);
    unsigned int padded_count = (unsigned int)(countDEnd - rawD)
                              * (unsigned int)(countHEnd - rawH)
                              * (unsigned int)(countWEnd - rawW);
    float sum = 0.0f;
    unsigned int count = 0;
    for (unsigned int kd = 0; kd < KD; kd++)
        for (unsigned int kh = 0; kh < KH; kh++)
            for (unsigned int kw = 0; kw < KW; kw++) {
                int id = rawD + (int)kd;
                int ih = rawH + (int)kh;
                int iw = rawW + (int)kw;
                if (id >= 0 && id < (int)D && ih >= 0 && ih < (int)H &&
                    iw >= 0 && iw < (int)W) {
                    sum += input[n*C*D*H*W + c*D*H*W + id*H*W + ih*W + iw];
                    count++;
                }
            }
    unsigned int denom = divisor_override > 0
        ? (unsigned int)divisor_override
        : (count_include_pad ? padded_count : count);
    output[idx] = denom ? sum / (float)denom : 0.0f;
}
