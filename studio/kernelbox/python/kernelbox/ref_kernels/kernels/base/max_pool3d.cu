extern "C" __global__ void aten_max_pool3d(
    const float *input, float *output,
    unsigned int N, unsigned int C, unsigned int D, unsigned int H, unsigned int W,
    unsigned int KD, unsigned int KH, unsigned int KW,
    unsigned int SD, unsigned int SH, unsigned int SW,
    unsigned int PD, unsigned int PH, unsigned int PW,
    unsigned int DD, unsigned int DH, unsigned int DW,
    unsigned int OD_max, unsigned int OH_max, unsigned int OW_max,
    int ceil_mode
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int effD = (KD - 1u) * DD + 1u;
    unsigned int effH = (KH - 1u) * DH + 1u;
    unsigned int effW = (KW - 1u) * DW + 1u;
    unsigned int floorD = ((D + (2u * PD) - effD) / SD) + 1u;
    unsigned int floorH = ((H + (2u * PH) - effH) / SH) + 1u;
    unsigned int floorW = ((W + (2u * PW) - effW) / SW) + 1u;
    unsigned int ceilD = ((D + (2u * PD) - effD + SD - 1u) / SD) + 1u;
    unsigned int ceilH = ((H + (2u * PH) - effH + SH - 1u) / SH) + 1u;
    unsigned int ceilW = ((W + (2u * PW) - effW + SW - 1u) / SW) + 1u;
    if (ceilD > 0u && (ceilD - 1u) * SD >= D + PD) ceilD--;
    if (ceilH > 0u && (ceilH - 1u) * SH >= H + PH) ceilH--;
    if (ceilW > 0u && (ceilW - 1u) * SW >= W + PW) ceilW--;
    unsigned int OD = ceil_mode ? ceilD : floorD;
    unsigned int OH = ceil_mode ? ceilH : floorH;
    unsigned int OW = ceil_mode ? ceilW : floorW;
    unsigned int total = N * C * OD * OH * OW;
    if (idx >= total) return;
    unsigned int ow = idx % OW, oh = (idx / OW) % OH, od = (idx / (OW*OH)) % OD;
    unsigned int c = (idx / (OW*OH*OD)) % C;
    unsigned int n = idx / (OW*OH*OD*C);
    float best = __int_as_float(0xff800000);
    for (unsigned int kd = 0; kd < KD; kd++)
        for (unsigned int kh = 0; kh < KH; kh++)
            for (unsigned int kw = 0; kw < KW; kw++) {
                int id = (int)(od*SD + kd*DD) - (int)PD;
                int ih = (int)(oh*SH + kh*DH) - (int)PH;
                int iw = (int)(ow*SW + kw*DW) - (int)PW;
                if (id >= 0 && id < (int)D && ih >= 0 && ih < (int)H &&
                    iw >= 0 && iw < (int)W) {
                    float v = input[n*C*D*H*W + c*D*H*W + id*H*W + ih*W + iw];
                    if (v > best || v != v) best = v;
                }
            }
    output[idx] = best;
}
