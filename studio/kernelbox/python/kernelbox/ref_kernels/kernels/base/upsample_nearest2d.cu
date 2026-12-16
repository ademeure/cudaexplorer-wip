extern "C" __global__ void aten_upsample_nearest2d(
    const float *input, float *output,
    unsigned int N, unsigned int C, unsigned int iH, unsigned int iW,
    unsigned int oH, unsigned int oW,
    int use_scale_factors, float scale_h, float scale_w
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * oH * oW;
    if (idx >= total) return;
    unsigned int ow = idx % oW;
    unsigned int oh = (idx / oW) % oH;
    unsigned int c = (idx / (oW * oH)) % C;
    unsigned int n = idx / (oW * oH * C);
    float h_scale = use_scale_factors ? (1.0f / scale_h) : ((float)iH / (float)oH);
    float w_scale = use_scale_factors ? (1.0f / scale_w) : ((float)iW / (float)oW);
    unsigned int ih = (unsigned int)floorf((float)oh * h_scale);
    unsigned int iw = (unsigned int)floorf((float)ow * w_scale);
    if (ih >= iH) ih = iH - 1;
    if (iw >= iW) iw = iW - 1;
    output[idx] = input[n*C*iH*iW + c*iH*iW + ih*iW + iw];
}
