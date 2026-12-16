extern "C" __global__ void k(
    const float *grad_output, float *grad_input,
    unsigned int N, unsigned int C, unsigned int H, unsigned int W,
    unsigned int kH, unsigned int kW, unsigned int sH, unsigned int sW,
    unsigned int pH, unsigned int pW, unsigned int outH, unsigned int outW,
    int count_include_pad, int divisor_override
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * H * W;
    if (idx >= total) return;
    unsigned int iw = idx % W;
    unsigned int ih = (idx / W) % H;
    unsigned int c = (idx / (W * H)) % C;
    unsigned int n = idx / (W * H * C);
    float sum = 0.0f;
    for (unsigned int oh = 0; oh < outH; ++oh) {
        int hs0 = (int)oh * (int)sH - (int)pH;
        int hs1 = hs0 + (int)kH;
        int h0 = hs0 < 0 ? 0 : hs0;
        int h1 = hs1 > (int)H ? (int)H : hs1;
        if ((int)ih < h0 || (int)ih >= h1) continue;
        for (unsigned int ow = 0; ow < outW; ++ow) {
            int ws0 = (int)ow * (int)sW - (int)pW;
            int ws1 = ws0 + (int)kW;
            int w0 = ws0 < 0 ? 0 : ws0;
            int w1 = ws1 > (int)W ? (int)W : ws1;
            if ((int)iw < w0 || (int)iw >= w1) continue;
            int count_h1 = hs1 > (int)(H + pH) ? (int)(H + pH) : hs1;
            int count_w1 = ws1 > (int)(W + pW) ? (int)(W + pW) : ws1;
            unsigned int padded_count = (unsigned int)(count_h1 - hs0)
                                      * (unsigned int)(count_w1 - ws0);
            unsigned int denom = divisor_override > 0
                ? (unsigned int)divisor_override
                : (count_include_pad
                    ? padded_count
                    : (unsigned int)((h1 - h0) * (w1 - w0)));
            if (denom) {
                unsigned int out_idx = ((n * C + c) * outH + oh) * outW + ow;
                sum += grad_output[out_idx] / (float)denom;
            }
        }
    }
    grad_input[idx] = sum;
}
