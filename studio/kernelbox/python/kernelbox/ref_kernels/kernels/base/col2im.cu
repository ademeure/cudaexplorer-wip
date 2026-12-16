extern "C" __global__ void k(
    const float *col, float *im,
    unsigned int N, unsigned int C, unsigned int H, unsigned int W,
    unsigned int kH, unsigned int kW, unsigned int dH, unsigned int dW,
    unsigned int pH, unsigned int pW, unsigned int sH, unsigned int sW,
    unsigned int outH, unsigned int outW, unsigned int total
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned int w = idx % W;
    unsigned int h = (idx / W) % H;
    unsigned int c = (idx / (W * H)) % C;
    unsigned int n = idx / (W * H * C);
    float sum = 0.0f;
    for (unsigned int kh = 0; kh < kH; ++kh) {
        int h_pad = (int)h + (int)pH - (int)(kh * dH);
        if (h_pad < 0 || h_pad % (int)sH != 0) continue;
        unsigned int oh = (unsigned int)(h_pad / (int)sH);
        if (oh >= outH) continue;
        for (unsigned int kw = 0; kw < kW; ++kw) {
            int w_pad = (int)w + (int)pW - (int)(kw * dW);
            if (w_pad < 0 || w_pad % (int)sW != 0) continue;
            unsigned int ow = (unsigned int)(w_pad / (int)sW);
            if (ow >= outW) continue;
            unsigned int col_c = (c * kH + kh) * kW + kw;
            unsigned int col_idx = ((n * (C * kH * kW) + col_c)
                                    * outH + oh) * outW + ow;
            sum += col[col_idx];
        }
    }
    im[idx] = sum;
}
