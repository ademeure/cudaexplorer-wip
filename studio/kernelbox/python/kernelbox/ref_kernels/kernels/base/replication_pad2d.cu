extern "C" __global__ void aten_replication_pad2d(
    const float *input, float *output,
    unsigned int N, unsigned int C, unsigned int H, unsigned int W,
    unsigned int outH, unsigned int outW,
    unsigned int padT, unsigned int padL
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * outH * outW;
    if (idx >= total) return;
    unsigned int ow = idx % outW;
    unsigned int oh = (idx / outW) % outH;
    unsigned int c = (idx / (outW * outH)) % C;
    unsigned int n = idx / (outW * outH * C);
    int ih = (int)oh - (int)padT;
    int iw = (int)ow - (int)padL;
    if (ih < 0) ih = 0; if (ih >= (int)H) ih = H - 1;
    if (iw < 0) iw = 0; if (iw >= (int)W) iw = W - 1;
    output[idx] = input[n*C*H*W + c*H*W + ih*W + iw];
}
