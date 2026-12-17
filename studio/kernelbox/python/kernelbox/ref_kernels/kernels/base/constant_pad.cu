extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int H, unsigned int W, unsigned int outH, unsigned int outW,
    unsigned int padTop, unsigned int padLeft, float value, unsigned int batch_stride
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_stride) return;
    unsigned int ow = idx % outW, oh = (idx / outW) % outH;
    unsigned int n = idx / (outH * outW);
    int ih = (int)oh - (int)padTop, iw = (int)ow - (int)padLeft;
    output[idx] = (ih >= 0 && ih < (int)H && iw >= 0 && iw < (int)W)
        ? input[n * H * W + ih * W + iw] : value;
}
