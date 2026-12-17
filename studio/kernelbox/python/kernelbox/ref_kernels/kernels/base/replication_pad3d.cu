extern "C" __global__ void aten_replication_pad3d(
    const float *input, float *output,
    unsigned int N, unsigned int C, unsigned int D, unsigned int H, unsigned int W,
    unsigned int oD, unsigned int oH, unsigned int oW,
    unsigned int padL, unsigned int padT, unsigned int padF
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * oD * oH * oW;
    if (idx >= total) return;
    unsigned int ow = idx % oW, oh = (idx / oW) % oH, od = (idx / (oW*oH)) % oD;
    unsigned int c = (idx / (oW*oH*oD)) % C;
    unsigned int n = idx / (oW*oH*oD*C);
    int id = (int)od-(int)padF, ih = (int)oh-(int)padT, iw = (int)ow-(int)padL;
    if (id < 0) id = 0; if (id >= (int)D) id = D-1;
    if (ih < 0) ih = 0; if (ih >= (int)H) ih = H-1;
    if (iw < 0) iw = 0; if (iw >= (int)W) iw = W-1;
    output[idx] = input[n*C*D*H*W + c*D*H*W + id*H*W + ih*W + iw];
}
