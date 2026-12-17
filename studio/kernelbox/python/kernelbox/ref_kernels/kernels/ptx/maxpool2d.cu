extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int N, unsigned int C, unsigned int H, unsigned int W,
    unsigned int kH, unsigned int kW, unsigned int strideH, unsigned int strideW,
    unsigned int padH, unsigned int padW, unsigned int outH, unsigned int outW
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * outH * outW;
    if (idx >= total) return;  // _NO_ALIGN dims: block-rounded launch has a tail
    unsigned int ow = idx % outW, oh = (idx / outW) % outH;
    unsigned int c = (idx / (outW * outH)) % C;
    unsigned int n = idx / (outW * outH * C);
    float best;
    asm("mov.b32 %0, 0xff800000;" : "=f"(best));
    for (unsigned int kh = 0; kh < kH; kh++)
    for (unsigned int kw = 0; kw < kW; kw++) {
        int ih = (int)(oh*strideH+kh)-(int)padH, iw = (int)(ow*strideW+kw)-(int)padW;
        if (ih >= 0 && ih < (int)H && iw >= 0 && iw < (int)W) {
            float v;
            asm volatile("ld.global.b32 %0, [%1];" : "=f"(v)
                : "l"(input + n*C*H*W + c*H*W + ih*W + iw));
            asm("max.NaN.f32 %0, %0, %1;" : "+f"(best) : "f"(v));
        }
    }
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + idx), "f"(best));
}
