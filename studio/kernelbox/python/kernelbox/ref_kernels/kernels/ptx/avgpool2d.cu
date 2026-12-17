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
    float sum = 0.0f; int count = 0;
    for (unsigned int kh = 0; kh < kH; kh++)
    for (unsigned int kw = 0; kw < kW; kw++) {
        int ih = (int)(oh*strideH+kh)-(int)padH, iw = (int)(ow*strideW+kw)-(int)padW;
        if (ih >= 0 && ih < (int)H && iw >= 0 && iw < (int)W) {
            float x;
            asm volatile("ld.global.b32 %0, [%1];" : "=f"(x)
                : "l"(input + n*C*H*W + c*H*W + ih*W + iw));
            asm("add.rn.f32 %0, %0, %1;" : "+f"(sum) : "f"(x));
            count++;
        }
    }
    float out;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(sum), "f"((float)count));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + idx), "f"(out));
}
