extern "C" __global__ void k(
    const float *input, const float *weight, const float *bias, float *output,
    unsigned int N, unsigned int C_in, unsigned int H, unsigned int W,
    unsigned int C_out, unsigned int kH, unsigned int kW,
    unsigned int padH, unsigned int padW, unsigned int strideH, unsigned int strideW,
    unsigned int outH, unsigned int outW
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C_out * outH * outW;
    unsigned int ow = idx % outW, oh = (idx / outW) % outH;
    unsigned int oc = (idx / (outW * outH)) % C_out;
    unsigned int n = idx / (outW * outH * C_out);
    float sum;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(sum) : "l"(bias + oc));
    for (unsigned int ic = 0; ic < C_in; ic++)
    for (unsigned int kh = 0; kh < kH; kh++)
    for (unsigned int kw = 0; kw < kW; kw++) {
        int ih = (int)(oh * strideH + kh) - (int)padH;
        int iw = (int)(ow * strideW + kw) - (int)padW;
        if (ih >= 0 && ih < (int)H && iw >= 0 && iw < (int)W) {
            float a, b;
            asm volatile("ld.global.b32 %0, [%1];" : "=f"(a)
                : "l"(input + n*C_in*H*W + ic*H*W + ih*W + iw));
            asm volatile("ld.global.b32 %0, [%1];" : "=f"(b)
                : "l"(weight + oc*C_in*kH*kW + ic*kH*kW + kh*kW + kw));
            asm("fma.rn.f32 %0, %1, %2, %0;" : "+f"(sum) : "f"(a), "f"(b));
        }
    }
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + idx), "f"(sum));
}
