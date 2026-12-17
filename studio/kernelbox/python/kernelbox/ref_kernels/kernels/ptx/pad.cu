extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int H, unsigned int W, unsigned int outH, unsigned int outW,
    unsigned int padTop, unsigned int padLeft, float value, unsigned int batch_stride
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int ow = idx % outW, oh = (idx / outW) % outH;
    unsigned int n = idx / (outH * outW);
    int ih = (int)oh - (int)padTop, iw = (int)ow - (int)padLeft;
    float v;
    if (ih >= 0 && ih < (int)H && iw >= 0 && iw < (int)W) {
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(input + n * H * W + ih * W + iw));
    } else {
        v = value;
    }
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + idx), "f"(v));
}
