extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int N, unsigned int C, unsigned int H, unsigned int W,
    unsigned int outH, unsigned int outW
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * outH * outW;
    if (idx >= total) return;  // _NO_ALIGN dims: block-rounded launch has a tail
    unsigned int ow = idx % outW, oh = (idx / outW) % outH;
    unsigned int c = (idx / (outW * outH)) % C;
    unsigned int n = idx / (outW * outH * C);
    // aten adaptive windows: start = floor(i*L/outL), end = CEIL((i+1)*L/outL)
    // — floor'ing the end drops rows/cols whenever outL doesn't divide L.
    unsigned int h0 = oh*H/outH, h1 = ((oh+1)*H + outH - 1)/outH;
    unsigned int w0 = ow*W/outW, w1 = ((ow+1)*W + outW - 1)/outW;
    float sum = 0.0f; int count = 0;
    for (unsigned int h = h0; h < h1; h++)
    for (unsigned int w = w0; w < w1; w++) {
        float v;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(input + n*C*H*W + c*H*W + h*W + w));
        asm("add.rn.f32 %0, %0, %1;" : "+f"(sum) : "f"(v));
        count++;
    }
    float out;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(sum), "f"((float)count));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + idx), "f"(out));
}
