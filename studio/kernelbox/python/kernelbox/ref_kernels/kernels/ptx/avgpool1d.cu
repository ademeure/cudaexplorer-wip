extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int N, unsigned int C, unsigned int L,
    unsigned int kL, unsigned int stride, unsigned int pad, unsigned int outL
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = N * C * outL;
    unsigned int ol = idx % outL;
    unsigned int c = (idx / outL) % C;
    unsigned int n = idx / (outL * C);
    float sum = 0.0f;
    for (unsigned int k = 0; k < kL; k++) {
        int il = (int)(ol * stride + k) - (int)pad;
        if (il >= 0 && il < (int)L) {
            float x;
            asm volatile("ld.global.b32 %0, [%1];" : "=f"(x) : "l"(input + n*C*L + c*L + il));
            asm("add.rn.f32 %0, %0, %1;" : "+f"(sum) : "f"(x));
        }
    }
    float out;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(sum), "f"((float)kL));
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + idx), "f"(out));
}
