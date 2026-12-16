#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             float *output,
                             unsigned int N, unsigned int out_N) {
    unsigned int kidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (kidx >= out_N) return;
    float re = 0.0f, im = 0.0f;
    float angle_base = -6.2831853071795864769f * (float)kidx / (float)N;
    for (unsigned int n = 0; n < N; n++) {
        float angle = angle_base * (float)n;
        float x = __bfloat162float(input[n]);
        re = fmaf(x, cosf(angle), re);
        im = fmaf(x, sinf(angle), im);
    }
    if (kidx == 0u || (((N & 1u) == 0u) && (2u * kidx) == N)) im = 0.0f;
    output[2 * kidx] = re;
    output[2 * kidx + 1] = im;
}
