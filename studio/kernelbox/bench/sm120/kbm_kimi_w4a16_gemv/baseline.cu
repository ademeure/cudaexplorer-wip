// kbm_kimi_w4a16_gemv baseline: out[M, N] = x[M, K] @ W, W[k, n] =
// (q[k, n] - zeros[k / 128, n]) * scales[k / 128, n], q the 4-bit codes
// packed two per byte along K (w_q[k / 2, n], even k in the low nibble).
// bf16 in and out, f32 accumulation.
//
// A CTA owns 64 columns and MT = 8 rows of x. Its 1024 threads are 16
// K-slices x 64 columns: a thread walks every 16th group of 128 k for one
// column, dequantizes each byte into two weights and multiplies them into
// its 8 rows; the 16 slices' partial sums are added in shared memory in a
// fixed order (deterministic). x is read straight from global memory: one
// address per warp, served from L1/L2. CUDA cores only, no tensor cores.

#include <cuda_bf16.h>
#include <stdint.h>

#define NC 64
#define KS 16
#define MT 8
#define GROUP 128

extern "C" __global__ void __launch_bounds__(NC * KS)
kbm_kimi_w4a16_gemv(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w_q,
                 const __nv_bfloat16* __restrict__ scales,
                 const __nv_bfloat16* __restrict__ zeros, __nv_bfloat16* __restrict__ out,
                 int M, int N, int K)
{
    __shared__ float part[KS][MT][NC];
    const int c = threadIdx.x % NC, s = threadIdx.x / NC;
    const int n = blockIdx.x * NC + c;
    const int m0 = blockIdx.y * MT;
    const int rows = min(MT, M - m0);
    const int groups = K / GROUP;
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m)
        acc[m] = 0.f;
    if (n < N) {
        for (int g = s; g < groups; g += KS) {
            const float sc = __bfloat162float(scales[(size_t)g * N + n]);
            const float zp = __bfloat162float(zeros[(size_t)g * N + n]);
            const uint8_t* wp = w_q + (size_t)g * (GROUP / 2) * N + n;
            const __nv_bfloat162* xp =
                reinterpret_cast<const __nv_bfloat162*>(x + (size_t)m0 * K + g * GROUP);
#pragma unroll 8
            for (int j = 0; j < GROUP / 2; ++j) {
                const unsigned b = wp[(size_t)j * N];
                const float w0 = ((float)(b & 15u) - zp) * sc;
                const float w1 = ((float)(b >> 4) - zp) * sc;
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < rows) {
                        const float2 xv = __bfloat1622float2(xp[(size_t)m * (K / 2) + j]);
                        acc[m] = fmaf(xv.x, w0, acc[m]);
                        acc[m] = fmaf(xv.y, w1, acc[m]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m)
        part[s][m][c] = acc[m];
    __syncthreads();
    // slice 0 adds the four partial sums, always in the same order
    if (s == 0 && n < N) {
        for (int m = 0; m < rows; ++m) {
            float v = part[0][m][c];
#pragma unroll
            for (int q = 1; q < KS; ++q)
                v += part[q][m][c];
            out[(size_t)(m0 + m) * N + n] = __float2bfloat16_rn(v);
        }
    }
}
