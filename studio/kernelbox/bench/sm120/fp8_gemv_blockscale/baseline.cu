// Baseline: one warp per output row n, 8 rows per 256-thread CTA. Each lane
// loads 16 weight bytes (one 16-byte load) per step, a warp covers 512 k per
// step; the fp8 bytes are decoded to f32 and scaled, and every token's x
// (bf16, from L1/L2) is multiplied in. Warp shuffle reduction at the end.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

__device__ __forceinline__ void unpack8(uint4 u, float* f) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 t = __bfloat1622float2(h[j]);
        f[2 * j] = t.x; f[2 * j + 1] = t.y;
    }
}

extern "C" __global__ void __launch_bounds__(256)
fp8_gemv_blockscale(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ W,
                    const uint8_t* __restrict__ Ws, __nv_bfloat16* __restrict__ y,
                    int M, int N, int K) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    const uint8_t* wr = W + (size_t)n * K;
    const uint8_t* sr = Ws + (size_t)(n / 128) * (K / 128);
    float acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.f;

    for (int k0 = lane * 16; k0 < K; k0 += 32 * 16) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wr + k0);
        const float sc = __uint_as_float((uint32_t)sr[k0 / 128] << 23);
        float wf[16];
        const __nv_fp8x2_storage_t* p = reinterpret_cast<const __nv_fp8x2_storage_t*>(&wv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(p[j], __NV_E4M3);
            float2 f = __half22float2(*reinterpret_cast<__half2*>(&hr));
            wf[2 * j] = f.x * sc; wf[2 * j + 1] = f.y * sc;
        }
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m < M) {
                const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)m * K + k0);
                float xf[16];
                unpack8(xp[0], xf); unpack8(xp[1], xf + 8);
#pragma unroll
                for (int j = 0; j < 16; ++j) acc[m] = fmaf(xf[j], wf[j], acc[m]);
            }
        }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m < M) {
            float v = acc[m];
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) y[(size_t)m * N + n] = __float2bfloat16_rn(v);
        }
    }
}
