// Baseline: one thread per 8 outputs; the 16 threads of a 128-group reduce
// their amax with shuffles; 16-byte loads of gate and up, 8-byte stores.
#include <cuda_bf16.h>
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
silu_mul_fp8_quant(const __nv_bfloat16* __restrict__ gu, uint8_t* __restrict__ q,
                   float* __restrict__ s, int T, int I) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long n8 = (long long)T * I / 8;
    const bool live = t < n8;                 // I % 128 == 0: a group is all live or not
    const long long row = live ? t / (I / 8) : 0, c8 = live ? t % (I / 8) : 0;
    float y[8];
    float amax = 0.f;
    if (live) {
        const uint4* g = reinterpret_cast<const uint4*>(gu + row * 2 * I);
        const uint4* u = reinterpret_cast<const uint4*>(gu + row * 2 * I + I);
        float fg[8], fu[8];
        unpack8(g[c8], fg); unpack8(u[c8], fu);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            y[j] = fg[j] / (1.f + __expf(-fg[j])) * fu[j];
            amax = fmaxf(amax, fabsf(y[j]));
        }
    }
#pragma unroll
    for (int o = 8; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (!live) return;
    const float sc = fmaxf(amax, 1e-10f) / 448.f;
    const float inv = 1.f / sc;
    uint32_t w[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint32_t a = __nv_cvt_float2_to_fp8x2(make_float2(y[4 * j] * inv, y[4 * j + 1] * inv), __NV_SATFINITE, __NV_E4M3);
        uint32_t b = __nv_cvt_float2_to_fp8x2(make_float2(y[4 * j + 2] * inv, y[4 * j + 3] * inv), __NV_SATFINITE, __NV_E4M3);
        w[j] = a | (b << 16);
    }
    reinterpret_cast<uint2*>(q)[t] = make_uint2(w[0], w[1]);
    if ((threadIdx.x & 15) == 0) s[t / 16] = sc;
}
