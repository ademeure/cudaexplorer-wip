// Baseline: vLLM-style three passes over the row (sum of squares, amax,
// quantize), one CTA of 256 threads per token, 16-byte loads, block
// reductions through shared memory. The row is re-read from L1/L2 each pass.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>

__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    v = l < (blockDim.x >> 5) ? red[l] : 0.f;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float block_max(float v, float* red) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    v = l < (blockDim.x >> 5) ? red[l] : 0.f;
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void unpack8(uint4 u, float* f) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 t = __bfloat1622float2(h[j]);
        f[2 * j] = t.x; f[2 * j + 1] = t.y;
    }
}

extern "C" __global__ void __launch_bounds__(256)
rmsnorm_fp8_quant(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                  uint8_t* __restrict__ q, float* __restrict__ scale,
                  int T, int D, float eps) {
    __shared__ float red[32];
    const int row = blockIdx.x;
    const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)row * D);
    const uint4* wr = reinterpret_cast<const uint4*>(w);
    const int n8 = D / 8;

    float ss = 0.f;
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
        float f[8]; unpack8(xr[i], f);
#pragma unroll
        for (int j = 0; j < 8; ++j) ss += f[j] * f[j];
    }
    const float rstd = rsqrtf(block_sum(ss, red) / D + eps);

    float amax = 0.f;
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
        float f[8], g[8]; unpack8(xr[i], f); unpack8(wr[i], g);
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(f[j] * rstd * g[j]));
    }
    amax = block_max(amax, red);
    const float s = fmaxf(amax / 448.f, 1.f / (448.f * 512.f));
    if (threadIdx.x == 0) scale[row] = s;
    const float inv = 1.f / s;

    uint2* qr = reinterpret_cast<uint2*>(q + (size_t)row * D);
    for (int i = threadIdx.x; i < n8; i += blockDim.x) {
        float f[8], g[8]; unpack8(xr[i], f); unpack8(wr[i], g);
        uint32_t out[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float2 lo = make_float2(f[4 * j] * rstd * g[4 * j] * inv, f[4 * j + 1] * rstd * g[4 * j + 1] * inv);
            float2 hi = make_float2(f[4 * j + 2] * rstd * g[4 * j + 2] * inv, f[4 * j + 3] * rstd * g[4 * j + 3] * inv);
            uint32_t a = __nv_cvt_float2_to_fp8x2(lo, __NV_SATFINITE, __NV_E4M3);
            uint32_t b = __nv_cvt_float2_to_fp8x2(hi, __NV_SATFINITE, __NV_E4M3);
            out[j] = a | (b << 16);
        }
        qr[i] = make_uint2(out[0], out[1]);
    }
}
