// Baseline (vLLM paged_attention_v1 shape): one 256-thread CTA per (batch,
// q head). Each warp walks the keys in blocks of 8 (warp w takes keys
// 8w.., then 64 later), a lane holding 4 of the 128 dims; 8 independent
// 8-byte K loads, 8 warp-sum reductions, an online softmax update, then 8 V
// loads. The 8 warps' (max, sum, acc) combine through shared memory. The 8 q
// heads of a kv head re-read the same K/V (hits in L2).
#include <cuda_bf16.h>
#include <cstdint>

__device__ __forceinline__ void unpack4(uint2 u, float* f) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
    float2 a = __bfloat1622float2(h[0]), b = __bfloat1622float2(h[1]);
    f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
}

extern "C" __global__ void __launch_bounds__(256)
decode_attention_gqa(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ K,
                     const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ o,
                     int B, int S, int HQ, int HKV, float scale) {
    __shared__ float sm_m[8], sm_l[8];
    __shared__ float sm_acc[8][128];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int b = blockIdx.x / HQ, h = blockIdx.x % HQ, kvh = h / (HQ / HKV);
    const float qs = scale * 1.4426950408889634f;       // exp2 domain
    float qf[4];
    unpack4(*reinterpret_cast<const uint2*>(q + ((size_t)b * HQ + h) * 128 + lane * 4), qf);
#pragma unroll
    for (int d = 0; d < 4; ++d) qf[d] *= qs;
    const size_t row = (size_t)HKV * 128;                // elements between tokens
    const __nv_bfloat16* kb = K + (size_t)b * S * row + (size_t)kvh * 128 + lane * 4;
    const __nv_bfloat16* vb = V + (size_t)b * S * row + (size_t)kvh * 128 + lane * 4;

    float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s0 = warp * 8; s0 < S; s0 += 64) {
        float sc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float kf[4];
            unpack4(*reinterpret_cast<const uint2*>(kb + (size_t)(s0 + i) * row), kf);
            sc[i] = qf[0] * kf[0] + qf[1] * kf[1] + qf[2] * kf[2] + qf[3] * kf[3];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            for (int off = 16; off; off >>= 1) sc[i] += __shfl_xor_sync(0xffffffffu, sc[i], off);
        float mb = sc[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) mb = fmaxf(mb, sc[i]);
        const float mn = fmaxf(m, mb), corr = exp2f(m - mn);
        l *= corr;
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[d] *= corr;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p = exp2f(sc[i] - mn);
            float vf[4];
            unpack4(*reinterpret_cast<const uint2*>(vb + (size_t)(s0 + i) * row), vf);
            l += p;
#pragma unroll
            for (int d = 0; d < 4; ++d) acc[d] = fmaf(p, vf[d], acc[d]);
        }
        m = mn;
    }
    if (lane == 0) { sm_m[warp] = m; sm_l[warp] = l; }
#pragma unroll
    for (int d = 0; d < 4; ++d) sm_acc[warp][lane * 4 + d] = acc[d];
    __syncthreads();
    if (threadIdx.x < 128) {
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 8; ++w) M = fmaxf(M, sm_m[w]);
        float L = 0.f, O = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float f = sm_l[w] > 0.f ? exp2f(sm_m[w] - M) : 0.f;
            L += sm_l[w] * f;
            O += sm_acc[w][threadIdx.x] * f;
        }
        o[((size_t)b * HQ + h) * 128 + threadIdx.x] = __float2bfloat16_rn(O / L);
    }
}
