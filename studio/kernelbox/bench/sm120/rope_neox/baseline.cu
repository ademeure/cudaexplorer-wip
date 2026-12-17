// Baseline: one 256-thread CTA per token. A thread handles two adjacent
// rotation pairs of one head (bf16x2 loads of x[i] and x[i + 64], a float2
// of cos and of sin); the CTA loops over all q and k heads of the token and
// writes the rotated heads to qo and ko.
#include <cuda_bf16.h>
#include <cstdint>

extern "C" __global__ void __launch_bounds__(256)
rope_neox(const int* __restrict__ pos, const __nv_bfloat16* __restrict__ q,
          const __nv_bfloat16* __restrict__ k, const float* __restrict__ cos_sin,
          __nv_bfloat16* __restrict__ qo, __nv_bfloat16* __restrict__ ko,
          int T, int HQ, int HK) {
    const int t = blockIdx.x;
    const float2* cs = reinterpret_cast<const float2*>(cos_sin + (size_t)pos[t] * 128);
    const int units = (HQ + HK) * 32;
    for (int idx = threadIdx.x; idx < units; idx += blockDim.x) {
        const int h = idx >> 5, u = idx & 31;
        const size_t off = h < HQ ? ((size_t)t * HQ + h) * 128
                                  : ((size_t)t * HK + (h - HQ)) * 128;
        const __nv_bfloat162* p =
            reinterpret_cast<const __nv_bfloat162*>((h < HQ ? q : k) + off);
        __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>((h < HQ ? qo : ko) + off);
        const float2 x1 = __bfloat1622float2(p[u]);
        const float2 x2 = __bfloat1622float2(p[32 + u]);
        const float2 c = cs[u], s = cs[32 + u];
        o[u] = __floats2bfloat162_rn(x1.x * c.x - x2.x * s.x, x1.y * c.y - x2.y * s.y);
        o[32 + u] = __floats2bfloat162_rn(x2.x * c.x + x1.x * s.x, x2.y * c.y + x1.y * s.y);
    }
}
