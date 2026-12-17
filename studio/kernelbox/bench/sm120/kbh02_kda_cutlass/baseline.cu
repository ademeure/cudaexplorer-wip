// kbh02_kda_cutlass baseline: Kimi Delta Attention forward, no initial
// state, run as its exact token recurrence (the chunked form computes the
// same o):
//   S_t = S_{t-1} * exp(g_t)                    (per key channel)
//   S_t += beta_t k_t (v_t - k_t^T S_t)         (the delta rule)
//   o_t = (q_t * scale)^T S_t
// with S[K, V] per (batch, head), K = V = 128.
//
// One warp per (batch, head, value column): its 32 lanes hold the column's
// 128 rows of S in registers, 4 each, so both reductions over k are warp
// shuffles and no barrier is needed. 8 warps (8 columns) per CTA. The next
// token's q, k, g, v and beta are loaded before this token's math, so the
// loads overlap the dependent chain. T steps one after another per warp:
// the chain, not the bytes, is the time.
#include <cuda_bf16.h>
#include <cstdint>

#define KD 128

struct Tok {
    float q[4], k[4], g[4], v, beta;
};

__device__ __forceinline__ void load_tok(Tok& x, const __nv_bfloat16* __restrict__ q,
                                         const __nv_bfloat16* __restrict__ k,
                                         const __nv_bfloat16* __restrict__ v,
                                         const float* __restrict__ g,
                                         const __nv_bfloat16* __restrict__ beta, size_t row,
                                         int lane, int col)
{
    // row = (b * T + t) * H + h: the token's head row in every input
    const uint2 qu = *reinterpret_cast<const uint2*>(q + row * KD + lane * 4);
    const uint2 ku = *reinterpret_cast<const uint2*>(k + row * KD + lane * 4);
    const float4 gv = *reinterpret_cast<const float4*>(g + row * KD + lane * 4);
    const __nv_bfloat162* qh = reinterpret_cast<const __nv_bfloat162*>(&qu);
    const __nv_bfloat162* kh = reinterpret_cast<const __nv_bfloat162*>(&ku);
    float2 a = __bfloat1622float2(qh[0]), b = __bfloat1622float2(qh[1]);
    x.q[0] = a.x; x.q[1] = a.y; x.q[2] = b.x; x.q[3] = b.y;
    a = __bfloat1622float2(kh[0]); b = __bfloat1622float2(kh[1]);
    x.k[0] = a.x; x.k[1] = a.y; x.k[2] = b.x; x.k[3] = b.y;
    x.g[0] = gv.x; x.g[1] = gv.y; x.g[2] = gv.z; x.g[3] = gv.w;
    x.v = __bfloat162float(v[row * KD + col]);
    x.beta = __bfloat162float(beta[row]);
}

__device__ __forceinline__ float warp_sum(float s)
{
#pragma unroll
    for (int o = 16; o; o >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}

extern "C" __global__ void __launch_bounds__(256)
kbh02_kda_cutlass(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                  const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
                  const __nv_bfloat16* __restrict__ beta, __nv_bfloat16* __restrict__ o,
                  int B, int T, int H, float scale)
{
    const int lane = threadIdx.x & 31;
    const int w = blockIdx.x * 8 + (threadIdx.x >> 5);   // (b, h, col)
    const int col = w % KD, bh = w / KD;
    if (bh >= B * H)
        return;
    const int b = bh / H, h = bh % H;
    float S[4] = {0.f, 0.f, 0.f, 0.f};
    Tok cur, nxt;
    load_tok(cur, q, k, v, g, beta, (size_t)b * T * H + h, lane, col);
    for (int t = 0; t < T; ++t) {
        const size_t row = ((size_t)b * T + t) * H + h;
        if (t + 1 < T)
            load_tok(nxt, q, k, v, g, beta, row + H, lane, col);
        float p = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            S[i] *= __expf(cur.g[i]);
            p = fmaf(cur.k[i], S[i], p);
        }
        const float d = cur.beta * (cur.v - warp_sum(p));
        float r = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            S[i] = fmaf(cur.k[i], d, S[i]);
            r = fmaf(cur.q[i], S[i], r);
        }
        r = warp_sum(r) * scale;
        if (lane == 0)
            o[row * KD + col] = __float2bfloat16_rn(r);
        cur = nxt;
    }
}
