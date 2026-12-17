// kbh03_paged_attention baseline: single-query decode attention over a
// paged KV cache (vLLM paged_attention_v1's shape).
//
// kv_cache[num_blocks, P, Hkv, 2D] packs K and V on the last dim; the
// pages of batch row b are block_table[b, :cdiv(seq_lens[b], P)]. One
// 256-thread CTA per (batch row, q head). Each warp walks the tokens in
// groups of 8 (warp w takes tokens 8w.., then 64 later; a group never
// crosses a 16-token page), a lane holding D/32 of the head's dims: 8
// independent K loads, 8 warp-sum reductions, an online softmax update in
// the exp2 domain, then 8 V loads. Tokens at or past seq_lens[b] are
// masked and never loaded. The 8 warps' (max, sum, acc) combine through
// shared memory. The q heads of one kv head re-read the same pages (L2).
#include <cuda_bf16.h>
#include <cstdint>

template <int DPL>
__device__ __forceinline__ void load_dims(const __nv_bfloat16* p, float* f)
{
    if (DPL == 4) {
        uint2 u = *reinterpret_cast<const uint2*>(p);
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 a = __bfloat1622float2(h[0]), b = __bfloat1622float2(h[1]);
        f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
    } else {
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
        f[0] = a.x; f[1] = a.y;
    }
}

template <int DPL>
__device__ void paged_body(const __nv_bfloat16* __restrict__ query,
                           const __nv_bfloat16* __restrict__ kv_cache,
                           const int* __restrict__ block_table, const int* __restrict__ seq_lens,
                           __nv_bfloat16* __restrict__ out, int num_heads, int num_kv_heads,
                           int page_size, int max_pages, float scale)
{
    constexpr int D = 32 * DPL;
    __shared__ float sm_m[8], sm_l[8];
    __shared__ float sm_acc[8][D];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int b = blockIdx.x / num_heads, h = blockIdx.x % num_heads;
    const int kvh = h / (num_heads / num_kv_heads);
    const int L = seq_lens[b];
    const int* bt = block_table + (size_t)b * max_pages;
    const float qs = scale * 1.4426950408889634f;       // exp2 domain
    float qf[DPL];
    load_dims<DPL>(query + ((size_t)b * num_heads + h) * D + lane * DPL, qf);
#pragma unroll
    for (int d = 0; d < DPL; ++d)
        qf[d] *= qs;
    const size_t tok = (size_t)num_kv_heads * 2 * D;    // elements between tokens
    const size_t head = (size_t)kvh * 2 * D + lane * DPL;

    float m = -INFINITY, l = 0.f, acc[DPL];
#pragma unroll
    for (int d = 0; d < DPL; ++d)
        acc[d] = 0.f;
    for (int s0 = warp * 8; s0 < L; s0 += 64) {
        const int page = bt[s0 / page_size];
        const __nv_bfloat16* base =
            kv_cache + ((size_t)page * page_size + s0 % page_size) * tok + head;
        float sc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float kf[DPL];
            sc[i] = 0.f;
            if (s0 + i < L) {
                load_dims<DPL>(base + (size_t)i * tok, kf);
#pragma unroll
                for (int d = 0; d < DPL; ++d)
                    sc[i] = fmaf(qf[d], kf[d], sc[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            for (int off = 16; off; off >>= 1)
                sc[i] += __shfl_xor_sync(0xffffffffu, sc[i], off);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (s0 + i >= L)
                sc[i] = -INFINITY;
        float mb = sc[0];
#pragma unroll
        for (int i = 1; i < 8; ++i)
            mb = fmaxf(mb, sc[i]);
        const float mn = fmaxf(m, mb), corr = exp2f(m - mn);
        l *= corr;
#pragma unroll
        for (int d = 0; d < DPL; ++d)
            acc[d] *= corr;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (s0 + i < L) {
                const float p = exp2f(sc[i] - mn);
                float vf[DPL];
                load_dims<DPL>(base + (size_t)i * tok + D, vf);
                l += p;
#pragma unroll
                for (int d = 0; d < DPL; ++d)
                    acc[d] = fmaf(p, vf[d], acc[d]);
            }
        }
        m = mn;
    }
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int d = 0; d < DPL; ++d)
        sm_acc[warp][lane * DPL + d] = acc[d];
    __syncthreads();
    if (threadIdx.x < D) {
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            M = fmaxf(M, sm_m[w]);
        float Ls = 0.f, O = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float f = sm_l[w] > 0.f ? exp2f(sm_m[w] - M) : 0.f;
            Ls += sm_l[w] * f;
            O += sm_acc[w][threadIdx.x] * f;
        }
        out[((size_t)b * num_heads + h) * D + threadIdx.x] = __float2bfloat16_rn(O / Ls);
    }
}

extern "C" __global__ void __launch_bounds__(256)
kbh03_paged_attention(const __nv_bfloat16* __restrict__ query,
                      const __nv_bfloat16* __restrict__ kv_cache,
                      const int* __restrict__ block_table, const int* __restrict__ seq_lens,
                      __nv_bfloat16* __restrict__ out, int batch, int num_heads,
                      int num_kv_heads, int head_dim, int page_size, int max_pages,
                      float scale)
{
    if ((int)blockIdx.x >= batch * num_heads)
        return;
    if (head_dim == 128)
        paged_body<4>(query, kv_cache, block_table, seq_lens, out, num_heads, num_kv_heads,
                      page_size, max_pages, scale);
    else if (head_dim == 64)
        paged_body<2>(query, kv_cache, block_table, seq_lens, out, num_heads, num_kv_heads,
                      page_size, max_pages, scale);
}
