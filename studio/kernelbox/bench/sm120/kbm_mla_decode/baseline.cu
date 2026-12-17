// kbm_mla_decode baseline: one MLA layer for one token over its latent
// cache, absorbed form (kv_b never applied to the cache), one cooperative
// launch (grid.sync() between phases).
//
//   P1  x @ [Wq | Wkv_a] (W4A16, N = 6720) as partial sums over 3 K-chunks
//   P2  q and kv in bf16; RoPE (pos = ctx) on q_rope and k_rope; cache row
//       ctx = [c_kv, k_rope]; q_lat[h] = W_kb[h] @ q_nope[h] (512 per
//       head: kv_b's k_nope columns, contracted over the 128 columns)
//   P3  per (chunk of 256 cache rows, 8 heads): scores against [q_lat |
//       q_rope], the chunk's max and exp-sum, and sum_l p[l] c_kv[l]
//   P4  per head: merge the chunks (softmax), then o[h] = that latent
//       mix @ W_vb[h] (kv_b's v columns), rounded to bf16
//   P5  o_proj (W4A16, 4096 -> 2304) partials over 8 K-chunks of 512
//   P6  o = bf16(sum of the o_proj partials)
//
// Every sum has one owner and a fixed order: the result is deterministic.
// CUDA cores only.

#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <stdint.h>

namespace cg = cooperative_groups;

#define D 2304
#define H 32
#define NOPE 128
#define ROPE 64
#define VH 128
#define LORA 512
#define ROW (LORA + ROPE)         // 576: one cache row
#define NQ (H * (NOPE + ROPE))    // 6144
#define NQA (NQ + ROW)            // 6720: q | kv_a
#define NKVB (H * (NOPE + VH))    // 8192
#define KC1 768
#define NCH1 (D / KC1)            // 3
#define KC5 512
#define NCH5 (H * VH / KC5)       // 8
#define LC 256                    // cache rows per P3 chunk
#define HG 8                      // heads per P3 unit
#define NT 256

// workspace (floats)
#define WS_P1 0                               // [NCH1][NQA]
#define WS_QLAT (WS_P1 + NCH1 * NQA)          // [H][LORA]
#define WS_QROPE (WS_QLAT + H * LORA)         // [H][ROPE] roped, bf16-rounded
#define WS_O (WS_QROPE + H * ROPE)            // [H * VH] bf16-rounded
#define WS_P5 (WS_O + H * VH)                 // [NCH5][D]
#define WS_CH (WS_P5 + NCH5 * D)              // per P3 unit: m[HG], l[HG], acc[HG][LORA]
#define CH_FLOATS (2 * HG + HG * LORA)

__device__ __forceinline__ float bfr(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

// out[c] = sum_{k in [k0, k0+kc)} x[k] * W[k][c0 + c] for c < 128 (c0 + c <
// n), W the AWQ triple (wq [K/2][n], sc/zr [K/128][n]); xs holds x[k] at
// xs[k - xk0].
__device__ void w4_tile(const float* xs, int xk0, const uint8_t* __restrict__ wq,
                        const __nv_bfloat16* __restrict__ sc, const __nv_bfloat16* __restrict__ zr,
                        int n, int c0, int k0, int kc, float* red, float* __restrict__ out)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int col = c0 + lane * 4;
    const bool on = col < n;
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    if (on) {
        for (int g = k0 / 128; g < (k0 + kc) / 128; ++g) {
            const uint2 sv = *reinterpret_cast<const uint2*>(sc + (size_t)g * n + col);
            const uint2 zv = *reinterpret_cast<const uint2*>(zr + (size_t)g * n + col);
            const float s[4] = {bf_lo(sv.x), bf_hi(sv.x), bf_lo(sv.y), bf_hi(sv.y)};
            const float z[4] = {bf_lo(zv.x), bf_hi(zv.x), bf_lo(zv.y), bf_hi(zv.y)};
            float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int kp = g * 64 + warp * 8 + j;
                const uint32_t w = __ldg(reinterpret_cast<const unsigned int*>(wq + (size_t)kp * n + col));
                const float xa = xs[2 * kp - xk0], xb = xs[2 * kp + 1 - xk0];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t b = (w >> (8 * i)) & 0xffu;
                    d[i] = fmaf(xa, (float)(b & 15u) - z[i], d[i]);
                    d[i] = fmaf(xb, (float)(b >> 4) - z[i], d[i]);
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
                a[i] = fmaf(d[i], s[i], a[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
        red[warp * 128 + lane * 4 + i] = a[i];
    __syncthreads();
    if (threadIdx.x < 128 && c0 + (int)threadIdx.x < n) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NT / 32; ++w)
            v += red[w * 128 + threadIdx.x];
        out[threadIdx.x] = v;
    }
    __syncthreads();
}

// column c of q | kv_a in bf16, from P1's partials
__device__ __forceinline__ float proj(const float* ws, int c)
{
    float v = 0.f;
#pragma unroll
    for (int ch = 0; ch < NCH1; ++ch)
        v += ws[WS_P1 + ch * NQA + c];
    return bfr(v);
}

// RoPE of the pair (e, o) = (v[2i], v[2i+1]) at position pos, bf16-rounded
__device__ __forceinline__ void rope_pair(float e, float o, int i, int pos, float* re, float* ro)
{
    const float inv = 1.f / powf(10000.f, (float)(2 * i) / (float)ROPE);
    float sn, cs;
    sincosf((float)pos * inv, &sn, &cs);
    *re = bfr(e * cs - o * sn);
    *ro = bfr(o * cs + e * sn);
}

__device__ __forceinline__ float warp_sum(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

extern "C" __global__ void __launch_bounds__(NT, 2)
kbm_mla_decode(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w_q,
               const __nv_bfloat16* __restrict__ scales, const __nv_bfloat16* __restrict__ zeros,
               const uint8_t* __restrict__ kvb_w_q, const __nv_bfloat16* __restrict__ kvb_scales,
               const __nv_bfloat16* __restrict__ kvb_zeros, const uint8_t* __restrict__ o_w_q,
               const __nv_bfloat16* __restrict__ o_scales,
               const __nv_bfloat16* __restrict__ o_zeros, __nv_bfloat16* __restrict__ cache,
               __nv_bfloat16* __restrict__ o, float* __restrict__ ws, int ctx)
{
    cg::grid_group grid = cg::this_grid();
    __shared__ float xs[HG * ROW];                // 18 KB: x, P3's queries, P4's mix
    __shared__ float red[(NT / 32) * 128];        // 4 KB
    __shared__ float sm[LC * HG];                 // 8 KB: P3 scores
    __shared__ float st[2 * HG];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int L = ctx + 1;
    const float scale = rsqrtf((float)(NOPE + ROPE));

    // ---- P1: q | kv_a partials
    for (int i = tid; i < D; i += NT)
        xs[i] = __bfloat162float(x[i]);
    __syncthreads();
    const int t1 = (NQA + 127) / 128;
    for (int u = blockIdx.x; u < t1 * NCH1; u += gridDim.x) {
        const int tile = u / NCH1, ch = u % NCH1;
        w4_tile(xs, 0, w_q, scales, zeros, NQA, tile * 128, ch * KC1, KC1, red,
                ws + WS_P1 + ch * NQA + tile * 128);
    }
    grid.sync();

    // ---- P2: the new cache row, roped q, and q_lat = W_kb[h] @ q_nope[h]
    if (blockIdx.x == 0) {
        for (int c = tid; c < LORA; c += NT)
            cache[(size_t)ctx * ROW + c] = __float2bfloat16_rn(proj(ws, NQ + c));
        if (tid < ROPE / 2) {
            float re, ro;
            rope_pair(proj(ws, NQ + LORA + 2 * tid), proj(ws, NQ + LORA + 2 * tid + 1), tid,
                      ctx, &re, &ro);
            cache[(size_t)ctx * ROW + LORA + 2 * tid] = __float2bfloat16_rn(re);
            cache[(size_t)ctx * ROW + LORA + 2 * tid + 1] = __float2bfloat16_rn(ro);
        }
    } else if (blockIdx.x == 1) {
        for (int p = tid; p < H * ROPE / 2; p += NT) {
            const int h = p / (ROPE / 2), i = p % (ROPE / 2);
            const int c = h * (NOPE + ROPE) + NOPE + 2 * i;
            float re, ro;
            rope_pair(proj(ws, c), proj(ws, c + 1), i, ctx, &re, &ro);
            ws[WS_QROPE + h * ROPE + 2 * i] = re;
            ws[WS_QROPE + h * ROPE + 2 * i + 1] = ro;
        }
    }
    // q_lat units: (head, group of 128 latent rows); W_kb[h] = kv_b's rows
    // x columns [h*256, h*256 + 128)
    for (int u = blockIdx.x; u < H * (LORA / 128); u += gridDim.x) {
        const int h = u / (LORA / 128), g = u % (LORA / 128);
        if (tid < NOPE)
            xs[tid] = proj(ws, h * (NOPE + ROPE) + tid);
        __syncthreads();
        const int col = h * (NOPE + VH) + lane * 4;
        const uint2 sv = *reinterpret_cast<const uint2*>(kvb_scales + (size_t)g * NKVB + col);
        const uint2 zv = *reinterpret_cast<const uint2*>(kvb_zeros + (size_t)g * NKVB + col);
        const float s[4] = {bf_lo(sv.x), bf_hi(sv.x), bf_lo(sv.y), bf_hi(sv.y)};
        const float z[4] = {bf_lo(zv.x), bf_hi(zv.x), bf_lo(zv.y), bf_hi(zv.y)};
        float qs[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            qs[i] = xs[lane * 4 + i] * s[i];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kp = g * 64 + warp * 8 + j;
            const uint32_t w = __ldg(reinterpret_cast<const unsigned int*>(
                kvb_w_q + (size_t)kp * NKVB + col));
            float r0 = 0.f, r1 = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t b = (w >> (8 * i)) & 0xffu;
                r0 = fmaf((float)(b & 15u) - z[i], qs[i], r0);
                r1 = fmaf((float)(b >> 4) - z[i], qs[i], r1);
            }
            r0 = warp_sum(r0);
            r1 = warp_sum(r1);
            if (lane == 0) {
                ws[WS_QLAT + h * LORA + 2 * kp] = r0;
                ws[WS_QLAT + h * LORA + 2 * kp + 1] = r1;
            }
        }
        __syncthreads();
    }
    grid.sync();

    // ---- P3: per (chunk, head group): scores, chunk softmax stats, latent mix
    const int nchunk = (L + LC - 1) / LC;
    for (int u = blockIdx.x; u < nchunk * (H / HG); u += gridDim.x) {
        const int chunk = u / (H / HG), hg = u % (H / HG);
        const int r0 = chunk * LC, nr = min(LC, L - r0);
        // queries of the group: [HG][ROW] = q_lat | q_rope (18 KB)
        for (int i = tid; i < HG * ROW; i += NT) {
            const int hh = i / ROW, c = i % ROW, h = hg * HG + hh;
            xs[i] = c < LORA ? ws[WS_QLAT + h * LORA + c] : ws[WS_QROPE + h * ROPE + c - LORA];
        }
        __syncthreads();
        // scores: a warp per row, lanes over bf16 pairs of the row
        for (int r = warp; r < nr; r += NT / 32) {
            const __nv_bfloat162* row =
                reinterpret_cast<const __nv_bfloat162*>(cache + (size_t)(r0 + r) * ROW);
            float acc[HG];
#pragma unroll
            for (int hh = 0; hh < HG; ++hh)
                acc[hh] = 0.f;
#pragma unroll
            for (int j = 0; j < ROW / 64; ++j) {
                const int pi = lane + 32 * j;
                const float2 v = __bfloat1622float2(row[pi]);
#pragma unroll
                for (int hh = 0; hh < HG; ++hh) {
                    acc[hh] = fmaf(v.x, xs[hh * ROW + 2 * pi], acc[hh]);
                    acc[hh] = fmaf(v.y, xs[hh * ROW + 2 * pi + 1], acc[hh]);
                }
            }
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) {
                const float sv = warp_sum(acc[hh]);
                if (lane == 0)
                    sm[r * HG + hh] = sv * scale;
            }
        }
        __syncthreads();
        // the chunk's max and exp-sum per head (warp hh < HG)
        if (warp < HG) {
            float m = -INFINITY;
            for (int r = lane; r < nr; r += 32)
                m = fmaxf(m, sm[r * HG + warp]);
#pragma unroll
            for (int o2 = 16; o2 > 0; o2 >>= 1)
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o2));
            float l = 0.f;
            for (int r = lane; r < nr; r += 32) {
                const float p = __expf(sm[r * HG + warp] - m);
                sm[r * HG + warp] = p;
                l += p;
            }
            l = warp_sum(l);
            if (lane == 0) {
                st[warp] = m;
                st[HG + warp] = l;
            }
        }
        __syncthreads();
        // the latent mix: thread = a pair of latent dims, every head
        float* chw = ws + WS_CH + (size_t)u * CH_FLOATS;
        {
            float a0[HG], a1[HG];
#pragma unroll
            for (int hh = 0; hh < HG; ++hh)
                a0[hh] = a1[hh] = 0.f;
            for (int r = 0; r < nr; ++r) {
                const float2 v = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(
                    cache + (size_t)(r0 + r) * ROW)[tid]);
#pragma unroll
                for (int hh = 0; hh < HG; ++hh) {
                    const float p = sm[r * HG + hh];
                    a0[hh] = fmaf(p, v.x, a0[hh]);
                    a1[hh] = fmaf(p, v.y, a1[hh]);
                }
            }
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) {
                chw[2 * HG + hh * LORA + 2 * tid] = a0[hh];
                chw[2 * HG + hh * LORA + 2 * tid + 1] = a1[hh];
            }
            if (tid < 2 * HG)
                chw[tid] = st[tid];
        }
        __syncthreads();
    }
    grid.sync();

    // ---- P4: per head: merge the chunks, then o[h] = mix @ W_vb[h]
    for (int h = blockIdx.x; h < H; h += gridDim.x) {
        const int hg = h / HG, hh = h % HG;
        float M = -INFINITY;
        for (int c = 0; c < nchunk; ++c)
            M = fmaxf(M, ws[WS_CH + (size_t)(c * (H / HG) + hg) * CH_FLOATS + hh]);
        float Z = 0.f;
        for (int c = 0; c < nchunk; ++c) {
            const float* chw = ws + WS_CH + (size_t)(c * (H / HG) + hg) * CH_FLOATS;
            Z += __expf(chw[hh] - M) * chw[HG + hh];
        }
        for (int i = tid; i < LORA; i += NT) {
            float v = 0.f;
            for (int c = 0; c < nchunk; ++c) {
                const float* chw = ws + WS_CH + (size_t)(c * (H / HG) + hg) * CH_FLOATS;
                v = fmaf(__expf(chw[hh] - M), chw[2 * HG + hh * LORA + i], v);
            }
            xs[i] = v / Z;
        }
        __syncthreads();
        // W_vb[h]: kv_b rows 0..511, columns [h*256 + 128, h*256 + 256)
        w4_tile(xs, 0, kvb_w_q, kvb_scales, kvb_zeros, NKVB, h * (NOPE + VH) + NOPE, 0, LORA,
                red, sm);
        if (tid < VH)
            ws[WS_O + h * VH + tid] = bfr(sm[tid]);
        __syncthreads();
    }
    grid.sync();

    // ---- P5: o_proj partials
    for (int i = tid; i < H * VH; i += NT)
        xs[i] = ws[WS_O + i];
    __syncthreads();
    for (int u = blockIdx.x; u < (D / 128) * NCH5; u += gridDim.x) {
        const int tile = u / NCH5, ch = u % NCH5;
        w4_tile(xs + ch * KC5, ch * KC5, o_w_q, o_scales, o_zeros, D, tile * 128, ch * KC5,
                KC5, red, ws + WS_P5 + ch * D + tile * 128);
    }
    grid.sync();

    // ---- P6: o
    for (int n = blockIdx.x * NT + tid; n < D; n += gridDim.x * NT) {
        float v = 0.f;
#pragma unroll
        for (int ch = 0; ch < NCH5; ++ch)
            v += ws[WS_P5 + ch * D + n];
        o[n] = __float2bfloat16_rn(v);
    }
}
