// kbm02_kimi_linear_decode baseline: one decode step of the Kimi-Linear
// W4A16 block, [KDA, KDA, KDA, MLA] each with its MoE, in ONE cooperative
// launch: the component tasks' baselines (kbm_kda_decode_step,
// kbm_mla_decode, kbm_moe_decode) back to back, split by grid.sync().
//
// Every CTA keeps the residual stream (hidden, bf16 values) in shared
// memory and updates it itself from the last phase's partial sums, in the
// same order as every other CTA, so the stream needs no extra grid sync.
// Each layer: RMSNorm (weight ones) -> attention -> residual -> RMSNorm
// -> MoE -> residual. 26 grid syncs a step. Every sum has one owner and a
// fixed order: the result is deterministic. CUDA cores only.
//
// Packing (elements; E = n_exp; README.md has the table):
//   kn triple (K = 2304) columns: KDA layer L q|k|v|g at 16384 L (4 x
//     4096); MoE layer m expert e gate|up at 49152 + 2048 ((E + 1) m + e)
//     (gate first; e = E shared); kv_b at 49152 + 8192 (E + 1) (8192
//     wide, rows 0..511 only); MLA q|kv_a at 57344 + 8192 (E + 1) (6720).
//   nk triple (N = 2304) rows: KDA o_proj L at 4096 L; MLA o_proj at
//     12288; MoE m expert e down at 16384 + 1024 ((E + 1) m + e).
//   small (bf16): router m [2304][E] at 2304 E m; beta_w L [2304][32] at
//     9216 E + 73728 L.
//   conv_w: [3 L][3 q,k,v][4096][4].  S: [3 L][32][128][128] f32.
//   state (bf16): conv windows [3 L][3 q,k,v][3 rows][4096], then the
//     cache [ctx + 1][576] (c_kv | k_rope) at 110592.

#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <stdint.h>

namespace cg = cooperative_groups;

#define D 2304
#define H 32
#define DK 128
#define C 4096
#define NOPE 128
#define ROPE 64
#define VH 128
#define LORA 512
#define ROW (LORA + ROPE)          // 576
#define NQ (H * (NOPE + ROPE))     // 6144
#define NQA (NQ + ROW)             // 6720
#define NKVB (H * (NOPE + VH))     // 8192
#define INTER 1024
#define GU (2 * INTER)
#define TOP 8
#define NE (TOP + 1)
#define MAXE 256
#define KC1 768                    // K-chunk over the hidden (3)
#define NCH1 (D / KC1)
#define KC5 512                    // K-chunk over 4096 (8) and 1024 (2)
#define LC 256
#define HG 8
#define NT 256
#define CH_FLOATS (2 * HG + HG * LORA)
#define STATE_CACHE (27 * C)

// workspace (floats)
#define WS_PK 0                                // [NCH1][NE * GU]  KN partials
#define WS_BETA (WS_PK + NCH1 * NE * GU)       // [H]
#define WS_LOG (WS_BETA + H)                   // [MAXE]
#define WS_OV (WS_LOG + MAXE)                  // [C]  o before o_proj, bf16 values
#define WS_PN (WS_OV + C)                      // [2 * NE][D]  NK partials
#define WS_QLAT (WS_PN + 2 * NE * D)           // [H][LORA]
#define WS_QROPE (WS_QLAT + H * LORA)          // [H][ROPE]
#define WS_CH (WS_QROPE + H * ROPE)            // per MLA chunk unit

struct Ptrs {
    const uint8_t* kq; const __nv_bfloat16* ks; const __nv_bfloat16* kz; int kn;
    const uint8_t* nq; const __nv_bfloat16* ns; const __nv_bfloat16* nz;
    const __nv_bfloat16* small; const __nv_bfloat16* conv_w;
    float* S; __nv_bfloat16* state; float* ws; int E; int ctx;
};

struct Smem {
    float hs[D];                 // the residual stream (bf16 values)
    float xs[HG * ROW];          // a phase's input vector
    float red[(NT / 32) * 128];
    float sm[LC * HG];
    float vq[DK], vk[DK], vdec[DK], vv[32];
    float lg[MAXE];
    float st[2 * HG];
    float wgt[TOP];
    int sel[TOP];
};

__device__ __forceinline__ float bfr(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ float warp_sum(float v)
{
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// out[c] = sum_{k in [k0, k0+kc)} x[k] * W[k][c0 + c], c < 128 and c0 + c
// < cend; W an AWQ triple with n columns whose row 0 the pointers hold;
// xs holds x[k] at xs[k - xk0].
__device__ void w4_tile(const float* xs, int xk0, const uint8_t* __restrict__ wq,
                        const __nv_bfloat16* __restrict__ sc, const __nv_bfloat16* __restrict__ zr,
                        int n, int c0, int cend, int k0, int kc, float* red, float* __restrict__ out)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int col = c0 + lane * 4;
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    if (col < cend) {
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
    if (threadIdx.x < 128 && c0 + (int)threadIdx.x < cend) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NT / 32; ++w)
            v += red[w * 128 + threadIdx.x];
        out[threadIdx.x] = v;
    }
    __syncthreads();
}

// xs[0..D) = bf16(hs / rms(hs)) (RMSNorm, weight ones), the same in every CTA
__device__ void rmsnorm(Smem& s)
{
    float v = 0.f;
    for (int i = threadIdx.x; i < D; i += NT)
        v = fmaf(s.hs[i], s.hs[i], v);
    s.red[threadIdx.x] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = 0.f;
        for (int q = 0; q < NT / 32; ++q)
            t += s.red[q * 32 + threadIdx.x];
        t = warp_sum(t);
        if (threadIdx.x == 0)
            s.st[0] = rsqrtf(t / (float)D + 1e-6f);
    }
    __syncthreads();
    const float r = s.st[0];
    for (int i = threadIdx.x; i < D; i += NT)
        s.xs[i] = bfr(s.hs[i] * r);
    __syncthreads();
}

// hs = bf16(hs + bf16(sum of nch NK partial rows)) (an attention residual)
__device__ void residual_attn(Smem& s, const float* ws, int nch)
{
    for (int n = threadIdx.x; n < D; n += NT) {
        float v = 0.f;
        for (int ch = 0; ch < nch; ++ch)
            v += ws[WS_PN + ch * D + n];
        s.hs[n] = bfr(s.hs[n] + bfr(v));
    }
    __syncthreads();
}

__device__ __forceinline__ float silu(float v) { return v / (1.f + __expf(-v)); }

// ---------------------------------------------------------------- KDA
__device__ __forceinline__ float kda_proj(const float* ws, int c)
{
    float v = 0.f;
#pragma unroll
    for (int ch = 0; ch < NCH1; ++ch)
        v += ws[WS_PK + ch * NE * GU + c];
    return bfr(v);
}

__device__ __forceinline__ float conv_ch(const __nv_bfloat16* win, const __nv_bfloat16* cw,
                                         int i, int c, float val)
{
    const __nv_bfloat16* w = cw + ((size_t)i * C + c) * 4;
    float acc = __bfloat162float(win[(i * 3 + 0) * C + c]) * __bfloat162float(w[0]);
    acc = fmaf(__bfloat162float(win[(i * 3 + 1) * C + c]), __bfloat162float(w[1]), acc);
    acc = fmaf(__bfloat162float(win[(i * 3 + 2) * C + c]), __bfloat162float(w[2]), acc);
    acc = fmaf(val, __bfloat162float(w[3]), acc);
    return bfr(silu(acc));
}

__device__ void kda_layer(const Ptrs& p, Smem& s, cg::grid_group& grid, int L)
{
    const int tid = threadIdx.x;
    float* ws = p.ws;
    const int c0 = L * 4 * C;
    const __nv_bfloat16* beta_w = p.small + (size_t)4 * D * p.E + (size_t)L * D * H;
    const __nv_bfloat16* cw = p.conv_w + (size_t)L * 3 * C * 4;
    __nv_bfloat16* win = p.state + (size_t)L * 9 * C;
    float* S = p.S + (size_t)L * H * DK * DK;
    rmsnorm(s);
    // K1: q|k|v|g partials, beta
    for (int u = blockIdx.x; u < (4 * C / 128) * NCH1 + 1; u += gridDim.x) {
        if (u < (4 * C / 128) * NCH1) {
            const int tile = u / NCH1, ch = u % NCH1;
            w4_tile(s.xs, 0, p.kq, p.ks, p.kz, p.kn, c0 + tile * 128, c0 + 4 * C, ch * KC1, KC1,
                    s.red, ws + WS_PK + ch * NE * GU + tile * 128);
        } else {
            const int j = tid & 31, sl = tid >> 5;
            float v = 0.f;
            for (int k = sl * (D / 8); k < (sl + 1) * (D / 8); ++k)
                v = fmaf(s.xs[k], __bfloat162float(beta_w[k * H + j]), v);
            s.red[sl * 32 + j] = v;
            __syncthreads();
            if (tid < 32) {
                float b = 0.f;
                for (int q = 0; q < 8; ++q)
                    b += s.red[q * 32 + tid];
                ws[WS_BETA + tid] = bfr(b);
            }
            __syncthreads();
        }
    }
    grid.sync();
    // K2: per (head, 32 v-columns): conv, decay, S update, o
    for (int u = blockIdx.x; u < H * (DK / 32); u += gridDim.x) {
        const int h = u / (DK / 32), jb = u % (DK / 32);
        if (tid < DK) {
            const int c = h * DK + tid;
            s.vq[tid] = conv_ch(win, cw, 0, c, kda_proj(ws, c)) * rsqrtf((float)DK);
            s.vk[tid] = conv_ch(win, cw, 1, c, kda_proj(ws, C + c));
            const float g = kda_proj(ws, 3 * C + c);
            s.vdec[tid] = expf(-(g > 20.f ? g : log1pf(expf(g))));
        } else if (tid < DK + 32) {
            const int c = h * DK + jb * 32 + (tid - DK);
            s.vv[tid - DK] = conv_ch(win, cw, 2, c, kda_proj(ws, 2 * C + c));
        }
        __syncthreads();
        const float beta = 1.f / (1.f + expf(-ws[WS_BETA + h]));
        const int j = tid & 31, sl = tid >> 5;
        float* Sh = S + (size_t)h * DK * DK + jb * 32 + j;
        float sv[16];
        float pp = 0.f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int i = sl * 16 + r;
            sv[r] = Sh[(size_t)i * DK] * s.vdec[i];
            pp = fmaf(sv[r], s.vk[i], pp);
        }
        s.red[tid] = pp;
        __syncthreads();
        float pr = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q)
            pr += s.red[q * 32 + j];
        const float dv = beta * (s.vv[j] - pr);
        float oo = 0.f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int i = sl * 16 + r;
            const float sn = fmaf(s.vk[i], dv, sv[r]);
            Sh[(size_t)i * DK] = sn;
            oo = fmaf(sn, s.vq[i], oo);
        }
        __syncthreads();
        s.red[tid] = oo;
        __syncthreads();
        if (tid < 32) {
            float ov = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q)
                ov += s.red[q * 32 + tid];
            ws[WS_OV + h * DK + jb * 32 + tid] = bfr(ov);
        }
        __syncthreads();
    }
    grid.sync();
    // K3: o_proj partials; the windows shift
    for (int i = tid; i < C; i += NT)
        s.xs[i] = ws[WS_OV + i];
    __syncthreads();
    for (int u = blockIdx.x; u < (D / 128) * (C / KC5); u += gridDim.x) {
        const int tile = u / (C / KC5), ch = u % (C / KC5);
        const size_t r0 = (size_t)L * C;   // this layer's rows of the nk triple
        w4_tile(s.xs + ch * KC5, ch * KC5, p.nq + r0 / 2 * D, p.ns + r0 / 128 * D,
                p.nz + r0 / 128 * D, D, tile * 128, D, ch * KC5, KC5, s.red,
                ws + WS_PN + ch * D + tile * 128);
    }
    for (int c = blockIdx.x * NT + tid; c < 3 * C; c += gridDim.x * NT) {
        const int i = c / C, cc = c % C;
        const __nv_bfloat16 r1 = win[(i * 3 + 1) * C + cc], r2 = win[(i * 3 + 2) * C + cc];
        win[(i * 3 + 0) * C + cc] = r1;
        win[(i * 3 + 1) * C + cc] = r2;
        win[(i * 3 + 2) * C + cc] = __float2bfloat16_rn(kda_proj(ws, c));
    }
    grid.sync();
    residual_attn(s, ws, C / KC5);
}

// ---------------------------------------------------------------- MLA
__device__ __forceinline__ float mla_proj(const float* ws, int c)
{
    float v = 0.f;
#pragma unroll
    for (int ch = 0; ch < NCH1; ++ch)
        v += ws[WS_PK + ch * NE * GU + c];
    return bfr(v);
}

__device__ __forceinline__ void rope_pair(float e, float o, int i, int pos, float* re, float* ro)
{
    const float inv = 1.f / powf(10000.f, (float)(2 * i) / (float)ROPE);
    float sn, cs;
    sincosf((float)pos * inv, &sn, &cs);
    *re = bfr(e * cs - o * sn);
    *ro = bfr(o * cs + e * sn);
}

__device__ void mla_layer(const Ptrs& p, Smem& s, cg::grid_group& grid)
{
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float* ws = p.ws;
    const int ctx = p.ctx, L = ctx + 1;
    const int cq = 57344 + 8192 * (p.E + 1);           // q | kv_a columns
    const int cb = 49152 + 8192 * (p.E + 1);           // kv_b columns
    __nv_bfloat16* cache = p.state + STATE_CACHE;
    const float scale = rsqrtf((float)(NOPE + ROPE));
    rmsnorm(s);
    // A1: q | kv_a partials
    const int t1 = (NQA + 127) / 128;
    for (int u = blockIdx.x; u < t1 * NCH1; u += gridDim.x) {
        const int tile = u / NCH1, ch = u % NCH1;
        w4_tile(s.xs, 0, p.kq, p.ks, p.kz, p.kn, cq + tile * 128, cq + NQA, ch * KC1, KC1, s.red,
                ws + WS_PK + ch * NE * GU + tile * 128);
    }
    grid.sync();
    // A2: the new cache row, roped q, q_lat
    if (blockIdx.x == 0) {
        for (int c = tid; c < LORA; c += NT)
            cache[(size_t)ctx * ROW + c] = __float2bfloat16_rn(mla_proj(ws, NQ + c));
        if (tid < ROPE / 2) {
            float re, ro;
            rope_pair(mla_proj(ws, NQ + LORA + 2 * tid), mla_proj(ws, NQ + LORA + 2 * tid + 1),
                      tid, ctx, &re, &ro);
            cache[(size_t)ctx * ROW + LORA + 2 * tid] = __float2bfloat16_rn(re);
            cache[(size_t)ctx * ROW + LORA + 2 * tid + 1] = __float2bfloat16_rn(ro);
        }
    } else if (blockIdx.x == 1) {
        for (int q = tid; q < H * ROPE / 2; q += NT) {
            const int h = q / (ROPE / 2), i = q % (ROPE / 2);
            const int c = h * (NOPE + ROPE) + NOPE + 2 * i;
            float re, ro;
            rope_pair(mla_proj(ws, c), mla_proj(ws, c + 1), i, ctx, &re, &ro);
            ws[WS_QROPE + h * ROPE + 2 * i] = re;
            ws[WS_QROPE + h * ROPE + 2 * i + 1] = ro;
        }
    }
    for (int u = blockIdx.x; u < H * (LORA / 128); u += gridDim.x) {
        const int h = u / (LORA / 128), g = u % (LORA / 128);
        if (tid < NOPE)
            s.xs[tid] = mla_proj(ws, h * (NOPE + ROPE) + tid);
        __syncthreads();
        const int col = cb + h * (NOPE + VH) + lane * 4;
        const uint2 sv = *reinterpret_cast<const uint2*>(p.ks + (size_t)g * p.kn + col);
        const uint2 zv = *reinterpret_cast<const uint2*>(p.kz + (size_t)g * p.kn + col);
        const float sc[4] = {bf_lo(sv.x), bf_hi(sv.x), bf_lo(sv.y), bf_hi(sv.y)};
        const float z[4] = {bf_lo(zv.x), bf_hi(zv.x), bf_lo(zv.y), bf_hi(zv.y)};
        float qs[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            qs[i] = s.xs[lane * 4 + i] * sc[i];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kp = g * 64 + warp * 8 + j;
            const uint32_t w = __ldg(reinterpret_cast<const unsigned int*>(p.kq + (size_t)kp * p.kn + col));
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
    // A3: per (chunk of 256 rows, 8 heads): scores, max, exp-sum, latent mix
    const int nchunk = (L + LC - 1) / LC;
    for (int u = blockIdx.x; u < nchunk * (H / HG); u += gridDim.x) {
        const int chunk = u / (H / HG), hg = u % (H / HG);
        const int r0 = chunk * LC, nr = min(LC, L - r0);
        for (int i = tid; i < HG * ROW; i += NT) {
            const int hh = i / ROW, c = i % ROW, h = hg * HG + hh;
            s.xs[i] = c < LORA ? ws[WS_QLAT + h * LORA + c] : ws[WS_QROPE + h * ROPE + c - LORA];
        }
        __syncthreads();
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
                    acc[hh] = fmaf(v.x, s.xs[hh * ROW + 2 * pi], acc[hh]);
                    acc[hh] = fmaf(v.y, s.xs[hh * ROW + 2 * pi + 1], acc[hh]);
                }
            }
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) {
                const float sv = warp_sum(acc[hh]);
                if (lane == 0)
                    s.sm[r * HG + hh] = sv * scale;
            }
        }
        __syncthreads();
        if (warp < HG) {
            float m = -INFINITY;
            for (int r = lane; r < nr; r += 32)
                m = fmaxf(m, s.sm[r * HG + warp]);
#pragma unroll
            for (int o2 = 16; o2 > 0; o2 >>= 1)
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o2));
            float l = 0.f;
            for (int r = lane; r < nr; r += 32) {
                const float pv = __expf(s.sm[r * HG + warp] - m);
                s.sm[r * HG + warp] = pv;
                l += pv;
            }
            l = warp_sum(l);
            if (lane == 0) {
                s.st[warp] = m;
                s.st[HG + warp] = l;
            }
        }
        __syncthreads();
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
                    const float pv = s.sm[r * HG + hh];
                    a0[hh] = fmaf(pv, v.x, a0[hh]);
                    a1[hh] = fmaf(pv, v.y, a1[hh]);
                }
            }
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) {
                chw[2 * HG + hh * LORA + 2 * tid] = a0[hh];
                chw[2 * HG + hh * LORA + 2 * tid + 1] = a1[hh];
            }
            if (tid < 2 * HG)
                chw[tid] = s.st[tid];
        }
        __syncthreads();
    }
    grid.sync();
    // A4: per head: merge the chunks, o[h] = mix @ W_vb[h]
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
            s.xs[i] = v / Z;
        }
        __syncthreads();
        w4_tile(s.xs, 0, p.kq, p.ks, p.kz, p.kn, cb + h * (NOPE + VH) + NOPE,
                cb + h * (NOPE + VH) + NOPE + VH, 0, LORA, s.red, s.sm);
        if (tid < VH)
            ws[WS_OV + h * VH + tid] = bfr(s.sm[tid]);
        __syncthreads();
    }
    grid.sync();
    // A5: o_proj partials (nk rows 12288..16383)
    for (int i = tid; i < H * VH; i += NT)
        s.xs[i] = ws[WS_OV + i];
    __syncthreads();
    for (int u = blockIdx.x; u < (D / 128) * (C / KC5); u += gridDim.x) {
        const int tile = u / (C / KC5), ch = u % (C / KC5);
        const size_t r0 = 3 * (size_t)C;
        w4_tile(s.xs + ch * KC5, ch * KC5, p.nq + r0 / 2 * D, p.ns + r0 / 128 * D,
                p.nz + r0 / 128 * D, D, tile * 128, D, ch * KC5, KC5, s.red,
                ws + WS_PN + ch * D + tile * 128);
    }
    grid.sync();
    residual_attn(s, ws, C / KC5);
}

// ---------------------------------------------------------------- MoE
__device__ void route(Smem& s, const float* ws, int E)
{
    for (int e = threadIdx.x; e < E; e += NT)
        s.lg[e] = bfr(ws[WS_LOG + e]);
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -INFINITY;
        for (int e = 0; e < E; ++e)
            m = fmaxf(m, s.lg[e]);
        float z = 0.f;
        for (int e = 0; e < E; ++e)
            z += expf(s.lg[e] - m);
        unsigned taken[MAXE / 32] = {0u};
        float sum = 0.f;
        for (int j = 0; j < TOP; ++j) {
            int best = -1;
            for (int e = 0; e < E; ++e)
                if (!(taken[e >> 5] >> (e & 31) & 1u) && (best < 0 || s.lg[e] > s.lg[best]))
                    best = e;
            taken[best >> 5] |= 1u << (best & 31);
            s.sel[j] = best;
            s.wgt[j] = expf(s.lg[best] - m) / z;
            sum += s.wgt[j];
        }
        for (int j = 0; j < TOP; ++j)
            s.wgt[j] = s.wgt[j] / (sum + 1e-9f) * 2.446f;
    }
    __syncthreads();
}

__device__ void moe_layer(const Ptrs& p, Smem& s, cg::grid_group& grid, int m)
{
    const int tid = threadIdx.x;
    float* ws = p.ws;
    const int E = p.E;
    const int g0 = 49152 + m * (E + 1) * GU;                       // kn columns of expert 0
    const size_t d0 = 4 * (size_t)C + (size_t)m * (E + 1) * INTER;  // nk rows of expert 0
    const __nv_bfloat16* router = p.small + (size_t)m * D * E;
    rmsnorm(s);
    // M1: router logits, the shared expert's gate|up
    const int t1 = GU / 128;
    for (int u = blockIdx.x; u < 1 + t1 * NCH1; u += gridDim.x) {
        if (u == 0) {
            const int sl = NT / E, j = tid % E, q = tid / E;
            float v = 0.f;
            if (q < sl)       // slice q of sl over K; the last takes the rest
                for (int k = q * (D / sl); k < (q == sl - 1 ? D : (q + 1) * (D / sl)); ++k)
                    v = fmaf(s.xs[k], __bfloat162float(router[(size_t)k * E + j]), v);
            s.red[tid] = v;
            __syncthreads();
            if (tid < E) {
                float l = 0.f;
                for (int q2 = 0; q2 < sl; ++q2)
                    l += s.red[q2 * E + tid];
                ws[WS_LOG + tid] = l;
            }
            __syncthreads();
        } else {
            const int tile = (u - 1) / NCH1, ch = (u - 1) % NCH1;
            const int c = g0 + E * GU + tile * 128;
            w4_tile(s.xs, 0, p.kq, p.ks, p.kz, p.kn, c, c + 128, ch * KC1, KC1, s.red,
                    ws + WS_PK + ch * NE * GU + TOP * GU + tile * 128);
        }
    }
    grid.sync();
    // M2: route; the routed experts' gate|up
    route(s, ws, E);
    for (int u = blockIdx.x; u < TOP * t1 * NCH1; u += gridDim.x) {
        const int j = u / (t1 * NCH1), r = u % (t1 * NCH1), tile = r / NCH1, ch = r % NCH1;
        const int c = g0 + s.sel[j] * GU + tile * 128;
        w4_tile(s.xs, 0, p.kq, p.ks, p.kz, p.kn, c, c + 128, ch * KC1, KC1, s.red,
                ws + WS_PK + ch * NE * GU + j * GU + tile * 128);
    }
    grid.sync();
    // M3: h = silu(gate) * up, down's partials
    for (int u = blockIdx.x; u < NE * (D / 128) * (INTER / KC5); u += gridDim.x) {
        const int j = u / ((D / 128) * (INTER / KC5)), r = u % ((D / 128) * (INTER / KC5));
        const int tile = r / (INTER / KC5), ch = r % (INTER / KC5);
        const int e = j == TOP ? E : s.sel[j];
        for (int i = tid; i < KC5; i += NT) {
            const int c = ch * KC5 + i;
            float g = 0.f, up = 0.f;
#pragma unroll
            for (int q = 0; q < NCH1; ++q) {
                g += ws[WS_PK + q * NE * GU + j * GU + c];
                up += ws[WS_PK + q * NE * GU + j * GU + INTER + c];
            }
            s.xs[i] = g / (1.f + expf(-g)) * up;
        }
        __syncthreads();
        const size_t r0 = d0 + (size_t)e * INTER;
        w4_tile(s.xs, ch * KC5, p.nq + r0 / 2 * D, p.ns + r0 / 128 * D, p.nz + r0 / 128 * D,
                D, tile * 128, D, ch * KC5, KC5, s.red, ws + WS_PN + (j * 2 + ch) * D + tile * 128);
    }
    grid.sync();
    // the residual: hs = bf16(hs + bf16(shared + sum_j w_j routed_j))
    for (int n = tid; n < D; n += NT) {
        float acc = ws[WS_PN + (TOP * 2 + 0) * D + n] + ws[WS_PN + (TOP * 2 + 1) * D + n];
        for (int j = 0; j < TOP; ++j)
            acc = fmaf(s.wgt[j], ws[WS_PN + (j * 2) * D + n] + ws[WS_PN + (j * 2 + 1) * D + n],
                       acc);
        s.hs[n] = bfr(s.hs[n] + bfr(acc));
    }
    __syncthreads();
}

extern "C" __global__ void __launch_bounds__(NT, 2)
kbm02_kimi_linear_decode(__nv_bfloat16* __restrict__ hidden,
                         const uint8_t* __restrict__ kn_w_q,
                         const __nv_bfloat16* __restrict__ kn_scales,
                         const __nv_bfloat16* __restrict__ kn_zeros,
                         const uint8_t* __restrict__ nk_w_q,
                         const __nv_bfloat16* __restrict__ nk_scales,
                         const __nv_bfloat16* __restrict__ nk_zeros,
                         const __nv_bfloat16* __restrict__ small,
                         const __nv_bfloat16* __restrict__ conv_w, float* __restrict__ S,
                         __nv_bfloat16* __restrict__ state, float* __restrict__ ws, int ctx,
                         int n_exp)
{
    cg::grid_group grid = cg::this_grid();
    __shared__ Smem s;
    Ptrs p = {kn_w_q, kn_scales, kn_zeros, 64064 + 8192 * (n_exp + 1), nk_w_q, nk_scales,
              nk_zeros, small, conv_w, S, state, ws, n_exp, ctx};
    for (int i = threadIdx.x; i < D; i += NT)
        s.hs[i] = __bfloat162float(hidden[i]);
    __syncthreads();
    for (int L = 0; L < 3; ++L) {
        kda_layer(p, s, grid, L);
        moe_layer(p, s, grid, L);
    }
    mla_layer(p, s, grid);
    moe_layer(p, s, grid, 3);
    // every CTA read hidden before the first grid.sync: one CTA writes it
    if (blockIdx.x == 0)
        for (int i = threadIdx.x; i < D; i += NT)
            hidden[i] = __float2bfloat16_rn(s.hs[i]);
}
