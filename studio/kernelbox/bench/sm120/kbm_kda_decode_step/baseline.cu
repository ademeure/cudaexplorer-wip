// kbm_kda_decode_step baseline: one KDA layer for one token, one
// cooperative launch (grid.sync() between phases).
//
//   P1  the projections x @ [Wq|Wk|Wv|Wg] (W4A16, N = 16384) as partial
//       sums over 3 K-chunks of 768, and beta's bf16 GEMV (2304 x 32)
//   P2  per (head, 32 v-columns): sum the partials, round to bf16, the
//       short conv + SiLU of q, k and the block's v; decay, the delta-rule
//       update of S[h][:, cols] in place, and o[h][cols]
//   P3  o_proj (W4A16, 4096 -> 2304) as partial sums over 8 K-chunks of
//       512; the conv windows shift (no one reads the old rows after P2)
//   P4  o = bf16(sum of the o_proj partials)
//
// Every sum has one owner and a fixed order: the result is deterministic.
// A W4A16 tile is 128 columns x one K-chunk; 8 warps split the chunk's
// k-pairs and each lane owns 4 adjacent columns (one u32 of codes per
// k-pair). CUDA cores only.

#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <stdint.h>

namespace cg = cooperative_groups;

#define D 2304
#define H 32
#define DK 128
#define C 4096
#define NQ (4 * C)          // q|k|v|g columns
#define KC1 768             // P1 K-chunk
#define NCH1 (D / KC1)      // 3
#define KC3 512             // P3 K-chunk
#define NCH3 (C / KC3)      // 8
#define NT 256

// workspace (floats)
#define WS_P1 0                           // [NCH1][NQ]
#define WS_BETA (WS_P1 + NCH1 * NQ)       // [H] bf16-rounded beta logits
#define WS_O (WS_BETA + H)                // [C] o before o_proj, bf16-rounded
#define WS_P3 (WS_O + C)                  // [NCH3][D]

__device__ __forceinline__ float bfr(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

// out[c] = sum_{k in [k0, k0+kc)} x[k] * W[k][c0 + c] for c < 128, W the
// AWQ triple (wq [K/2][n], sc/zr [K/128][n]); xs holds x[k] at xs[k - xk0].
__device__ void w4_tile(const float* xs, int xk0, const uint8_t* __restrict__ wq,
                        const __nv_bfloat16* __restrict__ sc, const __nv_bfloat16* __restrict__ zr,
                        int n, int c0, int k0, int kc, float* red, float* __restrict__ out)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int col = c0 + lane * 4;
    float a[4] = {0.f, 0.f, 0.f, 0.f};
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
#pragma unroll
    for (int i = 0; i < 4; ++i)
        red[warp * 128 + lane * 4 + i] = a[i];
    __syncthreads();
    if (threadIdx.x < 128) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NT / 32; ++w)
            v += red[w * 128 + threadIdx.x];
        out[threadIdx.x] = v;
    }
    __syncthreads();
}

__device__ __forceinline__ float silu(float v) { return v / (1.f + __expf(-v)); }

// the bf16 projection output of column c (q|k|v|g), from P1's partials
__device__ __forceinline__ float proj(const float* ws, int c)
{
    float v = 0.f;
#pragma unroll
    for (int ch = 0; ch < NCH1; ++ch)
        v += ws[WS_P1 + ch * NQ + c];
    return bfr(v);
}

// one short-conv channel: window (oldest first) + the new value
__device__ __forceinline__ float conv_ch(const __nv_bfloat16* __restrict__ conv,
                                         const __nv_bfloat16* __restrict__ conv_w,
                                         int i, int c, float val)
{
    const __nv_bfloat16* w = conv_w + ((size_t)i * C + c) * 4;
    float acc = __bfloat162float(conv[(i * 3 + 0) * C + c]) * __bfloat162float(w[0]);
    acc = fmaf(__bfloat162float(conv[(i * 3 + 1) * C + c]), __bfloat162float(w[1]), acc);
    acc = fmaf(__bfloat162float(conv[(i * 3 + 2) * C + c]), __bfloat162float(w[2]), acc);
    acc = fmaf(val, __bfloat162float(w[3]), acc);
    return bfr(silu(acc));
}

// 2 CTAs an SM: the 2 * num_sms cooperative grid
extern "C" __global__ void __launch_bounds__(NT, 2)
kbm_kda_decode_step(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w_q,
                    const __nv_bfloat16* __restrict__ scales,
                    const __nv_bfloat16* __restrict__ zeros,
                    const __nv_bfloat16* __restrict__ beta_w,
                    const __nv_bfloat16* __restrict__ conv_w,
                    const uint8_t* __restrict__ o_w_q,
                    const __nv_bfloat16* __restrict__ o_scales,
                    const __nv_bfloat16* __restrict__ o_zeros,
                    float* __restrict__ S, __nv_bfloat16* __restrict__ conv,
                    __nv_bfloat16* __restrict__ o, float* __restrict__ ws)
{
    cg::grid_group grid = cg::this_grid();
    __shared__ float xs[C];
    __shared__ float red[(NT / 32) * 128];
    __shared__ float vq[DK], vk[DK], vdec[DK], vv[32], pred[NT];
    const int tid = threadIdx.x;

    // ---- P1: projection partials, and beta
    for (int i = tid; i < D; i += NT)
        xs[i] = __bfloat162float(x[i]);
    __syncthreads();
    for (int u = blockIdx.x; u < (NQ / 128) * NCH1 + 1; u += gridDim.x) {
        if (u < (NQ / 128) * NCH1) {
            const int tile = u / NCH1, ch = u % NCH1;
            w4_tile(xs, 0, w_q, scales, zeros, NQ, tile * 128, ch * KC1, KC1, red,
                    ws + WS_P1 + ch * NQ + tile * 128);
        } else {
            // beta logits: 32 columns, 8 K-slices of 288 rows
            const int j = tid & 31, sl = tid >> 5;
            float v = 0.f;
            for (int k = sl * (D / 8); k < (sl + 1) * (D / 8); ++k)
                v = fmaf(xs[k], __bfloat162float(beta_w[k * H + j]), v);
            red[sl * 32 + j] = v;
            __syncthreads();
            if (tid < 32) {
                float b = 0.f;
                for (int s = 0; s < 8; ++s)
                    b += red[s * 32 + tid];
                ws[WS_BETA + tid] = bfr(b);
            }
            __syncthreads();
        }
    }
    grid.sync();

    // ---- P2: per (head, 32 v-columns): conv, decay, S update, o
    for (int u = blockIdx.x; u < H * (DK / 32); u += gridDim.x) {
        const int h = u / (DK / 32), jb = u % (DK / 32);
        if (tid < DK) {
            const int c = h * DK + tid;
            vq[tid] = conv_ch(conv, conv_w, 0, c, proj(ws, c)) * rsqrtf((float)DK);
            vk[tid] = conv_ch(conv, conv_w, 1, c, proj(ws, C + c));
            const float g = proj(ws, 3 * C + c);
            const float sp = g > 20.f ? g : log1pf(expf(g));
            vdec[tid] = expf(-sp);
        } else if (tid < DK + 32) {
            const int c = h * DK + jb * 32 + (tid - DK);
            vv[tid - DK] = conv_ch(conv, conv_w, 2, c, proj(ws, 2 * C + c));
        }
        __syncthreads();
        const float beta = 1.f / (1.f + expf(-ws[WS_BETA + h]));
        // thread: column j of the block, rows i in [sl*16, sl*16+16)
        const int j = tid & 31, sl = tid >> 5;
        float* Sh = S + (size_t)h * DK * DK + jb * 32 + j;
        float s[16];
        float pp = 0.f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int i = sl * 16 + r;
            s[r] = Sh[(size_t)i * DK] * vdec[i];
            pp = fmaf(s[r], vk[i], pp);
        }
        pred[tid] = pp;
        __syncthreads();
        float pr = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q)
            pr += pred[q * 32 + j];
        const float dv = beta * (vv[j] - pr);
        float oo = 0.f;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int i = sl * 16 + r;
            const float sn = fmaf(vk[i], dv, s[r]);
            Sh[(size_t)i * DK] = sn;
            oo = fmaf(sn, vq[i], oo);
        }
        __syncthreads();
        pred[tid] = oo;
        __syncthreads();
        if (tid < 32) {
            float ov = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q)
                ov += pred[q * 32 + tid];
            ws[WS_O + h * DK + jb * 32 + tid] = bfr(ov);
        }
        __syncthreads();
    }
    grid.sync();

    // ---- P3: o_proj partials; the conv windows shift
    for (int i = tid; i < C; i += NT)
        xs[i] = ws[WS_O + i];
    __syncthreads();
    for (int u = blockIdx.x; u < (D / 128) * NCH3; u += gridDim.x) {
        const int tile = u / NCH3, ch = u % NCH3;
        w4_tile(xs + ch * KC3, ch * KC3, o_w_q, o_scales, o_zeros, D, tile * 128, ch * KC3,
                KC3, red, ws + WS_P3 + ch * D + tile * 128);
    }
    for (int c = blockIdx.x * NT + tid; c < 3 * C; c += gridDim.x * NT) {
        const int i = c / C, cc = c % C;
        const __nv_bfloat16 r1 = conv[(i * 3 + 1) * C + cc], r2 = conv[(i * 3 + 2) * C + cc];
        conv[(i * 3 + 0) * C + cc] = r1;
        conv[(i * 3 + 1) * C + cc] = r2;
        conv[(i * 3 + 2) * C + cc] = __float2bfloat16_rn(proj(ws, c));
    }
    grid.sync();

    // ---- P4: o
    for (int n = blockIdx.x * NT + tid; n < D; n += gridDim.x * NT) {
        float v = 0.f;
#pragma unroll
        for (int ch = 0; ch < NCH3; ++ch)
            v += ws[WS_P3 + ch * D + n];
        o[n] = __float2bfloat16_rn(v);
    }
}
