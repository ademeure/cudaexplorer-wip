// kbm_moe_decode baseline: the block's MoE for one token, one cooperative
// launch (grid.sync() between phases).
//
//   P1  the router logits (bf16 GEMV, 2304 x E) and the shared expert's
//       gate|up (W4A16, 2048 columns) as partial sums over 3 K-chunks
//   P2  every CTA routes alike: bf16 logits, softmax, top 8 (ties to the
//       lower id), the weights renormalized x 2.446; then the 8 routed
//       experts' gate|up partials
//   P3  per (expert, 128 output columns, K-chunk of 512): h = silu(g) * u
//       for the chunk (f32, no rounding), then down's partial sums
//   P4  out = bf16(shared + sum_j w_j routed_j)
//
// Expert e (e = E: the shared one) is columns [2048 e, 2048 e + 2048) of
// the gate|up triple (gate first) and rows [1024 e, 1024 e + 1024) of the
// down triple. Every sum has one owner and a fixed order: deterministic.
// CUDA cores only.

#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <stdint.h>

namespace cg = cooperative_groups;

#define D 2304
#define INTER 1024
#define GU (2 * INTER)            // gate|up columns per expert
#define TOP 8
#define NE (TOP + 1)              // experts a token runs: 8 routed + shared
#define KC1 768
#define NCH1 (D / KC1)            // 3
#define KC3 512
#define NCH3 (INTER / KC3)        // 2
#define MAXE 256
#define NT 256

// workspace (floats)
#define WS_LOG 0                              // [MAXE] logits
#define WS_GU (WS_LOG + MAXE)                 // [NCH1][NE][GU]: slot TOP is shared
#define WS_DN (WS_GU + NCH1 * NE * GU)        // [NE][NCH3][D]

__device__ __forceinline__ float bfr(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

// out[c] = sum_{k in [k0, k0+kc)} x[k] * W[k][c0 + c] for c < 128, W the
// AWQ triple (wq [K/2][n], sc/zr [K/128][n]; rows of wq/sc/zr start at
// row 0 of the pointers); xs holds x[k] at xs[k - xk0].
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

// the routing, the same in every CTA: sel[j] (j < 8) the expert ids by
// descending logit (ties to the lower id), wgt[j] their weights
__device__ void route(const float* ws, int E, int* sel, float* wgt, float* lg)
{
    for (int e = threadIdx.x; e < E; e += NT)
        lg[e] = bfr(ws[WS_LOG + e]);
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = -INFINITY;
        for (int e = 0; e < E; ++e)
            m = fmaxf(m, lg[e]);
        float z = 0.f;
        for (int e = 0; e < E; ++e)
            z += expf(lg[e] - m);
        unsigned taken[MAXE / 32] = {0u};
        float sum = 0.f;
        for (int j = 0; j < TOP; ++j) {
            int best = -1;
            for (int e = 0; e < E; ++e)
                if (!(taken[e >> 5] >> (e & 31) & 1u) && (best < 0 || lg[e] > lg[best]))
                    best = e;
            taken[best >> 5] |= 1u << (best & 31);
            sel[j] = best;
            wgt[j] = expf(lg[best] - m) / z;
            sum += wgt[j];
        }
        for (int j = 0; j < TOP; ++j)
            wgt[j] = wgt[j] / (sum + 1e-9f) * 2.446f;
    }
    __syncthreads();
}

// 2 CTAs an SM: the 2 * num_sms cooperative grid
extern "C" __global__ void __launch_bounds__(NT, 2)
kbm_moe_decode(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ router_w,
               const uint8_t* __restrict__ gu_w_q, const __nv_bfloat16* __restrict__ gu_scales,
               const __nv_bfloat16* __restrict__ gu_zeros, const uint8_t* __restrict__ dn_w_q,
               const __nv_bfloat16* __restrict__ dn_scales,
               const __nv_bfloat16* __restrict__ dn_zeros, __nv_bfloat16* __restrict__ out,
               float* __restrict__ ws, int n_exp)
{
    cg::grid_group grid = cg::this_grid();
    __shared__ float xs[D];
    __shared__ float red[(NT / 32) * 128];
    __shared__ float lg[MAXE];
    __shared__ int sel[TOP];
    __shared__ float wgt[TOP];
    const int tid = threadIdx.x;
    const int E = n_exp;
    const int ngu = (E + 1) * GU;               // columns of the gate|up triple

    // ---- P1: router logits; the shared expert's gate|up
    for (int i = tid; i < D; i += NT)
        xs[i] = __bfloat162float(x[i]);
    __syncthreads();
    const int t1 = GU / 128;
    for (int u = blockIdx.x; u < 1 + t1 * NCH1; u += gridDim.x) {
        if (u == 0) {
            // E columns; thread = (column, K-slice) with 256 / E slices
            const int sl = NT / E, j = tid % E, s = tid / E;
            float v = 0.f;
            if (s < sl)       // slice s of sl over K; the last takes the rest
                for (int k = s * (D / sl); k < (s == sl - 1 ? D : (s + 1) * (D / sl)); ++k)
                    v = fmaf(xs[k], __bfloat162float(router_w[(size_t)k * E + j]), v);
            red[tid] = v;
            __syncthreads();
            if (tid < E) {
                float l = 0.f;
                for (int q = 0; q < sl; ++q)
                    l += red[q * E + tid];
                ws[WS_LOG + tid] = l;
            }
            __syncthreads();
        } else {
            const int tile = (u - 1) / NCH1, ch = (u - 1) % NCH1;
            w4_tile(xs, 0, gu_w_q, gu_scales, gu_zeros, ngu, E * GU + tile * 128, ch * KC1, KC1,
                    red, ws + WS_GU + (ch * NE + TOP) * GU + tile * 128);
        }
    }
    grid.sync();

    // ---- P2: route; the routed experts' gate|up
    route(ws, E, sel, wgt, lg);
    for (int u = blockIdx.x; u < TOP * t1 * NCH1; u += gridDim.x) {
        const int j = u / (t1 * NCH1), r = u % (t1 * NCH1), tile = r / NCH1, ch = r % NCH1;
        w4_tile(xs, 0, gu_w_q, gu_scales, gu_zeros, ngu, sel[j] * GU + tile * 128, ch * KC1,
                KC1, red, ws + WS_GU + (ch * NE + j) * GU + tile * 128);
    }
    grid.sync();

    // ---- P3: h = silu(gate) * up, then down's partials
    for (int u = blockIdx.x; u < NE * (D / 128) * NCH3; u += gridDim.x) {
        const int j = u / ((D / 128) * NCH3), r = u % ((D / 128) * NCH3);
        const int tile = r / NCH3, ch = r % NCH3;
        const int e = j == TOP ? E : sel[j];
        for (int i = tid; i < KC3; i += NT) {
            const int c = ch * KC3 + i;
            float g = 0.f, up = 0.f;
#pragma unroll
            for (int q = 0; q < NCH1; ++q) {
                g += ws[WS_GU + (q * NE + j) * GU + c];
                up += ws[WS_GU + (q * NE + j) * GU + INTER + c];
            }
            xs[i] = g / (1.f + expf(-g)) * up;
        }
        __syncthreads();
        // expert e's rows of down start at row e * INTER
        w4_tile(xs, ch * KC3, dn_w_q + (size_t)e * (INTER / 2) * D,
                dn_scales + (size_t)e * (INTER / 128) * D, dn_zeros + (size_t)e * (INTER / 128) * D,
                D, tile * 128, ch * KC3, KC3, red, ws + WS_DN + (j * NCH3 + ch) * D + tile * 128);
    }
    grid.sync();

    // ---- P4: out
    for (int n = blockIdx.x * NT + tid; n < D; n += gridDim.x * NT) {
        float acc = 0.f;
#pragma unroll
        for (int ch = 0; ch < NCH3; ++ch)
            acc += ws[WS_DN + (TOP * NCH3 + ch) * D + n];
        for (int j = 0; j < TOP; ++j) {
            float v = 0.f;
#pragma unroll
            for (int ch = 0; ch < NCH3; ++ch)
                v += ws[WS_DN + (j * NCH3 + ch) * D + n];
            acc = fmaf(wgt[j], v, acc);
        }
        out[n] = __float2bfloat16_rn(acc);
    }
}
