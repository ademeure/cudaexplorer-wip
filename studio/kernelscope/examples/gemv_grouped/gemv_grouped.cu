// Grouped GEMV with a fused RMSNorm — the flagship plan-file example.
//
// One kernel runs G independent GEMVs:  y_g = W_g · rmsnorm(x_g) * nw_g.
// The SHAPES are compile time (constexpr per group), the POINTERS are kernel
// parameters. This is the DeepSeek-V4-Flash decode shape: many small GEMVs of
// different sizes, one launch, one buffer per matrix.
//
// Layout: one warp per output row. Each block first computes the RMSNorm
// scale of its group's x into shared memory (all warps help), then every warp
// does one dot product over K with bf16x2 loads. Output is fp32.
//
// Portable: bf16 loads work on sm_80+ (the L4, sm_89, included). Swap
// the weight type for fp8/fp4 on sm_100+ when iterating on the real thing.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

constexpr int WARP = 32;
constexpr int WARPS_PER_BLOCK = 8;                 // 8 rows per block
constexpr int THREADS = WARP * WARPS_PER_BLOCK;

// group shapes (N = rows of W = len(y), K = cols of W = len(x)).
// DEMO sizes: the whole input set (three bf16 weight matrices) must fit the
// MCP boundary's ~1.9 MB inline payload ceiling (docs/OUTPUT_PANE.md), so
// this is the decode shape scaled down 4-16x. Real V4-Flash sizes (e.g.
// 1024x4096) need staged data on the worker — an open point, not a plan
// change: only these constants and the plan's `dims` move.
constexpr int N0 = 256, K0 = 1024;
constexpr int N1 = 128, K1 = 1024;
constexpr int N2 = 512, K2 = 256;
constexpr int BLOCKS0 = (N0 + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
constexpr int BLOCKS1 = (N1 + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
constexpr int BLOCKS2 = (N2 + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
constexpr int BLOCKS_TOTAL = BLOCKS0 + BLOCKS1 + BLOCKS2;   // grid.x = 112
static_assert(BLOCKS_TOTAL == 112, "grid.x in the plan file must match");

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One group. `block` is the block index inside this group.
template <int N, int K>
__device__ __forceinline__ void gemv_group(const __nv_bfloat16* __restrict__ W,
                                           const __nv_bfloat16* __restrict__ x,
                                           const float* __restrict__ nw,
                                           float* __restrict__ y,
                                           float eps, int block) {
    __shared__ float s_part[WARPS_PER_BLOCK];
    __shared__ float s_scale;
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;

    // 1. RMSNorm scale of x: 1 / sqrt(mean(x^2) + eps). Every block redoes
    //    this (x is tiny next to W, so it is cheap and keeps blocks independent).
    float ss = 0.f;
    for (int k = threadIdx.x; k < K; k += THREADS) {
        float v = __bfloat162float(x[k]);
        ss += v * v;
    }
    ss = warp_sum(ss);
    if (lane == 0) s_part[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = lane < WARPS_PER_BLOCK ? s_part[lane] : 0.f;
        t = warp_sum(t);
        if (lane == 0) s_scale = rsqrtf(t / (float)K + eps);
    }
    __syncthreads();
    const float scale = s_scale;

    // 2. One warp per output row: y[row] = sum_k W[row,k] * (x[k]*scale*nw[k]).
    const int row = block * WARPS_PER_BLOCK + warp;
    if (row >= N) return;
    const __nv_bfloat162* W2 = reinterpret_cast<const __nv_bfloat162*>(W + (size_t)row * K);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x);
    const float2* nw2 = reinterpret_cast<const float2*>(nw);
    float acc = 0.f;
    #pragma unroll 4
    for (int k2 = lane; k2 < K / 2; k2 += WARP) {
        float2 w = __bfloat1622float2(W2[k2]);
        float2 xv = __bfloat1622float2(x2[k2]);
        float2 g = nw2[k2];
        acc += w.x * (xv.x * scale * g.x) + w.y * (xv.y * scale * g.y);
    }
    acc = warp_sum(acc);
    if (lane == 0) y[row] = acc;
}

// The one launch. grid = BLOCKS_TOTAL, block = THREADS.
extern "C" __global__ void __launch_bounds__(THREADS)
gemv_grouped(const __nv_bfloat16* __restrict__ w0, const __nv_bfloat16* __restrict__ x0,
             const float* __restrict__ nw0, float* __restrict__ y0,
             const __nv_bfloat16* __restrict__ w1, const __nv_bfloat16* __restrict__ x1,
             const float* __restrict__ nw1, float* __restrict__ y1,
             const __nv_bfloat16* __restrict__ w2, const __nv_bfloat16* __restrict__ x2,
             const float* __restrict__ nw2, float* __restrict__ y2,
             float eps) {
    int b = blockIdx.x;
    if (b < BLOCKS0) { gemv_group<N0, K0>(w0, x0, nw0, y0, eps, b); return; }
    b -= BLOCKS0;
    if (b < BLOCKS1) { gemv_group<N1, K1>(w1, x1, nw1, y1, eps, b); return; }
    b -= BLOCKS1;
    if (b < BLOCKS2) { gemv_group<N2, K2>(w2, x2, nw2, y2, eps, b); return; }
}
