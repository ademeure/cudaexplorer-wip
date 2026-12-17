// fp8_multi_gemv.cu — four independent FP8 GEMVs for T tokens, ONE launch.
//
// This is the multi-token-prediction / speculative-decode shape: a handful of
// tokens go through several unrelated projections at once, and every weight
// row should be read from memory ONCE for all T tokens.
//
// Contract, for each group g in 0..3:  y_g[t][n] = sum_k dequant(w_g[n][k]) * x_g[t][k]
//   x_g  bf16      [T][K_g]        T token vectors, token major
//   w_g  e4m3 u8   [N_g][K_g]      weight codes, row major
//   s_g  ue8m0 u8  [N_g][K_g/128]  one power-of-two scale per 128 k of a row
//   y_g  bf16      [T][N_g]        the outputs, token major
// Shapes (N, K): (1536, 7168) (576, 7168) (4096, 1536) (7168, 2048).
// One warp owns one (group, row) and holds T float32 accumulators, so the
// weight row is read once and reused across tokens. The rows of all four
// groups lie end to end over the grid.
// NOT optimized: byte loads, the scale is re-read per element, no shared
// tiling of x, no vector loads. The LAYOUT is the real one.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

constexpr int WARP = 32;
constexpr int WARPS_PER_BLOCK = 8;                  // 8 output rows per block
constexpr int THREADS = WARP * WARPS_PER_BLOCK;     // 256
constexpr int SCALE_BLOCK = 128;                    // k values per ue8m0 scale

// group shapes (N = rows of w = len of one y token, K = len of one x token)
constexpr int N0 = 1536, K0 = 7168;
constexpr int N1 = 576, K1 = 7168;
constexpr int N2 = 4096, K2 = 1536;
constexpr int N3 = 7168, K3 = 2048;

constexpr int blocks_for(int n) {
    return (n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
}
constexpr int BLOCKS0 = blocks_for(N0);             // 192
constexpr int BLOCKS1 = blocks_for(N1);             // 72
constexpr int BLOCKS2 = blocks_for(N2);             // 512
constexpr int BLOCKS3 = blocks_for(N3);             // 896
constexpr int BLOCKS_TOTAL = BLOCKS0 + BLOCKS1 + BLOCKS2 + BLOCKS3;
static_assert(BLOCKS_TOTAL == 1672, "grid.x in the plan file must match");

// A ue8m0 scale code s means 2^(s-127). A float32 with exponent field s and
// no mantissa IS that value, so one shift builds it.
//
// The shift is WRONG for two of the 256 codes, on purpose:
//   code 0   gives 0.0 here. The format says 2^-127.
//   code 255 gives +Inf here. The format says NaN.
// Neither code can arrive. quantize_e4m3_blocks emits code 255 only for a
// NaN scale. It emits code 0 only when a block's largest magnitude is under
// 448 * 2^-127 (about 2.6e-36). These plans feed finite weights near
// 1/sqrt(K), and an all-zero block takes the fixed code 127. The one-shift
// decode is the point of a reference kernel, so it stays.
__device__ __forceinline__ float ue8m0(uint8_t s) {
    return __uint_as_float((unsigned int)s << 23);
}

// One e4m3 code -> float32. 1 sign, 4 exponent (bias 7), 3 mantissa, no
// infinity. Codes 0x7F and 0xFF are the only NaNs. The sign rides through
// the NaN branch, so 0xFF gives -NaN, the same as quantref's host table.
// The block quantizer saturates at 448 (code 0x7E) and emits neither NaN
// code, so this branch never runs for these plans.
__device__ __forceinline__ float decode_e4m3(uint8_t b) {
    const unsigned int sign = (unsigned int)(b & 0x80u) << 24;
    const unsigned int e = (b >> 3) & 0xFu;
    const unsigned int m = b & 7u;
    float v;
    if (e == 0u) {
        v = (float)m * (1.0f / 512.0f);         // subnormal: m * 2^-9
    } else if (e == 15u && m == 7u) {
        v = __uint_as_float(0x7FC00000u);       // NaN; the sign joins below
    } else {
        v = __uint_as_float(((e + 120u) << 23) | (m << 20));
    }
    return __uint_as_float(__float_as_uint(v) | sign);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One group. `block` is the block index inside this group.
template <int N, int K, int T>
__device__ __forceinline__ void mgemv_group(const __nv_bfloat16* __restrict__ x,
                                            const uint8_t* __restrict__ w,
                                            const uint8_t* __restrict__ s,
                                            __nv_bfloat16* __restrict__ y,
                                            int block) {
    static_assert(K % SCALE_BLOCK == 0, "K must be a multiple of 128");
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const int row = block * WARPS_PER_BLOCK + warp;
    if (row >= N) return;
    const uint8_t* wrow = w + (size_t)row * K;
    const uint8_t* srow = s + (size_t)row * (K / SCALE_BLOCK);
    float acc[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
    for (int k = lane; k < K; k += WARP) {
        // read the weight ONCE, use it for every token
        const float wv = ue8m0(srow[k / SCALE_BLOCK]) * decode_e4m3(wrow[k]);
        #pragma unroll
        for (int t = 0; t < T; ++t)
            acc[t] += wv * __bfloat162float(x[(size_t)t * K + k]);
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * N + row] = __float2bfloat16_rn(v);
    }
}

// The one launch. grid = BLOCKS_TOTAL, block = THREADS.
template <int T>
__device__ __forceinline__ void multi_body(
        const __nv_bfloat16* __restrict__ x0, const uint8_t* __restrict__ w0,
        const uint8_t* __restrict__ s0, __nv_bfloat16* __restrict__ y0,
        const __nv_bfloat16* __restrict__ x1, const uint8_t* __restrict__ w1,
        const uint8_t* __restrict__ s1, __nv_bfloat16* __restrict__ y1,
        const __nv_bfloat16* __restrict__ x2, const uint8_t* __restrict__ w2,
        const uint8_t* __restrict__ s2, __nv_bfloat16* __restrict__ y2,
        const __nv_bfloat16* __restrict__ x3, const uint8_t* __restrict__ w3,
        const uint8_t* __restrict__ s3, __nv_bfloat16* __restrict__ y3) {
    int b = blockIdx.x;
    if (b < BLOCKS0) { mgemv_group<N0, K0, T>(x0, w0, s0, y0, b); return; }
    b -= BLOCKS0;
    if (b < BLOCKS1) { mgemv_group<N1, K1, T>(x1, w1, s1, y1, b); return; }
    b -= BLOCKS1;
    if (b < BLOCKS2) { mgemv_group<N2, K2, T>(x2, w2, s2, y2, b); return; }
    b -= BLOCKS2;
    if (b < BLOCKS3) { mgemv_group<N3, K3, T>(x3, w3, s3, y3, b); return; }
}

// ---- one entry per token count ------------------------------------------

extern "C" __global__ void __launch_bounds__(THREADS)
fp8_multi_gemv_t1(const __nv_bfloat16* __restrict__ x0, const uint8_t* __restrict__ w0,
                  const uint8_t* __restrict__ s0, __nv_bfloat16* __restrict__ y0,
                  const __nv_bfloat16* __restrict__ x1, const uint8_t* __restrict__ w1,
                  const uint8_t* __restrict__ s1, __nv_bfloat16* __restrict__ y1,
                  const __nv_bfloat16* __restrict__ x2, const uint8_t* __restrict__ w2,
                  const uint8_t* __restrict__ s2, __nv_bfloat16* __restrict__ y2,
                  const __nv_bfloat16* __restrict__ x3, const uint8_t* __restrict__ w3,
                  const uint8_t* __restrict__ s3, __nv_bfloat16* __restrict__ y3) {
    multi_body<1>(x0, w0, s0, y0, x1, w1, s1, y1,
                  x2, w2, s2, y2, x3, w3, s3, y3);
}

extern "C" __global__ void __launch_bounds__(THREADS)
fp8_multi_gemv_t4(const __nv_bfloat16* __restrict__ x0, const uint8_t* __restrict__ w0,
                  const uint8_t* __restrict__ s0, __nv_bfloat16* __restrict__ y0,
                  const __nv_bfloat16* __restrict__ x1, const uint8_t* __restrict__ w1,
                  const uint8_t* __restrict__ s1, __nv_bfloat16* __restrict__ y1,
                  const __nv_bfloat16* __restrict__ x2, const uint8_t* __restrict__ w2,
                  const uint8_t* __restrict__ s2, __nv_bfloat16* __restrict__ y2,
                  const __nv_bfloat16* __restrict__ x3, const uint8_t* __restrict__ w3,
                  const uint8_t* __restrict__ s3, __nv_bfloat16* __restrict__ y3) {
    multi_body<4>(x0, w0, s0, y0, x1, w1, s1, y1,
                  x2, w2, s2, y2, x3, w3, s3, y3);
}

extern "C" __global__ void __launch_bounds__(THREADS)
fp8_multi_gemv_t8(const __nv_bfloat16* __restrict__ x0, const uint8_t* __restrict__ w0,
                  const uint8_t* __restrict__ s0, __nv_bfloat16* __restrict__ y0,
                  const __nv_bfloat16* __restrict__ x1, const uint8_t* __restrict__ w1,
                  const uint8_t* __restrict__ s1, __nv_bfloat16* __restrict__ y1,
                  const __nv_bfloat16* __restrict__ x2, const uint8_t* __restrict__ w2,
                  const uint8_t* __restrict__ s2, __nv_bfloat16* __restrict__ y2,
                  const __nv_bfloat16* __restrict__ x3, const uint8_t* __restrict__ w3,
                  const uint8_t* __restrict__ s3, __nv_bfloat16* __restrict__ y3) {
    multi_body<8>(x0, w0, s0, y0, x1, w1, s1, y1,
                  x2, w2, s2, y2, x3, w3, s3, y3);
}
