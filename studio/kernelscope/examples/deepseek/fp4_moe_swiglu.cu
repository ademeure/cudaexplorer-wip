// fp4_moe_swiglu.cu — an FP4 SwiGLU mixture-of-experts block, ONE launch.
//
// Contract:  y[h] = sum over experts e of  rw[e] * W_down_e . hid_e
//            hid_e = silu(W_gate_e . x) * (W_up_e . x)    (elementwise)
//   x       bf16     [H]                  the token, H = 4096
//   w_gate  e2m1 u8  [E][D][H/2]          packed FP4, D = 2048 rows of H
//   s_gate  ue8m0 u8 [E][D][H/32]         one scale per 32 h of a row
//   w_up / s_up : the same shapes as gate.
//   w_down  e2m1 u8  [E][H][D/2]          packed FP4, H rows of D
//   s_down  ue8m0 u8 [E][H][D/32]
//   rw      f32      [E]   routing weights, GIVEN — this kernel never routes
//   acc     f32      [H]   scratch, zero on entry, float32 atomics land here
//   counter u32      [1]   scratch, zero on entry, the finish ticket
//   y       bf16     [H]   the output
//
// WHY the atomics and the last-block finish: the sum over experts and over
// the D hidden rows is a SPLIT REDUCTION, and the whole block must be one
// launch. Each block owns one expert and 8 hidden rows, so no block holds a
// whole output element. Blocks add their part into `acc`, then each block
// takes a ticket; the block that draws the last ticket converts `acc` to
// bf16, writes `y`, and zeroes `acc` and `counter` again so the next launch
// starts clean (benchmarking launches this kernel many times). A tuned
// kernel may change the split, but it must keep this contract: same
// buffers, same layouts, scratch clean on exit.
//
// Grid: E * (D/8) blocks of 256 threads. NOT optimized: byte loads, no
// shared tiling of x, one atomicAdd per output element per block.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

constexpr int WARP = 32;
constexpr int WARPS_PER_BLOCK = 8;
constexpr int THREADS = WARP * WARPS_PER_BLOCK;     // 256
constexpr int ROWS_PER_BLOCK = WARPS_PER_BLOCK;     // 8 hidden rows per block
constexpr int H = 4096;                             // model hidden size
constexpr int D = 2048;                             // expert hidden size
constexpr int SCALE_BLOCK = 32;                     // values per ue8m0 scale
constexpr int BLOCKS_PER_EXPERT = D / ROWS_PER_BLOCK;   // 256

// The 8 rows of a block are 4 packed bytes of a W_down row, and 8 divides
// SCALE_BLOCK, so those 8 values share ONE scale byte. Both facts are used
// by the down pass below.
static_assert(ROWS_PER_BLOCK % 2 == 0, "8 rows must be a whole number of bytes");
static_assert(SCALE_BLOCK % ROWS_PER_BLOCK == 0, "8 rows must share one scale");
static_assert(6 * BLOCKS_PER_EXPERT == 1536, "grid.x for fp4_moe_swiglu_e6");
static_assert(2 * BLOCKS_PER_EXPERT == 512, "grid.x for fp4_moe_swiglu_e2");

// A ue8m0 scale code s means 2^(s-127). A float32 with exponent field s and
// no mantissa IS that value, so one shift builds it.
//
// The shift is WRONG for two of the 256 codes, on purpose:
//   code 0   gives 0.0 here. The format says 2^-127.
//   code 255 gives +Inf here. The format says NaN.
// Neither code can arrive. quantize_e2m1_blocks emits code 255 only for a
// NaN scale. It emits code 0 only when a block's largest magnitude is under
// 6 * 2^-127 (about 3.5e-38). These plans feed finite weights near
// 1/sqrt(K), and an all-zero block takes the fixed code 127. The one-shift
// decode is the point of a reference kernel, so it stays.
__device__ __forceinline__ float ue8m0(uint8_t s) {
    return __uint_as_float((unsigned int)s << 23);
}

// One e2m1 nibble -> float32. 1 sign (bit 3), 2 exponent (bias 1), 1
// mantissa. Magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4, 6. No NaN, no infinity.
__device__ __forceinline__ float decode_e2m1(unsigned int c) {
    const unsigned int e = (c >> 1) & 3u;
    const unsigned int m = c & 1u;
    const float v = (e == 0u) ? (m ? 0.5f : 0.0f)
                              : __uint_as_float(((e + 126u) << 23) | (m << 22));
    return __uint_as_float(__float_as_uint(v) | ((c & 8u) << 28));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float silu(float v) {
    return v / (1.0f + __expf(-v));
}

template <int E>
__device__ __forceinline__ void moe_body(
        const __nv_bfloat16* __restrict__ x,
        const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ s_gate,
        const uint8_t* __restrict__ w_up, const uint8_t* __restrict__ s_up,
        const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ s_down,
        const float* __restrict__ rw,
        float* __restrict__ acc, unsigned int* __restrict__ counter,
        __nv_bfloat16* __restrict__ y) {
    __shared__ float s_hid[ROWS_PER_BLOCK];
    __shared__ bool s_last;
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const int e = blockIdx.x / BLOCKS_PER_EXPERT;      // this block's expert
    const int jb = blockIdx.x % BLOCKS_PER_EXPERT;     // its row block
    const int j0 = jb * ROWS_PER_BLOCK;                // its first hidden row
    const int j = j0 + warp;                           // this warp's row

    // ---- 1. gate and up: two dot products of length H for row j ---------
    const size_t wrow = ((size_t)e * D + j) * (H / 2);
    const size_t srow = ((size_t)e * D + j) * (H / SCALE_BLOCK);
    float g = 0.0f, u = 0.0f;
    for (int t = lane; t < H / 2; t += WARP) {
        const int h = 2 * t;
        const int sb = h / SCALE_BLOCK;
        const float x0 = __bfloat162float(x[h]);
        const float x1 = __bfloat162float(x[h + 1]);
        const uint8_t bg = w_gate[wrow + t];
        const uint8_t bu = w_up[wrow + t];
        g += ue8m0(s_gate[srow + sb])
             * (decode_e2m1(bg & 0xFu) * x0 + decode_e2m1(bg >> 4) * x1);
        u += ue8m0(s_up[srow + sb])
             * (decode_e2m1(bu & 0xFu) * x0 + decode_e2m1(bu >> 4) * x1);
    }
    g = warp_sum(g);
    u = warp_sum(u);
    if (lane == 0) s_hid[warp] = silu(g) * u;
    __syncthreads();

    // ---- 2. down: every thread owns output rows tid, tid+256, ... -------
    const float weight = rw[e];
    for (int n = threadIdx.x; n < H; n += THREADS) {
        // The 8 hidden rows of this block are 4 consecutive packed bytes of
        // W_down row n, read once, and they share one scale byte.
        const size_t base = ((size_t)e * H + n) * (D / 2) + j0 / 2;
        const uint8_t b0 = w_down[base + 0], b1 = w_down[base + 1];
        const uint8_t b2 = w_down[base + 2], b3 = w_down[base + 3];
        const float sc = ue8m0(s_down[((size_t)e * H + n) * (D / SCALE_BLOCK)
                                      + j0 / SCALE_BLOCK]);
        float part = decode_e2m1(b0 & 0xFu) * s_hid[0]
                   + decode_e2m1(b0 >> 4)   * s_hid[1]
                   + decode_e2m1(b1 & 0xFu) * s_hid[2]
                   + decode_e2m1(b1 >> 4)   * s_hid[3]
                   + decode_e2m1(b2 & 0xFu) * s_hid[4]
                   + decode_e2m1(b2 >> 4)   * s_hid[5]
                   + decode_e2m1(b3 & 0xFu) * s_hid[6]
                   + decode_e2m1(b3 >> 4)   * s_hid[7];
        atomicAdd(&acc[n], weight * sc * part);
    }

    // ---- 3. the block that draws the last ticket finishes ---------------
    // Every thread fences first, then the barrier makes those fences hold
    // for the whole block before thread 0 takes the ticket. Without the
    // barrier thread 0 could claim to be last while its own block still had
    // adds in flight.
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned int ticket = atomicAdd(counter, 1u);
        s_last = (ticket == gridDim.x - 1u);
    }
    __syncthreads();
    if (!s_last) return;
    for (int n = threadIdx.x; n < H; n += THREADS) {
        // __ldcg reads past L1, where the other blocks' atomics landed.
        y[n] = __float2bfloat16_rn(__ldcg(&acc[n]));
        acc[n] = 0.0f;                 // leave the scratch ready for a re-launch
    }
    if (threadIdx.x == 0) *counter = 0u;
}

// ---- one entry per expert count -----------------------------------------

extern "C" __global__ void __launch_bounds__(THREADS)
fp4_moe_swiglu_e6(const __nv_bfloat16* __restrict__ x,
                  const uint8_t* __restrict__ w_gate,
                  const uint8_t* __restrict__ s_gate,
                  const uint8_t* __restrict__ w_up,
                  const uint8_t* __restrict__ s_up,
                  const uint8_t* __restrict__ w_down,
                  const uint8_t* __restrict__ s_down,
                  const float* __restrict__ rw,
                  float* __restrict__ acc,
                  unsigned int* __restrict__ counter,
                  __nv_bfloat16* __restrict__ y) {
    moe_body<6>(x, w_gate, s_gate, w_up, s_up, w_down, s_down, rw,
                acc, counter, y);
}

extern "C" __global__ void __launch_bounds__(THREADS)
fp4_moe_swiglu_e2(const __nv_bfloat16* __restrict__ x,
                  const uint8_t* __restrict__ w_gate,
                  const uint8_t* __restrict__ s_gate,
                  const uint8_t* __restrict__ w_up,
                  const uint8_t* __restrict__ s_up,
                  const uint8_t* __restrict__ w_down,
                  const uint8_t* __restrict__ s_down,
                  const float* __restrict__ rw,
                  float* __restrict__ acc,
                  unsigned int* __restrict__ counter,
                  __nv_bfloat16* __restrict__ y) {
    moe_body<2>(x, w_gate, s_gate, w_up, s_up, w_down, s_down, rw,
                acc, counter, y);
}
