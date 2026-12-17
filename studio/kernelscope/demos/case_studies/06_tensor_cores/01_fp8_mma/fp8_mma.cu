// LESSON 06-01: FP8 mma.sync on Ada: fragments, rate, and how the sum rounds.
// GPU: L4 (sm_89). Plans: fp8_tile_ffma.toml, fp8_tile_qmma.toml, fp8_tile_qmma_promote.toml,
// and the named plans fp8_tile_qmma@pair, fp8_tile_qmma@vouch, fp8_tile_qmma_promote@pair and
// fp8_tile_qmma_promote@vouch (.toml).
//
// An FP8 GEMM tile, C = A x B^T with A and B in e4m3 and C in f32. Ada's tensor cores multiply FP8
// with the same warp-wide mma.sync that Ampere uses for f16. The lesson computes one tile three
// ways from the same bytes, and measures what each costs and how each one rounds.
//
// Sections:
//   1. The CUDA-core reference: decode, then FFMA
//   2. One mma.sync per 16 x 8 x 32 piece
//   3. Promote to f32 every 128 of K
//   4. Try it

#include "common/case_studies.cuh"

// Each CTA of 8 warps computes a 64 x 64 tile of C, and each warp a 16 x 32
// piece, as four 16 x 8 pieces. With g = lane / 4 and t = lane % 4, a thread
// holds rows g and g + 8 and columns 2t and 2t + 1 of each piece, the
// mma.sync accumulator layout, which all three kernels share.
struct Piece {
    int g, t;      // fragment row and column group
    int m0, n0;    // the warp's first row and column of C
};

__device__ __forceinline__ Piece piece_of_thread() {
    Piece p;
    p.g = lane_id() >> 2;
    p.t = lane_id() & 3;
    p.m0 = blockIdx.y * 64 + (warp_id() >> 1) * 16;
    p.n0 = blockIdx.x * 64 + (warp_id() & 1) * 32;
    return p;
}

// c[j][0..3] is row g, columns 2t and 2t + 1, then row g + 8, the same
// columns, of the 16 x 8 piece j (columns n0 + 8j and up).
__device__ __forceinline__ void store_piece(float* C, const Piece& p, const float (&c)[4][4]) {
    const int N = gridDim.x * 64;
    float* out = C + (size_t)(p.m0 + p.g) * N + p.n0 + 2 * p.t;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<float2*>(out + 8 * j) = make_float2(c[j][0], c[j][1]);
        *reinterpret_cast<float2*>(out + 8 * j + 8 * N) = make_float2(c[j][2], c[j][3]);
    }
}

// ============================================================================
// 1. The CUDA-core reference: decode, then FFMA
// ============================================================================
//
// e4m3 has 4 exponent and 3 mantissa bits, a largest value of 448 and no
// infinity. The plans fill A and B with e4m3_randn, the codes a block
// quantizer gives N(0, 1) data. A is M x K and B is N x K, both row-major,
// so a 32-bit word holds four consecutive k. This kernel decodes each word to
// four floats (exact, through f16) and does one fmaf per product in k order.
// The products are exact in f32, so the only rounding is in the running sum.

__device__ __forceinline__ unsigned e4m3x2_to_f16x2(unsigned short v) {
    unsigned r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
}

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ void e4m3x4_to_f32(unsigned w, float (&f)[4]) {
    const unsigned lo = e4m3x2_to_f16x2((unsigned short)(w & 0xffffu));
    const unsigned hi = e4m3x2_to_f16x2((unsigned short)(w >> 16));
    f[0] = f16_to_f32((unsigned short)(lo & 0xffffu));
    f[1] = f16_to_f32((unsigned short)(lo >> 16));
    f[2] = f16_to_f32((unsigned short)(hi & 0xffffu));
    f[3] = f16_to_f32((unsigned short)(hi >> 16));
}

// One k of a thread's share of a 16 x 8 piece: rows g, g + 8 (x0, x1) by
// columns 2t, 2t + 1 (y0, y1).
__device__ __forceinline__ void ffma4(float (&d)[4], float x0, float x1, float y0, float y1) {
    d[0] = fmaf(x0, y0, d[0]);
    d[1] = fmaf(x0, y1, d[1]);
    d[2] = fmaf(x1, y0, d[2]);
    d[3] = fmaf(x1, y1, d[3]);
}

extern "C" __global__ void __launch_bounds__(256)
fp8_tile_ffma(const unsigned* __restrict__ A, const unsigned* __restrict__ B,
              float* __restrict__ C, int K) {
    const Piece p = piece_of_thread();
    const int kw = K / 4;                                        // words per row
    const unsigned* ar = A + (size_t)(p.m0 + p.g) * kw;          // row g
    const unsigned* br = B + (size_t)(p.n0 + 2 * p.t) * kw;      // column 2t
    float c[4][4] = {};
    for (int q = 0; q < kw; ++q) {                               // 4 k per trip
        float x0[4], x1[4], y[8][4];
        e4m3x4_to_f32(ar[q], x0);                                // row g
        e4m3x4_to_f32(ar[8 * kw + q], x1);                       // row g + 8
#pragma unroll
        for (int j = 0; j < 8; ++j)                              // column 8 (j / 2) + 2t + j % 2
            e4m3x4_to_f32(br[(8 * (j >> 1) + (j & 1)) * kw + q], y[j]);
#pragma unroll
        for (int e = 0; e < 4; ++e)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                ffma4(c[j], x0[e], x1[e], y[2 * j][e], y[2 * j + 1][e]);
    }
    store_piece(C, p, c);
}

// sass_range with opcodes (captures/01_ffma_rows.txt) counts one loop trip of
// four k: 10 LDG.E.CONSTANT, 20 F2FP.F16.E4M3.UNPACK_B and 40 HADD2.F32 to
// decode, and 64 FFMA. Fewer than half of the trip's rows are multiply-adds.
// The run at check (captures/02_ffma_run.json) is "ran", not "pass", because
// nothing judges it. Its .h5 holds all 262,144 elements of C, which sections
// 2 and 3 compare against.
// At the big shape (2048 x 2048 x 4096, sol {flops}) it takes about 4.8 ms,
// 7.1 TFLOP/s, 23% of the L4's fp32 peak (captures/06_ffma_big.json). The
// instruction mix alone would allow about half the peak, and the loads
// probably cost the rest.
// Click the asm line in e4m3x2_to_f16x2 and its F2FP rows light up.

// ============================================================================
// 2. One mma.sync per 16 x 8 x 32 piece
// ============================================================================
//
// mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 is one warp computing
// a 16 x 8 f32 tile from a 16 x 32 A and a 32 x 8 B: one
// QMMA.16832.F32.E4M3.E4M3, 4096 multiply-adds. Each lane holds:
//
//   A, 4 registers of 4 bytes   A[g][4t..4t+3]      A[g+8][4t..4t+3]
//                               A[g][16+4t..+3]     A[g+8][16+4t..+3]
//   B, 2 registers              B[k = 4t..4t+3][n = g], then k = 16+4t..+3
//   C and D, 4 floats           C[g][2t], C[g][2t+1], C[g+8][2t], C[g+8][2t+1]
//
// Because A is row-major and B is N x K (".col"), each register is one
// aligned 32-bit word in memory, so plain 32-bit loads feed the tensor core.

__device__ __forceinline__ void mma_e4m3(float (&d)[4], unsigned a0, unsigned a1, unsigned a2,
                                         unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ void __launch_bounds__(256)
fp8_tile_qmma(const unsigned* __restrict__ A, const unsigned* __restrict__ B,
              float* __restrict__ C, int K) {
    const Piece p = piece_of_thread();
    const int kw = K / 4;
    const unsigned* a = A + (size_t)(p.m0 + p.g) * kw + p.t;     // row g, k = 4t..4t+3
    const unsigned* b = B + (size_t)(p.n0 + p.g) * kw + p.t;     // column g, the same k
    float c[4][4] = {};
    for (int kb = 0; kb < kw; kb += 8) {                         // 32 k per step
        const unsigned a0 = a[kb], a1 = a[8 * kw + kb];
        const unsigned a2 = a[kb + 4], a3 = a[8 * kw + kb + 4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            mma_e4m3(c[j], a0, a1, a2, a3, b[8 * j * kw + kb], b[8 * j * kw + kb + 4]);
    }
    store_piece(C, p, c);
}

// The SASS (captures/03_qmma_rows.txt) holds 12 QMMA.16832.F32.E4M3.E4M3 and
// 36 LDG.E.CONSTANT (the loop unrolled twice plus a remainder), and no
// decode, because the tensor core reads e4m3 itself.
// The run reads the same A and B, as its digests show
// (captures/04_qmma_run.json). h5_diff against the reference
// (captures/05_qmma_diff.json) finds every output within atol 1000, a mean
// |error| of 21.2 and a largest of 439 on values of a few hundred thousand.
// The error follows the size of the summed terms, because the tensor core
// keeps a narrower running sum than f32.
// At big it takes about 940 us (captures/07_qmma_big.json). The pair holds
// b's C to a's within a bound that grows with K (fp8_tile_qmma@pair.toml,
// atol 13,078), and vouches at check within atol 1000: FASTER by 79.1%,
// about 4.9 times, 36 TFLOP/s (captures/08_qmma_pair.json). sol's 121% of
// the fp32 peak says the tensor cores run above the CUDA-core roof.
// ktime {check: true}, the CPU-only dry run, refuses at 48 registers with
// ktime_no_budget (captures/09_qmma_ktime_check.json), and register_mode
// "lower-occupancy" lets the capture through (captures/10_qmma_ktime.json):
// the top waits are QMMAs waiting about 910 cycles for their loads. Each
// warp reloads words its neighbours load too, so the cure is shared memory.

// ============================================================================
// 3. Promote to f32 every 128 of K
// ============================================================================
//
// The QMMA's error is all in the sum, and every k-step adds its rounding to
// C again, so it grows with K. FP8 training recipes (DeepSeek-V3's report)
// move the partial sums to f32 every 128 of K. This kernel does that: each
// 128 of K goes into a fresh accumulator p, and FADD adds p into the f32
// total c.

extern "C" __global__ void __launch_bounds__(256)
fp8_tile_qmma_promote(const unsigned* __restrict__ A, const unsigned* __restrict__ B,
                      float* __restrict__ C, int K) {
    const Piece p = piece_of_thread();
    const int kw = K / 4;
    const unsigned* a = A + (size_t)(p.m0 + p.g) * kw + p.t;
    const unsigned* b = B + (size_t)(p.n0 + p.g) * kw + p.t;
    float c[4][4] = {};
    for (int kc = 0; kc < kw; kc += 32) {                        // 128 k per chunk
        float part[4][4] = {};
#pragma unroll
        for (int kb = kc; kb < kc + 32; kb += 8) {
            const unsigned a0 = a[kb], a1 = a[8 * kw + kb];
            const unsigned a2 = a[kb + 4], a3 = a[8 * kw + kb + 4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                mma_e4m3(part[j], a0, a1, a2, a3, b[8 * j * kw + kb], b[8 * j * kw + kb + 4]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                c[j][i] += part[j][i];                           // the promotion: one FADD
    }
    store_piece(C, p, c);
}

// The SASS (captures/11_promote_rows.txt) holds 16 QMMAs and 16 FADDs, one
// per output per chunk.
// The run (captures/12_promote_run.json) and h5_diff against the reference
// (captures/13_promote_diff.json) give a mean |error| of 9.58 instead of
// 21.2 and a largest of 119 instead of 439, while the tensor core still does
// every multiply-add.
// It costs no time: about 880 us at big (captures/14_promote_big.json), and
// the pair against section 2's kernel calls it FASTER by 5.9%
// (captures/15_promote_pair.json). The loads set the pace, so 16 more FADDs
// are free, and the gain probably comes from the unrolled chunk keeping more
// loads in flight.

// ============================================================================
// 4. Try it
// ============================================================================
//
// - Stage A and B in shared memory per CTA and load the fragments from there.
//   Expect the big time to fall a long way and QMMAs to leave ktime's top waits.
// - Promote every 256 of K (kc += 64 and kb < kc + 64). Expect the error to
//   sit between section 2's and section 3's, and the time to move little.
// - Run ktime on fp8_tile_qmma_promote at big with register_mode "lower-occupancy".
//   Expect its first QMMA of a chunk to wait less than section 2's 910 cycles.
// - Swap a1 and a2 in fp8_tile_qmma's call. h5_diff then fails with errors the
//   size of C itself: what a fragment-layout bug looks like.
