// TUTORIAL: mma_tile. Compare tensor cores with scalar multiply-adds.
// Each block computes a 64 by 64 tile of C = A times B transposed.
// Both paths read the same half-precision inputs and accumulate in float.

#include <cuda_fp16.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "mma_tile needs sm_80 or newer: cp.async and mma.sync m16n8k16 with f16 inputs and f32 results start at sm_80"
#endif

// A is M x K and B is N x K, both K-major as mma.sync wants them.
#define M 512
#define N 512
#define K 512
#define BM 64          // one CTA computes a 64 x 64 tile of C
#define BN 64
#define BK 32          // the k-slice that one shared-memory stage holds

// Follow one tile from global memory to the tensor cores.

// cp.async moves 16 bytes into shared memory without a register in between.
__device__ __forceinline__ void cp_async16(__half* smem, const __half* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((unsigned)__cvta_generic_to_shared(smem)), "l"(gmem));
}

// Commit the pending copies as one group.
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;");
}

// Proceed when at most one group is outstanding.
__device__ __forceinline__ void cp_async_wait_one() {
    asm volatile("cp.async.wait_group 1;" ::: "memory");
}

// Load four 8 by 8 matrices of half-precision values.
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], const __half* smem) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned)__cvta_generic_to_shared(smem)));
}

// Accumulate 16 products for each element in a 16 by 8 output tile.
__device__ __forceinline__ void mma16816(float& d0, float& d1, float& d2, float& d3, const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};" : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// How far apart are the starts of consecutive rows in shared memory?
#define PAD 8          // halfs added to each shared row, the bank knob
#define ROW (BK + PAD) // one shared row, 40 halfs or 80 bytes

// One stage copies the CTA's 64 rows of A and of B, from k0 to k0 + 31, as
// 512 copies of 16 bytes, 4 per thread.
__device__ __forceinline__ void load_stage(__half (*as)[ROW], __half (*bs)[ROW],
                                           const __half* a, const __half* b, int k0) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = threadIdx.x + i * 128, r = c >> 2, col = (c & 3) * 8;
        cp_async16(&as[r][col], a + (size_t)r * K + k0 + col);
        cp_async16(&bs[r][col], b + (size_t)r * K + k0 + col);
    }
}

// The reference path loads the same tile into scalar registers.
__device__ __forceinline__ void ffma4(float& d0, float& d1, float& d2, float& d3,
                                      float lo, float hi, float y0, float y1) {
    d0 = fmaf(lo, y0, d0);
    d1 = fmaf(lo, y1, d1);
    d2 = fmaf(hi, y0, d2);
    d3 = fmaf(hi, y1, d3);
}

// store4 writes one thread's four values of a 16 x 8 piece of C.
__device__ __forceinline__ void store4(float* p, float d0, float d1, float d2, float d3) {
    *reinterpret_cast<float2*>(p) = make_float2(d0, d1);            // row g
    *reinterpret_cast<float2*>(p + 8 * N) = make_float2(d2, d3);    // row g + 8
}

// Time both paths. Check the output error before comparing throughput.
extern "C" __global__ void __launch_bounds__(128)
mma_tile(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    __shared__ __align__(16) __half As[2][BM][ROW];     // two stages: load one,
    __shared__ __align__(16) __half Bs[2][BN][ROW];     // compute the other
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;  // the fragment's row, column pair
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;  // this warp's piece
    const __half* a = A + (size_t)blockIdx.y * BM * K;
    const __half* b = B + (size_t)blockIdx.x * BN * K;
    // c<i><j> is value j of piece i, a plain float so the trace shows it.
    float c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0;
    float c20 = 0, c21 = 0, c22 = 0, c23 = 0, c30 = 0, c31 = 0, c32 = 0, c33 = 0;
    float c40 = 0, c41 = 0, c42 = 0, c43 = 0, c50 = 0, c51 = 0, c52 = 0, c53 = 0;
    float c60 = 0, c61 = 0, c62 = 0, c63 = 0, c70 = 0, c71 = 0, c72 = 0, c73 = 0;

    load_stage(As[0], Bs[0], a, b, 0);
    cp_async_commit();

    // Look for a copy of the next tile overlapping work on this one.
#pragma unroll 1
    for (int kt = 0; kt < K / BK; ++kt) {
        if (kt + 1 < K / BK)                            // prefetch next stage
            load_stage(As[(kt + 1) & 1], Bs[(kt + 1) & 1], a, b, (kt + 1) * BK);
        cp_async_commit();
        cp_async_wait_one();                            // this stage has landed
        __syncthreads();
        __half (*as)[ROW] = As[kt & 1];
        __half (*bs)[ROW] = Bs[kt & 1];

        // Compare the accumulation order in the two paths.
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            __trace_diff__(inout(c00), inout(c01), inout(c02), inout(c03), inout(c10), inout(c11), inout(c12), inout(c13),
                           inout(c20), inout(c21), inout(c22), inout(c23), inout(c30), inout(c31), inout(c32), inout(c33),
                           inout(c40), inout(c41), inout(c42), inout(c43), inout(c50), inout(c51), inout(c52), inout(c53),
                           inout(c60), inout(c61), inout(c62), inout(c63), inout(c70), inout(c71), inout(c72), inout(c73)) {
                // Four ldmatrix.x4 bring the fragments, and eight mma.sync
                // multiply them on the tensor cores.
                unsigned a0[4], a1[4], b0[4], b1[4];
                ldsm_x4(a0, &as[wm + (lane & 15)][kk + (lane >> 4) * 8]);
                ldsm_x4(a1, &as[wm + 16 + (lane & 15)][kk + (lane >> 4) * 8]);
                ldsm_x4(b0, &bs[wn + (lane & 7) + (lane >> 4) * 8][kk + (lane >> 3 & 1) * 8]);
                ldsm_x4(b1, &bs[wn + 16 + (lane & 7) + (lane >> 4) * 8][kk + (lane >> 3 & 1) * 8]);
                mma16816(c00, c01, c02, c03, a0, b0[0], b0[1]);
                mma16816(c10, c11, c12, c13, a0, b0[2], b0[3]);
                mma16816(c20, c21, c22, c23, a0, b1[0], b1[1]);
                mma16816(c30, c31, c32, c33, a0, b1[2], b1[3]);
                mma16816(c40, c41, c42, c43, a1, b0[0], b0[1]);
                mma16816(c50, c51, c52, c53, a1, b0[2], b0[3]);
                mma16816(c60, c61, c62, c63, a1, b1[0], b1[1]);
                mma16816(c70, c71, c72, c73, a1, b1[2], b1[3]);
            } else {
                // The reference uses one fmaf per product.
#pragma unroll
                for (int k = kk; k < kk + 16; ++k) {
                    const float x0 = __half2float(as[wm + g][k]), x1 = __half2float(as[wm + 8 + g][k]);
                    const float x2 = __half2float(as[wm + 16 + g][k]), x3 = __half2float(as[wm + 24 + g][k]);
                    float y[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        y[j] = __half2float(bs[wn + 8 * (j >> 1) + 2 * t + (j & 1)][k]);
                    ffma4(c00, c01, c02, c03, x0, x1, y[0], y[1]);
                    ffma4(c10, c11, c12, c13, x0, x1, y[2], y[3]);
                    ffma4(c20, c21, c22, c23, x0, x1, y[4], y[5]);
                    ffma4(c30, c31, c32, c33, x0, x1, y[6], y[7]);
                    ffma4(c40, c41, c42, c43, x2, x3, y[0], y[1]);
                    ffma4(c50, c51, c52, c53, x2, x3, y[2], y[3]);
                    ffma4(c60, c61, c62, c63, x2, x3, y[4], y[5]);
                    ffma4(c70, c71, c72, c73, x2, x3, y[6], y[7]);
                }
            }
        }
        __syncthreads();  // before the next prefetch overwrites it
    }
    float* out = C + (size_t)(blockIdx.y * BM + wm + g) * N + blockIdx.x * BN + wn + 2 * t;
    store4(out, c00, c01, c02, c03);
    store4(out + 8, c10, c11, c12, c13);
    store4(out + 16, c20, c21, c22, c23);
    store4(out + 24, c30, c31, c32, c33);
    store4(out + 16 * N, c40, c41, c42, c43);
    store4(out + 16 * N + 8, c50, c51, c52, c53);
    store4(out + 16 * N + 16, c60, c61, c62, c63);
    store4(out + 16 * N + 24, c70, c71, c72, c73);
}

// In a profile, compare tensor and floating-point pipe activity.
