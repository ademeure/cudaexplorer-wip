// kbh01_fp8_gemm baseline: y[M, N] = (x @ w^T) * w_scale[n], x[M, K] and
// w[N, K] e4m3 codes (K contiguous), w_scale f32 per output column, y bf16.
//
// fp8_gemm_blockscale's kernel without the block scales: a 128x128 CTA
// tile, 8 warps of 64x32, k blocks of 128. Each k block: the CTA copies A
// and B into padded shared memory (16-byte words when K is a multiple of
// 16 and the tile is whole; bytes, zero-filled past M, N or K, otherwise:
// K = 4127 rows are not 16-byte aligned), a barrier, then each warp runs
// 4 x (4 x 4) mma.sync.m16n8k32.e4m3 into its f32 accumulator, a barrier.
// No pipelining. The epilogue scales each column and rounds to bf16.
#include <cuda_bf16.h>
#include <cstdint>

#define BM 128
#define BN 128
#define BK 128
#define LDS (BK + 16)          // padded row: 8 rows x 4 lanes hit 32 banks

__device__ __forceinline__ void mma_e4m3(float* d, const uint32_t* a, const uint32_t* b)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// rows [r0, r0 + 128) x k [k0, k0 + 128) of a [rows, K] code matrix into
// shared memory, zero past the matrix
__device__ __forceinline__ void load_tile(uint8_t* s, const uint8_t* __restrict__ g, int r0,
                                          int rows, int k0, int K, bool fast, int tid)
{
    if (fast) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = (tid >> 3) + 32 * r, w16 = tid & 7;
            *reinterpret_cast<uint4*>(s + row * LDS + w16 * 16) =
                *reinterpret_cast<const uint4*>(g + (size_t)(r0 + row) * K + k0 + w16 * 16);
        }
    } else {
        for (int i = tid; i < BM * BK; i += 256) {
            const int row = i / BK, k = i % BK;
            const int gr = r0 + row, gk = k0 + k;
            s[row * LDS + k] = (gr < rows && gk < K) ? g[(size_t)gr * K + gk] : 0;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
kbh01_fp8_gemm(const uint8_t* __restrict__ x, const uint8_t* __restrict__ w,
               const float* __restrict__ w_scale, __nv_bfloat16* __restrict__ y, int M, int N,
               int K)
{
    __shared__ __align__(16) uint8_t sA[BM * LDS];
    __shared__ __align__(16) uint8_t sB[BN * LDS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * 32;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int KB = (K + BK - 1) / BK;
    const bool aligned = (K % 16) == 0;
    const bool full_m = m0 + BM <= M, full_n = n0 + BN <= N;

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c)
                acc[i][j][c] = 0.f;

    for (int kb = 0; kb < KB; ++kb) {
        const bool whole_k = (kb + 1) * BK <= K;
        load_tile(sA, x, m0, M, kb * BK, K, aligned && whole_k && full_m, tid);
        load_tile(sB, w, n0, N, kb * BK, K, aligned && whole_k && full_n, tid);
        __syncthreads();
#pragma unroll
        for (int k0 = 0; k0 < BK; k0 += 32) {
            uint32_t af[4][4], bf[4][2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint8_t* p = sA + (wm + i * 16 + g) * LDS + k0 + t * 4;
                af[i][0] = *reinterpret_cast<const uint32_t*>(p);
                af[i][1] = *reinterpret_cast<const uint32_t*>(p + 8 * LDS);
                af[i][2] = *reinterpret_cast<const uint32_t*>(p + 16);
                af[i][3] = *reinterpret_cast<const uint32_t*>(p + 8 * LDS + 16);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t* p = sB + (wn + j * 8 + g) * LDS + k0 + t * 4;
                bf[j][0] = *reinterpret_cast<const uint32_t*>(p);
                bf[j][1] = *reinterpret_cast<const uint32_t*>(p + 16);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    mma_e4m3(acc[i][j], af[i], bf[j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = m0 + wm + i * 16 + g;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = n0 + wn + j * 8 + t * 2;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int rr = r + 8 * h;
                if (rr >= M)
                    continue;
#pragma unroll
                for (int e = 0; e < 2; ++e)
                    if (c + e < N)
                        y[(size_t)rr * N + c + e] =
                            __float2bfloat16_rn(acc[i][j][2 * h + e] * w_scale[c + e]);
            }
        }
    }
}
