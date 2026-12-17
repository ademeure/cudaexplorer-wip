// Baseline: a 128x128 CTA tile, 8 warps of 64x32, k blocks of 128 (one
// scale block). Each k block: every thread copies 4 16-byte words of A and
// of B from global into padded shared memory, a barrier, then each warp
// runs 4 x (4 x 4) mma.sync.m16n8k32.e4m3 into a scratch accumulator and
// promotes it into the fp32 result with the two scales (DeepGEMM's scheme),
// then a barrier. No pipelining: loads and math alternate.
#include <cuda_bf16.h>
#include <cstdint>

#define BM 128
#define BN 128
#define BK 128
#define LDS (BK + 16)          // padded row: 36 words, so 8 rows x 4 lanes hit 32 banks

__device__ __forceinline__ float ue8m0(uint8_t e) { return __uint_as_float((uint32_t)e << 23); }

__device__ __forceinline__ void mma_e4m3(float* d, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

extern "C" __global__ void __launch_bounds__(256)
fp8_gemm_blockscale(const uint8_t* __restrict__ A, const uint8_t* __restrict__ As,
                    const uint8_t* __restrict__ B, const uint8_t* __restrict__ Bs,
                    __nv_bfloat16* __restrict__ C, int M, int N, int K) {
    __shared__ __align__(16) uint8_t sA[BM * LDS];
    __shared__ __align__(16) uint8_t sB[BN * LDS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int wm = (warp >> 2) * 64, wn = (warp & 3) * 32;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    const int KB = K / BK;

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    for (int kb = 0; kb < KB; ++kb) {
        // global -> shared: 128 rows x 8 words of 16 bytes, for A and for B
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = (tid >> 3) + 32 * r, w16 = tid & 7;
            *reinterpret_cast<uint4*>(sA + row * LDS + w16 * 16) =
                *reinterpret_cast<const uint4*>(A + (size_t)(m0 + row) * K + kb * BK + w16 * 16);
            *reinterpret_cast<uint4*>(sB + row * LDS + w16 * 16) =
                *reinterpret_cast<const uint4*>(B + (size_t)(n0 + row) * K + kb * BK + w16 * 16);
        }
        __syncthreads();

        float tmp[4][4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int c = 0; c < 4; ++c) tmp[i][j][c] = 0.f;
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
                for (int j = 0; j < 4; ++j) mma_e4m3(tmp[i][j], af[i], bf[j]);
        }
        // promote: acc += tmp * scale_a(row) * scale_b(block)
        const float sb = ue8m0(Bs[(size_t)(n0 / BN) * KB + kb]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = m0 + wm + i * 16 + g;
            const float s0 = ue8m0(As[(size_t)r * KB + kb]) * sb;
            const float s1 = ue8m0(As[(size_t)(r + 8) * KB + kb]) * sb;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j][0] = fmaf(tmp[i][j][0], s0, acc[i][j][0]);
                acc[i][j][1] = fmaf(tmp[i][j][1], s0, acc[i][j][1]);
                acc[i][j][2] = fmaf(tmp[i][j][2], s1, acc[i][j][2]);
                acc[i][j][3] = fmaf(tmp[i][j][3], s1, acc[i][j][3]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = m0 + wm + i * 16 + g;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = n0 + wn + j * 8 + t * 2;
            *reinterpret_cast<__nv_bfloat162*>(C + (size_t)r * N + c) =
                __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<__nv_bfloat162*>(C + (size_t)(r + 8) * N + c) =
                __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
        }
    }
}
