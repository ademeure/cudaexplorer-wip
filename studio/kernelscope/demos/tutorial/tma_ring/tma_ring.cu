// TUTORIAL: tma_ring. Overlap tile transfers with matrix multiplication.
// One warp feeds a ring of tiles with TMA. Four consumer warps multiply
// them. Compare with the reference path that uses cp.async.

#include <cuda.h>
#include <cuda_fp16.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#error "tma_ring needs sm_90 or newer: TMA (cp.async.bulk.tensor) and mbarrier transaction counts start at sm_90"
#endif

// C = A x B^T. A is M x K and B is N x K, both K-major.
#define M 512
#define N 512
#define K 512
#define BM 64          // one CTA computes a 64 x 64 tile of C
#define BN 64
#define BK 64          // one k-slice, 64 halfs = 128 bytes, one swizzle row
#define STAGES 3
#define KT (K / BK)    // 8 k-slices
#define CONSUMERS 4    // warps 0-3 (one warpgroup) consume, and warp 4 produces
#define TILE_BYTES (BM * BK * 2)                    // 8 KB, one box of A or B
#define ROW (BK + 8)   // the twin's padded shared row, 72 halfs or 144 bytes

// The path each arch compiles. A host pass (no __CUDA_ARCH__) defines none.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define PATH_MMA_SYNC 1
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#define PATH_TCGEN05 1
#elif defined(__CUDA_ARCH__)
#define PATH_WGMMA 1
#endif

// PTX names shared memory by 32-bit address, so every helper takes one.
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

// Each slot has two barriers. Consumers wait for a full slot and the
// producer waits for an empty one before reusing the storage.
__device__ __forceinline__ void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
// Arrive once, and set how many bytes the phase also waits for (expect_tx).
__device__ __forceinline__ void mbar_expect_tx(unsigned bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(unsigned bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}
// A consumer's lap n waits for parity n mod 2, and the producer for the other
// parity, which a new mbarrier counts as complete, so its first lap is free.
__device__ __forceinline__ bool mbar_poll(unsigned bar, unsigned parity) {
    unsigned ok;
    asm volatile("{\n\t.reg .pred P;\n\tmbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;\n\tselp.u32 %0, 1, 0, P;\n\t}" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    return ok != 0;
}
__device__ __forceinline__ void mbar_wait(unsigned bar, unsigned parity) {
    while (!mbar_poll(bar, parity)) {
    }
}

// A transfer contributes bytes to the barrier when the data arrives.
__device__ __forceinline__ void tma_load_2d(unsigned dst, const CUtensorMap* map, int x, int y, unsigned bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" :: "r"(dst), "l"(map), "r"(x), "r"(y), "r"(bar) : "memory");
}

// Compare the matrix instructions on Hopper and Blackwell.

// The warp-level MMA, which is sm_120a's path and the twin's on every arch.
__device__ __forceinline__ void ldsm_x4(unsigned (&r)[4], unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float& d0, float& d1, float& d2, float& d3, const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};" : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// The byte offset of half (r, c) in a stage that the TMA swizzled.
__device__ __forceinline__ unsigned sw128(int r, int c) { return r * 128 + ((((c * 2) >> 4) ^ (r & 7)) << 4) + ((c * 2) & 15); }

// A thread's 32 accumulators as asm operands. c<i><j> is value j of 16 x 8
// piece i, on rows g and g + 8 and in columns 8i + 2t and 8i + 2t + 1.
#define ACC(i) "+f"(c##i##0), "+f"(c##i##1), "+f"(c##i##2), "+f"(c##i##3)
#define ACC_OUT(i) "=f"(c##i##0), "=f"(c##i##1), "=f"(c##i##2), "=f"(c##i##3)
#define REGS32 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}"

#if defined(PATH_WGMMA)
// The sm_90 shared-memory descriptor, K-major with the 128-byte swizzle.
__device__ __forceinline__ unsigned long long wgmma_desc(unsigned addr) { return (unsigned long long)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62); }
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
#define WGMMA_64x64x16(ad, bd) asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, 1, 0;\n\twgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 " REGS32 ", %32, %33, p, 1, 1, 0, 0;\n\t}" : ACC(0), ACC(1), ACC(2), ACC(3), ACC(4), ACC(5), ACC(6), ACC(7) : "l"(ad), "l"(bd))
#endif

#if defined(PATH_TCGEN05)
// The sm_100 shared-memory descriptor, K-major with the 128-byte swizzle.
__device__ __forceinline__ unsigned long long umma_desc(unsigned addr) { return (unsigned long long)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61); }
// The kind::f16 instruction descriptor, for f32 accumulators and 64 x 64.
#define UMMA_IDESC ((1u << 4) | ((BN >> 3) << 17) | ((BM >> 4) << 24))
__device__ __forceinline__ void umma_f16(unsigned tmem, unsigned long long ad, unsigned long long bd, unsigned accumulate) {
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}" :: "r"(tmem), "l"(ad), "l"(bd), "r"(UMMA_IDESC), "r"(accumulate));
}
__device__ __forceinline__ void umma_commit(unsigned bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(bar) : "memory");
}
// Warp w's 16 rows of the accumulator are TMEM lanes 32w to 32w + 15.
#define TMEM_LD(taddr) asm volatile("tcgen05.ld.sync.aligned.16x256b.x8.b32 " REGS32 ", [%32];" : ACC_OUT(0), ACC_OUT(1), ACC_OUT(2), ACC_OUT(3), ACC_OUT(4), ACC_OUT(5), ACC_OUT(6), ACC_OUT(7) : "r"(taddr))
#endif

// The reference copies into two alternating buffers.
__device__ __forceinline__ void cp_async16(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void cp_async_wait_one() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }
// Barrier 1 for 128 threads, so warps 0-3 meet without the producer warp.
__device__ __forceinline__ void consumers_sync() { asm volatile("bar.sync 1, 128;" ::: "memory"); }

// Consumer warp w stores rows 16w + g and 16w + g + 8 of the tile.
__device__ __forceinline__ void store4(float* p, float d0, float d1, float d2, float d3) {
    *reinterpret_cast<float2*>(p) = make_float2(d0, d1);
    *reinterpret_cast<float2*>(p + 8 * N) = make_float2(d2, d3);
}
#define STORE_TILE() do {                                                                        \
        float* out = C + (size_t)(blockIdx.y * BM + 16 * warp + g) * N + blockIdx.x * BN + 2 * t; \
        store4(out + 0, c00, c01, c02, c03);                                                     \
        store4(out + 8, c10, c11, c12, c13);                                                     \
        store4(out + 16, c20, c21, c22, c23);                                                    \
        store4(out + 24, c30, c31, c32, c33);                                                    \
        store4(out + 32, c40, c41, c42, c43);                                                    \
        store4(out + 40, c50, c51, c52, c53);                                                    \
        store4(out + 48, c60, c61, c62, c63);                                                    \
        store4(out + 56, c70, c71, c72, c73);                                                    \
    } while (0)

// Find the producer warp in the launch, then follow one slot around the ring.

extern "C" __global__ void __launch_bounds__((CONSUMERS + 1) * 32, 1)
tma_ring(const __grid_constant__ CUtensorMap a_map, const __grid_constant__ CUtensorMap b_map,
         const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    // 1 KB aligned, because the swizzle repeats every 8 rows of 128 bytes.
    unsigned char* sa = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
    unsigned char* sb = sa + STAGES * TILE_BYTES;
    uint64_t* full = (uint64_t*)(sb + STAGES * TILE_BYTES);        // the TMA landed stage s
    uint64_t* empty = full + STAGES;                                 // the consumers are done with stage s
    uint64_t* done = empty + STAGES;                                 // tcgen05: the accumulator is complete
    unsigned* tmem_slot = (unsigned*)(done + 1);                     // tcgen05: where TMEM was allocated
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3;
    const unsigned a_base = smem_u32(sa), b_base = smem_u32(sb);
#if defined(PATH_TCGEN05)
    const unsigned empty_arrivals = 1;              // tcgen05.commit arrives once per stage
#else
    const unsigned empty_arrivals = CONSUMERS;      // one arrive per consumer warp
#endif
    if (threadIdx.x == 0) {
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(smem_u32(&full[s]), 1);
            mbar_init(smem_u32(&empty[s]), empty_arrivals);
        }
        mbar_init(smem_u32(done), 1);
        fence_mbar_init();
        fence_proxy_async();
    }
#if defined(PATH_TCGEN05)
    if (warp == 0) {                                // 64 TMEM columns: the 64 x 64 f32 accumulator
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 64;" :: "r"(smem_u32(tmem_slot)));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
#endif
    __syncthreads();
#if defined(PATH_TCGEN05)
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    const unsigned tmem = *tmem_slot;
#endif
    // Plain floats with one name each, so the CUDA trace shows each one.
    float c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0;
    float c20 = 0, c21 = 0, c22 = 0, c23 = 0, c30 = 0, c31 = 0, c32 = 0, c33 = 0;
    float c40 = 0, c41 = 0, c42 = 0, c43 = 0, c50 = 0, c51 = 0, c52 = 0, c53 = 0;
    float c60 = 0, c61 = 0, c62 = 0, c63 = 0, c70 = 0, c71 = 0, c72 = 0, c73 = 0;

    // In the Warp timeline, compare waits for data with waits for space.
    __trace_diff__(inout(c00), inout(c01), inout(c02), inout(c03), inout(c10), inout(c11), inout(c12), inout(c13),
                   inout(c20), inout(c21), inout(c22), inout(c23), inout(c30), inout(c31), inout(c32), inout(c33),
                   inout(c40), inout(c41), inout(c42), inout(c43), inout(c50), inout(c51), inout(c52), inout(c53),
                   inout(c60), inout(c61), inout(c62), inout(c63), inout(c70), inout(c71), inout(c72), inout(c73)) {
        if (warp == CONSUMERS) {
            // The producer. One thread keeps the ring full.
            if (lane == 0) {
                for (int kt = 0; kt < KT; ++kt) {
                    const int s = kt % STAGES;
                    mbar_wait(smem_u32(&empty[s]), ((kt / STAGES) & 1) ^ 1);   // a free stage (the first lap passes)
                    mbar_expect_tx(smem_u32(&full[s]), 2 * TILE_BYTES);       // full completes after 16 KB land
                    tma_load_2d(a_base + s * TILE_BYTES, &a_map, kt * BK, blockIdx.y * BM, smem_u32(&full[s]));
                    tma_load_2d(b_base + s * TILE_BYTES, &b_map, kt * BK, blockIdx.x * BN, smem_u32(&full[s]));
                }
            }
        } else {
            // Find where each path first reads the completed accumulators.
#if defined(PATH_WGMMA)
            for (int kt = 0; kt < KT; ++kt) {
                const int s = kt % STAGES;
                mbar_wait(smem_u32(&full[s]), (kt / STAGES) & 1);
                const unsigned as = a_base + s * TILE_BYTES, bs = b_base + s * TILE_BYTES;
                wgmma_fence();
#pragma unroll
                for (int kk = 0; kk < BK / 16; ++kk)                             // a k-step is 32 bytes along the row
                    WGMMA_64x64x16(wgmma_desc(as + kk * 32), wgmma_desc(bs + kk * 32));
                wgmma_commit();
                wgmma_wait0();
                if (lane == 0) mbar_arrive(smem_u32(&empty[s]));
            }
#elif defined(PATH_TCGEN05)
            if (warp == 0) {                                                     // one warp waits, and one thread issues
                for (int kt = 0; kt < KT; ++kt) {
                    const int s = kt % STAGES;
                    mbar_wait(smem_u32(&full[s]), (kt / STAGES) & 1);
                    if (lane == 0) {
                        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                        const unsigned as = a_base + s * TILE_BYTES, bs = b_base + s * TILE_BYTES;
#pragma unroll
                        for (int kk = 0; kk < BK / 16; ++kk)
                            umma_f16(tmem, umma_desc(as + kk * 32), umma_desc(bs + kk * 32), (kt | kk) != 0);
                        umma_commit(smem_u32(&empty[s]));                        // stage s is free when these MMAs finish
                        if (kt == KT - 1) umma_commit(smem_u32(done));           // and the accumulator is complete
                    }
                    __syncwarp();
                }
            }
            mbar_wait(smem_u32(done), 0);                                        // every consumer: the last MMA finished
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            TMEM_LD(tmem + ((unsigned)(32 * warp) << 16));
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#elif defined(PATH_MMA_SYNC)
            for (int kt = 0; kt < KT; ++kt) {
                const int s = kt % STAGES;
                mbar_wait(smem_u32(&full[s]), (kt / STAGES) & 1);
                const unsigned as = a_base + s * TILE_BYTES, bs = b_base + s * TILE_BYTES;
#pragma unroll
                for (int kk = 0; kk < BK; kk += 16) {
                    unsigned a0[4], b0[4], b1[4], b2[4], b3[4];
                    ldsm_x4(a0, as + sw128(16 * warp + (lane & 15), kk + (lane >> 4) * 8));
                    ldsm_x4(b0, bs + sw128(0 + (lane & 7) + (lane >> 4) * 8, kk + (lane >> 3 & 1) * 8));
                    ldsm_x4(b1, bs + sw128(16 + (lane & 7) + (lane >> 4) * 8, kk + (lane >> 3 & 1) * 8));
                    ldsm_x4(b2, bs + sw128(32 + (lane & 7) + (lane >> 4) * 8, kk + (lane >> 3 & 1) * 8));
                    ldsm_x4(b3, bs + sw128(48 + (lane & 7) + (lane >> 4) * 8, kk + (lane >> 3 & 1) * 8));
                    mma16816(c00, c01, c02, c03, a0, b0[0], b0[1]);
                    mma16816(c10, c11, c12, c13, a0, b0[2], b0[3]);
                    mma16816(c20, c21, c22, c23, a0, b1[0], b1[1]);
                    mma16816(c30, c31, c32, c33, a0, b1[2], b1[3]);
                    mma16816(c40, c41, c42, c43, a0, b2[0], b2[1]);
                    mma16816(c50, c51, c52, c53, a0, b2[2], b2[3]);
                    mma16816(c60, c61, c62, c63, a0, b3[0], b3[1]);
                    mma16816(c70, c71, c72, c73, a0, b3[2], b3[3]);
                }
                __syncwarp();
                if (lane == 0) mbar_arrive(smem_u32(&empty[s]));
            }
#endif
            // Each consumer warp stores 16 rows.
            STORE_TILE();
        }
    } else {
        // Load the next slice while computing on this one.
        if (warp < CONSUMERS) {
            __half (*ta)[ROW] = (__half (*)[ROW])sa;                         // stage s is rows 64s to 64s + 63
            __half (*tb)[ROW] = (__half (*)[ROW])(sa + 2 * BM * ROW * 2);
            const __half* a = A + (size_t)blockIdx.y * BM * K;
            const __half* b = B + (size_t)blockIdx.x * BN * K;
#pragma unroll
            for (int i = 0; i < 4; ++i) {                                        // stage 0, 512 copies of 16 bytes per operand
                const int c = threadIdx.x + i * 128, r = c >> 3, col = (c & 7) * 8;
                cp_async16(smem_u32(&ta[r][col]), a + (size_t)r * K + col);
                cp_async16(smem_u32(&tb[r][col]), b + (size_t)r * K + col);
            }
            cp_async_commit();
            for (int kt = 0; kt < KT; ++kt) {
                if (kt + 1 < KT) {
                    const int o = ((kt + 1) & 1) * BM;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int c = threadIdx.x + i * 128, r = c >> 3, col = (c & 7) * 8;
                        cp_async16(smem_u32(&ta[o + r][col]), a + (size_t)r * K + (kt + 1) * BK + col);
                        cp_async16(smem_u32(&tb[o + r][col]), b + (size_t)r * K + (kt + 1) * BK + col);
                    }
                }
                cp_async_commit();
                cp_async_wait_one();
                consumers_sync();
                const int o = (kt & 1) * BM;
#pragma unroll
                for (int kk = 0; kk < BK; kk += 16) {
                    unsigned a0[4], b0[4], b1[4], b2[4], b3[4];
                    ldsm_x4(a0, smem_u32(&ta[o + 16 * warp + (lane & 15)][kk + (lane >> 4) * 8]));
                    ldsm_x4(b0, smem_u32(&tb[o + 0 + (lane & 7) + (lane >> 4) * 8][kk + (lane >> 3 & 1) * 8]));
                    ldsm_x4(b1, smem_u32(&tb[o + 16 + (lane & 7) + (lane >> 4) * 8][kk + (lane >> 3 & 1) * 8]));
                    ldsm_x4(b2, smem_u32(&tb[o + 32 + (lane & 7) + (lane >> 4) * 8][kk + (lane >> 3 & 1) * 8]));
                    ldsm_x4(b3, smem_u32(&tb[o + 48 + (lane & 7) + (lane >> 4) * 8][kk + (lane >> 3 & 1) * 8]));
                    mma16816(c00, c01, c02, c03, a0, b0[0], b0[1]);
                    mma16816(c10, c11, c12, c13, a0, b0[2], b0[3]);
                    mma16816(c20, c21, c22, c23, a0, b1[0], b1[1]);
                    mma16816(c30, c31, c32, c33, a0, b1[2], b1[3]);
                    mma16816(c40, c41, c42, c43, a0, b2[0], b2[1]);
                    mma16816(c50, c51, c52, c53, a0, b2[2], b2[3]);
                    mma16816(c60, c61, c62, c63, a0, b3[0], b3[1]);
                    mma16816(c70, c71, c72, c73, a0, b3[2], b3[3]);
                }
                consumers_sync();                                                // before the next prefetch overwrites it
            }
            STORE_TILE();
        }
    }
#if defined(PATH_TCGEN05)
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (warp == 0) {
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 64;" :: "r"(tmem));
    }
#endif
}

// Check the result against the reference before comparing timings.
