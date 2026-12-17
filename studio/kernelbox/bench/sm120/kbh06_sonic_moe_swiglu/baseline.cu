// kbh06_sonic_moe_swiglu baseline: the up-projection of a top-K MoE with a
// fused SwiGLU, as a grouped GEMM over the experts' row ranges:
//   out[r, :] = silu(x[r, :] @ Wg[e]) * (x[r, :] @ Wu[e])
// for every row r in [offsets[e], offsets[e+1]) of expert e. x[T_perm, H],
// Wg and Wu [E, H, I] (I contiguous), out[T_perm, I], all bf16; f32
// accumulation.
//
// A CTA computes a 64-row x 64-column tile of one expert, gate and up
// together. The tiles are numbered expert by expert (cdiv(n_e, 64) per
// expert): a CTA finds its expert by a scan of the offsets, so the grid is
// an upper bound (T_perm / 64 + E tiles in x) and the spare CTAs exit.
// Each k step stages 64 x 32 of x and 32 x 64 of each weight in shared
// memory; 4 warps of 32 x 32 run mma.sync.m16n8k16 bf16 (the weights'
// fragments are gathered from the row-major [k][n] tile). No pipelining.
#include <cuda_bf16.h>
#include <cstdint>

#define BM 64
#define BN 64
#define BK 32
#define LDA (BK + 8)       // bf16 elements per staged row of x
#define LDB (BN + 8)       // bf16 elements per staged row of a weight
#define MAXE 256           // experts the offsets scan holds in shared memory

__device__ __forceinline__ void mma_bf16(float* d, const uint32_t* a, const uint32_t* b)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t pack2(__nv_bfloat16 lo, __nv_bfloat16 hi)
{
    return (uint32_t)__bfloat16_as_ushort(lo) | ((uint32_t)__bfloat16_as_ushort(hi) << 16);
}

extern "C" __global__ void __launch_bounds__(128)
kbh06_sonic_moe_swiglu(const __nv_bfloat16* __restrict__ hidden,
                       const int* __restrict__ expert_offsets,
                       const __nv_bfloat16* __restrict__ W_gate,
                       const __nv_bfloat16* __restrict__ W_up, __nv_bfloat16* __restrict__ out,
                       int T_perm, int H, int I, int E)
{
    __shared__ __align__(16) __nv_bfloat16 sA[BM * LDA];
    __shared__ __align__(16) __nv_bfloat16 sG[BK * LDB];
    __shared__ __align__(16) __nv_bfloat16 sU[BK * LDB];
    __shared__ int s_off[MAXE + 1];
    __shared__ int s_e, s_r0, s_r1;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    const int wm = (warp >> 1) * 32, wn = (warp & 1) * 32;

    // which expert and which of its row tiles this CTA owns (E <= MAXE)
    for (int i = tid; i <= E && i <= MAXE; i += 128)
        s_off[i] = expert_offsets[i];
    __syncthreads();
    if (tid == 0) {
        int tile = blockIdx.x, e = 0, base = 0, found = -1;
        for (; e < E && e < MAXE; ++e) {
            const int a = s_off[e], b = s_off[e + 1];
            const int nt = (b - a + BM - 1) / BM;
            if (tile < base + nt) {
                found = e;
                s_r0 = a + (tile - base) * BM;
                s_r1 = b;
                break;
            }
            base += nt;
        }
        s_e = found;
    }
    __syncthreads();
    const int e = s_e;
    if (e < 0)
        return;
    const int r0 = s_r0, r1 = min(s_r1, s_r0 + BM);
    const int n0 = blockIdx.y * BN;
    const __nv_bfloat16* Wg = W_gate + (size_t)e * H * I;
    const __nv_bfloat16* Wu = W_up + (size_t)e * H * I;

    float ag[2][4][4], au[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c)
                ag[i][j][c] = au[i][j][c] = 0.f;

    for (int k0 = 0; k0 < H; k0 += BK) {
        // x rows [r0, r1) x k [k0, k0 + 32): 64 x 32 bf16, 16 per thread
        for (int idx = tid; idx < BM * BK / 8; idx += 128) {
            const int row = idx / (BK / 8), c8 = (idx % (BK / 8)) * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r0 + row < r1 && k0 + c8 + 8 <= H)
                v = *reinterpret_cast<const uint4*>(hidden + (size_t)(r0 + row) * H + k0 + c8);
            *reinterpret_cast<uint4*>(sA + row * LDA + c8) = v;
        }
        // weights k [k0, k0 + 32) x n [n0, n0 + 64), row-major
        for (int idx = tid; idx < BK * BN / 8; idx += 128) {
            const int row = idx / (BN / 8), c8 = (idx % (BN / 8)) * 8;
            uint4 vg = make_uint4(0, 0, 0, 0), vu = make_uint4(0, 0, 0, 0);
            if (k0 + row < H && n0 + c8 + 8 <= I) {
                vg = *reinterpret_cast<const uint4*>(Wg + (size_t)(k0 + row) * I + n0 + c8);
                vu = *reinterpret_cast<const uint4*>(Wu + (size_t)(k0 + row) * I + n0 + c8);
            }
            *reinterpret_cast<uint4*>(sG + row * LDB + c8) = vg;
            *reinterpret_cast<uint4*>(sU + row * LDB + c8) = vu;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t af[2][4], gf[4][2], uf[4][2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const __nv_bfloat16* p = sA + (wm + i * 16 + g) * LDA + kk + t * 2;
                af[i][0] = *reinterpret_cast<const uint32_t*>(p);
                af[i][1] = *reinterpret_cast<const uint32_t*>(p + 8 * LDA);
                af[i][2] = *reinterpret_cast<const uint32_t*>(p + 8);
                af[i][3] = *reinterpret_cast<const uint32_t*>(p + 8 * LDA + 8);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int n = wn + j * 8 + g;
                const int k = kk + t * 2;
                gf[j][0] = pack2(sG[k * LDB + n], sG[(k + 1) * LDB + n]);
                gf[j][1] = pack2(sG[(k + 8) * LDB + n], sG[(k + 9) * LDB + n]);
                uf[j][0] = pack2(sU[k * LDB + n], sU[(k + 1) * LDB + n]);
                uf[j][1] = pack2(sU[(k + 8) * LDB + n], sU[(k + 9) * LDB + n]);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_bf16(ag[i][j], af[i], gf[j]);
                    mma_bf16(au[i][j], af[i], uf[j]);
                }
        }
        __syncthreads();
    }

    // epilogue: silu(gate) * up, rows past this expert's range skipped
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = r0 + wm + i * 16 + g + 8 * h;
                const int c = n0 + wn + j * 8 + t * 2;
                if (r >= r1)
                    continue;
#pragma unroll
                for (int q = 0; q < 2; ++q) {
                    if (c + q >= I)
                        continue;
                    const float gv = ag[i][j][2 * h + q], uv = au[i][j][2 * h + q];
                    const float s = gv / (1.f + __expf(-gv));
                    out[(size_t)r * I + c + q] = __float2bfloat16_rn(s * uv);
                }
            }
}
