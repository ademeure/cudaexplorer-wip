// The speed-of-light kernels `bench.py sol` times over sizes.
// sol_copy: out = in, 16-byte loads and stores, 4 loads in flight per thread
//           before any store, grid-stride, evict-first hints (the fastest
//           copy a search over copy shapes found on this GPU).
// sol_read: reads every byte; writes one word per thread only when the XOR
//           of what it read equals a value it never is, so nothing is
//           written and the loads cannot be removed.
#include <cstdint>

extern "C" __global__ void __launch_bounds__(256)
sol_copy(const uint4* __restrict__ in, uint4* __restrict__ out, long long n16) {
    long long stride = (long long)gridDim.x * blockDim.x;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n16; i += 4 * stride) {
        uint4 a = __ldcs(in + i), b = __ldcs(in + i + stride);
        uint4 c = __ldcs(in + i + 2 * stride), d = __ldcs(in + i + 3 * stride);
        __stcs(out + i, a); __stcs(out + i + stride, b);
        __stcs(out + i + 2 * stride, c); __stcs(out + i + 3 * stride, d);
    }
    for (; i < n16; i += stride) __stcs(out + i, __ldcs(in + i));
}

extern "C" __global__ void __launch_bounds__(256)
sol_read(const uint4* __restrict__ in, unsigned* __restrict__ out, long long n16) {
    long long stride = (long long)gridDim.x * blockDim.x;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned x = 0;
    for (; i + 3 * stride < n16; i += 4 * stride) {
        uint4 a = __ldcs(in + i), b = __ldcs(in + i + stride);
        uint4 c = __ldcs(in + i + 2 * stride), d = __ldcs(in + i + 3 * stride);
        x ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w;
        x ^= c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
    }
    for (; i < n16; i += stride) { uint4 a = __ldcs(in + i); x ^= a.x ^ a.y ^ a.z ^ a.w; }
    if (x == 0x9E3779B9u) out[threadIdx.x] = x;
}

// sol_inplace: x ^= a constant, in place (every line read, then written
// back to the same address): the matched traffic of an in-place kernel.
extern "C" __global__ void __launch_bounds__(256)
sol_inplace(uint4* __restrict__ io, unsigned* __restrict__ unused, long long n16) {
    long long stride = (long long)gridDim.x * blockDim.x;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const uint4 k = make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);
    for (; i + 3 * stride < n16; i += 4 * stride) {
        uint4 a = io[i], b = io[i + stride], c = io[i + 2 * stride], d = io[i + 3 * stride];
        a.x ^= k.x; a.y ^= k.y; a.z ^= k.z; a.w ^= k.w;
        b.x ^= k.x; b.y ^= k.y; b.z ^= k.z; b.w ^= k.w;
        c.x ^= k.x; c.y ^= k.y; c.z ^= k.z; c.w ^= k.w;
        d.x ^= k.x; d.y ^= k.y; d.z ^= k.z; d.w ^= k.w;
        io[i] = a; io[i + stride] = b; io[i + 2 * stride] = c; io[i + 3 * stride] = d;
    }
    for (; i < n16; i += stride) { uint4 a = io[i]; a.x ^= k.x; a.y ^= k.y; a.z ^= k.z; a.w ^= k.w; io[i] = a; }
}

// The *_flat variants give every CTA one tile of 4 x 256 16-byte words (no
// grid-stride loop, a grid as large as the data). `bench.py sol` keeps the
// faster of the two families at each size: the SOL is their envelope.
#define FLAT_UNR 4
extern "C" __global__ void __launch_bounds__(256)
sol_copy_flat(const uint4* __restrict__ in, uint4* __restrict__ out, long long n16) {
    long long base = (long long)blockIdx.x * 256 * FLAT_UNR + threadIdx.x;
    uint4 v[FLAT_UNR];
#pragma unroll
    for (int u = 0; u < FLAT_UNR; ++u)
        if (base + u * 256 < n16) v[u] = __ldcs(in + base + u * 256);
#pragma unroll
    for (int u = 0; u < FLAT_UNR; ++u)
        if (base + u * 256 < n16) __stcs(out + base + u * 256, v[u]);
}

extern "C" __global__ void __launch_bounds__(256)
sol_read_flat(const uint4* __restrict__ in, unsigned* __restrict__ out, long long n16) {
    long long base = (long long)blockIdx.x * 256 * FLAT_UNR + threadIdx.x;
    unsigned x = 0;
#pragma unroll
    for (int u = 0; u < FLAT_UNR; ++u)
        if (base + u * 256 < n16) { uint4 a = __ldcs(in + base + u * 256); x ^= a.x ^ a.y ^ a.z ^ a.w; }
    if (x == 0x9E3779B9u) out[threadIdx.x] = x;
}

extern "C" __global__ void __launch_bounds__(256)
sol_inplace_flat(uint4* __restrict__ io, unsigned* __restrict__ unused, long long n16) {
    long long base = (long long)blockIdx.x * 256 * FLAT_UNR + threadIdx.x;
    uint4 v[FLAT_UNR];
#pragma unroll
    for (int u = 0; u < FLAT_UNR; ++u)
        if (base + u * 256 < n16) v[u] = io[base + u * 256];
#pragma unroll
    for (int u = 0; u < FLAT_UNR; ++u)
        if (base + u * 256 < n16) {
            uint4 a = v[u]; a.x ^= 0x80008000u; a.y ^= 0x80008000u; a.z ^= 0x80008000u; a.w ^= 0x80008000u;
            io[base + u * 256] = a;
        }
}

// The warm read family (`read_warm` in sol.json): the same read, but every
// load asks L2 to keep its line (createpolicy evict_last, L1::no_allocate),
// so a buffer that fits stays resident from one launch to the next. Timed
// with l2_start warm and none; the curve keeps the fastest.
__device__ __forceinline__ uint64_t keep_policy() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ uint4 ld_keep(const uint4* p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

extern "C" __global__ void __launch_bounds__(256)
sol_read_keep(const uint4* __restrict__ in, unsigned* __restrict__ out, long long n16) {
    const uint64_t pol = keep_policy();
    long long stride = (long long)gridDim.x * blockDim.x;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned x = 0;
    for (; i + 3 * stride < n16; i += 4 * stride) {
        uint4 a = ld_keep(in + i, pol), b = ld_keep(in + i + stride, pol);
        uint4 c = ld_keep(in + i + 2 * stride, pol), d = ld_keep(in + i + 3 * stride, pol);
        x ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w;
        x ^= c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
    }
    for (; i < n16; i += stride) { uint4 a = ld_keep(in + i, pol); x ^= a.x ^ a.y ^ a.z ^ a.w; }
    if (x == 0x9E3779B9u) out[threadIdx.x] = x;
}

extern "C" __global__ void __launch_bounds__(256)
sol_read_keep_flat(const uint4* __restrict__ in, unsigned* __restrict__ out, long long n16) {
    const uint64_t pol = keep_policy();
    long long base = (long long)blockIdx.x * 256 * FLAT_UNR + threadIdx.x;
    unsigned x = 0;
#pragma unroll
    for (int u = 0; u < FLAT_UNR; ++u)
        if (base + u * 256 < n16) { uint4 a = ld_keep(in + base + u * 256, pol); x ^= a.x ^ a.y ^ a.z ^ a.w; }
    if (x == 0x9E3779B9u) out[threadIdx.x] = x;
}

// Tensor-core peaks: every warp issues 8 independent mma.sync chains on
// register operands, `iters` times. FP8: m16n8k32 e4m3 x e4m3 -> f32
// (8192 flops); BF16: m16n8k16 bf16 x bf16 -> f32 (4096 flops). The sum is
// written only when it equals a value it never is, so nothing folds away.
extern "C" __global__ void __launch_bounds__(256)
sol_mma_fp8(unsigned* __restrict__ out, int iters) {
    const uint32_t a = 0x38383838u, b = 0x30303030u;       // 1.0 and 0.5
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                         : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b));
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3];
    if (s == 1234.5f) out[threadIdx.x] = __float_as_uint(s);
}

extern "C" __global__ void __launch_bounds__(256)
sol_mma_bf16(unsigned* __restrict__ out, int iters) {
    const uint32_t a = 0x3F803F80u, b = 0x3E803E80u;       // 1.0 and 0.25
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                         : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b));
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3];
    if (s == 1234.5f) out[threadIdx.x] = __float_as_uint(s);
}

// FP4 (NVFP4): m16n8k64 e2m1 x e2m1 -> f32, block-scaled, one ue4m3 scale
// per 16 elements (scale_vec::4X), 16384 flops (OMMA.SF.16864 on sm_120a).
extern "C" __global__ void __launch_bounds__(256)
sol_mma_fp4(unsigned* __restrict__ out, int iters) {
    const uint32_t a = 0x22222222u, b = 0x11111111u;       // e2m1 1.0 and 0.5
    const uint32_t sc = 0x38383838u;                       // ue4m3 1.0
    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale"
                         ".scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                         "%10, {0, 0}, %11, {0, 0};"
                         : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                         : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b), "r"(sc), "r"(sc));
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3];
    if (s == 1234.5f) out[threadIdx.x] = __float_as_uint(s);
}

// INT8: m16n8k32 s8 x s8 -> s32, 8192 ops (IMMA.16832).
extern "C" __global__ void __launch_bounds__(256)
sol_mma_int8(unsigned* __restrict__ out, int iters) {
    const uint32_t a = 0x01010101u, b = 0x01010101u;
    int acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0;
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+r"(acc[j][0]), "+r"(acc[j][1]), "+r"(acc[j][2]), "+r"(acc[j][3])
                         : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b));
    }
    int s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3];
    if (s == 12345) out[threadIdx.x] = (unsigned)s;
}

// FP32 SIMT: every thread runs 8 independent FFMA chains, 16 steps of each
// per loop trip (128 FFMA to 3 loop instructions), so the issue slots go to
// FFMA. `per` in bench.py's table is per warp per chain per trip: 32 threads
// x 16 steps x 2 flops = 1024.
extern "C" __global__ void __launch_bounds__(256)
sol_ffma(unsigned* __restrict__ out, int iters) {
    const float a = 0.999f, b = 0.001f;
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = (float)(threadIdx.x + j);
    for (int i = 0; i < iters; ++i) {
#pragma unroll
        for (int s = 0; s < 16; ++s) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(acc[j]) : "f"(a), "f"(b));
        }
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += acc[j];
    if (s == 1234.5f) out[threadIdx.x] = __float_as_uint(s);
}
