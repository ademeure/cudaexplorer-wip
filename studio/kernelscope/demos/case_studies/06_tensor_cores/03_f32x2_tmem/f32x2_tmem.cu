// LESSON 06-03: More math per instruction: f32x2, then tcgen05 into Tensor Memory.
// GPU: B300 (sm_103a). Plans: sine_scalar.toml, sine_f32x2.toml, scores_ffma.toml,
// scores_tmem.toml.
//
// Two ways Blackwell (sm_100a, sm_103a) puts more arithmetic behind each
// instruction. Packed f32x2 does two FMAs per instruction on the CUDA cores,
// and tcgen05 has one thread issue a whole 128 x 64 x 16 matrix multiply to
// the 5th-generation tensor cores, which accumulate into Tensor Memory. Each
// comes as two kernels in this file, the plain one first, and one bench_pair
// times the two in one dispatch on one B300 and checks the second's outputs
// against the first's. The first pair asks whether half the FP32 instructions
// is half the time (it is not, and the Warp Timeline's cycle counts say why).
// The second shows where the time goes once the math is nearly free.
//
// Sections:
//   1. A compute-bound loop with scalar FMAs. Each thread integrates a sine
//      with a hand-written sin, no memory traffic at all.
//   2. The same loop in f32x2. Bit-identical, a third fewer instructions,
//      and no faster: what an SM's FP32 lanes and its schedulers each allow.
//   3. An attention score tile with FFMA. The reference for section 4, one
//      dot product per output, read from global memory.
//   4. The same tile with tcgen05.mma into Tensor Memory. The descriptors,
//      the commit to an mbarrier, the copy out of TMEM, and what the
//      Timeline says the kernel waits on.
//   5. Try it. Edits to make, and what the tools should say about each one.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. To run the
// steps yourself, open the project "CUDA performance case studies" in
// CUDA Explorer and pick the target 06-03_f32x2_tmem, or run
// `python3 ../lessons/install.py --root . --mcp URL --only 06-03 --check`
// from the case studies directory. A B300 costs many times an L4 an hour.

#include <cuda_fp16.h>
#include <stdint.h>
#include "common/case_studies.cuh"

// Sections 1 and 2: each thread integrates sin(w s) over s in [0, 1) by the
// midpoint rule on PTS points, with w = i * dw. The answer is known,
// (1 - cos w) / w, so the result checks itself. The sin is the recipe a math
// library uses: x = k pi + r with |r| <= pi / 2, then sin x = (-1)^k sin r.
#define PTS 4096                     // quadrature points per thread
#define INV_PI 0.31830988f
#define PI_HI 3.14159274f            // float(pi)
#define PI_LO -8.74227766e-8f        // pi - PI_HI: Cody-Waite's second part
#define MAGIC 12582912.0f            // 1.5 * 2^23: t + MAGIC rounds t to an integer
#define C3 -1.6666667e-1f            // Taylor: sin r = r (1 + C3 r^2 + C5 r^4 + C7 r^6 + C9 r^8)
#define C5 8.3333333e-3f
#define C7 -1.9841270e-4f
#define C9 2.7557319e-6f

// Sections 3 and 4: S = Q K^T / sqrt(d) for one attention head, head_dim
// d = 64, f16 in and f32 out. One CTA of 128 threads computes a 128 x 64
// tile of S.
#define D 64                   // head_dim: one 128-byte row of f16 per query or key
#define BM 128                 // query rows per CTA = TMEM lanes = threads
#define BN 64                  // key rows per CTA = TMEM columns (f32)
#define SCALE 0.125f           // 1 / sqrt(D)

// ============================================================================
// 1. A compute-bound loop with scalar FMAs
// ============================================================================
//
// Plenty of f32 work never touches memory in its hot loop: polynomial
// approximations (exp, sin, erf, GELU), the epilogue of a fused kernel, the
// inner product of a SIMT GEMM. There the FP32 datapath is the roof, and
// this kernel is that case in its plainest form. It has no input buffer and
// writes one float a thread. One full wave of CTAs fills the B300 (8 CTAs of
// 256 threads on each of 148 SMs), so every SM runs the same work.
//
// sin1 does the range reduction without a conversion: adding MAGIC pushes the
// fraction out of the mantissa, so t = x / pi + MAGIC holds k = rint(x / pi)
// in its low bits, and k = t - MAGIC. pi is subtracted in two parts (PI_HI,
// then PI_LO) so that r keeps its low bits for large k. Then four FMAs of
// Horner's rule evaluate the polynomial, and k's parity, bit 0 of t, becomes
// the sign. About 12 FP32 operations a point, all FMA, FMUL or FADD.

__device__ __forceinline__ float sin1(float x) {
    const float t = fmaf(x, INV_PI, MAGIC), k = t - MAGIC;   // k = rint(x / pi)
    const float r = fmaf(k, -PI_LO, fmaf(k, -PI_HI, x));
    const float u = r * r;
    const float p = fmaf(fmaf(fmaf(fmaf(C9, u, C7), u, C5), u, C3), u, 1.0f);
    return __uint_as_float(__float_as_uint(r * p) ^ (__float_as_uint(t) << 31));
}

extern "C" __global__ void __launch_bounds__(256)
sine_scalar(float* __restrict__ F, float dw) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float dx = (i * dw) / PTS;
    float s0 = 0.0f, s1 = 0.0f;                         // even and odd points: two sums
#pragma unroll 4
    for (int m = 0; m < PTS; m += 2) {
        const float xa = ((float)m + 0.5f) * dx, xb = xa + dx;
        s0 += sin1(xa);
        s1 += sin1(xb);
    }
    F[i] = (s0 + s1) * (1.0f / PTS);
}

// The rows. `sass_range {function: "sine_scalar", opcodes: true}` counts 147
// rows (captures/01_scalar_rows.txt), 56 FFMA, 25 FADD and 23 FMUL among
// them. The build uses IEEE math, so none of them flushes denormals, and
// section 2 is built the same way. The loop is unrolled 4 times, so one trip
// computes 8 points (4 pairs), and the counts split cleanly. FFMA: 7 a point
// (t, two for r, four for the polynomial), 56. FMUL: 2 a point (r * r and
// r * p) and 1 a pair (xa), 20. FADD: 2 a point (k and the running sum) and
// 2 a pair (xb and m + 0.5), 24. That is 100 FP32 rows a trip, and the 3
// FMULs and 1 FADD left over are dx and the final sum, outside the loop.
// With the 8 LOP3.LUT and 8 SHF.L.U32 of the sign trick, the 4 I2FP.F32.U32
// that turn m into a float, and the loop control, a trip is 128 rows, and
// the other 19 rows sit outside the loop.
//
// Its time comes in section 2, beside the f32x2 kernel's. F[i] should be
// (1 - cos w) / w for w = i * 0.001 (the first Try it item reads one back).

// ============================================================================
// 2. The same loop in f32x2
// ============================================================================
//
// sm_100a and sm_103a have fma.rn.f32x2, mul.rn.f32x2 and add.rn.f32x2. The
// operands are 64-bit registers holding two floats, and one instruction
// computes both lanes (SASS FFMA2, FMUL2, FADD2). Each lane rounds once,
// exactly like the scalar instruction, so f32x2 code gives the same bits as
// the scalar code it replaces. ptxas does not pack scalar code for you, so
// this kernel writes the pairs: the two points xa and xb travel together
// through the whole sin, and only the sign trick unpacks them.

// one PTX instruction each: {lo, hi} pairs of floats in a 64-bit register
__device__ __forceinline__ uint64_t pk(float lo, float hi) {
    uint64_t r; asm("mov.b64 %0, {%1, %2};" : "=l"(r) : "f"(lo), "f"(hi)); return r;
}
__device__ __forceinline__ void upk(uint64_t v, unsigned& lo, unsigned& hi) {
    asm("mov.b64 {%0, %1}, %2;" : "=r"(lo), "=r"(hi) : "l"(v));
}
__device__ __forceinline__ uint64_t fma2(uint64_t a, uint64_t b, uint64_t c) {   // FFMA2
    uint64_t d; asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(d) : "l"(a), "l"(b), "l"(c)); return d;
}
__device__ __forceinline__ uint64_t mul2(uint64_t a, uint64_t b) {               // FMUL2
    uint64_t d; asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(d) : "l"(a), "l"(b)); return d;
}
__device__ __forceinline__ uint64_t add2(uint64_t a, uint64_t b) {               // FADD2
    uint64_t d; asm("add.rn.f32x2 %0, %1, %2;" : "=l"(d) : "l"(a), "l"(b)); return d;
}

extern "C" __global__ void __launch_bounds__(256)
sine_f32x2(float* __restrict__ F, float dw) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float dx = (i * dw) / PTS;
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll 4
    for (int m = 0; m < PTS; m += 2) {
        const float xa = ((float)m + 0.5f) * dx, xb = xa + dx;
        const uint64_t x = pk(xa, xb);                  // both points, one instruction stream
        const uint64_t t = fma2(x, pk(INV_PI, INV_PI), pk(MAGIC, MAGIC));
        const uint64_t k = add2(t, pk(-MAGIC, -MAGIC));
        const uint64_t r = fma2(k, pk(-PI_LO, -PI_LO), fma2(k, pk(-PI_HI, -PI_HI), x));
        const uint64_t u = mul2(r, r);
        uint64_t p = fma2(pk(C9, C9), u, pk(C7, C7));
        p = fma2(p, u, pk(C5, C5));
        p = fma2(p, u, pk(C3, C3));
        p = fma2(p, u, pk(1.0f, 1.0f));
        unsigned ylo, yhi, tlo, thi;
        upk(mul2(r, p), ylo, yhi);
        upk(t, tlo, thi);
        s0 += __uint_as_float(ylo ^ (tlo << 31));       // the sign: k's parity
        s1 += __uint_as_float(yhi ^ (thi << 31));
    }
    F[i] = (s0 + s1) * (1.0f / PTS);
}

// The rows. 107 rows against 147 (captures/02_f32x2_rows.txt): 28 FFMA2, 8
// FMUL2 and 4 FADD2 replace 56 FFMA, 16 FMUL and 8 FADD, and everything else
// is the same row for row, so a trip is 88 rows instead of 128. In the SASS
// pane, the FFMA2 at 0x1c0 (#29) is FFMA2 R10, R14.F32x2.HI_LO, R25.F32,
// 12582912: R14 is the pair {xa, xb}, and R25.F32 (1 / pi) and the immediate
// (MAGIC) are each ONE value broadcast to both lanes. So pk(INV_PI, INV_PI)
// costs nothing, and in a GEMM inner loop c[i][j..j+1] += a[i] * b[j..j+1] is
// one FFMA2 with a[i] broadcast.
//
// The same bits and the time, in one call. `bench_pair {a: {function:
// "sine_scalar"}, b: {function: "sine_f32x2"}, outputs: "same"}` runs both
// kernels in one dispatch on one B300, in four rounds in the order a b, b a, a
// b, b a, and its compare row for F says identical
// (captures/03_sine_pair.json): all 303,104 integrals match bit for bit,
// because each lane of an f32x2 instruction rounds like the scalar one. It is
// not faster but a little slower: about 550 us against the scalar kernel's 530
// us, which bench_pair calls SLOWER at +3.8% (noise 0.1%).
//
// Cycles, not microseconds. ktime captures every one of the 9,472 warps, and a
// ktime_query over its warps table gives the kernel's span in SM cycles and
// the clock it ran at (captures/04_scalar_ktime.json, 05_scalar_span.txt,
// 06_f32x2_ktime.json, 07_f32x2_span.txt):
//
//              span (cycles)   warp life: min    median     max    clock
//   scalar       1,086,950        193,187    642,966  1,084,973  2.031 GHz
//   f32x2        1,140,997        183,638    670,753  1,138,821  2.030 GHz
//
// The same clock within 1 MHz, so this is not a power or clock effect, and the
// f32x2 span is 5.0% longer, which says in cycles about what the pair's 3.8%
// says in time. The earliest warp finishes before a fifth of the span and the
// latest at its end: the schedulers share issue unevenly, so a median warp
// life is not a kernel time.
//
// Why: count lanes, then count issue. An SM has 128 FP32 lanes, so each clock
// it finishes at most 128 FMAs, FADDs or FMULs, however they are packaged. A
// scalar FFMA is 32 of them (one a thread) and an FFMA2 is 64. The scalar
// kernel runs 64 warps an SM for 512 trips of 100 FP32 rows, 104.9 M lane
// operations in 1,086,950 cycles: 96 a clock, 75% of the lanes. The lanes are
// not the limit. Issue is: each of the SM's 4 schedulers issues at most one
// warp-instruction a clock, and the scalar kernel issues 64 x 512 x 128 = 4.19
// M of them in 1,086,950 cycles, 3.86 a clock, 96% of 4. That is the textbook
// case for packing, and packing cut the rows a trip from 128 to 88.
//
// The numbers fit one simple model as far as parity: on the B300 a packed
// f32x2 instruction costs its scheduler two issue cycles, as much as the two
// scalar ones it replaces, so a trip is 128 issue cycles either way. The span
// is 5.0% longer, so the packed rows cost a little more again, and
// sass_range's register-bank model points at one candidate: 31 bank-conflict
// cycles in the f32x2 function against 4 in the scalar one (the headers of
// captures/01_scalar_rows.txt and 02_f32x2_rows.txt), because a packed
// operand reads a pair of registers. Both are fitted models, not documented
// facts, and Nsight Compute's issue-slot counters would show the cost
// directly. Packing would pay here only by removing rows that are not FP32
// math.
//
// So f32x2 halves the FP32 instructions without making this loop faster. It
// gives shorter code, a free broadcast operand and a fit for paired data
// (complex numbers, adjacent GEMM columns), not twice the f32 throughput: the
// 128 lanes are the roof.

// ============================================================================
// 3. An attention score tile with FFMA
// ============================================================================
//
// Every attention layer starts with S = Q K^T / sqrt(d): each query row dotted
// with each key row, 2 L^2 d flops per head. FlashAttention computes S tile by
// tile and never writes it to memory, because each tile goes straight into the
// softmax. This kernel and the next compute that first step and nothing else,
// one 128 x 64 tile of S per CTA, and write the tile out so that it can be
// checked. Here each thread owns one query row and computes its 64 dot
// products with FFMA, reading Q and K from global memory (through the L1) as
// it goes. It is the correctness reference for section 4, not a fast kernel.

extern "C" __global__ void __launch_bounds__(BM, 1)
scores_ffma(const __half* __restrict__ Q, const __half* __restrict__ K, float* __restrict__ S, int L) {
    const int row = blockIdx.y * BM + threadIdx.x;
    const __half* qr = Q + (size_t)row * D;
    float* out = S + (size_t)row * L + blockIdx.x * BN;
    for (int j = 0; j < BN; ++j) {
        const __half* kr = K + (size_t)(blockIdx.x * BN + j) * D;
        float acc = 0.0f;
#pragma unroll 16
        for (int d = 0; d < D; ++d) acc = fmaf(__half2float(qr[d]), __half2float(kr[d]), acc);
        out[j] = acc * SCALE;
    }
}

// Section 4 times it as side a of a pair at the default shape, L = 512, so S
// is 512 x 512 and the grid is 8 x 4 CTAs: about 314 us
// (captures/09_scores_pair.json). Its S, read back whole into side a's .h5, is
// what section 4's tcgen05 tile is held to.
//
// It is slow for a reason worth naming. Each thread reloads its query row
// from global memory for every one of its 64 keys, and the 32 threads of a
// warp read 32 different rows, 128 bytes apart, so every load touches 32
// sectors. It is a correctness reference, not a yardstick: a fair one is the
// FP32 roof. The tile is 128 x 64 x 64 = 524,288 multiply-adds, and an SM's
// 128 FP32 lanes do at most 128 a clock, so even a perfect FFMA tile needs
// 4,096 cycles of one SM.

// ============================================================================
// 4. The same tile with tcgen05.mma into Tensor Memory
// ============================================================================
//
// Tensor Memory (TMEM) is a 256 KB memory per SM next to the tensor cores,
// 128 lanes x 512 columns of 32-bit cells. A CTA allocates columns (a power
// of two, at least 32) with tcgen05.alloc, which one whole warp runs and
// which writes the address of the first column to shared memory, and gives
// them back with tcgen05.dealloc. An address is lane << 16 | column.
//
// tcgen05.mma.cta_group::1.kind::f16 [tmem], adesc, bdesc, idesc, acc
// computes D (+)= A B^T for one M x N x 16 step, and ONE thread issues it.
// A and B are read from shared memory through 64-bit descriptors (sdesc: the
// start address / 16, the 1024 bytes between 8-row groups, the 128-byte
// swizzle), and idesc packs the shapes and types. With M = 128, row i of D
// lands in TMEM lane i and column j in column j, so the 128 x 64 f32 tile
// takes 64 columns. head_dim 64 is four K = 16 steps, each 32 bytes along a
// 128-byte row, so the four MMAs differ only in their start addresses.
//
// The MMA is asynchronous. tcgen05.commit makes an mbarrier arrive when every
// MMA this thread issued has finished, and all 128 threads wait on that
// phase. Then tcgen05.ld.32x32b.x16 copies 16 columns of the warp's 32 lanes
// into 16 registers a thread, and tcgen05.wait::ld says they have landed. A
// warp may touch only its own quarter of the lanes, so 4 warps cover 128
// rows. Three orderings hold it together. fence.proxy.async makes the
// tensor core (the async proxy) see the plain stores that filled qs and ks.
// tcgen05.fence::before_thread_sync and ::after_thread_sync around a
// __syncthreads order the alloc before the MMA and the last load before the
// dealloc. And the mbarrier orders the MMA's writes before the loads.

// the 128-byte swizzle: 16-byte chunk c of row r lives at chunk c ^ (r % 8)
__device__ __forceinline__ unsigned sw128(int r, int c) { return r * 128 + ((c ^ (r & 7)) << 4); }
// shared-memory matrix descriptor: K-major, 128-byte swizzle, 1 KB between 8-row groups
__device__ __forceinline__ uint64_t sdesc(unsigned addr) {
    return ((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 46) | (2ull << 61);
}
// instruction descriptor, kind::f16: f32 D, f16 A and B (both K-major), N = 64, M = 128
#define IDESC ((1u << 4) | ((BN >> 3) << 17) | ((BM >> 4) << 24))

__device__ __forceinline__ void tmem_alloc(unsigned slot) {     // a whole warp; writes the address to slot
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" :: "r"(slot), "n"(BN));
}
__device__ __forceinline__ void tmem_relinquish() {             // this CTA allocates no more
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
}
__device__ __forceinline__ void tmem_dealloc(unsigned tmem) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" :: "r"(tmem), "n"(BN));
}
__device__ __forceinline__ void tc_fence_before() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tc_fence_after() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void mma_f16(unsigned tmem, uint64_t a, uint64_t b, unsigned acc) {   // D (+)= A B^T
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
                 "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}"
                 :: "r"(tmem), "l"(a), "l"(b), "r"(IDESC), "r"(acc));
}
__device__ __forceinline__ void mma_commit(unsigned bar) {      // bar gets one arrive when the MMAs finish
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                 :: "r"(bar) : "memory");
}
// 16 columns of this warp's 32 TMEM lanes: thread t gets lane 32 * warp + t, one column a register
#define R16(v) "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), \
    "=r"(v[7]), "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15])
__device__ __forceinline__ void tmem_ld16(unsigned (&v)[16], unsigned taddr) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, "
                 "%8, %9, %10, %11, %12, %13, %14, %15}, [%16];" : R16(v) : "r"(taddr));
}
__device__ __forceinline__ void tmem_wait_ld() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void mbar_init(unsigned bar) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ bool mbar_done(unsigned bar, unsigned phase) {
    unsigned ok;
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
                 "selp.u32 %0, 1, 0, p;\n\t}" : "=r"(ok) : "r"(bar), "r"(phase) : "memory");
    return ok != 0;
}

extern "C" __global__ void __launch_bounds__(BM, 1)
scores_tmem(const __half* __restrict__ Q, const __half* __restrict__ K, float* __restrict__ S, int L) {
    __shared__ __align__(1024) unsigned char qs[BM * 128];      // 16 KB: 128 query rows, swizzled
    __shared__ __align__(1024) unsigned char ks[BN * 128];      //  8 KB: 64 key rows, swizzled
    __shared__ uint64_t mma_done;                               // the commit's mbarrier
    __shared__ unsigned tmem_base;                              // where tcgen05.alloc put our columns
    const int tid = threadIdx.x, warp = tid >> 5, row = blockIdx.y * BM + tid;
    const uint4* q = reinterpret_cast<const uint4*>(Q + (size_t)blockIdx.y * BM * D);
    const uint4* k = reinterpret_cast<const uint4*>(K + (size_t)blockIdx.x * BN * D);
    for (int i = tid; i < BM * 8; i += BM) *reinterpret_cast<uint4*>(qs + sw128(i >> 3, i & 7)) = q[i];
    for (int i = tid; i < BN * 8; i += BM) *reinterpret_cast<uint4*>(ks + sw128(i >> 3, i & 7)) = k[i];
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");  // these stores -> the tensor core's view
    if (tid == 0) mbar_init(smem_u32(&mma_done));
    if (warp == 0) {                                            // one warp allocates 64 TMEM columns
        tmem_alloc(smem_u32(&tmem_base));
        tmem_relinquish();
    }
    tc_fence_before();
    __syncthreads();
    tc_fence_after();
    const unsigned tmem = tmem_base;                            // lane 0, first column
    if (tid == 0) {                                             // ONE thread issues the whole tile
#pragma unroll
        for (int kk = 0; kk < D / 16; ++kk)                     // a K = 16 step: 32 bytes along a row
            mma_f16(tmem, sdesc(smem_u32(qs) + 32 * kk), sdesc(smem_u32(ks) + 32 * kk), kk);
        mma_commit(smem_u32(&mma_done));
    }
    while (!mbar_done(smem_u32(&mma_done), 0)) {                // every thread: the MMAs have finished
    }
    tc_fence_after();
    float* out = S + (size_t)row * L + blockIdx.x * BN;
#pragma unroll
    for (int c = 0; c < BN; c += 16) {                          // TMEM -> registers, 16 columns at a time
        unsigned v[16];
        tmem_ld16(v, tmem + ((unsigned)(32 * warp) << 16) + c); // lane in bits 31:16, column 15:0
        tmem_wait_ld();
#pragma unroll
        for (int j = 0; j < 16; j += 4)
            *reinterpret_cast<float4*>(out + c + j) = make_float4(
                __uint_as_float(v[j]) * SCALE, __uint_as_float(v[j + 1]) * SCALE,
                __uint_as_float(v[j + 2]) * SCALE, __uint_as_float(v[j + 3]) * SCALE);
    }
    tc_fence_before();
    __syncthreads();
    if (warp == 0) {                                            // the warp that allocated frees the columns
        tc_fence_after();
        tmem_dealloc(tmem);
    }
}

// The rows. 349 of them (captures/08_tmem_rows.txt), and the ones to find in
// the SASS pane by clicking each helper's asm line:
//
//   UTCHMMA 4                     mma_f16: the four K steps. Each sits in an
//                                 ELECT ... BRA.U.ANY loop (7 ELECT and 5
//                                 BRA.U.ANY in all), which elects one active
//                                 thread to issue; here only thread 0 is.
//                                 The first has !UPT (overwrite D), the rest
//                                 UPT (accumulate).
//   UTCBAR 1                      mma_commit
//   SYNCS.PHASECHK.TRANS64.TRYWAIT 1   mbar_done's try_wait
//   LDTM.x16 4                    tmem_ld16, 16 columns each
//   UTCATOMSWS.FIND_AND_SET.ALIGN 2, NANOSLEEP 1
//                                 tcgen05.alloc: a retry loop that sleeps
//                                 when the SM's columns are taken
//   UTCATOMSWS.AND 1              tcgen05.dealloc
//   FMUL 64, STG.E.128 16         the epilogue: times 1/8, then the stores
//
// The same answer, within the rounding. `bench_pair {a: {function:
// "scores_ffma"}, b: {function: "scores_tmem"}, outputs: "same"}` times the
// two tiles in one dispatch and judges b's S against a's there, within
// scores_tmem's plan tolerance (the default, atol and rtol 1e-5), and its
// outputs state is "pass" (captures/09_scores_pair.json). The pair's reply
// names each side's .h5 file, and h5_diff over those two files says how far
// apart the tiles are, the tcgen05 tile as path_a and the FFMA tile as path_b
// (captures/10_scores_diff.json): allclose at atol 1e-4, 0 failed of 262,144,
// max_abs 1.67e-6 and mean_abs 1.13e-7. 47,772 are bit-equal, and the ulp p99
// is 58. The f16 x f16 products are exact in f32 (two 11-bit significands
// multiply into 22 bits), so the two kernels differ only in how they add: the
// FFMA loop rounds after each of the 64 products, and the tensor core sums in
// its own order. The largest ulp counts (up to 90,112) sit at outputs near
// zero, where cancellation turns any absolute error into a large relative one,
// which is also why max_rel reaches 0.0095.
//
// The time. The same pair, on one board, puts the tcgen05 tile at about 12.0
// us against the FFMA tile's 314 us, and calls it FASTER at -96.1% against a
// noise floor of 0.4% (captures/09_scores_pair.json), so the FFMA tile takes
// 26.2 times as long. bench_pair's delta_pct is its paired verdict over the
// four rounds, b's time against a's round by round from the means, so it is
// not quite the ratio of the two medians quoted beside it. As section 3 said,
// the ratio is not "tensor cores against CUDA cores", because the FFMA kernel
// is no yardstick. The Timeline says what this kernel's time is made of.
//
// Where the warps wait. ktime captures all 128 warps of the 32 CTAs in full
// mode, which keeps the commit's mbarrier wait and the two CTA barriers that
// quick mode leaves out for room (captures/11_tmem_ktime.json), and a
// ktime_query of every timed point lists the waits in row order
// (captures/12_tmem_waits.txt). A warp lives a median of about 14,200 cycles,
// and the waits that matter are:
//
//   rows 33, 57    STS.128 waits for its LDG.E.128: about 630 and 750
//                  cycles (median), the two loads that fill qs and ks
//   row 193        the mbarrier wait (SYNCS.PHASECHK.TRANS64.TRYWAIT) for
//                  the four MMAs' commit: about 240 cycles
//   rows 256, 258  LDTM.x16 waits for earlier STG.E.128 rows to release
//                  their registers: about 370 and 540 cycles
//   row 301        the CTA barrier before the dealloc: about 220 cycles
//   row 314        warp 0's LDS in the dealloc path waits about 940 cycles;
//                  it comes after the 16 stores, and most likely queues
//                  behind them in the same memory pipeline
//
// The four UTCHMMA rows wait 0 cycles: once thread 0 issues them, the work is
// the tensor core's, and the warps meet it again at the commit's mbarrier. That
// wait is about 240 cycles, under 2% of a warp's life and less than either load
// wait, so the math is a small part of the time. The loads are larger, and so
// is draining the stores of S: each thread stores its own row, so each
// STG.E.128 of a warp touches 32 rows, and the LDTM that would refill those
// registers waits for the stores to drain. The first CTA barrier (row 110)
// came back with no samples, so this capture does not time it.
//
// At the real size the stores are everything. Shape big, L = 4096, takes about
// 73.4 us (captures/13_tmem_big.json): 68,157,440 bytes at 928 GB/s and 2.15 G
// flops at 29.3 TFLOPS. The catalog's published B300 roofs (7,700 GB/s, and 75
// TFLOPS on its fp32 line, the roofs in the capture's sol block) put that at
// 12.1% of the bandwidth and 39.0% of a CUDA-core peak, for a tensor-core
// kernel. This is exactly why FlashAttention never writes S: the softmax reads
// it from TMEM, and only the output O (L x d, not L x L) leaves the SM.
//
// Where the registers went. With mma.sync and wgmma the accumulator lives in
// the threads' registers for the whole K loop, so this 128 x 64 f32 tile
// over 128 threads would hold 64 registers a thread. Here it lives in TMEM,
// and the epilogue holds 16 columns at a time. In a real attention kernel
// those registers go to the softmax, and while the softmax works on one S
// tile in TMEM the tensor core fills the next.

// ============================================================================
// 5. Try it
// ============================================================================
//
// - Check the math. F[i] should be (1 - cos w) / w with w = i * 0.001:
//   h5_slice {path: "<the sine pair's /a/h5_path>", dataset: "out_F", offset:
//   1000, count: 1} should read about 0.4597 at w = 1. Double PTS and the
//   midpoint rule's error at w = 300 should drop about 4 times, while both
//   kernels take twice as long.
// - Pack less. Keep the polynomial in f32x2 but do the range reduction in
//   scalar code. If the model of section 2 holds, the time stays within a
//   few percent of the scalar kernel either way, because neither the FP32
//   lanes nor the issue cycles change.
// - A 128 x 128 tile. Set BN to 128 (IDESC's N field follows), allocate 128
//   columns, and launch (L / 128, L / 128). One UTCHMMA covers N up to 256,
//   so expect still 4 UTCHMMA, 8 LDTM.x16 and a longer mbarrier wait.
// - One TMEM load instead of four: tcgen05.ld.sync.aligned.32x32b.x64 brings
//   64 columns at once. Expect 1 LDTM and a higher register count, because
//   the whole accumulator row is back in registers.
// - Remove tcgen05.wait::ld. Expect h5_diff to fail, or worse, to pass by
//   luck, because the registers are read before the copy is guaranteed to
//   have landed. A pass is not proof of an ordering.
// - Stage S through shared memory and store whole rows per warp, or use a
//   TMA store (cp.async.bulk.tensor). The stores become coalesced, so
//   expect shape big's bandwidth to rise and the LDTM waits to shrink.
