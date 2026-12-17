// LESSON 04-02: Adding across CTAs: atomics, the bulk reducer, a cluster.
// GPU: RTX PRO 6000 (sm_120a). Plans: splitk_atomic.toml, splitk_bulk.toml,
// rmsnorm_row.toml, rmsnorm_cluster.toml.
//
// Many CTAs often have to add their pieces into one answer: the slices of a
// split-K GEMV into one output vector, the eighths of a long row into one sum
// of squares. This lesson measures three ways to do it on the RTX PRO 6000.
// Float atomics are the usual way, and they make the result depend on the
// order in which CTAs arrive. The bulk-copy engine can add a whole 4 KB slice
// into global memory with one instruction. And a thread block cluster lets
// eight CTAs on eight SMs read each other's shared memory and meet at a
// barrier, so they can share one reduction without going through global
// memory at all. Each faster kernel sits beside the plain one it must match,
// and since float sums in another order are not bit-identical, the lesson
// also shows how to compare them honestly: run digests where the bits must
// match, and h5_diff with a tolerance and a count of ULPs (units in the last
// place) where they cannot.
//
// Sections:
//   1. Split-K with float atomics, and why two runs disagree. Two runs of
//      the same kernel on the same inputs give different bits.
//   2. The bulk engine adds a whole slice at once. One instruction per CTA
//      instead of 1024 atomics, how far its result is from the atomics', and
//      when it is faster.
//   3. RMSNorm with one CTA per row. The baseline, which leaves most of the
//      GPU idle at batch 1.
//   4. One row spread over a cluster of 8 CTAs. Distributed shared memory,
//      cluster barriers, and the batch size at which the cluster stops
//      paying.
//   5. Try it.
//
// Every number quoted below is in captures/ beside this file, recorded on
// the RTX PRO 6000, and captures/index.json lists each call. To run the
// steps yourself, open the project "CUDA performance case studies" in
// CUDA Explorer and pick the target 04-02_cross_cta_sums, or run
// `python3 ../lessons/install.py --root . --mcp URL --only 04-02 --check`
// from the case studies directory.

#include "common/case_studies.cuh"

// Split-K, shared by sections 1 and 2: this thread's 4 column sums over this
// CTA's slice of K. Both kernels run the same loop, so they differ only in
// how the partial sums reach y.
#define TN 1024                        // columns per CTA: 256 threads x 4

__device__ __forceinline__ float4 splitk_partial(const float4* W, const float* x, int n4, int ks) {
    const int c4 = blockIdx.x * (TN / 4) + threadIdx.x;        // columns 4 c4 .. 4 c4 + 3
    const int k0 = blockIdx.y * ks;                            // this CTA's slice of K
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = k0; k < k0 + ks; ++k) {
        const float xk = x[k];
        const float4 w = W[(size_t)k * n4 + c4];               // a warp reads 512 contiguous bytes of row k
        a.x = fmaf(xk, w.x, a.x);
        a.y = fmaf(xk, w.y, a.y);
        a.z = fmaf(xk, w.z, a.z);
        a.w = fmaf(xk, w.w, a.w);
    }
    return a;
}

// RMSNorm, shared by sections 3 and 4: y = x / sqrt(mean(x^2) + eps) * w.
// block_sum adds one value per thread across the CTA (the warp sum comes
// from common/case_studies.cuh), sum_sq is a thread's share of the sum of
// squares, and scale is the second pass that writes y.
#define EPS 1e-6f

__device__ __forceinline__ float block_sum(float v, float* red) {       // every thread gets the CTA's sum
    v = warp_sum(v);
    if (lane_id() == 0) red[warp_id()] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); ++i) t += red[i];
    __syncthreads();                                                    // red[] is free again
    return t;
}
// Both loops run n4 / blockDim.x steps on every thread (the plans keep n4 a
// multiple of the block), so there is no per-element guard, and unroll 4
// really puts 4 loads in flight.
__device__ __forceinline__ float sum_sq(const float4* x, int n4) {
    const int steps = n4 / (int)blockDim.x;
    float s = 0.f;
#pragma unroll 4
    for (int k = 0; k < steps; ++k) {
        const float4 v = x[k * blockDim.x + threadIdx.x];
        s = fmaf(v.x, v.x, s);
        s = fmaf(v.y, v.y, s);
        s = fmaf(v.z, v.z, s);
        s = fmaf(v.w, v.w, s);
    }
    return s;
}
__device__ __forceinline__ void scale(const float4* x, const float4* w, float4* y, int n4, float r) {
    const int steps = n4 / (int)blockDim.x;
#pragma unroll 4
    for (int k = 0; k < steps; ++k) {
        const int i = k * blockDim.x + threadIdx.x;
        const float4 v = x[i], g = w[i];
        y[i] = make_float4(v.x * r * g.x, v.y * r * g.y, v.z * r * g.z, v.w * r * g.w);
    }
}

// ============================================================================
// 1. Split-K with float atomics, and why two runs disagree
// ============================================================================
//
// At batch 1 an LLM layer is a GEMV, y = x W, with W of K x N. With N = 8192
// and 1024 columns a CTA, only 8 CTAs would exist for the GPU's 188 SMs.
// Split-K cuts K into slices so that more CTAs exist (8 x K / ks of them),
// each summing its slice for its 1024 columns, and then every slice's
// partial sums must be added into the same y. The same shape, many CTAs
// adding into one vector, is a bias gradient summed over all tokens and the
// reduction step of a split-K GEMM.
//
// splitk_atomic does what most code does: every thread adds its 4 sums with
// atomicAdd. The result of the add is unused, so ptxas emits the
// fire-and-forget form, a reduction (RED) rather than an atomic that
// returns (ATOM), and the L2 applies it without the thread waiting.

extern "C" __global__ void __launch_bounds__(256)
splitk_atomic(const float4* __restrict__ W, const float* __restrict__ x, float* y, int n4, int ks) {
    const float4 a = splitk_partial(W, x, n4, ks);
    float* yc = y + (size_t)(blockIdx.x * (TN / 4) + threadIdx.x) * 4;
    atomicAdd(yc + 0, a.x);                                    // the result is unused, so each is a RED
    atomicAdd(yc + 1, a.y);
    atomicAdd(yc + 2, a.z);
    atomicAdd(yc + 3, a.w);
}

// What the tools show
//
// sass_range with opcodes (captures/02_atomic_sass.txt) counts four
// REDG.E.ADD.F32.FTZ.RN.STRONG.GPU, one per sum. FTZ is part of the
// instruction, because PTX's f32 atomic add flushes subnormal inputs and
// results to zero. The K loop around them is unrolled into 15
// LDG.E.128.CONSTANT and 60 FFMA, the same in both split-K kernels.
//
// Then the same run twice. The first run at check (K = 512 in 32 slices of 16,
// so every output is the sum of 32 partial sums) records y's digest
// (captures/03_atomic_first.json). The second, with `same_as` set to the first
// run's id, says "differ" on y (captures/04_atomic_again.json), and the run's
// outcome is "fail". The inputs are the same bytes, since the digests of W and
// x match. Only the order in which the 32 CTAs of a column block reached y
// changed. The heads of the two outputs show it: y[1] is -16.038740 in one run
// and -16.038742 in the other. An atomic add is atomic, not ordered: each add
// is indivisible, but which CTA's partial lands first is up to the scheduler,
// and rounding after every add makes the sum depend on that order.
//
// So same_as, which compares digests, is the wrong check for this kernel.
// h5_diff is the right one: it reads two runs' .h5 files and compares them
// element by element against a tolerance, and counts how many ULPs apart
// each pair is. Section 2 uses it.

// ============================================================================
// 2. The bulk engine adds a whole slice at once
// ============================================================================
//
// cp.reduce.async.bulk.global.shared::cta.add.f32 [dst], [src], bytes asks
// the bulk-copy engine (the TMA unit of lesson 04-01) to read `bytes` from
// shared memory and add them, element by element, into global memory:
// y[i] += part[i] for the CTA's 1024 floats, in one instruction. Each
// element's add is atomic with respect to the other CTAs adding into it.
// Three rules come with it, and each is a line of splitk_bulk.
//
// - The threads write part[] with ordinary stores, but the engine reads it
//   through the async proxy, and the two proxies are not ordered unless a
//   fence orders them. So every writer runs fence.proxy.async.shared::cta
//   before the __syncthreads that hands part[] to thread 0. This is the
//   other direction from lesson 04-01, where the engine wrote shared memory
//   and the threads read it, and the completed mbarrier phase was enough.
// - The copy is tracked as a bulk group. commit_group closes the group, and
//   wait_group.read 0 waits until the engine has read the source. Without
//   it the CTA could exit and its shared memory go to the next CTA while
//   the engine still reads it. The adds into y finish on their own, and the
//   end of the kernel makes them visible.
// - One thread issues, and the others may leave at once.
//
// Neither kernel is deterministic. A slice's 4 KB add is atomic, but the
// order in which the CTAs' slices reach y still changes from run to run.

__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void bulk_reduce_add(float* dst, unsigned src, unsigned bytes) {   // dst[i] += src[i]
    asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
                 :: "l"(dst), "r"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void bulk_wait_read() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }

extern "C" __global__ void __launch_bounds__(256)
splitk_bulk(const float4* __restrict__ W, const float* __restrict__ x, float* y, int n4, int ks) {
    __shared__ __align__(128) float4 part[TN / 4];             // this CTA's 1024 partial sums: 4 KB
    part[threadIdx.x] = splitk_partial(W, x, n4, ks);
    fence_proxy_async();                                       // my shared stores, visible to the bulk engine
    __syncthreads();
    if (threadIdx.x == 0) {
        bulk_reduce_add(y + (size_t)blockIdx.x * TN, smem_u32(part), TN * 4);
        bulk_commit();
        bulk_wait_read();                                      // the engine has read part[], so the CTA may exit
    }
}

// What the tools show
//
// The SASS (captures/05_bulk_sass.txt) has one UBLKRED.G.S.ADD.F32.RN, inside
// the ELECT and BRA.U.ANY loop that ptxas wraps around every uniform-operand
// bulk operation (lesson 04-01 explains it). Before it stand the STS.128 that
// writes part[], the proxy fence as FENCE.VIEW.ASYNC.S with a MEMBAR.ALL.CTA,
// and the barrier. After it, commit_group is UTMACMDFLUSH and wait_group.read
// is DEPBAR.LE. The build (captures/01_sums_build.json) gives the kernel 5,120
// bytes of shared memory, the 4 KB of part[] plus the 1 KB the build counts
// for every CTA on this GPU (rmsnorm_row's 128-byte red[] shows as 1,152
// bytes), and 40 registers against the atomic kernel's 39.
//
// Against the first atomic run, same_as says "differ" again
// (captures/06_bulk_first.json), so the numbers come from h5_diff. The bulk
// run's y against the atomic run's (captures/07_bulk_vs_atomic.json) is
// allclose at atol 1e-3 and rtol 1e-5, with no element failing. 1,641 of the
// 8,192 outputs are identical, 4,179 (51%) are within 1 ULP, the 99th
// percentile is 64 ULPs, and the largest absolute difference is 2.3e-5, on
// outputs whose size is around 20 to 67. Two runs of the atomic kernel itself
// (captures/08_atomic_vs_atomic.json) disagree by about as much: 1,692
// identical, a 99th percentile of 72 ULPs, and 2.3e-5 at most. The bulk
// reducer is no less exact than the atomics, and no more deterministic.
//
// The largest ULP counts look alarming (40,448 for one pair, and 14,336
// between the two atomic runs), and they are not. A ULP is relative to the
// size of the number. The largest relative difference is 0.0033 while the
// largest absolute one is 2.3e-5, so the pairs far apart in ULPs are outputs
// near zero, below about 0.01, where 512 products of size 1 cancel. A few ULPs
// of the large intermediate sums are then many ULPs of the small result. That
// is why the plan pairs an atol for the near-zero outputs with an rtol for the
// rest.
//
// The cost. `bench_pair {a: {function: "splitk_atomic", shape: "shallow"}, b:
// {function: "splitk_bulk", shape: "shallow"}, outputs: "same"}` times both
// kernels in one dispatch on one board, in four rounds in the order a b, b a,
// a b, b a, and holds the bulk kernel's y to the atomic kernel's within the
// plan's tolerance. At shallow (8192 CTAs, 1024 adds into every output) the
// atomic kernel takes about 96.9 us and the bulk kernel 90.8 us, a call of
// FASTER at -6.5% (captures/09_shallow_pair.json), about three times the
// pair's noise band of 2.1%. The atomic kernel sends a CTA's 1024 sums as 32 warp
// instructions of scattered 4-byte adds, the bulk kernel one 4 KB request that
// the L2 applies in contiguous pieces. At deep (slices of 128, 256 CTAs, 128
// MB of W, 0.26 million adds against 33.5 million weights) they take about
// 90.7 us each, or 1480 GB/s (134,250,496 bytes over the medians), and the
// call is PARITY at -0.1% against a noise band of 2.3%
// (captures/10_deep_pair.json). Both shapes read the same 128 MB of W, so the
// shallow gap is the reduction's. Its delta is the paired verdict over the
// rounds' means, not the medians' ratio. Split-K libraries keep the reduction
// small, and then how it is done does not matter.

// ============================================================================
// 3. RMSNorm with one CTA per row
// ============================================================================
//
// Every transformer layer normalises its hidden state twice. RMSNorm (Llama,
// Mistral, DeepSeek) is one sum over the row, one rsqrt, and one scale. In
// training or prefill there are thousands of rows, and one CTA per row fills
// the GPU. In decode at batch 1 there is one row, 16384 floats for Llama-3
// 405B, so one CTA runs on one SM while 187 sit idle, and the row's 64 KB
// trickle through the few loads one SM keeps in flight. The work is tiny, but
// it sits on the critical path of every token. rmsnorm_row is the plain
// kernel: grid (rows), 256 threads, a sum pass and a scale pass.

extern "C" __global__ void __launch_bounds__(1024)
rmsnorm_row(const float4* __restrict__ x, const float4* __restrict__ w, float4* __restrict__ y, int rows, int h4) {
    __shared__ float red[32];
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float inv_h = __fdividef(1.0f, (float)(4 * h4));             // 1 / H (a MUFU.RCP, no slow-path call)
    const size_t at = (size_t)row * h4;
    const float t = block_sum(sum_sq(x + at, h4), red);
    scale(x + at, w, y + at, h4, rsqrtf(t * inv_h + EPS));
}

// What the tools show
//
// The SASS (captures/11_row_sass.txt) has the sum and scale loops unrolled
// 4 times (15 LDG.E.128.CONSTANT and 5 STG.E.128 in all, with their
// remainder paths), one MUFU.RSQ, two BAR.SYNC for block_sum, and an
// integer division for the loop count (I2F.RP, MUFU.RCP, F2I), because
// blockDim.x is only known at run time. The build gives it 64 registers.
//
// Its run at check, 20 rows of 16384 floats (captures/12_row_check.json),
// is the reference for section 4. Its times at the batch-1 shapes are in
// section 4, timed in the same dispatch as the cluster's.

// ============================================================================
// 4. One row spread over a cluster of 8 CTAs
// ============================================================================
//
// A cluster is a group of CTAs (up to 8 portably) that the hardware launches
// together on one GPC, a group of SMs, so that they run at the same time and
// can see each other. __cluster_dims__(8, 1, 1) makes every 8 consecutive
// CTAs along x one cluster, so the plan's grid (8, rows) gives each row its
// own cluster. Each CTA sums the squares of its eighth of the row, and then
// two things come with the cluster.
//
// Distributed shared memory. A CTA can read the shared memory of the other
// CTAs in its cluster. mapa.shared::cluster turns "my address of `part`"
// into "the address of `part` in CTA q", and ld.shared::cluster reads it.
// Thread 0 of every CTA reads all 8 partial sums in rank order 0 to 7, so
// all 8 CTAs compute the very same total.
//
// A cluster barrier. barrier.cluster.arrive.release followed by
// .wait.acquire is a __syncthreads across all 8 CTAs: release publishes my
// shared-memory writes to the cluster, and acquire makes the others'
// visible to me. The kernel needs two. The first sits after the partial
// sums, so everyone's `part` is written before anyone reads it. The second
// sits after the gather, so that rinv is ready in my CTA and no CTA exits
// while another may still read its `part`, because an exited CTA's shared
// memory is gone.

#define CL 8                           // CTAs per cluster: one cluster per row

__device__ __forceinline__ unsigned cluster_rank() {                    // which of the 8 CTAs am I
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
__device__ __forceinline__ unsigned dsmem_map(unsigned addr, unsigned rank) {   // my smem address, in CTA `rank`
    unsigned d;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(d) : "r"(addr), "r"(rank));
    return d;
}
__device__ __forceinline__ float dsmem_ld(unsigned addr) {
    float v;
    asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(addr) : "memory");
    return v;
}
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }

extern "C" __global__ void __cluster_dims__(CL, 1, 1) __launch_bounds__(1024)
rmsnorm_cluster(const float4* __restrict__ x, const float4* __restrict__ w, float4* __restrict__ y, int rows, int h4) {
    __shared__ float red[32];
    __shared__ float part, rinv;
    const float inv_h = __fdividef(1.0f, (float)(4 * h4));
    const unsigned r = cluster_rank();                                  // CTA r owns float4s [r n4, (r + 1) n4)
    const int n4 = h4 / CL;                                             //   of row blockIdx.y
    const size_t at = (size_t)blockIdx.y * h4 + r * n4;
    const float s = block_sum(sum_sq(x + at, n4), red);                // my eighth of sum(x^2)
    if (threadIdx.x == 0) part = s;
    cluster_arrive();                                                   // my part is written ...
    cluster_wait();                                                     // ... and so is everyone's
    if (threadIdx.x == 0) {                                             // the 8 parts, in rank order
        float t = 0.f;
        for (unsigned q = 0; q < CL; ++q) t += dsmem_ld(dsmem_map(smem_u32(&part), q));
        rinv = rsqrtf(t * inv_h + EPS);
    }
    cluster_arrive();                                                   // rinv is ready, and nobody exits
    cluster_wait();                                                     //   while another CTA reads its part
    scale(x + at, w + r * n4, y + at, n4, rinv);
}

// What the SASS makes of it
//
// The counts (captures/13_cluster_sass.txt) and the source lines behind
// them, which the web UI lights when you click each helper:
//
//   cluster_arrive  MEMBAR.ALL.GPU, ERRBAR, CGAERRBAR, then UCGABAR_ARV,
//                   twice each. The release costs a GPU-wide memory
//                   barrier before every arrive.
//   cluster_wait    UCGABAR_WAIT, then CCTL.IVALL, twice each. CCTL.IVALL
//                   invalidates the L1, so after the acquire, global data
//                   this SM had cached comes from L2 again.
//   dsmem_map       no MAPA opcode at all: 8 UPRMT put the target rank in
//                   the top byte of the 32-bit shared address.
//   dsmem_ld        8 LD.E, ordinary generic loads at the shared window's
//                   base plus that address, which land in another SM's
//                   shared memory. Thread 0 then adds them in rank order.
//
// Is it right? Against one CTA per row at check (20 rows), same_as says
// "differ" (captures/14_cluster_check.json), because both kernels add the same
// 16384 squares in different orders. h5_diff (captures/15_cluster_vs_row.json)
// finds all 327,680 outputs within 1e-5: 289,507 (88%) are identical, and the
// worst is 4 ULPs, 7.2e-7 absolute. At the batch-1 shapes the outputs even
// match bit for bit. The pairs below compare the cluster's y against one CTA a
// row's from the same dispatch, and their compare rows (`/outputs/compare` in
// captures/16_b1_pair.json and 17_b1_64k_pair.json) count the outputs that
// differ at all: 0 of 16,384 at b1 and 0 of 65,536 at b1_64k. The reason none
// differ is that y depends on the sum only through rinv = rsqrt(t / H + eps),
// one float per row. The square root halves the relative difference, and rinv
// is rounded to a float again, which often absorbs it. A row whose rinv lands
// one float apart shifts its outputs by a ULP or two, which is the tail at
// check: 29,615 outputs are 1 ULP apart, 8,107 are 2, and 451 are 3 or 4.
// Bit-identity at batch 1 is luck that a test may not rely on, so the pairs
// judge within the plans' 1e-5.
//
// The times. Two runs made one after the other can land on two different
// boards, and then nothing can tell a board's speed from the kernel's. So each
// shape is one bench_pair, which times both kernels in one dispatch on one
// board, each on its own grid, in four alternating rounds. The batch-1 kernels
// take only a few microseconds, and one launch that short is a few steps of
// the timer, so at one launch a sample the timer's step, not the kernel, sets
// the noise band. The two batch-1 pairs therefore chain 32 launches between
// two timer reads, `bench_pair {a: {function: "rmsnorm_row", shape: "b1"}, b:
// {function: "rmsnorm_cluster", shape: "b1"}, outputs: "same", bench:
// {benchtime: 0.3, l2_start: "warm", launches: 32}}`, both sides the same
// count, and every time is per launch, so one step of the timer is spread over
// 32 launches. A chained launch starts from the L2 the one before it left, so
// these two pairs start warm, which is also where a decode step finds its row:
// the kernel before it has just written it. The batch pair stays one launch a
// sample from a clean L2, since its 256 MB do not fit the L2:
//
//   shape    rows x H       one CTA a row   cluster   call
//   b1       1 x 16384      4.34 us         2.85 us   FASTER, -34.2%
//   b1_64k   1 x 65536      12.7 us         4.33 us   FASTER, -66.0%
//   batch    4096 x 16384   357 us          374 us    SLOWER, +4.4%
//
// They come from captures/16_b1_pair.json, 17_b1_64k_pair.json and
// 18_batch_pair.json, and each names the one board it ran on in `gpu`. So the
// cluster beats one CTA per row at both batch-1 shapes, and the lesson's steps
// check that both calls are FASTER, while at batch it loses. At b1 the gain of
// 34.2% is many times the pair's noise band of 1.5%, because the launches are
// chained, and both kernels ran on one board, so the gain belongs to the
// kernel. Every call carries a caveat, and `launch_differs` names the grid,
// because the two kernels launch differently. The call compares whole-kernel
// times on the same inputs, not one launch shape against another, and that is
// the comparison this section wants.
//
// At batch the timed outputs cannot be judged on their own. The plans read
// back only the first row of y, 16,384 of its 67 million values, because the
// whole of y is 256 MB. The first row is identical, but the two kernels add
// their squares in different orders, so the worker's digests of the whole of y
// differ, and the difference lies in rows nobody read back. So the timed
// comparison stays "unverified", and without more a pair makes no call
// (pair_outputs_unchecked). The batch pair therefore vouches for both sides:
// `vouch: {shape: "check"}` adds one more item per side to the same dispatch,
// after every timed round. It launches the very cubin that side timed, untimed,
// at the check shape, where all 327,680 outputs of 20 rows are read back, and
// b's outputs there are judged against a's within the plans' 1e-5, the
// comparison the h5_diff above already makes. The pair also proves that each
// vouch item carried the same cubin bytes as its side's timed items. With the
// vouch passed, the pair makes its call, `timing.vouched` lists a and b, and
// `timing.vouch_caveat` says where the outputs were checked and that it was
// not at the timed shape: "b's outputs were compared with a's at shape check
// (y: 327,680 elements) by the same cubins, untimed, in this dispatch, not at
// the timed shape batch (y: 67,108,864 elements)"
// (captures/18_batch_pair.json). The call is SLOWER, at +4.4% against a noise
// band of 0.6%. The batch-1 pairs read back all of y, so they need no vouch.
//
// Batch 1 is a latency problem. One SM with 256 threads, each with 4 loads in
// flight, has 16 KB in flight. A 64 KB row needs 4 round trips to sum and 4
// more to scale, and a 256 KB row 16 and 16, to the L2 here, since the row
// starts warm. Split across 8 SMs, the same row needs 1 or 2 of each, and the
// 8 SMs' loads overlap. The cluster lands at about 2.85 us at 16K and 4.33 us
// at 64K, close to the floor of this launch (8 CTAs started, a few round
// trips, two cluster barriers) rather than the bytes. So the gain grows with
// the row: 1.49 us at 16K (4.34 against 2.85) and 8.38 us at 64K (12.7 against
// 4.33).
//
// At batch 4096 the rows fill the GPU without help, and the cluster's costs
// remain, so it is SLOWER there: 8 times the CTAs, each doing an eighth of the
// work, two waits for the slowest of 8 CTAs, a GPU-wide MEMBAR before each
// arrive, and the L1 invalidate after each wait, which likely sends the scale
// pass's second read of x to L2. At batch both kernels move 536,936,448 bytes,
// which over the pair's medians puts one CTA a row at about 1503 GB/s and the
// cluster at about 1437 GB/s (captures/18_batch_pair.json).
//
// The Warp Timeline shows the barriers. `ktime {shape: "b1", points: {kinds:
// ["entry", "exit", "bar"]}}` keeps only the entry, exit and barrier points
// (captures/19_cluster_ktime_b1.json). At b1 a warp lives a median of about
// 8,300 cycles and waits a median of 412 and 169 cycles at the two cluster
// barriers (5.0% and 2.0%), and 117 at the CTA barrier. At batch
// (captures/20_cluster_ktime_batch.json), where the read-back budget kept a
// third of the 262,144 warps, a warp lives about 7,400 cycles and waits 514
// and 457 at the cluster barriers (6.9% and 6.2%) and 223 at the CTA barrier.
// So the two cluster barriers cost a larger share at batch, 7.0% of a warp's
// life at b1 and 13.1% at batch. At b1 that cost buys eight SMs instead of
// one, and at batch it buys nothing, because one CTA a row already keeps every
// SM busy.

// ============================================================================
// 5. Try it
// ============================================================================
//
// - Make split-K deterministic: write each slice's partial sums to a
//   [slices][N] workspace and add them in slice order, in a second small
//   kernel or in the last CTA to finish (found with an atomic counter). Two
//   runs then give one digest, and same_as says "identical", at the price
//   of writing and reading slices x N floats more.
// - Vector atomics: replace the four atomicAdd calls in splitk_atomic with
//   one atomicAdd(float4*, float4) (sm_90 and newer). Expect one vector
//   reduction per thread instead of four REDG, and the shallow gap to the
//   bulk kernel to shrink.
// - Push the slicing: a shape with ks = 1 (4096 slices, 32768 CTAs). Expect
//   the bulk kernel's lead to grow, as the reduction becomes the whole job.
// - A cluster of 4: #define CL 4 and a grid of "(4, rows, 1)". Expect
//   b1_64k slower than with 8 CTAs, but still well ahead of one CTA a row.
// - Keep the row slice in registers: at 16384 floats each thread of the
//   cluster owns only 2 float4s, so sum_sq can return them and scale reuse
//   them instead of loading x again. Expect batch to move toward one CTA a
//   row, because the L1 invalidate then costs nothing.
// - Find the crossover: add shapes with 32, 128 and 512 rows to both plans
//   and time each with bench_pair, as the steps time b1. Expect the cluster
//   to win while one CTA a row leaves SMs idle, and to lose once it fills
//   all 188.
