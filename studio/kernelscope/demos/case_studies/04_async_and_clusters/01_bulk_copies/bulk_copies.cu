// LESSON 04-01: The copy engine: cp.async.bulk and TMA, counted by an mbarrier.
// GPU: RTX PRO 6000 (sm_120a). Plans: kv_scores_ldg.toml, kv_scores_bulk.toml,
// kv_scores_ldg_unrolled.toml, halo_ldg.toml, halo_tma.toml.
//
// Every SM of a Hopper or Blackwell GPU has a copy engine, the TMA unit. One
// thread hands it a whole block of memory to move into shared memory, and the
// engine reports the bytes to an mbarrier as they land, so no thread spends
// an instruction or a register per element while they travel. This lesson
// measures what that buys on two real kernels. The first gathers the pages of
// a paged KV cache for attention decode with cp.async.bulk, which moves one
// contiguous block. The second loads the halo tile of a 3x3 image filter with
// a TMA tensor load, which moves a 2-D box and fills whatever lies outside
// the image with zeros. Each copy kernel sits beside a plain-load kernel that
// computes the same thing in the same order, so one bench_pair times the two
// in one dispatch on one board and holds them to the same output bit for bit.
//
// Sections:
//   1. A paged KV cache, gathered with plain loads. The baseline, and how
//      long each of its key loads waits.
//   2. The same gather by the bulk-copy engine. The mbarrier, its
//      transaction count, the loop ptxas wraps around a bulk copy, and
//      where the engine wins and where it ties.
//   3. Is the plain kernel a straw man? The same loads unrolled, which
//      shows what the engine really saves.
//   4. A 3x3 filter whose halo is loaded with bounds checks.
//   5. The same halo by a TMA tensor load. A tensor map in the launch plan,
//      the free zero padding, and the alignment rule that faults.
//   6. Try it.
//
// Every number quoted below is in captures/ beside this file, recorded on
// the RTX PRO 6000, and captures/index.json lists each call. To run the
// steps yourself, open the project "CUDA performance case studies" in
// CUDA Explorer and pick the target 04-01_bulk_copies, or run
// `python3 ../lessons/install.py --root . --mcp URL --only 04-01 --check`
// from the case studies directory.

#include "common/case_studies.cuh"
#include <cuda.h>      // CUtensorMap
#include <stdint.h>

// The mbarrier helpers both copy kernels use. An mbarrier is a 64-bit object
// in shared memory that holds a phase bit, a count of arrivals still pending
// and a transaction count in bytes. Section 2 walks through how a copy
// completes one; these are the four PTX instructions behind it.
__device__ __forceinline__ void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void mbar_expect_tx(unsigned bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ bool mbar_poll(unsigned bar, unsigned parity) {
    unsigned ok;
    asm volatile("{\n\t.reg .pred P;\n\tmbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;\n\tselp.u32 %0, 1, 0, P;\n\t}"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    return ok != 0;
}
__device__ __forceinline__ void mbar_wait(unsigned bar, unsigned parity) {
    while (!mbar_poll(bar, parity)) {
    }
}

// The paged KV cache that sections 1 to 3 read, and the score of one key: a
// lane holds 4 of the 128 dimensions, and a butterfly of shuffles sums them.
#define D 128                         // head dimension: one key is 128 floats, 512 bytes
#define PAGE 16                        // tokens per page (vLLM's block_size)
#define CHUNK 4                        // pages per CTA: 64 tokens
#define PAGE_BYTES (PAGE * D * 4)      // 8 KB
#define SCALE 0.08838834764831845f     // 1 / sqrt(D)

__device__ __forceinline__ float score(float4 q, float4 k) {
    float s = fmaf(q.w, k.w, fmaf(q.z, k.z, fmaf(q.y, k.y, q.x * k.x)));
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(CS_FULL_MASK, s, o);
    return s * SCALE;
}

// The halo tile that sections 4 and 5 fill, and the filter they share.
#define TW 64                         // output tile: 64 x 8 pixels, one per thread
#define TH 8
#define BW (TW + 8)                    // the input box: 72 x 10 floats from (x - 4, y - 1)
#define BH (TH + 2)

// the filter both halo kernels share: column 4 + tx of the tile is pixel x
__device__ __forceinline__ float filter3x3(const float* w, const float (*tile)[BW], int tx, int ty) {
    float acc = 0.f;
#pragma unroll
    for (int dy = 0; dy < 3; ++dy)
#pragma unroll
        for (int dx = 0; dx < 3; ++dx)
            acc = fmaf(w[dy * 3 + dx], tile[ty + dy][tx + 3 + dx], acc);
    return acc;
}

// ============================================================================
// 1. A paged KV cache, gathered with plain loads
// ============================================================================
//
// Decoding one token of a long chat needs that token's query against every
// cached key of its sequence. A server holds hundreds of sequences that grow
// and finish at different times, so vLLM's PagedAttention keeps the KV cache
// the way an operating system keeps virtual memory: fixed-size pages (here
// 16 tokens of 128 floats, 8 KB) allocated anywhere in one pool, and a page
// table per sequence. No kernel ever sees a sequence's keys as one array. It
// walks the table and gathers pages. These kernels compute the first step of
// attention, the scores q . k / sqrt(128), for one KV head.
//
// Each CTA scores 4 pages (64 tokens) of one sequence, a warp per token, and
// a lane holds 4 of the 128 dimensions. kv_scores_ldg reads each key straight
// from the pool. `#pragma unroll 1` keeps the loop rolled, which is what
// ptxas does here on its own anyway: one 512-byte key load per trip, then the
// score, then the next key.

extern "C" __global__ void __launch_bounds__(128)
kv_scores_ldg(const float4* __restrict__ q, const float4* __restrict__ k_pool,
              const int* __restrict__ page_table, float* __restrict__ scores, int pages_per_seq) {
    const int seq = blockIdx.y, lane = lane_id(), warp = warp_id();
    const int* pages = page_table + seq * pages_per_seq + blockIdx.x * CHUNK;   // this CTA's 4 logical pages
    float* out = scores + ((size_t)seq * pages_per_seq + blockIdx.x * CHUNK) * PAGE;
    const float4 qv = q[seq * (D / 4) + lane];                                  // dims 4 lane .. 4 lane + 3
#pragma unroll 1
    for (int t = warp; t < CHUNK * PAGE; t += 4) {                              // a warp per token
        const int phys = pages[t / PAGE];
        const float s = score(qv, k_pool[((size_t)phys * PAGE + t % PAGE) * D / 4 + lane]);
        if (lane == 0) out[t] = s;
    }
}

// What the tools show
//
// The build reply (captures/01_kv_build.json) gives kv_scores_ldg 24 registers
// and no shared memory. sass_range with opcodes (captures/02_kv_ldg_sass.txt)
// counts 106 rows, among them two LDG.E.128.CONSTANT: one for the query and one
// for the key, inside the loop. So a warp asks for one 512-byte key, waits for
// it, scores it, and only then asks for the next. At the check shape (8
// sequences of 512 tokens, 64 CTAs) it takes about 6.0 us a launch in
// section 2's pair (captures/05_kv_check_pair.json).
//
// The Warp Timeline says where that time goes. `ktime {function:
// "kv_scores_ldg", quick: true, summary_only: true}` times every warp
// (captures/03_kv_ldg_ktime.json). A warp lives a median of about 22,900
// cycles, and its top wait is the FMUL that first uses a key, waiting a median
// of about 860 cycles on the key's LDG.E.128. The reply names the query's
// load as a second producer, because on the first trip the FMUL waits for
// both. That is the load-to-use latency of one key, and a warp pays it 16
// times in a row, about 14,000 cycles, most of its life. The check shape has
// only 64 CTAs, 256 warps, for the GPU's 188 SMs, so nothing else runs to
// hide those trips. ktime times one launch of its own, so its cycles are not
// the pair's per-launch time, which section 2 measures from a warm L2 with
// launches chained.

// ============================================================================
// 2. The same gather by the bulk-copy engine
// ============================================================================
//
// cp.async.bulk asks the SM's bulk-copy engine (the TMA unit, used without a
// tensor map) to move one contiguous block, here a whole 8 KB page, from
// global to shared memory. One thread issues one instruction, no thread
// computes a per-element address, and no register holds the bytes while
// they travel. Four threads ask for the CTA's four pages, all 32 KB, before
// anyone computes.
//
// Nobody waits on the copy instruction itself. The copy reports to the
// mbarrier, and the kernel waits on the barrier's phase:
//
//   mbar_init(bar, 4)        4 arrivals pending, 0 bytes, phase 0 open
//   mbar_expect_tx(8192)     each of the 4 threads adds one arrival and 8192
//                            more expected bytes, in a single instruction
//   a page lands             the engine subtracts the bytes it wrote, and no
//                            thread runs anything
//   0 pending and 0 bytes    phase 0 completes, the phase bit flips, and the
//                            count resets for phase 1
//
// mbar_wait(bar, 0) spins on try_wait.parity, which asks "has the phase of
// parity 0 completed?". The order of these events does not matter: a page
// may land before another thread's expect_tx, and the phase still cannot
// complete while an arrival is pending. A barrier reused in a loop waits on
// parity 0, 1, 0, 1, and so on, which is how a ring of stages reuses its
// barriers.
//
// The fences. The copy engine acts in the async proxy, and ordinary loads
// and stores are the generic proxy, and the two are not ordered unless
// something orders them. The init is a generic store that the engine will
// later update, so fence.mbarrier_init comes after it, and __syncthreads
// keeps any thread from polling a barrier that does not exist yet. Bytes
// the engine wrote need no fence on the reading side, because a completed
// phase makes them visible to every thread whose try_wait saw it complete.
// The opposite direction, bytes a thread wrote that the engine then reads,
// needs fence.proxy.async (lesson 04-02).

// one thread asks the engine for `bytes` contiguous bytes, counted on bar
__device__ __forceinline__ void bulk_copy(unsigned dst, const void* src, unsigned bytes, unsigned bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

extern "C" __global__ void __launch_bounds__(128)
kv_scores_bulk(const float4* __restrict__ q, const float4* __restrict__ k_pool,
               const int* __restrict__ page_table, float* __restrict__ scores, int pages_per_seq) {
    __shared__ __align__(128) float4 keys[CHUNK * PAGE * D / 4];               // 32 KB: 64 keys
    __shared__ uint64_t bar;
    const int seq = blockIdx.y, lane = lane_id(), warp = warp_id();
    const int* pages = page_table + seq * pages_per_seq + blockIdx.x * CHUNK;
    float* out = scores + ((size_t)seq * pages_per_seq + blockIdx.x * CHUNK) * PAGE;
    const float4 qv = q[seq * (D / 4) + lane];
    if (threadIdx.x == 0) {
        mbar_init(smem_u32(&bar), CHUNK);           // phase 0 completes after 4 arrivals ...
        fence_mbar_init();                          // ... and the init is visible to the copy engine
    }
    __syncthreads();
    if (threadIdx.x < CHUNK) {                      // one thread per page
        const int phys = pages[threadIdx.x];
        mbar_expect_tx(smem_u32(&bar), PAGE_BYTES); // ... and after 32 KB have landed
        bulk_copy(smem_u32(&keys[threadIdx.x * PAGE * D / 4]), k_pool + (size_t)phys * PAGE * D / 4,
                  PAGE_BYTES, smem_u32(&bar));
    }
    mbar_wait(smem_u32(&bar), 0);
    for (int t = warp; t < CHUNK * PAGE; t += 4) {
        const float s = score(qv, keys[t * D / 4 + lane]);
        if (lane == 0) out[t] = s;
    }
}

// The SASS (captures/04_kv_bulk_sass.txt, 142 rows) has one UBLKCP.S.G for
// the copy, one SYNCS.ARRIVE.TRANS64 for the expect_tx, one
// SYNCS.EXCH.64 that writes the barrier's 64-bit init, one
// SYNCS.PHASECHK.TRANS64.TRYWAIT for the wait, a NOP where the
// fence_mbar_init line stands, and one LDS.128 that reads a key from shared
// memory. UBLKCP takes its operands in uniform registers, which hold one
// value per warp, but four threads each want their own page. So ptxas wraps
// the copy in a loop: ELECT picks one waiting thread, R2UR.BROADCAST copies
// its source and destination into uniform registers, UBLKCP issues, and
// BRA.U.ANY goes round while a thread is left. Four trips, four pages. In
// the web UI, click the asm line of bulk_copy and the whole loop lights up.
//
// Is it right, and is it faster? Two runs made one after the other can land
// on two different boards, and then nothing can tell a board's speed from the
// kernel's. So every comparison in this lesson is one bench_pair, which times
// both kernels in one dispatch on one board, in four alternating rounds, and
// makes b's call against a: `bench_pair {a: {function: "kv_scores_ldg"}, b:
// {function: "kv_scores_bulk"}, outputs: "same", bench: {benchtime: 0.3,
// l2_start: "warm", launches: 32}}`. With outputs "same" the pair also holds
// b's outputs to a's. Every one of the 4,096 scores is read back at check, and
// they are the same bit for bit (outputs "pass"),
// because both kernels add the same products in the same order, and only the
// bytes take another road. The plans' atol and rtol are 0.
//
// A kernel this short is a few steps of the timer, so at one launch a sample
// the timer's step, not the kernel, would set the noise band. The check and
// wide pairs therefore chain 32 launches between two timer reads, the same
// count on both sides, and every time is per launch. A chained launch starts
// from the L2 the one before it left, so these pairs start warm, and the
// check shape's 2 MB of keys (16 MB at wide) sit in the 128 MB L2: a key's
// round trip goes to the L2, not to DRAM. The bulk kernel takes about 3.7 us
// against the plain kernel's 6.0 us, and the pair calls it FASTER by 38.5%,
// against a noise band of 1.1% (captures/05_kv_check_pair.json). So the
// engine wins at check even with every key in the L2.
//
// The Warp Timeline (captures/06_kv_bulk_ktime.json) shows why. A warp lives a
// median of about 11,600 cycles, half the plain kernel's, and its one big wait
// is the TRYWAIT on the mbarrier, a median of about 5,900 cycles. That is one
// round trip for the CTA's whole 32 KB instead of 16 trips for one key each.
//
// Where the gap closes. Little's law says bytes in flight = bandwidth x
// latency, so a GPU reaches its bandwidth only with enough requests out at
// once. At wide (64 sequences, 512 CTAs) every SM holds several plain warps,
// each with a key in flight, so the plain kernel does eight times the work of
// check in about the same time. The pair at wide, 32 chained launches a sample
// as at check, times the plain kernel at about 6.4 us and the bulk one at
// about 5.9 us. The bulk kernel still wins, FASTER by 8.4% against a noise
// band of 1.0%, but by far less than the 38.5% at check
// (captures/07_kv_wide_pair.json). At big (8192 CTAs, 256 MB of keys, past the
// 128 MB L2) the single runs with sol put them at about 1461 and 1446 GB/s
// (captures/08_kv_ldg_big.json, 09_kv_bulk_big.json), 95% and 94% of the 1541
// GB/s that KernelBox measured as this GPU's best read bandwidth (the plan
// hands it to sol, rather than the 1597.6 GB/s GDDR7 spec). The pair at big,
// one launch a sample from a clean L2 as the single runs are, times them at
// 183 and 185 us and calls it PARITY, +0.8% against a noise band of 1.1%
// (captures/10_kv_big_pair.json). So the engine's lead is largest where few
// requests are out, shrinks as more warps fill the GPU, and is too small to
// see once DRAM sets the time. The bulk kernel even pays for its
// copy: the build gives it 33,800 bytes of shared memory a CTA, about a third
// of what an SM offers on sm_120, so only a few CTAs share an SM, and each
// CTA copies first and computes after, with only those few to fill the gap.

// ============================================================================
// 3. Is the plain kernel a straw man? Unroll it
// ============================================================================
//
// kv_scores_ldg keeps one key in flight per warp, which is an easy target.
// kv_scores_ldg_unrolled is the same loop with `#pragma unroll`, so ptxas is
// free to issue later keys' loads before the first score needs its key, at
// the cost of the registers that hold the keys while they travel.

extern "C" __global__ void __launch_bounds__(128)
kv_scores_ldg_unrolled(const float4* __restrict__ q, const float4* __restrict__ k_pool,
                       const int* __restrict__ page_table, float* __restrict__ scores, int pages_per_seq) {
    const int seq = blockIdx.y, lane = lane_id(), warp = warp_id();
    const int* pages = page_table + seq * pages_per_seq + blockIdx.x * CHUNK;
    float* out = scores + ((size_t)seq * pages_per_seq + blockIdx.x * CHUNK) * PAGE;
    const float4 qv = q[seq * (D / 4) + lane];
#pragma unroll
    for (int t = warp; t < CHUNK * PAGE; t += 4) {                              // the same loop, unrolled
        const int phys = pages[t / PAGE];
        const float s = score(qv, k_pool[((size_t)phys * PAGE + t % PAGE) * D / 4 + lane]);
        if (lane == 0) out[t] = s;
    }
}

// The SASS (captures/11_unrolled_sass.txt) has 17 LDG.E.128.CONSTANT, the query
// and all 16 keys, and the build (captures/01_kv_build.json) gives the kernel
// 40 registers instead of 24, because each key in flight occupies four
// registers until it is scored. How many keys does a warp really have in
// flight? `sass_textedit {function, dump_only: true, columns: ["bif"]}` adds a
// column to every row: a straight-line estimate of the global-load bytes a warp
// has in flight there. For kv_scores_ldg it reaches 1,024 bytes once, the query
// and the first key, and holds one 512-byte key per trip after that
// (captures/12_ldg_bif.txt). For the unrolled kernel it peaks at 2,048 bytes,
// four keys (captures/13_unrolled_bif.txt): ptxas issues the loads in groups
// and scores each group before it asks for more, because 40 registers do not
// hold sixteen keys. Two pairs at check, 32 chained launches a sample, hold
// the unrolled kernel's scores to the plain one's and to the bulk one's
// (outputs "pass" in both) and time it. Against the plain kernel it takes
// about 4.0 us to 6.0 us, FASTER by 32.7% (captures/14_unrolled_ldg_pair.json),
// and against the bulk kernel about 4.0 us to 3.7 us, SLOWER by 9.1%
// (captures/15_unrolled_bulk_pair.json). The bulk kernel was 38.5% faster
// than the plain one, so four times the bytes in flight bought about 85% of
// the engine's gain, which is Little's law again.
//
// So the engine's gift is not that it reaches the bytes faster than loads
// can. It is how it gets them in flight: 32 KB from four instructions, with
// no unrolling, and not one register held while they travel. Inside a big
// attention kernel, whose registers are full of accumulators and whose
// copies for the next pages must run while the warps compute on this one,
// that is the difference that counts.

// ============================================================================
// 4. A 3x3 filter whose halo is loaded with bounds checks
// ============================================================================
//
// Blurs, Sobel edge detectors, the 3x3 depthwise convolutions of mobile
// networks: each output pixel is a weighted sum of its 3x3 neighbourhood. A
// CTA that computes a 64 x 8 tile of outputs needs a 66 x 10 tile of input,
// its tile plus a 1-pixel halo it shares with its neighbours. At the image
// border part of the halo lies outside the image and must read as zero
// ("same" padding). halo_ldg loads the box the TMA version will load, 72 x
// 10 floats from (x - 4, y - 1) (section 5 says why those numbers), and
// tests every element against all four edges. 720 floats for 512 threads
// means each thread runs the fill loop once or twice.

extern "C" __global__ void __launch_bounds__(TW * TH)
halo_ldg(const float* __restrict__ img, const float* __restrict__ w, float* __restrict__ out, int W, int H) {
    __shared__ __align__(128) float tile[BH][BW];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int x0 = blockIdx.x * TW - 4, y0 = blockIdx.y * TH - 1;       // the box's corner: negative on the first tile
    for (int i = ty * TW + tx; i < BW * BH; i += TW * TH) {             // 720 floats, 512 threads
        const int gx = x0 + i % BW, gy = y0 + i / BW;
        tile[i / BW][i % BW] = (gx >= 0 && gx < W && gy >= 0 && gy < H) ? img[(size_t)gy * W + gx] : 0.f;
    }
    __syncthreads();
    out[(size_t)(y0 + 1 + ty) * W + (x0 + 4 + tx)] = filter3x3(w, tile, tx, ty);
}

// The SASS (captures/16_halo_ldg_sass.txt, 99 rows) shows the price of the
// edges: ISETP.GE.AND twice and ISETP.GT.AND twice, joined by a PLOP3.LUT, for
// the four edge tests, an IMAD.HI.U32 that divides the index by 72, and one
// predicated LDG.E.CONSTANT and one STS per trip of the fill loop. (The other
// nine LDG.E.CONSTANT read the filter's weights, and halo_tma has them too.)
// At check (1024 x 256, 512 CTAs) it takes about 2.3 us a launch in section
// 5's pair (captures/20_halo_check_pair.json). Its warps live a median of about
// 5,300 cycles, and the top wait is the STS waiting about 1,460 cycles for
// the image load in front of it (captures/17_halo_ldg_ktime.json).

// ============================================================================
// 5. The same halo by a TMA tensor load, zero-padded for free
// ============================================================================
//
// A tensor map (CUtensorMap) is a 128-byte descriptor of a tensor in global
// memory: its base address, sizes, row stride in bytes, element type, the
// box one copy moves, the swizzle, and what to put in out-of-bounds places.
// The host encodes it with cuTensorMapEncodeTiled and passes it as a
// `const __grid_constant__` parameter. In CUDA Explorer the plan states the
// geometry, and the KernelBox worker encodes the map against the buffer at
// launch (docs/LAUNCH_PLAN.md, section 1.7):
//
//   [buffers]
//   img = { dtype = "float32", fill = "randn", n = "W * H", seed = 5 }
//
//   [args]
//   img_map = { tensor_map = "img", dtype = "float32", global_dim = ["W", "H"],
//               global_strides = ["W * 4"], box_dim = [72, 10] }
//
// halo_tma has no pointer to the image, because only the TMA reads it, so
// the plan declares img in [buffers] and the map names it. A [buffers]
// entry is a buffer like any other, listed after the parameters, so
// halo_tma's buffers are w, out and img where halo_ldg's are img, w and out.
// bench_pair matches the buffers by name, not by position, so img meets img
// and out meets out, but img_map, the tensor map, is a parameter halo_ldg
// does not take, and the times below show what that costs the call. img's
// seed is stated, because a random fill at the default seed mixes in the
// buffer's position, which differs from halo_ldg's, and seed 5 gives the same
// bytes in both kernels.
//
// One thread names the box by its corner and issues
// cp.async.bulk.tensor.2d. The TMA walks the 10 rows, writes 72 x 10 floats
// (2880 bytes) to shared memory, and counts them on the mbarrier exactly as
// the bulk copy of section 2 does. Elements whose coordinates fall outside
// [0, W) x [0, H) are not read at all. They are written as zero, so the
// corner may be negative or past the edge, and the kernel has no boundary
// test anywhere.

// one thread asks the TMA for the box of img_map's tensor at corner (x, y)
__device__ __forceinline__ void tma_load_2d(unsigned dst, const CUtensorMap* map, int x, int y, unsigned bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(dst), "l"(map), "r"(x), "r"(y), "r"(bar) : "memory");
}

extern "C" __global__ void __launch_bounds__(TW * TH)
halo_tma(const __grid_constant__ CUtensorMap img_map, const float* __restrict__ w, float* __restrict__ out,
         int W, int H) {
    __shared__ __align__(128) float tile[BH][BW];
    __shared__ uint64_t bar;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int x0 = blockIdx.x * TW - 4, y0 = blockIdx.y * TH - 1;
    if (tx == 0 && ty == 0) {
        mbar_init(smem_u32(&bar), 1);
        fence_mbar_init();
        mbar_expect_tx(smem_u32(&bar), BW * BH * 4);                    // 2880 bytes will land
        tma_load_2d(smem_u32(&tile[0][0]), &img_map, x0, y0, smem_u32(&bar));
    }
    __syncthreads();                                                    // the barrier exists before anyone polls it
    mbar_wait(smem_u32(&bar), 0);
    out[(size_t)(y0 + 1 + ty) * W + (x0 + 4 + tx)] = filter3x3(w, tile, tx, ty);
}

// What the tools show
//
// The SASS (captures/18_halo_tma_sass.txt, 91 rows) has one UTMALDG.2D,
// inside the same ELECT and BRA.U.ANY loop as the bulk copy (one thread
// issues, so it turns once), and not one ISETP. ptxas added a
// FENCE.VIEW.ASYNC.S after the barrier's init by itself, and split the wait
// into a first TRYWAIT and a retry loop, so there are two.
//
// The tile needs 66 columns, x - 1 to x + 64, but the box is 72 wide. It starts
// at x - 4 so that its first column sits on a 16-byte boundary (the last
// paragraph of this section shows why), so it must cover 69 columns, and a row
// must be a whole number of 16-byte pieces, 4 floats each, which rounds 69 up
// to 72. The plan checks the row rule before anything runs: a step that saves
// the plan with box_dim [66, 10] is refused (captures/19_halo_tma_box66.json,
// plan_broken), because "the box's inner row is 66 x 4 = 264 bytes; a
// non-interleaved map needs a multiple of 16", and the previous plan stays
// active.
//
// Each halo pair holds the TMA kernel's out to the bounds-checked kernel's
// with outputs "same", which matches the buffers by name. At check every
// output is read back, and all 262,144 agree (outputs "pass",
// captures/20_halo_check_pair.json): the
// zeros the TMA wrote on all four borders are the zeros the bounds checks
// wrote. The big single run says the same of the whole image: it is held to
// halo_ldg's run on `out` with `same_as_outputs: ["out"]`, because the two
// kernels' parameters differ, and out is "identical" by its whole-buffer
// digest (captures/23_halo_tma_big.json).
//
// The times. Both halo pairs time the two kernels in one dispatch on one
// board, and neither makes a call. Their why_code is pair_work_differs: the
// work key that guards a call compares each parameter's type, size and fill by
// name, and img_map is a tensor map that halo_ldg does not take, so the key
// cannot see that the map describes the very image halo_ldg reads. The outputs
// agree, so this is a limit of the key, not of the kernels (a key that
// counted a map as its buffer would see it). The pairs still show both times. At
// check, 32 chained launches a sample, the bounds-checked kernel's median is
// about 2.33 us and the TMA kernel's 2.16 us, 7.5% apart, but the delta, the
// paired rounds' mean difference, is -2.3% inside a noise band of 10.4%, so at
// this size the pair cannot tell them apart
// (captures/20_halo_check_pair.json). The TMA kernel's warps live a median of
// about 5,500 cycles, a little longer than halo_ldg's 5,300, and 49% of that
// is the mbarrier wait for the tile (captures/21_halo_tma_ktime.json). One
// thread's request has to walk all 10 rows of the box before anyone may start,
// while halo_ldg's threads start on their own loads at once. At big (8192 x
// 8192, 256 MB each way), one launch a sample from a clean L2, the pair times
// the TMA kernel at about 406 us against 423 us, a delta of -3.7% against a
// noise band of 0.5% (captures/24_halo_big_pair.json), and the single runs
// with sol put the two at about 1271 and 1321 GB/s
// (captures/22_halo_ldg_big.json, 23_halo_tma_big.json). The TMA kernel wins
// there by about seven times the noise band, but the pair cannot call it.
//
// Why a few percent at most. Both kernels move the same bytes and do the same
// 9 FFMAs a pixel, so the same DRAM roof bounds them. What the TMA saves is
// issue work: per CTA the bounds-checked fill runs about 23 warp-trips of its
// loop (720 floats over 32 lanes), each with its index math, its edge tests
// and a 4-byte load, against one instruction from one thread. And while the
// TMA fetches, the CTA's warps issue nothing, so they leave the issue slots to
// other CTAs, which matters more in a kernel with more arithmetic per pixel.
// Neither reaches the 95% the KV gather reached (82% and 86% of 1541 GB/s
// here). The halo is one likely cost: each tile reads 72 x 10 floats for 64 x
// 8 outputs, 1.4 times the reads sol counts. But neighbouring tiles read the
// same halo rows and columns, so most of those extra reads probably hit in the
// L2, and they cost L2 traffic and requests rather than DRAM bytes. These
// captures do not show which cost holds both kernels back.
//
// The alignment rule. The obvious box starts one pixel left of the tile,
// at x - 1. The TMA faults on it, even with a box of 72. The last three
// steps rebuild this file with halo_tma's corner at x - 1
// (captures/25_halo_x1_build.json) and run it: the run is refused with
// REFUSED_RUN, CUDA_ERROR_ILLEGAL_INSTRUCTION
// (captures/26_halo_x1_run.json). Then they post the file back. On this GPU
// the box's first column must sit on a 16-byte boundary, negative or not,
// so the box starts 4 floats left of the tile, and 3 of its columns on
// each side go unused. The plan cannot check this, because the corner is
// computed at run time. The driver documentation of cuTensorMapEncodeTiled
// asks for a 16-byte aligned base address and strides, but says nothing
// about the corner, so this is a rule found by running it.

// ============================================================================
// 6. Try it
// ============================================================================
//
// - Halve the bulk kernel's footprint with CHUNK 2 (16 KB a CTA, twice the
//   CTAs). Expect the check shape to gain again, from more requests in
//   flight, and big to stay on the DRAM roof.
// - Overlap copy and compute in kv_scores_bulk: two mbarriers, one per half
//   of the chunk, and wait on the second only after scoring the first half.
//   Expect the mbarrier wait in the Warp Timeline to shrink at check, and big
//   hardly to move, because DRAM is the limit there.
// - Ask for NaN instead of zero: add oob_fill = "nan_request_zero_fma" to
//   img_map in halo_tma.toml. The big run's same_as against halo_ldg then
//   says "differ" on out, and the border outputs read NaN.
// - Taller halo tiles: TH 16, a block of 64 x 16 and a box of 72 x 18. The
//   tile then reads 1.27 times the floats it writes instead of 1.41. If the
//   halo's reads are what holds big back, expect it to move toward the roof.
// - Ask ref_compare for the halo call, and watch it make none. ref_set the
//   target, post this file with halo_ldg's body in place of halo_tma's
//   through project_build {files}, then ref_compare {function: "halo_tma",
//   shape: "big"}. Expect no call: the reference takes the tensor map img_map
//   and the posted function the pointer img, so the work keys differ again
//   (pair_work_differs). Post the file back afterwards.
// - Start the box at x - 8 instead of x - 4 (BW 80, a box of 80 x 10). It
//   is aligned, so it runs, and reads 11% more floats than the 72-wide box
//   (80 / 72 = 1.11).
