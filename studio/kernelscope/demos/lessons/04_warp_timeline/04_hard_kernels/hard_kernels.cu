// LESSON 04-04: Hard kernels to time: one at its register cap, and one that never finishes.
// GPU: RTX PRO 6000 (sm_120a). Plans: sgemm_8x8.toml, absmax_scale.toml,
// absmax_scale_coop.toml.
//
// The default capture (lesson 04-01) keeps its stamps in free registers and
// stores them at the warp's exit. Two kinds of kernel break both halves of
// that. A kernel that uses every register it is allowed has nowhere to keep
// the stamps, and a kernel that hangs never reaches its exit. ktime has a
// capture mode for each: "direct" stores each stamp the moment it is taken,
// and "hang" reads the stamps back while the kernel is still running.
//
// Sections:
//   1. A kernel at its register cap: capture_mode "direct". A register-
//      blocked SGEMM capped at 128 registers, where the default capture
//      needs two launches or leaves points out, and direct takes one.
//   2. Every trip of the k loop: direct's firing log. Sizing the log, what
//      happens when it overflows, and how to make every trip fit.
//   3. A kernel that never finishes: capture_mode "hang". A grid barrier
//      built from a counter, which hangs when the grid is larger than the
//      GPU holds at once, and where every warp stopped.
//   4. One warp's view of the hang: the CUDA trace's verdict and the values
//      that the spin compares.
//   5. The fix: a cooperative launch with grid.sync(), checked against the
//      first kernel's output.
//   6. Try it. Small edits, and what the tools should say about each one.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. To run the
// steps yourself, open the project "CUDA Explorer lessons" in CUDA Explorer and
// pick the target 04-04_hard_kernels, or run
// `python3 install.py --mcp URL --only 04-04 --check` from the lessons
// directory. Cycles move from run to run, so they are quoted as "about".

#include <cooperative_groups.h>
#include "common/lessons.cuh"

// ============================================================================
// 1. A kernel at its register cap: capture_mode "direct"
// ============================================================================
//
// The default capture reads the clock into a register at each point and
// stores every stamp once, at the exit, so that register must stay free from
// the point all the way to the exit. A kernel that uses all its registers has
// few such homes. The capture then splits its points over several
// instrumented launches ("shards"), or, in one launch (quick), leaves some
// points out. capture_mode "direct" stores each stamp the moment it is taken,
// from registers that are dead right there, so it needs one launch for every
// point.
//
// sgemm_8x8 multiplies two 1024 x 1024 matrices. Each block of 256 threads
// computes a 128 x 128 tile of C, and each thread keeps an 8 x 8 block of C
// in registers (64 accumulators) plus 8 + 8 operands per k step.
// `__launch_bounds__(256, 2)` asks for two blocks per SM, which caps the
// kernel at 128 registers, and ptxas uses all 128. The k loop runs 128 trips.
// In each, a thread stores 4 floats of A and 4 of B into shared memory and
// then does 64 FMAs per k step. store4 (common/lessons.cuh) writes C 16 bytes
// at a time.

#define BM 128   // block tile: 128 x 128 of C
#define BK 8     // k step

extern "C" __global__ void __launch_bounds__(256, 2)
sgemm_8x8(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int n) {
    __shared__ float4 As[BK][BM / 4];                   // A tile, k-major: As[k][m / 4]
    __shared__ float4 Bs[BK][BM / 4];                   // B tile: Bs[k][n / 4]
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;   // 16 x 16 threads, 8 x 8 each
    const float* a_blk = A + (size_t)blockIdx.y * BM * n;
    const float* b_blk = B + blockIdx.x * BM;
    float c[8][8] = {};
    for (int k0 = 0; k0 < n; k0 += BK) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {                   // 4 floats of A and 4 of B per thread
            const int i = threadIdx.x + r * 256;
            reinterpret_cast<float*>(As[i % BK])[i / BK] = a_blk[(size_t)(i / BK) * n + k0 + i % BK];
            reinterpret_cast<float*>(Bs[i / BM])[i % BM] = b_blk[(size_t)(k0 + i / BM) * n + i % BM];
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float4 a0 = As[k][ty * 2], a1 = As[k][ty * 2 + 1];
            const float4 b0 = Bs[k][tx * 2], b1 = Bs[k][tx * 2 + 1];
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) c[i][j] = fmaf(a[i], b[j], c[i][j]);
        }
        __syncthreads();
    }
    float* c_blk = C + ((size_t)blockIdx.y * BM + ty * 8) * n + blockIdx.x * BM + tx * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        store4(c_blk + (size_t)i * n, make_float4(c[i][0], c[i][1], c[i][2], c[i][3]));
        store4(c_blk + (size_t)i * n + 4, make_float4(c[i][4], c[i][5], c[i][6], c[i][7]));
    }
}

// Before any build
//
// `ktime {check: true, function: "sgemm_8x8"}` (captures/01_sgemm_check_detailed.json)
// reports regcount 128, and free_to_exit is R 0 and UR 51: no R register
// stays free from the entry to the exit, although uniform registers do. 38
// of the wait sites have no free R at all. There is "no blocker found", but
// the 46 points need 2 measurement launches. With `quick: true`, which means
// one launch, 27 of the 46 are planned, and omitted_reasons says {"no room in
// quick mode": 19} (captures/02_sgemm_check_quick.json).
//
// The default capture, in one launch
//
// `ktime {function: "sgemm_8x8", quick: true, summary_only: true}`
// (captures/03_sgemm_quick.json) runs and says what it missed: "unmeasured:
// 16 of 41 selected wait points got no measurement (no room in quick mode);
// the largest unmeasured regions: rows #514-#717 (0x2010-0x2cc0, 8 wait
// points); ...". Its fix names marks, points.kinds or points.sections, which
// would narrow the capture to what fits.
//
// Direct
//
// `ktime {function: "sgemm_8x8", capture_mode: "direct", summary_only: true}`
// (captures/04_sgemm_direct.json) reports "46 of 46 points fired; 41 of 41
// wait points measured" in one launch. A caveat says how: "capture_mode
// 'direct': 86 store site(s); the record address is in the UR pair
// UR18:UR19 set at entry; 8 copy pair(s), 0 rebuild(s); ...".
//
// Each store needs the record's address in an even pair of R registers. The
// entry leaves the address in a uniform pair, and a point copies it into an
// R pair that is dead at that point (a "copy"). If no uniform pair were free,
// a point would rebuild the address from the thread and block index (a
// "rebuild"). The cost is an overhead of about x1.17, and only the exposed
// wait is measured, because "capture_mode 'direct' measures the exposed wait
// ...: no producer stamps" (lesson 04-01 explains exposed and total). Each
// loop point still keeps one word, rewritten every trip, so the reply warns
// that "98.6% of warp life is in loop iterations this capture did not
// record". Section 2 records them.
//
// Direct capture builds for the newer arches, not for the L4 (sm_89). In the
// web UI, direct is an MCP and API capture_mode that the mode bar does not
// offer, and its run draws in the Warp Timeline tab like a detailed one.

// ============================================================================
// 2. Every trip of the k loop: direct's firing log
// ============================================================================
//
// Under direct, `loops: "immediate"` gives each warp a log of K entries,
// shared by every loop point. A wait takes two entries per firing, one for
// its pre stamp and one for its post. K is the largest power of two, at most
// 4096, whose logs fit the read-back budget beside the record. This section
// reads section 1's sgemm_8x8 again, so it has no new kernel.
//
// Sizing the log
//
//     ktime {check: true, function: "sgemm_8x8", capture_mode: "direct",
//            loops: "immediate", warps: {cta_ranges: [[0, 7]]}}
//
// The check (captures/05_sgemm_check_log.json) gives log_k all_warps 512 for
// the whole grid, and requested_warps 4096 for the 64 warps of CTAs 0 to 7.
// Fewer warps leave more of the budget for each one's log.
//
// The whole grid overflows
//
// The same capture over the whole grid (captures/06_sgemm_immediate.json)
// warns that "the firing log overflowed on 512 of 512 warps at K=512 (up to
// 6272 firings a warp); K is at most 4096, so no setting keeps them all:
// warps: {"cta_ranges": [[0, 14]]} ... keeps 4096 of them in the same
// budget". The default `log_overflow`, "ring", keeps the last K entries. A
// log store per firing costs more, about x1.6 here.
//
// Fewer warps, and the first firings
//
//     ktime {..., loops: "immediate", log_overflow: "cap",
//            warps: {cta_ranges: [[0, 7]]}}
//
// This records 64 warps with K = 4096 (captures/07_sgemm_cap.json). "cap"
// keeps the first K - 1 entries and the latest one, "so up to 2176 firings
// per warp were dropped". In SQL (stamps whose mark is 'log', for warp 0),
// the STS at 0x970 and the BAR.SYNC at 0x9f0 kept 84 trips each, iter 0 to
// 83 (captures/08_sgemm_cap_sql.txt). Two points got no room at all: "0xee0
// (the register budget did not reach it), 0x1760 (...)".
//
// Only what you need, every trip
//
//     ktime {..., loops: "immediate", warps: {cta_ranges: [[0, 7]]},
//            points: {classes: ["global-load"]}}
//
// Keeping only the waits on global loads leaves 6 wait points, all in the
// loop (captures/09_sgemm_loads.json). 6 points times 128 trips times 2
// entries make 1536, which fits K = 4096, so nothing overflows, and the
// overhead falls back to about x1.04. Warp 0 kept 128 firings of each
// point, iter 0 to 127 (captures/10_sgemm_loads_sql.txt).
//
// The wait at 0x970 is `STS [R7], R84`, the A tile's store, waiting for its
// LDG. Its median over the 64 warps, per group of 16 trips, is about 480 to
// 525 cy in every group from the first to the last, as
// captures/11_sgemm_loads_trips.txt shows. The kernel loads a tile and waits
// for it in the same trip, with no prefetch. Prefetching the next tile into
// registers is the classic fix, and it costs registers that this kernel
// does not have.
//
// Which warps a direct capture takes
//
// `warps` takes `cta_ranges` (linear CTA ids) or `warp_ranges`, up to 4
// inclusive ranges each, or one `ctas` range. The other warps run the
// compiler's own code (the check's record_bytes says "dual copy"), so the
// overhead with and without a filter can differ. A counted filter refuses
// (captures/12_sgemm_max_warps.json): "warps.max_warps hands out slots at the
// exit block (an atomic), and a direct store happens before any warp gets
// there. Fix: drop 'warps', or capture_mode 'detailed'". `log_overflow` is
// "ring" (the default, the last K entries) or "cap" (the first K - 1 and the
// latest), and it applies only here (lesson 04-03).

// ============================================================================
// 3. A kernel that never finishes: capture_mode "hang"
// ============================================================================
//
// "My kernel never returns: which warps are stuck, where, and are they
// waiting or spinning?" A capture that stores at the exit gets nothing from a
// kernel that never reaches it. capture_mode "hang" stores every stamp the
// moment it is taken, and KernelBox reads the buffer while the kernel still
// runs, a few times 0.25 s apart, and then kills the kernel at the watchdog.
// Stamps that keep changing between the reads belong to warps that move,
// which is a livelock (a spin). Stamps that stay the same belong to warps
// that wait, which is a deadlock.
//
// absmax_scale scales a vector by its largest |x|. Each block reduces its
// 1024 values to a block max (block_max, from common/lessons.cuh) and writes
// it to partial[]. Then the blocks meet at a hand-written grid barrier:
// thread 0 adds one to a counter in global memory and spins until the
// counter reaches gridDim.x, while the rest of the block waits at the
// __syncthreads. Afterwards every block reads all the maxima and scales its
// part. The barrier is right only if every block runs at the same time. A
// 1024-thread block takes a whole SM here, and the GPU has 188 SMs (section
// 5's plan launches grid "num_sms", which is 188). With 32 blocks the kernel
// works. With 256, 68 blocks never start, and the 188 that did wait for them
// forever.

extern "C" __global__ void absmax_scale(const float* __restrict__ x, float* __restrict__ partial,
                                        unsigned int* __restrict__ arrived, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;   // one element per thread
    const float v = i < n ? x[i] : 0.0f;
    const float m = block_max(fabsf(v));
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = m;
        __threadfence();
        atomicAdd(arrived, 1u);
        while (atomicAdd(arrived, 0u) < gridDim.x) { }    // BUG: waits for blocks that may never start
    }
    __syncthreads();
    float g = 0.0f;
    for (int b = threadIdx.x; b < gridDim.x; b += blockDim.x) g = fmaxf(g, __ldcg(&partial[b]));
    g = block_max(g);
    if (i < n) y[i] = v / g;
}

// It works when it fits
//
// The plan has two shapes. `run {function: "absmax_scale", shape: "fits",
// remember: false}` launches 32 blocks of 1024 threads, and the verdict is
// "ran" with arrived = [32] (captures/13_hang_fits.json). `remember: false`
// keeps this shape from becoming the stored launch, so that a later ktime
// without `shape` does not run it. The plan's `timeout = 2` is the watchdog,
// in seconds, for the shape that hangs.
//
// The hang capture
//
//     ktime {function: "absmax_scale", capture_mode: "hang", shape: "full",
//            readback_bytes: 16777216, points: {skip: ["0x3d0"]}}
//
// The headline (captures/14_hang_capture.json):
//
//     DEADLOCK+LIVELOCK: 5828 warps stuck in bar at 0x450; 107 warps
//     spinning at sb_wait at 0x410; ... (2176 never started)
//
// and the coverage: "2176 never entered before the watchdog; 6016 reached no
// exit stamp". Check it against the grid. 188 blocks of 32 warps make 6016
// warps that started, and 68 blocks of 32 make 2176 that did not. In every
// started block, warps 1 to 31 (188 x 31 = 5828) sit in the BAR.SYNC at
// 0x450, which is the __syncthreads, and warp 0 spins in the counter loop.
//
// The call needs two options. `readback_bytes` is raised because every warp
// of the grid gets a record, which is more than the default 8 MiB read-back
// budget holds. `points.skip` leaves out the stamp right after the ATOMG at
// 0x3d0, because on the build these captures came from, that stamp failed
// the scheduler check. Without the skip you may meet that refusal, which
// names the row instead of shipping a wrong capture, and the skip is its fix.
//
// The groups
//
// The report's hang section (captures/15_hang_report.txt) reads "## hang:
// DEADLOCK+LIVELOCK (outcome hang, the watchdog stopped it after 2.0 s);
// warps: progressing 188, stuck 5828, never_started 2176", followed by one
// line per group. The 188 spinning warps are caught at three rows of the
// loop. 154 are at 0x410, the compare with gridDim.x, and 22 are at 0x400,
// the ATOMG.E.OR that reads the counter, because atomicAdd(arrived, 0u)
// compiles to an OR with zero. The other 12 are at 0x3f0, the loop's YIELD.
//
//     ktime_query {run_id, sql: "SELECT g.*, (SELECT value FROM meta
//                  WHERE key = 'hang_verdict') AS verdict FROM hang_groups g"}
//
// gives one row per group (captures/16_hang_groups.txt): its state (stuck or
// progressing), point, pc, kind and text, in_wait (1 when the warp is inside
// the wait), warps, and the lanes launched and left. A row can hold two
// groups, one inside its wait and one past it, which is why the headline
// names 0x410 twice, once for the 107 warps inside the wait and once for 47.
// lanes_left is 0 everywhere, which means no lane reached an EXIT.
//
// The options that matter here are `timeout` (the plan's or the request's
// watchdog, in seconds), `readback_bytes`, and `points` (kinds, classes and
// skip) for fewer stamps per warp and a smaller record. A warp filter is
// refused, because every warp records. A warp whose stamps keep moving
// reads as progressing (a livelock), so a kernel that is only slow looks the
// same, and a longer timeout tells the two apart. Hang mode adds registers
// and allows lower occupancy for them, so a hang that depends on residency
// could look different under it. Here one 1024-thread block per SM stayed
// one. On the L4 (sm_89) a hang capture refuses by name (ktime_arch, reason
// hidden_descriptor). Each leaving lane ORs
// itself into its exit's lanes word with a reduction, and on sm_89 no
// reduction form names the memory descriptor that every global op there
// reads, so use a newer GPU for this capture.
//
// In the web UI, "Hang" on the Warp Timeline tab's mode bar is this capture.
// Each warp's row names the wait it is in, and clicking a card row pins that
// point in the SASS pane.

// ============================================================================
// 4. One warp's view of the hang: the CUDA trace
// ============================================================================
//
// ktime saw the whole grid: who waits, who spins and who never started. The
// CUDA trace (lesson 03-01) records every sub-expression of every line, per
// thread, for one warp, so it can show what the spin compares. It has a
// watchdog of its own and gives a hang verdict from the threads' last
// records. This section traces section 3's absmax_scale on the same launch.
//
// The trace
//
// `trace {function: "absmax_scale", shape: "full"}` records warp 0 of the
// grid (warp {selected: 0, total: 8192}) until its watchdog, timeout_s
// 10.0, fires, and its buffer overflows (overflow true). It reports deadlock
// true and hang.verdict "livelock" (captures/17_hang_trace.json). The two do
// not disagree. `deadlock` only says that the kernel did not finish before
// the watchdog, and `verdict` says which kind of hang it was, here a spin,
// because thread 0 keeps running its loop. Threads 1 to 31 last recorded the
// `threadIdx.x == 0` test, because they went on to the __syncthreads, which
// records no value. Thread 0 last recorded the loop test
// `atomicAdd(arrived, 0u) < gridDim.x`.
//
// The spin's values
//
// `trace_get {id, lines, lanes: "0", limit: 8}` on the lines from
// `partial[blockIdx.x] = m;` to the while loop, for lane 0
// (captures/18_hang_trace_spin.txt), shows partial[0] being written and then
// the loop test, trip after trip: gridDim.x = 256, and `atomicAdd(arrived,
// 0u) < gridDim.x` = True. The step names the lines by number, so if you add
// lines above this kernel, change its `lines` too.
//
// `trace_explain {id}` puts it in words (captures/19_hang_explain.json):
//
//     LIVELOCK - active spin (device iteration cap hit, 256+ iterations
//     captured); the loop condition at line ... `atomicAdd(arrived, 0u) <
//     gridDim.x` never became false, so the loop never exits
//
// In the web UI, the CUDA trace tab (the waveform) shows the trace with its
// deadlock or livelock badge.

// ============================================================================
// 5. The fix: a cooperative launch with grid.sync()
// ============================================================================
//
// absmax_scale_coop computes the same maxima, but
// `cooperative_groups::this_grid().sync()` replaces the counter, and
// grid-stride loops let any grid cover the data. Its plan asks for
// `cooperative = true`. The driver starts a cooperative launch only when
// every block can be resident at once, and refuses it otherwise, so the
// kernel never hangs on residency. Its plan launches one 1024-thread block
// per SM (grid "num_sms"). Both plans fill the same inputs under the same
// names, so the two kernels' outputs can be compared.

extern "C" __global__ void absmax_scale_coop(const float* __restrict__ x, float* __restrict__ partial,
                                             unsigned int* __restrict__ arrived, float* __restrict__ y, int n) {
    float m = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) m = fmaxf(m, fabsf(x[i]));
    m = block_max(m);
    if (threadIdx.x == 0) partial[blockIdx.x] = m;
    cooperative_groups::this_grid().sync();                // every block is resident: the launch says so
    float g = 0.0f;
    for (int b = threadIdx.x; b < gridDim.x; b += blockDim.x) g = fmaxf(g, __ldcg(&partial[b]));
    g = block_max(g);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) y[i] = x[i] / g;
}

// It finishes
//
// `run {function: "absmax_scale_coop", shape: "full", remember: false}`
// launches 188 blocks of 1024 threads, and the verdict is "ran"
// (captures/20_coop_run.json).
//
// It gives the same answer
//
// On the small input, where the first kernel finishes too, the steps run
//
//     run {function: "absmax_scale_coop", shape: "fits", remember: false,
//          same_as: <section 3's fits run_id>, same_as_outputs: ["y"]}
//
// and the verdict is "pass": the cooperative kernel's y has the same digest
// as absmax_scale's (captures/21_coop_same.json). same_as_outputs limits the
// comparison to y, because the two kernels use arrived differently, and its
// digest does differ between the two runs. partial[] happens to have the
// same digest on this input, but nothing promises that.
//
// It never hangs
//
// Under capture_mode "hang" the cooperative kernel finishes, and the
// capture says so: "hang capture: the kernel finished - 6016 warps exited"
// (captures/22_coop_hang.json), which is 188 blocks of 32 warps.

// ============================================================================
// 6. Try it
// ============================================================================
//
// - In sgemm_8x8, prefetch the next tile's A and B into registers before the
//   first __syncthreads. ptxas must find 8 more registers under the cap, or
//   spill, and section 1's free registers and section 2's wait at 0x970
//   move.
// - Drop the warps filter from section 2's global-load capture. 512 warps
//   share the budget, K falls to 512, and the log overflows again.
// - Use log_overflow "ring" in section 2's cap capture. The kept trips
//   should be the last 84 or so instead of the first.
// - Add a shape with blocks = 188 to absmax_scale.toml. Every block is
//   resident, the counter reaches 188, and the kernel finishes. With 189 the
//   hang capture says "(32 never started)" and gives the same verdict.
// - Use blocks of 512 threads. Two or three fit an SM, so the number of
//   blocks that hang absmax_scale changes, and the hang capture counts them.
// - Remove `cooperative = true` from absmax_scale_coop.toml. grid.sync()
//   needs a cooperative launch, so the run should fail and say so.
