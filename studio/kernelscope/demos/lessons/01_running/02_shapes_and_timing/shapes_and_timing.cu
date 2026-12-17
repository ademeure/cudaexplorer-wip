// LESSON 01-02: One plan at many sizes, then is it faster: shapes, sweeps, bench and the ledger.
// GPU: L4 (sm_89). Plans: vec_rms.toml, row_sum.toml, row_sum_shfl.toml.
//
// Lesson 01-01 ran a kernel at one size and judged its answer. This lesson
// asks the two questions that come next. Is the kernel right at every size
// that matters, from the edge cases to the size that is timed? And is a new
// version faster, by more than the noise, and still right? One plan can
// name many sizes and run them all in one GPU dispatch. Then `run {bench}`
// times a kernel, `sol` says how close it gets to the GPU's memory
// bandwidth, the bench ledger keeps every timing, `bench_pair` times two
// kernels against each other in one dispatch, and `ref_compare` does the same
// for two versions of one function.
//
// Sections:
//   1. One plan, many sizes. A vector RMS whose answer is the same at any
//      size, with named sizes ([shapes]) that any verb can run.
//   2. Every size in one dispatch. [sweep] generates more sizes and `sweep`
//      runs them all, which shows two regimes a one-size benchmark hides.
//   3. Is it faster? A row sum timed with bench, measured against the DRAM
//      roof with sol, and a faster candidate checked against its bytes.
//   4. Faster by more than the noise. The ledger judges two stored timings,
//      bench_pair times the two kernels in one dispatch, and ref_compare
//      times the old and the new version of one kernel the same way.
//   5. Try it. Small edits, and what the tools should say about each one.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. To run the
// steps yourself, open the project "CUDA Explorer lessons" in CUDA Explorer and
// pick the target 01-02_shapes_and_timing, or run
// `python3 install.py --mcp URL --only 01-02 --check` from the lessons
// directory. Times move a little from run to run, so they are quoted as
// "about".

#include "common/lessons.cuh"

// ============================================================================
// 1. One plan, many sizes
// ============================================================================
//
// vec_rms computes the root mean square of a vector, sqrt(mean(x^2)), which
// a gradient clipper or an activation monitor reads every step, at sizes from
// a bias vector to a whole flattened weight. Each block sums the squares of
// its share (block_sum, from common/lessons.cuh) and writes one partial. The
// last block to finish adds the partials. It knows it is last from an atomic
// counter, which wraps back to 0 so the next launch starts clean.
//
// The plan sets every x to 2.0, so the RMS is 2.0 at any n, and one
// [expected] value judges every size. A block that skipped its tail, or
// counted an element twice, would fail.

extern "C" __global__ void __launch_bounds__(256)
vec_rms(const float* __restrict__ x, float* __restrict__ partial, unsigned* __restrict__ done,
        float* __restrict__ rms, int n) {
    __shared__ bool last;
    float acc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        acc = fmaf(x[i], x[i], acc);
    acc = block_sum(acc);                                         // common/lessons.cuh
    if (threadIdx.x == 0) {
        partial[blockIdx.x] = acc;
        __threadfence();                                          // publish before counting
        last = atomicInc(done, gridDim.x - 1) == gridDim.x - 1;   // wraps to 0 for the next launch
    }
    __syncthreads();
    if (last) {                                                   // the last block adds the partials
        float t = 0.0f;
        for (int b = threadIdx.x; b < gridDim.x; b += blockDim.x) t += partial[b];
        t = block_sum(t);
        if (threadIdx.x == 0) rms[0] = sqrtf(t / n);
    }
}

// The points of one plan
//
// vec_rms.toml has [shapes.check] (n = 1000, one partial block, where the
// edge cases live) and [shapes.big] (n = 2^26, 256 MB of x, the size that is
// timed). Each [shapes.<name>] table is a point. It overlays [dims], and
// counts, grid, fills and expected values follow it. default_shape = "check"
// is what a verb runs when you name no shape. [dims] n = 1048576 is only the
// base the shapes overlay.
//
// `plan {name, function: "vec_rms"}` evaluates the plan at its default point
// (captures/01_shapes_points.json). shape_name is "check", dims are
// {n: 1000}, and x has 1000 elements. `shapes` lists every point the plan
// has, the two it declares and twelve more that its [sweep] generates
// (section 2).
//
// Run one point, on any verb
//
// `run {name, function: "vec_rms"}` names no shape, so it runs check
// (captures/02_shapes_run_default.json). launch_plan says {name: "main",
// shape: "check"}, the grid is one block of 256 threads, rms comes back as
// [2.0], and the run passes.
//
// `run {..., shape: "big", bench: true}` runs the other point
// (captures/03_shapes_run_big.json). grid = "min(ceil_div(n, 1024), 1024)"
// is 1024 here and was 1 at check, x has 67108864 elements, rms is still
// [2.0], and the run passes. `bench: true` also times it, at a median of
// about 1040 us. Section 3 explains the timing.
//
// Every GPU verb takes `shape`, ref_compare too. `ktime {name, function:
// "vec_rms", shape: "big", quick: true, summary_only: true}` puts the Warp
// Timeline (part 04) on the same launch (captures/04_shapes_ktime_big.json),
// with launch_plan shape "big", grid [1024, 1, 1], and all 8192 warps
// captured. Its top wait is the FFMA that squares each x, waiting a median of
// about 2090 cycles on the load of x, because at this size it waits on memory.
//
// A shape the plan does not have is refused before anything is built or run
// (captures/05_shapes_no_such_shape.json). The code is shape_not_found, and
// the reply lists the fourteen shapes the plan does have.

// ============================================================================
// 2. Every size in one dispatch
// ============================================================================
//
// Two declared shapes are not many. [sweep] in vec_rms.toml generates more:
//
//   product = { n = [1024, 4096, ..., 67108864] }   one point per value,
//                                                   named n<value>
//   draw = { seed = "lesson", n = { range = [1000, 50000000], count = 3 } }
//                                                   three odd sizes, drawn
//                                                   the same at every save
//   points = []                                     no declared shape: only
//                                                   the generated points
//
// That makes twelve points, which `resolved.sweep.points` lists in
// captures/01_shapes_points.json: n1024 to n67108864, then d0-n11765675,
// d1-n47583771 and d2-n7935503. The drawn sizes are held out of the
// product's pattern on purpose, so a bug that only shows at an odd size has
// three chances to show. This section adds no kernel, because the point is
// to run section 1's vec_rms at all of these sizes.
//
// `sweep {name, function: "vec_rms", bench: true, limit: 6}` runs every point
// in one GPU dispatch, each with its verdict and its time
// (captures/06_sweep_all.json). aggregate says {state: "pass", points: 12,
// pass: 12} and dispatches is 1. Each row is a point, with its dims, its
// launch, its state (pass, fail, unverified, refused or error) and time_us.
// `limit` kept six rows in the reply (brief.rows_cut 6). The sweep is
// stored, so `sweep_get {name, sweep_id, offset: 6, limit: 8}` pages the rest
// back with no GPU (captures/07_sweep_page.json).
//
// What the times say (time_us from the two captures, GB/s = 4 n / time):
//
//   n           x          time             GB/s
//   1024        4 KB       about 6 us
//   65536       256 KB     about 6 us
//   262144      1 MB       about 9 us       about 114
//   1048576     4 MB       about 22 us      about 195
//   4194304     16 MB      about 69 us      about 245
//   16777216    64 MB      about 261 us     about 257
//   67108864    256 MB     about 1040 us    about 257
//   7935503     32 MB      about 126 us     about 252   (a drawn size)
//
// Up to 256 KB every size costs the same, about 6 us. That is the launch and
// the reduction's own latency, not the bytes, so reading faster would change
// nothing there, and the kernel is launch-bound. From 16 MB up the time grows
// in step with n, at about 257 GB/s, and the drawn sizes land on the same
// line, so the kernel is bandwidth-bound. Between the two, the GPU is not
// yet full. A benchmark at one size would have shown you one regime and
// hidden the other.
//
// A sweep over its own limit is refused when you save it. vec_rms.toml
// saved with max_points = 8 answers "[sweep] has 12 points, over max_points
// = 8: nothing is evaluated or run" (captures/08_sweep_too_many_points.json),
// code plan_broken, and the old plan stays. Two more things to know. A
// literal [expected] list has one length, so an output whose length follows
// n needs a per-shape [shapes.<name>.expected] (lesson 01-04 uses one), or
// its points stay "unverified". And `sweep {compare: true}` adds each point's
// run on a reference build and a geomean `score`. Without it the reply says
// "no compare: a sweep scores only with compare: true".

// ============================================================================
// 3. Is it faster?
// ============================================================================
//
// A row sum, one block of 1024 threads per row of 1024 floats, is the
// reduction inside LayerNorm, softmax and every mean. row_sum is today's
// kernel. After each thread adds its share, the block adds the 1024 partials
// in a shared-memory tree, with a barrier at each of its ten levels.
// row_sum_shfl is a candidate written beside it. Each warp first adds its 32
// values with shuffles, which move values between the registers of a warp's
// lanes and need no barrier, so the block needs one barrier, for the 32 warp
// sums.
//
// Both plans fill x with integers from -100 to 100 stored as floats. Every
// partial sum is then exact, so both kernels give the same bits in any order
// of adds, and `same_as` (lesson 01-03) can check every timed run. A time of
// a wrong answer is worth nothing.

// A is today's kernel. Each thread adds its share of the row, then the block
// adds the 1024 partials in a shared-memory tree, with a barrier per level.
extern "C" __global__ void __launch_bounds__(1024)
row_sum(const float* __restrict__ x, float* __restrict__ y, int cols) {
    __shared__ float s[1024];
    const float* row = x + (size_t)blockIdx.x * cols;     // one block per row
    float v = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) v += row[c];
    s[threadIdx.x] = v;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {         // the tree: halve, add, barrier
        if (threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) y[blockIdx.x] = s[0];
}

// B is the candidate. Each warp adds its 32 values with shuffles first, so
// the block needs one barrier, before warp 0 adds the 32 warp sums.
extern "C" __global__ void __launch_bounds__(1024)
row_sum_shfl(const float* __restrict__ x, float* __restrict__ y, int cols) {
    __shared__ float s[32];
    const float* row = x + (size_t)blockIdx.x * cols;     // one block per row
    float v = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) v += row[c];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);  // warp: 5 shuffles
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;                        // a partial per warp
    __syncthreads();                                                             // the one barrier
    if (threadIdx.x < 32) {                                                      // warp 0 adds them
        v = threadIdx.x < blockDim.x / 32 ? s[threadIdx.x] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (threadIdx.x == 0) y[blockIdx.x] = v;
    }
}

// The reference bytes
//
// The plans have no `bench` key, so a plain run is not timed. The first
// step, `run {name, function: "row_sum"}`, is such a run
// (captures/09_bench_first.json), with outcome.state "ran" and a digest of
// x and of y. Its run id is what every timed run below is held to with
// same_as.
//
// A timed run, and its share of the roof
//
// `run {name, function: "row_sum", bench: true, sol: {bytes: 67174400},
// same_as: <the first run>}` times A and checks it
// (captures/10_bench_tree.json). The verdict is "pass", the median about
// 568 us, the spread (cv) about 0.4 %, over 83 timed launches.
//
// The median is over `iters` launches timed with GPU events, and cv is
// their spread. `sol` ("speed of light") takes the bytes the kernel must
// move, 64 MB of x and 64 KB of y, and says what share of the GPU's catalog
// DRAM bandwidth they reach. timing.sol says achieved about 118 GB/s against
// a spec of 300 GB/s, so sol_pct is about 39 and the bound is "memory". A
// memory-bound kernel at 39 % of its roof is waiting on something other than
// memory.
//
// Bench takes options (captures/11_bench_tree_warm.json):
// `bench: {benchtime: 0.2, warmup: 10, l2_start: "warm"}`. benchtime is the
// seconds of timed launches and warmup the untimed launches before them.
// l2_start "full-clean", the default, starts each timed launch with the
// inputs in DRAM, and "warm" runs the kernel once, untimed, before each. The
// L4's L2 cache is 48 MB, which 64 MB of x does not fit, so the time does not
// move. `vs_previous` compares this run with the last correct timed run of
// the same function, with the same timing mode and L2 policy on the same
// board. It finds the run before and says call "PARITY", with delta_pct
// 0.0, because the two medians came out equal.
//
// The candidate, checked and timed
//
// `run {name, function: "row_sum_shfl", bench: true, sol: {...}, same_as:
// <the first run>}` holds B to A's bytes and times it
// (captures/12_bench_shfl.json). same_as says "identical", so B's sums are
// A's bits, and the time is about 268 us, at about 250 GB/s or 83 % of the
// roof. Now DRAM is the limit, so what A waited on was its ten barriers, not
// the bytes.
//
// Why barriers cost bytes here comes down to how many blocks an SM holds. A
// block of 1024 threads is 32 warps, and an L4 SM holds at most 48 warps, so
// one block fits per SM (lesson 04-02 owns this). Each thread loads its one
// float first and then joins the tree, so while a block climbs its ten
// levels, no other block on that SM has a load in flight, and the SM's
// share of DRAM sits idle. B's tail is five shuffles, one barrier and five
// more shuffles, so the next block starts loading much sooner.

// ============================================================================
// 4. Faster by more than the noise
// ============================================================================
//
// Section 3 gave two medians. Whether the difference is real depends on the
// noise, and on whether the two runs were alike enough to compare. This
// section adds no kernel. It judges section 3's kernels three ways, from the
// cheap one to the careful ones.
//
// Two stored timings, judged
//
// The bench ledger keeps every timed run. `bench_ledger {name, vs: [<A's timed
// run>, <B's timed run>]}` reads their stored medians, with no GPU work
// (captures/13_ledger_vs.json). It says row_sum about 568 us, row_sum_shfl
// about 268 us, call "FASTER", delta_pct about -52.8 and noise_pct 2.0. The
// call is FASTER or SLOWER only past the
// noise, which is three standard errors of the two medians and never under
// 2 %. It makes no call (call: null, and why) when the runs had other
// boards, L2 policies or timing modes, or a wrong result. Two runs are two
// GPU dispatches, and on a cloud GPU two dispatches can land on two boards
// of one model, which differ by a few percent. Then vs says "the runs were
// on different GPUs" and makes no call.
//
// Two kernels, one dispatch
//
// `bench_pair` times two kernels against each other in ONE dispatch, so both
// run on one board by construction. `bench_pair {name, a: {function:
// "row_sum"}, b: {function: "row_sum_shfl"}, outputs: "same", bench: true}`
// (captures/14_ledger_pair.json) sends A and B and their timed copies as one
// batch in 4 ABBA rounds (A B, B A, A B, B A), so a slow drift of clock or
// temperature hits both alike. `outputs: "same"` holds B's y to A's y in the
// same dispatch, on the same input bytes, within row_sum.toml's atol 1e-3 and
// rtol 1e-4 (same_as above compared exact digests instead), and a pair makes
// no call on outputs nobody checked. Its one-line answer is:
//
//     b row_sum_shfl FASTER -52.9 % (noise 1.3 %; 574.46 -> 271.36 us)
//     vs a row_sum, one dispatch on L4 [<board>], 4 ABBA rounds;
//     outputs PASS
//
// The call and the delta agree with the ledger's (-52.8 %), now from one
// board by construction. The noise here, 1.3 %, is measured from the
// rounds, the mean of the per-round differences against their spread,
// rather than floored at 2 %, so on a quiet board a pair can call a change
// that the ledger cannot.
//
// One function, two versions, one dispatch
//
// bench_pair times two different kernels. `ref_compare` times two versions
// of one function: the pinned reference against the current version, as one
// bench_pair whose side a is the pinned version and side b the build on
// screen. So it pairs row_sum with row_sum, and B's change has to become a
// new version of row_sum first:
//
// 1. `ref_set {name, version: "current"}` pins today's build as the
//    reference (captures/15_ledger_pin.json, differs false).
// 2. `project_build {id, target, files: {<this file, with row_sum's tree
//    replaced by B's reduction>}}` builds the edited file as the target's
//    next version (captures/16_ledger_adopt.json). write_back.wrote names
//    this file, and the build rows show both kernels at 13 registers.
//    row_sum still declares its 4096-byte array, where B needs 128 bytes.
// 3. `ref_compare {name, function: "row_sum"}` runs both versions
//    (captures/17_ledger_ref_compare.json). perf.path says "bench_pair",
//    the way it timed them.
//
// ref_compare's one-line answer is:
//
//     outputs (current vs ref) PASS (1 buffer) . perf FASTER -53.0 %
//     (noise 0.62 %; 573.18 -> 269.82 us) . SASS differs: ~40 +17 -1
//     (68 renamed-only) . values: no cross-side series
//
// Its outputs part is the adopted version's y compared with the pinned
// version's in the same dispatch, within the plan's tolerance. row_sum.toml
// has no [expected], so that comparison is the only check: outputs.sides says
// each version by itself only "ran". Its perf part is the pair's call over 4
// ABBA rounds, the pinned version at about 573 us and the adopted one at about
// 270 us, with a noise of 0.62 %. Its SASS part, which needs no GPU, counts 40
// changed rows, 17 added and 1 removed, plus 68 rows whose only change is a
// register name. The reference is held to today's plan too: had the pinned
// version failed the plan's [expected], the reply would name the buffer, how
// many elements and the worst error, and make no call.
//
// The ledger's own page
//
// `bench_ledger {name, function: "row_sum", limit: 4}` is the ledger as text
// (captures/18_ledger_text.txt). First comes one summary line per board and
// function, with the original (the oldest unpatched row) and the fastest.
// Then comes one tab-separated row per timed run, oldest first; `limit: 4`
// shows the newest four of row_sum's five ("the newest 4 of 5 rows"). The
// first is section 3's warm timed run of A, role "-", side "original", about
// 568 us. After it come pair rows, whose role is "pair a" or "pair b":
// row_sum's row of the bench_pair above (pair a, about 574 us; its pair b row
// is row_sum_shfl's, which the function filter leaves out), then
// ref_compare's two rows, which share one run id: the pinned version as pair
// a (about 573 us) and the adopted version as pair b (about 270 us). The
// three pair rows read side "original(ran)". "original" means a build with
// no SASS patch, and "(ran)" is the side's own outcome: the plan has no
// [expected], so neither side was checked by itself, and the pair's outputs
// "same" comparison is what checked them. A "ran" row still counts, so the
// summary line's fastest row, 269.82 us, is ref_compare's pair b. The
// version column is what tells ref_compare's two rows apart: the pinned
// version's id on pair a, the adopted version's on pair b. The ledger keeps
// all history, `limit` shows the newest rows and `since` the rows from a
// date. The last step posts this file back
// unedited, so the project holds the lesson as written.
//
// In the web UI, the Execution pane's Overview tab has a [time] button,
// which is a run with the plan's bench block (or the default one). The
// timing tab shows each run's bench, sol and the change against the
// previous run of the same function, and once a version is pinned, "compare
// vs ref" in the options row is step 3 above. The Plan tab edits [shapes]
// and [sweep] like any other key, and the Overview verbs run the default
// shape, so set default_shape to run another one there.
//
// Two limits to know. The ledger and vs_previous are per board, so runs on
// two L4 boards are two histories. And ktime's cycles are one warp's life,
// not the kernel's time, so compare versions with bench, not with ktime.

// ============================================================================
// 5. Try it
// ============================================================================
//
// - Add 1000000 to the sweep's product. It is not a multiple of the 1024
//   elements a block covers, so the last block is partial, and the point
//   should still pass.
// - Add prime = true to the draw. The drawn sizes become primes (the d0-,
//   d1- and d2- names change with them) and stay the same at every save.
// - `sweep {name, function: "vec_rms", points: ["check", "big", "n4096"]}`.
//   A sweep's points may name any shape, declared or generated. Without
//   bench, the rows carry a verdict and no time.
// - Time row_sum_shfl without same_as. The run says verdict "ran", and a
//   ledger vs against it carries `unchecked`.
// - Run row_sum with `bench: {l2_start: "none"}`. vs_previous finds no
//   earlier run with that L2 policy and makes no call.
// - Rerun section 4's steps 1 and 2, set block = 512 in row_sum.toml, and
//   ref_compare again. Both versions run the new plan, one as each side of
//   the pair. A block is now 16
//   warps, so 48 / 16 = 3 blocks fit per SM, and one block's tree can
//   overlap another block's loads. Predict that the old tree version gains
//   more than the shuffle version, so the gap narrows, then read the call.
