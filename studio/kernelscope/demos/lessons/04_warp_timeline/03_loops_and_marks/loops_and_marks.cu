// LESSON 04-03: Loops and stages on the Timeline: loop modes, __mark__ and dependency edges.
// GPU: RTX PRO 6000 (sm_120a). Plans: csr_spmv.toml, staged_gemv.toml.
//
// A point inside a loop fires once per trip, and lesson 04-01's capture keeps
// only the last firing. This lesson first shows what the default keeps about
// a loop, and then how to keep every firing on a GPU that has the
// shared-memory ring the L4 lacks. Then it adds stamps of your own: a
// `__mark__` names a place in the source, ktime stamps every warp there, and
// tags in the mark's name tell ktime who waits for whom.
//
// Sections:
//   1. What a loop point keeps under last. A sparse matrix-vector product
//      whose loop runs 1 to 40 times, depending on the row, captured with
//      the default loop mode, and the SQL question that sections 1 and 2 ask
//      of every capture.
//   2. Every firing: the ring. The same kernel with every trip kept in shared
//      memory, what happens when the ring is too small, and what a bigger
//      one costs.
//   3. Name your stages with __mark__. A matrix-vector product in which one
//      warp stages x for the other seven, and where each stage starts and
//      ends, trip by trip.
//   4. Who waited for whom: dependency edges and the critical chain, inside
//      one CTA and across the whole grid.
//   5. Try it. Small edits, and what the Timeline should say about each one.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. To run the
// steps yourself, open the project "CUDA Explorer lessons" in CUDA Explorer and
// pick the target 04-03_loops_and_marks, or run
// `python3 install.py --mcp URL --only 04-03 --check` from the lessons
// directory. Cycles move from run to run, so they are quoted as "about".

#include "common/lessons.cuh"

// ============================================================================
// 1. What a loop point keeps under last
// ============================================================================
//
// ktime puts a clock read on each side of every wait and stores the stamps
// at the warp's exit (lesson 04-01). A 37-trip loop cannot keep 37 stamps per
// point in spare registers, so the `loops` key says what such a point keeps,
// and with it which question the capture can answer:
//
//   last       the last firing (the default), and for each loop the clock
//              when the warp entered it and how many iterations it made
//   immediate  every firing, stored as it happens with a uniform store
//   ring       every firing, into a per-warp ring in shared memory
//
// csr_spmv multiplies a sparse matrix in CSR form by a vector, one warp per
// row. Two lanes read the row's bounds into shared memory, so that section
// 2's ring capture can plan, and then each trip loads 32 column indices, 32
// values and the 32 entries of x at those columns. The rows hold 32 to 1257
// nonzeros, so a warp runs 1 to 40 trips.
// Every query below looks at warp 16, which owns row 16 with 1180 nonzeros
// and makes 37 trips. Two loop waits matter. The IMAD.WIDE at 0x2b0 computes
// the address of x[col[j]] and waits for col[j]. The FFMA at 0x300 waits for
// val[j] and x[col[j]].

extern "C" __global__ void csr_spmv(const int* __restrict__ rowptr, const int* __restrict__ col,
                                    const float* __restrict__ val, const float* __restrict__ x,
                                    float* __restrict__ y, int rows) {
    __shared__ int ptrs[8][2];                         // each warp's row bounds (blocks of 8 warps)
    const int w = warp_id(), lane = lane_id();
    const int row = blockIdx.x * 8 + w;                // one warp per row
    if (row >= rows) return;
    if (lane < 2) ptrs[w][lane] = rowptr[row + lane];  // two lanes read the bounds once
    __syncwarp();
    const int begin = ptrs[w][0], end = ptrs[w][1];
    float sum = 0.0f;
#pragma unroll 1
    for (int j = begin + lane; j < end; j += 32)       // ceil((end - begin) / 32) trips
        sum += val[j] * x[col[j]];
    sum = warp_sum(sum);
    if (lane == 0) y[row] = sum;
}

// First, the mode this GPU cannot do
//
// `ktime {check: true, function: "csr_spmv", loops: "immediate"}` refuses on the
// CPU, before any build (captures/01_spmv_check_immediate.json). The blocker
// is ktime_arch: "sm_120a has none (its schema carries no USTGR form)", and
// its fix is to use loops 'ring' or 'last' instead. The capture is older
// than the removal of two other loop modes, so its fix still lists them as
// well. Its facts name the loop, which starts at row 40 (0x280) and spans 10
// rows. (Lesson 04-02 introduces the check, and lesson 04-04 shows the
// firing log that direct capture keeps instead of immediate.)
//
// One question for every capture
//
// The same SQL runs on every csr_spmv capture in sections 1 and 2, each by
// its own run_id. It asks what warp 16 kept at the two loop waits:
//
//     SELECT p.pc, p.loop, s.mark, count(*) AS kept, ..., t.n AS trips,
//            t.wait AS sum_wait FROM stamps s JOIN points p ...
//     LEFT JOIN loop_totals t ... WHERE s.warp = 16
//     AND p.pc IN ('0x2b0', '0x300') ...
//
// last
//
// `ktime {function: "csr_spmv", loops: "last", summary_only: true}`
// (captures/02_spmv_last.json) warns 'loops "last": 82.2% of warp life is in
// loop iterations this capture did not record'. Warp 16 kept one firing per
// point (captures/03_spmv_last_sql.txt). That is one trip out of 37: the
// IMAD.WIDE at 0x2b0 waited about 850 cy on it and the FFMA at 0x300 about
// 40.
//
// The loop box
//
// The last trip alone cannot say how long the 36 trips before it took, so
// "last" also keeps two numbers per warp for every loop that holds a
// captured point: the clock just before the warp enters the loop, and the
// number of iterations it made. The Warp Timeline draws them as a tinted
// box per warp per loop, from the loop's start clock to its last iteration,
// and the box's label says how many iterations came before the last one
// and how long they took together. For warp 16 the box covers its first
// 36 trips, and the stamps of the 37th sit right after it. A loop that ran
// once has no box. Both captures above were recorded before "last" kept
// these two numbers, so they hold neither, and the query's trips column is
// empty.
//
// The box answers "how long did the loop take before its last trip", but
// not which trip waited or on what. For that, keep every firing, which is
// section 2. The L4 cannot plan the ring, so there "last" is the only loop
// mode (lesson 04-01, section 4).

// ============================================================================
// 2. Every firing: the ring
// ============================================================================
//
// `loops: "ring"` stores every firing into a ring in shared memory that the
// capture adds to the launch, and copies the ring out at the exit. On
// sm_120a only a kernel with a static shared section can plan one. That is
// why csr_spmv keeps its row bounds in `ptrs`: without it, the ring refuses
// with ktime_ring_budget. This section has no new kernel, because it is the
// same capture of section 1's csr_spmv with a different `loops`.
//
// A ring that wraps
//
// Nobody set the ring's size, so the plan did (captures/09_spmv_ring.json,
// 11_spmv_ring_why.txt): "ring size auto: 2048 B per warp: the largest ring
// that keeps 6 resident CTA(s) per SM ... so the ring holds 32 pass(es)".
// Warp 16 makes 37 passes, and the capture says so: "the shared-memory ring
// wrapped on 18 of 256 warp(s): keeps the first 32 and latest 32 batches per
// warp". Those 18 are the plan's rows of more than 32 trips. In SQL, warp 16
// kept 32 firings per point and `iter` is empty, because a wrapped ring
// cannot number the trips it kept (captures/10_spmv_ring_sql.txt).
//
// A bigger ring
//
// `ktime {loops: "ring", ring_bytes: 4096, plan_only: true}` plans on the
// CPU (captures/12_spmv_ring_4k_plan.json) and answers "the ring shrank to
// 2048 B per warp so the launch keeps its resident CTAs per SM (6)".
// The default register_mode, "same-waves", sizes the ring as "same-occupancy"
// does: it keeps the resident CTAs per SM, and a bigger ring lowers them. So
// ask for both:
//
//     ktime {..., loops: "ring", ring_bytes: 4096,
//            register_mode: "lower-occupancy"}
//
// The caveat names the cost, "Register-limited warps per SM: 48 -> 36"
// (captures/13_spmv_ring_4k.json), and warp 16 keeps all 37 firings, iter 0
// to 36, with a sum_wait for each point (captures/14_spmv_ring_4k_sql.txt).
// This grid has 32 blocks, one per SM, so the lower occupancy costs nothing
// here. On a full grid it would.
//
// What each mode costs
//
// Each capture's `/brief/overhead` gives the exit block, which grows with
// what the capture keeps:
//
//     last      exit block  60 rows, about  170 cy
//     ring      exit block 310 rows, about 3900 cy (the ring's copy out)
//     ring 4K   exit block 591 rows, about 7900 cy, 56 registers
//
// The overhead ratios, x1.01 to x1.06, move from run to run. last stays in
// registers, while the ring takes shared memory and an exit copy. The
// plan_only reply above, for the ring that shrank to 2 KiB, lists 278 exit
// rows, 14 more R and 5 more UR for it. Each capture is its own run of its
// own build, so the per-firing numbers differ between them: the last trip's
// wait at 0x2b0 is about 850 cy under last, while the 4 KiB ring's median
// over all 37 trips there is about 830 and its worst about 1300. Compare
// modes for what they keep, not for their cycles.
//
// One key belongs to another mode. `log_overflow` chooses what a full log
// keeps, and only direct capture's firing log has one, so here it refuses by
// name (captures/15_spmv_log_overflow.json): "log_overflow 'cap' applies to
// capture_mode 'direct' with loops 'immediate' only". Lesson 04-04 uses it.
//
// In the web UI, the Warp Timeline tab's capture settings hold the keep
// control: "last iteration" and "early + recent (ring)". immediate is
// API-only. A "last iteration" capture draws each loop's box, and a ring
// capture draws every kept sample, whose tooltip names its batch and, after
// a wrap, the range that is missing.

// ============================================================================
// 3. Name your stages with __mark__
// ============================================================================
//
// "How long does each stage of my kernel take?" ktime stamps SASS rows that
// it picks itself. A mark is a stamp you name in the source:
// `__mark__("name");` records, for every warp, the clock when the warp
// reaches the next statement. A normal build turns each mark into nothing,
// so the SASS is the same as without them.
//
// staged_gemv computes y = W x with a producer warp. Warp 0 copies x into
// shared memory one 512-float tile at a time, and warps 1 to 7 each dot one
// row of W with the tile. Two named barriers hand the buffer back and forth.
// Barrier 1 means "tile t is in xs": warp 0 arrives and the consumers wait.
// Barrier 2 means "xs is free": the consumers arrive and warp 0 waits. Three
// marks name the stages, and each fires once per tile, 8 times per warp:
//
//   "stage <free"     warp 0 starts a tile, and needs xs to be free
//   "staged >x"       warp 0 has written the tile, so it produces x
//   "next <x >free"   a consumer comes for the next tile, so it needs x, and
//                     it is done with the previous tile, so it produces free
//
// The tags `>x` and `<x` in the names are for section 4, and ktime ignores
// them until then.

#define K 4096       // the vector's length
#define TILE 512     // floats per tile, so 8 tiles
#define ROWS 7       // consumer warps (one row each) per block

extern "C" __global__ void __launch_bounds__(256)
staged_gemv(const float* __restrict__ x, const float* __restrict__ W, float* __restrict__ y) {
    __shared__ float xs[TILE];
    const int warp = warp_id(), lane = lane_id();
    const int row = blockIdx.x * ROWS + warp - 1;       // warps 1..7 own a row
    float acc = 0.0f;
#pragma unroll 1
    for (int t = 0; t < K / TILE; ++t) {               // one tile per trip
        if (warp == 0) {                                // the producer
            __mark__("stage <free");                    // needs xs free (tile t - 1 used)
            if (t > 0) asm volatile("bar.sync 2, 256;" ::: "memory");     // wait for it
            for (int i = lane; i < TILE; i += 32) xs[i] = x[t * TILE + i];
            __mark__("staged >x");                      // tile t is in xs
            asm volatile("bar.arrive 1, 256;" ::: "memory");              // say so
        } else {                                        // the consumers
            const float* w = W + (size_t)row * K + t * TILE;              // my row's tile t
            __mark__("next <x >free");                  // needs tile t; done with t - 1
            asm volatile("bar.sync 1, 256;" ::: "memory");                // wait for it
            for (int i = lane; i < TILE; i += 32) acc += w[i] * xs[i];
            if (t + 1 < K / TILE) asm volatile("bar.arrive 2, 256;" ::: "memory");  // xs is free
        }
    }
    if (warp > 0) {
        acc = warp_sum(acc);
        if (lane == 0) y[row] = acc;
    }
}

// Where did the marks land?
//
// A mark sits before the first SASS row of the next source line that has
// rows. `ktime_marks {function: "staged_gemv"}` says where each one went
// (captures/16_stage_marks.json), and all three are placed:
//
//     stage <free     row 24 (0x180) ISETP.NE.U32.AND ...  the `t > 0` test
//     staged >x       row 45 (0x2d0) WARPSYNC.ALL          the bar.arrive
//     next <x >free   row 66 (0x420) WARPSYNC.ALL          the bar.sync
//
// The WARPSYNC.ALL rows are the first rows of the asm barrier lines. So
// "stage" and "next" are stamped before their warp waits at its barrier, and
// they time the arrival at the stage, waiting included. Read ktime_marks
// before you trust an interval, because when ptxas moves rows of neighbouring
// lines across a mark, the mark says so in a note.
//
// The capture
//
//     ktime {function: "staged_gemv", points: {marks: true, kinds: ["entry",
//            "exit"]}, loops: "ring", warps: {ctas: [0, 0]}}
//
// `points.marks: true` times every mark, and `kinds: ["entry", "exit"]`
// keeps only those two stamps besides them ("markers only"). loops "ring"
// keeps every firing (section 2). Under the default "last", each mark would
// keep one, and each edge in section 4 one iteration. `warps: {ctas: [0,
// 0]}` records CTA 0 only, and section 4 says why. The reply has "3 of 3
// marks timed" over 8 of 256 warps (captures/17_stage_cta0.json).
//
// Every firing
//
//     ktime_query {run_id, sql: "SELECT name, warp, fire, at, cycles
//                  FROM mark_ticks WHERE warp IN (0, 1) ORDER BY t"}
//
// mark_ticks has a row per firing (captures/18_stage_ticks.txt). `at` is
// the cycles from the warp's entry and `fire` the firing's number. Tile 1
// runs in this order:
//
//   - warp 0's "stage" at about 5700 cy;
//   - warp 1's "next" at about 6100, because warp 1 finished tile 0 then, and
//     warp 0 waited at barrier 2 until it did;
//   - warp 0's "staged" at about 9900.
//
// So warp 1 sat at barrier 1 from about 6100 to 9900 cy. mark_steps gives
// one warp's own steps from each firing to the next
// (captures/20_stage_steps.txt). For warp 0, stage to staged is the
// producer's work on one tile, about 4000 to 4800 cy (about 5400 for tile
// 0), and staged to the next stage is about 100 cy, the arrive and the loop.
// mark_intervals pairs consecutive marks by median arrival over the warps
// that fired both (captures/19_stage_intervals.txt). Here each pair of marks
// is on two different warps, so every n is 0, and section 4's edges are the
// tool for that.
//
// The rules, as refusals
//
// The next two steps each build this file with one edit, under a throwaway
// name (lesson_04_03_mark_rules), so the project keeps the file as written,
// and nothing is saved when a build refuses.
//
//   - A mark must come before a statement in its block. Moved below the
//     arrive, "staged >x" refuses with mark_scope
//     (captures/21_stage_mark_at_block_end.json): "... must come before a
//     statement in its block: a mark times arrival at the next statement,
//     and line ... closes the block".
//   - A mark may not sit inside a __trace_diff__ body
//     (captures/22_stage_mark_in_trace_diff.json): "__mark__ is not allowed
//     here: a __trace_diff__ body is one of two paths; put the mark before
//     or after the block". In a __sass__ body, write `.mark name` instead
//     (lesson 05-04).
//
// A mark before an inlined call lands on the callee's first row.
//
// In the web UI, the source editor's context menu (or F1) item "Timeline
// mark before this line" writes a `__mark__("mark N");`. After a build, each
// mark's line shows the row it resolved to and, with a capture on screen,
// its median. The SASS pane's mark column, left of `#`, adds marks on SASS
// rows. The Warp Timeline tab draws the marks, and "Markers only" on its
// Waits row is points.marks with kinds entry and exit.

// ============================================================================
// 4. Who waited for whom: dependency edges and the critical chain
// ============================================================================
//
// A tag `>x` in a mark's name says "this warp has produced x", and `<x` says
// "this warp needs x from here on". ktime pairs them into a dependency edge
// named x and says how long each consumer waited for it. A label may carry
// several tags, as "next <x >free" does. Edge iteration k pairs every warp's
// k-th firing, so the firings must line up, which is why "next" sits at the
// top of the consumer's trip, where tile t - 1 is finished. This section
// reads section 3's capture again, and adds one more.
//
// The edges
//
// The report's "## dependency edges" section is in microseconds
// (captures/23_stage_report.txt):
//
//     edge free: 8 iterations; ... consumer entered - last producer:
//       med -0.18 (n 8)
//     edge x: 8 iterations; ... med -1.69 (n 56)
//
// Slack is the time the consumer entered minus the time its inputs were
// ready. A negative slack means the warp arrived first and waited that long.
// A positive slack means the input was ready and the warp came late, and
// `busy` then names what it was busy with. Every consumer waits about 1.7 us
// a tile for the producer, and the producer waits about 0.2 us for the
// consumers.
//
// The same report gives the critical chain of the median iteration: "head"
// 10% (the consumers' last "next") and "stage" 90% (warp 0, from 'stage
// <free' to 'staged >x'). A tile's time is warp 0 staging it, and nothing
// overlaps it. Tile 0 of "stage <free" is no real wait, because there is no
// barrier 2 before tile 0, so its slack is just the hand-off at the loop's
// start.
//
// The same in SQL
//
//   - edge_iters has a row per edge and tile, with the producers' first,
//     median and last tick, the last producer and its lateness
//     (captures/24_stage_edge_iters.txt).
//   - consumer_slack has a row per consumer and firing. Grouped by consumer
//     and tile, "next" has a slack of about -3600 to -4400 cy a tile (about
//     -5200 on tile 0) and "stage" about -430
//     (captures/25_stage_slack.txt).
//   - critical_chain splits an iteration into segments. For tile 2 it gives
//     head 0.095 and stage 0.905 (captures/26_stage_chain.txt).
//
// The whole grid
//
// Without the warps filter, all 256 warps are captured
// (captures/27_stage_grid.json). An edge knows no CTA, so iteration k of
// edge x pairs every consumer with the last of all 32 producers, in any CTA:
// `n` is 32 and `last_cta` is 0 or 17 (captures/28_stage_grid_edges.txt).
// Tags say which marks pair up, never which data. For a hand-off inside a
// CTA, capture one CTA. For a hand-off through global memory across the grid,
// such as a persistent kernel's stages, capture the whole grid.
//
// Which firings exist depends on the capture. loops "last" keeps one and
// "ring" keeps every one, and capture_mode "probe" (lesson 04-02) records
// every firing too. `points.marks` takes true, a list of
// names, or {except: [names]}. Leave `kinds` out to time every wait as well
// as the marks.

// ============================================================================
// 5. Try it
// ============================================================================
//
// - Make every row of csr_spmv.toml 32 nonzeros long, so there is one trip.
//   last and the ring should both show the same single firing, the loop
//   boxes should vanish because no trip comes before the last one, and the
//   loop warning should shrink.
// - Drop `#pragma unroll 1` from csr_spmv. nvcc unrolls the loop, the check's
//   facts list the loop rows it finds, and the points per trip change.
// - Capture with loops "ring" and ring_bytes 512. More warps wrap, and the
//   ring_wrapped warning counts them.
// - Double-buffer xs in staged_gemv (xs[2][TILE], with tile t in xs[t & 1]),
//   so that warp 0 stages tile t + 1 while the consumers use tile t. The
//   producer's wait on free should vanish, and the consumers' slack on x
//   should shrink.
// - Let warp 0 issue all 16 loads of a tile before its stores (a register
//   array and `#pragma unroll`). The stage step in mark_steps should fall well
//   below 4000 cy, and the chain's stage share with it.
// - Move "next <x >free" below its barrier line. ktime_marks shows where it
//   lands, and the slack of x becomes the hand-off time, which is positive.
