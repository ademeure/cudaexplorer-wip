// LESSON 03-01: Every value of every sub-expression, from one line to a loop.
// GPU: L4 (sm_89). Plans: softplus.toml, row_lse.toml.
//
// The CUDA trace runs a kernel once and records the value of every
// sub-expression of your source, on every lane of one warp, in the order
// the lanes computed them. Every read after that comes from the stored
// capture, so a hundred questions about the run cost one GPU launch. This
// lesson starts with a kernel without a loop, where each sub-expression
// fires once per lane, then moves to a loop, where it fires once per
// iteration, and ends with two versions of one loop body traced side by
// side.
//
// Sections:
//   1. One warp, every value. A softplus activation, traced once and read
//      back as a matrix with one row per sub-expression and one column per
//      lane.
//   2. Reading less of it. Filters by lane, line and part, the same part
//      ids in the SASS, and the capture as JSON, lane by lane and in pages.
//   3. A loop. A row's log-sum-exp in one pass, where every iteration gets
//      its own rows, and a cap that keeps only the first iterations.
//   4. Two versions of a loop body. A __trace_diff__ block holds a fast and
//      an exact exp, and the block trace runs both and finds the iteration
//      where they first part.
//   5. Try it. Small edits, and what the tools should say about each one.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. To run the
// steps yourself, open the project "CUDA Explorer lessons" in CUDA Explorer
// and pick the target 03-01_values_and_loops, or run
// `python3 install.py --mcp URL --only 03-01 --check` from the lessons
// directory.

// The row width of section 3's kernel, 32 values for each of a warp's lanes.
#define COLS 1024

// ============================================================================
// 1. One warp, every value
// ============================================================================
//
// softplus(x) = log(1 + e^(beta x)) / beta is a smooth ReLU. Like torch's
// F.softplus, this one turns linear (r = x) where beta x is above a
// threshold, because e^(beta x) adds nothing there. The plan uses beta 2
// and threshold 20 on x drawn from N(0, 8), so about one lane in ten takes
// the linear branch, and warp 0 holds both kinds of lane.

extern "C" __global__ void softplus(const float* __restrict__ x, float* __restrict__ y,
                                    float beta, float threshold, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float bx = beta * x[i];
    float r = x[i];                          // above the threshold: linear
    if (bx <= threshold) {
        r = log1pf(expf(bx)) / beta;
    }
    y[i] = r;
}

// What a part is
//
// Before every build, CUDA Explorer's splitter rewrites a copy of the source
// with one operation per statement. Each result is a "part" with an id, so
// the line `r = log1pf(expf(bx)) / beta` is three parts: expf(bx), the
// log1pf of that, and the division. The build then proves that the split
// copy compiles to exactly the machine code of your file
// (captures/01_softplus_build.json says verified and identical, and its
// note says how; lesson 02-01 reads that proof). For a trace, CUDA Explorer
// builds the split copy once more with a probe after each part, and the
// probe records the part's value.
//
// Tracing warp 0
//
//     trace {function: "softplus", warp: 0, gpu_type: "L4"}
//
// launches the plan's grid of 256 blocks of 256 threads, so `warp.total` is
// 2048, and records warp 0 (captures/02_softplus_trace.json). The capture
// is stored under an `id` (tr_ and a hash), which every later read names.
// It holds 436 records from 32 threads, `total` is 436 as well, and
// `overflow` and `cap_reached` are false, so every firing was kept.
//
// Reading the matrix
//
// trace_get {id} prints the capture as a matrix
// (captures/03_softplus_matrix.txt). It has one row per instance, which is
// one firing of a part, then one column per lane, and the part's text
// last. Four of its 14 rows, with the line and label columns left out:
//
//     [unsigned int] it0 | 0 1 2 3 ... 31   `blockIdx.x * ... + threadIdx.x`
//     [bool] it0 | = False (32 lanes)       `i >= n`
//     [bool] it0 | True ... False ... True  `bx <= threshold`
//     it0 4 waves | 0.0118 ...              `expf(bx)`
//
// - `= v (n lanes)` means every lane that ran the part holds the value v.
// - A `.` marks a lane that did not run the part. The test is False on
//   lanes 9, 14, 15 and 17, where bx is 25.68, 40.59, 20.70 and 33.35, so
//   the three rows of the softplus line hold a `.` in those columns. A `!`
//   would mark a NaN or an Inf (lesson 03-02 hunts one).
// - The type is the expression's own C++ type. The right-hand side of
//   `const int i` is unsigned int, because blockIdx.x and threadIdx.x are.
//   A call to a math function, such as expf(bx), prints no type.
// - `4 waves` means the lanes ran that part in 4 divergent groups. It is
//   still one instance, with one value per lane.
// - The label is the variable a part is assigned to (i, bx, r) or a
//   numbered temporary of the splitter. Read a row by its text, because
//   the numbers change whenever the code does.
//
// 11 rows ran on all 32 lanes and 3 rows on 28, which makes 352 + 84 = 436
// records. softplus has 21 parts (ids 0 to 20, section 2 shows them in the
// SASS), but the matrix has only 14 rows, because a part that never ran in
// this warp, such as the `return`, has none.
//
// In the web UI, the Execution pane's "CUDA trace" tab draws the matrix
// as a grid. Its head holds `warps for next trace` (a warp index or `all`)
// and the [trace now] button, and its view controls pick warp and lanes.

// ============================================================================
// 2. Reading less of it
// ============================================================================
//
// A trace of a real kernel is too big to read whole, so trace_get filters
// it, and the part ids lead from a value to the SASS that computed it.
// Nothing in this section runs the GPU, because every call reads the
// capture of section 1.
//
// Filters
//
//     trace_get {id, lanes: "8-15", lines: <the test to the store>}
//     trace_get {id, parts: "16-18", lanes: "0-7"}
//
// `lanes` and `lines` take lists like "0-7,16", and `lines` counts source
// lines of this file. The first call (captures/04_softplus_lanes_lines.txt)
// keeps the test, the three parts of the softplus line and the store, for
// lanes 8 to 15. Lane 9 is False on the test, holds a `.` down the softplus
// line, and stores x itself, 12.838016510009766. `parts` takes part ids,
// and 16 to 18 are the softplus line alone
// (captures/05_softplus_parts.txt).
//
// The same ids in the SASS
//
//     sass_provenance {function: "softplus", format: "text", rows: false,
//                      top: 14}
//
// groups the kernel's 181 instructions by the part that made them
// (captures/06_softplus_provenance.txt). p:17, the log1pf, owns 31 rows,
// p:18 (the division) 17, p:16 (expf) 10, and p:14 (the test) 2. A value's
// id in the trace is the id of the instructions that computed it, so a
// wrong value leads straight to its rows. The 105 rows on the closing
// brace are the EXIT and the IEEE division's slow path, which FCHK picks
// when the fast path cannot divide. Lesson 02-01 is about this view.
//
// For a script
//
//     trace_get {id, format: "json", lanes: "9-11",
//                lines: <the test and the softplus line>}
//
// returns one object per instance (captures/07_softplus_json.json), with
// its sub_id (the part id), line, label, text, iter, seq (the order of
// execution), dtype (absent on a call), `waves` when there were several,
// and `lanes` as {lane: value}. A lane that did not run the part is
// absent, so the expf(bx) object has lanes 10 and 11 but not 9. Lane 11's
// expf is 78763712.0 and its log1pf is 18.181962966918945, which is bx
// itself, as it should be for a large bx.
//
// Lane by lane
//
// trace_get {id, format: "threads", lanes: "9,10"} lists each lane's
// records in its own order, grouped by line
// (captures/08_softplus_threads.txt). Lane 9 goes from the test (False)
// straight to the store. Lane 10 runs the softplus line:
//
//     = 9.069310635823058e-07   expf(bx)
//     = 9.069306656783738e-07   log1pf(expf(bx))
//     = 4.534653328391869e-07   log1pf(expf(bx)) / beta
//
// log1pf keeps digits that a plain log(1 + e) would lose, because 1 + e
// rounds to a float next to 1 before the log sees it.
//
// Pages, and the stored traces
//
// trace_get {id, offset: 8, limit: 3, lanes: "8-15"} returns the page
// `instances` {offset: 8, count: 3, matched: 14} and `next_offset` 11,
// where the next page starts (captures/09_softplus_page.json). The default
// limit is 64 instances, and a loop makes many more (section 3).
// trace_list {function: "softplus", limit: 3} prints one line per stored
// trace, newest first (captures/10_softplus_list.txt): its records (436),
// its flags (empty, because the capture is complete) and the version it
// traced. Its subexprs column counts the parts of the whole file, both
// kernels. trace_get {function} without an id reads the newest trace.
//
// Three limits to keep in mind. The traced build carries probes, so its
// values are the program's but its speed is not (time a kernel with run
// {bench} or ktime, part 04). What a register held, row by row, is the
// SASS trace (lesson 03-03). And trace_get refuses with trace_stale once
// a stored trace's file no longer hashes as it did when it was recorded.

// ============================================================================
// 3. A loop
// ============================================================================
//
// A loop runs its body many times, so "the value of this line" is many
// values. The CUDA trace keeps every firing of every part apart, as it0,
// it1 and so on, where `it` counts that lane's own firings of the part.
//
// row_lse computes log(sum_j e^x[j]) for each 1024-wide row, which is a
// softmax's normalizer, in one pass and one warp per row. Each lane keeps
// a running max m and a running sum s of e^(x - m), and when the max grows
// it rescales s by e^(m_old - m_new). This is the update of the online
// softmax. Each lane runs the loop 31 times, for j = lane + 32 up to 1023,
// and then the 32 lanes merge their (m, s) pairs with shuffles. The
// __trace_diff__ block and the __trace__ point in the loop belong to
// section 4. A normal build, which is what this section traces, compiles
// the block's first body and drops both the else and the point.

extern "C" __global__ void __launch_bounds__(256)
row_lse(const float* __restrict__ x, float* __restrict__ lse, int rows) {
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (r >= rows) return;
    const float* row = x + (size_t)r * COLS;
    float m = row[lane];                // the running max
    float s = 1.0f;                     // the running sum of e^(x - m)
    for (int j = lane + 32; j < COLS; j += 32) {
        const float v = row[j];
        const float m_new = fmaxf(m, v);
        __trace_diff__(in(v), in(m), in(m_new), inout(s)) {
            s = s * __expf(m - m_new) + __expf(v - m_new);
        } else {
            s = s * expf(m - m_new) + expf(v - m_new);
        }
        m = m_new;
        __trace__(j, m);
    }
    for (int o = 16; o > 0; o >>= 1) {  // merge the lanes' (m, s) pairs
        const float m_o = __shfl_xor_sync(0xffffffffu, m, o);
        const float s_o = __shfl_xor_sync(0xffffffffu, s, o);
        const float m_new = fmaxf(m, m_o);
        s = s * expf(m - m_new) + s_o * expf(m_o - m_new);
        m = m_new;
    }
    if (lane == 0) {
        lse[r] = m + logf(s);
    }
}

// The whole loop
//
// trace {function: "row_lse", warp: 0} traces row 0
// (captures/11_loop_trace.json). It holds 13602 records and `total` is
// 13602, so every firing of every part was kept.
//
// Picking iterations
//
//     trace_get {id, lines: <v, m_new and the update of s>, lanes: "0-3",
//                iter: "0,1,30"}
//
// keeps eight parts per iteration for three iterations, 24 rows
// (captures/12_loop_iterations.txt). Five of them:
//
//     v [float] it0      | 0.3971 -0.2656 ...    `row[j]`
//     m_new it0          | 3.2845 -0.2656 ...    `fmaxf(m, v)`
//     [float] it0        | 0.0 -6.534966 ...     `m - m_new`
//     it0                | 1.0 0.0014517781 ...  `__expf(m - m_new)`
//     [float] it30       | = 0.0 (4 lanes)       `m - m_new`
//
// Read lane 1, the second column. Its first value, x[1] = -6.80, was its
// max until x[33] = -0.2656 arrived in iteration 0, so its sum is rescaled
// by e^-6.53 = 0.00145. Lane 0's max, x[0] = 3.284, holds, so its factor
// is exactly 1.0. By iteration 30 none of the four lanes finds a new max.
// `iter` takes lists like "0-3,30".
//
// Keeping only the first firings
//
// trace {function: "row_lse", warp: 0, device_iter_cap: 4} makes the
// probes keep each part's first 4 firings per warp and count the rest
// (captures/13_loop_capped.json). It holds 3554 records instead of 13602,
// and `device_cap` says k 4, suppressed 314 and truncated true. A read of
// the capture says so too (captures/14_loop_capped_get.json, trace_get
// {id, lines: <v and the merge loop's `for`>, lanes: "0-3"}). Its
// summary.partial reads "the device cap (the first 4 firings per warp and
// sub-expression) dropped 314 warp firings", v has rows it0 to it3 only,
// and the merge loop's o reads 16, 8, 4 and 2 and has lost o = 1. The cap
// is per part, not per loop, so the five-step merge loop is cut at 4 too.
// trace_list flags the capture `device_cap`
// (captures/15_loop_list.txt). Without the key the probes keep every
// firing, as the trace above did with all 13602.

// ============================================================================
// 4. Two versions of a loop body
// ============================================================================
//
// row_lse's update has two versions in its __trace_diff__ block. The first
// body uses __expf, a fast approximation, and the else uses expf, the
// accurate one. Do they give the same sums, and if not, where do they
// first part? The block answers without a second kernel. Its binders,
// in(v), in(m), in(m_new) and inout(s), name the variables it reads and
// writes, the way a __sass__ block's do (lesson 05-01), and __trace__(j, m)
// after it names two more values to record. A normal build ignores both.
//
// The block trace
//
//     trace {function: "row_lse", scope: "block", gpu_type: "L4"}
//
// builds the program twice from this one file, once with the first bodies
// (side "sass") and once with every else (side "ref"), runs both on the
// same inputs, and records only the block's binders and the __trace__
// points. That makes 7 points here: in(v), in(m), in(m_new), inout(s) on
// the way in and on the way out, and j and m.
//
// With the default `iters: 1`, each point keeps each thread's last firing
// and counts the others, so `truncated` says fired 31, kept 1 for every
// point (captures/16_block_last.json). The diff is not complete ("captured
// 224 of 6944 firings"), 6 threads diverged, and 212 of the 224 values are
// equal. first_diff is thread 1, "diff 0 inout(s) in", with a
// 1.1424007415771484 and b 1.142400860786438. So s already differs coming
// IN. An `in` that differs was made upstream, here in an earlier iteration
// of this same block, and the last firing cannot say which one.
//
// `iters: 31` keeps the first 31 firings per point, which is all of them
// (captures/17_block_all.json). Now the diff is complete (6944 of 6944
// compared, 6704 equal, 15 threads diverge somewhere), and the first
// difference is the block's own output: thread 7, iteration 0, "diff 0
// inout(s) out", with a 1.0794411897659302 and b 1.0794413089752197. That
// is one ulp, in iteration 0, on lane 7.
//
// Reading both sides
//
// Each side is an ordinary stored trace. trace_get {id: <sides.sass.id>,
// lanes: "5-8", iter: "0-1"} reads the first, and trace_get {function:
// "row_lse", side: "ref", lanes: "5-8", iter: "0-1"} reads the newest
// trace of the else side (captures/18_block_sass_side.txt,
// captures/19_block_ref_side.txt). Lane 7 is the third column:
//
//     diff 0 inout(s) in it0    = 1.0 (4 lanes)        on both sides
//     diff 0 inout(s) out it0   1.0794411897659302     sass, __expf
//                               1.0794413089752197     ref, expf
//     diff 0 inout(s) out it1   1.1427017450332642     on both sides
//
// The fast exp is one ulp off in iteration 0, and iteration 1's rescale
// and add round the difference away. That is why the last firing saw 6
// diverging threads and every firing saw 15: a difference can appear and
// vanish inside a loop.
//
// The rules, each of which refuses by name. A __trace_diff__ block needs
// its else and binds plain variables, and neither body may return, goto or
// break out of it. __trace__ goes outside blocks, and its arguments may not
// write. The block patches nothing, so it builds on any arch. The block
// trace takes `iters` (1 for each thread's last firing, N for the first N,
// up to 64), `blocks` (block ids in source order, all by default),
// `marks: false` (no __trace__ points) and `reference: false` (no else
// side, so no diff). It says which value differs, never how fast, because
// both sides are probed builds. The block trace of a __sass__ block is
// lesson 05-03.
//
// In the web UI, the block trace is the "blocks vs else" mode of the CUDA
// trace tab, and a row whose lanes differ is drawn twice, the reference
// first and then the actual.

// ============================================================================
// 5. Try it
// ============================================================================
//
// - Trace softplus with `warp: 100`. The first row reads `= 12 (32 lanes)`,
//   because warp 100 is in block 12, and every value changes.
// - Write the softplus line as `r = logf(1.0f + expf(bx)) / beta`. Expect a
//   row for `1.0f + expf(bx)`, logf in place of log1pf, and lane 10's
//   result moved away from 4.5346e-07.
// - Set `threshold = 0.0` in softplus.toml. Every lane with x > 0 takes the
//   linear branch, and the `.` columns of the softplus line multiply.
// - Swap the two bodies of the __trace_diff__ block (expf first, __expf in
//   the else) and repeat the `iters: 31` block trace. Expect the same
//   thread and iteration, with a and b exchanged.
// - Run the block trace with `iters: 4`. Expect the same first_diff and
//   `complete: false`.
// - Add `marks: false` to the default block trace. Expect 5 points and no
//   __trace__ rows.
// - Put `__trace__(j, m);` inside the block. Expect a refusal that names it.
