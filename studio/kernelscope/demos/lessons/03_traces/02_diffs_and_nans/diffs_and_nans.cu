// LESSON 03-02: Where two versions part, and where a NaN is born.
// GPU: L4 (sm_89). Plans: causal_conv1d.toml, causal_conv1d_fixed.toml,
// xent_naive.toml, xent_lse.toml, and the @drifted variants of the last two.
//
// A stored CUDA trace (lesson 03-01) holds every value of one warp, so it
// can be searched after the run. This lesson uses that to find two kinds of
// bug. In the first half, a kernel and its fix are traced on the same
// inputs, and trace_explain and trace_diff walk both captures in execution
// order to the first value that is not the same. In the second half, a
// cross-entropy loss turns to NaN, and a single trace names the first value
// that was not finite, long before the NaN.
//
// Sections:
//   1. A boundary bug in a trace. A causal convolution with an off-by-one,
//      whose trace already shows the lanes that skip a tap.
//   2. Where the fix first differs. The fixed kernel, traced on the same
//      inputs, and the diff of the two traces: the changed test, the first
//      value that differs, and the records only one side has.
//   3. The first NaN. A cross-entropy loss written as the formula reads, on
//      logits that drifted upward, from the first Inf to the NaN.
//   4. The fix, and what it costs. The log-sum-exp form passes on the same
//      logits, and a timing and the SASS say what the safety costs.
//   5. Try it. Small edits, and what the tools should say about each one.
//
// Every output quoted below is in captures/ beside this file, and
// captures/index.json lists each call with the GPU it ran on. To run the
// steps yourself, open the project "CUDA Explorer lessons" in CUDA Explorer
// and pick the target 03-02_diffs_and_nans, or run
// `python3 install.py --mcp URL --only 03-02 --check` from the lessons
// directory.

// The warp sum of sections 3 and 4. It stays in this file instead of
// common/lessons.cuh because the trace shows its line: a NaN that spreads
// through the shuffle adds is reported there. __shfl_xor_sync(mask, v, o)
// reads v from the lane whose index differs in bit o (a butterfly,
// SHFL.BFLY in the SASS), so after five steps every lane holds the sum.
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;                                   // every lane has the sum
}

// ============================================================================
// 1. A boundary bug in a trace
// ============================================================================
//
// The short causal convolution of Mamba-style blocks: per channel c,
// y[c][t] = sum over k = 0..3 of w[c][k] x[c][t - k], with x taken as zero
// before t = 0, one thread per output. This version's boundary test says
// `t - k > 0` where it means `t - k >= 0`, so x[c][0] is never read. Only
// the first 4 outputs of each channel are wrong, and by a plausible amount,
// which is the kind of bug a loose output check lets through. The plan has
// 64 channels of 1024 time steps, so warp 0 is channel 0 at t = 0 to 31,
// and it holds both the lanes the bug reaches and the lanes it does not.

#define K 4     // taps: y[c][t] reads x[c][t-3 .. t]

// A: the boundary test is off by one.
extern "C" __global__ void causal_conv1d(const float* __restrict__ x, const float* __restrict__ w,
                                         float* __restrict__ y, int T, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = i / T;                // channel
    const int t = i - c * T;            // time step
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        if (t - k > 0) {                // BUG: skips x[c][0]
            acc += w[c * K + k] * x[i - k];
        }
    }
    y[i] = acc;
}

// trace {function: "causal_conv1d", warp: 0} records 1604 records from 32
// threads (captures/01_conv_trace_old.json), and the bug is already in
// them. trace_get {id, lines: <the boundary test>, lanes: "0-7"} shows
// `t - k` and the test once per iteration of the tap loop
// (captures/02_conv_old_cond.txt):
//
//     [int] it0          | 0 1 2 3 4 5 6 7             `t - k`
//     [bool] it0         | False True True True ...    `t - k > 0`
//     [int] it1 2 waves  | -1 0 1 2 3 4 5 6            `t - k`
//     [bool] it1 2 waves | False False True True ...   `t - k > 0`
//
// In iteration k the lane whose t - k is 0 says False: lane 0 in it0, lane
// 1 in it1, and so on up to lane 3 in it3. So each of lanes 0 to 3 skips
// exactly the tap that reads x[c][0]. Here you found the bug because you
// knew where to look. Section 2 finds it without knowing.

// ============================================================================
// 2. Where the fix first differs
// ============================================================================
//
// You changed a kernel and its output changed. Which value changed first,
// on which thread and on which line? Comparing the outputs says only that
// they differ. Two traces on the same inputs hold every value of both
// versions, and a diff walks them in execution order and stops at the
// first value that is not bit for bit the same. B is A with the test
// fixed, and its plan fills the same inputs from the same seeds.

// B: the same, but the test is >=: x[c][0] is read too.
extern "C" __global__ void causal_conv1d_fixed(const float* __restrict__ x,
                                               const float* __restrict__ w,
                                               float* __restrict__ y, int T, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = i / T;
    const int t = i - c * T;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        if (t - k >= 0) {
            acc += w[c * K + k] * x[i - k];
        }
    }
    y[i] = acc;
}

// B's trace of warp 0 holds 1628 records, 24 more than A's
// (captures/03_conv_trace_new.json). The end of this section says which.
//
// How the two kernels are paired
//
// A diff has to know which value of A is "the same" value in B. Parts that
// both traces reach, such as a helper both kernels call, pair with
// themselves. The parts only one kernel reaches pair in source order by
// what they compute (their text and their operator), so A's accumulate
// meets B's. A part whose text differs has no partner and is "changed".
// The replies call this "aligned by function position", and here 19 parts
// are matched and 1 on each side is changed.
//
// The diff, explained
//
//     trace_explain {id: <B's trace>, against: <A's trace>}
//
// diffs the two stored traces, A as the reference and B as the version
// under test, and reads the diff in a report that it calls a debug bundle
// (captures/04_conv_explain.txt). Its verdict is a FIRST DIVERGENCE at
// `y[i] = acc` (the line number it gives is A's), thread 0, A = 0.0 and
// B = -0.04446518421173096, with 4 of 32 threads diverging. The changed
// test is listed apart, once per side, `t - k > 0` as "A only" and
// `t - k >= 0` as "B only". A changed part cannot be compared by value, and
// it is where an edit enters the dataflow, so the bundle calls it the prime
// suspect. Every other part is compared bit for bit, and the first that
// differs is the output y on threads 0 to 3, the outputs whose window
// reaches x[c][0]. Thread 0's B value is the missing tap itself,
// w[0][0] x[0][0] = 0.08503590524196625 times -0.5228989124298096.
//
// The records only one side has
//
//     trace_get {id: <B's trace>, lines: <B's test and accumulate>,
//                lanes: "0-3", iter: "0"}
//
// shows B's first iteration (captures/05_conv_new_first_pass.txt). Lane 0
// now runs the accumulate, which is six parts (c * K, c * K + k, the w
// load, i - k, the x load and the product). Six parts on four threads are
// the 24 extra records. They have no partner in A, so they are not
// divergences but "B-only" records.
//
//     trace_diff {a: <A's trace>, b: <B's trace>, threads: 6}
//
// prints the same comparison thread by thread and stores it as a tdiff@1
// file, unless you pass `store: false` (captures/06_conv_diff.txt):
//
//     4 of 32 threads diverge; 1472/1476 matched records equal overall.
//     thread   0: 23/24 equal ... A=0.0 B=-0.04446518421173096
//                 (+0 A-only, +6 B-only)
//     thread   4: 48/48 equal -- identical
//
// Its context block walks thread 0's records into the divergence and marks
// each one `=` (equal on both sides), `~` (changed text) or `!` (the value
// that differs). trace_list {function: "causal_conv1d_fixed", kind: "all",
// limit: 3} finds the stored diff again, with its kind trace_diff, its
// verdict "differs (first at line ...)" and both trace ids, followed by
// B's stored trace (captures/07_conv_list.txt).
//
// What a diff needs. Both traces must come from the same inputs, because
// the diff checks the input fingerprints and never calls captures of
// different inputs identical. Each trace is one warp, so a bug in warp 5
// needs `warp: 5` on both. Values compare bitwise, so -0.0 against 0.0, or
// a difference in the last bit, counts. Two versions of one kernel (an
// edit) pair by temporary, text, line and column instead, and an edit that
// moves lines changes the key of every part below it, so keep a fix in
// place while you diff. Here the bundle leaves out the dependency chain
// ("split/trace alignment failed; see caveats"), but as the caveat says,
// the verdict and the values are exact.
//
// In the web UI, the Execution pane's "CUDA trace" tab draws a stored
// trace as a grid and a stored diff over it, and its view controls choose
// the reference and actual rows of a value that differs.

// ============================================================================
// 3. The first NaN
// ============================================================================
//
// "loss: nan". Where was it born? A NaN spreads. One bad element makes its
// row's loss NaN, then the batch mean, every gradient and, after the
// optimizer step, every weight, so by the time you see it, its birthplace
// is long gone. A trace's reply names the first value that was not finite,
// in program order, and trace_explain lists every part that held a NaN or
// an Inf.
//
// The kernel is the loss of a language model, -log softmax(x)[label] over
// 4096 logits, one warp per token. xent_naive computes exp(x[label]) /
// sum_j exp(x[j]) as the formula reads. That is fine until the logits
// drift upward, and nothing in training holds their mean down, because
// softmax(x + c) = softmax(x). The @drifted plans are that drift, N(90, 4)
// instead of N(0, 4), the same draws plus 90. The largest f32 is about
// e^88.72, so expf(x) is +inf above 88.72, and inf / inf is NaN. Every
// plan holds one [expected] list, the float64 losses of the healthy
// logits, which a shift by 90 does not change.

#define V 4096    // vocabulary size: one row of logits

// A: as the formula reads, loss[r] = -log(exp(x[label]) / sum_j exp(x[j])).
extern "C" __global__ void __launch_bounds__(256)
xent_naive(const float* __restrict__ logits, const int* __restrict__ labels,
           float* __restrict__ loss, int rows) {
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (r >= rows) return;
    const float* x = logits + (size_t)r * V;
    float s = 0.0f;
    for (int j = lane; j < V; j += 32) {
        s += expf(x[j]);                        // expf(x) = inf for x > 88.72
    }
    s = warp_sum(s);
    const float p = expf(x[labels[r]]) / s;     // the label's probability
    if (lane == 0) {
        loss[r] = -logf(p);
    }
}

// Healthy, then drifted
//
// run {function: "xent_naive"} passes, with max_abs 0.0 against the
// float64 list (captures/08_naive_healthy.json). run {function:
// "xent_naive", plan: "drifted"} fails, and the [expected] verdict counts
// the damage (captures/09_naive_drifted.json): nan actual 7, inf actual 9
// and nonfinite_mismatch 16, which is every row. The losses read Infinity,
// NaN, NaN, NaN, NaN, Infinity and so on. A named plan is the file
// <function>@<name>.toml, and every verb that reads a plan (run, trace,
// sass_trace, ktime) picks it with `plan: "drifted"`.
//
// The first value that was not finite
//
// Warp w computes row w, so trace {function: "xent_naive", plan:
// "drifted", warp: 1} traces row 1 (captures/10_naive_trace_w1.json). It
// keeps all 17570 records, and its reply's `nan_inf` counts 2864
// non-finite values in 7 parts and names the first:
//
//     first: {text: "expf(x[j])", tid: 33, iter: 0, line: ...}
//
// That is the exp in the sum loop, on lane 1 (thread 33) in its first
// iteration, long before any NaN.
//
// Every NaN and Inf
//
// trace_explain {id}, given one trace and no reference, looks for NaN, Inf
// and hangs (captures/11_naive_explain_w1.txt). Its verdict is "ANOMALY --
// NaN/Inf first at ... `expf(x[j])`", and it lists every part that held a
// NaN or an Inf, in the order the damage spread:
//
//     `expf(x[j])`                              2606 values, 32 threads
//     `v += __shfl_xor_sync(0xffffffffu, v, o)`  160 values (warp_sum)
//     `warp_sum(s)`                               32 values
//     `expf(x[labels[r]])`                        32 values, inf
//     `expf(x[labels[r]]) / s`                    32 values, nan
//     `logf(p)` and `-logf(p)`                     1 value each, nan
//
// The loop's Infs come first, then the shuffle adds inside warp_sum, which
// is inlined but traced at its own line, then the sum, the label's own
// exp, and finally inf / inf = NaN at the division. The bundle's waveform
// sample shows lane 0's first x[j], 84.2, with a finite exp (3.77e+36),
// and its second, 89.6, with an inf.
//
// trace_get {id, lines: <from `s = warp_sum(s)` to the loss>, lanes:
// "0-3"} shows the last steps (captures/12_naive_lines_w1.txt), and a `!`
// marks each NaN or Inf:
//
//     = +inf (4 lanes)  !       `warp_sum(s)`
//     = 92.92735290527344       `x[labels[r]]`
//     = +inf (4 lanes)  !       `expf(x[labels[r]])`
//     = NaN (4 lanes)  !        `expf(x[labels[r]]) / s`
//     = NaN (1 lanes)  !        `-logf(p)`
//
// Row 1's label logit is 92.93, so the division is inf / inf.
//
// A row that ends in Inf instead
//
// The same trace of warp 0, row 0 (captures/13_naive_trace_w0.json,
// captures/14_naive_lines_w0.txt):
//
//     = 86.860595703125         `x[labels[r]]`
//     = 5.285394639796309e+37   `expf(x[labels[r]])`, finite
//     = 0.0                     `expf(x[labels[r]]) / s`, finite / inf
//     = +inf (1 lanes)  !       `-logf(p)`
//
// Its label logit is below 88.72, so p underflows to exactly 0 and the
// loss is +inf. A hunt for NaN alone would blame the division here. Look
// for the first non-finite value of either kind, as nan_inf.first does.
//
// Two limits. A capture is one warp, and a loop of more than 256
// iterations keeps its first and last 32 and folds the middle (this one
// runs 128). And nan_inf counts an intended -INFINITY like any other.

// ============================================================================
// 4. The fix, and what it costs
// ============================================================================
//
// xent_lse subtracts the row's max m first and computes the loss as
// log(sum_j exp(x[j] - m)) - (x[label] - m). Every exponent is then at most
// 0, so every term is in (0, 1] and the largest is exactly 1, which keeps
// 1 <= s <= 4096 and nothing can overflow. The parentheses in the last
// line matter. When x[label] and m are within a factor of 2 of each other,
// as on the drifted logits, x[label] - m is exact (Sterbenz's lemma), and
// otherwise it rounds at the size of their difference. The other order,
// (m + log s) - x[label], would round at a magnitude of about 98, where one
// ulp is 2^-17, about 7.6e-6. The price is a second pass over the row, for
// the max.

__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

// B: the same, but log-sum-exp: log(sum_j exp(x[j] - m)) - (x[label] - m).
extern "C" __global__ void __launch_bounds__(256)
xent_lse(const float* __restrict__ logits, const int* __restrict__ labels,
         float* __restrict__ loss, int rows) {
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (r >= rows) return;
    const float* x = logits + (size_t)r * V;
    float m = x[lane];
    for (int j = lane + 32; j < V; j += 32) {
        m = fmaxf(m, x[j]);                     // pass 1: the row's max
    }
    m = warp_max(m);
    float s = 0.0f;
    for (int j = lane; j < V; j += 32) {
        s += expf(x[j] - m);                    // pass 2: every term in (0, 1]
    }
    s = warp_sum(s);                            // 1 <= s <= 4096
    if (lane == 0) {
        loss[r] = logf(s) - (x[labels[r]] - m);
    }
}

// The same drifted logits
//
// run {function: "xent_lse", plan: "drifted"} passes with no NaN and no
// Inf, and max_abs 5.7e-06 against the same list
// (captures/15_lse_drifted.json). The host's float64 losses on the drifted
// inputs are themselves within 6e-6 of that list, as the plan's header
// says. The trace of warp 1 holds 38501 records, both passes
// (captures/16_lse_trace.json), and trace_explain's verdict on it is "OK",
// the kernel completed with no NaN or Inf (captures/17_lse_explain.json).
//
// Same math, different floating point
//
// On the healthy logits xent_lse passes too, but its output has another
// digest than xent_naive's (captures/18_lse_healthy.json against
// captures/08_naive_healthy.json). xent_naive matched the float64 list
// exactly (n_diff 0), while xent_lse differs in 5 rows by at most 1.9e-6.
// Each of the three rows the reply lists is one ulp off, for example row 3
// at 15.179533004760742 against 15.179533958435059.
//
// What the fix costs
//
//     run {function, shape: "batch", bench: true, sol: {bytes: 67108864}}
//
// times each kernel on 4096 rows, 64 MB of logits. `sol` gives the bytes
// the kernel must move, so the reply can set the time against the GPU's
// memory bandwidth (lesson 01-02). xent_naive takes about 262 us, 85% of
// the L4's 300 GB/s (captures/19_lse_bench_naive.json), and xent_lse about
// 284 us, 79% (captures/20_lse_bench.json). The medians are 262.1 and
// 284.7 us, so the fix costs about 22.5 us, or 9% (22.5 / 262.1). What the
// fix adds is pass 1, the max. It reads each row a second time, which
// mostly comes back from cache, since from DRAM it would double the bytes
// and so about double the time. It also adds a compare (FMNMX) per element
// and the warp_max at its end, and pass 2 adds the subtraction x[j] - m.
// These captures do not say how the 9% splits between the second read and
// those instructions. A ktime of each kernel (part 04) can tell, for
// example by showing whether pass 2's loads wait less than pass 1's.
//
// The exponential is not part of the price, because xent_naive calls expf
// on every element too, and both kernels pay for it alike:
//
//     sass_provenance {function: "xent_lse", key: "p:138", opcodes: true}
//
// lists the rows of part p:138, expf(x[j] - m), by opcode
// (captures/21_lse_sass_expf.txt):
//
//     FFMA 8, FADD 4, FFMA.RM 4, FFMA.SAT 4, IMAD.SHL.U32 4, MUFU.EX2 4,
//     IMAD.MOV.U32 2
//
// The loop is unrolled 4 times, so each element costs one MUFU.EX2 (the
// unit that computes 2^x) and the range reduction around it: two FFMA, an
// FADD, an FFMA.SAT, an FFMA.RM and a shift into the exponent field. That
// is what one expf costs in either kernel, so it is the cost of computing
// a softmax at all, not of making it safe.

// ============================================================================
// 5. Try it
// ============================================================================
//
// - Diff the other way, trace_explain {id: <A's trace>, against: <B's>}.
//   Expect the same threads and line, with A and B swapped.
// - Trace warp 1 (channel 0, t = 32 to 63) of both convolutions and diff
//   them. No window there reaches x[c][0], so expect "identical", with the
//   changed test still listed apart.
// - Rewrite B's test as `k <= t`. The values stay the same, but now the
//   changed part's text shares nothing with A's, and the verdict should not
//   move.
// - Start m at -INFINITY instead of x[lane] in xent_lse and trace it again.
//   Expect nan_inf to name that line, the -INFINITY itself. The trace
//   reports every non-finite value, and an intended one is easy to tell
//   apart.
// - Shift the drifted logits to a mean of -200 and run xent_naive. Every
//   expf underflows to 0, so s = 0, and 0 / 0 is NaN in every row.
// - Mask a whole row (every logit -inf). Then m = -inf, and x - m =
//   -inf - (-inf) = NaN even in xent_lse. The trace finds that one too.
