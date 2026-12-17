// TUTORIAL: warp_timeline. Warp timeline: decode attention over a KV cache.
//
// 4 warps per (head, sequence) run an online softmax over the KV cache.
// Start at chapter 1 below. To start over, reset the version chip to "original".
// 1 look 2 check 3 capture 4 trips 5 bracket 6 tail 7 two keys 8 next

#define D 128     // 32 lanes x 4 values
#define WARPS 4   // warp w takes keys w, w + 4, w + 8, ...

// log2(e) / sqrt(D), so the softmax can use exp2 (one MUFU.EX2).
#define Q_SCALE (1.44269504f * 0.08838835f)

__device__ __forceinline__ float4 load4(const float* p) {
    return *reinterpret_cast<const float4*>(p);
}

// The 5-shuffle butterfly that chapter 5 brackets.
__device__ __forceinline__ float score(float4 q, float4 k) {
    float s = fmaf(q.w, k.w, fmaf(q.z, k.z, fmaf(q.y, k.y, q.x * k.x)));
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 4);
    s += __shfl_xor_sync(0xffffffffu, s, 2);
    s += __shfl_xor_sync(0xffffffffu, s, 1);
    return s;
}

// Online softmax state: running max m, sum l, weighted sum acc.
struct Softmax {
    float m, l;
    float4 acc;
};

__device__ __forceinline__ void step(Softmax& st, float s, float4 v) {
    const float m = fmaxf(st.m, s);
    const float c = exp2f(st.m - m);
    const float p = exp2f(s - m);
    st.l = fmaf(st.l, c, p);
    st.acc.x = fmaf(p, v.x, st.acc.x * c);
    st.acc.y = fmaf(p, v.y, st.acc.y * c);
    st.acc.z = fmaf(p, v.z, st.acc.z * c);
    st.acc.w = fmaf(p, v.w, st.acc.w * c);
    st.m = m;
}

// Merge the 4 warps' states through shared memory.
__device__ __forceinline__ void merge(const Softmax& st, float* o) {
    __shared__ float m4[WARPS], l4[WARPS];
    __shared__ __align__(16) float acc4[WARPS][D];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) {
        m4[warp] = st.m;
        l4[warp] = st.l;
    }
    reinterpret_cast<float4*>(acc4[warp])[lane] = st.acc;
    __mark__("keys done");   // the mark Warp timeline places in its header
    __syncthreads();
    const int t = threadIdx.x;
    float m = m4[0];
    for (int w = 1; w < WARPS; ++w) m = fmaxf(m, m4[w]);
    float l = 0.f, a = 0.f;
    for (int w = 0; w < WARPS; ++w) {
        const float f = exp2f(m4[w] - m);
        l = fmaf(l4[w], f, l);
        a = fmaf(acc4[w][t], f, a);
    }
    o[t] = a / l;
}

// The __ref__ twin's code, sharing nothing with the kernel.
__device__ float dot(const float* x, const float* y) {
    float s = 0.f;
    for (int d = 0; d < D; ++d) s = fmaf(x[d], y[d], s);
    return s;
}

__device__ void reference(const float* qr, const float* kr, const float* vr,
                          int stride, int len, float* o, int lane) {
    const float scale = 1.f / sqrtf((float)D);
    float m = -INFINITY;
    for (int j = 0; j < len; ++j)
        m = fmaxf(m, dot(qr, kr + j * stride) * scale);
    float l = 0.f, a[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < len; ++j) {
        const float p = expf(dot(qr, kr + j * stride) * scale - m);
        const float* vj = vr + j * stride + 4 * lane;
        l += p;
        for (int i = 0; i < 4; ++i) a[i] += p * vj[i];
    }
    for (int i = 0; i < 4; ++i) o[4 * lane + i] = a[i] / l;
}

// Sequence b uses its first seq_lens[b] keys.
extern "C" __global__ void __launch_bounds__(128)
decode_attention(const float* __restrict__ q, const float* __restrict__ k,
                 const float* __restrict__ v,
                 const int* __restrict__ seq_lens, float* __restrict__ out,
                 int L) {
    const int h = blockIdx.x, b = blockIdx.y, H = gridDim.x;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int len = seq_lens[b];
    const int row = b * H + h;
    const int stride = H * D;
    const float* kb = k + (size_t)b * L * stride + h * D;
    const float* vb = v + (size_t)b * L * stride + h * D;
    // __ref__: the twin builds the first branch, the kernel the empty else.
    __ref__ {
        if (warp == 0) reference(q + row * D, kb, vb, stride, len,
                                 out + row * D, lane);
        return;
    } else {
    }

    const float* kp = kb + 4 * lane;
    const float* vp = vb + 4 * lane;
    float4 qv = load4(q + row * D + 4 * lane);
    qv = make_float4(qv.x * Q_SCALE, qv.y * Q_SCALE, qv.z * Q_SCALE,
                     qv.w * Q_SCALE);

    // The test is a warp vote; chapter 1c shows what it saves.
    Softmax st = {-INFINITY, 0.f, make_float4(0.f, 0.f, 0.f, 0.f)};
#pragma unroll 1
    for (int j = warp; __all_sync(0xffffffffu, j < len); j += WARPS) {
        const float4 kj = load4(kp + j * stride);
        const float4 vj = load4(vp + j * stride);
        step(st, score(qv, kj), vj);
    }
    merge(st, out + row * D);
}

// Two keys per trip; chapter 7 times it against decode_attention.
extern "C" __global__ void __launch_bounds__(128)
decode_attention_2keys(const float* __restrict__ q,
                       const float* __restrict__ k,
                       const float* __restrict__ v,
                       const int* __restrict__ seq_lens,
                       float* __restrict__ out, int L) {
    const int h = blockIdx.x, b = blockIdx.y, H = gridDim.x;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int len = seq_lens[b];
    const int row = b * H + h;
    const int stride = H * D;
    const float* kb = k + (size_t)b * L * stride + h * D;
    const float* vb = v + (size_t)b * L * stride + h * D;
    __ref__ {
        if (warp == 0) reference(q + row * D, kb, vb, stride, len,
                                 out + row * D, lane);
        return;
    } else {
    }

    const float* kp = kb + 4 * lane;
    const float* vp = vb + 4 * lane;
    float4 qv = load4(q + row * D + 4 * lane);
    qv = make_float4(qv.x * Q_SCALE, qv.y * Q_SCALE, qv.z * Q_SCALE,
                     qv.w * Q_SCALE);
    Softmax st = {-INFINITY, 0.f, make_float4(0.f, 0.f, 0.f, 0.f)};
    int j = warp;
#pragma unroll 1
    for (; __all_sync(0xffffffffu, j + WARPS < len); j += 2 * WARPS) {
        const float4 k0 = load4(kp + j * stride);
        const float4 k1 = load4(kp + (j + WARPS) * stride);
        const float4 v0 = load4(vp + j * stride);
        const float4 v1 = load4(vp + (j + WARPS) * stride);
        const float s0 = score(qv, k0), s1 = score(qv, k1);
        step(st, s0, v0);
        step(st, s1, v1);
    }
    if (__all_sync(0xffffffffu, j < len))          // an odd key left
        step(st, score(qv, load4(kp + j * stride)), load4(vp + j * stride));
    merge(st, out + row * D);
}


/* Chapter 1. Look first: one key in SASS, and a warp vote

   1a. Click kp in "const float4 kj = load4(kp + j * stride);" to light the rows of that address.
       Press Esc, then click the line inside load4. Its rows are the kernel's three
       LDG.E.128.CONSTANT loads, q's before the loop and K's and V's inside it.
   1b. The card marked "↺ loop" is one key: two loads, the products, five SHFL.BFLY with their
       FADDs (the butterfly), two MUFU.EX2 (the softmax step), and the loop's VOTE and BRA.
   1c. Try it. Replace __all_sync(0xffffffffu, j < len) with j < len and build (Ctrl+Enter).
       The count beside each __shfl_xor_sync line rises above 2, because ptxas can no longer
       prove the warp is whole and adds a BRA.DIV check and a WARPSYNC slow path. Undo (Ctrl+Z)
       and build again.
   1d. In Execution > Warp timeline press "Check capture plan" (no GPU) to see what a capture
       would cost and the mark it placed, __mark__("keys done") in merge().
*/

/* Chapter 2. Run it and check it against the reference [GPU]

   2a. In Execution > Overview, press run.
   2b. Each __ref__ block states a reference that computes out the textbook way in one warp.
       Open "ref" at the top: nothing is pinned, so "Compare vs ref" uses this source's
       reference, and builds it if it is not built yet. Press "Compare vs ref". The strip
       should read "outputs ✓ within tolerance" and call the kernel FASTER. The plan allows a
       small difference, because the reference adds the keys in another order.
*/

/* Chapter 3. Where the time goes: the first capture [GPU]

   3a. Drag the bar above the Execution pane up for room. In Warp timeline keep Detailed waits,
       "Every wait" and "⚑ marks", and press "Capture Warp timeline".
   3b. The header leads with "⚑ keys done", when the median warp finished its keys. Set beside
       the "median warp" chip above the card, it shows that nearly all of a warp's life is the
       loop.
   3c. Yet the top waits may be once-per-warp ones, such as the first loads and the BAR.SYNC in
       merge(). In "All top waits" a wait in the loop says "last", because "In loops" keeps
       only a loop's last trip by default ("last iteration").
   3d. "Timeline only" over the rows hides everything but the timeline, and "full window" gives it
       the whole browser window. Esc undoes either. "fold gaps", under View options, draws a
       stretch with no stamp as a narrow break. Turn it off to see the true scale.
*/

/* Chapter 4. Every trip of the loop [GPU]

   4a. Chapter 3's capture already times the whole loop. On each warp's row a blue box runs from
       the clock just before the warp entered the loop to its last trip, and its label says how
       many trips came before the last one and how long they took. Set that beside the "median
       warp" chip.
   4b. To see the wait of each trip, set "In loops" to "early + recent (ring)" in the capture
       settings and capture again. In All top waits, the FMUL inside the loop waits for K's
       LDG.E.128.CONSTANT, now over every trip the ring kept instead of the last one only.
   4c. Click that bar. The SASS pane lights the FMUL, and a tip says WHERE, ON WHAT and HOW LONG.
   4d. The bar over the rows now has an "iteration" menu. Step through its "kept firing" choices
       to draw one kept firing of each timed row at a time. Once the ring has wrapped, each row
       keeps its own firings, so one choice is not always the same trip for every row. Every trip
       reads keys no earlier trip has read, so K's wait shows in each firing of the FMUL.
*/

/* Chapter 5. A bracket around the butterfly [GPU]

   5a. In the loop, click the ⚑ cell of the first SHFL.BFLY, choose "Begin bracket here…" and
       name it butterfly, press Enter, then click the ⚑ cell of the FADD after the fifth
       SHFL.BFLY.
   5b. Capture again. The BRACKET row times the five dependent shuffle-adds, the kernel's own
       chain, which you can set beside chapter 4's wait for K.
*/

/* Chapter 6. The tail: warp lifetimes, the activity graph and one SM [GPU]

   6a. Choose Warp lifetimes and capture. On a GPU that holds all 256 CTAs at once, the Activity
       graph starts full and falls as short sequences end, and its long tail is the longest ones
       running alone.
   6b. Try it. In Execution > Plan change seq_lens' lo = 256 to lo = "L" and capture again.
       With equal work the graph should stay full almost to the end. Change lo back.
   6c. Find who runs last. Under View options press "tail 10%": the view zooms to the last tenth
       of the kernel on the run's clock, puts the latest warps first, and turns on "rows in zoom",
       which hides the warps that had already finished, and turns off "fold gaps". "reset zoom"
       goes back to the whole time range, but the order, the rows and "fold gaps" stay as "tail
       10%" set them.
   6d. Type 0-1 in the "SM" box to keep two SMs, and read in which order their warps ended. Clear
       the box to see every SM again. None of this runs the kernel again.
*/

/* Chapter 7. Two keys per trip [GPU]

   7a. In Execution > Timing press "Time against…", pick decode_attention_2keys, tick
       "A's outputs must equal B's" and press "Time both in one dispatch". Read "A is … %
       faster than B" (or slower) beside its noise, and "✓ outputs on your inputs" for the match.
   7b. Click "make active" above decode_attention_2keys and capture with Detailed waits. Each
       warp's loop box counts about half as many trips as in chapter 4, because each trip now
       takes two keys.
*/

/* Chapter 8. Where to go next

   The header's kernel picker lists the tutorials this workspace holds, and New kernel (Alt+N)
   offers every one under Tutorials. inline_sass_tour's chapter 8 reads the Warp timeline of
   hand-written SASS.
*/
