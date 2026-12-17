// TUTORIAL: ref_twins_diffs. References, twins and diffs: GELU two ways.
// GPT-2's tanh GELU on MUFU.TANH vs its __ref__ twin, PyTorch's exact erf GELU.
// Start at chapter 1 below. Reset: version menu (▾), "reset" on "original".
// 1 look, 2 compare*, 3 tolerance*, 4 trace*, 5 pins, 6 diffs, 7 A vs B*, 8 next (*GPU)

#define K0 0.7978845608f  // sqrt(2 / pi)
#define K1 0.044715f

// The exact GELU: the __ref__ twin's.
__device__ __forceinline__ float gelu_exact(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.70710678f));
}

__device__ __forceinline__ float tanh_approx(float u) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(u));  // one MUFU.TANH
    return t;
}

// The tanh GELU, the same math as gelu_tanh's __sass__ block.
__device__ __forceinline__ float gelu_tanh_form(float v) {
    const float h = 0.5f * v;
    return fmaf(h, tanh_approx(K0 * fmaf(K1 * v, v * v, v)), h);
}

extern "C" __global__ void __launch_bounds__(256)
gelu_tanh(const float* __restrict__ x, float* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    __ref__ {
        y[i] = gelu_exact(v);
    } else {
        const float u = K0 * fmaf(K1 * v, v * v, v);
        // A probe: nothing reads t, so only a CUDA trace builds both paths.
        [[maybe_unused]] float t;
        __trace_diff__(in(u), out(t)) {
            t = tanh_approx(u);               // path A: the GPU's tanh
        } else {
            t = tanhf(u);                     // path B: the C library's
        }
        __sass__(in(v), in(u), out(g = y[i])) {
            MUFU.TANH V_tanh, $u              // tanh(u), the GPU's way
            FMUL V_half, $v, 0.5              // h = x / 2, meanwhile
            FFMA $g, V_half, V_tanh, V_half   // y = h * tanh(u) + h
        } else {
            const float h = 0.5f * v;
            y[i] = fmaf(h, tanh_approx(u), h);
        }
    }
}

// gelu_tanh with float4 loads and stores. n must be a multiple of 4.
extern "C" __global__ void __launch_bounds__(256)
gelu_tanh_vec4(const float4* __restrict__ x, float4* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n / 4) return;
    const float4 v = x[i];
    __ref__ {
        y[i] = make_float4(gelu_exact(v.x), gelu_exact(v.y), gelu_exact(v.z), gelu_exact(v.w));
    } else {
        y[i] = make_float4(gelu_tanh_form(v.x), gelu_tanh_form(v.y),
                           gelu_tanh_form(v.z), gelu_tanh_form(v.w));
    }
}

/* Chapter 1. Look first: one source, two kernels

   1a. You build the __ref__ block's else. Its first branch is this source's reference, built
       when something compares against it. Open "ref" near the header's right end: nothing is
       pinned, so "Compare vs ref" uses the source's reference. "Pin source's ref" pins it, and you
       can also pin an older version or another kernel in the file/project from that panel or
       History. A build never changes what you pinned.
   1b. Hover the MUFU.TANH line of the __sass__ block. Its SASS row lights up, on pipe xu. The
       __trace_diff__ lines have no rows (chapter 4 says why).
   1c. Tick "diff" in the SASS pane's header. Red − rows are the twin's alone, its erf
       polynomial. Green + rows are this kernel's, MUFU.TANH among them. ≈ rows differ only in
       the registers underlined, and ↕ rows moved. Untick "diff".
*/

/* Chapter 2. Compare vs ref [GPU]

   2a. Open "ref" and press "Compare vs ref". Both kernels run on the same inputs.
       "outputs ✗ different", because the tanh form is not the exact GELU, and "perf: no call",
       because a faster wrong answer is no win.
   2b. Click "outputs ✗ different". Under "why it failed", max_abs_diff is the largest difference.
       In float64 the tanh form's own worst error is about 0.00047, near |x| = 2.70; the GPU's
       MUFU.TANH adds its own.
*/

/* Chapter 3. A tolerance, and what it can vouch for [GPU]

   3a. In Execution > Plan set atol = 1e-3 and press Compare vs ref again. The outputs chip
       reads "? unverified", and its hover says only 65536 of the 25165824 elements of y were
       compared. A compare checks a window of 65,536 values and only hashes the rest, and a
       hash can say "the same" but never "close".
   3b. Set T = 16 under [dims], so all 49,152 values fit the window, and compare again:
       "outputs ✓ within tolerance", and the perf chip gets a call. Only
       "outputs ✓ identical" means equal bits.
   3c. Set T back to 8192 and atol back to 0.0.
*/

/* Chapter 4. Lane by lane: the CUDA trace checks [GPU]

   4a. In Execution > Overview open the "CUDA trace checks" box. Block 0 is the __trace_diff__
       and block 1 the __sass__ block. Choose "block 1 only" and press "CUDA trace": the
       kernel runs against a twin with every block replaced by its else, and the CUDA trace tab
       answers "identical" in all 32 lanes of warp 0.
   4b. Choose "block 0 only" and trace again: "values differ". The rows of t marked
       [reference] and [actual] hold path B's and path A's values, and the FIRST DIVERGENCE
       line gives the first differing lane's two values in full.
   4c. "every __sass__ block vs its else (2)" runs both checks in one capture.
   4d. A normal build drops the probe, because nothing reads t, so it can stay for good.
*/

/* Chapter 5. What a pin follows

   5a. Open "ref" and press "Pin this version". The panel reads "pinned inline SASS all", so a
       compare would now hold the kernel to itself.
   5b. Make an edit and press Build. The version you pinned stays the reference until you unpin it.
   5c. Press "Unpin", then build again. Nothing is pinned, and builds leave it so.
       "Compare vs ref" now compares against the source's reference again.
       "Pin source's ref" pins that reference by hand.
       "source ref (else)" in Execution's compare selector compares against it whatever
       is pinned, and never pins it.
   5d. In the version menu choose "reset" on the "original" row to restore the source.
*/

/* Chapter 6. States and the Diff pane

   6a. In the __sass__ block move the FMUL line above MUFU.TANH, and build. The two SASS rows
       trade places, because the scheduler keeps the order you write.
   6b. In the version menu choose "Compare with a state…", then "★ original" under Bookmarks.
       The header reads "B ★ original", the Source pane shows your edit as a diff, and the SASS
       pane's "diff" compares with B: one row ↕ moved and two ≈ rows that differ in registers.
   6c. Untick the header's compare box. Open Diff in the pane bar, keep Versions, choose
       "Against now", and press ◀ to step back one saved version at a time.
   6d. Reset to "original".
*/

/* Chapter 7. One kernel against another, in one dispatch [GPU]

   7a. In Execution > Timing press "Time against…", pick gelu_tanh_vec4, tick "A's outputs
       must equal B's", and press "Time both in one dispatch". The card gives each median and
       how A compares with B beside the noise. Its green "outputs" chip says every output has
       the same bits, since only the loads and stores differ.
*/

/* Chapter 8. Next: inline_sass_tour, the first tutorial, writes parts of a matmul in SASS. */
