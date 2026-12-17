// TUTORIAL: plans_timing. Launch plans and timing: RMSNorm.
//
// RMSNorm over rows of H = 4096 floats is memory-bound, so it teaches launch plans and honest
// timing. Start at chapter 1. The ▾ beside the version name resets to "original".
// 1 plan, 2 bytes in flight, [GPU] 3 check, 4 Perf, 5 L2, 6 SOL, 7 A vs B, 8 Power, 9 builds,
// 10 sweep

// The CTA-wide sum of v, returned to every thread; blockDim.x is a multiple of 32.
__device__ float block_sum(float v) {
    __shared__ float part[32];                 // one partial sum per warp
    for (int o = 16; o > 0; o /= 2) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = v;
    __syncthreads();
    v = threadIdx.x % 32 < blockDim.x / 32 ? part[threadIdx.x % 32] : 0.0f;
    for (int o = 16; o > 0; o /= 2) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The reference: thread 0 sums the squares in double.
__device__ void row_ref(const float* xr, const float* w, float* yr, int H,
                        float eps) {
    __shared__ double total;
    if (threadIdx.x == 0) {
        double s = 0.0;
        for (int h = 0; h < H; ++h) s += (double)xr[h] * xr[h];
        total = s;
    }
    __syncthreads();
    const double r = 1.0 / sqrt(total / H + eps);
    for (int h = threadIdx.x; h < H; h += blockDim.x)
        yr[h] = (float)(xr[h] * r * w[h]);
}

// One CTA per row.
extern "C" __global__ void __launch_bounds__(1024)
rmsnorm(const float* __restrict__ x, const float* __restrict__ w,
        float* __restrict__ y, int H, float eps) {
    const float* xr = x + (size_t)blockIdx.x * H;      // this CTA's row
    float* yr = y + (size_t)blockIdx.x * H;
    // The first branch builds as the reference twin (chapter 3); the else branch is the kernel.
    __ref__ {
        row_ref(xr, w, yr, H, eps);
    } else {
        float ss = 0.0f;
        for (int h = threadIdx.x; h < H; h += blockDim.x)
            ss += xr[h] * xr[h];
        const float r = rsqrtf(block_sum(ss) / H + eps);
        for (int h = threadIdx.x; h < H; h += blockDim.x)
            yr[h] = xr[h] * r * w[h];
    }
}

// rmsnorm with float4 loads and stores; H must be a multiple of 4.
extern "C" __global__ void __launch_bounds__(1024)
rmsnorm_vec4(const float* __restrict__ x, const float* __restrict__ w,
             float* __restrict__ y, int H, float eps) {
    const size_t row = (size_t)blockIdx.x * H;
    const float4* xr = reinterpret_cast<const float4*>(x + row);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* yr = reinterpret_cast<float4*>(y + row);
    __ref__ {
        row_ref(x + row, w, y + row, H, eps);
    } else {
        float ss = 0.0f;
        for (int i = threadIdx.x; i < H / 4; i += blockDim.x) {
            const float4 v = xr[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float r = rsqrtf(block_sum(ss) / H + eps);
        for (int i = threadIdx.x; i < H / 4; i += blockDim.x) {
            const float4 v = xr[i], g = w4[i];
            yr[i] = make_float4(v.x * r * g.x, v.y * r * g.y,
                                v.z * r * g.z, v.w * r * g.w);
        }
    }
}

/* Chapter 1. The launch plan

   1a. Open Execution > Plan. The line above the editor sums up rmsnorm's plan: "shape decode
       (of 5: decode, prefill, T64, T512, T4096) · grid (T, 1, 1) · block 256×1×1 · 3 buffers",
       then how a run is checked. Hover any key in the editor for help and an example.
   1b. grid and each buffer's shape are expressions over [dims], so a new T resizes the launch
       and every buffer without a rebuild. [shapes.decode] is 16 rows, [shapes.prefill] 8192,
       [sweep] adds T64, T512 and T4096, and default_shape picks the one a run, Perf or Power
       launches. Seeded fills give every run on every GPU the same inputs.
*/

/* Chapter 2. Bytes in flight

   2a. Hover xr[h] in "ss += xr[h] * xr[h];". In the SASS pane the bytes column (its header
       reads B in flight when it has room) shows 128 after the LDG.E and is empty after the
       FFMA that waits for it: a whole round trip to memory per trip. In a pane narrower than
       about 720 px, click "+B in flight" at the right of the column headers.
   2b. Click rmsnorm in the path at the top of the page and pick rmsnorm_vec4. Hover xr[i] in
       "const float4 v = xr[i];": its LDG.E.128 moves 512 bytes per warp. On a Blackwell GPU
       nvcc unrolls the loop four times: in the next block marked loop, the bytes column climbs
       512, 1024, 1536, 2048 before the first FMUL waits.
   2c. Memory delivers at most bytes in flight over round-trip time (Little's law), so at 16
       rows rmsnorm_vec4 should win clearly. With thousands of rows DRAM bandwidth caps both.
       Pick rmsnorm again in the path: chapters 3 to 9 time it.
*/

/* Chapter 3. Checked against the reference                                            [GPU]

   [GPU] steps run a kernel briefly; with no GPU connected their buttons are grey or absent.

   3a. Open "ref" near the right end of the header: the Reference panel lists this source's
       reference, the twin built from the __ref__ block's first branch, which compares use.
   3b. Open Execution > Overview. The "compare" menu beside the verbs starts on "source ref
       (else)", marked "(tutorial default)". Press "run". The strip at the top of the Execution
       pane shows a green "PASS" followed by "vs" and the reference's name, and the Overview's
       result line reads "outputs within tolerance".
   3c. A check judges only what comes back, by default 4,096 values per buffer, and a float
       kernel never matches a double reference bit for bit. So the plan's readback line brings
       back up to 32 rows, all of decode; without it the check fails closed.
   3d. Click "H5" at the right end of the Execution tabs: the H5 pane opens on this run's file.
       Pick y in the list on the left. It opens on "|Δ|", where the two sides differ, so switch
       it to "value" and press "Stats". Expect mean near 0 and std near 1, because RMSNorm
       scales each row to an RMS of 1 and w is 1 ± 0.1.
   3e. Press "Diff". A is y's reference and B its value, with the plan's atol and rtol marked
       "run's tolerance". Press "compare": the badge reads "within tolerance", and the table
       below lists the worst elements with A, B and |Δ|. Back in Execution > Overview, set the
       "compare" menu to "off" before you go on.
*/

/* Chapter 4. Perf: a median and its spread                                            [GPU]

   4a. Open Execution > Timing and press Perf. The Kernel time card leads with the median, and
       its pill reads steady, some noise or noisy from the CV. Trust the median: a few slow
       launches move the mean, not it. Each sample includes the launch itself, which is a large
       share at decode.
   4b. Open "Perf & power settings", tick "Every launch's time" and press Perf again. The
       Launch times card draws every launch, the warm-ups shaded. Expect them to be faster,
       because x is still in the L2. Untick "Every launch's time" again.
*/

/* Chapter 5. The L2 before each sample                                                [GPU]

   5a. In "Perf & power settings", "L2 before each sample" reads "Cold: cleaned before each
       sample". Choose "Warm: one untimed run before each sample" and press Perf: decode's half
       a megabyte fits in the L2, so expect a lower median. Execution > Plan now holds
       bench = { l2_start = "warm" }, because the form writes the plan that Perf reads.
   5b. "Dirty: dirty data before each sample" makes the kernel write back someone else's data
       first, so expect the slowest median. The honest choice matches what runs before RMSNorm.
       Choose Cold again.
*/

/* Chapter 6. Prefill and the speed of light                                           [GPU]

   6a. In Execution > Plan change default_shape to "prefill"; the line under the editor reads
       "saved · plan ok". Press Perf in Execution > Timing: 8192 rows, 268 MB to move.
   6b. On the Speed of light card, type 0 in FP32 and in BF16 Tensor and the "Partial estimate"
       line goes away. The headline gives "% estimated SOL" against "90% assumed achievable".
       Over 100 % can happen, because y's last writes still sit in the L2 when the timer stops.
       At decode, expect only a few percent: 16 CTAs are bound by latency, not bandwidth.
*/

/* Chapter 7. One kernel against another, in one dispatch                              [GPU]

   7a. Two Perf presses may land on two boards, so press "Time against…" instead. Pick
       rmsnorm_vec4 under "B time against", choose decode as B's shape, tick "A's outputs must
       equal B's" and press "Time both in one dispatch". The card gives the paired verdict next
       to the noise and a green "✓ outputs on your inputs" mark. Expect rmsnorm_vec4 to win by a
       wide margin.
   7b. With prefill as B's shape the card says "no call": only 32 rows came back and the two
       kernels' bits differ, so nothing vouches for the rest.
*/

/* Chapter 8. A sustained run: Power                                                   [GPU]

   8a. With prefill still the default shape, press Power. The kernel runs back to back for a
       few seconds, each launch writing back the previous one's y, so expect a median above
       chapter 6's. On the Power & clocks card, expect the time per launch to stay flat while
       the SM clock steps: DRAM sets this kernel's pace. A server that cannot capture power shows no
       Power button.
*/

/* Chapter 9. After each build                                                         [GPU]

   9a. In the Source pane's header (or under its ⋯), switch on auto and set the menu beside it,
       which reads "build only", to "time": every build auto starts is now followed by a Perf.
   9b. Replace rmsnorm's first loop with this one, which needs H to be a multiple of
       4 * blockDim.x:

           for (int h = threadIdx.x; h < H; h += 4 * blockDim.x) {
               const float a = xr[h], b = xr[h + blockDim.x];
               const float c = xr[h + 2 * blockDim.x], d = xr[h + 3 * blockDim.x];
               ss += a * a; ss += b * b; ss += c * c; ss += d * d;
           }

       Auto builds it and times it. The new loop's bytes column climbs 128, 256, 384, 512 before
       the first FFMA waits.
   9c. Each thread adds the same values in the same order, so y keeps its bits. Press "Time
       against…", pick the state you built from under "rmsnorm at a saved state" (the v_ name
       the header showed before this build), choose
       prefill as B's shape, tick "A's outputs must equal B's" and press "Time both in one
       dispatch". "✓ outputs on your inputs" shows at prefill too, and A should be faster.
   9d. The Bench ledger under the Kernel time card lists each timed run with its GPU. Switch auto
       off and set that menu back to what it read, default_shape back to "decode",
       and undo the loop and build to drop the edit.
*/

/* Chapter 10. Every shape in one request: the sweep                                   [GPU]

   10a. Open Execution > Sweep. Its chips are the plan's points: decode and prefill from
        [shapes], then T64, T512 and T4096, which [sweep]'s product makes. Under "Kernels" tick
        rmsnorm_vec4 beside rmsnorm, so the count reads "5 of 5 on · 10 rows". Leave
        "Reference" at "none" and press "Run sweep".
   10b. The table has a row per kernel and point, with Kernel and T columns beside "State" and
        "Time (µs)". State reads unverified, because the plan has no expected values: a sweep
        times every point, and chapter 3's check is what vouches for the outputs.
   10c. Press "Chart". "Time against T" draws one line per kernel against T. Read it with
        chapter 2c: bytes in flight decide the small shapes, and DRAM bandwidth the large ones.
   10d. Press "Grid": one grid per kernel, T down the side. Press a cell to see its row under
        the grids.
*/
