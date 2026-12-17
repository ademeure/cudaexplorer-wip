// TUTORIAL: cuda_sass_trace. CUDA trace and SASS trace: a cross-entropy loss.
//
// A loss that returns inf, and the two traces that find why. Start at chapter 1 below the
// kernel. Reset: "original" in the version name's menu.
// 1 SASS 2 check 3 CUDA trace 4 SASS trace 5 fix 6 compare 7 data 8 next

#include <math_constants.h>

// The reference, in double with the row max subtracted.
__device__ double row_loss_ref(const float* z, int label, int V, int lane) {
    double m = -CUDART_INF;
    for (int j = lane; j < V; j += 32) m = fmax(m, (double)z[j]);
    for (int o = 16; o > 0; o /= 2)
        m = fmax(m, __shfl_xor_sync(0xffffffffu, m, o));
    double s = 0.0;
    for (int j = lane; j < V; j += 32) s += exp((double)z[j] - m);
    for (int o = 16; o > 0; o /= 2) s += __shfl_xor_sync(0xffffffffu, s, o);
    return m + log(s) - (double)z[label];
}

// One warp per row.
extern "C" __global__ void __launch_bounds__(256)
xent_loss(const float* __restrict__ logits, const int* __restrict__ labels,
          float* __restrict__ loss, int R, int V) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= R) return;
    const float* z = logits + (size_t)row * V;
    // __ref__ builds the reference twin; you run the else branch.
    __ref__ {
        const double ref = row_loss_ref(z, labels[row], V, lane);
        if (lane == 0) loss[row] = (float)ref;
    } else {
        float s = 0.0f;
        for (int j = lane; j < V; j += 32)
            s += expf(z[j]);
        for (int o = 16; o > 0; o /= 2)
            s += __shfl_xor_sync(0xffffffffu, s, o);
        const float lse = logf(s);
        if (lane == 0) loss[row] = lse - z[labels[row]];
    }
}

/* Chapter 1. Look first: the loop and the warp sum in SASS (no GPU)

   1a. In the else branch, hover expf in "s += expf(z[j]);". The SASS pane lights pairs of an
       FMUL.FTZ by log2(e) and a MUFU.EX2: fast math (Fast math in Execution > Compiler)
       computes expf(x) as 2 to the power x * log2(e).
   1b. The SASS pane's footer counts 58 op for expf, so 29 MUFU.EX2: the loop is unrolled 16
       times, plus copies of 8, 4 and 1 for the leftover trips.
   1c. Hover __shfl_xor_sync: five SHFL.BFLY rows, lane masks 0x10 down to 0x1.
*/

/* Chapter 2. Run it, and check it against the reference [GPU]

   2a. Open Execution > Overview and press run. Every loss reads Infinity.
   2b. Open "ref" (the pin icon) in the header. With nothing pinned, Compare vs ref builds and uses
       this source's reference, the __ref__ branch's twin. Press it. The chip reads
       "outputs ✗ different", and its tip says all 256 losses are beyond the tolerance.
*/

/* Chapter 3. The CUDA trace: the first inf, by line, lane and iteration [GPU]

   3a. Open the CUDA trace tab (under "⋯" when the pane is narrow). "trace warps" reads 0, the
       warp of row 0. Press Capture CUDA trace, then maximise the pane with the square button at
       the right end of the Execution header (Esc undoes it).
   3b. Rows are sub-expressions in the order they ran, columns are lanes, and the loop comes in
       bands ITER 0, ITER 1, ... A red cell is NaN or an infinity.
   3c. Scroll right until lane 31 shows, then down to the first red cell: expf(z[j]) in band
       ITER 16, lane 27 (for this seed), where z[j] is 90.1257 and exp of anything past 88.72
       overflows a float.
   3d. The next row, s, is the running sum after the add: Infinity in lane 27 from this band on.
   3e. A loop row that ran more than 256 times keeps its first and last 32 iterations, marked HEAD
       and TAIL, with the steady middle folded into one RUN band. After the last TAIL band come
       the butterfly's rows: 11 lanes receive infinity at o = 16, 20 at
       o = 8, and all 32 from o = 4. One overflow reaches every lane.
*/

/* Chapter 4. The SASS trace: the instruction that wrote it [GPU]

   4a. Open the SASS trace tab and press Capture SASS trace: what each instruction wrote in the
       32 lanes of warp 0, in order.
   4b. Type 27 in "lanes", press "show lanes", then type MUFU in "find". The 17th MUFU.EX2, the
       first of the second unrolled trip, reads Infinity in lane 27.
   4c. Click its dest register. The FMUL.FTZ wrote about 130.02, the MUFU.EX2 turned that into
       Infinity (2 to the power 130 is past the largest float), and the FADD.FTZ whose source is s
       added it to the running sum.
   4d. Press Esc and click a record: the SASS pane jumps to its row, and the Source pane to its
       line while the trace's jump button reads "select" (the default) or "hover".
   4e. Type MUFU in "find" again, click the 17th MUFU.EX2 to pin it, clear "find" and press
       "state". The table turns into the registers at that record ("registers at #" names it),
       each with its last write, in lane 27's column. The MUFU.EX2's register reads Infinity, and
       the register that holds s is still finite: the add has not run yet. Press › (the record
       after) until the FADD.FTZ whose source is s is the point: s reads Infinity from here on.
       Press "state" again to see the records.
   4f. Where the loads read: type all in "lanes", press "show lanes", and type LDG in "find". Each
       load has a record tagged "address", which holds each lane's whole address in decimal. In
       the loop's loads of z[j], the lanes are 4 bytes apart, so one load reads 128 bytes in a
       row, and the next unrolled load starts 128 bytes on. Pick warp 1 in "warp": its row starts
       32,768 bytes (8,192 floats) on. The two loads of line 40, labels[row] and z[labels[row]],
       run in lane 0 only. Clear "find" before you go on.
   4g. For the whole grid, open "Advanced options", set "Memory addresses" to "Map, every warp" and
       press Capture SASS trace. "Addresses read and written" lists each buffer: logits read
       8,388,608 of 8,388,608 bytes in one range, labels read and loss written 1,024 bytes each,
       and "every warp of the grid: 256 of 256 entered". Set "Memory addresses" back to "Off".
   4h. A window of rows: in the SASS pane, click the ⚑ cell of the first FMUL.FTZ of the loop that
       is unrolled 16 times, choose "SASS trace rows from here…", then click the ⚑ cell of the
       loop's last FADD.FTZ. "Rows recorded" in "Advanced options" now holds that range, and a
       bar marks its rows. Capture SASS trace again: only those rows are recorded, so a long loop
       needs fewer records, and the 17th MUFU.EX2 still reads Infinity in lane 27. A register
       written only outside the window is not in "state". "SASS trace of every row" in any ⚑
       menu records every row again.
*/

/* Chapter 5. Fix it with a running max [GPU]

   Each lane keeps its largest logit m and the sum s of exp(z - m), rescaling s when m grows.

   5a. In the else branch, replace every line above the loss[row] store with these, then press
       Build (or Ctrl+Enter). They need V >= 32, or a lane with no logit merges into NaN.

        float m = -CUDART_INF_F, s = 0.0f;
        for (int j = lane; j < V; j += 32) {
            const float x = z[j];
            if (x > m) { s = s * expf(m - x) + 1.0f; m = x; }
            else s += expf(x - m);
        }
        for (int o = 16; o > 0; o /= 2) {  // merge the lanes' (m, s) pairs
            const float mo = __shfl_xor_sync(0xffffffffu, m, o);
            const float so = __shfl_xor_sync(0xffffffffu, s, o);
            const float mn = fmaxf(m, mo);
            s = s * expf(m - mn) + so * expf(mo - mn);
            m = mn;
        }
        const float lse = m + logf(s);

   5b. Press run, then Compare vs ref: "outputs ✓ within tolerance", since each loss is within the
       plan's atol + rtol * |loss| of the double-precision reference.
   5c. Capture the CUDA trace again. Only m - x in band ITER 0 is red: m starts at minus infinity,
       so expf gives exactly 0 and s starts at 1, on purpose.
*/

/* Chapter 6. What changed: compare two versions' traces [GPU]

   6a. Change the fix's butterfly loop to "for (int o = 1; o < 32; o *= 2) {", build, and press
       Capture CUDA trace.
   6b. Open "compare ▾" beside the version name and pick the version just below the one marked
       working, the fix you traced in 5c. The CUDA trace tab reads
       "values differ · first at line 41": thread 0's __shfl_xor_sync(0xffffffffu, m, o) got
       lane 1's max in A and lane 16's in B.
   6c. Compare vs ref still accepts: the sums run in another order, so only last bits move.
   6d. Untick "compare", change the loop back and build. The fix's build comes back at once.
*/

/* Chapter 7. Why the test data matters [GPU]

   7a. Reset to "original" (the menu beside the version name, under "Bookmarks · reset to").
   7b. In Execution > Plan, change the logits' std = 30.0 to std = 1.0. Compare vs ref accepts,
       because no logit comes near 88.7.
   7c. Set std = 20.0 and press run in Overview: the first losses are finite, but Compare vs ref
       fails on 9 of the 256: the chip reads "outputs ✗ different". Set "trace warps" to 17 and
       capture: row 17 overflows in lane 0 at iteration 166.
   7d. Reset to "original" when you finish. Test with the extremes, and check every output.
*/

/* Chapter 8. Where to go next

   The search button beside Tips opens the kernel picker. The inline_sass_tour tutorial uses both
   traces on hand-written SASS.
*/
