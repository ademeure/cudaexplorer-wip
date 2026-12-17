// TUTORIAL: sass_editing. Editing compiled SASS and History: a row sum.
//
// Rewrite nvcc's chain of adds in the compiled SASS, from the SASS editor and the ISA Atlas.
// Start at chapter 1 below. The version chip's menu resets to "original".
// 1 the chain, 2 the twin [GPU], 3 edit, 4 banks, 5 same answer? [GPU], 6 SASS trace [GPU],
// 7 ISA Atlas, 8 History, 9 refusals, 10 next

extern "C" __global__ void __launch_bounds__(256)
row_sum(const float* __restrict__ x, float* __restrict__ y, int R, int C) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32;  // a warp per row; C % 256 == 0
    const int lane = threadIdx.x % 32;
    if (row >= R) return;
    const float4* p =
        reinterpret_cast<const float4*>(x + (size_t)row * C) + lane;
    __ref__ {
        // The twin, in double precision (chapter 2).
        double s = 0.0;
        for (int c = lane; c < C / 4; c += 32, p += 32)
            s += ((double)p->x + p->y) + ((double)p->z + p->w);
        for (int o = 16; o > 0; o /= 2) s += __shfl_xor_sync(~0u, s, o);
        if (lane == 0) y[row] = (float)s;
    } else {
        // Eight adds in one chain per trip (chapter 1).
        float s = 0.0f;
#pragma unroll 1
        for (int c = lane; c < C / 4; c += 64, p += 64) {
            const float4 a = p[0], b = p[32];
            s += a.x; s += a.y; s += a.z; s += a.w;
            s += b.x; s += b.y; s += b.z; s += b.w;
        }
        for (int o = 16; o > 0; o /= 2) s += __shfl_xor_sync(~0u, s, o);
        if (lane == 0) y[row] = s;
    }
}

/* Chapter 1. Read the chain. Rows are quoted from the sm_120a build.

   1a. Click s += a.w in the source: four FADD.FTZ rows light up in the SASS pane's "loop" block.
   1b. Each of the loop's eight adds reads what the one before wrote, so none can overlap. a is
       in R8 to R11, b in R4 to R7 and s in R15. In the S/Y column the first seven adds stall 4 Y,
       waiting for that result. In the ctrl column each LDG sets a scoreboard (↑2, ↑3), and the
       first and fifth adds wait on it (w2, w3).
*/

/* Chapter 2. The twin: is nvcc's sum right?  [GPU]

   2a. The __ref__ branch is this source's reference, which CUDA Explorer builds as a second
       kernel when a compare asks for it. The compare selector starts on "source ref (else)".
   2b. In Execution > Overview, with "compare" on "source ref (else)", press "run". The strip at
       the top of the Execution pane shows a green "PASS", and the Overview's result line reads
       "outputs within tolerance": within the plan's atol, not equal, because each float add
       rounds.
*/

/* Chapter 3. Edit the rows, then Apply

   3a. Press "edit" in the SASS pane's header, and in the strip above the editor untick "auto-apply
       after" so a pause does not become a version. A span such as {S4 Y W- R- B2} holds the
       stall, the yield, the scoreboards the row sets (W, R) and those it waits on (B).
   3b. Select the loop's eight adds and paste a tree in their place. With ctrl "auto" the
       scheduler writes the spans, and the status line ends "lint: ok". On sm_120a:
       [0x1f0] FADD.FTZ R8, R8, R9;
       [0x200] FADD.FTZ R10, R10, R11;
       [0x210] FADD.FTZ R4, R4, R5;
       [0x220] FADD.FTZ R6, R6, R7;
       [0x230] FADD.FTZ R8, R8, R10;
       [0x240] FADD.FTZ R4, R4, R6;
       [0x250] FADD.FTZ R8, R8, R4;
       [0x260] FADD.FTZ R15, R15, R8;
       On sm_100a and sm_103a:
       [0x200] FADD.FTZ R4, R4, R5;
       [0x210] FADD.FTZ R6, R6, R7;
       [0x220] FADD.FTZ R8, R8, R9;
       [0x230] FADD.FTZ R10, R10, R11;
       [0x240] FADD.FTZ R4, R4, R6;
       [0x250] FADD.FTZ R8, R8, R10;
       [0x260] FADD.FTZ R4, R4, R8;
       [0x270] FADD.FTZ R13, R13, R4;
   3c. Press "check": your rows read "unset", and [0x210] adds "scheduler would add wait B3",
       because it now reads b first.
   3d. Press Apply: "PASS · active p1 · +0 ~8 -0". Press "edit" again: the eight adds' stalls now
       total 16 cycles a trip, where nvcc's chain took 29.
*/

/* Chapter 4. Register banks: the same tree, read better

   4a. The "bank e+o" column (the "+bank" chip in a narrow pane) counts each row's reads from the
       even and odd banks. Three adds of the tree read 2+0, so they wait a cycle.
   4b. Press "edit", select the same eight rows and paste a tree that pairs even with odd. On
       sm_120a:
       [0x1f0] FADD.FTZ R8, R8, R9;
       [0x200] FADD.FTZ R11, R10, R11;
       [0x210] FADD.FTZ R4, R4, R5;
       [0x220] FADD.FTZ R7, R6, R7;
       [0x230] FADD.FTZ R8, R8, R11;
       [0x240] FADD.FTZ R7, R4, R7;
       [0x250] FADD.FTZ R8, R8, R7;
       [0x260] FADD.FTZ R15, R15, R8;
       On sm_100a and sm_103a:
       [0x200] FADD.FTZ R4, R4, R5;
       [0x210] FADD.FTZ R7, R6, R7;
       [0x220] FADD.FTZ R8, R8, R9;
       [0x230] FADD.FTZ R11, R10, R11;
       [0x240] FADD.FTZ R4, R4, R7;
       [0x250] FADD.FTZ R11, R8, R11;
       [0x260] FADD.FTZ R4, R4, R11;
       [0x270] FADD.FTZ R13, R13, R4;
       Press Apply: "PASS · active p2". Each Apply edits the original, so the header reads
       "SASS p2 +1 branch". Press "edit" for the listing: every add reads 1+1.
*/

/* Chapter 5. Same answer? Run against the original  [GPU]

   5a. Execution > Overview now has "vs original" ticked. Press "run":
       "PASS vs original · 1 buffer", "y within tol" and "outputs ACCEPTED WITH TOLERANCE",
       because the tree adds in another order.
   5b. Press "perf": the Timing tab most likely says they "take the same time", because the
       kernel waits on memory, not on its chain (see Speed of light).
*/

/* Chapter 6. The SASS trace of your edit  [GPU]

   In Execution > Overview press "SASS trace": it lists every register p2 writes in warp 0, all
   32 lanes, in order. After each trip's loads, your eight adds hold the sums up the tree.
*/

/* Chapter 7. The ISA Atlas: Apply to row

   7a. Press "edit", "reset draft", then "edit" again. Click the opcode of the butterfly's last
       add, FADD.FTZ R5, R5, R6, two rows before the STG, and again (or Alt+I) for the ISA Atlas.
   7b. In Modifiers, press ⤢ on Denormals and pick "none": LINE reads FADD R5, R5, R6,
       "assembles". Press "Apply to row", then Apply: "PASS · active p" and its number.
   7c. [GPU] "run" with "vs original": "outputs accepted (bit-identical)", as FTZ matters only
       near 1e-38.
*/

/* Chapter 8. History: versions, bookmarks and compare

   8a. In the version chip's menu, "Your steps" pairs each v_ name with its p number. Choose
       Open History and pick "experiments": your edits nest under the starred (★) build.
   8b. Pick "timeline", tick "builds" and click ☆ on the "sass_textedit" row for p2. In the
       version chip's menu, its "reset" under "Bookmarks · reset to" makes p2 current again.
   8c. In "compare ▾", beside the version chip, pick p1's version: ≈ marks the rows chapter 4
       changed. Untick "compare".
*/

/* Chapter 9. What the editor refuses

   9a. Press "edit", "reset draft", and delete one source of the loop's second add
       (FADD.FTZ R9, R9, R8 on sm_120a), so it reads FADD.FTZ R9, R8;: "lint: 1 row does not
       assemble". Ctrl+Z.
   9b. Set ctrl to "pins", give that row {S1 Y W- R- B-} and press Apply. It refuses with
       "RAW spacing 1 < floor 4 cycles" and the fix, where a GPU would quietly sum wrong.
       Press "reset draft" and set ctrl back to "auto".
   9c. Edit the CUDA source and build: "SASS p2" leaves the header, because an edit belongs to the
       bytes it was made on. Reset to the p2 bookmark to get both back.
*/

/* Chapter 10. Next: inline_sass_tour (__sass__ blocks in the source) and ref_twins_diffs, from
   the header's kernel picker or under Tutorials in New kernel (Alt+N). */
