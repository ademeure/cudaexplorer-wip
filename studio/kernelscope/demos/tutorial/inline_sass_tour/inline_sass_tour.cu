// TUTORIAL: inline_sass_tour. Inline SASS basics, on a small matrix multiply.
// C = alpha * A * B with parts in SASS, held to a plain-CUDA twin. It shows the syntax and is not tuned for speed.
// Start at chapter 1 below; the version chip resets to "original".
// 1 look, 2 twin [GPU], 3 build, 4 loads, 5 banks, 6 uniforms, 7 stalls, 8 timeline [GPU],
// 9 traces [GPU], 10 help, 11 refusals, 12 lab [GPU], 13 next

#define BM 64
#define BN 64
#define BK 16

// Row-major. M and N must be multiples of 4, K of 16.
extern "C" __global__ void __launch_bounds__(256, 2)
sgemm_sass(const float* __restrict__ A, const float* __restrict__ B,
           float* __restrict__ C, float alpha, int M, int N, unsigned K) {
    __shared__ __align__(16) float As[BK][BM];  // A's slice, transposed
    __shared__ __align__(16) float Bs[BK][BN];
    const int tid = threadIdx.x;
    const int tx = tid % 16, ty = tid / 16;     // this thread's 4 x 4 of C
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

    // Rows and columns past the edge are clamped, and nothing they feed is stored.
    const int am = tid % BM, ak = 4 * (tid / BM);
    const int bk = tid / 16, bn = 4 * (tid % 16);
    const float* arow = A + (size_t)min(m0 + am, M - 1) * K + ak;
    const float* bcol = B + (size_t)bk * N + min(n0 + bn, N - 4);
    // Shared-memory addresses for block 0, which the twin never reads.
    [[maybe_unused]] const unsigned sa =
        (unsigned)__cvta_generic_to_shared(&As[ak][am]);
    [[maybe_unused]] const unsigned sb =
        (unsigned)__cvta_generic_to_shared(&Bs[bk][bn]);

    // C's element (i, j) is component j ^ 1 of ci (chapter 5).
    float4 c0 = make_float4(0.f, 0.f, 0.f, 0.f), c1 = c0, c2 = c0, c3 = c0;

    __mark__("main loop");
#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += BK) {
        // Block 0: A and B to shared memory; fence, as the CUDA after it reads them.
        __sass__(fence,
                 in_64(ga = arow + k0),
                 in_64(gb = bcol + (size_t)k0 * N),
                 in(sa),
                 in(sb)) {
            LDG.E.128 Q_a_slice, desc[AUTO][$ga.64]
            LDG.E.128 Q_b_slice, desc[AUTO][$gb.64]
            {S6} BAR.SYNC.DEFER_BLOCKING 0x0   // the last slice is free
            .begin publish
            STS [$sa], Q_a_slice.x             // transposed: one 0x100-byte row of As per k
            STS [$sa+0x100], Q_a_slice.y
            STS [$sa+0x200], Q_a_slice.z
            STS [$sa+0x300], Q_a_slice.w
            STS.128 [$sb], Q_b_slice
            {S6} BAR.SYNC.DEFER_BLOCKING 0x0   // the new slice is ready
            .end publish
        } else {
            const float4 av = *reinterpret_cast<const float4*>(arow + k0);
            const float4 bv =
                *reinterpret_cast<const float4*>(bcol + (size_t)k0 * N);
            __syncthreads();
            As[ak + 0][am] = av.x;
            As[ak + 1][am] = av.y;
            As[ak + 2][am] = av.z;
            As[ak + 3][am] = av.w;
            *reinterpret_cast<float4*>(&Bs[bk][bn]) = bv;
            __syncthreads();
        }

        // Block 1: unrolled into 16 copies, each patched with its own registers.
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(&As[k][4 * ty]);
            const float4 b = *reinterpret_cast<const float4*>(&Bs[k][4 * tx]);
            __sass__(in_128(a),
                     in_128(b),
                     inout_128(c0),
                     inout_128(c1),
                     inout_128(c2),
                     inout_128(c3)) {
                // row 0, left to right: a.x stays in the reuse cache
                FFMA $c0.y, $a.x.reuse, $b.x, $c0.y
                FFMA $c0.x, $a.x.reuse, $b.y, $c0.x
                FFMA $c0.w, $a.x.reuse, $b.z, $c0.w
                FFMA $c0.z, $a.x, $b.w.reuse, $c0.z
                // row 1, right to left: b.w is still in the cache
                FFMA $c1.z, $a.y.reuse, $b.w, $c1.z
                FFMA $c1.w, $a.y.reuse, $b.z, $c1.w
                FFMA $c1.x, $a.y.reuse, $b.y, $c1.x
                FFMA $c1.y, $a.y, $b.x.reuse, $c1.y
                // row 2, left to right
                FFMA $c2.y, $a.z.reuse, $b.x, $c2.y
                FFMA $c2.x, $a.z.reuse, $b.y, $c2.x
                FFMA $c2.w, $a.z.reuse, $b.z, $c2.w
                FFMA $c2.z, $a.z, $b.w.reuse, $c2.z
                // row 3, right to left
                FFMA $c3.z, $a.w.reuse, $b.w, $c3.z
                FFMA $c3.w, $a.w.reuse, $b.z, $c3.w
                FFMA $c3.x, $a.w.reuse, $b.y, $c3.x
                FFMA $c3.y, $a.w, $b.x, $c3.y
            } else {
                // The same 16 multiply-adds.
                c0.y = fmaf(a.x, b.x, c0.y);  c0.x = fmaf(a.x, b.y, c0.x);
                c0.w = fmaf(a.x, b.z, c0.w);  c0.z = fmaf(a.x, b.w, c0.z);
                c1.y = fmaf(a.y, b.x, c1.y);  c1.x = fmaf(a.y, b.y, c1.x);
                c1.w = fmaf(a.y, b.z, c1.w);  c1.z = fmaf(a.y, b.w, c1.z);
                c2.y = fmaf(a.z, b.x, c2.y);  c2.x = fmaf(a.z, b.y, c2.x);
                c2.w = fmaf(a.z, b.z, c2.w);  c2.z = fmaf(a.z, b.w, c2.z);
                c3.y = fmaf(a.w, b.x, c3.y);  c3.x = fmaf(a.w, b.y, c3.x);
                c3.w = fmaf(a.w, b.z, c3.w);  c3.z = fmaf(a.w, b.w, c3.z);
            }
        }
    }

    // Block 2: C = alpha * acc; a thread's 4 x 4 is all inside C or all outside.
    const int row = m0 + 4 * ty, col = n0 + 4 * tx;
    float* cp = C + (size_t)row * N + col;  // used only when inside C
    __trace__(row, col);                    // two extra values, chapter 9
    __sass__(in_128(c0),
             in_128(c1),
             in_128(c2),
             in_128(c3),
             in(alpha),
             in(N),
             in_64(cp),
             in(rows = M - row),
             in(cols = N - col)) {
        .mark epilogue
        R2UR UV_alpha, $alpha                              // first: it lands late
        ISETP.GT.AND VP_inside, PT, $rows, RZ, PT          // this tile's rows exist,
        ISETP.GT.AND VP_inside, PT, $cols, RZ, VP_inside   // and so do its columns
        @!VP_inside BRA done                               // if not, store nothing
        FMUL Q_row0.x, $c0.y, UV_alpha                     // row 0 in column order, times alpha
        FMUL Q_row0.y, $c0.x, UV_alpha
        FMUL Q_row0.z, $c0.w, UV_alpha
        FMUL Q_row0.w, $c0.z, UV_alpha
        STG.E.128 desc[AUTO][$cp.64], Q_row0
        IMAD.WIDE D_ptr1, $N, 0x4, $cp                     // row 1: N floats on
        FMUL Q_row1.x, $c1.y, UV_alpha
        FMUL Q_row1.y, $c1.x, UV_alpha
        FMUL Q_row1.z, $c1.w, UV_alpha
        FMUL Q_row1.w, $c1.z, UV_alpha
        STG.E.128 desc[AUTO][D_ptr1.64], Q_row1
        IMAD.WIDE D_ptr2, $N, 0x8, $cp                     // row 2
        FMUL Q_row2.x, $c2.y, UV_alpha
        FMUL Q_row2.y, $c2.x, UV_alpha
        FMUL Q_row2.z, $c2.w, UV_alpha
        FMUL Q_row2.w, $c2.z, UV_alpha
        STG.E.128 desc[AUTO][D_ptr2.64], Q_row2
        IMAD.WIDE D_ptr3, $N, 0xc, !cp                     // row 3, cp's last use
        FMUL Q_row3.x, $c3.y, UV_alpha
        FMUL Q_row3.y, $c3.x, UV_alpha
        FMUL Q_row3.z, $c3.w, UV_alpha
        FMUL Q_row3.w, $c3.z, UV_alpha
        STG.E.128 desc[AUTO][D_ptr3.64], Q_row3
      done:
    } else {
        if (M - row > 0 && N - col > 0) {
            *reinterpret_cast<float4*>(cp) = make_float4(
                alpha * c0.y, alpha * c0.x, alpha * c0.w, alpha * c0.z);
            *reinterpret_cast<float4*>(cp + N) = make_float4(
                alpha * c1.y, alpha * c1.x, alpha * c1.w, alpha * c1.z);
            *reinterpret_cast<float4*>(cp + 2 * N) = make_float4(
                alpha * c2.y, alpha * c2.x, alpha * c2.w, alpha * c2.z);
            *reinterpret_cast<float4*>(cp + 3 * N) = make_float4(
                alpha * c3.y, alpha * c3.x, alpha * c3.w, alpha * c3.z);
        }
    }
}

/* Chapter 1. Look first

   Block 0 copies a slice of A and B to shared memory, block 1 is one k's 16 multiply-adds, and
   block 2 scales C by alpha and stores it.

   1a. Hover "FFMA $c0.y, $a.x.reuse, $b.x, $c0.y" in block 1: sixteen SASS rows light up, one per
       unrolled k. Hover the note "Allocated 24 registers" on the "__sass__(" line to see where
       each name landed.
   1b. The SASS pane's bank column counts each row's reads per bank, even + odd. Most FFMAs read
       1+1, so no bank makes them wait. If it is missing, click "+bank" in its column header.
   1c. The SM Latency Model at the foot of the SASS pane plays one warp cycle by cycle (if it is closed,
       SM Latency Model in the SASS pane's header opens it). Hover a row of block 1, click into the
       panel and press Space to play.
*/

/* Chapter 2. Bit for bit against the reference [GPU]

   2a. Build (Ctrl+Enter, or Cmd+Enter on a Mac). The Execution line reads "floor-checked · inline
       SASS patched 3 blocks · 18 instances". The amber "registers grown → N (block 0)" is
       expected: block 0 holds Q_a_slice and Q_b_slice from its loads to its stores.
   2b. Open "ref" (the pin icon). Nothing is pinned, so "Compare vs ref" uses this source's
       reference: this file with each block replaced by its else, built when something compares
       against it. "Pin source's ref" pins it, and a build never changes what you pinned.
   2c. In Execution > Overview keep the compare selector on "source ref (else)", the tutorial
       default, and press "run". The run builds the reference if it is not built yet, compares
       against it and ends "identical to source ref ..." or "PASS vs ref · 1 buffer". The plan's
       tolerance is zero, so every value of C matches to the bit.
   2d. Change the selector or press "Compare vs ref" to also get the time against the twin
       (FASTER, PARITY or SLOWER) and the SASS diff ("diff vs ref" in the SASS pane's header). If
       the twin wins, chapter 8 shows why: ptxas cannot move the next k's loads across a block.
*/

/* Chapter 3. What a build does

   nvcc compiles a stand-in for each block. CUDA Explorer writes your rows over it with the
   registers nvcc chose, schedules them, and reads the bytes back. What it cannot prove, it refuses.

   3a. in(x) reads x, inout(x) also writes it back and out(x) only writes. in_64 and in_128 give
       the size, and in(rows = M - row) binds a value computed on the spot.
   3b. Open Logs in Execution to see the register assignments for each instance.
   3c. Edit only a block's body and build: nvcc's last compile is reused and only the patch runs.
*/

/* Chapter 4. Block 0: loads, scoreboards and barriers

   4a. One of block 0's SASS rows is not yours: the load of the memory descriptor desc[AUTO] needs.
   4b. In the ctrl column, "↑" and a number on an LDG is the scoreboard it sets when its data
       lands, and "w" with that number on a later row waits for it. The first STS waits for A.
   4c. The first BAR.SYNC sits between the loads and the stores, so the loads fly while it waits.
   4d. A barrier's stall is yours to give, and its scoreboards stay the scheduler's: {S6} is the
       least before the shared-memory access after it. Make one {S1} and build: the refusal
       names that floor.
   4e. fence keeps nvcc from moving the CUDA's shared loads above block 0, since no binder ties
       them to its stores.
*/

/* Chapter 5. Block 1: register banks and the reuse cache

   The two register banks, even and odd, each give one register a cycle. A source marked .reuse
   is read again from a small cache by the next row that uses it in the same operand slot.

   5a. Each accumulator element sits in the other bank from the b it multiplies (the j ^ 1 swap),
       and the rows turn at each end so the b just read is still cached. Block 2 undoes the swap.
   5b. In the SM Latency Model, hover the second FFMA of a copy: one read per bank, a.x from the cache.
   5c. Try it [GPU]. Select block 1's FFMA lines, open Replace (Ctrl+H, or Cmd+Alt+F on a Mac),
       turn on Find in Selection (Alt+L, or Cmd+Alt+L), replace ".reuse" with nothing, press
       Replace All and build. Every FFMA now reads 2+1 or 1+2. Compare vs ref: still identical,
       and the time may not move, since this loop waits on its LDS more than on its banks. Undo.
*/

/* Chapter 6. Block 2: uniform registers, predicates and a branch

   6a. R2UR puts alpha in a uniform register, one value for the warp and outside both banks.
   6b. VP_inside is a scratch predicate. The second ISETP ANDs into it, and @!VP_inside BRA done
       jumps to the label on the block's last line, so a tile outside C stores nothing.
   6c. Q_row0 to Q_row3 and D_ptr1 to D_ptr3 are scratch quads and pairs that CUDA Explorer finds
       free. A scratch register is its class (V one register, D a pair, Q a quad, VP a predicate,
       a U in front for uniform) and then a name you choose, or a number such as Q0. A name
       starts with a lowercase letter or _, so Q_row0 and Qrow0 are both names, while Q0 is a
       number. !cp says this is cp's last use, and CUDA Explorer checks it.
   6d. Try it [GPU]. In Execution > Plan set M = 1000 and N = 1000 under [dims], then Compare vs
       ref: still identical. Set them back to 1024.
*/

/* Chapter 7. Who chose each stall

   7a. The S/Y column gives each row's stall and a Y where the warp may yield. CUDA Explorer filled
       every stall in your blocks except the two BAR.SYNCs.
   7b. The preset in use, nvidia_mimicry, spaces each dependent pair as NVIDIA's compiler does, and
       "floor-checked" means no row is tighter than the floor tables allow.
   7c. Add sched(conservative) first in all three "__sass__(" lists and build: compare the S/Y
       column. Give it to one block only and the build refuses. Undo and build again.
*/

/* Chapter 8. Where the time goes [GPU]

   8a. In Execution > Warp timeline press Capture Warp timeline. Each long wait names the row
       it waited for, such as an FFMA on its LDS. The "main loop" and "epilogue" flags come from
       __mark__ and .mark, and the "publish" bracket from .begin and .end.
   8b. Set the Waits type to "SASS blocks (3)" and capture again: each copy of a block becomes a
       span ("block 1 · 3/16"). Block 2 is listed as not timed, with the reason.
*/

/* Chapter 9. Which block, which value: the traces [GPU]

   9a. In Execution > Overview set "CUDA trace checks" to "block 1 only" and press CUDA trace.
       Both kernels run with probes around block 1 and its else, and the values they capture,
       with the __trace__ values row and col, are identical.
   9b. In block 1's second FFMA change $b.y to $b.z, build and trace again: c0 differs and a and b
       do not, so the error is made inside block 1. Undo and build again.
   9c. Execution > SASS trace, Capture SASS trace: each register every row writes, in all 32 lanes
       of one warp. Hover a value for its row and source line.
*/

/* Chapter 10. Writing SASS with help

   10a. Hover any word in a block for help, and Ctrl+Space (on a Mac too) completes it.
   10b. Click an FFMA line, or press Alt+I on it: the ISA Atlas, beside Execution, shows every form
        of FFMA, how often NVIDIA's compiler uses each, and its encoding.
   10c. Try it [GPU]. Pick the rounding mode RZ in the Atlas, press Apply to line, build and
        Compare vs ref: the outputs chip reads "fail", since that FFMA now truncates. Undo and
        build again.
*/

/* Chapter 11. Refusals

   Make each edit and build: the message names the rule and the fix. Undo and build after each.
   11a. {S0} before an FFMA must also yield, and {S0 Y} is legal only on NOP.
   11b. LDG.E.128 Q_a_slice.y in block 0: a 32-bit part cannot take a 128-bit load.
   11c. Make block 1's first FFMA write $a.x: "an in binder is read-only".
   11d. [GPU] Delete block 2's else: it builds, but the source no longer states a reference.
*/

/* Chapter 12. Lab: the k loop as a loop in SASS [GPU]

   12a. First star this state: version chip > Open History, tick "builds", click the row's ☆.
        Then replace the k loop, from the "#pragma unroll" above "for (int k = 0" through its
        closing brace, with this and build. A uniform counter and BRA.U loop the warp together.

    [[maybe_unused]] const unsigned fa = (unsigned)__cvta_generic_to_shared(&As[0][4 * ty]);
    [[maybe_unused]] const unsigned fb = (unsigned)__cvta_generic_to_shared(&Bs[0][4 * tx]);
    __sass__(in(fa), in(fb), inout_128(c0), inout_128(c1), inout_128(c2), inout_128(c3)) {
        MOV V_a_ptr, $fa
        MOV V_b_ptr, $fb
        UMOV UV_trips, 0x10                 // 16 trips
      step:
        LDS.128 Q_a, [V_a_ptr]
        LDS.128 Q_b, [V_b_ptr]
        FFMA $c0.y, Q_a.x.reuse, Q_b.x, $c0.y
        FFMA $c0.x, Q_a.x.reuse, Q_b.y, $c0.x
        FFMA $c0.w, Q_a.x.reuse, Q_b.z, $c0.w
        FFMA $c0.z, Q_a.x, Q_b.w.reuse, $c0.z
        FFMA $c1.z, Q_a.y.reuse, Q_b.w, $c1.z
        FFMA $c1.w, Q_a.y.reuse, Q_b.z, $c1.w
        FFMA $c1.x, Q_a.y.reuse, Q_b.y, $c1.x
        FFMA $c1.y, Q_a.y, Q_b.x.reuse, $c1.y
        FFMA $c2.y, Q_a.z.reuse, Q_b.x, $c2.y
        FFMA $c2.x, Q_a.z.reuse, Q_b.y, $c2.x
        FFMA $c2.w, Q_a.z.reuse, Q_b.z, $c2.w
        FFMA $c2.z, Q_a.z, Q_b.w.reuse, $c2.z
        FFMA $c3.z, Q_a.w.reuse, Q_b.w, $c3.z
        FFMA $c3.w, Q_a.w.reuse, Q_b.z, $c3.w
        FFMA $c3.x, Q_a.w.reuse, Q_b.y, $c3.x
        FFMA $c3.y, Q_a.w, Q_b.x, $c3.y
        IADD3 V_a_ptr, V_a_ptr, 0x100, RZ   // the next k
        IADD3 V_b_ptr, V_b_ptr, 0x100, RZ
        UIADD3 UV_trips, UV_trips, -0x1, URZ
        UISETP.NE.AND UVP_more, UPT, UV_trips, URZ, UPT
        BRA.U UVP_more, step
    } else {
        for (int k = 0; k < BK; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(&As[k][4 * ty]);
            const float4 b = *reinterpret_cast<const float4*>(&Bs[k][4 * tx]);
            c0.y = fmaf(a.x, b.x, c0.y);  c0.x = fmaf(a.x, b.y, c0.x);
            c0.w = fmaf(a.x, b.z, c0.w);  c0.z = fmaf(a.x, b.w, c0.z);
            c1.y = fmaf(a.y, b.x, c1.y);  c1.x = fmaf(a.y, b.y, c1.x);
            c1.w = fmaf(a.y, b.z, c1.w);  c1.z = fmaf(a.y, b.w, c1.z);
            c2.y = fmaf(a.z, b.x, c2.y);  c2.x = fmaf(a.z, b.y, c2.x);
            c2.w = fmaf(a.z, b.z, c2.w);  c2.z = fmaf(a.z, b.w, c2.z);
            c3.y = fmaf(a.w, b.x, c3.y);  c3.x = fmaf(a.w, b.y, c3.x);
            c3.w = fmaf(a.w, b.z, c3.w);  c3.z = fmaf(a.w, b.w, c3.z);
        }
    }

   12b. Compare vs ref: identical. In Execution > Timing press "Time against…", pick the starred
        state and tick "A's outputs must equal B's". Expect the loop to be slower: each trip adds
        five rows the unrolled copies never needed.
   12c. Move the two IADD3 rows and the UIADD3 up, after the LDS rows, so they issue while the
        loads are in flight. Build and time against the starred state again: the gap should
        shrink. Reset to "original" when you finish.
*/

/* Chapter 13. Where next

   The other tutorials. The kernel picker and Ctrl+K (Cmd+K on a Mac) find those this workspace
   holds, and New kernel (Alt+N) offers every one under Tutorials:
     warp_timeline     which waits cost each warp its time
     cuda_sass_trace   the first bad value by line, lane and iteration
     crash_hang_debug  find and fix a fault and a hang
     ref_twins_diffs   every way to compare two versions of a kernel
     plans_timing      launch plans and honest timing
     pipes             MUFU against FMA in the SM Latency Model and pipe stats
     scheduling        stalls and presets on a tensor-core chain
     raw_sass          raw instruction words, force and clobber
     sass_editing      editing compiled SASS row by row

   The rest of the __sass__ syntax is in the Guide (the ? menu): "Try one instruction: inline SASS".
*/
