// TUTORIAL: raw_sass. Pack two clipping flags with one 128-bit instruction word on sm_120a.
// Compare the predicates and registers with the CUDA reference below.
// CLIP_LO, CLIP_HI and WORD_BY_HAND come from the [defines] of the launch plan.
// This is a build-only lesson. Raw controls leave the schedule unverified.
// Use the version picker to restore the original after each experiment.

extern "C" __global__ void quantize_int8(const float* __restrict__ x, float inv_scale,
                                         signed char* __restrict__ q,
                                         unsigned char* __restrict__ flags, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    float t;
    unsigned f;
    __ref__ {
        // +/- 1.5 * 2^23 rounds to the nearest integer, ties to even
        const float r = __fadd_rn(__fmaf_rn(v, inv_scale, 12582912.f), -12582912.f);
        f = (r < CLIP_LO) | ((r > CLIP_HI) << 1);
        t = fminf(fmaxf(r, CLIP_LO), CLIP_HI);
    } else {
        __sass__(arch(sm_120a), sched(exact), clobber(R40, P0-P6),
                 in(v), in(inv_scale), out(t), out(f)) {
            {S4} FFMA V_rounded, $v, $inv_scale, 12582912
            {S5} FADD V_rounded, V_rounded, -12582912
            {S1} FSETP.LT.AND P0, PT, V_rounded, #CLIP_LO, PT
            {S1} FSETP.GT.AND P1, PT, V_rounded, #CLIP_HI, PT
            {S5} FMNMX $t, V_rounded, #CLIP_LO, !PT
            {S1} FMNMX $t, $t, #CLIP_HI, PT
#if WORD_BY_HAND
            .word 0x000ff00000000000_00000003ff287803  // P2R R40, PR, RZ, 0x3
#else
            {S8} P2R R40, PR, RZ, 0x3                  // the same row as text
#endif
            {S2} MOV $f, R40
        }
    }
    q[i] = (signed char)(int)t;
    flags[i] = (unsigned char)f;
}

/* Find the two bits

   Build and hover over .word. The SASS pane shows P2R R40, PR, RZ, 0x3.
   P0 means the result was below CLIP_LO. P1 means it was above CLIP_HI.
   P2R copies these predicates into bits 0 and 1 of R40, which MOV copies
   to f.

   The word supplies its own stall of eight cycles. It needs arch(sm_120a)
   to fix the encoding and sched(exact) to keep the control words.
   Every other row supplies its controls in braces.
*/

/* Read the diagnostics without running the kernel

   1. Change {S4} on FFMA to {S1}. Build and open Logs in Execution.
      FADD now tries to read V_rounded three cycles too early. Undo.
   2. In .word, change 000ff0 to 000fe4. Build and find the stall of two
      cycles on P2R. Look for the warning on the MOV that reads R40. Undo.
   3. Change the clobber to clobber(R40) and build. The mask in P2R selects
      predicates that the decoder cannot infer. The allocator needs the
      whole predicate bank reserved. Restore the declaration.
   4. Remove sched(exact) and its comma, then build. Read the refusal. It
      would come with WORD_BY_HAND = 0 too, because a raw word counts even
      in a branch that #if drops. Undo, replace sched(exact) with force and
      build again. In Logs, find the check the builder bypassed. The
      schedule is still unverified.
*/

/* Take values from the plan: #NAME and #if

   1. Open Plan in Execution. Its [defines] give CLIP_LO, CLIP_HI and
      WORD_BY_HAND. In the rows, #CLIP_LO is that value as an immediate,
      and the reference reads the same CLIP_LO in C++, so one edit moves
      both.
   2. Set CLIP_LO = -7 and CLIP_HI = 7, which is int4. Once the plan has
      saved, click into the source and build. On a serve with a GPU,
      Ctrl+Enter in the plan editor runs a GPU verb instead. The FSETP and
      FMNMX rows now hold -7 and 7.
   3. Set WORD_BY_HAND = 0 and build from the source again. #if now picks
      the text row, and the SASS pane shows the same P2R. The compiler
      decides #if, so its own macros work too, as in
      #if __CUDA_ARCH__ >= 1200. Put the plan back.
*/

/* Let the scheduler pick the stalls: sched(hardware)

   Delete the lines #if, .word, #else and #endif, so that only the text row
   of P2R stays and the block holds no raw word, which only sched(exact)
   builds. Delete arch(sm_120a) and clobber(R40, P0-P6) too, which only a
   raw word needs. Write sched(hardware) in place of sched(exact), delete
   every span such as {S4}, and build. The scheduler now picks the stalls,
   and goes below NVIDIA's own spacing where sm_120a has been measured to
   allow it. A build that does so is never marked verified. Restore the
   original.
*/
