// TUTORIAL: raw_sass. Pack two clipping flags with one 128-bit instruction word on sm_120a.
// Compare the predicates and registers with the CUDA reference below.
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
        f = (r < -127.f) | ((r > 127.f) << 1);
        t = fminf(fmaxf(r, -127.f), 127.f);
    } else {
        __sass__(arch(sm_120a), sched(exact), clobber(R40, P0-P6),
                 in(v), in(inv_scale), out(t), out(f)) {
            {S4} FFMA V_rounded, $v, $inv_scale, 12582912
            {S5} FADD V_rounded, V_rounded, -12582912
            {S1} FSETP.LT.AND P0, PT, V_rounded, -127, PT
            {S1} FSETP.GT.AND P1, PT, V_rounded, 127, PT
            {S5} FMNMX $t, V_rounded, -127, !PT
            {S1} FMNMX $t, $t, 127, PT
            .word 0x000ff00000000000_00000003ff287803  // P2R R40, PR, RZ, 0x3
            {S2} MOV $f, R40
        }
    }
    q[i] = (signed char)(int)t;
    flags[i] = (unsigned char)f;
}

/* Find the two bits

   Build and hover over .word. The SASS pane shows P2R R40, PR, RZ, 0x3.
   P0 means the result was below -127. P1 means it was above 127. P2R
   copies these predicates into bits 0 and 1 of R40, which MOV copies to f.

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
   4. Remove sched(exact) and its comma, then build. Read the refusal.
      Undo, replace sched(exact) with force and build again. In Logs,
      find the check the builder bypassed. The schedule is still unverified.
*/
