// The load sets W0. The add waits on B0 for the result.
// The independent FMUL can issue while the load is in flight.
// S4 requests four cycles before the next instruction. Y allows a yield.
//
// The compiler's own load of b[i] can still be in flight when the block
// starts, so the build adds a wait for it to the first row that touches its
// register: the load on Hopper and Blackwell, the first FMUL on Ampere and
// Ada. The Logs tab names every control word the build changed. Build once
// with the four control words, then remove them and compare.
// The second block uses fence to constrain compiler motion across the
// block. It does not insert a GPU memory barrier into the final SASS.
extern "C" __global__ void demo_sched(const float* a, const float* b,
                                      float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* src = a + i;
    float y = b[i];
    float x;
    __sass__(in_64(src), in(y), out(x)) {
        {S1 W0 R- B-} LDG.E V0, desc[AUTO][$src.64]
        {S4 W- R- B-} FMUL.FTZ V1, $y, $y
        {S4 W- R- B0} FADD.FTZ $x, V0, V1
        {S4 Y W- R- B-} FMUL.FTZ $x, $x, $x
    } else {
        float sum = *src + __fmul_rn(y, y);
        x = __fmul_rn(sum, sum);
    }
    float r;
    __sass__(fence, in(x), out(r)) {
        FMUL.FTZ $r, $x, $x
        FADD.FTZ $r, $r, $x
    } else {
        r = __fmul_rn(x, x) + x;
    }
    out[i] = r;
}
