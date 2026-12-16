// How much spacing does a chain of dependent instructions need?
// Follow V0 through the first block. In the second block, the manual
// S6 pins the first stall. The preset fills the remaining rows.
//
// Remove sched(conservative) and its comma in both blocks to compare
// with the default. Inspect the stall counts and the verification result.
// A conservative schedule can still be labelled unverified.
extern "C" __global__ void demo_conservative(const float* a, const float* b,
                                             float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i];
    float y = b[i];
    float r;
    __sass__(sched(conservative), in(x), in(y), out(r)) {
        FMUL.FTZ V0, $x, $y
        FADD.FTZ V1, V0, $x
        FFMA.FTZ V2, V1, V0, $y
        FMUL.FTZ V0, V2, V1
        FADD.FTZ $r, V0, V2
    } else {
        float product = __fmul_rn(x, y);
        float sum = product + x;
        float t = fmaf(sum, product, y);
        r = __fmul_rn(t, sum) + t;
    }
    float s;
    __sass__(sched(conservative), in(r), in(x), out(s)) {
        {S6 W- R- B-} FMUL.FTZ $s, $r, $r
        FFMA.FTZ $s, $s, $x, $r
    } else {
        s = fmaf(__fmul_rn(r, r), x, r);
    }
    out[i] = s;
}
