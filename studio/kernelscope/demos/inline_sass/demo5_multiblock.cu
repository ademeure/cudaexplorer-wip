// Find x at the boundary between the two blocks.
// The scheduler chooses the control word on the FADD. The FMUL pins
// a six-cycle stall with no scoreboard requests. Remove its braces and
// their contents to compare the automatic schedule.
extern "C" __global__ void demo_multiblock(const float* a, const float* b,
                                           float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float y = a[i];
    float z = b[i];
    float x;
    float w;
    __sass__(in(y), out(x)) {
        FADD.FTZ $x, $y, $y
    } else {
        x = y + y;
    }
    __sass__(in(x), in(z), out(w)) {
        {S6 W- R- B-} FMUL.FTZ $w, $x, $z
    } else {
        w = x * z;
    }
    out[i] = w;
}
