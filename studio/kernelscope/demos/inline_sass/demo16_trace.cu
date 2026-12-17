// Find the deliberate mismatch with a block trace.
// Start with x = 1 and y = 2. Both versions pass r = 3 into the second
// block. Its two outputs are 6 and 9. Change one opcode to make them
// agree, then check a lane where x = 0. Why did that lane pass before?
extern "C" __global__ void demo_trace(const float* a, const float* b,
                                      float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i];
    float y = b[i];
    __trace__(x, y);
    float r;
    __sass__(in(x), in(y), out(r)) {
        FFMA.FTZ $r, $x, $y, $x
    } else {
        r = fmaf(x, y, x);
    }
    __trace__(r);
    float c;
    __sass__(in(r), out(c)) {
        FADD.FTZ $c, $r, $r          // Deliberately wrong.
    } else {
        c = r * r;
    }
    out[i] = c;
}
