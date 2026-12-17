// A file with an else on every SASS block has a CUDA reference.
// First compare the two builds. Then change only the final FMUL to FADD
// and compare again. Inputs x = 1 and y = 2 give 6 instead of 9.
extern "C" __global__ void demo_else(const float* a, const float* b,
                                     float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i];
    float y = b[i];
    float r;
    __sass__(in(x), in(y), out(r)) {
        FFMA.FTZ $r, $x, $y, $x
    } else {
        r = fmaf(x, y, x);
    }
    float c;
    __sass__(in(r), out(c)) {
        FMUL.FTZ $c, $r, $r
    } else {
        c = r * r;
    }
    out[i] = c;
}
