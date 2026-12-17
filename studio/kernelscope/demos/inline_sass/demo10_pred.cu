// Trace lanes with x > y and x < y. VP0 selects the larger input.
// VP1 doubles it when negative, while the opposite guard squares it
// otherwise. Which row executes if both inputs are zero?
extern "C" __global__ void demo_pred(const float* a, const float* b,
                                     float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i];
    float y = b[i];
    float r;
    __sass__(in(x), in(y), out(r)) {
        FSETP.GT.FTZ.AND VP0, PT, $x, $y, PT
        MOV $r, $y
        @VP0 MOV $r, $x
        FSETP.LT.FTZ.AND VP1, PT, $r, RZ, PT
        @!VP1 FMUL.FTZ $r, $r, $r
        @VP1 FADD.FTZ $r, $r, $r
    } else {
        float larger = x > y ? x : y;
        r = larger < 0 ? larger + larger : larger * larger;
    }
    out[i] = r;
}
