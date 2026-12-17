// Can two FFMA instructions improve a fast division?
// Start with q = x * r, where r approximates 1 / y. Find the error
// x - y * q and add r times that error to q.
// Run once, then remove both FFMA rows. In lane 0 compare 5 / 3 with
// the CUDA quotient rounded to nearest. How far apart are they?
extern "C" __global__ void demo_fast_div(const float* a, const float* b,
                                         float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i];
    float y = b[i];
    float q;
    __sass__(in(x), in(y), out(q)) {
        MUFU.RCP V_r, $y
        FMUL.FTZ $q, $x, V_r
        FFMA.FTZ V_err, -$y, $q, $x
        FFMA.FTZ $q, V_r, V_err, $q
    } else {
        q = __fdiv_rn(x, y);
    }
    out[i] = q;
}
