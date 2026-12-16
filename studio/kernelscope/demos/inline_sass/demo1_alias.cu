// A binder gives a CUDA expression a short name inside the block.
// Trace $y back to a[i] and $x forward to out0[i]. Each lane writes
// (a[i] + b[i]) squared to out0 and adds it to the old value of out1.
// Initialize out1 before running. The else block is the CUDA reference.
extern "C" __global__ void demo_alias(const float* a, const float* b,
                                      float* out0, float* out1, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float z = b[i];
    __sass__(in(y = a[i]), in(z), out(x = out0[i]), inout_32(w = out1[i])) {
        FADD.FTZ $x, $z, $y
        FMUL.FTZ $x, $x, $x
        FADD.FTZ $w, $w, $x
    } else {
        float y = a[i];
        float x = __fadd_rn(z, y);
        x = __fmul_rn(x, x);
        out0[i] = x;
        out1[i] = __fadd_rn(out1[i], x);
    }
}
