// !x marks the last read of x.
// After that read, the allocator may reuse the register if no other
// value needs it. Replace !x and !y with $x and $y and compare the
// register maps. A free register can go unused.
extern "C" __global__ void demo_release(const float* a, const float* b,
                                        const float* c, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i];
    float y = b[i];
    float z = c[i];
    float r;
    __sass__(in(x), in(y), in(z), out(r)) {
        FMUL.FTZ V0, $x, $y
        FADD.FTZ V1, !x, $z
        FFMA.FTZ V2, V0, V1, !y
        FADD.FTZ $r, V2, $z
    } else {
        r = fmaf(__fmul_rn(x, y), x + z, y) + z;
    }
    out[i] = r;
}
