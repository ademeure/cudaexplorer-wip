// Each thread reads two float4 values and writes two vectors.
// Allocate 2 * n vectors for va and vo. The first output holds the
// componentwise sums and the second holds the products.
// Compare the fixed R42 with the allocator's choice for V0 in the last
// block. Which value comes from the first block?
struct __align__(16) f8 { float4 lo, hi; };

extern "C" __global__ void demo_kitchen_sink(const float4* va, const float* a,
                                             float4* vo, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    f8 w;
    w.lo = va[2 * i];
    w.hi = va[2 * i + 1];
    f8 o;
    __sass__(in_2x128(w), out_2x128(o)) {
        FADD.FTZ $o.0, $w.0, $w.4
        FADD.FTZ $o.1, $w.1, $w.5
        FADD.FTZ $o.2, $w.2, $w.6
        FADD.FTZ $o.3, $w.3, $w.7
        FMUL.FTZ $o.4, $w.0, $w.4
        FMUL.FTZ $o.5, $w.1, $w.5
        FMUL.FTZ $o.6, $w.2, $w.6
        FMUL.FTZ $o.7, $w.3, $w.7
    } else {
        o.lo = make_float4(w.lo.x + w.hi.x, w.lo.y + w.hi.y,
                           w.lo.z + w.hi.z, w.lo.w + w.hi.w);
        o.hi = make_float4(w.lo.x * w.hi.x, w.lo.y * w.hi.y,
                           w.lo.z * w.hi.z, w.lo.w * w.hi.w);
    }
    float z = o.lo.x;
    float x;
    __sass__(in(y = a[i]), in(z), out(x)) {
        {S6 W- R- B-} FADD.FTZ R42, $y, $z
        FMUL.FTZ V0, R42, R42
        FADD.FTZ $x, V0, $y
    } else {
        float sum = a[i] + z;
        x = __fmul_rn(sum, sum) + a[i];
    }
    vo[2 * i] = o.lo;
    vo[2 * i + 1] = o.hi;
    out[i] = x;
}
