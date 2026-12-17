// The first block binds a double, a float4 and a pointer.
// Match the numbered components to x, y, z and w. The second block
// treats two float4 values as a single input. Find the four registers
// in $w.hi.
// Allocate 2 * n vectors for va and vout2, and n for vout.
struct __align__(16) f8 { float4 lo, hi; };

extern "C" __global__ void demo_width(const double* da, const float4* va,
                                      double* dout, float4* vout,
                                      float4* vout2, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    double d = da[i];
    float4 v = va[i];
    float4* p = vout2 + 2 * i;
    double r;
    float4 q;
    __sass__(in_64(d), in_128(v), in_64(p), out_64(r), out_128(q)) {
        DADD $r, $d, $d
        FADD.FTZ $q.x, $v.x, $v.y
        FADD.FTZ $q.y, $v.z, $v.w
        FMUL.FTZ $q.z, $v.0, $v.3
        FADD.FTZ $q.w, $q.0, $q.1
        STG.E.128 desc[AUTO][$p.64], $q
    } else {
        r = d + d;
        q.x = v.x + v.y;
        q.y = v.z + v.w;
        q.z = v.x * v.w;
        q.w = q.x + q.y;
        *p = q;
    }

    f8 w;
    w.lo = va[2 * i];
    w.hi = q;
    float* p2 = (float*)(vout2 + 2 * i + 1);
    float s;
    __sass__(in_2x128(w), in_64(p2), out(s)) {
        FADD.FTZ $s, $w.0, $w.4
        STG.E.128 desc[AUTO][$p2.64], $w.hi
    } else {
        s = w.lo.x + w.hi.x;
        *reinterpret_cast<float4*>(p2) = w.hi;
    }

    dout[i] = r + s;
    vout[i] = q;
}
