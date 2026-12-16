// Follow one temporary of each width in the register map.
// V0 uses one register, DV0 uses an aligned pair and QV0 uses four
// consecutive registers. Check how the four MOVs reach the CUDA float4.
extern "C" __global__ void demo_vregs(const double* da, const float* a,
                                      const float4* va, double* dout,
                                      float4* vout, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 t = va[i];
    float s = __fadd_rn(__fmul_rn(t.x, t.y), __fmul_rn(t.z, t.w));
    float y = __fadd_rn(a[i], s);
    double d = da[i];
    double r;
    float4 q;
    __sass__(in(d), in(y), out(r), out(q)) {
        FMUL.FTZ V0, $y, $y
        DADD DV0, $d, $d
        DMUL $r, DV0, $d
        FADD.FTZ QV0.x, V0, $y
        FMUL.FTZ QV0.y, V0, V0
        FADD.FTZ QV0.z, QV0.x, QV0.y
        FMUL.FTZ QV0.w, QV0.z, $y
        MOV $q.0, QV0.x
        MOV $q.1, QV0.y
        MOV $q.2, QV0.z
        MOV $q.3, QV0.w
    } else {
        float square = __fmul_rn(y, y);
        r = (d + d) * d;
        q.x = square + y;
        q.y = __fmul_rn(square, square);
        q.z = q.x + q.y;
        q.w = q.z * y;
    }
    dout[i] = r;
    vout[i] = q;
}
