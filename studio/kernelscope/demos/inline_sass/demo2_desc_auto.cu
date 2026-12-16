// Store i * s from SASS. The pointer $p occupies two registers.
// Build for Blackwell and find the uniform register pair that replaces
// desc[AUTO]. If no descriptor is live, look for an inserted ULDC.64.
extern "C" __global__ void demo_desc_auto(float* out, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float y = __int2float_rn(i);
    float* p = out + i;
    __sass__(in(y), in(s), in(p)) {
        FMUL.FTZ V0, $y, $s
        STG.E desc[AUTO][$p.64], V0
    } else {
        *p = y * s;
    }
}
