// Find the forward branch and the back edges in the SASS listing.
// The label loop is local to its block. Each unrolled copy jumps to
// its own FFMA. Try iters = 0, 1 and 2, then follow acc in a trace.
// The build wraps each block in a BSSY and a BSYNC so that lanes which
// branched apart rejoin after it. Logs lists every pair it added.
extern "C" __global__ void demo_branch(const float* a, const float* c,
                                       float* out, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i];

    // A negative input skips the square.
    float y;
    __sass__(in(x), out(y)) {
        MOV $y, $x
        FSETP.LT.FTZ.AND P0, PT, $x, RZ, PT
        @P0 BRA skip
        FMUL.FTZ $y, $x, $x
        skip:
        FADD.FTZ $y, $y, 1
    } else {
        y = (x < 0 ? x : __fmul_rn(x, x)) + 1.0f;
    }

    // Start from one so zero iterations leave the accumulator unchanged.
    float acc = 1.0f;
    int k = iters;
    if (k > 0) {
        __sass__(in(y), inout(acc), inout(k)) {
            loop:
            FMUL.FTZ $acc, $acc, $y
            IADD3 $k, $k, -0x1, RZ
            ISETP.NE.AND P0, PT, $k, RZ, PT
            @P0 BRA loop
        } else {
            while (k > 0) {
                acc *= y;
                --k;
            }
        }
    }

    // The compiler can unroll the outer loop into four copies.
    float t = c[i];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        int m = 3;
        __sass__(in(y), inout(t), inout(m)) {
            loop:
            FFMA.FTZ $t, $t, $y, $y
            IADD3 $m, $m, -0x1, RZ
            ISETP.NE.AND P0, PT, $m, RZ, PT
            @P0 BRA loop
        } else {
            while (m > 0) {
                t = fmaf(t, y, y);
                --m;
            }
        }
    }
    out[i] = acc + t;
}
