// A single source block can appear four times in the listing.
// Follow acc through the four FFMA instructions. Then change the pragma
// to #pragma unroll 1 and compare. Allocate four values of a per output.
extern "C" __global__ void demo_unroll(const float* a, const float* c,
                                       float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = c[i];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float y = a[4 * i + k];
        __sass__(inout(acc), in(y)) {
            FFMA.FTZ $acc, $acc, $y, $y
        } else {
            acc = fmaf(acc, y, y);
        }
    }
    out[i] = acc;
}
