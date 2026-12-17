// Compare two CUDA paths with a block trace. Use positive, finite x.
// The first comparison checks a reciprocal square root. The second
// checks rounding in a multiply and add. Inspect r on entry to tell
// whether a difference started in the previous block.
//
// In lane 0, x is 32 and y is -181. The product nearly cancels x.
// Compare f before the final sum can hide its low bits. The last
// block only reads x, so it should agree on both paths.
extern "C" __global__ void demo_trace_diff(const float* a, const float* b,
                                           float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = a[i];
    float y = b[i];
    __trace__(x, y);

    float r;
    __trace_diff__(in(x), out(r)) {
        r = rsqrtf(x);
    } else {
        r = __frsqrt_rn(x);
    }

    float f;
    __trace_diff__(in(x), in(r), in(y), out(f)) {
        f = fmaf(r, y, x);                    // One rounding.
    } else {
        f = __fadd_rn(__fmul_rn(r, y), x);    // Round the product first.
    }

    float c;
    __trace_diff__(in(x), out(c)) {
        c = x + x;
    } else {
        c = 2.0f * x;
    }

    out[i] = f + c;
}
