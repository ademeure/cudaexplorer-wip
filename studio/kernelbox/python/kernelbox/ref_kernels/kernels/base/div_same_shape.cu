extern "C" __global__ void k(
    const float *a, const float *b, float *out, unsigned int mode, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lhs = a[i], rhs = b[i];
    float q = lhs / rhs;
    out[i] = mode == 1u ? truncf(q) : mode == 2u ? _aten_floor_div(lhs, rhs) : q;
}
