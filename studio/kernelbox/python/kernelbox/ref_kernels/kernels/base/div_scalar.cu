extern "C" __global__ void k(
    const float *input, float *output,
    float scalar, unsigned int mode, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = input[i];
    float q = x / scalar;
    // floor mode must match torch (floor_divide of non-finite -> NaN); reuse the
    // shared helper instead of bare floorf(q), which returned inf for inf inputs.
    output[i] = mode == 1u ? truncf(q)
              : mode == 2u ? _aten_floor_div(x, scalar)
              : q;
}
