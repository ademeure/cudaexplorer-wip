extern "C" __global__ void k(
    const float *in0, const float *in1, float *out0,
    float lhs_scalar, unsigned int lhs_is_scalar, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float a = lhs_is_scalar ? lhs_scalar : in0[i];
        float b = in1[i];
        float r = fmodf(a, b);
        if (r != 0.0f && ((r < 0.0f) != (b < 0.0f))) r += b;
        out0[i] = r;
    }
}
