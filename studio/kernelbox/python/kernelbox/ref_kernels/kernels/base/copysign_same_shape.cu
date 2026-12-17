extern "C" __global__ void k(
    const float *a, const float *b, float *out,
    float other_scalar, unsigned int other_is_scalar, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float rhs = other_is_scalar ? other_scalar : b[i];
        out[i] = copysignf(a[i], rhs);
    }
}
