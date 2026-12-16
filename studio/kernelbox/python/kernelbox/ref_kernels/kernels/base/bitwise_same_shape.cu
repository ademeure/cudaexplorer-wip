extern "C" __global__ void k(
    const long *a, const long *b, long *out, long scalar_value,
    unsigned int lhs_is_scalar, unsigned int rhs_is_scalar, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    long lhs = lhs_is_scalar ? scalar_value : a[i];
    long rhs = rhs_is_scalar ? scalar_value : b[i];
    out[i] = BITWISE_EXPR;
}
