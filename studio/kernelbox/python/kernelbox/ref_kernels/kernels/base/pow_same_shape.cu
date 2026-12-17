extern "C" __global__ void k(
    const float *a, const float *b, float *out,
    float base_scalar, unsigned int base_is_scalar, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float base = base_is_scalar ? base_scalar : a[i];
        out[i] = powf(base, b[i]);
    }
}
