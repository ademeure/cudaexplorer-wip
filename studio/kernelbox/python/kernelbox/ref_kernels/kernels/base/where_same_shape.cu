extern "C" __global__ void k(
    const bool *cond, const float *x, const float *y, float *out,
    float x_scalar, float y_scalar, unsigned int x_is_scalar,
    unsigned int y_is_scalar, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float xv = x_is_scalar ? x_scalar : x[i];
        float yv = y_is_scalar ? y_scalar : y[i];
        out[i] = cond[i] ? xv : yv;
    }
}
