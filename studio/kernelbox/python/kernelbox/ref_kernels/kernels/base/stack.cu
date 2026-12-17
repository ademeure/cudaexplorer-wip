extern "C" __global__ void k(
    const float *a, const float *b, const float *c, float *out,
    unsigned int L, unsigned int axis, unsigned int input_count
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L) return;
    if (axis == 0) {
        out[i] = a[i];
        out[L + i] = b[i];
        if (input_count == 3u) out[2u * L + i] = c[i];
    } else {
        out[input_count * i] = a[i];
        out[input_count * i + 1u] = b[i];
        if (input_count == 3u) out[input_count * i + 2u] = c[i];
    }
}
