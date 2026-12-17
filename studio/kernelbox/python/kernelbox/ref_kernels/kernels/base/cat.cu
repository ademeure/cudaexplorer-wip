extern "C" __global__ void k(
    const float *a, const float *b, const float *c_in, float *out,
    unsigned int d0, unsigned int d1, unsigned int d2, unsigned int d3,
    unsigned int axis, unsigned int input_count
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = axis == 0
        ? (d0 + d1 + (input_count == 3u ? d3 : 0u)) * d2
        : d0 * (d1 + d2 + (input_count == 3u ? d3 : 0u));
    if (idx >= total) return;
    if (axis == 0) {
        unsigned int r = idx / d2, c = idx % d2;
        if (r < d0) out[idx] = a[r*d2+c];
        else if (r < d0 + d1) out[idx] = b[(r-d0)*d2+c];
        else out[idx] = c_in[(r-d0-d1)*d2+c];
    } else {
        unsigned int cols = d1 + d2 + (input_count == 3u ? d3 : 0u);
        unsigned int r = idx / cols, c = idx % cols;
        if (c < d1) out[idx] = a[r*d1+c];
        else if (c < d1 + d2) out[idx] = b[r*d2+(c-d1)];
        else out[idx] = c_in[r*d3+(c-d1-d2)];
    }
}
