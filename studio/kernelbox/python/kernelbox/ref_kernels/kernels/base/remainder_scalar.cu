extern "C" __global__ void k(
    const float *in0, float *out0, float s, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float r = fmodf(in0[i], s);
        out0[i] = (r != 0.0f && r < 0.0f) ? r + s : r;
    }
}
