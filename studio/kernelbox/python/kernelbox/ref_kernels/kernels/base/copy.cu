extern "C" __global__ void k(
    const float *self_arg, const float *src, float *out0, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out0[i] = src[i];
}
