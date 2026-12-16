extern "C" __global__ void k(float *out0, float start, float step, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out0[i] = start + i * step;
}
