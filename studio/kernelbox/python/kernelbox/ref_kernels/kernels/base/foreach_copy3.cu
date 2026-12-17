extern "C" __global__ void k(
    const float *dst0, const float *dst1, const float *dst2,
    const float *src0, const float *src1, const float *src2,
    float *out0, float *out1, float *out2,
    unsigned int n0, unsigned int n1, unsigned int n2,
    unsigned int total
) {
    (void)dst0; (void)dst1; (void)dst2;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    if (idx < n0) {
        out0[idx] = src0[idx];
    } else if (idx < n0 + n1) {
        unsigned int j = idx - n0;
        out1[j] = src1[j];
    } else {
        unsigned int j = idx - n0 - n1;
        out2[j] = src2[j];
    }
}
