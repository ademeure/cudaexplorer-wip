// Hover over the two uses of a[i]. Which loads does the compiler share?
// Replace __fdividef with __fdiv_rn. Which extra instructions round the quotient?
extern "C" __global__ void complex_math(int n,
                                         const float* a, const float* b,
                                         const float* d, float* c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] * b[i] + d[i] * a[i] - __fdividef(b[i], d[i]);
    }
}
