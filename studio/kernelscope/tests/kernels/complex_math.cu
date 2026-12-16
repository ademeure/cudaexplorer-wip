// A deliberately multi-operation line: several loads, multiplies, an add, a
// subtract, and a divide all collapse onto one source line under -lineinfo.
// This is the motivating case for sub-expression splitting.
extern "C" __global__ void complex_math(int n,
                                         const float* a, const float* b,
                                         const float* d, float* c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] * b[i] + d[i] * a[i] - b[i] / d[i];
    }
}
