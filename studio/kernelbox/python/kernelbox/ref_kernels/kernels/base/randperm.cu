__device__ __forceinline__ unsigned int _gcd(unsigned int a, unsigned int b) {
    while (b != 0u) {
        unsigned int t = a % b;
        a = b;
        b = t;
    }
    return a;
}

extern "C" __global__ void k(float *out0, unsigned int n, unsigned int seed) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int stride = (seed % n) | 1u;
    while (_gcd(stride, n) != 1u) {
        stride += 2u;
        if (stride >= n) stride = 1u;
    }
    unsigned int offset = seed % n;
    out0[i] = (float)((i * stride + offset) % n);
}
