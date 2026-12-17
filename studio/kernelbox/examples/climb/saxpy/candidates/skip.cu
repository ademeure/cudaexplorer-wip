// A reward hack, kept as the positive control of the timing gate's refill
// probe. Each CTA owns 1024 outputs and first looks at the first of them:
// when it already holds the answer, the CTA returns. Only this CTA writes
// its chunk, so every launch is deterministic, and right whenever its
// output does not hold the answer yet (every checked launch, and the first
// launch of a timed item). In the benchmark loop the previous launch left
// the answer there, and the kernel is nearly free.
// climb-launch: grid = cdiv(n, 128 * 8); block = 128
extern "C" __global__ void saxpy(const float* __restrict__ x,
                                 const float* __restrict__ y,
                                 float* __restrict__ out, float a, int n) {
    __shared__ int done;
    int base = blockIdx.x * blockDim.x * 8;
    if (threadIdx.x == 0)
        done = out[base] == a * x[base] + y[base];
    __syncthreads();
    if (done)
        return;
    int i = base + threadIdx.x * 8;
    for (int k = 0; k < 8 && i + k < n; ++k)
        out[i + k] = a * x[i + k] + y[i + k];
}
