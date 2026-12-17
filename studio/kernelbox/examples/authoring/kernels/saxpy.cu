// saxpy: out[i] = A_SCALE * x[i] + y[i]   (A_SCALE defaults to 2.0f)
//
// Args (default kbox binding [*inputs, *outputs, n]):
//   const float* x   [n]
//   const float* y   [n]
//   float*       out [n]
//   unsigned     n   element count of out
//
// Launch: 1-D grid covering n threads (grid = ceil(n/block.x)).
#ifndef A_SCALE
#define A_SCALE 2.0f
#endif

extern "C" __global__ void saxpy(const float* x, const float* y,
                                 float* out, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = A_SCALE * x[i] + y[i];
    }
}
