#include <cuda_bf16.h>
extern "C" __global__ void k(float *sums,
                             unsigned int *counters,
                             unsigned int B) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < B) {
        sums[i] = 0.0f;
        counters[i] = 0u;
    }
}
