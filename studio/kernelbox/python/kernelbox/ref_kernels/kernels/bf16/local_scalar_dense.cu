#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *out0) {
    if (blockIdx.x == 0 && threadIdx.x == 0) out0[0] = input[0];
}
