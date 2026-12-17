#include <cuda_bf16.h>
extern "C" __global__ void k(__nv_bfloat16 *out0) {
    if (blockIdx.x == 0 && threadIdx.x == 0) out0[0] = __float2bfloat16_rn(3.140625f);
}
