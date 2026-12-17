#include <cuda_bf16.h>
extern "C" __global__ void k(__nv_bfloat16 *out, float start, float step,
                             unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16_rn(start + (float)i * step);
}
