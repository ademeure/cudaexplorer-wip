#include <cuda_bf16.h>
extern "C" __global__ void k(__nv_bfloat16 *grad_input,
                             unsigned int total_in) {
    unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= total_in) return;
    unsigned int z2 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        unsigned int j = i + (unsigned int)(2 * k);
        if (j + 1 < total_in) {
            asm volatile("st.global.b32 [%0], %1;" :: "l"(grad_input + j), "r"(z2));
        } else if (j < total_in) {
            grad_input[j] = __float2bfloat16(0.0f);
        }
    }
}
