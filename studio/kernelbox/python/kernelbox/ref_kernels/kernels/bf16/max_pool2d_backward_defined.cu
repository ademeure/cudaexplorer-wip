#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *grad_output,
                             const long *indices,
                             __nv_bfloat16 *grad_input,
                             unsigned int total_out) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_out) return;
    unsigned int ow = idx % OUTW_STATIC;
    unsigned int t = idx / OUTW_STATIC;
    unsigned int oh = t % OUTH_STATIC;
    t /= OUTH_STATIC;
    unsigned int c = t % C_STATIC;
    unsigned int n = t / C_STATIC;
    unsigned int base = (n * C_STATIC + c) * H_STATIC * W_STATIC
        + (oh * KH_STATIC) * W_STATIC + ow * KW_STATIC;
    unsigned int z2 = 0u;
    #pragma unroll
    for (int dh = 0; dh < KH_STATIC; ++dh) {
        unsigned int row_base = base + (unsigned int)dh * W_STATIC;
#if KW_STATIC == 2
        asm volatile("st.global.b32 [%0], %1;" :: "l"(grad_input + row_base), "r"(z2));
#elif KW_STATIC == 4
        asm volatile("st.global.b32 [%0], %1;" :: "l"(grad_input + row_base), "r"(z2));
        asm volatile("st.global.b32 [%0], %1;" :: "l"(grad_input + row_base + 2), "r"(z2));
#else
        #pragma unroll
        for (int dw = 0; dw < KW_STATIC; ++dw) {
            grad_input[row_base + (unsigned int)dw] = __float2bfloat16(0.0f);
        }
#endif
    }
    unsigned int spatial = (unsigned int)indices[idx];
    grad_input[(n * C_STATIC + c) * H_STATIC * W_STATIC + spatial] = grad_output[idx];
}
