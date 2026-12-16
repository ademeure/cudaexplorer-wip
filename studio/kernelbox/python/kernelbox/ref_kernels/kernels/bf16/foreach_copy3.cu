#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *dst0, const __nv_bfloat16 *dst1,
                             const __nv_bfloat16 *dst2, const __nv_bfloat16 *src0,
                             const __nv_bfloat16 *src1, const __nv_bfloat16 *src2,
                             __nv_bfloat16 *out0, __nv_bfloat16 *out1,
                             __nv_bfloat16 *out2,
                             unsigned int n0, unsigned int n1, unsigned int n2) {
    (void)dst0; (void)dst1; (void)dst2;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = n0 + n1 + n2;
    if (idx >= total) return;
    if (idx < n0) out0[idx] = src0[idx];
    else if (idx < n0 + n1) {
        unsigned int j = idx - n0;
        out1[j] = src1[j];
    } else {
        unsigned int j = idx - n0 - n1;
        out2[j] = src2[j];
    }
}
