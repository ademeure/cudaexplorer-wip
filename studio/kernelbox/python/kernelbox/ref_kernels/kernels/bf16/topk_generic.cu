#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             __nv_bfloat16 *values,
                             unsigned int rows, unsigned int cols,
                             unsigned int K) {
    unsigned int row = blockIdx.x;
    if (row >= rows || threadIdx.x != 0) return;
    const __nv_bfloat16 *ri = input + row * cols;
    __nv_bfloat16 *rv = values + row * K;
    for (unsigned int kk = 0; kk < K; kk++) {
        float kth = __int_as_float(0xff800000);
        for (unsigned int cand = 0; cand < cols; cand++) {
            float v = __bfloat162float(ri[cand]);
            unsigned int greater = 0;
            unsigned int equal = 0;
            for (unsigned int j = 0; j < cols; j++) {
                float u = __bfloat162float(ri[j]);
                if (u > v) greater++;
                else if (u == v) equal++;
            }
            if (greater <= kk && kk < greater + equal) {
                kth = v;
                break;
            }
        }
        rv[kk] = __float2bfloat16_rn(kth);
    }
}
