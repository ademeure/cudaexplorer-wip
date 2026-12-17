#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             __nv_bfloat16 *values,
                             unsigned int rows, unsigned int cols) {
    unsigned int row = blockIdx.x;
    if (row >= rows || threadIdx.x != 0) return;
    const __nv_bfloat16 *ri = input + row * cols;
    __nv_bfloat16 *rv = values + row * cols;
    for (unsigned int j = 0; j < cols; j++) rv[j] = ri[j];
    for (unsigned int i = 0; i < cols; i++) {
        for (unsigned int j = i + 1; j < cols; j++) {
            float vi = __bfloat162float(rv[i]);
            float vj = __bfloat162float(rv[j]);
            if (vj < vi) {
                __nv_bfloat16 tmp = rv[i];
                rv[i] = rv[j];
                rv[j] = tmp;
            }
        }
    }
}
