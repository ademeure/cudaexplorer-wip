#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *input,
                             __nv_bfloat16 *values,
                             unsigned int rows, unsigned int cols,
                             unsigned int K) {
    __shared__ __nv_bfloat16 sm[128];
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16 *ri = input + row * cols;
    sm[tid] = (tid < cols) ? ri[tid] : __float2bfloat16(__int_as_float(0x7f800000));
    __syncthreads();
    #pragma unroll
    for (unsigned int size = 2; size <= 128; size <<= 1) {
        #pragma unroll
        for (unsigned int stride = size >> 1; stride > 0; stride >>= 1) {
            unsigned int other = tid ^ stride;
            __nv_bfloat16 a = sm[tid];
            __nv_bfloat16 b = sm[other];
            float fa = __bfloat162float(a);
            float fb = __bfloat162float(b);
            bool ascending = ((tid & size) == 0);
            if ((other > tid) && ((ascending && fa > fb) || (!ascending && fa < fb))) {
                sm[tid] = b;
                sm[other] = a;
            }
            __syncthreads();
        }
    }
    if (tid < K) values[row * K + tid] = sm[cols - 1 - tid];
}
