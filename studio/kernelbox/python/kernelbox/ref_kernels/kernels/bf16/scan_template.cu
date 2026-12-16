#include <cuda_bf16.h>
#define SCAN_MAX 1024u
extern "C" __global__ void k(const __nv_bfloat16 *input, __nv_bfloat16 *output,
                             unsigned int d0, unsigned int d1) {
    __shared__ float sm[SCAN_MAX];
    __shared__ float tmp[SCAN_MAX];
    unsigned int row = blockIdx.x;
    if (row >= d0) return;
    unsigned int tid = threadIdx.x;
    const __nv_bfloat16 *ri = input + row * d1;
    __nv_bfloat16 *ro = output + row * d1;
    if (d1 > SCAN_MAX) {
        if (tid == 0) {
            float acc = SCAN_IDENTITY;
            for (unsigned int j = 0; j < d1; j++) {
                acc = SCAN_COMBINE(acc, __bfloat162float(ri[j]));
                ro[j] = __float2bfloat16_rn(acc);
            }
        }
        return;
    }
    for (unsigned int j = tid; j < d1; j += blockDim.x) {
        sm[j] = __bfloat162float(ri[j]);
    }
    __syncthreads();
    for (unsigned int offset = 1u; offset < d1; offset <<= 1u) {
        for (unsigned int j = tid; j < d1; j += blockDim.x) {
            tmp[j] = (j >= offset) ? sm[j - offset] : SCAN_IDENTITY;
        }
        __syncthreads();
        for (unsigned int j = tid; j < d1; j += blockDim.x) {
            if (j >= offset) sm[j] = SCAN_COMBINE(sm[j], tmp[j]);
        }
        __syncthreads();
    }
    for (unsigned int j = tid; j < d1; j += blockDim.x) {
        ro[j] = __float2bfloat16_rn(sm[j]);
    }
}
