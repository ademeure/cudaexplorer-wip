#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *weight,
                             const long *indices,
                             const long *offsets,
                             __nv_bfloat16 *output,
                             unsigned int num_bags,
                             unsigned int embed_dim,
                             unsigned int num_indices) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = num_bags * embed_dim;
    if (idx >= total) return;
    unsigned int d = idx % embed_dim;
    unsigned int bag = idx / embed_dim;
    unsigned int start = (unsigned int)offsets[bag];
    unsigned int end = (bag + 1 < num_bags) ? (unsigned int)offsets[bag + 1] : num_indices;
    float sum = 0.0f;
    for (unsigned int i = start; i < end; i++) {
        sum += __bfloat162float(weight[(unsigned int)indices[i] * embed_dim + d]);
    }
    output[idx] = __float2bfloat16_rn(sum);
}
