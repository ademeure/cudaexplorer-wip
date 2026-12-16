#include <cuda_bf16.h>
extern "C" __global__ void k(const __nv_bfloat16 *grad_output,
                             const __nv_bfloat16 *output,
                             float *grad_input,
                             unsigned int rows, unsigned int cols) {
    __shared__ float sm[256];
    unsigned int row = blockIdx.x, tid = threadIdx.x;
    if (row >= rows) return;
    const __nv_bfloat16 *go = grad_output + row * cols;
    const __nv_bfloat16 *out = output + row * cols;
    float *gi = grad_input + row * cols;
    float sum = 0.0f;
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        sum += __bfloat162float(go[j]);
    }
    sm[tid] = sum;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float sum_grad = sm[0];
    for (unsigned int j = tid; j < cols; j += blockDim.x) {
        float g = __bfloat162float(go[j]) - expf(__bfloat162float(out[j])) * sum_grad;
        gi[j] = g;
    }
}
