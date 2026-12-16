extern "C" __global__ void k(
    const float *grad_output, const float *output, float *grad_input,
    unsigned int rows, unsigned int cols, unsigned int axis
) {
    __shared__ float sdata[256];
    unsigned int out_idx = blockIdx.x, tid = threadIdx.x;
    if ((axis == 1 && out_idx >= rows) || (axis == 0 && out_idx >= cols)) return;
    unsigned int reduce = (axis == 1) ? cols : rows;
    float ls = 0.0f;
    for (unsigned int j = tid; j < reduce; j += blockDim.x) {
        unsigned int pos = (axis == 1) ? (out_idx * cols + j) : (j * cols + out_idx);
        ls += grad_output[pos];
    }
    sdata[tid] = ls; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid+s]; __syncthreads();
    }
    float sum_grad = sdata[0];
    for (unsigned int j = tid; j < reduce; j += blockDim.x) {
        unsigned int pos = (axis == 1) ? (out_idx * cols + j) : (j * cols + out_idx);
        grad_input[pos] = grad_output[pos] - expf(output[pos]) * sum_grad;
    }
}
