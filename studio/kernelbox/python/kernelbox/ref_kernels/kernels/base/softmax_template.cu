extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int rows, unsigned int cols, unsigned int axis
) {
    __shared__ float sdata[256];
    unsigned int out_idx = blockIdx.x, tid = threadIdx.x;
    if ((axis == 1 && out_idx >= rows) || (axis == 0 && out_idx >= cols)) return;
    unsigned int reduce = (axis == 1) ? cols : rows;
    /* True -inf as the max-reduction identity. Pre-fix this used
     * ``-1e38f``, which is wrong for rows where every value is below
     * -1e38f (rare but legal — float32 reaches ~-3.4e38). The amax
     * kernel and friends already use this idiom; matching it here
     * closes BUGS_CUDA_KERNELS Section 1.1. */
    float v = __int_as_float(0xff800000);
    for (unsigned int j = tid; j < reduce; j += blockDim.x) {
        unsigned int pos = (axis == 1) ? (out_idx * cols + j) : (j * cols + out_idx);
        v = fmaxf(v, input[pos]);
    }
    sdata[tid] = v; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] = fmaxf(sdata[tid], sdata[tid+s]); __syncthreads();
    }
    float row_max = sdata[0];
    float lsum = 0.0f;
    for (unsigned int j = tid; j < reduce; j += blockDim.x) {
        unsigned int pos = (axis == 1) ? (out_idx * cols + j) : (j * cols + out_idx);
        float e = expf(input[pos] - row_max);
        output[pos] = e;
        lsum += e;
    }
    sdata[tid] = lsum; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid+s]; __syncthreads();
    }
    float inv = 1.0f / sdata[0];
    for (unsigned int j = tid; j < reduce; j += blockDim.x) {
        unsigned int pos = (axis == 1) ? (out_idx * cols + j) : (j * cols + out_idx);
        SOFTMAX_WRITE_VALUE
    }
}
