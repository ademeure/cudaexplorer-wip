extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int rows, unsigned int cols, unsigned int axis
) {
    __shared__ float sdata[256];
    unsigned int out_idx = blockIdx.x, tid = threadIdx.x;
    if (axis > 1 && out_idx > 0) return;
    if ((axis == 1 && out_idx >= rows) || (axis == 0 && out_idx >= cols)) return;
    float v = 0.0f;
    if (axis > 1) {
        unsigned int count = rows * cols;
        for (unsigned int j = tid; j < count; j += blockDim.x) v += input[j];
    } else if (axis == 1) {
        const float *ri = input + out_idx * cols;
        for (unsigned int j = tid; j < cols; j += blockDim.x) v += ri[j];
    } else {
        for (unsigned int r = tid; r < rows; r += blockDim.x)
            v += input[r * cols + out_idx];
    }
    sdata[tid] = v; __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s]; __syncthreads();
    }
    if (tid == 0) output[out_idx] = sdata[0];
}
