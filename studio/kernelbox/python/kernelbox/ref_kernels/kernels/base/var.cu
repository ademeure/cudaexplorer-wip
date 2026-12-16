extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int rows, unsigned int cols, unsigned int axis, float correction
) {
    __shared__ float s_sum[256], s_sq[256];
    unsigned int out_idx = blockIdx.x, tid = threadIdx.x;
    if (axis > 1 && out_idx > 0) return;
    if ((axis == 1 && out_idx >= rows) || (axis == 0 && out_idx >= cols)) return;
    unsigned int count = axis > 1 ? rows * cols : axis == 1 ? cols : rows;
    float ls = 0.0f;
    for (unsigned int j = tid; j < count; j += blockDim.x) {
        ls += axis > 1 ? input[j] : axis == 1 ? input[out_idx * cols + j] : input[j * cols + out_idx];
    }
    s_sum[tid] = ls; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid+s]; __syncthreads();
    }
    float mean = s_sum[0] / (float)count;
    __syncthreads();
    float lsq = 0.0f;
    for (unsigned int j = tid; j < count; j += blockDim.x) {
        float v = axis > 1 ? input[j] : axis == 1 ? input[out_idx * cols + j] : input[j * cols + out_idx];
        float d = v - mean;
        lsq += d * d;
    }
    s_sq[tid] = lsq; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) s_sq[tid] += s_sq[tid+s]; __syncthreads();
    }
    if (tid == 0) {
        float denom = (float)count - correction;
        output[out_idx] = (denom > 0.0f) ? s_sq[0] / denom : nan("");
    }
}
