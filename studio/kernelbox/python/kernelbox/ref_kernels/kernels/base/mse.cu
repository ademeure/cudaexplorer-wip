extern "C" __global__ void k(
    const float *input, const float *target, float *output, unsigned int n,
    int reduction
) {
    if (reduction == 0) {
        unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < n) {
            float d = input[idx] - target[idx];
            output[idx] = d * d;
        }
        return;
    }
    __shared__ float sdata[256];
    unsigned int tid = threadIdx.x;
    float v = 0.0f;
    for (unsigned int i = tid; i < n; i += blockDim.x) {
        float d = input[i] - target[i]; v += d * d;
    }
    sdata[tid] = v; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid+s]; __syncthreads();
    }
    if (tid == 0) output[0] = reduction == 1 ? sdata[0] / (float)n : sdata[0];
}
