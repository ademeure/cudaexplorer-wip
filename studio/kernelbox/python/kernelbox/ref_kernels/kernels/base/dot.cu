extern "C" __global__ void k(
    const float *a, const float *b, float *out, unsigned int n
) {
    __shared__ float sdata[256];
    unsigned int tid = threadIdx.x;
    float v = 0.0f;
    for (unsigned int i = tid; i < n; i += blockDim.x) v += a[i] * b[i];
    sdata[tid] = v; __syncthreads();
    for (unsigned int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid+s]; __syncthreads();
    }
    if (tid == 0) out[0] = sdata[0];
}
