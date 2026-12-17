extern "C" __global__ void k(
    const float *input, float *output,
    float ord, unsigned int outer, unsigned int rows, unsigned int cols
) {
    __shared__ float sdata[256];
    unsigned int b = blockIdx.x, tid = threadIdx.x;
    if (b >= outer) return;
    unsigned int count = rows * cols;
    const float *base = input + b * count;
    float acc = 0.0f;
    for (unsigned int i = tid; i < count; i += blockDim.x) {
        float ax = fabsf(base[i]);
        if (ord == 1.0f) acc += ax;
        else if (ord == 2.0f) acc += ax * ax;
        else acc += powf(ax, ord);
    }
    sdata[tid] = acc; __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s]; __syncthreads();
    }
    if (tid == 0) {
        if (ord == 1.0f) output[b] = sdata[0];
        else if (ord == 2.0f) output[b] = sqrtf(sdata[0]);
        else output[b] = powf(sdata[0], 1.0f / ord);
    }
}
