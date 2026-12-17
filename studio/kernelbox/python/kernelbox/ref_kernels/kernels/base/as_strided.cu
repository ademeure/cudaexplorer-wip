extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int size0, unsigned int size1,
    unsigned int stride0, unsigned int stride1,
    unsigned int storage_offset,
    unsigned int total
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    unsigned int i = idx / size1;
    unsigned int j = idx % size1;
    output[idx] = input[storage_offset + i * stride0 + j * stride1];
}
