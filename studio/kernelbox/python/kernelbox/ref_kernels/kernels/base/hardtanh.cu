extern "C" __global__ void k(
    const float *input, float *output, float min_val, float max_val,
    unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = input[i];
        output[i] = x < min_val ? min_val : (x > max_val ? max_val : x);
    }
}
