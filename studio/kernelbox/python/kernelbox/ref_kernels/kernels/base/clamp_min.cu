extern "C" __global__ void k(
    const float *input, const float *min_tensor, float *output,
    float min_scalar, unsigned int min_is_tensor, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float mn = min_is_tensor ? min_tensor[i] : min_scalar;
        float x = input[i];
        output[i] = x < mn ? mn : x;
    }
}
