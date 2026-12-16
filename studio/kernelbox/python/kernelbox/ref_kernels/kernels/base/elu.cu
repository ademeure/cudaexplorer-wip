extern "C" __global__ void k(
    const float *input, float *output,
    float alpha, float scale, float input_scale, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = input[i];
    output[i] = scale * (x > 0.0f ? x : alpha * expm1f(input_scale * x));
}
