extern "C" __global__ void k(
    const float *input, float *output, unsigned int approximate, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = input[i];
    if (approximate == 1u) {
        float x3 = x * x * x;
        float u = 0.7978845608028654f * (x + 0.044715f * x3);
        output[i] = 0.5f * x * (1.0f + tanhf(u));
    } else {
        output[i] = x * 0.5f * (1.0f + erff(x * 0.7071067811865476f));
    }
}
