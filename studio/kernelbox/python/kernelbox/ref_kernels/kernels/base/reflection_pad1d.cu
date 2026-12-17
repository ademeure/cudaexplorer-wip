extern "C" __global__ void aten_reflection_pad1d(
    const float *input, float *output,
    unsigned int N, unsigned int C, unsigned int L, unsigned int outL,
    unsigned int padL
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * outL) return;
    unsigned int ol = idx % outL;
    unsigned int c = (idx / outL) % C;
    unsigned int n = idx / (outL * C);
    int il = (int)ol - (int)padL;
    if (il < 0) il = -il;
    if (il >= (int)L) il = 2 * (int)L - il - 2;
    output[idx] = input[n * C * L + c * L + il];
}
