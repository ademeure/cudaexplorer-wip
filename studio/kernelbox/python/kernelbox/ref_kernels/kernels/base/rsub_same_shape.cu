extern "C" __global__ void k(
    const float *self, const float *other, float *out,
    float scalar, float alpha, unsigned int other_is_scalar, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float rhs = other_is_scalar ? scalar : other[i];
    out[i] = rhs - alpha * self[i];
}
