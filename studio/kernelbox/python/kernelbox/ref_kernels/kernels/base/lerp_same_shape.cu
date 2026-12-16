extern "C" __global__ void k(
    const float *a, const float *b, const float *w, float *out,
    float weight_scalar, unsigned int weight_is_scalar, unsigned int n
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float ai = a[i], bi = b[i];
        float wi = weight_is_scalar ? weight_scalar : w[i];
        float d = bi - ai;
        // Two-formula lerp matching PyTorch exactly (bit-identical via FMA).
        // |w|<0.5: fma(w, b-a, a)  |w|>=0.5: fma(-(1-w), b-a, b)
        out[i] = (fabsf(wi) < 0.5f) ? __fmaf_rn(wi, d, ai)
                                     : __fmaf_rn(-(1.0f - wi), d, bi);
    }
}
