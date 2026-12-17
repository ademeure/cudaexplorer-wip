__device__ __forceinline__ float _gelu_grad(
    float x, unsigned int approximate
) {
    float dy;
    if (approximate == 1u) {
        float x2 = x * x;
        float u = 0.7978845608028654f * (x + 0.044715f * x * x2);
        float th = tanhf(u);
        float du = 0.7978845608028654f * (1.0f + 3.0f * 0.044715f * x2);
        dy = 0.5f * (1.0f + th) + 0.5f * x * (1.0f - th * th) * du;
    } else {
        float cdf = 0.5f * (1.0f + erff(x * 0.7071067811865476f));
        float exp_term = (isfinite(x) && fabsf(x) > 10.0f)
            ? 0.0f
            : x * 0.3989422804014327f * expf(-0.5f * x * x);
        dy = cdf + exp_term;
    }
    return dy;
}
