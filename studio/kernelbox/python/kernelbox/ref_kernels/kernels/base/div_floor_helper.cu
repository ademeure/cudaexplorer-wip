__device__ __forceinline__ float _aten_floor_div(float lhs, float rhs) {
    if (isnan(lhs) || isnan(rhs)) return 0.0f / 0.0f;
    if (rhs == 0.0f) {
        if (lhs == 0.0f) return 0.0f / 0.0f;
        bool neg = signbit(lhs) != signbit(rhs);
        return neg ? (-1.0f / 0.0f) : (1.0f / 0.0f);
    }
    if (isinf(lhs)) return 0.0f / 0.0f;
    if (isinf(rhs)) {
        if (lhs == 0.0f) return lhs / rhs;
        bool neg = signbit(lhs) != signbit(rhs);
        return neg ? -1.0f : 0.0f;
    }
    // Match PyTorch floor_divide exactly: naive floorf(lhs/rhs) is off by one at
    // float-rounding boundaries. Use the fmod-based correction torch uses.
    float mod = fmodf(lhs, rhs);
    float div = (lhs - mod) / rhs;
    if (mod != 0.0f && ((rhs < 0.0f) != (mod < 0.0f))) div -= 1.0f;
    float fl = floorf(div);
    if (div - fl > 0.5f) fl += 1.0f;
    return fl;
}

