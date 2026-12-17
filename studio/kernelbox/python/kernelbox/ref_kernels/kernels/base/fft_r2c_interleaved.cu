extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int N, unsigned int out_N, int normalization
) {
    unsigned int kidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (kidx >= out_N) return;
    // Upper-half bins of a real FFT are exact conjugates of the lower bins
    // (bin[N-k] = conj(bin[k])). Compute them by symmetry rather than a fresh
    // high-frequency DFT sum: this matches aten's conjugate-symmetric output and
    // avoids the catastrophic float32 cancellation a naive high-frequency sum
    // suffers (onesided=False exposed it; onesided=True only reaches k<=N/2 so
    // this branch is a no-op there).
    unsigned int mbin = kidx;
    bool conj = false;
    if (2u * kidx > N) { mbin = N - kidx; conj = true; }
    float re = 0.0f, im = 0.0f;
    float angle_base = -6.2831853071795864769f * (float)mbin / (float)N;
    for (unsigned int n = 0; n < N; n++) {
        float angle = angle_base * (float)n;
        float x = input[n];
        unsigned long long prod = (unsigned long long)mbin * (unsigned long long)n;
        bool even_n = (N & 1u) == 0u;
        bool sin_zero = even_n && ((2ull * prod) % (unsigned long long)N) == 0ull;
        bool cos_zero = even_n && ((4ull * prod) % (2ull * (unsigned long long)N)) == (unsigned long long)N;
        if (!cos_zero) re += x * cosf(angle);
        if (!sin_zero) im += x * sinf(angle);
    }
    if (mbin == 0u) {
        im = 0.0f;
    } else if (((N & 1u) == 0u) && (2u * mbin) == N) {
        im = 0.0f;
    }
    if (conj) im = -im;
    float scale = 1.0f;
    if (normalization == 1) scale = rsqrtf((float)N);
    else if (normalization == 2) scale = 1.0f / (float)N;
    re *= scale;
    im *= scale;
    output[2 * kidx] = re;
    output[2 * kidx + 1] = im;
}
