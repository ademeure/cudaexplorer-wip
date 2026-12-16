// Single-warp loop demo: each loop-body sub-expression repeats once per iteration,
// so the waveform shows them unrolled in time (v#0, v#1, ...). Some lanes do an extra
// iteration (data-dependent trip count) to exercise per-lane divergence.
extern "C" __global__ void loopy(const float* x, float* out) {
    int i = threadIdx.x;
    float acc = 0.0f;
    int trips = 1 + (i & 3);              // lanes iterate 1-4 times (i mod 4)
    for (int k = 0; k < trips; k++) {
        float v = x[i * 8 + k] + (float)k;
        acc = acc + v * v;                // repeats each iteration
    }
    out[i] = acc;
}
