// Capture a CUDA trace and compare lane 0 with lane 3. How many times
// does each update acc? Find the same updates in the SASS trace.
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
