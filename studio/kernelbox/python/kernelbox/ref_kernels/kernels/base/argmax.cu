extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int rows, unsigned int cols, unsigned int axis, int is_min
) {
    unsigned int out_idx = blockIdx.x;
    if ((axis == 1 && out_idx >= rows) || (axis == 0 && out_idx >= cols)) return;
    unsigned int count = axis == 1 ? cols : rows;
    float best = axis == 1 ? input[out_idx * cols] : input[out_idx];
    unsigned int best_idx = 0;
    for (unsigned int j = 1; j < count; j++) {
        float v = axis == 1 ? input[out_idx * cols + j] : input[j * cols + out_idx];
        int better = is_min ? (v < best) : (v > best);
        if (better || (v != v && best == best)) {
            best = v;
            best_idx = j;
        }
    }
    output[out_idx] = (float)best_idx;
}
