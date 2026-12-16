extern "C" __global__ void k(
    const float *input, float *output,
    unsigned int rows, unsigned int cols, unsigned int axis
) {
    unsigned int out_idx = blockIdx.x;
    if (axis > 1 && out_idx > 0) return;
    if ((axis == 1 && out_idx >= rows) || (axis == 0 && out_idx >= cols)) return;
    float found = 0.0f;
    unsigned int count = axis > 1 ? rows * cols : axis == 1 ? cols : rows;
    for (unsigned int j = 0; j < count; j++) {
        float v = axis > 1 ? input[j] : axis == 1 ? input[out_idx * cols + j] : input[j * cols + out_idx];
        if (v != 0.0f) { found = 1.0f; break; }
    }
    output[out_idx] = found;
}
