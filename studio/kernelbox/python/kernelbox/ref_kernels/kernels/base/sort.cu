extern "C" __global__ void k(
    const float *input, float *values,
    unsigned int rows, unsigned int cols, unsigned int axis,
    unsigned int descending
) {
    unsigned int out_idx = blockIdx.x;
    if ((axis == 1 && out_idx >= rows) || (axis == 0 && out_idx >= cols)) return;
    unsigned int count = axis == 1 ? cols : rows;
    for (unsigned int j = 0; j < count; j++) {
        unsigned int pos = axis == 1 ? out_idx * cols + j : j * cols + out_idx;
        values[pos] = input[pos];
    }
    for (unsigned int i = 0; i < count; i++) {
        for (unsigned int j = i + 1; j < count; j++) {
            unsigned int ip = axis == 1 ? out_idx * cols + i : i * cols + out_idx;
            unsigned int jp = axis == 1 ? out_idx * cols + j : j * cols + out_idx;
            float a = values[ip], b = values[jp];
            int a_nan = a != a, b_nan = b != b;
            int swap = descending
                ? ((b_nan && !a_nan) || (!a_nan && !b_nan && b > a))
                : ((a_nan && !b_nan) || (!a_nan && !b_nan && b < a));
            if (swap) { values[ip] = b; values[jp] = a; }
        }
    }
}
