extern "C" __global__ void k(
    const float *input, float *values,
    unsigned int rows, unsigned int cols, unsigned int topk,
    unsigned int axis, int largest
) {
    unsigned int out_idx = blockIdx.x;
    if ((axis == 1 && out_idx >= rows) || (axis == 0 && out_idx >= cols)) return;
    unsigned int count_in = axis == 1 ? cols : rows;
    unsigned int emitted = 0;
    unsigned int nan_count = 0;
    for (unsigned int j = 0; j < count_in; j++) {
        float v = axis == 1 ? input[out_idx * cols + j] : input[j * cols + out_idx];
        if (v != v) nan_count++;
    }
    unsigned int non_nan_count = count_in - nan_count;
    if (largest) {
        while (emitted < topk && emitted < nan_count) {
            if (axis == 1) values[out_idx * topk + emitted] = __int_as_float(0x7fffffff);
            else values[emitted * cols + out_idx] = __int_as_float(0x7fffffff);
            emitted++;
        }
    }
    float prev = 0.0f;
    int have_prev = 0;
    while (emitted < topk) {
        float best = 0.0f;
        unsigned int count = 0;
        int found = 0;
        for (unsigned int j = 0; j < count_in; j++) {
            float v = axis == 1 ? input[out_idx * cols + j] : input[j * cols + out_idx];
            if (v != v) continue;
            int before_prev = largest ? (v < prev) : (v > prev);
            int better = largest ? (v > best) : (v < best);
            if ((!have_prev || before_prev) && (!found || better)) {
                best = v;
                count = 1;
                found = 1;
            } else if (found && v == best) {
                count++;
            }
        }
        if (!found) {
            if (!largest && emitted < topk && emitted >= non_nan_count &&
                emitted < count_in) {
                if (axis == 1) values[out_idx * topk + emitted] = __int_as_float(0x7fffffff);
                else values[emitted * cols + out_idx] = __int_as_float(0x7fffffff);
                emitted++;
                continue;
            }
            return;
        }
        for (unsigned int p = 0; p < count && emitted < topk; p++) {
            if (axis == 1) values[out_idx * topk + emitted] = best;
            else values[emitted * cols + out_idx] = best;
            emitted++;
        }
        prev = best;
        have_prev = 1;
    }
}
