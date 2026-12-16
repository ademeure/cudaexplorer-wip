extern "C" __global__ void k(
    const float *input, float *output, unsigned int rows, unsigned int cols
) {
    unsigned int row = blockIdx.x;
    const float *ri = input + row * cols;
    float best;
    asm volatile("ld.global.b32 %0, [%1];" : "=f"(best) : "l"(ri));
    unsigned int best_idx = 0;
    for (unsigned int j = 1; j < cols; j++) {
        float v;
        asm volatile("ld.global.b32 %0, [%1];" : "=f"(v) : "l"(ri + j));
        bool take = (v > best) || (v != v && best == best);
        if (take) { best = v; best_idx = j; }
    }
    float out = (float)best_idx;
    asm volatile("st.global.b32 [%0], %1;" :: "l"(output + row), "f"(out));
}
